"""Interactive FR peak detection, target sculpting (suppress / shift), and re-optimization."""

from dataclasses import dataclass, field
import threading
from typing import Callable, Iterable, Optional

import numpy as np

from iem_designer.models.project import IEMProject

from .replicator import (
    ReplicationResult,
    replicate_iem_from_fr,
    replicate_iem_with_3d_layout,
)
from .synthesizer import simulate_project


@dataclass
class DetectedPeak:
    """Single prominent peak detected on a simulated FR curve."""

    index: int
    freq_hz: float
    spl_db: float
    prominence_db: float
    bandwidth_oct: float = 0.25


@dataclass
class PeakEditSpec:
    """User edit for one peak: suppress/boost (`delta_db`) and/or move (`target_freq_hz`)."""

    source_freq_hz: float
    source_spl_db: float
    prominence_db: float
    target_freq_hz: float
    delta_db: float = 0.0
    bandwidth_oct: float = 0.25


@dataclass
class RegionEditSpec:
    """User edit for a frequency band: boost (`+delta_db`) or cut (`-delta_db`)."""

    f_low_hz: float
    f_high_hz: float
    delta_db: float = 0.0
    transition_oct: float = 0.25


@dataclass
class PeakSculptResult:
    """Output of re-optimizing a project to match user-sculpted FR peaks."""

    optimized_project: IEMProject
    freqs: np.ndarray
    before_spl_db: np.ndarray
    target_spl_db: np.ndarray
    after_spl_db: np.ndarray
    replication: ReplicationResult
    peak_report: list[dict] = field(default_factory=list)
    summary_text: str = ""


def detect_fr_peaks(
    freqs: np.ndarray,
    spl_db: np.ndarray,
    f_min: float = 40.0,
    f_max: float = 18000.0,
    min_prominence_db: float = 1.0,
    max_peaks: int = 10,
) -> list[DetectedPeak]:
    """Detect prominent peaks across `[f_min, f_max]`, returning them sorted by frequency."""
    f = np.asarray(freqs, dtype=float)
    y = np.asarray(spl_db, dtype=float)
    mask = (f >= f_min) & (f <= f_max) & np.isfinite(y)
    sub_idx = np.nonzero(mask)[0]
    if sub_idx.size < 5:
        return []

    sub_f = f[sub_idx]
    sub_y = y[sub_idx]
    log2_sub_f = np.log2(np.maximum(sub_f, 1.0))
    min_dist = max(sub_idx.size // 28, 2)

    from scipy.signal import find_peaks, peak_widths

    peaks, props = find_peaks(sub_y, prominence=float(min_prominence_db), distance=min_dist)
    if peaks.size == 0:
        return []
    proms = props.get("prominences", np.zeros(peaks.size, dtype=float))
    widths_res = peak_widths(sub_y, peaks, rel_height=0.5)
    left_ips = widths_res[2]
    right_ips = widths_res[3]

    candidates: list[DetectedPeak] = []
    n_sub = sub_f.size
    for k, p_loc in enumerate(peaks):
        g_idx = int(sub_idx[int(p_loc)])
        li = float(np.clip(left_ips[k], 0.0, n_sub - 1))
        ri = float(np.clip(right_ips[k], 0.0, n_sub - 1))
        f_l = float(np.interp(li, np.arange(n_sub), log2_sub_f))
        f_r = float(np.interp(ri, np.arange(n_sub), log2_sub_f))
        bw_oct = float(np.clip(abs(f_r - f_l), 0.12, 0.85))
        candidates.append(
            DetectedPeak(
                index=g_idx,
                freq_hz=float(f[g_idx]),
                spl_db=float(y[g_idx]),
                prominence_db=float(proms[k]),
                bandwidth_oct=bw_oct,
            )
        )

    # Keep the most prominent `max_peaks`, then present in ascending frequency order
    candidates.sort(key=lambda p: p.prominence_db, reverse=True)
    selected = candidates[: max(int(max_peaks), 1)]
    selected.sort(key=lambda p: p.freq_hz)
    return selected


def build_sculpted_target_fr(
    freqs: np.ndarray,
    base_spl_db: np.ndarray,
    edits: Iterable[PeakEditSpec] = (),
    region_edits: Iterable[RegionEditSpec] = (),
) -> np.ndarray:
    """Apply smooth log-frequency Gaussian peak edits and/or band boost/cut regions onto `base_spl_db`.

    - Peak edits: when `|log2(target/source)|` is small, `delta_db` is smoothly added/subtracted at `source_freq_hz`.
      When moved further, the original peak prominence is removed at `source_freq_hz` and
      `max(prominence_db + delta_db, 0.0)` is placed at `target_freq_hz`, continuously blended
      over `[0.02, 0.12]` octaves so live dragging never jumps.
    - Region edits: smooth `tanh` band-pass window in log-frequency space normalized so the band center
      reaches `delta_db` even for narrow regions.
    """
    f = np.asarray(freqs, dtype=float)
    target = np.asarray(base_spl_db, dtype=float).copy()
    log2_f = np.log2(np.maximum(f, 1.0))

    for ed in edits:
        f_src = max(float(ed.source_freq_hz), 20.0)
        f_dst = max(float(ed.target_freq_hz), 20.0)
        d_db = float(ed.delta_db)
        prom = max(float(ed.prominence_db), 0.0)
        bw_oct = float(np.clip(ed.bandwidth_oct, 0.12, 0.85))
        # FWHM -> Gaussian sigma in octaves
        sigma = max(bw_oct / 2.35482, 0.06)

        u_src = np.log2(f_src)
        u_dst = np.log2(f_dst)
        shift_oct = abs(u_dst - u_src)
        if shift_oct < 1e-4 and abs(d_db) < 1e-4:
            continue

        g_src = np.exp(-0.5 * ((log2_f - u_src) / sigma) ** 2)
        g_dst = np.exp(-0.5 * ((log2_f - u_dst) / sigma) ** 2)

        if shift_oct <= 0.02 or prom <= 0.0:
            target = target + d_db * g_src
        else:
            # Blend from in-place delta to full peak relocation between 0.02 and 0.12 octaves
            blend = float(np.clip((shift_oct - 0.02) / 0.10, 0.0, 1.0))
            in_place = d_db * g_src
            relocated = -prom * g_src + max(prom + d_db, 0.0) * g_dst
            target = target + (1.0 - blend) * in_place + blend * relocated

    for reg in region_edits:
        d_db = float(reg.delta_db)
        if abs(d_db) < 1e-4:
            continue
        f_lo = max(min(float(reg.f_low_hz), float(reg.f_high_hz)), 20.0)
        f_hi = max(max(float(reg.f_low_hz), float(reg.f_high_hz)), f_lo * 1.02)
        u_lo = np.log2(f_lo)
        u_hi = np.log2(f_hi)
        t = max(float(reg.transition_oct), 0.05) * 0.45
        w_lo = 0.5 * (1.0 + np.tanh((log2_f - u_lo) / t))
        w_hi = 0.5 * (1.0 - np.tanh((log2_f - u_hi) / t))
        w_band = w_lo * w_hi
        w_max = float(np.max(w_band))
        if w_max >= 0.1:
            w_band = w_band / w_max
        target = target + d_db * w_band

    return target


def reoptimize_for_peak_edits(
    project: IEMProject,
    edits: list[PeakEditSpec],
    *,
    region_edits: Optional[list[RegionEditSpec]] = None,
    freqs: Optional[np.ndarray] = None,
    optimize_bores: bool = True,
    optimize_dampers: bool = True,
    comprehensive: bool = True,
    shell_summary: Optional[dict] = None,
    use_3d_codesign: bool = False,
    allowed_components: Optional[Iterable[str]] = None,
    allow_virtual_gain: bool = False,
    min_impedance_ohm: float = 6.0,
    snap_series: str = "E12",
    snap_dampers: bool = True,
    phase_coherence_focus: bool = True,
    max_nfev: int = 85,
    progress_callback: Optional[Callable[[str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> PeakSculptResult:
    """Re-optimize crossovers, dampers, and bores to match sculpted peak and/or region edits on current FR."""
    f = np.geomspace(20.0, 20000.0, 200) if freqs is None else np.asarray(freqs, dtype=float)
    reg_list = list(region_edits or ())
    before_res = simulate_project(project, freqs=f)
    before_db = before_res.total_spl_db.copy()
    target_db = build_sculpted_target_fr(f, before_db, edits, region_edits=reg_list)

    if use_3d_codesign and shell_summary is not None:
        rep = replicate_iem_with_3d_layout(
            project,
            f,
            target_db,
            shell_summary=shell_summary,
            optimize_bores=optimize_bores,
            optimize_dampers=optimize_dampers,
            comprehensive=comprehensive,
            search_architectures=False,
            allowed_components=allowed_components,
            allow_virtual_gain=allow_virtual_gain,
            min_impedance_ohm=min_impedance_ohm,
            snap_series=snap_series,
            snap_dampers=snap_dampers,
            high_freq_focus=True,
            phase_coherence_focus=phase_coherence_focus,
            max_nfev=max_nfev,
            progress_cb=progress_callback,
            cancel_event=cancel_event,
        )
    else:
        rep = replicate_iem_from_fr(
            project,
            f,
            target_db,
            optimize_bores=optimize_bores,
            optimize_dampers=optimize_dampers,
            comprehensive=comprehensive,
            search_architectures=False,
            allowed_components=allowed_components,
            allow_virtual_gain=allow_virtual_gain,
            min_impedance_ohm=min_impedance_ohm,
            snap_series=snap_series,
            snap_dampers=snap_dampers,
            high_freq_focus=True,
            phase_coherence_focus=phase_coherence_focus,
            max_nfev=max_nfev,
            progress_cb=progress_callback,
            cancel_event=cancel_event,
        )

    after_res = simulate_project(rep.replicated_project, freqs=f)
    after_db = after_res.total_spl_db.copy()

    # Summarize per-peak before/target/after behavior
    log2_f = np.log2(np.maximum(f, 1.0))
    peak_report: list[dict] = []
    lines = [
        f"[FR ピーク再最適化] 目標一致 RMSE: {float(np.sqrt(np.mean((before_db - target_db) ** 2))):.2f} → {rep.final_rmse_db:.2f} dB",
        f"最小インピーダンス: {rep.min_impedance_ohm:.1f} Ω",
    ]
    for idx, ed in enumerate(edits, start=1):
        i_src = int(np.argmin(np.abs(log2_f - np.log2(max(ed.source_freq_hz, 20.0)))))
        i_dst = int(np.argmin(np.abs(log2_f - np.log2(max(ed.target_freq_hz, 20.0)))))
        row = {
            "peak": f"P{idx}",
            "source_freq_hz": float(ed.source_freq_hz),
            "target_freq_hz": float(ed.target_freq_hz),
            "delta_db": float(ed.delta_db),
            "src_before_db": float(before_db[i_src]),
            "src_after_db": float(after_db[i_src]),
            "dst_target_db": float(target_db[i_dst]),
            "dst_after_db": float(after_db[i_dst]),
        }
        peak_report.append(row)
        moved = abs(np.log2(max(ed.target_freq_hz, 20.0) / max(ed.source_freq_hz, 20.0))) > 0.02
        if moved:
            lines.append(
                f"  • P{idx} {ed.source_freq_hz:.0f}→{ed.target_freq_hz:.0f} Hz ({ed.delta_db:+.1f} dB): "
                f"元 {row['src_before_db']:.1f}→{row['src_after_db']:.1f} dB / "
                f"移動先 {row['dst_after_db']:.1f} dB (目標 {row['dst_target_db']:.1f})"
            )
        else:
            lines.append(
                f"  • P{idx} {ed.source_freq_hz:.0f} Hz ({ed.delta_db:+.1f} dB): "
                f"{row['src_before_db']:.1f}→{row['src_after_db']:.1f} dB (目標 {row['dst_target_db']:.1f})"
            )

    for idx, reg in enumerate(reg_list, start=1):
        f_lo = min(float(reg.f_low_hz), float(reg.f_high_hz))
        f_hi = max(float(reg.f_low_hz), float(reg.f_high_hz))
        mask = (f >= f_lo) & (f <= f_hi)
        if not np.any(mask):
            mid = int(np.argmin(np.abs(log2_f - 0.5 * (np.log2(max(f_lo, 20.0)) + np.log2(max(f_hi, 20.0))))))
            mask = np.zeros_like(f, dtype=bool)
            mask[mid] = True
        b_mean = float(np.mean(before_db[mask]))
        a_mean = float(np.mean(after_db[mask]))
        t_mean = float(np.mean(target_db[mask]))
        row = {
            "region": f"R{idx}",
            "f_low_hz": f_lo,
            "f_high_hz": f_hi,
            "delta_db": float(reg.delta_db),
            "mean_before_db": b_mean,
            "mean_after_db": a_mean,
            "mean_target_db": t_mean,
        }
        peak_report.append(row)
        lines.append(
            f"  • R{idx} {f_lo:.0f}–{f_hi:.0f} Hz ({reg.delta_db:+.1f} dB): "
            f"平均 {b_mean:.1f}→{a_mean:.1f} dB (目標 {t_mean:.1f})"
        )

    return PeakSculptResult(
        optimized_project=rep.replicated_project,
        freqs=f,
        before_spl_db=before_db,
        target_spl_db=target_db,
        after_spl_db=after_db,
        replication=rep,
        peak_report=peak_report,
        summary_text="\n".join(lines),
    )
