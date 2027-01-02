"""IEM Replicator: reverse-engineer crossover RLC, gain, bore length, and dampers from a target FR."""

from collections import OrderedDict
from dataclasses import dataclass, field
import threading
from typing import Callable, Iterable, Optional

import numpy as np

_HF_RESIDUAL_CTX_CACHE: "OrderedDict[tuple, dict]" = OrderedDict()
_HF_RESIDUAL_CTX_LOCK = threading.Lock()
_MAX_HF_RESIDUAL_CTX_CACHE = 32

from iem_designer.data.dampers import KNOWLES_DAMPERS
from iem_designer.data.presets import create_iem_preset
from iem_designer.models.project import IEMProject

from .circuit import snap_to_e_series, step_e_series
from .diagnostics import build_phase_coherence_residuals, compute_phase_coherence
from .synthesizer import simulate_project

ALL_CIRCUIT_COMPONENTS = frozenset({"R", "C", "L", "NOTCH"})


class OptimizationCancelled(RuntimeError):
    """Raised when an optimization or replication run is cancelled cooperatively."""


def _check_cancel(cancel_event: Optional[threading.Event]) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise OptimizationCancelled("ユーザーによりキャンセルされました")


def _normalize_allowed_components(allowed_components: Optional[Iterable[str]]) -> frozenset[str]:
    if allowed_components is None:
        return ALL_CIRCUIT_COMPONENTS
    norm = {str(c).strip().upper() for c in allowed_components} & ALL_CIRCUIT_COMPONENTS
    if "NOTCH" in norm and not ("L" in norm and "C" in norm):
        norm.discard("NOTCH")
    return frozenset(norm)


def _enforce_allowed_components(project: IEMProject, allowed: frozenset[str]) -> None:
    """Strip disallowed passive components and substitute RC LPF when coil-less."""
    for ch in project.channels:
        if not ch.enabled or not ch.crossover.enabled:
            continue
        xo = ch.crossover
        had_series_l = xo.series_l_mh is not None and xo.series_l_mh > 0
        if "R" not in allowed:
            xo.series_r_ohm = 0.0
            xo.shunt_r_ohm = None
            xo.zobel_r_ohm = None
            xo.notch_r_ohm = None
        if "C" not in allowed:
            xo.series_c_uf = None
            xo.shunt_c_uf = None
            xo.zobel_c_uf = None
            xo.zobel_r_ohm = None
            xo.notch_c_uf = None
            xo.notch_l_mh = None
            xo.notch_r_ohm = None
        if "L" not in allowed:
            xo.series_l_mh = None
            xo.shunt_l_mh = None
            xo.notch_l_mh = None
            xo.notch_c_uf = None
            xo.notch_r_ohm = None
        if "NOTCH" not in allowed:
            xo.notch_l_mh = None
            xo.notch_c_uf = None
            xo.notch_r_ohm = None
        if had_series_l and "L" not in allowed:
            if "R" in allowed and "C" in allowed:
                xo.series_r_ohm = max(float(xo.series_r_ohm), 4.7)
                xo.shunt_c_uf = xo.shunt_c_uf or 4.7
            elif "R" in allowed:
                xo.series_r_ohm = max(float(xo.series_r_ohm), 4.7)


def detect_high_freq_peaks(
    freqs: np.ndarray,
    spl_db: np.ndarray,
    f_min: float = 2000.0,
    f_max: float = 16000.0,
    min_prominence_db: float = 1.2,
) -> list[dict]:
    """Detect prominent acoustic peaks in `[f_min, f_max]` and return sorted metadata dicts."""
    f = np.asarray(freqs, dtype=float)
    y = np.asarray(spl_db, dtype=float)
    mask = (f >= f_min) & (f <= f_max)
    sub_idx = np.nonzero(mask)[0]
    if sub_idx.size < 5:
        return []
    sub_y = y[sub_idx]
    min_dist = max(sub_idx.size // 25, 2)
    from scipy.signal import find_peaks  # deferred: slow to import at app startup

    peaks, props = find_peaks(sub_y, prominence=min_prominence_db, distance=min_dist)
    out: list[dict] = []
    proms = props.get("prominences", np.zeros(len(peaks), dtype=float))
    for k, p_loc in enumerate(peaks):
        g_idx = int(sub_idx[int(p_loc)])
        out.append({
            "freq_hz": float(f[g_idx]),
            "spl_db": float(y[g_idx]),
            "prominence_db": float(proms[k]),
            "idx": g_idx,
        })
    out.sort(key=lambda d: d["prominence_db"], reverse=True)
    return out


def compute_peak_alignment_metrics(
    freqs: np.ndarray,
    sim_db: np.ndarray,
    ref_db: np.ndarray,
    f_min: float = 2000.0,
) -> dict:
    """Compute >2 kHz RMSE, max error, and peak-by-peak frequency/height errors."""
    f = np.asarray(freqs, dtype=float)
    s = np.asarray(sim_db, dtype=float)
    r = np.asarray(ref_db, dtype=float)
    hf_mask = f >= f_min
    if np.any(hf_mask):
        hf_err = s[hf_mask] - r[hf_mask]
        hf_rmse = float(np.sqrt(np.mean(hf_err * hf_err)))
        max_hf_err = float(np.max(np.abs(hf_err)))
    else:
        hf_rmse = 0.0
        max_hf_err = 0.0

    ref_peaks = detect_high_freq_peaks(f, r, f_min=f_min, f_max=16000.0, min_prominence_db=1.2)[:5]
    sim_peaks = detect_high_freq_peaks(f, s, f_min=f_min, f_max=16000.0, min_prominence_db=0.8)

    log2_f = np.log2(np.maximum(f, 1.0))
    peak_pairs: list[dict] = []
    for rp in sorted(ref_peaks, key=lambda d: d["freq_hz"]):
        rp_log2 = float(np.log2(rp["freq_hz"]))
        # Match nearest simulated peak within +-0.35 octaves
        best_sp = None
        best_oct = 0.35
        for sp in sim_peaks:
            oct_d = abs(float(np.log2(sp["freq_hz"])) - rp_log2)
            if oct_d <= best_oct:
                best_oct = oct_d
                best_sp = sp
        if best_sp is not None:
            sim_hz = float(best_sp["freq_hz"])
            sim_val = float(best_sp["spl_db"])
        else:
            win = np.abs(log2_f - rp_log2) <= 0.35
            if np.any(win):
                w_idx = np.nonzero(win)[0]
                loc_max = int(w_idx[int(np.argmax(s[w_idx]))])
                sim_hz = float(f[loc_max])
                sim_val = float(s[loc_max])
            else:
                sim_hz = float(rp["freq_hz"])
                sim_val = float(s[rp["idx"]])
        freq_err_pct = ((sim_hz - rp["freq_hz"]) / max(rp["freq_hz"], 1.0)) * 100.0
        height_err_db = sim_val - rp["spl_db"]
        peak_pairs.append({
            "ref_hz": round(float(rp["freq_hz"]), 1),
            "sim_hz": round(sim_hz, 1),
            "freq_err_pct": round(freq_err_pct, 2),
            "ref_db": round(float(rp["spl_db"]), 2),
            "sim_db": round(sim_val, 2),
            "height_err_db": round(height_err_db, 2),
        })

    mean_freq_err = (
        float(np.mean([abs(p["freq_err_pct"]) for p in peak_pairs])) if peak_pairs else 0.0
    )
    mean_height_err = (
        float(np.mean([abs(p["height_err_db"]) for p in peak_pairs])) if peak_pairs else 0.0
    )
    return {
        "hf_rmse_db": hf_rmse,
        "max_hf_err_db": max_hf_err,
        "peak_pairs": peak_pairs,
        "mean_peak_freq_err_pct": mean_freq_err,
        "mean_peak_height_err_db": mean_height_err,
    }


def _softmax_centroid_log2(log2_w: np.ndarray, y_w: np.ndarray, temp_db: float = 1.5) -> float:
    """Differentiable peak-frequency centroid in log2(Hz) using temperature-scaled softmax."""
    z = (y_w - float(np.max(y_w))) / max(float(temp_db), 1e-3)
    w = np.exp(np.clip(z, -40.0, 0.0))
    w_sum = float(np.sum(w))
    if w_sum <= 1e-12:
        return float(np.mean(log2_w))
    return float(np.sum(w * log2_w) / w_sum)


def build_hf_peak_aware_residuals(
    freqs: np.ndarray,
    sim_db: np.ndarray,
    ref_db: np.ndarray,
    ref_peaks: list[dict],
    high_freq_focus: bool = True,
) -> np.ndarray:
    """Construct residual vector emphasizing >2 kHz peak position, height, and slope."""
    f = np.asarray(freqs, dtype=float)
    s = np.asarray(sim_db, dtype=float)
    r = np.asarray(ref_db, dtype=float)
    err = s - r
    if not high_freq_focus:
        return err

    n_f = int(f.shape[0])
    ctx_key = (
        n_f,
        float(f[0]) if n_f else 0.0,
        float(f[-1]) if n_f else 0.0,
        float(r[0]) if n_f else 0.0,
        float(r[n_f // 2]) if n_f else 0.0,
        float(r[-1]) if n_f else 0.0,
        round(float(np.sum(r)), 4) if n_f else 0.0,
        tuple((int(pk["idx"]), round(float(pk["freq_hz"]), 2)) for pk in ref_peaks[:6]),
    )
    with _HF_RESIDUAL_CTX_LOCK:
        ctx = _HF_RESIDUAL_CTX_CACHE.get(ctx_key)
        if ctx is not None:
            _HF_RESIDUAL_CTX_CACHE.move_to_end(ctx_key)

    if ctx is None:
        from scipy.signal import find_peaks

        log2_f = np.log2(np.maximum(f, 1.0))

        # Perceptual frequency weights: boost 2–8 kHz ear-sensitive zone and 8–16 kHz treble
        weights = np.ones_like(f)
        weights[(f >= 2000.0) & (f <= 8000.0)] = 2.0
        weights[f > 8000.0] = 1.7

        # Boost Gaussian neighborhood around every detected >2 kHz reference peak
        for pk in ref_peaks[:6]:
            pk_log2 = float(np.log2(max(pk["freq_hz"], 1.0)))
            weights = weights + 1.8 * np.exp(-0.5 * ((log2_f - pk_log2) / 0.10) ** 2)

        # Also boost prominent >2 kHz troughs (anti-resonances)
        hf_idx = np.nonzero((f >= 2000.0) & (f <= 16000.0))[0]
        if hf_idx.size >= 5:
            troughs, _ = find_peaks(-r[hf_idx], prominence=2.0, distance=max(hf_idx.size // 25, 2))
            for tr_loc in troughs[:4]:
                tr_log2 = float(log2_f[int(hf_idx[int(tr_loc)])])
                weights = weights + 1.1 * np.exp(-0.5 * ((log2_f - tr_log2) / 0.10) ** 2)

        if hf_idx.size >= 3:
            inv_dlog2 = 0.95 / np.maximum(np.diff(log2_f[hf_idx]), 1e-4)
            dr_hf = np.diff(r[hf_idx])
        else:
            inv_dlog2 = None
            dr_hf = None

        peak_specs: list[tuple[int, float, Optional[np.ndarray], Optional[np.ndarray], float]] = []
        for pk in ref_peaks[:5]:
            idx_pk = int(pk["idx"])
            pk_log2 = float(log2_f[idx_pk])
            win = np.abs(log2_f - pk_log2) <= 0.22
            if np.count_nonzero(win) >= 3:
                win_idx = np.nonzero(win)[0]
                log2_win = log2_f[win_idx]
                c_ref = _softmax_centroid_log2(log2_win, r[win_idx], temp_db=1.5)
                peak_specs.append((idx_pk, float(r[idx_pk]), win_idx, log2_win, c_ref))
            else:
                peak_specs.append((idx_pk, float(r[idx_pk]), None, None, 0.0))

        ctx = {
            "weights": weights,
            "hf_idx": hf_idx,
            "inv_dlog2": inv_dlog2,
            "dr_hf": dr_hf,
            "peak_specs": peak_specs,
        }
        with _HF_RESIDUAL_CTX_LOCK:
            _HF_RESIDUAL_CTX_CACHE[ctx_key] = ctx
            if len(_HF_RESIDUAL_CTX_CACHE) > _MAX_HF_RESIDUAL_CTX_CACHE:
                _HF_RESIDUAL_CTX_CACHE.popitem(last=False)

    parts: list[np.ndarray] = [ctx["weights"] * err]

    # Log-frequency slope residual over >= 2 kHz to align peak/dip zero-crossings
    inv_dlog2 = ctx["inv_dlog2"]
    if inv_dlog2 is not None:
        parts.append((np.diff(s[ctx["hf_idx"]]) - ctx["dr_hf"]) * inv_dlog2)

    # Explicit per-peak height & differentiable centroid shift residuals
    peak_extras: list[float] = []
    for idx_pk, r_pk, win_idx, log2_win, c_ref in ctx["peak_specs"]:
        peak_extras.append(2.5 * float(s[idx_pk] - r_pk))
        if win_idx is not None and log2_win is not None:
            c_sim = _softmax_centroid_log2(log2_win, s[win_idx], temp_db=1.5)
            peak_extras.append(18.0 * (c_sim - c_ref))
    if peak_extras:
        parts.append(np.asarray(peak_extras, dtype=float))

    return np.concatenate(parts)


def snap_to_knowles_damper(resistance_ohm: float) -> tuple[str, float]:
    """Snap an acoustic resistance value to the nearest standard Knowles damper color."""
    if resistance_ohm <= 100.0:
        return "None", 0.0
    best_name = "None"
    best_val = 0.0
    best_dist = float("inf")
    for name, val in KNOWLES_DAMPERS.items():
        if val <= 0.0:
            continue
        dist = abs(np.log10(resistance_ohm) - np.log10(val))
        if dist < best_dist:
            best_dist = dist
            best_name = name
            best_val = float(val)
    return best_name, best_val


@dataclass
class ReplicationResult:
    """Output from replicating a reference IEM frequency response."""

    replicated_project: IEMProject
    reference_freqs: np.ndarray
    reference_db_aligned: np.ndarray
    initial_rmse_db: float
    final_rmse_db: float
    match_score_100: float
    iterations: int
    recipe_summary: str
    hf_rmse_db: float = 0.0
    peak_report: list[dict] = field(default_factory=list)
    band_rmse_db: dict[str, float] = field(default_factory=dict)
    polarities_label: str = ""
    architecture_comparison: list[dict] = field(default_factory=list)
    phase_coherence_score_100: float = 100.0
    min_impedance_ohm: float = 0.0


def _compute_band_rmse(freqs: np.ndarray, sim_db: np.ndarray, ref_db: np.ndarray) -> dict[str, float]:
    """Compute RMSE across 4 perceptual frequency bands."""
    bands = [
        ("20-100Hz", 40.0, 100.0),
        ("100-2kHz", 100.0, 2000.0),
        ("2-6kHz", 2000.0, 6000.0),
        ("6-16kHz", 6000.0, 16000.0),
    ]
    out: dict[str, float] = {}
    for label, f_lo, f_hi in bands:
        m = (freqs >= f_lo) & (freqs <= f_hi)
        if np.any(m):
            e = sim_db[m] - ref_db[m]
            out[label] = round(float(np.sqrt(np.mean(e * e))), 2)
        else:
            out[label] = 0.0
    return out


def _polarity_label(proj: IEMProject) -> str:
    return " / ".join("-" if ch.invert_polarity else "+" for ch in proj.channels if ch.enabled)


def build_impedance_floor_residual(
    sim_res,
    min_impedance_ohm: float = 6.0,
    weight: float = 4.0,
) -> np.ndarray:
    """One-sided penalty residual keeping |Z(f)| >= min_impedance_ohm for amplifier safety."""
    if min_impedance_ohm <= 0.0:
        return np.zeros(0, dtype=float)
    z = np.asarray(sim_res.total_impedance_ohm, dtype=float)
    return float(weight) * np.maximum(0.0, float(min_impedance_ohm) - z)


# Crossover parts the impedance-floor repair may move: (attribute, component group, lowest, highest value)
_FLOOR_REPAIR_PARTS = (
    ("series_r_ohm", "R", 0.0, 1200.0),
    ("series_c_uf", "C", 0.1, 100.0),
    ("series_l_mh", "L", 0.05, 15.0),
    ("shunt_r_ohm", "R", 1.0, 220.0),
    ("shunt_c_uf", "C", 0.1, 100.0),
    ("shunt_l_mh", "L", 0.05, 15.0),
    ("notch_r_ohm", "R", 1.0, 120.0),
    ("notch_l_mh", "NOTCH", 0.05, 10.0),
    ("notch_c_uf", "NOTCH", 0.02, 20.0),
)


def enforce_impedance_floor(
    project: IEMProject,
    min_impedance_ohm: float,
    snap_series: Optional[str],
    allowed: frozenset[str],
    response_cost: Callable[[IEMProject], float],
    cancel_event: Optional[threading.Event] = None,
    max_steps: int = 60,
) -> float:
    """Move crossover parts in place until |Z| >= `min_impedance_ohm` over 20 Hz - 20 kHz; return min |Z|.

    The least-squares penalty is soft and snapping moves the parts afterwards, so the floor needs this final
    check. Each step changes one part to a nearby standard value (a few percent without snapping) and takes
    the one with the lowest response cost [dB] plus remaining shortfall. Nothing changes if the floor is met.
    """
    floor = float(min_impedance_ohm)
    freqs = np.geomspace(20.0, 20000.0, 512)

    def _measure() -> tuple[float, float]:
        z = simulate_project(project, freqs=freqs, residual_only=True, need_group_delay=False).total_impedance_ohm
        short = np.maximum(0.0, floor - z)
        return float(np.min(z)), float(np.max(short) + np.mean(short))

    def _neighbours(attr: str, value: float, lo: float, hi: float) -> list[float]:
        snapped = snap_series in {"E12", "E24"}
        if value <= 0.0:  # only the series resistor may be absent and still be added
            return [1.0, 2.2, 4.7]
        if snapped:
            out = [step_e_series(value, k, snap_series) for k in (-3, -2, -1, 1, 2, 3)]
        else:
            out = [value * (1.0 + k) for k in (-0.2, -0.05, -0.01, 0.01, 0.05, 0.2)]
        return [v for v in out if lo <= v <= hi]

    min_z, shortfall = _measure()
    for _ in range(max_steps):
        if shortfall <= 0.0:
            break
        _check_cancel(cancel_event)
        best = None
        for ch in project.channels:
            if not ch.enabled or not ch.crossover.enabled:
                continue
            xo = ch.crossover
            for attr, group, lo, hi in _FLOOR_REPAIR_PARTS:
                value = getattr(xo, attr)
                if group not in allowed or value is None or (value <= 0.0 and attr != "series_r_ohm"):
                    continue
                for candidate in _neighbours(attr, float(value), lo, hi):
                    setattr(xo, attr, candidate)
                    cand_z, cand_short = _measure()
                    if cand_short < shortfall - 1e-9:
                        score = response_cost(project) + 4.0 * cand_short
                        if best is None or score < best[0]:
                            best = (score, xo, attr, candidate, cand_z, cand_short)
                setattr(xo, attr, value)
        if best is None:
            break
        _, xo, attr, candidate, min_z, shortfall = best
        setattr(xo, attr, candidate)
    return min_z


def impedance_floor_note(min_z_ohm: float, floor_ohm: float) -> str:
    """Status text: the achieved minimum |Z|, with a warning when the floor could not be reached."""
    if min_z_ohm < float(floor_ohm):
        return f"⚠ 最小|Z| {min_z_ohm:.2f} Ω は下限 {float(floor_ohm):.1f} Ω に届きません"
    return f"最小|Z| {min_z_ohm:.1f} Ω"


def build_passive_regularization_residual(
    project: IEMProject,
    sim_res,
    freqs: np.ndarray,
    init_mid_spl_db: float,
    max_sens_drop_db: float = 14.0,
) -> np.ndarray:
    """Discourage excessive global sensitivity loss and gratuitous >200 Ω resistors."""
    m = (freqs >= 200.0) & (freqs <= 4000.0)
    if not np.any(m):
        m = np.ones_like(freqs, dtype=bool)
    cur_mid_spl = float(np.mean(sim_res.total_spl_db[m]))
    sens_pen = 1.5 * max(0.0, (float(init_mid_spl_db) - cur_mid_spl) - float(max_sens_drop_db))
    vals = [sens_pen]
    for ch in project.channels:
        if ch.enabled and ch.crossover.enabled:
            r_val = float(ch.crossover.series_r_ohm)
            vals.append(0.35 * float(np.log10(r_val / 200.0)) if r_val > 200.0 else 0.0)
    return np.asarray(vals, dtype=float)


def _align_sim_to_ref_global(
    freqs: np.ndarray,
    sim_db: np.ndarray,
    ref_db: np.ndarray,
) -> np.ndarray:
    """Shift `sim_db` by a single global scalar offset (mean over 200 Hz–4 kHz) to match `ref_db`.

    Lets passive series resistors attenuate individual drivers without penalizing overall sensitivity.
    """
    m = (freqs >= 200.0) & (freqs <= 4000.0)
    if not np.any(m):
        m = np.ones_like(freqs, dtype=bool)
    offset = float(np.mean(ref_db[m]) - np.mean(sim_db[m]))
    return sim_db + offset


def _optimize_polarities_for_ref(
    project: IEMProject,
    freqs: np.ndarray,
    ref_aligned: np.ndarray,
    ref_peaks: list[dict],
    high_freq_focus: bool = True,
    phase_coherence_focus: bool = False,
    min_impedance_ohm: float = 6.0,
    cancel_event: Optional[threading.Event] = None,
) -> str:
    """Exhaustively test all 2^(N-1) channel polarities (up to 5 channels) and apply the best."""
    import itertools

    active_idx = [i for i, ch in enumerate(project.channels) if ch.enabled][:5]
    if len(active_idx) < 2:
        return _polarity_label(project)

    best_combo = tuple(project.channels[i].invert_polarity for i in active_idx)
    best_cost = float("inf")
    # Keep first channel polarity fixed to avoid global phase flip redundancy
    for tail in itertools.product((False, True), repeat=len(active_idx) - 1):
        _check_cancel(cancel_event)
        combo = (False,) + tail
        for ch_i, inv in zip(active_idx, combo):
            project.channels[ch_i].invert_polarity = inv
        sim = simulate_project(project, freqs=freqs, residual_only=True, need_group_delay=phase_coherence_focus)
        sim_aligned = _align_sim_to_ref_global(freqs, sim.total_spl_db, ref_aligned)
        res = build_hf_peak_aware_residuals(freqs, sim_aligned, ref_aligned, ref_peaks, high_freq_focus=high_freq_focus)
        if phase_coherence_focus:
            p_vec = build_phase_coherence_residuals(sim, weight=1.0)
            if p_vec.size > 0:
                res = np.concatenate([res, p_vec])
        z_vec = build_impedance_floor_residual(sim, min_impedance_ohm=min_impedance_ohm)
        if z_vec.size > 0:
            res = np.concatenate([res, z_vec])
        cost = float(np.dot(res, res))
        if cost < best_cost:
            best_cost = cost
            best_combo = combo

    for ch_i, inv in zip(active_idx, best_combo):
        project.channels[ch_i].invert_polarity = inv
    return _polarity_label(project)


def _upgrade_crossover_topology(project: IEMProject, allowed: frozenset[str] = ALL_CIRCUIT_COMPONENTS) -> None:
    """Activate 2nd-order shunt crossover branches where beneficial for steeper slope control."""
    for ch in project.channels:
        if not ch.enabled or not ch.crossover.enabled:
            continue
        xo = ch.crossover
        has_l = xo.series_l_mh is not None and xo.series_l_mh > 0
        has_c = xo.series_c_uf is not None and xo.series_c_uf > 0
        if has_l and not has_c and "C" in allowed and (xo.shunt_c_uf is None or xo.shunt_c_uf <= 0):
            xo.shunt_c_uf = 4.7
        elif has_c and not has_l and "L" in allowed and (xo.shunt_l_mh is None or xo.shunt_l_mh <= 0):
            xo.shunt_l_mh = 0.68
        elif has_c and has_l and "R" in allowed and (xo.shunt_r_ohm is None or xo.shunt_r_ohm <= 0):
            xo.shunt_r_ohm = 47.0
        elif not has_l and not has_c and xo.series_r_ohm > 0 and "C" in allowed and (xo.shunt_c_uf is None or xo.shunt_c_uf <= 0):
            xo.shunt_c_uf = 4.7


def _maybe_add_hf_notch(
    project: IEMProject,
    freqs: np.ndarray,
    sim_res,
    ref_aligned: np.ndarray,
    allow_r: bool = True,
) -> bool:
    """Insert a series RLC notch trap on the dominant channel if a >+2.5 dB peak remains above 2 kHz."""
    hf_mask = (freqs >= 2000.0) & (freqs <= 15000.0)
    if not np.any(hf_mask):
        return False
    diff = sim_res.total_spl_db - ref_aligned
    hf_idx = np.nonzero(hf_mask)[0]
    best_loc = int(hf_idx[int(np.argmax(diff[hf_idx]))])
    excess_db = float(diff[best_loc])
    if excess_db <= 2.5:
        return False

    f_pk = float(freqs[best_loc])
    # Pick dominant enabled channel at f_pk that does not already have a notch
    best_ch = None
    best_spl = -1e9
    for ch in project.channels:
        if not ch.enabled or not ch.crossover.enabled:
            continue
        if ch.crossover.notch_l_mh and ch.crossover.notch_c_uf:
            continue
        ch_curve = sim_res.channel_spl_db.get(ch.id)
        if ch_curve is not None and float(ch_curve[best_loc]) > best_spl:
            best_spl = float(ch_curve[best_loc])
            best_ch = ch
    if best_ch is None:
        return False

    l_mh = 1.0
    c_uf = (1.0 / (((2.0 * np.pi * f_pk) ** 2) * (l_mh * 1e-3))) * 1e6
    c_uf = float(np.clip(c_uf, 0.02, 20.0))
    best_ch.crossover.notch_l_mh = l_mh
    best_ch.crossover.notch_c_uf = c_uf
    best_ch.crossover.notch_r_ohm = 15.0 if allow_r else None
    return True


def _format_recipe(
    proj: IEMProject,
    match_score: float,
    init_rmse: float,
    final_rmse: float,
    hf_metrics: Optional[dict] = None,
    band_rmse: Optional[dict[str, float]] = None,
    polarities_label: str = "",
    arch_comparison: Optional[list[dict]] = None,
    allowed_components: Optional[frozenset[str]] = None,
    phase_metrics=None,
) -> str:
    lines = [
        f"Match Score: {match_score:.1f} / 100   |   RMSE: {init_rmse:.2f} dB → {final_rmse:.2f} dB",
    ]
    if phase_metrics is not None:
        lines.append(
            f"位相整合スコア: {phase_metrics.score_100:.1f} / 100 "
            f"(最大キャンセル {phase_metrics.max_cancel_db:.1f} dB / 群遅延偏差 {phase_metrics.gd_std_ms:.2f} ms)"
        )
    if band_rmse:
        b_txt = "  |  ".join(f"{k}: {v:.2f}dB" for k, v in band_rmse.items())
        lines.append(f"帯域別 RMSE: {b_txt}")
    if polarities_label:
        lines.append(f"極性 (Polarities): [{polarities_label}]")
    if allowed_components is not None:
        comp_labels = [
            lbl for code, lbl in (("R", "R"), ("C", "C"), ("L", "L"), ("NOTCH", "Notch"))
            if code in allowed_components
        ]
        lines.append(f"使用可能素子: {' / '.join(comp_labels) if comp_labels else 'なし (直結)'}")
    if arch_comparison:
        lines.append("")
        lines.append("構成探索比較:")
        for row in arch_comparison:
            mark = "★" if row.get("selected") else " "
            lines.append(f" {mark} {row['name']}: RMSE {row['rmse_db']:.2f} dB (HF {row['hf_rmse_db']:.2f} dB)")
    lines.append("")
    for ch in proj.channels:
        if not ch.enabled:
            continue
        xo = ch.crossover
        parts: list[str] = []
        if xo.enabled:
            if xo.series_r_ohm > 0:
                parts.append(f"Rs {xo.series_r_ohm:.3g}Ω")
            if xo.series_c_uf:
                parts.append(f"Cs {xo.series_c_uf:.3g}µF")
            if xo.series_l_mh:
                parts.append(f"Ls {xo.series_l_mh:.3g}mH")
            if xo.shunt_r_ohm:
                parts.append(f"Rp {xo.shunt_r_ohm:.3g}Ω")
            if xo.shunt_c_uf:
                parts.append(f"Cp {xo.shunt_c_uf:.3g}µF")
            if xo.shunt_l_mh:
                parts.append(f"Lp {xo.shunt_l_mh:.3g}mH")
            if xo.notch_l_mh and xo.notch_c_uf:
                rn_txt = f"Rn {xo.notch_r_ohm:.3g}Ω, " if xo.notch_r_ohm else ""
                parts.append(f"Notch({rn_txt}Ln {xo.notch_l_mh:.3g}mH, Cn {xo.notch_c_uf:.3g}µF)")
        bore_txt = (
            f"{ch.acoustic.tubes[0].length_mm:.1f}mm × Ø{ch.acoustic.tubes[0].inner_diameter_mm:.2f}mm"
            if ch.acoustic.tubes
            else "direct"
        )
        damper_txt = (
            f"{ch.acoustic.damper_name} ({ch.acoustic.damper_resistance_ohm:.0f}Ωa @{ch.acoustic.damper_position_ratio:.2f})"
            if ch.acoustic.damper_resistance_ohm > 0
            else "None"
        )
        pol_txt = "[-]" if ch.invert_polarity else "[+]"
        lines.append(
            f"• {ch.label} {pol_txt} [{ch.gain_offset_db:+.1f} dB]: {', '.join(parts) or 'Direct'} | "
            f"Bore {bore_txt} | Damper {damper_txt}"
        )
    if hf_metrics is not None:
        lines.append("")
        lines.append(
            f">2kHz ピーク一致診断: HF RMSE {hf_metrics['hf_rmse_db']:.2f} dB "
            f"(最大誤差 {hf_metrics['max_hf_err_db']:.1f} dB)"
        )
        for p in hf_metrics.get("peak_pairs", []):
            lines.append(
                f"  - 参照 {p['ref_hz']/1000:.2f}kHz ({p['ref_db']:.1f}dB) → "
                f"再現 {p['sim_hz']/1000:.2f}kHz ({p['freq_err_pct']:+.1f}%) / "
                f"高さ差 {p['height_err_db']:+.1f}dB"
            )
    return "\n".join(lines)


def _collect_decision_specs(
    proj: IEMProject,
    optimize_bores: bool,
    optimize_dampers: bool,
    include_notch: bool = True,
    continuous_only: bool = False,
    optimize_bore_length: Optional[bool] = None,
    optimize_bore_diameter: Optional[bool] = None,
    allowed_components: Optional[frozenset[str]] = None,
    allow_virtual_gain: bool = False,
    bore_diameter_max_mm: Optional[dict[str, float]] = None,
) -> tuple[list[tuple[int, str, object, float, float]], list[float], list[float], list[float]]:
    specs: list[tuple[int, str, object, float, float]] = []
    x0: list[float] = []
    lb: list[float] = []
    ub: list[float] = []

    def _add_log(ch_idx: int, attr: str, val: float, lo: float, hi: float) -> None:
        clamped = min(max(float(val), lo), hi)
        specs.append((ch_idx, attr, "log", lo, hi))
        x0.append(float(np.log10(clamped)))
        lb.append(float(np.log10(lo)))
        ub.append(float(np.log10(hi)))

    def _add_shifted_log(ch_idx: int, attr: str, val: float, lo: float, hi: float, shift: float) -> None:
        clamped = min(max(float(val), lo), hi)
        specs.append((ch_idx, attr, float(shift), lo, hi))
        x0.append(float(np.log10(clamped + shift)))
        lb.append(float(np.log10(lo + shift)))
        ub.append(float(np.log10(hi + shift)))

    def _add_lin(ch_idx: int, attr: str, val: float, lo: float, hi: float) -> None:
        clamped = min(max(float(val), lo), hi)
        specs.append((ch_idx, attr, "lin", lo, hi))
        x0.append(clamped)
        lb.append(lo)
        ub.append(hi)

    eff_opt_len = optimize_bores if optimize_bore_length is None else optimize_bore_length
    eff_opt_dia = optimize_bores if optimize_bore_diameter is None else optimize_bore_diameter
    allowed = ALL_CIRCUIT_COMPONENTS if allowed_components is None else allowed_components

    n_enabled = sum(1 for c in proj.channels if c.enabled)
    r_max = 150.0 if n_enabled <= 1 else 1200.0

    for idx, ch in enumerate(proj.channels):
        if not ch.enabled:
            continue
        if allow_virtual_gain:
            _add_lin(idx, "gain_offset_db", ch.gain_offset_db, -40.0, 15.0)
        if not continuous_only:
            xo = ch.crossover
            if xo.enabled:
                if "R" in allowed:
                    _add_shifted_log(idx, "series_r_ohm", xo.series_r_ohm, 0.0, r_max, shift=0.5)
                if "C" in allowed and xo.series_c_uf is not None and xo.series_c_uf > 0:
                    _add_log(idx, "series_c_uf", xo.series_c_uf, 0.1, 100.0)
                if "L" in allowed and xo.series_l_mh is not None and xo.series_l_mh > 0:
                    _add_log(idx, "series_l_mh", xo.series_l_mh, 0.05, 15.0)
                if "R" in allowed and xo.shunt_r_ohm is not None and xo.shunt_r_ohm > 0:
                    _add_log(idx, "shunt_r_ohm", xo.shunt_r_ohm, 1.0, 220.0)
                if "C" in allowed and xo.shunt_c_uf is not None and xo.shunt_c_uf > 0:
                    _add_log(idx, "shunt_c_uf", xo.shunt_c_uf, 0.1, 100.0)
                if "L" in allowed and xo.shunt_l_mh is not None and xo.shunt_l_mh > 0:
                    _add_log(idx, "shunt_l_mh", xo.shunt_l_mh, 0.05, 15.0)
                if include_notch and ("NOTCH" in allowed) and ("L" in allowed) and ("C" in allowed) and xo.notch_l_mh and xo.notch_c_uf:
                    if "R" in allowed and xo.notch_r_ohm is not None and xo.notch_r_ohm > 0:
                        _add_log(idx, "notch_r_ohm", xo.notch_r_ohm, 1.0, 120.0)
                    _add_log(idx, "notch_l_mh", xo.notch_l_mh, 0.05, 10.0)
                    _add_log(idx, "notch_c_uf", xo.notch_c_uf, 0.02, 20.0)
        if (eff_opt_len or eff_opt_dia) and ch.acoustic.tubes:
            if eff_opt_len:
                _add_lin(idx, "bore_length_mm", ch.acoustic.tubes[0].length_mm, 3.0, 22.0)
            if eff_opt_dia and not continuous_only:
                d_max = float(bore_diameter_max_mm.get(ch.id, 3.0)) if bore_diameter_max_mm else 3.0
                d_max = max(d_max, 0.85)
                _add_lin(idx, "bore_diameter_mm", ch.acoustic.tubes[0].inner_diameter_mm, 0.8, d_max)
        if optimize_dampers:
            if not continuous_only:
                start_r = max(float(ch.acoustic.damper_resistance_ohm), 0.0)
                _add_shifted_log(idx, "damper_resistance_ohm", start_r, 0.0, 4700.0, shift=50.0)
            if (eff_opt_len or eff_opt_dia) and ch.acoustic.tubes:
                _add_lin(idx, "damper_position_ratio", ch.acoustic.damper_position_ratio, 0.15, 0.85)
    return specs, x0, lb, ub


def _apply_decision_vec(vec: np.ndarray, specs: list[tuple[int, str, object, float, float]], proj: IEMProject) -> None:
    for val, (ch_idx, attr, mode, lo, hi) in zip(vec, specs):
        if mode == "log":
            rv = float(10.0**val)
        elif mode == "lin":
            rv = float(val)
        else:
            rv = float(10.0**val) - float(mode)
        rv = min(max(rv, float(lo)), float(hi))
        ch = proj.channels[ch_idx]
        if attr == "gain_offset_db":
            ch.gain_offset_db = rv
        elif attr == "bore_length_mm":
            ch.acoustic.tubes[0].length_mm = rv
        elif attr == "bore_diameter_mm":
            ch.acoustic.tubes[0].inner_diameter_mm = rv
        elif attr == "damper_position_ratio":
            ch.acoustic.damper_position_ratio = rv
        elif attr == "damper_resistance_ohm":
            if rv <= 1.0:
                ch.acoustic.damper_resistance_ohm = 0.0
                ch.acoustic.damper_name = "None"
            else:
                ch.acoustic.damper_resistance_ohm = rv
                ch.acoustic.damper_name = "Custom"
        else:
            setattr(ch.crossover, attr, rv)


def replicate_iem_from_fr(
    project: IEMProject,
    ref_freqs: np.ndarray,
    ref_db: np.ndarray,
    optimize_bores: bool = True,
    optimize_dampers: bool = True,
    snap_series: Optional[str] = "E12",
    snap_dampers: bool = True,
    max_nfev: int = 120,
    high_freq_focus: bool = True,
    phase_coherence_focus: bool = False,
    comprehensive: bool = True,
    search_architectures: bool = False,
    parallel: bool = True,
    optimize_bore_length: Optional[bool] = None,
    optimize_bore_diameter: Optional[bool] = None,
    allowed_components: Optional[Iterable[str]] = None,
    allow_virtual_gain: bool = False,
    min_impedance_ohm: float = 6.0,
    bore_diameter_max_mm: Optional[dict[str, float]] = None,
    progress_cb: Optional[Callable[[str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> ReplicationResult:
    """Reverse-engineer crossover RLC (incl. 2nd-order & notch), polarity, bores, and dampers."""
    from concurrent.futures import ThreadPoolExecutor

    from scipy.optimize import least_squares

    def _emit(msg: str) -> None:
        if progress_cb is not None:
            progress_cb(msg)

    _check_cancel(cancel_event)
    eff_opt_len = optimize_bores if optimize_bore_length is None else optimize_bore_length
    eff_opt_dia = optimize_bores if optimize_bore_diameter is None else optimize_bore_diameter
    allowed = _normalize_allowed_components(allowed_components)

    freqs = np.geomspace(40.0, 16000.0, 200)
    opt_freqs = np.geomspace(40.0, 16000.0, 140)
    rf = np.asarray(ref_freqs, dtype=float)
    rd = np.asarray(ref_db, dtype=float)
    order = np.argsort(rf)
    rf, rd = rf[order], rd[order]
    ref_interp = np.interp(np.log10(freqs), np.log10(rf), rd)

    base_proj = project.model_copy(deep=True)
    init_res = simulate_project(base_proj, freqs=freqs)
    idx_1k = int(np.argmin(np.abs(freqs - 1000.0)))
    level_shift = float(init_res.total_spl_db[idx_1k] - ref_interp[idx_1k])
    ref_aligned = ref_interp + level_shift
    ref_peaks = detect_high_freq_peaks(freqs, ref_aligned, f_min=2000.0, f_max=16000.0)
    opt_ref_aligned = np.interp(np.log10(opt_freqs), np.log10(freqs), ref_aligned)
    opt_ref_peaks = detect_high_freq_peaks(opt_freqs, opt_ref_aligned, f_min=2000.0, f_max=16000.0)
    init_err = init_res.total_spl_db - ref_aligned
    initial_rmse = float(np.sqrt(np.mean(init_err * init_err)))
    m_mid_init = (freqs >= 200.0) & (freqs <= 4000.0)
    init_mid_spl_db = float(np.mean(init_res.total_spl_db[m_mid_init])) if np.any(m_mid_init) else float(np.mean(init_res.total_spl_db))

    total_nfev = 0
    arch_comparison: list[dict] = []
    work = base_proj
    if not allow_virtual_gain:
        for ch in work.channels:
            if ch.enabled:
                ch.gain_offset_db = 0.0
    _enforce_allowed_components(work, allowed)

    # Stage 0: Optional parallel architecture screening across current project + top 3 recommended presets
    if search_architectures:
        _check_cancel(cancel_event)
        _emit("Stage 0: ドライバ構成を並列探索中...")
        coarse_f = np.geomspace(40.0, 16000.0, 120)
        coarse_ref = np.interp(np.log10(coarse_f), np.log10(freqs), ref_aligned)
        coarse_pks = detect_high_freq_peaks(coarse_f, coarse_ref, f_min=2000.0, f_max=16000.0)
        cands: list[tuple[str, IEMProject]] = [(f"現在 ({base_proj.name})", base_proj.model_copy(deep=True))]
        for rec in recommend_driver_architecture(rf, rd):
            cands.append((rec["preset_name"], rec["project"]))

        def _eval_arch(item: tuple[str, IEMProject]) -> tuple[str, IEMProject, float, float, float, int]:
            _check_cancel(cancel_event)
            cname, cproj = item
            if not allow_virtual_gain:
                for ch in cproj.channels:
                    if ch.enabled:
                        ch.gain_offset_db = 0.0
            _enforce_allowed_components(cproj, allowed)
            nfev_loc = 0
            c_specs, c_x0, c_lb, c_ub = _collect_decision_specs(
                cproj,
                optimize_bores,
                optimize_dampers,
                include_notch=False,
                optimize_bore_length=eff_opt_len,
                optimize_bore_diameter=eff_opt_dia,
                allowed_components=allowed,
                allow_virtual_gain=allow_virtual_gain,
                bore_diameter_max_mm=bore_diameter_max_mm,
            )
            if c_x0:
                def _c_res(vec):
                    _check_cancel(cancel_event)
                    _apply_decision_vec(vec, c_specs, cproj)
                    rr = simulate_project(cproj, freqs=coarse_f, residual_only=True, need_group_delay=phase_coherence_focus)
                    rr_al = _align_sim_to_ref_global(coarse_f, rr.total_spl_db, coarse_ref)
                    rv = build_hf_peak_aware_residuals(coarse_f, rr_al, coarse_ref, coarse_pks, high_freq_focus=high_freq_focus)
                    if phase_coherence_focus:
                        pv = build_phase_coherence_residuals(rr, weight=1.0)
                        if pv.size > 0:
                            rv = np.concatenate([rv, pv])
                    zv = build_impedance_floor_residual(rr, min_impedance_ohm=min_impedance_ohm)
                    if zv.size > 0:
                        rv = np.concatenate([rv, zv])
                    return rv
                c_sol = least_squares(
                    _c_res,
                    np.asarray(c_x0, dtype=float),
                    bounds=(np.asarray(c_lb, dtype=float), np.asarray(c_ub, dtype=float)),
                    method="trf",
                    x_scale="jac",
                    ftol=3e-4,
                    xtol=3e-4,
                    gtol=3e-4,
                    max_nfev=25,
                )
                _apply_decision_vec(c_sol.x, c_specs, cproj)
                nfev_loc = int(c_sol.nfev)
            cr = simulate_project(cproj, freqs=coarse_f)
            cr_al = _align_sim_to_ref_global(coarse_f, cr.total_spl_db, coarse_ref)
            c_err = cr_al - coarse_ref
            c_rmse = float(np.sqrt(np.mean(c_err * c_err)))
            c_hf = compute_peak_alignment_metrics(coarse_f, cr_al, coarse_ref)["hf_rmse_db"]
            z_pen = max(0.0, float(min_impedance_ohm) - cr.min_impedance_ohm) * 1.5
            cost = c_rmse + (0.6 * c_hf if high_freq_focus else 0.0) + z_pen
            return cname, cproj, c_rmse, c_hf, cost, nfev_loc

        if parallel and len(cands) >= 2:
            with ThreadPoolExecutor(max_workers=min(4, len(cands))) as ex:
                arch_results = list(ex.map(_eval_arch, cands))
        else:
            arch_results = [_eval_arch(it) for it in cands]

        best_arch_cost = float("inf")
        best_arch_idx = 0
        for ci, (cname, cproj, c_rmse, c_hf, cost, nfev_loc) in enumerate(arch_results):
            total_nfev += nfev_loc
            arch_comparison.append({"name": cname, "rmse_db": c_rmse, "hf_rmse_db": c_hf, "selected": False})
            if cost < best_arch_cost:
                best_arch_cost = cost
                best_arch_idx = ci
                work = cproj
        arch_comparison[best_arch_idx]["selected"] = True

    # Stage 1: Snapshot original topology as safe baseline, then try 2nd-order upgrade + polarity sweep
    _check_cancel(cancel_event)
    orig_candidate = work.model_copy(deep=True)
    if comprehensive:
        _emit("Stage 1: 極性・2次フィルタ構成を評価中...")
        _upgrade_crossover_topology(work, allowed=allowed)
        pol_label = _optimize_polarities_for_ref(
            work,
            freqs,
            ref_aligned,
            ref_peaks,
            high_freq_focus=high_freq_focus,
            phase_coherence_focus=phase_coherence_focus,
            min_impedance_ohm=min_impedance_ohm,
            cancel_event=cancel_event,
        )
    else:
        pol_label = _polarity_label(work)

    # Stage 2: Joint continuous least-squares optimization (keep better of original vs upgraded topology)
    def _eval_weighted_cost(proj: IEMProject) -> float:
        r = simulate_project(proj, freqs=opt_freqs, residual_only=True, need_group_delay=phase_coherence_focus)
        r_al = _align_sim_to_ref_global(opt_freqs, r.total_spl_db, opt_ref_aligned)
        res = build_hf_peak_aware_residuals(opt_freqs, r_al, opt_ref_aligned, opt_ref_peaks, high_freq_focus=high_freq_focus)
        if phase_coherence_focus:
            pv = build_phase_coherence_residuals(r, weight=1.0)
            if pv.size > 0:
                res = np.concatenate([res, pv])
        zv = build_impedance_floor_residual(r, min_impedance_ohm=min_impedance_ohm)
        if zv.size > 0:
            res = np.concatenate([res, zv])
        if not allow_virtual_gain:
            res = np.concatenate([res, build_passive_regularization_residual(proj, r, opt_freqs, init_mid_spl_db)])
        return float(0.5 * np.dot(res, res))

    specs, x0, lb, ub = _collect_decision_specs(
        work,
        optimize_bores,
        optimize_dampers,
        include_notch=True,
        optimize_bore_length=eff_opt_len,
        optimize_bore_diameter=eff_opt_dia,
        allowed_components=allowed,
        allow_virtual_gain=allow_virtual_gain,
        bore_diameter_max_mm=bore_diameter_max_mm,
    )
    if not x0:
        init_metrics = compute_peak_alignment_metrics(freqs, init_res.total_spl_db, ref_aligned)
        band_rmse = _compute_band_rmse(freqs, init_res.total_spl_db, ref_aligned)
        score = max(0.0, min(100.0, 100.0 - initial_rmse * 10.0))
        return ReplicationResult(
            replicated_project=work,
            reference_freqs=freqs,
            reference_db_aligned=ref_aligned,
            initial_rmse_db=initial_rmse,
            final_rmse_db=initial_rmse,
            match_score_100=score,
            iterations=total_nfev,
            recipe_summary=_format_recipe(
                work, score, initial_rmse, initial_rmse, init_metrics, band_rmse, pol_label, arch_comparison, allowed_components=allowed
            ),
            hf_rmse_db=float(init_metrics["hf_rmse_db"]),
            peak_report=list(init_metrics["peak_pairs"]),
            band_rmse_db=band_rmse,
            polarities_label=pol_label,
            architecture_comparison=arch_comparison,
        )

    def _fit_project_branch(proj_branch: IEMProject, start_vec: Optional[np.ndarray] = None, nfev_lim: int = max_nfev):
        b_specs, b_x0, b_lb, b_ub = _collect_decision_specs(
            proj_branch,
            optimize_bores,
            optimize_dampers,
            include_notch=True,
            optimize_bore_length=eff_opt_len,
            optimize_bore_diameter=eff_opt_dia,
            allowed_components=allowed,
            allow_virtual_gain=allow_virtual_gain,
            bore_diameter_max_mm=bore_diameter_max_mm,
        )
        if not b_x0:
            return proj_branch, b_specs, np.zeros(0), np.zeros(0), np.zeros(0), float("inf"), 0
        lb_a = np.asarray(b_lb, dtype=float)
        ub_a = np.asarray(b_ub, dtype=float)
        x0_a = np.asarray(b_x0 if start_vec is None else start_vec, dtype=float)
        x0_a = np.clip(x0_a, lb_a, ub_a)

        def _b_res(vec: np.ndarray) -> np.ndarray:
            _check_cancel(cancel_event)
            _apply_decision_vec(vec, b_specs, proj_branch)
            r = simulate_project(proj_branch, freqs=opt_freqs, residual_only=True, need_group_delay=phase_coherence_focus)
            r_al = _align_sim_to_ref_global(opt_freqs, r.total_spl_db, opt_ref_aligned)
            rv = build_hf_peak_aware_residuals(opt_freqs, r_al, opt_ref_aligned, opt_ref_peaks, high_freq_focus=high_freq_focus)
            if phase_coherence_focus:
                pv = build_phase_coherence_residuals(r, weight=1.0)
                if pv.size > 0:
                    rv = np.concatenate([rv, pv])
            zv = build_impedance_floor_residual(r, min_impedance_ohm=min_impedance_ohm)
            if zv.size > 0:
                rv = np.concatenate([rv, zv])
            if not allow_virtual_gain:
                rv = np.concatenate([rv, build_passive_regularization_residual(proj_branch, r, opt_freqs, init_mid_spl_db)])
            return rv

        b_sol = least_squares(
            _b_res,
            x0=x0_a,
            bounds=(lb_a, ub_a),
            method="trf",
            x_scale="jac",
            ftol=1e-4,
            xtol=1e-4,
            gtol=1e-4,
            max_nfev=nfev_lim,
        )
        _apply_decision_vec(b_sol.x, b_specs, proj_branch)
        return proj_branch, b_specs, b_sol.x.copy(), lb_a, ub_a, float(b_sol.cost), int(b_sol.nfev)

    _check_cancel(cancel_event)
    if comprehensive:
        _emit("Stage 2: トポロジー比較・並列最適化中...")
        if parallel:
            with ThreadPoolExecutor(max_workers=2) as ex:
                fut_upg = ex.submit(_fit_project_branch, work, None, max_nfev)
                fut_orig = ex.submit(_fit_project_branch, orig_candidate, None, max_nfev)
                upg_res = fut_upg.result()
                orig_res = fut_orig.result()
        else:
            upg_res = _fit_project_branch(work, None, max_nfev)
            orig_res = _fit_project_branch(orig_candidate, None, max_nfev)

        total_nfev += upg_res[6] + orig_res[6]
        if orig_res[5] < upg_res[5]:
            work, specs, best_x, lb_arr, ub_arr, best_cost, _ = orig_res
            pol_label = _polarity_label(work)
        else:
            work, specs, best_x, lb_arr, ub_arr, best_cost, _ = upg_res

        # Parallel deterministic perturbed multi-start restarts (fewer restarts if already well-fitted)
        _check_cancel(cancel_event)
        _emit("Stage 2: 多点リスタートで局所解を回避中...")
        span = ub_arr - lb_arr
        rng = np.random.default_rng(42)
        est_rmse = float(np.sqrt(2.0 * best_cost / max(opt_freqs.size, 1)))
        n_restarts = 1 if est_rmse < 0.75 else 2
        restart_nfev = max(min(max_nfev // 3, 28), 16) if est_rmse < 0.75 else max(min(max_nfev // 2, 40), 20)
        pert_starts = [
            np.clip(best_x + rng.normal(0.0, 0.10, size=best_x.shape) * span, lb_arr, ub_arr)
            for _ in range(n_restarts)
        ]
        if parallel:
            with ThreadPoolExecutor(max_workers=2) as ex:
                futs = [ex.submit(_fit_project_branch, work.model_copy(deep=True), ps, restart_nfev) for ps in pert_starts]
                r_results = [f.result() for f in futs]
        else:
            r_results = [_fit_project_branch(work.model_copy(deep=True), ps, restart_nfev) for ps in pert_starts]
        for r_proj, r_specs, r_x, r_lb, r_ub, r_cost, r_nfev in r_results:
            total_nfev += r_nfev
            if r_cost < best_cost:
                work, specs, best_x, lb_arr, ub_arr, best_cost = r_proj, r_specs, r_x, r_lb, r_ub, r_cost
    else:
        work, specs, best_x, lb_arr, ub_arr, best_cost, n_used = _fit_project_branch(work, None, max_nfev)
        total_nfev += n_used

    # Stage 3: Re-check polarity & optionally insert a targeted >2 kHz RLC notch trap (keep only if strictly better)
    _check_cancel(cancel_event)
    if comprehensive:
        _emit("Stage 3: 極性再確認・高域ノッチ検証中...")
        pol_backup = work.model_copy(deep=True)
        cand_pol = _optimize_polarities_for_ref(
            pol_backup,
            freqs,
            ref_aligned,
            ref_peaks,
            high_freq_focus=high_freq_focus,
            phase_coherence_focus=phase_coherence_focus,
            min_impedance_ohm=min_impedance_ohm,
            cancel_event=cancel_event,
        )
        cand_cost = _eval_weighted_cost(pol_backup)
        if cand_cost < best_cost:
            work = pol_backup
            pol_label = cand_pol
            best_cost = cand_cost

        if "NOTCH" in allowed and "L" in allowed and "C" in allowed:
            notch_backup = work.model_copy(deep=True)
            mid_res = simulate_project(notch_backup, freqs=freqs)
            if _maybe_add_hf_notch(notch_backup, freqs, mid_res, ref_aligned, allow_r=("R" in allowed)):
                n_specs, n_x0, n_lb, n_ub = _collect_decision_specs(
                    notch_backup,
                    optimize_bores,
                    optimize_dampers,
                    include_notch=True,
                    optimize_bore_length=eff_opt_len,
                    optimize_bore_diameter=eff_opt_dia,
                    allowed_components=allowed,
                    allow_virtual_gain=allow_virtual_gain,
                    bore_diameter_max_mm=bore_diameter_max_mm,
                )
                def _n_res(vec):
                    _check_cancel(cancel_event)
                    _apply_decision_vec(vec, n_specs, notch_backup)
                    r = simulate_project(notch_backup, freqs=opt_freqs, residual_only=True, need_group_delay=phase_coherence_focus)
                    r_al = _align_sim_to_ref_global(opt_freqs, r.total_spl_db, opt_ref_aligned)
                    rv = build_hf_peak_aware_residuals(opt_freqs, r_al, opt_ref_aligned, opt_ref_peaks, high_freq_focus=high_freq_focus)
                    if phase_coherence_focus:
                        pv = build_phase_coherence_residuals(r, weight=1.0)
                        if pv.size > 0:
                            rv = np.concatenate([rv, pv])
                    zv = build_impedance_floor_residual(r, min_impedance_ohm=min_impedance_ohm)
                    if zv.size > 0:
                        rv = np.concatenate([rv, zv])
                    if not allow_virtual_gain:
                        rv = np.concatenate([rv, build_passive_regularization_residual(notch_backup, r, opt_freqs, init_mid_spl_db)])
                    return rv
                n_sol = least_squares(
                    _n_res,
                    x0=np.asarray(n_x0, dtype=float),
                    bounds=(np.asarray(n_lb, dtype=float), np.asarray(n_ub, dtype=float)),
                    method="trf",
                    x_scale="jac",
                    ftol=1e-4,
                    xtol=1e-4,
                    gtol=1e-4,
                    max_nfev=max(min(max_nfev // 2, 45), 25),
                )
                _apply_decision_vec(n_sol.x, n_specs, notch_backup)
                total_nfev += int(n_sol.nfev)
                if float(n_sol.cost) < best_cost:
                    best_cost = float(n_sol.cost)
                    work = notch_backup

    # Stage 4: Snap discrete passive RLC parts & Knowles dampers + round physical bore dimensions
    _check_cancel(cancel_event)
    _emit("Stage 4: 標準値スナップ・仕上げ調整中...")
    if snap_series in {"E12", "E24"}:
        for ch in work.channels:
            if not ch.enabled or not ch.crossover.enabled:
                continue
            xo = ch.crossover
            if xo.series_r_ohm > 0:
                xo.series_r_ohm = 0.0 if xo.series_r_ohm < 0.35 else snap_to_e_series(xo.series_r_ohm, snap_series)
            for attr in ("series_c_uf", "series_l_mh", "shunt_r_ohm", "shunt_c_uf", "shunt_l_mh", "notch_r_ohm", "notch_l_mh", "notch_c_uf"):
                v = getattr(xo, attr)
                if v is not None and v > 0:
                    setattr(xo, attr, snap_to_e_series(v, snap_series))

    if snap_dampers and optimize_dampers:
        for ch in work.channels:
            if ch.enabled:
                d_name, d_val = snap_to_knowles_damper(ch.acoustic.damper_resistance_ohm)
                ch.acoustic.damper_name = d_name
                ch.acoustic.damper_resistance_ohm = d_val

    for ch in work.channels:
        if not ch.enabled:
            continue
        if eff_opt_len and ch.acoustic.tubes:
            ch.acoustic.tubes[0].length_mm = round(float(ch.acoustic.tubes[0].length_mm), 1)
        if eff_opt_dia and ch.acoustic.tubes:
            ch.acoustic.tubes[0].inner_diameter_mm = round(float(ch.acoustic.tubes[0].inner_diameter_mm), 2)
        if (eff_opt_len or eff_opt_dia) and optimize_dampers and ch.acoustic.tubes:
            ch.acoustic.damper_position_ratio = round(float(ch.acoustic.damper_position_ratio) / 0.02) * 0.02

    def _response_cost(proj: IEMProject) -> float:
        r = simulate_project(proj, freqs=opt_freqs, residual_only=True, need_group_delay=False)
        err = _align_sim_to_ref_global(opt_freqs, r.total_spl_db, opt_ref_aligned) - opt_ref_aligned
        return float(np.sqrt(np.mean(err * err)))

    def _enforce_floor() -> float:
        return enforce_impedance_floor(
            work, min_impedance_ohm, snap_series, allowed, _response_cost, cancel_event=cancel_event
        )

    final_min_z = _enforce_floor()

    # Stage 5: Post-snap re-polish on continuous parameters (gain, bore length, damper position)
    if comprehensive:
        p_specs, p_x0, p_lb, p_ub = _collect_decision_specs(
            work,
            optimize_bores,
            optimize_dampers,
            include_notch=False,
            continuous_only=True,
            optimize_bore_length=eff_opt_len,
            optimize_bore_diameter=eff_opt_dia,
            allowed_components=allowed,
            allow_virtual_gain=allow_virtual_gain,
            bore_diameter_max_mm=bore_diameter_max_mm,
        )
        if p_x0:
            def _p_res(vec):
                _check_cancel(cancel_event)
                _apply_decision_vec(vec, p_specs, work)
                r = simulate_project(work, freqs=opt_freqs, residual_only=True, need_group_delay=phase_coherence_focus)
                r_al = _align_sim_to_ref_global(opt_freqs, r.total_spl_db, opt_ref_aligned)
                rv = build_hf_peak_aware_residuals(opt_freqs, r_al, opt_ref_aligned, opt_ref_peaks, high_freq_focus=high_freq_focus)
                if phase_coherence_focus:
                    pv = build_phase_coherence_residuals(r, weight=1.0)
                    if pv.size > 0:
                        rv = np.concatenate([rv, pv])
                zv = build_impedance_floor_residual(r, min_impedance_ohm=min_impedance_ohm)
                if zv.size > 0:
                    rv = np.concatenate([rv, zv])
                if not allow_virtual_gain:
                    rv = np.concatenate([rv, build_passive_regularization_residual(work, r, opt_freqs, init_mid_spl_db)])
                return rv
            p_sol = least_squares(
                _p_res,
                x0=np.asarray(p_x0, dtype=float),
                bounds=(np.asarray(p_lb, dtype=float), np.asarray(p_ub, dtype=float)),
                method="trf",
                x_scale="jac",
                ftol=1e-4,
                xtol=1e-4,
                gtol=1e-4,
                max_nfev=30,
            )
            _apply_decision_vec(p_sol.x, p_specs, work)
            total_nfev += int(p_sol.nfev)
            for ch in work.channels:
                if not ch.enabled:
                    continue
                if eff_opt_len and ch.acoustic.tubes:
                    ch.acoustic.tubes[0].length_mm = round(float(ch.acoustic.tubes[0].length_mm), 1)
                if (eff_opt_len or eff_opt_dia) and optimize_dampers and ch.acoustic.tubes:
                    ch.acoustic.damper_position_ratio = round(float(ch.acoustic.damper_position_ratio) / 0.02) * 0.02
            final_min_z = _enforce_floor()  # the damper position slightly changes a BA's impedance

    final_res = simulate_project(work, freqs=freqs)
    if not allow_virtual_gain:
        m_al = (freqs >= 200.0) & (freqs <= 4000.0)
        final_shift = float(np.mean(final_res.total_spl_db[m_al]) - np.mean(ref_aligned[m_al]))
        ref_aligned = ref_aligned + final_shift
    final_err = final_res.total_spl_db - ref_aligned
    final_rmse = float(np.sqrt(np.mean(final_err * final_err)))
    hf_metrics = compute_peak_alignment_metrics(freqs, final_res.total_spl_db, ref_aligned)
    phase_metrics = compute_phase_coherence(final_res)
    band_rmse = _compute_band_rmse(freqs, final_res.total_spl_db, ref_aligned)
    score = max(0.0, min(100.0, 100.0 - final_rmse * 10.0))

    return ReplicationResult(
        replicated_project=work,
        reference_freqs=freqs,
        reference_db_aligned=ref_aligned,
        initial_rmse_db=initial_rmse,
        final_rmse_db=final_rmse,
        match_score_100=score,
        iterations=total_nfev,
        recipe_summary=_format_recipe(
            work,
            score,
            initial_rmse,
            final_rmse,
            hf_metrics,
            band_rmse,
            pol_label,
            arch_comparison,
            allowed_components=allowed,
            phase_metrics=phase_metrics,
        ) + "\n" + impedance_floor_note(final_min_z, min_impedance_ohm),
        min_impedance_ohm=final_min_z,
        hf_rmse_db=float(hf_metrics["hf_rmse_db"]),
        peak_report=list(hf_metrics["peak_pairs"]),
        band_rmse_db=band_rmse,
        polarities_label=pol_label,
        architecture_comparison=arch_comparison,
        phase_coherence_score_100=float(phase_metrics.score_100),
    )


def replicate_iem_with_3d_layout(
    project: IEMProject,
    ref_freqs: np.ndarray,
    ref_db: np.ndarray,
    shell_summary: Optional[dict] = None,
    optimize_bores: bool = True,
    optimize_dampers: bool = True,
    snap_series: Optional[str] = "E12",
    snap_dampers: bool = True,
    max_nfev: int = 120,
    high_freq_focus: bool = True,
    phase_coherence_focus: bool = False,
    comprehensive: bool = True,
    search_architectures: bool = False,
    parallel: bool = True,
    allowed_components: Optional[Iterable[str]] = None,
    allow_virtual_gain: bool = False,
    min_impedance_ohm: float = 6.0,
    progress_cb: Optional[Callable[[str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> ReplicationResult:
    """Co-design pipeline: Pass 1 acoustic discovery -> Pass 2 bore-guided 3D auto-pack -> Pass 3 3D-locked polish."""
    from .layout import audit_driver_layout, auto_pack_drivers_checked, build_nozzle_port_specs, get_nozzle_normal

    def _emit(msg: str) -> None:
        if progress_cb is not None:
            progress_cb(msg)

    # Cap bore inner diameters to the physical nozzle port budget so 3D render and acoustics agree 1:1
    bore_dia_max: Optional[dict[str, float]] = None
    if shell_summary is not None:
        nz = np.asarray((project.shell.nozzle_exit_mm + [0.0, 0.0, 0.0])[:3], dtype=float)
        nd = get_nozzle_normal(project)
        ps = build_nozzle_port_specs(
            project.channels,
            nz,
            nd,
            getattr(project.shell, "nozzle_inner_diameter_mm", 4.2),
        )
        bore_dia_max = {}
        for (_, items), (_u, _v, r_port) in zip(ps["groups"], ps["packed_ports"]):
            is_merged = len(items) > 1
            max_id = float(np.clip(2.0 * (float(r_port) * (0.72 if is_merged else 0.96) - 0.16), 0.85, 2.8))
            for ch in items:
                bore_dia_max[ch.id] = max_id

    # Pass 1: discover acoustically ideal bore lengths and crossover parameters
    _check_cancel(cancel_event)
    _emit("Pass 1/3: 音響再現で理想音道長を探索中...")
    rep1 = replicate_iem_from_fr(
        project=project,
        ref_freqs=ref_freqs,
        ref_db=ref_db,
        optimize_bores=optimize_bores,
        optimize_dampers=optimize_dampers,
        snap_series=None if shell_summary is not None else snap_series,
        snap_dampers=False if shell_summary is not None else snap_dampers,
        max_nfev=max(min(max_nfev, 65), 40) if shell_summary is not None else max_nfev,
        high_freq_focus=high_freq_focus,
        phase_coherence_focus=phase_coherence_focus,
        comprehensive=comprehensive,
        search_architectures=search_architectures,
        parallel=parallel,
        allowed_components=allowed_components,
        allow_virtual_gain=allow_virtual_gain,
        min_impedance_ohm=min_impedance_ohm,
        bore_diameter_max_mm=bore_dia_max,
        progress_cb=progress_cb,
        cancel_event=cancel_event,
    )

    if shell_summary is None:
        return rep1

    desired_bores: dict[str, float] = {
        ch.id: float(ch.acoustic.tubes[0].length_mm)
        for ch in rep1.replicated_project.channels
        if ch.enabled and ch.driver.driver_type.value != "BCD" and ch.acoustic.tubes
    }

    # Pass 2: bore-length-guided 3D auto-pack inside the loaded shell mesh
    _check_cancel(cancel_event)
    _emit("Pass 2/3: 理想音道長へ近づくよう3D自動配置中...")
    ok, packed_proj, pack_msg = auto_pack_drivers_checked(
        rep1.replicated_project,
        shell_summary=shell_summary,
        target_bore_lengths_mm=desired_bores,
    )
    if not ok:
        rep1.recipe_summary = (
            f"{rep1.recipe_summary}\n\n"
            f"3D自動配置連動: 中止 ({pack_msg}) — 音響最適解のみ適用"
        )
        return rep1

    # Sync exact physical 3D bore lengths from the packed geometry
    audit = audit_driver_layout(packed_proj, shell_summary=shell_summary)
    for ch in packed_proj.channels:
        if not ch.enabled or ch.driver.driver_type.value == "BCD" or not ch.acoustic.tubes:
            continue
        if ch.id in audit.channel_bore_lengths_mm:
            ch.acoustic.tubes[0].length_mm = round(float(audit.channel_bore_lengths_mm[ch.id]), 2)
    if audit.shared_nozzle_length_mm is not None:
        packed_proj.shared_nozzle.length_mm = round(float(audit.shared_nozzle_length_mm), 2)

    # Pass 3: polish RLC, gain, dampers, and bore inner diameters with physical 3D bore lengths locked
    _check_cancel(cancel_event)
    _emit("Pass 3/3: 実3D音道長でFRを再最適化中...")
    rep3 = replicate_iem_from_fr(
        project=packed_proj,
        ref_freqs=ref_freqs,
        ref_db=ref_db,
        optimize_bores=optimize_bores,
        optimize_bore_length=False,
        optimize_bore_diameter=optimize_bores,
        optimize_dampers=optimize_dampers,
        snap_series=snap_series,
        snap_dampers=snap_dampers,
        max_nfev=max(max_nfev // 2, 45),
        high_freq_focus=high_freq_focus,
        phase_coherence_focus=phase_coherence_focus,
        comprehensive=comprehensive,
        search_architectures=False,
        parallel=parallel,
        allowed_components=allowed_components,
        allow_virtual_gain=allow_virtual_gain,
        min_impedance_ohm=min_impedance_ohm,
        bore_diameter_max_mm=bore_dia_max,
        progress_cb=progress_cb,
        cancel_event=cancel_event,
    )

    # Sync final physical 3D bore lengths if Pass 3 bore-diameter changes shifted obstacle routing
    final_audit = audit_driver_layout(rep3.replicated_project, shell_summary=shell_summary)
    for ch in rep3.replicated_project.channels:
        if not ch.enabled or ch.driver.driver_type.value == "BCD" or not ch.acoustic.tubes:
            continue
        if ch.id in final_audit.channel_bore_lengths_mm:
            ch.acoustic.tubes[0].length_mm = round(float(final_audit.channel_bore_lengths_mm[ch.id]), 2)
    if final_audit.shared_nozzle_length_mm is not None:
        rep3.replicated_project.shared_nozzle.length_mm = round(float(final_audit.shared_nozzle_length_mm), 2)

    if rep1.architecture_comparison and not rep3.architecture_comparison:
        rep3.architecture_comparison = rep1.architecture_comparison

    layout_lines = [
        "",
        "3D自動配置連動: 成功 (実音道長同期済み)",
    ]
    for ch in rep3.replicated_project.channels:
        if not ch.enabled:
            continue
        b_txt = (
            "直結 (BCD)"
            if ch.driver.driver_type.value == "BCD" or not ch.acoustic.tubes
            else f"{ch.acoustic.tubes[0].length_mm:.2f} mm (Ø{ch.acoustic.tubes[0].inner_diameter_mm:.2f} mm)"
        )
        layout_lines.append(
            f"  - {ch.label}: ({ch.placement.x_mm:.2f}, {ch.placement.y_mm:.2f}, {ch.placement.z_mm:.2f}) mm | 実音道長 {b_txt}"
        )
    rep3.iterations = rep1.iterations + rep3.iterations
    rep3.recipe_summary = rep3.recipe_summary + "\n" + "\n".join(layout_lines)
    return rep3


def recommend_driver_architecture(
    ref_freqs: np.ndarray,
    ref_db: np.ndarray,
) -> list[dict]:
    """Recommend top 3 driver architectures from the built-in catalog based on target FR profile."""
    rf = np.asarray(ref_freqs, dtype=float)
    rd = np.asarray(ref_db, dtype=float)
    order = np.argsort(rf)
    rf, rd = rf[order], rd[order]

    def _band_mean(f_lo: float, f_hi: float) -> float:
        m = (rf >= f_lo) & (rf <= f_hi)
        return float(np.mean(rd[m])) if np.any(m) else float(np.interp(np.sqrt(f_lo * f_hi), rf, rd))

    lvl_1k = _band_mean(800.0, 1200.0)
    sub_bass = _band_mean(25.0, 80.0) - lvl_1k
    upper_mid = _band_mean(2000.0, 5000.0) - lvl_1k
    air_ext = _band_mean(10000.0, 18000.0) - lvl_1k

    candidates = [
        ("3-Way Hybrid (1DD + 2BA)", 60.0 + sub_bass * 1.6 + (2.0 if air_ext < 0 else 0.0), "Strong DD sub-bass + crisp BA mids/highs."),
        ("Tribrid Flagship (10mm Be DD + 2389 + EST65DA01)", 58.0 + sub_bass * 1.4 + air_ext * 2.2, "Best ultra-high extension with EST + dynamic bass."),
        ("Quadbrid Flagship (10mm DLC DD + GQ + EST65QB02 + BCD)", 57.5 + sub_bass * 1.3 + air_ext * 2.4 + (1.5 if upper_mid > 4.0 else 0.0), "Flagship DLC DD + dual 2-way BA + quad EST + bone conduction."),
        ("Knowles Studio 4-Way (CI-30120 + GQ-30783 + SWFK-32625)", 62.5 + (2.5 if abs(sub_bass) < 4.5 else -1.0) + (1.0 if air_ext > -2.0 else 0.0), "Reference Knowles 4-way monitor tuning with crisp dual tweeter."),
        ("Classic 3-BA Reference (CI + ED + WBFK)", 64.0 - abs(sub_bass - 4.0) * 1.1 + upper_mid * 0.4, "Classic balanced multi-BA reference clarity."),
        ("4-BA Studio Monitor (HODVTEC + ED + TWFK)", 63.0 + (3.0 if abs(sub_bass) < 4.5 else -1.5), "Neutral studio target with high-headroom dual woofer."),
        ("Sonion Warm 3-Way (38D1XJ + 26A005 + E50DT)", 61.0 + sub_bass * 1.2 + (2.5 if sub_bass > 5.0 else 0.0), "Warm musical U-shape balance with dual Sonion drivers."),
        ("Single 10mm LCP DD", 56.0 + (5.0 if abs(sub_bass - 6.0) < 3.5 and air_ext < 2.0 else 0.0), "Coherent single-driver phase and natural timbre."),
        ("Single 14.2mm Planar", 57.0 + (4.0 if air_ext > -1.0 and abs(sub_bass) < 6.0 else 0.0), "Flat impedance and fast planar treble extension."),
    ]
    candidates.sort(key=lambda x: x[1], reverse=True)
    return [
        {
            "preset_name": name,
            "score": round(score, 1),
            "reason": reason,
            "project": create_iem_preset(name),
        }
        for name, score, reason in candidates[:3]
    ]
