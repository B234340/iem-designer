"""Advanced IEM design simulations: Z_out sweep, Zobel auto-design, fit/leak sweep,
Helmholtz acoustic notch, vent/isolation, SMD stress/headroom, L/R image shift, and 3D-print DFM.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from iem_designer.models.acoustic import EnvironmentSpec, HelmholtzNotchSpec
from iem_designer.models.project import IEMProject, with_transformers

from .acoustics import air_properties
from .circuit import driver_impedance, evaluate_channel_circuit, snap_to_e_series
from .layout import _driver_aabb, _driver_spout_pose, get_nozzle_normal, route_flexible_bore_curve
from .synthesizer import channel_driver_impedance, simulate_project


@dataclass
class ZoutSweepResult:
    zout_values: list[float]
    freqs: np.ndarray
    curves_db: dict[str, np.ndarray]
    max_shift_db: float
    worst_freq_hz: float
    summary: str


def run_zout_sweep(
    project: IEMProject,
    zout_values: tuple[float, ...] = (0.5, 2.0, 5.0, 10.0),
    freqs: Optional[np.ndarray] = None,
) -> ZoutSweepResult:
    """Compare FR across amplifier output impedances."""
    f = np.geomspace(40.0, 16000.0, 200) if freqs is None else np.asarray(freqs, dtype=float)
    curves: dict[str, np.ndarray] = {}
    mat = []
    for zout in zout_values:
        w = project.model_copy(deep=True)
        w.source_impedance_ohm = float(zout)
        res = simulate_project(w, freqs=f)
        lbl = f"Zout {zout:g}Ω"
        curves[lbl] = res.total_spl_db
        mat.append(res.total_spl_db)
    arr = np.vstack(mat)
    # Normalize each curve at 1 kHz to isolate tonal balance tilt
    idx_1k = int(np.argmin(np.abs(f - 1000.0)))
    rel = arr - arr[:, idx_1k : idx_1k + 1]
    spread = np.max(rel, axis=0) - np.min(rel, axis=0)
    worst_i = int(np.argmax(spread))
    max_shift = float(spread[worst_i])
    worst_hz = float(f[worst_i])
    verdict = "安定" if max_shift < 1.5 else ("中程度" if max_shift < 3.5 else "変動大 (Zobel推奨)")
    summary = (
        f"[Zout スイープ ({', '.join(f'{z:g}Ω' for z in zout_values)})]\n"
        f"最大FR変動 (1kHz基準): {max_shift:.2f} dB @ {worst_hz:.0f} Hz — {verdict}"
    )
    return ZoutSweepResult(list(zout_values), f, curves, max_shift, worst_hz, summary)


@dataclass
class ZobelDesignResult:
    compensated_project: IEMProject
    before_z_ratio: float
    after_z_ratio: float
    before_shift_db: float
    after_shift_db: float
    summary: str


def design_zobel_network(
    project: IEMProject,
    snap_series: Optional[str] = "E12",
) -> ZobelDesignResult:
    """Auto-design per-channel Zobel (Rz + Cz) networks to flatten impedance & Z_out shift."""
    f = np.geomspace(100.0, 12000.0, 96)
    base = project.model_copy(deep=True)
    r_base = simulate_project(base, freqs=f)
    before_z_ratio = float(np.max(r_base.total_impedance_ohm) / max(float(np.min(r_base.total_impedance_ohm)), 0.1))
    before_shift = run_zout_sweep(base, (0.5, 10.0), freqs=f).max_shift_db

    work = project.model_copy(deep=True)
    ch_idxs = [i for i, ch in enumerate(work.channels) if ch.enabled and ch.crossover.enabled]
    if not ch_idxs:
        return ZobelDesignResult(work, before_z_ratio, before_z_ratio, before_shift, before_shift, "Zobel: 対象チャンネルなし")

    x0, lb, ub = [], [], []
    for ci in ch_idxs:
        xo = work.channels[ci].crossover
        r0 = xo.zobel_r_ohm if (xo.zobel_r_ohm and xo.zobel_r_ohm > 0) else 22.0
        c0 = xo.zobel_c_uf if (xo.zobel_c_uf and xo.zobel_c_uf > 0) else 4.7
        x0.extend([np.log10(np.clip(r0, 2.0, 120.0)), np.log10(np.clip(c0, 0.1, 68.0))])
        lb.extend([np.log10(2.0), np.log10(0.1)])
        ub.extend([np.log10(120.0), np.log10(68.0)])

    def _apply(x: np.ndarray) -> None:
        for k, ci in enumerate(ch_idxs):
            work.channels[ci].crossover.zobel_r_ohm = float(10.0 ** x[2 * k])
            work.channels[ci].crossover.zobel_c_uf = float(10.0 ** x[2 * k + 1])

    def _res(x: np.ndarray) -> np.ndarray:
        _apply(x)
        rr = simulate_project(work, freqs=f)
        log_z = np.log10(np.maximum(rr.total_impedance_ohm, 0.5))
        return log_z - float(np.median(log_z))

    from scipy.optimize import least_squares  # deferred: slow to import at app startup

    sol = least_squares(_res, np.asarray(x0, dtype=float), bounds=(np.asarray(lb), np.asarray(ub)), method="trf", max_nfev=60)
    _apply(sol.x)

    if snap_series in {"E12", "E24"}:
        for ci in ch_idxs:
            xo = work.channels[ci].crossover
            xo.zobel_r_ohm = snap_to_e_series(float(xo.zobel_r_ohm), snap_series)
            xo.zobel_c_uf = snap_to_e_series(float(xo.zobel_c_uf), snap_series)

    r_after = simulate_project(work, freqs=f)
    after_z_ratio = float(np.max(r_after.total_impedance_ohm) / max(float(np.min(r_after.total_impedance_ohm)), 0.1))
    after_shift = run_zout_sweep(work, (0.5, 10.0), freqs=f).max_shift_db

    # Keep compensated project only if it improves impedance flatness or Zout shift
    if after_z_ratio > before_z_ratio and after_shift >= before_shift:
        work = base
        after_z_ratio, after_shift = before_z_ratio, before_shift
        msg = f"[Zobel 自動設計]\n既に十分平坦です (Z変動比 {before_z_ratio:.2f}x, Zout変動 {before_shift:.2f} dB)"
    else:
        parts = [
            f"  - {work.channels[ci].label}: Rz={work.channels[ci].crossover.zobel_r_ohm:.3g}Ω, "
            f"Cz={work.channels[ci].crossover.zobel_c_uf:.3g}µF"
            for ci in ch_idxs
        ]
        msg = (
            f"[Zobel 自動設計 ({snap_series or 'Exact'})]\n"
            f"|Z|変動比: {before_z_ratio:.2f}x → {after_z_ratio:.2f}x\n"
            f"Zout(0.5–10Ω)変動: {before_shift:.2f} → {after_shift:.2f} dB\n"
            + "\n".join(parts)
        )
    return ZobelDesignResult(work, before_z_ratio, after_z_ratio, before_shift, after_shift, msg)


@dataclass
class FitSweepResult:
    freqs: np.ndarray
    depth_curves_db: dict[str, np.ndarray]
    leak_curves_db: dict[str, np.ndarray]
    canal_peak_shift_hz: float
    bass_loss_60hz_db: float
    summary: str


def run_fit_sensitivity_sweep(
    project: IEMProject,
    depths_mm: tuple[float, ...] = (8.0, 11.0, 14.0),
    leaks: tuple[float, ...] = (0.0, 0.25, 0.5),
    freqs: Optional[np.ndarray] = None,
) -> FitSweepResult:
    """Sweep insertion depth and eartip seal leak."""
    f = np.geomspace(25.0, 16000.0, 200) if freqs is None else np.asarray(freqs, dtype=float)
    depth_curves: dict[str, np.ndarray] = {}
    peak_hzs: list[float] = []
    hf_mask = (f >= 5000.0) & (f <= 13000.0)
    for d in depths_mm:
        w = project.model_copy(deep=True)
        if w.coupler.coupler_type in ("simple", "iec711_shallow", "iec711_deep"):
            w.coupler.coupler_type = "iec711_std"
        w.coupler.insertion_depth_mm = float(d)
        r = simulate_project(w, freqs=f)
        depth_curves[f"深度 {d:g}mm"] = r.total_spl_db
        if np.any(hf_mask):
            hf_idx = np.nonzero(hf_mask)[0]
            pk_i = int(hf_idx[int(np.argmax(r.total_spl_db[hf_idx]))])
            peak_hzs.append(float(f[pk_i]))

    leak_curves: dict[str, np.ndarray] = {}
    idx_60 = int(np.argmin(np.abs(f - 60.0)))
    bass_vals: list[float] = []
    for lk in leaks:
        w = project.model_copy(deep=True)
        w.coupler.seal_leak_ratio = float(lk)
        r = simulate_project(w, freqs=f)
        leak_curves[f"リーク {int(round(lk * 100))}%"] = r.total_spl_db
        bass_vals.append(float(r.total_spl_db[idx_60]))

    pk_shift = (max(peak_hzs) - min(peak_hzs)) if len(peak_hzs) >= 2 else 0.0
    bass_loss = (bass_vals[0] - bass_vals[-1]) if len(bass_vals) >= 2 else 0.0
    summary = (
        f"[装着深度・密閉リーク感度]\n"
        f"外耳道ピーク移動 ({depths_mm[0]:g}→{depths_mm[-1]:g}mm): {pk_shift:.0f} Hz\n"
        f"60Hz 低域ロス (リーク 0→{int(round(leaks[-1]*100))}%): -{bass_loss:.1f} dB"
    )
    return FitSweepResult(f, depth_curves, leak_curves, pk_shift, bass_loss, summary)


def design_helmholtz_notch(
    target_freq_hz: float,
    neck_diameter_mm: float = 0.8,
    neck_length_mm: float = 1.5,
    damping_ohm: float = 120.0,
    position_ratio: float = 0.5,
    env: Optional[EnvironmentSpec] = None,
) -> HelmholtzNotchSpec:
    """Analytically size a side-branch Helmholtz resonator cavity volume for `target_freq_hz`."""
    _, c, _ = air_properties(env)
    f0 = max(float(target_freq_hz), 300.0)
    d_m = max(float(neck_diameter_mm) * 1e-3, 0.2e-3)
    l_eff_m = max(float(neck_length_mm) * 1e-3 + 0.85 * d_m, 0.2e-3)
    area_m2 = float(np.pi * (0.5 * d_m) ** 2)
    v_m3 = ((c * c) * area_m2) / (((2.0 * np.pi * f0) ** 2) * l_eff_m)
    v_mm3 = float(np.clip(v_m3 * 1e9, 1.0, 150.0))
    return HelmholtzNotchSpec(
        enabled=True,
        neck_diameter_mm=round(float(neck_diameter_mm), 2),
        neck_length_mm=round(float(neck_length_mm), 2),
        cavity_volume_mm3=round(v_mm3, 2),
        position_ratio=float(position_ratio),
        damping_ohm=float(damping_ohm),
    )


def apply_helmholtz_notch_to_peak(
    project: IEMProject,
    freqs: Optional[np.ndarray] = None,
    f_min: float = 3000.0,
    f_max: float = 12000.0,
) -> tuple[IEMProject, float, HelmholtzNotchSpec, str]:
    """Detect the strongest >3 kHz peak and attach a tuned Helmholtz side-branch notch."""
    f = np.geomspace(40.0, 16000.0, 200) if freqs is None else np.asarray(freqs, dtype=float)
    work = project.model_copy(deep=True)
    res = simulate_project(work, freqs=f)
    mask = (f >= f_min) & (f <= f_max)
    idx_arr = np.nonzero(mask)[0]
    pk_i = int(idx_arr[int(np.argmax(res.total_spl_db[idx_arr]))]) if idx_arr.size else int(np.argmax(res.total_spl_db))
    pk_hz = float(f[pk_i])

    # Dominant acoustic channel at peak frequency
    best_ch = None
    best_spl = -1e9
    for ch in work.channels:
        if not ch.enabled or ch.driver.driver_type.value == "BCD" or not ch.acoustic.tubes:
            continue
        cur = res.channel_spl_db.get(ch.id)
        if cur is not None and float(cur[pk_i]) > best_spl:
            best_spl = float(cur[pk_i])
            best_ch = ch
    spec = design_helmholtz_notch(pk_hz, env=work.environment)
    if best_ch is None:
        return work, pk_hz, spec, "ヘルムホルツ音響ノッチ: 適用可能な音道チャンネルなし"

    best_ch.acoustic.helmholtz_notch = spec
    summary = (
        f"[ヘルムホルツ音響ノッチ適用]\n"
        f"対象: {best_ch.label} @ {pk_hz:.0f} Hz\n"
        f"ネック径 Ø{spec.neck_diameter_mm:.2f} mm × 長さ {spec.neck_length_mm:.2f} mm / "
        f"空洞容積 {spec.cavity_volume_mm3:.2f} mm³ / 抵抗 {spec.damping_ohm:.0f} Ωa"
    )
    return work, pk_hz, spec, summary


@dataclass
class VentAnalysisResult:
    freqs: np.ndarray
    curves_db: dict[str, np.ndarray]
    sub_bass_40hz_db: dict[str, float]
    est_isolation_db: dict[str, float]
    summary: str


def analyze_vent_and_isolation(
    project: IEMProject,
    vent_diameters_mm: tuple[float, ...] = (0.3, 0.5, 0.8, 1.2),
    freqs: Optional[np.ndarray] = None,
) -> VentAnalysisResult:
    """Sweep front/back vent orifice diameter and estimate bass/isolation tradeoff."""
    f = np.geomspace(20.0, 10000.0, 180) if freqs is None else np.asarray(freqs, dtype=float)
    target_idx = next(
        (i for i, ch in enumerate(project.channels) if ch.enabled and ch.driver.driver_type.value == "DD"),
        next((i for i, ch in enumerate(project.channels) if ch.enabled), 0),
    )
    curves: dict[str, np.ndarray] = {}
    sub40: dict[str, float] = {}
    iso_db: dict[str, float] = {}
    idx_40 = int(np.argmin(np.abs(f - 40.0)))
    for d in vent_diameters_mm:
        w = project.model_copy(deep=True)
        ch = w.channels[target_idx]
        ch.acoustic.vent.enabled = True
        ch.acoustic.vent.vent_diameter_mm = float(d)
        r = simulate_project(w, freqs=f)
        lbl = f"ベント Ø{d:g}mm"
        curves[lbl] = r.total_spl_db
        sub40[lbl] = round(float(r.total_spl_db[idx_40]), 2)
        # Empirical passive isolation drop from orifice area (baseline 28 dB sealed)
        iso_db[lbl] = round(float(np.clip(28.0 - 7.5 * (float(d) ** 1.6), 8.0, 28.0)), 1)

    lines = [f"[ベント・遮音トレードオフ ({project.channels[target_idx].label})]"]
    for lbl in curves:
        lines.append(f"  - {lbl}: 40Hz={sub40[lbl]:.1f} dB / 推定遮音 ≈ -{iso_db[lbl]:.1f} dB")
    return VentAnalysisResult(f, curves, sub40, iso_db, "\n".join(lines))


@dataclass
class StressHeadroomResult:
    target_spl_db: float
    required_vrms: float
    component_rows: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    summary: str = ""


def analyze_electrical_stress_and_headroom(
    project: IEMProject,
    target_spl_db: float = 115.0,
    freqs: Optional[np.ndarray] = None,
) -> StressHeadroomResult:
    """Estimate SMD resistor power, capacitor voltage, inductor current, transformer limit, and BA LF overload."""
    f = np.geomspace(20.0, 20000.0, 200) if freqs is None else np.asarray(freqs, dtype=float)
    omega = 2.0 * np.pi * f
    r_ref = simulate_project(project, freqs=f)
    idx_1k = int(np.argmin(np.abs(f - 1000.0)))
    spl_1k = float(r_ref.total_spl_db[idx_1k])
    v_req = float(np.clip(project.drive_voltage_vrms * (10.0 ** ((target_spl_db - spl_1k) / 20.0)), 0.05, 20.0))

    z_src_eff = (
        float(project.source_impedance_ohm)
        + float(project.cable.resistance_ohm)
        + 1j * omega * (float(project.cable.inductance_uh) * 1e-6)
    )
    y_total = np.zeros_like(f, dtype=np.complex128)
    ch_cache: list[tuple] = []
    for ch in project.channels:
        if not ch.enabled:
            continue
        z_d = channel_driver_impedance(project, ch, f)
        h_elec, z_ch = evaluate_channel_circuit(f, z_d, ch.crossover)
        y_total = y_total + 1.0 / np.where(np.abs(z_ch) > 1e-9, z_ch, 1e-9 + 0j)
        ch_cache.append((ch, z_d, h_elec, z_ch))
    z_total = 1.0 / np.where(np.abs(y_total) > 1e-12, y_total, 1e-12 + 0j)
    v_bus = v_req * np.abs(z_total / np.where(np.abs(z_total + z_src_eff) > 1e-12, z_total + z_src_eff, 1e-12 + 0j))

    rows: list[dict] = []
    warnings: list[str] = []
    lf_mask = f <= 150.0
    for ch, z_d, h_elec, z_ch in ch_cache:
        xo = ch.crossover
        i_ch = v_bus / np.maximum(np.abs(z_ch), 1e-6)
        peak_i_ma = float(np.max(i_ch) * 1000.0)
        p_rs_mw = 0.0
        if xo.enabled and xo.series_r_ohm > 0:
            if xo.series_r_bypass_c_uf and xo.series_r_bypass_c_uf > 0:
                z_rs = 1.0 / (1.0 / float(xo.series_r_ohm) + 1j * omega * (float(xo.series_r_bypass_c_uf) * 1e-6))
                v_rs = i_ch * np.abs(z_rs)
                p_rs_mw = float(np.max((v_rs ** 2) / float(xo.series_r_ohm)) * 1000.0)
            else:
                p_rs_mw = float(np.max((i_ch ** 2) * float(xo.series_r_ohm)) * 1000.0)
        v_load = v_bus * np.abs(h_elec)
        if xo.enabled and xo.series_c_uf and xo.series_c_uf > 0:
            peak_v_cap = float(np.max(i_ch / (omega * float(xo.series_c_uf) * 1e-6)))
        else:
            peak_v_cap = float(np.max(v_load))
        p_shunt_mw = 0.0
        if xo.enabled and xo.shunt_r_ohm and xo.shunt_r_ohm > 0:
            p_shunt_mw = max(p_shunt_mw, float(np.max((v_load ** 2) / float(xo.shunt_r_ohm)) * 1000.0))
        if xo.enabled and xo.zobel_r_ohm and xo.zobel_c_uf:
            z_z = float(xo.zobel_r_ohm) + 1.0 / (1j * omega * float(xo.zobel_c_uf) * 1e-6)
            p_shunt_mw = max(p_shunt_mw, float(np.max((v_load / np.maximum(np.abs(z_z), 1e-6)) ** 2 * float(xo.zobel_r_ohm)) * 1000.0))
        if xo.enabled and xo.notch_r_ohm and xo.notch_l_mh and xo.notch_c_uf:
            z_n = (
                float(xo.notch_r_ohm)
                + float(xo.notch_l_dcr_ohm)
                + 1j * omega * float(xo.notch_l_mh) * 1e-3
                + 1.0 / (1j * omega * float(xo.notch_c_uf) * 1e-6)
            )
            p_shunt_mw = max(p_shunt_mw, float(np.max((v_load / np.maximum(np.abs(z_n), 1e-6)) ** 2 * float(xo.notch_r_ohm)) * 1000.0))

        if p_rs_mw > 62.5:
            warnings.append(f"{ch.label}: Rs消費電力 {p_rs_mw:.1f} mW > 0402定格 (62.5mW) — 0603以上推奨")
        if p_shunt_mw > 62.5:
            warnings.append(f"{ch.label}: 並列/Zobel/Notch抵抗電力 {p_shunt_mw:.1f} mW > 0402定格 (62.5mW) — 0603以上推奨")
        if xo.enabled and xo.transformer.enabled:
            v_tf_in = float(np.max(v_bus))
            if v_tf_in > float(xo.transformer.max_input_vrms):
                warnings.append(
                    f"{ch.label}: 昇圧トランス入力 {v_tf_in:.2f} Vrms > 上限 {xo.transformer.max_input_vrms:.2f} Vrms"
                )
        if ch.driver.driver_type.value == "BA" and ch.driver.low_cutoff_hz >= 250.0 and np.any(lf_mask):
            spl_ch = r_ref.channel_spl_db.get(ch.id)
            if spl_ch is not None:
                pass_max = float(np.max(spl_ch))
                lf_max = float(np.max(spl_ch[lf_mask]))
                if (lf_max - pass_max) > -12.0:
                    warnings.append(f"{ch.label}: 低域(<=150Hz)が通過帯域比 {lf_max - pass_max:+.1f} dB — HPF強化推奨")
        rows.append({
            "label": ch.label,
            "rs_mw": round(p_rs_mw, 2),
            "shunt_mw": round(p_shunt_mw, 2),
            "peak_i_ma": round(peak_i_ma, 1),
            "peak_v_vrms": round(peak_v_cap, 2),
        })

    lines = [
        f"[大音量定格・過入力診断 (目標 {target_spl_db:.0f} dB @ 1kHz)]",
        f"必要入力電圧: {v_req:.2f} Vrms (実効バス最大 {float(np.max(v_bus)):.2f} Vrms)",
    ]
    for r in rows:
        lines.append(
            f"  - {r['label']}: Rs={r['rs_mw']:.1f}mW / Shunt={r['shunt_mw']:.1f}mW / "
            f"Imax={r['peak_i_ma']:.1f}mA / Vcap={r['peak_v_vrms']:.2f}V"
        )
    if warnings:
        lines.append("注意:")
        lines.extend(f"  ! {w}" for w in warnings)
    else:
        lines.append("異常なし (0402定格・BA低域保護OK)")
    return StressHeadroomResult(float(target_spl_db), v_req, rows, warnings, "\n".join(lines))


@dataclass
class LRImageShiftResult:
    freqs: np.ndarray
    p50_ild_db: np.ndarray
    p95_ild_db: np.ndarray
    max_p95_ild_db: float
    worst_freq_hz: float
    top_sensitive_parts: list[tuple[str, float]] = field(default_factory=list)
    summary: str = ""


def analyze_lr_image_shift(
    project: IEMProject,
    n_pairs: int = 24,
    seed: int = 42,
) -> LRImageShiftResult:
    """Monte Carlo L/R interaural level difference (image shift) & component sensitivity."""
    rng = np.random.default_rng(seed)
    f = np.geomspace(40.0, 16000.0, 160)

    def _sample_unit() -> np.ndarray:
        w = project.model_copy(deep=True)
        for ch in w.channels:
            if not ch.enabled:
                continue
            ch.gain_offset_db += float(rng.normal(0.0, 0.5))
            xo = ch.crossover
            if xo.series_r_ohm > 0:
                xo.series_r_ohm *= float(1.0 + rng.normal(0.0, 0.01))
            if xo.series_c_uf:
                xo.series_c_uf *= float(1.0 + rng.normal(0.0, 0.05))
            if xo.series_l_mh:
                xo.series_l_mh *= float(1.0 + rng.normal(0.0, 0.05))
            if ch.acoustic.tubes:
                ch.acoustic.tubes[0].length_mm = max(1.0, ch.acoustic.tubes[0].length_mm + float(rng.normal(0.0, 0.25)))
        return simulate_project(w, freqs=f).total_spl_db

    diffs = np.vstack([np.abs(_sample_unit() - _sample_unit()) for _ in range(max(n_pairs, 4))])
    p50 = np.percentile(diffs, 50, axis=0)
    p95 = np.percentile(diffs, 95, axis=0)
    w_i = int(np.argmax(p95))
    max_p95 = float(p95[w_i])
    worst_hz = float(f[w_i])

    # Local sensitivity ranking (top parts shifting FR most under ±5% / ±0.5 mm)
    base_fr = simulate_project(project, freqs=f).total_spl_db
    sens: list[tuple[str, float]] = []
    for ci, ch in enumerate(project.channels):
        if not ch.enabled:
            continue
        for attr, mult, tag in (
            ("series_r_ohm", 1.05, "Rs +5%"),
            ("series_c_uf", 1.05, "Cs +5%"),
            ("series_l_mh", 1.05, "Ls +5%"),
        ):
            v = getattr(ch.crossover, attr)
            if v and v > 0:
                w = project.model_copy(deep=True)
                setattr(w.channels[ci].crossover, attr, v * mult)
                df = float(np.max(np.abs(simulate_project(w, freqs=f).total_spl_db - base_fr)))
                sens.append((f"{ch.label} {tag}", round(df, 2)))
        if ch.acoustic.tubes:
            w = project.model_copy(deep=True)
            w.channels[ci].acoustic.tubes[0].length_mm += 0.5
            df = float(np.max(np.abs(simulate_project(w, freqs=f).total_spl_db - base_fr)))
            sens.append((f"{ch.label} 音道+0.5mm", round(df, 2)))
    sens.sort(key=lambda x: x[1], reverse=True)
    top3 = sens[:4]

    lines = [
        f"[L/R 音像ズレ・感度診断 ({n_pairs}ペア)]",
        f"最大P95左右差: {max_p95:.2f} dB @ {worst_hz:.0f} Hz",
    ]
    if top3:
        lines.append("敏感な要素 (高精度品推奨):")
        lines.extend(f"  - {name}: 最大 {val:.2f} dB" for name, val in top3)
    return LRImageShiftResult(f, p50, p95, max_p95, worst_hz, top3, "\n".join(lines))


@dataclass
class DFMPrintResult:
    ok: bool
    min_bend_radius_mm: float
    min_tube_gap_mm: float
    issues: list[str] = field(default_factory=list)
    summary: str = ""


def _curve_min_bend_radius(pts: np.ndarray) -> float:
    if len(pts) < 3:
        return 99.0
    min_r = 99.0
    for i in range(1, len(pts) - 1):
        a, b, c = pts[i - 1], pts[i], pts[i + 1]
        ab = b - a
        bc = c - b
        ac = c - a
        area2 = float(np.linalg.norm(np.cross(ab, ac)))
        if area2 < 1e-6:
            continue
        r = (float(np.linalg.norm(ab)) * float(np.linalg.norm(bc)) * float(np.linalg.norm(ac))) / (2.0 * area2)
        if r < min_r:
            min_r = r
    return float(min_r)


def audit_3d_print_dfm(
    project: IEMProject,
    shell_summary: Optional[dict] = None,
    min_wall_mm: float = 0.6,
    min_bend_radius_mm: float = 2.2,
) -> DFMPrintResult:
    """Audit 3D-printable sound-bore bend radii (kink risk) and inter-tube wall thickness."""
    nozzle = np.asarray((project.shell.nozzle_exit_mm + [0.0, 0.0, 0.0])[:3], dtype=float)
    nozzle_dir = get_nozzle_normal(project)
    active = [ch for ch in project.channels if ch.enabled and ch.driver.driver_type.value != "BCD"]
    boxes = [_driver_aabb(ch) for ch in with_transformers(project.channels) if ch.enabled]

    curves: list[tuple[str, np.ndarray, float]] = []
    issues: list[str] = []
    global_min_r = 99.0

    for ch in active:
        lo, hi = _driver_aabb(ch)
        c = 0.5 * (lo + hi)
        sp_pt, sp_dir = _driver_spout_pose(ch, c, nozzle)
        tube_r = float(np.clip((ch.acoustic.tubes[0].inner_diameter_mm if ch.acoustic.tubes else 1.5) * 0.5 + 0.16, 0.48, 1.25))
        other_boxes = [b for b in boxes if not (np.allclose(b[0], lo) and np.allclose(b[1], hi))]
        pts = route_flexible_bore_curve(
            sp_pt - 0.35 * sp_dir,
            nozzle - 0.28 * nozzle_dir,
            start_dir=sp_dir,
            end_dir=nozzle_dir,
            tube_r=tube_r,
            obstacle_boxes=other_boxes,
            n_pts=20,
        )
        r_min = _curve_min_bend_radius(pts)
        global_min_r = min(global_min_r, r_min)
        if r_min < min_bend_radius_mm:
            issues.append(f"{ch.label}: 最小曲げ半径 {r_min:.2f} mm < {min_bend_radius_mm:.1f} mm (潰れ注意)")
        curves.append((ch.label, pts, tube_r))

    global_min_gap = 99.0
    for i in range(len(curves)):
        la, pa, ra = curves[i]
        for j in range(i + 1, len(curves)):
            lb, pb, rb = curves[j]
            # Exclude final 20% converging into the nozzle exit faceplate
            pa_mid = pa[: int(len(pa) * 0.8)]
            pb_mid = pb[: int(len(pb) * 0.8)]
            dists = np.linalg.norm(pa_mid[:, None, :] - pb_mid[None, :, :], axis=2) - (ra + rb)
            gap = float(np.min(dists))
            if gap < global_min_gap:
                global_min_gap = gap
            if gap < min_wall_mm:
                issues.append(f"{la}–{lb}: チューブ間隔 {gap:.2f} mm < {min_wall_mm:.1f} mm (肉厚不足)")

    ok = len(issues) == 0
    _ = shell_summary
    lines = [
        f"[3Dプリント DFM 診断] {'合格 (OK)' if ok else '要確認'}",
        f"最小曲げ半径: {global_min_r:.2f} mm (基準 >= {min_bend_radius_mm:.1f} mm)",
        f"最小チューブ間隔: {global_min_gap:.2f} mm (基準 >= {min_wall_mm:.1f} mm)",
    ]
    if issues:
        lines.extend(f"  ! {it}" for it in issues)
    return DFMPrintResult(ok, global_min_r, global_min_gap, issues, "\n".join(lines))
