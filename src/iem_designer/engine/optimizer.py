"""Automatic passive crossover optimizer targeting an IEM target curve."""

from dataclasses import dataclass
import threading
from typing import Callable, Iterable, Optional

import numpy as np

from iem_designer.data.targets import get_target_curve
from iem_designer.models.project import IEMProject

from .circuit import snap_to_e_series
from .diagnostics import build_phase_coherence_residuals, compute_phase_coherence
from .replicator import (
    ALL_CIRCUIT_COMPONENTS,
    _check_cancel,
    _enforce_allowed_components,
    _normalize_allowed_components,
    build_hf_peak_aware_residuals,
    build_impedance_floor_residual,
    enforce_impedance_floor,
    compute_peak_alignment_metrics,
    detect_high_freq_peaks,
)
from .synthesizer import simulate_project


@dataclass
class OptimizationResult:
    """Result summary from crossover optimization."""

    optimized_project: IEMProject
    initial_rmse_db: float
    final_rmse_db: float
    iterations: int
    message: str
    final_hf_rmse_db: float = 0.0
    final_phase_score_100: float = 100.0
    min_impedance_ohm: float = 0.0


def optimize_crossover_to_target(
    project: IEMProject,
    target_curve_name: str,
    target_offset_db: float = 100.0,
    snap_series: Optional[str] = None,
    max_nfev: int = 120,
    include_gain: bool = True,
    include_damper: bool = False,
    high_freq_focus: bool = True,
    phase_coherence_focus: bool = False,
    allowed_components: Optional[Iterable[str]] = None,
    min_impedance_ohm: float = 6.0,
    progress_cb: Optional[Callable[[str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> OptimizationResult:
    """Optimize active crossover RLC values (and optional gain/damper) to minimize target RMSE.

    Uses bounded nonlinear least squares (`scipy.optimize.least_squares`) in log-space
    for passive components across 40 Hz - 16 kHz, with optional >2 kHz peak weighting.
    """
    from scipy.optimize import least_squares

    _check_cancel(cancel_event)
    if progress_cb is not None:
        progress_cb("クロスオーバー最適化を計算中...")

    freqs = np.geomspace(40.0, 16000.0, 200)
    target_db = get_target_curve(target_curve_name, freqs, offset_db=target_offset_db)
    target_peaks = detect_high_freq_peaks(freqs, target_db, f_min=2000.0, f_max=16000.0)

    work = project.model_copy(deep=True)
    allowed = ALL_CIRCUIT_COMPONENTS if allowed_components is None else _normalize_allowed_components(allowed_components)
    if allowed_components is not None:
        _enforce_allowed_components(work, allowed)
    initial_res = simulate_project(work, freqs=freqs)
    initial_err = initial_res.total_spl_db - target_db
    initial_rmse = float(np.sqrt(np.mean(initial_err * initial_err)))

    # Collect decision variables: (channel_index, attr_name, is_log, lo, hi)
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

    for idx, ch in enumerate(work.channels):
        if not ch.enabled or not ch.crossover.enabled:
            continue
        xo = ch.crossover
        if "R" in allowed:
            _add_shifted_log(idx, "series_r_ohm", xo.series_r_ohm, 0.0, 1200.0, shift=0.5)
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
        if ("NOTCH" in allowed) and ("L" in allowed) and ("C" in allowed) and xo.notch_l_mh and xo.notch_c_uf:
            if "R" in allowed and xo.notch_r_ohm is not None and xo.notch_r_ohm > 0:
                _add_log(idx, "notch_r_ohm", xo.notch_r_ohm, 1.0, 120.0)
            _add_log(idx, "notch_l_mh", xo.notch_l_mh, 0.05, 10.0)
            _add_log(idx, "notch_c_uf", xo.notch_c_uf, 0.02, 20.0)
        if include_gain:
            _add_lin(idx, "gain_offset_db", ch.gain_offset_db, -20.0, 12.0)
        if include_damper:
            _add_shifted_log(idx, "damper_resistance_ohm", max(float(ch.acoustic.damper_resistance_ohm), 0.0), 0.0, 5000.0, shift=50.0)

    if not x0:
        return OptimizationResult(
            optimized_project=work,
            initial_rmse_db=initial_rmse,
            final_rmse_db=initial_rmse,
            iterations=0,
            min_impedance_ohm=float(simulate_project(work).min_impedance_ohm),
            message="No optimizable crossover parameters found.",
        )

    def _apply_vector(x: np.ndarray, proj: IEMProject) -> None:
        for val, (ch_idx, attr, mode, lo, hi) in zip(x, specs):
            if mode == "log":
                real_val = float(10.0**val)
            elif mode == "lin":
                real_val = float(val)
            else:
                real_val = float(10.0**val) - float(mode)
            real_val = min(max(real_val, float(lo)), float(hi))
            ch = proj.channels[ch_idx]
            if attr == "gain_offset_db":
                ch.gain_offset_db = real_val
            elif attr == "damper_resistance_ohm":
                if real_val <= 1.0:
                    ch.acoustic.damper_resistance_ohm = 0.0
                    ch.acoustic.damper_name = "None"
                else:
                    ch.acoustic.damper_resistance_ohm = real_val
                    ch.acoustic.damper_name = "Custom"
            else:
                setattr(ch.crossover, attr, real_val)

    def _residuals(x: np.ndarray) -> np.ndarray:
        _check_cancel(cancel_event)
        _apply_vector(x, work)
        res = simulate_project(work, freqs=freqs, residual_only=True, need_group_delay=phase_coherence_focus)
        vec = build_hf_peak_aware_residuals(
            freqs, res.total_spl_db, target_db, target_peaks, high_freq_focus=high_freq_focus
        )
        if phase_coherence_focus:
            p_vec = build_phase_coherence_residuals(res, weight=1.0)
            if p_vec.size > 0:
                vec = np.concatenate([vec, p_vec])
        z_vec = build_impedance_floor_residual(res, min_impedance_ohm=min_impedance_ohm)
        if z_vec.size > 0:
            vec = np.concatenate([vec, z_vec])
        return vec

    sol = least_squares(
        _residuals,
        x0=np.asarray(x0, dtype=float),
        bounds=(np.asarray(lb, dtype=float), np.asarray(ub, dtype=float)),
        method="trf",
        x_scale="jac",
        ftol=1e-4,
        xtol=1e-4,
        gtol=1e-4,
        max_nfev=max_nfev,
    )
    _apply_vector(sol.x, work)
    _check_cancel(cancel_event)

    if snap_series in {"E12", "E24"}:
        if progress_cb is not None:
            progress_cb(f"{snap_series} 標準値へスナップ中...")
        for ch in work.channels:
            if not ch.enabled or not ch.crossover.enabled:
                continue
            xo = ch.crossover
            if xo.series_r_ohm > 0:
                xo.series_r_ohm = snap_to_e_series(xo.series_r_ohm, snap_series)
            for attr in ("series_c_uf", "series_l_mh", "shunt_r_ohm", "shunt_c_uf", "shunt_l_mh", "notch_r_ohm", "notch_l_mh", "notch_c_uf"):
                v = getattr(xo, attr)
                if v is not None and v > 0:
                    setattr(xo, attr, snap_to_e_series(v, snap_series))

    def _response_cost(proj: IEMProject) -> float:
        err = simulate_project(proj, freqs=freqs, residual_only=True, need_group_delay=False).total_spl_db - target_db
        return float(np.sqrt(np.mean(err * err)))

    final_min_z = enforce_impedance_floor(
        work, min_impedance_ohm, snap_series, allowed, _response_cost, cancel_event=cancel_event
    )

    final_res = simulate_project(work, freqs=freqs)
    final_err = final_res.total_spl_db - target_db
    final_rmse = float(np.sqrt(np.mean(final_err * final_err)))
    hf_metrics = compute_peak_alignment_metrics(freqs, final_res.total_spl_db, target_db)
    phase_metrics = compute_phase_coherence(final_res)

    return OptimizationResult(
        optimized_project=work,
        initial_rmse_db=initial_rmse,
        final_rmse_db=final_rmse,
        iterations=int(sol.nfev),
        message=str(sol.message),
        final_hf_rmse_db=float(hf_metrics["hf_rmse_db"]),
        final_phase_score_100=float(phase_metrics.score_100),
        min_impedance_ohm=final_min_z,
    )
