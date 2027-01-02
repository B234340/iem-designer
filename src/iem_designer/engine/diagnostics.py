"""Polarity exhaustive search and Monte Carlo L/R manufacturing tolerance analysis."""

from dataclasses import dataclass, field
from itertools import product

import numpy as np

from iem_designer.data.targets import get_target_curve
from iem_designer.models.project import IEMProject

from .synthesizer import SimulationResult, simulate_project


@dataclass
class PolarityCandidate:
    """Evaluation summary for one polarity combination across active channels."""

    polarities: list[bool]
    rmse_db: float
    max_dip_db: float
    label: str


@dataclass
class ToleranceResult:
    """Percentile frequency-response spread across Monte Carlo component variations."""

    freqs: np.ndarray
    p05_db: np.ndarray
    p50_db: np.ndarray
    p95_db: np.ndarray
    max_spread_db: float
    mean_spread_db: float
    n_runs: int


def find_optimal_polarities(
    project: IEMProject,
    target_curve_name: str,
    target_offset_db: float = 100.0,
) -> list[PolarityCandidate]:
    """Exhaustively evaluate channel polarity inversions (fixing channel 0 positive)."""
    freqs = np.geomspace(40.0, 14000.0, 160)
    target_db = get_target_curve(target_curve_name, freqs, offset_db=target_offset_db)
    active_idx = [i for i, ch in enumerate(project.channels) if ch.enabled]
    if not active_idx:
        return []

    # Cap search space at 6 active channels (32 combinations)
    search_idx = active_idx[:6]
    work = project.model_copy(deep=True)
    candidates: list[PolarityCandidate] = []

    for tail in product([False, True], repeat=max(len(search_idx) - 1, 0)):
        pols = [False] + list(tail)
        for ch_i, inv in zip(search_idx, pols):
            work.channels[ch_i].invert_polarity = inv
        res = simulate_project(work, freqs=freqs, residual_only=True, need_group_delay=False)
        err = res.total_spl_db - target_db
        rmse = float(np.sqrt(np.mean(err * err)))
        max_dip = float(np.min(err))
        lbl = " ".join(f"{'−' if inv else '+'}" for inv in pols)
        candidates.append(PolarityCandidate(polarities=pols, rmse_db=rmse, max_dip_db=max_dip, label=lbl))

    candidates.sort(key=lambda c: c.rmse_db)
    return candidates


def run_monte_carlo_tolerance(
    project: IEMProject,
    n_runs: int = 40,
    r_tol_pct: float = 1.0,
    c_tol_pct: float = 10.0,
    l_tol_pct: float = 10.0,
    drv_tol_db: float = 1.5,
    bore_tol_mm: float = 0.5,
    seed: int = 42,
) -> ToleranceResult:
    """Simulate L/R unit-to-unit spread caused by component and assembly tolerances."""
    rng = np.random.default_rng(seed)
    freqs = np.geomspace(20.0, 20000.0, 200)
    curves: list[np.ndarray] = []

    work = project.model_copy(deep=True)
    baselines = []
    for ch in work.channels:
        if not ch.enabled:
            continue
        xo = ch.crossover
        baselines.append((
            ch,
            float(ch.gain_offset_db),
            float(xo.series_r_ohm),
            xo.series_c_uf,
            xo.series_l_mh,
            xo.shunt_r_ohm,
            xo.shunt_c_uf,
            xo.shunt_l_mh,
            [float(seg.length_mm) for seg in ch.acoustic.tubes],
            float(ch.acoustic.damper_resistance_ohm),
        ))

    for _ in range(max(n_runs, 5)):
        for ch, g0, sr0, sc0, sl0, shr0, shc0, shl0, lens0, damp0 in baselines:
            ch.gain_offset_db = g0 + float(rng.normal(0.0, drv_tol_db / 2.0))
            xo = ch.crossover
            if sr0 > 0:
                xo.series_r_ohm = sr0 * float(1.0 + rng.normal(0.0, r_tol_pct / 200.0))
            if sc0:
                xo.series_c_uf = sc0 * float(1.0 + rng.normal(0.0, c_tol_pct / 200.0))
            if sl0:
                xo.series_l_mh = sl0 * float(1.0 + rng.normal(0.0, l_tol_pct / 200.0))
            if shr0:
                xo.shunt_r_ohm = shr0 * float(1.0 + rng.normal(0.0, r_tol_pct / 200.0))
            if shc0:
                xo.shunt_c_uf = shc0 * float(1.0 + rng.normal(0.0, c_tol_pct / 200.0))
            if shl0:
                xo.shunt_l_mh = shl0 * float(1.0 + rng.normal(0.0, l_tol_pct / 200.0))
            for seg, l0 in zip(ch.acoustic.tubes, lens0):
                seg.length_mm = max(1.0, l0 + float(rng.normal(0.0, bore_tol_mm / 2.0)))
            if damp0 > 0:
                ch.acoustic.damper_resistance_ohm = damp0 * float(1.0 + rng.normal(0.0, 0.08))

        res = simulate_project(work, freqs=freqs, residual_only=True, need_group_delay=False)
        curves.append(res.total_spl_db)

    mat = np.vstack(curves)
    p05 = np.percentile(mat, 5, axis=0)
    p50 = np.percentile(mat, 50, axis=0)
    p95 = np.percentile(mat, 95, axis=0)
    spread = p95 - p05
    return ToleranceResult(
        freqs=freqs,
        p05_db=p05,
        p50_db=p50,
        p95_db=p95,
        max_spread_db=float(np.max(spread)),
        mean_spread_db=float(np.mean(spread)),
        n_runs=len(curves),
    )


@dataclass
class TimeDomainResult:
    """Impulse and step response derived from complex frequency response."""

    time_ms: np.ndarray
    impulse: np.ndarray
    step: np.ndarray
    channel_impulses: dict[str, np.ndarray] = field(default_factory=dict)
    peak_time_ms: float = 0.0
    ringing_decay_20db_ms: float = 0.0


@dataclass
class CSDResult:
    """Cumulative Spectral Decay (waterfall) matrix and ringing score."""

    freqs: np.ndarray
    times_ms: np.ndarray
    decay_db: np.ndarray
    resonance_ringing_score_100: float = 0.0


@dataclass
class PhaseCoherenceMetrics:
    """Crossover-band phase coherence and group-delay flatness metrics."""

    score_100: float
    mean_coherence: float
    min_coherence: float
    max_cancel_db: float
    gd_std_ms: float


def _complex_to_impulse(
    freqs: np.ndarray,
    h_complex: np.ndarray,
    fs: int = 48000,
    n_fft: int = 2048,
    pre_delay_ms: float = 0.5,
) -> np.ndarray:
    """Convert a complex FR sampled on log-spaced `freqs` to a causal real impulse response."""
    f = np.asarray(freqs, dtype=float)
    h = np.asarray(h_complex, dtype=np.complex128)
    order = np.argsort(f)
    f, h = f[order], h[order]

    f_lin = np.fft.rfftfreq(n_fft, d=1.0 / float(fs))
    log_f = np.log10(np.maximum(f, 1.0))
    log_lin = np.log10(np.maximum(f_lin, 1.0))

    mag_db = 20.0 * np.log10(np.maximum(np.abs(h), 1e-12))
    phase_u = np.unwrap(np.angle(h))

    mag_lin_db = np.interp(log_lin, log_f, mag_db, left=mag_db[0], right=mag_db[-1])
    phase_lin = np.interp(log_lin, log_f, phase_u, left=phase_u[0], right=phase_u[-1])

    # Smooth raised-cosine band-limit below 20 Hz and above 20 kHz
    win = np.ones_like(f_lin, dtype=float)
    lo_mask = f_lin < 20.0
    if np.any(lo_mask):
        win[lo_mask] = 0.5 * (1.0 - np.cos(np.pi * np.clip(f_lin[lo_mask] / 20.0, 0.0, 1.0)))
    hi_start = min(20000.0, float(fs) * 0.45)
    hi_end = float(fs) * 0.5
    hi_mask = f_lin > hi_start
    if np.any(hi_mask) and hi_end > hi_start:
        t = np.clip((f_lin[hi_mask] - hi_start) / (hi_end - hi_start), 0.0, 1.0)
        win[hi_mask] = 0.5 * (1.0 + np.cos(np.pi * t))
    win[0] = 0.0
    win[-1] = 0.0

    h_lin = (10.0 ** (mag_lin_db / 20.0)) * np.exp(1j * phase_lin) * win
    h_lin = h_lin * np.exp(-1j * 2.0 * np.pi * f_lin * (pre_delay_ms * 1e-3))
    return np.fft.irfft(h_lin, n=n_fft)


def _get_total_complex(result: SimulationResult) -> np.ndarray:
    if result.total_pressure_complex is not None and result.total_pressure_complex.size == result.freqs.size:
        return result.total_pressure_complex
    mag = 10.0 ** (result.total_spl_db / 20.0)
    return (mag * np.exp(1j * np.deg2rad(result.total_phase_deg))).astype(np.complex128)


def compute_impulse_and_step(
    result: SimulationResult,
    fs: int = 48000,
    n_fft: int = 2048,
    window_ms: float = 8.0,
) -> TimeDomainResult:
    """Compute normalized impulse response, step response, and -20 dB decay time."""
    n_win = min(max(int(round(window_ms * fs / 1000.0)), 16), n_fft)
    time_ms = (np.arange(n_win, dtype=float) / float(fs)) * 1000.0

    p_tot = _get_total_complex(result)
    ir_full = _complex_to_impulse(result.freqs, p_tot, fs=fs, n_fft=n_fft, pre_delay_ms=0.5)
    ir_win = ir_full[:n_win]
    peak_val = max(float(np.max(np.abs(ir_win))), 1e-12)
    ir_norm = ir_win / peak_val

    step_win = np.cumsum(ir_win)
    step_peak = max(float(np.max(np.abs(step_win))), 1e-12)
    step_norm = step_win / step_peak

    ch_impulses: dict[str, np.ndarray] = {}
    for ch_id, p_ch in result.channel_pressure_complex.items():
        if p_ch.size == result.freqs.size:
            ir_c = _complex_to_impulse(result.freqs, p_ch, fs=fs, n_fft=n_fft, pre_delay_ms=0.5)
            ch_impulses[ch_id] = ir_c[:n_win] / peak_val

    from scipy.signal import hilbert  # deferred: slow to import at app startup

    env = np.abs(hilbert(ir_norm))
    i_pk = int(np.argmax(env))
    peak_time_ms = float(time_ms[i_pk])
    # Last sample after peak that exceeds -20 dB (0.1)
    above = np.nonzero(env[i_pk:] >= 0.1)[0]
    decay_20db_ms = float(time_ms[i_pk + int(above[-1])] - peak_time_ms) if above.size > 0 else 0.0

    return TimeDomainResult(
        time_ms=time_ms,
        impulse=ir_norm,
        step=step_norm,
        channel_impulses=ch_impulses,
        peak_time_ms=peak_time_ms,
        ringing_decay_20db_ms=decay_20db_ms,
    )


def compute_csd_waterfall(
    result: SimulationResult,
    fs: int = 48000,
    n_fft: int = 2048,
    max_time_ms: float = 5.0,
    n_slices: int = 26,
) -> CSDResult:
    """Compute Cumulative Spectral Decay (waterfall) matrix in dB relative to t=0 peak."""
    p_tot = _get_total_complex(result)
    ir_full = _complex_to_impulse(result.freqs, p_tot, fs=fs, n_fft=n_fft, pre_delay_ms=0.5)
    i_pk = int(np.argmax(np.abs(ir_full)))

    csd_freqs = np.geomspace(200.0, 18000.0, 96)
    times_ms = np.linspace(0.0, float(max_time_ms), int(n_slices))
    f_lin = np.fft.rfftfreq(n_fft, d=1.0 / float(fs))
    log_lin = np.log10(np.maximum(f_lin, 1.0))
    log_csd = np.log10(csd_freqs)
    fade_n = max(int(round(0.15e-3 * fs)), 4)

    slices = np.full((len(times_ms), len(csd_freqs)), -45.0, dtype=float)
    fade_win = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fade_n)))
    valid_slices: list[int] = []
    segs: list[np.ndarray] = []
    for si, t_ms in enumerate(times_ms):
        i0 = i_pk + int(round(float(t_ms) * fs / 1000.0))
        if i0 >= len(ir_full) - 4:
            continue
        tail_len = min(n_fft // 2, len(ir_full) - i0)
        seg = np.zeros(n_fft, dtype=float)
        part = ir_full[i0 : i0 + tail_len].copy()
        if part.size >= 2 * fade_n:
            part[:fade_n] *= fade_win
        part *= 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, tail_len)))
        seg[:tail_len] = part
        valid_slices.append(si)
        segs.append(seg)

    if segs:
        specs = np.fft.rfft(np.vstack(segs), n=n_fft, axis=1)
        specs_db = 20.0 * np.log10(np.maximum(np.abs(specs), 1e-12))
        for si, row_db in zip(valid_slices, specs_db):
            slices[si] = np.interp(log_csd, log_lin, row_db)

    ref_peak = float(np.max(slices[0])) if slices.size > 0 else 0.0
    decay_db = np.clip(slices - ref_peak, -45.0, 0.0)

    t_mask = times_ms >= 1.5
    f_mask = csd_freqs >= 1500.0
    if np.any(t_mask) and np.any(f_mask):
        mean_tail = float(np.mean(decay_db[np.ix_(t_mask, f_mask)]))
        ring_score = float(np.clip(100.0 * (-mean_tail - 10.0) / 30.0, 0.0, 100.0))
    else:
        ring_score = 100.0

    return CSDResult(
        freqs=csd_freqs,
        times_ms=times_ms,
        decay_db=decay_db,
        resonance_ringing_score_100=ring_score,
    )


def compute_phase_coherence(result: SimulationResult) -> PhaseCoherenceMetrics:
    """Evaluate crossover-band phase summation efficiency and group-delay flatness."""
    f = np.asarray(result.freqs, dtype=float)
    gd_mask = (f >= 200.0) & (f <= 10000.0)
    gd_std = float(np.std(np.clip(result.total_group_delay_ms[gd_mask], -5.0, 10.0))) if np.any(gd_mask) else 0.0

    ch_list = [p for p in result.channel_pressure_complex.values() if p.size == f.size]
    if len(ch_list) < 2:
        score = float(np.clip(100.0 - 15.0 * max(gd_std - 0.15, 0.0), 0.0, 100.0))
        return PhaseCoherenceMetrics(
            score_100=score,
            mean_coherence=1.0,
            min_coherence=1.0,
            max_cancel_db=0.0,
            gd_std_ms=gd_std,
        )

    p_mat = np.vstack(ch_list)  # (C, F)
    mags = np.abs(p_mat)
    sum_mag = np.maximum(np.sum(mags, axis=0), 1e-12)
    vec_mag = np.abs(np.sum(p_mat, axis=0))
    coh = np.clip(vec_mag / sum_mag, 0.0, 1.0)

    band = (f >= 100.0) & (f <= 16000.0)
    max_ch = np.maximum(np.max(mags, axis=0), 1e-12)
    n_within_12db = np.sum(mags >= max_ch[None, :] * (10.0 ** (-12.0 / 20.0)), axis=0)
    overlap = band & (n_within_12db >= 2)
    if not np.any(overlap):
        overlap = band if np.any(band) else np.ones_like(f, dtype=bool)

    mean_coh = float(np.mean(coh[overlap]))
    min_coh = float(np.min(coh[overlap]))
    max_cancel_db = float(np.max(20.0 * np.log10(1.0 / np.maximum(coh[overlap], 1e-3))))
    score = float(np.clip(100.0 * mean_coh - 15.0 * max(gd_std - 0.15, 0.0), 0.0, 100.0))
    return PhaseCoherenceMetrics(
        score_100=score,
        mean_coherence=mean_coh,
        min_coherence=min_coh,
        max_cancel_db=max_cancel_db,
        gd_std_ms=gd_std,
    )


def build_phase_coherence_residuals(result: SimulationResult, weight: float = 1.0) -> np.ndarray:
    """Fast vectorized residuals encouraging phase alignment and flat group delay."""
    f = np.asarray(result.freqs, dtype=float)
    parts: list[np.ndarray] = []

    ch_list = [p for p in result.channel_pressure_complex.values() if p.size == f.size]
    if len(ch_list) >= 2:
        band_idx = np.nonzero((f >= 100.0) & (f <= 14000.0))[0]
        if band_idx.size >= 4:
            step = max(band_idx.size // 40, 1)
            sel = band_idx[::step][:40]
            p_mat = np.vstack([p[sel] for p in ch_list])
            mags = np.abs(p_mat)
            sum_mag = np.maximum(np.sum(mags, axis=0), 1e-12)
            coh = np.clip(np.abs(np.sum(p_mat, axis=0)) / sum_mag, 0.0, 1.0)
            max_ch = np.maximum(np.max(mags, axis=0), 1e-12)
            ov = (np.sum(mags >= max_ch[None, :] * (10.0 ** (-12.0 / 20.0)), axis=0) >= 2).astype(float)
            w_ov = np.where(ov > 0.0, 1.0, 0.15)
            parts.append((float(weight) * 2.2) * w_ov * (1.0 - coh))

    gd_idx = np.nonzero((f >= 300.0) & (f <= 10000.0))[0]
    if gd_idx.size >= 4:
        step = max(gd_idx.size // 24, 1)
        sel = gd_idx[::step][:24]
        gd_sub = result.total_group_delay_ms[sel]
        gd_med = float(np.median(gd_sub))
        parts.append((float(weight) * 0.45) * np.clip(gd_sub - gd_med, -3.0, 3.0))

    if not parts:
        return np.zeros(0, dtype=float)
    return np.concatenate(parts)
