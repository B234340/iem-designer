"""Farina log-sweep deconvolution and L/R channel matching analysis."""

import numpy as np


def generate_log_sweep(
    duration_s: float = 1.5,
    f_start: float = 20.0,
    f_end: float = 20000.0,
    fs: int = 48000,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate an exponential sine sweep and its matched inverse filter."""
    n = max(int(duration_s * fs), 1024)
    t = np.arange(n, dtype=float) / float(fs)
    r = np.log(f_end / f_start)
    phase = (2.0 * np.pi * f_start * duration_s / r) * (np.exp(t * r / duration_s) - 1.0)
    sweep = np.sin(phase)

    # Short fade-in/out to suppress clicks
    fade = min(int(0.01 * fs), n // 20)
    if fade > 2:
        sweep[:fade] *= np.linspace(0.0, 1.0, fade)
        sweep[-fade:] *= np.linspace(1.0, 0.0, fade)

    # Matched time-reversed inverse filter with -6 dB/oct amplitude decay
    amp_env = np.exp(-t * r / duration_s)
    inv_filter = (sweep * amp_env)[::-1]
    inv_filter /= max(float(np.max(np.abs(inv_filter))), 1e-12)
    return sweep.astype(np.float64), inv_filter.astype(np.float64)


def deconvolve_sweep_to_fr(
    recorded: np.ndarray,
    inverse_filter: np.ndarray,
    fs: int = 48000,
    f_start: float = 20.0,
    f_end: float = 20000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Deconvolve a recorded log sweep into a 256-point log-spaced FR `(freqs, spl_db)`."""
    from scipy.signal import fftconvolve  # deferred: slow to import at app startup

    ir = fftconvolve(np.asarray(recorded, dtype=float), np.asarray(inverse_filter, dtype=float), mode="full")
    peak_idx = int(np.argmax(np.abs(ir)))
    pre = min(256, peak_idx)
    post = min(8192, len(ir) - peak_idx)
    win_ir = ir[peak_idx - pre : peak_idx + post]

    n_fft = 16384
    spec = np.fft.rfft(win_ir, n=n_fft)
    f_axis = np.fft.rfftfreq(n_fft, d=1.0 / float(fs))
    mag_db = 20.0 * np.log10(np.maximum(np.abs(spec), 1e-12))

    freqs = np.geomspace(f_start, min(f_end, fs * 0.45), 256)
    fr_db = np.interp(np.log10(freqs), np.log10(np.maximum(f_axis, 1.0)), mag_db)
    idx_1k = int(np.argmin(np.abs(freqs - 1000.0)))
    fr_db = fr_db - float(fr_db[idx_1k])
    return freqs, fr_db


def compute_lr_matching(
    f_l: np.ndarray,
    db_l: np.ndarray,
    f_r: np.ndarray,
    db_r: np.ndarray,
) -> dict:
    """Compare Left and Right FR measurements across 100 Hz - 8 kHz (aligned at 1 kHz)."""
    grid = np.geomspace(100.0, 8000.0, 180)
    l_i = np.interp(np.log10(grid), np.log10(np.asarray(f_l, dtype=float)), np.asarray(db_l, dtype=float))
    r_i = np.interp(np.log10(grid), np.log10(np.asarray(f_r, dtype=float)), np.asarray(db_r, dtype=float))
    idx_1k = int(np.argmin(np.abs(grid - 1000.0)))
    delta = (l_i - l_i[idx_1k]) - (r_i - r_i[idx_1k])
    max_diff = float(np.max(np.abs(delta)))
    rms_diff = float(np.sqrt(np.mean(delta * delta)))
    if max_diff < 1.0:
        grade = "Excellent (<1 dB)"
    elif max_diff < 2.0:
        grade = "Good (<2 dB)"
    elif max_diff < 3.5:
        grade = "Fair (<3.5 dB)"
    else:
        grade = "Poor (>=3.5 dB)"
    return {
        "freqs": grid,
        "delta_db": delta,
        "max_diff_db": max_diff,
        "rms_diff_db": rms_diff,
        "grade": grade,
    }
