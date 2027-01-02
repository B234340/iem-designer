"""Automatic Parametric EQ (PEQ) fitter and Equalizer APO exporter."""

from dataclasses import dataclass

import numpy as np


@dataclass
class PEQBand:
    """Single peaking parametric EQ filter band."""

    freq_hz: float
    gain_db: float
    q: float


def _peaking_eq_db(freqs: np.ndarray, f0: float, gain_db: float, q: float, fs: float = 96000.0) -> np.ndarray:
    """Compute magnitude response [dB] of an RBJ peaking EQ biquad."""
    if abs(gain_db) < 1e-6:
        return np.zeros_like(freqs, dtype=float)
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * min(max(f0, 10.0), fs * 0.45) / fs
    cos_w0 = np.cos(w0)
    alpha = np.sin(w0) / (2.0 * max(q, 0.2))

    b0 = 1.0 + alpha * a
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * a
    a0 = 1.0 + alpha / a
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / a

    z_inv = np.exp(-1j * 2.0 * np.pi * freqs / fs)
    z_inv2 = z_inv * z_inv
    h = (b0 + b1 * z_inv + b2 * z_inv2) / (a0 + a1 * z_inv + a2 * z_inv2)
    return 20.0 * np.log10(np.maximum(np.abs(h), 1e-12))


def evaluate_peq_response_db(freqs: np.ndarray, bands: list[PEQBand]) -> np.ndarray:
    """Sum magnitude response [dB] across all peaking EQ bands."""
    total = np.zeros_like(freqs, dtype=float)
    for b in bands:
        total = total + _peaking_eq_db(freqs, b.freq_hz, b.gain_db, b.q)
    return total


def fit_peq_to_target(
    freqs: np.ndarray,
    current_db: np.ndarray,
    target_db: np.ndarray,
    num_bands: int = 6,
    max_gain_db: float = 12.0,
) -> tuple[list[PEQBand], np.ndarray]:
    """Fit `num_bands` peaking EQ filters to bring `current_db` closer to `target_db`.

    Returns `(bands, corrected_db)`.
    """
    freqs = np.asarray(freqs, dtype=float)
    current_db = np.asarray(current_db, dtype=float)
    target_db = np.asarray(target_db, dtype=float)
    mask = (freqs >= 25.0) & (freqs <= 16000.0)
    f_fit = freqs[mask]
    diff_fit = target_db[mask] - current_db[mask]

    # Greedy initialization on largest remaining residuals
    residual = diff_fit.copy()
    init_bands: list[PEQBand] = []
    for _ in range(max(num_bands, 1)):
        idx = int(np.argmax(np.abs(residual)))
        f0 = float(f_fit[idx])
        g0 = float(np.clip(residual[idx], -max_gain_db, max_gain_db))
        q0 = 1.6
        init_bands.append(PEQBand(freq_hz=f0, gain_db=g0, q=q0))
        residual = residual - _peaking_eq_db(f_fit, f0, g0, q0)

    # Joint bounded nonlinear least-squares refinement
    x0: list[float] = []
    lb: list[float] = []
    ub: list[float] = []
    for b in init_bands:
        x0.extend([np.log10(min(max(b.freq_hz, 25.0), 15000.0)), b.gain_db, np.log10(b.q)])
        lb.extend([np.log10(25.0), -max_gain_db, np.log10(0.5)])
        ub.extend([np.log10(15000.0), max_gain_db, np.log10(8.0)])

    def _res(x: np.ndarray) -> np.ndarray:
        eq = np.zeros_like(f_fit)
        for i in range(0, len(x), 3):
            eq = eq + _peaking_eq_db(f_fit, 10.0 ** x[i], x[i + 1], 10.0 ** x[i + 2])
        return (eq - diff_fit)

    from scipy.optimize import least_squares  # deferred: slow to import at app startup

    sol = least_squares(
        _res,
        x0=np.asarray(x0, dtype=float),
        bounds=(np.asarray(lb, dtype=float), np.asarray(ub, dtype=float)),
        method="trf",
        max_nfev=120,
    )

    bands: list[PEQBand] = []
    for i in range(0, len(sol.x), 3):
        bands.append(
            PEQBand(
                freq_hz=float(10.0 ** sol.x[i]),
                gain_db=float(sol.x[i + 1]),
                q=float(10.0 ** sol.x[i + 2]),
            )
        )
    bands.sort(key=lambda b: b.freq_hz)
    corrected_db = current_db + evaluate_peq_response_db(freqs, bands)
    return bands, corrected_db


def format_equalizer_apo(bands: list[PEQBand], preamp_db: float | None = None) -> str:
    """Format PEQ bands as Equalizer APO / AutoEQ compatible configuration text."""
    if preamp_db is None:
        # Overlapping bands add up, so the headroom must cover the summed response
        grid = np.concatenate([np.geomspace(10.0, 24000.0, 2048), [b.freq_hz for b in bands]])
        max_boost = float(np.max(evaluate_peq_response_db(grid, bands)))
        preamp_db = -float(np.ceil(max(max_boost, 0.0) * 100.0 - 1e-6)) / 100.0

    lines = [f"Preamp: {preamp_db:.2f} dB"]
    for idx, b in enumerate(bands, start=1):
        lines.append(
            f"Filter {idx}: ON PK Fc {b.freq_hz:.1f} Hz Gain {b.gain_db:+.2f} dB Q {b.q:.2f}"
        )
    return "\n".join(lines)
