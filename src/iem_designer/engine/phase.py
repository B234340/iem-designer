"""Minimum phase from magnitude-only data."""

import numpy as np

_STEP = 0.007  # integration step in ln(f), about 1/100 octave
_REACH = 6.0  # the weight of farther data is below 0.5 %


def bode_phase_rad(log10_f: np.ndarray, ln_mag: np.ndarray, freqs: np.ndarray, max_end_slope: float) -> np.ndarray:
    """Minimum phase [rad] at `freqs` of a magnitude curve given at ascending `log10_f`.

    Bode's gain-phase relation: phi(u0) = (1/pi) * integral of d ln|H|/du * ln coth(|u - u0| / 2) du, u = ln f.
    The slope at each end of the data, limited to `max_end_slope` (1 = 6 dB/octave), continues outside it;
    frequencies outside the data get the end angles. The result does not depend on the choice of `freqs`.
    """
    freqs = np.asarray(freqs, dtype=float)
    u = np.asarray(log10_f, dtype=float) * np.log(10.0)
    if len(u) < 2 or u[-1] - u[0] < 1e-9:
        return np.zeros_like(freqs)
    n_data = max(int(np.ceil((u[-1] - u[0]) / _STEP)), 8)
    edges = np.linspace(u[0], u[-1], n_data + 1)
    h = (u[-1] - u[0]) / n_data
    slope = np.diff(np.interp(edges, u, ln_mag)) / h

    n_end = max(int(round(np.log(2.0) / 3.0 / h)), 1)  # end slopes are averaged over 1/3 octave
    n_pad = int(np.ceil(_REACH / max(h, _STEP / 10.0)))
    slope = np.concatenate([
        np.full(n_pad, np.clip(np.mean(slope[:n_end]), -max_end_slope, max_end_slope)),
        slope,
        np.full(n_pad, np.clip(np.mean(slope[-n_end:]), -max_end_slope, max_end_slope)),
    ])
    dist = np.abs(np.arange(-n_pad, n_pad + 1)) * h
    dist[n_pad] = 1.0
    kernel = -np.log(np.tanh(dist / 2.0)) * h
    kernel[n_pad] = h * (np.log(4.0 / h) + 1.0)  # exact integral over the singular cell
    phase = np.convolve(slope, kernel, mode="valid") / np.pi
    return np.interp(np.log(freqs), 0.5 * (edges[:-1] + edges[1:]), phase)
