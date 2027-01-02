"""Passive RLC equivalent circuits for arbitrary driver impedance curves."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ImpedanceFit:
    """Series chain `R0 + L0 + sum(parallel R||L||C sections)`; every value is positive and realizable."""

    r0_ohm: float
    l0_h: float
    sections: tuple[tuple[float, float, float], ...]  # (peak_ohm, resonance_hz, q) of each parallel RLC
    max_error: float  # largest relative complex error |Z_fit - Z| / |Z|

    def impedance(self, freqs: np.ndarray) -> np.ndarray:
        freqs = np.asarray(freqs, dtype=float)
        z = self.r0_ohm + 2j * np.pi * freqs * self.l0_h
        for r, f0, q in self.sections:
            z = z + _section(freqs, f0, q) * r
        return z


def _section(freqs, f0, q):
    return 1.0 / (1.0 + 1j * q * (freqs / f0 - f0 / freqs))


def fit_passive_impedance(
    freqs: np.ndarray,
    z: np.ndarray,
    tolerance: float = 0.02,
    max_sections: int = 10,
) -> ImpedanceFit:
    """Fit `z` with the fewest parallel RLC sections that reach `tolerance` (or `max_sections`).

    Sections are added one at a time where they reduce the relative error most, then all values are
    refined together. Broad or out-of-band sections also cover plain R||L and R||C behaviour.
    """
    from scipy.optimize import least_squares, nnls

    freqs = np.asarray(freqs, dtype=float)
    z = np.asarray(z, dtype=np.complex128)
    w = 1.0 / np.maximum(np.abs(z), 1e-9)
    omega = 2.0 * np.pi * freqs

    def _stack(v: np.ndarray) -> np.ndarray:
        return np.concatenate([v.real, v.imag])

    target = _stack(z * w)
    fixed = [_stack(w.astype(complex)), _stack(1j * omega * 1e-3 * w)]  # columns in ohm and mH
    atoms = [
        (f0, q)
        for f0 in np.geomspace(5.0, 80000.0, 45)
        for q in (0.03, 0.1, 0.3, 0.7, 1.5, 3.0, 6.0, 12.0)
    ]
    atom_cols = np.array([_stack(_section(freqs, f0, q) * w) for f0, q in atoms])
    atom_norm = np.linalg.norm(atom_cols, axis=1)

    def _linear(shape: list[tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
        a = np.column_stack(fixed + [_stack(_section(freqs, f0, q) * w) for f0, q in shape])
        coef, _ = nnls(a, target)
        return coef, a @ coef - target

    def _shape(x: np.ndarray) -> list[tuple[float, float]]:
        return [(float(np.exp(x[i])), float(np.exp(x[i + 1]))) for i in range(0, len(x), 2)]

    def _result(shape: list[tuple[float, float]], coef: np.ndarray) -> ImpedanceFit:
        sections = tuple((float(r), f0, q) for r, (f0, q) in zip(coef[2:], shape) if r > 1e-6)
        fit = ImpedanceFit(float(coef[0]), float(coef[1]) * 1e-3, sections, 0.0)
        err = float(np.max(np.abs(fit.impedance(freqs) - z) * w))
        return ImpedanceFit(fit.r0_ohm, fit.l0_h, sections, err)

    shape: list[tuple[float, float]] = []
    coef, resid = _linear(shape)
    best = _result(shape, coef)
    for _ in range(max_sections):
        if best.max_error <= tolerance:
            break
        shape = shape + [atoms[int(np.argmax(-(atom_cols @ resid) / atom_norm))]]
        x0 = np.log(np.asarray(shape, dtype=float)).ravel()
        lo = np.tile(np.log([1.0, 0.003]), len(shape))
        hi = np.tile(np.log([1.0e6, 60.0]), len(shape))
        sol = least_squares(
            lambda x: _linear(_shape(x))[1], np.clip(x0, lo, hi), bounds=(lo, hi), x_scale="jac", max_nfev=40
        )
        shape = _shape(sol.x)
        coef, resid = _linear(shape)
        fit = _result(shape, coef)
        if fit.max_error < best.max_error:
            best = fit
    return best
