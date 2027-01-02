"""Electrical impedance, passive RLC/Zobel/Notch crossover solver, and E-series snapping."""

from collections import OrderedDict
from pathlib import Path
import threading
from typing import Optional

_DRIVER_Z_CACHE: "OrderedDict[tuple, np.ndarray]" = OrderedDict()
_DRIVER_Z_CACHE_LOCK = threading.Lock()
_MAX_Z_CACHE_ENTRIES = 256

import numpy as np
from scipy.interpolate import PchipInterpolator

from iem_designer.models.crossover import CrossoverNetwork
from iem_designer.models.driver import DriverSpec

from .io_measurements import load_fr_file
from .phase import bode_phase_rad

_E12 = np.array([1.0, 1.2, 1.5, 1.8, 2.2, 2.7, 3.3, 3.9, 4.7, 5.6, 6.8, 8.2])
_E24 = np.array([
    1.0, 1.1, 1.2, 1.3, 1.5, 1.6, 1.8, 2.0, 2.2, 2.4, 2.7, 3.0,
    3.3, 3.6, 3.9, 4.3, 4.7, 5.1, 5.6, 6.2, 6.8, 7.5, 8.2, 9.1,
])


def snap_to_e_series(value: float, series: str = "E12") -> float:
    """Snap a positive component value to the nearest E12 or E24 standard value."""
    if value <= 0.0:
        return 0.0
    table = _E24 if series.upper() == "E24" else _E12
    exponent = np.floor(np.log10(value))
    candidates = np.concatenate([
        table * (10.0 ** (exponent - 1)),
        table * (10.0 ** exponent),
        table * (10.0 ** (exponent + 1)),
    ])
    idx = int(np.argmin(np.abs(np.log10(candidates) - np.log10(value))))
    return float(np.round(candidates[idx], 6))


def step_e_series(value: float, steps: int, series: str = "E12") -> float:
    """Return the standard value `steps` positions above (or below, if negative) the one nearest to `value`."""
    table = _E24 if series.upper() == "E24" else _E12
    snapped = snap_to_e_series(value, series)
    exponent = int(np.floor(np.log10(snapped) + 1e-9))
    index = int(np.argmin(np.abs(table - snapped / 10.0**exponent))) + steps
    return float(np.round(table[index % len(table)] * 10.0 ** (exponent + index // len(table)), 6))


def _minimum_phase_rad(log10_f: np.ndarray, mag: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """Impedance angle [rad] implied by a magnitude curve (rising |Z| -> inductive, positive angle)."""
    # Passive one-ports cannot rise or fall faster than an ideal coil or capacitor in the long run
    limit = np.deg2rad(85.0)
    return np.clip(bode_phase_rad(log10_f, np.log(mag), freqs, max_end_slope=1.0), -limit, limit)


def driver_impedance(freqs: np.ndarray, driver: DriverSpec) -> np.ndarray:
    """Compute complex electrical impedance Z_d(f) [Ohm] for a driver.

    Uses a standard lumped model:
        Z_d(f) = R_dc + j*w*L_e + R_peak / (1 + j*Q*(f/f_s - f_s/f))
    If `driver.custom_z_path` is provided and readable, interpolates its magnitude
    (and phase if present).
    """
    freqs = np.asarray(freqs, dtype=float)
    f_key = freqs.tobytes()
    custom_mtime = 0.0
    if driver.custom_z_path:
        try:
            custom_mtime = Path(driver.custom_z_path).stat().st_mtime
        except OSError:
            custom_mtime = -1.0
    cache_key = (
        f_key,
        driver.custom_z_path or "",
        custom_mtime,
        bool(driver.use_measured_fr),
        tuple((float(p[0]), float(p[1])) for p in driver.z_points) if (driver.use_measured_fr and driver.z_points) else (),
        float(driver.dc_resistance_ohm),
        float(driver.inductance_mh),
        float(driver.resonance_hz),
        float(driver.q_factor),
        float(driver.impedance_peak_ohm),
    )
    with _DRIVER_Z_CACHE_LOCK:
        cached = _DRIVER_Z_CACHE.get(cache_key)
        if cached is not None:
            _DRIVER_Z_CACHE.move_to_end(cache_key)
            return cached

    omega = 2.0 * np.pi * freqs
    result: Optional[np.ndarray] = None

    if driver.custom_z_path:
        try:
            f_z, mag_z, phase_deg = load_fr_file(driver.custom_z_path)
            mag_interp = np.interp(np.log10(freqs), np.log10(f_z), mag_z)
            if phase_deg is not None:
                ph_interp = np.interp(np.log10(freqs), np.log10(f_z), np.unwrap(np.deg2rad(phase_deg)))
                result = mag_interp * np.exp(1j * ph_interp)
            else:
                order = np.argsort(f_z)
                ph = _minimum_phase_rad(np.log10(f_z[order]), np.maximum(mag_z[order], 0.5), freqs)
                result = (np.maximum(mag_interp, 0.5) * np.exp(1j * ph)).astype(np.complex128)
        except Exception:
            pass

    if result is None and driver.use_measured_fr and driver.z_points:
        px = np.log10(np.array([pt[0] for pt in driver.z_points], dtype=float))
        py = np.array([pt[1] for pt in driver.z_points], dtype=float)
        order = np.argsort(px)
        px, py = px[order], py[order]
        px_u, idx_u = np.unique(px, return_index=True)
        py_u = py[idx_u]
        if len(px_u) >= 2:
            pchip = PchipInterpolator(px_u, py_u)
            grid = np.linspace(px_u[0], px_u[-1], 1025)
            ph = _minimum_phase_rad(grid, np.maximum(pchip(grid), 0.5), freqs)
            mag_interp = np.maximum(pchip(np.clip(np.log10(freqs), px_u[0], px_u[-1])), 0.5)
            result = (mag_interp * np.exp(1j * ph)).astype(np.complex128)

    if result is None:
        r_dc = float(driver.dc_resistance_ohm)
        l_h = float(driver.inductance_mh) * 1e-3
        f_s = float(driver.resonance_hz)
        q = float(driver.q_factor)
        r_peak = float(driver.impedance_peak_ohm)

        z_motional = r_peak / (1.0 + 1j * q * (freqs / f_s - f_s / freqs))
        result = (r_dc + 1j * omega * l_h + z_motional).astype(np.complex128)

    with _DRIVER_Z_CACHE_LOCK:
        _DRIVER_Z_CACHE[cache_key] = result
        if len(_DRIVER_Z_CACHE) > _MAX_Z_CACHE_ENTRIES:
            _DRIVER_Z_CACHE.popitem(last=False)
    return result


def evaluate_channel_circuit(
    freqs: np.ndarray,
    driver_z: np.ndarray,
    xover: CrossoverNetwork,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate voltage transfer function H_elec(f) = V_driver / V_in and input impedance Z_ch(f).

    Supports:
      - Stage 1 series (Rs || Cb) + Cs + (Ls + DCR_Ls)
      - Stage 1 shunt (Rp, Cp, Lp + DCR_Lp), Zobel (Rz + Cz), Notch (Rn + Ln + DCR_Ln + Cn)
      - Optional Stage 2 ladder (Cs2, Ls2 + DCR_Ls2, Cp2, Lp2 + DCR_Lp2) for 3rd/4th-order networks
      - Optional EST step-up transformer (primary DCR, leakage Lk, magnetizing Lm, turns ratio N)
    """
    freqs = np.asarray(freqs, dtype=float)
    driver_z = np.asarray(driver_z, dtype=np.complex128)
    omega = 2.0 * np.pi * freqs

    if not xover.enabled:
        return np.ones_like(driver_z, dtype=np.complex128), driver_z.copy()

    def _safe_inv(z: np.ndarray) -> np.ndarray:
        return 1.0 / np.where(np.abs(z) > 1e-12, z, 1e-12 + 0j)

    # Start at the driver terminals and fold backwards toward the input bus.
    z_node = driver_z.copy()
    h_total = np.ones_like(driver_z, dtype=np.complex128)

    # Optional EST step-up transformer between crossover output and driver
    tf = getattr(xover, "transformer", None)
    if tf is not None and tf.enabled:
        n_ratio = float(tf.turns_ratio)
        z_sec_ref = z_node / (n_ratio * n_ratio)
        z_mag = 1j * omega * (float(tf.magnetizing_l_mh) * 1e-3)
        y_par = _safe_inv(z_sec_ref) + _safe_inv(z_mag)
        z_par = _safe_inv(y_par)
        z_pri_ser = float(tf.primary_dcr_ohm) + 1j * omega * (float(tf.leakage_l_mh) * 1e-3)
        z_tf_in = z_pri_ser + z_par
        # V_sec / V_pri_in = N * (z_par / z_tf_in)
        h_tf = n_ratio * (z_par * _safe_inv(z_tf_in))
        h_total = h_total * h_tf
        z_node = z_tf_in

    # Optional Stage-2 ladder (shunt across driver/tf, then series)
    y_shunt2 = np.zeros_like(driver_z, dtype=np.complex128)
    if xover.stage2_shunt_c_uf is not None and xover.stage2_shunt_c_uf > 0:
        y_shunt2 = y_shunt2 + 1j * omega * (float(xover.stage2_shunt_c_uf) * 1e-6)
    if xover.stage2_shunt_l_mh is not None and xover.stage2_shunt_l_mh > 0:
        z_lp2 = float(xover.stage2_shunt_l_dcr_ohm) + 1j * omega * (float(xover.stage2_shunt_l_mh) * 1e-3)
        y_shunt2 = y_shunt2 + _safe_inv(z_lp2)
    if np.any(np.abs(y_shunt2) > 0.0):
        z_node = _safe_inv(_safe_inv(z_node) + y_shunt2)

    z_series2 = np.zeros_like(driver_z, dtype=np.complex128)
    if xover.stage2_series_l_mh is not None and xover.stage2_series_l_mh > 0:
        z_series2 = z_series2 + float(xover.stage2_series_l_dcr_ohm) + 1j * omega * (float(xover.stage2_series_l_mh) * 1e-3)
    if xover.stage2_series_c_uf is not None and xover.stage2_series_c_uf > 0:
        z_series2 = z_series2 + 1.0 / (1j * omega * (float(xover.stage2_series_c_uf) * 1e-6))
    if np.any(np.abs(z_series2) > 0.0):
        z_in2 = z_series2 + z_node
        h_total = h_total * (z_node * _safe_inv(z_in2))
        z_node = z_in2

    # Stage-1 shunt branches (parallel with z_node)
    y_shunt = np.zeros_like(driver_z, dtype=np.complex128)
    if xover.shunt_r_ohm is not None and xover.shunt_r_ohm > 0:
        y_shunt = y_shunt + 1.0 / float(xover.shunt_r_ohm)
    if xover.shunt_c_uf is not None and xover.shunt_c_uf > 0:
        y_shunt = y_shunt + 1j * omega * (float(xover.shunt_c_uf) * 1e-6)
    if xover.shunt_l_mh is not None and xover.shunt_l_mh > 0:
        z_lp = float(xover.shunt_l_dcr_ohm) + 1j * omega * (float(xover.shunt_l_mh) * 1e-3)
        y_shunt = y_shunt + _safe_inv(z_lp)

    # Optional Zobel branch: series Rz + Cz
    if (
        xover.zobel_r_ohm is not None
        and xover.zobel_r_ohm > 0
        and xover.zobel_c_uf is not None
        and xover.zobel_c_uf > 0
    ):
        z_zobel = float(xover.zobel_r_ohm) + 1.0 / (1j * omega * (float(xover.zobel_c_uf) * 1e-6))
        y_shunt = y_shunt + _safe_inv(z_zobel)

    # Optional Notch (series RLC trap, including DCR_Ln)
    if (
        xover.notch_l_mh is not None
        and xover.notch_l_mh > 0
        and xover.notch_c_uf is not None
        and xover.notch_c_uf > 0
    ):
        r_n = float(xover.notch_r_ohm or 0.0) + float(xover.notch_l_dcr_ohm)
        z_notch = (
            r_n
            + 1j * omega * (float(xover.notch_l_mh) * 1e-3)
            + 1.0 / (1j * omega * (float(xover.notch_c_uf) * 1e-6))
        )
        y_shunt = y_shunt + _safe_inv(z_notch)

    z_load = _safe_inv(_safe_inv(z_node) + y_shunt)

    # Stage-1 series branch: (Rs || Cb) + (Ls + DCR_Ls) + Cs
    r_s = float(xover.series_r_ohm)
    if r_s > 0.0 and xover.series_r_bypass_c_uf is not None and xover.series_r_bypass_c_uf > 0.0:
        z_series = _safe_inv(1.0 / r_s + 1j * omega * (float(xover.series_r_bypass_c_uf) * 1e-6))
    else:
        z_series = np.full_like(driver_z, r_s, dtype=np.complex128)
    if xover.series_l_mh is not None and xover.series_l_mh > 0:
        z_series = z_series + float(xover.series_l_dcr_ohm) + 1j * omega * (float(xover.series_l_mh) * 1e-3)
    if xover.series_c_uf is not None and xover.series_c_uf > 0:
        z_series = z_series + 1.0 / (1j * omega * (float(xover.series_c_uf) * 1e-6))

    z_total = z_series + z_load
    h_stage1 = z_load * _safe_inv(z_total)
    h_total = h_total * h_stage1
    return h_total.astype(np.complex128), z_total.astype(np.complex128)


def cutoff_frequency_hz(r_ohm: float, c_uf: Optional[float] = None, l_mh: Optional[float] = None) -> Optional[float]:
    """Helper to compute 1st-order RC or RL -3 dB cutoff frequency [Hz]."""
    if c_uf is not None and c_uf > 0 and r_ohm > 0:
        return 1.0 / (2.0 * np.pi * r_ohm * c_uf * 1e-6)
    if l_mh is not None and l_mh > 0 and r_ohm > 0:
        return r_ohm / (2.0 * np.pi * l_mh * 1e-3)
    return None
