"""Full IEM project frequency-response, group-delay, and impedance synthesizer."""

from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
import threading
from typing import Optional

_BASE_FR_CACHE: "OrderedDict[tuple, np.ndarray]" = OrderedDict()
_BASE_FR_CACHE_LOCK = threading.Lock()
_MAX_CACHE_ENTRIES = 256

_DAMPED_BA_CACHE: "OrderedDict[tuple, tuple[np.ndarray, np.ndarray]]" = OrderedDict()
_DAMPED_BA_CACHE_LOCK = threading.Lock()
_MAX_DAMPED_BA_CACHE = 256

_CHANNEL_CACHE: "OrderedDict[tuple, _ChannelResponse]" = OrderedDict()
_CHANNEL_CACHE_LOCK = threading.Lock()
_MAX_CHANNEL_CACHE = 512

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from iem_designer.models.acoustic import CouplerSpec, EnvironmentSpec
from iem_designer.models.driver import DriverSpec, DriverType
from iem_designer.models.project import DriverChannel, IEMProject

from .acoustics import (
    BA_DRIVER_Z_ACOUST_MKS,
    DD_DRIVER_Z_ACOUST_MKS,
    build_branch_abcd,
    evaluate_acoustic_path,
    evaluate_dd_cavity_coupling,
    evaluate_vent_transfer,
    solve_merged_junction,
    solve_parallel_canal_coupling,
)
from .circuit import driver_impedance, evaluate_channel_circuit
from .io_measurements import load_fr_file
from .phase import bode_phase_rad


def _interp_pchip_logx(freqs: np.ndarray, x_pts: np.ndarray, y_pts: np.ndarray) -> np.ndarray:
    """Smooth monotone-preserving PCHIP interpolation on a log10(freq) axis.

    Outside the measured range the end values are held: the cubic end pieces diverge quickly."""
    lx = np.log10(np.asarray(x_pts, dtype=float))
    ly = np.asarray(y_pts, dtype=float)
    order = np.argsort(lx)
    lx, ly = lx[order], ly[order]
    lx_u, idx_u = np.unique(lx, return_index=True)
    ly_u = ly[idx_u]
    if len(lx_u) < 2:
        return np.full_like(freqs, float(ly_u[0]), dtype=float)
    interpolator = PchipInterpolator(lx_u, ly_u)
    return np.asarray(interpolator(np.clip(np.log10(freqs), lx_u[0], lx_u[-1])), dtype=float)


def minimum_phase_from_magnitude(freqs: np.ndarray, mag_db: np.ndarray) -> np.ndarray:
    """Causal minimum phase [rad] of a magnitude response [dB] given at ascending `freqs`."""
    freqs = np.asarray(freqs, dtype=float)
    ln_mag = np.asarray(mag_db, dtype=float) * (np.log(10.0) / 20.0)
    # Acoustic roll-offs at the band edges stay within 4th order (24 dB/octave)
    return bode_phase_rad(np.log10(freqs), ln_mag, freqs, max_end_slope=4.0)


def _magnitude_only_response(freqs: np.ndarray, f_pts: np.ndarray, spl_pts: np.ndarray) -> np.ndarray:
    """Complex minimum-phase response of magnitude-only data, independent of the requested grid."""
    mag = 10.0 ** (_interp_pchip_logx(freqs, f_pts, spl_pts) / 20.0)
    f_lo, f_hi = float(np.min(f_pts)), float(np.max(f_pts))
    if f_hi <= f_lo:
        return mag.astype(np.complex128)
    grid = np.geomspace(f_lo, f_hi, 1025)
    phase = minimum_phase_from_magnitude(grid, _interp_pchip_logx(grid, f_pts, spl_pts))
    return mag * np.exp(1j * np.interp(np.log10(freqs), np.log10(grid), phase))


@dataclass
class SimulationResult:
    """Computed frequency response, phase, group delay, acoustic transfer, and impedance curves."""

    freqs: np.ndarray
    total_spl_db: np.ndarray
    total_phase_deg: np.ndarray
    total_group_delay_ms: np.ndarray
    total_impedance_ohm: np.ndarray
    total_impedance_phase_deg: np.ndarray
    channel_spl_db: dict[str, np.ndarray]
    channel_impedance_ohm: dict[str, np.ndarray]
    channel_acoustic_db: dict[str, np.ndarray] = field(default_factory=dict)
    total_current_ma: np.ndarray = field(default_factory=lambda: np.zeros(0))
    total_power_mw: np.ndarray = field(default_factory=lambda: np.zeros(0))
    drive_voltage_vrms: float = 1.0
    peak_spl_db: float = 0.0
    min_impedance_ohm: float = 0.0
    headroom_margin_db: float = 0.0
    total_pressure_complex: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.complex128))
    channel_pressure_complex: dict[str, np.ndarray] = field(default_factory=dict)


def base_driver_response(freqs: np.ndarray, driver: DriverSpec) -> np.ndarray:
    """Compute complex pressure response P_base(f) for 1 Vrms input (relative to 20 uPa).

    Priority:
      1. `driver.custom_fr_path` (user-imported CSV/TXT; uses measured phase or min-phase)
      2. `driver.use_measured_fr` and `driver.fr_points` (PCHIP on log-f + min-phase)
      3. Analytic 2nd-order Butterworth band-pass fallback
    """
    freqs = np.asarray(freqs, dtype=float)
    f_key = freqs.tobytes()
    custom_mtime = 0.0
    if driver.custom_fr_path:
        try:
            custom_mtime = Path(driver.custom_fr_path).stat().st_mtime
        except OSError:
            custom_mtime = -1.0
    cache_key = (
        f_key,
        driver.custom_fr_path or "",
        custom_mtime,
        bool(driver.use_measured_fr),
        tuple((float(p[0]), float(p[1])) for p in driver.fr_points) if (driver.use_measured_fr and driver.fr_points) else (),
        float(driver.low_cutoff_hz),
        float(driver.high_cutoff_hz),
        float(driver.sensitivity_db_spl_at_1v),
    )
    with _BASE_FR_CACHE_LOCK:
        cached = _BASE_FR_CACHE.get(cache_key)
        if cached is not None:
            _BASE_FR_CACHE.move_to_end(cache_key)
            return cached

    result: Optional[np.ndarray] = None
    if driver.custom_fr_path:
        try:
            f_m, spl_m, phase_m = load_fr_file(driver.custom_fr_path)
            if phase_m is not None:
                mag = 10.0 ** (_interp_pchip_logx(freqs, f_m, spl_m) / 20.0)
                ph = np.interp(np.log10(freqs), np.log10(f_m), np.unwrap(np.deg2rad(phase_m)))
                result = (mag * np.exp(1j * ph)).astype(np.complex128)
            else:
                result = _magnitude_only_response(freqs, f_m, spl_m)
        except Exception:
            pass

    if result is None and driver.use_measured_fr and driver.fr_points:
        px = np.array([pt[0] for pt in driver.fr_points], dtype=float)
        py = np.array([pt[1] for pt in driver.fr_points], dtype=float)
        result = _magnitude_only_response(freqs, px, py)

    if result is None:
        f_low = max(float(driver.low_cutoff_hz), 1.0)
        f_high = max(float(driver.high_cutoff_hz), f_low * 1.5)
        sens_lin = 10.0 ** (float(driver.sensitivity_db_spl_at_1v) / 20.0)

        # 2nd-order Butterworth-like high-pass and low-pass band shaping
        s_low = 1j * (freqs / f_low)
        h_hp = (s_low * s_low) / (s_low * s_low + np.sqrt(2.0) * s_low + 1.0)

        s_high = 1j * (freqs / f_high)
        h_lp = 1.0 / (s_high * s_high + np.sqrt(2.0) * s_high + 1.0)
        result = (sens_lin * h_hp * h_lp).astype(np.complex128)

    with _BASE_FR_CACHE_LOCK:
        _BASE_FR_CACHE[cache_key] = result
        if len(_BASE_FR_CACHE) > _MAX_CACHE_ENTRIES:
            _BASE_FR_CACHE.popitem(last=False)
    return result


_DAMPING_GRID_HZ = np.geomspace(20.0, 20000.0, 512)


def _damp_ba_resonance_db(
    freqs: np.ndarray,
    mag_db: np.ndarray,
    damper_ohm: float,
    pos_ratio: float,
    strength: float = 0.78,
    r0: float = 800.0,
) -> np.ndarray:
    """Apply mechanical damping of BA diaphragm resonance peaks by a downstream Knowles damper."""
    if damper_ohm <= 0.0 or freqs.size < 8:
        return mag_db
    f_span_oct = float(np.log2(max(float(freqs[-1]), 2.0) / max(float(freqs[0]), 1.0)))
    if f_span_oct < 0.5:
        return mag_db
    alpha = float(damper_ohm) / (float(damper_ohm) + float(r0))
    prox = 1.0 - 0.40 * float(np.clip(pos_ratio, 0.0, 1.0))
    pts_per_oct = float(freqs.size) / f_span_oct
    base = gaussian_filter1d(mag_db, sigma=max(pts_per_oct * 1.0, 2.0), mode="nearest")
    mask = np.clip((freqs - 600.0) / 400.0, 0.0, 1.0) * np.clip((12000.0 - freqs) / 2000.0, 0.0, 1.0)
    excess = np.maximum(0.0, mag_db - base) * mask
    return mag_db - (float(strength) * alpha * prox) * excess


@dataclass(frozen=True)
class _ChannelResponse:
    """Memoized single-channel terms, independent of polarity, gain, and the other channels."""

    z_driver: np.ndarray
    z_ch_abs: np.ndarray
    y_ch: np.ndarray
    p_elec: np.ndarray
    h_acoust: np.ndarray
    acoustic_db: np.ndarray
    z_src_acoust: float
    branch_abcd: Optional[tuple]


def _file_mtime(path: Optional[str]) -> float:
    if not path:
        return 0.0
    try:
        return Path(path).stat().st_mtime
    except OSError:
        return -1.0


def _channel_cache_key(
    freq_key: bytes,
    ch: DriverChannel,
    env: EnvironmentSpec,
    coupler: CouplerSpec,
    merged: bool,
) -> tuple:
    """Key covering every input of `_compute_channel_response`."""
    d = ch.driver
    ac = ch.acoustic
    return (
        freq_key,
        merged,
        d.id,
        d.driver_type,
        d.custom_fr_path,
        _file_mtime(d.custom_fr_path),
        d.custom_z_path,
        _file_mtime(d.custom_z_path),
        d.use_measured_fr,
        tuple(map(tuple, d.fr_points)),
        tuple(map(tuple, d.z_points)),
        d.sensitivity_db_spl_at_1v,
        d.dc_resistance_ohm,
        d.inductance_mh,
        d.resonance_hz,
        d.q_factor,
        d.impedance_peak_ohm,
        d.low_cutoff_hz,
        d.high_cutoff_hz,
        d.pkg_length_mm,
        ch.crossover.model_dump_json(),
        tuple((t.length_mm, t.inner_diameter_mm) for t in ac.tubes),
        ac.damper_resistance_ohm,
        ac.damper_position_ratio,
        tuple(ac.vent.__dict__.items()),
        tuple(ac.dd_cavity.__dict__.items()),
        tuple(ac.helmholtz_notch.__dict__.items()),
        tuple(env.__dict__.items()),
        tuple(coupler.__dict__.items()),
    )


def _channel_response(
    freqs: np.ndarray,
    freq_key: bytes,
    ch: DriverChannel,
    env: EnvironmentSpec,
    coupler: CouplerSpec,
    merged: bool,
) -> _ChannelResponse:
    """Cached `_compute_channel_response`: optimizer steps usually alter a single channel."""
    key = _channel_cache_key(freq_key, ch, env, coupler, merged)
    with _CHANNEL_CACHE_LOCK:
        cached = _CHANNEL_CACHE.get(key)
        if cached is not None:
            _CHANNEL_CACHE.move_to_end(key)
            return cached
    out = _compute_channel_response(freqs, ch, env, coupler, merged)
    with _CHANNEL_CACHE_LOCK:
        _CHANNEL_CACHE[key] = out
        if len(_CHANNEL_CACHE) > _MAX_CHANNEL_CACHE:
            _CHANNEL_CACHE.popitem(last=False)
    return out


def _compute_channel_response(
    freqs: np.ndarray,
    ch: DriverChannel,
    env: EnvironmentSpec,
    coupler: CouplerSpec,
    merged: bool,
) -> _ChannelResponse:
    n = freqs.shape[0]
    is_ba = ch.driver.driver_type == DriverType.BA
    z_src_acoust = (
        BA_DRIVER_Z_ACOUST_MKS
        if ch.driver.driver_type in (DriverType.BA, DriverType.EST)
        else DD_DRIVER_Z_ACOUST_MKS
    )
    z_d = driver_impedance(freqs, ch.driver)
    p_base = base_driver_response(freqs, ch.driver)
    if is_ba and ch.acoustic.damper_resistance_ohm > 0.0:
        d_key = (
            freqs.tobytes(),
            ch.driver.id,
            ch.driver.custom_fr_path or "",
            ch.driver.custom_z_path or "",
            bool(ch.driver.use_measured_fr),
            tuple(map(tuple, ch.driver.fr_points)),
            tuple(map(tuple, ch.driver.z_points)),
            _file_mtime(ch.driver.custom_fr_path),
            _file_mtime(ch.driver.custom_z_path),
            float(ch.driver.sensitivity_db_spl_at_1v),
            float(ch.driver.dc_resistance_ohm),
            float(ch.driver.inductance_mh),
            float(ch.driver.resonance_hz),
            float(ch.driver.q_factor),
            float(ch.driver.impedance_peak_ohm),
            float(ch.driver.low_cutoff_hz),
            float(ch.driver.high_cutoff_hz),
            round(float(ch.acoustic.damper_resistance_ohm), 4),
            round(float(ch.acoustic.damper_position_ratio), 4),
        )
        with _DAMPED_BA_CACHE_LOCK:
            d_cached = _DAMPED_BA_CACHE.get(d_key)
            if d_cached is not None:
                _DAMPED_BA_CACHE.move_to_end(d_key)
        if d_cached is not None:
            p_base, z_d = d_cached
        else:
            # Damping is derived on a fixed grid, so optimizer and display grids agree
            damper = (ch.acoustic.damper_resistance_ohm, ch.acoustic.damper_position_ratio)
            log_f, log_grid = np.log10(freqs), np.log10(_DAMPING_GRID_HZ)
            pb_db = 20.0 * np.log10(np.maximum(np.abs(base_driver_response(_DAMPING_GRID_HZ, ch.driver)), 1e-12))
            pb_change = _damp_ba_resonance_db(_DAMPING_GRID_HZ, pb_db, *damper) - pb_db
            pb_phase = minimum_phase_from_magnitude(_DAMPING_GRID_HZ, pb_change)
            p_base = (
                p_base
                * 10.0 ** (np.interp(log_f, log_grid, pb_change) / 20.0)
                * np.exp(1j * np.interp(log_f, log_grid, pb_phase))
            )
            z_db = 20.0 * np.log10(np.maximum(np.abs(driver_impedance(_DAMPING_GRID_HZ, ch.driver)), 0.5))
            z_change = _damp_ba_resonance_db(_DAMPING_GRID_HZ, z_db, *damper, strength=0.65) - z_db
            z_d = z_d * 10.0 ** (np.interp(log_f, log_grid, z_change) / 20.0)
            with _DAMPED_BA_CACHE_LOCK:
                _DAMPED_BA_CACHE[d_key] = (p_base, z_d)
                if len(_DAMPED_BA_CACHE) > _MAX_DAMPED_BA_CACHE:
                    _DAMPED_BA_CACHE.popitem(last=False)

    h_dd_cav = np.ones(n, dtype=np.complex128)
    if ch.acoustic.dd_cavity.enabled:
        h_dd_cav, h_dd_mech = evaluate_dd_cavity_coupling(
            freqs,
            ch.acoustic.dd_cavity,
            resonance_hz=ch.driver.resonance_hz,
            q_factor=ch.driver.q_factor,
            pkg_length_mm=ch.driver.pkg_length_mm,
            env=env,
        )
        omega_ch = 2.0 * np.pi * freqs
        z_blocked = float(ch.driver.dc_resistance_ohm) + 1j * omega_ch * (float(ch.driver.inductance_mh) * 1e-3)
        z_motional = z_d - z_blocked
        z_d_coupled = z_blocked + z_motional * h_dd_mech
        r_floor = 0.5 * float(ch.driver.dc_resistance_ohm)
        z_d = np.maximum(np.real(z_d_coupled), r_floor) + 1j * np.imag(z_d_coupled)

    h_elec, z_ch = evaluate_channel_circuit(freqs, z_d, ch.crossover)
    h_vent = evaluate_vent_transfer(freqs, ch.acoustic.vent, env=env) * h_dd_cav

    h_path = evaluate_acoustic_path(
        freqs, ch.acoustic, coupler=coupler, env=env, driver_z_acoust_mks=z_src_acoust
    )
    return _ChannelResponse(
        z_driver=z_d,
        z_ch_abs=np.abs(z_ch),
        y_ch=1.0 / np.where(np.abs(z_ch) > 1e-12, z_ch, 1e-12 + 0j),
        p_elec=h_elec * h_vent * p_base,
        h_acoust=h_path,
        acoustic_db=20.0 * np.log10(np.maximum(np.abs(h_path * h_vent), 1e-12)),
        z_src_acoust=z_src_acoust,
        branch_abcd=build_branch_abcd(freqs, ch.acoustic, env=env) if merged else None,
    )


def channel_driver_impedance(project: IEMProject, ch: DriverChannel, freqs: np.ndarray) -> np.ndarray:
    """Complex driver impedance as simulated in `ch`, including damper and DD cavity effects."""
    freqs = np.asarray(freqs, dtype=float)
    return _channel_response(freqs, freqs.tobytes(), ch, project.environment, project.coupler, False).z_driver.copy()


def simulate_project(
    project: IEMProject,
    freqs: Optional[np.ndarray] = None,
    residual_only: bool = False,
    need_group_delay: bool = True,
) -> SimulationResult:
    """Simulate full multi-driver IEM response including source impedance loading.

    `residual_only=True` is for optimizer inner loops: it fills only SPL, impedance magnitude and
    complex pressures (plus group delay when `need_group_delay`), with values identical to a full run.
    """
    if freqs is None:
        freqs = np.geomspace(20.0, 20000.0, 512)
    else:
        freqs = np.asarray(freqs, dtype=float)

    n = freqs.shape[0]
    any_solo = any(ch.solo for ch in project.channels)
    active_channels = [
        ch for ch in project.channels if (ch.solo if any_solo else ch.enabled)
    ]

    channel_spl_db: dict[str, np.ndarray] = {}
    channel_impedance_ohm: dict[str, np.ndarray] = {}
    channel_acoustic_db: dict[str, np.ndarray] = {}

    if not active_channels:
        return SimulationResult(
            freqs=freqs,
            total_spl_db=np.full(n, -60.0),
            total_phase_deg=np.zeros(n),
            total_group_delay_ms=np.zeros(n),
            total_impedance_ohm=np.full(n, 1e6),
            total_impedance_phase_deg=np.zeros(n),
            channel_spl_db=channel_spl_db,
            channel_impedance_ohm=channel_impedance_ohm,
            channel_acoustic_db=channel_acoustic_db,
        )

    # First pass: compute per-channel electrical responses and prepare Direct vs Y-merged paths
    y_total = np.zeros(n, dtype=np.complex128)
    per_channel_direct: list[tuple[str, np.ndarray, tuple, np.ndarray, float, float]] = []
    merge_groups: dict[str, list[tuple[str, tuple, np.ndarray, float]]] = {}

    freq_key = freqs.tobytes()
    for ch in active_channels:
        grp = ch.acoustic.merge_group
        merged = bool(grp) and grp != "Direct" and project.shared_nozzle.enabled
        resp = _channel_response(freqs, freq_key, ch, project.environment, project.coupler, merged)

        polarity = -1.0 if ch.invert_polarity else 1.0
        gain_lin = 10.0 ** (float(ch.gain_offset_db) / 20.0)
        p_elec_scaled = resp.p_elec * polarity * gain_lin

        y_total = y_total + resp.y_ch
        if not residual_only:
            # Copies keep callers from mutating the cached arrays
            channel_impedance_ohm[ch.id] = resp.z_ch_abs.copy()
            channel_acoustic_db[ch.id] = resp.acoustic_db.copy()
        r_exit = max(float(ch.acoustic.tubes[-1].inner_diameter_mm) * 0.5e-3, 0.1e-3) if ch.acoustic.tubes else 0.0
        if merged:
            merge_groups.setdefault(grp, []).append((ch.id, resp.branch_abcd, p_elec_scaled, resp.z_src_acoust, r_exit))
        else:
            abcd_dir = (
                build_branch_abcd(freqs, ch.acoustic, env=project.environment)
                if len(active_channels) >= 2 and ch.acoustic.tubes
                else None
            )
            per_channel_direct.append((ch.id, p_elec_scaled * resp.h_acoust, abcd_dir, p_elec_scaled, resp.z_src_acoust, r_exit))

    # Effective source impedance = amp Zout + cable parasitic R + j*w*L
    omega = 2.0 * np.pi * freqs
    z_total = 1.0 / np.where(np.abs(y_total) > 1e-12, y_total, 1e-12 + 0j)
    z_src_eff = (
        float(project.source_impedance_ohm)
        + float(project.cable.resistance_ohm)
        + 1j * omega * (float(project.cable.inductance_uh) * 1e-6)
    )
    v_drive = float(project.drive_voltage_vrms)
    h_src = z_total / np.where(np.abs(z_total + z_src_eff) > 1e-12, z_total + z_src_eff, 1e-12 + 0j)

    p_total = np.zeros(n, dtype=np.complex128)
    channel_pressure_complex: dict[str, np.ndarray] = {}
    coupled_direct = [it for it in per_channel_direct if it[2] is not None]
    if len(coupled_direct) >= 2:
        c_pressures = solve_parallel_canal_coupling(
            freqs,
            [it[2] for it in coupled_direct],
            [h_src * it[3] * v_drive for it in coupled_direct],
            [it[4] for it in coupled_direct],
            [it[5] for it in coupled_direct],
            coupler=project.coupler,
            env=project.environment,
        )
        coupled_map = {it[0]: p_c for it, p_c in zip(coupled_direct, c_pressures)}
    else:
        coupled_map = {}

    for ch_id, p_ch_ideal, _abcd, _p_el, _z_s, _r_e in per_channel_direct:
        p_ch = coupled_map.get(ch_id)
        if p_ch is None:
            p_ch = h_src * p_ch_ideal * v_drive
        p_total = p_total + p_ch
        channel_pressure_complex[ch_id] = p_ch
        if not residual_only:
            channel_spl_db[ch_id] = 20.0 * np.log10(np.maximum(np.abs(p_ch), 1e-12))

    # Solve true N-branch acoustic Y-junctions for merged groups
    for grp, items in merge_groups.items():
        ids = [it[0] for it in items]
        abcds = [it[1] for it in items]
        pressures = [h_src * it[2] * v_drive for it in items]
        p_grp_total, contribs = solve_merged_junction(
            freqs, abcds, pressures, project.shared_nozzle,
            coupler=project.coupler, env=project.environment,
            driver_z_acoust_mks=[it[3] for it in items],
            branch_exit_radii_m=[it[4] for it in items],
        )
        p_total = p_total + p_grp_total
        for ch_id, p_ch in zip(ids, contribs):
            channel_pressure_complex[ch_id] = p_ch
            if not residual_only:
                channel_spl_db[ch_id] = 20.0 * np.log10(np.maximum(np.abs(p_ch), 1e-12))

    total_spl_db = 20.0 * np.log10(np.maximum(np.abs(p_total), 1e-12))
    empty = np.zeros(0)
    if residual_only and not need_group_delay:
        total_group_delay_ms = empty
    elif n >= 2:
        phase_rad_unwrapped = np.unwrap(np.angle(p_total))
        dphi_df = np.gradient(phase_rad_unwrapped, freqs)
        total_group_delay_ms = (-dphi_df / (2.0 * np.pi)) * 1000.0
    else:
        total_group_delay_ms = np.zeros(n)

    total_z_mag = np.abs(z_total)
    if residual_only:
        return SimulationResult(
            freqs=freqs,
            total_spl_db=total_spl_db,
            total_phase_deg=empty,
            total_group_delay_ms=total_group_delay_ms,
            total_impedance_ohm=total_z_mag,
            total_impedance_phase_deg=empty,
            channel_spl_db={},
            channel_impedance_ohm={},
            drive_voltage_vrms=v_drive,
            min_impedance_ohm=float(np.min(total_z_mag)),
            total_pressure_complex=p_total,
            channel_pressure_complex=channel_pressure_complex,
        )

    total_phase_deg = np.rad2deg(np.angle(p_total))
    total_z_phase = np.rad2deg(np.angle(z_total))

    # Electrical drive telemetry
    i_complex = v_drive / np.where(np.abs(z_total + z_src_eff) > 1e-12, z_total + z_src_eff, 1e-12 + 0j)
    v_load = i_complex * z_total
    total_current_ma = np.abs(i_complex) * 1000.0
    total_power_mw = np.maximum(np.real(v_load * np.conj(i_complex)) * 1000.0, 0.0)
    peak_spl = float(np.max(total_spl_db))
    min_z = float(np.min(total_z_mag))
    headroom_db = 130.0 - peak_spl

    return SimulationResult(
        freqs=freqs,
        total_spl_db=total_spl_db,
        total_phase_deg=total_phase_deg,
        total_group_delay_ms=total_group_delay_ms,
        total_impedance_ohm=total_z_mag,
        total_impedance_phase_deg=total_z_phase,
        channel_spl_db=channel_spl_db,
        channel_impedance_ohm=channel_impedance_ohm,
        channel_acoustic_db=channel_acoustic_db,
        total_current_ma=total_current_ma,
        total_power_mw=total_power_mw,
        drive_voltage_vrms=v_drive,
        peak_spl_db=peak_spl,
        min_impedance_ohm=min_z,
        headroom_margin_db=headroom_db,
        total_pressure_complex=p_total,
        channel_pressure_complex=channel_pressure_complex,
    )


def compute_target_error_stats(
    freqs: np.ndarray,
    spl_db: np.ndarray,
    target_db: np.ndarray,
) -> dict:
    """Compute overall RMSE, max absolute error, and band-average deviations vs target."""
    freqs = np.asarray(freqs, dtype=float)
    err = np.asarray(spl_db, dtype=float) - np.asarray(target_db, dtype=float)

    mask_main = (freqs >= 30.0) & (freqs <= 16000.0)
    if not np.any(mask_main):
        mask_main = np.ones_like(freqs, dtype=bool)
    e_main = err[mask_main]

    bands = [
        ("Sub-bass (20–60 Hz)", 20.0, 60.0),
        ("Bass (60–250 Hz)", 60.0, 250.0),
        ("Mid (250–1.5k Hz)", 250.0, 1500.0),
        ("Upper-mid (1.5–5k Hz)", 1500.0, 5000.0),
        ("Treble (5–16k Hz)", 5000.0, 16000.0),
    ]
    band_means: dict[str, float] = {}
    for label, f_lo, f_hi in bands:
        m = (freqs >= f_lo) & (freqs <= f_hi)
        band_means[label] = float(np.mean(err[m])) if np.any(m) else 0.0

    return {
        "rmse_db": float(np.sqrt(np.mean(e_main * e_main))),
        "max_abs_error_db": float(np.max(np.abs(e_main))),
        "mean_bias_db": float(np.mean(e_main)),
        "band_means_db": band_means,
    }
