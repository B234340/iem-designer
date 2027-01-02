"""Precision 1D acoustic transmission-line (Zwikker-Kosten) and coupler solver.

Includes:
  - Exact Zwikker-Kosten visco-thermal boundary layer via Bessel functions J0, J1
    (with smooth asymptotic switch for high shear number to prevent overflow).
  - Temperature & barometric-pressure dependent air density, sound speed, and viscosity.
  - Karal/Ingard step-discontinuity acoustic inertance between mismatched bore segments.
  - Acoustic damper mesh resistance + minor reactive mesh inertance.
  - IEC 60318-4 (IEC 711) / B&K 5128 multi-cavity coupler termination with insertion depth
    and eartip seal leak modeling.
  - True N-branch acoustic Y-junction solver capturing driver-to-driver acoustic loading.
"""

from collections import OrderedDict
import threading
from typing import Optional

import numpy as np

_COUPLER_Y_CACHE: "OrderedDict[tuple, tuple[np.ndarray, np.ndarray]]" = OrderedDict()
_COUPLER_Y_CACHE_LOCK = threading.Lock()
_MAX_COUPLER_CACHE = 128

_BRANCH_ABCD_CACHE: "OrderedDict[tuple, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]" = OrderedDict()
_BRANCH_ABCD_CACHE_LOCK = threading.Lock()
_MAX_BRANCH_CACHE = 512

_REF_SPOUT_CACHE: "OrderedDict[tuple, np.ndarray]" = OrderedDict()
_REF_SPOUT_CACHE_LOCK = threading.Lock()
_MAX_REF_SPOUT_CACHE = 64


_TUBE_PROP_CACHE: "OrderedDict[tuple, tuple[np.ndarray, np.ndarray]]" = OrderedDict()
_TUBE_PROP_CACHE_LOCK = threading.Lock()
_MAX_TUBE_PROP_CACHE = 256


def _freq_cache_key(freqs: np.ndarray) -> bytes:
    """Exact key: grids sharing only length and endpoints (linear vs log) must not collide."""
    return freqs.tobytes()

from iem_designer.models.acoustic import (
    AcousticPath,
    CouplerSpec,
    DDCavitySpec,
    EnvironmentSpec,
    HelmholtzNotchSpec,
    SharedNozzleBore,
    TubeSegment,
    VentSpec,
)

from .native_accel import (
    has_native_propagation,
    is_native_enabled,
    native_eval_branch_abcd,
    native_eval_branch_abcd_prop,
    native_tube_abcd,
    native_tube_propagation,
)

# Reference air constants (dry air, 23 °C, 101.325 kPa)
RHO_AIR = 1.192  # kg/m^3
C_SOUND = 345.0  # m/s
PRANDTL = 0.71
GAMMA = 1.4
R_SPECIFIC_AIR = 287.058  # J/(kg*K)

# IEC 60318-4 (711) reference ear simulator volumes
IEC711_VOLUME_M3 = 1.26e-6

# Knowles catalog acoustic ohm (CGS-like) -> MKS acoustic ohm (Pa*s/m^3)
KNOWLES_TO_MKS = 1.0e5

# Representative acoustic source output impedances (MKS acoustic Ohm)
DEFAULT_DRIVER_Z_ACOUST_MKS = 1.2e8
BA_DRIVER_Z_ACOUST_MKS = 4.0e8
DD_DRIVER_Z_ACOUST_MKS = DEFAULT_DRIVER_Z_ACOUST_MKS

ABCD = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def air_properties(env: Optional[EnvironmentSpec] = None) -> tuple[float, float, float]:
    """Return `(rho [kg/m^3], c [m/s], mu [Pa*s])` for given ambient temperature & pressure."""
    t_c = float(env.temperature_c) if env is not None else 23.0
    p_kpa = float(env.pressure_kpa) if env is not None else 101.325
    t_k = t_c + 273.15
    p_pa = p_kpa * 1000.0

    rho = p_pa / (R_SPECIFIC_AIR * t_k)
    c = float(np.sqrt(GAMMA * R_SPECIFIC_AIR * t_k))
    # Sutherland's law for dynamic viscosity of dry air
    t0 = 291.15
    mu0 = 1.827e-5
    s_const = 120.0
    mu = float(mu0 * ((t0 + s_const) / (t_k + s_const)) * ((t_k / t0) ** 1.5))
    return float(rho), c, mu


def _zk_viscous_factor(z: np.ndarray) -> np.ndarray:
    """Compute Zwikker-Kosten factor `F(z) = 2 * J1(z) / (z * J0(z))` with overflow safety."""
    from scipy.special import jv  # deferred: only needed when the native kernel is unavailable

    abs_z = np.abs(z)
    out = np.empty_like(z, dtype=np.complex128)
    small = abs_z < 35.0
    if np.any(small):
        zs = z[small]
        j0 = jv(0, zs)
        j1 = jv(1, zs)
        safe_denom = np.where(np.abs(zs * j0) > 1e-30, zs * j0, 1e-30 + 0j)
        out[small] = 2.0 * j1 / safe_denom
    if np.any(~small):
        zl = z[~small]
        # Large-|z| asymptotic expansion in the upper half-plane (Im(z) > 0):
        # J1(z) / J0(z) -> +j  =>  2 * J1(z) / (z * J0(z)) -> 2j / z
        sign = np.where(np.imag(zl) >= 0.0, 1j, -1j)
        out[~small] = 2.0 * sign / zl
    return out


def _tube_propagation(
    freqs: np.ndarray,
    radius_m: float,
    rho: float,
    c: float,
    mu: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return cached `(gamma, z_char)` for a bore radius.

    The Bessel evaluation dominates the tube model but does not depend on tube length, so bore-length
    and damper changes (most optimizer steps) can reuse it.
    """
    native = is_native_enabled()
    cache_key = (native, _freq_cache_key(freqs), float(radius_m), float(rho), float(c), float(mu))
    with _TUBE_PROP_CACHE_LOCK:
        cached = _TUBE_PROP_CACHE.get(cache_key)
        if cached is not None:
            _TUBE_PROP_CACHE.move_to_end(cache_key)
            return cached

    out = native_tube_propagation(freqs, radius_m, rho, c, mu) if native else None
    if out is None:
        out = _tube_propagation_py(freqs, radius_m, rho, c, mu)
    with _TUBE_PROP_CACHE_LOCK:
        _TUBE_PROP_CACHE[cache_key] = out
        if len(_TUBE_PROP_CACHE) > _MAX_TUBE_PROP_CACHE:
            _TUBE_PROP_CACHE.popitem(last=False)
    return out


def _tube_propagation_py(
    freqs: np.ndarray,
    radius_m: float,
    rho: float,
    c: float,
    mu: float,
) -> tuple[np.ndarray, np.ndarray]:
    """SciPy reference implementation of the Zwikker-Kosten propagation terms."""
    omega = 2.0 * np.pi * freqs
    area = np.pi * radius_m * radius_m

    # Shear wavenumber s = r * sqrt(rho * omega / mu)
    s_v = radius_m * np.sqrt(rho * omega / mu)
    s_t = s_v * np.sqrt(PRANDTL)

    # Complex radial wavenumbers in upper half-plane: k = sqrt(-j) * s / r
    sqrt_neg_j = np.exp(-0.25j * np.pi)
    z_v = sqrt_neg_j * s_v
    z_t = sqrt_neg_j * s_t

    f_v = _zk_viscous_factor(z_v)
    f_t = _zk_viscous_factor(z_t)

    # Series impedance per unit length & shunt admittance per unit length
    denom_v = np.where(np.abs(1.0 - f_v) > 1e-12, 1.0 - f_v, 1e-12 + 0j)
    z_per_m = (1j * omega * rho / area) / denom_v
    y_per_m = (1j * omega * area / (rho * c * c)) * (1.0 + (GAMMA - 1.0) * f_t)

    gamma_prop = np.sqrt(z_per_m * y_per_m)
    z_char = np.sqrt(z_per_m / np.where(np.abs(y_per_m) > 1e-30, y_per_m, 1e-30 + 0j))
    return gamma_prop, z_char

def _tube_abcd(
    freqs: np.ndarray,
    length_m: float,
    radius_m: float,
    rho: float = RHO_AIR,
    c: float = C_SOUND,
    mu: float = 1.827e-5,
) -> ABCD:
    """Return ABCD transfer matrix elements using exact Zwikker-Kosten cylindrical wave model."""
    if is_native_enabled():
        res = native_tube_abcd(freqs, length_m, radius_m, rho, c, mu)
        if res is not None:
            return res

    gamma_prop, z_char = _tube_propagation(freqs, radius_m, rho, c, mu)
    gl = gamma_prop * length_m
    # Guard extreme attenuation args against cosh/sinh overflow
    gl = np.complex128(np.clip(np.real(gl), -60.0, 60.0)) + 1j * np.imag(gl)

    a = np.cosh(gl)
    b = z_char * np.sinh(gl)
    c_el = np.sinh(gl) / np.where(np.abs(z_char) > 1e-18, z_char, 1e-18 + 0j)
    d = a
    return a, b, c_el, d


def _series_z_abcd(z: np.ndarray) -> ABCD:
    ones = np.ones_like(z, dtype=np.complex128)
    zeros = np.zeros_like(z, dtype=np.complex128)
    return ones, z, zeros, ones


def _step_discontinuity_abcd(freqs: np.ndarray, r1_m: float, r2_m: float, rho: float) -> ABCD:
    """Karal/Ingard series acoustic inertance for a sudden diameter step between tubes."""
    r_min = min(r1_m, r2_m)
    r_max = max(r1_m, r2_m)
    if r_max <= 1e-9 or abs(r_max - r_min) / r_max < 0.03:
        ones = np.ones_like(freqs, dtype=np.complex128)
        zeros = np.zeros_like(freqs, dtype=np.complex128)
        return ones, zeros, zeros, ones
    ratio = r_min / r_max
    m_step = (8.0 * rho / (3.0 * np.pi * np.pi * r_min)) * (1.0 - ratio)
    omega = 2.0 * np.pi * freqs
    return _series_z_abcd(1j * omega * m_step)


def _damper_abcd(freqs: np.ndarray, r_knowles: float, radius_m: float, rho: float) -> ABCD:
    """Knowles acoustic damper: flow resistance plus small fine-mesh inertance."""
    r_mks = float(r_knowles) * KNOWLES_TO_MKS
    area = max(np.pi * radius_m * radius_m, 1e-9)
    # Approximate woven-screen inertance (~20 um effective thickness factor)
    m_mesh = rho * 2.5e-5 / area
    omega = 2.0 * np.pi * freqs
    z_d = r_mks + 1j * omega * m_mesh
    return _series_z_abcd(z_d.astype(np.complex128))


def _matmul_abcd(m1: ABCD, m2: ABCD) -> ABCD:
    a1, b1, c1, d1 = m1
    a2, b2, c2, d2 = m2
    return (
        a1 * a2 + b1 * c2,
        a1 * b2 + b1 * d2,
        c1 * a2 + d1 * c2,
        c1 * b2 + d1 * d2,
    )


def _helmholtz_shunt_abcd(
    freqs: np.ndarray,
    h_spec: HelmholtzNotchSpec,
    rho: float,
    c: float,
) -> ABCD:
    """Acoustic shunt ABCD matrix for a side-branch Helmholtz resonator notch."""
    d_m = max(float(h_spec.neck_diameter_mm) * 1e-3, 0.2e-3)
    l_eff_m = max(float(h_spec.neck_length_mm) * 1e-3 + 0.85 * d_m, 0.2e-3)
    area_m2 = float(np.pi * (0.5 * d_m) ** 2)
    v_m3 = max(float(h_spec.cavity_volume_mm3) * 1e-9, 1e-10)
    m_h = (rho * l_eff_m) / area_m2
    c_h = v_m3 / max(rho * c * c, 1e-6)
    r_h = max(float(h_spec.damping_ohm), 0.0) * KNOWLES_TO_MKS
    omega = 2.0 * np.pi * freqs
    z_h = r_h + 1j * omega * m_h + 1.0 / (1j * omega * c_h)
    y_h = 1.0 / np.where(np.abs(z_h) > 1e-12, z_h, 1e-12 + 0j)
    ones = np.ones_like(y_h, dtype=np.complex128)
    zeros = np.zeros_like(y_h, dtype=np.complex128)
    return (ones, zeros, y_h.astype(np.complex128), ones)


def _identity_abcd(n: int) -> ABCD:
    return (
        np.ones(n, dtype=np.complex128),
        np.zeros(n, dtype=np.complex128),
        np.zeros(n, dtype=np.complex128),
        np.ones(n, dtype=np.complex128),
    )


def build_branch_abcd(
    freqs: np.ndarray,
    path: AcousticPath,
    env: Optional[EnvironmentSpec] = None,
) -> ABCD:
    """Assemble exact Zwikker-Kosten ABCD matrix for a multi-segment bore + damper."""
    rho, c, mu = air_properties(env)
    hn = path.helmholtz_notch
    cache_key = (
        _freq_cache_key(freqs),
        tuple((float(seg.length_mm), float(seg.inner_diameter_mm)) for seg in path.tubes),
        float(path.damper_resistance_ohm),
        float(path.damper_position_ratio),
        bool(hn.enabled),
        float(hn.neck_diameter_mm),
        float(hn.neck_length_mm),
        float(hn.cavity_volume_mm3),
        float(hn.position_ratio),
        float(hn.damping_ohm),
        float(rho),
        float(c),
        float(mu),
    )
    with _BRANCH_ABCD_CACHE_LOCK:
        cached = _BRANCH_ABCD_CACHE.get(cache_key)
        if cached is not None:
            _BRANCH_ABCD_CACHE.move_to_end(cache_key)
            return cached

    if is_native_enabled() and not hn.enabled:
        seg_lens_m = np.array([float(seg.length_mm) * 1e-3 for seg in path.tubes], dtype=np.float64)
        seg_rads_m = np.array([max(float(seg.inner_diameter_mm) * 0.5e-3, 0.1e-3) for seg in path.tubes], dtype=np.float64)
        if has_native_propagation():
            res = native_eval_branch_abcd_prop(
                freqs,
                seg_lens_m,
                seg_rads_m,
                [_tube_propagation(freqs, float(r), rho, c, mu) for r in seg_rads_m],
                float(path.damper_resistance_ohm),
                float(path.damper_position_ratio),
                rho,
            )
        else:  # kernel built before v7
            res = native_eval_branch_abcd(
                freqs,
                seg_lens_m,
                seg_rads_m,
                float(path.damper_resistance_ohm),
                float(path.damper_position_ratio),
                rho,
                c,
                mu,
            )
        if res is not None:
            with _BRANCH_ABCD_CACHE_LOCK:
                _BRANCH_ABCD_CACHE[cache_key] = res
                if len(_BRANCH_ABCD_CACHE) > _MAX_BRANCH_CACHE:
                    _BRANCH_ABCD_CACHE.popitem(last=False)
            return res

    n = freqs.shape[0]
    m_total = _identity_abcd(n)

    damper_inserted = float(path.damper_resistance_ohm) <= 0.0
    hn_inserted = not hn.enabled
    total_len_mm = sum(t.length_mm for t in path.tubes)
    damper_target_mm = float(np.clip(path.damper_position_ratio, 0.0, 1.0)) * total_len_mm
    hn_target_mm = float(np.clip(hn.position_ratio, 0.0, 1.0)) * total_len_mm
    accumulated_mm = 0.0
    prev_radius_m: Optional[float] = None

    for seg in path.tubes:
        seg_len_mm = float(seg.length_mm)
        radius_m = max(float(seg.inner_diameter_mm) * 0.5e-3, 0.1e-3)

        if prev_radius_m is not None:
            m_total = _matmul_abcd(m_total, _step_discontinuity_abcd(freqs, prev_radius_m, radius_m, rho))

        seg_start = accumulated_mm
        seg_end = accumulated_mm + seg_len_mm

        events: list[tuple[float, str]] = []
        if not damper_inserted and seg_start <= damper_target_mm <= seg_end:
            events.append((damper_target_mm, "damper"))
        if not hn_inserted and seg_start <= hn_target_mm <= seg_end:
            events.append((hn_target_mm, "hn"))

        if events:
            events.sort(key=lambda e: e[0])
            cursor_mm = seg_start
            for ev_pos_mm, ev_kind in events:
                sub_mm = max(ev_pos_mm - cursor_mm, 0.0)
                if sub_mm > 1e-4:
                    m_total = _matmul_abcd(m_total, _tube_abcd(freqs, sub_mm * 1e-3, radius_m, rho, c, mu))
                if ev_kind == "damper":
                    m_total = _matmul_abcd(m_total, _damper_abcd(freqs, path.damper_resistance_ohm, radius_m, rho))
                    damper_inserted = True
                else:
                    m_total = _matmul_abcd(m_total, _helmholtz_shunt_abcd(freqs, hn, rho, c))
                    hn_inserted = True
                cursor_mm = ev_pos_mm
            tail_mm = max(seg_end - cursor_mm, 0.0)
            if tail_mm > 1e-4:
                m_total = _matmul_abcd(m_total, _tube_abcd(freqs, tail_mm * 1e-3, radius_m, rho, c, mu))
        else:
            m_total = _matmul_abcd(m_total, _tube_abcd(freqs, seg_len_mm * 1e-3, radius_m, rho, c, mu))

        accumulated_mm = seg_end
        prev_radius_m = radius_m

    if not damper_inserted and float(path.damper_resistance_ohm) > 0.0:
        ref_r = prev_radius_m if prev_radius_m is not None else 0.75e-3
        m_total = _matmul_abcd(m_total, _damper_abcd(freqs, path.damper_resistance_ohm, ref_r, rho))

    if not hn_inserted:
        m_total = _matmul_abcd(m_total, _helmholtz_shunt_abcd(freqs, hn, rho, c))

    with _BRANCH_ABCD_CACHE_LOCK:
        _BRANCH_ABCD_CACHE[cache_key] = m_total
        if len(_BRANCH_ABCD_CACHE) > _MAX_BRANCH_CACHE:
            _BRANCH_ABCD_CACHE.popitem(last=False)
    return m_total


def coupler_load_admittance(
    freqs: np.ndarray,
    coupler: Optional[CouplerSpec] = None,
    rho: float = RHO_AIR,
    c: float = C_SOUND,
    mu: float = 1.827e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(Y_load [m^3/(Pa*s)], H_canal_relative)` for the selected ear simulator."""
    spec = coupler or CouplerSpec()
    cache_key = (
        _freq_cache_key(freqs),
        spec.coupler_type,
        float(spec.insertion_depth_mm),
        float(spec.seal_leak_ratio),
        float(rho),
        float(c),
        float(mu),
    )
    with _COUPLER_Y_CACHE_LOCK:
        cached = _COUPLER_Y_CACHE.get(cache_key)
        if cached is not None:
            _COUPLER_Y_CACHE.move_to_end(cache_key)
            return cached

    omega = 2.0 * np.pi * freqs
    bulk = rho * c * c

    if spec.coupler_type == "simple":
        c_vol = IEC711_VOLUME_M3 / bulk
        y_term = 1j * omega * c_vol + 1.0 / 2.5e9
        h_canal = np.ones_like(freqs, dtype=np.complex128)
    else:
        # Multi-cavity lumped model representing IEC 60318-4 (711) or B&K 5128 ear simulator
        if spec.coupler_type == "bk5128":
            v0 = 0.72e-6
            v_ear = 0.58e-6
            r_ear = 1.5e7
            f1, q1, r1 = 3800.0, 1.15, 2.0e7
            f2, q2, r2 = 10500.0, 1.05, 2.8e7
            depth_mm = float(spec.insertion_depth_mm)
        else:
            v0 = 0.65e-6
            v_ear = 0.61e-6
            r_ear = 1.8e7
            f1, q1, r1 = 4200.0, 1.25, 2.4e7
            f2, q2, r2 = 11200.0, 1.15, 3.2e7
            depth_mm = float(spec.insertion_depth_mm)
            if spec.coupler_type == "iec711_shallow":
                depth_mm = 14.0
            elif spec.coupler_type == "iec711_deep":
                depth_mm = 8.0

        c0 = v0 / bulk
        c_ear = v_ear / bulk
        y_cav = 1j * omega * c0 + 1.0 / (r_ear + 1.0 / (1j * omega * c_ear))
        # Add two damped Helmholtz auxiliary resonator branches
        for fc, qc, rc in ((f1, q1, r1), (f2, q2, r2)):
            wc = 2.0 * np.pi * fc
            m_b = rc * qc / wc
            c_b = 1.0 / (wc * wc * m_b)
            z_b = rc + 1j * omega * m_b + 1.0 / (1j * omega * c_b)
            y_cav = y_cav + 1.0 / z_b

        # Residual ear-canal tube from nozzle tip to mic/eardrum
        a_c, b_c, c_c, d_c = _tube_abcd(freqs, depth_mm * 1e-3, 3.75e-3, rho, c, mu)
        denom_c = a_c + b_c * y_cav
        safe_dc = np.where(np.abs(denom_c) > 1e-24, denom_c, 1e-24 + 0j)
        y_term = (c_c + d_c * y_cav) / safe_dc
        # Exact nozzle-tip-to-eardrum pressure transfer P_mic / P_tip = 1 / (A_c + B_c * Y_cav)
        h_canal = 1.0 / safe_dc

    # Eartip seal leak modeled as low-frequency parallel acoustic shunt (resistance + tiny mass)
    leak = float(np.clip(spec.seal_leak_ratio, 0.0, 1.0))
    if leak > 0.0:
        r_leak_mks = (450.0 / leak) * KNOWLES_TO_MKS
        m_leak = rho * 2.0e-3 / (np.pi * (0.6e-3 * leak) ** 2 + 1e-9)
        y_leak = 1.0 / (r_leak_mks + 1j * omega * m_leak)
        # The shunt sits at the nozzle tip, so the load alone carries the bass loss; H_canal is unchanged
        y_term = y_term + y_leak

    out = (
        y_term.astype(np.complex128),
        np.where(np.isfinite(h_canal), h_canal, 1.0 + 0j).astype(np.complex128),
    )
    with _COUPLER_Y_CACHE_LOCK:
        _COUPLER_Y_CACHE[cache_key] = out
        if len(_COUPLER_Y_CACHE) > _MAX_COUPLER_CACHE:
            _COUPLER_Y_CACHE.popitem(last=False)
    return out


_EAR_CANAL_RADIUS_M = 3.75e-3


def _append_exit_end_correction(
    freqs: np.ndarray,
    abcd: ABCD,
    exit_radius_m: float,
    rho: float,
    coupler: Optional[CouplerSpec] = None,
) -> ABCD:
    """Append Karal/Ingard radiation step inertance from nozzle exit into the 7.5 mm ear canal."""
    c_type = coupler.coupler_type if coupler is not None else "iec711_std"
    if c_type == "simple" or exit_radius_m <= 0.0 or exit_radius_m >= _EAR_CANAL_RADIUS_M:
        return abcd
    return _matmul_abcd(abcd, _step_discontinuity_abcd(freqs, exit_radius_m, _EAR_CANAL_RADIUS_M, rho))


def _reference_spout_transfer(freqs: np.ndarray, z_src_mks: float) -> np.ndarray:
    """Reference transfer of a bare datasheet spout (2 mm x 1.5 mm, no damper) into sealed IEC 711."""
    cache_key = (_freq_cache_key(freqs), float(z_src_mks))
    with _REF_SPOUT_CACHE_LOCK:
        cached = _REF_SPOUT_CACHE.get(cache_key)
        if cached is not None:
            _REF_SPOUT_CACHE.move_to_end(cache_key)
            return cached

    rho_r, c_r, mu_r = air_properties(None)
    ref_path = AcousticPath(
        tubes=[TubeSegment(length_mm=2.0, inner_diameter_mm=1.5)],
        damper_resistance_ohm=0.0,
    )
    abcd_r = build_branch_abcd(freqs, ref_path, env=None)
    abcd_r = _append_exit_end_correction(freqs, abcd_r, 0.75e-3, rho_r, CouplerSpec(coupler_type="iec711_std"))
    a_r, b_r, c_r_el, d_r = abcd_r
    y_ref, h_canal_ref = coupler_load_admittance(
        freqs, coupler=CouplerSpec(coupler_type="iec711_std"), rho=rho_r, c=c_r, mu=mu_r
    )
    denom_r = a_r + b_r * y_ref + float(z_src_mks) * (c_r_el + d_r * y_ref)
    out = (1.0 / np.where(np.abs(denom_r) > 1e-18, denom_r, 1e-18 + 0j)) * h_canal_ref
    with _REF_SPOUT_CACHE_LOCK:
        _REF_SPOUT_CACHE[cache_key] = out
        if len(_REF_SPOUT_CACHE) > _MAX_REF_SPOUT_CACHE:
            _REF_SPOUT_CACHE.popitem(last=False)
    return out


def evaluate_acoustic_path(
    freqs: np.ndarray,
    path: AcousticPath,
    coupler: Optional[CouplerSpec] = None,
    env: Optional[EnvironmentSpec] = None,
    driver_z_acoust_mks: Optional[float] = None,
) -> np.ndarray:
    """Compute reference-normalized complex acoustic pressure transfer H_acoust(f).

    Models a finite driver acoustic output impedance `Z_src` (volume-velocity source for BA/EST)
    normalized to a bare 2 mm datasheet spout into sealed IEC 60318-4 (711) at 23 °C.
    """
    freqs = np.asarray(freqs, dtype=float)
    seal_leak = float(coupler.seal_leak_ratio) if coupler is not None else 0.0
    is_default_coupler = coupler is None or (
        coupler.coupler_type == "iec711_std"
        and abs(float(coupler.insertion_depth_mm) - 11.0) < 1e-6
        and seal_leak <= 0.0
    )
    is_default_env = env is None or (
        abs(float(env.temperature_c) - 23.0) < 1e-6 and abs(float(env.pressure_kpa) - 101.325) < 1e-6
    )
    if (
        not path.tubes
        and path.damper_resistance_ohm <= 0.0
        and not path.helmholtz_notch.enabled
        and is_default_coupler
        and is_default_env
    ):
        return np.ones_like(freqs, dtype=np.complex128)

    z_src = float(driver_z_acoust_mks) if driver_z_acoust_mks is not None else BA_DRIVER_Z_ACOUST_MKS
    rho, c, mu = air_properties(env)
    abcd = build_branch_abcd(freqs, path, env=env)
    if path.tubes:
        r_exit = max(float(path.tubes[-1].inner_diameter_mm) * 0.5e-3, 0.1e-3)
        abcd = _append_exit_end_correction(freqs, abcd, r_exit, rho, coupler)
    a, b, c_el, d = abcd
    y_load, h_canal = coupler_load_admittance(freqs, coupler=coupler, rho=rho, c=c, mu=mu)

    denom = a + b * y_load + z_src * (c_el + d * y_load)
    h_full = (1.0 / np.where(np.abs(denom) > 1e-18, denom, 1e-18 + 0j)) * h_canal
    h_ref = _reference_spout_transfer(freqs, z_src)
    h_acoust = h_full / np.where(np.abs(h_ref) > 1e-18, h_ref, 1e-18 + 0j)
    return np.where(np.isfinite(h_acoust), h_acoust, 1.0 + 0j).astype(np.complex128)


def solve_parallel_canal_coupling(
    freqs: np.ndarray,
    branch_abcds: list[ABCD],
    branch_pressures: list[np.ndarray],
    driver_z_acoust_mks: list[float],
    exit_radii_m: list[float],
    coupler: Optional[CouplerSpec] = None,
    env: Optional[EnvironmentSpec] = None,
) -> list[np.ndarray]:
    """Solve mutual acoustic loading between N parallel Direct bores entering the ear canal.

    For N == 1, reduces algebraically to the single-path `evaluate_acoustic_path` transfer.
    For N >= 2, each bore sees the shunt admittance of the other bores at the canal entrance.
    """
    rho, c, mu = air_properties(env)
    y_load, h_canal = coupler_load_admittance(freqs, coupler=coupler, rho=rho, c=c, mu=mu)
    y_sum = y_load.copy()
    branch_y: list[np.ndarray] = []
    branch_p_oc: list[np.ndarray] = []
    for abcd, p_i, z_src, r_exit in zip(branch_abcds, branch_pressures, driver_z_acoust_mks, exit_radii_m, strict=True):
        if r_exit > 0.0:
            abcd = _append_exit_end_correction(freqs, abcd, r_exit, rho, coupler)
        ai, bi, ci, di = abcd
        denom_z = ci * z_src + ai
        safe_dz = np.where(np.abs(denom_z) > 1e-24, denom_z, 1e-24 + 0j)
        z_out_i = (di * z_src + bi) / safe_dz
        y_out_i = 1.0 / np.where(np.abs(z_out_i) > 1e-18, z_out_i, 1e-18 + 0j)
        p_oc_i = p_i / safe_dz
        branch_y.append(y_out_i)
        branch_p_oc.append(p_oc_i)
        y_sum = y_sum + y_out_i

    safe_y_sum = np.where(np.abs(y_sum) > 1e-24, y_sum, 1e-24 + 0j)
    out: list[np.ndarray] = []
    for y_out_i, p_oc_i, z_src in zip(branch_y, branch_p_oc, driver_z_acoust_mks):
        h_ref = _reference_spout_transfer(freqs, z_src)
        safe_h_ref = np.where(np.abs(h_ref) > 1e-18, h_ref, 1e-18 + 0j)
        p_tip_i = (p_oc_i * y_out_i) / safe_y_sum
        p_ear_i = (p_tip_i * h_canal) / safe_h_ref
        out.append(np.where(np.isfinite(p_ear_i), p_ear_i, 0.0 + 0j).astype(np.complex128))
    return out


def solve_merged_junction(
    freqs: np.ndarray,
    branch_abcds: list[ABCD],
    branch_pressures: list[np.ndarray],
    shared_nozzle: SharedNozzleBore,
    coupler: Optional[CouplerSpec] = None,
    env: Optional[EnvironmentSpec] = None,
    driver_z_acoust_mks: Optional[list[float]] = None,
    branch_exit_radii_m: Optional[list[float]] = None,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """True N-branch acoustic Y-junction solver with shared exit nozzle and driver loading.

    Computes each branch's Thévenin equivalent `(P_oc_i, Z_out_i)` looking back into the
    driver + tube, solves the exact pressure at the merge node loaded by the shared nozzle
    and ear simulator, and returns `(total_eardrum_pressure, per_branch_contributions)`.
    `driver_z_acoust_mks` holds each branch's driver output impedance (BA by default, as in
    `evaluate_acoustic_path`).
    """
    rho, c, mu = air_properties(env)
    y_load, h_canal = coupler_load_admittance(freqs, coupler=coupler, rho=rho, c=c, mu=mu)

    has_real_shared = shared_nozzle.enabled and float(shared_nozzle.length_mm) > 0.1
    if shared_nozzle.enabled:
        s_path = AcousticPath(
            tubes=[TubeSegment(length_mm=shared_nozzle.length_mm, inner_diameter_mm=shared_nozzle.inner_diameter_mm)],
            damper_name="Shared",
            damper_resistance_ohm=float(shared_nozzle.damper_resistance_ohm),
            damper_position_ratio=0.5,
        )
        abcd_s = build_branch_abcd(freqs, s_path, env=env)
        if has_real_shared:
            r_exit_s = max(float(shared_nozzle.inner_diameter_mm) * 0.5e-3, 0.1e-3)
            as_, bs_, cs_, ds_ = _append_exit_end_correction(freqs, abcd_s, r_exit_s, rho, coupler)
        else:
            as_, bs_, cs_, ds_ = abcd_s
    else:
        as_, bs_, cs_, ds_ = _identity_abcd(freqs.shape[0])

    if not has_real_shared and branch_exit_radii_m is not None:
        branch_abcds = [
            _append_exit_end_correction(freqs, abcd_i, r_i, rho, coupler) if r_i > 0.0 else abcd_i
            for abcd_i, r_i in zip(branch_abcds, branch_exit_radii_m, strict=True)
        ]

    # Input admittance of shared nozzle + coupler load
    denom_s = as_ + bs_ * y_load
    y_nozzle_in = (cs_ + ds_ * y_load) / np.where(np.abs(denom_s) > 1e-24, denom_s, 1e-24 + 0j)
    h_nozzle_fwd = (1.0 / np.where(np.abs(denom_s) > 1e-24, denom_s, 1e-24 + 0j)) * h_canal

    # Sum Norton equivalents from all branches: I_sc_i = P_oc_i / Z_out_i
    z_sources = driver_z_acoust_mks or [BA_DRIVER_Z_ACOUST_MKS] * len(branch_abcds)
    y_sum = y_nozzle_in.copy()
    branch_admittances: list[np.ndarray] = []
    branch_p_oc: list[np.ndarray] = []
    for (ai, bi, ci, di), p_i, z_src in zip(branch_abcds, branch_pressures, z_sources, strict=True):
        z_out_i = (di * z_src + bi) / np.where(np.abs(ci * z_src + ai) > 1e-24, ci * z_src + ai, 1e-24 + 0j)
        y_out_i = 1.0 / np.where(np.abs(z_out_i) > 1e-18, z_out_i, 1e-18 + 0j)
        p_oc_i = p_i / np.where(np.abs(ai + ci * z_src) > 1e-24, ai + ci * z_src, 1e-24 + 0j)
        branch_admittances.append(y_out_i)
        branch_p_oc.append(p_oc_i)
        y_sum = y_sum + y_out_i

    safe_y_sum = np.where(np.abs(y_sum) > 1e-24, y_sum, 1e-24 + 0j)
    contributions: list[np.ndarray] = []
    p_total = np.zeros_like(freqs, dtype=np.complex128)
    for y_out_i, p_oc_i, z_src in zip(branch_admittances, branch_p_oc, z_sources):
        h_ref = _reference_spout_transfer(freqs, z_src)
        safe_h_ref = np.where(np.abs(h_ref) > 1e-18, h_ref, 1e-18 + 0j)
        p_merge_i = (p_oc_i * y_out_i) / safe_y_sum
        p_ear_i = (p_merge_i * h_nozzle_fwd) / safe_h_ref
        p_ear_i = np.where(np.isfinite(p_ear_i), p_ear_i, 0.0 + 0j)
        contributions.append(p_ear_i)
        p_total = p_total + p_ear_i

    return p_total, contributions


def vent_helmholtz_hz(vent: VentSpec, env: Optional[EnvironmentSpec] = None) -> float:
    """Compute Helmholtz resonance frequency [Hz] for a vent + cavity pair."""
    rho, c, _ = air_properties(env)
    radius_m = max(float(vent.vent_diameter_mm) * 0.5e-3, 0.05e-3)
    area = np.pi * radius_m * radius_m
    length_eff = max(float(vent.vent_length_mm) * 1e-3, 0.1e-3) + 1.7 * radius_m
    vol_m3 = max(float(vent.cavity_volume_mm3) * 1e-9, 1e-9)

    m_a = rho * length_eff / area
    c_a = vol_m3 / (rho * c * c)
    return float(1.0 / (2.0 * np.pi * np.sqrt(m_a * c_a)))


def evaluate_vent_transfer(
    freqs: np.ndarray,
    vent: VentSpec,
    env: Optional[EnvironmentSpec] = None,
) -> np.ndarray:
    """Compute relative complex transfer function of a front or back acoustic vent."""
    freqs = np.asarray(freqs, dtype=float)
    if not vent.enabled:
        return np.ones_like(freqs, dtype=np.complex128)

    rho, c, _ = air_properties(env)
    omega = 2.0 * np.pi * freqs
    radius_m = max(float(vent.vent_diameter_mm) * 0.5e-3, 0.05e-3)
    area = np.pi * radius_m * radius_m
    length_eff = max(float(vent.vent_length_mm) * 1e-3, 0.1e-3) + 1.7 * radius_m
    vol_m3 = max(float(vent.cavity_volume_mm3) * 1e-9, 1e-9)

    m_a = rho * length_eff / area
    c_a = vol_m3 / (rho * c * c)
    r_a = max(float(vent.damping_ohm), 10.0) * KNOWLES_TO_MKS
    f_h = 1.0 / (2.0 * np.pi * np.sqrt(m_a * c_a))

    if vent.vent_type == "back":
        ratio = freqs / max(f_h, 1.0)
        q_raw = np.sqrt(m_a / c_a) / r_a
        q_eff = float(np.clip(q_raw * 0.35 + 0.65, 0.7, 2.2))
        s = 1j * ratio
        h_port = 1.0 + 0.55 * ((s / q_eff) / (s * s + s / q_eff + 1.0))
        return np.where(np.isfinite(h_port), h_port, 1.0 + 0j).astype(np.complex128)

    z_vent = r_a + 1j * omega * m_a
    z_cav = 1.0 / (1j * omega * c_a)
    h_leak = z_vent / np.where(np.abs(z_vent + z_cav * 0.25) > 1e-18, z_vent + z_cav * 0.25, 1e-18 + 0j)
    return np.where(np.isfinite(h_leak), h_leak, 1.0 + 0j).astype(np.complex128)


def dd_cavity_summary(spec: DDCavitySpec, env: Optional[EnvironmentSpec] = None) -> dict:
    """Compute effective back volume and Helmholtz vent tuning frequencies for a DD cavity."""
    rho, c, _ = air_properties(env)
    fill = float(np.clip(spec.absorber_fill_ratio, 0.0, 1.0))
    eff_back_vol_mm3 = float(spec.back_volume_mm3) * (1.0 + 0.20 * fill)

    f_rear_vent_hz = 0.0
    if spec.back_vent_enabled:
        r_vb = max(float(spec.back_vent_diameter_mm) * 0.5e-3, 0.04e-3)
        a_vb = np.pi * r_vb * r_vb
        l_vb_eff = max(float(spec.back_vent_length_mm) * 1e-3, 0.1e-3) + 1.7 * r_vb
        m_vb = rho * l_vb_eff / a_vb
        c_ab = max(eff_back_vol_mm3, 5.0) * 1e-9 / (rho * c * c)
        f_rear_vent_hz = float(1.0 / (2.0 * np.pi * np.sqrt(m_vb * c_ab)))

    f_front_vent_hz = 0.0
    if spec.front_vent_enabled:
        r_vf = max(float(spec.front_vent_diameter_mm) * 0.5e-3, 0.04e-3)
        a_vf = np.pi * r_vf * r_vf
        l_vf_eff = max(float(spec.front_vent_length_mm) * 1e-3, 0.1e-3) + 1.7 * r_vf
        m_vf = rho * l_vf_eff / a_vf
        c_af = max(float(spec.front_volume_mm3), 2.0) * 1e-9 / (rho * c * c)
        f_front_vent_hz = float(1.0 / (2.0 * np.pi * np.sqrt(m_vf * c_af)))

    return {
        "eff_back_volume_mm3": eff_back_vol_mm3,
        "f_rear_vent_hz": f_rear_vent_hz,
        "f_front_vent_hz": f_front_vent_hz,
    }


def evaluate_dd_cavity_coupling(
    freqs: np.ndarray,
    spec: DDCavitySpec,
    resonance_hz: float = 140.0,
    q_factor: float = 1.6,
    pkg_length_mm: float = 10.0,
    env: Optional[EnvironmentSpec] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate coupled DD front/back dual-cavity LEM response.

    Returns `(h_cavity_fr, h_mech_ratio)` as complex arrays matching `freqs.shape`.
    """
    freqs = np.asarray(freqs, dtype=float)
    ones = np.ones_like(freqs, dtype=np.complex128)
    if not spec.enabled:
        return ones, ones

    rho, c, mu = air_properties(env)
    omega = 2.0 * np.pi * freqs

    # Diaphragm geometry & acoustic mechanical parameters
    if float(spec.diaphragm_diameter_mm) > 0.0:
        d_mm = float(spec.diaphragm_diameter_mm)
    else:
        d_mm = float(np.clip(0.82 * float(pkg_length_mm), 5.0, 14.0))
    s_d = np.pi * (d_mm * 0.5e-3) ** 2
    f0 = float(np.clip(resonance_hz, 40.0, 450.0)) if float(resonance_hz) <= 500.0 else 140.0
    q_m = float(np.clip(q_factor, 0.6, 5.0))

    m_ms = 18.0e-6 * ((s_d / (np.pi * (4.1e-3) ** 2)) ** 1.25)
    m_as = m_ms / (s_d * s_d)
    w0 = 2.0 * np.pi * f0
    c_as = 1.0 / (w0 * w0 * m_as)
    r_as = (w0 * m_as) / q_m
    z_diaph = r_as + 1j * omega * m_as + 1.0 / (1j * omega * c_as)

    # Rear chamber + rear vent + rear tuning paper + absorber fill
    fill = float(np.clip(spec.absorber_fill_ratio, 0.0, 1.0))
    v_back_m3 = max(float(spec.back_volume_mm3), 5.0) * 1e-9 * (1.0 + 0.20 * fill)
    c_ab = v_back_m3 / (rho * c * c)
    r_fill = fill * 120.0 * KNOWLES_TO_MKS
    y_cav_b = (1j * omega * c_ab) / (1.0 + 1j * omega * c_ab * r_fill)

    if spec.back_vent_enabled:
        r_vb = max(float(spec.back_vent_diameter_mm) * 0.5e-3, 0.04e-3)
        a_vb = np.pi * r_vb * r_vb
        l_vb_eff = max(float(spec.back_vent_length_mm) * 1e-3, 0.1e-3) + 1.7 * r_vb
        m_vb = rho * l_vb_eff / a_vb
        r_visc_vb = (8.0 * mu * l_vb_eff) / (np.pi * (r_vb ** 4))
        r_vb_tot = r_visc_vb + max(float(spec.back_vent_damping_ohm), 0.0) * KNOWLES_TO_MKS
        y_vb = 1.0 / (r_vb_tot + 1j * omega * m_vb)
    else:
        y_vb = np.zeros_like(freqs, dtype=np.complex128)

    y_box_b = y_cav_b + y_vb
    z_box_b = 1.0 / np.where(np.abs(y_box_b) > 1e-24, y_box_b, 1e-24 + 0j)
    z_back = max(float(spec.rear_tuning_paper_ohm), 0.0) * KNOWLES_TO_MKS + z_box_b
    z_back_ref = 150.0 * KNOWLES_TO_MKS

    # Front chamber + front vent
    v_front_m3 = max(float(spec.front_volume_mm3), 2.0) * 1e-9
    c_af = v_front_m3 / (rho * c * c)
    c_af_ref = 25.0e-9 / (rho * c * c)

    if spec.front_vent_enabled:
        r_vf = max(float(spec.front_vent_diameter_mm) * 0.5e-3, 0.04e-3)
        a_vf = np.pi * r_vf * r_vf
        l_vf_eff = max(float(spec.front_vent_length_mm) * 1e-3, 0.1e-3) + 1.7 * r_vf
        m_vf = rho * l_vf_eff / a_vf
        r_visc_vf = (8.0 * mu * l_vf_eff) / (np.pi * (r_vf ** 4))
        r_vf_tot = r_visc_vf + max(float(spec.front_vent_damping_ohm), 0.0) * KNOWLES_TO_MKS
        y_vf = 1.0 / (r_vf_tot + 1j * omega * m_vf)
    else:
        y_vf = np.zeros_like(freqs, dtype=np.complex128)

    z_f_load = DD_DRIVER_Z_ACOUST_MKS * 0.30
    y_f_load = 1.0 / z_f_load
    y_f_sum = y_f_load + y_vf
    h_front_leak = y_f_load / np.where(np.abs(y_f_sum) > 1e-24, y_f_sum, 1e-24 + 0j)
    h_front_cav = (1.0 + 1j * omega * c_af_ref * z_f_load) / (1.0 + 1j * omega * c_af * z_f_load)

    denom_mech = z_diaph + z_back
    h_mech = (z_diaph + z_back_ref) / np.where(np.abs(denom_mech) > 1e-24, denom_mech, 1e-24 + 0j)
    h_total = h_mech * h_front_leak * h_front_cav

    return (
        np.where(np.isfinite(h_total), h_total, 1.0 + 0j).astype(np.complex128),
        np.where(np.isfinite(h_mech), h_mech, 1.0 + 0j).astype(np.complex128),
    )


def evaluate_shared_nozzle_transfer(
    freqs: np.ndarray,
    nozzle: SharedNozzleBore,
    branch_count: int = 1,
    coupler: Optional[CouplerSpec] = None,
    env: Optional[EnvironmentSpec] = None,
) -> np.ndarray:
    """Compute transfer function for a shared Y-merged exit nozzle bore."""
    freqs = np.asarray(freqs, dtype=float)
    if not nozzle.enabled:
        return np.ones_like(freqs, dtype=np.complex128)

    scale = max(float(branch_count), 1.0)
    eff_path = AcousticPath(
        tubes=[TubeSegment(length_mm=nozzle.length_mm, inner_diameter_mm=nozzle.inner_diameter_mm)],
        damper_name="Shared",
        damper_resistance_ohm=float(nozzle.damper_resistance_ohm) / np.sqrt(scale),
        damper_position_ratio=0.5,
    )
    h_shared = evaluate_acoustic_path(freqs, eff_path, coupler=coupler, env=env)
    return np.where(np.isfinite(h_shared), h_shared, 1.0 + 0j).astype(np.complex128)
