"""Numerical accuracy and mesh-validity tests for the C++20 native kernel (`_iem_fast_core.dll`)."""

import numpy as np

from iem_designer.engine.acoustics import (
    _damper_abcd,
    _identity_abcd,
    _matmul_abcd,
    _step_discontinuity_abcd,
    _tube_abcd,
    air_properties,
    build_branch_abcd,
)
from iem_designer.engine.native_accel import (
    is_native_enabled,
    native_build_tube_mesh,
    native_eval_branch_abcd,
    native_tube_abcd,
    native_zk_viscous_factor,
)
from iem_designer.engine.acoustics import _zk_viscous_factor
from iem_designer.models.acoustic import AcousticPath, TubeSegment


def test_native_kernel_is_loaded():
    assert is_native_enabled(), "Expected compiled C++20 native kernel _iem_fast_core.dll to be loaded"


def test_zk_viscous_factor_matches_scipy_across_regimes():
    # Cover small |z| (< 16), mid |z| (16..35 Lentz CF), and large |z| (>= 35 asymptotic)
    s_vals = np.geomspace(0.05, 80.0, 200)
    z = np.exp(-0.25j * np.pi) * s_vals
    py_ref = _zk_viscous_factor(z)
    cpp_out = native_zk_viscous_factor(z)
    assert cpp_out is not None
    rel_err = np.max(np.abs(cpp_out - py_ref) / np.maximum(np.abs(py_ref), 1e-12))
    assert rel_err < 1e-10, f"Max relative error too high: {rel_err}"


def test_native_tube_and_branch_abcd_match_python_reference():
    freqs = np.geomspace(20.0, 20000.0, 512)
    rho, c, mu = air_properties()
    path = AcousticPath(
        tubes=[
            TubeSegment(length_mm=6.5, inner_diameter_mm=1.3),
            TubeSegment(length_mm=4.5, inner_diameter_mm=2.0),
        ],
        damper_name="Green",
        damper_resistance_ohm=1500.0,
        damper_position_ratio=0.45,
    )

    # Pure Python reference using scipy.special.jv directly
    m_py = _identity_abcd(len(freqs))
    r1 = 1.3 * 0.5e-3
    r2 = 2.0 * 0.5e-3
    pre = 0.45 * 11.0
    post1 = 6.5 - pre
    # Temporarily compute reference using Python path helper via direct call
    from iem_designer.engine import acoustics as ac
    orig = ac.is_native_enabled
    try:
        ac.is_native_enabled = lambda: False
        m_py_tube = _tube_abcd(freqs, 0.008, r1, rho, c, mu)
        m_py_branch = build_branch_abcd(freqs, path)
    finally:
        ac.is_native_enabled = orig

    m_cpp_tube = native_tube_abcd(freqs, 0.008, r1, rho, c, mu)
    m_cpp_branch = native_eval_branch_abcd(
        freqs,
        np.array([6.5e-3, 4.5e-3]),
        np.array([r1, r2]),
        1500.0,
        0.45,
        rho,
        c,
        mu,
    )
    assert m_cpp_tube is not None and m_cpp_branch is not None

    for a, b in zip(m_cpp_tube, m_py_tube):
        denom = np.maximum(np.abs(b), 1e-12)
        assert np.max(np.abs(a - b) / denom) < 1e-10
    for a, b in zip(m_cpp_branch, m_py_branch):
        denom = np.maximum(np.abs(b), 1e-12)
        assert np.max(np.abs(a - b) / denom) < 1e-10


def test_native_build_tube_mesh_geometry():
    t = np.linspace(0.0, 1.0, 20)
    curve = np.column_stack([t * 10.0, np.sin(t * np.pi) * 3.0, t * 8.0])
    mesh = native_build_tube_mesh(curve, radius_mm=1.1, segments=12)
    assert mesh is not None
    verts, norms = mesh
    expected_v = (20 - 1) * (12 + 1) * 2
    assert verts.shape == (expected_v, 3)
    assert norms.shape == (expected_v, 3)
    assert np.all(np.isfinite(verts))
    assert np.all(np.isfinite(norms))
    n_lens = np.linalg.norm(norms, axis=1)
    assert np.allclose(n_lens, 1.0, atol=1e-4)
