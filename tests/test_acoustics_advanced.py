"""Tests for vent/Helmholtz resonance and shared Y-merge nozzle models."""

import numpy as np

from iem_designer.data import create_default_project
from iem_designer.engine.acoustics import (
    evaluate_shared_nozzle_transfer,
    evaluate_vent_transfer,
    vent_helmholtz_hz,
)
from iem_designer.engine.synthesizer import simulate_project
from iem_designer.models import SharedNozzleBore, VentSpec


def test_vent_helmholtz_frequency_positive_and_scales():
    v_small = VentSpec(enabled=True, vent_diameter_mm=0.4, vent_length_mm=2.0, cavity_volume_mm3=200.0)
    v_large = VentSpec(enabled=True, vent_diameter_mm=1.0, vent_length_mm=1.0, cavity_volume_mm3=100.0)
    f_small = vent_helmholtz_hz(v_small)
    f_large = vent_helmholtz_hz(v_large)
    assert f_small > 50.0
    assert f_large > f_small


def test_front_and_back_vent_effects():
    freqs = np.geomspace(20.0, 20000.0, 256)
    v_front = VentSpec(enabled=True, vent_type="front", vent_diameter_mm=0.8, vent_length_mm=1.0, cavity_volume_mm3=120.0, damping_ohm=100.0)
    h_front = np.abs(evaluate_vent_transfer(freqs, v_front))
    assert np.all(np.isfinite(h_front))
    assert h_front[0] < h_front[-1]

    v_back = VentSpec(enabled=True, vent_type="back", vent_diameter_mm=0.6, vent_length_mm=1.5, cavity_volume_mm3=250.0, damping_ohm=250.0)
    h_back = np.abs(evaluate_vent_transfer(freqs, v_back))
    assert np.all(np.isfinite(h_back))
    assert np.max(h_back) > 1.05


def test_shared_nozzle_merge_group_affects_simulation():
    freqs = np.geomspace(20.0, 20000.0, 256)
    proj = create_default_project()
    proj.shared_nozzle = SharedNozzleBore(enabled=False)
    res_direct = simulate_project(proj, freqs=freqs)

    proj.channels[1].acoustic.merge_group = "Merge A"
    proj.channels[2].acoustic.merge_group = "Merge A"
    proj.shared_nozzle = SharedNozzleBore(
        enabled=True,
        length_mm=8.0,
        inner_diameter_mm=2.5,
        damper_resistance_ohm=1000.0,
    )
    res_merged = simulate_project(proj, freqs=freqs)
    assert np.all(np.isfinite(res_merged.total_spl_db))
    assert not np.allclose(res_direct.total_spl_db, res_merged.total_spl_db)

    h_sn = evaluate_shared_nozzle_transfer(freqs, proj.shared_nozzle, branch_count=2)
    assert np.all(np.isfinite(h_sn))
