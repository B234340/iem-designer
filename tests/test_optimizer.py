"""Tests for automatic passive crossover optimization."""

from iem_designer.data import create_default_project
from iem_designer.engine.optimizer import optimize_crossover_to_target


def test_optimizer_reduces_target_rmse():
    proj = create_default_project()
    # Deliberately detune gains to give optimizer clear headroom
    proj.channels[0].gain_offset_db = 6.0
    proj.channels[1].gain_offset_db = -14.0
    proj.channels[2].gain_offset_db = 2.0

    res = optimize_crossover_to_target(
        proj,
        target_curve_name="Harman IE 2019v2",
        target_offset_db=100.0,
        snap_series="E12",
        max_nfev=80,
    )
    assert res.iterations > 0
    assert res.final_rmse_db < res.initial_rmse_db
