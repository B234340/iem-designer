"""The minimum-impedance limit must hold for the final, snapped design."""

import numpy as np
import pytest

from iem_designer.data import create_iem_preset
from iem_designer.engine.circuit import _E12, _E24, snap_to_e_series, step_e_series
from iem_designer.engine.optimizer import optimize_crossover_to_target
from iem_designer.engine.replicator import (
    ALL_CIRCUIT_COMPONENTS,
    enforce_impedance_floor,
    impedance_floor_note,
    replicate_iem_from_fr,
)
from iem_designer.engine.synthesizer import simulate_project

PARTS = ("series_r_ohm", "series_c_uf", "series_l_mh", "shunt_r_ohm", "shunt_c_uf", "shunt_l_mh",
         "notch_r_ohm", "notch_l_mh", "notch_c_uf")


def _assert_standard_values(project):
    for ch in project.channels:
        for attr in PARTS:
            v = getattr(ch.crossover, attr)
            if v:
                assert v == pytest.approx(snap_to_e_series(v, "E12"), rel=1e-6), attr


@pytest.mark.parametrize("series, table", [("E12", _E12), ("E24", _E24)])
def test_step_e_series_walks_the_table_across_decades(series, table):
    values = np.concatenate([table, table * 10.0, table * 100.0])
    for i in range(3, len(values) - 3):
        for k in (-3, -1, 0, 1, 3):
            assert step_e_series(float(values[i]), k, series) == pytest.approx(values[i + k])


@pytest.mark.parametrize("snap", ["E12", None])
def test_floor_is_reached_with_a_small_response_change(snap):
    project = create_iem_preset("Classic 3-BA Reference (CI + ED + WBFK)")
    for ch in project.channels:
        for attr in PARTS:
            v = getattr(ch.crossover, attr)
            if v:
                setattr(ch.crossover, attr, snap_to_e_series(v, "E12"))
    freqs = np.geomspace(40.0, 16000.0, 150)
    before = simulate_project(project, freqs).total_spl_db
    floor = simulate_project(project).min_impedance_ohm + 0.5

    def cost(p):
        return float(np.sqrt(np.mean((simulate_project(p, freqs).total_spl_db - before) ** 2)))

    min_z = enforce_impedance_floor(project, floor, snap, ALL_CIRCUIT_COMPONENTS, cost)
    assert min_z >= floor
    assert simulate_project(project).min_impedance_ohm == pytest.approx(min_z)
    assert cost(project) < 1.0
    if snap:
        _assert_standard_values(project)


def test_floor_repair_leaves_satisfied_and_forbidden_parts_alone():
    project = create_iem_preset("Classic 3-BA Reference (CI + ED + WBFK)")
    original = project.model_dump()
    enforce_impedance_floor(project, 1.0, "E12", ALL_CIRCUIT_COMPONENTS, lambda p: 0.0)
    assert project.model_dump() == original

    min_z = enforce_impedance_floor(project, 500.0, "E12", frozenset({"C"}), lambda p: 0.0)
    for ch, old in zip(project.channels, original["channels"]):
        for attr in PARTS:
            if not attr.endswith("_c_uf") or attr.startswith("notch"):
                assert getattr(ch.crossover, attr) == old["crossover"][attr]
    assert min_z < 500.0
    assert "届きません" in impedance_floor_note(min_z, 500.0)


@pytest.mark.parametrize("floor", [10.0, 16.0])
def test_optimizer_result_respects_the_floor(floor):
    project = create_iem_preset("Classic 3-BA Reference (CI + ED + WBFK)")
    res = optimize_crossover_to_target(
        project, "Harman In-Ear 2019", snap_series="E12", max_nfev=25, min_impedance_ohm=floor
    )
    assert simulate_project(res.optimized_project).min_impedance_ohm >= floor
    assert res.min_impedance_ohm >= floor
    _assert_standard_values(res.optimized_project)


def test_replication_result_respects_the_floor():
    project = create_iem_preset("Knowles Studio 4-Way (CI-30120 + GQ-30783 + SWFK-32625)")
    freqs = np.geomspace(20.0, 20000.0, 200)
    ref = simulate_project(project, freqs).total_spl_db
    res = replicate_iem_from_fr(project, freqs, ref, max_nfev=25, comprehensive=False, min_impedance_ohm=14.0)
    assert simulate_project(res.replicated_project).min_impedance_ohm >= 14.0
    assert "最小|Z|" in res.recipe_summary
    _assert_standard_values(res.replicated_project)
