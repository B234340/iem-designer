"""Global placement optimizer: physical validity, determinism and agreement with the scalar geometry."""

import numpy as np
import pytest

from iem_designer.data.presets import create_iem_preset
from iem_designer.engine import layout_optimizer as lo
from iem_designer.engine.io_measurements import load_cad_template_summary
from iem_designer.engine.layout import (
    _auto_pack_global,
    _cavity_field_for,
    _driver_solid_obbs,
    assign_non_crossing_ports,
    audit_driver_layout,
    auto_pack_drivers_checked,
    build_nozzle_port_specs,
    get_nozzle_normal,
    snap_drivers_adjacent,
)

FITTING = [
    "3-Way Hybrid (1DD + 2BA)",
    "Classic 3-BA Reference (CI + ED + WBFK)",
    "4-BA Studio Monitor (HODVTEC + ED + TWFK)",
    "Tribrid Flagship (10mm Be DD + 2389 + EST65DA01)",
    "Sonion Warm 3-Way (38D1XJ + 26A005 + E50DT)",
    "Single 10mm LCP DD",
    "Knowles Studio 4-Way (CI-30120 + GQ-30783 + SWFK-32625)",
    "Bellsing Value 3-BA (22955 + 29689 + 31736)",
    "Langzhisheng DIY 3-Way (HVDEC + EAGQ + FWEK)",
]


@pytest.fixture(scope="module")
def summary():
    return load_cad_template_summary(create_iem_preset(FITTING[0]).shell.source_path)


@pytest.fixture(scope="module")
def shell_points(summary):
    """Random points on the shell mesh, sampled independently of the optimizer."""
    tri = np.asarray(summary["mesh_vertices"], dtype=float)[np.asarray(summary["mesh_faces"])]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(tri), 200_000, p=area / area.sum())
    a, b = rng.random((2, len(idx), 1))
    flip = a + b > 1.0
    a, b = np.where(flip, 1.0 - a, a), np.where(flip, 1.0 - b, b)
    return tri[idx, 0] + a * (tri[idx, 1] - tri[idx, 0]) + b * (tri[idx, 2] - tri[idx, 0])


def _setup(project, summary):
    active = [c for c in project.channels if c.enabled]
    nozzle, ndir = np.array(project.shell.nozzle_exit_mm[:3]), get_nozzle_normal(project)
    specs = build_nozzle_port_specs(active, nozzle, ndir, project.shell.nozzle_inner_diameter_mm)
    return active, nozzle, ndir, specs


def _poses(active):
    pos = np.array([[c.placement.x_mm, c.placement.y_mm, c.placement.z_mm] for c in active])
    deg = np.array([[c.placement.rot_x_deg, c.placement.rot_y_deg, c.placement.yaw_deg] for c in active])
    return pos, np.radians(deg)


def _deepest_wall_intrusion(project, summary, shell_points) -> float:
    active, nozzle, ndir, specs = _setup(project, summary)
    pos, _ = _poses(active)
    index = {c.id: i for i, c in enumerate(active)}
    centers = [np.mean([pos[index[c.id]] for c in items], axis=0) for _, items in specs["groups"]]
    perm = assign_non_crossing_ports(centers, nozzle, ndir, specs["packed_ports"])
    group_of = {c.id: g for g, (_, items) in enumerate(specs["groups"]) for c in items}
    deepest = -np.inf
    for ch, p in zip(active, pos):
        aim = specs["port_positions_3d"][perm[group_of[ch.id]]] if ch.id in group_of else nozzle
        for center, rot, half, _ in _driver_solid_obbs(ch, p, aim):
            loc = np.abs((shell_points - center) @ rot)
            if ch.driver.driver_type.value in ("DD", "PLANAR"):
                depth = np.minimum(half[0] - np.hypot(loc[:, 0], loc[:, 1]), half[2] - loc[:, 2])
            else:
                depth = (half - loc).min(axis=1)
            deepest = max(deepest, float(depth.max()))
    return deepest


@pytest.mark.parametrize("name", FITTING)
def test_presets_fit_without_touching_the_shell(name, summary, shell_points):
    ok, packed, msg = auto_pack_drivers_checked(create_iem_preset(name), summary)
    assert ok, msg
    audit = audit_driver_layout(packed, summary)
    assert not audit.collisions and not audit.out_of_bounds
    assert _deepest_wall_intrusion(packed, summary, shell_points) <= 0.0


def test_result_is_deterministic(summary):
    project = create_iem_preset("Langzhisheng DIY 3-Way (HVDEC + EAGQ + FWEK)")
    runs = [auto_pack_drivers_checked(project, summary) for _ in range(2)]
    assert all(r[0] for r in runs)
    assert [c.placement for c in runs[0][1].channels] == [c.placement for c in runs[1][1].channels]


@pytest.mark.parametrize("mode", ["side", "stack"])
def test_bonded_cluster_does_not_touch_the_shell(mode, summary, shell_points):
    project = create_iem_preset("Classic 3-BA Reference (CI + ED + WBFK)")
    project.channels[0].enabled = mode == "side"
    snap_drivers_adjacent(project, [project.channels[1].id, project.channels[2].id], mode=mode)
    ok, packed, msg = auto_pack_drivers_checked(project, summary)
    assert ok, msg
    assert _deepest_wall_intrusion(packed, summary, shell_points) <= 0.0


def _model(name, summary):
    project = create_iem_preset(name)
    active, nozzle, ndir, specs = _setup(project, summary)
    return lo.LayoutModel(active, _cavity_field_for(summary, nozzle, ndir), nozzle, ndir, specs), active, nozzle, specs


def test_model_matches_scalar_rotation_and_audit_bores(summary):
    ok, packed, msg = auto_pack_drivers_checked(create_iem_preset(FITTING[0]), summary)
    assert ok, msg
    active, nozzle, ndir, specs = _setup(packed, summary)
    model = lo.LayoutModel(active, _cavity_field_for(summary, nozzle, ndir), nozzle, ndir, specs)
    pos, eul = _poses(active)
    rot = model.rotations(pos[None], np.broadcast_to(nozzle, (1, *pos.shape)), eul[None])[0]
    for i, ch in enumerate(active):
        assert np.allclose(rot[i], _driver_solid_obbs(ch, pos[i], nozzle)[0][1], atol=1e-9)
    bores = audit_driver_layout(packed, summary).channel_bore_lengths_mm
    for cid, length in model.metrics(pos, eul).bore_mm.items():
        assert abs(length - bores[cid]) < 0.15


@pytest.mark.skipif(not lo.has_native_layout(), reason="native kernel not built")
@pytest.mark.parametrize("name", [FITTING[0], FITTING[3], "Quadbrid Flagship (10mm DLC DD + GQ + EST65QB02 + BCD)"])
def test_native_cost_matches_numpy(name, summary):
    model, active, *_ = _model(name, summary)
    rng = np.random.default_rng(3)
    pos = rng.uniform([4.0, 4.0, 1.0], [16.0, 16.0, 9.0], (60, len(active), 3))
    eul = rng.normal(0.0, 1.0, (60, len(active), 3))
    assert np.allclose(model.cost(pos, eul), model.cost_numpy(pos, eul), rtol=1e-6)


def test_numpy_fallback_packs_without_native_kernel(summary, monkeypatch):
    monkeypatch.setattr(lo, "has_native_layout", lambda: False)
    project = create_iem_preset("Single 10mm LCP DD")
    ok, packed, msg = auto_pack_drivers_checked(project, summary)
    assert ok, msg


def test_open_mesh_has_no_cavity_field_and_uses_legacy_search():
    plane = {
        "mesh_vertices": np.array([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [20.0, 20.0, 1.0]]),
        "mesh_faces": np.array([[0, 1, 2], [1, 3, 2]]),
    }
    project = create_iem_preset(FITTING[0])
    assert _auto_pack_global(project, project, project.channels, plane, 0.6, None) is None
