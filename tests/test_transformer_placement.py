"""The step-up transformer of an electrostatic tweeter is a body of its own in the 3D layout."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from iem_designer.data import create_iem_preset, get_driver_preset
from iem_designer.engine import layout_optimizer as lo
from iem_designer.engine.io_measurements import load_cad_template_summary
from iem_designer.engine.layout import (
    _cavity_field_for,
    _driver_solid_obbs,
    audit_driver_layout,
    auto_pack_drivers_checked,
    build_nozzle_port_specs,
    estimate_internal_cavity_volume_mm3,
    export_layout_guide_stl,
    get_nozzle_normal,
)
from iem_designer.engine.synthesizer import simulate_project
from iem_designer.models import IEMProject, transformer_owner_id, with_transformers

DB01 = "Sonion EST65DB01 (Dual High-Sens EST)"


@pytest.fixture
def project():
    p = create_iem_preset("Tribrid Flagship (10mm Be DD + 2389 + EST65DA01)")
    p.channels[-1].driver = get_driver_preset(DB01)
    return p


@pytest.fixture(scope="module")
def summary():
    p = create_iem_preset("Single 10mm LCP DD")
    return load_cad_template_summary(p.shell.source_path)


def test_body_exists_only_for_a_known_transformer(project):
    bodies = with_transformers(project.channels)
    assert bodies[: len(project.channels)] == project.channels
    (tx,) = bodies[len(project.channels):]
    est = project.channels[-1]
    assert tx.is_transformer and transformer_owner_id(tx.id) == est.id
    assert (tx.driver.pkg_length_mm, tx.driver.pkg_width_mm, tx.driver.pkg_height_mm) == (10.95, 3.70, 5.00)
    # Moving the body moves the stored pose
    tx.placement.x_mm = 3.25
    assert est.transformer_placement.x_mm == 3.25

    est.driver = get_driver_preset("Sonion EST65DA01 (Electrostatic)")
    assert len(with_transformers(project.channels)) == len(project.channels)


def test_pose_survives_saving_and_old_files_get_one(project, tmp_path):
    with_transformers(project.channels)[-1].placement.y_mm = 7.5
    loaded = IEMProject.load_json(project.save_json(tmp_path / "p.json"))
    assert loaded.channels[-1].transformer_placement.y_mm == 7.5

    data = project.model_dump()
    for ch in data["channels"]:
        del ch["transformer_placement"]
    old = IEMProject.model_validate(data)
    assert old.channels[-1].transformer_placement is None
    with_transformers(old.channels)
    assert old.channels[-1].transformer_placement is not None


def test_audit_reports_a_transformer_that_overlaps_or_sticks_out(project, summary):
    with_transformers(project.channels)
    woofer, est = project.channels[0], project.channels[-1]
    est.transformer_placement = woofer.placement.model_copy()
    label = f"{est.label} トランス"
    audit = audit_driver_layout(project, summary)
    assert (woofer.label, label) in audit.collisions
    est.transformer_placement.x_mm += 60.0
    audit = audit_driver_layout(project, summary)
    assert label in audit.out_of_bounds and not any(label in pair for pair in audit.collisions)


def test_auto_pack_places_the_transformer_inside_the_shell(project, summary):
    ok, packed, msg = auto_pack_drivers_checked(project, summary)
    assert ok, msg
    audit = audit_driver_layout(packed, summary)
    assert not audit.collisions and not audit.out_of_bounds
    assert set(audit.channel_bore_lengths_mm) == {c.id for c in packed.channels}, "a transformer has no bore"

    tx = with_transformers(packed.channels)[-1]
    c = np.array([tx.placement.x_mm, tx.placement.y_mm, tx.placement.z_mm])
    nozzle = np.array(packed.shell.nozzle_exit_mm[:3])
    centre, rot, half, _ = _driver_solid_obbs(tx, c, nozzle)[0]
    shell = np.asarray(summary["mesh_vertices"], dtype=float)
    assert not np.any(np.all(np.abs((shell - centre) @ rot) < half, axis=1)), "shell vertex inside the transformer"


@pytest.mark.skipif(not lo.has_native_layout(), reason="native kernel not built")
def test_native_cost_matches_numpy_with_a_transformer(project, summary):
    nozzle, ndir = np.array(project.shell.nozzle_exit_mm[:3]), get_nozzle_normal(project)
    bodies = with_transformers(project.channels)
    specs = build_nozzle_port_specs(bodies, nozzle, ndir, project.shell.nozzle_inner_diameter_mm)
    model = lo.LayoutModel(bodies, _cavity_field_for(summary, nozzle, ndir), nozzle, ndir, specs)
    rng = np.random.default_rng(3)
    pos = rng.uniform([4.0, 4.0, 1.0], [16.0, 16.0, 9.0], (60, len(bodies), 3))
    eul = rng.normal(0.0, 1.0, (60, len(bodies), 3))
    assert np.allclose(model.cost(pos, eul), model.cost_numpy(pos, eul), rtol=1e-6)


def test_sound_is_unchanged_but_room_and_guide_include_it(project, summary, tmp_path):
    spl = simulate_project(project).total_spl_db
    free = estimate_internal_cavity_volume_mm3(project, summary)
    stl = export_layout_guide_stl(project, tmp_path / "a.stl").stat().st_size

    project.channels[-1].driver.transformer_size_mm = None
    assert np.array_equal(simulate_project(project).total_spl_db, spl)
    assert estimate_internal_cavity_volume_mm3(project, summary) - free == pytest.approx(10.95 * 3.7 * 5.0, abs=0.2)
    assert stl - export_layout_guide_stl(project, tmp_path / "b.stl").stat().st_size == 12 * 50


def test_window_selects_and_moves_the_transformer(project):
    widgets = pytest.importorskip("PySide6.QtWidgets")
    app = widgets.QApplication.instance() or widgets.QApplication([])
    from iem_designer.ui.main_window import MainWindow

    win = MainWindow()
    win._open_document(project)
    est = win.project.channels[-1]
    tx_id = with_transformers(win.project.channels)[-1].id
    hud = win.transform_hud
    assert hud.combo_target.count() == win.shell_panel.combo_ch.count() == len(win.project.channels) + 1

    # As a click in the 3D view does
    win.main_3d_view.set_selected_channel_id(tx_id)
    win._on_3d_selection_changed([tx_id])
    win._on_3d_driver_selected(tx_id)
    app.processEvents()
    assert hud.current_channel_id() == tx_id
    assert win.main_3d_view._get_selected_channel().id == tx_id
    assert win.driver_editor._current_channel().id == est.id

    before = est.placement.model_copy()
    hud.spin_x.setValue(4.5)
    assert est.transformer_placement.x_mm == 4.5 and est.placement == before

    # Switching to a driver without a registered transformer removes the entry
    win.driver_editor.combo_preset.setCurrentText("Sonion EST65DA01 (Electrostatic)")
    win._on_project_mutated()
    assert hud.combo_target.count() == win.shell_panel.combo_ch.count() == len(win.project.channels)
