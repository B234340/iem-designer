"""Tests for IEM architecture presets, Knowles damper snapping, and IEM Replicator."""

import numpy as np
from PySide6.QtWidgets import QApplication

from iem_designer.data import create_iem_preset, get_target_curve, list_iem_presets
from iem_designer.engine.replicator import replicate_iem_from_fr, snap_to_knowles_damper
from iem_designer.engine.synthesizer import simulate_project
from iem_designer.ui.main_window import MainWindow


def test_all_seven_iem_presets_simulate_cleanly():
    presets = list_iem_presets()
    assert len(presets) >= 11
    freqs = np.geomspace(20.0, 20000.0, 128)
    for name in presets:
        proj = create_iem_preset(name)
        res = simulate_project(proj, freqs=freqs)
        assert np.all(np.isfinite(res.total_spl_db)), f"{name} produced non-finite SPL"
        assert np.all(np.isfinite(res.total_impedance_ohm)), f"{name} produced non-finite Z"


def test_snap_to_knowles_damper():
    assert snap_to_knowles_damper(0.0)[0] == "None"
    assert snap_to_knowles_damper(350.0)[0] == "Grey"
    assert snap_to_knowles_damper(1450.0)[0] == "Green"
    assert snap_to_knowles_damper(2300.0)[0] == "Red"


def test_replicator_improves_match_score_and_generates_recipe():
    proj = create_iem_preset("Classic 3-BA Reference (CI + ED + WBFK)")
    freqs = np.geomspace(20.0, 20000.0, 200)
    ref_db = get_target_curve("Warm Musical (U-Shape)", freqs, offset_db=100.0)

    rep = replicate_iem_from_fr(
        proj,
        freqs,
        ref_db,
        optimize_bores=True,
        optimize_dampers=True,
        snap_series="E12",
        snap_dampers=True,
        max_nfev=80,
    )
    assert rep.iterations > 0
    assert rep.final_rmse_db <= rep.initial_rmse_db
    assert 0.0 <= rep.match_score_100 <= 100.0
    assert "Match Score:" in rep.recipe_summary
    assert "Bore" in rep.recipe_summary
    assert "Damper" in rep.recipe_summary


def test_gui_preset_switch_and_replicate_undo():
    app = QApplication.instance() or QApplication([])
    w = MainWindow(language="ja")
    w._load_preset_project("Tribrid Flagship (10mm Be DD + 2389 + EST65DA01)")
    assert len(w.project.channels) == 3
    w.optimize_panel._run_replicate()
    if w.optimize_panel._worker is not None:
        w.optimize_panel._worker.wait(60000)
        app.processEvents()
    assert "Match Score:" in w.optimize_panel.txt_recipe.toPlainText()
    w.optimize_panel._undo()
    assert not w.optimize_panel.btn_undo.isEnabled()
