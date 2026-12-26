"""Tests for driver architecture recommender, HTML report export, and full v2 GUI wiring."""

from pathlib import Path

import numpy as np
from PySide6.QtWidgets import QApplication

from iem_designer.data import create_default_project, get_target_curve
from iem_designer.engine.layout import audit_driver_layout
from iem_designer.engine.replicator import recommend_driver_architecture
from iem_designer.engine.report import export_design_report_html
from iem_designer.engine.synthesizer import simulate_project
from iem_designer.ui.main_window import MainWindow


def test_driver_recommendation_and_html_report(tmp_path: Path):
    freqs = np.geomspace(20.0, 20000.0, 200)
    ref_db = get_target_curve("Basshead Hybrid (Sub-bass Boost)", freqs, offset_db=100.0)
    recs = recommend_driver_architecture(freqs, ref_db)
    assert len(recs) == 3
    assert all("preset_name" in r and "project" in r for r in recs)

    proj = create_default_project()
    sim = simulate_project(proj)
    audit = audit_driver_layout(proj)
    html_path = export_design_report_html(
        proj, sim, tmp_path / "report.html", target_name="Harman IE 2019v2", layout_audit=audit
    )
    txt = html_path.read_text(encoding="utf-8")
    assert "<svg" in txt
    assert "Bill of Materials" in txt
    assert "SMD" in txt


def test_v2_gui_actions_run_cleanly(tmp_path: Path):
    _ = QApplication.instance() or QApplication([])
    w = MainWindow(language="ja")

    w.optimize_panel._run_auto_polarity()
    w.optimize_panel._run_recommend()
    assert "Recommended Driver Architectures" in w.optimize_panel.txt_recipe.toPlainText()

    w.measurement_panel._run_monte_carlo()
    assert w.measurement_panel.latest_tolerance() is not None
    w.measurement_panel._clear_monte_carlo()
    assert w.measurement_panel.latest_tolerance() is None

    w.shell_panel._auto_pack()
    w.shell_panel._sync_cavity_volume()

    out_html = export_design_report_html(
        w.project,
        simulate_project(w.project),
        tmp_path / "gui_report.html",
        target_name="Harman IE 2019v2",
    )
    assert out_html.is_file()
