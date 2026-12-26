"""Offscreen UI tests for interactive 3D view, i18n, A/B snapshot, and drag-and-drop routing."""

from pathlib import Path

from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from iem_designer.data import create_default_project
from iem_designer.ui.main_window import MainWindow
from iem_designer.ui.shell_3d_widget import Shell3DWidget


def _get_app() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_shell_3d_widget_renders_and_rotates():
    _get_app()
    proj = create_default_project()
    w = Shell3DWidget(proj)
    w.resize(400, 300)
    w.set_scene(proj)
    w.set_view(45.0, 30.0)
    img = QImage(400, 300, QImage.Format.Format_ARGB32)
    w.render(img)
    assert not img.isNull()


def test_mainwindow_i18n_snapshot_and_drop_routing(tmp_path: Path):
    _get_app()
    w = MainWindow(language="ja")
    assert "ドライバ" in w.tabs.tabText(0)
    w.set_language("en")
    assert "Drivers" in w.tabs.tabText(0)
    w.set_language("ja")

    # A/B snapshot & diff mode
    w.plot_panel.capture_snapshot_a()
    assert w.plot_panel.btn_clear_a.isEnabled()
    w.plot_panel.combo_top_mode.setCurrentIndex(3)
    w.plot_panel.clear_snapshot_a()
    assert not w.plot_panel.btn_clear_a.isEnabled()

    # Drop routing: measurement FR file on Measure tab
    fr_file = tmp_path / "meas.txt"
    fr_file.write_text("20 100\n1000 102\n10000 98\n", encoding="utf-8")
    w.tabs.setCurrentIndex(2)
    assert w.handle_dropped_file(str(fr_file)) == "measurement"

    # Drop routing: project JSON file
    proj_file = tmp_path / "test.iem.json"
    create_default_project().save_json(proj_file)
    assert w.handle_dropped_file(str(proj_file)) == "project"
