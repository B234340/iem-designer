"""Users must be told when an assigned measurement file is not what the simulation uses."""

import pytest

from iem_designer.data import create_default_project
from iem_designer.engine.exporters import export_spice_netlist
from iem_designer.engine.io_measurements import find_measurement_file_problems
from iem_designer.engine.report import export_design_report_html
from iem_designer.engine.synthesizer import simulate_project


def _good(path):
    path.write_text("20 100\n1000 101\n20000 90\n", encoding="utf-8")
    return str(path)


def test_problems_are_listed_for_enabled_channels_only(tmp_path):
    project = create_default_project()
    assert find_measurement_file_problems(project) == []
    a, b = project.channels[:2]
    a.driver.custom_fr_path = _good(tmp_path / "ok.txt")
    assert find_measurement_file_problems(project) == []

    a.driver.custom_z_path = str(tmp_path / "gone.txt")
    (tmp_path / "bad.txt").write_text("no numbers here\n", encoding="utf-8")
    b.driver.custom_fr_path = str(tmp_path / "bad.txt")
    problems = find_measurement_file_problems(project)
    assert len(problems) == 2
    assert a.label in problems[0] and "見つかりません" in problems[0] and "gone.txt" in problems[0]
    assert "読み込めません" in problems[1]

    b.enabled = False
    assert len(find_measurement_file_problems(project)) == 1
    _good(tmp_path / "gone.txt")
    _good(tmp_path / "bad.txt")
    b.enabled = True
    assert find_measurement_file_problems(project) == []


def test_exports_mention_unusable_files(tmp_path):
    project = create_default_project()
    sim = simulate_project(project)
    clean = export_design_report_html(project, sim, tmp_path / "a.html").read_text(encoding="utf-8")
    assert "測定ファイル" not in clean
    project.channels[0].driver.custom_z_path = str(tmp_path / "gone<1>.txt")
    page = export_design_report_html(project, sim, tmp_path / "b.html").read_text(encoding="utf-8")
    assert "gone&lt;1&gt;.txt" in page
    assert "* WARNING:" in export_spice_netlist(project, tmp_path / "a.cir").read_text(encoding="utf-8")


def test_window_warns_until_the_file_is_back(tmp_path):
    widgets = pytest.importorskip("PySide6.QtWidgets")
    app = widgets.QApplication.instance() or widgets.QApplication([])
    from iem_designer.ui.main_window import MainWindow

    win = MainWindow()
    assert win.lbl_file_warning.isHidden() and win._file_problem_box is None

    project = create_default_project()
    fr = tmp_path / "fr.txt"
    project.channels[0].driver.custom_fr_path = str(fr)
    saved = project.save_json(tmp_path / "p.iem.json")
    win.handle_dropped_file(str(saved))
    assert not win.lbl_file_warning.isHidden() and "fr.txt" in win.lbl_file_warning.toolTip()
    box = win._file_problem_box
    assert box is not None and "fr.txt" in box.text()
    win.driver_editor.select_channel_by_index(0)
    assert "内蔵データで計算中" in win.driver_editor.lbl_custom_files.text()

    win.recalculate()
    assert win._file_problem_box is box, "the same problem must not pop up again"

    _good(fr)
    win.recalculate()
    assert win.lbl_file_warning.isHidden() and win._file_problem_box is None
    win.close()
    app.processEvents()
