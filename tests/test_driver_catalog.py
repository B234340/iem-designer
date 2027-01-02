"""Driver catalogue: confirmed datasheet values, and honest labelling of everything else."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import shiboken6
from PySide6.QtWidgets import QApplication

from iem_designer.data import DRIVER_PRESETS, create_default_project, get_driver_preset
from iem_designer.engine.exporters import export_bom_csv
from iem_designer.engine.report import export_design_report_html
from iem_designer.engine.synthesizer import simulate_project
from iem_designer.engine.layout import _driver_spout_pose
from iem_designer.ui.driver_editor import DriverEditorWidget, DriverPickerDialog

_APP = QApplication.instance() or QApplication([])

# name: (L, W, H mm), DC resistance, |Z| at 500 Hz, |Z| at 1 kHz, SPL at 1 kHz, drive voltage
OFFICIAL = {
    "Knowles CI-22955 (Woofer BA)": ((9.47, 7.18, 4.10), 20.0, 47.0, 80.0, 112.0, 0.1),
    "Knowles HODVTEC-31618 (Dual Woofer BA)": ((7.87, 4.09, 5.59), 10.0, 19.0, 48.0, 123.0, 0.1),
    "Knowles WBFK-30095 (Tweeter BA)": ((5.00, 2.73, 1.93), 12.5, 12.5, 13.8, 96.0, 0.1),
    "Knowles GQ-30783-000 (Dual 2-Way BA)": ((6.30, 4.29, 4.92), 12.5, 21.5, 39.4, 109.5, 0.101),
    "Knowles SR-32453 (Full-Range BA)": ((4.06, 6.40, 6.40), 25.0, 32.5, 46.0, 105.0, 0.1),
    "Knowles RAB-32033 (Full-Range BA)": ((5.15, 2.96, 2.58), 22.0, 33.5, 52.0, 106.5, 0.115),
    "Knowles RAB-32257 (Full-Range BA)": ((5.15, 2.96, 2.58), 22.0, 33.0, 49.5, 106.2, 0.115),
    "Knowles SWFK-31736 (Dual Tweeter BA)": ((5.00, 2.73, 3.86), 6.3, 6.6, 6.9, 102.0, 0.1),
    "Knowles GK-31732 (3-BA Hybrid Package)": ((9.46, 7.18, 6.81), 24.1, 23.0, 11.0, 113.0, 0.1),
    "Knowles GV-32830 (Woofer BA)": ((7.87, 6.78, 5.59), 35.0, 50.0, 28.0, 113.0, 0.1),
    "Knowles RAF-32873 (Mid/High BA)": ((5.15, 2.96, 2.58), 22.0, 33.0, 50.0, 106.2, 0.115),
    "Sonion 38D1XJ (Dual Woofer BA)": ((7.87, 5.60, 4.09), 12.5, 17.5, 22.5, 104.5, 0.1),
    "Sonion 33AJ007i (Woofer BA)": ((7.87, 5.60, 4.09), 12.0, 18.0, 28.0, 116.0, 0.1),
    "Sonion 2356 (Mid/Full BA)": ((6.30, 4.29, 2.96), 26.0, 31.5, 41.5, 106.5, 0.1),
}
DB01 = "Sonion EST65DB01 (Dual High-Sens EST)"
EST = "Sonion EST65DA01 (Electrostatic)"


@pytest.mark.parametrize("name", OFFICIAL)
def test_confirmed_models_carry_the_datasheet_values(name):
    dims, r_dc, z_500, z_1k, spl, volts = OFFICIAL[name]
    d = get_driver_preset(name)
    assert (d.pkg_length_mm, d.pkg_width_mm, d.pkg_height_mm) == pytest.approx(dims)
    assert d.dc_resistance_ohm == r_dc
    z = dict(d.z_points)
    assert z[500.0] == pytest.approx(z_500, abs=0.02)
    assert z[1000.0] == pytest.approx(z_1k, abs=0.02)
    assert dict(d.fr_points)[1000.0] == pytest.approx(spl - 20 * np.log10(volts), abs=0.01)
    assert d.sensitivity_db_spl_at_1v == dict(d.fr_points)[1000.0]
    assert d.data_status == "official" and d.data_url.startswith(
        (
            "https://www.knowles.com/",
            "https://product.knowles.com/",
            "https://www.soundlinkhearing.net/",
            "https://ja.aliexpress.com/",
        )
    )


def test_every_preset_says_where_its_data_comes_from():
    assert len(DRIVER_PRESETS) == 88
    assert {n for n, d in DRIVER_PRESETS.items() if d.data_status == "official"} == {*OFFICIAL, DB01}
    for name, d in DRIVER_PRESETS.items():
        assert d.name == name
        assert d.data_status_label, name
        for pts in (d.fr_points, d.z_points):
            f = [p[0] for p in pts]
            assert f == sorted(set(f)), name
        if d.data_status != "official":
            assert "datasheet" not in d.fr_source.lower() and "公式" not in d.fr_source, name
        if d.data_status == "partial":
            assert d.data_note, name


def test_est65db01_carries_the_datasheet_values():
    d = get_driver_preset(DB01)
    assert (d.pkg_length_mm, d.pkg_width_mm, d.pkg_height_mm) == (3.55, 3.55, 2.54)
    assert d.transformer_size_mm == (10.95, 3.70, 5.00)
    z = dict(d.z_points)
    assert (d.dc_resistance_ohm, z[1000.0], z[5000.0]) == (3.4, 6.5, 9.5)
    assert dict(d.fr_points)[10000.0] == pytest.approx(96.5 + 20.0)
    ch = _project_with(DB01).channels[0]
    tip, _ = _driver_spout_pose(ch, np.zeros(3), np.array([0.0, 20.0, 0.0]))
    assert np.linalg.norm(tip) == pytest.approx(3.55 / 2 + 1.60)


def test_assumed_transformer_size_is_marked_as_unconfirmed():
    d = get_driver_preset("Sonion EST65QB02 (Quad Electrostatic)")
    assert d.transformer_size_mm == (10.95, 3.70, 5.00)
    assert d.data_status == "estimated" and "仮定" in d.data_note and "未確認" in d.data_note


def test_former_name_still_resolves():
    assert get_driver_preset("Knowles SR-32453 (Tweeter BA)").name == "Knowles SR-32453 (Full-Range BA)"


def test_only_electrostatic_tweeters_need_a_transformer():
    need = {n for n, d in DRIVER_PRESETS.items() if d.needs_step_up_transformer}
    assert EST in need and len(need) >= 3
    assert all("EST" in n for n in need)


def _project_with(name):
    project = create_default_project()
    project.channels = project.channels[:1]
    project.channels[0].driver = get_driver_preset(name)
    return project


@pytest.mark.parametrize("name,expected", [(EST, True), (DB01, True), ("Knowles CI-22955 (Woofer BA)", False)])
def test_transformer_is_listed_as_a_separate_part(tmp_path, name, expected):
    project = _project_with(name)
    bom = export_bom_csv(project, tmp_path / "bom.csv").read_text(encoding="utf-8-sig")
    page = export_design_report_html(project, simulate_project(project), tmp_path / "r.html").read_text(encoding="utf-8")
    assert ("Step-up Transformer" in bom) is expected
    assert ("昇圧トランス" in page) is expected
    if name == DB01:
        assert "10.95×3.70×5.00 mm" in bom and "10.95×3.70×5.00 mm" in page


def test_editor_and_picker_show_the_status():
    panel = DriverEditorWidget(_project_with(EST))
    ch = panel._project.channels[0]
    panel._update_custom_file_label(ch)
    assert "推定値" in panel.lbl_custom_files.text() and "昇圧トランス" in panel.lbl_custom_files.text()

    ch.driver = get_driver_preset("Knowles CI-22955 (Woofer BA)")
    panel._update_custom_file_label(ch)
    assert "ドライバーデータ: 公式値" in panel.lbl_custom_files.text()

    # Driver saved inside a project before the status existed.
    ch.driver.data_status = ch.driver.data_note = ""
    panel._update_custom_file_label(ch)
    assert "選び直す" in panel.lbl_custom_files.text()

    picker = DriverPickerDialog()
    rows = [picker.list_widget.item(i).text() for i in range(picker.list_widget.count())]
    assert len(rows) == 88 and all("値]" in r for r in rows)
    # Left to reference counting, a stand-alone editor panel can crash the interpreter at exit.
    shiboken6.delete(picker)
    shiboken6.delete(panel)
