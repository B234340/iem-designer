"""Regression tests for defects found in the project review."""

import json
import struct

import numpy as np
import pytest

from iem_designer.data import create_default_project, create_iem_preset
from iem_designer.engine.circuit import driver_impedance
from iem_designer.engine.io_measurements import load_cad_template_summary, load_fr_file, load_stl_summary
from iem_designer.engine.layout import auto_pack_drivers_checked, audit_driver_layout
from iem_designer.engine.peq import PEQBand, evaluate_peq_response_db, format_equalizer_apo
from iem_designer.engine.synthesizer import base_driver_response, simulate_project


@pytest.fixture
def window():
    widgets = pytest.importorskip("PySide6.QtWidgets")
    app = widgets.QApplication.instance() or widgets.QApplication([])
    from iem_designer.ui.main_window import MainWindow

    win = MainWindow()
    yield win
    win.close()
    app.processEvents()


def _saved(tmp_path, name):
    project = create_default_project()
    project.name = name
    return project.save_json(tmp_path / f"{name}.iem.json")


def _name_in(path):
    return json.loads(path.read_text(encoding="utf-8"))["name"]


def test_save_after_undoing_open_keeps_both_files(window, tmp_path):
    a, b = _saved(tmp_path, "A"), _saved(tmp_path, "B")
    window.handle_dropped_file(str(a))
    window.handle_dropped_file(str(b))

    window.undo_project()
    assert window.project.name == "A" and window._current_file == a and "A" in window.windowTitle()
    window._save_project()
    assert (_name_in(a), _name_in(b)) == ("A", "B")

    window.redo_project()
    assert window.project.name == "B" and window._current_file == b
    window._save_project()
    assert (_name_in(a), _name_in(b)) == ("A", "B")


def test_undoing_an_edit_after_save_as_keeps_the_new_file(window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog

    window.handle_dropped_file(str(_saved(tmp_path, "A")))
    window._on_browser_channel_toggled(0, False)
    new = tmp_path / "copy.iem.json"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(new), ""))
    window._save_project_as()
    window.undo_project()
    assert window._current_file == new


def test_response_outside_measured_range_holds_the_end_values(tmp_path):
    f_meas = np.geomspace(100.0, 10000.0, 200)
    db = 100.0 + 3.0 * np.sin(np.log(f_meas) * 3.0)
    path = tmp_path / "fr.txt"
    path.write_text("\n".join(f"{f} {v:.3f}" for f, v in zip(f_meas, db)), encoding="utf-8")
    driver = create_default_project().channels[0].driver
    driver.custom_fr_path = str(path)
    freqs = np.geomspace(20.0, 20000.0, 300)
    out = 20.0 * np.log10(np.abs(base_driver_response(freqs, driver)))
    assert np.allclose(out[freqs < 100.0], db[0], atol=0.01)
    assert np.allclose(out[freqs > 10000.0], db[-1], atol=0.01)

    driver.z_points = [(100.0, 20.0), (1000.0, 40.0), (2000.0, 90.0)]
    z = np.abs(driver_impedance(freqs, driver))
    assert z.min() >= 20.0 - 1e-6 and z.max() <= 90.0 + 1e-6


@pytest.mark.parametrize(
    "text, values, phase",
    [
        ("frequency,raw,error,smoothed\n100,90.5,5,90\n1000,91.5,6,90\n", [90.5, 91.5], None),
        ("Freq (Hz),SPL (dB),Phase (deg)\n100,90.5,10\n1000,91.5,20\n", [90.5, 91.5], [10.0, 20.0]),
        ("Freq,SPL,Z,Phase\n100,90.5,30,10\n1000,91.5,31,20\n", [90.5, 91.5], [10.0, 20.0]),
        ("* Freq(Hz) SPL(dB) Phase(degrees)\n100 90.5 10\n1000 91.5 20\n", [90.5, 91.5], [10.0, 20.0]),
        ("* Measured 20 Hz to 20 kHz\n100 90.5 10\n1000 91.5 20\n", [90.5, 91.5], [10.0, 20.0]),
        ("100 90.5 10\n1000 91.5 20\n", [90.5, 91.5], [10.0, 20.0]),
        ("100;90,5\n1000;91,5\n", [90.5, 91.5], None),
        ("100,0\t90,5\t10,0\n1000,0\t91,5\t20,0\n", [90.5, 91.5], [10.0, 20.0]),
        ("100,90\n1000,91\n", [90.0, 91.0], None),
        ("100, 90, 10\n1000, 91, 20\n", [90.0, 91.0], [10.0, 20.0]),
    ],
)
def test_fr_file_columns_and_decimal_commas(tmp_path, text, values, phase):
    path = tmp_path / "m.csv"
    path.write_text(text, encoding="utf-8")
    freqs, vals, ph = load_fr_file(path)
    assert freqs.tolist() == [100.0, 1000.0]
    assert vals.tolist() == values
    assert (ph is None) if phase is None else (ph.tolist() == phase)


def _write_stl(path, tris):
    rec = np.zeros(len(tris), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["v"] = tris
    path.write_bytes(b"\0" * 80 + struct.pack("<I", len(tris)) + rec.tobytes())
    return path


def test_stl_mesh_is_indexed_with_sharp_cube_edges(tmp_path):
    c = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=float) * 10.0
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    tris = np.array([[c[q[i]] for i in t] for q in quads for t in ((0, 1, 2), (0, 2, 3))])
    s = load_stl_summary(_write_stl(tmp_path / "cube.stl", tris))
    assert np.allclose(s["mesh_vertices"][s["mesh_faces"]], tris)
    assert len(s["mesh_vertices"]) == 24 and len(s["feature_edges"]) == 12
    assert np.allclose(np.abs(s["mesh_normals"]).max(axis=1), 1.0)


def test_auto_pack_respects_the_walls_of_an_stl_shell(tmp_path):
    from test_layout_optimizer import _deepest_wall_intrusion

    project = create_iem_preset("4-BA Studio Monitor (HODVTEC + ED + TWFK)")
    step = load_cad_template_summary(project.shell.source_path)
    tris = np.asarray(step["mesh_vertices"], dtype=float)[np.asarray(step["mesh_faces"])]
    stl = load_cad_template_summary(_write_stl(tmp_path / "shell.stl", tris))
    ok, packed, msg = auto_pack_drivers_checked(project, stl)
    assert ok, msg
    assert not audit_driver_layout(packed, stl).collisions
    centroids = tris.mean(axis=1)
    assert _deepest_wall_intrusion(packed, stl, np.vstack([tris.reshape(-1, 3), centroids])) <= 0.0


def test_replication_keeps_the_bore_cap_when_a_notch_is_added(monkeypatch):
    import iem_designer.engine.replicator as rep

    project = create_iem_preset("Knowles Studio 4-Way (CI-30120 + GQ-30783 + SWFK-32625)")
    freqs = np.geomspace(20.0, 20000.0, 160)
    ref = simulate_project(project, freqs).total_spl_db - 7.0 * np.exp(-((np.log2(freqs / 5500.0) / 0.25) ** 2))
    seen = []
    original = rep._collect_decision_specs

    def spy(*args, **kwargs):
        out = original(*args, **kwargs)
        seen.extend(hi for _, attr, _, _, hi in out[0] if attr == "bore_diameter_mm")
        return out

    notch = []
    add_notch = rep._maybe_add_hf_notch
    monkeypatch.setattr(rep, "_collect_decision_specs", spy)
    monkeypatch.setattr(rep, "_maybe_add_hf_notch", lambda *a, **k: notch.append(add_notch(*a, **k)) or notch[-1])
    res = rep.replicate_iem_from_fr(
        project, freqs, ref, optimize_bores=True, snap_series="E12", max_nfev=20,
        bore_diameter_max_mm={c.id: 1.0 for c in project.channels},
    )
    assert any(notch), "the scenario must reach the notch stage"
    assert max(seen) <= 1.0
    assert all(t.inner_diameter_mm <= 1.0 for c in res.replicated_project.channels for t in c.acoustic.tubes[:1])


def test_peq_preamp_covers_overlapping_bands():
    bands = [PEQBand(3000.0, 8.0, 1.0), PEQBand(3600.0, 8.0, 1.0)]
    preamp = float(format_equalizer_apo(bands).splitlines()[0].split()[1])
    peak = evaluate_peq_response_db(np.geomspace(20.0, 20000.0, 4000), bands).max()
    assert peak + preamp <= 0.005
    assert preamp > -peak - 0.1
    assert format_equalizer_apo([PEQBand(1000.0, -3.0, 1.0)]).startswith("Preamp: ") and "-3.00" not in format_equalizer_apo([PEQBand(1000.0, -3.0, 1.0)]).splitlines()[0]
