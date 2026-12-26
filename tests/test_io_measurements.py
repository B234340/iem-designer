"""Tests for REW/CSV measurement loading, smoothing, and STL parsing."""

import struct
from pathlib import Path

import numpy as np

from iem_designer.engine.io_measurements import (
    _decode_step_string,
    load_cad_template_summary,
    load_fr_file,
    load_step_summary,
    load_stl_summary,
    smooth_fr,
)


def test_load_rew_text_and_csv(tmp_path: Path):
    rew_file = tmp_path / "rew.txt"
    rew_file.write_text(
        "* Freq(Hz) SPL(dB) Phase(degrees)\n"
        "20.0 95.2 10.5\n"
        "1000.0 100.0 0.0\n"
        "10000.0 92.5 -45.0\n",
        encoding="utf-8",
    )
    f, db, ph = load_fr_file(rew_file)
    assert len(f) == 3
    assert np.isclose(db[1], 100.0)
    assert ph is not None and np.isclose(ph[2], -45.0)

    csv_file = tmp_path / "autoeq.csv"
    csv_file.write_text(
        "frequency,raw\n"
        "100,98.1\n"
        "20,104.5\n"
        "2000,102.3\n",
        encoding="utf-8",
    )
    f2, db2, ph2 = load_fr_file(csv_file)
    assert np.all(np.diff(f2) > 0)
    assert ph2 is None
    assert np.isclose(db2[0], 104.5)


def test_smoothing_reduces_variance():
    freqs = np.geomspace(20.0, 20000.0, 400)
    rng = np.random.default_rng(42)
    noisy = 100.0 + rng.normal(0.0, 3.0, size=freqs.shape)
    smoothed = smooth_fr(freqs, noisy, fraction=6)
    assert np.std(smoothed) < np.std(noisy)
    assert np.allclose(smooth_fr(freqs, noisy, fraction=0), noisy)


def test_load_ascii_and_binary_stl(tmp_path: Path):
    ascii_stl = tmp_path / "shell_ascii.stl"
    ascii_stl.write_text(
        "solid box\n"
        "  facet normal 0 0 1\n"
        "    outer loop\n"
        "      vertex 0 0 0\n"
        "      vertex 10 0 0\n"
        "      vertex 10 20 15\n"
        "    endloop\n"
        "  endfacet\n"
        "endsolid box\n",
        encoding="utf-8",
    )
    s_ascii = load_stl_summary(ascii_stl)
    assert s_ascii["format"] == "ascii"
    assert s_ascii["triangle_count"] == 1
    assert np.allclose(s_ascii["dimensions_mm"], [10.0, 20.0, 15.0])

    bin_stl = tmp_path / "shell_bin.stl"
    header = b"Fusion IEM Shell".ljust(80, b"\x00")
    tri_data = struct.pack(
        "<12fH",
        0.0, 0.0, 1.0,
        0.0, 0.0, 0.0,
        12.0, 0.0, 0.0,
        0.0, 18.0, 9.0,
        0,
    )
    bin_stl.write_bytes(header + struct.pack("<I", 1) + tri_data)
    s_bin = load_stl_summary(bin_stl)
    assert s_bin["format"] == "binary"
    assert s_bin["triangle_count"] == 1
    assert np.allclose(s_bin["dimensions_mm"], [12.0, 18.0, 9.0])


def test_decode_step_japanese_string():
    assert _decode_step_string(r"\X2\672C4F53\X0\\") == "本体\\"
    assert _decode_step_string(r"\X2\672C4F53\X0") == r"\X2\672C4F53\X0"
    assert _decode_step_string(r"\X2\30D530A730A430B930D730EC30FC30C8\X0\\") == "フェイスプレート\\"


def test_load_bundled_iem_step_template():
    step_path = Path(__file__).resolve().parents[1] / "assets" / "templates" / "IEM.step"
    assert step_path.is_file()

    summary = load_step_summary(step_path)
    assert summary["format"] == "step"
    assert "本体" in summary["solid_names"]
    assert "フェイスプレート" in summary["solid_names"]
    assert summary["suggested_nozzle_id_mm"] == 4.25
    dx, dy, dz = summary["dimensions_mm"]
    assert 10.0 <= dx <= 60.0
    assert 10.0 <= dy <= 60.0
    assert 10.0 <= dz <= 60.0
    assert summary["sample_points"].shape[1] == 3

    dispatched = load_cad_template_summary(step_path)
    assert dispatched["format"] == "step"
