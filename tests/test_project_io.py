"""Tests for JSON serialization round-trip of IEMProject."""

from pathlib import Path

from iem_designer.data import create_default_project
from iem_designer.models import IEMProject


def test_project_json_roundtrip(tmp_path: Path):
    proj = create_default_project()
    proj.shell.source_path = "C:/models/my_shell.stl"
    proj.shell.nozzle_length_mm = 7.5
    out = proj.save_json(tmp_path / "sample.iem.json")

    loaded = IEMProject.load_json(out)
    assert loaded.name == proj.name
    assert len(loaded.channels) == len(proj.channels)
    assert loaded.source_impedance_ohm == proj.source_impedance_ohm
    assert loaded.shell.source_path == "C:/models/my_shell.stl"
    assert loaded.shell.nozzle_length_mm == 7.5
    assert loaded.model_dump() == proj.model_dump()
