"""Tests for SPICE, BOM, REW FR/Z, and layout guide STL exporters."""

from pathlib import Path

from iem_designer.data import create_default_project
from iem_designer.engine.exporters import (
    export_bom_csv,
    export_simulation_fr_txt,
    export_spice_netlist,
)
from iem_designer.engine.io_measurements import load_fr_file, load_stl_summary
from iem_designer.engine.layout import export_layout_guide_stl
from iem_designer.engine.synthesizer import simulate_project


def test_all_exporters(tmp_path: Path):
    proj = create_default_project()
    sim = simulate_project(proj)

    cir_path = export_spice_netlist(proj, tmp_path / "iem.cir")
    cir_text = cir_path.read_text(encoding="utf-8")
    assert "V1 in 0 AC 1" in cir_text
    assert ".ac dec 100 20 20k" in cir_text
    assert ".end" in cir_text

    bom_path = export_bom_csv(proj, tmp_path / "bom.csv")
    bom_text = bom_path.read_text(encoding="utf-8-sig")
    assert "Channel,Category,Value / Part,Qty,Notes" in bom_text
    assert "Driver" in bom_text

    fr_path = export_simulation_fr_txt(sim, tmp_path / "sim_fr.txt")
    f, db, ph = load_fr_file(fr_path)
    assert len(f) == len(sim.freqs)
    assert ph is not None

    stl_path = export_layout_guide_stl(proj, tmp_path / "guide.stl")
    summary = load_stl_summary(stl_path)
    assert summary["format"] == "binary"
    # Watertight cylinders (DD + magnet yoke) + boxes + continuous capped swept bores
    assert summary["triangle_count"] > 660
