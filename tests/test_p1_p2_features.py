"""Verification tests for P1 (schema/portability) and P2 (keep-outs, watertight CAD, extended crossover, acoustics)."""

import json
import struct
from collections import Counter
from pathlib import Path

import numpy as np

from iem_designer.data import create_default_project, get_driver_preset
from iem_designer.engine.acoustics import evaluate_acoustic_path, solve_parallel_canal_coupling
from iem_designer.engine.advanced_sim import analyze_electrical_stress_and_headroom
from iem_designer.engine.circuit import driver_impedance, evaluate_channel_circuit
from iem_designer.engine.exporters import export_bom_csv, export_spice_netlist
from iem_designer.engine.layout import (
    _swept_tube_triangles,
    audit_driver_layout,
    estimate_internal_cavity_volume_mm3,
    export_fusion360_script,
    export_layout_guide_stl,
)
from iem_designer.engine.synthesizer import simulate_project
from iem_designer.models import (
    AcousticPath,
    CrossoverNetwork,
    DriverChannel,
    DriverPlacement,
    IEMProject,
    SharedNozzleBore,
    TubeSegment,
)
from iem_designer.models.crossover import TransformerElecSpec
from iem_designer.models.project import PROJECT_SCHEMA_VERSION, keepout_bodies


def _is_watertight_manifold(tris: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> bool:
    edge_counts: Counter[tuple[tuple[int, int, int], tuple[int, int, int]]] = Counter()

    def _q(v: np.ndarray) -> tuple[int, int, int]:
        return (int(round(float(v[0]) * 1000)), int(round(float(v[1]) * 1000)), int(round(float(v[2]) * 1000)))

    for v0, v1, v2 in tris:
        p0, p1, p2 = _q(v0), _q(v1), _q(v2)
        for a, b in ((p0, p1), (p1, p2), (p2, p0)):
            key = (a, b) if a < b else (b, a)
            edge_counts[key] += 1
    return bool(edge_counts) and all(c == 2 for c in edge_counts.values())


def test_p1_schema_version_legacy_migration_and_relative_paths(tmp_path: Path):
    proj_dir = tmp_path / "proj_a"
    assets_dir = proj_dir / "assets"
    assets_dir.mkdir(parents=True)
    shell_file = assets_dir / "shell.step"
    fr_file = assets_dir / "drv.frd"
    z_file = assets_dir / "drv.zma"
    shell_file.write_text("ISO-10303-21;", encoding="utf-8")
    fr_file.write_text("100 100 0\n1000 100 0\n", encoding="utf-8")
    z_file.write_text("100 20 0\n1000 25 0\n", encoding="utf-8")

    proj = create_default_project()
    proj.shell.source_path = str(shell_file)
    proj.channels[0].driver.custom_fr_path = str(fr_file)
    proj.channels[0].driver.custom_z_path = str(z_file)
    saved = proj.save_json(proj_dir / "design.iem.json")

    raw = json.loads(saved.read_text(encoding="utf-8"))
    assert raw["schema_version"] == PROJECT_SCHEMA_VERSION
    assert raw["shell"]["source_path"] == "assets/shell.step"
    assert raw["channels"][0]["driver"]["custom_fr_path"] == "assets/drv.frd"

    loaded = IEMProject.load_json(saved)
    assert loaded.schema_version == PROJECT_SCHEMA_VERSION
    assert Path(loaded.shell.source_path) == shell_file.resolve()
    assert Path(loaded.channels[0].driver.custom_fr_path) == fr_file.resolve()

    # Legacy file without schema_version loads cleanly and upgrades to current schema_version
    del raw["schema_version"]
    legacy_path = proj_dir / "legacy.iem.json"
    legacy_path.write_text(json.dumps(raw), encoding="utf-8")
    migrated = IEMProject.load_json(legacy_path)
    assert migrated.schema_version == PROJECT_SCHEMA_VERSION


def test_p2_hardware_keepouts_volume_collision_and_presets():
    proj = create_default_project()
    v_base = estimate_internal_cavity_volume_mm3(proj, None)

    proj.hardware_keepouts.pcb.enabled = True
    proj.hardware_keepouts.socket.enabled = True
    proj.hardware_keepouts.apply_socket_preset("mmcx")
    assert proj.hardware_keepouts.socket_type == "mmcx"
    assert proj.hardware_keepouts.socket.label == "MMCX Socket"
    assert len(keepout_bodies(proj)) == 2

    v_with_ko = estimate_internal_cavity_volume_mm3(proj, None)
    assert v_with_ko < v_base

    # Place PCB directly on top of channel 0 -> collision must be detected
    p0 = proj.channels[0].placement
    proj.hardware_keepouts.pcb.x_mm = p0.x_mm
    proj.hardware_keepouts.pcb.y_mm = p0.y_mm
    proj.hardware_keepouts.pcb.z_mm = p0.z_mm
    audit = audit_driver_layout(proj, None)
    assert any("Crossover PCB" in pair for pair in audit.collisions)

    # Carving keep-out boxes from a CavityField marks the PCB interior negative and keeps free space positive
    from iem_designer.engine.layout_optimizer import CavityField, carve_keepouts_from_cavity

    sdf = np.full((25, 25, 25), 5.0, dtype=np.float32)
    field = CavityField(origin=np.array([-6.0, -6.0, -6.0]), voxel_mm=0.5, clearance=sdf, volume_mm3=1000.0, wall_pts=np.empty((0, 3)))
    proj.hardware_keepouts.pcb.x_mm = 0.0
    proj.hardware_keepouts.pcb.y_mm = 0.0
    proj.hardware_keepouts.pcb.z_mm = 0.0
    carved = carve_keepouts_from_cavity(field, keepout_bodies(proj))
    assert float(carved.sample(np.array([[0.0, 0.0, 0.0]]))[0]) < 0.0
    assert float(carved.sample(np.array([[5.5, 5.5, 5.5]]))[0]) > 0.0


def test_p2_watertight_swept_tube_and_stl_and_fusion_script(tmp_path: Path):
    curve = np.array([[0.0, 0.0, 0.0], [2.0, 0.5, 1.0], [4.0, 0.2, 3.0], [6.0, 0.0, 6.0]])
    radii = np.array([0.75, 0.75, 1.0, 1.25])
    tris = _swept_tube_triangles(curve, radii, sides=12)
    assert _is_watertight_manifold(tris), "Swept stepped tube must be a closed watertight 2-manifold"

    proj = create_default_project()
    proj.channels[1].acoustic.merge_group = "Merge A"
    proj.channels[2].acoustic.merge_group = "Merge A"
    proj.shared_nozzle = SharedNozzleBore(enabled=True, length_mm=5.0, inner_diameter_mm=2.8)
    proj.hardware_keepouts.pcb.enabled = True

    stl_path = export_layout_guide_stl(proj, tmp_path / "guide.stl")
    data = stl_path.read_bytes()
    n_tris = struct.unpack("<I", data[80:84])[0]
    assert n_tris > 100
    assert len(data) == 84 + n_tris * 50

    py_path = export_fusion360_script(proj, tmp_path / "fusion.py")
    txt = py_path.read_text(encoding="utf-8")
    assert "CutFeatureOperation" in txt
    assert "_add_ref_box" in txt
    assert "Crossover PCB" in txt
    assert "Shared Y-junction nozzle trunk: Merge A" in txt


def test_p2_extended_crossover_topology_transformer_and_exports(tmp_path: Path):
    freqs = np.geomspace(20.0, 20000.0, 256)
    z_d = np.full_like(freqs, 16.0, dtype=np.complex128)

    # Parallel RC bypass across Rs produces high-shelf boost
    xo_r = CrossoverNetwork(enabled=True, series_r_ohm=33.0)
    xo_byp = CrossoverNetwork(enabled=True, series_r_ohm=33.0, series_r_bypass_c_uf=0.47)
    h_r, _ = evaluate_channel_circuit(freqs, z_d, xo_r)
    h_byp, _ = evaluate_channel_circuit(freqs, z_d, xo_byp)
    assert float(np.abs(h_byp[-1])) > float(np.abs(h_r[-1])) * 1.5
    assert np.isclose(float(np.abs(h_byp[0])), float(np.abs(h_r[0])), rtol=0.05)

    # 2nd ladder stage steepens low-pass rolloff (3rd/4th order)
    xo_1st = CrossoverNetwork(enabled=True, series_l_mh=0.5, shunt_c_uf=2.2)
    xo_2st = CrossoverNetwork(
        enabled=True,
        series_l_mh=0.5,
        series_l_dcr_ohm=1.5,
        shunt_c_uf=2.2,
        stage2_series_l_mh=0.5,
        stage2_shunt_c_uf=2.2,
    )
    h_1, _ = evaluate_channel_circuit(freqs, z_d, xo_1st)
    h_2, _ = evaluate_channel_circuit(freqs, z_d, xo_2st)
    assert float(np.abs(h_2[-1])) < float(np.abs(h_1[-1])) * 0.25

    # EST transformer boosts midband voltage by ~turns ratio and rolls off extreme low/high ends
    tf_xo = CrossoverNetwork(
        enabled=True,
        transformer=TransformerElecSpec(
            enabled=True,
            turns_ratio=10.0,
            primary_dcr_ohm=2.0,
            magnetizing_l_mh=12.0,
            leakage_l_mh=0.08,
            max_input_vrms=0.5,
        ),
    )
    h_tf, _ = evaluate_channel_circuit(freqs, np.full_like(freqs, 1000.0, dtype=np.complex128), tf_xo)
    idx_1k = int(np.argmin(np.abs(freqs - 1000.0)))
    assert 6.0 < float(np.abs(h_tf[idx_1k])) < 10.5
    assert float(np.abs(h_tf[0])) < float(np.abs(h_tf[idx_1k])) * 0.8

    # Stress check warns on transformer over-voltage
    proj = create_default_project()
    proj.channels[0].invert_polarity = True
    proj.channels[0].crossover = xo_byp.model_copy(
        update={
            "series_l_mh": 0.4,
            "series_l_dcr_ohm": 2.0,
            "stage2_series_c_uf": 4.7,
            "transformer": tf_xo.transformer,
        }
    )
    stress = analyze_electrical_stress_and_headroom(proj, target_spl_db=115.0)
    assert any("昇圧トランス入力" in w for w in stress.warnings)

    # SPICE netlist actually inverts polarity via Epol and outputs new components
    cir = export_spice_netlist(proj, tmp_path / "ext.cir").read_text(encoding="utf-8")
    assert "Epol_" in cir
    assert "Cb_" in cir
    assert "Rls_" in cir
    assert "Cs2_" in cir
    assert "Ktf_" in cir

    bom = export_bom_csv(proj, tmp_path / "ext_bom.csv").read_text(encoding="utf-8-sig")
    assert "Bypass Cap (Cb)" in bom
    assert "DCR=" in bom
    assert "Capacitor (Cs2)" in bom
    assert "EST Transformer (Elec)" in bom


def test_p2_nozzle_end_correction_and_parallel_canal_coupling():
    freqs = np.geomspace(2000.0, 16000.0, 256)
    p_narrow = AcousticPath(tubes=[TubeSegment(length_mm=10.0, inner_diameter_mm=1.2)])
    p_wide = AcousticPath(tubes=[TubeSegment(length_mm=10.0, inner_diameter_mm=2.8)])
    h_n = np.abs(evaluate_acoustic_path(freqs, p_narrow))
    h_w = np.abs(evaluate_acoustic_path(freqs, p_wide))
    assert abs(float(freqs[int(np.argmax(h_n))]) - float(freqs[int(np.argmax(h_w))])) > 500.0

    # Empty tube path must still respect coupler/seal_leak instead of returning ones early
    from iem_designer.models import CouplerSpec

    h_leak = np.abs(evaluate_acoustic_path(np.array([30.0, 1000.0]), AcousticPath(tubes=[]), coupler=CouplerSpec(seal_leak_ratio=0.5)))
    assert h_leak[0] < h_leak[1] * 0.8

    # Parallel canal coupling: N=1 equals uncoupled; N=2 differs due to mutual shunt admittance
    from iem_designer.engine.acoustics import BA_DRIVER_Z_ACOUST_MKS, build_branch_abcd

    abcd1 = build_branch_abcd(freqs, p_narrow)
    abcd2 = build_branch_abcd(freqs, p_wide)
    p_ones = np.ones_like(freqs, dtype=np.complex128)
    solo = solve_parallel_canal_coupling(freqs, [abcd1], [p_ones], [BA_DRIVER_Z_ACOUST_MKS], [0.6e-3])[0]
    ref_solo = evaluate_acoustic_path(freqs, p_narrow)
    assert np.allclose(solo, ref_solo, rtol=1e-5, atol=1e-5)

    paired = solve_parallel_canal_coupling(
        freqs, [abcd1, abcd2], [p_ones, p_ones], [BA_DRIVER_Z_ACOUST_MKS, BA_DRIVER_Z_ACOUST_MKS], [0.6e-3, 1.4e-3]
    )[0]
    assert not np.allclose(paired, solo)
