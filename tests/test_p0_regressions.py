"""Regression tests for P0 fixes (h_vent squaring, cavity volume, shared nozzle throat, depth sweep, replicator cost)."""

import numpy as np

from iem_designer.data import create_default_project
from iem_designer.engine.acoustics import evaluate_dd_cavity_coupling, evaluate_vent_transfer
from iem_designer.engine.advanced_sim import run_fit_sensitivity_sweep
from iem_designer.engine.layout import audit_driver_layout, estimate_internal_cavity_volume_mm3
from iem_designer.engine.synthesizer import simulate_project
from iem_designer.models import AcousticPath, CouplerSpec, DDCavitySpec, DriverChannel, IEMProject, SharedNozzleBore, TubeSegment, VentSpec


def _box_mesh(lo, hi, flip: bool = False):
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    verts = np.array(
        [
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ],
        dtype=float,
    )
    faces = np.array(
        [
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3],
            [1, 2, 6], [1, 6, 5],
        ],
        dtype=int,
    )
    if flip:
        faces = faces[:, [0, 2, 1]]
    return verts, faces


def test_direct_channel_applies_vent_and_dd_cavity_once():
    """h_vent (vent + DD cavity) must be applied exactly once on Direct (non-merged) channels."""
    freqs = np.geomspace(20.0, 20000.0, 128)
    base_proj = create_default_project()
    ch = base_proj.channels[0].model_copy(deep=True)
    ch.acoustic.merge_group = "Direct"
    ch.acoustic.vent = VentSpec(enabled=False)
    ch.acoustic.dd_cavity = DDCavitySpec(enabled=False)

    proj_off = IEMProject(name="Off", channels=[ch])
    sim_off = simulate_project(proj_off, freqs=freqs)

    # Vent only
    ch_vent = ch.model_copy(deep=True)
    ch_vent.acoustic.vent = VentSpec(enabled=True, back_vent_diameter_mm=0.8, back_vent_length_mm=1.2, back_vent_damping_ohm=150.0)
    proj_vent = IEMProject(name="Vent", channels=[ch_vent])
    sim_vent = simulate_project(proj_vent, freqs=freqs)

    h_vent = evaluate_vent_transfer(freqs, ch_vent.acoustic.vent, env=proj_vent.environment)
    expected_delta_db = 20.0 * np.log10(np.maximum(np.abs(h_vent), 1e-12))
    actual_delta_db = sim_vent.total_spl_db - sim_off.total_spl_db
    assert np.allclose(actual_delta_db, expected_delta_db, atol=1e-4)

    # Acoustic display curve should also match the single h_vent application
    assert np.allclose(
        sim_vent.channel_acoustic_db[ch_vent.id] - sim_off.channel_acoustic_db[ch.id],
        expected_delta_db,
        atol=1e-4,
    )


def test_direct_channel_dd_cavity_no_double_application():
    """DD cavity transfer function contributes once to acoustic_db and matches non-doubled FR shift."""
    freqs = np.geomspace(20.0, 20000.0, 128)
    base_proj = create_default_project()
    ch = base_proj.channels[0].model_copy(deep=True)
    ch.acoustic.merge_group = "Direct"
    ch.acoustic.vent = VentSpec(enabled=False)
    ch.acoustic.dd_cavity = DDCavitySpec(enabled=False)
    sim_off = simulate_project(IEMProject(name="Off", channels=[ch]), freqs=freqs)

    ch_on = ch.model_copy(deep=True)
    ch_on.acoustic.dd_cavity = DDCavitySpec(
        enabled=True,
        back_volume_mm3=350.0,
        back_vent_enabled=True,
        back_vent_diameter_mm=1.0,
        back_vent_length_mm=1.2,
        back_vent_damping_ohm=200.0,
    )
    proj_on = IEMProject(name="DD", channels=[ch_on])
    sim_on = simulate_project(proj_on, freqs=freqs)

    h_dd_cav, _ = evaluate_dd_cavity_coupling(
        freqs,
        ch_on.acoustic.dd_cavity,
        resonance_hz=ch_on.driver.resonance_hz,
        q_factor=ch_on.driver.q_factor,
        pkg_length_mm=ch_on.driver.pkg_length_mm,
        env=proj_on.environment,
    )
    expected_dd_db = 20.0 * np.log10(np.maximum(np.abs(h_dd_cav), 1e-12))
    actual_acoust_db = sim_on.channel_acoustic_db[ch_on.id] - sim_off.channel_acoustic_db[ch.id]
    assert np.allclose(actual_acoust_db, expected_dd_db, atol=1e-4)


def test_estimate_internal_cavity_volume_handles_hollow_and_solid_meshes():
    """Hollow closed shell returns voxelized internal cavity volume; solid outer box falls back to 0.62x."""
    empty_proj = IEMProject(name="Empty", channels=[])

    # Solid 10x10x10 cube -> no enclosed cavity -> 1000 * 0.62 = 620.0
    sv, sf = _box_mesh((0.0, 0.0, 0.0), (10.0, 10.0, 10.0), flip=False)
    assert np.isclose(estimate_internal_cavity_volume_mm3(empty_proj, {"mesh_vertices": sv, "mesh_faces": sf}), 620.0, atol=0.2)

    # Hollow shell: outer 20x20x20, inner cavity 16x16x16 = 4096 mm^3
    ov, of = _box_mesh((0.0, 0.0, 0.0), (20.0, 20.0, 20.0), flip=False)
    iv, inf = _box_mesh((2.0, 2.0, 2.0), (18.0, 18.0, 18.0), flip=True)
    hv = np.vstack([ov, iv])
    hf = np.vstack([of, inf + len(ov)])
    vol = estimate_internal_cavity_volume_mm3(empty_proj, {"mesh_vertices": hv, "mesh_faces": hf})
    # Should be close to 4096 mm^3 (internal cavity), NOT (8000-4096)*0.62 = 2420 mm^3
    assert 3700.0 <= vol <= 4400.0, f"Unexpected hollow cavity volume: {vol}"


def test_audit_uses_configured_shared_nozzle_length():
    """audit_driver_layout must report project.shared_nozzle.length_mm instead of hardcoded 3.8 mm."""
    proj = create_default_project()
    proj.channels[1].acoustic.merge_group = "Merge A"
    proj.channels[2].acoustic.merge_group = "Merge A"
    proj.shared_nozzle = SharedNozzleBore(enabled=True, length_mm=6.25, inner_diameter_mm=2.8)
    audit = audit_driver_layout(proj)
    assert np.isclose(audit.shared_nozzle_length_mm, 6.25)


def test_fit_sensitivity_sweep_works_for_shallow_and_deep_coupler_presets():
    """Depth sweep must vary insertion_depth_mm even when coupler_type is iec711_shallow/deep."""
    for ctype in ("iec711_shallow", "iec711_deep"):
        proj = create_default_project()
        proj.coupler = CouplerSpec(coupler_type=ctype)
        res = run_fit_sensitivity_sweep(proj, depths_mm=(6.0, 14.0))
        curves = list(res.depth_curves_db.values())
        assert len(curves) == 2
        assert not np.allclose(curves[0], curves[1]), f"{ctype}: expected depth curves to differ"
        assert float(np.max(np.abs(curves[0] - curves[1]))) > 5.0, f"{ctype}: expected >5 dB depth shift"
