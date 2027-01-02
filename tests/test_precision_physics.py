"""Tests for Zwikker-Kosten tubes, complex couplers, temperature, Y-merge solver, and cable/power."""

import numpy as np

from iem_designer.data import create_default_project
from iem_designer.engine.acoustics import air_properties, evaluate_acoustic_path
from iem_designer.engine.synthesizer import simulate_project
from iem_designer.models import (
    AcousticPath,
    CouplerSpec,
    EnvironmentSpec,
    SharedNozzleBore,
    TubeSegment,
)


def test_zwikker_kosten_fine_tube_viscous_loss():
    freqs = np.geomspace(20.0, 20000.0, 512)
    fine = AcousticPath(tubes=[TubeSegment(length_mm=12.0, inner_diameter_mm=0.5)])
    wide = AcousticPath(tubes=[TubeSegment(length_mm=12.0, inner_diameter_mm=2.5)])

    h_fine = np.abs(evaluate_acoustic_path(freqs, fine, coupler=CouplerSpec(coupler_type="iec711_std")))
    h_wide = np.abs(evaluate_acoustic_path(freqs, wide, coupler=CouplerSpec(coupler_type="iec711_std")))

    assert np.all(np.isfinite(h_fine))
    assert np.all(np.isfinite(h_wide))
    # Narrow tube experiences stronger visco-thermal damping than wide tube
    assert np.max(h_fine) < np.max(h_wide)


def test_coupler_insertion_depth_and_seal_leak():
    freqs = np.geomspace(20.0, 20000.0, 512)
    path = AcousticPath(tubes=[TubeSegment(length_mm=8.0, inner_diameter_mm=1.5)])

    h_shallow = np.abs(evaluate_acoustic_path(freqs, path, coupler=CouplerSpec(coupler_type="iec711_shallow")))
    h_deep = np.abs(evaluate_acoustic_path(freqs, path, coupler=CouplerSpec(coupler_type="iec711_deep")))
    assert not np.allclose(h_shallow, h_deep)

    h_sealed = np.abs(evaluate_acoustic_path(freqs, path, coupler=CouplerSpec(seal_leak_ratio=0.0)))
    h_leaked = np.abs(evaluate_acoustic_path(freqs, path, coupler=CouplerSpec(seal_leak_ratio=0.5)))
    # Seal leak attenuates sub-bass (low frequency index)
    assert h_leaked[0] < h_sealed[0] * 0.8


def test_temperature_shifts_bore_resonance():
    rho23, c23, mu23 = air_properties(EnvironmentSpec(temperature_c=23.0))
    rho37, c37, mu37 = air_properties(EnvironmentSpec(temperature_c=37.0))
    assert c37 > c23
    assert rho37 < rho23
    assert mu37 > mu23

    freqs = np.geomspace(2000.0, 14000.0, 512)
    path = AcousticPath(tubes=[TubeSegment(length_mm=12.0, inner_diameter_mm=1.8)])
    h23 = np.abs(evaluate_acoustic_path(freqs, path, env=EnvironmentSpec(temperature_c=23.0)))
    h37 = np.abs(evaluate_acoustic_path(freqs, path, env=EnvironmentSpec(temperature_c=37.0)))
    assert freqs[int(np.argmax(h37))] >= freqs[int(np.argmax(h23))]


def test_true_y_merge_junction_crosstalk():
    freqs = np.geomspace(20.0, 20000.0, 256)
    proj = create_default_project()
    proj.channels[1].acoustic.merge_group = "Merge A"
    proj.channels[2].acoustic.merge_group = "Merge A"
    proj.shared_nozzle = SharedNozzleBore(enabled=True, length_mm=6.0, inner_diameter_mm=2.8)

    res_a = simulate_project(proj, freqs=freqs)
    # Changing branch 2's bore length alters branch 1's acoustic load at the junction
    proj.channels[2].acoustic.tubes = [TubeSegment(length_mm=18.0, inner_diameter_mm=1.0)]
    res_b = simulate_project(proj, freqs=freqs)

    assert np.all(np.isfinite(res_a.total_spl_db))
    assert np.all(np.isfinite(res_b.total_spl_db))
    assert not np.allclose(res_a.channel_spl_db["ch_mid"], res_b.channel_spl_db["ch_mid"])


def test_cable_impedance_and_drive_voltage_power():
    freqs = np.geomspace(20.0, 20000.0, 256)
    proj = create_default_project()
    proj.drive_voltage_vrms = 0.1
    r01 = simulate_project(proj, freqs=freqs)

    proj.drive_voltage_vrms = 1.0
    r10 = simulate_project(proj, freqs=freqs)
    assert np.allclose(r10.total_spl_db - r01.total_spl_db, 20.0, atol=0.05)
    assert np.all(r10.total_current_ma > r01.total_current_ma)
    assert np.all(r10.total_power_mw > r01.total_power_mw)

    proj.cable.resistance_ohm = 5.0
    rcab = simulate_project(proj, freqs=freqs)
    assert np.mean(rcab.total_spl_db) < np.mean(r10.total_spl_db)


def test_iec711_coupler_has_no_unphysical_mid_notches_or_razor_spikes():
    freqs = np.geomspace(20.0, 20000.0, 512)
    path = AcousticPath(
        tubes=[TubeSegment(length_mm=12.0, inner_diameter_mm=1.5)],
        damper_resistance_ohm=680.0,
    )
    for ctype in ("iec711_std", "bk5128"):
        h = evaluate_acoustic_path(freqs, path, coupler=CouplerSpec(coupler_type=ctype))
        db = 20.0 * np.log10(np.maximum(np.abs(h), 1e-12))

        db_2k = float(db[np.argmin(np.abs(freqs - 2000.0))])
        db_5k = float(db[np.argmin(np.abs(freqs - 5000.0))])
        db_12k = float(db[np.argmin(np.abs(freqs - 12000.0))])

        mid_min = float(np.min(db[(freqs >= 3000.0) & (freqs <= 5000.0)]))
        spike_max = float(np.max(db[(freqs >= 7000.0) & (freqs <= 13000.0)]))
        hi_min = float(np.min(db[(freqs >= 15000.0) & (freqs <= 18000.0)]))

        assert (db_2k - mid_min) < 10.0, f"{ctype}: unphysical mid notch {db_2k - mid_min:.1f} dB"
        assert (spike_max - db_5k) < 16.0, f"{ctype}: unphysical HF razor spike +{spike_max - db_5k:.1f} dB"
        assert (db_12k - hi_min) < 12.0, f"{ctype}: unphysical upper notch {db_12k - hi_min:.1f} dB"


def test_custom_z_path_reconstructs_minimum_phase(tmp_path):
    from iem_designer.engine.circuit import driver_impedance

    z_file = tmp_path / "custom_z.csv"
    f_pts = np.geomspace(20.0, 20000.0, 32)
    z_mag = 12.0 + 40.0 * ((f_pts / 20000.0) ** 1.2)
    z_file.write_text(
        "\n".join(f"{f:.2f},{z:.3f}" for f, z in zip(f_pts, z_mag)),
        encoding="utf-8",
    )
    proj = create_default_project()
    drv = proj.channels[0].driver.model_copy(deep=True)
    drv.custom_z_path = str(z_file)
    freqs = np.geomspace(20.0, 20000.0, 128)
    z = driver_impedance(freqs, drv)
    assert np.all(np.isfinite(z))
    assert float(np.max(np.abs(np.angle(z)))) > 0.05


def test_exporters_include_cable_polarity_helmholtz_vent_and_shared_nozzle(tmp_path):
    from iem_designer.engine.exporters import export_bom_csv, export_spice_netlist

    proj = create_default_project()
    proj.cable.resistance_ohm = 1.2
    proj.cable.inductance_uh = 2.5
    proj.channels[1].invert_polarity = True
    proj.channels[1].acoustic.helmholtz_notch.enabled = True
    proj.channels[0].acoustic.vent.enabled = True
    proj.shared_nozzle.enabled = True
    proj.shared_nozzle.damper_resistance_ohm = 680.0

    cir_txt = export_spice_netlist(proj, tmp_path / "net.cir").read_text(encoding="utf-8")
    assert "Rcab " in cir_txt
    assert "Lcab " in cir_txt
    assert "[-] Inverted" in cir_txt

    bom_txt = export_bom_csv(proj, tmp_path / "bom.csv").read_text(encoding="utf-8-sig")
    assert "Polarity=Inverted" in bom_txt
    assert "Helmholtz Notch" in bom_txt
    assert "Vent (" in bom_txt
    assert "Shared Nozzle Bore" in bom_txt
    assert "Shared Nozzle Damper" in bom_txt


def test_real_world_diy_iem_builds_match_hardware_physics():
    from iem_designer.data import drivers, targets
    from iem_designer.models import CrossoverNetwork, DriverChannel, IEMProject

    by_key = {k: drivers.get_driver_preset(k) for k in drivers.list_driver_preset_names()}

    def _find(sub: str):
        for n, d in by_key.items():
            if sub.lower() in n.lower() or sub.lower() in d.name.lower():
                return d.model_copy(deep=True)
        raise KeyError(sub)

    freqs = np.geomspace(20.0, 20000.0, 256)
    idx_1k = int(np.argmin(np.abs(freqs - 1000.0)))
    idx_6k = int(np.argmin(np.abs(freqs - 6000.0)))

    # 1. Etymotic ER4S clone: ED-29689 + 100 Ohm + Green 1500 Ohm + deep insertion
    p_er4s = IEMProject(
        name="DIY ER4S",
        coupler=CouplerSpec(coupler_type="iec711_deep", insertion_depth_mm=8.0),
        channels=[
            DriverChannel(
                id="full",
                label="ED-29689",
                driver=_find("ED-29689"),
                crossover=CrossoverNetwork(enabled=True, series_r_ohm=100.0),
                acoustic=AcousticPath(
                    tubes=[TubeSegment(length_mm=12.0, inner_diameter_mm=1.5)],
                    damper_name="Green",
                    damper_resistance_ohm=1500.0,
                    damper_position_ratio=0.35,
                ),
            )
        ],
    )
    sim_er4 = simulate_project(p_er4s, freqs=freqs)
    spl_1k = float(sim_er4.total_spl_db[idx_1k])
    rel_6k = float(sim_er4.total_spl_db[idx_6k] - spl_1k)
    assert 92.0 <= spl_1k <= 112.0, f"ER4S 1kHz SPL unrealistic: {spl_1k:.1f} dB"
    assert rel_6k > -5.0, f"ER4S 6kHz collapsed: {rel_6k:+.1f} dB"

    # 2. Classic Head-Fi DIY 3-BA (CI-22955 + ED-29689 + WBFK-30095, pure R/C + Knowles dampers)
    p_3ba = IEMProject(
        name="DIY 3-BA",
        channels=[
            DriverChannel(
                id="low", label="CI", driver=_find("CI-22955"),
                crossover=CrossoverNetwork(enabled=True, series_r_ohm=15.0, shunt_c_uf=4.7),
                acoustic=AcousticPath(tubes=[TubeSegment(length_mm=16.0, inner_diameter_mm=1.5)], damper_name="Brown", damper_resistance_ohm=1000.0),
            ),
            DriverChannel(
                id="mid", label="ED", driver=_find("ED-29689"),
                crossover=CrossoverNetwork(enabled=True, series_r_ohm=22.0, series_c_uf=4.7),
                acoustic=AcousticPath(tubes=[TubeSegment(length_mm=12.0, inner_diameter_mm=1.5)], damper_name="Green", damper_resistance_ohm=1500.0),
            ),
            DriverChannel(
                id="high", label="WBFK", driver=_find("WBFK-30095"),
                crossover=CrossoverNetwork(enabled=True, series_r_ohm=0.0, series_c_uf=0.47),
                acoustic=AcousticPath(tubes=[TubeSegment(length_mm=9.0, inner_diameter_mm=1.5)], damper_name="White", damper_resistance_ohm=680.0),
            ),
        ],
    )
    sim_3ba = simulate_project(p_3ba, freqs=freqs)
    harman = targets.get_target_curve("Harman IE 2019v2", freqs)
    rel_3ba = sim_3ba.total_spl_db - sim_3ba.total_spl_db[idx_1k]
    rel_h = harman - harman[idx_1k]
    m_main = (freqs >= 40.0) & (freqs <= 16000.0)
    rmse_3ba = float(np.sqrt(np.mean((rel_3ba[m_main] - rel_h[m_main]) ** 2)))
    assert rmse_3ba < 10.0, f"Classic 3-BA RMSE vs Harman too high: {rmse_3ba:.2f} dB"
    # Plausibility bound on the crossover dip (-14.8 dB with coil-like, i.e. inductive, BA impedance phase)
    assert float(np.min(rel_3ba[(freqs >= 3000.0) & (freqs <= 6000.0)])) > -16.0


def test_custom_fr_and_z_phase_unwrap_avoids_180_seam_error(tmp_path):
    from iem_designer.engine.circuit import driver_impedance
    from iem_designer.engine.synthesizer import base_driver_response

    fr_file = tmp_path / "wrap.frd"
    z_file = tmp_path / "wrap.zma"
    # Phase wraps across the +/-180 deg seam between 900 Hz and 1100 Hz
    lines = ["900.0 100.0 170.0", "1100.0 100.0 -170.0"]
    fr_file.write_text("\n".join(lines), encoding="utf-8")
    z_file.write_text("\n".join(["900.0 20.0 170.0", "1100.0 20.0 -170.0"]), encoding="utf-8")

    proj = create_default_project()
    drv = proj.channels[0].driver.model_copy(deep=True)
    drv.custom_fr_path = str(fr_file)
    drv.custom_z_path = str(z_file)

    mid_f = np.array([1000.0])
    p = base_driver_response(mid_f, drv)
    z = driver_impedance(mid_f, drv)
    # Correct unwrapped midpoint is near +/-180 deg (|angle| > 165 deg), NOT 0 deg!
    assert abs(float(np.angle(p[0], deg=True))) > 165.0
    assert abs(float(np.angle(z[0], deg=True))) > 165.0


def test_dd_dual_cavity_coupling_and_volume_estimation(tmp_path):
    """DD dual-cavity LEM models rear/front chambers, vents, paper, absorber, and mesh volume."""
    from iem_designer.data import get_driver_preset
    from iem_designer.engine.acoustics import dd_cavity_summary, evaluate_dd_cavity_coupling
    from iem_designer.engine.exporters import export_bom_csv
    from iem_designer.engine.layout import estimate_internal_cavity_volume_mm3
    from iem_designer.engine.report import export_design_report_html
    from iem_designer.models import AcousticPath, CrossoverNetwork, DDCavitySpec, DriverChannel, IEMProject, TubeSegment

    freqs = np.geomspace(20.0, 20000.0, 256)
    dd_name = next(n for n in ("10mm LCP DD", "10mm Dynamic (DD)") if True)
    try:
        drv = get_driver_preset(dd_name)
    except KeyError:
        from iem_designer.data import list_driver_preset_names
        drv = next(get_driver_preset(n) for n in list_driver_preset_names() if get_driver_preset(n).driver_type.value == "DD")

    base_proj = IEMProject(
        name="DD Cavity Test",
        channels=[
            DriverChannel(
                id="dd1",
                label="DD Woofer",
                driver=drv,
                crossover=CrossoverNetwork(enabled=False),
                acoustic=AcousticPath(
                    tubes=[TubeSegment(length_mm=6.0, inner_diameter_mm=2.4)],
                    dd_cavity=DDCavitySpec(enabled=False),
                ),
            )
        ],
    )
    sim_off = simulate_project(base_proj, freqs=freqs)

    # Disabled DD cavity must be exact identity
    h_fr_off, h_m_off = evaluate_dd_cavity_coupling(freqs, DDCavitySpec(enabled=False))
    assert np.allclose(h_fr_off, 1.0 + 0j)
    assert np.allclose(h_m_off, 1.0 + 0j)

    # Small sealed rear cavity vs large vented rear cavity
    small_sealed = base_proj.model_copy(deep=True)
    small_sealed.channels[0].acoustic.dd_cavity = DDCavitySpec(
        enabled=True,
        back_volume_mm3=80.0,
        back_vent_enabled=False,
        front_vent_enabled=False,
        rear_tuning_paper_ohm=0.0,
    )
    large_vented = base_proj.model_copy(deep=True)
    large_vented.channels[0].acoustic.dd_cavity = DDCavitySpec(
        enabled=True,
        back_volume_mm3=600.0,
        back_vent_enabled=True,
        back_vent_diameter_mm=1.0,
        back_vent_length_mm=1.2,
        back_vent_damping_ohm=250.0,
        front_vent_enabled=False,
        rear_tuning_paper_ohm=0.0,
    )
    sim_small = simulate_project(small_sealed, freqs=freqs)
    sim_large = simulate_project(large_vented, freqs=freqs)

    sub_mask = (freqs >= 30.0) & (freqs <= 60.0)
    assert float(np.mean(sim_small.total_spl_db[sub_mask])) < float(np.mean(sim_large.total_spl_db[sub_mask]))
    assert np.all(sim_small.total_impedance_ohm > 0.0)
    assert np.all(sim_large.total_impedance_ohm > 0.0)

    # Front vent should attenuate low frequencies compared to sealed front chamber
    fv_on = large_vented.model_copy(deep=True)
    fv_on.channels[0].acoustic.dd_cavity.front_vent_enabled = True
    fv_on.channels[0].acoustic.dd_cavity.front_vent_diameter_mm = 0.8
    fv_on.channels[0].acoustic.dd_cavity.front_vent_damping_ohm = 100.0
    sim_fv = simulate_project(fv_on, freqs=freqs)
    assert float(np.mean(sim_fv.total_spl_db[sub_mask])) < float(np.mean(sim_large.total_spl_db[sub_mask]))

    # Larger front chamber volume should roll off 2-6 kHz relative to smaller front chamber
    fc_small = large_vented.model_copy(deep=True)
    fc_small.channels[0].acoustic.dd_cavity.front_volume_mm3 = 15.0
    fc_large = large_vented.model_copy(deep=True)
    fc_large.channels[0].acoustic.dd_cavity.front_volume_mm3 = 120.0
    h_fc_s, _ = evaluate_dd_cavity_coupling(freqs, fc_small.channels[0].acoustic.dd_cavity, drv.resonance_hz, drv.q_factor, drv.pkg_length_mm)
    h_fc_l, _ = evaluate_dd_cavity_coupling(freqs, fc_large.channels[0].acoustic.dd_cavity, drv.resonance_hz, drv.q_factor, drv.pkg_length_mm)
    hf_mask = (freqs >= 2000.0) & (freqs <= 6000.0)
    assert float(np.mean(np.abs(h_fc_l[hf_mask]))) < float(np.mean(np.abs(h_fc_s[hf_mask])))

    # Absorber fill expands effective back volume and lowers rear vent Helmholtz tuning
    s_empty = dd_cavity_summary(DDCavitySpec(enabled=True, back_volume_mm3=300.0, absorber_fill_ratio=0.0))
    s_full = dd_cavity_summary(DDCavitySpec(enabled=True, back_volume_mm3=300.0, absorber_fill_ratio=1.0))
    assert np.isclose(s_full["eff_back_volume_mm3"], 360.0)
    assert s_full["f_rear_vent_hz"] < s_empty["f_rear_vent_hz"]

    # Mesh-based internal cavity volume calculation (10x10x10 mm cube = 1000 mm^3 outer -> 620 gross)
    verts = np.array([
        [0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0],
        [0, 0, 10], [10, 0, 10], [10, 10, 10], [0, 10, 10],
    ], dtype=float)
    faces = np.array([
        [0, 2, 1], [0, 3, 2],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4],
        [2, 3, 7], [2, 7, 6],
        [0, 4, 7], [0, 7, 3],
        [1, 2, 6], [1, 6, 5],
    ], dtype=int)
    vol_with_drv = estimate_internal_cavity_volume_mm3(base_proj, {"mesh_vertices": verts, "mesh_faces": faces})
    empty_proj = IEMProject(name="Empty", channels=[])
    vol_empty = estimate_internal_cavity_volume_mm3(empty_proj, {"mesh_vertices": verts, "mesh_faces": faces})
    assert np.isclose(vol_empty, 620.0, atol=0.2)
    assert vol_with_drv < vol_empty

    # BOM CSV & HTML report include DD Cavity entry
    bom_path = tmp_path / "dd_bom.csv"
    html_path = tmp_path / "dd_report.html"
    export_bom_csv(fv_on, bom_path)
    export_design_report_html(fv_on, sim_fv, html_path)
    assert "DD Cavity" in bom_path.read_text(encoding="utf-8-sig")
    assert "DD Cavity" in html_path.read_text(encoding="utf-8")
    assert not np.allclose(sim_off.total_spl_db, sim_small.total_spl_db)
