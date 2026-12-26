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
    assert float(np.min(rel_3ba[(freqs >= 3000.0) & (freqs <= 6000.0)])) > -14.0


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
