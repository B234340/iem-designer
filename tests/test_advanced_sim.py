"""Tests for all 7 advanced IEM design simulations & UI integration."""

import numpy as np

from iem_designer.data import create_default_project
from iem_designer.engine.advanced_sim import (
    analyze_electrical_stress_and_headroom,
    analyze_lr_image_shift,
    analyze_vent_and_isolation,
    apply_helmholtz_notch_to_peak,
    audit_3d_print_dfm,
    design_helmholtz_notch,
    design_zobel_network,
    run_fit_sensitivity_sweep,
    run_zout_sweep,
)
from iem_designer.engine.synthesizer import simulate_project


def test_zout_sweep_and_zobel_auto_design():
    proj = create_default_project()
    sw = run_zout_sweep(proj, (0.5, 2.0, 5.0, 10.0))
    assert len(sw.curves_db) == 4
    assert sw.max_shift_db >= 0.0 and np.isfinite(sw.max_shift_db)
    assert "Zout スイープ" in sw.summary

    zob = design_zobel_network(proj, snap_series="E12")
    assert np.isfinite(zob.after_z_ratio)
    assert zob.after_z_ratio <= zob.before_z_ratio + 1e-6 or zob.after_shift_db <= zob.before_shift_db + 1e-6
    assert "Zobel" in zob.summary


def test_fit_sensitivity_and_vent_isolation_sweeps():
    proj = create_default_project()
    fit = run_fit_sensitivity_sweep(proj)
    assert len(fit.depth_curves_db) == 3
    assert len(fit.leak_curves_db) == 3
    assert fit.bass_loss_60hz_db > 0.0
    assert "装着深度" in fit.summary

    vent = analyze_vent_and_isolation(proj)
    assert len(vent.curves_db) == 4
    vals = list(vent.est_isolation_db.values())
    assert vals[0] > vals[-1]  # larger vent lowers passive isolation
    assert "ベント・遮音" in vent.summary


def test_helmholtz_side_branch_notch_creates_dip_at_target_freq():
    proj = create_default_project()
    freqs = np.geomspace(500.0, 15000.0, 260)
    base_fr = simulate_project(proj, freqs=freqs).total_spl_db

    target_hz = 6000.0
    spec = design_helmholtz_notch(target_hz, neck_diameter_mm=0.8, neck_length_mm=1.5, damping_ohm=80.0)
    assert spec.enabled is True
    assert 1.0 <= spec.cavity_volume_mm3 <= 150.0

    notched_proj = proj.model_copy(deep=True)
    for ch in notched_proj.channels:
        if ch.enabled and ch.acoustic.tubes:
            ch.acoustic.helmholtz_notch = spec
    notch_fr = simulate_project(notched_proj, freqs=freqs).total_spl_db
    diff = notch_fr - base_fr
    win = (freqs >= target_hz * 0.7) & (freqs <= target_hz * 1.4)
    assert float(np.min(diff[win])) < -1.5, f"Expected Helmholtz notch dip < -1.5 dB near {target_hz}Hz, got {np.min(diff[win]):.2f} dB"

    # Changing position_ratio along the bore changes the acoustic response
    notched_early = notched_proj.model_copy(deep=True)
    notched_late = notched_proj.model_copy(deep=True)
    for ch in notched_early.channels:
        if ch.enabled and ch.acoustic.tubes:
            ch.acoustic.helmholtz_notch = spec.model_copy(update={"position_ratio": 0.25})
    for ch in notched_late.channels:
        if ch.enabled and ch.acoustic.tubes:
            ch.acoustic.helmholtz_notch = spec.model_copy(update={"position_ratio": 0.85})
    fr_early = simulate_project(notched_early, freqs=freqs).total_spl_db
    fr_late = simulate_project(notched_late, freqs=freqs).total_spl_db
    assert not np.allclose(fr_early, fr_late, atol=1e-2)

    upd, pk_hz, _, msg = apply_helmholtz_notch_to_peak(proj, freqs=freqs)
    assert 3000.0 <= pk_hz <= 12000.0
    assert any(ch.acoustic.helmholtz_notch.enabled for ch in upd.channels)
    assert "ヘルムホルツ音響ノッチ適用" in msg


def test_stress_headroom_lr_shift_and_dfm_audit():
    proj = create_default_project()
    stress = analyze_electrical_stress_and_headroom(proj, target_spl_db=115.0)
    assert stress.required_vrms > 0.0
    assert len(stress.component_rows) == 3
    assert "大音量定格" in stress.summary

    lr = analyze_lr_image_shift(proj, n_pairs=16)
    assert lr.max_p95_ild_db >= 0.0
    assert len(lr.top_sensitive_parts) >= 1
    assert "L/R 音像ズレ" in lr.summary

    dfm = audit_3d_print_dfm(proj)
    assert dfm.min_bend_radius_mm > 0.0
    assert np.isfinite(dfm.min_tube_gap_mm)
    assert "3Dプリント DFM 診断" in dfm.summary


def test_measurement_panel_and_plot_panel_sweep_overlay_wiring():
    from PySide6.QtWidgets import QApplication
    from iem_designer.ui.measurement_panel import MeasurementPanel
    from iem_designer.ui.plot_panel import PlotPanel

    _app = QApplication.instance() or QApplication([])
    proj = create_default_project()
    res = simulate_project(proj)
    labels = {ch.id: ch.label for ch in proj.channels}

    mp = MeasurementPanel(proj)
    pp = PlotPanel()
    pp.update_simulation(res, labels)
    mp.sweep_overlays_ready.connect(pp.set_sweep_overlays)

    mp._run_zout_sweep()
    assert len(pp._sweep_curves) == 4
    mp._clear_sweeps()
    assert len(pp._sweep_curves) == 0
    mp.close()
    pp.close()
