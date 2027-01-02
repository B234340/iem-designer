"""Tests for >2 kHz peak-aware IEM replication and crossover optimization."""

import numpy as np

from iem_designer.data import create_default_project
from iem_designer.engine.optimizer import optimize_crossover_to_target
from iem_designer.engine.replicator import (
    compute_peak_alignment_metrics,
    detect_high_freq_peaks,
    replicate_iem_from_fr,
)
from iem_designer.engine.synthesizer import simulate_project


def test_detect_high_freq_peaks_synthetic_curve():
    freqs = np.geomspace(20.0, 20000.0, 400)
    log2_f = np.log2(freqs)
    spl = (
        95.0
        + 7.0 * np.exp(-0.5 * ((log2_f - np.log2(3100.0)) / 0.14) ** 2)
        + 9.0 * np.exp(-0.5 * ((log2_f - np.log2(8400.0)) / 0.10) ** 2)
    )
    peaks = detect_high_freq_peaks(freqs, spl, f_min=2000.0, f_max=16000.0, min_prominence_db=1.2)
    assert len(peaks) == 2
    hz_sorted = sorted(p["freq_hz"] for p in peaks)
    assert abs(hz_sorted[0] - 3100.0) / 3100.0 < 0.04
    assert abs(hz_sorted[1] - 8400.0) / 8400.0 < 0.04


def test_replicate_high_freq_focus_updates_bore_and_reports_peaks():
    proj = create_default_project()
    freqs = np.geomspace(40.0, 16000.0, 200)
    # Reference with clearly different bores: gains restart at 0 dB, so a start within ~0.3 dB may not improve
    target_proj = proj.model_copy(deep=True)
    for idx, length_mm in ((1, 14.0), (2, 11.0)):
        target_proj.channels[idx].acoustic.tubes[0].length_mm = length_mm
        target_proj.channels[idx].acoustic.tubes[0].inner_diameter_mm = 0.9
    ref_db = simulate_project(target_proj, freqs=freqs).total_spl_db

    init_bore_mid = proj.channels[1].acoustic.tubes[0].length_mm
    init_res = simulate_project(proj, freqs=freqs)
    init_hf_rmse = compute_peak_alignment_metrics(freqs, init_res.total_spl_db, ref_db)["hf_rmse_db"]

    rep = replicate_iem_from_fr(
        proj,
        ref_freqs=freqs,
        ref_db=ref_db,
        optimize_bores=True,
        optimize_dampers=True,
        snap_series=None,
        snap_dampers=False,
        high_freq_focus=True,
        max_nfev=80,
    )
    # Bore length actually moved (regression check for the unrounded Jacobian bug)
    new_bore_mid = rep.replicated_project.channels[1].acoustic.tubes[0].length_mm
    new_bore_high = rep.replicated_project.channels[2].acoustic.tubes[0].length_mm
    assert (abs(new_bore_mid - init_bore_mid) >= 0.1) or (abs(new_bore_high - proj.channels[2].acoustic.tubes[0].length_mm) >= 0.1)
    assert init_hf_rmse > 1.5
    assert rep.hf_rmse_db < 0.5 * init_hf_rmse
    assert len(rep.peak_report) >= 1
    assert ">2kHz ピーク一致診断" in rep.recipe_summary


def test_optimizer_high_freq_focus_reports_hf_rmse():
    proj = create_default_project()
    res = optimize_crossover_to_target(
        proj,
        target_curve_name="Harman IE 2019v2",
        target_offset_db=100.0,
        snap_series="E12",
        max_nfev=50,
        high_freq_focus=True,
    )
    assert res.final_hf_rmse_db > 0.0
    assert np.isfinite(res.final_hf_rmse_db)


def test_optimize_panel_hf_peak_focus_defaults_on():
    from PySide6.QtWidgets import QApplication
    from iem_designer.ui.optimize_panel import OptimizePanel

    _app = QApplication.instance() or QApplication([])
    panel = OptimizePanel(create_default_project(), lambda: ("Harman IE 2019v2", 100.0))
    assert panel.chk_hf_peak_focus.isChecked() is True
    assert panel.chk_rep_comprehensive.isChecked() is True
    assert panel.chk_rep_search_arch.isChecked() is False
    assert panel.chk_rep_3d_codesign.isChecked() is True
    assert panel.chk_rep_comp_r.isChecked() is True
    assert panel.chk_rep_comp_c.isChecked() is True
    assert panel.chk_rep_comp_l.isChecked() is True
    assert panel.chk_rep_comp_notch.isChecked() is True
    panel.chk_rep_comp_l.setChecked(False)
    assert panel.chk_rep_comp_notch.isEnabled() is False
    assert panel._selected_rep_components() == {"R", "C"}
    assert panel.progress_bar.isVisible() is False
    assert panel.btn_cancel.isEnabled() is False
    panel.close()


def test_replicate_optimizes_bore_inner_diameter():
    proj = create_default_project()
    freqs = np.geomspace(40.0, 16000.0, 200)
    target_proj = proj.model_copy(deep=True)
    target_proj.channels[0].acoustic.tubes[0].inner_diameter_mm = 2.6
    target_proj.channels[1].acoustic.tubes[0].inner_diameter_mm = 1.05
    target_proj.channels[2].acoustic.tubes[0].inner_diameter_mm = 1.85
    ref_db = simulate_project(target_proj, freqs=freqs).total_spl_db

    init_d = [ch.acoustic.tubes[0].inner_diameter_mm for ch in proj.channels]
    rep = replicate_iem_from_fr(
        proj,
        ref_freqs=freqs,
        ref_db=ref_db,
        optimize_bores=True,
        optimize_dampers=False,
        snap_series=None,
        snap_dampers=False,
        high_freq_focus=True,
        max_nfev=80,
    )
    new_d = [ch.acoustic.tubes[0].inner_diameter_mm for ch in rep.replicated_project.channels]
    assert all(0.8 <= d <= 3.0 for d in new_d)
    assert any(abs(nd - id0) >= 0.02 for nd, id0 in zip(new_d, init_d))
    assert rep.final_rmse_db < rep.initial_rmse_db


def test_comprehensive_replication_band_rmse_polarities_and_topology():
    proj = create_default_project()
    freqs = np.geomspace(40.0, 16000.0, 200)
    target_proj = proj.model_copy(deep=True)
    target_proj.channels[1].invert_polarity = True
    target_proj.channels[0].acoustic.tubes[0].length_mm = 11.5
    ref_db = simulate_project(target_proj, freqs=freqs).total_spl_db

    rep = replicate_iem_from_fr(
        proj,
        ref_freqs=freqs,
        ref_db=ref_db,
        optimize_bores=True,
        optimize_dampers=True,
        snap_series="E12",
        snap_dampers=True,
        high_freq_focus=True,
        comprehensive=True,
        search_architectures=False,
        max_nfev=60,
    )
    assert set(rep.band_rmse_db.keys()) == {"20-100Hz", "100-2kHz", "2-6kHz", "6-16kHz"}
    assert rep.polarities_label != ""
    # 2nd-order shunt branches should have been activated on Low (shunt_c_uf) / High (shunt_l_mh)
    assert rep.replicated_project.channels[0].crossover.shunt_c_uf is not None
    assert rep.replicated_project.channels[2].crossover.shunt_l_mh is not None
    assert "帯域別 RMSE" in rep.recipe_summary
    assert rep.final_rmse_db < rep.initial_rmse_db


def test_comprehensive_replication_architecture_search():
    from iem_designer.data.targets import get_target_curve

    proj = create_default_project()
    freqs = np.geomspace(40.0, 16000.0, 160)
    ref_db = get_target_curve("Harman IE 2019v2", freqs, offset_db=100.0)

    rep = replicate_iem_from_fr(
        proj,
        ref_freqs=freqs,
        ref_db=ref_db,
        optimize_bores=True,
        optimize_dampers=True,
        snap_series="E12",
        snap_dampers=True,
        high_freq_focus=True,
        comprehensive=True,
        search_architectures=True,
        max_nfev=40,
    )
    assert len(rep.architecture_comparison) >= 2
    assert sum(1 for r in rep.architecture_comparison if r["selected"]) == 1
    assert "構成探索比較" in rep.recipe_summary


def test_parallel_replication_matches_and_runs_cleanly():
    from iem_designer.data.targets import get_target_curve

    proj = create_default_project()
    freqs = np.geomspace(40.0, 16000.0, 160)
    ref_db = get_target_curve("Harman IE 2019v2", freqs, offset_db=100.0)

    rep = replicate_iem_from_fr(
        proj,
        ref_freqs=freqs,
        ref_db=ref_db,
        optimize_bores=True,
        optimize_dampers=True,
        snap_series="E12",
        snap_dampers=True,
        high_freq_focus=True,
        comprehensive=True,
        search_architectures=True,
        parallel=True,
        max_nfev=40,
    )
    assert len(rep.band_rmse_db) == 4
    assert len(rep.architecture_comparison) >= 2
    assert 0.0 <= rep.match_score_100 <= 100.0
    assert np.isfinite(rep.final_rmse_db)


def test_replicate_with_3d_layout_codesign():
    from iem_designer.data.presets import create_iem_preset
    from iem_designer.engine.io_measurements import load_cad_template_summary
    from iem_designer.engine.layout import audit_driver_layout
    from iem_designer.engine.replicator import replicate_iem_with_3d_layout

    proj = create_iem_preset("3-Way Hybrid (1DD + 2BA)")
    summary = load_cad_template_summary(proj.shell.source_path)

    freqs = np.geomspace(40.0, 16000.0, 160)
    target_proj = proj.model_copy(deep=True)
    target_proj.channels[1].acoustic.tubes[0].length_mm = 13.5
    ref_db = simulate_project(target_proj, freqs=freqs).total_spl_db

    rep = replicate_iem_with_3d_layout(
        project=proj,
        ref_freqs=freqs,
        ref_db=ref_db,
        shell_summary=summary,
        optimize_bores=True,
        optimize_dampers=True,
        snap_series="E12",
        snap_dampers=True,
        high_freq_focus=True,
        comprehensive=True,
        search_architectures=False,
        parallel=True,
        max_nfev=60,
    )
    assert "3D自動配置連動" in rep.recipe_summary
    audit = audit_driver_layout(rep.replicated_project, shell_summary=summary)
    assert len(audit.collisions) == 0
    assert len(audit.out_of_bounds) == 0
    assert "成功" in rep.recipe_summary
    for ch in rep.replicated_project.channels:
        if ch.enabled and ch.driver.driver_type.value != "BCD" and ch.acoustic.tubes:
            assert abs(ch.acoustic.tubes[0].length_mm - audit.channel_bore_lengths_mm[ch.id]) <= 0.15


def test_replicate_respects_allowed_components_no_inductors():
    proj = create_default_project()
    freqs = np.geomspace(40.0, 16000.0, 160)
    ref_db = simulate_project(proj, freqs=freqs).total_spl_db

    rep = replicate_iem_from_fr(
        proj,
        ref_freqs=freqs,
        ref_db=ref_db,
        allowed_components={"R", "C"},
        comprehensive=True,
        snap_series="E12",
        max_nfev=50,
    )
    for ch in rep.replicated_project.channels:
        if not ch.enabled:
            continue
        assert ch.crossover.series_l_mh is None
        assert ch.crossover.shunt_l_mh is None
        assert ch.crossover.notch_l_mh is None
        assert ch.crossover.notch_c_uf is None
    assert "使用可能素子: R / C" in rep.recipe_summary
    assert np.isfinite(rep.final_rmse_db)


def test_replicate_respects_allowed_components_empty_direct():
    proj = create_default_project()
    freqs = np.geomspace(40.0, 16000.0, 160)
    ref_db = simulate_project(proj, freqs=freqs).total_spl_db

    rep = replicate_iem_from_fr(
        proj,
        ref_freqs=freqs,
        ref_db=ref_db,
        allowed_components=set(),
        comprehensive=False,
        max_nfev=40,
    )
    for ch in rep.replicated_project.channels:
        if not ch.enabled:
            continue
        xo = ch.crossover
        assert xo.series_r_ohm == 0.0
        assert xo.series_c_uf is None
        assert xo.series_l_mh is None
        assert xo.shunt_r_ohm is None
        assert xo.shunt_c_uf is None
        assert xo.shunt_l_mh is None
        assert xo.zobel_r_ohm is None
        assert xo.zobel_c_uf is None
        assert xo.notch_r_ohm is None
        assert xo.notch_l_mh is None
        assert xo.notch_c_uf is None
    assert "使用可能素子: なし (直結)" in rep.recipe_summary
    assert np.isfinite(rep.final_rmse_db)


def test_acoustic_caches_preserve_exact_parity_and_cancel_works():
    import threading
    import pytest
    from iem_designer.engine.acoustics import _BRANCH_ABCD_CACHE, _COUPLER_Y_CACHE
    from iem_designer.engine.replicator import OptimizationCancelled

    proj = create_default_project()
    freqs = np.geomspace(40.0, 16000.0, 160)
    r1 = simulate_project(proj, freqs=freqs)
    r2 = simulate_project(proj, freqs=freqs)
    assert len(_COUPLER_Y_CACHE) >= 1
    assert len(_BRANCH_ABCD_CACHE) >= 1
    assert np.allclose(r1.total_spl_db, r2.total_spl_db, rtol=0.0, atol=0.0)
    assert np.allclose(r1.total_impedance_ohm, r2.total_impedance_ohm, rtol=0.0, atol=0.0)

    ev = threading.Event()
    ev.set()
    with pytest.raises(OptimizationCancelled):
        optimize_crossover_to_target(proj, "Harman IE 2019v2", 100.0, cancel_event=ev)
    with pytest.raises(OptimizationCancelled):
        replicate_iem_from_fr(proj, freqs, r1.total_spl_db, cancel_event=ev)

    opt_rc = optimize_crossover_to_target(
        proj,
        "Harman IE 2019v2",
        100.0,
        allowed_components={"R", "C"},
        snap_series="E12",
        max_nfev=35,
    )
    for ch in opt_rc.optimized_project.channels:
        if not ch.enabled:
            continue
        assert ch.crossover.series_l_mh is None
        assert ch.crossover.shunt_l_mh is None
        assert ch.crossover.notch_l_mh is None
        assert ch.crossover.notch_c_uf is None


def test_passive_replication_no_virtual_gain_safe_impedance_and_nozzle_bore_cap():
    from iem_designer.data import targets
    from iem_designer.data.presets import create_iem_preset
    from iem_designer.engine.io_measurements import load_cad_template_summary
    from iem_designer.engine.layout import audit_driver_layout, build_nozzle_port_specs, get_nozzle_normal
    from iem_designer.engine.replicator import replicate_iem_with_3d_layout

    proj = create_iem_preset("3-Way Hybrid (1DD + 2BA)")
    summary = load_cad_template_summary(proj.shell.source_path)
    freqs = np.geomspace(20.0, 20000.0, 200)
    target_db = targets.get_target_curve("Harman IE 2019v2", freqs)

    rep = replicate_iem_with_3d_layout(
        proj,
        freqs,
        target_db,
        shell_summary=summary,
        max_nfev=45,
        phase_coherence_focus=True,
    )
    out_proj = rep.replicated_project
    sim = simulate_project(out_proj, freqs=rep.reference_freqs)
    audit = audit_driver_layout(out_proj, summary)

    assert len(audit.collisions) == 0
    assert len(audit.out_of_bounds) == 0
    assert sim.min_impedance_ohm >= 5.0, f"Unsafe low impedance: {sim.min_impedance_ohm:.2f} Ω"

    # Verify every channel bore ID stays within the nozzle's physical capacity
    nz = np.asarray(proj.shell.nozzle_exit_mm, dtype=float)
    nd = get_nozzle_normal(proj)
    ps = build_nozzle_port_specs(proj.channels, nz, nd, proj.shell.nozzle_inner_diameter_mm)
    max_dia_map = {}
    for (_, items), (_u, _v, r_port) in zip(ps["groups"], ps["packed_ports"]):
        max_id = float(np.clip(2.0 * (float(r_port) * (0.72 if len(items) > 1 else 0.96) - 0.16), 0.85, 2.8))
        for ch in items:
            max_dia_map[ch.id] = max_id

    for ch in out_proj.channels:
        if not ch.enabled:
            continue
        assert ch.gain_offset_db == 0.0, f"Virtual gain must be 0.0 in passive mode: {ch.label}={ch.gain_offset_db}"
        if ch.acoustic.tubes:
            d = ch.acoustic.tubes[0].inner_diameter_mm
            assert d <= max_dia_map[ch.id] + 0.02, f"{ch.label} bore ID {d:.2f} > cap {max_dia_map[ch.id]:.2f}"
