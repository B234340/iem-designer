"""Tests for Impulse/Step response, CSD waterfall, and Phase Coherence optimization."""

import numpy as np

from iem_designer.data import create_default_project
from iem_designer.engine.diagnostics import (
    compute_csd_waterfall,
    compute_impulse_and_step,
    compute_phase_coherence,
)
from iem_designer.engine.optimizer import optimize_crossover_to_target
from iem_designer.engine.replicator import replicate_iem_from_fr
from iem_designer.engine.synthesizer import simulate_project


def test_impulse_and_step_response_properties():
    proj = create_default_project()
    res = simulate_project(proj)
    assert res.total_pressure_complex.shape == res.freqs.shape
    assert len(res.channel_pressure_complex) == 3

    td = compute_impulse_and_step(res, window_ms=8.0)
    assert td.time_ms.shape == td.impulse.shape == td.step.shape
    assert abs(float(np.max(np.abs(td.impulse))) - 1.0) < 1e-6
    assert abs(float(np.max(np.abs(td.step))) - 1.0) < 1e-6
    assert 0.2 <= td.peak_time_ms <= 2.5
    assert 0.0 <= td.ringing_decay_20db_ms <= 8.0
    assert set(td.channel_impulses.keys()) == set(res.channel_pressure_complex.keys())


def test_csd_waterfall_decay_and_score():
    proj = create_default_project()
    res = simulate_project(proj)
    csd = compute_csd_waterfall(res, max_time_ms=5.0, n_slices=26)
    assert csd.decay_db.shape == (26, 96)
    assert abs(float(np.max(csd.decay_db[0]))) < 1e-6
    assert float(np.mean(csd.decay_db[-1])) < float(np.mean(csd.decay_db[0]))
    assert 0.0 <= csd.resonance_ringing_score_100 <= 100.0


def test_phase_coherence_detects_polarity_cancellation():
    proj_good = create_default_project()
    proj_bad = proj_good.model_copy(deep=True)
    # Invert mid channel relative to woofer/tweeter -> strong crossover cancellation
    proj_bad.channels[1].invert_polarity = not proj_bad.channels[1].invert_polarity

    m_good = compute_phase_coherence(simulate_project(proj_good))
    m_bad = compute_phase_coherence(simulate_project(proj_bad))
    assert 0.0 <= m_good.score_100 <= 100.0
    assert 0.0 <= m_bad.score_100 <= 100.0
    assert m_good.score_100 != m_bad.score_100
    assert max(m_good.max_cancel_db, m_bad.max_cancel_db) > min(m_good.max_cancel_db, m_bad.max_cancel_db)


def test_optimizer_and_replicator_phase_coherence_focus():
    proj = create_default_project()
    freqs = np.geomspace(40.0, 16000.0, 160)
    ref_db = simulate_project(proj, freqs=freqs).total_spl_db

    opt = optimize_crossover_to_target(
        proj,
        "Harman IE 2019v2",
        100.0,
        snap_series="E12",
        max_nfev=40,
        phase_coherence_focus=True,
    )
    assert np.isfinite(opt.final_phase_score_100)
    assert 0.0 <= opt.final_phase_score_100 <= 100.0

    rep = replicate_iem_from_fr(
        proj,
        ref_freqs=freqs,
        ref_db=ref_db,
        phase_coherence_focus=True,
        comprehensive=True,
        max_nfev=40,
    )
    assert np.isfinite(rep.phase_coherence_score_100)
    assert "位相整合スコア" in rep.recipe_summary


def test_plot_panel_switches_all_bottom_modes_and_badge():
    from PySide6.QtWidgets import QApplication
    from iem_designer.ui.plot_panel import PlotPanel

    _app = QApplication.instance() or QApplication([])
    proj = create_default_project()
    res = simulate_project(proj)
    labels = {ch.id: ch.label for ch in proj.channels}

    panel = PlotPanel()
    panel.update_simulation(res, labels)
    assert "位相整合:" in panel.lbl_quality_badge.text()
    assert panel.combo_bot_mode.count() == 4

    panel.btn_show_z.setChecked(True)
    for mode_idx in (0, 1, 2, 3, 0):
        panel.combo_bot_mode.setCurrentIndex(mode_idx)
        _app.processEvents()
        assert panel.csd_image.isVisible() is (mode_idx == 3)
        assert panel.step_curve.isVisible() is (mode_idx == 2)
    panel.close()


def test_3d_wave_animation_toggle_modes_and_plot_sync():
    from PySide6.QtWidgets import QApplication
    from iem_designer.ui.main_window import MainWindow

    _app = QApplication.instance() or QApplication([])
    win = MainWindow()
    assert win.act_tb_wave_anim.isChecked() is False
    assert win.wave_anim_bar.isVisible() is False

    win.act_tb_wave_anim.setChecked(True)
    _app.processEvents()
    assert win.main_3d_view._wave_anim_enabled is True
    assert win.wave_anim_bar.isHidden() is False
    assert win.main_3d_view._wave_anim_timer.isActive() is True

    # Cycle all 5 animation modes
    for idx, expected_f in ((1, 100.0), (2, 1000.0), (3, 6000.0), (4, 0.0), (0, None)):
        win.combo_wave_mode.setCurrentIndex(idx)
        win.main_3d_view._on_wave_anim_tick()
        _app.processEvents()
        if expected_f is not None:
            assert win.main_3d_view._wave_anim_freq_hz == expected_f
        else:
            assert 30.0 <= win.main_3d_view._wave_anim_freq_hz <= 16000.0

    # Stop cleanly
    win.act_tb_wave_anim.setChecked(False)
    _app.processEvents()
    assert win.main_3d_view._wave_anim_timer.isActive() is False
    win.close()
