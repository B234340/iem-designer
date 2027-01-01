"""Tests for performance optimizations and numerical parity."""

import numpy as np
from PySide6.QtWidgets import QApplication
from scipy.signal import hilbert

from iem_designer.data import create_default_project, create_iem_preset
from iem_designer.engine.circuit import _fast_hilbert_imag as _circuit_hilbert_imag
from iem_designer.engine.diagnostics import compute_csd_waterfall, run_monte_carlo_tolerance
from iem_designer.engine.io_measurements import load_cad_template_summary
from iem_designer.engine.optimizer import optimize_crossover_to_target
from iem_designer.engine.synthesizer import _fast_hilbert_imag, simulate_project
from iem_designer.ui.shell_panel import ShellPanel


def test_fast_hilbert_imag_matches_scipy_even_and_odd():
    rng = np.random.default_rng(123)
    for n in (16, 17, 255, 256, 1024, 2048):
        x = rng.normal(size=n)
        ref = np.imag(hilbert(x))
        assert np.allclose(_fast_hilbert_imag(x), ref, atol=1e-12)
        assert np.allclose(_circuit_hilbert_imag(x), ref, atol=1e-12)


def test_cad_in_memory_cache_preserves_height_map_cache():
    proj = create_default_project()
    s1 = load_cad_template_summary(proj.shell.source_path)
    s1["_cavity_height_map_cache"]["sentinel"] = 123
    s2 = load_cad_template_summary(proj.shell.source_path)
    assert s2["triangle_count"] == s1["triangle_count"]
    assert s2["_cavity_height_map_cache"]["sentinel"] == 123


def test_monte_carlo_does_not_mutate_project_and_csd_finite():
    proj = create_iem_preset("Tribrid Flagship (10mm Be DD + 2389 + EST65DA01)")
    orig_json = proj.model_dump_json()
    tol = run_monte_carlo_tolerance(proj, n_runs=16, seed=7)
    assert proj.model_dump_json() == orig_json
    assert np.all(np.isfinite(tol.p50_db))
    assert tol.max_spread_db >= 0.0

    sim = simulate_project(proj)
    csd = compute_csd_waterfall(sim)
    assert np.all(np.isfinite(csd.decay_db))
    assert 0.0 <= csd.resonance_ringing_score_100 <= 100.0


def test_optimizer_and_shell_panel_refresh_valid():
    proj = create_iem_preset("Tribrid Flagship (10mm Be DD + 2389 + EST65DA01)")
    res = optimize_crossover_to_target(
        proj,
        "Harman IE 2019v2",
        include_damper=True,
        phase_coherence_focus=True,
        max_nfev=30,
    )
    assert np.isfinite(res.final_rmse_db)

    _ = QApplication.instance() or QApplication([])
    sp = ShellPanel(proj)
    sp.refresh_layout_only()
    sp.refresh_layout_only()
    assert sp._plotted_shell_id is not None
