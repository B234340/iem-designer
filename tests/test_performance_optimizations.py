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


def _randomize(proj, rng):
    for ch in proj.channels:
        ch.crossover.series_r_ohm = float(rng.uniform(0.0, 80.0))
        ch.acoustic.damper_resistance_ohm = float(rng.choice([0.0, 680.0, 1500.0]))
        for seg in ch.acoustic.tubes:
            seg.length_mm = float(rng.uniform(4.0, 18.0))
            seg.inner_diameter_mm = float(rng.uniform(0.9, 2.8))


def test_residual_only_simulation_matches_full_result():
    rng = np.random.default_rng(5)
    freqs = np.geomspace(40.0, 16000.0, 140)
    proj = create_iem_preset("3-Way Hybrid (1DD + 2BA)")
    for _ in range(5):
        _randomize(proj, rng)
        full = simulate_project(proj, freqs=freqs)
        lite = simulate_project(proj, freqs=freqs, residual_only=True)
        assert np.array_equal(full.total_spl_db, lite.total_spl_db)
        assert np.array_equal(full.total_impedance_ohm, lite.total_impedance_ohm)
        assert np.array_equal(full.total_group_delay_ms, lite.total_group_delay_ms)
        assert full.min_impedance_ohm == lite.min_impedance_ohm
        for cid, p_ch in full.channel_pressure_complex.items():
            assert np.array_equal(p_ch, lite.channel_pressure_complex[cid])


def test_channel_cache_tracks_every_edit_and_is_not_aliased():
    """In-place edits of any simulated field must change the result exactly as an uncached run would."""
    from iem_designer.engine import synthesizer as syn

    proj = create_iem_preset("3-Way Hybrid (1DD + 2BA)")
    proj.shared_nozzle.enabled = True
    ch = proj.channels[1]

    def fr_point_edit():
        f0, db0 = ch.driver.fr_points[3]
        ch.driver.fr_points[3] = (f0, db0 + 6.0)

    edits = [
        lambda: setattr(ch.crossover, "shunt_c_uf", 3.3),
        lambda: setattr(ch.acoustic.tubes[0], "inner_diameter_mm", 1.1),
        lambda: setattr(ch.acoustic, "damper_resistance_ohm", 2200.0),
        lambda: setattr(ch.acoustic, "damper_position_ratio", 0.8),
        lambda: setattr(ch.acoustic.vent, "enabled", True),
        lambda: setattr(ch.acoustic.dd_cavity, "enabled", True),
        lambda: setattr(ch.acoustic.helmholtz_notch, "enabled", True),
        lambda: setattr(ch.acoustic, "merge_group", "Merge A"),
        lambda: setattr(ch, "invert_polarity", not ch.invert_polarity),
        lambda: setattr(ch, "gain_offset_db", 2.0),
        lambda: setattr(proj.environment, "temperature_c", 35.0),
        lambda: setattr(proj.coupler, "coupler_type", "bk5128"),
        fr_point_edit,
    ]
    prev = simulate_project(proj).total_spl_db
    for i, edit in enumerate(edits):
        edit()
        cached = simulate_project(proj)
        for cache in (syn._CHANNEL_CACHE, syn._DAMPED_BA_CACHE, syn._BASE_FR_CACHE):
            cache.clear()
        fresh = simulate_project(proj)
        assert np.array_equal(cached.total_spl_db, fresh.total_spl_db), f"stale cache after edit {i}"
        assert not np.array_equal(fresh.total_spl_db, prev), f"edit {i} had no effect"
        prev = fresh.total_spl_db

    fresh.channel_impedance_ohm[ch.id][:] = 0.0
    fresh.channel_acoustic_db[ch.id][:] = 0.0
    again = simulate_project(proj)
    assert np.all(again.channel_impedance_ohm[ch.id] > 0.0)
    assert np.any(again.channel_acoustic_db[ch.id] != 0.0)


def test_linear_and_log_grids_with_same_endpoints_do_not_collide():
    proj = create_default_project()
    log_f = np.geomspace(20.0, 20000.0, 200)
    lin_f = np.linspace(20.0, 20000.0, 200)
    simulate_project(proj, freqs=log_f)
    lin_cached = simulate_project(proj, freqs=lin_f).channel_impedance_ohm
    from iem_designer.engine import circuit, synthesizer as syn

    for cache in (circuit._DRIVER_Z_CACHE, syn._CHANNEL_CACHE, syn._DAMPED_BA_CACHE, syn._BASE_FR_CACHE):
        cache.clear()
    lin_fresh = simulate_project(proj, freqs=lin_f).channel_impedance_ohm
    for cid in lin_fresh:
        assert np.array_equal(lin_cached[cid], lin_fresh[cid])


def test_bundled_mesh_used_on_cold_cache_and_damaged_cache_recovers(tmp_path, monkeypatch):
    import shutil
    from pathlib import Path

    from iem_designer.engine import cad_tessellator as ct

    monkeypatch.setattr(ct, "CACHE_DIR", tmp_path / "cache")
    src = Path(__file__).resolve().parents[1] / "assets" / "templates" / "IEM.step"
    mesh = ct.tessellate_step_exact(src)
    assert mesh["cache_hit"] is True  # no multi-minute gmsh run on first launch

    # A truncated cache file must fall through to the bundled mesh instead of raising
    bad = ct._cache_path(src, 24)
    bad.parent.mkdir(parents=True)
    bad.write_bytes(b"PK\x03\x04 truncated")
    assert ct.tessellate_step_exact(src)["triangle_count"] == mesh["triangle_count"]

    # CRLF checkouts still match; edited geometry does not
    step = tmp_path / "IEM.step"
    shutil.copy(src.with_suffix(".mesh.npz"), step.with_suffix(".mesh.npz"))
    content = src.read_bytes().replace(b"\r\n", b"\n")
    step.write_bytes(content.replace(b"\n", b"\r\n"))
    assert ct._load_cached_mesh(step, 24) is not None
    step.write_bytes(content + b"edited")
    assert ct._load_cached_mesh(step, 24) is None
