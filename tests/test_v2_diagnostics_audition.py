"""Tests for virtual audition FIR/WAV, polarity search, and Monte Carlo tolerance analysis."""

import wave
from pathlib import Path

import numpy as np

from iem_designer.data import create_default_project
from iem_designer.engine.audition import (
    design_minimum_phase_fir,
    generate_pink_noise,
    render_audition_wav,
)
from iem_designer.engine.diagnostics import find_optimal_polarities, run_monte_carlo_tolerance
from iem_designer.engine.synthesizer import simulate_project


def test_audition_fir_and_wav_rendering(tmp_path: Path):
    proj = create_default_project()
    sim = simulate_project(proj)
    fir = design_minimum_phase_fir(sim.freqs, sim.total_spl_db, fs=48000, num_taps=255)
    assert len(fir) == 255
    assert np.all(np.isfinite(fir))

    pink = generate_pink_noise(duration_s=0.3, fs=48000, seed=1)
    out = render_audition_wav(pink, fir, tmp_path / "test_audition.wav", fs=48000)
    assert out.is_file()
    with wave.open(str(out), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 48000
        assert wf.getnframes() > 0


def test_polarity_search_returns_ranked_candidates():
    proj = create_default_project()
    cands = find_optimal_polarities(proj, "Harman IE 2019v2", target_offset_db=100.0)
    assert len(cands) == 4  # 3 active channels -> 2^(3-1) = 4
    assert cands[0].rmse_db <= cands[-1].rmse_db


def test_monte_carlo_tolerance_bounds():
    proj = create_default_project()
    tol = run_monte_carlo_tolerance(proj, n_runs=16, seed=7)
    assert tol.n_runs == 16
    assert np.all(tol.p05_db <= tol.p50_db + 1e-9)
    assert np.all(tol.p50_db <= tol.p95_db + 1e-9)
    assert tol.max_spread_db > 0.2


def test_complex_iem_fir_preserves_phase_difference():
    from iem_designer.engine.audition import design_complex_iem_fir

    proj = create_default_project()
    sim = simulate_project(proj)
    fir_pos = design_complex_iem_fir(sim.freqs, sim.total_pressure_complex, fs=48000, num_taps=255)
    fir_inv = design_complex_iem_fir(sim.freqs, -sim.total_pressure_complex, fs=48000, num_taps=255)
    assert len(fir_pos) == 255
    assert np.all(np.isfinite(fir_pos))
    assert np.all(np.isfinite(fir_inv))
    # Polarity inversion flips the sign of the impulse response
    assert np.allclose(fir_pos, -fir_inv, atol=1e-6)
    mag_1k = float(np.abs(np.sum(fir_pos * np.exp(-1j * 2.0 * np.pi * 1000.0 * np.arange(255) / 48000))))
    assert 0.85 <= mag_1k <= 1.15
