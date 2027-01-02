"""Tests for interactive FR peak detection, target sculpting (suppress / move), and re-optimization."""

import numpy as np

from iem_designer.data import create_default_project
from iem_designer.engine.peak_sculpting import (
    PeakEditSpec,
    RegionEditSpec,
    build_sculpted_target_fr,
    detect_fr_peaks,
    reoptimize_for_peak_edits,
)
from iem_designer.engine.synthesizer import simulate_project


def test_detect_fr_peaks_on_synthetic_and_simulated_fr():
    freqs = np.geomspace(20.0, 20000.0, 400)
    log2_f = np.log2(freqs)
    y = (
        100.0
        + 6.0 * np.exp(-0.5 * ((log2_f - np.log2(1200.0)) / 0.15) ** 2)
        + 8.0 * np.exp(-0.5 * ((log2_f - np.log2(5500.0)) / 0.12) ** 2)
    )
    peaks = detect_fr_peaks(freqs, y, min_prominence_db=1.0)
    assert len(peaks) == 2
    assert abs(peaks[0].freq_hz - 1200.0) / 1200.0 < 0.05
    assert abs(peaks[1].freq_hz - 5500.0) / 5500.0 < 0.05
    assert 0.12 <= peaks[0].bandwidth_oct <= 0.85

    proj = create_default_project()
    sim = simulate_project(proj, freqs=freqs)
    sim_peaks = detect_fr_peaks(sim.freqs, sim.total_spl_db, min_prominence_db=1.0)
    assert len(sim_peaks) >= 1
    assert all(40.0 <= p.freq_hz <= 18000.0 for p in sim_peaks)


def test_build_sculpted_target_suppress_move_and_multi():
    freqs = np.geomspace(20.0, 20000.0, 400)
    log2_f = np.log2(freqs)
    base = 100.0 + 7.0 * np.exp(-0.5 * ((log2_f - np.log2(3000.0)) / 0.12) ** 2)

    # Pure suppression at 3 kHz leaves far bands untouched
    sup = build_sculpted_target_fr(
        freqs,
        base,
        [PeakEditSpec(source_freq_hz=3000.0, source_spl_db=107.0, prominence_db=7.0, target_freq_hz=3000.0, delta_db=-5.0, bandwidth_oct=0.25)],
    )
    i_3k = int(np.argmin(np.abs(freqs - 3000.0)))
    i_200 = int(np.argmin(np.abs(freqs - 200.0)))
    assert np.isclose(sup[i_3k] - base[i_3k], -5.0, atol=0.15)
    assert abs(sup[i_200] - base[i_200]) < 0.05

    # Shift peak from 3 kHz -> 6 kHz
    mov = build_sculpted_target_fr(
        freqs,
        base,
        [PeakEditSpec(source_freq_hz=3000.0, source_spl_db=107.0, prominence_db=7.0, target_freq_hz=6000.0, delta_db=-1.0, bandwidth_oct=0.25)],
    )
    i_6k = int(np.argmin(np.abs(freqs - 6000.0)))
    assert mov[i_3k] < base[i_3k] - 4.0
    assert mov[i_6k] > base[i_6k] + 4.0

    # Multiple simultaneous edits compose cleanly
    multi = build_sculpted_target_fr(
        freqs,
        base,
        [
            PeakEditSpec(source_freq_hz=3000.0, source_spl_db=107.0, prominence_db=7.0, target_freq_hz=3000.0, delta_db=-3.0, bandwidth_oct=0.25),
            PeakEditSpec(source_freq_hz=8000.0, source_spl_db=100.0, prominence_db=2.0, target_freq_hz=8000.0, delta_db=-2.0, bandwidth_oct=0.25),
        ],
    )
    i_8k = int(np.argmin(np.abs(freqs - 8000.0)))
    assert multi[i_3k] < base[i_3k] - 2.5
    assert multi[i_8k] < base[i_8k] - 1.5


def test_reoptimize_for_peak_edits_suppresses_and_reports():
    proj = create_default_project()
    for ch in proj.channels:
        ch.gain_offset_db = 0.0
    freqs = np.geomspace(20.0, 20000.0, 200)
    sim = simulate_project(proj, freqs=freqs)
    peaks = detect_fr_peaks(sim.freqs, sim.total_spl_db, min_prominence_db=1.0)
    assert peaks, "Expected at least one detectable peak in default project"
    pk = max(peaks, key=lambda p: p.prominence_db)

    edit = PeakEditSpec(
        source_freq_hz=pk.freq_hz,
        source_spl_db=pk.spl_db,
        prominence_db=pk.prominence_db,
        target_freq_hz=pk.freq_hz,
        delta_db=-4.5,
        bandwidth_oct=pk.bandwidth_oct,
    )
    res = reoptimize_for_peak_edits(
        proj,
        [edit],
        freqs=freqs,
        comprehensive=True,
        min_impedance_ohm=6.0,
        max_nfev=60,
    )
    before_rmse = float(np.sqrt(np.mean((res.before_spl_db - res.target_spl_db) ** 2)))
    assert res.replication.final_rmse_db <= before_rmse
    assert res.peak_report[0]["src_after_db"] < res.peak_report[0]["src_before_db"]
    assert res.replication.min_impedance_ohm >= 6.0
    assert len(res.peak_report) == 1
    assert "FR ピーク再最適化" in res.summary_text


def test_build_sculpted_target_region_boost_cut_and_combined():
    freqs = np.geomspace(20.0, 20000.0, 400)
    base = np.full_like(freqs, 100.0)
    regions = [
        RegionEditSpec(f_low_hz=40.0, f_high_hz=150.0, delta_db=4.0),
        RegionEditSpec(f_low_hz=2000.0, f_high_hz=5000.0, delta_db=-3.5),
    ]
    out = build_sculpted_target_fr(freqs, base, region_edits=regions)
    m_low = (freqs >= 60.0) & (freqs <= 120.0)
    m_mid = (freqs >= 400.0) & (freqs <= 900.0)
    m_hi = (freqs >= 2500.0) & (freqs <= 4200.0)
    assert np.allclose(out[m_low] - base[m_low], 4.0, atol=0.35)
    assert np.allclose(out[m_mid] - base[m_mid], 0.0, atol=0.15)
    assert np.allclose(out[m_hi] - base[m_hi], -3.5, atol=0.35)


def test_reoptimize_for_region_cut():
    proj = create_default_project()
    freqs = np.geomspace(20.0, 20000.0, 200)
    reg = RegionEditSpec(f_low_hz=4000.0, f_high_hz=12000.0, delta_db=-4.0)
    res = reoptimize_for_peak_edits(
        proj,
        [],
        region_edits=[reg],
        freqs=freqs,
        comprehensive=True,
        min_impedance_ohm=6.0,
        max_nfev=60,
    )
    assert res.replication.min_impedance_ohm >= 6.0
    assert any(r.get("region") == "R1" for r in res.peak_report)
    assert "R1 4000–12000 Hz (-4.0 dB)" in res.summary_text
    row = next(r for r in res.peak_report if r.get("region") == "R1")
    assert row["mean_after_db"] < row["mean_before_db"]

