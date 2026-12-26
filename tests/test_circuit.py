"""Tests for passive RLC crossover and driver impedance calculations."""

import numpy as np

from iem_designer.engine.circuit import driver_impedance, evaluate_channel_circuit, snap_to_e_series
from iem_designer.models import CrossoverNetwork, DriverSpec


def test_first_order_hpf_cutoff():
    # Pure resistive load R = 16 Ohm, series C = 10 uF -> fc = 1 / (2*pi*R*C) ≈ 994.7 Hz
    r_load = 16.0
    c_uf = 10.0
    fc = 1.0 / (2.0 * np.pi * r_load * c_uf * 1e-6)
    freqs = np.array([fc / 10.0, fc, fc * 10.0])
    z_d = np.full_like(freqs, r_load, dtype=np.complex128)
    xo = CrossoverNetwork(enabled=True, series_c_uf=c_uf)

    h, z_ch = evaluate_channel_circuit(freqs, z_d, xo)
    mag_db = 20.0 * np.log10(np.abs(h))

    assert np.isclose(mag_db[1], -3.0103, atol=0.05)
    assert mag_db[0] < -19.0
    assert mag_db[2] > -0.1
    assert np.all(np.abs(z_ch) >= r_load - 1e-9)


def test_first_order_lpf_cutoff():
    # Pure resistive load R = 16 Ohm, series L = 2.0 mH -> fc = R / (2*pi*L) ≈ 1273.2 Hz
    r_load = 16.0
    l_mh = 2.0
    fc = r_load / (2.0 * np.pi * l_mh * 1e-3)
    freqs = np.array([fc / 10.0, fc, fc * 10.0])
    z_d = np.full_like(freqs, r_load, dtype=np.complex128)
    xo = CrossoverNetwork(enabled=True, series_l_mh=l_mh)

    h, _ = evaluate_channel_circuit(freqs, z_d, xo)
    mag_db = 20.0 * np.log10(np.abs(h))

    assert np.isclose(mag_db[1], -3.0103, atol=0.05)
    assert mag_db[0] > -0.1
    assert mag_db[2] < -19.0


def test_series_and_shunt_divider_and_bypass():
    freqs = np.array([1000.0])
    z_d = np.array([16.0 + 0j])
    xo = CrossoverNetwork(enabled=True, series_r_ohm=8.0, shunt_r_ohm=16.0)
    h, z_ch = evaluate_channel_circuit(freqs, z_d, xo)
    # 16 || 16 = 8 Ohm; divider = 8 / (8 + 8) = 0.5 (-6.02 dB)
    assert np.isclose(np.abs(h[0]), 0.5, atol=1e-6)
    assert np.isclose(np.abs(z_ch[0]), 16.0, atol=1e-6)

    xo_off = CrossoverNetwork(enabled=False, series_r_ohm=100.0)
    h_off, z_off = evaluate_channel_circuit(freqs, z_d, xo_off)
    assert np.isclose(np.abs(h_off[0]), 1.0)
    assert np.isclose(np.abs(z_off[0]), 16.0)


def test_driver_impedance_resonance_peak():
    drv = DriverSpec(
        id="t",
        name="Test BA",
        dc_resistance_ohm=20.0,
        inductance_mh=0.0,
        resonance_hz=2000.0,
        q_factor=4.0,
        impedance_peak_ohm=50.0,
    )
    freqs = np.array([200.0, 2000.0, 15000.0])
    z = driver_impedance(freqs, drv)
    assert np.isclose(np.abs(z[1]), 70.0, atol=0.1)
    assert np.abs(z[0]) < 25.0
    assert np.abs(z[2]) < 25.0


def test_zobel_and_notch_attenuation():
    freqs = np.array([200.0, 2000.0, 15000.0])
    z_d = np.full_like(freqs, 20.0, dtype=np.complex128)
    # Notch tuned at 2000 Hz: L=1.0 mH, C=6.3325 uF -> f0 ≈ 2000 Hz
    xo_notch = CrossoverNetwork(
        enabled=True,
        series_r_ohm=10.0,
        notch_r_ohm=1.0,
        notch_l_mh=1.0,
        notch_c_uf=6.3325,
    )
    h_n, _ = evaluate_channel_circuit(freqs, z_d, xo_notch)
    mag_n = 20.0 * np.log10(np.abs(h_n))
    assert mag_n[1] < mag_n[0] - 10.0
    assert mag_n[1] < mag_n[2] - 10.0

    # Zobel reduces high-frequency response when series R is present
    xo_zob = CrossoverNetwork(enabled=True, series_r_ohm=20.0, zobel_r_ohm=10.0, zobel_c_uf=1.0)
    h_z, _ = evaluate_channel_circuit(freqs, z_d, xo_zob)
    assert np.abs(h_z[2]) < np.abs(h_z[0])


def test_snap_to_e_series():
    assert snap_to_e_series(4.65, "E12") == 4.7
    assert snap_to_e_series(6.9, "E12") == 6.8
    assert snap_to_e_series(7.4, "E24") == 7.5
    assert snap_to_e_series(0.0, "E12") == 0.0
