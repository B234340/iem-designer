"""Minimum phase of magnitude-only driver responses, checked against systems with a known answer."""

import numpy as np
import pytest

from iem_designer.data import create_default_project, create_iem_preset
from iem_designer.engine.circuit import driver_impedance
from iem_designer.engine.synthesizer import base_driver_response, minimum_phase_from_magnitude, simulate_project

FREQS = np.geomspace(20.0, 20000.0, 400)
S = 2j * np.pi * FREQS


def _lowpass(f0, q):
    w0 = 2.0 * np.pi * f0
    return w0**2 / (S * S + S * w0 / q + w0 * w0)


CASES = {
    "1st-order low-pass": 1.0 / (1.0 + S / (2.0 * np.pi * 2000.0)),
    "resonant low-pass": _lowpass(3000.0, 2.0),
    "two resonances": 0.5 * _lowpass(2500.0, 3.0) + 0.5 * _lowpass(9000.0, 2.0),
}


def _phase_error_deg(phase, h):
    return np.abs(np.degrees(np.angle(np.exp(1j * phase) / (h / np.abs(h)))))


@pytest.mark.parametrize("name", CASES)
def test_phase_matches_known_systems(name):
    h = CASES[name]
    phase = minimum_phase_from_magnitude(FREQS, 20.0 * np.log10(np.abs(h)))
    error = _phase_error_deg(phase, h)
    assert np.max(error[FREQS <= 3000.0]) < 3.0
    assert np.max(error[FREQS <= 10000.0]) < 8.0
    # A resonance close to the end of the data leaves the roll-off beyond it unknown
    assert np.max(error) < 16.0


def test_imported_magnitude_only_file_gets_the_right_phase(tmp_path):
    h = CASES["resonant low-pass"]
    path = tmp_path / "fr.txt"
    path.write_text("\n".join(f"{f:.4f} {100 + 20 * np.log10(abs(v)):.5f}" for f, v in zip(FREQS, h)), encoding="utf-8")
    driver = create_default_project().channels[0].driver
    driver.custom_fr_path = str(path)
    assert np.max(_phase_error_deg(np.angle(base_driver_response(FREQS, driver)), h)) < 3.0


@pytest.mark.parametrize("name", ["4-BA Studio Monitor (HODVTEC + ED + TWFK)", "Sonion Warm 3-Way (38D1XJ + 26A005 + E50DT)"])
def test_result_does_not_depend_on_the_frequency_grid(name):
    project = create_iem_preset(name)
    full = simulate_project(project, FREQS)
    part = simulate_project(project, FREQS[40:300:7])
    assert np.allclose(part.total_spl_db, full.total_spl_db[40:300:7], atol=0.01)
    assert np.allclose(part.total_impedance_ohm, full.total_impedance_ohm[40:300:7], rtol=1e-3)


def test_damper_keeps_the_measured_phase(tmp_path):
    """Away from the damped resonance, an imported phase must survive adding a damper."""
    project = create_iem_preset("Classic 3-BA Reference (CI + ED + WBFK)")
    project.channels = project.channels[1:2]
    ch = project.channels[0]
    h = CASES["resonant low-pass"]
    extra_delay = np.exp(-S * 1e-4)
    for name, v in (("a", h), ("b", h * extra_delay)):
        (tmp_path / name).write_text(
            "\n".join(f"{f:.4f} {100 + 20 * np.log10(abs(x)):.5f} {np.degrees(np.angle(x)):.4f}" for f, x in zip(FREQS, v)),
            encoding="utf-8",
        )
    out = []
    for name in ("a", "b"):
        ch.driver.custom_fr_path = str(tmp_path / name)
        out.append(simulate_project(project, FREQS).total_pressure_complex)
    assert np.max(_phase_error_deg(np.angle(out[1] / out[0]), extra_delay)) < 1.0


@pytest.mark.parametrize("points", [[(1000.0, 20.0)], [(999.99, 20.0), (1000.0, 20.1)]])
def test_degenerate_files_are_finite_and_fast(points, tmp_path):
    path = tmp_path / "x.txt"
    path.write_text("\n".join(f"{f} {v}" for f, v in points), encoding="utf-8")
    driver = create_default_project().channels[0].driver
    driver.custom_z_path = driver.custom_fr_path = str(path)
    z = driver_impedance(FREQS, driver)
    assert np.allclose(np.abs(z), 20.0, atol=0.2)
    assert np.allclose(20.0 * np.log10(np.abs(base_driver_response(FREQS, driver))), 20.0, atol=0.2)
