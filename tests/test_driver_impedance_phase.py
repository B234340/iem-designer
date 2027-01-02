"""The impedance phase derived from magnitude-only data must match circuits with a known answer."""

import numpy as np
import pytest

from iem_designer.data import create_default_project
from iem_designer.engine.circuit import driver_impedance

FREQS = np.geomspace(20.0, 20000.0, 300)
W = 2.0 * np.pi * FREQS
CASES = {
    "coil": 16.0 + 1j * W * 2e-3,
    "piezo": 1.0 / (1.0 / 200.0 + 1j * W * 4e-7),
    "coil with resonance": 16.0 + 1j * W * 1e-3 + 30.0 / (1.0 + 1j * 2.0 * (FREQS / 2000.0 - 2000.0 / FREQS)),
}


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("source", ["z_points", "file"])
def test_phase_of_magnitude_only_impedance(name, source, tmp_path):
    z = CASES[name]
    driver = create_default_project().channels[0].driver
    if source == "z_points":
        driver.use_measured_fr = True
        driver.z_points = list(zip(FREQS.tolist(), np.abs(z).tolist()))
    else:
        path = tmp_path / "z.txt"
        path.write_text("\n".join(f"{f:.5f} {m:.6f}" for f, m in zip(FREQS, np.abs(z))), encoding="utf-8")
        driver.custom_z_path = str(path)
    error = np.degrees(np.angle(driver_impedance(FREQS, driver) / z))
    assert np.max(np.abs(error)) < 2.5

    # The angle must not depend on which frequencies are asked for
    some = driver_impedance(FREQS[100:103], driver)
    assert np.allclose(some, driver_impedance(FREQS, driver)[100:103], rtol=1e-9)
