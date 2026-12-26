"""Tests for 1D acoustic transmission-line tube and damper solver."""

import numpy as np

from iem_designer.engine.acoustics import evaluate_acoustic_path
from iem_designer.models import AcousticPath, TubeSegment


def test_empty_path_is_unity():
    freqs = np.geomspace(20.0, 20000.0, 128)
    h = evaluate_acoustic_path(freqs, AcousticPath())
    assert np.allclose(h, 1.0 + 0j)


def test_tube_length_shifts_resonance_down():
    freqs = np.geomspace(500.0, 18000.0, 512)
    short_path = AcousticPath(tubes=[TubeSegment(length_mm=8.0, inner_diameter_mm=1.5)])
    long_path = AcousticPath(tubes=[TubeSegment(length_mm=18.0, inner_diameter_mm=1.5)])

    h_short = np.abs(evaluate_acoustic_path(freqs, short_path))
    h_long = np.abs(evaluate_acoustic_path(freqs, long_path))

    assert np.all(np.isfinite(h_short))
    assert np.all(np.isfinite(h_long))

    f_peak_short = freqs[int(np.argmax(h_short))]
    f_peak_long = freqs[int(np.argmax(h_long))]
    assert f_peak_long < f_peak_short


def test_damper_attenuates_resonance_peak():
    freqs = np.geomspace(500.0, 18000.0, 512)
    no_damper = AcousticPath(
        tubes=[TubeSegment(length_mm=12.0, inner_diameter_mm=1.5)],
        damper_name="None",
        damper_resistance_ohm=0.0,
    )
    red_damper = AcousticPath(
        tubes=[TubeSegment(length_mm=12.0, inner_diameter_mm=1.5)],
        damper_name="Red",
        damper_resistance_ohm=2200.0,
    )

    mag_open = np.abs(evaluate_acoustic_path(freqs, no_damper))
    mag_damped = np.abs(evaluate_acoustic_path(freqs, red_damper))

    assert np.max(mag_damped) < np.max(mag_open)
