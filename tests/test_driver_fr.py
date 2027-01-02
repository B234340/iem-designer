"""Tests for embedded datasheet/measured driver FR/Z curves and minimum phase reconstruction."""

import numpy as np

from iem_designer.data import (
    DRIVER_PRESETS,
    create_iem_preset,
    damper_names,
    filter_driver_preset_names,
    get_damper_resistance,
    get_driver_preset,
)
from iem_designer.data.presets import IEM_PRESET_NAMES
from iem_designer.engine.circuit import driver_impedance
from iem_designer.engine.synthesizer import base_driver_response, minimum_phase_from_magnitude, simulate_project


def test_database_size_and_filter_helpers():
    assert len(DRIVER_PRESETS) >= 85
    assert len(filter_driver_preset_names("Knowles")) >= 24
    assert len(filter_driver_preset_names("Sonion")) >= 20
    assert len(filter_driver_preset_names("Bellsing")) >= 8
    assert len(filter_driver_preset_names("Langzhisheng")) >= 8
    assert len(filter_driver_preset_names("Dynamic (DD)")) >= 10
    assert len(filter_driver_preset_names("Planar")) >= 5
    assert len(filter_driver_preset_names("EST / MEMS / Piezo")) >= 5
    assert len(filter_driver_preset_names("BCD")) >= 3
    assert len(filter_driver_preset_names("Super-Tweeter")) >= 6
    assert any("30017" in n for n in filter_driver_preset_names("All", "30017"))
    assert any("LCP" in n for n in filter_driver_preset_names("Dynamic (DD)", "LCP"))
    assert any("xmems" in n.lower() for n in filter_driver_preset_names("All", "mems"))
    for model in (
        "GQ-30783-000",
        "SWFK-32625",
        "EST65QB02",
        "CI-30120",
        "ED-29689",
        "SWFK-31736",
        "CI-22955",
        "TWFK-30017",
        "HVDEC-31618",
        "EAGQ-30783",
        "FWEK-31718",
        "ECGK-41716",
    ):
        assert any(model.lower() in n.lower() for n in filter_driver_preset_names("All", model)), f"Missing {model}"


def test_dampers_and_iem_presets():
    names = damper_names()
    assert len(names) >= 12
    assert all(get_damper_resistance(n) >= 0.0 for n in names)

    assert len(IEM_PRESET_NAMES) >= 10
    for preset_name in IEM_PRESET_NAMES:
        proj = create_iem_preset(preset_name)
        res = simulate_project(proj)
        assert np.all(np.isfinite(res.total_spl_db)), f"{preset_name} produced non-finite SPL"


def test_all_presets_have_valid_fr_and_z_tables():
    freqs = np.geomspace(20.0, 20000.0, 256)
    for name, spec in DRIVER_PRESETS.items():
        assert len(spec.fr_points) >= 12, f"{name} missing fr_points"
        assert len(spec.z_points) >= 8, f"{name} missing z_points"
        assert spec.use_measured_fr is True

        p = base_driver_response(freqs, spec)
        z = driver_impedance(freqs, spec)
        assert np.all(np.isfinite(p))
        assert np.all(np.isfinite(z))
        assert np.all(np.abs(z) > 0.4)


def test_driver_character_matches_real_roles():
    f = np.array([100.0, 1000.0, 2150.0, 10000.0])

    # ED-29689: iconic ~2.15 kHz BA resonance peak above 1 kHz level
    ed = get_driver_preset("Knowles ED-29689 (Mid/Full BA)")
    ed_db = 20.0 * np.log10(np.abs(base_driver_response(f, ed)))
    assert ed_db[2] > ed_db[1] + 8.0

    # CI-22955: woofer — rolled off at 10 kHz (the datasheet chart has a small local peak there, 24.8 dB down)
    ci = get_driver_preset("Knowles CI-22955 (Woofer BA)")
    ci_db = 20.0 * np.log10(np.abs(base_driver_response(f, ci)))
    assert ci_db[0] > ci_db[3] + 24.0

    # WBFK-30095: tweeter — louder at 10 kHz than at 100 Hz (8 dB on the datasheet chart; its bass is flat, not cut)
    wb = get_driver_preset("Knowles WBFK-30095 (Tweeter BA)")
    wb_db = 20.0 * np.log10(np.abs(base_driver_response(f, wb)))
    assert wb_db[3] > wb_db[0] + 7.0


def test_minimum_phase_and_analytic_toggle():
    freqs = np.geomspace(20.0, 20000.0, 512)
    ed = get_driver_preset("Knowles ED-29689 (Mid/Full BA)")
    mag_db = 20.0 * np.log10(np.abs(base_driver_response(freqs, ed)))
    ph = minimum_phase_from_magnitude(freqs, mag_db)
    assert np.all(np.isfinite(ph))

    # Toggling use_measured_fr switches to analytic fallback
    ed_meas = base_driver_response(freqs, ed)
    ed.use_measured_fr = False
    ed_analytic = base_driver_response(freqs, ed)
    assert not np.allclose(np.abs(ed_meas), np.abs(ed_analytic))
