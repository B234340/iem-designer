"""Tests for automatic PEQ fitting and Equalizer APO formatting."""

import numpy as np

from iem_designer.data import create_default_project, get_target_curve
from iem_designer.engine.peq import fit_peq_to_target, format_equalizer_apo
from iem_designer.engine.synthesizer import simulate_project


def test_peq_improves_rmse_and_formats_apo():
    proj = create_default_project()
    sim = simulate_project(proj)
    target = get_target_curve("Harman IE 2019v2", sim.freqs, offset_db=100.0)

    mask = (sim.freqs >= 30.0) & (sim.freqs <= 16000.0)
    rmse_before = float(np.sqrt(np.mean((sim.total_spl_db[mask] - target[mask]) ** 2)))

    bands, corrected = fit_peq_to_target(sim.freqs, sim.total_spl_db, target, num_bands=6)
    rmse_after = float(np.sqrt(np.mean((corrected[mask] - target[mask]) ** 2)))

    assert len(bands) == 6
    assert rmse_after < rmse_before

    apo = format_equalizer_apo(bands)
    assert "Preamp:" in apo
    assert "Filter 1: ON PK Fc" in apo
    assert "Filter 6: ON PK Fc" in apo
