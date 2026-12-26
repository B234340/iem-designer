"""Tests for full multi-driver synthesis and source impedance loading."""

import numpy as np

from iem_designer.data import create_default_project, get_driver_preset
from iem_designer.engine.synthesizer import simulate_project
from iem_designer.models import (
    AcousticPath,
    CableSpec,
    CrossoverNetwork,
    DriverChannel,
    DriverSpec,
    IEMProject,
)


def _flat_driver(drv_id: str) -> DriverSpec:
    return DriverSpec(
        id=drv_id,
        name=drv_id,
        sensitivity_db_spl_at_1v=100.0,
        dc_resistance_ohm=20.0,
        inductance_mh=0.0,
        resonance_hz=1000.0,
        q_factor=2.0,
        impedance_peak_ohm=0.0,
        low_cutoff_hz=1.0,
        high_cutoff_hz=200000.0,
    )


def test_in_phase_and_out_of_phase_summation():
    freqs = np.array([1000.0])
    d = _flat_driver("d")
    proj_in = IEMProject(
        source_impedance_ohm=0.0,
        cable=CableSpec(resistance_ohm=0.0, inductance_uh=0.0),
        channels=[
            DriverChannel(id="c1", label="1", driver=d, crossover=CrossoverNetwork(enabled=False), acoustic=AcousticPath()),
            DriverChannel(id="c2", label="2", driver=d, crossover=CrossoverNetwork(enabled=False), acoustic=AcousticPath()),
        ],
    )
    res_in = simulate_project(proj_in, freqs=freqs)
    assert np.isclose(res_in.total_spl_db[0], 100.0 + 6.0206, atol=0.05)

    proj_in.channels[1].invert_polarity = True
    res_out = simulate_project(proj_in, freqs=freqs)
    assert res_out.total_spl_db[0] < 0.0


def test_source_impedance_changes_multi_ba_fr():
    freqs = np.geomspace(20.0, 20000.0, 256)
    proj = create_default_project()
    proj.source_impedance_ohm = 0.1
    res_low_z = simulate_project(proj, freqs=freqs)

    proj.source_impedance_ohm = 30.0
    res_high_z = simulate_project(proj, freqs=freqs)

    # Higher source impedance lowers overall level and shifts tonal balance (non-constant delta)
    delta = res_low_z.total_spl_db - res_high_z.total_spl_db
    assert np.mean(delta) > 2.0
    assert (np.max(delta) - np.min(delta)) > 1.0


def test_solo_mode_isolates_channel():
    proj = create_default_project()
    proj.channels[0].solo = True
    res = simulate_project(proj)
    assert list(res.channel_spl_db.keys()) == [proj.channels[0].id]
