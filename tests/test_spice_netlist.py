"""The SPICE netlist must reproduce the simulated impedance; it is solved here by nodal analysis."""

import numpy as np
import pytest

from iem_designer.data import create_default_project, create_iem_preset, list_iem_presets
from iem_designer.engine.exporters import export_spice_netlist
from iem_designer.engine.impedance_fit import fit_passive_impedance
from iem_designer.engine.synthesizer import simulate_project

FREQS = np.geomspace(20.0, 20000.0, 61)
SCALE = {"u": 1e-6, "m": 1e-3}


def _solve(text, freqs=FREQS):
    """Return {node: complex voltage array} for a 1 V source at node `in`."""
    parts = []
    for line in text.splitlines():
        if line[:1] in "RLC" and line.strip():
            name, a, b, value = line.split()
            number = float(value[:-1]) * SCALE[value[-1]] if value[-1] in SCALE else float(value)
            assert number > 0.0, line
            parts.append((name[0], a, b, number))
    names = [n.split()[0] for n in text.splitlines() if n[:1] in "RLC" and n.strip()]
    assert len(names) == len(set(n.lower() for n in names))
    nodes = sorted({n for _, a, b, _ in parts for n in (a, b)} - {"0", "in"})
    index = {n: i for i, n in enumerate(nodes)}
    out = {n: np.zeros(len(freqs), dtype=complex) for n in nodes}
    for k, f in enumerate(freqs):
        s = 2j * np.pi * f
        m = np.zeros((len(nodes), len(nodes)), dtype=complex)
        rhs = np.zeros(len(nodes), dtype=complex)
        for kind, a, b, v in parts:
            y = {"R": 1.0 / v, "L": 1.0 / (s * v), "C": s * v}[kind]
            for p, q in ((a, b), (b, a)):
                if p in index:
                    m[index[p], index[p]] += y
                    if q in index:
                        m[index[p], index[q]] -= y
                    elif q == "in":
                        rhs[index[p]] += y
        for n, v in zip(nodes, np.linalg.solve(m, rhs)):
            out[n][k] = v
    return out


def _bus_impedance(project, path):
    v = _solve(export_spice_netlist(project, path).read_text(encoding="utf-8"))["bus"]
    w = 2.0 * np.pi * FREQS
    z_src = project.source_impedance_ohm + project.cable.resistance_ohm + 1j * w * project.cable.inductance_uh * 1e-6
    return z_src * v / (1.0 - v)


@pytest.mark.parametrize("name", list_iem_presets())
def test_netlist_matches_the_simulated_impedance(name, tmp_path):
    project = create_iem_preset(name)
    project.source_impedance_ohm = 2.0
    sim = simulate_project(project, FREQS)
    z_sim = sim.total_impedance_ohm * np.exp(1j * np.deg2rad(sim.total_impedance_phase_deg))
    ratio = _bus_impedance(project, tmp_path / "a.cir") / z_sim
    # Damped BAs are not exactly realizable: the simulation damps |Z| but keeps the undamped angle
    # (largest on the steep CI-22955 impedance peak: 3 degrees at 1.6 kHz).
    assert np.max(np.abs(20.0 * np.log10(np.abs(ratio)))) < 0.6
    assert np.max(np.abs(ratio - 1.0)) < 0.09


def test_netlist_includes_dd_cavity_and_damper_effects(tmp_path):
    project = create_default_project()
    project.source_impedance_ohm = 2.0
    project.channels[0].acoustic.dd_cavity.enabled = True
    project.channels[1].acoustic.damper_resistance_ohm = 3300.0
    sim = simulate_project(project, FREQS)
    z = np.abs(_bus_impedance(project, tmp_path / "a.cir"))
    assert np.max(np.abs(z / sim.total_impedance_ohm - 1.0)) < 0.05


def test_lumped_driver_keeps_its_own_values(tmp_path):
    project = create_default_project()
    driver = project.channels[0].driver
    driver.use_measured_fr = False
    driver.custom_z_path = None
    project.channels = project.channels[:1]
    text = export_spice_netlist(project, tmp_path / "a.cir").read_text(encoding="utf-8")
    assert "from its lumped parameters" in text
    assert f" {driver.dc_resistance_ohm:.6g}\n" in text and f" {driver.impedance_peak_ohm:.6g}\n" in text


def test_fit_recovers_a_known_passive_circuit():
    w = 2.0 * np.pi * FREQS
    z = 12.0 + 1j * w * 5e-4 + 40.0 / (1.0 + 1j * 4.0 * (FREQS / 900.0 - 900.0 / FREQS))
    fit = fit_passive_impedance(FREQS, z)
    assert fit.max_error < 0.02 and len(fit.sections) <= 2
    assert fit.r0_ohm >= 0.0 and fit.l0_h >= 0.0 and all(v > 0 for s in fit.sections for v in s)
