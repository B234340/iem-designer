"""Exporters for SPICE netlists (.cir), BOM (.csv), and REW-compatible FR/Z (.txt)."""

import csv
import re
from pathlib import Path
from typing import Union

import numpy as np

from iem_designer.models.project import IEMProject

from .synthesizer import SimulationResult


def _safe_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", name).strip("_")
    return cleaned or "ch"


def export_spice_netlist(project: IEMProject, output_path: Union[str, Path]) -> Path:
    """Export an Ngspice/LTspice-compatible `.cir` netlist for the IEM crossover."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        f"* IEM Designer SPICE Netlist — {project.name}",
        ".title " + project.name,
        "V1 in 0 AC 1",
    ]
    node_src = "in"
    r_out = max(float(project.source_impedance_ohm), 1e-6)
    has_cab_r = float(project.cable.resistance_ohm) > 0.0
    has_cab_l = float(project.cable.inductance_uh) > 0.0
    if has_cab_r or has_cab_l:
        lines.append(f"Rout {node_src} n_src {r_out:.6g}")
        node_src = "n_src"
        if has_cab_r:
            next_n = "n_cab" if has_cab_l else "bus"
            lines.append(f"Rcab {node_src} {next_n} {float(project.cable.resistance_ohm):.6g}")
            node_src = next_n
        if has_cab_l:
            lines.append(f"Lcab {node_src} bus {float(project.cable.inductance_uh):.6g}u")
    else:
        lines.append(f"Rout {node_src} bus {r_out:.6g}")
    lines.append("")

    for idx, ch in enumerate(project.channels, start=1):
        if not ch.enabled:
            continue
        tag = f"C{idx}_{_safe_name(ch.id)}"
        xo = ch.crossover
        drv = ch.driver
        pol_str = "[-] Inverted" if ch.invert_polarity else "[+] Normal"
        lines.append(f"* Channel {idx}: {ch.label} ({drv.name}) | Polarity: {pol_str}")

        # Series chain: bus -> ... -> node_drv
        node_cur = "bus"
        node_drv = f"n_{tag}_drv"
        series_parts: list[tuple[str, str]] = []
        if xo.enabled:
            if xo.series_r_ohm > 0:
                series_parts.append((f"Rs_{tag}", f"{xo.series_r_ohm:.6g}"))
            if xo.series_l_mh is not None and xo.series_l_mh > 0:
                series_parts.append((f"Ls_{tag}", f"{xo.series_l_mh:.6g}m"))
            if xo.series_c_uf is not None and xo.series_c_uf > 0:
                series_parts.append((f"Cs_{tag}", f"{xo.series_c_uf:.6g}u"))

        if not series_parts:
            lines.append(f"Rwire_{tag} {node_cur} {node_drv} 1e-6")
        else:
            for p_i, (name, val) in enumerate(series_parts):
                next_node = node_drv if p_i == len(series_parts) - 1 else f"n_{tag}_s{p_i + 1}"
                lines.append(f"{name} {node_cur} {next_node} {val}")
                node_cur = next_node

        # Shunt elements across driver
        if xo.enabled:
            if xo.shunt_r_ohm is not None and xo.shunt_r_ohm > 0:
                lines.append(f"Rp_{tag} {node_drv} 0 {xo.shunt_r_ohm:.6g}")
            if xo.shunt_c_uf is not None and xo.shunt_c_uf > 0:
                lines.append(f"Cp_{tag} {node_drv} 0 {xo.shunt_c_uf:.6g}u")
            if xo.shunt_l_mh is not None and xo.shunt_l_mh > 0:
                lines.append(f"Lp_{tag} {node_drv} 0 {xo.shunt_l_mh:.6g}m")
            if xo.zobel_r_ohm and xo.zobel_c_uf:
                lines.append(f"Rz_{tag} {node_drv} n_{tag}_z {xo.zobel_r_ohm:.6g}")
                lines.append(f"Cz_{tag} n_{tag}_z 0 {xo.zobel_c_uf:.6g}u")
            if xo.notch_l_mh and xo.notch_c_uf:
                r_n = xo.notch_r_ohm if xo.notch_r_ohm and xo.notch_r_ohm > 0 else 1e-3
                lines.append(f"Rn_{tag} {node_drv} n_{tag}_n1 {r_n:.6g}")
                lines.append(f"Ln_{tag} n_{tag}_n1 n_{tag}_n2 {xo.notch_l_mh:.6g}m")
                lines.append(f"Cn_{tag} n_{tag}_n2 0 {xo.notch_c_uf:.6g}u")

        # Driver equivalent electrical model: Rdc + Le + parallel RLC resonance tank
        n_re = f"n_{tag}_re"
        n_le = f"n_{tag}_le"
        lines.append(f"Rdc_{tag} {node_drv} {n_re} {drv.dc_resistance_ohm:.6g}")
        if drv.inductance_mh > 0:
            lines.append(f"Le_{tag} {n_re} {n_le} {drv.inductance_mh:.6g}m")
        else:
            n_le = n_re

        if drv.impedance_peak_ohm > 0 and drv.resonance_hz > 0 and drv.q_factor > 0:
            w0 = 2.0 * np.pi * drv.resonance_hz
            r_p = drv.impedance_peak_ohm
            l_p = r_p / (w0 * drv.q_factor)
            c_p = drv.q_factor / (w0 * r_p)
            lines.append(f"Rres_{tag} {n_le} 0 {r_p:.6g}")
            lines.append(f"Lres_{tag} {n_le} 0 {l_p * 1e3:.6g}m")
            lines.append(f"Cres_{tag} {n_le} 0 {c_p * 1e6:.6g}u")
        else:
            lines.append(f"Rgnd_{tag} {n_le} 0 1e-6")
        lines.append("")

    lines.append(".ac dec 100 20 20k")
    lines.append(".end")
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def export_bom_csv(project: IEMProject, output_path: Union[str, Path]) -> Path:
    """Export bill of materials (drivers, crossover RLC, dampers, tubes) as UTF-8 CSV."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    rows: list[tuple[str, str, str, str, str]] = []
    for ch in project.channels:
        if not ch.enabled:
            continue
        pol_note = "Inverted" if ch.invert_polarity else "Normal"
        rows.append((ch.label, "Driver", ch.driver.name, "1", f"Type={ch.driver.driver_type.value}; Polarity={pol_note}"))
        xo = ch.crossover
        if xo.enabled:
            if xo.series_r_ohm > 0:
                rows.append((ch.label, "Resistor (Rs)", f"{xo.series_r_ohm:.3g} Ohm", "1", "Series"))
            if xo.series_c_uf:
                rows.append((ch.label, "Capacitor (Cs)", f"{xo.series_c_uf:.3g} uF", "1", "Series"))
            if xo.series_l_mh:
                rows.append((ch.label, "Inductor (Ls)", f"{xo.series_l_mh:.3g} mH", "1", "Series"))
            if xo.shunt_r_ohm:
                rows.append((ch.label, "Resistor (Rp)", f"{xo.shunt_r_ohm:.3g} Ohm", "1", "Shunt"))
            if xo.shunt_c_uf:
                rows.append((ch.label, "Capacitor (Cp)", f"{xo.shunt_c_uf:.3g} uF", "1", "Shunt"))
            if xo.shunt_l_mh:
                rows.append((ch.label, "Inductor (Lp)", f"{xo.shunt_l_mh:.3g} mH", "1", "Shunt"))
            if xo.zobel_r_ohm and xo.zobel_c_uf:
                rows.append((ch.label, "Zobel R (Rz)", f"{xo.zobel_r_ohm:.3g} Ohm", "1", "Zobel"))
                rows.append((ch.label, "Zobel C (Cz)", f"{xo.zobel_c_uf:.3g} uF", "1", "Zobel"))
            if xo.notch_l_mh and xo.notch_c_uf:
                if xo.notch_r_ohm:
                    rows.append((ch.label, "Notch R (Rn)", f"{xo.notch_r_ohm:.3g} Ohm", "1", "Notch"))
                rows.append((ch.label, "Notch L (Ln)", f"{xo.notch_l_mh:.3g} mH", "1", "Notch"))
                rows.append((ch.label, "Notch C (Cn)", f"{xo.notch_c_uf:.3g} uF", "1", "Notch"))

        if ch.acoustic.damper_resistance_ohm > 0:
            rows.append((
                ch.label,
                "Acoustic Damper",
                f"{ch.acoustic.damper_name} ({ch.acoustic.damper_resistance_ohm:.0f} acoustic Ohm)",
                "1",
                f"Pos={ch.acoustic.damper_position_ratio:.2f}",
            ))
        for t_i, seg in enumerate(ch.acoustic.tubes, start=1):
            rows.append((
                ch.label,
                f"Sound Tube #{t_i}",
                f"ID {seg.inner_diameter_mm:.2f} mm x {seg.length_mm:.1f} mm",
                "1",
                "Acoustic bore",
            ))
        hn = ch.acoustic.helmholtz_notch
        if hn.enabled:
            rows.append((
                ch.label,
                "Helmholtz Notch",
                f"Neck Ø{hn.neck_diameter_mm:.2f}×{hn.neck_length_mm:.2f} mm, Vol {hn.cavity_volume_mm3:.1f} mm³",
                "1",
                f"Pos={hn.position_ratio:.2f}; Damp={hn.damping_ohm:.0f} Ωa",
            ))
        vt = ch.acoustic.vent
        if vt.enabled:
            rows.append((
                ch.label,
                f"Vent ({vt.vent_type})",
                f"Ø{vt.vent_diameter_mm:.2f}×{vt.vent_length_mm:.2f} mm, Vol {vt.cavity_volume_mm3:.0f} mm³",
                "1",
                f"Damp={vt.damping_ohm:.0f} Ωa",
            ))
        dc = ch.acoustic.dd_cavity
        if dc.enabled:
            bv_s = f"Ø{dc.back_vent_diameter_mm:.2f}×{dc.back_vent_length_mm:.1f}mm ({dc.back_vent_damping_ohm:.0f}Ωa)" if dc.back_vent_enabled else "Sealed"
            fv_s = f"Ø{dc.front_vent_diameter_mm:.2f}×{dc.front_vent_length_mm:.1f}mm ({dc.front_vent_damping_ohm:.0f}Ωa)" if dc.front_vent_enabled else "Sealed"
            rows.append((
                ch.label,
                "DD Cavity",
                f"Back {dc.back_volume_mm3:.0f}mm³ [{bv_s}] / Front {dc.front_volume_mm3:.0f}mm³ [{fv_s}]",
                "1",
                f"Paper={dc.rear_tuning_paper_ohm:.0f} Ωa; Absorber={dc.absorber_fill_ratio*100:.0f}%",
            ))

    if project.shared_nozzle.enabled:
        sn = project.shared_nozzle
        rows.append((
            "Shared",
            "Shared Nozzle Bore",
            f"ID {sn.inner_diameter_mm:.2f} mm x {sn.length_mm:.1f} mm",
            "1",
            "Merged exit",
        ))
        if sn.damper_resistance_ohm > 0:
            rows.append((
                "Shared",
                "Shared Nozzle Damper",
                f"{sn.damper_resistance_ohm:.0f} acoustic Ohm",
                "1",
                "Merged exit",
            ))

    with target.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.writer(fh)
        writer.writerow(["Channel", "Category", "Value / Part", "Qty", "Notes"])
        writer.writerows(rows)
    return target


def export_simulation_fr_txt(result: SimulationResult, output_path: Union[str, Path]) -> Path:
    """Export simulated FR/Phase/Impedance in REW-compatible tab-delimited format."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "* IEM Designer Simulated Frequency Response",
        "* Freq(Hz)\tSPL(dB)\tPhase(deg)\tImpedance(Ohm)\tZPhase(deg)",
    ]
    for f, spl, ph, z, zph in zip(
        result.freqs,
        result.total_spl_db,
        result.total_phase_deg,
        result.total_impedance_ohm,
        result.total_impedance_phase_deg,
    ):
        lines.append(f"{f:.3f}\t{spl:.3f}\t{ph:.2f}\t{z:.3f}\t{zph:.2f}")
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target
