"""Factory for default and classic IEM architecture preset projects (11 templates)."""

from pathlib import Path
from typing import Optional

from iem_designer.models import (
    AcousticPath,
    CrossoverNetwork,
    DriverChannel,
    DriverPlacement,
    IEMProject,
    ShellTemplate,
    TubeSegment,
)

from .dampers import get_damper_resistance
from .drivers import get_driver_preset


def default_shell_template_path() -> Optional[str]:
    """Return path to the bundled Fusion `IEM.step` template if present."""
    candidate = Path(__file__).resolve().parents[3] / "assets" / "templates" / "IEM.step"
    return str(candidate) if candidate.is_file() else None


def _base_shell() -> ShellTemplate:
    step_path = default_shell_template_path()
    return ShellTemplate(
        source_path=step_path,
        nozzle_length_mm=6.0,
        nozzle_inner_diameter_mm=4.25 if step_path else 3.0,
        nozzle_exit_mm=[3.78, 6.00, 18.23] if step_path else [10.0, 2.0, 8.0],
        notes="Bundled Fusion template shell (IEM.step: 本体 + フェイスプレート)."
        if step_path
        else "Fusion template shell placeholder — load an exported STEP/STL in the 3D Shell tab.",
    )


def _ch(
    ch_id: str,
    label: str,
    preset: str,
    gain_db: float,
    rs: float = 0.0,
    cs: float | None = None,
    ls: float | None = None,
    tube_len: float = 8.0,
    tube_id: float = 1.5,
    damper: str = "None",
    pos: tuple[float, float, float] = (3.0, 0.0, 2.0),
) -> DriverChannel:
    return DriverChannel(
        id=ch_id,
        label=label,
        gain_offset_db=gain_db,
        driver=get_driver_preset(preset),
        crossover=CrossoverNetwork(
            enabled=True,
            series_r_ohm=rs,
            series_c_uf=cs,
            series_l_mh=ls,
        ),
        acoustic=AcousticPath(
            tubes=[TubeSegment(length_mm=tube_len, inner_diameter_mm=tube_id)],
            damper_name=damper,
            damper_resistance_ohm=get_damper_resistance(damper),
            damper_position_ratio=0.5,
        ),
        placement=DriverPlacement(x_mm=pos[0], y_mm=pos[1], z_mm=pos[2]),
    )


IEM_PRESET_NAMES = [
    "3-Way Hybrid (1DD + 2BA)",
    "Classic 3-BA Reference (CI + ED + WBFK)",
    "4-BA Studio Monitor (HODVTEC + ED + TWFK)",
    "Tribrid Flagship (10mm Be DD + 2389 + EST65DA01)",
    "Sonion Warm 3-Way (38D1XJ + 26A005 + E50DT)",
    "Single 10mm LCP DD",
    "Single 14.2mm Planar",
    "Quadbrid Flagship (10mm DLC DD + GQ + EST65QB02 + BCD)",
    "Knowles Studio 4-Way (CI-30120 + GQ-30783 + SWFK-32625)",
    "Bellsing Value 3-BA (22955 + 29689 + 31736)",
    "Langzhisheng DIY 3-Way (HVDEC + EAGQ + FWEK)",
]


def list_iem_presets() -> list[str]:
    """Return available multi-driver IEM architecture template names."""
    return list(IEM_PRESET_NAMES)


def create_iem_preset(name: str) -> IEMProject:
    """Create one of the 11 built-in IEM architecture preset projects."""
    if name == "Classic 3-BA Reference (CI + ED + WBFK)":
        return IEMProject(
            name=name,
            source_impedance_ohm=1.0,
            target_curve_name="Harman IE 2019v2",
            shell=_base_shell(),
            channels=[
                _ch("ch_low", "Low (CI-22955)", "Knowles CI-22955 (Woofer BA)", -24.0, rs=15.0, ls=2.2, tube_len=11.0, tube_id=1.8, damper="Grey", pos=(12.2, 14.2, 4.8)),
                _ch("ch_mid", "Mid (ED-29689)", "Knowles ED-29689 (Mid/Full BA)", -18.0, rs=12.0, cs=6.8, ls=0.68, tube_len=10.0, tube_id=1.5, damper="Green", pos=(12.8, 8.4, 9.6)),
                _ch("ch_high", "High (WBFK-30095)", "Knowles WBFK-30095 (Tweeter BA)", -10.0, rs=4.7, cs=1.0, tube_len=7.0, tube_id=1.2, damper="White", pos=(5.8, 12.6, 10.6)),
            ],
        )
    if name == "4-BA Studio Monitor (HODVTEC + ED + TWFK)":
        return IEMProject(
            name=name,
            source_impedance_ohm=0.5,
            target_curve_name="Studio Neutral (Etymotic-like)",
            shell=_base_shell(),
            channels=[
                _ch("ch_sub", "Sub (HODVTEC)", "Knowles HODVTEC-31618 (Dual Woofer BA)", -35.0, rs=22.0, ls=3.3, tube_len=12.0, tube_id=2.0, damper="Grey", pos=(12.2, 14.6, 4.8)),
                _ch("ch_mid", "Mid (ED-29689)", "Knowles ED-29689 (Mid/Full BA)", -18.0, rs=15.0, cs=6.8, ls=0.82, tube_len=10.5, tube_id=1.5, damper="Red", pos=(12.6, 7.8, 9.6)),
                _ch("ch_high", "High (TWFK-30017)", "Knowles TWFK-30017 (Dual Mid/High BA)", -16.0, rs=8.2, cs=1.5, tube_len=7.5, tube_id=1.3, damper="White", pos=(5.8, 12.8, 10.8)),
            ],
        )
    if name == "Tribrid Flagship (10mm Be DD + 2389 + EST65DA01)":
        return IEMProject(
            name=name,
            source_impedance_ohm=0.8,
            target_curve_name="Harman IE 2019v2",
            shell=_base_shell(),
            channels=[
                _ch("ch_low", "Low (10mm Be DD)", "10mm Beryllium-Coated DD", 0.0, rs=0.0, ls=2.2, tube_len=8.5, tube_id=2.2, damper="Grey", pos=(11.8, 14.6, 4.6)),
                _ch("ch_mid", "Mid (Sonion 2389)", "Sonion 2389 (Mid/Full BA)", -17.0, rs=12.0, cs=6.8, ls=0.68, tube_len=10.0, tube_id=1.5, damper="Green", pos=(13.2, 7.6, 10.2)),
                _ch("ch_uhf", "UHF (EST65DA01)", "Sonion EST65DA01 (Electrostatic)", -2.0, rs=0.0, cs=0.47, tube_len=5.5, tube_id=1.5, damper="None", pos=(6.4, 13.4, 11.4)),
            ],
        )
    if name == "Sonion Warm 3-Way (38D1XJ + 26A005 + E50DT)":
        return IEMProject(
            name=name,
            source_impedance_ohm=1.0,
            target_curve_name="Warm Musical (U-Shape)",
            shell=_base_shell(),
            channels=[
                _ch("ch_low", "Low (38D1XJ)", "Sonion 38D1XJ (Dual Woofer BA)", -26.0, rs=12.0, ls=1.8, tube_len=11.0, tube_id=2.0, damper="Grey", pos=(12.2, 14.4, 4.8)),
                _ch("ch_mid", "Mid (26A005)", "Sonion 26A005 (Dual Mid BA)", -23.0, rs=15.0, cs=8.2, ls=0.82, tube_len=10.0, tube_id=1.5, damper="Green", pos=(12.8, 8.2, 9.6)),
                _ch("ch_high", "High (E50DT)", "Sonion E50DT0005 (Dual Tweeter BA)", -18.0, rs=6.8, cs=1.0, tube_len=7.0, tube_id=1.3, damper="White", pos=(5.8, 12.6, 10.6)),
            ],
        )
    if name == "Single 10mm LCP DD":
        return IEMProject(
            name=name,
            source_impedance_ohm=1.0,
            target_curve_name="Harman IE 2019v2",
            shell=_base_shell(),
            channels=[
                _ch("ch_full", "Full (10mm LCP DD)", "10mm LCP Dynamic (DD)", -6.0, rs=0.0, tube_len=6.5, tube_id=3.2, damper="Grey", pos=(10.5, 12.8, 6.5)),
            ],
        )
    if name == "Single 14.2mm Planar":
        return IEMProject(
            name=name,
            source_impedance_ohm=0.5,
            target_curve_name="IEF Neutral",
            shell=_base_shell(),
            channels=[
                _ch("ch_full", "Full (14.2mm Planar)", "Generic 14.2mm Planar", -3.0, rs=0.0, tube_len=6.0, tube_id=3.5, damper="None", pos=(10.8, 13.2, 6.8)),
            ],
        )
    if name == "Quadbrid Flagship (10mm DLC DD + GQ + EST65QB02 + BCD)":
        return IEMProject(
            name=name,
            source_impedance_ohm=0.8,
            target_curve_name="Harman IE 2019v2",
            shell=_base_shell(),
            channels=[
                _ch("ch_low", "Low (10mm DLC DD)", "10mm DLC Dynamic (DD)", 0.0, rs=0.0, ls=2.0, tube_len=8.5, tube_id=2.2, damper="Grey", pos=(11.8, 14.6, 4.4)),
                _ch("ch_mid", "Mid (GQ-30783)", "Knowles GQ-30783-000 (Dual 2-Way BA)", -22.0, rs=15.0, cs=6.8, ls=0.68, tube_len=9.5, tube_id=1.5, damper="Green", pos=(13.0, 8.2, 9.4)),
                _ch("ch_uhf", "UHF (EST65QB02)", "Sonion EST65QB02 (Quad Electrostatic)", -3.0, rs=0.0, cs=0.47, tube_len=5.5, tube_id=1.5, damper="None", pos=(6.4, 13.2, 11.2)),
                _ch("ch_bcd", "BCD (10mm Coil)", "10mm Magnetic Coil BCD (Low/Mid)", -8.0, rs=6.8, ls=1.2, tube_len=5.0, tube_id=1.8, damper="None", pos=(10.0, 10.2, 12.2)),
            ],
        )
    if name == "Knowles Studio 4-Way (CI-30120 + GQ-30783 + SWFK-32625)":
        return IEMProject(
            name=name,
            source_impedance_ohm=0.8,
            target_curve_name="Studio Neutral (Etymotic-like)",
            shell=_base_shell(),
            channels=[
                _ch("ch_low", "Low (CI-30120)", "Knowles CI-30120 (Woofer BA)", -26.0, rs=15.0, ls=2.4, tube_len=11.0, tube_id=1.8, damper="Grey", pos=(12.2, 14.2, 4.8)),
                _ch("ch_mid", "Mid (GQ-30783)", "Knowles GQ-30783-000 (Dual 2-Way BA)", -22.0, rs=12.0, cs=6.8, ls=0.68, tube_len=9.5, tube_id=1.5, damper="Green", pos=(12.8, 8.4, 9.6)),
                _ch("ch_high", "High (SWFK-32625)", "Knowles SWFK-32625 (Dual Tweeter BA)", -12.0, rs=6.8, cs=1.0, tube_len=7.0, tube_id=1.3, damper="White", pos=(5.8, 12.6, 10.6)),
            ],
        )
    if name == "Bellsing Value 3-BA (22955 + 29689 + 31736)":
        return IEMProject(
            name=name,
            source_impedance_ohm=1.0,
            target_curve_name="Harman IE 2019v2",
            shell=_base_shell(),
            channels=[
                _ch("ch_low", "Low (BS-22955)", "Bellsing 22955 (Woofer BA)", -24.0, rs=15.0, ls=2.2, tube_len=11.0, tube_id=1.8, damper="Grey", pos=(12.2, 14.2, 4.8)),
                _ch("ch_mid", "Mid (BS-29689)", "Bellsing 29689 (Mid/Full BA)", -18.0, rs=12.0, cs=6.8, ls=0.68, tube_len=10.0, tube_id=1.5, damper="Green", pos=(12.8, 8.4, 9.6)),
                _ch("ch_high", "High (BS-31736)", "Bellsing 31736 (Dual Tweeter BA)", -15.0, rs=6.8, cs=1.0, tube_len=7.0, tube_id=1.3, damper="White", pos=(5.8, 12.6, 10.6)),
            ],
        )
    if name == "Langzhisheng DIY 3-Way (HVDEC + EAGQ + FWEK)":
        return IEMProject(
            name=name,
            source_impedance_ohm=0.8,
            target_curve_name="Harman IE 2019v2",
            shell=_base_shell(),
            channels=[
                _ch("ch_low", "Low (LS HVDEC-31618)", "Langzhisheng LS HVDEC-31618 (Dual Woofer BA)", -33.0, rs=22.0, ls=3.3, tube_len=12.0, tube_id=2.0, damper="Grey", pos=(12.2, 14.6, 4.8)),
                _ch("ch_mid", "Mid (LS EAGQ-30783)", "Langzhisheng LS EAGQ-30783 (Dual 2-Way BA)", -22.0, rs=12.0, cs=6.8, ls=0.68, tube_len=9.5, tube_id=1.5, damper="Green", pos=(12.8, 8.4, 9.6)),
                _ch("ch_high", "High (LS FWEK-31718)", "Langzhisheng LS FWEK-31718 (Dual Tweeter BA)", -14.0, rs=6.8, cs=1.0, tube_len=7.0, tube_id=1.3, damper="White", pos=(5.8, 12.6, 10.6)),
            ],
        )

    # Default: 3-Way Hybrid (1DD + 2BA)
    return IEMProject(
        name="3-Way Hybrid (1DD + 2BA)",
        source_impedance_ohm=1.0,
        target_curve_name="Harman IE 2019v2",
        shell=_base_shell(),
        channels=[
            _ch("ch_low", "Low (10mm DD)", "Generic 10mm Dynamic (DD)", 0.0, rs=0.0, ls=1.8, tube_len=8.0, tube_id=2.0, damper="Grey", pos=(12.33, 14.81, 1.64)),
            _ch("ch_mid", "Mid (ED-29689)", "Knowles ED-29689 (Mid/Full BA)", -18.0, rs=12.0, cs=6.8, ls=0.68, tube_len=10.0, tube_id=1.5, damper="Green", pos=(11.29, 17.43, 7.37)),
            _ch("ch_high", "High (WBFK-30095)", "Knowles WBFK-30095 (Tweeter BA)", -12.0, rs=4.7, cs=1.0, tube_len=7.0, tube_id=1.2, damper="White", pos=(14.40, 10.89, 8.52)),
        ],
    )


def create_default_project() -> IEMProject:
    """Create the starter 3-Way Hybrid (1DD + 2BA) IEM project."""
    return create_iem_preset("3-Way Hybrid (1DD + 2BA)")
