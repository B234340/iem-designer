"""Driver specification data model."""

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class DriverType(str, Enum):
    """Transducer technology type."""

    BA = "BA"
    DD = "DD"
    PLANAR = "PLANAR"
    EST = "EST"
    BCD = "BCD"


class DriverSpec(BaseModel):
    """Electromechanical and acoustic specification for an IEM driver."""

    id: str = Field(..., description="Unique identifier for the driver preset or instance")
    name: str = Field(..., description="Human-readable driver name")
    driver_type: DriverType = Field(default=DriverType.BA, description="Driver transducer type")
    manufacturer: str = Field(default="Generic", description="Driver manufacturer (e.g. Knowles, Sonion, Bellsing)")
    role: str = Field(default="Full", description="Primary band role: Woofer, Mid, Tweeter, Full, Super-Tweeter")
    sensitivity_db_spl_at_1v: float = Field(
        default=110.0, description="Sensitivity in dB SPL @ 1 Vrms (IEC 711 coupled)"
    )
    dc_resistance_ohm: float = Field(default=20.0, gt=0.0, description="DC resistance Re [Ohm]")
    inductance_mh: float = Field(default=1.0, ge=0.0, description="Voice coil inductance Le [mH]")
    resonance_hz: float = Field(default=2500.0, gt=0.0, description="Primary resonance frequency [Hz]")
    q_factor: float = Field(default=3.0, gt=0.0, description="Resonance quality factor Q")
    impedance_peak_ohm: float = Field(
        default=40.0, ge=0.0, description="Additional impedance peak height at resonance [Ohm]"
    )
    low_cutoff_hz: float = Field(default=20.0, gt=0.0, description="Low-frequency roll-off (-3 dB) [Hz]")
    high_cutoff_hz: float = Field(default=16000.0, gt=0.0, description="High-frequency roll-off (-3 dB) [Hz]")
    custom_fr_path: Optional[str] = Field(default=None, description="Optional path to measured FR file")
    custom_z_path: Optional[str] = Field(default=None, description="Optional path to measured impedance file")
    pkg_length_mm: float = Field(default=6.5, gt=0.0, description="Package length [mm] for 3D layout checks")
    pkg_width_mm: float = Field(default=4.3, gt=0.0, description="Package width [mm] for 3D layout checks")
    pkg_height_mm: float = Field(default=3.0, gt=0.0, description="Package height [mm] for 3D layout checks")
    use_measured_fr: bool = Field(
        default=True, description="Prefer built-in datasheet/measured FR & Z tables over analytic model"
    )
    fr_source: str = Field(
        default="Analytic Model", description="Source label for the built-in FR/Z curve data"
    )
    fr_points: list[tuple[float, float]] = Field(
        default_factory=list, description="Built-in (freq_hz, spl_db_at_1v) anchor points (IEC 711 reference)"
    )
    z_points: list[tuple[float, float]] = Field(
        default_factory=list, description="Built-in (freq_hz, impedance_ohm) anchor points"
    )
