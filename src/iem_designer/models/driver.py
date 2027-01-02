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


DATA_STATUS_OFFICIAL = "official"
DATA_STATUS_PARTIAL = "partial"
DATA_STATUS_ESTIMATED = "estimated"
DATA_STATUS_LABELS = {
    DATA_STATUS_OFFICIAL: "公式値",
    DATA_STATUS_PARTIAL: "一部公式値・残りは推定値",
    DATA_STATUS_ESTIMATED: "推定値",
}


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
    spout_length_mm: Optional[float] = Field(
        default=None, gt=0.0, description="Sound nozzle length from the drawing [mm] (EST only; None = generic shape)"
    )
    transformer_size_mm: Optional[tuple[float, float, float]] = Field(
        default=None, description="Largest L x W x H of the separate step-up transformer [mm]; None = not known"
    )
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
    data_status: str = Field(
        default="",
        description="Where the built-in values come from: official / partial / estimated; empty = not recorded "
        "(own driver, or saved before this field existed)",
    )
    data_note: str = Field(default="", description="Which values are confirmed and which are not")
    data_url: str = Field(default="", description="Datasheet address for confirmed values")

    @property
    def data_status_label(self) -> str:
        """Short Japanese label for `data_status`, or an empty string when it is not recorded."""
        return DATA_STATUS_LABELS.get(self.data_status, "")

    @property
    def transformer_size_label(self) -> str:
        """Transformer size as text, or an empty string when it is not known."""
        size = self.transformer_size_mm
        return "×".join(f"{v:.2f}" for v in size) + " mm" if size else ""

    @property
    def needs_step_up_transformer(self) -> bool:
        """True for electrostatic tweeters, which a headphone output can only drive through a transformer.

        Piezo and MEMS parts share the EST type in the catalogue but are driven differently.
        """
        text = f"{self.id} {self.name}".lower()
        return self.driver_type == DriverType.EST and not any(k in text for k in ("piezo", "pzt", "mems"))
