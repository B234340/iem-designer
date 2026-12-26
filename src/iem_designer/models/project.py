"""Top-level IEM project and driver channel models."""

from pathlib import Path
from typing import Union

from pydantic import BaseModel, Field

from .acoustic import AcousticPath, CouplerSpec, EnvironmentSpec, SharedNozzleBore
from .crossover import CrossoverNetwork
from .driver import DriverSpec
from .shell import DriverPlacement, ShellTemplate


class CableSpec(BaseModel):
    """Headphone cable parasitic series resistance and inductance."""

    resistance_ohm: float = Field(default=0.25, ge=0.0, description="Total round-trip cable resistance [Ohm]")
    inductance_uh: float = Field(default=1.0, ge=0.0, description="Cable series inductance [uH]")


class DriverChannel(BaseModel):
    """Single acoustic/electrical channel inside an IEM design."""

    id: str = Field(..., description="Unique channel ID")
    label: str = Field(..., description="Display label for this channel")
    enabled: bool = Field(default=True, description="Include this channel in the total response")
    solo: bool = Field(default=False, description="Solo this channel when any channel is soloed")
    invert_polarity: bool = Field(default=False, description="Invert electrical polarity (180 deg phase flip)")
    gain_offset_db: float = Field(default=0.0, description="Manual gain trim [dB]")
    driver: DriverSpec
    crossover: CrossoverNetwork = Field(default_factory=CrossoverNetwork)
    acoustic: AcousticPath = Field(default_factory=AcousticPath)
    placement: DriverPlacement = Field(default_factory=DriverPlacement)


class IEMProject(BaseModel):
    """Complete serializable IEM design project."""

    name: str = Field(default="Untitled IEM", description="Project name")
    source_impedance_ohm: float = Field(default=1.0, ge=0.0, description="Amplifier output impedance Zout [Ohm]")
    target_curve_name: str = Field(default="Harman IE 2019v2", description="Reference target curve name")
    channels: list[DriverChannel] = Field(default_factory=list, description="Driver channels")
    shell: ShellTemplate = Field(default_factory=ShellTemplate, description="Reference 3D shell template")
    shared_nozzle: SharedNozzleBore = Field(
        default_factory=SharedNozzleBore, description="Shared exit nozzle for Y-merged channels"
    )
    coupler: CouplerSpec = Field(default_factory=CouplerSpec, description="Ear simulator / coupler termination")
    environment: EnvironmentSpec = Field(default_factory=EnvironmentSpec, description="Ambient air properties")
    cable: CableSpec = Field(default_factory=CableSpec, description="Cable parasitic resistance/inductance")
    drive_voltage_vrms: float = Field(default=1.0, gt=0.0, description="Input signal voltage [Vrms]")

    def save_json(self, path: Union[str, Path]) -> Path:
        """Save project as UTF-8 formatted JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return target

    @classmethod
    def load_json(cls, path: Union[str, Path]) -> "IEMProject":
        """Load project from UTF-8 JSON file."""
        target = Path(path)
        return cls.model_validate_json(target.read_text(encoding="utf-8"))
