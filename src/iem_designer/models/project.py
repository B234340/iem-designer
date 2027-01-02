"""Top-level IEM project and driver channel models."""

from pathlib import Path
from typing import Optional, Union

from pydantic import BaseModel, Field

from .acoustic import AcousticPath, CouplerSpec, EnvironmentSpec, SharedNozzleBore
from .crossover import CrossoverNetwork
from .driver import DriverSpec, DriverType
from .shell import DriverPlacement, ShellTemplate


class CableSpec(BaseModel):
    """Headphone cable parasitic series resistance and inductance."""

    resistance_ohm: float = Field(default=0.25, ge=0.0, description="Total round-trip cable resistance [Ohm]")
    inductance_uh: float = Field(default=1.0, ge=0.0, description="Cable series inductance [uH]")


_TRANSFORMER_SUFFIX = "::transformer"


def with_transformers(channels: list["DriverChannel"]) -> list["DriverChannel"]:
    """All bodies that take up room in the shell: the channels, in order, then their transformers."""
    return [*channels, *(body for ch in channels if (body := ch.transformer_body()) is not None)]


def transformer_owner_id(body_id: str) -> str:
    """Channel id for a body id: the owner for a transformer, the id itself for a driver."""
    return body_id.removesuffix(_TRANSFORMER_SUFFIX)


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
    transformer_placement: Optional[DriverPlacement] = Field(
        default=None, description="Pose of the separate step-up transformer (electrostatic tweeters only)"
    )

    @property
    def is_transformer(self) -> bool:
        """True for the stand-in channel returned by `transformer_body`."""
        return self.id.endswith(_TRANSFORMER_SUFFIX)

    def transformer_body(self) -> Optional["DriverChannel"]:
        """The step-up transformer as a silent box for the 3D layout, or None if there is none of known size.

        The box has no sound outlet, which the layout code expresses as the BCD type. Its `placement` is this
        channel's own `transformer_placement`, so moving the box moves the transformer. Without a pose yet,
        it starts directly above the tweeter.
        """
        size = self.driver.transformer_size_mm
        if size is None or not self.driver.needs_step_up_transformer:
            return None
        if self.transformer_placement is None:
            p = self.placement
            lift = 0.5 * (self.driver.pkg_height_mm + size[2]) + 0.6
            self.transformer_placement = DriverPlacement(x_mm=p.x_mm, y_mm=p.y_mm, z_mm=round(p.z_mm + lift, 2))
        return DriverChannel(
            id=self.id + _TRANSFORMER_SUFFIX,
            label=f"{self.label} トランス",
            enabled=self.enabled,
            driver=DriverSpec(
                id="step_up_transformer",
                name="Step-up transformer",
                driver_type=DriverType.BCD,
                role="Transformer",
                pkg_length_mm=size[0],
                pkg_width_mm=size[1],
                pkg_height_mm=size[2],
            ),
            placement=self.transformer_placement,
        )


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
