"""Top-level IEM project and driver channel models."""

import json
import os
from pathlib import Path
from typing import Optional, Union

from pydantic import BaseModel, Field

from .acoustic import AcousticPath, CouplerSpec, EnvironmentSpec, SharedNozzleBore
from .crossover import CrossoverNetwork
from .driver import DriverSpec, DriverType
from .shell import DriverPlacement, HardwareKeepOuts, KeepOutBoxSpec, ShellTemplate


PROJECT_SCHEMA_VERSION = 2


class CableSpec(BaseModel):
    """Headphone cable parasitic series resistance and inductance."""

    resistance_ohm: float = Field(default=0.25, ge=0.0, description="Total round-trip cable resistance [Ohm]")
    inductance_uh: float = Field(default=1.0, ge=0.0, description="Cable series inductance [uH]")


_TRANSFORMER_SUFFIX = "::transformer"
_KEEPOUT_PCB_ID = "::keepout_pcb"
_KEEPOUT_SOCKET_ID = "::keepout_socket"


def _make_keepout_body(body_id: str, spec: KeepOutBoxSpec) -> DriverChannel:
    return DriverChannel(
        id=body_id,
        label=spec.label,
        enabled=True,
        driver=DriverSpec(
            id=body_id.lstrip(":"),
            name=spec.label,
            driver_type=DriverType.BCD,
            role="Keep-out",
            pkg_length_mm=spec.length_mm,
            pkg_width_mm=spec.width_mm,
            pkg_height_mm=spec.height_mm,
        ),
        placement=DriverPlacement(
            x_mm=spec.x_mm,
            y_mm=spec.y_mm,
            z_mm=spec.z_mm,
            rot_x_deg=spec.rot_x_deg,
            rot_y_deg=spec.rot_y_deg,
            yaw_deg=spec.yaw_deg,
        ),
    )


def keepout_bodies(project: "IEMProject") -> list["DriverChannel"]:
    """Enabled internal hardware keep-outs (PCB / detachable socket) as rigid 3D bodies."""
    ko = getattr(project, "hardware_keepouts", None)
    if ko is None:
        return []
    out: list[DriverChannel] = []
    if ko.pcb.enabled:
        out.append(_make_keepout_body(_KEEPOUT_PCB_ID, ko.pcb))
    if ko.socket.enabled:
        out.append(_make_keepout_body(_KEEPOUT_SOCKET_ID, ko.socket))
    return out


def _to_relative_posix(path_str: Optional[str], base_dir: Path) -> Optional[str]:
    if not path_str:
        return path_str
    p = Path(path_str)
    if not p.is_absolute():
        return path_str
    try:
        resolved = p.resolve()
        base_resolved = base_dir.resolve()
        if resolved.is_relative_to(base_resolved):
            return resolved.relative_to(base_resolved).as_posix()
        return path_str
    except ValueError:
        return path_str


def _resolve_from_base(path_str: Optional[str], base_dir: Path) -> Optional[str]:
    if not path_str:
        return path_str
    p = Path(path_str)
    if p.is_absolute():
        return path_str
    candidate = (base_dir / p).resolve()
    return str(candidate)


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

    schema_version: int = Field(default=PROJECT_SCHEMA_VERSION, ge=1, description="Project JSON schema version")
    name: str = Field(default="Untitled IEM", description="Project name")
    source_impedance_ohm: float = Field(default=1.0, ge=0.0, description="Amplifier output impedance Zout [Ohm]")
    target_curve_name: str = Field(default="Harman IE 2019v2", description="Reference target curve name")
    channels: list[DriverChannel] = Field(default_factory=list, description="Driver channels")
    shell: ShellTemplate = Field(default_factory=ShellTemplate, description="Reference 3D shell template")
    hardware_keepouts: HardwareKeepOuts = Field(
        default_factory=HardwareKeepOuts, description="3D keep-out envelopes for crossover PCB and connector socket"
    )
    shared_nozzle: SharedNozzleBore = Field(
        default_factory=SharedNozzleBore, description="Shared exit nozzle for Y-merged channels"
    )
    coupler: CouplerSpec = Field(default_factory=CouplerSpec, description="Ear simulator / coupler termination")
    environment: EnvironmentSpec = Field(default_factory=EnvironmentSpec, description="Ambient air properties")
    cable: CableSpec = Field(default_factory=CableSpec, description="Cable parasitic resistance/inductance")
    drive_voltage_vrms: float = Field(default=1.0, gt=0.0, description="Input signal voltage [Vrms]")

    def save_json(self, path: Union[str, Path]) -> Path:
        """Save project as UTF-8 formatted JSON with portable relative asset paths."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        out = self.model_copy(deep=True)
        out.schema_version = PROJECT_SCHEMA_VERSION
        base_dir = target.parent
        out.shell.source_path = _to_relative_posix(out.shell.source_path, base_dir)
        for ch in out.channels:
            ch.driver.custom_fr_path = _to_relative_posix(ch.driver.custom_fr_path, base_dir)
            ch.driver.custom_z_path = _to_relative_posix(ch.driver.custom_z_path, base_dir)
        target.write_text(out.model_dump_json(indent=2), encoding="utf-8")
        return target

    @classmethod
    def load_json(cls, path: Union[str, Path]) -> "IEMProject":
        """Load project from UTF-8 JSON file, migrating legacy schemas and resolving relative paths."""
        target = Path(path)
        raw = json.loads(target.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            ver = int(raw.get("schema_version", 1) or 1)
            if ver < PROJECT_SCHEMA_VERSION:
                raw["schema_version"] = PROJECT_SCHEMA_VERSION
        proj = cls.model_validate(raw)
        base_dir = target.parent
        proj.shell.source_path = _resolve_from_base(proj.shell.source_path, base_dir)
        for ch in proj.channels:
            ch.driver.custom_fr_path = _resolve_from_base(ch.driver.custom_fr_path, base_dir)
            ch.driver.custom_z_path = _resolve_from_base(ch.driver.custom_z_path, base_dir)
        return proj
