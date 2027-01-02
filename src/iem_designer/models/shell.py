"""3D shell template and driver placement metadata models."""

from typing import Optional

from pydantic import BaseModel, Field


class DriverPlacement(BaseModel):
    """3D center coordinates and 3-axis Euler rotation for a driver inside an IEM shell."""

    x_mm: float = Field(default=0.0, description="Driver center X coordinate [mm]")
    y_mm: float = Field(default=0.0, description="Driver center Y coordinate [mm]")
    z_mm: float = Field(default=0.0, description="Driver center Z coordinate [mm]")
    rot_x_deg: float = Field(default=0.0, description="Driver rotation around X axis [deg]")
    rot_y_deg: float = Field(default=0.0, description="Driver rotation around Y axis [deg]")
    yaw_deg: float = Field(default=0.0, description="Driver rotation around Z axis [deg]")
    adjacent_group: str = Field(default="", description="Shared adjacency cluster name (empty = independent)")
    adjacent_mode: str = Field(default="side", description="Adjacency layout mode: 'side' or 'stack'")
    adjacent_gap_mm: float = Field(default=0.15, ge=0.0, description="Gap between adjacent drivers [mm]")
    adjacent_order: int = Field(default=0, ge=0, description="Order inside the adjacency cluster (0 = anchor)")


class ShellTemplate(BaseModel):
    """Reference CAD shell template (e.g. exported from Autodesk Fusion as STEP/STL)."""

    source_path: Optional[str] = Field(default=None, description="Path to source STEP/STL shell file")
    nozzle_length_mm: float = Field(default=6.0, gt=0.0, description="Nozzle length [mm]")
    nozzle_inner_diameter_mm: float = Field(default=3.0, gt=0.0, description="Nozzle inner diameter [mm]")
    nozzle_exit_mm: list[float] = Field(
        default_factory=lambda: [0.0, 0.0, 0.0],
        description="Nozzle acoustic exit center [x, y, z] in mm",
    )
    nozzle_normal_mm: list[float] = Field(
        default_factory=lambda: [-0.196, 0.0008, 0.9806],
        description="Unit normal vector [nx, ny, nz] of the sound-bore output plane",
    )
    notes: str = Field(default="", description="Design notes for shell layout and nozzle routing")


class KeepOutBoxSpec(BaseModel):
    """Fixed 3D keep-out reservation box for internal non-driver hardware (PCB, connector socket)."""

    enabled: bool = Field(default=False, description="Include this keep-out in 3D layout, checks, and cavity volume")
    label: str = Field(default="Keep-out", description="Display label")
    length_mm: float = Field(default=6.0, gt=0.0, description="Box length (local X) [mm]")
    width_mm: float = Field(default=4.0, gt=0.0, description="Box width (local Y) [mm]")
    height_mm: float = Field(default=2.0, gt=0.0, description="Box height (local Z) [mm]")
    x_mm: float = Field(default=0.0, description="Center X [mm]")
    y_mm: float = Field(default=0.0, description="Center Y [mm]")
    z_mm: float = Field(default=0.0, description="Center Z [mm]")
    rot_x_deg: float = Field(default=0.0, description="Rotation around X [deg]")
    rot_y_deg: float = Field(default=0.0, description="Rotation around Y [deg]")
    yaw_deg: float = Field(default=0.0, description="Rotation around Z [deg]")


class HardwareKeepOuts(BaseModel):
    """Internal mechanical keep-outs for crossover PCB and detachable cable socket."""

    socket_type: str = Field(default="2pin_078", description="Socket preset: '2pin_078' or 'mmcx'")
    pcb: KeepOutBoxSpec = Field(
        default_factory=lambda: KeepOutBoxSpec(
            enabled=False,
            label="Crossover PCB",
            length_mm=7.0,
            width_mm=5.0,
            height_mm=1.8,
            x_mm=0.0,
            y_mm=3.5,
            z_mm=-6.0,
        )
    )
    socket: KeepOutBoxSpec = Field(
        default_factory=lambda: KeepOutBoxSpec(
            enabled=False,
            label="2-Pin 0.78mm Socket",
            length_mm=5.2,
            width_mm=3.8,
            height_mm=3.2,
            x_mm=0.0,
            y_mm=-4.5,
            z_mm=-7.5,
        )
    )

    def apply_socket_preset(self, socket_type: str) -> None:
        """Apply standard envelope dimensions for 2-Pin 0.78mm or MMCX sockets."""
        kind = socket_type.lower().strip()
        if kind == "mmcx":
            self.socket_type = "mmcx"
            self.socket.label = "MMCX Socket"
            self.socket.length_mm = 4.6
            self.socket.width_mm = 4.6
            self.socket.height_mm = 3.8
        else:
            self.socket_type = "2pin_078"
            self.socket.label = "2-Pin 0.78mm Socket"
            self.socket.length_mm = 5.2
            self.socket.width_mm = 3.8
            self.socket.height_mm = 3.2
