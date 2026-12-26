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
