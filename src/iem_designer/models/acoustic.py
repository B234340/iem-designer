"""Acoustic tube, damper, vent (Helmholtz), coupler, environment, and shared nozzle models."""

from pydantic import BaseModel, Field


class TubeSegment(BaseModel):
    """Cylindrical acoustic sound tube segment."""

    length_mm: float = Field(default=10.0, gt=0.0, description="Tube length [mm]")
    inner_diameter_mm: float = Field(default=1.5, gt=0.0, description="Tube inner diameter [mm]")


class VentSpec(BaseModel):
    """Front/back acoustic vent and cavity Helmholtz resonator specification."""

    enabled: bool = Field(default=False, description="Enable vent/Helmholtz model on this channel")
    vent_type: str = Field(default="front", description="Vent placement: 'front' (leak) or 'back' (bass port)")
    vent_diameter_mm: float = Field(default=0.5, gt=0.0, description="Vent orifice diameter [mm]")
    vent_length_mm: float = Field(default=1.5, gt=0.0, description="Vent tube/wall length [mm]")
    cavity_volume_mm3: float = Field(default=120.0, gt=0.0, description="Coupled cavity volume [mm^3]")
    damping_ohm: float = Field(default=300.0, ge=0.0, description="Vent mesh resistance (Knowles acoustic Ohm)")


class HelmholtzNotchSpec(BaseModel):
    """Side-branch acoustic Helmholtz resonator notch trap along a sound bore."""

    enabled: bool = Field(default=False, description="Enable acoustic Helmholtz notch on this channel")
    neck_diameter_mm: float = Field(default=0.8, gt=0.0, description="Neck orifice diameter [mm]")
    neck_length_mm: float = Field(default=1.5, gt=0.0, description="Neck tube length [mm]")
    cavity_volume_mm3: float = Field(default=12.0, gt=0.0, description="Resonator cavity volume [mm^3]")
    position_ratio: float = Field(default=0.5, ge=0.0, le=1.0, description="Normalized position along sound bore")
    damping_ohm: float = Field(default=120.0, ge=0.0, description="Neck mesh damping (Knowles acoustic Ohm)")


class SharedNozzleBore(BaseModel):
    """Shared exit nozzle / Y-merge tube fed by drivers assigned to a merge group."""

    enabled: bool = Field(default=False, description="Enable shared Y-merge exit nozzle model")
    length_mm: float = Field(default=5.0, gt=0.0, description="Shared exit nozzle length [mm]")
    inner_diameter_mm: float = Field(default=3.2, gt=0.0, description="Shared exit nozzle inner diameter [mm]")
    damper_resistance_ohm: float = Field(
        default=0.0, ge=0.0, description="Optional shared exit damper (Knowles acoustic Ohm)"
    )


class CouplerSpec(BaseModel):
    """Ear simulator / coupler termination and eartip fit conditions."""

    coupler_type: str = Field(
        default="iec711_std",
        description="Coupler model: 'iec711_std', 'iec711_shallow', 'iec711_deep', 'bk5128', 'simple'",
    )
    insertion_depth_mm: float = Field(
        default=11.0,
        ge=4.0,
        le=22.0,
        description="Residual ear-canal length from nozzle tip to microphone/eardrum [mm]",
    )
    seal_leak_ratio: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Eartip acoustic seal leak (0.0 = perfect seal, 1.0 = severe leak)",
    )


class EnvironmentSpec(BaseModel):
    """Ambient air properties affecting speed of sound, density, and viscosity."""

    temperature_c: float = Field(
        default=23.0, ge=-10.0, le=50.0, description="Air temperature [°C] (23°C room / 35°C in-ear)"
    )
    pressure_kpa: float = Field(
        default=101.325, ge=70.0, le=120.0, description="Barometric pressure [kPa]"
    )


class AcousticPath(BaseModel):
    """Sound bore path, optional damper, vent, and merge group for one driver channel."""

    tubes: list[TubeSegment] = Field(default_factory=list, description="Ordered tube segments from driver to nozzle")
    damper_name: str = Field(default="None", description="Knowles damper color name or Custom")
    damper_resistance_ohm: float = Field(
        default=0.0,
        ge=0.0,
        description="Acoustic resistance [Knowles acoustic Ohm catalog rating]",
    )
    damper_position_ratio: float = Field(
        default=0.5, ge=0.0, le=1.0, description="Normalized damper position along total tube length"
    )
    vent: VentSpec = Field(default_factory=VentSpec, description="Optional front/back vent resonator")
    helmholtz_notch: HelmholtzNotchSpec = Field(
        default_factory=HelmholtzNotchSpec, description="Optional side-branch Helmholtz acoustic notch"
    )
    merge_group: str = Field(default="Direct", description="Bore merge routing: 'Direct', 'Merge A', or 'Merge B'")
