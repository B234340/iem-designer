"""Passive crossover network data model."""

from typing import Optional

from pydantic import BaseModel, Field


class TransformerElecSpec(BaseModel):
    """Equivalent electrical model for an electrostatic (EST) step-up transformer."""

    enabled: bool = Field(default=False, description="Enable step-up transformer electrical transfer model")
    turns_ratio: float = Field(default=10.0, gt=0.1, description="Secondary-to-primary turns ratio N")
    primary_dcr_ohm: float = Field(default=2.0, ge=0.0, description="Primary winding DC resistance [Ohm]")
    magnetizing_l_mh: float = Field(default=12.0, gt=0.0, description="Primary magnetizing inductance Lm [mH]")
    leakage_l_mh: float = Field(default=0.08, ge=0.0, description="Primary leakage inductance Lk [mH]")
    max_input_vrms: float = Field(default=0.9, gt=0.0, description="Rated peak/maximum input voltage [Vrms]")


class CrossoverNetwork(BaseModel):
    """Series/shunt passive RLC ladder crossover network for one driver channel."""

    enabled: bool = Field(default=True, description="Enable crossover network (False bypasses directly)")
    series_r_ohm: float = Field(default=0.0, ge=0.0, description="Series resistance Rs [Ohm]")
    series_r_bypass_c_uf: Optional[float] = Field(
        default=None, gt=0.0, description="Bypass capacitance Cb in parallel with Rs [uF]"
    )
    series_c_uf: Optional[float] = Field(default=None, gt=0.0, description="Series capacitance Cs [uF]")
    series_l_mh: Optional[float] = Field(default=None, gt=0.0, description="Series inductance Ls [mH]")
    series_l_dcr_ohm: float = Field(default=0.0, ge=0.0, description="Series inductor DCR [Ohm]")
    shunt_r_ohm: Optional[float] = Field(default=None, gt=0.0, description="Shunt resistance Rp [Ohm]")
    shunt_c_uf: Optional[float] = Field(default=None, gt=0.0, description="Shunt capacitance Cp [uF]")
    shunt_l_mh: Optional[float] = Field(default=None, gt=0.0, description="Shunt inductance Lp [mH]")
    shunt_l_dcr_ohm: float = Field(default=0.0, ge=0.0, description="Shunt inductor DCR [Ohm]")
    # Optional 2nd ladder stage (for 3rd/4th-order crossovers)
    stage2_series_c_uf: Optional[float] = Field(default=None, gt=0.0, description="Stage-2 series capacitance Cs2 [uF]")
    stage2_series_l_mh: Optional[float] = Field(default=None, gt=0.0, description="Stage-2 series inductance Ls2 [mH]")
    stage2_series_l_dcr_ohm: float = Field(default=0.0, ge=0.0, description="Stage-2 series inductor DCR [Ohm]")
    stage2_shunt_c_uf: Optional[float] = Field(default=None, gt=0.0, description="Stage-2 shunt capacitance Cp2 [uF]")
    stage2_shunt_l_mh: Optional[float] = Field(default=None, gt=0.0, description="Stage-2 shunt inductance Lp2 [mH]")
    stage2_shunt_l_dcr_ohm: float = Field(default=0.0, ge=0.0, description="Stage-2 shunt inductor DCR [Ohm]")
    zobel_r_ohm: Optional[float] = Field(default=None, gt=0.0, description="Zobel branch series resistance Rz [Ohm]")
    zobel_c_uf: Optional[float] = Field(default=None, gt=0.0, description="Zobel branch series capacitance Cz [uF]")
    notch_r_ohm: Optional[float] = Field(default=None, gt=0.0, description="Shunt RLC notch resistance Rn [Ohm]")
    notch_l_mh: Optional[float] = Field(default=None, gt=0.0, description="Shunt RLC notch inductance Ln [mH]")
    notch_l_dcr_ohm: float = Field(default=0.0, ge=0.0, description="Notch inductor DCR [Ohm]")
    notch_c_uf: Optional[float] = Field(default=None, gt=0.0, description="Shunt RLC notch capacitance Cn [uF]")
    transformer: TransformerElecSpec = Field(
        default_factory=TransformerElecSpec, description="Optional EST step-up transformer electrical model"
    )
