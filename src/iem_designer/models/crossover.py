"""Passive crossover network data model."""

from typing import Optional

from pydantic import BaseModel, Field


class CrossoverNetwork(BaseModel):
    """Series/shunt passive RLC ladder crossover network for one driver channel."""

    enabled: bool = Field(default=True, description="Enable crossover network (False bypasses directly)")
    series_r_ohm: float = Field(default=0.0, ge=0.0, description="Series resistance Rs [Ohm]")
    series_c_uf: Optional[float] = Field(default=None, gt=0.0, description="Series capacitance Cs [uF]")
    series_l_mh: Optional[float] = Field(default=None, gt=0.0, description="Series inductance Ls [mH]")
    shunt_r_ohm: Optional[float] = Field(default=None, gt=0.0, description="Shunt resistance Rp [Ohm]")
    shunt_c_uf: Optional[float] = Field(default=None, gt=0.0, description="Shunt capacitance Cp [uF]")
    shunt_l_mh: Optional[float] = Field(default=None, gt=0.0, description="Shunt inductance Lp [mH]")
    zobel_r_ohm: Optional[float] = Field(default=None, gt=0.0, description="Zobel branch series resistance Rz [Ohm]")
    zobel_c_uf: Optional[float] = Field(default=None, gt=0.0, description="Zobel branch series capacitance Cz [uF]")
    notch_r_ohm: Optional[float] = Field(default=None, gt=0.0, description="Shunt RLC notch resistance Rn [Ohm]")
    notch_l_mh: Optional[float] = Field(default=None, gt=0.0, description="Shunt RLC notch inductance Ln [mH]")
    notch_c_uf: Optional[float] = Field(default=None, gt=0.0, description="Shunt RLC notch capacitance Cn [uF]")
