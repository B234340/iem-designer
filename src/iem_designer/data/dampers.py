"""Knowles standard acoustic damper lookup table."""

# Nominal acoustic resistance ratings in Knowles acoustic ohms (cgs-like catalog rating).
# Note: The acoustic TMM solver converts catalog ratings into MKS acoustic ohms (Pa*s/m^3).
KNOWLES_DAMPERS: dict[str, float] = {
    "None": 0.0,
    "Mesh 150": 150.0,
    "Blue": 250.0,
    "Grey": 330.0,
    "Black": 470.0,
    "White": 680.0,
    "Purple": 820.0,
    "Brown": 1000.0,
    "Green": 1500.0,
    "Red": 2200.0,
    "Orange": 3300.0,
    "Yellow": 4700.0,
    "Heavy 6800": 6800.0,
}


def damper_names() -> list[str]:
    """Return ordered list of standard Knowles damper names."""
    return list(KNOWLES_DAMPERS.keys())


def get_damper_resistance(name: str) -> float:
    """Return nominal acoustic resistance for a damper name."""
    return KNOWLES_DAMPERS.get(name, 0.0)
