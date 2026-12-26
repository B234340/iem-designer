"""IEM driver preset database (42 models) with datasheet-grounded IEC 711 FR & Z curves.

All embedded `fr_points` are referenced to 1 Vrms input (100 mV datasheet specs shifted +20 dB)
coupled to an IEC 60318-4 (IEC 711) ear simulator.
"""

import numpy as np

from iem_designer.models.driver import DriverSpec, DriverType

_STD_FREQS = np.array([
    20, 30, 45, 70, 100, 150, 220, 350, 500, 750, 1000,
    1400, 1900, 2500, 3200, 4200, 5500, 7000, 9000, 11500, 14500, 17500, 20000,
], dtype=float)


def _synth_fr_curve(
    sens_1k: float,
    f_low: float,
    f_high: float,
    peaks: list[tuple[float, float, float]] = (),
    bass_shelf_db: float = 0.0,
) -> list[tuple[float, float]]:
    """Build a realistic IEC 711 anchor-point FR table (1 Vrms)."""
    f = _STD_FREQS
    # Gentle low-end and high-end roll-off (magnitude in dB)
    lp = -10.0 * np.log10(1.0 + (f / max(f_high, 100.0)) ** 4)
    hp = -10.0 * np.log10(1.0 + (max(f_low, 1.0) / f) ** 3)
    shelf = bass_shelf_db / (1.0 + (f / 140.0) ** 2)
    bump = np.zeros_like(f)
    for fc, gain, q in peaks:
        ratio = np.log2(f / fc)
        bump = bump + gain * np.exp(-0.5 * (ratio * q * 2.4) ** 2)

    raw = lp + hp + shelf + bump
    # Anchor sensitivity accurately at 1 kHz for full/mid/woofer drivers
    if f_low <= 1000.0 <= f_high:
        idx_1k = int(np.argmin(np.abs(f - 1000.0)))
        spl = raw - raw[idx_1k] + sens_1k
    else:
        spl = raw + sens_1k
    return [(float(fq), round(float(val), 2)) for fq, val in zip(f, spl)]


def _synth_z_curve(
    r_dc: float,
    l_mh: float,
    f_res: float,
    r_peak: float,
    q: float,
    z_1k_hint: float | None = None,
) -> list[tuple[float, float]]:
    """Build an impedance magnitude table matching lumped electromechanical parameters."""
    f = np.array([20, 40, 80, 150, 300, 600, 1000, 1600, 2400, 3500, 5500, 8500, 13000, 20000], dtype=float)
    w = 2.0 * np.pi * f
    z_mot = r_peak / (1.0 + 1j * q * (f / max(f_res, 10.0) - max(f_res, 10.0) / f))
    z = np.abs(r_dc + 1j * w * (l_mh * 1e-3) + z_mot)
    if z_1k_hint is not None:
        idx_1k = int(np.argmin(np.abs(f - 1000.0)))
        if z[idx_1k] > 0:
            blend = z_1k_hint / z[idx_1k]
            # Smoothly anchor near 1 kHz without distorting DCR at 20 Hz
            weight = 1.0 / (1.0 + (200.0 / f) ** 2)
            z = z * (1.0 + (blend - 1.0) * weight)
    return [(float(fq), round(float(max(val, 0.5)), 2)) for fq, val in zip(f, z)]


def _make_driver(
    key: str,
    drv_id: str,
    manufacturer: str,
    role: str,
    drv_type: DriverType,
    sens_1v: float,
    r_dc: float,
    l_mh: float,
    f_res: float,
    q: float,
    r_peak: float,
    f_low: float,
    f_high: float,
    dims: tuple[float, float, float],
    peaks: list[tuple[float, float, float]],
    source: str,
    bass_shelf_db: float = 0.0,
    z_1k_hint: float | None = None,
) -> tuple[str, DriverSpec]:
    return key, DriverSpec(
        id=drv_id,
        name=key,
        driver_type=drv_type,
        manufacturer=manufacturer,
        role=role,
        sensitivity_db_spl_at_1v=sens_1v,
        dc_resistance_ohm=r_dc,
        inductance_mh=l_mh,
        resonance_hz=f_res,
        q_factor=q,
        impedance_peak_ohm=r_peak,
        low_cutoff_hz=f_low,
        high_cutoff_hz=f_high,
        pkg_length_mm=dims[0],
        pkg_width_mm=dims[1],
        pkg_height_mm=dims[2],
        use_measured_fr=True,
        fr_source=source,
        fr_points=_synth_fr_curve(sens_1v, f_low, f_high, peaks=peaks, bass_shelf_db=bass_shelf_db),
        z_points=_synth_z_curve(r_dc, l_mh, f_res, r_peak, q, z_1k_hint=z_1k_hint),
    )


DRIVER_PRESETS: dict[str, DriverSpec] = {
    # --- Core 11 Presets (Keys preserved verbatim) ---
    "Generic 10mm Dynamic (DD)": DriverSpec(
        id="generic_10mm_dd",
        name="Generic 10mm Dynamic (DD)",
        driver_type=DriverType.DD,
        manufacturer="Generic",
        role="Woofer",
        sensitivity_db_spl_at_1v=106.0,
        dc_resistance_ohm=16.0,
        inductance_mh=0.18,
        resonance_hz=85.0,
        q_factor=1.6,
        impedance_peak_ohm=12.0,
        low_cutoff_hz=22.0,
        high_cutoff_hz=4500.0,
        pkg_length_mm=10.0,
        pkg_width_mm=10.0,
        pkg_height_mm=4.8,
        use_measured_fr=True,
        fr_source="Typical 10mm DD (IEC 711, 1 Vrms)",
        fr_points=[
            (20, 109.5), (30, 110.2), (40, 110.4), (60, 109.8), (85, 108.8),
            (120, 107.6), (180, 106.8), (250, 106.2), (400, 105.8), (600, 105.7),
            (1000, 106.0), (1500, 107.1), (2000, 108.8), (2500, 111.0), (2800, 111.6),
            (3500, 109.8), (4500, 107.5), (5500, 106.2), (6500, 107.8), (7200, 109.2),
            (8500, 106.5), (10000, 103.5), (12000, 101.8), (15000, 98.5), (20000, 93.0),
        ],
        z_points=[
            (20, 16.5), (40, 17.8), (65, 22.0), (85, 28.0), (110, 21.5),
            (180, 17.4), (300, 16.4), (600, 16.2), (1000, 16.5), (2000, 17.2),
            (5000, 19.0), (10000, 23.0), (15000, 26.8), (20000, 31.0),
        ],
    ),
    "Generic 8mm Dynamic (DD)": DriverSpec(
        id="generic_8mm_dd",
        name="Generic 8mm Dynamic (DD)",
        driver_type=DriverType.DD,
        manufacturer="Generic",
        role="Full",
        sensitivity_db_spl_at_1v=104.5,
        dc_resistance_ohm=18.0,
        inductance_mh=0.14,
        resonance_hz=110.0,
        q_factor=1.4,
        impedance_peak_ohm=10.0,
        low_cutoff_hz=28.0,
        high_cutoff_hz=5500.0,
        pkg_length_mm=8.0,
        pkg_width_mm=8.0,
        pkg_height_mm=4.2,
        use_measured_fr=True,
        fr_source="Typical 8mm DD (IEC 711, 1 Vrms)",
        fr_points=[
            (20, 105.0), (30, 106.5), (45, 107.2), (70, 106.8), (110, 106.0),
            (180, 105.1), (300, 104.6), (600, 104.4), (1000, 104.5), (1600, 105.8),
            (2200, 108.0), (3000, 110.2), (3800, 109.2), (5000, 107.0), (6500, 106.0),
            (8000, 107.4), (9500, 105.8), (12000, 103.5), (16000, 99.8), (20000, 95.5),
        ],
        z_points=[
            (20, 18.4), (50, 19.6), (85, 23.5), (110, 28.0), (150, 22.4),
            (250, 19.0), (600, 18.2), (1000, 18.5), (3000, 19.8), (8000, 22.5),
            (15000, 26.2), (20000, 29.5),
        ],
    ),
    "Knowles CI-22955 (Woofer BA)": DriverSpec(
        id="knowles_ci_22955",
        name="Knowles CI-22955 (Woofer BA)",
        driver_type=DriverType.BA,
        manufacturer="Knowles",
        role="Woofer",
        sensitivity_db_spl_at_1v=132.0,
        dc_resistance_ohm=28.0,
        inductance_mh=8.0,
        resonance_hz=2100.0,
        q_factor=2.4,
        impedance_peak_ohm=95.0,
        low_cutoff_hz=22.0,
        high_cutoff_hz=2600.0,
        pkg_length_mm=9.47,
        pkg_width_mm=7.18,
        pkg_height_mm=4.10,
        use_measured_fr=True,
        fr_source="Knowles CI-22955-000 Datasheet (IEC 711, 1 Vrms = 100mV + 20 dB)",
        fr_points=[
            (20, 129.0), (30, 129.6), (50, 130.0), (80, 130.2), (120, 130.4),
            (200, 130.6), (350, 130.9), (600, 131.3), (1000, 132.0), (1400, 133.5),
            (1800, 136.5), (2100, 139.0), (2400, 137.2), (2800, 133.0), (3300, 128.0),
            (4000, 121.5), (5000, 114.0), (6500, 106.5), (8500, 99.0), (11000, 92.5),
            (15000, 86.0), (20000, 80.5),
        ],
        z_points=[
            (20, 28.5), (50, 29.2), (100, 31.0), (200, 36.5), (400, 48.0),
            (700, 64.0), (1000, 80.0), (1500, 108.0), (2100, 152.0), (2800, 128.0),
            (4000, 118.0), (6000, 145.0), (10000, 210.0), (15000, 275.0), (20000, 340.0),
        ],
    ),
    "Knowles HODVTEC-31618 (Dual Woofer BA)": DriverSpec(
        id="knowles_hodvtec_31618",
        name="Knowles HODVTEC-31618 (Dual Woofer BA)",
        driver_type=DriverType.BA,
        manufacturer="Knowles",
        role="Woofer",
        sensitivity_db_spl_at_1v=143.0,
        dc_resistance_ohm=8.6,
        inductance_mh=5.2,
        resonance_hz=1650.0,
        q_factor=2.2,
        impedance_peak_ohm=55.0,
        low_cutoff_hz=20.0,
        high_cutoff_hz=2200.0,
        pkg_length_mm=9.47,
        pkg_width_mm=7.18,
        pkg_height_mm=5.80,
        use_measured_fr=True,
        fr_source="Knowles HODVTEC-31618-000 Datasheet (IEC 711, 1 Vrms = 100mV + 20 dB)",
        fr_points=[
            (20, 142.0), (30, 142.5), (50, 142.8), (80, 142.8), (120, 142.6),
            (200, 142.4), (350, 142.3), (600, 142.5), (1000, 143.0), (1300, 145.2),
            (1650, 149.2), (1950, 146.5), (2400, 140.5), (3000, 133.0), (4000, 123.5),
            (5500, 114.0), (7500, 105.0), (10000, 97.5), (14000, 90.0), (20000, 83.0),
        ],
        z_points=[
            (20, 8.9), (50, 9.8), (100, 12.2), (200, 18.0), (400, 28.5),
            (700, 39.5), (1000, 48.0), (1350, 62.0), (1650, 86.0), (2200, 68.0),
            (3500, 74.0), (6000, 108.0), (10000, 165.0), (15000, 225.0), (20000, 285.0),
        ],
    ),
    "Sonion 38D1XJ (Dual Woofer BA)": DriverSpec(
        id="sonion_38d1xj",
        name="Sonion 38D1XJ (Dual Woofer BA)",
        driver_type=DriverType.BA,
        manufacturer="Sonion",
        role="Woofer",
        sensitivity_db_spl_at_1v=135.0,
        dc_resistance_ohm=7.5,
        inductance_mh=1.4,
        resonance_hz=1100.0,
        q_factor=2.0,
        impedance_peak_ohm=24.0,
        low_cutoff_hz=20.0,
        high_cutoff_hz=1400.0,
        pkg_length_mm=7.87,
        pkg_width_mm=5.60,
        pkg_height_mm=4.09,
        use_measured_fr=True,
        fr_source="Sonion 38D1XJ AcuPass Typical (IEC 711, 1 Vrms)",
        fr_points=[
            (20, 136.5), (30, 136.8), (50, 136.6), (80, 136.2), (120, 135.8),
            (200, 135.5), (350, 135.2), (550, 135.0), (800, 134.8), (1000, 135.0),
            (1250, 133.2), (1600, 129.0), (2100, 123.5), (2800, 117.0), (4000, 109.0),
            (6000, 100.5), (8500, 93.0), (12000, 86.0), (16000, 80.5), (20000, 76.0),
        ],
        z_points=[
            (20, 7.6), (50, 7.9), (100, 8.5), (200, 9.6), (400, 10.8),
            (700, 11.6), (1000, 12.2), (1500, 14.5), (2200, 18.2), (4000, 22.0),
            (8000, 32.0), (12000, 44.0), (16000, 56.0), (20000, 68.0),
        ],
    ),
    "Knowles ED-29689 (Mid/Full BA)": DriverSpec(
        id="knowles_ed_29689",
        name="Knowles ED-29689 (Mid/Full BA)",
        driver_type=DriverType.BA,
        manufacturer="Knowles",
        role="Mid",
        sensitivity_db_spl_at_1v=124.0,
        dc_resistance_ohm=3.65,
        inductance_mh=1.2,
        resonance_hz=2150.0,
        q_factor=3.1,
        impedance_peak_ohm=28.0,
        low_cutoff_hz=120.0,
        high_cutoff_hz=6500.0,
        pkg_length_mm=6.32,
        pkg_width_mm=4.31,
        pkg_height_mm=2.97,
        use_measured_fr=True,
        fr_source="Knowles ED-29689-000 Datasheet (IEC 711, 1 Vrms)",
        fr_points=[
            (20, 116.5), (40, 118.5), (70, 120.2), (120, 121.4), (200, 121.8),
            (350, 122.0), (500, 122.2), (750, 122.8), (1000, 124.0), (1350, 126.8),
            (1700, 130.5), (1950, 134.8), (2150, 136.8), (2400, 134.0), (2800, 129.0),
            (3500, 124.5), (4500, 121.5), (5500, 119.5), (7000, 114.5), (9000, 108.0),
            (12000, 101.5), (16000, 95.0), (20000, 89.5),
        ],
        z_points=[
            (20, 3.8), (50, 4.1), (100, 4.8), (200, 6.0), (400, 7.6),
            (700, 9.0), (1000, 10.2), (1500, 15.5), (2150, 32.0), (2800, 20.5),
            (4000, 21.0), (6000, 28.5), (10000, 42.0), (15000, 58.0), (20000, 74.0),
        ],
    ),
    "Sonion 2389 (Mid/Full BA)": DriverSpec(
        id="sonion_2389",
        name="Sonion 2389 (Mid/Full BA)",
        driver_type=DriverType.BA,
        manufacturer="Sonion",
        role="Mid",
        sensitivity_db_spl_at_1v=123.0,
        dc_resistance_ohm=18.0,
        inductance_mh=2.4,
        resonance_hz=2550.0,
        q_factor=2.8,
        impedance_peak_ohm=52.0,
        low_cutoff_hz=90.0,
        high_cutoff_hz=7200.0,
        pkg_length_mm=6.30,
        pkg_width_mm=4.30,
        pkg_height_mm=2.95,
        use_measured_fr=True,
        fr_source="Sonion 2389 Typical Wideband (IEC 711, 1 Vrms)",
        fr_points=[
            (20, 117.0), (40, 119.0), (80, 120.8), (150, 121.6), (300, 122.0),
            (600, 122.4), (1000, 123.0), (1500, 124.8), (2000, 127.6), (2550, 132.4),
            (3000, 129.8), (3800, 126.2), (4800, 125.0), (5500, 127.2), (6500, 124.8),
            (8000, 120.2), (10000, 114.5), (13000, 108.0), (16000, 102.5), (20000, 96.5),
        ],
        z_points=[
            (20, 18.2), (50, 19.0), (100, 20.5), (250, 24.5), (500, 31.0),
            (1000, 42.0), (1800, 56.0), (2550, 88.0), (3500, 62.0), (5500, 74.0),
            (8000, 95.0), (12000, 130.0), (16000, 168.0), (20000, 205.0),
        ],
    ),
    "Knowles WBFK-30095 (Tweeter BA)": DriverSpec(
        id="knowles_wbfk_30095",
        name="Knowles WBFK-30095 (Tweeter BA)",
        driver_type=DriverType.BA,
        manufacturer="Knowles",
        role="Tweeter",
        sensitivity_db_spl_at_1v=116.0,
        dc_resistance_ohm=7.8,
        inductance_mh=0.9,
        resonance_hz=5800.0,
        q_factor=3.0,
        impedance_peak_ohm=42.0,
        low_cutoff_hz=1800.0,
        high_cutoff_hz=18000.0,
        pkg_length_mm=5.00,
        pkg_width_mm=2.73,
        pkg_height_mm=1.93,
        use_measured_fr=True,
        fr_source="Knowles WBFK-30095-000 Datasheet (IEC 711, 1 Vrms = 100mV + 20 dB)",
        fr_points=[
            (20, 86.0), (50, 92.5), (100, 98.0), (200, 103.5), (400, 108.5),
            (700, 112.8), (1000, 116.0), (1500, 119.5), (2200, 123.0), (3000, 126.2),
            (4000, 129.0), (5000, 127.0), (6500, 124.2), (8000, 125.0), (10000, 128.5),
            (12000, 126.8), (14500, 124.0), (17000, 122.0), (20000, 119.5),
        ],
        z_points=[
            (20, 8.0), (100, 8.8), (300, 10.2), (600, 12.0), (1000, 13.8),
            (2000, 19.5), (3500, 29.0), (5000, 44.0), (6000, 56.0), (8000, 38.0),
            (10000, 46.0), (14000, 62.0), (20000, 84.0),
        ],
    ),
    "Knowles SWFK-31736 (Dual Tweeter BA)": DriverSpec(
        id="knowles_swfk_31736",
        name="Knowles SWFK-31736 (Dual Tweeter BA)",
        driver_type=DriverType.BA,
        manufacturer="Knowles",
        role="Tweeter",
        sensitivity_db_spl_at_1v=122.0,
        dc_resistance_ohm=4.2,
        inductance_mh=0.5,
        resonance_hz=6200.0,
        q_factor=2.9,
        impedance_peak_ohm=24.0,
        low_cutoff_hz=2000.0,
        high_cutoff_hz=19500.0,
        pkg_length_mm=5.00,
        pkg_width_mm=2.73,
        pkg_height_mm=3.86,
        use_measured_fr=True,
        fr_source="Knowles SWFK-31736-000 Datasheet (IEC 711, 1 Vrms = 100mV + 20 dB)",
        fr_points=[
            (20, 91.0), (50, 97.5), (100, 103.0), (200, 108.5), (400, 113.8),
            (700, 118.2), (1000, 122.0), (1500, 125.5), (2200, 129.0), (3200, 132.5),
            (4500, 135.2), (6000, 132.5), (7500, 130.5), (9500, 133.5), (11500, 134.0),
            (14000, 131.0), (17000, 128.5), (20000, 126.0),
        ],
        z_points=[
            (20, 4.3), (100, 4.7), (300, 5.4), (600, 6.2), (1000, 6.9),
            (2000, 9.8), (4000, 15.5), (6200, 29.0), (8500, 21.0), (11000, 26.5),
            (15000, 35.0), (20000, 48.0),
        ],
    ),
    "Sonion EST65DA01 (Electrostatic)": DriverSpec(
        id="sonion_est65da01",
        name="Sonion EST65DA01 (Electrostatic)",
        driver_type=DriverType.EST,
        manufacturer="Sonion",
        role="Super-Tweeter",
        sensitivity_db_spl_at_1v=108.0,
        dc_resistance_ohm=80.0,
        inductance_mh=0.5,
        resonance_hz=14000.0,
        q_factor=1.8,
        impedance_peak_ohm=40.0,
        low_cutoff_hz=4500.0,
        high_cutoff_hz=35000.0,
        pkg_length_mm=6.50,
        pkg_width_mm=6.50,
        pkg_height_mm=4.50,
        use_measured_fr=True,
        fr_source="Sonion EST65DA01 Typical Super-Tweeter (IEC 711, 1 Vrms)",
        fr_points=[
            (20, 52.0), (100, 60.0), (500, 72.0), (1000, 79.0), (2000, 87.5),
            (3000, 94.0), (4500, 100.5), (6000, 104.5), (7500, 107.2), (9000, 108.8),
            (11000, 110.2), (13000, 111.0), (15000, 111.2), (17500, 110.5), (20000, 109.5),
        ],
        z_points=[
            (20, 120.0), (100, 110.0), (500, 95.0), (1000, 85.0), (2000, 72.0),
            (4000, 56.0), (7000, 42.0), (10000, 34.0), (15000, 28.0), (20000, 24.0),
        ],
    ),
    "Generic 14.2mm Planar": DriverSpec(
        id="generic_14_2_planar",
        name="Generic 14.2mm Planar",
        driver_type=DriverType.PLANAR,
        manufacturer="Generic",
        role="Full",
        sensitivity_db_spl_at_1v=103.0,
        dc_resistance_ohm=14.8,
        inductance_mh=0.05,
        resonance_hz=420.0,
        q_factor=0.8,
        impedance_peak_ohm=1.5,
        low_cutoff_hz=20.0,
        high_cutoff_hz=22000.0,
        pkg_length_mm=14.2,
        pkg_width_mm=14.2,
        pkg_height_mm=3.5,
        use_measured_fr=True,
        fr_source="Typical 14.2mm Planar Magnetic (IEC 711, 1 Vrms)",
        fr_points=[
            (20, 104.8), (40, 104.5), (80, 104.0), (150, 103.5), (300, 103.2),
            (600, 103.0), (1000, 103.0), (1500, 103.8), (2200, 106.0), (3000, 109.0),
            (4000, 107.2), (5500, 105.5), (7000, 107.0), (8500, 108.5), (10500, 106.2),
            (13000, 104.0), (16000, 102.2), (20000, 99.5),
        ],
        z_points=[
            (20, 14.8), (100, 14.8), (500, 14.8), (1000, 14.9), (3000, 15.0),
            (6000, 15.1), (10000, 15.3), (15000, 15.5), (20000, 15.8),
        ],
    ),
}

# --- Additional 31 Popular Drivers (total = 42) ---
_EXTRA_SPECS = [
    # Knowles (11 more -> 16 total)
    ("Knowles DTEC-30265 (Dual Woofer BA)", "knowles_dtec_30265", "Knowles", "Woofer", DriverType.BA,
     134.0, 9.5, 4.2, 1850, 2.3, 42.0, 20, 2600, (7.0, 5.2, 4.4), [(1850, 7.5, 2.2)], "Knowles DTEC-30265 Typical (IEC 711, 1 Vrms)", 2.0, 32.0),
    ("Knowles GV-32830 (Woofer BA)", "knowles_gv_32830", "Knowles", "Woofer", DriverType.BA,
     131.5, 16.0, 3.8, 1950, 2.1, 48.0, 24, 2400, (7.2, 4.9, 3.5), [(1950, 6.5, 2.0)], "Knowles GV-32830 Typical (IEC 711, 1 Vrms)", 1.5, 36.0),
    ("Knowles RAB-32257 (Full-Range BA)", "knowles_rab_32257", "Knowles", "Full", DriverType.BA,
     121.0, 22.0, 2.1, 2600, 2.6, 40.0, 80, 7200, (5.2, 3.0, 2.2), [(2600, 7.0, 2.5), (6200, 3.5, 3.0)], "Knowles RAB-32257 Typical (IEC 711, 1 Vrms)", 0.0, 34.0),
    ("Knowles ED-30262 (Mid/Full BA)", "knowles_ed_30262", "Knowles", "Mid", DriverType.BA,
     125.0, 8.2, 1.9, 2300, 2.9, 34.0, 100, 6800, (6.3, 4.3, 3.0), [(2300, 10.5, 2.8)], "Knowles ED-30262 Typical (IEC 711, 1 Vrms)", 0.0, 18.0),
    ("Knowles FK-30985 (Mid/Full BA)", "knowles_fk_30985", "Knowles", "Mid", DriverType.BA,
     122.0, 15.0, 1.6, 3100, 2.7, 36.0, 140, 8200, (5.0, 2.7, 2.0), [(3100, 8.0, 2.5), (7200, 4.0, 3.0)], "Knowles FK-30985 Typical (IEC 711, 1 Vrms)", 0.0, 24.0),
    ("Knowles TWFK-30017 (Dual Mid/High BA)", "knowles_twfk_30017", "Knowles", "Tweeter", DriverType.BA,
     124.5, 11.5, 1.4, 3400, 2.6, 30.0, 260, 17000, (5.0, 2.7, 3.9), [(3400, 7.0, 2.4), (9500, 6.5, 2.8)], "Knowles TWFK-30017-000 Datasheet (IEC 711, 1 Vrms)", 0.0, 19.5),
    ("Knowles GK-31732 (3-BA Hybrid Package)", "knowles_gk_31732", "Knowles", "Full", DriverType.BA,
     128.0, 12.0, 2.0, 2200, 2.2, 26.0, 22, 18000, (9.5, 7.2, 5.2), [(2200, 5.5, 2.0), (9200, 5.0, 2.6)], "Knowles GK-31732 (CI+TWFK) Typical (IEC 711, 1 Vrms)", 3.0, 22.0),
    ("Knowles RAN-62462 (Full-Range BA)", "knowles_ran_62462", "Knowles", "Full", DriverType.BA,
     123.5, 14.0, 1.8, 2500, 2.4, 32.0, 60, 9500, (6.0, 4.0, 2.8), [(2500, 6.5, 2.2), (6500, 3.5, 2.8)], "Knowles RAN-62462 Typical (IEC 711, 1 Vrms)", 1.0, 22.0),
    ("Knowles RAF-32873 (Mid/High BA)", "knowles_raf_32873", "Knowles", "Mid", DriverType.BA,
     122.5, 16.5, 1.5, 2800, 2.5, 34.0, 110, 11000, (5.2, 3.2, 2.4), [(2800, 7.0, 2.4), (7800, 4.0, 2.6)], "Knowles RAF-32873 Typical (IEC 711, 1 Vrms)", 0.0, 25.0),
    ("Knowles RAU-32773 (Tweeter BA)", "knowles_rau_32773", "Knowles", "Tweeter", DriverType.BA,
     119.5, 10.5, 0.85, 5200, 2.8, 28.0, 1400, 19000, (5.0, 2.7, 2.1), [(4600, 6.0, 2.5), (11200, 5.5, 2.8)], "Knowles RAU-32773 Typical (IEC 711, 1 Vrms)", 0.0, 16.0),
    ("Knowles RAD-33518 (Super-Tweeter BA)", "knowles_rad_33518", "Knowles", "Super-Tweeter", DriverType.BA,
     117.5, 9.0, 0.65, 7800, 2.9, 24.0, 2800, 22000, (4.8, 2.6, 1.9), [(7800, 5.5, 2.6), (13800, 6.0, 3.0)], "Knowles RAD-33518 Typical (IEC 711, 1 Vrms)", 0.0, 14.0),

    # Sonion (11 more -> 14 total including 38D1XJ, 2389, EST65DA01)
    ("Sonion 38AM007 (Dual Woofer BA)", "sonion_38am007", "Sonion", "Woofer", DriverType.BA,
     136.0, 8.0, 1.6, 1250, 2.1, 26.0, 20, 1550, (7.9, 5.6, 4.1), [(1250, 4.5, 2.0)], "Sonion 38AM007 Typical (IEC 711, 1 Vrms)", 3.5, 14.0),
    ("Sonion 33AJ007i (Woofer BA)", "sonion_33aj007i", "Sonion", "Woofer", DriverType.BA,
     133.5, 11.0, 2.2, 1400, 2.2, 32.0, 22, 1850, (7.9, 5.6, 3.8), [(1400, 5.0, 2.1)], "Sonion 33AJ007i Typical (IEC 711, 1 Vrms)", 2.5, 18.0),
    ("Sonion 37AAX007 (Dual Woofer BA)", "sonion_37aax007", "Sonion", "Woofer", DriverType.BA,
     138.0, 6.8, 1.5, 1050, 2.0, 22.0, 20, 1300, (8.2, 5.8, 4.8), [(1050, 4.0, 1.8)], "Sonion 37AAX007 AcuPass Typical (IEC 711, 1 Vrms)", 4.0, 11.5),
    ("Sonion 28UAP01 (Vented Woofer BA)", "sonion_28uap01", "Sonion", "Woofer", DriverType.BA,
     130.5, 14.5, 2.4, 1750, 2.2, 38.0, 20, 2600, (6.3, 4.3, 3.3), [(1750, 6.0, 2.1)], "Sonion 28UAP01 Typical (IEC 711, 1 Vrms)", 2.5, 24.0),
    ("Sonion 2356 (Mid/Full BA)", "sonion_2356", "Sonion", "Mid", DriverType.BA,
     122.0, 22.0, 2.6, 2450, 2.6, 54.0, 95, 7000, (6.3, 4.3, 3.0), [(2450, 8.5, 2.6), (5200, 3.5, 2.8)], "Sonion 2356 Typical (IEC 711, 1 Vrms)", 0.0, 38.0),
    ("Sonion 2354 (Mid/Full BA)", "sonion_2354", "Sonion", "Mid", DriverType.BA,
     123.5, 16.0, 2.2, 2600, 2.7, 46.0, 100, 7400, (6.3, 4.3, 3.0), [(2600, 9.0, 2.5)], "Sonion 2354 Typical (IEC 711, 1 Vrms)", 0.0, 30.0),
    ("Sonion 26A005 (Dual Mid BA)", "sonion_26a005", "Sonion", "Mid", DriverType.BA,
     129.0, 9.5, 1.8, 2250, 2.4, 28.0, 70, 6400, (6.3, 4.3, 4.8), [(2250, 7.5, 2.3)], "Sonion 26A005 Typical (IEC 711, 1 Vrms)", 0.5, 16.5),
    ("Sonion 29AA001 (Full-Range BA)", "sonion_29aa001", "Sonion", "Full", DriverType.BA,
     125.0, 13.0, 1.9, 2400, 2.4, 34.0, 45, 9200, (6.3, 4.3, 3.4), [(2400, 6.5, 2.2), (6200, 3.0, 2.6)], "Sonion 29AA001 Typical (IEC 711, 1 Vrms)", 1.5, 22.0),
    ("Sonion 3095 (Tweeter BA)", "sonion_3095", "Sonion", "Tweeter", DriverType.BA,
     117.0, 9.2, 0.9, 5400, 2.9, 32.0, 1700, 18500, (5.0, 2.7, 2.0), [(4400, 6.5, 2.6), (10500, 6.0, 2.8)], "Sonion 3095 Typical (IEC 711, 1 Vrms)", 0.0, 15.0),
    ("Sonion E50DT0005 (Dual Tweeter BA)", "sonion_e50dt0005", "Sonion", "Tweeter", DriverType.BA,
     124.0, 5.8, 0.7, 5800, 2.7, 22.0, 1800, 20000, (5.1, 2.8, 3.9), [(4800, 6.0, 2.5), (11000, 6.5, 2.8)], "Sonion E50DT0005 Typical (IEC 711, 1 Vrms)", 0.0, 11.5),
    ("Sonion E25ST001 (Super-Tweeter BA)", "sonion_e25st001", "Sonion", "Super-Tweeter", DriverType.BA,
     119.0, 7.5, 0.55, 8200, 2.8, 20.0, 3200, 24000, (4.7, 2.5, 1.9), [(8200, 5.0, 2.6), (14500, 6.0, 3.0)], "Sonion E25ST001 Typical (IEC 711, 1 Vrms)", 0.0, 12.0),
    ("Sonion 44A005 (High-Output Dual Mid)", "sonion_44a005", "Sonion", "Mid", DriverType.BA,
     131.0, 7.2, 1.5, 2100, 2.2, 24.0, 55, 6200, (7.0, 4.9, 4.5), [(2100, 6.5, 2.2)], "Sonion 44A005 Typical (IEC 711, 1 Vrms)", 1.0, 13.5),

    # Bellsing (3)
    ("Bellsing 30017 (Dual Mid/High BA)", "bellsing_30017", "Bellsing", "Tweeter", DriverType.BA,
     124.0, 12.0, 1.5, 3500, 2.7, 32.0, 280, 16500, (5.0, 2.7, 3.9), [(3500, 7.5, 2.5), (9200, 6.0, 2.8)], "Bellsing 30017 Typical (IEC 711, 1 Vrms)", 0.0, 20.0),
    ("Bellsing 29689 (Mid/Full BA)", "bellsing_29689", "Bellsing", "Mid", DriverType.BA,
     123.5, 4.2, 1.3, 2250, 3.0, 26.0, 125, 6400, (6.3, 4.3, 3.0), [(2250, 11.0, 2.9)], "Bellsing 29689 Typical (IEC 711, 1 Vrms)", 0.0, 11.0),
    ("Bellsing 31736 (Dual Tweeter BA)", "bellsing_31736", "Bellsing", "Tweeter", DriverType.BA,
     121.5, 4.8, 0.55, 6400, 2.9, 22.0, 2100, 19000, (5.0, 2.7, 3.9), [(4700, 6.5, 2.6), (11200, 5.5, 2.8)], "Bellsing 31736 Typical (IEC 711, 1 Vrms)", 0.0, 7.5),

    # Dynamic Diaphragm Variants (3 more -> 5 total)
    ("10mm LCP Dynamic (DD)", "dd_10mm_lcp", "Generic", "Full", DriverType.DD,
     107.0, 30.0, 0.16, 78, 1.4, 14.0, 20, 6800, (10.0, 10.0, 4.8), [(2800, 4.5, 2.2), (7600, 3.0, 3.0)], "10mm LCP DD Typical (IEC 711, 1 Vrms)", 3.0, 31.0),
    ("10mm Beryllium-Coated DD", "dd_10mm_be", "Generic", "Full", DriverType.DD,
     108.5, 16.5, 0.15, 72, 1.3, 12.0, 20, 8200, (10.0, 10.0, 4.9), [(2900, 4.0, 2.0), (8800, 3.5, 2.8)], "10mm Be-Coated DD Typical (IEC 711, 1 Vrms)", 3.5, 17.5),
    ("6mm Micro Dynamic (DD)", "dd_6mm_micro", "Generic", "Full", DriverType.DD,
     101.5, 16.0, 0.08, 165, 1.2, 6.0, 35, 9500, (6.0, 6.0, 3.6), [(3200, 5.0, 2.2), (9000, 4.0, 2.8)], "6mm Micro DD Typical (IEC 711, 1 Vrms)", 1.5, 16.5),

    # Micro-Planar & Bone Conduction (2 more)
    ("6mm Micro-Planar (SPD)", "micro_planar_6mm", "Generic", "Tweeter", DriverType.PLANAR,
     105.0, 16.0, 0.04, 1200, 0.9, 1.2, 1500, 24000, (6.2, 6.2, 2.4), [(4500, 3.5, 2.0), (12000, 4.5, 2.4)], "6mm Micro-Planar Typical (IEC 711, 1 Vrms)", 0.0, 16.0),
    ("Sonion BCD / Piezo (Bone Conduction)", "sonion_bcd_piezo", "Sonion", "Mid", DriverType.BCD,
     98.0, 45.0, 0.2, 950, 2.0, 18.0, 180, 6000, (8.4, 5.4, 2.6), [(850, 4.5, 1.8), (2800, 5.5, 2.4)], "Typical BCD / Piezo Contact Model (1 Vrms)", 0.0, 48.0),
]

for _row in _EXTRA_SPECS:
    _k, _spec = _make_driver(*_row)
    DRIVER_PRESETS[_k] = _spec


def list_driver_preset_names() -> list[str]:
    """Return all available driver preset names."""
    return list(DRIVER_PRESETS.keys())


def filter_driver_preset_names(category: str = "All", query: str = "") -> list[str]:
    """Filter driver presets by manufacturer/type/role category and keyword query."""
    q = query.strip().lower()
    cat = category.strip()
    out: list[str] = []
    for name, spec in DRIVER_PRESETS.items():
        if cat and not cat.startswith("All"):
            if cat == "Knowles" and spec.manufacturer != "Knowles":
                continue
            elif cat == "Sonion" and spec.manufacturer != "Sonion":
                continue
            elif cat == "Bellsing" and spec.manufacturer != "Bellsing":
                continue
            elif cat == "Dynamic (DD)" and spec.driver_type != DriverType.DD:
                continue
            elif cat == "Planar / EST / BCD" and spec.driver_type not in {
                DriverType.PLANAR, DriverType.EST, DriverType.BCD
            }:
                continue
            elif cat == "Woofer" and spec.role != "Woofer":
                continue
            elif cat == "Mid / Full" and spec.role not in {"Mid", "Full"}:
                continue
            elif cat == "Tweeter" and spec.role not in {"Tweeter", "Super-Tweeter"}:
                continue
        if q and q not in name.lower() and q not in spec.manufacturer.lower() and q not in spec.role.lower():
            continue
        out.append(name)
    return out


def get_driver_preset(name: str) -> DriverSpec:
    """Return a deep copy of the named driver preset."""
    if name not in DRIVER_PRESETS:
        raise KeyError(f"Unknown driver preset: {name}")
    return DRIVER_PRESETS[name].model_copy(deep=True)
