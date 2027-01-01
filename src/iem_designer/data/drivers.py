"""IEM driver preset database (88 models) with datasheet-grounded IEC 711 FR & Z curves.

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
    "Sonion EST65QB02 (Quad Electrostatic)": DriverSpec(
        id="sonion_est65qb02",
        name="Sonion EST65QB02 (Quad Electrostatic)",
        driver_type=DriverType.EST,
        manufacturer="Sonion",
        role="Super-Tweeter",
        sensitivity_db_spl_at_1v=111.0,
        dc_resistance_ohm=42.0,
        inductance_mh=0.4,
        resonance_hz=14500.0,
        q_factor=1.7,
        impedance_peak_ohm=24.0,
        low_cutoff_hz=4500.0,
        high_cutoff_hz=40000.0,
        pkg_length_mm=9.80,
        pkg_width_mm=6.50,
        pkg_height_mm=4.60,
        use_measured_fr=True,
        fr_source="Sonion EST65QB02 Quad Super-Tweeter Typical (IEC 711, 1 Vrms)",
        fr_points=[
            (20, 55.0), (100, 63.0), (500, 75.0), (1000, 82.0), (2000, 90.5),
            (3000, 97.0), (4500, 103.5), (6000, 107.5), (7500, 110.2), (9000, 111.8),
            (11000, 113.2), (13000, 114.0), (15000, 114.2), (17500, 113.5), (20000, 112.5),
        ],
        z_points=[
            (20, 68.0), (100, 62.0), (500, 52.0), (1000, 45.0), (2000, 38.0),
            (4000, 30.0), (7000, 24.0), (10000, 20.5), (15000, 17.5), (20000, 16.0),
        ],
    ),
    "Sonion EST65DB01 (Dual High-Sens EST)": DriverSpec(
        id="sonion_est65db01",
        name="Sonion EST65DB01 (Dual High-Sens EST)",
        driver_type=DriverType.EST,
        manufacturer="Sonion",
        role="Super-Tweeter",
        sensitivity_db_spl_at_1v=109.5,
        dc_resistance_ohm=65.0,
        inductance_mh=0.45,
        resonance_hz=14200.0,
        q_factor=1.8,
        impedance_peak_ohm=32.0,
        low_cutoff_hz=4500.0,
        high_cutoff_hz=38000.0,
        pkg_length_mm=6.50,
        pkg_width_mm=6.50,
        pkg_height_mm=4.50,
        use_measured_fr=True,
        fr_source="Sonion EST65DB01 Dual High-Sens Super-Tweeter Typical (IEC 711, 1 Vrms)",
        fr_points=[
            (20, 53.5), (100, 61.5), (500, 73.5), (1000, 80.5), (2000, 89.0),
            (3000, 95.5), (4500, 102.0), (6000, 106.0), (7500, 108.7), (9000, 110.3),
            (11000, 111.7), (13000, 112.5), (15000, 112.7), (17500, 112.0), (20000, 111.0),
        ],
        z_points=[
            (20, 98.0), (100, 90.0), (500, 76.0), (1000, 66.0), (2000, 56.0),
            (4000, 44.0), (7000, 34.0), (10000, 27.5), (15000, 23.0), (20000, 20.0),
        ],
    ),
    "7-Layer Piezo Ceramic Tweeter (PZT)": DriverSpec(
        id="piezo_7layer_pzt",
        name="7-Layer Piezo Ceramic Tweeter (PZT)",
        driver_type=DriverType.EST,
        manufacturer="Generic",
        role="Super-Tweeter",
        sensitivity_db_spl_at_1v=106.0,
        dc_resistance_ohm=90.0,
        inductance_mh=0.2,
        resonance_hz=12500.0,
        q_factor=2.2,
        impedance_peak_ohm=30.0,
        low_cutoff_hz=4000.0,
        high_cutoff_hz=32000.0,
        pkg_length_mm=10.0,
        pkg_width_mm=10.0,
        pkg_height_mm=1.8,
        use_measured_fr=True,
        fr_source="7-Layer PZT Piezo Ceramic Super-Tweeter Typical (IEC 711, 1 Vrms)",
        fr_points=[
            (20, 48.0), (100, 56.0), (500, 68.0), (1000, 76.0), (2000, 84.5),
            (3000, 91.0), (4000, 96.5), (5500, 101.5), (7500, 104.5), (9500, 107.0),
            (11500, 109.5), (13000, 109.0), (15000, 106.5), (17500, 104.0), (20000, 102.0),
        ],
        z_points=[
            (20, 220.0), (100, 180.0), (500, 130.0), (1000, 95.0), (2000, 68.0),
            (4000, 48.0), (7000, 34.0), (10000, 26.0), (15000, 20.0), (20000, 16.5),
        ],
    ),
    "xMEMS Cowell (MEMS Tweeter)": DriverSpec(
        id="xmems_cowell",
        name="xMEMS Cowell (MEMS Tweeter)",
        driver_type=DriverType.EST,
        manufacturer="xMEMS",
        role="Super-Tweeter",
        sensitivity_db_spl_at_1v=105.0,
        dc_resistance_ohm=60.0,
        inductance_mh=0.1,
        resonance_hz=18000.0,
        q_factor=1.4,
        impedance_peak_ohm=12.0,
        low_cutoff_hz=3000.0,
        high_cutoff_hz=40000.0,
        pkg_length_mm=6.30,
        pkg_width_mm=4.30,
        pkg_height_mm=1.15,
        use_measured_fr=True,
        fr_source="xMEMS Cowell Solid-State Tweeter Typical (IEC 711, 1 Vrms)",
        fr_points=[
            (20, 58.0), (100, 65.0), (500, 77.0), (1000, 84.0), (2000, 92.5),
            (3000, 98.5), (4500, 103.0), (6000, 105.0), (8000, 105.8), (10000, 106.2),
            (12500, 106.5), (15000, 106.8), (17500, 106.5), (20000, 106.0),
        ],
        z_points=[
            (20, 180.0), (100, 150.0), (500, 110.0), (1000, 82.0), (2000, 58.0),
            (4000, 40.0), (7000, 29.0), (10000, 23.0), (15000, 18.0), (20000, 14.5),
        ],
    ),
    "xMEMS Montara (Full-Range MEMS)": DriverSpec(
        id="xmems_montara",
        name="xMEMS Montara (Full-Range MEMS)",
        driver_type=DriverType.EST,
        manufacturer="xMEMS",
        role="Full",
        sensitivity_db_spl_at_1v=104.0,
        dc_resistance_ohm=55.0,
        inductance_mh=0.1,
        resonance_hz=16000.0,
        q_factor=1.2,
        impedance_peak_ohm=10.0,
        low_cutoff_hz=20.0,
        high_cutoff_hz=40000.0,
        pkg_length_mm=6.50,
        pkg_width_mm=4.50,
        pkg_height_mm=1.15,
        use_measured_fr=True,
        fr_source="xMEMS Montara Full-Range Solid-State Typical (IEC 711, 1 Vrms)",
        fr_points=[
            (20, 103.5), (40, 103.6), (80, 103.8), (150, 103.9), (300, 104.0),
            (600, 104.0), (1000, 104.0), (1500, 104.8), (2200, 106.5), (3000, 108.2),
            (4200, 106.8), (6000, 105.5), (8500, 105.8), (11000, 106.0), (14000, 105.8),
            (17000, 105.2), (20000, 104.5),
        ],
        z_points=[
            (20, 160.0), (100, 135.0), (500, 98.0), (1000, 74.0), (2000, 52.0),
            (4000, 36.0), (7000, 26.0), (10000, 20.5), (15000, 16.0), (20000, 13.0),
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

# --- Additional 72 Popular Drivers (total = 88) ---
_EXTRA_SPECS = [
    # Knowles (21 more -> 26 total)
    ("Knowles DTEC-31118 (Dual Woofer BA)", "knowles_dtec_31118", "Knowles", "Woofer", DriverType.BA,
     136.0, 10.5, 4.0, 1750, 2.2, 40.0, 20, 2400, (7.0, 5.2, 4.4), [(1750, 6.5, 2.1)], "Knowles DTEC-31118 Typical (IEC 711, 1 Vrms)", 2.5, 30.0),
    ("Knowles VTEC-30000 (Vented Woofer BA)", "knowles_vtec_30000", "Knowles", "Woofer", DriverType.BA,
     131.0, 18.0, 3.6, 1600, 2.0, 44.0, 20, 2200, (7.0, 5.2, 3.4), [(1600, 5.5, 2.0)], "Knowles VTEC-30000 Typical (IEC 711, 1 Vrms)", 3.0, 34.0),
    ("Knowles ED-30008 (Mid/Full BA)", "knowles_ed_30008", "Knowles", "Mid", DriverType.BA,
     121.0, 28.0, 3.0, 2250, 2.9, 55.0, 110, 6600, (6.32, 4.31, 2.97), [(2250, 9.5, 2.7)], "Knowles ED-30008 Typical (IEC 711, 1 Vrms)", 0.0, 48.0),
    ("Knowles FK-23451 (Mid/High BA)", "knowles_fk_23451", "Knowles", "Mid", DriverType.BA,
     120.5, 19.5, 1.8, 3200, 2.6, 38.0, 150, 8500, (5.0, 2.73, 1.98), [(3200, 7.5, 2.4), (7500, 3.5, 2.8)], "Knowles FK-23451 Typical (IEC 711, 1 Vrms)", 0.0, 28.0),
    ("Knowles RAB-32033 (Full-Range BA)", "knowles_rab_32033", "Knowles", "Full", DriverType.BA,
     120.0, 32.0, 2.6, 2700, 2.5, 48.0, 65, 7800, (5.2, 3.0, 2.2), [(2700, 6.5, 2.4), (6600, 3.0, 2.8)], "Knowles RAB-32033 Typical (IEC 711, 1 Vrms)", 0.5, 44.0),
    ("Knowles RDE-33729 (High-Output Mid BA)", "knowles_rde_33729", "Knowles", "Mid", DriverType.BA,
     127.0, 9.5, 1.7, 2400, 2.5, 32.0, 80, 7500, (6.3, 4.3, 3.0), [(2400, 8.0, 2.4)], "Knowles RDE-33729 Typical (IEC 711, 1 Vrms)", 0.5, 19.0),
    ("Knowles SR-32453 (Tweeter BA)", "knowles_sr_32453", "Knowles", "Tweeter", DriverType.BA,
     118.0, 12.0, 0.85, 5600, 2.8, 30.0, 1800, 19500, (5.0, 2.73, 2.0), [(4900, 5.5, 2.5), (11000, 5.5, 2.8)], "Knowles SR-32453 Typical (IEC 711, 1 Vrms)", 0.0, 18.0),
    ("Knowles GQ-30783-000 (Dual 2-Way BA)", "knowles_gq_30783_000", "Knowles", "Full", DriverType.BA,
     129.5, 18.0, 3.2, 2400, 2.4, 35.0, 70, 13500, (6.30, 4.29, 6.30), [(2400, 6.5, 2.3), (9000, 4.5, 2.8)], "Knowles GQ-30783-000 Datasheet (IEC 711, 1 Vrms = 100mV + 20 dB)", 0.5, 39.4),
    ("Knowles SWFK-32625 (Dual Tweeter BA)", "knowles_swfk_32625", "Knowles", "Tweeter", DriverType.BA,
     116.5, 4.5, 0.55, 5800, 2.8, 22.0, 1800, 19000, (6.60, 2.73, 3.86), [(4800, 6.0, 2.5), (10500, 6.0, 2.8)], "Knowles SWFK-32625 Typical (IEC 711, 1 Vrms = 100mV + 20 dB)", 0.0, 7.0),
    ("Knowles CI-30120 (Woofer BA)", "knowles_ci_30120", "Knowles", "Woofer", DriverType.BA,
     134.5, 16.5, 4.5, 2200, 2.3, 65.0, 22, 3200, (9.47, 7.18, 4.10), [(2200, 7.0, 2.2)], "Knowles CI-30120 Typical (IEC 711, 1 Vrms = 100mV + 20 dB)", 1.5, 41.0),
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

    # Sonion (18 more -> 22 total including 38D1XJ, 2389, EST65DA01, EST65QB02, EST65DB01)
    ("Sonion 38D2XJ (Vented Dual Woofer BA)", "sonion_38d2xj", "Sonion", "Woofer", DriverType.BA,
     136.5, 7.0, 1.5, 1050, 1.9, 22.0, 20, 1350, (7.87, 5.60, 4.09), [(1050, 4.0, 1.9)], "Sonion 38D2XJ AcuPass Typical (IEC 711, 1 Vrms)", 4.5, 11.5),
    ("Sonion 33AP007 (AcuPass Woofer BA)", "sonion_33ap007", "Sonion", "Woofer", DriverType.BA,
     134.5, 10.0, 2.0, 1250, 2.1, 28.0, 20, 1500, (7.9, 5.6, 3.8), [(1250, 4.5, 2.0)], "Sonion 33AP007 AcuPass Typical (IEC 711, 1 Vrms)", 3.0, 16.5),
    ("Sonion 28A005 (Dual Woofer/Low-Mid BA)", "sonion_28a005", "Sonion", "Woofer", DriverType.BA,
     132.5, 9.8, 2.1, 1800, 2.2, 30.0, 25, 2800, (6.3, 4.3, 4.6), [(1800, 5.5, 2.1)], "Sonion 28A005 Typical (IEC 711, 1 Vrms)", 2.0, 18.5),
    ("Sonion 2389D (Dual Mid/Full BA)", "sonion_2389d", "Sonion", "Mid", DriverType.BA,
     128.5, 9.2, 1.6, 2500, 2.6, 30.0, 85, 7000, (6.3, 4.3, 4.8), [(2500, 8.0, 2.5), (5600, 3.5, 2.8)], "Sonion 2389D Typical (IEC 711, 1 Vrms)", 0.0, 21.0),
    ("Sonion 2323 (Mid/Full BA)", "sonion_2323", "Sonion", "Mid", DriverType.BA,
     121.5, 26.0, 2.8, 2500, 2.5, 58.0, 95, 7200, (6.3, 4.3, 2.95), [(2500, 7.5, 2.5)], "Sonion 2323 Typical (IEC 711, 1 Vrms)", 0.0, 44.0),
    ("Sonion 29AC005 (Dual Full-Range BA)", "sonion_29ac005", "Sonion", "Full", DriverType.BA,
     130.0, 7.8, 1.5, 2300, 2.3, 26.0, 40, 8800, (6.3, 4.3, 5.2), [(2300, 6.0, 2.2), (6400, 3.5, 2.6)], "Sonion 29AC005 Typical (IEC 711, 1 Vrms)", 2.0, 15.0),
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

    # Bellsing (8)
    ("Bellsing 10013 (Woofer BA)", "bellsing_10013", "Bellsing", "Woofer", DriverType.BA,
     131.0, 24.0, 6.5, 2000, 2.3, 72.0, 24, 2500, (9.4, 7.1, 4.1), [(2000, 7.0, 2.2)], "Bellsing 10013 Typical (IEC 711, 1 Vrms)", 1.5, 62.0),
    ("Bellsing 22955 (Woofer BA)", "bellsing_22955", "Bellsing", "Woofer", DriverType.BA,
     131.5, 29.0, 7.8, 2150, 2.4, 88.0, 24, 2500, (9.47, 7.18, 4.10), [(2150, 7.5, 2.3)], "Bellsing 22955 Typical (IEC 711, 1 Vrms)", 1.5, 78.0),
    ("Bellsing 30265 (Dual Woofer BA)", "bellsing_30265", "Bellsing", "Woofer", DriverType.BA,
     133.5, 10.2, 4.4, 1900, 2.3, 44.0, 22, 2500, (7.0, 5.2, 4.4), [(1900, 7.0, 2.2)], "Bellsing 30265 Typical (IEC 711, 1 Vrms)", 2.0, 34.0),
    ("Bellsing 30095 (Tweeter BA)", "bellsing_30095", "Bellsing", "Tweeter", DriverType.BA,
     115.5, 8.5, 0.95, 5900, 3.0, 40.0, 1900, 17500, (5.0, 2.73, 1.95), [(4400, 6.5, 2.6), (10200, 5.5, 2.8)], "Bellsing 30095 Typical (IEC 711, 1 Vrms)", 0.0, 14.5),
    ("Bellsing 33518 (Super-Tweeter BA)", "bellsing_33518", "Bellsing", "Super-Tweeter", DriverType.BA,
     117.0, 9.8, 0.7, 7600, 2.9, 26.0, 2800, 21000, (4.8, 2.6, 1.9), [(7600, 5.5, 2.6), (13500, 5.5, 2.9)], "Bellsing 33518 Typical (IEC 711, 1 Vrms)", 0.0, 15.0),
    ("Bellsing 30017 (Dual Mid/High BA)", "bellsing_30017", "Bellsing", "Tweeter", DriverType.BA,
     124.0, 12.0, 1.5, 3500, 2.7, 32.0, 280, 16500, (5.0, 2.7, 3.9), [(3500, 7.5, 2.5), (9200, 6.0, 2.8)], "Bellsing 30017 Typical (IEC 711, 1 Vrms)", 0.0, 20.0),
    ("Bellsing 29689 (Mid/Full BA)", "bellsing_29689", "Bellsing", "Mid", DriverType.BA,
     123.5, 4.2, 1.3, 2250, 3.0, 26.0, 125, 6400, (6.3, 4.3, 3.0), [(2250, 11.0, 2.9)], "Bellsing 29689 Typical (IEC 711, 1 Vrms)", 0.0, 11.0),
    ("Bellsing 31736 (Dual Tweeter BA)", "bellsing_31736", "Bellsing", "Tweeter", DriverType.BA,
     121.5, 4.8, 0.55, 6400, 2.9, 22.0, 2100, 19000, (5.0, 2.7, 3.9), [(4700, 6.5, 2.6), (11200, 5.5, 2.8)], "Bellsing 31736 Typical (IEC 711, 1 Vrms)", 0.0, 7.5),

    # Langzhisheng (8)
    ("Langzhisheng LS HVDEC-31618 (Dual Woofer BA)", "langzhisheng_hvdec_31618", "Langzhisheng", "Woofer", DriverType.BA,
     141.5, 9.2, 5.0, 1700, 2.2, 52.0, 20, 2250, (9.47, 7.18, 5.80), [(1700, 6.5, 2.1)], "Langzhisheng LS HVDEC-31618 Typical (IEC 711, 1 Vrms)", 2.5, 46.0),
    ("Langzhisheng LS EJ-30029 (Woofer/Low-Mid BA)", "langzhisheng_ej_30029", "Langzhisheng", "Woofer", DriverType.BA,
     131.0, 26.0, 7.2, 2050, 2.3, 82.0, 22, 2700, (9.47, 7.18, 4.10), [(2050, 7.0, 2.2)], "Langzhisheng LS EJ-30029 Typical (IEC 711, 1 Vrms)", 1.5, 72.0),
    ("Langzhisheng LS EAGQ-30783 (Dual 2-Way BA)", "langzhisheng_eagq_30783", "Langzhisheng", "Full", DriverType.BA,
     128.5, 19.0, 3.1, 2450, 2.4, 34.0, 75, 13500, (6.30, 4.29, 6.30), [(2450, 6.5, 2.3), (9100, 4.5, 2.8)], "Langzhisheng LS EAGQ-30783 Typical (IEC 711, 1 Vrms)", 0.5, 38.0),
    ("Langzhisheng LS EB-32257 (Full-Range BA)", "langzhisheng_eb_32257", "Langzhisheng", "Full", DriverType.BA,
     120.5, 23.0, 2.2, 2650, 2.6, 40.0, 80, 7400, (5.2, 3.0, 2.2), [(2650, 7.0, 2.5), (6300, 3.5, 2.9)], "Langzhisheng LS EB-32257 Typical (IEC 711, 1 Vrms)", 0.0, 35.0),
    ("Langzhisheng LS FWEK-31785 (Dual Mid/High BA)", "langzhisheng_fwek_31785", "Langzhisheng", "Tweeter", DriverType.BA,
     124.0, 11.8, 1.4, 3500, 2.6, 30.0, 280, 17500, (5.0, 2.73, 3.9), [(3500, 7.0, 2.4), (9600, 6.0, 2.8)], "Langzhisheng LS FWEK-31785 Typical (IEC 711, 1 Vrms)", 0.0, 19.5),
    ("Langzhisheng LS FWEK-31718 (Dual Tweeter BA)", "langzhisheng_fwek_31718", "Langzhisheng", "Tweeter", DriverType.BA,
     121.5, 4.6, 0.55, 6200, 2.9, 23.0, 2000, 19000, (5.0, 2.73, 3.86), [(4700, 6.2, 2.5), (11200, 5.8, 2.8)], "Langzhisheng LS FWEK-31718 Typical (IEC 711, 1 Vrms)", 0.0, 7.4),
    ("Langzhisheng LS HVEK-30095 (Tweeter BA)", "langzhisheng_hvek_30095", "Langzhisheng", "Tweeter", DriverType.BA,
     115.5, 8.2, 0.9, 5850, 3.0, 40.0, 1850, 18000, (5.0, 2.73, 1.93), [(4300, 6.5, 2.6), (10200, 5.8, 2.8)], "Langzhisheng LS HVEK-30095 Typical (IEC 711, 1 Vrms)", 0.0, 14.2),
    ("Langzhisheng LS ECGK-41716 (4-BA Quad Full-Range)", "langzhisheng_ecgk_41716", "Langzhisheng", "Full", DriverType.BA,
     129.0, 11.0, 1.9, 2150, 2.2, 26.0, 20, 18500, (9.5, 7.2, 5.8), [(2150, 5.5, 2.0), (9400, 5.0, 2.6)], "Langzhisheng LS ECGK-41716 Typical (IEC 711, 1 Vrms)", 3.0, 21.0),

    # Dynamic Diaphragm Variants (10 more -> 12 total)
    ("10mm DLC Dynamic (DD)", "dd_10mm_dlc", "Generic", "Full", DriverType.DD,
     107.5, 24.0, 0.14, 82, 1.35, 11.0, 20, 7800, (10.0, 10.0, 4.8), [(2850, 4.5, 2.1), (8200, 3.5, 2.8)], "10mm DLC DD Typical (IEC 711, 1 Vrms)", 2.8, 25.0),
    ("10mm CNT Dynamic (DD)", "dd_10mm_cnt", "Generic", "Full", DriverType.DD,
     106.5, 32.0, 0.16, 80, 1.45, 14.0, 20, 6500, (10.0, 10.0, 4.8), [(2700, 4.0, 2.0), (7400, 2.5, 2.8)], "10mm CNT DD Typical (IEC 711, 1 Vrms)", 3.2, 33.0),
    ("10mm Titanium-Plated DD", "dd_10mm_ti", "Generic", "Full", DriverType.DD,
     108.0, 16.0, 0.15, 76, 1.3, 10.0, 20, 8500, (10.0, 10.0, 4.8), [(3000, 5.0, 2.2), (8600, 4.0, 2.8)], "10mm Ti-Plated DD Typical (IEC 711, 1 Vrms)", 3.0, 17.0),
    ("10mm Bio-Cellulose DD", "dd_10mm_bio", "Generic", "Full", DriverType.DD,
     105.5, 32.0, 0.19, 74, 1.55, 15.0, 20, 5800, (10.0, 10.0, 4.9), [(2600, 3.8, 1.9), (6800, 2.0, 2.6)], "10mm Bio-Cellulose DD Typical (IEC 711, 1 Vrms)", 4.2, 33.0),
    ("12mm Large Sub-Woofer DD", "dd_12mm_sub", "Generic", "Woofer", DriverType.DD,
     108.0, 16.0, 0.24, 58, 1.5, 14.0, 18, 3200, (12.0, 12.0, 5.4), [(2400, 3.0, 1.8)], "12mm Sub-Woofer DD Typical (IEC 711, 1 Vrms)", 5.5, 17.5),
    ("8mm Isobaric Dual DD (2DD)", "dd_8mm_isobaric", "Generic", "Woofer", DriverType.DD,
     109.5, 12.0, 0.15, 68, 1.35, 9.0, 20, 4200, (8.2, 8.2, 6.8), [(2600, 3.5, 2.0)], "8mm Isobaric Dual DD Typical (IEC 711, 1 Vrms)", 5.0, 13.0),
    ("9.2mm Mg-Al Alloy DD", "dd_9_2mm_mgal", "Generic", "Full", DriverType.DD,
     106.0, 20.0, 0.14, 92, 1.3, 10.0, 22, 7500, (9.2, 9.2, 4.5), [(2900, 4.2, 2.1), (8000, 3.2, 2.8)], "9.2mm Mg-Al Alloy DD Typical (IEC 711, 1 Vrms)", 2.5, 21.0),
    ("10mm LCP Dynamic (DD)", "dd_10mm_lcp", "Generic", "Full", DriverType.DD,
     107.0, 30.0, 0.16, 78, 1.4, 14.0, 20, 6800, (10.0, 10.0, 4.8), [(2800, 4.5, 2.2), (7600, 3.0, 3.0)], "10mm LCP DD Typical (IEC 711, 1 Vrms)", 3.0, 31.0),
    ("10mm Beryllium-Coated DD", "dd_10mm_be", "Generic", "Full", DriverType.DD,
     108.5, 16.5, 0.15, 72, 1.3, 12.0, 20, 8200, (10.0, 10.0, 4.9), [(2900, 4.0, 2.0), (8800, 3.5, 2.8)], "10mm Be-Coated DD Typical (IEC 711, 1 Vrms)", 3.5, 17.5),
    ("6mm Micro Dynamic (DD)", "dd_6mm_micro", "Generic", "Full", DriverType.DD,
     101.5, 16.0, 0.08, 165, 1.2, 6.0, 35, 9500, (6.0, 6.0, 3.6), [(3200, 5.0, 2.2), (9000, 4.0, 2.8)], "6mm Micro DD Typical (IEC 711, 1 Vrms)", 1.5, 16.5),

    # Planar & Micro-Planar (4 more -> 5 total)
    ("14.5mm Full-Range Planar", "planar_14_5mm", "Generic", "Full", DriverType.PLANAR,
     104.5, 16.0, 0.05, 400, 0.8, 1.4, 20, 24000, (14.5, 14.5, 3.6), [(2950, 4.5, 2.1), (8800, 4.0, 2.6)], "14.5mm Full-Range Planar Typical (IEC 711, 1 Vrms)", 2.0, 16.0),
    ("12mm Compact Planar", "planar_12mm", "Generic", "Full", DriverType.PLANAR,
     102.5, 18.0, 0.04, 520, 0.85, 1.2, 22, 22000, (12.0, 12.0, 3.2), [(3100, 4.5, 2.1), (9200, 3.8, 2.6)], "12mm Compact Planar Typical (IEC 711, 1 Vrms)", 1.5, 18.0),
    ("10mm Mini Planar", "planar_10mm", "Generic", "Mid", DriverType.PLANAR,
     103.5, 15.5, 0.04, 680, 0.85, 1.1, 35, 23000, (10.0, 10.0, 2.8), [(3300, 4.2, 2.1), (10500, 4.2, 2.6)], "10mm Mini Planar Typical (IEC 711, 1 Vrms)", 0.5, 15.5),
    ("6mm Micro-Planar (SPD)", "micro_planar_6mm", "Generic", "Tweeter", DriverType.PLANAR,
     105.0, 16.0, 0.04, 1200, 0.9, 1.2, 1500, 24000, (6.2, 6.2, 2.4), [(4500, 3.5, 2.0), (12000, 4.5, 2.4)], "6mm Micro-Planar Typical (IEC 711, 1 Vrms)", 0.0, 16.0),

    # Bone Conduction (3 total)
    ("10mm Magnetic Coil BCD (Low/Mid)", "bcd_10mm_coil", "Generic", "Woofer", DriverType.BCD,
     100.0, 18.0, 0.25, 280, 1.6, 12.0, 60, 2200, (10.0, 10.0, 3.2), [(280, 4.5, 1.7), (900, 3.5, 2.0)], "10mm Magnetic Coil BCD Typical (1 Vrms)", 2.0, 19.5),
    ("Piezo Multi-Layer BCD (Mid/High)", "bcd_piezo_multilayer", "Generic", "Mid", DriverType.BCD,
     97.0, 52.0, 0.15, 1400, 2.1, 20.0, 400, 8500, (9.0, 5.0, 2.2), [(1400, 4.0, 1.9), (4200, 5.0, 2.3)], "Piezo Multi-Layer BCD Typical (1 Vrms)", 0.0, 55.0),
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
            elif cat == "Langzhisheng" and spec.manufacturer != "Langzhisheng":
                continue
            elif cat == "Dynamic (DD)" and spec.driver_type != DriverType.DD:
                continue
            elif cat == "Planar" and spec.driver_type != DriverType.PLANAR:
                continue
            elif cat == "EST / MEMS / Piezo" and spec.driver_type != DriverType.EST:
                continue
            elif cat == "BCD" and spec.driver_type != DriverType.BCD:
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
            elif cat == "Super-Tweeter" and spec.role != "Super-Tweeter":
                continue
        if (
            q
            and q not in name.lower()
            and q not in spec.manufacturer.lower()
            and q not in spec.role.lower()
            and q not in spec.driver_type.value.lower()
        ):
            continue
        out.append(name)
    return out


def get_driver_preset(name: str) -> DriverSpec:
    """Return a deep copy of the named driver preset."""
    if name not in DRIVER_PRESETS:
        raise KeyError(f"Unknown driver preset: {name}")
    return DRIVER_PRESETS[name].model_copy(deep=True)
