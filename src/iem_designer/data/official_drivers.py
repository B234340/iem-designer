"""Driver presets whose values were read from the manufacturer's own datasheet.

Each entry keeps the drive level of the datasheet (``drive_v``) and the SPL as printed there; the shift to
the 1 Vrms reference used by the rest of the program is done in one place (`_build`).
SPL curves were read off the printed IEC 60318-4 (711) charts, so single points carry roughly +/-1 dB.
Package sizes are length x width x height in mm, with length along the sound-outlet axis.
"""

import math

import numpy as np

from iem_designer.models.driver import DATA_STATUS_OFFICIAL, DriverSpec, DriverType

_URL = "https://www.knowles.com/docs/default-source/model-downloads/{}.pdf"
_Z_FROM_CHART = "インピーダンスはグラフの読み取り値。"
_Z_FROM_TABLE = "インピーダンスは500 Hzと1 kHzが公式値、ほかの周波数は計算による推定。"


def _z_through_official_values(
    r_dc: float, l_mh: float, r_peak: float, f_res: float, q: float, z_500: float, z_1k: float
) -> list[tuple[float, float]]:
    """Impedance table that hits the two published values; the rest follows R + jwL + motional peak."""
    f = np.array([20, 40, 80, 150, 300, 500, 700, 1000, 1600, 2400, 3500, 5500, 8500, 13000, 20000], dtype=float)
    z_mot = r_peak / (1.0 + 1j * q * (f / f_res - f_res / f))
    z = np.abs(r_dc + 2j * np.pi * f * l_mh * 1e-3 + z_mot)
    k_500 = z_500 / float(z[f == 500.0][0])
    k_1k = z_1k / float(z[f == 1000.0][0])
    # Correction grows from 1 at DC to the 500 Hz and 1 kHz ratios and is then held.
    z = z * np.interp(f, [20.0, 500.0, 1000.0], [1.0, k_500, k_1k])
    return [(float(a), round(float(b), 2)) for a, b in zip(f, z)]


def _build(
    model: str,
    drv_id: str,
    label: str,
    role: str,
    dims: tuple[float, float, float],
    drive_v: float,
    r_dc: float,
    l_mh: float,
    f_res: float,
    q: float,
    r_peak: float,
    f_low: float,
    f_high: float,
    fr: list[tuple[float, float]],
    z: list[tuple[float, float]],
    note: str,
) -> DriverSpec:
    shift = -20.0 * math.log10(drive_v)
    points = [(float(f), round(spl + shift, 2)) for f, spl in fr]
    return DriverSpec(
        id=drv_id,
        name=f"Knowles {model} ({label})",
        driver_type=DriverType.BA,
        manufacturer="Knowles",
        role=role,
        sensitivity_db_spl_at_1v=dict(points)[1000.0],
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
        fr_source=f"Knowles {model} 公式データシート（IEC 711、{drive_v:g} Vrmsの値を1 Vrmsに換算）",
        fr_points=points,
        z_points=[(float(f), float(v)) for f, v in z],
        data_status=DATA_STATUS_OFFICIAL,
        data_note=note,
        data_url=_URL.format(f"{model}-000"),
    )


_SPECS = [
    _build(
        "CI-22955", "knowles_ci_22955", "Woofer BA", "Woofer", (9.47, 7.18, 4.10), 0.1,
        20.0, 8.0, 1550.0, 2.4, 95.0, 20.0, 2600.0,
        [
            (20, 118.7), (30, 119.3), (50, 119.8), (70, 120.0), (100, 119.8), (150, 119.0), (200, 118.3),
            (300, 117.0), (400, 115.8), (500, 114.7), (700, 112.8), (850, 112.5), (1000, 112.0), (1300, 115.0),
            (1700, 117.0), (2200, 122.0), (2600, 118.0), (3000, 112.5), (3500, 108.5), (4000, 107.5),
            (4500, 109.5), (5000, 112.0), (5400, 108.0), (5800, 95.0), (6200, 100.5), (7000, 93.0),
            (8000, 88.0), (9000, 87.5), (9500, 90.0), (10000, 95.0), (10500, 88.0), (11000, 80.0), (20000, 70.0),
        ],
        [
            (20, 21), (100, 22), (200, 25), (300, 31), (500, 47), (1000, 80), (1550, 181), (2300, 32),
            (3000, 55), (4000, 85), (4800, 118), (5300, 101), (6200, 130), (10000, 205), (20000, 355),
        ],
        _Z_FROM_CHART + "11 kHzより上の周波数特性はグラフの範囲外で推定。",
    ),
    _build(
        "HODVTEC-31618", "knowles_hodvtec_31618", "Dual Woofer BA", "Woofer", (7.87, 4.09, 5.59), 0.1,
        10.0, 5.0, 1080.0, 2.2, 35.0, 20.0, 2000.0,
        [
            (20, 125.0), (30, 125.7), (50, 126.0), (100, 125.8), (200, 125.0), (300, 124.0), (500, 122.3),
            (700, 121.5), (850, 121.8), (1000, 123.0), (1250, 126.5), (1450, 128.0), (1700, 125.0),
            (2000, 119.0), (2500, 111.5), (3000, 109.0), (3500, 108.5), (4000, 110.5), (4600, 116.0),
            (5000, 111.0), (5500, 103.0), (6000, 98.0), (6500, 96.0), (7000, 93.0), (8000, 90.0), (8600, 91.0),
            (9000, 94.0), (9500, 91.0), (10000, 83.0), (10700, 80.0), (20000, 70.0),
        ],
        [
            (20, 10), (100, 10), (200, 11), (300, 13), (500, 19), (700, 27), (1000, 48), (1080, 52),
            (1250, 35), (1500, 16), (1700, 16), (2500, 30), (3500, 45), (4300, 62), (4700, 38), (5500, 50),
            (10000, 92), (20000, 158),
        ],
        _Z_FROM_CHART + "11 kHzより上の周波数特性はグラフの範囲外で推定。",
    ),
    _build(
        "WBFK-30095", "knowles_wbfk_30095", "Tweeter BA", "Tweeter", (5.00, 2.73, 1.93), 0.1,
        12.5, 1.0, 4600.0, 2.6, 20.0, 40.0, 14000.0,
        [
            (20, 84.0), (30, 87.0), (50, 90.5), (70, 92.5), (100, 94.0), (150, 94.7), (200, 95.0), (300, 95.2),
            (500, 95.2), (750, 95.1), (1000, 96.0), (1300, 98.5), (1700, 99.2), (2200, 100.0), (3000, 102.0),
            (4000, 107.0), (4600, 112.0), (5000, 114.0), (5500, 111.0), (6000, 107.0), (7000, 102.0),
            (8000, 99.8), (8500, 99.5), (9500, 100.5), (10500, 104.0), (11500, 109.0), (13000, 113.8),
            (14000, 105.0), (15000, 95.0), (16500, 85.0), (18500, 81.0), (20000, 85.5),
        ],
        [
            (20, 12.5), (500, 12.5), (1000, 13.8), (2000, 18), (3000, 24), (4000, 34), (4600, 40),
            (5000, 25), (5300, 20), (6000, 23), (10000, 40), (20000, 67),
        ],
        _Z_FROM_CHART,
    ),
    _build(
        "GQ-30783", "knowles_gq_30783_000", "Dual 2-Way BA", "Full", (6.30, 4.29, 4.92), 0.101,
        12.5, 3.015, 1900.0, 1.5, 38.45, 20.0, 15000.0,
        [
            (20, 113.7), (50, 114.0), (70, 113.0), (200, 112.5), (500, 110.5), (700, 109.8), (1000, 109.5),
            (1300, 111.5), (1700, 113.0), (2200, 114.5), (2500, 115.5), (2800, 114.5), (3200, 111.0),
            (3700, 109.0), (4100, 110.0), (4800, 107.5), (5500, 112.0), (6100, 116.5), (6600, 112.0),
            (7000, 106.0), (8000, 103.0), (9000, 105.0), (9700, 111.5), (10500, 107.0), (12000, 106.5),
            (13000, 108.0), (16000, 98.0), (20000, 88.0),
        ],
        _z_through_official_values(12.5, 3.015, 38.45, 1900.0, 1.5, 21.5, 39.4),
        _Z_FROM_TABLE + "13 kHzより上の周波数特性は推定。音導ノズル・はんだ・基板込みの最大寸法は9.49 mm以下。",
    ),
    _build(
        "SR-32453", "knowles_sr_32453", "Full-Range BA", "Full", (4.06, 6.40, 6.40), 0.1,
        25.0, 6.245, 2950.0, 1.5, 0.0, 20.0, 17000.0,
        [
            (20, 107.5), (30, 108.5), (50, 109.0), (100, 109.0), (200, 109.0), (300, 107.5), (500, 106.0),
            (700, 104.8), (1000, 105.0), (1300, 106.5), (1700, 107.0), (2200, 109.0), (2600, 113.0),
            (2950, 115.5), (3300, 114.0), (4000, 106.0), (4800, 102.0), (5800, 100.0), (6800, 102.0),
            (7600, 107.0), (8300, 110.5), (9000, 105.0), (10000, 98.0), (10700, 96.0), (11500, 100.0),
            (12700, 107.0), (13500, 103.0), (14800, 101.0), (16000, 102.5), (17000, 97.0), (18500, 88.0),
            (20000, 85.0),
        ],
        _z_through_official_values(25.0, 6.245, 0.0, 2950.0, 1.5, 32.5, 46.0),
        _Z_FROM_TABLE + "実物は直径6.40 mm・高さ4.06 mmの円筒形で音導ノズルなし（3D表示は箱形）。",
    ),
    _build(
        "RAB-32033", "knowles_rab_32033", "Full-Range BA", "Full", (5.15, 2.96, 2.58), 0.115,
        22.0, 7.2, 3200.0, 1.5, 0.0, 20.0, 12500.0,
        [
            (20, 112.5), (50, 113.0), (100, 113.5), (200, 112.5), (300, 111.0), (500, 109.0), (700, 107.0),
            (830, 106.4), (1000, 106.5), (1500, 108.0), (2000, 109.3), (2600, 111.0), (3000, 113.5),
            (3200, 114.5), (3600, 112.0), (4200, 107.0), (5000, 102.5), (5800, 98.5), (6500, 96.7),
            (7300, 96.5), (8500, 97.5), (10000, 98.3), (11000, 96.0), (12200, 100.2), (12800, 96.0),
            (13300, 86.0), (20000, 70.0),
        ],
        _z_through_official_values(22.0, 7.654, 0.0, 3200.0, 1.5, 33.5, 52.0),
        _Z_FROM_TABLE + "13 kHzより上の周波数特性は推定。",
    ),
    _build(
        "RAB-32257", "knowles_rab_32257", "Full-Range BA", "Full", (5.15, 2.96, 2.58), 0.115,
        22.0, 7.8, 2900.0, 1.5, 0.0, 20.0, 12500.0,
        [
            (20, 113.7), (50, 113.5), (100, 113.2), (200, 111.2), (300, 110.0), (500, 108.2), (700, 106.5),
            (850, 106.0), (1000, 106.2), (1300, 108.0), (2000, 113.0), (2500, 115.3), (2900, 115.8),
            (3400, 115.0), (4000, 111.0), (5000, 102.5), (6000, 96.5), (7000, 95.0), (8000, 96.3), (9000, 98.0),
            (10000, 99.2), (10600, 98.0), (11400, 100.0), (12000, 97.0), (13000, 86.0), (20000, 70.0),
        ],
        _z_through_official_values(22.0, 7.265, 0.0, 2900.0, 1.5, 33.0, 49.5),
        _Z_FROM_TABLE + "13 kHzより上の周波数特性は推定。",
    ),
]
# Separate part, wired to the tweeter with 30 mm leads; outline drawing, maximum dimensions.
EST65DB01_TRANSFORMER_MM = (10.95, 3.70, 5.00)
_est_fr_100mv = [
    (20, 41.0), (100, 55.0), (250, 63.0), (500, 69.0),  # below the chart: assumed 6 dB/octave
    (1000, 75.0), (1300, 78.0), (1600, 79.7), (2000, 81.8), (2500, 85.0), (3000, 89.3), (3500, 95.5),
    (3950, 98.8), (4500, 96.0), (5000, 92.7), (5500, 91.2), (6100, 90.7), (6800, 91.5), (7500, 94.5),
    (8000, 97.5), (8800, 101.8), (9300, 100.0), (10000, 96.5), (10800, 95.2), (11500, 96.5), (12200, 100.0),
    (12900, 105.5), (13500, 101.0), (14300, 94.0), (15000, 91.7), (16000, 90.8), (17000, 92.0), (18600, 94.7),
    (20000, 92.9),
]
_SPECS.append(
    DriverSpec(
        id="sonion_est65db01",
        name="Sonion EST65DB01 (Dual High-Sens EST)",
        driver_type=DriverType.EST,
        manufacturer="Sonion",
        role="Super-Tweeter",
        sensitivity_db_spl_at_1v=95.0,
        dc_resistance_ohm=3.4,
        inductance_mh=0.28,
        resonance_hz=3950.0,
        q_factor=1.8,
        impedance_peak_ohm=0.0,
        low_cutoff_hz=3000.0,
        high_cutoff_hz=38000.0,
        pkg_length_mm=3.55,
        pkg_width_mm=3.55,
        pkg_height_mm=2.54,
        spout_length_mm=1.60,
        transformer_size_mm=EST65DB01_TRANSFORMER_MM,
        use_measured_fr=True,
        fr_source="Sonion EST65DB01 データシートの図（転載ページから読み取り、IEC 711、0.1 Vrmsの値を1 Vrmsに換算）",
        fr_points=[(float(f), spl + 20.0) for f, spl in _est_fr_100mv],
        # Published: 3.4 ohm DC, 6.5 ohm at 1 kHz, 9.5 ohm at 5 kHz, all seen at the transformer input.
        z_points=[
            (20.0, 3.4), (100.0, 3.44), (300.0, 3.78), (500.0, 4.39), (1000.0, 6.5), (2000.0, 7.8), (5000.0, 9.5), (20000.0, 9.5),
        ],
        data_status=DATA_STATUS_OFFICIAL,
        data_note=(
            "寸法は本体のみ。インピーダンスは直流・1 kHz・5 kHzが公式値で、ほかは推定。1 kHz未満の周波数特性は推定。"
            "入力電圧の上限は通常0.52 Vrms、瞬間0.9 Vrms。"
        ),
        data_url="https://manuals.plus/ae/4000156038774",
    )
)

# The catalogue has always listed this one with the "-000" suffix; saved projects refer to that name.
OFFICIAL_DRIVERS: dict[str, DriverSpec] = {}
for _spec in _SPECS:
    if _spec.id == "knowles_gq_30783_000":
        _spec.name = "Knowles GQ-30783-000 (Dual 2-Way BA)"
    OFFICIAL_DRIVERS[_spec.name] = _spec
