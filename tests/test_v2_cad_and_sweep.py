"""Tests for Bezier curved bores, auto-packing, cavity volume, Fusion script, sweep & L/R match."""

from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

from iem_designer.data import create_default_project
from iem_designer.engine.layout import (
    audit_driver_layout,
    auto_pack_drivers,
    bezier_curve_length_mm,
    compute_bezier_bore_points,
    estimate_internal_cavity_volume_mm3,
    export_fusion360_script,
    export_layout_guide_stl,
)
from iem_designer.engine.measurement_capture import (
    compute_lr_matching,
    deconvolve_sweep_to_fr,
    generate_log_sweep,
)


def test_bezier_autopack_volume_and_fusion_script(tmp_path: Path):
    pts = compute_bezier_bore_points(np.array([0, 0, 0]), np.array([10, 4, 6]), n_pts=12)
    assert pts.shape == (12, 3)
    assert bezier_curve_length_mm(pts) >= float(np.linalg.norm([10, 4, 6]))

    proj = create_default_project()
    # Force all drivers to collide at origin, then auto-pack
    for ch in proj.channels:
        ch.placement.x_mm = ch.placement.y_mm = ch.placement.z_mm = 0.0
    shell_summary = {
        "bounds_min": [-10.0, -10.0, -8.0],
        "bounds_max": [14.0, 14.0, 12.0],
        "center_mm": [2.0, 2.0, 2.0],
        "dimensions_mm": [24.0, 24.0, 20.0],
    }
    packed = auto_pack_drivers(proj, shell_summary)
    audit = audit_driver_layout(packed, shell_summary)
    assert len(audit.collisions) == 0

    vol = estimate_internal_cavity_volume_mm3(packed, shell_summary)
    assert vol >= 30.0

    py_path = export_fusion360_script(packed, tmp_path / "fusion_bores.py")
    assert "adsk.fusion" in py_path.read_text(encoding="utf-8")

    stl_path = export_layout_guide_stl(packed, tmp_path / "curved_guide.stl")
    assert stl_path.is_file() and stl_path.stat().st_size > 2000


def test_log_sweep_deconvolution_and_lr_matching():
    fs = 48000
    sweep, inv = generate_log_sweep(duration_s=0.5, f_start=30.0, f_end=18000.0, fs=fs)
    sos = butter(2, 3000.0, btype="low", fs=fs, output="sos")
    rec = sosfilt(sos, sweep)
    f, db = deconvolve_sweep_to_fr(rec, inv, fs=fs, f_start=50.0, f_end=15000.0)
    idx_500 = int(np.argmin(np.abs(f - 500.0)))
    idx_10k = int(np.argmin(np.abs(f - 10000.0)))
    assert db[idx_10k] < db[idx_500] - 10.0

    lr_ok = compute_lr_matching(f, db, f, db + 0.5)
    assert lr_ok["grade"] == "Excellent (<1 dB)"
    lr_bad = compute_lr_matching(f, db, f, db + np.linspace(0.0, 5.0, len(f)))
    assert lr_bad["max_diff_db"] >= 2.0
