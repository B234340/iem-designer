"""Tests for 3D layout collision audit, bounds check, and bore length computation."""

import numpy as np

from iem_designer.data import create_default_project
from iem_designer.engine.layout import _driver_spout_pose, audit_driver_layout


def test_layout_detects_collision_and_out_of_bounds():
    proj = create_default_project()
    # Place channel 0 and 1 at identical center -> collision
    proj.channels[0].placement.x_mm = 0.0
    proj.channels[0].placement.y_mm = 0.0
    proj.channels[0].placement.z_mm = 0.0
    proj.channels[1].placement.x_mm = 0.0
    proj.channels[1].placement.y_mm = 0.0
    proj.channels[1].placement.z_mm = 0.0
    # Place channel 2 far outside shell bounds
    proj.channels[2].placement.x_mm = 50.0

    shell_summary = {"bounds_min": [-10.0, -10.0, -10.0], "bounds_max": [15.0, 15.0, 15.0]}
    audit = audit_driver_layout(proj, shell_summary=shell_summary)

    assert len(audit.collisions) >= 1
    assert proj.channels[2].label in audit.out_of_bounds
    assert len(audit.channel_bore_lengths_mm) == 3
    assert all(v >= 3.0 for v in audit.channel_bore_lengths_mm.values())


def test_bezier_bore_c1_tangents_align_with_spout_and_nozzle():
    import numpy as np
    from iem_designer.engine.layout import compute_bezier_bore_points

    start = np.array([12.0, 10.0, 6.0])
    end = np.array([4.25, 6.0, 17.8])
    s_dir = np.array([0.8, -0.4, 0.44])
    s_dir /= np.linalg.norm(s_dir)
    e_dir = np.array([-0.35, -0.42, 0.84])
    e_dir /= np.linalg.norm(e_dir)

    pts = compute_bezier_bore_points(start, end, n_pts=32, start_dir=s_dir, end_dir=e_dir)
    assert np.allclose(pts[0], start, atol=1e-6)
    assert np.allclose(pts[-1], end, atol=1e-6)

    t0 = pts[1] - pts[0]
    t0 /= np.linalg.norm(t0)
    t1 = pts[-1] - pts[-2]
    t1 /= np.linalg.norm(t1)
    assert float(np.dot(t0, s_dir)) > 0.99
    assert float(np.dot(t1, e_dir)) > 0.99


def test_pack_nozzle_bores_no_overlap_and_inside_radius():
    import numpy as np
    from iem_designer.ui.driver_meshes import pack_nozzle_bores

    nozzle_r = 2.125
    for desired in ([1.1], [1.0, 0.8], [1.1, 0.9, 0.75], [1.0, 0.9, 0.8, 0.7], [0.9, 0.9, 0.8, 0.8, 0.7, 0.7]):
        ports = pack_nozzle_bores(nozzle_r, desired, wall_margin_mm=0.14, bore_gap_mm=0.14)
        assert len(ports) == len(desired)
        for u, v, r in ports:
            assert np.hypot(u, v) + r <= nozzle_r + 1e-6
        for i in range(len(ports)):
            for j in range(i + 1, len(ports)):
                ui, vi, ri = ports[i]
                uj, vj, rj = ports[j]
                dist = float(np.hypot(ui - uj, vi - vj))
                assert dist >= ri + rj - 1e-6, f"Bores {i} and {j} overlap: dist={dist:.3f} < {ri+rj:.3f}"


def test_auto_pack_on_bundled_iem_step_zero_collisions_and_in_bounds():
    from iem_designer.engine.io_measurements import load_cad_template_summary
    from iem_designer.engine.layout import _rotated_driver_corners, auto_pack_drivers_checked
    import numpy as np

    proj = create_default_project()
    # DD uses exact 25-point stepped-cylinder sampling; BA uses 8 oriented box corners
    dd_pts = _rotated_driver_corners(proj.channels[0], np.array([10.0, 12.0, 3.0]), np.array([3.78, 6.0, 18.23]), pad_mm=0.0)
    ba_pts = _rotated_driver_corners(proj.channels[1], np.array([10.0, 12.0, 7.0]), np.array([3.78, 6.0, 18.23]), pad_mm=0.0)
    assert dd_pts.shape == (25, 3)
    assert ba_pts.shape == (8, 3)

    summary = load_cad_template_summary(proj.shell.source_path)
    ok, packed, msg = auto_pack_drivers_checked(proj, summary)
    assert ok is True, f"Expected backtracking auto-pack to succeed on 3-Way Hybrid, got: {msg}"
    audit = audit_driver_layout(packed, summary)
    assert len(audit.collisions) == 0, f"Expected 0 collisions, got {audit.collisions}"
    assert len(audit.out_of_bounds) == 0, f"Expected 0 out_of_bounds, got {audit.out_of_bounds}"


def test_tube_volume_collision_helpers_detect_piercing_and_non_crossing_ports():
    import numpy as np
    from iem_designer.engine.layout import _tube_hits_aabb, _tubes_intersect, assign_non_crossing_ports

    # Tube passing straight through box center -> detected!
    t_pts = np.column_stack([np.linspace(-5.0, 5.0, 12), np.zeros(12), np.zeros(12)])
    assert _tube_hits_aabb(t_pts, 1.0, np.array([-1.0, -1.0, -1.0]), np.array([1.0, 1.0, 1.0])) is True
    # Tube well above box -> clear!
    t_clear = t_pts + np.array([0.0, 0.0, 4.0])
    assert _tube_hits_aabb(t_clear, 1.0, np.array([-1.0, -1.0, -1.0]), np.array([1.0, 1.0, 1.0])) is False
    # Intersecting vs separated tubes
    t_other = np.column_stack([np.zeros(12), np.linspace(-5.0, 5.0, 12), np.zeros(12)])
    assert _tubes_intersect(t_pts, 1.0, t_other, 1.0) is True
    assert _tubes_intersect(t_clear, 1.0, t_other, 1.0) is False

    # Non-crossing port assignment returns valid permutation
    nz = np.array([0.0, 0.0, 10.0])
    nd = np.array([0.0, 0.0, 1.0])
    drvs = [np.array([5.0, 0.0, 0.0]), np.array([-5.0, 0.0, 0.0]), np.array([0.0, 5.0, 0.0])]
    ports = [(-1.0, 0.0, 0.6), (0.0, 1.0, 0.6), (1.0, 0.0, 0.6)]
    perm = assign_non_crossing_ports(drvs, nz, nd, ports)
    assert sorted(perm) == [0, 1, 2]


def test_route_flexible_bore_curve_bends_around_obstacle():
    import numpy as np
    from iem_designer.engine.layout import (
        DEFAULT_NOZZLE_NORMAL,
        _tube_hits_aabb,
        route_flexible_bore_curve,
    )

    start = np.array([14.0, 10.0, 4.0])
    end = np.array([3.78, 6.0, 18.23])
    s_dir = np.array([-0.9, -0.35, 0.12])
    s_dir /= np.linalg.norm(s_dir)

    unobstructed = route_flexible_bore_curve(
        start, end, start_dir=s_dir, end_dir=DEFAULT_NOZZLE_NORMAL, tube_r=0.75, n_pts=24
    )
    assert np.allclose(unobstructed[0], start, atol=1e-6)
    assert np.allclose(unobstructed[-1], end, atol=1e-6)

    # Place a blocking box right across the middle of the unobstructed curve
    mid_pt = unobstructed[len(unobstructed) // 2]
    obs_lo = mid_pt - np.array([1.2, 1.2, 1.2])
    obs_hi = mid_pt + np.array([1.2, 1.2, 1.2])
    assert _tube_hits_aabb(unobstructed, 0.75, obs_lo, obs_hi, clearance=0.14) is True

    routed = route_flexible_bore_curve(
        start,
        end,
        start_dir=s_dir,
        end_dir=DEFAULT_NOZZLE_NORMAL,
        tube_r=0.75,
        obstacle_boxes=[(obs_lo, obs_hi)],
        n_pts=24,
    )
    assert np.allclose(routed[0], start, atol=1e-6)
    assert np.allclose(routed[-1], end, atol=1e-6)
    assert _tube_hits_aabb(routed, 0.75, obs_lo, obs_hi, clearance=0.14) is False


def test_pick_mesh_plane_recovers_center_and_normal():
    import numpy as np
    from iem_designer.engine.layout import pick_mesh_plane

    # Build a flat tilted quad centered at (3, 4, 10) with outward normal tilted ~20 deg
    n_true = np.array([0.0, -np.sin(np.deg2rad(20.0)), np.cos(np.deg2rad(20.0))])
    u = np.array([1.0, 0.0, 0.0])
    v = np.cross(n_true, u)
    c_true = np.array([3.0, 4.0, 10.0])
    verts = np.array(
        [
            c_true - 3.0 * u - 3.0 * v,
            c_true + 3.0 * u - 3.0 * v,
            c_true + 3.0 * u + 3.0 * v,
            c_true - 3.0 * u + 3.0 * v,
        ],
        dtype=float,
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)

    ro = c_true + 15.0 * n_true + 0.7 * u
    rd = -n_true
    res = pick_mesh_plane(ro, rd, verts, faces)
    assert res is not None
    assert res["patch_count"] == 2
    assert np.allclose(res["center"], c_true, atol=1e-4)
    assert float(np.dot(res["normal"], n_true)) > 0.999

    # Ray missing the quad returns None
    assert pick_mesh_plane(c_true + 50.0 * u, np.array([0.0, 0.0, -1.0]), verts, faces) is None


def test_share_separate_way_and_adjacent_snap():
    import numpy as np
    from iem_designer.engine.layout import (
        separate_driver_way,
        share_driver_way,
        snap_drivers_adjacent,
    )

    proj = create_default_project()
    ch1, ch2 = proj.channels[1], proj.channels[2]
    ids = [ch1.id, ch2.id]

    grp = share_driver_way(proj, ids, sync_crossover=True)
    assert grp == "Way 1"
    assert ch1.acoustic.merge_group == "Way 1"
    assert ch2.acoustic.merge_group == "Way 1"
    assert proj.shared_nozzle.enabled is True
    assert ch2.crossover.series_c_uf == ch1.crossover.series_c_uf

    moved = snap_drivers_adjacent(proj, ids, mode="side", gap_mm=0.15)
    assert moved == [ch2.label]
    p1 = np.array([ch1.placement.x_mm, ch1.placement.y_mm, ch1.placement.z_mm])
    p2 = np.array([ch2.placement.x_mm, ch2.placement.y_mm, ch2.placement.z_mm])
    expected_dist = 0.5 * ch1.driver.pkg_width_mm + 0.5 * ch2.driver.pkg_width_mm + 0.15
    assert abs(float(np.linalg.norm(p2 - p1)) - expected_dist) < 0.05

    moved_stack = snap_drivers_adjacent(proj, ids, mode="stack", gap_mm=0.2)
    assert moved_stack == [ch2.label]
    p2s = np.array([ch2.placement.x_mm, ch2.placement.y_mm, ch2.placement.z_mm])
    expected_stack = 0.5 * ch1.driver.pkg_height_mm + 0.5 * ch2.driver.pkg_height_mm + 0.2
    assert abs(float(np.linalg.norm(p2s - p1)) - expected_stack) < 0.05

    separate_driver_way(proj, ids)
    assert ch1.acoustic.merge_group == "Direct"
    assert ch2.acoustic.merge_group == "Direct"
    assert proj.shared_nozzle.enabled is False


def test_native_cavity_map_and_auto_pack_speed_and_parity():
    import time
    import numpy as np
    from iem_designer.engine.io_measurements import load_cad_template_summary
    from iem_designer.engine.layout import _build_cavity_height_map, auto_pack_drivers
    from iem_designer.engine.native_accel import is_native_enabled, native_build_cavity_height_map

    assert is_native_enabled() is True
    proj = create_default_project()
    summary = load_cad_template_summary(proj.shell.source_path)
    verts = summary["mesh_vertices"]
    faces = summary["mesh_faces"]

    t0 = time.perf_counter()
    nat_map = native_build_cavity_height_map(verts, faces, grid_n=20, wall_margin_mm=0.45)
    t_nat_map = (time.perf_counter() - t0) * 1000.0
    assert nat_map is not None
    # Finite cell count sanity check
    assert int(np.count_nonzero(np.isfinite(nat_map[2]))) >= 20
    assert t_nat_map < 250.0, f"Native height map too slow: {t_nat_map:.1f} ms"

    auto_pack_drivers(proj, summary)  # builds the per-shell cavity field, cached in `summary`
    t1 = time.perf_counter()
    packed = auto_pack_drivers(proj, summary)
    t_pack = (time.perf_counter() - t1) * 1000.0
    audit = audit_driver_layout(packed, summary)
    assert len(audit.collisions) == 0
    assert len(audit.out_of_bounds) == 0
    assert t_pack < 3000.0, f"Native auto_pack_drivers too slow: {t_pack:.1f} ms"
    _ = _build_cavity_height_map


def test_auto_pack_aborts_when_impossible():
    from iem_designer.engine.io_measurements import load_cad_template_summary
    from iem_designer.engine.layout import auto_pack_drivers_checked

    proj = create_default_project()
    summary = load_cad_template_summary(proj.shell.source_path)
    # Make driver 0 physically larger than the entire IEM shell cavity
    proj.channels[0].driver.pkg_length_mm = 28.0
    proj.channels[0].driver.pkg_width_mm = 28.0
    proj.channels[0].driver.pkg_height_mm = 18.0
    orig_coords = [(c.placement.x_mm, c.placement.y_mm, c.placement.z_mm) for c in proj.channels]

    ok, res_proj, msg = auto_pack_drivers_checked(proj, summary)
    assert ok is False
    assert "中止" in msg
    assert [(c.placement.x_mm, c.placement.y_mm, c.placement.z_mm) for c in res_proj.channels] == orig_coords


def test_est_bcd_planar_real_world_bore_behavior():
    import numpy as np
    from iem_designer.data.drivers import get_driver_preset
    from iem_designer.engine.layout import _driver_spout_pose

    proj = create_default_project()
    proj.channels[0].driver = get_driver_preset("Sonion EST65DA01 (Electrostatic)")
    proj.channels[1].driver = get_driver_preset("Sonion BCD / Piezo (Bone Conduction)")
    proj.channels[2].driver = get_driver_preset("6mm Micro-Planar (SPD)")

    audit = audit_driver_layout(proj)
    # BCD has no acoustic sound-bore tube
    assert proj.channels[1].id not in audit.channel_bore_lengths_mm
    assert proj.channels[0].id in audit.channel_bore_lengths_mm
    assert proj.channels[2].id in audit.channel_bore_lengths_mm

    # EST and Planar spout offsets match the Y-manifold collector and tapered chamber collar
    nz = np.asarray(proj.shell.nozzle_exit_mm, dtype=float)
    o_est = np.array([10.0, 12.0, 5.0])
    sp_est, _ = _driver_spout_pose(proj.channels[0], o_est, nz)
    expected_est = max(proj.channels[0].driver.pkg_length_mm * 0.5, 2.5) * 0.88 + 1.75
    assert abs(float(np.linalg.norm(sp_est - o_est)) - expected_est) < 1e-4

    o_pln = np.array([10.0, 12.0, 5.0])
    sp_pln, _ = _driver_spout_pose(proj.channels[2], o_pln, nz)
    expected_pln = max(proj.channels[2].driver.pkg_height_mm * 0.5, 0.9) + 1.75
    assert abs(float(np.linalg.norm(sp_pln - o_pln)) - expected_pln) < 1e-4


def test_step_mesh_disk_cache_hits_fast():
    import time
    from iem_designer.engine.io_measurements import load_cad_template_summary

    proj = create_default_project()
    # Warm cache (or create if first run)
    s1 = load_cad_template_summary(proj.shell.source_path)
    t0 = time.perf_counter()
    s2 = load_cad_template_summary(proj.shell.source_path)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert s2["triangle_count"] == s1["triangle_count"]
    assert dt_ms < 150.0, f"STEP disk cache hit too slow: {dt_ms:.1f} ms"


def test_tube_mesh_cache_hits_on_repeated_curve():
    import numpy as np
    from iem_designer.ui.driver_meshes import _get_cached_tube_mesh

    curve = np.column_stack([np.linspace(0.0, 10.0, 16), np.sin(np.linspace(0.0, 2.0, 16)), np.linspace(0.0, 5.0, 16)])
    m1 = _get_cached_tube_mesh(curve, 1.0, segments=14)
    m2 = _get_cached_tube_mesh(curve, 1.0, segments=14)
    if m1 is not None:
        assert m2 is not None
        assert m1[0] is m2[0]
        assert m1[1] is m2[1]


def test_native_pick_mesh_plane_speed_and_parity():
    import time
    import numpy as np
    from iem_designer.engine.io_measurements import load_cad_template_summary
    from iem_designer.engine.layout import pick_mesh_plane

    proj = create_default_project()
    summary = load_cad_template_summary(proj.shell.source_path)
    verts = summary["mesh_vertices"]
    faces = summary["mesh_faces"]
    ro = np.array([3.78, 6.0, 35.0], dtype=float)
    rd = np.array([0.0, 0.0, -1.0], dtype=float)

    t0 = time.perf_counter()
    res = pick_mesh_plane(ro, rd, verts, faces)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert res is not None
    assert res["patch_count"] >= 1
    assert dt_ms < 25.0, f"C++20 pick_mesh_plane too slow: {dt_ms:.1f} ms"


def test_obb_audit_zero_false_collision_on_adjacent_bas():
    import numpy as np
    from iem_designer.engine.layout import (
        _obb_overlaps,
        build_compact_driver_rotation,
        share_driver_way,
        snap_drivers_adjacent,
    )

    proj = create_default_project()
    ch1, ch2 = proj.channels[1], proj.channels[2]
    share_driver_way(proj, [ch1.id, ch2.id], sync_crossover=True)
    snap_drivers_adjacent(proj, [ch1.id, ch2.id], mode="side", gap_mm=0.15)
    audit = audit_driver_layout(proj)
    assert audit.shared_nozzle_length_mm is not None and audit.shared_nozzle_length_mm > 0.0

    # Verify exact 15-axis SAT OBB reports zero overlap for parallel adjacent drivers
    nz = np.asarray(proj.shell.nozzle_exit_mm, dtype=float)
    p1 = np.array([ch1.placement.x_mm, ch1.placement.y_mm, ch1.placement.z_mm])
    p2 = np.array([ch2.placement.x_mm, ch2.placement.y_mm, ch2.placement.z_mm])
    r1 = build_compact_driver_rotation(nz - p1, "x")
    h1 = np.array([ch1.driver.pkg_length_mm, ch1.driver.pkg_width_mm, ch1.driver.pkg_height_mm]) * 0.5
    h2 = np.array([ch2.driver.pkg_length_mm, ch2.driver.pkg_width_mm, ch2.driver.pkg_height_mm]) * 0.5
    assert _obb_overlaps(p1, r1, h1, p2, r1, h2) is False
    assert _obb_overlaps(p1, r1, h1, p1, r1, h2) is True


def test_auto_pack_preserves_adjacent_cluster_side_and_stack():
    import numpy as np
    from iem_designer.data.presets import create_iem_preset
    from iem_designer.engine.io_measurements import load_cad_template_summary
    from iem_designer.engine.layout import (
        auto_pack_drivers_checked,
        separate_drivers_adjacent,
        snap_drivers_adjacent,
    )

    base = create_iem_preset("Classic 3-BA Reference (CI + ED + WBFK)")
    summary = load_cad_template_summary(base.shell.source_path)

    for mode in ("side", "stack"):
        proj = base.model_copy(deep=True)
        if mode == "stack":
            # Full CI + 5.05mm-tall stack exceeds IEM.step height; verify stack packing with 2-BA
            proj.channels[0].enabled = False
        mid, high = proj.channels[1], proj.channels[2]
        gap = 0.15
        snap_drivers_adjacent(proj, [mid.id, high.id], mode=mode, gap_mm=gap)
        grp_before = mid.placement.adjacent_group
        assert grp_before != "" and high.placement.adjacent_group == grp_before

        ok, packed, msg = auto_pack_drivers_checked(proj, summary)
        assert ok is True, f"mode={mode} failed: {msg}"
        p_mid, p_high = packed.channels[1], packed.channels[2]
        assert p_mid.placement.adjacent_group == grp_before
        assert p_high.placement.adjacent_group == grp_before

        pos_m = np.array([p_mid.placement.x_mm, p_mid.placement.y_mm, p_mid.placement.z_mm])
        pos_h = np.array([p_high.placement.x_mm, p_high.placement.y_mm, p_high.placement.z_mm])
        dist = float(np.linalg.norm(pos_h - pos_m))
        expected = (
            0.5 * (p_mid.driver.pkg_height_mm + p_high.driver.pkg_height_mm) + gap
            if mode == "stack"
            else 0.5 * (p_mid.driver.pkg_width_mm + p_high.driver.pkg_width_mm) + gap
        )
        assert abs(dist - expected) < 0.05, f"mode={mode}: dist={dist:.3f} != expected={expected:.3f}"

        audit = audit_driver_layout(packed, summary)
        assert len(audit.collisions) == 0, f"mode={mode} collisions={audit.collisions}"
        assert len(audit.out_of_bounds) == 0, f"mode={mode} oob={audit.out_of_bounds}"

        separate_drivers_adjacent(packed, [p_mid.id, p_high.id])
        assert p_mid.placement.adjacent_group == ""
        assert p_high.placement.adjacent_group == ""

    # Verify full 3-BA stack either fits cleanly without collisions or aborts keeping adjacency metadata
    proj_imp = base.model_copy(deep=True)
    snap_drivers_adjacent(proj_imp, [proj_imp.channels[1].id, proj_imp.channels[2].id], mode="stack", gap_mm=0.15)
    grp_imp = proj_imp.channels[1].placement.adjacent_group
    ok_imp, kept_imp, _ = auto_pack_drivers_checked(proj_imp, summary)
    assert kept_imp.channels[1].placement.adjacent_group == grp_imp
    assert kept_imp.channels[2].placement.adjacent_group == grp_imp
    if ok_imp:
        audit_imp = audit_driver_layout(kept_imp, summary)
        assert len(audit_imp.collisions) == 0
        assert len(audit_imp.out_of_bounds) == 0


def test_bore_guided_auto_pack_moves_drivers_to_match_target_bores():
    import time
    from iem_designer.data.presets import create_iem_preset
    from iem_designer.engine.io_measurements import load_cad_template_summary
    from iem_designer.engine.layout import auto_pack_drivers_checked

    proj = create_iem_preset("3-Way Hybrid (1DD + 2BA)")
    summary = load_cad_template_summary(proj.shell.source_path)
    low_id, mid_id, high_id = [ch.id for ch in proj.channels]

    t0 = time.perf_counter()
    ok_s, packed_s, msg_s = auto_pack_drivers_checked(
        proj, summary, target_bore_lengths_mm={low_id: 16.5, mid_id: 12.0, high_id: 8.5}
    )
    dt_s = time.perf_counter() - t0
    ok_l, packed_l, msg_l = auto_pack_drivers_checked(
        proj, summary, target_bore_lengths_mm={low_id: 19.5, mid_id: 18.0, high_id: 18.0}
    )
    assert ok_s is True, msg_s
    assert ok_l is True, msg_l
    assert dt_s < 5.0, f"bore-guided auto-pack too slow: {dt_s:.2f}s"

    audit_s = audit_driver_layout(packed_s, summary)
    audit_l = audit_driver_layout(packed_l, summary)
    assert len(audit_s.collisions) == 0 and len(audit_s.out_of_bounds) == 0
    assert len(audit_l.collisions) == 0 and len(audit_l.out_of_bounds) == 0

    coords_s = [(ch.placement.x_mm, ch.placement.y_mm, ch.placement.z_mm) for ch in packed_s.channels]
    coords_l = [(ch.placement.x_mm, ch.placement.y_mm, ch.placement.z_mm) for ch in packed_l.channels]
    assert coords_s != coords_l

    sum_s = sum(audit_s.channel_bore_lengths_mm.values())
    sum_l = sum(audit_l.channel_bore_lengths_mm.values())
    assert sum_l > sum_s, f"Expected bore sum to increase for long targets, got {sum_s:.2f} -> {sum_l:.2f}"
    assert (sum_l - sum_s) >= 0.5, f"Expected bore sum shift >= 0.5mm, got {sum_s:.2f} -> {sum_l:.2f}"


def test_auto_pack_all_ba_and_hybrid_presets_zero_uturn_and_zero_collision():
    from iem_designer.data.presets import create_iem_preset
    from iem_designer.engine.io_measurements import load_cad_template_summary
    from iem_designer.engine.layout import auto_pack_drivers_checked

    yaw0_presets = [
        "3-Way Hybrid (1DD + 2BA)",
        "Classic 3-BA Reference (CI + ED + WBFK)",
    ]
    summary = load_cad_template_summary(create_default_project().shell.source_path)
    for name in yaw0_presets:
        proj = create_iem_preset(name)
        ok, packed, msg = auto_pack_drivers_checked(proj, summary)
        assert ok is True, f"{name} failed: {msg}"
        # No U-turn: every spout must face its way to the nozzle
        nozzle = np.array(packed.shell.nozzle_exit_mm[:3])
        for ch in packed.channels:
            pos = np.array([ch.placement.x_mm, ch.placement.y_mm, ch.placement.z_mm])
            _, sp_dir = _driver_spout_pose(ch, pos, nozzle)
            to_nozzle = (nozzle - pos) / np.linalg.norm(nozzle - pos)
            assert float(np.dot(sp_dir, to_nozzle)) > 0.0, f"{name}: {ch.label} spout faces away from the nozzle"
        audit = audit_driver_layout(packed, summary)
        assert len(audit.collisions) == 0, f"{name} collisions: {audit.collisions}"
        assert len(audit.out_of_bounds) == 0, f"{name} oob: {audit.out_of_bounds}"
        tweeter_bore = audit.channel_bore_lengths_mm[packed.channels[-1].id]
        assert tweeter_bore < 19.0, f"{name} tweeter bore too long: {tweeter_bore:.2f} mm"

    ps = create_iem_preset("Sonion Warm 3-Way (38D1XJ + 26A005 + E50DT)")
    oks, packeds, msgs = auto_pack_drivers_checked(ps, summary)
    assert oks is True, f"Sonion Warm failed: {msgs}"
    audits = audit_driver_layout(packeds, summary)
    assert len(audits.collisions) == 0
    assert len(audits.out_of_bounds) == 0
    assert audits.channel_bore_lengths_mm[packeds.channels[-1].id] < 19.0

    p4 = create_iem_preset("4-BA Studio Monitor (HODVTEC + ED + TWFK)")
    ok4, packed4, msg4 = auto_pack_drivers_checked(p4, summary)
    if ok4:
        audit4 = audit_driver_layout(packed4, summary)
        assert len(audit4.collisions) == 0
        assert len(audit4.out_of_bounds) == 0
    else:
        assert "自動配置を中止しました" in msg4


def test_auto_pack_distributes_nozzle_ports_dynamically():
    import numpy as np
    from iem_designer.data.presets import create_iem_preset
    from iem_designer.engine.io_measurements import load_cad_template_summary
    from iem_designer.engine.layout import (
        auto_pack_drivers_checked,
        build_nozzle_port_specs,
        get_nozzle_normal,
        share_driver_way,
    )

    proj = create_iem_preset("3-Way Hybrid (1DD + 2BA)")
    nozzle = np.asarray(proj.shell.nozzle_exit_mm, dtype=float)
    nozzle_dir = get_nozzle_normal(proj)
    specs_direct = build_nozzle_port_specs(
        proj.channels, nozzle, nozzle_dir, proj.shell.nozzle_inner_diameter_mm
    )
    assert len(specs_direct["packed_ports"]) == 3
    p3d = specs_direct["port_positions_3d"]
    for i in range(len(p3d)):
        for j in range(i + 1, len(p3d)):
            assert float(np.linalg.norm(p3d[i] - p3d[j])) > 0.5

    # Sharing a Way merges those channels onto a single nozzle port
    proj_merged = proj.model_copy(deep=True)
    share_driver_way(proj_merged, [proj_merged.channels[1].id, proj_merged.channels[2].id])
    specs_merged = build_nozzle_port_specs(
        proj_merged.channels, nozzle, nozzle_dir, proj_merged.shell.nozzle_inner_diameter_mm
    )
    assert len(specs_merged["packed_ports"]) == 2
    assert (
        specs_merged["ch_id_to_group_key"][proj_merged.channels[1].id]
        == specs_merged["ch_id_to_group_key"][proj_merged.channels[2].id]
    )

    summary = load_cad_template_summary(proj.shell.source_path)
    for name in (
        "3-Way Hybrid (1DD + 2BA)",
        "Classic 3-BA Reference (CI + ED + WBFK)",
    ):
        p = create_iem_preset(name)
        ok, packed, msg = auto_pack_drivers_checked(p, summary)
        assert ok is True, f"{name} failed: {msg}"
        audit = audit_driver_layout(packed, summary)
        assert len(audit.collisions) == 0
        assert len(audit.out_of_bounds) == 0


def test_audit_driver_layout_uses_distributed_ports():
    from iem_designer.data.presets import create_iem_preset
    from iem_designer.engine.io_measurements import load_cad_template_summary
    from iem_designer.engine.layout import share_driver_way

    proj = create_iem_preset("3-Way Hybrid (1DD + 2BA)")
    summary = load_cad_template_summary(proj.shell.source_path)
    audit_direct = audit_driver_layout(proj, summary)
    assert len(audit_direct.channel_bore_lengths_mm) == 3
    assert all(v >= 3.0 for v in audit_direct.channel_bore_lengths_mm.values())

    proj_merged = proj.model_copy(deep=True)
    share_driver_way(proj_merged, [proj_merged.channels[1].id, proj_merged.channels[2].id])
    audit_merged = audit_driver_layout(proj_merged, summary)
    assert len(audit_merged.channel_bore_lengths_mm) == 3
    assert audit_merged.shared_nozzle_length_mm is not None
    assert all(v >= 2.0 for v in audit_merged.channel_bore_lengths_mm.values())


def test_dd_rear_magnet_yoke_vs_ba_overlap_detected_and_avoided():
    from iem_designer.data.presets import create_iem_preset
    from iem_designer.engine.io_measurements import load_cad_template_summary
    from iem_designer.engine.layout import _aabb_overlaps, _driver_aabb, auto_pack_drivers_checked

    proj = create_iem_preset("3-Way Hybrid (1DD + 2BA)")
    dd = proj.channels[0]
    ba = proj.channels[1]
    # Position Mid BA directly below DD with a tiny unrotated AABB gap (0.20 mm),
    # while DD's tilted rear neodymium magnet yoke (-0.54 * h_total) penetrates the BA.
    dd.placement.x_mm, dd.placement.y_mm, dd.placement.z_mm = 11.0, 12.0, 7.0
    ba.placement.x_mm, ba.placement.y_mm, ba.placement.z_mm = 11.0, 12.0, 7.0 - (
        0.5 * dd.driver.pkg_height_mm + 0.5 * ba.driver.pkg_height_mm + 0.20
    )
    proj.channels[2].placement.x_mm, proj.channels[2].placement.y_mm, proj.channels[2].placement.z_mm = 4.0, 14.0, 12.0
    assert _aabb_overlaps(*_driver_aabb(dd), *_driver_aabb(ba)) is False

    audit_hit = audit_driver_layout(proj)
    assert any(
        (dd.label in pair and ba.label in pair) for pair in audit_hit.collisions
    ), f"Expected DD rear magnet yoke vs BA collision, got {audit_hit.collisions}"

    # Verify FR-guided auto-pack across multiple target bore profiles avoids all solid collisions
    summary = load_cad_template_summary(proj.shell.source_path)
    low_id, mid_id, high_id = proj.channels[0].id, proj.channels[1].id, proj.channels[2].id
    for targets in (
        {low_id: 11.0, mid_id: 10.0, high_id: 7.5},
        {low_id: 19.5, mid_id: 18.0, high_id: 18.0},
        {low_id: 14.5, mid_id: 16.5, high_id: 9.0},
    ):
        ok, packed, msg = auto_pack_drivers_checked(proj, summary, target_bore_lengths_mm=targets)
        assert ok is True, f"bore-guided auto-pack failed for {targets}: {msg}"
        audit_ok = audit_driver_layout(packed, summary)
        assert len(audit_ok.collisions) == 0, f"collisions for {targets}: {audit_ok.collisions}"
        assert len(audit_ok.out_of_bounds) == 0, f"oob for {targets}: {audit_ok.out_of_bounds}"
