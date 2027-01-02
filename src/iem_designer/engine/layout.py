"""3D driver placement audit, Bezier sound bores, auto-packing, cavity volume, STL & Fusion 360 export."""

import itertools
import struct
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional, Union

import numpy as np

from iem_designer.models.driver import DriverSpec
from iem_designer.models.project import DriverChannel, IEMProject, keepout_bodies, with_transformers

from .native_accel import (
    is_native_enabled,
    native_auto_pack_search_driver,
    native_auto_pack_top_k_driver,
    native_build_cavity_height_map,
    native_pick_mesh_plane,
)

DEFAULT_NOZZLE_NORMAL = np.array([-0.196, 0.0008, 0.9806], dtype=float)
DEFAULT_NOZZLE_NORMAL /= float(np.linalg.norm(DEFAULT_NOZZLE_NORMAL))


def get_nozzle_normal(project: IEMProject) -> np.ndarray:
    """Return normalized sound-bore output plane normal from `project.shell.nozzle_normal_mm`."""
    raw = getattr(project.shell, "nozzle_normal_mm", None)
    if raw is not None and len(raw) >= 3:
        arr = np.asarray(raw[:3], dtype=float)
        n = float(np.linalg.norm(arr))
        if np.isfinite(n) and n > 1e-6:
            return arr / n
    return DEFAULT_NOZZLE_NORMAL.copy()


def pick_mesh_plane(
    ray_origin: np.ndarray,
    ray_dir: np.ndarray,
    verts: np.ndarray,
    faces: np.ndarray,
    coplanar_angle_deg: float = 8.0,
    coplanar_dist_mm: float = 0.25,
    patch_radius_mm: float = 8.0,
) -> Optional[dict]:
    """Cast a world-space ray against a triangle mesh and fit a local coplanar output plane.

    Returns `{"center": np.ndarray, "normal": np.ndarray, "hit_point": np.ndarray, "patch_count": int}`
    or `None` when the ray misses the mesh.
    """
    if verts is None or faces is None or len(faces) == 0:
        return None
    if is_native_enabled():
        nat_res = native_pick_mesh_plane(
            ray_origin, ray_dir, verts, faces,
            coplanar_angle_deg=coplanar_angle_deg,
            coplanar_dist_mm=coplanar_dist_mm,
            patch_radius_mm=patch_radius_mm,
        )
        if nat_res is not None:
            return nat_res
        return None
    ro = np.asarray(ray_origin, dtype=np.float64)
    rd = np.asarray(ray_dir, dtype=np.float64)
    rd_len = float(np.linalg.norm(rd))
    if rd_len < 1e-9:
        return None
    rd = rd / rd_len

    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0

    # Vectorized Möller–Trumbore ray-triangle intersection
    h = np.cross(rd[None, :], e2)
    a = np.einsum("ij,ij->i", e1, h)
    valid = np.abs(a) > 1e-9
    if not np.any(valid):
        return None

    inv_a = np.zeros_like(a)
    inv_a[valid] = 1.0 / a[valid]
    s = ro[None, :] - v0
    u = inv_a * np.einsum("ij,ij->i", s, h)
    valid &= (u >= 0.0) & (u <= 1.0)
    if not np.any(valid):
        return None

    q = np.cross(s[valid], e1[valid])
    vv = inv_a[valid] * np.einsum("j,ij->i", rd, q)
    t = inv_a[valid] * np.einsum("ij,ij->i", e2[valid], q)
    hit_mask = (vv >= 0.0) & (u[valid] + vv <= 1.0) & (t > 0.1)
    if not np.any(hit_mask):
        return None

    valid_idx = np.nonzero(valid)[0][hit_mask]
    t_hits = t[hit_mask]
    best_local = int(np.argmin(t_hits))
    hit_idx = int(valid_idx[best_local])
    t_min = float(t_hits[best_local])
    hit_pt = ro + rd * t_min

    # Oriented outward normal of hit triangle (facing toward ray origin)
    fn_raw = np.cross(e1, e2)
    areas = 0.5 * np.linalg.norm(fn_raw, axis=1)
    hit_area = float(areas[hit_idx])
    if hit_area < 1e-9:
        return None
    n_hit = fn_raw[hit_idx] / (2.0 * hit_area)
    if float(np.dot(n_hit, rd)) > 0.0:
        n_hit = -n_hit

    # Gather nearby coplanar triangles to form a stable flat patch centroid & normal
    good = areas > 1e-9
    centroids = (v0 + v1 + v2) / 3.0
    dist_pt = np.linalg.norm(centroids - hit_pt[None, :], axis=1)
    plane_off = np.abs(np.einsum("ij,j->i", centroids - hit_pt[None, :], n_hit))
    cos_thresh = float(np.cos(np.deg2rad(coplanar_angle_deg)))
    unit_n = np.zeros_like(fn_raw)
    unit_n[good] = fn_raw[good] / (2.0 * areas[good, None])
    dot_abs = np.abs(np.einsum("ij,j->i", unit_n, n_hit))

    patch_mask = good & (dist_pt <= patch_radius_mm) & (plane_off <= coplanar_dist_mm) & (dot_abs >= cos_thresh)
    patch_idx = np.nonzero(patch_mask)[0]
    if patch_idx.size == 0:
        return {
            "center": hit_pt.copy(),
            "normal": n_hit.copy(),
            "hit_point": hit_pt.copy(),
            "patch_count": 1,
        }

    p_areas = areas[patch_idx]
    w_sum = max(float(np.sum(p_areas)), 1e-9)
    p_center = np.sum(centroids[patch_idx] * p_areas[:, None], axis=0) / w_sum

    p_norms = unit_n[patch_idx].copy()
    flip = np.einsum("ij,j->i", p_norms, n_hit) < 0.0
    p_norms[flip] = -p_norms[flip]
    p_norm = np.sum(p_norms * p_areas[:, None], axis=0)
    pn_len = float(np.linalg.norm(p_norm))
    p_norm = p_norm / pn_len if pn_len > 1e-9 else n_hit.copy()

    return {
        "center": p_center,
        "normal": p_norm,
        "hit_point": hit_pt,
        "patch_count": int(patch_idx.size),
    }


def _nozzle_basis(nozzle_dir: Optional[np.ndarray] = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    axis = DEFAULT_NOZZLE_NORMAL if nozzle_dir is None else np.asarray(nozzle_dir, dtype=float)
    n_len = float(np.linalg.norm(axis))
    w = axis / n_len if n_len > 1e-6 else DEFAULT_NOZZLE_NORMAL.copy()
    ref = np.array([0.0, 0.0, 1.0]) if abs(w[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(ref, w)
    u /= max(float(np.linalg.norm(u)), 1e-9)
    v = np.cross(w, u)
    return u, v, w


def pack_nozzle_bores(
    nozzle_radius_mm: float,
    desired_radii_mm: list[float],
    wall_margin_mm: float = 0.20,
    bore_gap_mm: float = 0.16,
) -> list[tuple[float, float, float]]:
    """Pack N circular sound bores cleanly inside `nozzle_radius_mm` with zero overlap.

    Returns a list of `(u_offset, v_offset, outer_radius_mm)` tuples in the nozzle plane.
    """
    n = len(desired_radii_mm)
    if n == 0:
        return []
    r_eff = max(float(nozzle_radius_mm) - wall_margin_mm, 0.55)
    if n == 1:
        return [(0.0, 0.0, float(min(max(desired_radii_mm[0], 0.35), r_eff)))]

    sin_a = float(np.sin(np.pi / float(n)))
    r_max_slot = (r_eff * sin_a) / (1.0 + sin_a) - bore_gap_mm * 0.5
    r_max_slot = max(r_max_slot, 0.25)

    # Preserve relative sizing (woofer > mid > tweeter) while respecting slot capacity
    max_des = max(max(desired_radii_mm), 1e-6)
    scale = min(1.0, r_max_slot / max_des)
    packed_r = [float(np.clip(rd * scale, 0.22, r_max_slot)) for rd in desired_radii_mm]

    result: list[tuple[float, float, float]] = []
    # Use a common ring radius derived from the largest bore so every pair clears cleanly
    r_big = max(packed_r)
    d_ring_ideal = (r_big + bore_gap_mm * 0.5) / max(sin_a, 1e-6)
    d_ring = min(max(r_eff - r_big, 0.0), max(d_ring_ideal, 0.0))
    if d_ring + r_big > r_eff:
        d_ring = max(r_eff - r_big, 0.0)

    for k, rk in enumerate(packed_r):
        ang = (2.0 * np.pi * k) / float(n)
        result.append((float(d_ring * np.cos(ang)), float(d_ring * np.sin(ang)), rk))
    return result


def build_nozzle_port_specs(
    channels: list[DriverChannel],
    nozzle_pos: np.ndarray,
    nozzle_dir: np.ndarray,
    nozzle_inner_diameter_mm: float = 4.2,
) -> dict:
    """Group acoustic channels and pack their physical nozzle exit ports in 2D/3D.

    Mirrors `Shell3DWidget._draw_gl_drivers()` grouping and packing 1:1 so auto-pack,
    layout audit, and 3D rendering share identical port geometry.
    """
    acoustic_chs = [ch for ch in channels if ch.enabled and ch.driver.driver_type.value != "BCD"]
    grouped: dict[str, list[DriverChannel]] = {}
    for ch in acoustic_chs:
        mg = ch.acoustic.merge_group if ch.acoustic.merge_group else "Direct"
        key = f"direct_{ch.id}" if mg == "Direct" else f"way_{mg}"
        grouped.setdefault(key, []).append(ch)
    groups = list(grouped.items())

    desired_radii: list[float] = []
    ch_id_to_group_key: dict[str, str] = {}
    ch_id_to_is_merged: dict[str, bool] = {}
    for key, items in groups:
        is_merged = len(items) > 1
        r_list = [
            float(np.clip((ch.acoustic.tubes[0].inner_diameter_mm if ch.acoustic.tubes else 1.5) * 0.5 + 0.16, 0.48, 1.25))
            for ch in items
        ]
        if len(r_list) == 1:
            desired_radii.append(r_list[0])
        else:
            desired_radii.append(float(np.clip(np.sqrt(sum(r * r for r in r_list)) * 0.85, 0.65, 1.35)))
        for ch in items:
            ch_id_to_group_key[ch.id] = key
            ch_id_to_is_merged[ch.id] = is_merged

    nozzle_r = max(float(nozzle_inner_diameter_mm) * 0.5, 1.4)
    packed_ports = pack_nozzle_bores(nozzle_r * 0.88, desired_radii, wall_margin_mm=0.14, bore_gap_mm=0.14) if groups else []
    nu, nv, _ = _nozzle_basis(nozzle_dir)
    nz = np.asarray(nozzle_pos, dtype=float)
    port_positions_3d = [nz + float(u) * nu + float(v) * nv for u, v, _ in packed_ports]
    port_uv_dirs = []
    for u, v, _ in packed_ports:
        puv = np.array([float(u), float(v)], dtype=float)
        n = float(np.linalg.norm(puv))
        port_uv_dirs.append(puv / max(n, 1e-3))

    return {
        "groups": groups,
        "packed_ports": packed_ports,
        "port_positions_3d": port_positions_3d,
        "port_uv_dirs": port_uv_dirs,
        "nu": nu,
        "nv": nv,
        "ch_id_to_group_key": ch_id_to_group_key,
        "ch_id_to_is_merged": ch_id_to_is_merged,
    }


def assign_non_crossing_ports(
    driver_positions: list[np.ndarray],
    nozzle_pos: np.ndarray,
    nozzle_dir: np.ndarray,
    packed_ports: list[tuple[float, float, float]],
) -> list[int]:
    """Return permutation mapping driver `i` -> port index `perm[i]` minimizing lateral crossing."""
    n = len(driver_positions)
    if n == 0 or len(packed_ports) != n:
        return list(range(n))
    u, v, _ = _nozzle_basis(nozzle_dir)
    nz = np.asarray(nozzle_pos, dtype=float)
    drv_uv = [np.array([float(np.dot(p - nz, u)), float(np.dot(p - nz, v))]) for p in driver_positions]
    port_uv = [np.array([float(pt[0]), float(pt[1])]) for pt in packed_ports]

    # Normalize direction vectors so lateral sector alignment dominates
    drv_dir_uv = [d / max(float(np.linalg.norm(d)), 1e-3) for d in drv_uv]
    port_dir_uv = [p / max(float(np.linalg.norm(p)), 1e-3) for p in port_uv]

    if n <= 6:
        best_perm = tuple(range(n))
        best_cost = 1e18
        for perm in itertools.permutations(range(n)):
            cost = sum(float(np.sum((drv_dir_uv[i] - port_dir_uv[perm[i]]) ** 2)) for i in range(n))
            if cost < best_cost:
                best_cost = cost
                best_perm = perm
        return list(best_perm)

    # Greedy sector match for > 6 drivers
    used: set[int] = set()
    out: list[int] = []
    for i in range(n):
        best_j = min(
            (j for j in range(n) if j not in used),
            key=lambda j: float(np.sum((drv_dir_uv[i] - port_dir_uv[j]) ** 2)),
        )
        used.add(best_j)
        out.append(best_j)
    return out


def _euler_rotation_3x3(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = np.deg2rad([rx_deg, ry_deg, rz_deg])
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    mx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=float)
    my = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=float)
    mz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    return mz @ my @ mx


def build_compact_driver_rotation(
    target_dir: np.ndarray,
    align_axis: str = "x",
    rot_x_deg: float = 0.0,
    rot_y_deg: float = 0.0,
    rot_z_deg: float = 0.0,
) -> np.ndarray:
    """Build a compact, cavity-friendly driver rotation matrix.

    - `align_axis == "z"` (DD / Planar): lies nearly flat in XY with only a gentle ~12 deg
      tilt toward the nozzle so tall diaphragms don't waste cavity height.
    - `align_axis == "x"` (BA / EST / BCD): lies flat horizontally with spout `+X` aimed
      toward the nozzle in XY (slight Z lead) so flexible sound bores curve naturally upward.
    """
    td = np.asarray(target_dir, dtype=float)
    norm = float(np.linalg.norm(td))
    if norm < 2.0:
        alpha = float(np.clip(norm / 2.0, 0.0, 1.0))
        d_raw = (td / norm if norm > 1e-6 else DEFAULT_NOZZLE_NORMAL) * alpha + DEFAULT_NOZZLE_NORMAL * (1.0 - alpha)
        d_norm = float(np.linalg.norm(d_raw))
        fwd = d_raw / d_norm if d_norm > 1e-6 else DEFAULT_NOZZLE_NORMAL.copy()
    else:
        fwd = td / norm

    if align_axis == "z":
        xy_len = float(np.hypot(fwd[0], fwd[1]))
        if xy_len > 1e-4:
            tilt = 0.22  # ~12.4 deg subtle tilt toward nozzle
            w = np.array([tilt * (fwd[0] / xy_len), tilt * (fwd[1] / xy_len), 1.0], dtype=float)
        else:
            w = np.array([0.0, 0.0, 1.0], dtype=float)
        w /= max(float(np.linalg.norm(w)), 1e-9)
        ref = np.array([0.0, 0.0, 1.0], dtype=float) if abs(w[2]) < 0.9 else np.array([1.0, 0.0, 0.0], dtype=float)
        u = np.cross(ref, w)
        u /= max(float(np.linalg.norm(u)), 1e-9)
        v = np.cross(w, u)
        rot = np.column_stack([u, v, w])
    else:
        horiz = np.array([fwd[0], fwd[1], 0.12 * fwd[2]], dtype=float)
        h_len = float(np.linalg.norm(horiz))
        x_ax = horiz / h_len if h_len > 1e-4 else np.array([1.0, 0.0, 0.0], dtype=float)
        up_ref = np.array([0.0, 0.0, 1.0], dtype=float) if abs(x_ax[2]) < 0.92 else np.array([0.0, 1.0, 0.0], dtype=float)
        y_ax = np.cross(up_ref, x_ax)
        y_ax /= max(float(np.linalg.norm(y_ax)), 1e-9)
        z_ax = np.cross(x_ax, y_ax)
        rot = np.column_stack([x_ax, y_ax, z_ax])

    if abs(rot_x_deg) > 1e-3 or abs(rot_y_deg) > 1e-3 or abs(rot_z_deg) > 1e-3:
        rot = rot @ _euler_rotation_3x3(rot_x_deg, rot_y_deg, rot_z_deg)
    return rot


def _est_spout_offset(driver: DriverSpec, length_mm: float) -> float:
    """Distance from the body centre to the nozzle tip, matching `driver_meshes._draw_est`."""
    if driver.spout_length_mm is not None:
        return 0.5 * length_mm + driver.spout_length_mm
    return max(0.5 * length_mm, 2.5) * 0.88 + 1.75


def _driver_spout_pose(
    ch: DriverChannel,
    origin: np.ndarray,
    port_center: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Mirror `driver_meshes.py` spout tip and outward unit direction for exact tube collision checks."""
    target = port_center - origin
    dtype_val = ch.driver.driver_type.value
    align = "z" if dtype_val in ("DD", "PLANAR") else "x"
    rot = build_compact_driver_rotation(
        target,
        align_axis=align,
        rot_x_deg=float(ch.placement.rot_x_deg),
        rot_y_deg=float(ch.placement.rot_y_deg),
        rot_z_deg=float(ch.placement.yaw_deg),
    )
    local_axis = np.array([0.0, 0.0, 1.0], dtype=float) if align == "z" else np.array([1.0, 0.0, 0.0], dtype=float)
    fwd = rot @ local_axis
    fwd /= max(float(np.linalg.norm(fwd)), 1e-9)
    if dtype_val == "DD":
        spout_offset = max(float(ch.driver.pkg_height_mm), 3.0) * 0.22 + 1.45
    elif dtype_val == "PLANAR":
        spout_offset = max(float(ch.driver.pkg_height_mm) * 0.5, 0.9) + 1.75
    elif dtype_val == "EST":
        spout_offset = _est_spout_offset(ch.driver, float(ch.driver.pkg_length_mm))
    elif dtype_val == "BCD":
        spout_offset = max(float(ch.driver.pkg_length_mm) * 0.5, 2.5)
    else:
        spout_offset = max(float(ch.driver.pkg_length_mm) * 0.5, 1.8) + 1.35
    return origin + fwd * spout_offset, fwd


def _tube_hits_aabb(
    tube_pts: np.ndarray,
    tube_r: float,
    box_lo: np.ndarray,
    box_hi: np.ndarray,
    clearance: float = 0.15,
) -> bool:
    """Return True if any interior tube sample comes closer than `tube_r + clearance` to an AABB."""
    if len(tube_pts) < 3:
        return False
    pts = tube_pts[1:-1]
    pad = float(tube_r) + float(clearance)
    if np.any(pts.max(axis=0) < box_lo - pad) or np.any(pts.min(axis=0) > box_hi + pad):
        return False
    clamped = np.clip(pts, box_lo[None, :], box_hi[None, :])
    diff = pts - clamped
    return bool(np.any(np.sum(diff * diff, axis=1) < (pad * pad)))


def _tubes_intersect(
    pts_a: np.ndarray,
    r_a: float,
    pts_b: np.ndarray,
    r_b: float,
    clearance: float = 0.08,
) -> bool:
    """Return True if two 3D tube centerlines come closer than `r_a + r_b + clearance`."""
    if len(pts_a) < 3 or len(pts_b) < 3:
        return False
    a = pts_a[1:-1]
    b = pts_b[1:-1]
    thresh = float(r_a) + float(r_b) + float(clearance)
    if np.any(a.max(axis=0) + thresh < b.min(axis=0)) or np.any(b.max(axis=0) + thresh < a.min(axis=0)):
        return False
    diffs = a[:, None, :] - b[None, :, :]
    d2 = np.sum(diffs * diffs, axis=2)
    return bool(np.any(d2 < thresh * thresh))


@dataclass
class LayoutAuditResult:
    """Results from checking 3D driver placement inside a shell template."""

    collisions: list[tuple[str, str]] = field(default_factory=list)
    out_of_bounds: list[str] = field(default_factory=list)
    channel_bore_lengths_mm: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    shared_nozzle_length_mm: Optional[float] = None


def _driver_aabb(ch: DriverChannel) -> tuple[np.ndarray, np.ndarray]:
    center = np.array([ch.placement.x_mm, ch.placement.y_mm, ch.placement.z_mm], dtype=float)
    pl = float(ch.driver.pkg_length_mm)
    pw = float(ch.driver.pkg_width_mm)
    ph = float(ch.driver.pkg_height_mm)
    if 45.0 <= (abs(float(ch.placement.rot_x_deg)) % 180.0) <= 135.0:
        pw, ph = ph, pw
    if 45.0 <= (abs(float(ch.placement.yaw_deg)) % 180.0) <= 135.0:
        pl, pw = pw, pl
    half = np.array([pl * 0.5, pw * 0.5, ph * 0.5], dtype=float)
    return center - half, center + half


def _aabb_overlaps(a_min: np.ndarray, a_max: np.ndarray, b_min: np.ndarray, b_max: np.ndarray) -> bool:
    return bool(np.all(a_min < b_max) and np.all(b_min < a_max))


def compute_bezier_bore_points(
    start: np.ndarray,
    end: np.ndarray,
    n_pts: int = 16,
    start_dir: Optional[np.ndarray] = None,
    end_dir: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Generate a smooth cubic Bezier centerline curve from driver spout to nozzle exit.

    When `start_dir` (driver spout unit axis) and/or `end_dir` (nozzle exit unit axis)
    are given, the curve leaves the spout and enters the nozzle tangentially (C1 continuity).
    """
    p0 = np.asarray(start, dtype=float)
    p3 = np.asarray(end, dtype=float)
    vec = p3 - p0
    dist = float(np.linalg.norm(vec))
    handle_len = float(np.clip(dist * 0.36, 1.4, 7.0))

    if start_dir is not None:
        sd = np.asarray(start_dir, dtype=float)
        sd_n = float(np.linalg.norm(sd))
        p1 = p0 + (sd / sd_n) * handle_len if sd_n > 1e-6 else p0 + np.array([vec[0] * 0.35, vec[1] * 0.35, vec[2] * 0.15])
    else:
        p1 = p0 + np.array([vec[0] * 0.35, vec[1] * 0.35, vec[2] * 0.15])

    if end_dir is not None:
        ed = np.asarray(end_dir, dtype=float)
        ed_n = float(np.linalg.norm(ed))
        p2 = p3 - (ed / ed_n) * handle_len if ed_n > 1e-6 else p0 + np.array([vec[0] * 0.72, vec[1] * 0.72, vec[2] * 0.85])
    else:
        p2 = p0 + np.array([vec[0] * 0.72, vec[1] * 0.72, vec[2] * 0.85])

    t = np.linspace(0.0, 1.0, max(n_pts, 4))[:, None]
    omt = 1.0 - t
    pts = (omt**3) * p0 + 3.0 * (omt**2) * t * p1 + 3.0 * omt * (t**2) * p2 + (t**3) * p3
    return pts


def _normalize_vec(vec: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=float)
    n = float(np.linalg.norm(arr))
    return arr / n if n > 1e-6 else fallback.copy()


def _cubic_bezier_segment(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, n_pts: int) -> np.ndarray:
    t = np.linspace(0.0, 1.0, max(n_pts, 4))[:, None]
    omt = 1.0 - t
    return (omt**3) * p0 + 3.0 * (omt**2) * t * p1 + 3.0 * omt * (t**2) * p2 + (t**3) * p3


def route_flexible_bore_curve(
    start: np.ndarray,
    end: np.ndarray,
    start_dir: Optional[np.ndarray] = None,
    end_dir: Optional[np.ndarray] = None,
    tube_r: float = 0.8,
    obstacle_boxes: Optional[list[tuple[np.ndarray, np.ndarray]]] = None,
    obstacle_tubes: Optional[list[tuple[np.ndarray, float]]] = None,
    n_pts: int = 24,
) -> np.ndarray:
    """Route a flexible CIEM sound-bore tube with smooth 60–90° bends and obstacle avoidance.

    Routes from driver spout `start` through a nozzle-throat waypoint `p_throat = end - L * end_dir`
    so tubes bundle cleanly into the nozzle collar while freely bending around neighboring drivers
    and tubes inside the cavity.
    """
    p0 = np.asarray(start, dtype=float)
    p_end = np.asarray(end, dtype=float)
    chord = p_end - p0
    total_dist = float(np.linalg.norm(chord))
    if total_dist < 1e-3:
        return np.repeat(p0[None, :], max(n_pts, 4), axis=0)

    chord_u = chord / total_dist
    sd = _normalize_vec(start_dir, chord_u) if start_dir is not None else chord_u
    ed = _normalize_vec(end_dir, DEFAULT_NOZZLE_NORMAL) if end_dir is not None else DEFAULT_NOZZLE_NORMAL.copy()

    # Nozzle-throat bundling waypoint sits right below the nozzle neck
    throat_len = float(np.clip(total_dist * 0.34, 2.0, 3.9))
    p_throat = p_end - ed * throat_len

    # Split sample count between cavity bend (p0 -> p_throat) and nozzle neck run (p_throat -> p_end)
    n_total = max(int(n_pts), 8)
    n_neck = max(4, n_total // 4)
    n_bend = max(6, n_total - n_neck + 1)

    # Neck segment stays straight/aligned inside the nozzle bore collar
    t_neck = np.linspace(0.0, 1.0, n_neck)[:, None]
    neck_pts = p_throat[None, :] * (1.0 - t_neck) + p_end[None, :] * t_neck

    def _build_direct_bend() -> np.ndarray:
        seg_len = float(np.linalg.norm(p_throat - p0))
        h1 = float(np.clip(seg_len * 0.26, 0.8, 2.6))
        h2 = float(np.clip(seg_len * 0.44, 1.0, 4.8))
        p1 = p0 + sd * h1
        p2 = p_throat - ed * h2
        bend = _cubic_bezier_segment(p0, p1, p2, p_throat, n_bend)
        return np.vstack([bend[:-1], neck_pts])

    def _build_deflected_bend(p_mid: np.ndarray) -> np.ndarray:
        mid_tan = _normalize_vec(p_throat - p0, chord_u)
        d1 = float(np.linalg.norm(p_mid - p0))
        d2 = float(np.linalg.norm(p_throat - p_mid))
        n1 = max(4, n_bend // 2 + 1)
        n2 = max(4, n_bend - n1 + 1)
        c1 = _cubic_bezier_segment(
            p0,
            p0 + sd * float(np.clip(d1 * 0.28, 0.7, 2.4)),
            p_mid - mid_tan * float(np.clip(d1 * 0.36, 0.7, 2.8)),
            p_mid,
            n1,
        )
        c2 = _cubic_bezier_segment(
            p_mid,
            p_mid + mid_tan * float(np.clip(d2 * 0.36, 0.7, 2.8)),
            p_throat - ed * float(np.clip(d2 * 0.44, 0.9, 3.6)),
            p_throat,
            n2,
        )
        return np.vstack([c1[:-1], c2[:-1], neck_pts])

    def _collision_cost(pts: np.ndarray) -> float:
        cost = 0.0
        if obstacle_boxes:
            for lo, hi in obstacle_boxes:
                if _tube_hits_aabb(pts, tube_r, lo, hi, clearance=0.14):
                    cost += 10.0
        if obstacle_tubes:
            for t_pts, t_r in obstacle_tubes:
                if _tubes_intersect(pts, tube_r, t_pts, t_r, clearance=0.08):
                    cost += 5.0
        return cost

    direct = _build_direct_bend()
    if (not obstacle_boxes and not obstacle_tubes) or _collision_cost(direct) == 0.0:
        return direct

    # Obstacle avoidance: try smooth lateral/vertical mid-waypoints around obstacles
    seg_vec = p_throat - p0
    seg_len = max(float(np.linalg.norm(seg_vec)), 1e-3)
    seg_u = seg_vec / seg_len
    ref = np.array([0.0, 0.0, 1.0]) if abs(seg_u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    lat = _normalize_vec(np.cross(ref, seg_u), np.array([1.0, 0.0, 0.0]))
    up = _normalize_vec(np.cross(seg_u, lat), np.array([0.0, 0.0, 1.0]))

    mid_base = 0.5 * (p0 + p_throat)
    dirs = [
        lat,
        -lat,
        up,
        -up,
        _normalize_vec(lat + up, lat),
        _normalize_vec(-lat + up, -lat),
        _normalize_vec(lat - up, lat),
        _normalize_vec(-lat - up, -lat),
    ]
    best_curve = direct
    best_score = _collision_cost(direct) * 100.0 + bezier_curve_length_mm(direct)
    for mag in (1.8, 2.8, 3.8, 4.8):
        found_free = False
        for d in dirs:
            cand = _build_deflected_bend(mid_base + d * mag)
            cc = _collision_cost(cand)
            score = cc * 100.0 + bezier_curve_length_mm(cand)
            if score < best_score:
                best_score = score
                best_curve = cand
            if cc == 0.0:
                found_free = True
        if found_free:
            break
    return best_curve


def bezier_curve_length_mm(pts: np.ndarray) -> float:
    """Compute polyline arc length [mm] of a 3D curve."""
    if len(pts) < 2:
        return 0.0
    diffs = np.diff(pts, axis=0)
    return float(np.sum(np.linalg.norm(diffs, axis=1)))


def _obb_overlaps(
    c_a: np.ndarray,
    rot_a: np.ndarray,
    half_a: np.ndarray,
    c_b: np.ndarray,
    rot_b: np.ndarray,
    half_b: np.ndarray,
) -> bool:
    """Exact 15-axis Separating Axis Theorem (SAT) overlap test between two 3D oriented boxes."""
    eps = 1e-6
    r = rot_a.T @ rot_b
    abs_r = np.abs(r) + eps
    t_world = c_b - c_a
    t = rot_a.T @ t_world

    # Test 3 axes of A
    for i in range(3):
        ra = half_a[i]
        rb = float(np.dot(half_b, abs_r[i]))
        if abs(float(t[i])) > ra + rb:
            return False
    # Test 3 axes of B
    for j in range(3):
        ra = float(np.dot(half_a, abs_r[:, j]))
        rb = half_b[j]
        if abs(float(np.dot(t, r[:, j]))) > ra + rb:
            return False
    # Test 9 cross-product axes A_i x B_j
    for i in range(3):
        i1, i2 = (i + 1) % 3, (i + 2) % 3
        for j in range(3):
            j1, j2 = (j + 1) % 3, (j + 2) % 3
            ra = half_a[i1] * abs_r[i2, j] + half_a[i2] * abs_r[i1, j]
            rb = half_b[j1] * abs_r[i, j2] + half_b[j2] * abs_r[i, j1]
            # (t . (A_i x B_j)) projected in A's frame
            proj = abs(float(t[i2] * r[i1, j] - t[i1] * r[i2, j]))
            if proj > ra + rb:
                return False
    return True


def _driver_solid_obbs(
    ch: DriverChannel,
    center: np.ndarray,
    aim_pt: np.ndarray,
    rot_z_deg_override: Optional[float] = None,
    pad_mm: float = 0.0,
    rot_x_deg_override: Optional[float] = None,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, float]]:
    """Return exact solid sub-OBBs `(world_center, rot_3x3, half_extents, radius)` matching 3D meshes.

    Dynamic Drivers (DD) include both the tilted basket/front dome and the protruding rear
    neodymium magnet yoke (`z_mag = -0.22 * h_total - 0.32 * h_total = -0.54 * h_total`).
    """
    c = np.asarray(center, dtype=float)
    rx = float(ch.placement.rot_x_deg if rot_x_deg_override is None else rot_x_deg_override)
    rz = float(ch.placement.yaw_deg if rot_z_deg_override is None else rot_z_deg_override)
    dtype_val = ch.driver.driver_type.value
    is_circ_bcd = dtype_val == "BCD" and abs(float(ch.driver.pkg_length_mm) - float(ch.driver.pkg_width_mm)) < 0.5
    align = "z" if (dtype_val in ("DD", "PLANAR") or is_circ_bcd) else "x"
    rot = build_compact_driver_rotation(
        np.asarray(aim_pt, dtype=float) - c,
        align_axis=align,
        rot_x_deg=rx,
        rot_y_deg=float(ch.placement.rot_y_deg),
        rot_z_deg=rz,
    )
    if dtype_val == "DD":
        r_outer = max(float(ch.driver.pkg_length_mm) * 0.5, 2.5)
        h_total = max(float(ch.driver.pkg_height_mm), 3.0)
        z_front = h_total * 0.22
        z_back = -h_total * 0.22
        r_mag = r_outer * 0.62
        z_mag = z_back - h_total * 0.32

        # Sub-OBB 1: basket + front dome cap (local Z: [z_back, z_front + 0.42])
        b_z0 = z_back
        b_z1 = z_front + 0.42
        b_local_c = np.array([0.0, 0.0, 0.5 * (b_z0 + b_z1)], dtype=float)
        b_half = np.array([r_outer + pad_mm, r_outer + pad_mm, 0.5 * (b_z1 - b_z0) + pad_mm], dtype=float)
        b_world_c = c + rot @ b_local_c
        b_rad = float(np.linalg.norm(b_half))

        # Sub-OBB 2: rear stepped neodymium magnet yoke (local Z: [z_mag, z_back])
        m_local_c = np.array([0.0, 0.0, 0.5 * (z_mag + z_back)], dtype=float)
        m_half = np.array([r_mag + pad_mm, r_mag + pad_mm, 0.5 * (z_back - z_mag) + pad_mm], dtype=float)
        m_world_c = c + rot @ m_local_c
        m_rad = float(np.linalg.norm(m_half))
        return [(b_world_c, rot, b_half, b_rad), (m_world_c, rot, m_half, m_rad)]

    half = np.array([
        float(ch.driver.pkg_length_mm) * 0.5 + pad_mm,
        float(ch.driver.pkg_width_mm) * 0.5 + pad_mm,
        float(ch.driver.pkg_height_mm) * 0.5 + pad_mm,
    ], dtype=float)
    return [(c, rot, half, float(np.linalg.norm(half)))]


def _solid_obbs_overlap(
    obbs_a: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]],
    obbs_b: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]],
) -> bool:
    """Return True if any sub-OBB in `obbs_a` overlaps any sub-OBB in `obbs_b`."""
    for c_a, rot_a, h_a, r_a in obbs_a:
        for c_b, rot_b, h_b, r_b in obbs_b:
            r_sum = r_a + r_b
            diff = c_b - c_a
            if float(np.dot(diff, diff)) > r_sum * r_sum:
                continue
            if _obb_overlaps(c_a, rot_a, h_a, c_b, rot_b, h_b):
                return True
    return False


def _unit_solid_obbs(
    unit: dict,
    center: np.ndarray,
    port_pos: np.ndarray,
    yaw_deg: float,
    pad_mm: float = 0.0,
    rot_x_deg: Optional[float] = None,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, float]]:
    """Collect exact world-space solid sub-OBBs for a single driver or bonded adjacent cluster."""
    members: list[DriverChannel] = unit["members"]
    if len(members) == 1:
        return _driver_solid_obbs(
            members[0], center, port_pos, rot_z_deg_override=yaw_deg, pad_mm=pad_mm, rot_x_deg_override=rot_x_deg
        )
    positions = _unpack_cluster_positions(
        members, center, port_pos, yaw_deg=float(yaw_deg), mode=unit["mode"], gap_mm=float(unit["gap"])
    )
    out: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = []
    for m, pos in zip(members, positions):
        aim_pt = port_pos + (pos - center)
        out.extend(_driver_solid_obbs(m, pos, aim_pt, rot_z_deg_override=yaw_deg, pad_mm=pad_mm, rot_x_deg_override=rot_x_deg))
    return out


def audit_driver_layout(
    project: IEMProject,
    shell_summary: Optional[dict] = None,
) -> LayoutAuditResult:
    """Check driver-to-driver OBB collisions, shell bounds, and compute curved bore lengths."""
    result = LayoutAuditResult()
    active = [ch for ch in project.channels if ch.enabled]
    nozzle_exit = np.asarray(project.shell.nozzle_exit_mm, dtype=float)
    nozzle_dir = get_nozzle_normal(project)

    aabbs: list[tuple[DriverChannel, np.ndarray, np.ndarray]] = []
    for ch in with_transformers(active):
        lo, hi = _driver_aabb(ch)
        aabbs.append((ch, lo, hi))

    any_merged = bool(project.shared_nozzle.enabled) and any(
        ch.acoustic.merge_group and ch.acoustic.merge_group != "Direct"
        for ch in active
    )
    shared_throat_mm = float(project.shared_nozzle.length_mm) if any_merged else 0.0
    if any_merged:
        result.shared_nozzle_length_mm = shared_throat_mm

    port_specs = build_nozzle_port_specs(
        active,
        nozzle_exit,
        nozzle_dir,
        getattr(project.shell, "nozzle_inner_diameter_mm", 4.2),
    )
    groups = port_specs["groups"]
    packed_ports = port_specs["packed_ports"]
    nu, nv = port_specs["nu"], port_specs["nv"]
    group_centers = [
        np.mean(
            [np.array([c.placement.x_mm, c.placement.y_mm, c.placement.z_mm], dtype=float) for c in items],
            axis=0,
        )
        for _, items in groups
    ]
    port_order = assign_non_crossing_ports(group_centers, nozzle_exit, nozzle_dir, packed_ports) if groups else []
    ch_to_port_info: dict[str, tuple[np.ndarray, float]] = {}
    for (_, items), p_idx in zip(groups, port_order):
        u_off, v_off, r_port = packed_ports[p_idx]
        p_center = nozzle_exit + float(u_off) * nu + float(v_off) * nv
        for c in items:
            own_r = float(np.clip((c.acoustic.tubes[0].inner_diameter_mm if c.acoustic.tubes else 1.5) * 0.5 + 0.16, 0.48, 1.25))
            eff_r = min(own_r, r_port) * (0.72 if len(items) > 1 else 0.96)
            ch_to_port_info[c.id] = (p_center, eff_r)

    adj_members: dict[str, list[np.ndarray]] = {}
    for ch in active:
        ag = ch.placement.adjacent_group
        if ag:
            adj_members.setdefault(ag, []).append(
                np.array([ch.placement.x_mm, ch.placement.y_mm, ch.placement.z_mm], dtype=float)
            )
    adj_centers: dict[str, np.ndarray] = {
        ag: np.mean(pts, axis=0) for ag, pts in adj_members.items() if len(pts) >= 2
    }

    routed_tubes: list[tuple[str, np.ndarray, float]] = []
    for i, (ch, lo, hi) in enumerate(aabbs):
        if ch.driver.driver_type.value == "BCD":
            # Bone Conduction drivers couple directly to the shell wall (no sound-bore tube)
            continue
        center = 0.5 * (lo + hi)
        port_center, tube_r = ch_to_port_info.get(
            ch.id,
            (
                nozzle_exit,
                float(np.clip((ch.acoustic.tubes[0].inner_diameter_mm if ch.acoustic.tubes else 1.5) * 0.5 + 0.16, 0.48, 1.25)),
            ),
        )
        ag = ch.placement.adjacent_group
        aim_pt = nozzle_exit + (center - adj_centers[ag]) if (ag and ag in adj_centers) else port_center
        sp_pt, sp_dir = _driver_spout_pose(ch, center, aim_pt)
        other_boxes = [(b_lo, b_hi) for j, (_, b_lo, b_hi) in enumerate(aabbs) if j != i]
        curve = route_flexible_bore_curve(
            sp_pt - 0.35 * sp_dir,
            port_center - 0.28 * nozzle_dir,
            start_dir=sp_dir,
            end_dir=nozzle_dir,
            tube_r=tube_r,
            obstacle_boxes=other_boxes,
            obstacle_tubes=[(c_pts, c_r) for _, c_pts, c_r in routed_tubes],
            n_pts=18,
        )
        is_merged = any_merged and ch.acoustic.merge_group and ch.acoustic.merge_group != "Direct"
        if not is_merged:
            for prev_lbl, prev_pts, prev_r in routed_tubes:
                # Ignore the final 1.5 mm near the nozzle mouth where bores naturally converge
                c_mid = curve[:-3]
                p_mid = prev_pts[:-3]
                if len(c_mid) > 0 and len(p_mid) > 0:
                    d_mat = np.linalg.norm(c_mid[:, None, :] - p_mid[None, :, :], axis=-1)
                    if float(np.min(d_mat)) < (tube_r + prev_r - 0.15):
                        result.warnings.append(f"Tube clearance: '{ch.label}' approaches '{prev_lbl}'")
        routed_tubes.append((ch.label, curve, tube_r))
        dist = bezier_curve_length_mm(curve)
        if is_merged:
            result.channel_bore_lengths_mm[ch.id] = max(round(dist - shared_throat_mm, 2), 2.0)
        else:
            result.channel_bore_lengths_mm[ch.id] = max(round(dist, 2), 3.0)

    ko_list = keepout_bodies(project)
    check_aabbs = [*aabbs, *[(kb, *_driver_aabb(kb)) for kb in ko_list]]
    solid_obbs: list[list[tuple[np.ndarray, np.ndarray, np.ndarray, float]]] = []
    for ch, lo, hi in check_aabbs:
        center = 0.5 * (lo + hi)
        port_center = ch_to_port_info[ch.id][0] if ch.id in ch_to_port_info else nozzle_exit
        ag = ch.placement.adjacent_group
        aim_pt = nozzle_exit + (center - adj_centers[ag]) if (ag and ag in adj_centers) else port_center
        solid_obbs.append(_driver_solid_obbs(ch, center, aim_pt))

    for i in range(len(check_aabbs)):
        ch_a = check_aabbs[i][0]
        for j in range(i + 1, len(check_aabbs)):
            ch_b = check_aabbs[j][0]
            if _solid_obbs_overlap(solid_obbs[i], solid_obbs[j]):
                result.collisions.append((ch_a.label, ch_b.label))
                result.warnings.append(f"Collision: '{ch_a.label}' overlaps '{ch_b.label}'")

    cavity_field = None
    if shell_summary:
        raw_v = shell_summary.get("mesh_vertices")
        raw_f = shell_summary.get("mesh_faces")
        if raw_v is not None and raw_f is not None and len(raw_f) > 0:
            try:
                from .layout_optimizer import build_cavity_field

                cavity_field = build_cavity_field(
                    np.asarray(raw_v, dtype=float),
                    np.asarray(raw_f, dtype=np.int64),
                    nozzle_exit,
                    nozzle_dir,
                )
            except Exception:
                cavity_field = None

    if cavity_field is not None:
        for ch, lo, hi in check_aabbs:
            # Sample the 8 corners of the body AABB inside the hollow shell's SDF
            corners = np.array(
                [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
                dtype=float,
            )
            c_min = float(np.min(cavity_field.sample(corners)))
            if c_min < -0.35:
                result.out_of_bounds.append(ch.label)
                result.warnings.append(f"Out of cavity: '{ch.label}' protrudes outside shell wall ({c_min:.2f} mm)")
    elif shell_summary and "bounds_min" in shell_summary and "bounds_max" in shell_summary:
        s_min = np.asarray(shell_summary["bounds_min"], dtype=float)
        s_max = np.asarray(shell_summary["bounds_max"], dtype=float)
        for ch, lo, hi in check_aabbs:
            if np.any(lo < s_min) or np.any(hi > s_max):
                result.out_of_bounds.append(ch.label)
                result.warnings.append(f"Out of bounds: '{ch.label}' extends outside shell bbox")

    return result


def _build_z_band_envelopes(
    pts: np.ndarray,
    n_bands: int = 16,
    wall_margin_mm: float = 1.2,
) -> list[tuple[float, float, np.ndarray, np.ndarray]]:
    """Slice shell surface points into Z bands and return shrunk XY interior bounds per band."""
    z_min, z_max = float(pts[:, 2].min()), float(pts[:, 2].max())
    edges = np.linspace(z_min, z_max, n_bands + 1)
    bands: list[tuple[float, float, np.ndarray, np.ndarray]] = []
    for i in range(n_bands):
        z0, z1 = float(edges[i]), float(edges[i + 1])
        mask = (pts[:, 2] >= z0 - 0.35) & (pts[:, 2] <= z1 + 0.35)
        sub = pts[mask]
        if len(sub) < 12:
            continue
        xy_lo = np.percentile(sub[:, :2], 3, axis=0) + wall_margin_mm
        xy_hi = np.percentile(sub[:, :2], 97, axis=0) - wall_margin_mm
        if np.all(xy_hi > xy_lo):
            bands.append((z0, z1, xy_lo, xy_hi))
    return bands


def _inside_z_bands(
    lo: np.ndarray,
    hi: np.ndarray,
    bands: list[tuple[float, float, np.ndarray, np.ndarray]],
) -> bool:
    """Return True if the box [lo, hi] fits inside every overlapping Z-band XY envelope."""
    matched = 0
    for z0, z1, xy_lo, xy_hi in bands:
        if hi[2] < z0 or lo[2] > z1:
            continue
        matched += 1
        if lo[0] < xy_lo[0] or hi[0] > xy_hi[0] or lo[1] < xy_lo[1] or hi[1] > xy_hi[1]:
            return False
    return matched > 0


def _build_cavity_height_map(
    verts: np.ndarray,
    faces: np.ndarray,
    grid_n: int = 18,
    wall_margin_mm: float = 0.55,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact hollow-cavity `(z_floor, z_ceil)` height maps via vertical Z-ray casting."""
    if is_native_enabled():
        native_map = native_build_cavity_height_map(verts, faces, grid_n=grid_n, wall_margin_mm=wall_margin_mm)
        if native_map is not None:
            return native_map
    v = np.asarray(verts, dtype=float)
    f = np.asarray(faces, dtype=np.int64)
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    tri_xmin = np.minimum(np.minimum(v0[:, 0], v1[:, 0]), v2[:, 0])
    tri_xmax = np.maximum(np.maximum(v0[:, 0], v1[:, 0]), v2[:, 0])
    tri_ymin = np.minimum(np.minimum(v0[:, 1], v1[:, 1]), v2[:, 1])
    tri_ymax = np.maximum(np.maximum(v0[:, 1], v1[:, 1]), v2[:, 1])

    xs = np.linspace(float(v[:, 0].min()) + 0.5, float(v[:, 0].max()) - 0.5, grid_n)
    ys = np.linspace(float(v[:, 1].min()) + 0.5, float(v[:, 1].max()) - 0.5, grid_n)
    z_floor = np.full((grid_n, grid_n), np.nan, dtype=float)
    z_ceil = np.full((grid_n, grid_n), np.nan, dtype=float)

    for ix, px in enumerate(xs):
        xm = (tri_xmin <= px) & (tri_xmax >= px)
        if not np.any(xm):
            continue
        for iy, py in enumerate(ys):
            idx = np.where(xm & (tri_ymin <= py) & (tri_ymax >= py))[0]
            if idx.size == 0:
                continue
            a, b, c = v0[idx], v1[idx], v2[idx]
            d00 = (b[:, 0] - a[:, 0]) * (py - a[:, 1]) - (b[:, 1] - a[:, 1]) * (px - a[:, 0])
            d11 = (c[:, 0] - b[:, 0]) * (py - b[:, 1]) - (c[:, 1] - b[:, 1]) * (px - b[:, 0])
            d22 = (a[:, 0] - c[:, 0]) * (py - c[:, 1]) - (a[:, 1] - c[:, 1]) * (px - c[:, 0])
            hit = ((d00 >= 0.0) & (d11 >= 0.0) & (d22 >= 0.0)) | ((d00 <= 0.0) & (d11 <= 0.0) & (d22 <= 0.0))
            if not np.any(hit):
                continue
            a, b, c = a[hit], b[hit], c[hit]
            det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
            valid = np.abs(det) > 1e-12
            if not np.any(valid):
                continue
            a, b, c, det = a[valid], b[valid], c[valid], det[valid]
            u = ((px - a[:, 0]) * (c[:, 1] - a[:, 1]) - (py - a[:, 1]) * (c[:, 0] - a[:, 0])) / det
            w = ((b[:, 0] - a[:, 0]) * (py - a[:, 1]) - (b[:, 1] - a[:, 1]) * (px - a[:, 0])) / det
            zs = np.sort(a[:, 2] + u * (b[:, 2] - a[:, 2]) + w * (c[:, 2] - a[:, 2]))

            # Deduplicate triangle-edge double hits within 0.15 mm
            uniq = [float(zs[0])]
            for zv in zs[1:]:
                if float(zv) - uniq[-1] > 0.15:
                    uniq.append(float(zv))

            if len(uniq) >= 4:
                # Inner floor = uniq[1], main cavity inner ceiling = uniq[2]
                lo_z = uniq[1] + wall_margin_mm
                hi_z = uniq[2] - wall_margin_mm
            elif len(uniq) == 2:
                lo_z = uniq[0] + max(wall_margin_mm, 1.2)
                hi_z = uniq[1] - max(wall_margin_mm, 1.2)
            else:
                continue

            if hi_z > lo_z + 1.0:
                z_floor[ix, iy] = lo_z
                z_ceil[ix, iy] = hi_z
    return xs, ys, z_floor, z_ceil


def _rotated_driver_corners(
    ch: DriverChannel,
    origin: np.ndarray,
    nozzle: np.ndarray,
    pad_mm: float = 0.35,
) -> np.ndarray:
    """Compute the 8 world-space corners of a driver's compact oriented box matching 3D rendering."""
    target = nozzle - origin
    dtype_val = ch.driver.driver_type.value
    is_circ_bcd = dtype_val == "BCD" and abs(float(ch.driver.pkg_length_mm) - float(ch.driver.pkg_width_mm)) < 0.5
    align = "z" if (dtype_val in ("DD", "PLANAR") or is_circ_bcd) else "x"
    rot = build_compact_driver_rotation(
        target,
        align_axis=align,
        rot_x_deg=float(ch.placement.rot_x_deg),
        rot_y_deg=float(ch.placement.rot_y_deg),
        rot_z_deg=float(ch.placement.yaw_deg),
    )

    if dtype_val == "DD":
        r_outer = max(float(ch.driver.pkg_length_mm) * 0.5, 2.5)
        h_total = max(float(ch.driver.pkg_height_mm), 3.0)
        z_front = h_total * 0.22
        z_back = -h_total * 0.22
        r_mag = r_outer * 0.62
        z_mag = z_back - h_total * 0.32
        pts_local = []
        for rr, rz in (
            (r_outer + pad_mm, z_front + 0.16 + pad_mm),
            (r_outer * 0.94 + pad_mm, z_back - pad_mm),
            (r_mag + pad_mm, z_mag - pad_mm),
        ):
            for ai in range(8):
                ang = (2.0 * np.pi * ai) / 8.0
                pts_local.append([rr * np.cos(ang), rr * np.sin(ang), rz])
        pts_local.append([0.0, 0.0, z_front + 0.42 + pad_mm])
        local = np.asarray(pts_local, dtype=float)
    elif is_circ_bcd:
        r_outer = max(float(ch.driver.pkg_length_mm) * 0.5, 2.0)
        hz = float(ch.driver.pkg_height_mm) * 0.5 + pad_mm
        pts_local = []
        for rz in (-hz, hz):
            for ai in range(8):
                ang = (2.0 * np.pi * ai) / 8.0
                pts_local.append([(r_outer + pad_mm) * np.cos(ang), (r_outer + pad_mm) * np.sin(ang), rz])
        local = np.asarray(pts_local, dtype=float)
    else:
        hx = ch.driver.pkg_length_mm * 0.5 + pad_mm
        hy = ch.driver.pkg_width_mm * 0.5 + pad_mm
        hz = ch.driver.pkg_height_mm * 0.5 + pad_mm
        local = np.array(
            [[sx * hx, sy * hy, sz * hz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)],
            dtype=float,
        )
    return origin[None, :] + (local @ rot.T)


def _box_fits_inside_cavity(
    points: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    z_floor: np.ndarray,
    z_ceil: np.ndarray,
) -> bool:
    """Return True if every point lies strictly between inner floor and ceiling across nearby grid cells."""
    gn_x, gn_y = len(xs), len(ys)
    dx = float(xs[1] - xs[0]) if gn_x > 1 else 1.0
    dy = float(ys[1] - ys[0]) if gn_y > 1 else 1.0
    x0, y0 = float(xs[0]), float(ys[0])
    for pt in points:
        fx = (float(pt[0]) - x0) / dx
        fy = (float(pt[1]) - y0) / dy
        if fx < 0.0 or fy < 0.0 or fx > gn_x - 1.001 or fy > gn_y - 1.001:
            return False
        ix0, iy0 = int(np.floor(fx)), int(np.floor(fy))
        for ix in (ix0, min(ix0 + 1, gn_x - 1)):
            for iy in (iy0, min(iy0 + 1, gn_y - 1)):
                zf = z_floor[ix, iy]
                zc = z_ceil[ix, iy]
                if not (np.isfinite(zf) and np.isfinite(zc)):
                    return False
                if float(pt[2]) < zf or float(pt[2]) > zc:
                    return False
    return True


def _cavity_field_for(shell_summary: Optional[dict], nozzle: np.ndarray, nozzle_dir: np.ndarray):
    """Cached `CavityField` of the loaded shell mesh (None when it has no enclosed cavity)."""
    if shell_summary is None or shell_summary.get("mesh_vertices") is None or shell_summary.get("mesh_faces") is None:
        return None
    from .layout_optimizer import build_cavity_field

    key = tuple(np.round(np.concatenate([nozzle, nozzle_dir]), 4))
    cache = shell_summary.setdefault("_cavity_field_cache", {})
    if key not in cache:
        cache[key] = build_cavity_field(shell_summary["mesh_vertices"], shell_summary["mesh_faces"], nozzle, nozzle_dir)
    return cache[key]


def _auto_pack_global(
    project: IEMProject,
    work: IEMProject,
    active: list[DriverChannel],
    shell_summary: Optional[dict],
    clearance_mm: float,
    target_bore_lengths_mm: Optional[dict[str, float]],
) -> Optional[tuple[bool, IEMProject, str]]:
    """Pack with the global optimizer; None when the shell gives no usable cavity field."""
    nozzle = np.asarray((work.shell.nozzle_exit_mm + [0.0, 0.0, 0.0])[:3], dtype=float)
    nozzle_dir = get_nozzle_normal(work)
    cavity = _cavity_field_for(shell_summary, nozzle, nozzle_dir)
    if cavity is None:
        return None
    from .layout_optimizer import LayoutModel, Tolerances, carve_keepouts_from_cavity, optimize_layout

    ko_list = keepout_bodies(project)
    if ko_list:
        cavity = carve_keepouts_from_cavity(cavity, ko_list)

    buckets: dict[str, list[int]] = {}
    for i, ch in enumerate(active):
        buckets.setdefault(ch.placement.adjacent_group or f"\0{i}", []).append(i)
    units = [
        sorted(idx, key=lambda i: (int(active[i].placement.adjacent_order), active[i].id)) for idx in buckets.values()
    ]
    tol = Tolerances()
    model = LayoutModel(
        active,
        cavity,
        nozzle,
        nozzle_dir,
        build_nozzle_port_specs(active, nozzle, nozzle_dir, getattr(work.shell, "nozzle_inner_diameter_mm", 4.2)),
        target_bore_lengths_mm,
        tol=replace(tol, gap_pref=max(float(clearance_mm), tol.gap_min)),
        units=units,
    )
    sol = optimize_layout(model)
    for ch, pos, deg in zip(active, sol.pos_mm, sol.euler_deg):
        ch.placement.x_mm, ch.placement.y_mm, ch.placement.z_mm = (float(v) for v in pos)
        ch.placement.rot_x_deg, ch.placement.rot_y_deg, ch.placement.yaw_deg = (float(v) for v in deg)
    if sol.feasible:
        audit = audit_driver_layout(work, shell_summary)
        if not audit.collisions and not audit.out_of_bounds:
            return True, work, ""
    label = active[model.worst_channel(sol.pos_mm, np.radians(sol.euler_deg))].label
    msg = f"自動配置を中止しました: '{label}' をシェル内部へはみ出し・干渉なしで収められません。"
    return False, project.model_copy(deep=True), msg


def auto_pack_drivers_checked(
    project: IEMProject,
    shell_summary: Optional[dict] = None,
    clearance_mm: float = 0.6,
    target_bore_lengths_mm: Optional[dict[str, float]] = None,
) -> tuple[bool, IEMProject, str]:
    """Arrange enabled drivers inside the curved hollow shell cavity with zero poke-through.

    When a real 3D shell mesh (`cavity_map`) is loaded and a driver cannot fit inside the
    cavity without poking out or colliding, aborts immediately and returns
    `(False, original_copy, japanese_error_message)`.
    """
    work = project.model_copy(deep=True)
    active = with_transformers([ch for ch in work.channels if ch.enabled])
    if not active:
        return True, work, ""

    solved = _auto_pack_global(project, work, active, shell_summary, clearance_mm, target_bore_lengths_mm)
    if solved is not None:
        return solved

    # No enclosed cavity could be derived from the shell: grid search on height map / bounding box
    cavity_map = None
    if shell_summary is not None and shell_summary.get("mesh_vertices") is not None and shell_summary.get("mesh_faces") is not None:
        cache_key = (20, 0.45)
        cache_dict = shell_summary.setdefault("_cavity_height_map_cache", {})
        cavity_map = cache_dict.get(cache_key)
        if cavity_map is None:
            cavity_map = _build_cavity_height_map(
                shell_summary["mesh_vertices"],
                shell_summary["mesh_faces"],
                grid_n=cache_key[0],
                wall_margin_mm=cache_key[1],
            )
            cache_dict[cache_key] = cavity_map

    shell_pts: Optional[np.ndarray] = None
    if shell_summary is not None:
        raw_v = shell_summary.get("mesh_vertices")
        if raw_v is None:
            raw_v = shell_summary.get("sample_points")
        if raw_v is not None and len(raw_v) >= 40:
            shell_pts = np.asarray(raw_v, dtype=float)

    bands = _build_z_band_envelopes(shell_pts, n_bands=16, wall_margin_mm=1.2) if shell_pts is not None else []

    if shell_summary and "center_mm" in shell_summary:
        cx, cy, cz = [float(v) for v in shell_summary["center_mm"]]
        dx, dy, dz = [float(v) for v in shell_summary["dimensions_mm"]]
        s_min = np.array([cx - dx * 0.42, cy - dy * 0.42, cz - dz * 0.42])
        s_max = np.array([cx + dx * 0.42, cy + dy * 0.42, cz + dz * 0.42])
    else:
        s_min = np.array([-8.0, -8.0, -6.0])
        s_max = np.array([12.0, 12.0, 10.0])

    nozzle = np.asarray((work.shell.nozzle_exit_mm + [0.0, 0.0, 0.0])[:3], dtype=float)
    nozzle_dir = get_nozzle_normal(work)
    port_specs = build_nozzle_port_specs(
        active,
        nozzle,
        nozzle_dir,
        getattr(work.shell, "nozzle_inner_diameter_mm", 4.2),
    )
    packed_ports_list: list[tuple[float, float, float]] = port_specs["packed_ports"]
    port_positions_3d: list[np.ndarray] = port_specs["port_positions_3d"]
    port_uv_dirs: list[np.ndarray] = port_specs["port_uv_dirs"]
    port_nu: np.ndarray = port_specs["nu"]
    port_nv: np.ndarray = port_specs["nv"]
    ch_id_to_port_key: dict[str, str] = port_specs["ch_id_to_group_key"]
    ch_id_to_is_merged: dict[str, bool] = port_specs["ch_id_to_is_merged"]

    def _pt_uv_dir(pt: np.ndarray) -> np.ndarray:
        d = pt - nozzle
        uv = np.array([float(np.dot(d, port_nu)), float(np.dot(d, port_nv))], dtype=float)
        n = float(np.linalg.norm(uv))
        return uv / max(n, 1e-3)

    def _select_free_ports(
        ref_pt: np.ndarray,
        used_indices: set[int],
        max_count: int = 2,
    ) -> list[int]:
        free = [i for i in range(len(packed_ports_list)) if i not in used_indices]
        if not free:
            return []
        ref_uv = _pt_uv_dir(ref_pt)
        free.sort(key=lambda i: float(np.sum((ref_uv - port_uv_dirs[i]) ** 2)))
        return free[:max_count]

    # Group enabled channels into pack units so bonded adjacent clusters move together
    adj_buckets: dict[str, list[DriverChannel]] = {}
    for ch in active:
        ag = ch.placement.adjacent_group
        if ag:
            adj_buckets.setdefault(ag, []).append(ch)

    units: list[dict] = []
    seen_groups: set[str] = set()
    for ch in active:
        ag = ch.placement.adjacent_group
        if ag and len(adj_buckets.get(ag, ())) >= 2:
            if ag in seen_groups:
                continue
            seen_groups.add(ag)
            members = sorted(adj_buckets[ag], key=lambda m: (int(m.placement.adjacent_order), m.id))
            mode = members[0].placement.adjacent_mode if members[0].placement.adjacent_mode == "stack" else "side"
            gap = float(members[0].placement.adjacent_gap_mm)
            if mode == "stack":
                pkg_l = max(float(m.driver.pkg_length_mm) for m in members)
                pkg_w = max(float(m.driver.pkg_width_mm) for m in members)
                pkg_h = sum(float(m.driver.pkg_height_mm) for m in members) + gap * (len(members) - 1)
            else:
                pkg_l = max(float(m.driver.pkg_length_mm) for m in members)
                pkg_w = sum(float(m.driver.pkg_width_mm) for m in members) + gap * (len(members) - 1)
                pkg_h = max(float(m.driver.pkg_height_mm) for m in members)
            units.append({
                "members": members,
                "mode": mode,
                "gap": gap,
                "pkg_l": pkg_l,
                "pkg_w": pkg_w,
                "pkg_h": pkg_h,
                "label": " + ".join(m.label for m in members),
            })
        else:
            units.append({
                "members": [ch],
                "mode": "side",
                "gap": 0.0,
                "pkg_l": float(ch.driver.pkg_length_mm),
                "pkg_w": float(ch.driver.pkg_width_mm),
                "pkg_h": float(ch.driver.pkg_height_mm),
                "label": ch.label,
            })

    # Sort largest package volume first so woofer / DD / clusters secure the widest deep cavity
    units.sort(key=lambda u: u["pkg_l"] * u["pkg_w"] * u["pkg_h"], reverse=True)
    placed_boxes: list[tuple[np.ndarray, np.ndarray]] = [_driver_aabb(kb) for kb in keepout_bodies(project)]
    placed_tubes: list[tuple[np.ndarray, float]] = []
    center = 0.5 * (s_min + s_max)

    if cavity_map is not None:
        cm_xs_g, cm_ys_g, cm_zf_g, cm_zc_g = cavity_map
        valid_g = np.isfinite(cm_zf_g) & np.isfinite(cm_zc_g) & (cm_zc_g > cm_zf_g + 0.5)
        if np.any(valid_g):
            vx, vy = np.nonzero(valid_g)
            xs = np.linspace(float(cm_xs_g[vx.min()]), float(cm_xs_g[vx.max()]), 15)
            ys = np.linspace(float(cm_ys_g[vy.min()]), float(cm_ys_g[vy.max()]), 15)
            z_lo = float(np.percentile(cm_zf_g[valid_g], 5)) + 0.6
            z_hi = float(np.percentile(cm_zc_g[valid_g], 95)) - 0.6
            zs = np.linspace(z_lo, max(z_hi, z_lo + 1.0), 17)
        else:
            xs = np.linspace(s_min[0] + 1.0, s_max[0] - 1.0, 15)
            ys = np.linspace(s_min[1] + 1.0, s_max[1] - 1.0, 15)
            zs = np.linspace(s_min[2] + 1.0, s_max[2] - 1.5, 17)
    else:
        xs = np.linspace(s_min[0] + 1.0, s_max[0] - 1.0, 15)
        ys = np.linspace(s_min[1] + 1.0, s_max[1] - 1.0, 15)
        zs = np.linspace(s_min[2] + 1.0, s_max[2] - 1.5, 17)
    gx_m, gy_m, gz_m = np.meshgrid(xs, ys, zs, indexing="ij")
    all_pts_arr = np.column_stack([gx_m.ravel(), gy_m.ravel(), gz_m.ravel()]).astype(np.float64)
    all_pts = [(float(x), float(y), float(z)) for x, y, z in all_pts_arr]

    def _sort_grid_np(target_pt: np.ndarray, desired_len: Optional[float]) -> np.ndarray:
        d_target_sq = np.sum((all_pts_arr - target_pt[None, :]) ** 2, axis=1)
        if desired_len is None:
            order = np.argsort(d_target_sq)
        else:
            d_noz = np.linalg.norm(all_pts_arr - nozzle[None, :], axis=1)
            order = np.argsort(((d_noz - desired_len) ** 2) + 0.15 * d_target_sq)
        return np.ascontiguousarray(all_pts_arr[order], dtype=np.float64)

    def _grid_sort_key(pt: tuple[float, float, float], target_pt: np.ndarray, desired_len: Optional[float]) -> float:
        d_target_sq = (pt[0] - target_pt[0]) ** 2 + (pt[1] - target_pt[1]) ** 2 + (pt[2] - target_pt[2]) ** 2
        if desired_len is None:
            return d_target_sq
        d_noz = float(np.sqrt((pt[0] - nozzle[0]) ** 2 + (pt[1] - nozzle[1]) ** 2 + (pt[2] - nozzle[2]) ** 2))
        return ((d_noz - desired_len) ** 2) + 0.15 * d_target_sq

    def _unit_desired_len(members: list[DriverChannel]) -> Optional[float]:
        if not target_bore_lengths_mm:
            return None
        vals = [float(target_bore_lengths_mm[m.id]) for m in members if m.id in target_bore_lengths_mm]
        return float(np.mean(vals)) if vals else None

    def _apply_unit_placement(unit: dict, nc: np.ndarray, yaw_deg: float, rot_x_deg: float = 0.0) -> None:
        members: list[DriverChannel] = unit["members"]
        if len(members) == 1:
            m = members[0]
            m.placement.x_mm = round(float(nc[0]), 2)
            m.placement.y_mm = round(float(nc[1]), 2)
            m.placement.z_mm = round(float(nc[2]), 2)
            m.placement.rot_x_deg = float(rot_x_deg)
            m.placement.rot_y_deg = 0.0
            m.placement.yaw_deg = float(yaw_deg)
            return
        positions = _unpack_cluster_positions(
            members, nc, nozzle, yaw_deg=float(yaw_deg), mode=unit["mode"], gap_mm=float(unit["gap"])
        )
        for m, pos in zip(members, positions):
            m.placement.x_mm = round(float(pos[0]), 2)
            m.placement.y_mm = round(float(pos[1]), 2)
            m.placement.z_mm = round(float(pos[2]), 2)
            m.placement.rot_x_deg = float(rot_x_deg)
            m.placement.rot_y_deg = 0.0
            m.placement.yaw_deg = float(yaw_deg)

    # When a real 3D shell mesh is loaded, run C++20-accelerated recursive backtracking:
    # try multiple spatially diverse placements for large drivers (DD/woofer/clusters) until all fit.
    if cavity_map is not None and is_native_enabled():
        cm_xs, cm_ys, cm_zf, cm_zc = cavity_map
        prep: list[dict] = []
        for unit in units:
            members = unit["members"]
            ch = members[0]
            pkg_l, pkg_w, pkg_h = unit["pkg_l"], unit["pkg_w"], unit["pkg_h"]
            vol = pkg_l * pkg_w * pkg_h
            role_txt = " ".join(f"{m.driver.role} {m.label}".lower() for m in members)
            is_bcd_only = all(m.driver.driver_type.value == "BCD" for m in members)
            is_woofer = (not is_bcd_only) and (
                vol >= 220.0 or any(k in role_txt for k in ("woofer", "low", "sub")) or any(
                    m.driver.driver_type.value == "DD" for m in members
                )
            )
            is_tweeter = (not is_woofer) and (not is_bcd_only) and (
                vol < 95.0 or any(k in role_txt for k in ("high", "tweet", "super", "est"))
            )
            if is_bcd_only:
                w_nz = 0.12
                tz = s_min[2] + (s_max[2] - s_min[2]) * 0.62
                target = np.array([
                    center[0] * (1.0 - w_nz) + nozzle[0] * w_nz,
                    center[1] * (1.0 - w_nz) + nozzle[1] * w_nz,
                    tz,
                ])
            elif is_woofer:
                target = np.array([center[0], center[1] + 1.5, s_min[2] + (s_max[2] - s_min[2]) * 0.16])
            elif is_tweeter:
                w_nz = 0.58
                tz = s_min[2] + (s_max[2] - s_min[2]) * 0.58
                target = np.array([
                    center[0] * (1.0 - w_nz) + nozzle[0] * w_nz,
                    center[1] * (1.0 - w_nz) + nozzle[1] * w_nz,
                    tz,
                ])
            else:
                w_nz = 0.28
                tz = s_min[2] + (s_max[2] - s_min[2]) * 0.42
                target = np.array([
                    center[0] * (1.0 - w_nz) + nozzle[0] * w_nz,
                    center[1] * (1.0 - w_nz) + nozzle[1] * w_nz,
                    tz,
                ])
            desired_len = _unit_desired_len(members)
            role_w = 1.5 if is_tweeter else (0.25 if is_woofer else 0.8)
            grid_arr = _sort_grid_np(target, desired_len)
            half = np.array([
                pkg_l * 0.5 + clearance_mm * 0.5,
                pkg_w * 0.5 + clearance_mm * 0.5,
                pkg_h * 0.5 + clearance_mm * 0.5,
            ])
            dtype_vals = {m.driver.driver_type.value for m in members}
            if len(members) > 1 and len(dtype_vals) > 1:
                align_z = 0
            else:
                dtype_val = ch.driver.driver_type.value
                is_circ_bcd = dtype_val == "BCD" and abs(float(pkg_l) - float(pkg_w)) < 0.5
                align_z = (
                    2
                    if (dtype_val == "DD" and len(members) == 1)
                    else (1 if (dtype_val == "PLANAR" or (is_circ_bcd and len(members) == 1)) else 0)
                )
            if align_z == 2:
                spout_off = max(float(pkg_h), 3.0) * 0.22 + 1.45
            elif align_z == 1:
                spout_off = max(float(pkg_h) * 0.5, 0.9) + 1.75
            elif ch.driver.driver_type.value == "EST":
                spout_off = _est_spout_offset(ch.driver, float(pkg_l))
            elif ch.driver.driver_type.value == "BCD" and all(m.driver.driver_type.value == "BCD" for m in members):
                spout_off = max(float(pkg_l) * 0.5, 2.5)
            else:
                spout_off = max(float(pkg_l) * 0.5, 1.8) + 1.35
            non_bcd_radii = [
                float(np.clip((m.acoustic.tubes[0].inner_diameter_mm if m.acoustic.tubes else 1.5) * 0.5 + 0.16, 0.48, 1.25))
                for m in members
                if m.driver.driver_type.value != "BCD"
            ]
            ch_tube_r = max(non_bcd_radii) if non_bcd_radii else 0.0
            unit_port_keys: list[str] = []
            for m in members:
                pk = ch_id_to_port_key.get(m.id)
                if pk is not None and pk not in unit_port_keys:
                    unit_port_keys.append(pk)
            primary_port_key = unit_port_keys[0] if unit_port_keys else None
            is_unit_merged = any(ch_id_to_is_merged.get(m.id, False) for m in members)
            prep.append({
                "unit": unit,
                "ch": ch,
                "pkg_l": pkg_l,
                "pkg_w": pkg_w,
                "pkg_h": pkg_h,
                "grid": grid_arr,
                "target": target,
                "half": half,
                "align_z": align_z,
                "spout_off": spout_off,
                "tube_r": ch_tube_r,
                "desired_len": desired_len,
                "role_w": role_w,
                "port_key": primary_port_key,
                "unit_port_keys": unit_port_keys,
                "is_merged": is_unit_merged,
            })

        deepest_idx = -1
        deepest_label = units[0]["label"]
        has_bore_targets = bool(target_bore_lengths_mm)
        best_sol: Optional[list[tuple[np.ndarray, float, float]]] = None
        best_err = float("inf")
        sol_count = 0
        max_solutions = 24
        fine_pts_arr: Optional[np.ndarray] = None

        def _get_fine_grid_for(sp_item: dict) -> np.ndarray:
            nonlocal fine_pts_arr
            if fine_pts_arr is None:
                if cavity_map is not None:
                    c_xs_f, c_ys_f, c_zf_f, c_zc_f = cavity_map
                    v_f = np.isfinite(c_zf_f) & np.isfinite(c_zc_f) & (c_zc_f > c_zf_f + 0.5)
                    if np.any(v_f):
                        vx_f, vy_f = np.nonzero(v_f)
                        fxs = np.linspace(float(c_xs_f[vx_f.min()]), float(c_xs_f[vx_f.max()]), 21)
                        fys = np.linspace(float(c_ys_f[vy_f.min()]), float(c_ys_f[vy_f.max()]), 21)
                        z_lo_f = float(np.percentile(c_zf_f[v_f], 2)) + 0.4
                        z_hi_f = float(np.percentile(c_zc_f[v_f], 98)) - 0.4
                        fzs = np.linspace(z_lo_f, max(z_hi_f, z_lo_f + 1.0), 23)
                    else:
                        fxs = np.linspace(s_min[0] + 0.8, s_max[0] - 0.8, 21)
                        fys = np.linspace(s_min[1] + 0.8, s_max[1] - 0.8, 21)
                        fzs = np.linspace(s_min[2] + 0.8, s_max[2] - 1.2, 23)
                else:
                    fxs = np.linspace(s_min[0] + 0.8, s_max[0] - 0.8, 21)
                    fys = np.linspace(s_min[1] + 0.8, s_max[1] - 0.8, 21)
                    fzs = np.linspace(s_min[2] + 0.8, s_max[2] - 1.2, 23)
                fgx, fgy, fgz = np.meshgrid(fxs, fys, fzs, indexing="ij")
                fine_pts_arr = np.column_stack([fgx.ravel(), fgy.ravel(), fgz.ravel()]).astype(np.float64)
            cached_fg = sp_item.get("fine_grid")
            if cached_fg is None:
                t_pt = sp_item["target"]
                d_len = sp_item["desired_len"]
                d_t_sq = np.sum((fine_pts_arr - t_pt[None, :]) ** 2, axis=1)
                if d_len is None:
                    ord_f = np.argsort(d_t_sq)
                else:
                    d_nz = np.linalg.norm(fine_pts_arr - nozzle[None, :], axis=1)
                    ord_f = np.argsort(((d_nz - d_len) ** 2) + 0.15 * d_t_sq)
                cached_fg = np.ascontiguousarray(fine_pts_arr[ord_f], dtype=np.float64)
                sp_item["fine_grid"] = cached_fg
            return cached_fg

        def _run_bt_cascade(
            cl_mm: float,
            allow_yaw90: bool,
            allow_roll90: bool = False,
            diverse_search: bool = False,
            cav_map_override=None,
        ) -> Optional[list[tuple[np.ndarray, float, float]]]:
            nonlocal deepest_idx, deepest_label, best_sol, best_err, sol_count
            best_sol = None
            best_err = float("inf")
            sol_count = 0
            q_max_sols = max_solutions if has_bore_targets else 8
            c_xs, c_ys, c_zf, c_zc = cav_map_override if cav_map_override is not None else (cm_xs, cm_ys, cm_zf, cm_zc)
            deadline = time.perf_counter() + 1.5

            def _make_next_box(nc_pt: np.ndarray, half_c_v: np.ndarray, align_z_v: int, dd_extra: float) -> tuple[np.ndarray, np.ndarray]:
                if diverse_search and align_z_v in (1, 2):
                    # Use 0.78x XY core box so round rims don't falsely block corner pockets in C++ AABB;
                    # Python's 15-axis SAT OBB check still enforces exact full-radius collision freedom.
                    core_h = np.array([half_c_v[0] * 0.78, half_c_v[1] * 0.78, half_c_v[2]], dtype=float)
                    return (nc_pt - core_h, nc_pt + core_h)
                b_lo = nc_pt - half_c_v
                if dd_extra > 0.0:
                    b_lo = b_lo.copy()
                    b_lo[2] -= dd_extra
                return (b_lo, nc_pt + half_c_v)

            def _backtrack(
                idx: int,
                boxes: list[tuple[np.ndarray, np.ndarray]],
                tubes: list[tuple[np.ndarray, float, Optional[str]]],
                acc: list[tuple[np.ndarray, float, float]],
                err_so_far: float = 0.0,
                assigned_ports: Optional[dict[str, int]] = None,
                placed_obbs: Optional[list[list[tuple[np.ndarray, np.ndarray, np.ndarray, float]]]] = None,
            ) -> Optional[list[tuple[np.ndarray, float, float]]]:
                nonlocal deepest_idx, deepest_label, best_sol, best_err, sol_count
                if assigned_ports is None:
                    assigned_ports = {}
                if placed_obbs is None:
                    placed_obbs = []
                if time.perf_counter() > deadline or sol_count >= q_max_sols or err_so_far >= best_err:
                    return None
                if idx == len(prep):
                    sol_count += 1
                    if err_so_far < best_err:
                        best_err = err_so_far
                        best_sol = list(acc)
                    return best_sol

                sp = prep[idx]
                use_grid = _get_fine_grid_for(sp) if diverse_search else sp["grid"]
                desired_len_cur = sp["desired_len"]
                tr_c = sp["tube_r"]
                port_key = sp["port_key"]
                is_unit_merged = sp["is_merged"]
                dd_mag_extra = max(0.0, (0.54 * float(sp["pkg_h"]) + 0.55) - (0.5 * float(sp["pkg_h"]))) if sp["align_z"] == 2 else 0.0
                obb_pad = 0.0 if cl_mm <= 0.10 else min(float(cl_mm) * 0.25, 0.10)
                if has_bore_targets:
                    k = 28 if idx == 0 else (24 if idx == 1 else 20)
                    min_sep = 1.2
                elif diverse_search:
                    k = 36 if idx == 0 else (28 if idx == 1 else 20)
                    min_sep = 2.2 if idx == 0 else (1.6 if idx == 1 else 1.2)
                else:
                    k = 24 if idx == 0 else (16 if idx == 1 else (10 if idx == 2 and len(prep) >= 4 else 6))
                    min_sep = 1.2

                pl0, pw0, ph0 = float(sp["pkg_l"]), float(sp["pkg_w"]), float(sp["pkg_h"])
                can_roll = allow_roll90 and sp["align_z"] == 0 and len(sp["unit"]["members"]) == 1 and ph0 > pw0 + 0.4
                orient_trials: list[tuple[float, float, float, float, float]] = [(0.0, 0.0, pl0, pw0, ph0)]
                if can_roll:
                    orient_trials.append((0.0, 90.0, pl0, ph0, pw0))
                if allow_yaw90 and sp["align_z"] == 0 and abs(pl0 - pw0) > 0.5:
                    orient_trials.append((90.0, 0.0, pw0, pl0, ph0))
                if allow_yaw90 and can_roll:
                    orient_trials.append((90.0, 90.0, ph0, pl0, pw0))
                if allow_yaw90 and diverse_search and sp["align_z"] == 0:
                    orient_trials.append((45.0, 0.0, pl0, pw0, ph0))
                    orient_trials.append((-45.0, 0.0, pl0, pw0, ph0))

                # Dynamic nozzle-plane port selection: reuse assigned Way port, or pick top sector-aligned free ports
                if port_key is None or not packed_ports_list:
                    port_trials: list[tuple[Optional[int], np.ndarray, Optional[float]]] = [(None, nozzle, None)]
                elif port_key in assigned_ports:
                    pi = assigned_ports[port_key]
                    port_trials = [(pi, port_positions_3d[pi], packed_ports_list[pi][2])]
                else:
                    used_p = set(assigned_ports.values())
                    pick_p = _select_free_ports(sp["target"], used_p, max_count=2)
                    if pick_p:
                        port_trials = [(pi, port_positions_3d[pi], packed_ports_list[pi][2]) for pi in pick_p]
                    else:
                        port_trials = [(None, nozzle, None)]

                other_tubes = [
                    (t_pts, t_r)
                    for t_pts, t_r, t_pk in tubes
                    if not (is_unit_merged and port_key is not None and t_pk == port_key)
                ]

                def _update_assigned_ports(p_idx_chosen: Optional[int], ref_pt: np.ndarray) -> dict[str, int]:
                    nxt = dict(assigned_ports)
                    if port_key is None or p_idx_chosen is None:
                        return nxt
                    if port_key not in nxt:
                        nxt[port_key] = p_idx_chosen
                    extra_keys = [ek for ek in sp["unit_port_keys"][1:] if ek not in nxt]
                    if extra_keys:
                        used_ex = set(nxt.values())
                        for ek in extra_keys:
                            free_ex = _select_free_ports(ref_pt, used_ex, max_count=1)
                            if free_ex:
                                nxt[ek] = free_ex[0]
                                used_ex.add(free_ex[0])
                    return nxt

                any_cand = False
                if has_bore_targets:
                    merged: list[tuple[float, float, np.ndarray, np.ndarray, float, float, np.ndarray, Optional[int], float, list]] = []
                    for yaw_deg, rot_x_deg, pl, pw, ph in orient_trials:
                        half_c = np.array([
                            pl * 0.5 + cl_mm * 0.5,
                            pw * 0.5 + cl_mm * 0.5,
                            ph * 0.5 + cl_mm * 0.5,
                        ])
                        for p_idx, port_pos, r_port in port_trials:
                            eff_tr = (
                                min(tr_c, float(r_port)) * (0.72 if is_unit_merged else 0.96)
                                if (r_port is not None and tr_c > 0.0)
                                else tr_c
                            )
                            cands = native_auto_pack_top_k_driver(
                                use_grid,
                                c_xs, c_ys, c_zf, c_zc,
                                port_pos, nozzle_dir, sp["target"],
                                align_z=sp["align_z"],
                                pkg_l=pl,
                                pkg_w=pw,
                                pkg_h=ph,
                                clearance_mm=float(cl_mm),
                                spout_offset=sp["spout_off"],
                                tube_r=eff_tr,
                                placed_boxes=boxes,
                                placed_tubes=other_tubes,
                                max_k=k,
                                min_sep_mm=min_sep,
                                tube_npts=16,
                            )
                            if not cands:
                                continue
                            for nc, n_tube in cands:
                                lo_c, hi_c = nc - half_c, nc + half_c
                                cand_obbs = _unit_solid_obbs(sp["unit"], nc, port_pos, yaw_deg, pad_mm=obb_pad, rot_x_deg=rot_x_deg)
                                if any(_solid_obbs_overlap(cand_obbs, p_obbs) for p_obbs in placed_obbs):
                                    continue
                                use_tube = n_tube
                                if (yaw_deg != 0.0 or rot_x_deg != 0.0) and eff_tr > 0.0:
                                    rot_o = build_compact_driver_rotation(port_pos - nc, align_axis="x", rot_x_deg=rot_x_deg, rot_z_deg=yaw_deg)
                                    sp_dir_o = rot_o[:, 0]
                                    sp_pt_o = nc + sp_dir_o * sp["spout_off"]
                                    use_tube = route_flexible_bore_curve(
                                        sp_pt_o - 0.35 * sp_dir_o,
                                        port_pos - 0.28 * nozzle_dir,
                                        start_dir=sp_dir_o,
                                        end_dir=nozzle_dir,
                                        tube_r=eff_tr,
                                        obstacle_boxes=boxes,
                                        obstacle_tubes=other_tubes,
                                        n_pts=16,
                                    )
                                if eff_tr > 0.0 and any(_tube_hits_aabb(use_tube, eff_tr, b0, b1, clearance=0.14) for b0, b1 in boxes):
                                    continue
                                graze_pen = 0.0
                                if any(_tube_hits_aabb(t_pts, t_r, lo_c, hi_c, clearance=0.14) for t_pts, t_r in other_tubes):
                                    if not diverse_search:
                                        continue
                                    graze_pen = 8.0
                                any_cand = True
                                tube_hit_pen = 100.0 if (
                                    eff_tr > 0.0 and any(_tubes_intersect(use_tube, eff_tr, t_pts, t_r, clearance=0.10) for t_pts, t_r in other_tubes)
                                ) else 0.0
                                sector_pen = (
                                    0.6 * float(np.sum((_pt_uv_dir(nc) - port_uv_dirs[p_idx]) ** 2))
                                    if p_idx is not None
                                    else 0.0
                                )
                                if desired_len_cur is not None and eff_tr > 0.0:
                                    blen = bezier_curve_length_mm(use_tube)
                                    step_err = (blen - desired_len_cur) ** 2
                                    sort_key = graze_pen + tube_hit_pen + step_err + sector_pen + 0.005 * float(np.sum((nc - sp["target"]) ** 2))
                                else:
                                    step_err = 0.0
                                    sort_key = graze_pen + tube_hit_pen + sector_pen + float(np.sum((nc - sp["target"]) ** 2))
                                merged.append((sort_key, step_err, nc, use_tube, yaw_deg, rot_x_deg, half_c, p_idx, eff_tr, cand_obbs))
                        if merged:
                            break
                    if merged:
                        merged.sort(key=lambda t: t[0])
                        if idx == len(prep) - 1:
                            branch_lim = 1
                        elif idx == 0:
                            branch_lim = 12
                        elif idx == 1:
                            branch_lim = 5
                        else:
                            branch_lim = 3
                        for _, step_err, nc, use_tube, yaw_deg, rot_x_deg, half_c, p_idx, eff_tr, cand_obbs in merged[:branch_lim]:
                            nxt_err = err_so_far + step_err
                            if nxt_err >= best_err:
                                continue
                            nxt_boxes = boxes + [_make_next_box(nc, half_c, sp["align_z"], dd_mag_extra)]
                            nxt_tubes = tubes + ([(use_tube, eff_tr, port_key)] if eff_tr > 0.0 else [])
                            nxt_ports = _update_assigned_ports(p_idx, nc)
                            nxt_obbs = placed_obbs + [cand_obbs]
                            _backtrack(idx + 1, nxt_boxes, nxt_tubes, acc + [(nc, yaw_deg, rot_x_deg)], nxt_err, nxt_ports, nxt_obbs)
                            if sol_count >= max_solutions or time.perf_counter() > deadline:
                                break
                else:
                    for yaw_deg, rot_x_deg, pl, pw, ph in orient_trials:
                        if time.perf_counter() > deadline:
                            break
                        half_c = np.array([
                            pl * 0.5 + cl_mm * 0.5,
                            pw * 0.5 + cl_mm * 0.5,
                            ph * 0.5 + cl_mm * 0.5,
                        ])
                        filtered: list[tuple[float, np.ndarray, np.ndarray, Optional[int], float, list]] = []
                        for p_idx, port_pos, r_port in port_trials:
                            eff_tr = (
                                min(tr_c, float(r_port)) * (0.72 if is_unit_merged else 0.96)
                                if (r_port is not None and tr_c > 0.0)
                                else tr_c
                            )
                            cands = native_auto_pack_top_k_driver(
                                use_grid,
                                c_xs, c_ys, c_zf, c_zc,
                                port_pos, nozzle_dir, sp["target"],
                                align_z=sp["align_z"],
                                pkg_l=pl,
                                pkg_w=pw,
                                pkg_h=ph,
                                clearance_mm=float(cl_mm),
                                spout_offset=sp["spout_off"],
                                tube_r=eff_tr,
                                placed_boxes=boxes,
                                placed_tubes=other_tubes,
                                max_k=k,
                                min_sep_mm=min_sep,
                                tube_npts=16,
                            )
                            if not cands:
                                continue
                            for nc, n_tube in cands:
                                lo_c, hi_c = nc - half_c, nc + half_c
                                cand_obbs = _unit_solid_obbs(sp["unit"], nc, port_pos, yaw_deg, pad_mm=obb_pad, rot_x_deg=rot_x_deg)
                                if any(_solid_obbs_overlap(cand_obbs, p_obbs) for p_obbs in placed_obbs):
                                    continue
                                use_tube = n_tube
                                if (yaw_deg != 0.0 or rot_x_deg != 0.0) and eff_tr > 0.0:
                                    rot_o = build_compact_driver_rotation(port_pos - nc, align_axis="x", rot_x_deg=rot_x_deg, rot_z_deg=yaw_deg)
                                    sp_dir_o = rot_o[:, 0]
                                    sp_pt_o = nc + sp_dir_o * sp["spout_off"]
                                    use_tube = route_flexible_bore_curve(
                                        sp_pt_o - 0.35 * sp_dir_o,
                                        port_pos - 0.28 * nozzle_dir,
                                        start_dir=sp_dir_o,
                                        end_dir=nozzle_dir,
                                        tube_r=eff_tr,
                                        obstacle_boxes=boxes,
                                        obstacle_tubes=other_tubes,
                                        n_pts=16,
                                    )
                                if eff_tr > 0.0 and any(_tube_hits_aabb(use_tube, eff_tr, b0, b1, clearance=0.14) for b0, b1 in boxes):
                                    continue
                                graze_pen = 0.0
                                if any(_tube_hits_aabb(t_pts, t_r, lo_c, hi_c, clearance=0.14) for t_pts, t_r in other_tubes):
                                    if not diverse_search:
                                        continue
                                    graze_pen = 8.0
                                any_cand = True
                                tube_hit = 1 if (
                                    eff_tr > 0.0 and any(_tubes_intersect(use_tube, eff_tr, t_pts, t_r, clearance=0.10) for t_pts, t_r in other_tubes)
                                ) else 0
                                blen = bezier_curve_length_mm(use_tube) if eff_tr > 0.0 else 0.0
                                sector_pen = (
                                    0.6 * float(np.sum((_pt_uv_dir(nc) - port_uv_dirs[p_idx]) ** 2))
                                    if p_idx is not None
                                    else 0.0
                                )
                                step_cost = float(sp["role_w"]) * blen + graze_pen + (25.0 if tube_hit else 0.0) + sector_pen + 0.02 * float(np.sum((nc - sp["target"]) ** 2))
                                filtered.append((step_cost, nc, use_tube, p_idx, eff_tr, cand_obbs))
                        filtered.sort(key=lambda t: t[0])
                        if idx == len(prep) - 1:
                            b_lim = 1
                        elif diverse_search:
                            b_lim = 14 if idx == 0 else (8 if idx == 1 else 5)
                        else:
                            b_lim = 6 if idx == 0 else 4
                        for step_cost, nc, use_tube, p_idx, eff_tr, cand_obbs in filtered[:b_lim]:
                            nxt_err = err_so_far + step_cost
                            if nxt_err >= best_err:
                                continue
                            nxt_boxes = boxes + [_make_next_box(nc, half_c, sp["align_z"], dd_mag_extra)]
                            nxt_tubes = tubes + ([(use_tube, eff_tr, port_key)] if eff_tr > 0.0 else [])
                            nxt_ports = _update_assigned_ports(p_idx, nc)
                            nxt_obbs = placed_obbs + [cand_obbs]
                            _backtrack(idx + 1, nxt_boxes, nxt_tubes, acc + [(nc, yaw_deg, rot_x_deg)], nxt_err, nxt_ports, nxt_obbs)
                            if sol_count >= q_max_sols or time.perf_counter() > deadline:
                                break
                if not any_cand and idx >= deepest_idx:
                    deepest_idx = idx
                    deepest_label = sp["unit"]["label"]
                return None

            _backtrack(0, [], [], [])
            return best_sol

        def _polish_packed_layout(proj_p: IEMProject, cav_map_p) -> None:
            """Lightweight 2-pass coordinate-descent polish maximizing wall clearance / bore match."""
            if cav_map_p is None:
                return
            c_xs_p, c_ys_p, c_zf_p, c_zc_p = cav_map_p
            p_deadline = time.perf_counter() + 0.15
            dx_g = float(c_xs_p[1] - c_xs_p[0]) if len(c_xs_p) > 1 else 1.0
            dy_g = float(c_ys_p[1] - c_ys_p[0]) if len(c_ys_p) > 1 else 1.0
            dirs_6 = (
                (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0),
                (0.0, 1.0, 0.0), (0.0, -1.0, 0.0),
                (0.0, 0.0, 1.0), (0.0, 0.0, -1.0),
            )

            def _score_layout(audit_r) -> float:
                min_wall = 10.0
                for ch_i in proj_p.channels:
                    if not ch_i.enabled:
                        continue
                    o_i = np.array([ch_i.placement.x_mm, ch_i.placement.y_mm, ch_i.placement.z_mm], dtype=float)
                    pts_i = _rotated_driver_corners(ch_i, o_i, nozzle, pad_mm=0.0)
                    for pt in pts_i:
                        ix = int(np.clip(round((float(pt[0]) - float(c_xs_p[0])) / dx_g), 0, len(c_xs_p) - 1))
                        iy = int(np.clip(round((float(pt[1]) - float(c_ys_p[0])) / dy_g), 0, len(c_ys_p) - 1))
                        zfv, zcv = c_zf_p[ix, iy], c_zc_p[ix, iy]
                        if not (np.isfinite(zfv) and np.isfinite(zcv)):
                            return -1e9
                        min_wall = min(min_wall, float(pt[2]) - float(zfv), float(zcv) - float(pt[2]))
                if target_bore_lengths_mm:
                    err_sq = sum(
                        (float(audit_r.channel_bore_lengths_mm[cid]) - float(tgt)) ** 2
                        for cid, tgt in target_bore_lengths_mm.items()
                        if cid in audit_r.channel_bore_lengths_mm
                    )
                    return -err_sq + 0.05 * min_wall
                bore_sum = sum(float(v) for v in audit_r.channel_bore_lengths_mm.values())
                return 1.5 * min_wall - 0.15 * bore_sum

            cur_audit = audit_driver_layout(proj_p, shell_summary)
            if cur_audit.collisions or cur_audit.out_of_bounds:
                return
            cur_score = _score_layout(cur_audit)
            single_chs = [
                sp["unit"]["members"][0]
                for sp in prep
                if len(sp["unit"]["members"]) == 1
            ]
            for step_mm in (0.4, 0.2):
                for ch_m in single_chs:
                    if time.perf_counter() > p_deadline:
                        return
                    ox, oy, oz = ch_m.placement.x_mm, ch_m.placement.y_mm, ch_m.placement.z_mm
                    best_pos = (ox, oy, oz)
                    for dx, dy, dz in dirs_6:
                        if time.perf_counter() > p_deadline:
                            return
                        nx, ny, nz = round(ox + dx * step_mm, 2), round(oy + dy * step_mm, 2), round(oz + dz * step_mm, 2)
                        c_try = np.array([nx, ny, nz], dtype=float)
                        chk_pts = _rotated_driver_corners(ch_m, c_try, nozzle, pad_mm=0.05)
                        if not _box_fits_inside_cavity(chk_pts, c_xs_p, c_ys_p, c_zf_p, c_zc_p):
                            continue
                        ch_m.placement.x_mm, ch_m.placement.y_mm, ch_m.placement.z_mm = nx, ny, nz
                        try_audit = audit_driver_layout(proj_p, shell_summary)
                        if not try_audit.collisions and not try_audit.out_of_bounds:
                            try_score = _score_layout(try_audit)
                            if try_score > cur_score + 1e-4:
                                cur_score = try_score
                                best_pos = (nx, ny, nz)
                    ch_m.placement.x_mm, ch_m.placement.y_mm, ch_m.placement.z_mm = best_pos

        stages: list[tuple[float, bool, bool, bool, bool]] = [(float(clearance_mm), False, False, False, False)]
        if clearance_mm > 0.30:
            stages.append((0.30, False, False, False, False))
        if clearance_mm > 0.15:
            stages.append((0.15, False, False, False, False))
        stages.append((min(float(clearance_mm), 0.30), True, True, True, False))
        if min(float(clearance_mm), 0.30) > 0.08:
            stages.append((0.08, True, True, True, False))
        stages.append((0.08, True, True, True, True))

        bt_sol: Optional[list[tuple[np.ndarray, float, float]]] = None
        winning_cav_map = cavity_map
        for cl_stage, allow_y90, allow_r90, div_s, tight_cav in stages:
            cav_ov = None
            if tight_cav and shell_summary is not None:
                c_dict = shell_summary.setdefault("_cavity_height_map_cache", {})
                cav_ov = c_dict.get((24, 0.20))
                if cav_ov is None:
                    cav_ov = _build_cavity_height_map(
                        shell_summary["mesh_vertices"],
                        shell_summary["mesh_faces"],
                        grid_n=24,
                        wall_margin_mm=0.20,
                    )
                    c_dict[(24, 0.20)] = cav_ov
            bt_sol = _run_bt_cascade(cl_stage, allow_y90, allow_roll90=allow_r90, diverse_search=div_s, cav_map_override=cav_ov)
            if bt_sol is not None:
                winning_cav_map = cav_ov if cav_ov is not None else cavity_map
                break
        if bt_sol is None:
            msg = f"自動配置を中止しました: '{deepest_label}' をシェル内部へはみ出し・干渉なしで収められません。"
            return False, project.model_copy(deep=True), msg
        for sp, (nc, yaw_deg, rot_x_deg) in zip(prep, bt_sol):
            _apply_unit_placement(sp["unit"], nc, float(yaw_deg), float(rot_x_deg))
        final_audit = audit_driver_layout(work, shell_summary)
        if final_audit.collisions or final_audit.out_of_bounds:
            msg = f"自動配置を中止しました: '{deepest_label}' をシェル内部へはみ出し・干渉なしで収められません。"
            return False, project.model_copy(deep=True), msg
        _polish_packed_layout(work, winning_cav_map)
        return True, work, ""

    fb_assigned_ports: dict[str, int] = {}
    fb_placed_obbs: list[list[tuple[np.ndarray, np.ndarray, np.ndarray, float]]] = []
    for unit in units:
        members = unit["members"]
        ch = members[0]
        pkg_l, pkg_w, pkg_h = unit["pkg_l"], unit["pkg_w"], unit["pkg_h"]
        vol = pkg_l * pkg_w * pkg_h
        is_woofer = vol >= 250.0 or any("woofer" in m.driver.role.lower() or m.driver.driver_type.value == "DD" for m in members)
        if is_woofer:
            # Large woofer/DD sits deep & centered on the lower cavity floor so BAs fit above it
            target = np.array([center[0], center[1] + 1.0, s_min[2] + (s_max[2] - s_min[2]) * 0.14])
        else:
            # Mid/tweeter drivers sit inside the mid/upper cavity well below the sloped ceiling
            w_nz = 0.36 if vol < 90.0 else 0.24
            tz = s_min[2] + (s_max[2] - s_min[2]) * 0.42
            target = np.array([
                center[0] * (1.0 - w_nz) + nozzle[0] * w_nz,
                center[1] * (1.0 - w_nz) + nozzle[1] * w_nz,
                tz,
            ])

        fb_port_keys: list[str] = []
        for m in members:
            pk = ch_id_to_port_key.get(m.id)
            if pk is not None and pk not in fb_port_keys:
                fb_port_keys.append(pk)
        fb_port_key = fb_port_keys[0] if fb_port_keys else None
        fb_is_merged = any(ch_id_to_is_merged.get(m.id, False) for m in members)
        fb_port_pos = nozzle
        fb_r_port: Optional[float] = None
        if fb_port_key is not None and packed_ports_list:
            if fb_port_key in fb_assigned_ports:
                fb_p_idx = fb_assigned_ports[fb_port_key]
            else:
                picked = _select_free_ports(target, set(fb_assigned_ports.values()), max_count=1)
                fb_p_idx = picked[0] if picked else None
                if fb_p_idx is not None:
                    fb_assigned_ports[fb_port_key] = fb_p_idx
            if fb_p_idx is not None:
                fb_port_pos = port_positions_3d[fb_p_idx]
                fb_r_port = packed_ports_list[fb_p_idx][2]
            for ek in fb_port_keys[1:]:
                if ek not in fb_assigned_ports:
                    picked_ex = _select_free_ports(target, set(fb_assigned_ports.values()), max_count=1)
                    if picked_ex:
                        fb_assigned_ports[ek] = picked_ex[0]

        desired_len = _unit_desired_len(members)
        grid = sorted(
            all_pts,
            key=lambda pt: _grid_sort_key(pt, target, desired_len),
        )

        half = np.array([
            pkg_l * 0.5 + clearance_mm * 0.5,
            pkg_w * 0.5 + clearance_mm * 0.5,
            pkg_h * 0.5 + clearance_mm * 0.5,
        ])
        chosen = None
        # Pass 1: EXACT hollow-cavity ray-cast check on all 8 oriented corners + zero driver & tube volume overlap!
        is_bcd = ch.driver.driver_type.value == "BCD"
        raw_tube_r = 0.0 if is_bcd else float(np.clip((ch.acoustic.tubes[0].inner_diameter_mm if ch.acoustic.tubes else 1.5) * 0.5 + 0.16, 0.48, 1.25))
        ch_tube_r = (
            min(raw_tube_r, float(fb_r_port)) * (0.72 if fb_is_merged else 0.96)
            if (fb_r_port is not None and raw_tube_r > 0.0)
            else raw_tube_r
        )
        if cavity_map is not None:
            cm_xs, cm_ys, cm_zf, cm_zc = cavity_map
            if is_native_enabled():
                dtype_val = ch.driver.driver_type.value
                align_z = 2 if dtype_val == "DD" else (1 if dtype_val == "PLANAR" else 0)
                if dtype_val == "DD":
                    spout_off = max(float(ch.driver.pkg_height_mm), 3.0) * 0.22 + 1.45
                elif dtype_val == "PLANAR":
                    spout_off = max(float(ch.driver.pkg_height_mm) * 0.5, 0.9) + 1.75
                elif dtype_val == "EST":
                    spout_off = _est_spout_offset(ch.driver, float(ch.driver.pkg_length_mm))
                elif dtype_val == "BCD":
                    spout_off = max(float(ch.driver.pkg_length_mm) * 0.5, 2.5)
                else:
                    spout_off = max(float(ch.driver.pkg_length_mm) * 0.5, 1.8) + 1.35
                nat_hit = native_auto_pack_search_driver(
                    np.asarray(grid, dtype=np.float64),
                    cm_xs, cm_ys, cm_zf, cm_zc,
                    fb_port_pos, nozzle_dir, target,
                    align_z=align_z,
                    pkg_l=float(ch.driver.pkg_length_mm),
                    pkg_w=float(ch.driver.pkg_width_mm),
                    pkg_h=float(ch.driver.pkg_height_mm),
                    clearance_mm=float(clearance_mm),
                    spout_offset=spout_off,
                    tube_r=ch_tube_r,
                    placed_boxes=placed_boxes,
                    placed_tubes=placed_tubes,
                    tube_npts=16,
                )
                if nat_hit is not None:
                    nc, n_tube = nat_hit
                    chosen = (nc, nc - half, nc + half, n_tube, ch_tube_r)
            for gx, gy, gz in ([] if is_native_enabled() else grid):
                c = np.array([gx, gy, gz])
                lo, hi = c - half, c + half
                if any(_aabb_overlaps(lo, hi, b0, b1) for b0, b1 in placed_boxes):
                    continue
                if any(_solid_obbs_overlap(_unit_solid_obbs(unit, c, fb_port_pos, 0.0, pad_mm=0.10), p_obbs) for p_obbs in fb_placed_obbs):
                    continue
                if any(_tube_hits_aabb(t_pts, t_r, lo, hi, clearance=0.12) for t_pts, t_r in placed_tubes):
                    continue
                corners = _rotated_driver_corners(ch, c, fb_port_pos, pad_mm=0.25)
                check_pts = np.vstack([corners, c[None, :]])
                if not _box_fits_inside_cavity(check_pts, cm_xs, cm_ys, cm_zf, cm_zc):
                    continue
                sp_pt, sp_dir = _driver_spout_pose(ch, c, fb_port_pos)
                cand_pts = route_flexible_bore_curve(
                    sp_pt - 0.35 * sp_dir,
                    fb_port_pos - 0.28 * nozzle_dir,
                    start_dir=sp_dir,
                    end_dir=nozzle_dir,
                    tube_r=ch_tube_r,
                    obstacle_boxes=placed_boxes,
                    obstacle_tubes=placed_tubes,
                    n_pts=16,
                )
                if any(_tube_hits_aabb(cand_pts, ch_tube_r, b0, b1, clearance=0.12) for b0, b1 in placed_boxes):
                    continue
                if any(_tubes_intersect(cand_pts, ch_tube_r, t_pts, t_r, clearance=0.08) for t_pts, t_r in placed_tubes):
                    continue
                # Ensure the lower/mid section of the tube stays under the cavity ceiling (never grazes saddle)
                low_tube = cand_pts[: len(cand_pts) // 2 + 1]
                if not _box_fits_inside_cavity(low_tube, cm_xs, cm_ys, cm_zf - 0.4, cm_zc - ch_tube_r * 0.4):
                    continue
                chosen = (c, lo, hi, cand_pts, ch_tube_r)
                break
            # Pass 1b: if tight (e.g. tilted 10mm DD), maximize ceiling/floor clearance while penalizing tube collisions
            if chosen is None:
                best_score = -1e9
                for gx, gy, gz in grid:
                    c = np.array([gx, gy, gz])
                    lo, hi = c - half, c + half
                    if any(_aabb_overlaps(lo, hi, b0, b1) for b0, b1 in placed_boxes):
                        continue
                    if any(_solid_obbs_overlap(_unit_solid_obbs(unit, c, fb_port_pos, 0.0, pad_mm=0.05), p_obbs) for p_obbs in fb_placed_obbs):
                        continue
                    corners = _rotated_driver_corners(ch, c, fb_port_pos, pad_mm=0.0)
                    dx_g = float(cm_xs[1] - cm_xs[0]) if len(cm_xs) > 1 else 1.0
                    dy_g = float(cm_ys[1] - cm_ys[0]) if len(cm_ys) > 1 else 1.0
                    valid_all = True
                    min_margin = 1e9
                    for pt in corners:
                        if float(pt[0]) < float(cm_xs[0]) or float(pt[0]) > float(cm_xs[-1]) or float(pt[1]) < float(cm_ys[0]) or float(pt[1]) > float(cm_ys[-1]):
                            valid_all = False
                            break
                        ix = int(np.clip(round((float(pt[0]) - float(cm_xs[0])) / dx_g), 0, len(cm_xs) - 1))
                        iy = int(np.clip(round((float(pt[1]) - float(cm_ys[0])) / dy_g), 0, len(cm_ys) - 1))
                        zf_v, zc_v = cm_zf[ix, iy], cm_zc[ix, iy]
                        if not (np.isfinite(zf_v) and np.isfinite(zc_v)):
                            valid_all = False
                            break
                        min_margin = min(min_margin, float(pt[2]) - float(zf_v), float(zc_v) - float(pt[2]))
                    if not valid_all or min_margin < -0.15:
                        continue
                    sp_pt, sp_dir = _driver_spout_pose(ch, c, fb_port_pos)
                    cand_pts = route_flexible_bore_curve(
                        sp_pt - 0.35 * sp_dir,
                        fb_port_pos - 0.28 * nozzle_dir,
                        start_dir=sp_dir,
                        end_dir=nozzle_dir,
                        tube_r=ch_tube_r,
                        obstacle_boxes=placed_boxes,
                        obstacle_tubes=placed_tubes,
                        n_pts=16,
                    )
                    tube_pen = 0.0
                    if any(_tube_hits_aabb(t_pts, t_r, lo, hi, clearance=0.12) for t_pts, t_r in placed_tubes):
                        tube_pen += 5.0
                    if any(_tube_hits_aabb(cand_pts, ch_tube_r, b0, b1, clearance=0.12) for b0, b1 in placed_boxes):
                        tube_pen += 5.0
                    if any(_tubes_intersect(cand_pts, ch_tube_r, t_pts, t_r, clearance=0.08) for t_pts, t_r in placed_tubes):
                        tube_pen += 2.5
                    if tube_pen >= 5.0:
                        continue
                    # Penalize tubes grazing above the cavity ceiling across the saddle
                    for pt in cand_pts[: len(cand_pts) // 2 + 1]:
                        ix_t = int(np.clip(round((float(pt[0]) - float(cm_xs[0])) / dx_g), 0, len(cm_xs) - 1))
                        iy_t = int(np.clip(round((float(pt[1]) - float(cm_ys[0])) / dy_g), 0, len(cm_ys) - 1))
                        zc_t = cm_zc[ix_t, iy_t]
                        if np.isfinite(zc_t) and float(pt[2]) + ch_tube_r > float(zc_t):
                            tube_pen += 3.0 * (float(pt[2]) + ch_tube_r - float(zc_t))
                    dist_pen = 0.02 * float(np.linalg.norm(c - target))
                    bore_pen = (
                        0.8 * abs(bezier_curve_length_mm(cand_pts) - desired_len)
                        if (desired_len is not None and ch_tube_r > 0.0)
                        else 0.0
                    )
                    score = min_margin - dist_pen - tube_pen - bore_pen
                    if score > best_score:
                        best_score = score
                        chosen = (c, lo, hi, cand_pts, ch_tube_r)
        # Abort cleanly when a real 3D shell mesh is loaded and no valid cavity spot exists
        if chosen is None and cavity_map is not None:
            msg = f"自動配置を中止しました: '{unit['label']}' をシェル内部へはみ出し・干渉なしで収められません。"
            return False, project.model_copy(deep=True), msg
        # Pass 2: Z-band curved shell interior fallback (only when no exact mesh cavity_map)
        if chosen is None and bands:
            for gx, gy, gz in grid:
                c = np.array([gx, gy, gz])
                lo, hi = c - half, c + half
                if not _inside_z_bands(lo, hi, bands):
                    continue
                if not any(_aabb_overlaps(lo, hi, b0, b1) for b0, b1 in placed_boxes):
                    sp_pt, sp_dir = _driver_spout_pose(ch, c, nozzle)
                    cand_pts = route_flexible_bore_curve(
                        sp_pt - 0.35 * sp_dir,
                        nozzle - 0.28 * nozzle_dir,
                        start_dir=sp_dir,
                        end_dir=nozzle_dir,
                        tube_r=ch_tube_r,
                        obstacle_boxes=placed_boxes,
                        obstacle_tubes=placed_tubes,
                        n_pts=16,
                    )
                    chosen = (c, lo, hi, cand_pts, ch_tube_r)
                    break
        # Pass 3: shrunk outer bbox fallback
        if chosen is None:
            for gx, gy, gz in grid:
                c = np.array([gx, gy, gz])
                lo, hi = c - half, c + half
                if np.any(lo < s_min) or np.any(hi > s_max):
                    continue
                if not any(_aabb_overlaps(lo, hi, b0, b1) for b0, b1 in placed_boxes):
                    sp_pt, sp_dir = _driver_spout_pose(ch, c, nozzle)
                    cand_pts = route_flexible_bore_curve(
                        sp_pt - 0.35 * sp_dir,
                        nozzle - 0.28 * nozzle_dir,
                        start_dir=sp_dir,
                        end_dir=nozzle_dir,
                        tube_r=ch_tube_r,
                        obstacle_boxes=placed_boxes,
                        obstacle_tubes=placed_tubes,
                        n_pts=16,
                    )
                    chosen = (c, lo, hi, cand_pts, ch_tube_r)
                    break
        # Pass 4: guaranteed non-overlapping stack fallback
        if chosen is None:
            z_off = len(placed_boxes) * 4.5
            c = np.array([center[0], center[1], s_min[2] + 3.0 + z_off])
            sp_pt, sp_dir = _driver_spout_pose(ch, c, nozzle)
            cand_pts = route_flexible_bore_curve(
                sp_pt - 0.35 * sp_dir,
                nozzle - 0.28 * nozzle_dir,
                start_dir=sp_dir,
                end_dir=nozzle_dir,
                tube_r=ch_tube_r,
                obstacle_boxes=placed_boxes,
                obstacle_tubes=placed_tubes,
                n_pts=16,
            )
            chosen = (c, c - half, c + half, cand_pts, ch_tube_r)

        _apply_unit_placement(unit, chosen[0], 0.0)
        placed_boxes.append((chosen[1], chosen[2]))
        fb_placed_obbs.append(_unit_solid_obbs(unit, chosen[0], fb_port_pos, 0.0, pad_mm=0.0))
        if chosen[4] > 0.0:
            placed_tubes.append((chosen[3], chosen[4]))

    return True, work, ""


def auto_pack_drivers(
    project: IEMProject,
    shell_summary: Optional[dict] = None,
    clearance_mm: float = 0.6,
    target_bore_lengths_mm: Optional[dict[str, float]] = None,
) -> IEMProject:
    """Arrange enabled drivers inside the shell cavity (returns unmodified copy if impossible)."""
    _, work, _ = auto_pack_drivers_checked(
        project,
        shell_summary=shell_summary,
        clearance_mm=clearance_mm,
        target_bore_lengths_mm=target_bore_lengths_mm,
    )
    return work


def estimate_internal_cavity_volume_mm3(
    project: IEMProject,
    shell_summary: Optional[dict] = None,
) -> float:
    """Estimate remaining free air cavity volume [mm^3] after subtracting drivers and bores."""
    gross_cavity = 1800.0
    if shell_summary:
        raw_v = shell_summary.get("mesh_vertices")
        raw_f = shell_summary.get("mesh_faces")
        if raw_v is not None and raw_f is not None and len(raw_f) > 0:
            v = np.asarray(raw_v, dtype=np.float64)
            f = np.asarray(raw_f, dtype=np.int64)
            from .layout_optimizer import build_cavity_field

            nozzle_exit = np.asarray(
                getattr(project.shell, "nozzle_exit_mm", (0.0, 0.0, 0.0)),
                dtype=float,
            )
            nozzle_dir = np.asarray(
                getattr(project.shell, "nozzle_normal_mm", (1.0, 0.0, 0.0)),
                dtype=float,
            )
            n_norm = float(np.linalg.norm(nozzle_dir))
            nozzle_dir = nozzle_dir / n_norm if n_norm > 1e-9 else np.array([1.0, 0.0, 0.0])
            cavity = build_cavity_field(v, f, nozzle_exit, nozzle_dir)
            if cavity is not None and np.isfinite(cavity.volume_mm3) and cavity.volume_mm3 > 50.0:
                gross_cavity = float(cavity.volume_mm3)
            else:
                v0 = v[f[:, 0]]
                v1 = v[f[:, 1]]
                v2 = v[f[:, 2]]
                vol_outer = abs(float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))))) / 6.0
                if np.isfinite(vol_outer) and vol_outer > 50.0:
                    gross_cavity = vol_outer * 0.62
        elif "dimensions_mm" in shell_summary:
            dx, dy, dz = [float(v) for v in shell_summary["dimensions_mm"]]
            # Organic IEM shell fills ~35% of its outer AABB with usable internal cavity
            gross_cavity = dx * dy * dz * 0.35

    used = 0.0
    for ch in [*with_transformers(project.channels), *keepout_bodies(project)]:
        if not ch.enabled:
            continue
        if ch.driver.driver_type.value == "DD":
            r_drv = 0.5 * float(ch.driver.pkg_length_mm)
            used += float(np.pi * r_drv * r_drv * float(ch.driver.pkg_height_mm))
        else:
            used += (
                float(ch.driver.pkg_length_mm)
                * float(ch.driver.pkg_width_mm)
                * float(ch.driver.pkg_height_mm)
            )
        for seg in ch.acoustic.tubes:
            r_outer = float(seg.inner_diameter_mm) * 0.5 + 0.35
            used += float(np.pi * r_outer * r_outer * float(seg.length_mm))

    return round(max(gross_cavity - used, 30.0), 1)


def _box_triangles(center: np.ndarray, size: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    hx, hy, hz = size * 0.5
    cx, cy, cz = center
    v = [
        np.array([cx - hx, cy - hy, cz - hz]),
        np.array([cx + hx, cy - hy, cz - hz]),
        np.array([cx + hx, cy + hy, cz - hz]),
        np.array([cx - hx, cy + hy, cz - hz]),
        np.array([cx - hx, cy - hy, cz + hz]),
        np.array([cx + hx, cy - hy, cz + hz]),
        np.array([cx + hx, cy + hy, cz + hz]),
        np.array([cx - hx, cy + hy, cz + hz]),
    ]
    faces = [
        (0, 2, 1), (0, 3, 2),
        (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4),
        (2, 3, 7), (2, 7, 6),
        (0, 4, 7), (0, 7, 3),
        (1, 2, 6), (1, 6, 5),
    ]
    return [(v[a], v[b], v[c]) for a, b, c in faces]


def _sample_radii_along_curve(curve: np.ndarray, tubes) -> np.ndarray:
    """Map multi-segment TubeSegment inner diameters along curve arc length."""
    n = len(curve)
    if not tubes:
        return np.full(n, 0.75, dtype=float)
    radii_seg = [max(float(t.inner_diameter_mm) * 0.5, 0.30) for t in tubes]
    if len(radii_seg) == 1 or n <= 1:
        return np.full(n, radii_seg[0], dtype=float)
    lens = np.maximum(np.array([float(t.length_mm) for t in tubes], dtype=float), 0.1)
    seg_fracs = np.cumsum(lens) / float(np.sum(lens))
    diffs = np.linalg.norm(np.diff(curve, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(diffs)])
    total = float(arc[-1]) if float(arc[-1]) > 1e-6 else 1.0
    u = arc / total
    out = np.empty(n, dtype=float)
    for i, ui in enumerate(u):
        idx = int(np.searchsorted(seg_fracs, ui, side="left"))
        out[i] = radii_seg[min(idx, len(radii_seg) - 1)]
    return out


def _cylinder_triangles(
    center: np.ndarray,
    rot: np.ndarray,
    radius: float,
    height: float,
    z_offset: float = 0.0,
    sides: int = 20,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Generate a closed, watertight 2-manifold cylinder aligned to local Z."""
    hz = height * 0.5
    angles = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False)
    local_b = np.column_stack([radius * np.cos(angles), radius * np.sin(angles), np.full(sides, z_offset - hz)])
    local_t = np.column_stack([radius * np.cos(angles), radius * np.sin(angles), np.full(sides, z_offset + hz)])
    rb = center[None, :] + (local_b @ rot.T)
    rt = center[None, :] + (local_t @ rot.T)
    cb = center + rot @ np.array([0.0, 0.0, z_offset - hz])
    ct = center + rot @ np.array([0.0, 0.0, z_offset + hz])
    tris: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for i in range(sides):
        j = (i + 1) % sides
        tris.append((rb[i], rb[j], rt[j]))
        tris.append((rb[i], rt[j], rt[i]))
        tris.append((cb, rb[j], rb[i]))
        tris.append((ct, rt[i], rt[j]))
    return tris


def _swept_tube_triangles(
    curve: np.ndarray,
    radii: np.ndarray,
    sides: int = 14,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Generate a continuous, closed, watertight 2-manifold tube along a polyline using Bishop frames."""
    n = len(curve)
    if n < 2:
        return []
    tangents = np.zeros_like(curve, dtype=float)
    tangents[0] = curve[1] - curve[0]
    tangents[-1] = curve[-1] - curve[-2]
    if n > 2:
        tangents[1:-1] = curve[2:] - curve[:-2]
    t_norms = np.linalg.norm(tangents, axis=1, keepdims=True)
    tangents = tangents / np.maximum(t_norms, 1e-9)

    ref = np.array([0.0, 0.0, 1.0]) if abs(tangents[0, 2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    normal = np.cross(tangents[0], ref)
    normal /= max(float(np.linalg.norm(normal)), 1e-9)

    angles = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False)
    ca = np.cos(angles)[:, None]
    sa = np.sin(angles)[:, None]
    rings: list[np.ndarray] = []
    for i in range(n):
        ti = tangents[i]
        if i > 0:
            # Parallel transport previous normal onto plane perpendicular to ti
            normal = normal - float(np.dot(normal, ti)) * ti
            nl = float(np.linalg.norm(normal))
            if nl < 1e-6:
                alt = np.array([0.0, 0.0, 1.0]) if abs(ti[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
                normal = np.cross(ti, alt)
                nl = max(float(np.linalg.norm(normal)), 1e-9)
            normal = normal / nl
        binormal = np.cross(ti, normal)
        r = float(max(radii[i], 0.25))
        ring = curve[i][None, :] + r * (ca * normal[None, :] + sa * binormal[None, :])
        rings.append(ring)

    tris: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for i in range(n - 1):
        r0, r1 = rings[i], rings[i + 1]
        for s in range(sides):
            sn = (s + 1) % sides
            tris.append((r0[s], r0[sn], r1[sn]))
            tris.append((r0[s], r1[sn], r1[s]))
    # End caps (closed manifold)
    c0, c1 = curve[0], curve[-1]
    for s in range(sides):
        sn = (s + 1) % sides
        tris.append((c0, rings[0][sn], rings[0][s]))
        tris.append((c1, rings[-1][s], rings[-1][sn]))
    return tris


def _is_circular_driver(ch: DriverChannel) -> bool:
    t = ch.driver.driver_type.value
    if t in ("DD", "PLANAR"):
        return True
    if t == "BCD" and not ch.is_transformer and ch.driver.role != "Keep-out":
        return abs(float(ch.driver.pkg_length_mm) - float(ch.driver.pkg_width_mm)) <= 0.6
    return False


def _tube_triangles(
    p0: np.ndarray,
    p1: np.ndarray,
    radius: float,
    sides: int = 8,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    return _swept_tube_triangles(np.vstack([p0, p1]), np.array([radius, radius], dtype=float), sides=sides)


def _rotated_box_triangles(
    center: np.ndarray,
    rot: np.ndarray,
    size: np.ndarray,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    hx, hy, hz = size * 0.5
    local = np.array([
        [-hx, -hy, -hz],
        [hx, -hy, -hz],
        [hx, hy, -hz],
        [-hx, hy, -hz],
        [-hx, -hy, hz],
        [hx, -hy, hz],
        [hx, hy, hz],
        [-hx, hy, hz],
    ], dtype=float)
    v = center[None, :] + (local @ rot.T)
    faces = [
        (0, 2, 1), (0, 3, 2),
        (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4),
        (2, 3, 7), (2, 7, 6),
        (0, 4, 7), (0, 7, 3),
        (1, 2, 6), (1, 6, 5),
    ]
    return [(v[a], v[b], v[c]) for a, b, c in faces]


def _resolve_channel_export_geometry(
    project: IEMProject,
) -> tuple[np.ndarray, np.ndarray, dict[str, tuple[np.ndarray, float]], list[tuple[DriverChannel, np.ndarray, np.ndarray]], dict[str, np.ndarray]]:
    active = [ch for ch in project.channels if ch.enabled]
    nozzle_exit = np.asarray((project.shell.nozzle_exit_mm + [0.0, 0.0, 0.0])[:3], dtype=float)
    nozzle_dir = get_nozzle_normal(project)
    port_specs = build_nozzle_port_specs(
        active,
        nozzle_exit,
        nozzle_dir,
        getattr(project.shell, "nozzle_inner_diameter_mm", 4.2),
    )
    groups = port_specs["groups"]
    packed_ports = port_specs["packed_ports"]
    nu, nv = port_specs["nu"], port_specs["nv"]
    group_centers = [
        np.mean(
            [np.array([c.placement.x_mm, c.placement.y_mm, c.placement.z_mm], dtype=float) for c in items],
            axis=0,
        )
        for _, items in groups
    ]
    port_order = assign_non_crossing_ports(group_centers, nozzle_exit, nozzle_dir, packed_ports) if groups else []
    ch_to_port_info: dict[str, tuple[np.ndarray, float]] = {}
    for (_, items), p_idx in zip(groups, port_order):
        u_off, v_off, r_port = packed_ports[p_idx]
        p_center = nozzle_exit + float(u_off) * nu + float(v_off) * nv
        for c in items:
            own_r = float(np.clip((c.acoustic.tubes[0].inner_diameter_mm if c.acoustic.tubes else 1.5) * 0.5 + 0.16, 0.48, 1.25))
            eff_r = min(own_r, r_port) * (0.72 if len(items) > 1 else 0.96)
            ch_to_port_info[c.id] = (p_center, eff_r)

    aabbs = [(ch, *_driver_aabb(ch)) for ch in with_transformers(active)]
    adj_members: dict[str, list[np.ndarray]] = {}
    for ch in active:
        ag = ch.placement.adjacent_group
        if ag:
            adj_members.setdefault(ag, []).append(
                np.array([ch.placement.x_mm, ch.placement.y_mm, ch.placement.z_mm], dtype=float)
            )
    adj_centers = {ag: np.mean(pts, axis=0) for ag, pts in adj_members.items() if len(pts) >= 2}
    return nozzle_exit, nozzle_dir, ch_to_port_info, aabbs, adj_centers


def export_layout_guide_stl(project: IEMProject, output_path: Union[str, Path]) -> Path:
    """Export watertight driver shapes, keep-outs, stepped bores, and Y-junction trunks as Binary STL."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    nozzle_exit, nozzle_dir, ch_to_port_info, aabbs, adj_centers = _resolve_channel_export_geometry(project)
    ko_list = keepout_bodies(project)
    all_bodies = [*aabbs, *[(kb, *_driver_aabb(kb)) for kb in ko_list]]
    merged_groups_emitted: dict[str, tuple[np.ndarray, float]] = {}

    triangles: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for i, (ch, lo, hi) in enumerate(all_bodies):
        center = 0.5 * (lo + hi)
        size = np.array([ch.driver.pkg_length_mm, ch.driver.pkg_width_mm, ch.driver.pkg_height_mm], dtype=float)
        port_center, eff_r = ch_to_port_info.get(ch.id, (nozzle_exit, 0.75))
        ag = ch.placement.adjacent_group
        aim_pt = nozzle_exit + (center - adj_centers[ag]) if (ag and ag in adj_centers) else port_center
        is_circ = _is_circular_driver(ch)
        align = "z" if is_circ else "x"
        rot = build_compact_driver_rotation(
            aim_pt - center,
            align_axis=align,
            rot_x_deg=float(ch.placement.rot_x_deg),
            rot_y_deg=float(ch.placement.rot_y_deg),
            rot_z_deg=float(ch.placement.yaw_deg),
        )
        if is_circ:
            r_body = max(float(size[0]) * 0.5, 2.0)
            h_body = max(float(size[2]), 2.0)
            triangles.extend(_cylinder_triangles(center, rot, r_body, h_body, sides=20))
            if ch.driver.driver_type.value == "DD":
                triangles.extend(
                    _cylinder_triangles(center, rot, r_body * 0.62, h_body * 0.34, z_offset=-0.37 * h_body, sides=16)
                )
        else:
            triangles.extend(_rotated_box_triangles(center, rot, size))

        if ch.driver.driver_type.value == "BCD" or ch.is_transformer:
            continue
        grp = ch.acoustic.merge_group
        is_merged = bool(project.shared_nozzle.enabled) and bool(grp) and grp != "Direct"
        end_pt = (
            port_center - float(project.shared_nozzle.length_mm) * nozzle_dir
            if is_merged
            else port_center - 0.28 * nozzle_dir
        )
        if is_merged and grp not in merged_groups_emitted:
            merged_groups_emitted[grp] = (port_center, float(project.shared_nozzle.inner_diameter_mm) * 0.5)
        sp_pt, sp_dir = _driver_spout_pose(ch, center, aim_pt)
        other_boxes = [(b_lo, b_hi) for j, (_, b_lo, b_hi) in enumerate(all_bodies) if j != i]
        curve = route_flexible_bore_curve(
            sp_pt - 0.35 * sp_dir,
            end_pt,
            start_dir=sp_dir,
            end_dir=nozzle_dir,
            tube_r=eff_r,
            obstacle_boxes=other_boxes,
            n_pts=14,
        )
        radii = _sample_radii_along_curve(curve, ch.acoustic.tubes)
        triangles.extend(_swept_tube_triangles(curve, radii, sides=14))

    # Emit single shared Y-junction exit trunk per merge group
    for _grp, (p_center, r_trunk) in merged_groups_emitted.items():
        j_pt = p_center - float(project.shared_nozzle.length_mm) * nozzle_dir
        t_end = p_center - 0.28 * nozzle_dir
        trunk = np.vstack([j_pt, t_end])
        triangles.extend(_swept_tube_triangles(trunk, np.array([r_trunk, r_trunk], dtype=float), sides=16))

    header = b"IEM Designer Watertight Guide & Bores".ljust(80, b"\x00")
    chunks = [header, struct.pack("<I", len(triangles))]
    for v0, v1, v2 in triangles:
        normal = np.cross(v1 - v0, v2 - v0)
        norm = float(np.linalg.norm(normal))
        if norm > 1e-12:
            normal = normal / norm
        chunks.append(
            struct.pack(
                "<12fH",
                float(normal[0]), float(normal[1]), float(normal[2]),
                float(v0[0]), float(v0[1]), float(v0[2]),
                float(v1[0]), float(v1[1]), float(v1[2]),
                float(v2[0]), float(v2[1]), float(v2[2]),
                0,
            )
        )

    target.write_bytes(b"".join(chunks))
    return target


def export_fusion360_script(project: IEMProject, output_path: Union[str, Path]) -> Path:
    """Export an Autodesk Fusion 360 Python API script to build driver/keep-out bodies and cut curved bores."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    nx, ny, nz = (project.shell.nozzle_exit_mm + [0.0, 0.0, 0.0])[:3]

    lines = [
        '"""Auto-generated by IEM Designer — Run inside Autodesk Fusion 360 Scripts & Add-Ins."""',
        "import adsk.core, adsk.fusion, traceback",
        "",
        "def _add_ref_box(root, name, cx, cy, cz, lx, wy, hz):",
        "    tbm = adsk.fusion.TemporaryBRepManager.get()",
        "    ctr = adsk.core.Point3D.create(cx, cy, cz)",
        "    obb = adsk.core.OrientedBoundingBox3D.create(",
        "        ctr,",
        "        adsk.core.Vector3D.create(1, 0, 0),",
        "        adsk.core.Vector3D.create(0, 1, 0),",
        "        lx, wy, hz,",
        "    )",
        "    solid = tbm.createBox(obb)",
        "    base = root.features.baseFeatures.add()",
        "    base.startEdit()",
        "    body = root.bRepBodies.add(solid, base)",
        "    body.name = name",
        "    base.finishEdit()",
        "",
        "def _add_bore_pipe(root, sketches, xy, pts_cm, dia_cm, cut_shell):",
        "    sk = sketches.add(xy)",
        "    pts = adsk.core.ObjectCollection.create()",
        "    for x, y, z in pts_cm:",
        "        pts.add(adsk.core.Point3D.create(x, y, z))",
        "    spline = sk.sketchCurves.sketchFittedSplines.add(pts)",
        "    path = root.features.createPath(spline)",
        "    pipes = root.features.pipeFeatures",
        "    op = adsk.fusion.FeatureOperations.CutFeatureOperation if cut_shell else adsk.fusion.FeatureOperations.NewBodyFeatureOperation",
        "    pipe_in = pipes.createInput(path, op)",
        "    pipe_in.sectionSize = adsk.core.ValueInput.createByReal(dia_cm)",
        "    pipes.add(pipe_in)",
        "",
        "def run(context):",
        "    ui = None",
        "    try:",
        "        app = adsk.core.Application.get()",
        "        ui = app.userInterface",
        "        design = adsk.fusion.Design.cast(app.activeProduct)",
        "        root = design.rootComponent",
        "        sketches = root.sketches",
        "        xy = root.xYConstructionPlane",
        "        cut_shell = root.bRepBodies.count > 0",
        "        # All Fusion internal API units are centimeters (mm * 0.1)",
        f"        nozzle = adsk.core.Point3D.create({nx*0.1:.4f}, {ny*0.1:.4f}, {nz*0.1:.4f})",
    ]
    nozzle_exit, nozzle_dir, ch_to_port_info, aabbs, adj_centers = _resolve_channel_export_geometry(project)
    ko_list = keepout_bodies(project)
    all_bodies = [*aabbs, *[(kb, *_driver_aabb(kb)) for kb in ko_list]]
    merged_groups_emitted: dict[str, tuple[np.ndarray, float]] = {}

    for i, (ch, lo, hi) in enumerate(all_bodies):
        center = 0.5 * (lo + hi)
        size = np.array([ch.driver.pkg_length_mm, ch.driver.pkg_width_mm, ch.driver.pkg_height_mm], dtype=float)
        safe_lbl = ch.label.replace("'", "")
        lines.append(
            f"        _add_ref_box(root, '{safe_lbl}', {center[0]*0.1:.4f}, {center[1]*0.1:.4f}, {center[2]*0.1:.4f}, "
            f"{size[0]*0.1:.4f}, {size[1]*0.1:.4f}, {size[2]*0.1:.4f})"
        )
        if ch.driver.driver_type.value == "BCD" or ch.is_transformer:
            continue
        port_center, eff_r = ch_to_port_info.get(ch.id, (nozzle_exit, 0.75))
        ag = ch.placement.adjacent_group
        aim_pt = nozzle_exit + (center - adj_centers[ag]) if (ag and ag in adj_centers) else port_center
        sp_pt, sp_dir = _driver_spout_pose(ch, center, aim_pt)
        other_boxes = [(b_lo, b_hi) for j, (_, b_lo, b_hi) in enumerate(all_bodies) if j != i]
        grp = ch.acoustic.merge_group
        is_merged = bool(project.shared_nozzle.enabled) and bool(grp) and grp != "Direct"
        end_pt = (
            port_center - float(project.shared_nozzle.length_mm) * nozzle_dir
            if is_merged
            else port_center - 0.28 * nozzle_dir
        )
        if is_merged and grp not in merged_groups_emitted:
            merged_groups_emitted[grp] = (port_center, float(project.shared_nozzle.inner_diameter_mm))
        bore_d = ch.acoustic.tubes[0].inner_diameter_mm if ch.acoustic.tubes else 1.5
        curve = route_flexible_bore_curve(
            sp_pt - 0.35 * sp_dir,
            end_pt,
            start_dir=sp_dir,
            end_dir=nozzle_dir,
            tube_r=eff_r,
            obstacle_boxes=other_boxes,
            n_pts=8,
        )
        pts_literal = ", ".join(f"({pt[0]*0.1:.4f}, {pt[1]*0.1:.4f}, {pt[2]*0.1:.4f})" for pt in curve)
        lines.append(f"        # Channel bore: {ch.label} (Ø{bore_d:.2f} mm)")
        lines.append(f"        _add_bore_pipe(root, sketches, xy, [{pts_literal}], {bore_d*0.1:.4f}, cut_shell)")

    for grp, (p_center, d_trunk) in merged_groups_emitted.items():
        j_pt = p_center - float(project.shared_nozzle.length_mm) * nozzle_dir
        t_end = p_center - 0.28 * nozzle_dir
        pts_literal = (
            f"({j_pt[0]*0.1:.4f}, {j_pt[1]*0.1:.4f}, {j_pt[2]*0.1:.4f}), "
            f"({t_end[0]*0.1:.4f}, {t_end[1]*0.1:.4f}, {t_end[2]*0.1:.4f})"
        )
        lines.append(f"        # Shared Y-junction nozzle trunk: {grp} (Ø{d_trunk:.2f} mm)")
        lines.append(f"        _add_bore_pipe(root, sketches, xy, [{pts_literal}], {d_trunk*0.1:.4f}, cut_shell)")

    lines.extend([
        "        mode_txt = 'boolean-cut from shell' if cut_shell else 'created as new bodies'",
        "        ui.messageBox(f'IEM Designer geometry and bores ({mode_txt}) generated successfully.')",
        "    except Exception:",
        "        if ui:",
        "            ui.messageBox('Failed:\\n{}'.format(traceback.format_exc()))",
    ])
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def share_driver_way(
    project: IEMProject,
    channel_ids: list[str],
    sync_crossover: bool = True,
) -> str:
    """Group selected drivers into a shared acoustic Way (Y-merge bore + optional crossover sync)."""
    selected = [
        ch for cid in channel_ids
        for ch in project.channels
        if ch.id == cid
    ]
    if len(selected) < 2:
        return selected[0].acoustic.merge_group if selected else "Direct"

    existing_groups = {
        ch.acoustic.merge_group
        for ch in project.channels
        if ch.acoustic.merge_group and ch.acoustic.merge_group != "Direct"
    }
    first_grp = selected[0].acoustic.merge_group
    if first_grp and first_grp != "Direct":
        group_name = first_grp
    else:
        n = 1
        while f"Way {n}" in existing_groups:
            n += 1
        group_name = f"Way {n}"

    primary = selected[0]
    for ch in selected:
        ch.acoustic.merge_group = group_name
        if sync_crossover and ch.id != primary.id:
            ch.crossover = primary.crossover.model_copy(deep=True)
    project.shared_nozzle.enabled = True
    return group_name


def separate_driver_way(
    project: IEMProject,
    channel_ids: list[str],
) -> None:
    """Detach selected drivers from shared Ways back into independent 'Direct' sound bores."""
    id_set = set(channel_ids)
    for ch in project.channels:
        if ch.id in id_set:
            ch.acoustic.merge_group = "Direct"
    any_shared = any(
        ch.enabled and ch.acoustic.merge_group and ch.acoustic.merge_group != "Direct"
        for ch in project.channels
    )
    if not any_shared:
        project.shared_nozzle.enabled = False


def _cleanup_orphan_adjacent_groups(project: IEMProject) -> None:
    """Clear adjacent_group on any channel that is left alone in its group."""
    counts: dict[str, int] = {}
    for ch in project.channels:
        ag = ch.placement.adjacent_group
        if ag:
            counts[ag] = counts.get(ag, 0) + 1
    for ch in project.channels:
        ag = ch.placement.adjacent_group
        if ag and counts.get(ag, 0) < 2:
            ch.placement.adjacent_group = ""
            ch.placement.adjacent_order = 0


def separate_drivers_adjacent(
    project: IEMProject,
    channel_ids: list[str],
) -> None:
    """Release selected drivers from their adjacency clusters."""
    id_set = set(channel_ids)
    for ch in project.channels:
        if ch.id in id_set:
            ch.placement.adjacent_group = ""
            ch.placement.adjacent_order = 0
    _cleanup_orphan_adjacent_groups(project)


def _unpack_cluster_positions(
    members: list[DriverChannel],
    cluster_center: np.ndarray,
    nozzle: np.ndarray,
    yaw_deg: float = 0.0,
    mode: str = "side",
    gap_mm: float = 0.15,
) -> list[np.ndarray]:
    """Compute world center coordinates for each member inside a packed adjacent cluster."""
    align = "z" if members[0].driver.driver_type.value in ("DD", "PLANAR") else "x"
    rot = build_compact_driver_rotation(
        nozzle - cluster_center,
        align_axis=align,
        rot_x_deg=0.0,
        rot_y_deg=0.0,
        rot_z_deg=float(yaw_deg),
    )
    if mode == "stack":
        axis = rot[:, 2]
        sizes = [float(m.driver.pkg_height_mm) for m in members]
    else:
        axis = rot[:, 1]
        sizes = [float(m.driver.pkg_width_mm) for m in members]
    total_span = sum(sizes) + float(gap_mm) * max(len(sizes) - 1, 0)
    cursor = -0.5 * total_span
    positions: list[np.ndarray] = []
    for sz in sizes:
        c_off = cursor + 0.5 * sz
        positions.append(cluster_center + axis * c_off)
        cursor += sz + float(gap_mm)
    return positions


def snap_drivers_adjacent(
    project: IEMProject,
    channel_ids: list[str],
    mode: str = "side",
    gap_mm: float = 0.15,
) -> list[str]:
    """Snap selected drivers cleanly adjacent to the first (anchor) driver.

    - `mode == "side"`: places drivers side-by-side along the anchor's local Y axis (`+Y`, then `-Y`).
    - `mode == "stack"`: stacks drivers vertically along the anchor's local Z axis.
    """
    selected = [
        ch for cid in channel_ids
        for ch in project.channels
        if ch.id == cid
    ]
    if len(selected) < 2:
        return []

    anchor = selected[0]
    existing_groups = {
        ch.placement.adjacent_group
        for ch in project.channels
        if ch.placement.adjacent_group
    }
    if anchor.placement.adjacent_group:
        adj_group = anchor.placement.adjacent_group
    else:
        n = 1
        while f"Adj {n}" in existing_groups:
            n += 1
        adj_group = f"Adj {n}"
    for order_i, ch in enumerate(selected):
        ch.placement.adjacent_group = adj_group
        ch.placement.adjacent_mode = mode
        ch.placement.adjacent_gap_mm = float(gap_mm)
        ch.placement.adjacent_order = order_i
    _cleanup_orphan_adjacent_groups(project)
    anchor_pos = np.array([anchor.placement.x_mm, anchor.placement.y_mm, anchor.placement.z_mm], dtype=float)
    nozzle = np.asarray((project.shell.nozzle_exit_mm + [0.0, 0.0, 0.0])[:3], dtype=float)
    align = "z" if anchor.driver.driver_type.value in ("DD", "PLANAR") else "x"
    rot = build_compact_driver_rotation(
        nozzle - anchor_pos,
        align_axis=align,
        rot_x_deg=float(anchor.placement.rot_x_deg),
        rot_y_deg=float(anchor.placement.rot_y_deg),
        rot_z_deg=float(anchor.placement.yaw_deg),
    )

    moved_labels: list[str] = []
    if mode == "stack":
        axis = rot[:, 2]
        prev_h = float(anchor.driver.pkg_height_mm)
        offset = 0.0
        for ch in selected[1:]:
            curr_h = float(ch.driver.pkg_height_mm)
            offset += 0.5 * prev_h + 0.5 * curr_h + float(gap_mm)
            pos = anchor_pos + axis * offset
            ch.placement.x_mm = round(float(pos[0]), 2)
            ch.placement.y_mm = round(float(pos[1]), 2)
            ch.placement.z_mm = round(float(pos[2]), 2)
            ch.placement.rot_x_deg = float(anchor.placement.rot_x_deg)
            ch.placement.rot_y_deg = float(anchor.placement.rot_y_deg)
            ch.placement.yaw_deg = float(anchor.placement.yaw_deg)
            prev_h = curr_h
            moved_labels.append(ch.label)
    else:
        axis = rot[:, 1]
        pos_edge = 0.5 * float(anchor.driver.pkg_width_mm)
        neg_edge = -0.5 * float(anchor.driver.pkg_width_mm)
        for idx, ch in enumerate(selected[1:]):
            curr_w = float(ch.driver.pkg_width_mm)
            if idx % 2 == 0:
                center_off = pos_edge + float(gap_mm) + 0.5 * curr_w
                pos_edge = center_off + 0.5 * curr_w
            else:
                center_off = neg_edge - float(gap_mm) - 0.5 * curr_w
                neg_edge = center_off - 0.5 * curr_w
            pos = anchor_pos + axis * center_off
            ch.placement.x_mm = round(float(pos[0]), 2)
            ch.placement.y_mm = round(float(pos[1]), 2)
            ch.placement.z_mm = round(float(pos[2]), 2)
            ch.placement.rot_x_deg = float(anchor.placement.rot_x_deg)
            ch.placement.rot_y_deg = float(anchor.placement.rot_y_deg)
            ch.placement.yaw_deg = float(anchor.placement.yaw_deg)
            moved_labels.append(ch.label)
    return moved_labels
