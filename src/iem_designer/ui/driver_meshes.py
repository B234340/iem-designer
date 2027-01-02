"""Realistic 3D OpenGL transducer geometry builders and silicone tube extrusion.

Renders physical IEM driver silhouettes by transducer type (DD, BA single/dual, Planar,
EST, BCD) with metallic casings, accent trim rings, protruding acoustic spouts, solder pads,
magnet yokes, and smooth parallel-transport 3D curved acoustic tubes.
"""

from collections import OrderedDict
from typing import Optional

import numpy as np

_TUBE_MESH_CACHE: "OrderedDict[tuple, tuple[np.ndarray, np.ndarray]]" = OrderedDict()
_MAX_TUBE_MESH_CACHE = 64


def _get_cached_tube_mesh(
    curve_pts: np.ndarray,
    radius_mm: float,
    segments: int = 14,
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    key = (
        np.ascontiguousarray(curve_pts, dtype=np.float32).tobytes(),
        round(float(radius_mm), 4),
        int(segments),
    )
    cached = _TUBE_MESH_CACHE.get(key)
    if cached is not None:
        _TUBE_MESH_CACHE.move_to_end(key)
        return cached
    mesh = native_build_tube_mesh(curve_pts, radius_mm, segments=segments)
    if mesh is not None:
        _TUBE_MESH_CACHE[key] = mesh
        if len(_TUBE_MESH_CACHE) > _MAX_TUBE_MESH_CACHE:
            _TUBE_MESH_CACHE.popitem(last=False)
    return mesh

from iem_designer.engine.layout import build_compact_driver_rotation, pack_nozzle_bores
from iem_designer.engine.native_accel import is_native_enabled, native_build_tube_mesh
from iem_designer.models import DriverType
from iem_designer.models.project import DriverChannel

try:
    from OpenGL import GL  # type: ignore[import-untyped]
except Exception:  # pragma: no cover - headless fallback
    GL = None

_DUAL_BA_KEYWORDS = (
    "dual",
    "hodvtec",
    "hvdec",
    "eagq",
    "fwek",
    "ecgk",
    "38d1xj",
    "38d2xj",
    "twfk",
    "swfk",
    "30017",
    "31736",
    "30783",
    "32625",
    "31118",
    "2389d",
    "28a005",
    "29ac005",
    "gk-",
    "26a005",
    "e50dt",
    "44a005",
    "37aax",
    "38am",
    "dtec",
    "28uap",
)

_COL_SILVER = (0.76, 0.78, 0.82, 1.0)
_COL_NICKEL_DARK = (0.48, 0.51, 0.56, 1.0)
_COL_GUNMETAL = (0.28, 0.30, 0.35, 1.0)
_COL_DARK_BORE = (0.06, 0.07, 0.09, 1.0)
_COL_BRASS = (0.82, 0.68, 0.36, 1.0)
_COL_GOLD = (0.94, 0.76, 0.24, 1.0)
_COL_COPPER = (0.76, 0.44, 0.22, 1.0)
_COL_COLLISION = (0.93, 0.26, 0.26, 1.0)
_COL_SELECT = (0.98, 0.80, 0.08, 1.0)


def _set_material(
    rgba: tuple[float, float, float, float],
    specular: tuple[float, float, float, float] = (0.75, 0.78, 0.82, 1.0),
    shininess: float = 64.0,
) -> None:
    if GL is None:
        return
    GL.glMaterialfv(GL.GL_FRONT_AND_BACK, GL.GL_AMBIENT_AND_DIFFUSE, rgba)
    GL.glMaterialfv(GL.GL_FRONT_AND_BACK, GL.GL_SPECULAR, specular)
    GL.glMaterialf(GL.GL_FRONT_AND_BACK, GL.GL_SHININESS, float(shininess))


def _orthonormal_basis(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return right-handed orthonormal basis (u, v, w) where w = normalize(axis)."""
    norm = float(np.linalg.norm(axis))
    w = axis / norm if norm > 1e-9 else np.array([0.0, 0.0, 1.0], dtype=float)
    ref = np.array([0.0, 0.0, 1.0], dtype=float) if abs(w[2]) < 0.9 else np.array([1.0, 0.0, 0.0], dtype=float)
    u = np.cross(ref, w)
    u_len = float(np.linalg.norm(u))
    u = u / u_len if u_len > 1e-9 else np.array([1.0, 0.0, 0.0], dtype=float)
    v = np.cross(w, u)
    return u, v, w


def _draw_cylinder(
    p0: np.ndarray,
    p1: np.ndarray,
    r0: float,
    r1: float,
    segments: int = 24,
    cap0: bool = True,
    cap1: bool = True,
) -> None:
    """Draw a smooth-shaded cylinder/frustum between 3D points p0 and p1."""
    if GL is None:
        return
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    axis = p1 - p0
    height = float(np.linalg.norm(axis))
    if height < 1e-6:
        return
    u, v, w = _orthonormal_basis(axis)
    angles = np.linspace(0.0, 2.0 * np.pi, segments + 1)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    # Slope factor for proper frustum side normals
    slope = (r0 - r1) / height
    GL.glBegin(GL.GL_QUAD_STRIP)
    for ca, sa in zip(cos_a, sin_a):
        radial = ca * u + sa * v
        n = radial + slope * w
        n_len = float(np.linalg.norm(n))
        if n_len > 1e-9:
            n = n / n_len
        GL.glNormal3f(float(n[0]), float(n[1]), float(n[2]))
        v0 = p0 + r0 * radial
        v1 = p1 + r1 * radial
        GL.glVertex3f(float(v0[0]), float(v0[1]), float(v0[2]))
        GL.glVertex3f(float(v1[0]), float(v1[1]), float(v1[2]))
    GL.glEnd()

    if cap0 and r0 > 1e-6:
        GL.glBegin(GL.GL_TRIANGLE_FAN)
        GL.glNormal3f(float(-w[0]), float(-w[1]), float(-w[2]))
        GL.glVertex3f(float(p0[0]), float(p0[1]), float(p0[2]))
        for ca, sa in zip(cos_a[::-1], sin_a[::-1]):
            pt = p0 + r0 * (ca * u + sa * v)
            GL.glVertex3f(float(pt[0]), float(pt[1]), float(pt[2]))
        GL.glEnd()

    if cap1 and r1 > 1e-6:
        GL.glBegin(GL.GL_TRIANGLE_FAN)
        GL.glNormal3f(float(w[0]), float(w[1]), float(w[2]))
        GL.glVertex3f(float(p1[0]), float(p1[1]), float(p1[2]))
        for ca, sa in zip(cos_a, sin_a):
            pt = p1 + r1 * (ca * u + sa * v)
            GL.glVertex3f(float(pt[0]), float(pt[1]), float(pt[2]))
        GL.glEnd()


def _draw_beveled_box(
    hx: float,
    hy: float,
    hz: float,
    bevel: float = 0.22,
    center: Optional[np.ndarray] = None,
) -> None:
    """Draw a local-origin metallic housing box with subtle edge bevel chamfers."""
    if GL is None:
        return
    cx, cy, cz = (0.0, 0.0, 0.0) if center is None else (float(center[0]), float(center[1]), float(center[2]))
    b = float(np.clip(bevel, 0.0, min(hx, hy, hz) * 0.35))
    ix, iy, iz = hx - b, hy - b, hz - b

    # 6 main inset flat faces
    faces = [
        # +X
        ((1.0, 0.0, 0.0), [(hx, -iy, -iz), (hx, iy, -iz), (hx, iy, iz), (hx, -iy, iz)]),
        # -X
        ((-1.0, 0.0, 0.0), [(-hx, iy, -iz), (-hx, -iy, -iz), (-hx, -iy, iz), (-hx, iy, iz)]),
        # +Y
        ((0.0, 1.0, 0.0), [(ix, hy, -iz), (-ix, hy, -iz), (-ix, hy, iz), (ix, hy, iz)]),
        # -Y
        ((0.0, -1.0, 0.0), [(-ix, -hy, -iz), (ix, -hy, -iz), (ix, -hy, iz), (-ix, -hy, iz)]),
        # +Z
        ((0.0, 0.0, 1.0), [(-ix, -iy, hz), (ix, -iy, hz), (ix, iy, hz), (-ix, iy, hz)]),
        # -Z
        ((0.0, 0.0, -1.0), [(-ix, iy, -hz), (ix, iy, -hz), (ix, -iy, -hz), (-ix, -iy, -hz)]),
    ]
    GL.glBegin(GL.GL_QUADS)
    for n, quad in faces:
        GL.glNormal3f(*n)
        for px, py, pz in quad:
            GL.glVertex3f(cx + px, cy + py, cz + pz)

    if b > 1e-4:
        s2 = 0.70710678
        # 12 chamfer strips along edges
        chamfers = [
            # Parallel to X (4 edges)
            ((0.0, s2, s2), [(-ix, iy, hz), (ix, iy, hz), (ix, hy, iz), (-ix, hy, iz)]),
            ((0.0, -s2, s2), [(-ix, -hy, iz), (ix, -hy, iz), (ix, -iy, hz), (-ix, -iy, hz)]),
            ((0.0, s2, -s2), [(-ix, hy, -iz), (ix, hy, -iz), (ix, iy, -hz), (-ix, iy, -hz)]),
            ((0.0, -s2, -s2), [(-ix, -iy, -hz), (ix, -iy, -hz), (ix, -hy, -iz), (-ix, -hy, -iz)]),
            # Parallel to Y (4 edges)
            ((s2, 0.0, s2), [(ix, -iy, hz), (hx, -iy, iz), (hx, iy, iz), (ix, iy, hz)]),
            ((-s2, 0.0, s2), [(-hx, -iy, iz), (-ix, -iy, hz), (-ix, iy, hz), (-hx, iy, iz)]),
            ((s2, 0.0, -s2), [(hx, -iy, -iz), (ix, -iy, -hz), (ix, iy, -hz), (hx, iy, -iz)]),
            ((-s2, 0.0, -s2), [(-ix, -iy, -hz), (-hx, -iy, -iz), (-hx, iy, -iz), (-ix, iy, -hz)]),
            # Parallel to Z (4 edges)
            ((s2, s2, 0.0), [(hx, iy, -iz), (ix, hy, -iz), (ix, hy, iz), (hx, iy, iz)]),
            ((s2, -s2, 0.0), [(ix, -hy, -iz), (hx, -iy, -iz), (hx, -iy, iz), (ix, -hy, iz)]),
            ((-s2, s2, 0.0), [(-ix, hy, -iz), (-hx, iy, -iz), (-hx, iy, iz), (-ix, hy, iz)]),
            ((-s2, -s2, 0.0), [(-hx, -iy, -iz), (-ix, -hy, -iz), (-ix, -hy, iz), (-hx, -iy, iz)]),
        ]
        for n, quad in chamfers:
            GL.glNormal3f(*n)
            for px, py, pz in quad:
                GL.glVertex3f(cx + px, cy + py, cz + pz)
    GL.glEnd()

    if b > 1e-4:
        # 8 corner triangular facets
        s3 = 0.57735027
        GL.glBegin(GL.GL_TRIANGLES)
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                for sz in (-1.0, 1.0):
                    GL.glNormal3f(sx * s3, sy * s3, sz * s3)
                    GL.glVertex3f(cx + sx * hx, cy + sy * iy, cz + sz * iz)
                    GL.glVertex3f(cx + sx * ix, cy + sy * hy, cz + sz * iz)
                    GL.glVertex3f(cx + sx * ix, cy + sy * iy, cz + sz * hz)
        GL.glEnd()


def _euler_rotation_3x3(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = np.deg2rad([rx_deg, ry_deg, rz_deg])
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    mx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=float)
    my = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=float)
    mz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    return mz @ my @ mx


_DEFAULT_NOZZLE_DIR = np.array([-0.36, -0.44, 0.82], dtype=float)
_DEFAULT_NOZZLE_DIR /= float(np.linalg.norm(_DEFAULT_NOZZLE_DIR))


def _build_local_frame(origin: np.ndarray, target_dir: np.ndarray, align_axis: str = "x", ch: Optional[DriverChannel] = None) -> tuple[np.ndarray, np.ndarray]:
    """Return (rot_3x3, gl_mat_col_major_16) using compact flat orientation matching layout.py."""
    rx = float(ch.placement.rot_x_deg) if ch is not None else 0.0
    ry = float(ch.placement.rot_y_deg) if ch is not None else 0.0
    rz = float(ch.placement.yaw_deg) if ch is not None else 0.0
    rot = build_compact_driver_rotation(target_dir, align_axis=align_axis, rot_x_deg=rx, rot_y_deg=ry, rot_z_deg=rz)

    mat = np.eye(4, dtype=np.float32)
    mat[:3, :3] = rot.astype(np.float32)
    mat[:3, 3] = origin.astype(np.float32)
    # Column-major for OpenGL glMultMatrixf
    return rot, mat.T.copy()


def _is_dual_ba(driver_name: str) -> bool:
    low = driver_name.lower()
    return any(k in low for k in _DUAL_BA_KEYWORDS)


def _draw_dd(
    ch: DriverChannel,
    accent: tuple[float, float, float, float],
    is_sel: bool,
    is_coll: bool,
) -> np.ndarray:
    """Draw a Dynamic Driver (circular basket + magnet yoke + front port + solder tabs)."""
    r_outer = max(float(ch.driver.pkg_length_mm) * 0.5, 2.5)
    h_total = max(float(ch.driver.pkg_height_mm), 3.0)
    z_front = h_total * 0.22
    z_back = -h_total * 0.22

    body_col = _COL_COLLISION if is_coll else _COL_GUNMETAL
    trim_col = _COL_SELECT if is_sel else (_COL_COLLISION if is_coll else accent)

    # Outer metallic basket
    _set_material(body_col, specular=(0.75, 0.78, 0.85, 1.0), shininess=68.0)
    _draw_cylinder(np.array([0.0, 0.0, z_back]), np.array([0.0, 0.0, z_front]), r_outer * 0.94, r_outer, segments=28)

    # Colored accent trim ring around front bezel
    _set_material(trim_col, specular=(0.90, 0.90, 0.95, 1.0), shininess=80.0)
    _draw_cylinder(
        np.array([0.0, 0.0, z_front - 0.12]),
        np.array([0.0, 0.0, z_front + 0.16]),
        r_outer * 1.01,
        r_outer * 0.97,
        segments=28,
        cap0=False,
    )

    # Front brushed silver protective grille/dome cap
    _set_material(_COL_SILVER, specular=(0.92, 0.94, 0.98, 1.0), shininess=90.0)
    _draw_cylinder(
        np.array([0.0, 0.0, z_front + 0.10]),
        np.array([0.0, 0.0, z_front + 0.42]),
        r_outer * 0.82,
        r_outer * 0.58,
        segments=28,
    )

    # Front acoustic port collar (tube attachment spout)
    r_spout = float(np.clip(r_outer * 0.26, 0.85, 1.55))
    z_spout_tip = z_front + 1.45
    _set_material(_COL_NICKEL_DARK, specular=(0.85, 0.88, 0.92, 1.0), shininess=75.0)
    _draw_cylinder(
        np.array([0.0, 0.0, z_front + 0.35]),
        np.array([0.0, 0.0, z_spout_tip]),
        r_spout * 1.12,
        r_spout,
        segments=20,
        cap1=False,
    )
    _set_material(_COL_DARK_BORE, specular=(0.1, 0.1, 0.1, 1.0), shininess=8.0)
    _draw_cylinder(
        np.array([0.0, 0.0, z_spout_tip - 0.25]),
        np.array([0.0, 0.0, z_spout_tip + 0.01]),
        r_spout * 0.72,
        r_spout * 0.72,
        segments=16,
        cap0=False,
    )

    # Rear stepped neodymium magnet yoke + center vent
    r_mag = r_outer * 0.62
    z_mag = z_back - h_total * 0.32
    _set_material(_COL_NICKEL_DARK, specular=(0.80, 0.82, 0.88, 1.0), shininess=72.0)
    _draw_cylinder(np.array([0.0, 0.0, z_back]), np.array([0.0, 0.0, z_mag]), r_mag, r_mag * 0.94, segments=24)

    _set_material(_COL_DARK_BORE, specular=(0.05, 0.05, 0.05, 1.0), shininess=4.0)
    _draw_cylinder(
        np.array([0.0, 0.0, z_mag + 0.05]),
        np.array([0.0, 0.0, z_mag - 0.03]),
        r_mag * 0.26,
        r_mag * 0.26,
        segments=16,
        cap0=False,
    )

    # Two gold solder tabs on rear rim (+/-)
    _set_material(_COL_GOLD, specular=(0.95, 0.88, 0.55, 1.0), shininess=96.0)
    for sign_y in (-1.0, 1.0):
        _draw_beveled_box(0.45, 0.32, 0.16, bevel=0.04, center=np.array([0.0, sign_y * (r_mag + 0.55), z_back - 0.12]))

    return np.array([0.0, 0.0, z_spout_tip], dtype=float)


def _draw_ba(
    ch: DriverChannel,
    accent: tuple[float, float, float, float],
    is_sel: bool,
    is_coll: bool,
) -> np.ndarray:
    """Draw a Single or Dual Balanced Armature (nickel-silver can + spout + gold pads)."""
    hx = max(float(ch.driver.pkg_length_mm) * 0.5, 1.8)
    hy = max(float(ch.driver.pkg_width_mm) * 0.5, 1.1)
    hz = max(float(ch.driver.pkg_height_mm) * 0.5, 1.0)
    dual = _is_dual_ba(ch.driver.name)

    can_col = (0.85, 0.35, 0.35, 1.0) if is_coll else _COL_SILVER
    band_col = _COL_SELECT if is_sel else (_COL_COLLISION if is_coll else accent)
    spout_r = float(np.clip(min(hy, hz) * 0.36, 0.48, 0.78))
    spout_len = 1.35

    if dual:
        gap = 0.18
        sub_hz = max((hz * 2.0 - gap) * 0.25, 0.55)
        offsets_z = [-(sub_hz + gap * 0.5), (sub_hz + gap * 0.5)]
        for oz in offsets_z:
            # Main metallic can
            _set_material(can_col, specular=(0.90, 0.92, 0.96, 1.0), shininess=88.0)
            _draw_beveled_box(hx, hy, sub_hz, bevel=0.18, center=np.array([0.0, 0.0, oz]))
            # Accent cap band near rear
            _set_material(band_col, specular=(0.82, 0.85, 0.90, 1.0), shininess=70.0)
            _draw_beveled_box(0.32, hy * 1.02, sub_hz * 1.02, bevel=0.06, center=np.array([-hx * 0.42, 0.0, oz]))
            # Two gold solder pads on -X rear face per can
            _set_material(_COL_GOLD, specular=(0.95, 0.88, 0.55, 1.0), shininess=96.0)
            for sy in (-0.42 * hy, 0.42 * hy):
                _draw_beveled_box(0.14, 0.28, 0.22, bevel=0.03, center=np.array([-hx - 0.10, sy, oz]))

        # Shared front manifold block + twin/ovoid brass-silver acoustic spout
        _set_material(_COL_NICKEL_DARK, specular=(0.85, 0.88, 0.92, 1.0), shininess=75.0)
        _draw_beveled_box(0.28, hy * 0.65, hz * 0.78, bevel=0.08, center=np.array([hx + 0.18, 0.0, 0.0]))
        for oz in offsets_z:
            _set_material(_COL_BRASS, specular=(0.95, 0.86, 0.55, 1.0), shininess=90.0)
            _draw_cylinder(
                np.array([hx + 0.32, 0.0, oz * 0.55]),
                np.array([hx + spout_len, 0.0, oz * 0.38]),
                spout_r * 0.95,
                spout_r * 0.86,
                segments=16,
                cap1=False,
            )
            _set_material(_COL_DARK_BORE, specular=(0.05, 0.05, 0.05, 1.0), shininess=4.0)
            _draw_cylinder(
                np.array([hx + spout_len - 0.20, 0.0, oz * 0.38]),
                np.array([hx + spout_len + 0.01, 0.0, oz * 0.38]),
                spout_r * 0.62,
                spout_r * 0.62,
                segments=12,
                cap0=False,
            )
        return np.array([hx + spout_len, 0.0, 0.0], dtype=float)

    # Single BA can
    _set_material(can_col, specular=(0.90, 0.92, 0.96, 1.0), shininess=88.0)
    _draw_beveled_box(hx, hy, hz, bevel=0.20)
    # Lid seam groove line ring
    _set_material(_COL_NICKEL_DARK, specular=(0.75, 0.78, 0.82, 1.0), shininess=60.0)
    _draw_beveled_box(hx * 1.01, hy * 1.01, 0.08, bevel=0.02, center=np.array([0.0, 0.0, hz * 0.45]))
    # Subtle accent band
    _set_material(band_col, specular=(0.82, 0.85, 0.90, 1.0), shininess=70.0)
    _draw_beveled_box(0.36, hy * 1.025, hz * 1.025, bevel=0.06, center=np.array([-hx * 0.35, 0.0, 0.0]))

    # Front protruding cylindrical spout (+X)
    _set_material(_COL_BRASS, specular=(0.95, 0.86, 0.55, 1.0), shininess=90.0)
    _draw_cylinder(
        np.array([hx - 0.05, 0.0, 0.0]),
        np.array([hx + spout_len, 0.0, 0.0]),
        spout_r * 1.08,
        spout_r,
        segments=18,
        cap1=False,
    )
    _set_material(_COL_DARK_BORE, specular=(0.05, 0.05, 0.05, 1.0), shininess=4.0)
    _draw_cylinder(
        np.array([hx + spout_len - 0.20, 0.0, 0.0]),
        np.array([hx + spout_len + 0.01, 0.0, 0.0]),
        spout_r * 0.68,
        spout_r * 0.68,
        segments=14,
        cap0=False,
    )

    # Two rear gold solder pads (-X)
    _set_material(_COL_GOLD, specular=(0.95, 0.88, 0.55, 1.0), shininess=96.0)
    for sy in (-0.42 * hy, 0.42 * hy):
        _draw_beveled_box(0.14, 0.32, 0.28, bevel=0.04, center=np.array([-hx - 0.08, sy, 0.0]))

    return np.array([hx + spout_len, 0.0, 0.0], dtype=float)


def _draw_planar(
    ch: DriverChannel,
    accent: tuple[float, float, float, float],
    is_sel: bool,
    is_coll: bool,
) -> np.ndarray:
    """Draw a Planar Magnetic driver (slim CNC disc + copper trace core + magnet ribs)."""
    r = max(float(ch.driver.pkg_length_mm) * 0.5, 4.0)
    hz = max(float(ch.driver.pkg_height_mm) * 0.5, 0.9)
    frame_col = _COL_COLLISION if is_coll else _COL_SILVER
    trim_col = _COL_SELECT if is_sel else (_COL_COLLISION if is_coll else accent)

    # Outer CNC aluminum disc frame
    _set_material(frame_col, specular=(0.90, 0.92, 0.96, 1.0), shininess=85.0)
    _draw_cylinder(np.array([0.0, 0.0, -hz]), np.array([0.0, 0.0, hz]), r, r, segments=32)

    # Copper diaphragm trace core slightly recessed
    _set_material(_COL_COPPER, specular=(0.90, 0.65, 0.38, 1.0), shininess=80.0)
    _draw_cylinder(np.array([0.0, 0.0, -hz * 1.03]), np.array([0.0, 0.0, hz * 1.03]), r * 0.78, r * 0.78, segments=28)

    # 5 parallel neodymium magnet array bars on both faces
    _set_material(_COL_GUNMETAL, specular=(0.72, 0.75, 0.80, 1.0), shininess=65.0)
    for k in range(-2, 3):
        yk = k * (r * 0.30)
        half_len = float(np.sqrt(max((r * 0.78) ** 2 - yk * yk, 0.0)))
        if half_len > 0.6:
            for sz in (-1.0, 1.0):
                _draw_beveled_box(half_len, 0.24, 0.14, bevel=0.04, center=np.array([0.0, yk, sz * (hz + 0.08)]))

    # Accent trim ring
    _set_material(trim_col, specular=(0.90, 0.90, 0.95, 1.0), shininess=80.0)
    _draw_cylinder(np.array([0.0, 0.0, hz * 0.65]), np.array([0.0, 0.0, hz + 0.10]), r * 1.02, r * 0.96, segments=32, cap0=False)

    # Side gold solder tabs
    _set_material(_COL_GOLD, specular=(0.95, 0.88, 0.55, 1.0), shininess=96.0)
    for sy in (-0.25 * r, 0.25 * r):
        _draw_beveled_box(0.55, 0.34, 0.18, bevel=0.04, center=np.array([r + 0.20, sy, 0.0]))

    # Realistic tapered front acoustic chamber / funnel shroud -> wide-bore port collar
    r_collar = float(np.clip(r * 0.28, 0.85, 1.55))
    z_chamber0 = hz + 0.10
    z_chamber1 = hz + 1.05
    z_spout_tip = hz + 1.75
    _set_material(_COL_GUNMETAL, specular=(0.80, 0.83, 0.88, 1.0), shininess=72.0)
    _draw_cylinder(
        np.array([0.0, 0.0, z_chamber0]),
        np.array([0.0, 0.0, z_chamber1]),
        r * 0.76,
        r_collar * 1.12,
        segments=28,
        cap0=False,
        cap1=False,
    )
    _set_material(_COL_NICKEL_DARK, specular=(0.86, 0.89, 0.94, 1.0), shininess=78.0)
    _draw_cylinder(
        np.array([0.0, 0.0, z_chamber1 - 0.05]),
        np.array([0.0, 0.0, z_spout_tip]),
        r_collar * 1.12,
        r_collar,
        segments=22,
        cap1=False,
    )
    _set_material(_COL_DARK_BORE, specular=(0.1, 0.1, 0.1, 1.0), shininess=8.0)
    _draw_cylinder(
        np.array([0.0, 0.0, z_spout_tip - 0.24]),
        np.array([0.0, 0.0, z_spout_tip + 0.01]),
        r_collar * 0.72,
        r_collar * 0.72,
        segments=18,
        cap0=False,
    )

    return np.array([0.0, 0.0, z_spout_tip], dtype=float)


def _draw_est_transformer_block(hx: float, hy: float, hz: float, accent: tuple[float, float, float, float]) -> None:
    """Generic transformer block inside the package, for models whose transformer size is not known."""
    _draw_beveled_box(hx * 0.62, hy * 0.92, hz * 0.88, bevel=0.18, center=np.array([-hx * 0.36, 0.0, 0.0]))
    _set_material(accent, specular=(0.82, 0.84, 0.88, 1.0), shininess=65.0)
    _draw_beveled_box(hx * 0.42, hy * 0.68, 0.08, bevel=0.02, center=np.array([-hx * 0.36, 0.0, hz * 0.90]))


def _draw_est(
    ch: DriverChannel,
    accent: tuple[float, float, float, float],
    is_sel: bool,
    is_coll: bool,
) -> np.ndarray:
    """Draw an Electrostatic driver (step-up transformer block + dual gold tweeter capsules).

    With a nozzle length from the drawing, the package is the tweeter alone: a plain case with one nozzle.
    """
    if ch.driver.spout_length_mm is not None:
        half = 0.5 * np.array([ch.driver.pkg_length_mm, ch.driver.pkg_width_mm, ch.driver.pkg_height_mm], dtype=float)
        tip = float(half[0] + ch.driver.spout_length_mm)
        _set_material(_COL_COLLISION if is_coll else _COL_SILVER, specular=(0.90, 0.92, 0.96, 1.0), shininess=85.0)
        _draw_beveled_box(half[0], half[1], half[2], bevel=0.18, center=np.zeros(3))
        _set_material(_COL_SELECT if is_sel else accent, specular=(0.82, 0.84, 0.88, 1.0), shininess=65.0)
        _draw_beveled_box(half[0] * 0.5, half[1] * 0.7, 0.04, bevel=0.01, center=np.array([0.0, 0.0, half[2]]))
        _set_material(_COL_NICKEL_DARK, specular=(0.88, 0.90, 0.95, 1.0), shininess=82.0)
        _draw_cylinder(np.array([half[0], 0.0, 0.0]), np.array([tip, 0.0, 0.0]), 0.70, 0.70, segments=18, cap1=False)
        return np.array([tip, 0.0, 0.0], dtype=float)
    hx = max(float(ch.driver.pkg_length_mm) * 0.5, 2.5)
    hy = max(float(ch.driver.pkg_width_mm) * 0.5, 2.0)
    hz = max(float(ch.driver.pkg_height_mm) * 0.5, 1.4)

    tx_col = _COL_COLLISION if is_coll else _COL_GUNMETAL
    ring_col = _COL_SELECT if is_sel else (_COL_COLLISION if is_coll else _COL_GOLD)

    # Rear step-up transformer block, or a plain mounting plate when the transformer is a body of its own
    _set_material(tx_col, specular=(0.70, 0.72, 0.78, 1.0), shininess=58.0)
    if ch.driver.transformer_size_mm is not None:
        _draw_beveled_box(0.3, hy * 0.92, hz * 0.88, bevel=0.08, center=np.array([hx * 0.22 - 0.3, 0.0, 0.0]))
    else:
        _draw_est_transformer_block(hx, hy, hz, accent)

    # Dual circular gold-ringed electret capsules on front (+X)
    r_cap = min(hy * 0.50, hz * 0.85, 1.85)
    x_cap0 = hx * 0.22
    x_cap1 = hx * 0.88
    for sy in (-r_cap * 1.04, r_cap * 1.04):
        _set_material(ring_col, specular=(0.95, 0.88, 0.55, 1.0), shininess=96.0)
        _draw_cylinder(np.array([x_cap0, sy, 0.0]), np.array([x_cap1, sy, 0.0]), r_cap, r_cap * 0.96, segments=24)
        # Silver acoustic mesh center
        _set_material(_COL_SILVER, specular=(0.90, 0.92, 0.96, 1.0), shininess=85.0)
        _draw_cylinder(np.array([x_cap1 - 0.05, sy, 0.0]), np.array([x_cap1 + 0.08, sy, 0.0]), r_cap * 0.78, r_cap * 0.74, segments=20)
        # Short twin acoustic spouts
        _set_material(_COL_BRASS, specular=(0.95, 0.86, 0.55, 1.0), shininess=90.0)
        _draw_cylinder(np.array([x_cap1 + 0.06, sy, 0.0]), np.array([x_cap1 + 0.72, sy * 0.65, 0.0]), 0.46, 0.42, segments=14, cap1=False)
        # Converging Y-manifold branch connecting each twin capsule spout into the single collector
        _set_material(ring_col, specular=(0.82, 0.84, 0.88, 1.0), shininess=68.0)
        _draw_cylinder(np.array([x_cap1 + 0.68, sy * 0.65, 0.0]), np.array([x_cap1 + 1.48, 0.0, 0.0]), 0.40, 0.48, segments=14, cap0=False, cap1=False)

    # Central EST Y-manifold collector collar
    x_tip = x_cap1 + 1.75
    _set_material(_COL_NICKEL_DARK, specular=(0.88, 0.90, 0.95, 1.0), shininess=82.0)
    _draw_cylinder(np.array([x_cap1 + 1.38, 0.0, 0.0]), np.array([x_tip, 0.0, 0.0]), 0.62, 0.58, segments=18, cap1=False)
    _set_material(_COL_DARK_BORE, specular=(0.1, 0.1, 0.1, 1.0), shininess=8.0)
    _draw_cylinder(np.array([x_tip - 0.20, 0.0, 0.0]), np.array([x_tip + 0.01, 0.0, 0.0]), 0.40, 0.40, segments=14, cap0=False)

    return np.array([x_tip, 0.0, 0.0], dtype=float)


def _draw_transformer(
    ch: DriverChannel,
    accent: tuple[float, float, float, float],
    is_sel: bool,
    is_coll: bool,
) -> np.ndarray:
    """Draw the separate step-up transformer: cast block with the input and output boards on top."""
    hx, hy, hz = 0.5 * ch.driver.pkg_length_mm, 0.5 * ch.driver.pkg_width_mm, 0.5 * ch.driver.pkg_height_mm
    _set_material(
        _COL_COLLISION if is_coll else (_COL_SELECT if is_sel else _COL_GUNMETAL),
        specular=(0.70, 0.72, 0.78, 1.0),
        shininess=58.0,
    )
    _draw_beveled_box(hx, hy, hz - 0.1, bevel=0.18, center=np.array([0.0, 0.0, -0.1]))
    _set_material(accent, specular=(0.82, 0.84, 0.88, 1.0), shininess=65.0)
    for sx in (-0.5, 0.5):
        _draw_beveled_box(hx * 0.34, hy * 0.62, 0.1, bevel=0.02, center=np.array([sx * hx, 0.0, hz - 0.1]))
    return np.array([hx, 0.0, 0.0], dtype=float)


def _draw_bcd(
    ch: DriverChannel,
    accent: tuple[float, float, float, float],
    is_sel: bool,
    is_coll: bool,
) -> np.ndarray:
    """Draw a Bone Conduction driver (thin contact plate + piezo ceramic slab)."""
    hx = max(float(ch.driver.pkg_length_mm) * 0.5, 2.5)
    hy = max(float(ch.driver.pkg_width_mm) * 0.5, 2.0)
    hz = max(float(ch.driver.pkg_height_mm) * 0.5, 0.8)

    plate_col = _COL_COLLISION if is_coll else _COL_SILVER
    piezo_col = _COL_SELECT if is_sel else (_COL_COLLISION if is_coll else _COL_BRASS)

    # Metallic contact plate
    _set_material(plate_col, specular=(0.88, 0.90, 0.95, 1.0), shininess=82.0)
    _draw_beveled_box(hx, hy, hz * 0.55, bevel=0.16, center=np.array([0.0, 0.0, -hz * 0.25]))
    # Bonded brass/ceramic piezo element slab
    _set_material(piezo_col, specular=(0.92, 0.85, 0.52, 1.0), shininess=88.0)
    _draw_beveled_box(hx * 0.72, hy * 0.72, hz * 0.35, bevel=0.08, center=np.array([0.0, 0.0, hz * 0.45]))
    # Accent rim dot
    _set_material(accent, specular=(0.85, 0.88, 0.92, 1.0), shininess=72.0)
    _draw_beveled_box(0.35, hy * 0.65, 0.10, bevel=0.02, center=np.array([hx * 0.42, 0.0, hz * 0.78]))

    return np.array([hx, 0.0, 0.0], dtype=float)


def draw_realistic_driver(
    ch: DriverChannel,
    nozzle_pos: np.ndarray,
    accent_rgb: tuple[float, float, float],
    is_selected: bool = False,
    is_collision: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Render a realistic 3D driver and return `(world_spout_pos, world_spout_dir)`."""
    origin = np.array([ch.placement.x_mm, ch.placement.y_mm, ch.placement.z_mm], dtype=float)
    target_dir = np.asarray(nozzle_pos, dtype=float) - origin
    accent = (float(accent_rgb[0]), float(accent_rgb[1]), float(accent_rgb[2]), 1.0)

    dtype = ch.driver.driver_type
    align = "z" if dtype in (DriverType.DD, DriverType.PLANAR) else "x"
    rot, gl_mat = _build_local_frame(origin, target_dir, align_axis=align, ch=ch)
    local_axis = np.array([0.0, 0.0, 1.0], dtype=float) if align == "z" else np.array([1.0, 0.0, 0.0], dtype=float)
    world_spout_dir = rot @ local_axis
    sd_norm = float(np.linalg.norm(world_spout_dir))
    if sd_norm > 1e-6:
        world_spout_dir = world_spout_dir / sd_norm

    if GL is None:
        return origin, world_spout_dir

    GL.glPushMatrix()
    GL.glMultMatrixf(gl_mat)
    try:
        if dtype == DriverType.DD:
            local_spout = _draw_dd(ch, accent, is_selected, is_collision)
        elif dtype == DriverType.PLANAR:
            local_spout = _draw_planar(ch, accent, is_selected, is_collision)
        elif dtype == DriverType.EST:
            local_spout = _draw_est(ch, accent, is_selected, is_collision)
        elif ch.is_transformer:
            local_spout = _draw_transformer(ch, accent, is_selected, is_collision)
        elif dtype == DriverType.BCD:
            local_spout = _draw_bcd(ch, accent, is_selected, is_collision)
        else:
            local_spout = _draw_ba(ch, accent, is_selected, is_collision)
    finally:
        GL.glPopMatrix()

    return origin + rot @ local_spout, world_spout_dir


def draw_3d_tube(
    curve_pts: np.ndarray,
    radius_mm: float,
    rgba: tuple[float, float, float, float],
    segments: int = 12,
) -> None:
    """Extrude a smooth shaded 3D silicone tube along curve_pts using parallel-transport frames."""
    if GL is None or len(curve_pts) < 2:
        return
    if is_native_enabled():
        mesh = _get_cached_tube_mesh(curve_pts, radius_mm, segments=segments)
        if mesh is not None:
            verts, norms = mesh
            seg = min(int(segments), 64)
            verts_per_strip = (seg + 1) * 2
            n_strips = len(curve_pts) - 1
            _set_material(rgba, specular=(0.65, 0.70, 0.78, rgba[3]), shininess=52.0)
            GL.glEnableClientState(GL.GL_VERTEX_ARRAY)
            GL.glEnableClientState(GL.GL_NORMAL_ARRAY)
            GL.glVertexPointer(3, GL.GL_FLOAT, 0, verts)
            GL.glNormalPointer(GL.GL_FLOAT, 0, norms)
            for i in range(n_strips):
                GL.glDrawArrays(GL.GL_QUAD_STRIP, i * verts_per_strip, verts_per_strip)
            GL.glDisableClientState(GL.GL_NORMAL_ARRAY)
            GL.glDisableClientState(GL.GL_VERTEX_ARRAY)
            return

    pts = np.asarray(curve_pts, dtype=float)
    n_pts = len(pts)

    # Tangent vectors
    tangents = np.zeros_like(pts)
    tangents[0] = pts[1] - pts[0]
    tangents[-1] = pts[-1] - pts[-2]
    if n_pts > 2:
        tangents[1:-1] = pts[2:] - pts[:-2]
    norms = np.linalg.norm(tangents, axis=1, keepdims=True)
    tangents = np.where(norms > 1e-9, tangents / np.maximum(norms, 1e-9), np.array([0.0, 0.0, 1.0]))

    # Initial Bishop (parallel-transport) frame
    u, v, _ = _orthonormal_basis(tangents[0])
    angles = np.linspace(0.0, 2.0 * np.pi, segments + 1)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    rings = np.zeros((n_pts, segments + 1, 3), dtype=float)
    ring_n = np.zeros((n_pts, segments + 1, 3), dtype=float)
    for i in range(n_pts):
        if i > 0:
            t_prev = tangents[i - 1]
            t_curr = tangents[i]
            # Project previous normal onto plane perpendicular to t_curr
            u = u - np.dot(u, t_curr) * t_curr
            u_len = float(np.linalg.norm(u))
            if u_len < 1e-6:
                u, v, _ = _orthonormal_basis(t_curr)
            else:
                u = u / u_len
                v = np.cross(t_curr, u)
            _ = t_prev  # keep readable
        normals = cos_a[:, None] * u[None, :] + sin_a[:, None] * v[None, :]
        ring_n[i] = normals
        rings[i] = pts[i][None, :] + radius_mm * normals

    _set_material(rgba, specular=(0.65, 0.70, 0.78, rgba[3]), shininess=52.0)
    for i in range(n_pts - 1):
        GL.glBegin(GL.GL_QUAD_STRIP)
        for j in range(segments + 1):
            n0 = ring_n[i, j]
            p0 = rings[i, j]
            n1 = ring_n[i + 1, j]
            p1 = rings[i + 1, j]
            GL.glNormal3f(float(n0[0]), float(n0[1]), float(n0[2]))
            GL.glVertex3f(float(p0[0]), float(p0[1]), float(p0[2]))
            GL.glNormal3f(float(n1[0]), float(n1[1]), float(n1[2]))
            GL.glVertex3f(float(p1[0]), float(p1[1]), float(p1[2]))
        GL.glEnd()


def _draw_annulus(
    center: np.ndarray,
    axis: np.ndarray,
    r_inner: float,
    r_outer: float,
    segments: int = 24,
) -> None:
    """Draw a flat solid ring (annulus) centered at `center` with normal along `axis`."""
    if GL is None or r_outer <= r_inner + 1e-6:
        return
    u, v, w = _orthonormal_basis(axis)
    angles = np.linspace(0.0, 2.0 * np.pi, segments + 1)
    GL.glBegin(GL.GL_QUAD_STRIP)
    GL.glNormal3f(float(w[0]), float(w[1]), float(w[2]))
    for ca, sa in zip(np.cos(angles), np.sin(angles)):
        radial = ca * u + sa * v
        vi = center + r_inner * radial
        vo = center + r_outer * radial
        GL.glVertex3f(float(vi[0]), float(vi[1]), float(vi[2]))
        GL.glVertex3f(float(vo[0]), float(vo[1]), float(vo[2]))
    GL.glEnd()


def draw_nozzle_faceplate(
    nozzle_pos: np.ndarray,
    nozzle_dir: np.ndarray,
    nozzle_radius_mm: float,
    bore_ports: list[tuple[float, float, float, tuple[float, float, float]]],
) -> None:
    """Draw a machined multi-bore IEM nozzle exit collar with recessed acoustic ports.

    Each element in `bore_ports` is `(u_offset, v_offset, outer_radius_mm, accent_rgb)`.
    """
    if GL is None:
        return
    p = np.asarray(nozzle_pos, dtype=float)
    nd = np.asarray(nozzle_dir, dtype=float)
    nd_len = float(np.linalg.norm(nd))
    axis = nd / nd_len if nd_len > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=float)
    u, v, w = _orthonormal_basis(axis)

    r_outer = max(float(nozzle_radius_mm), 1.2)
    r_inner_lip = r_outer * 0.88
    p_back = p - w * 0.65
    p_baffle = p - w * 0.16
    p_front = p + w * 0.08

    # Outer machined gunmetal nozzle collar
    _set_material(_COL_GUNMETAL, specular=(0.88, 0.90, 0.95, 1.0), shininess=84.0)
    _draw_cylinder(p_back, p_front, r_outer, r_outer, segments=32, cap0=False, cap1=False)
    # Crisp beveled outer lip rim facing outward
    _set_material(_COL_NICKEL_DARK, specular=(0.92, 0.94, 0.98, 1.0), shininess=92.0)
    _draw_annulus(p_front, w, r_inner_lip, r_outer, segments=32)
    # Short inner bevel wall stepping down to the recessed baffle
    _set_material(_COL_GUNMETAL, specular=(0.75, 0.78, 0.82, 1.0), shininess=64.0)
    _draw_cylinder(p_baffle, p_front, r_inner_lip, r_inner_lip, segments=32, cap0=False, cap1=False)

    # Recessed dark acoustic baffle plate (eliminates hollow paper-thin look)
    _set_material((0.10, 0.12, 0.16, 1.0), specular=(0.30, 0.34, 0.40, 1.0), shininess=28.0)
    _draw_cylinder(p_baffle - w * 0.22, p_baffle, r_inner_lip * 1.01, r_inner_lip * 1.01, segments=32, cap0=True, cap1=True)

    # Individual machined sound-bore ports with solid wall thickness & deep dark holes
    for u_off, v_off, r_port, rgb in bore_ports:
        c_port = p_baffle + u_off * u + v_off * v
        r_hole = r_port * 0.70
        # Slight metallic accent collar so each bore matches its driver color
        collar_col = (
            min(rgb[0] * 0.65 + 0.30, 1.0),
            min(rgb[1] * 0.65 + 0.30, 1.0),
            min(rgb[2] * 0.65 + 0.30, 1.0),
            1.0,
        )
        _set_material(collar_col, specular=(0.90, 0.92, 0.96, 1.0), shininess=82.0)
        _draw_cylinder(c_port - w * 0.12, c_port + w * 0.08, r_port, r_port, segments=22, cap0=False, cap1=False)
        _draw_annulus(c_port + w * 0.08, w, r_hole, r_port, segments=22)

        # Deep dark inner acoustic bore hole
        _set_material(_COL_DARK_BORE, specular=(0.04, 0.04, 0.05, 1.0), shininess=4.0)
        _draw_cylinder(c_port - w * 0.10, c_port + w * 0.05, r_hole, r_hole, segments=20, cap0=True, cap1=True)

