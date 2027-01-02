"""Global driver-placement optimizer: signed-distance cavity model + batched simulated annealing.

Works on continuous position and rotation instead of a coarse grid, and stops after a fixed number
of iterations (never on wall-clock time), so the same project always yields the same layout.
"""

import itertools
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Optional

import numpy as np

from iem_designer.models.project import DriverChannel

from .native_accel import has_native_layout, native_layout_anneal, native_layout_cost

_BEND_PTS = 15
_NECK_PTS = 4


@dataclass
class CavityField:
    """Signed clearance [mm] to the nearest inner wall on a voxel grid (positive = free space)."""

    origin: np.ndarray
    voxel_mm: float
    clearance: np.ndarray
    volume_mm3: float
    wall_pts: np.ndarray  # dense samples of the real mesh around the cavity, for the final check

    def sample(self, pts: np.ndarray) -> np.ndarray:
        """Trilinear clearance at `(..., 3)` points; outside the grid it keeps decreasing."""
        shape = np.array(self.clearance.shape)
        g = (pts - self.origin) / self.voxel_mm
        g_in = np.clip(g, 0.0, shape - 1.001)
        outside = np.sqrt(np.sum((g - g_in) ** 2, axis=-1)) * self.voxel_mm
        i0 = g_in.astype(np.int64)
        f = g_in - i0
        flat = self.clearance.ravel()
        sy, sz = int(shape[1] * shape[2]), int(shape[2])
        base = i0[..., 0] * sy + i0[..., 1] * sz + i0[..., 2]
        fx, fy, fz = f[..., 0], f[..., 1], f[..., 2]

        def _edge(off: int) -> np.ndarray:
            lo = flat[base + off]
            return lo + (flat[base + off + 1] - lo) * fz

        c0 = _edge(0)
        c0 = c0 + (_edge(sz) - c0) * fy
        c1 = _edge(sy)
        c1 = c1 + (_edge(sy + sz) - c1) * fy
        return c0 + (c1 - c0) * fx - outside


def _mesh_surface_points(tri: np.ndarray, spacing_mm: float = 0.3) -> np.ndarray:
    """Regular barycentric samples of every triangle, at most ~`spacing_mm` apart."""
    edge = np.max(np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2), axis=1)
    steps = np.maximum(np.ceil(edge / spacing_mm).astype(int), 1)
    out = []
    for m in np.unique(steps):
        i, j = np.meshgrid(np.arange(m + 1), np.arange(m + 1), indexing="ij")
        ok = i + j <= m
        w = np.column_stack([i[ok], j[ok], m - i[ok] - j[ok]]) / m
        out.append(np.einsum("kc,tcd->tkd", w, tri[steps == m]).reshape(-1, 3))
    pts = np.vstack(out) if out else np.empty((0, 3))
    # Neighbouring (and tiny) triangles repeat the same spots
    cell = np.round(pts / (0.5 * spacing_mm)).astype(np.int64)
    _, first = np.unique(cell @ np.array([1 << 42, 1 << 21, 1]), return_index=True)
    return pts[np.sort(first)]


def build_cavity_field(
    verts: np.ndarray,
    faces: np.ndarray,
    nozzle: np.ndarray,
    nozzle_dir: np.ndarray,
    voxel_mm: float = 0.4,
) -> Optional[CavityField]:
    """Voxelize the closed shell mesh and return the clearance field of its internal cavity.

    Returns None when no enclosed cavity is found (open mesh, solid body, leaking shell).
    """
    from scipy.ndimage import distance_transform_edt, label

    v = np.asarray(verts, dtype=float)
    tri = v[np.asarray(faces, dtype=np.int64)]
    lo = v.min(axis=0) - 2.0 * voxel_mm
    shape = np.ceil((v.max(axis=0) + 2.0 * voxel_mm - lo) / voxel_mm).astype(int) + 1
    # Irrational-like sub-voxel offset keeps rays off mesh vertices and axis-aligned edges
    origin = lo + voxel_mm * np.array([0.137, 0.271, 0.0])

    # Rasterize triangles onto vertical rays: one (triangle, column) pair per covered grid column
    t_lo = np.ceil((tri[:, :, :2].min(axis=1) - origin[:2]) / voxel_mm).astype(int)
    t_hi = np.floor((tri[:, :, :2].max(axis=1) - origin[:2]) / voxel_mm).astype(int)
    span = np.maximum(t_hi - t_lo + 1, 0)
    count = span[:, 0] * span[:, 1]
    t_idx = np.repeat(np.arange(len(tri)), count)
    k = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
    ix = t_lo[t_idx, 0] + k // span[t_idx, 1]
    iy = t_lo[t_idx, 1] + k % span[t_idx, 1]
    a, b, c = tri[t_idx, 0], tri[t_idx, 1], tri[t_idx, 2]
    px, py = origin[0] + ix * voxel_mm, origin[1] + iy * voxel_mm
    det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        u = ((px - a[:, 0]) * (c[:, 1] - a[:, 1]) - (py - a[:, 1]) * (c[:, 0] - a[:, 0])) / det
        w = ((b[:, 0] - a[:, 0]) * (py - a[:, 1]) - (b[:, 1] - a[:, 1]) * (px - a[:, 0])) / det
        hit = (np.abs(det) > 1e-12) & (u >= 0.0) & (w >= 0.0) & (u + w < 1.0)
    z = a[hit, 2] + u[hit] * (b[hit, 2] - a[hit, 2]) + w[hit] * (c[hit, 2] - a[hit, 2])

    # Parity of surface crossings below each voxel tells material from empty space
    iz = np.clip(np.ceil((z - origin[2]) / voxel_mm).astype(int), 0, shape[2] - 1)
    toggles = np.zeros(tuple(shape), dtype=np.int32)
    np.add.at(toggles, (ix[hit], iy[hit], iz), 1)
    material = np.cumsum(toggles, axis=2) % 2 == 1

    # Plug the nozzle mouth, then everything empty but unreachable from outside is the cavity
    grid = np.stack(np.meshgrid(*[origin[i] + np.arange(shape[i]) * voxel_mm for i in range(3)], indexing="ij"), axis=-1)
    rel = grid - np.asarray(nozzle, dtype=float)
    axial = rel @ np.asarray(nozzle_dir, dtype=float)
    radial2 = np.sum(rel * rel, axis=-1) - axial * axial
    plug = (axial > -1.0) & (axial < 1.0) & (radial2 < 4.0**2)
    empty = ~material & ~plug
    gap = distance_transform_edt(empty, sampling=voxel_mm)
    cavity = None
    # Cable / vent holes connect the cavity to the outside: retry while sealing ever larger openings
    for seal_r in (0.0, 0.6, 1.0, 1.5, 2.0, 2.6):
        labels, _ = label(gap > seal_r)
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        for face in (
            labels[0, :, :],
            labels[-1, :, :],
            labels[:, 0, :],
            labels[:, -1, :],
            labels[:, :, 0],
            labels[:, :, -1],
        ):
            sizes[face] = 0
        best = int(np.argmax(sizes))
        if float(sizes[best]) * voxel_mm**3 < 100.0:
            continue
        core = labels == best
        # Grow the sealed core back to the walls
        cavity = empty & (distance_transform_edt(~core, sampling=voxel_mm) <= seal_r + 0.5 * voxel_mm) if seal_r else core
        break
    if cavity is None:
        return None
    volume = float(np.count_nonzero(cavity)) * voxel_mm**3
    sdf = distance_transform_edt(cavity, sampling=voxel_mm) - distance_transform_edt(~cavity, sampling=voxel_mm)
    sdf = sdf - 0.5 * voxel_mm * np.sign(sdf)
    # Keep only the neighbourhood of the cavity: small enough to stay in the CPU cache
    keep = np.argwhere(sdf > -1.2)
    lo_i, hi_i = keep.min(axis=0), keep.max(axis=0) + 1
    sdf = sdf[lo_i[0]:hi_i[0], lo_i[1]:hi_i[1], lo_i[2]:hi_i[2]]
    result = CavityField(
        origin=origin + lo_i * voxel_mm,
        voxel_mm=voxel_mm,
        clearance=np.ascontiguousarray(sdf, dtype=np.float32),
        volume_mm3=volume,
        wall_pts=np.empty((0, 3)),
    )
    # Only triangles that can reach the cavity surface matter
    mid = tri.mean(axis=1)
    reach = np.sqrt(np.max(np.sum((tri - mid[:, None]) ** 2, axis=2), axis=1))
    surface = _mesh_surface_points(tri[result.sample(mid) + reach > -1.0])
    result.wall_pts = surface[result.sample(surface) > -1.0]
    return result


def carve_keepouts_from_cavity(field: CavityField, keepouts: list[DriverChannel]) -> CavityField:
    """Subtract oriented keep-out boxes (PCB, connector sockets) from a cavity SDF.

    Modifies clearance so both native C++ and Python optimizers automatically keep drivers
    and sound bores clear of fixed internal hardware with zero ABI changes.
    """
    if not keepouts:
        return field
    nx, ny, nz = field.clearance.shape
    xs = field.origin[0] + np.arange(nx, dtype=np.float64) * field.voxel_mm
    ys = field.origin[1] + np.arange(ny, dtype=np.float64) * field.voxel_mm
    zs = field.origin[2] + np.arange(nz, dtype=np.float64) * field.voxel_mm
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    clearance = field.clearance.astype(np.float64, copy=True)

    for kb in keepouts:
        pl = kb.placement
        ctr = np.array([pl.x_mm, pl.y_mm, pl.z_mm], dtype=np.float64)
        half = np.array(
            [kb.driver.pkg_length_mm, kb.driver.pkg_width_mm, kb.driver.pkg_height_mm],
            dtype=np.float64,
        ) * 0.5
        rx, ry, rz = np.radians([pl.rot_x_deg, pl.rot_y_deg, pl.yaw_deg])
        cx, sx = np.cos(rx), np.sin(rx)
        cy, sy = np.cos(ry), np.sin(ry)
        cz, sz = np.cos(rz), np.sin(rz)
        rot = np.array(
            [
                [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
                [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
                [-sy, cy * sx, cy * cx],
            ],
            dtype=np.float64,
        )
        # Transform voxel centers into keep-out box local frame (R^T * (p - c))
        dx = gx - ctr[0]
        dy = gy - ctr[1]
        dz = gz - ctr[2]
        lx = np.abs(rot[0, 0] * dx + rot[1, 0] * dy + rot[2, 0] * dz) - half[0]
        ly = np.abs(rot[0, 1] * dx + rot[1, 1] * dy + rot[2, 1] * dz) - half[1]
        lz = np.abs(rot[0, 2] * dx + rot[1, 2] * dy + rot[2, 2] * dz) - half[2]
        # Exact signed distance outside box (negative inside, positive outside)
        ox = np.maximum(lx, 0.0)
        oy = np.maximum(ly, 0.0)
        oz = np.maximum(lz, 0.0)
        outside = np.sqrt(ox * ox + oy * oy + oz * oz)
        inside = np.minimum(np.maximum(lx, np.maximum(ly, lz)), 0.0)
        d_out = outside + inside
        clearance = np.minimum(clearance, d_out)

    return CavityField(
        origin=field.origin.copy(),
        voxel_mm=field.voxel_mm,
        clearance=np.ascontiguousarray(clearance, dtype=np.float32),
        volume_mm3=float(np.count_nonzero(clearance > 0.0)) * field.voxel_mm**3,
        wall_pts=field.wall_pts,
    )


@dataclass
class LayoutMetrics:
    """Physical quality of one layout. Clearances are surface-to-surface [mm]; negative = overlap."""

    wall_mm: float
    driver_gap_mm: float
    tube_wall_mm: float
    tube_driver_mm: float
    tube_tube_mm: float
    bore_mm: dict[str, float]

    def feasible(self, tol: "Tolerances") -> bool:
        return (
            self.wall_mm >= tol.wall_min
            and self.driver_gap_mm >= tol.gap_min
            and self.tube_wall_mm >= tol.tube_wall_min
            and self.tube_driver_mm >= tol.tube_min
            and self.tube_tube_mm >= tol.tube_min
        )


@dataclass(frozen=True)
class Tolerances:
    """`*_min` must hold for a layout to be accepted; `*_pref` is what the search aims for."""

    wall_min: float = 0.15
    wall_pref: float = 0.45
    gap_min: float = 0.10
    gap_pref: float = 0.35
    tube_wall_min: float = -0.25  # soft silicone tubing may press lightly into the wall
    tube_wall_pref: float = 0.10
    tube_min: float = 0.05
    tube_pref: float = 0.20


def _role_weight(ch: DriverChannel) -> float:
    """Bore-length priority: short tubes matter most for treble extension."""
    d = ch.driver
    txt = f"{d.role} {ch.label}".lower()
    vol = d.pkg_length_mm * d.pkg_width_mm * d.pkg_height_mm
    if d.driver_type.value == "DD" or vol >= 220.0 or any(k in txt for k in ("woofer", "low", "sub")):
        return 0.35
    if vol < 95.0 or any(k in txt for k in ("high", "tweet", "super", "est")):
        return 1.5
    return 0.8


def _unit(vec: np.ndarray) -> np.ndarray:
    return vec / np.maximum(np.sqrt(np.sum(vec * vec, axis=-1, keepdims=True)), 1e-9)


def _body_surface_points(driver, flat: bool, spacing_mm: float = 1.25) -> np.ndarray:
    """Driver-frame samples covering the whole body surface, dense enough to catch wall ridges."""
    half = np.array([driver.pkg_length_mm, driver.pkg_width_mm, driver.pkg_height_mm]) * 0.5
    if not flat:
        axes = [np.linspace(-h, h, int(np.ceil(2.0 * h / spacing_mm)) + 1) for h in half]
        grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        return grid[np.any(np.abs(np.abs(grid) - half) < 1e-9, axis=1)]

    # Body of revolution: (radius, z) outline, same dimensions as `_driver_solid_obbs`
    if driver.driver_type.value == "DD":
        r, h = max(float(half[0]), 2.5), max(float(driver.pkg_height_mm), 3.0)
        back, r_mag = -0.22 * h, 0.62 * r
        outline = [(0.0, 0.22 * h + 0.42), (r, 0.22 * h + 0.16), (r, back), (r_mag, back), (r_mag, -0.54 * h), (0.0, -0.54 * h)]
    else:
        r = max(float(half[0]), 2.0)
        outline = [(0.0, half[2]), (r, half[2]), (r, -half[2]), (0.0, -half[2])]
    profile = [np.array(outline[0])]
    for p, q in zip(outline[:-1], outline[1:]):
        p, q = np.array(p), np.array(q)
        k = int(np.ceil(np.linalg.norm(q - p) / spacing_mm))
        profile += [p + (q - p) * (j + 1) / k for j in range(k)]
    rings = []
    for r_i, z_i in profile:
        m = max(int(np.ceil(2.0 * np.pi * r_i / spacing_mm)), 1)
        ang = 2.0 * np.pi * np.arange(m) / m
        rings.append(np.column_stack([r_i * np.cos(ang), r_i * np.sin(ang), np.full(m, z_i)]))
    return np.vstack(rings)


class LayoutModel:
    """Vectorized geometry for `(batch, drivers)` poses, mirroring `layout.py` / 3D rendering."""

    def __init__(
        self,
        channels: list[DriverChannel],
        field: CavityField,
        nozzle: np.ndarray,
        nozzle_dir: np.ndarray,
        port_specs: dict,
        target_bore_lengths_mm: Optional[dict[str, float]] = None,
        tol: Tolerances = Tolerances(),
        units: Optional[list[list[int]]] = None,
    ) -> None:
        """`units` lists channel indices per movable body; bonded clusters have several members
        (ordered by `adjacent_order`), which keep their side / stack spacing."""
        from .layout import DEFAULT_NOZZLE_NORMAL, _driver_solid_obbs, _driver_spout_pose

        self.channels = channels
        self.field = field
        self.tol = tol
        self.nozzle = nozzle
        self.ndir = nozzle_dir
        self.default_normal = DEFAULT_NOZZLE_NORMAL
        self.n = len(channels)
        idx_of = {ch.id: i for i, ch in enumerate(channels)}

        kinds = [ch.driver.driver_type.value for ch in channels]
        circ_bcd = [
            k == "BCD" and abs(ch.driver.pkg_length_mm - ch.driver.pkg_width_mm) < 0.5
            for k, ch in zip(kinds, channels)
        ]
        self.flat = np.array([k in ("DD", "PLANAR") or c for k, c in zip(kinds, circ_bcd)])
        self.round_z = np.array([k in ("DD", "PLANAR") or c for k, c in zip(kinds, circ_bcd)])
        self.acoustic = np.array([i for i, k in enumerate(kinds) if k != "BCD"], dtype=int)

        # Reuse the scalar geometry in its local frame so both models stay identical
        origin = np.zeros(3)
        aim = nozzle - np.array([9.0, 9.0, 2.0])
        pts, coarse, box_drv, box_c, box_h, spout = [], [], [], [], [], []
        for i, src in enumerate(channels):
            ch = src.model_copy(deep=True)
            ch.placement.rot_x_deg = ch.placement.rot_y_deg = ch.placement.yaw_deg = 0.0
            obbs = _driver_solid_obbs(ch, origin, aim)
            rot = obbs[0][1]
            pts.append(_body_surface_points(src.driver, bool(self.flat[i])))
            coarse.append(_body_surface_points(src.driver, bool(self.flat[i]), spacing_mm=3.0))
            for c_w, _, half, _ in obbs:
                box_drv.append(i)
                box_c.append(c_w @ rot)
                box_h.append(half)
            tip, _ = _driver_spout_pose(ch, origin, aim)
            spout.append(float(np.linalg.norm(tip)))
        self.pt_drv, self.pts, self.pt_w = self._stack_samples(pts)
        self.coarse = self._stack_samples(coarse)
        self.box_drv = np.array(box_drv)
        self.box_c = np.array(box_c)
        self.box_h = np.array(box_h)
        self.spout = np.array(spout)
        pairs = [
            (a, b) for a in range(len(box_drv)) for b in range(a + 1, len(box_drv)) if box_drv[a] != box_drv[b]
        ]
        self.pairs = np.array(pairs, dtype=int).reshape(-1, 2)

        self.units = units if units is not None else [[i] for i in range(self.n)]
        self.unit_of = np.zeros(self.n, dtype=int)
        self.member_axis = np.zeros(self.n, dtype=int)
        self.member_off = np.zeros(self.n)
        for ui, members in enumerate(self.units):
            self.unit_of[members] = ui
            if len(members) < 2:
                continue
            pl = channels[members[0]].placement
            stack = pl.adjacent_mode == "stack"
            sizes = np.array([
                channels[i].driver.pkg_height_mm if stack else channels[i].driver.pkg_width_mm for i in members
            ])
            gap = float(pl.adjacent_gap_mm)
            start = np.concatenate([[0.0], np.cumsum(sizes + gap)[:-1]])
            self.member_off[members] = start + 0.5 * sizes - 0.5 * (sizes.sum() + gap * (len(sizes) - 1))
            self.member_axis[members] = 2 if stack else 1
        self.clustered = any(len(m) > 1 for m in self.units)
        # Members of one cluster are bonded on purpose: touching is fine, overlapping is not
        bonded = self.unit_of[self.box_drv[self.pairs[:, 0]]] == self.unit_of[self.box_drv[self.pairs[:, 1]]]
        self.pair_allow = np.where(bonded, tol.gap_pref, 0.0)

        d = [ch.driver for ch in channels]
        self.pkg = np.array([[x.pkg_length_mm, x.pkg_width_mm, x.pkg_height_mm] for x in d])

        groups = port_specs["groups"]
        ports = port_specs["packed_ports"]
        self.group_idx = [np.array([idx_of[c.id] for c in items]) for _, items in groups]
        self.port_pos = np.array(port_specs["port_positions_3d"]).reshape(-1, 3)
        self.port_dirs = np.array([[u, v] for u, v, _ in ports]).reshape(-1, 2)
        self.port_dirs = self.port_dirs / np.maximum(np.hypot(*self.port_dirs.T), 1e-3)[:, None]
        self.nu, self.nv = port_specs["nu"], port_specs["nv"]
        g = len(groups)
        self.perms = np.array(list(itertools.permutations(range(g))) if g <= 6 else [], dtype=int).reshape(-1, g)
        self.merged = np.zeros(self.n, dtype=bool)
        self.group_of = np.full(self.n, -1)
        own_r = np.zeros(self.n)
        for gi, items in enumerate(self.group_idx):
            self.group_of[items] = gi
            self.merged[items] = len(items) > 1
        for i, ch in enumerate(channels):
            dia = ch.acoustic.tubes[0].inner_diameter_mm if ch.acoustic.tubes else 1.5
            own_r[i] = float(np.clip(dia * 0.5 + 0.16, 0.48, 1.25))
        self.own_r = own_r
        self.port_r = np.array([r for _, _, r in ports])

        targets = target_bore_lengths_mm or {}
        self.target = np.array([float(targets.get(ch.id, np.nan)) for ch in channels])
        self.role_w = np.array([_role_weight(ch) for ch in channels])

        t = np.linspace(0.0, 1.0, _BEND_PTS)[:, None]
        o = 1.0 - t
        self._bez = np.hstack([o**3, 3.0 * o * o * t, 3.0 * o * t * t, t**3])
        self._neck_t = np.linspace(0.0, 1.0, _NECK_PTS)[:, None]
        self.tube_pairs = np.array(
            [(a, b) for a, b in itertools.combinations(range(len(self.acoustic)), 2)], dtype=int
        ).reshape(-1, 2)
        self.native_args = self._pack_native_args()

    @staticmethod
    def _stack_samples(per_driver: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Concatenate to (driver index, points, weight); the weight keeps the wall term comparable
        between bodies with few and with many samples."""
        drv = np.concatenate([np.full(len(q), i) for i, q in enumerate(per_driver)])
        weight = np.concatenate([np.full(len(q), np.sqrt(26.0 / len(q))) for q in per_driver])
        return drv, np.vstack(per_driver), weight

    def _pack_native_args(self) -> tuple:
        """Fixed arguments of `iem_layout_cost` (see native/iem_fast_core.cpp for the layout)."""
        f, t, n = self.field, self.tol, self.n
        has_tube = np.zeros(n, dtype=bool)
        has_tube[self.acoustic] = True
        drv_d = np.zeros((n, 12))
        drv_d[:, :3] = self.pkg * 0.5
        drv_d[:, 3] = self.spout
        drv_d[:, 4] = self.own_r
        drv_d[:, 5] = np.where(self.merged, 0.72, 0.96)
        drv_d[:, 6] = np.where(np.isfinite(self.target), self.target, -1.0)
        drv_d[:, 7] = self.role_w
        g = len(self.group_idx)
        port_d = np.column_stack([self.port_pos, self.port_r, self.port_dirs]) if g else np.zeros((1, 6))
        glob = np.concatenate([
            self.nozzle, self.ndir, self.nu, self.nv, self.default_normal,
            [t.wall_min, t.wall_pref, t.gap_min, t.gap_pref, t.tube_wall_min, t.tube_wall_pref, t.tube_min, t.tube_pref],
        ])

        def _f(a) -> np.ndarray:
            return np.ascontiguousarray(a, dtype=np.float64)

        def _i(a) -> np.ndarray:
            return np.ascontiguousarray(a, dtype=np.int32)

        perms = self.perms if g else np.zeros((0, 0))
        return (
            np.ascontiguousarray(f.clearance, dtype=np.float32), _i(f.clearance.shape), _f(f.origin), f.voxel_mm,
            len(self.pts), _i(self.pt_drv), _f(np.column_stack([self.pts, self.pt_w])),
            len(self.box_drv), _i(self.box_drv), _f(self.box_c), _f(self.box_h),
            len(self.pairs), _i(self.pairs), _f(self.pair_allow),
            _f(drv_d), _i(np.column_stack([self.flat, self.group_of, has_tube])),
            g, _f(port_d),
            len(perms), _i(perms),
            _f(glob),
        )

    def _native_unit_args(self) -> tuple:
        """Unit description for `iem_layout_anneal`."""
        unit_i = np.array([[self.round_z[m].all(), self.flat[m[0]]] for m in self.units], dtype=np.int32)
        mem_i = np.ascontiguousarray(np.column_stack([self.unit_of, self.member_axis]), dtype=np.int32)
        drv, pts, weight = self.coarse
        coarse_d = np.ascontiguousarray(np.column_stack([pts, weight]), dtype=np.float64)
        return unit_i, mem_i, self.member_off, len(pts), np.ascontiguousarray(drv, dtype=np.int32), coarse_d, self.n

    def expand(self, upos: np.ndarray, ueul: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Unit poses `(B, U, 3)` -> driver poses `(B, N, 3)` (cf. `_unpack_cluster_positions`)."""
        pos, eul = upos[:, self.unit_of], ueul[:, self.unit_of]
        if self.clustered:
            lead = np.array([m[0] for m in self.units])[self.unit_of]
            rot = self.rotations(pos, np.broadcast_to(self.nozzle, pos.shape), eul, flat=self.flat[lead])
            axis = np.where((self.member_axis == 2)[None, :, None], rot[..., 2], rot[..., 1])
            pos = pos + axis * self.member_off[None, :, None]
        return pos, eul

    # ---- geometry ----------------------------------------------------------------------------
    def assign_ports(self, pos: np.ndarray) -> np.ndarray:
        """Batched `assign_non_crossing_ports`: group -> port index."""
        g = len(self.group_idx)
        ctr = np.stack([pos[:, idx].mean(axis=1) for idx in self.group_idx], axis=1) - self.nozzle
        uv = np.stack([ctr @ self.nu, ctr @ self.nv], axis=-1)
        uv = uv / np.maximum(np.sqrt(np.sum(uv * uv, axis=-1, keepdims=True)), 1e-3)
        cost = np.sum((uv[:, :, None, :] - self.port_dirs[None, None]) ** 2, axis=-1)
        if len(self.perms):
            total = cost[:, np.arange(g)[None, :], self.perms].sum(axis=2)
            return self.perms[np.argmin(total, axis=1)]
        out = np.zeros((len(pos), g), dtype=int)
        for b in range(len(pos)):
            free = list(range(g))
            for i in range(g):
                out[b, i] = free.pop(int(np.argmin(cost[b, i, free])))
        return out

    def rotations(
        self, pos: np.ndarray, aim: np.ndarray, euler: np.ndarray, flat: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Batched `build_compact_driver_rotation`."""
        td = aim - pos
        norm = np.sqrt(np.sum(td * td, axis=-1, keepdims=True))
        alpha = np.clip(norm / 2.0, 0.0, 1.0)
        fwd = _unit(_unit(td) * alpha + self.default_normal * (1.0 - alpha))
        xy = np.maximum(np.hypot(fwd[..., 0], fwd[..., 1]), 1e-9)
        ones = np.ones_like(xy)
        zeros = np.zeros_like(xy)
        w = _unit(np.stack([0.22 * fwd[..., 0] / xy, 0.22 * fwd[..., 1] / xy, ones], axis=-1))
        u = _unit(np.stack([zeros, -w[..., 2], w[..., 1]], axis=-1))  # cross(X, w)
        rot_z = np.stack([u, np.cross(w, u), w], axis=-1)
        x = _unit(np.stack([fwd[..., 0], fwd[..., 1], 0.12 * fwd[..., 2]], axis=-1))
        y = _unit(np.stack([-x[..., 1], x[..., 0], zeros], axis=-1))  # cross(Z, x)
        rot_x = np.stack([x, y, np.cross(x, y)], axis=-1)
        base = np.where((self.flat if flat is None else flat)[None, :, None, None], rot_z, rot_x)
        c, s = np.cos(euler), np.sin(euler)
        cx, cy, cz = c[..., 0], c[..., 1], c[..., 2]
        sx, sy, sz = s[..., 0], s[..., 1], s[..., 2]
        e = np.stack([
            np.stack([cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx], axis=-1),
            np.stack([sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx], axis=-1),
            np.stack([-sy, cy * sx, cy * cx], axis=-1),
        ], axis=-2)
        return base @ e

    def tubes(self, pos: np.ndarray, rot: np.ndarray, port: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Batched direct `route_flexible_bore_curve` with audit sampling; also returns lengths."""
        ac = self.acoustic
        axis = np.where(self.flat[ac][None, :, None], rot[:, ac][..., 2], rot[:, ac][..., 0])
        p0 = pos[:, ac] + axis * (self.spout[ac][None, :, None] - 0.35)
        end = port - 0.28 * self.ndir
        dist = np.sqrt(np.sum((end - p0) ** 2, axis=-1, keepdims=True))
        throat = end - self.ndir * np.clip(dist * 0.34, 2.0, 3.9)
        seg = np.sqrt(np.sum((throat - p0) ** 2, axis=-1, keepdims=True))
        p1 = p0 + axis * np.clip(seg * 0.26, 0.8, 2.6)
        p2 = throat - self.ndir * np.clip(seg * 0.44, 1.0, 4.8)
        bend = np.einsum("kc,cbaj->bakj", self._bez, np.stack([p0, p1, p2, throat]))
        neck = throat[:, :, None] * (1.0 - self._neck_t) + end[:, :, None] * self._neck_t
        pts = np.concatenate([bend[:, :, :-1], neck], axis=2)
        d = np.diff(pts, axis=2)
        return pts, np.sqrt(np.sum(d * d, axis=-1)).sum(axis=-1)

    def _box_separation(self, ctr: np.ndarray, rot: np.ndarray) -> np.ndarray:
        """Signed SAT separation per box pair: gap if positive, penetration depth if negative."""
        a, b = self.pairs[:, 0], self.pairs[:, 1]
        ra, rb = rot[:, self.box_drv[a]], rot[:, self.box_drv[b]]
        ha, hb = self.box_h[a], self.box_h[b]
        r = np.swapaxes(ra, -1, -2) @ rb
        t = np.einsum("bpij,bpi->bpj", ra, ctr[:, b] - ctr[:, a])
        ar = np.abs(r)
        sep = np.max(np.abs(t) - ha - np.einsum("bpij,pj->bpi", ar, hb), axis=-1)
        tb = np.abs(np.einsum("bpij,bpi->bpj", r, t))
        sep = np.maximum(sep, np.max(tb - hb - np.einsum("bpij,pi->bpj", ar, ha), axis=-1))
        for i in range(3):
            i1, i2 = (i + 1) % 3, (i + 2) % 3
            length = np.sqrt(np.maximum(1.0 - r[:, :, i, :] ** 2, 0.0))  # |A_i x B_j|
            reach_a = ha[:, i1, None] * ar[:, :, i2, :] + ha[:, i2, None] * ar[:, :, i1, :]
            hb1, hb2 = np.roll(hb, -1, axis=1), np.roll(hb, -2, axis=1)
            reach_b = hb1 * np.roll(ar[:, :, i, :], -2, axis=-1) + hb2 * np.roll(ar[:, :, i, :], -1, axis=-1)
            proj = np.abs(t[:, :, i2, None] * r[:, :, i1, :] - t[:, :, i1, None] * r[:, :, i2, :])
            val = np.where(length > 1e-3, (proj - reach_a - reach_b) / np.maximum(length, 1e-3), -np.inf)
            sep = np.maximum(sep, np.max(val, axis=-1))
        return sep

    def measure(self, pos: np.ndarray, euler: np.ndarray, coarse: bool = False) -> dict[str, np.ndarray]:
        """Clearances and bore lengths for a batch of poses `(B, N, 3)` / radians `(B, N, 3)`."""
        b, n = pos.shape[:2]
        aim = np.broadcast_to(self.nozzle, pos.shape).copy()
        perm = None
        if len(self.group_idx):
            perm = self.assign_ports(pos)
            ac = self.acoustic
            aim[:, ac] = self.port_pos[perm[:, self.group_of[ac]]]
        rot = self.rotations(pos, aim, euler)

        pt_drv, body_pts = self.coarse[:2] if coarse else (self.pt_drv, self.pts)
        world = pos[:, pt_drv] + np.einsum("bpij,pj->bpi", rot[:, pt_drv], body_pts)
        out = {"wall": self.field.sample(world)}
        ctr = pos[:, self.box_drv] + np.einsum("bpij,pj->bpi", rot[:, self.box_drv], self.box_c)
        out["gap"] = self._box_separation(ctr, rot) + self.pair_allow if len(self.pairs) else np.full((b, 1), 9.0)
        if perm is None:
            far = np.full((b, 1), 9.0)
            out.update(tube_wall=far, tube_box=far, tube_tube=far, bore=np.zeros((b, 0)), bend=np.zeros((b, 0)))
            return out

        ac = self.acoustic
        pts, length = self.tubes(pos, rot, aim[:, ac])
        p_of = perm[:, self.group_of[ac]]
        tube_r = np.minimum(self.own_r[ac], self.port_r[p_of]) * np.where(self.merged[ac], 0.72, 0.96)
        out["bore"] = length
        out["tube_wall"] = self.field.sample(pts[:, :, : _BEND_PTS - 1]).min(axis=2) - tube_r

        # Tube vs driver bodies, both as real oriented boxes and as the axis-aligned boxes that
        # audit / rendering use to decide whether a tube has to detour
        mid = pts[:, :, 1:-1]
        nb = len(self.box_drv)
        rel = mid[:, :, None] - ctr[:, None, :, None]
        loc = np.einsum("btxki,bxij->btxkj", rel, rot[:, self.box_drv])
        d_obb = np.abs(loc) - self.box_h[None, None, :, None]
        dist_obb = np.sqrt(np.sum(np.maximum(d_obb, 0.0) ** 2, axis=-1)) + np.minimum(d_obb.max(axis=-1), 0.0)
        same = self.box_drv[None, :] == ac[:, None]
        # The first samples legitimately start at the tube's own driver face
        skip = np.zeros((len(ac), nb, mid.shape[2]), dtype=bool)
        skip[:, :, :3] = same[:, :, None]
        dist_obb = np.where(skip[None], 9.0, dist_obb) - tube_r[:, :, None, None]

        roll = np.abs(np.degrees(euler[..., 0])) % 180.0
        yaw = np.abs(np.degrees(euler[..., 2])) % 180.0
        half = np.broadcast_to(self.pkg * 0.5, (b, n, 3)).copy()
        sw = (roll >= 45.0) & (roll <= 135.0)
        half[sw] = half[sw][:, [0, 2, 1]]
        sw = (yaw >= 45.0) & (yaw <= 135.0)
        half[sw] = half[sw][:, [1, 0, 2]]
        d_ab = np.abs(mid[:, :, None] - pos[:, None, :, None]) - half[:, None, :, None]
        dist_ab = np.sqrt(np.sum(np.maximum(d_ab, 0.0) ** 2, axis=-1)) - tube_r[:, :, None, None]
        own = np.arange(n)[None, :] == ac[:, None]
        dist_ab = np.where(own[None, :, :, None], 9.0, dist_ab)
        out["tube_box"] = np.concatenate([dist_obb.min(axis=3), dist_ab.min(axis=3) - 0.09], axis=2).reshape(b, -1)

        if len(self.tube_pairs):
            i, j = self.tube_pairs[:, 0], self.tube_pairs[:, 1]
            # Necks are bundled by construction of the ports; only the free bends can clash
            pi, pj = pts[:, i, 1:_BEND_PTS], pts[:, j, 1:_BEND_PTS]
            d2 = (
                np.sum(pi * pi, axis=-1)[..., None]
                + np.sum(pj * pj, axis=-1)[..., None, :]
                - 2.0 * (pi @ np.swapaxes(pj, -1, -2))
            )
            sep = np.sqrt(np.maximum(d2.min(axis=(2, 3)), 0.0)) - tube_r[:, i] - tube_r[:, j]
            shared = self.group_of[ac[i]] == self.group_of[ac[j]]
            out["tube_tube"] = np.where(shared[None], 9.0, sep)
        else:
            out["tube_tube"] = np.full((b, 1), 9.0)

        # Kinks: largest turn between consecutive segments, in radians per mm of tube
        seg = np.diff(pts[:, :, :_BEND_PTS], axis=2)
        sl = np.sqrt(np.sum(seg * seg, axis=-1))
        cosang = np.sum(seg[:, :, 1:] * seg[:, :, :-1], axis=-1) / np.maximum(sl[:, :, 1:] * sl[:, :, :-1], 1e-9)
        curv = np.arccos(np.clip(cosang, -1.0, 1.0)) / np.maximum(0.5 * (sl[:, :, 1:] + sl[:, :, :-1]), 1e-3)
        out["bend"] = curv.max(axis=2)
        return out

    # ---- objective ---------------------------------------------------------------------------
    def cost(self, pos: np.ndarray, euler: np.ndarray) -> np.ndarray:
        """Objective for a batch of driver poses (native kernel when available)."""
        if has_native_layout():
            return native_layout_cost(pos, euler, self.native_args)
        return self.cost_numpy(pos, euler)

    def cost_numpy(self, pos: np.ndarray, euler: np.ndarray, coarse: bool = False) -> np.ndarray:
        m = self.measure(pos, euler, coarse)
        tol = self.tol

        def _pen(val: np.ndarray, lo: float, pref: float, weight=1.0) -> np.ndarray:
            hard = np.maximum(lo + 0.03 - val, 0.0)
            soft = np.maximum(pref - val, 0.0)
            return np.sum(weight * (14.0 * hard + 10.0 * hard * hard + 1.2 * soft * soft), axis=-1)

        c = _pen(m["wall"], tol.wall_min, tol.wall_pref, self.coarse[2] if coarse else self.pt_w)
        c += 1.6 * _pen(m["gap"], tol.gap_min, tol.gap_pref)
        c += _pen(m["tube_wall"], tol.tube_wall_min, tol.tube_wall_pref)
        c += _pen(m["tube_box"], tol.tube_min, tol.tube_pref)
        c += _pen(m["tube_tube"], tol.tube_min, tol.tube_pref)
        if m["bore"].shape[1]:
            ac = self.acoustic
            tgt = self.target[ac]
            has = np.isfinite(tgt)
            err = m["bore"] - np.where(has, tgt, 0.0)
            c += np.sum(np.where(has, 0.6 * np.minimum(err * err, 2.0 * np.abs(err)), 0.45 * self.role_w[ac] * m["bore"]), axis=-1)
            # Bends tighter than ~2 mm radius kink silicone tubing
            c += 4.0 * np.sum(np.maximum(m["bend"] - 0.5, 0.0) ** 2, axis=-1)
        return c

    def mesh_clearance(self, pos: np.ndarray, euler: np.ndarray) -> float:
        """Exact-body distance to the nearest real mesh sample (negative = wall inside a driver).

        Independent of the voxel field, so it catches ridges thinner than one voxel."""
        aim = np.broadcast_to(self.nozzle, pos.shape).copy()
        if len(self.group_idx):
            perm = self.assign_ports(pos[None])[0]
            aim[self.acoustic] = self.port_pos[perm[self.group_of[self.acoustic]]]
        rot = self.rotations(pos[None], aim[None], euler[None])[0]
        best = np.inf
        for k, d in enumerate(self.box_drv):
            loc = np.abs((self.field.wall_pts - pos[d]) @ rot[d] - self.box_c[k])
            if self.round_z[d]:
                loc = np.column_stack([np.hypot(loc[:, 0], loc[:, 1]), loc[:, 2]])
                over = loc - self.box_h[k][[0, 2]]
            else:
                over = loc - self.box_h[k]
            best = min(best, float(over.max(axis=1).min()))
        return best

    def metrics(self, pos: np.ndarray, euler: np.ndarray) -> LayoutMetrics:
        m = self.measure(pos[None], euler[None])
        return LayoutMetrics(
            wall_mm=float(m["wall"].min()),
            driver_gap_mm=float(m["gap"].min()),
            tube_wall_mm=float(m["tube_wall"].min()),
            tube_driver_mm=float(m["tube_box"].min()),
            tube_tube_mm=float(m["tube_tube"].min()),
            bore_mm={self.channels[i].id: float(v) for i, v in zip(self.acoustic, m["bore"][0])},
        )

    def worst_channel(self, pos: np.ndarray, euler: np.ndarray) -> int:
        """Index of the channel with the largest body interference in one layout."""
        m = self.measure(pos[None], euler[None])
        bad = np.zeros(self.n)
        np.maximum.at(bad, self.pt_drv, self.tol.wall_min - m["wall"][0])
        if len(self.pairs):
            over = self.tol.gap_min - m["gap"][0]
            # The smaller body of a clashing pair is the one that failed to find room
            a, b = self.box_drv[self.pairs[:, 0]], self.box_drv[self.pairs[:, 1]]
            vol = self.pkg.prod(axis=1)
            np.maximum.at(bad, np.where(vol[a] <= vol[b], a, b), over)
        if bad.max() <= 0.0 and len(self.acoustic):
            np.maximum.at(bad, self.acoustic, self.tol.tube_wall_min - m["tube_wall"][0])
            tube_box = m["tube_box"][0].reshape(len(self.acoustic), -1).min(axis=1)
            np.maximum.at(bad, self.acoustic, self.tol.tube_min - tube_box)
        return int(np.argmax(bad))


def anneal(
    model: LayoutModel,
    iterations: int = 1400,
    chains: int = 48,
    seed: int = 20240,
    coarse_share: float = 0.6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Batched simulated annealing over unit poses.

    The first `coarse_share` of the iterations judges bodies by few surface samples (faster).
    Returns driver poses `(positions, euler_rad, costs)` of every chain, sorted best-first.
    """
    rng = np.random.default_rng(seed)
    n = len(model.units)
    f = model.field
    inner = np.argwhere(f.clearance > 1.0)
    if len(inner) == 0:
        inner = np.argwhere(f.clearance > 0.0)
    pos = f.origin + inner[rng.integers(len(inner), size=(chains, n))] * f.voxel_mm
    eul = np.zeros((chains, n, 3))
    quarter = np.pi / 2.0
    # Spinning a round body about its own axis changes nothing, so its yaw stays 0
    boxy = np.array([not model.round_z[m].all() for m in model.units])
    eul[:, boxy, 0] = quarter * rng.integers(0, 2, size=(chains, int(boxy.sum())))
    dense_from = int(coarse_share * iterations)
    if has_native_layout():
        # Releases the GIL, so several seeds really run in parallel
        cost = native_layout_anneal(pos, eul, iterations, dense_from, seed, model._native_unit_args(), model.native_args)
        order = np.argsort(cost, kind="stable")
        return *model.expand(pos[order], eul[order]), cost[order]
    cur = model.cost_numpy(*model.expand(pos, eul), coarse=dense_from > 0)
    best_p, best_e, best_c = pos.copy(), eul.copy(), cur.copy()
    rows = np.arange(chains)
    for it in range(iterations):
        frac = it / max(iterations - 1, 1)
        if it and it == dense_from:
            # Basins are chosen; from here on judge every chain with the dense body samples
            pos, eul = best_p.copy(), best_e.copy()
            cur = model.cost_numpy(*model.expand(pos, eul))
            best_c = cur.copy()
        temp = 6.0 * (0.012 ** frac)
        step = 3.2 * (0.02 ** frac) + 0.03
        if it and it % max(iterations // 5, 1) == 0:
            # Restart the weakest half from the strongest so effort goes to promising basins
            order = np.argsort(best_c, kind="stable")
            half = chains // 2
            src, dst = order[: chains - half], order[chains - half:]
            src = src[rng.integers(max(len(src) // (1 + int(4 * frac)), 1), size=half)]
            pos[dst], eul[dst], cur[dst] = best_p[src], best_e[src], best_c[src]
        p, e = pos.copy(), eul.copy()
        k = rng.integers(n, size=chains)
        p[rows, k] += rng.normal(0.0, step, size=(chains, 3))
        kind = rng.random(chains)
        tilt = kind < 0.45
        e[rows[tilt], k[tilt]] += rng.normal(0.0, 0.10 * step + 0.01, size=(int(tilt.sum()), 3))
        if frac < 0.6:
            flip = (kind >= 0.45) & (kind < 0.53)
            axis = rng.integers(0, 3, size=int(flip.sum()))
            e[rows[flip], k[flip], axis] += quarter * rng.choice([-1.0, 1.0], size=int(flip.sum()))
            if n > 1:
                sw = (kind >= 0.53) & (kind < 0.62)
                k2 = (k[sw] + 1 + rng.integers(n - 1, size=int(sw.sum()))) % n
                p[rows[sw], k[sw]], p[rows[sw], k2] = pos[rows[sw], k2], pos[rows[sw], k[sw]]
        e[:, ~boxy, 2] = 0.0
        c = model.cost_numpy(*model.expand(p, e), coarse=it < dense_from)
        ok = (c < cur) | (rng.random(chains) < np.exp(np.clip((cur - c) / temp, -50.0, 0.0)))
        pos[ok], eul[ok], cur[ok] = p[ok], e[ok], c[ok]
        imp = cur < best_c
        best_p[imp], best_e[imp], best_c[imp] = pos[imp], eul[imp], cur[imp]
    order = np.argsort(best_c, kind="stable")
    pos, eul = model.expand(best_p[order], best_e[order])
    return pos, eul, best_c[order]


@dataclass
class LayoutSolution:
    """Rounded driver poses, ready to store in `DriverPlacement`."""

    pos_mm: np.ndarray
    euler_deg: np.ndarray
    metrics: LayoutMetrics
    feasible: bool


def optimize_layout(model: LayoutModel) -> LayoutSolution:
    """Best layout over several independent searches; `feasible` tells whether it may be used.

    The effort grows only when the first round finds nothing, and is counted in iterations, so the
    result does not depend on machine speed or load.
    """
    # Without the native kernel one evaluation costs ~10x more: search less, same acceptance rules
    native = has_native_layout()
    rounds = ((700, 0.6, (0, 1, 2, 3)), (1400, 0.0, (4, 5, 6, 7))) if native else ((700, 0.6, (0,)), (1000, 0.0, (1,)))
    fallback: Optional[tuple[float, LayoutSolution]] = None
    for iterations, coarse_share, seeds in rounds:
        with ThreadPoolExecutor(max_workers=min(len(seeds), os.cpu_count() or 1)) as pool:
            runs = list(pool.map(lambda s: anneal(model, iterations=iterations, seed=s, coarse_share=coarse_share), seeds))
        pos = np.concatenate([r[0] for r in runs])
        eul = np.concatenate([r[1] for r in runs])
        cost = np.concatenate([r[2] for r in runs])
        for i in np.argsort(cost, kind="stable"):
            p = np.round(pos[i], 2)
            deg = np.round((np.degrees(eul[i]) + 180.0) % 360.0 - 180.0, 1) + 0.0
            metrics = model.metrics(p, np.radians(deg))
            ok = metrics.feasible(model.tol) and model.mesh_clearance(p, np.radians(deg)) >= 0.05
            sol = LayoutSolution(p, deg, metrics, ok)
            if sol.feasible:
                return sol
            if fallback is None or cost[i] < fallback[0]:
                fallback = (float(cost[i]), sol)
        m, tol = fallback[1].metrics, model.tol
        if min(m.wall_mm - tol.wall_min, m.driver_gap_mm - tol.gap_min) < -0.4:
            break  # bodies overlap by far: more iterations will not make room
    return fallback[1]
