"""Measurement file (CSV/REW/AutoEQ) and lightweight STL template loaders."""

from collections import OrderedDict
import re
import struct
from pathlib import Path
from typing import Optional, Union

import numpy as np
from scipy.ndimage import gaussian_filter1d

_SPLIT_RE = re.compile(r"[\s,;]+")
_CAD_MEM_CACHE: "OrderedDict[tuple, dict]" = OrderedDict()
_MAX_CAD_MEM_CACHE = 16


def load_fr_file(path: Union[str, Path]) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Load frequency-response (or impedance) data from REW, AutoEQ, CSV, or TSV.

    Skips comment lines (`*`, `#`) and non-numeric header lines automatically.
    Returns `(freqs, values_db_or_ohm, phase_deg_or_none)`.
    """
    file_path = Path(path)
    freqs: list[float] = []
    values: list[float] = []
    phases: list[float] = []
    has_phase = False

    with file_path.open("r", encoding="utf-8-sig", errors="replace") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith(("*", "#", ";", "//")):
                continue
            parts = [p for p in _SPLIT_RE.split(line) if p]
            if len(parts) < 2:
                continue
            try:
                f = float(parts[0])
                v = float(parts[1])
            except ValueError:
                continue
            if f <= 0.0:
                continue
            freqs.append(f)
            values.append(v)
            if len(parts) >= 3:
                try:
                    phases.append(float(parts[2]))
                    has_phase = True
                except ValueError:
                    phases.append(0.0)

    if not freqs:
        raise ValueError(f"No valid numeric rows found in {file_path}")

    f_arr = np.asarray(freqs, dtype=float)
    v_arr = np.asarray(values, dtype=float)
    order = np.argsort(f_arr)
    f_arr = f_arr[order]
    v_arr = v_arr[order]

    # Deduplicate identical frequencies
    f_unique, unique_idx = np.unique(f_arr, return_index=True)
    v_unique = v_arr[unique_idx]

    if has_phase and len(phases) == len(freqs):
        p_arr = np.asarray(phases, dtype=float)[order][unique_idx]
        return f_unique, v_unique, p_arr
    return f_unique, v_unique, None


def smooth_fr(freqs: np.ndarray, db: np.ndarray, fraction: int = 12) -> np.ndarray:
    """Apply 1/N-octave smoothing on a log-frequency axis.

    `fraction <= 0` returns the input array unchanged.
    """
    if fraction <= 0 or len(freqs) < 4:
        return np.asarray(db, dtype=float).copy()

    freqs = np.asarray(freqs, dtype=float)
    db = np.asarray(db, dtype=float)

    # Interpolate onto a uniform log2 grid so Gaussian sigma corresponds to octaves
    logf = np.log2(freqs)
    n_grid = max(len(freqs), 512)
    grid_logf = np.linspace(logf[0], logf[-1], n_grid)
    grid_db = np.interp(grid_logf, logf, db)

    octaves_per_sample = (logf[-1] - logf[0]) / max(n_grid - 1, 1)
    if octaves_per_sample <= 0:
        return db.copy()

    bandwidth_oct = 1.0 / float(fraction)
    # Approximate Gaussian sigma from FWHM = bandwidth_oct
    sigma_samples = (bandwidth_oct / 2.355) / octaves_per_sample
    smoothed_grid = gaussian_filter1d(grid_db, sigma=max(sigma_samples, 0.1), mode="nearest")
    return np.interp(logf, grid_logf, smoothed_grid)


def load_stl_summary(path: Union[str, Path], max_sample_triangles: int = 2500) -> dict:
    """Parse an ASCII or Binary STL file using only stdlib + numpy.

    Returns a dictionary containing:
        - `path`: resolved path string
        - `format`: "binary" or "ascii"
        - `triangle_count`: int
        - `bounds_min`: [x, y, z] in mm
        - `bounds_max`: [x, y, z] in mm
        - `dimensions_mm`: [dx, dy, dz] in mm
        - `center_mm`: [cx, cy, cz] in mm
        - `sample_vertices`: ndarray of shape (M, 3, 3) for lightweight 2D projection views
    """
    file_path = Path(path)
    data = file_path.read_bytes()
    if len(data) < 84:
        raise ValueError(f"File too small to be a valid STL: {file_path}")

    # Binary STL header check: 80-byte header + uint32 triangle count + 50 bytes per triangle
    tri_count_bin = struct.unpack_from("<I", data, 80)[0]
    expected_bin_size = 84 + 50 * tri_count_bin
    is_binary = expected_bin_size == len(data)

    if is_binary:
        fmt = "binary"
        tri_dtype = np.dtype(
            [
                ("normal", "<f4", (3,)),
                ("v0", "<f4", (3,)),
                ("v1", "<f4", (3,)),
                ("v2", "<f4", (3,)),
                ("attr", "<u2"),
            ]
        )
        tris = np.frombuffer(data, dtype=tri_dtype, offset=84, count=tri_count_bin)
        verts = np.stack([tris["v0"], tris["v1"], tris["v2"]], axis=1).astype(np.float64)
        tri_count = int(tri_count_bin)
    else:
        fmt = "ascii"
        text = data.decode("utf-8", errors="ignore")
        vertex_vals: list[list[float]] = []
        for line in text.splitlines():
            s = line.strip()
            if s.startswith("vertex "):
                parts = s.split()
                if len(parts) >= 4:
                    try:
                        vertex_vals.append([float(parts[1]), float(parts[2]), float(parts[3])])
                    except ValueError:
                        continue
        if len(vertex_vals) < 3:
            raise ValueError(f"No triangles found in ASCII STL: {file_path}")
        tri_count = len(vertex_vals) // 3
        verts = np.asarray(vertex_vals[: tri_count * 3], dtype=np.float64).reshape(tri_count, 3, 3)

    flat = verts.reshape(-1, 3)
    b_min = flat.min(axis=0)
    b_max = flat.max(axis=0)
    dims = b_max - b_min
    center = 0.5 * (b_min + b_max)

    if tri_count > max_sample_triangles:
        step = max(tri_count // max_sample_triangles, 1)
        sample_verts = verts[::step][:max_sample_triangles]
    else:
        sample_verts = verts

    return {
        "path": str(file_path),
        "format": fmt,
        "triangle_count": tri_count,
        "bounds_min": b_min.tolist(),
        "bounds_max": b_max.tolist(),
        "dimensions_mm": dims.tolist(),
        "center_mm": center.tolist(),
        "sample_vertices": sample_verts,
        "sample_points": sample_verts.reshape(-1, 3),
        "surface_triangles": sample_verts[: min(len(sample_verts), 1800)],
    }


_STEP_X2_RE = re.compile(r"\\X2\\([0-9A-Fa-f]+)\\X0\\")
_STEP_SOLID_RE = re.compile(r"MANIFOLD_SOLID_BREP\s*\(\s*'([^']*)'")
_STEP_CYL_RE = re.compile(r"CYLINDRICAL_SURFACE\s*\(\s*'[^']*'\s*,\s*#\d+\s*,\s*([0-9.eE+-]+)\s*\)")
_STEP_PT_RE = re.compile(
    r"CARTESIAN_POINT\s*\(\s*'[^']*'\s*,\s*\(\s*([0-9.eE+-]+)\s*,\s*([0-9.eE+-]+)\s*,\s*([0-9.eE+-]+)\s*\)\s*\)"
)


def _decode_step_string(raw: str) -> str:
    """Decode STEP ISO-10303-21 \\X2\\<hex>\\X0\\ UTF-16BE string escapes."""

    def _repl(match: re.Match[str]) -> str:
        hex_str = match.group(1)
        try:
            return bytes.fromhex(hex_str).decode("utf-16-be")
        except Exception:
            return match.group(0)

    return _STEP_X2_RE.sub(_repl, raw)


def build_shell_surface_mesh(
    points: np.ndarray,
    n_slices: int = 20,
    n_angles: int = 24,
) -> np.ndarray:
    """Build a closed translucent triangle mesh `(M, 3, 3)` from a 3D CAD point cloud.

    Slices the shell along its longest axis, computes radial outer contours per slice
    in polar bins, smoothly fills missing bins, and stitches adjacent rings + caps.
    """
    pts = np.asarray(points, dtype=float)
    if len(pts) < 24:
        return np.zeros((0, 3, 3), dtype=float)

    ext = pts.max(axis=0) - pts.min(axis=0)
    axis = int(np.argmax(ext))
    other = [i for i in range(3) if i != axis]
    a_min, a_max = float(pts[:, axis].min()), float(pts[:, axis].max())
    if a_max - a_min < 1e-4:
        return np.zeros((0, 3, 3), dtype=float)

    edges = np.linspace(a_min, a_max, n_slices + 1)
    angles = np.linspace(-np.pi, np.pi, n_angles, endpoint=False)
    rings: list[np.ndarray] = []

    for s_idx in range(n_slices):
        lo, hi = edges[s_idx], edges[s_idx + 1]
        margin = (hi - lo) * 0.35
        mask = (pts[:, axis] >= lo - margin) & (pts[:, axis] <= hi + margin)
        sl = pts[mask]
        if len(sl) < 6:
            continue
        z_val = 0.5 * (lo + hi)
        u = sl[:, other[0]]
        v = sl[:, other[1]]
        cu = float(np.median(u))
        cv = float(np.median(v))
        du = u - cu
        dv = v - cv
        ang = np.arctan2(dv, du)
        rad = np.hypot(du, dv)

        # Max radius per angular bin
        bin_w = (2.0 * np.pi) / n_angles
        radii = np.full(n_angles, np.nan, dtype=float)
        for bi in range(n_angles):
            a0 = -np.pi + bi * bin_w
            a1 = a0 + bin_w
            bm = (ang >= a0) & (ang < a1)
            if np.any(bm):
                radii[bi] = float(np.percentile(rad[bm], 92))

        valid = np.isfinite(radii)
        if not np.any(valid):
            continue
        if not np.all(valid):
            # Circular linear interpolation across missing angles
            va = np.where(valid)[0]
            xp = np.concatenate([va - n_angles, va, va + n_angles])
            fp = np.concatenate([radii[va], radii[va], radii[va]])
            radii = np.interp(np.arange(n_angles), xp, fp)

        # Light circular smoothing to keep organic shell look
        radii = 0.25 * np.roll(radii, -1) + 0.5 * radii + 0.25 * np.roll(radii, 1)

        ring = np.zeros((n_angles, 3), dtype=float)
        ring[:, axis] = z_val
        ring[:, other[0]] = cu + radii * np.cos(angles)
        ring[:, other[1]] = cv + radii * np.sin(angles)
        rings.append(ring)

    if len(rings) < 2:
        return np.zeros((0, 3, 3), dtype=float)

    tris: list[np.ndarray] = []
    for r_i in range(len(rings) - 1):
        r0 = rings[r_i]
        r1 = rings[r_i + 1]
        for k in range(n_angles):
            kn = (k + 1) % n_angles
            tris.append(np.array([r0[k], r0[kn], r1[kn]]))
            tris.append(np.array([r0[k], r1[kn], r1[k]]))

    # End caps
    c_start = rings[0].mean(axis=0)
    c_end = rings[-1].mean(axis=0)
    for k in range(n_angles):
        kn = (k + 1) % n_angles
        tris.append(np.array([c_start, rings[0][kn], rings[0][k]]))
        tris.append(np.array([c_end, rings[-1][k], rings[-1][kn]]))

    return np.asarray(tris, dtype=float)


def load_step_summary(path: Union[str, Path], max_sample_points: int = 4000) -> dict:
    """Parse an ISO-10303-21 STEP file without requiring an external CAD kernel.

    Extracts:
        - `solid_names`: decoded `MANIFOLD_SOLID_BREP` solid names
        - `cylinders_mm`: unique detected cylinder diameters [mm] sorted ascending
        - `suggested_nozzle_id_mm`: smallest cylinder diameter in [1.0, 5.0] mm
        - `suggested_nozzle_od_mm`: cylinder diameters in [4.5, 7.5] mm
        - `point_count`, `bounds_min`, `bounds_max`, `dimensions_mm`, `center_mm`
        - `sample_points`: ndarray shape (M, 3) for lightweight 3-view projections
    """
    file_path = Path(path)
    import hashlib
    import json
    import tempfile

    cache_path = None
    try:
        st = file_path.stat()
        key_raw = f"{file_path.resolve()}|{st.st_size}|{st.st_mtime_ns}|{max_sample_points}|24"
        cache_dir = Path(tempfile.gettempdir()) / "iem_designer_mesh_cache"
        cache_path = cache_dir / f"{hashlib.sha1(key_raw.encode('utf-8')).hexdigest()}.npz"
        if cache_path.is_file():
            with np.load(cache_path, allow_pickle=False) as zf:
                meta = json.loads(str(zf["meta_json"]))
                return {
                    "path": str(file_path),
                    "format": "step",
                    "solid_names": meta["solid_names"],
                    "cylinders_mm": meta["cylinders_mm"],
                    "suggested_nozzle_id_mm": meta["suggested_nozzle_id_mm"],
                    "suggested_nozzle_od_mm": meta["suggested_nozzle_od_mm"],
                    "point_count": int(zf["vertices"].shape[0]),
                    "triangle_count": int(meta["triangle_count"]),
                    "bounds_min": zf["bounds_min"].tolist(),
                    "bounds_max": zf["bounds_max"].tolist(),
                    "dimensions_mm": zf["dimensions_mm"].tolist(),
                    "center_mm": zf["center_mm"].tolist(),
                    "sample_points": zf["sample_points"],
                    "surface_triangles": np.zeros((0, 3, 3), dtype=float),
                    "mesh_vertices": zf["vertices"],
                    "mesh_normals": zf["normals"],
                    "mesh_faces": zf["faces"],
                    "feature_edges": zf["feature_edges"],
                }
    except Exception:
        pass  # missing or damaged cache: rebuild below and overwrite it

    text = file_path.read_text(encoding="utf-8", errors="ignore")

    solid_names = [_decode_step_string(m.group(1)) for m in _STEP_SOLID_RE.finditer(text)]

    cyl_diameters: set[float] = set()
    for m in _STEP_CYL_RE.finditer(text):
        try:
            radius = float(m.group(1))
        except ValueError:
            continue
        if radius > 0:
            cyl_diameters.add(round(radius * 2.0, 3))
    cylinders_sorted = sorted(cyl_diameters)

    id_candidates = [d for d in cylinders_sorted if 1.0 <= d <= 5.0]
    od_candidates = [d for d in cylinders_sorted if 4.5 <= d <= 7.5]
    suggested_id = id_candidates[0] if id_candidates else None

    pts_list: list[tuple[float, float, float]] = []
    for m in _STEP_PT_RE.finditer(text):
        try:
            x, y, z = float(m.group(1)), float(m.group(2)), float(m.group(3))
        except ValueError:
            continue
        # Skip pure helper origin points (0, 0, 0)
        if x == 0.0 and y == 0.0 and z == 0.0:
            continue
        pts_list.append((x, y, z))

    if not pts_list:
        raise ValueError(f"No valid CARTESIAN_POINT geometry found in STEP file: {file_path}")

    pts = np.asarray(pts_list, dtype=np.float64)
    b_min = pts.min(axis=0)
    b_max = pts.max(axis=0)
    dims = b_max - b_min
    center = 0.5 * (b_min + b_max)

    if len(pts) > max_sample_points:
        step = max(len(pts) // max_sample_points, 1)
        sample_pts = pts[::step][:max_sample_points]
    else:
        sample_pts = pts

    mesh_data = None
    try:
        from .cad_tessellator import save_npz_atomic, tessellate_step_exact

        mesh_data = tessellate_step_exact(file_path, curvature_pts=24)
    except Exception:
        mesh_data = None

    if mesh_data is not None:
        if cache_path is not None:
            try:
                meta_str = json.dumps({
                    "solid_names": solid_names,
                    "cylinders_mm": cylinders_sorted,
                    "suggested_nozzle_id_mm": suggested_id,
                    "suggested_nozzle_od_mm": od_candidates,
                    "triangle_count": int(mesh_data["triangle_count"]),
                })
                save_npz_atomic(
                    cache_path,
                    vertices=np.asarray(mesh_data["vertices"], dtype=np.float32),
                    normals=np.asarray(mesh_data["normals"], dtype=np.float32),
                    faces=np.asarray(mesh_data["faces"], dtype=np.uint32),
                    feature_edges=np.asarray(mesh_data["feature_edges"], dtype=np.float32),
                    sample_points=np.asarray(sample_pts, dtype=np.float64),
                    bounds_min=np.asarray(mesh_data["bounds_min"], dtype=np.float64),
                    bounds_max=np.asarray(mesh_data["bounds_max"], dtype=np.float64),
                    dimensions_mm=np.asarray(mesh_data["dimensions_mm"], dtype=np.float64),
                    center_mm=np.asarray(mesh_data["center_mm"], dtype=np.float64),
                    meta_json=np.array(meta_str),
                )
            except OSError:
                pass
        return {
            "path": str(file_path),
            "format": "step",
            "solid_names": solid_names,
            "cylinders_mm": cylinders_sorted,
            "suggested_nozzle_id_mm": suggested_id,
            "suggested_nozzle_od_mm": od_candidates,
            "point_count": int(len(mesh_data["vertices"])),
            "triangle_count": int(mesh_data["triangle_count"]),
            "bounds_min": mesh_data["bounds_min"],
            "bounds_max": mesh_data["bounds_max"],
            "dimensions_mm": mesh_data["dimensions_mm"],
            "center_mm": mesh_data["center_mm"],
            "sample_points": sample_pts,
            "surface_triangles": np.zeros((0, 3, 3), dtype=float),
            "mesh_vertices": mesh_data["vertices"],
            "mesh_normals": mesh_data["normals"],
            "mesh_faces": mesh_data["faces"],
            "feature_edges": mesh_data["feature_edges"],
        }

    surface_tris = build_shell_surface_mesh(pts, n_slices=20, n_angles=24)

    return {
        "path": str(file_path),
        "format": "step",
        "solid_names": solid_names,
        "cylinders_mm": cylinders_sorted,
        "suggested_nozzle_id_mm": suggested_id,
        "suggested_nozzle_od_mm": od_candidates,
        "point_count": int(len(pts)),
        "bounds_min": b_min.tolist(),
        "bounds_max": b_max.tolist(),
        "dimensions_mm": dims.tolist(),
        "center_mm": center.tolist(),
        "sample_points": sample_pts,
        "surface_triangles": surface_tris,
    }


def load_cad_template_summary(path: Union[str, Path]) -> dict:
    """Dispatch `.step`/`.stp` or `.stl` CAD shell template to the appropriate loader."""
    p = Path(path)
    cache_key: Optional[tuple] = None
    try:
        st = p.stat()
        cache_key = (str(p.resolve()), int(st.st_size), int(st.st_mtime_ns))
        cached = _CAD_MEM_CACHE.get(cache_key)
        if cached is not None:
            _CAD_MEM_CACHE.move_to_end(cache_key)
            return dict(cached)
    except OSError:
        cache_key = None

    suffix = p.suffix.lower()
    if suffix in {".step", ".stp"}:
        res = load_step_summary(p)
    else:
        res = load_stl_summary(p)
    res.setdefault("_cavity_height_map_cache", {})
    if cache_key is not None:
        _CAD_MEM_CACHE[cache_key] = res
        if len(_CAD_MEM_CACHE) > _MAX_CAD_MEM_CACHE:
            _CAD_MEM_CACHE.popitem(last=False)
    return dict(res)
