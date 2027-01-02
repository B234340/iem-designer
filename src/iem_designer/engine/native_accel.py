"""ctypes bridge to the compiled C++20 native kernel (`_iem_fast_core.dll`).

Falls back gracefully to pure Python / NumPy / SciPy if the binary is absent or fails to load.
"""

import ctypes
import sys
from pathlib import Path
from typing import Optional

import numpy as np

_LIB_CANDIDATES = (
    ("_iem_fast_core_v7.dll", "_iem_fast_core_v6.dll", "_iem_fast_core_v5.dll", "_iem_fast_core_v4.dll", "_iem_fast_core_v3.dll", "_iem_fast_core_v2.dll", "_iem_fast_core.dll")
    if sys.platform == "win32"
    else ("_iem_fast_core_v7.so", "_iem_fast_core_v6.so", "_iem_fast_core_v5.so", "_iem_fast_core_v4.so", "_iem_fast_core_v3.so", "_iem_fast_core_v2.so", "_iem_fast_core.so")
)
_LIB_DIR = Path(__file__).resolve().parent
_LIB_PATH = next((_LIB_DIR / name for name in _LIB_CANDIDATES if (_LIB_DIR / name).is_file()), _LIB_DIR / _LIB_CANDIDATES[0])
_LIB: Optional[ctypes.CDLL] = None

_dbl_ptr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
_flt_ptr = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
_cpx_ptr = np.ctypeslib.ndpointer(dtype=np.complex128, flags="C_CONTIGUOUS")
_i32_ptr = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")


def _load_library() -> Optional[ctypes.CDLL]:
    if not _LIB_PATH.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(_LIB_PATH))
        lib.iem_zk_viscous_factor.argtypes = [
            ctypes.c_int, _dbl_ptr, _dbl_ptr, _dbl_ptr, _dbl_ptr,
        ]
        lib.iem_zk_viscous_factor.restype = None

        lib.iem_tube_abcd.argtypes = [
            ctypes.c_int,
            _dbl_ptr,
            ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            _dbl_ptr, _dbl_ptr, _dbl_ptr, _dbl_ptr,
            _dbl_ptr, _dbl_ptr, _dbl_ptr, _dbl_ptr,
        ]
        lib.iem_tube_abcd.restype = None

        lib.iem_eval_branch_abcd.argtypes = [
            ctypes.c_int,
            _dbl_ptr,
            ctypes.c_int,
            _dbl_ptr, _dbl_ptr,
            ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            _dbl_ptr, _dbl_ptr, _dbl_ptr, _dbl_ptr,
            _dbl_ptr, _dbl_ptr, _dbl_ptr, _dbl_ptr,
        ]
        lib.iem_eval_branch_abcd.restype = None

        lib.iem_build_tube_mesh.argtypes = [
            ctypes.c_int,
            _flt_ptr,
            ctypes.c_float,
            ctypes.c_int,
            _flt_ptr,
            _flt_ptr,
        ]
        lib.iem_build_tube_mesh.restype = None

        lib.iem_build_cavity_height_map.argtypes = [
            ctypes.c_int, _dbl_ptr,
            ctypes.c_int, _i32_ptr,
            ctypes.c_int, ctypes.c_double,
            _dbl_ptr, _dbl_ptr, _dbl_ptr, _dbl_ptr,
        ]
        lib.iem_build_cavity_height_map.restype = None

        lib.iem_auto_pack_search_driver.argtypes = [
            ctypes.c_int, _dbl_ptr,
            ctypes.c_int, _dbl_ptr, _dbl_ptr, _dbl_ptr, _dbl_ptr,
            _dbl_ptr, _dbl_ptr, _dbl_ptr,
            ctypes.c_int,
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_int, _dbl_ptr,
            ctypes.c_int, ctypes.c_int, _dbl_ptr, _dbl_ptr,
            _dbl_ptr, _dbl_ptr,
        ]
        lib.iem_auto_pack_search_driver.restype = ctypes.c_int

        lib.iem_auto_pack_top_k_driver.argtypes = [
            ctypes.c_int, _dbl_ptr,
            ctypes.c_int, _dbl_ptr, _dbl_ptr, _dbl_ptr, _dbl_ptr,
            _dbl_ptr, _dbl_ptr, _dbl_ptr,
            ctypes.c_int,
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_int, _dbl_ptr,
            ctypes.c_int, ctypes.c_int, _dbl_ptr, _dbl_ptr,
            ctypes.c_int, ctypes.c_double,
            _dbl_ptr, _dbl_ptr,
        ]
        lib.iem_auto_pack_top_k_driver.restype = ctypes.c_int

        lib.iem_pick_mesh_plane.argtypes = [
            _dbl_ptr, _dbl_ptr,
            ctypes.c_int, _dbl_ptr,
            ctypes.c_int, _i32_ptr,
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
            _dbl_ptr, _dbl_ptr, _dbl_ptr,
        ]
        lib.iem_pick_mesh_plane.restype = ctypes.c_int

        # Added in v7; kernels built from older sources keep working without it
        if hasattr(lib, "iem_tube_propagation"):
            lib.iem_tube_propagation.argtypes = [
                ctypes.c_int, _dbl_ptr,
                ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                _cpx_ptr, _cpx_ptr,
            ]
            lib.iem_tube_propagation.restype = None
            lib.iem_eval_branch_abcd_prop.argtypes = [
                ctypes.c_int, _dbl_ptr,
                ctypes.c_int, _dbl_ptr, _dbl_ptr, _cpx_ptr, _cpx_ptr,
                ctypes.c_double, ctypes.c_double, ctypes.c_double,
                _cpx_ptr,
            ]
            lib.iem_eval_branch_abcd_prop.restype = None
        if hasattr(lib, "iem_layout_cost"):
            model_types = [
                _flt_ptr, _i32_ptr, _dbl_ptr, ctypes.c_double,
                ctypes.c_int, _i32_ptr, _dbl_ptr,
                ctypes.c_int, _i32_ptr, _dbl_ptr, _dbl_ptr,
                ctypes.c_int, _i32_ptr, _dbl_ptr,
                _dbl_ptr, _i32_ptr,
                ctypes.c_int, _dbl_ptr,
                ctypes.c_int, _i32_ptr,
                _dbl_ptr,
            ]
            lib.iem_layout_cost.argtypes = [ctypes.c_int, ctypes.c_int, _dbl_ptr, _dbl_ptr, *model_types, _dbl_ptr]
            lib.iem_layout_anneal.argtypes = [
                ctypes.c_int, ctypes.c_int, _dbl_ptr, _dbl_ptr, _dbl_ptr,
                ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
                _i32_ptr, _i32_ptr, _dbl_ptr,
                ctypes.c_int, _i32_ptr, _dbl_ptr,
                ctypes.c_int, *model_types,
            ]
            lib.iem_layout_anneal.restype = None
            lib.iem_layout_cost.restype = None
        return lib
    except Exception:
        return None


_LIB = _load_library()
_HAS_PROPAGATION = _LIB is not None and hasattr(_LIB, "iem_tube_propagation")
_HAS_LAYOUT_COST = _LIB is not None and hasattr(_LIB, "iem_layout_cost")


def is_native_enabled() -> bool:
    """Return True if the compiled C++20 native kernel is loaded."""
    return _LIB is not None


def has_native_propagation() -> bool:
    """Return True if the loaded kernel provides the v7 propagation entry points."""
    return _HAS_PROPAGATION


def native_zk_viscous_factor(z: np.ndarray) -> Optional[np.ndarray]:
    if _LIB is None:
        return None
    zc = np.ascontiguousarray(z, dtype=np.complex128)
    n = zc.shape[0]
    z_re = np.ascontiguousarray(zc.real, dtype=np.float64)
    z_im = np.ascontiguousarray(zc.imag, dtype=np.float64)
    o_re = np.empty(n, dtype=np.float64)
    o_im = np.empty(n, dtype=np.float64)
    _LIB.iem_zk_viscous_factor(n, z_re, z_im, o_re, o_im)
    return o_re + 1j * o_im


def native_tube_abcd(
    freqs: np.ndarray,
    length_m: float,
    radius_m: float,
    rho: float,
    c: float,
    mu: float,
) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    if _LIB is None:
        return None
    fc = np.ascontiguousarray(freqs, dtype=np.float64)
    n = fc.shape[0]
    a_re = np.empty(n, dtype=np.float64); a_im = np.empty(n, dtype=np.float64)
    b_re = np.empty(n, dtype=np.float64); b_im = np.empty(n, dtype=np.float64)
    c_re = np.empty(n, dtype=np.float64); c_im = np.empty(n, dtype=np.float64)
    d_re = np.empty(n, dtype=np.float64); d_im = np.empty(n, dtype=np.float64)
    _LIB.iem_tube_abcd(
        n, fc, float(length_m), float(radius_m), float(rho), float(c), float(mu),
        a_re, a_im, b_re, b_im, c_re, c_im, d_re, d_im,
    )
    return a_re + 1j * a_im, b_re + 1j * b_im, c_re + 1j * c_im, d_re + 1j * d_im


def native_tube_propagation(
    freqs: np.ndarray,
    radius_m: float,
    rho: float,
    c: float,
    mu: float,
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Return length-independent `(gamma, z_char)` for a cylindrical bore, or None if unavailable."""
    if not _HAS_PROPAGATION:
        return None
    fc = np.ascontiguousarray(freqs, dtype=np.float64)
    gamma = np.empty(fc.shape[0], dtype=np.complex128)
    z_char = np.empty(fc.shape[0], dtype=np.complex128)
    _LIB.iem_tube_propagation(fc.shape[0], fc, float(radius_m), float(rho), float(c), float(mu), gamma, z_char)
    return gamma, z_char


def native_eval_branch_abcd_prop(
    freqs: np.ndarray,
    seg_lens_m: np.ndarray,
    seg_rads_m: np.ndarray,
    propagation: list[tuple[np.ndarray, np.ndarray]],
    damper_r_knowles: float,
    damper_pos_ratio: float,
    rho: float,
) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Branch ABCD from precomputed per-segment `(gamma, z_char)` terms, or None if unavailable."""
    if not _HAS_PROPAGATION:
        return None
    fc = np.ascontiguousarray(freqs, dtype=np.float64)
    lens = np.ascontiguousarray(seg_lens_m, dtype=np.float64)
    rads = np.ascontiguousarray(seg_rads_m, dtype=np.float64)
    n = fc.shape[0]
    n_segs = lens.shape[0]
    gammas = np.array([p[0] for p in propagation], dtype=np.complex128).reshape(n_segs, n)
    zchars = np.array([p[1] for p in propagation], dtype=np.complex128).reshape(n_segs, n)
    out = np.empty((4, n), dtype=np.complex128)
    _LIB.iem_eval_branch_abcd_prop(
        n, fc, n_segs, lens, rads, gammas, zchars,
        float(damper_r_knowles), float(damper_pos_ratio), float(rho), out,
    )
    return out[0], out[1], out[2], out[3]


def native_eval_branch_abcd(
    freqs: np.ndarray,
    seg_lens_m: np.ndarray,
    seg_rads_m: np.ndarray,
    damper_r_knowles: float,
    damper_pos_ratio: float,
    rho: float,
    c: float,
    mu: float,
) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    if _LIB is None:
        return None
    fc = np.ascontiguousarray(freqs, dtype=np.float64)
    lens = np.ascontiguousarray(seg_lens_m, dtype=np.float64)
    rads = np.ascontiguousarray(seg_rads_m, dtype=np.float64)
    n = fc.shape[0]
    n_segs = lens.shape[0]
    a_re = np.empty(n, dtype=np.float64); a_im = np.empty(n, dtype=np.float64)
    b_re = np.empty(n, dtype=np.float64); b_im = np.empty(n, dtype=np.float64)
    c_re = np.empty(n, dtype=np.float64); c_im = np.empty(n, dtype=np.float64)
    d_re = np.empty(n, dtype=np.float64); d_im = np.empty(n, dtype=np.float64)
    _LIB.iem_eval_branch_abcd(
        n, fc, n_segs, lens, rads,
        float(damper_r_knowles), float(damper_pos_ratio),
        float(rho), float(c), float(mu),
        a_re, a_im, b_re, b_im, c_re, c_im, d_re, d_im,
    )
    return a_re + 1j * a_im, b_re + 1j * b_im, c_re + 1j * c_im, d_re + 1j * d_im


def native_build_tube_mesh(
    curve_pts: np.ndarray,
    radius_mm: float,
    segments: int = 12,
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    if _LIB is None or len(curve_pts) < 2:
        return None
    pts = np.ascontiguousarray(curve_pts, dtype=np.float32)
    n_pts = pts.shape[0]
    seg = min(int(segments), 64)
    n_verts = (n_pts - 1) * (seg + 1) * 2
    out_v = np.empty((n_verts, 3), dtype=np.float32)
    out_n = np.empty((n_verts, 3), dtype=np.float32)
    _LIB.iem_build_tube_mesh(n_pts, pts, float(radius_mm), seg, out_v, out_n)
    return out_v, out_n


def native_build_cavity_height_map(
    verts: np.ndarray,
    faces: np.ndarray,
    grid_n: int = 20,
    wall_margin_mm: float = 0.45,
) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Fast C++20 single-pass triangle-to-grid hollow-cavity height map builder."""
    if _LIB is None or len(verts) == 0 or len(faces) == 0:
        return None
    v = np.ascontiguousarray(verts, dtype=np.float64)
    f = np.ascontiguousarray(faces, dtype=np.int32)
    gn = int(grid_n)
    out_xs = np.empty(gn, dtype=np.float64)
    out_ys = np.empty(gn, dtype=np.float64)
    out_zf = np.empty((gn, gn), dtype=np.float64)
    out_zc = np.empty((gn, gn), dtype=np.float64)
    _LIB.iem_build_cavity_height_map(
        v.shape[0], v, f.shape[0], f, gn, float(wall_margin_mm),
        out_xs, out_ys, out_zf, out_zc,
    )
    return out_xs, out_ys, out_zf, out_zc


def native_auto_pack_search_driver(
    grid_pts: np.ndarray,
    cm_xs: np.ndarray,
    cm_ys: np.ndarray,
    cm_zf: np.ndarray,
    cm_zc: np.ndarray,
    nozzle_pos: np.ndarray,
    nozzle_dir: np.ndarray,
    target_pos: np.ndarray,
    align_z: int | bool,
    pkg_l: float,
    pkg_w: float,
    pkg_h: float,
    clearance_mm: float,
    spout_offset: float,
    tube_r: float,
    placed_boxes: list[tuple[np.ndarray, np.ndarray]],
    placed_tubes: list[tuple[np.ndarray, float]],
    tube_npts: int = 16,
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Fast C++20 Pass 1 + Pass 1b hollow-cavity placement & flexible tube routing search."""
    if _LIB is None or len(grid_pts) == 0:
        return None
    g_arr = np.ascontiguousarray(grid_pts, dtype=np.float64)
    xs_c = np.ascontiguousarray(cm_xs, dtype=np.float64)
    ys_c = np.ascontiguousarray(cm_ys, dtype=np.float64)
    zf_c = np.ascontiguousarray(cm_zf, dtype=np.float64)
    zc_c = np.ascontiguousarray(cm_zc, dtype=np.float64)
    nz_c = np.ascontiguousarray(nozzle_pos, dtype=np.float64)
    nd_c = np.ascontiguousarray(nozzle_dir, dtype=np.float64)
    tg_c = np.ascontiguousarray(target_pos, dtype=np.float64)

    n_boxes = len(placed_boxes)
    if n_boxes > 0:
        boxes_c = np.ascontiguousarray(
            np.vstack([np.concatenate([lo, hi]) for lo, hi in placed_boxes]), dtype=np.float64
        )
    else:
        boxes_c = np.zeros((1, 6), dtype=np.float64)

    n_tubes = len(placed_tubes)
    nt = int(tube_npts)
    if n_tubes > 0:
        tubes_c = np.ascontiguousarray(np.stack([t_pts for t_pts, _ in placed_tubes], axis=0), dtype=np.float64)
        tr_c = np.ascontiguousarray([float(tr) for _, tr in placed_tubes], dtype=np.float64)
    else:
        tubes_c = np.zeros((1, nt, 3), dtype=np.float64)
        tr_c = np.zeros(1, dtype=np.float64)

    out_center = np.empty(3, dtype=np.float64)
    out_tube = np.empty((nt, 3), dtype=np.float64)
    status = _LIB.iem_auto_pack_search_driver(
        g_arr.shape[0], g_arr, xs_c.shape[0],
        xs_c, ys_c, zf_c, zc_c,
        nz_c, nd_c, tg_c,
        int(align_z),
        float(pkg_l), float(pkg_w), float(pkg_h),
        float(clearance_mm), float(spout_offset), float(tube_r),
        n_boxes, boxes_c,
        n_tubes, nt, tubes_c, tr_c,
        out_center, out_tube,
    )
    if status in (1, 2):
        return out_center, out_tube
    return None


def native_auto_pack_top_k_driver(
    grid_pts: np.ndarray,
    cm_xs: np.ndarray,
    cm_ys: np.ndarray,
    cm_zf: np.ndarray,
    cm_zc: np.ndarray,
    nozzle_pos: np.ndarray,
    nozzle_dir: np.ndarray,
    target_pos: np.ndarray,
    align_z: int | bool,
    pkg_l: float,
    pkg_w: float,
    pkg_h: float,
    clearance_mm: float,
    spout_offset: float,
    tube_r: float,
    placed_boxes: list[tuple[np.ndarray, np.ndarray]],
    placed_tubes: list[tuple[np.ndarray, float]],
    max_k: int = 12,
    min_sep_mm: float = 2.0,
    tube_npts: int = 16,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return up to `max_k` spatially diverse valid driver placements for backtracking search."""
    if _LIB is None or len(grid_pts) == 0 or max_k <= 0:
        return []
    g_arr = np.ascontiguousarray(grid_pts, dtype=np.float64)
    xs_c = np.ascontiguousarray(cm_xs, dtype=np.float64)
    ys_c = np.ascontiguousarray(cm_ys, dtype=np.float64)
    zf_c = np.ascontiguousarray(cm_zf, dtype=np.float64)
    zc_c = np.ascontiguousarray(cm_zc, dtype=np.float64)
    nz_c = np.ascontiguousarray(nozzle_pos, dtype=np.float64)
    nd_c = np.ascontiguousarray(nozzle_dir, dtype=np.float64)
    tg_c = np.ascontiguousarray(target_pos, dtype=np.float64)

    n_boxes = len(placed_boxes)
    if n_boxes > 0:
        boxes_c = np.ascontiguousarray(
            np.vstack([np.concatenate([lo, hi]) for lo, hi in placed_boxes]), dtype=np.float64
        )
    else:
        boxes_c = np.zeros((1, 6), dtype=np.float64)

    n_tubes = len(placed_tubes)
    nt = int(tube_npts)
    if n_tubes > 0:
        tubes_c = np.ascontiguousarray(np.stack([t_pts for t_pts, _ in placed_tubes], axis=0), dtype=np.float64)
        tr_c = np.ascontiguousarray([float(tr) for _, tr in placed_tubes], dtype=np.float64)
    else:
        tubes_c = np.zeros((1, nt, 3), dtype=np.float64)
        tr_c = np.zeros(1, dtype=np.float64)

    mk = int(max_k)
    out_centers = np.empty((mk, 3), dtype=np.float64)
    out_tubes = np.empty((mk, nt, 3), dtype=np.float64)
    cnt = int(
        _LIB.iem_auto_pack_top_k_driver(
            g_arr.shape[0], g_arr, xs_c.shape[0],
            xs_c, ys_c, zf_c, zc_c,
            nz_c, nd_c, tg_c,
            int(align_z),
            float(pkg_l), float(pkg_w), float(pkg_h),
            float(clearance_mm), float(spout_offset), float(tube_r),
            n_boxes, boxes_c,
            n_tubes, nt, tubes_c, tr_c,
            mk, float(min_sep_mm),
            out_centers, out_tubes,
        )
    )
    return [(out_centers[i].copy(), out_tubes[i].copy()) for i in range(max(0, min(cnt, mk)))]


def native_pick_mesh_plane(
    ray_origin: np.ndarray,
    ray_dir: np.ndarray,
    verts: np.ndarray,
    faces: np.ndarray,
    coplanar_angle_deg: float = 8.0,
    coplanar_dist_mm: float = 0.25,
    patch_radius_mm: float = 8.0,
) -> Optional[dict]:
    """Fast C++20 ray-triangle intersection and coplanar patch plane fit."""
    if _LIB is None or len(verts) == 0 or len(faces) == 0:
        return None
    ro = np.ascontiguousarray(ray_origin, dtype=np.float64)
    rd = np.ascontiguousarray(ray_dir, dtype=np.float64)
    v = np.ascontiguousarray(verts, dtype=np.float64)
    f = np.ascontiguousarray(faces, dtype=np.int32)
    out_center = np.empty(3, dtype=np.float64)
    out_normal = np.empty(3, dtype=np.float64)
    out_hit = np.empty(3, dtype=np.float64)
    cnt = int(
        _LIB.iem_pick_mesh_plane(
            ro, rd, v.shape[0], v, f.shape[0], f,
            float(coplanar_angle_deg), float(coplanar_dist_mm), float(patch_radius_mm),
            out_center, out_normal, out_hit,
        )
    )
    if cnt <= 0:
        return None
    return {
        "center": out_center,
        "normal": out_normal,
        "hit_point": out_hit,
        "patch_count": cnt,
    }


def has_native_layout() -> bool:
    """Return True if the loaded kernel provides the `layout_optimizer` entry points."""
    return _HAS_LAYOUT_COST


def native_layout_cost(pos: np.ndarray, euler: np.ndarray, model_args: tuple) -> np.ndarray:
    """Cost of `(B, N, 3)` poses; `model_args` is the fixed geometry from `LayoutModel.native_args`."""
    out = np.empty(len(pos), dtype=np.float64)
    _LIB.iem_layout_cost(
        pos.shape[0], pos.shape[1],
        np.ascontiguousarray(pos, dtype=np.float64), np.ascontiguousarray(euler, dtype=np.float64),
        *model_args, out,
    )
    return out


def native_layout_anneal(
    upos: np.ndarray, ueul: np.ndarray, iterations: int, dense_from: int, seed: int, unit_args: tuple, model_args: tuple
) -> np.ndarray:
    """Anneal `(chains, units, 3)` poses in place to the best of each chain; returns their costs."""
    out = np.empty(len(upos), dtype=np.float64)
    _LIB.iem_layout_anneal(
        upos.shape[0], upos.shape[1], upos, ueul, out, int(iterations), int(dense_from), int(seed), *unit_args, *model_args
    )
    return out
