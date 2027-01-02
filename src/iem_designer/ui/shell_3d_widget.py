"""Hardware-accelerated OpenGL smooth-shaded 3D viewport for IEM Designer.

Uses OpenCASCADE (gmsh) exact B-Rep meshes with per-face area-weighted smooth vertex normals,
two-point studio lighting + specular highlights, crisp B-Rep feature edges, perspective ground
grid, translucent X-ray toggle, ViewCube quick-view buttons, and direct driver dragging.
"""

import ctypes
import time
from typing import Optional

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QMouseEvent, QPainter, QPen, QPolygonF, QTransform, QWheelEvent
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QWidget

from iem_designer.engine.layout import (
    _driver_aabb,
    assign_non_crossing_ports,
    compute_bezier_bore_points,
    get_nozzle_normal,
    pick_mesh_plane,
    route_flexible_bore_curve,
)
from iem_designer.models import DriverType, IEMProject, keepout_bodies, transformer_owner_id, with_transformers

from .driver_meshes import (
    _draw_cylinder,
    _set_material,
    draw_3d_tube,
    draw_nozzle_faceplate,
    draw_realistic_driver,
    pack_nozzle_bores,
)
from .plot_panel import CHANNEL_COLORS

try:
    from OpenGL import GL  # type: ignore[import-untyped]
    _HAS_GL = True
except Exception:
    GL = None
    _HAS_GL = False

# Fusion-style 3D ViewCube face definitions:
# (label, normal, snap_az_deg, snap_el_deg, (TL, TR, BR, BL) in [-1, 1]^3)
_VIEWCUBE_FACES = [
    ("上", (0.0, 0.0, 1.0), 0.0, 89.0, ((-1, 1, 1), (1, 1, 1), (1, -1, 1), (-1, -1, 1))),
    ("下", (0.0, 0.0, -1.0), 0.0, -89.0, ((-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1))),
    ("前", (0.0, -1.0, 0.0), 0.0, 0.0, ((-1, -1, 1), (1, -1, 1), (1, -1, -1), (-1, -1, -1))),
    ("後", (0.0, 1.0, 0.0), 180.0, 0.0, ((1, 1, 1), (-1, 1, 1), (-1, 1, -1), (1, 1, -1))),
    ("右", (1.0, 0.0, 0.0), -90.0, 0.0, ((1, -1, 1), (1, 1, 1), (1, 1, -1), (1, -1, -1))),
    ("左", (-1.0, 0.0, 0.0), 90.0, 0.0, ((-1, 1, 1), (-1, -1, 1), (-1, -1, -1), (-1, 1, -1))),
]


class Shell3DWidget(QOpenGLWidget):
    """Smooth GL_SMOOTH 3D viewport matching Autodesk Fusion's visual quality."""

    driver_selected = Signal(str)
    driver_moved = Signal(str)
    drag_started = Signal(str)
    context_menu_requested = Signal(object, object)
    nozzle_plane_picked = Signal(object, object)
    selection_changed = Signal(object)
    wave_anim_tick = Signal(float, str)

    def __init__(self, project: IEMProject, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._project = project
        self._mesh_vertices: Optional[np.ndarray] = None
        self._mesh_vertices_src: Optional[np.ndarray] = None
        self._mesh_normals: Optional[np.ndarray] = None
        self._mesh_faces: Optional[np.ndarray] = None
        self._mesh_faces_count: int = 0
        self._feature_edges: Optional[np.ndarray] = None
        self._feature_edges_count: int = 0
        self._vbo_verts: int = 0
        self._vbo_norms: int = 0
        self._ebo_faces: int = 0
        self._vbo_edges: int = 0
        self._vbo_dirty: bool = False
        self._vbo_failed: bool = False
        self._collision_labels: set[str] = set()
        self._selected_channel_id: Optional[str] = None
        self._selected_channel_ids: list[str] = []
        self._center = np.zeros(3, dtype=float)
        self._radius = 18.0
        self._last_screen_centers: dict[str, tuple[float, float]] = {}
        self._vc_face_polys: list[tuple[str, QPolygonF, float, float]] = []
        self._vc_corner_pts: list[tuple[str, QPointF, float, float]] = []
        self._vc_home_rect: QRectF = QRectF()
        self._vc_hovered_id: Optional[str] = None
        self._vc_press_pos: Optional[QPointF] = None
        self._vc_pressing: bool = False
        self._vc_dragged: bool = False
        self._gizmo_screen_handles: dict[str, list[tuple[float, float]]] = {}
        self.gizmo_enabled: bool = False
        self.plane_pick_mode: bool = False
        self._hovered_plane_preview: Optional[dict] = None
        self._last_plane_hover_ts: float = 0.0
        self._tube_curve_cache: dict = {}
        self._tube_cache_key: Optional[tuple] = None
        self._active_gizmo_handle: Optional[str] = None
        self._hovered_gizmo_handle: Optional[str] = None
        self._gizmo_drag_start_pt: Optional[QPointF] = None
        self._gizmo_drag_start_vals: Optional[tuple[float, float, float, float, float, float]] = None
        self._gizmo_readout_text: str = ""
        self._gizmo_readout_pos: Optional[QPointF] = None
        self._right_press_pos: Optional[QPointF] = None
        self._right_dragged: bool = False
        self._resize_hook = None

        self.azimuth_deg = 38.0
        self.elevation_deg = 24.0
        self.zoom = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.xray_mode: bool = True
        self.section_mode: bool = False
        self._theme: str = "dark"
        self._sim_result = None
        self._wave_anim_enabled: bool = False
        self._wave_anim_mode: str = "sweep"
        self._wave_anim_phase: float = 0.0
        self._wave_anim_freq_hz: float = 1000.0
        self._wave_anim_timer = QTimer(self)
        self._wave_anim_timer.setInterval(33)
        self._wave_anim_timer.timeout.connect(self._on_wave_anim_tick)

        self._last_pos: Optional[QPointF] = None
        self._drag_button: Optional[Qt.MouseButton] = None
        self._dragging_driver_id: Optional[str] = None
        self.setMinimumHeight(250)
        self.setMouseTracking(True)

    def set_theme(self, theme: str) -> None:
        self._theme = "light" if theme == "light" else "dark"
        self.update()

    def set_xray_mode(self, enabled: bool) -> None:
        self.xray_mode = bool(enabled)
        self.update()

    def set_section_mode(self, enabled: bool) -> None:
        """Toggle mid-plane cutaway section slice on the shell body."""
        self.section_mode = bool(enabled)
        self.update()

    def set_simulation_result(self, result) -> None:
        """Cache latest SimulationResult for frequency/phase-driven wavefront animation."""
        self._sim_result = result

    def set_wave_animation(self, enabled: bool, mode: Optional[str] = None) -> None:
        """Start or stop 3D acoustic wavefront animation inside the sound bores."""
        self._wave_anim_enabled = bool(enabled)
        if mode is not None:
            self._wave_anim_mode = str(mode)
        if self._wave_anim_enabled:
            self._on_wave_anim_tick()
            self._wave_anim_timer.start()
        else:
            self._wave_anim_timer.stop()
        self.update()

    def set_wave_animation_mode(self, mode: str) -> None:
        self._wave_anim_mode = str(mode)
        if self._wave_anim_enabled:
            self._on_wave_anim_tick()
        else:
            self.update()

    def _on_wave_anim_tick(self) -> None:
        self._wave_anim_phase += 0.055
        mode = self._wave_anim_mode
        if mode == "100hz":
            self._wave_anim_freq_hz = 100.0
        elif mode == "1khz":
            self._wave_anim_freq_hz = 1000.0
        elif mode == "6khz":
            self._wave_anim_freq_hz = 6000.0
        elif mode == "impulse":
            self._wave_anim_freq_hz = 0.0
        else:
            t = (self._wave_anim_phase * 0.14) % 1.0
            self._wave_anim_freq_hz = float(30.0 * ((16000.0 / 30.0) ** t))
        self.wave_anim_tick.emit(float(self._wave_anim_freq_hz), self._wave_anim_mode)
        self.update()

    def _draw_gl_wavefronts(
        self,
        wave_items: list[tuple[object, np.ndarray, float, tuple[float, float, float]]],
        bcd_items: list[tuple[object, tuple[float, float, float]]],
        nozzle: np.ndarray,
        nozzle_dir: np.ndarray,
        nozzle_r: float,
    ) -> None:
        """Render glowing acoustic wavefront rings driven by simulated amplitude & phase."""
        if not _HAS_GL or GL is None:
            return
        nd = np.asarray(nozzle_dir, dtype=float)
        nd /= max(float(np.linalg.norm(nd)), 1e-6)
        ref = np.array([1.0, 0.0, 0.0]) if abs(nd[2]) > 0.9 else np.array([0.0, 0.0, 1.0])
        nu = np.cross(ref, nd)
        nu /= max(float(np.linalg.norm(nu)), 1e-6)
        nv = np.cross(nd, nu)

        # Look up per-channel amplitude & phase at current animation frequency
        amp_map: dict[str, float] = {}
        phase_map: dict[str, float] = {}
        sim = self._sim_result
        if sim is not None and sim.channel_pressure_complex and self._wave_anim_mode != "impulse":
            f_arr = np.asarray(sim.freqs, dtype=float)
            idx = int(np.argmin(np.abs(np.log10(np.maximum(f_arr, 1.0)) - np.log10(max(self._wave_anim_freq_hz, 20.0)))))
            mags = {cid: float(abs(p[idx])) for cid, p in sim.channel_pressure_complex.items() if p.size > idx}
            max_m = max(mags.values()) if mags else 1.0
            for cid, p in sim.channel_pressure_complex.items():
                if p.size > idx:
                    rel = mags[cid] / max(max_m, 1e-12)
                    amp_map[cid] = float(np.clip(rel ** 0.7, 0.15, 1.0))
                    phase_map[cid] = float(np.angle(p[idx]))

        def _ring(center: np.ndarray, u_ax: np.ndarray, v_ax: np.ndarray, r: float, rgba: tuple[float, float, float, float], segs: int = 20) -> None:
            GL.glColor4f(rgba[0], rgba[1], rgba[2], rgba[3])
            GL.glBegin(GL.GL_LINE_LOOP)
            for k in range(segs):
                a = (2.0 * np.pi * k) / float(segs)
                pt = center + r * (np.cos(a) * u_ax + np.sin(a) * v_ax)
                GL.glVertex3f(float(pt[0]), float(pt[1]), float(pt[2]))
            GL.glEnd()

        def _basis(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            ax = axis / max(float(np.linalg.norm(axis)), 1e-6)
            rf = np.array([1.0, 0.0, 0.0]) if abs(ax[2]) > 0.9 else np.array([0.0, 0.0, 1.0])
            u_ = np.cross(rf, ax)
            u_ /= max(float(np.linalg.norm(u_)), 1e-6)
            v_ = np.cross(ax, u_)
            return u_, v_

        GL.glDisable(GL.GL_LIGHTING)
        GL.glEnable(GL.GL_BLEND)
        GL.glDepthMask(GL.GL_FALSE)
        GL.glLineWidth(2.4)
        try:
            GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE)
            is_impulse = self._wave_anim_mode == "impulse"
            n_rings = 1 if is_impulse else 6
            for ch, curve, tube_r, rgb in wave_items:
                n_pts = len(curve)
                if n_pts < 2:
                    continue
                amp = 1.0 if is_impulse else amp_map.get(ch.id, 0.75)
                phi = 0.0 if is_impulse else phase_map.get(ch.id, 0.0)
                for k in range(n_rings):
                    s = ((self._wave_anim_phase * 0.55) % 1.0) if is_impulse else ((k / float(n_rings) + self._wave_anim_phase * 0.45 + phi / (2.0 * np.pi)) % 1.0)
                    pos_f = s * (n_pts - 1)
                    i0 = min(int(pos_f), n_pts - 2)
                    t = pos_f - i0
                    pt = (1.0 - t) * curve[i0] + t * curve[i0 + 1]
                    tang = curve[i0 + 1] - curve[i0]
                    u_, v_ = _basis(tang)
                    alpha = float(np.clip(0.95 * amp * (1.0 - 0.18 * s), 0.12, 0.95))
                    r_ring = tube_r * (1.06 + 0.18 * amp * np.sin(np.pi * s))
                    _ring(pt, u_, v_, r_ring, (min(rgb[0] + 0.25, 1.0), min(rgb[1] + 0.25, 1.0), min(rgb[2] + 0.25, 1.0), alpha), segs=18)

                # Pulsing cyan Helmholtz side-branch indicator
                hn = ch.acoustic.helmholtz_notch
                if hn.enabled:
                    hs = float(np.clip(hn.position_ratio, 0.05, 0.95))
                    hi = min(int(hs * (n_pts - 1)), n_pts - 2)
                    hpt = curve[hi]
                    htang = curve[hi + 1] - curve[hi]
                    hu, hv = _basis(htang)
                    pulse = 0.5 + 0.5 * np.sin(self._wave_anim_phase * 4.0)
                    _ring(hpt, hu, hv, tube_r * (1.35 + 0.45 * pulse), (0.13, 0.85, 0.95, 0.45 + 0.45 * pulse), segs=20)

            # Radiated concentric waves exiting the nozzle faceplate
            for k in range(3):
                p = (k / 3.0 + self._wave_anim_phase * 0.40) % 1.0
                c_rad = nozzle + nd * (0.4 + p * 7.0)
                r_rad = nozzle_r * (0.85 + 2.3 * p)
                alpha_rad = float((1.0 - p) * 0.72)
                _ring(c_rad, nu, nv, r_rad, (0.25, 0.86, 1.0, alpha_rad), segs=28)

            # Bone-conduction vibration rings around BCD drivers
            for ch, rgb in bcd_items:
                c_bcd = np.array([ch.placement.x_mm, ch.placement.y_mm, ch.placement.z_mm], dtype=float)
                r_base = max(float(ch.driver.pkg_length_mm), float(ch.driver.pkg_width_mm)) * 0.45
                for k in range(2):
                    p = (k / 2.0 + self._wave_anim_phase * 0.5) % 1.0
                    _ring(c_bcd, np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), r_base * (1.0 + 0.7 * p), (rgb[0], rgb[1], rgb[2], (1.0 - p) * 0.65), segs=22)
        finally:
            GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
            GL.glDepthMask(GL.GL_TRUE)
            GL.glEnable(GL.GL_LIGHTING)
            GL.glLineWidth(1.0)

    def set_selected_channel_id(self, ch_id: Optional[str]) -> None:
        self._selected_channel_id = ch_id
        self._selected_channel_ids = [ch_id] if ch_id else []
        self.update()

    def set_selected_channel_ids(self, ch_ids: list[str]) -> None:
        dedup: list[str] = []
        for cid in ch_ids:
            if cid and cid not in dedup:
                dedup.append(cid)
        self._selected_channel_ids = dedup
        self._selected_channel_id = dedup[-1] if dedup else None
        self.update()

    def set_move_mode(self, enabled: bool) -> None:
        """Enable or disable Fusion Move/Rotate mode (shows 3-axis gizmo & allows drag)."""
        self.gizmo_enabled = bool(enabled)
        if self.gizmo_enabled and self.plane_pick_mode:
            self.set_plane_pick_mode(False)
        if not self.gizmo_enabled:
            self._active_gizmo_handle = None
            self._hovered_gizmo_handle = None
            self._dragging_driver_id = None
            self._gizmo_drag_start_pt = None
            self._gizmo_drag_start_vals = None
            self._gizmo_readout_text = ""
            self._gizmo_readout_pos = None
        self.update()

    def set_plane_pick_mode(self, enabled: bool) -> None:
        """Enable or disable interactive 3D output-plane selection on the shell mesh."""
        self.plane_pick_mode = bool(enabled)
        self._hovered_plane_preview = None
        if self.plane_pick_mode:
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)
        self.update()

    def _screen_to_world_ray(self, pos: QPointF) -> tuple[np.ndarray, np.ndarray]:
        """Exact inverse of `_project_point_screen`: return `(ray_origin, unit_ray_dir)` in world space."""
        w = max(self.width(), 1)
        h = max(self.height(), 1)
        rot = self._rotation_matrix()
        cam_dist = (self._radius * 2.9) / max(self.zoom, 0.25)
        fov_tan = float(np.tan(np.deg2rad(18.0)))
        f = (float(h) * 0.5) / fov_tan
        nx = (float(pos.x()) - w * 0.5 - self.pan_x) / f
        nz = -(float(pos.y()) - h * 0.5 - self.pan_y) / f
        ray_origin = self._center + rot.T @ np.array([0.0, -cam_dist, 0.0], dtype=float)
        ray_dir = rot.T @ np.array([nx, 1.0, nz], dtype=float)
        ray_dir /= max(float(np.linalg.norm(ray_dir)), 1e-9)
        return ray_origin, ray_dir

    def _draw_gl_plane_preview(self) -> None:
        """Draw a glowing cyan preview disc and normal arrow on the hovered 3D mesh plane."""
        if not self.plane_pick_mode or self._hovered_plane_preview is None:
            return
        center = np.asarray(self._hovered_plane_preview["center"], dtype=float)
        normal = np.asarray(self._hovered_plane_preview["normal"], dtype=float)
        n_len = float(np.linalg.norm(normal))
        if n_len < 1e-6:
            return
        n = normal / n_len
        r_disc = max(float(self._project.shell.nozzle_inner_diameter_mm) * 0.5, 1.8) * 1.15
        p_back = center + n * 0.04
        p_front = center + n * 0.24
        p_shaft_end = center + n * 4.4
        p_tip = center + n * 6.0

        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_LIGHTING)
        _set_material((0.08, 0.82, 0.98, 0.65), specular=(0.95, 0.98, 1.0, 1.0), shininess=84.0)
        _draw_cylinder(p_back, p_front, r_disc, r_disc, segments=32, cap0=True, cap1=True)
        _set_material((0.98, 0.86, 0.16, 0.96), specular=(1.0, 1.0, 0.9, 1.0), shininess=90.0)
        _draw_cylinder(p_front, p_shaft_end, 0.18, 0.18, segments=14)
        _draw_cylinder(p_shaft_end, p_tip, 0.52, 0.0, segments=18, cap1=False)
        GL.glEnable(GL.GL_DEPTH_TEST)

    def set_view(self, azimuth_deg: float, elevation_deg: float) -> None:
        self.azimuth_deg = float(azimuth_deg)
        self.elevation_deg = float(elevation_deg)
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.update()

    def fit_view(self) -> None:
        self.zoom = 1.0
        self.set_view(38.0, 24.0)

    def update_collisions(self, collision_labels: set[str]) -> None:
        """Fast path to update collision highlight state without touching VBO geometry."""
        self._collision_labels = set(collision_labels)
        self.update()

    def set_scene(
        self,
        project: IEMProject,
        shell_points: Optional[np.ndarray] = None,
        collision_labels: Optional[set[str]] = None,
        surface_triangles: Optional[np.ndarray] = None,
        mesh_vertices: Optional[np.ndarray] = None,
        mesh_normals: Optional[np.ndarray] = None,
        mesh_faces: Optional[np.ndarray] = None,
        feature_edges: Optional[np.ndarray] = None,
    ) -> None:
        self._project = project
        if mesh_vertices is not None and mesh_normals is not None and mesh_faces is not None:
            if mesh_vertices is not self._mesh_vertices_src:
                self._mesh_vertices_src = mesh_vertices
                self._mesh_vertices = np.ascontiguousarray(mesh_vertices, dtype=np.float32)
                self._mesh_normals = np.ascontiguousarray(mesh_normals, dtype=np.float32)
                self._mesh_faces = np.ascontiguousarray(mesh_faces, dtype=np.uint32)
                self._mesh_faces_count = int(self._mesh_faces.size)
                self._feature_edges = (
                    np.ascontiguousarray(feature_edges, dtype=np.float32)
                    if feature_edges is not None and len(feature_edges) > 0
                    else None
                )
                self._feature_edges_count = int(len(self._feature_edges) * 2) if self._feature_edges is not None else 0
                self._vbo_dirty = True
        elif surface_triangles is not None and len(surface_triangles) > 0:
            self._mesh_vertices_src = None
            tris = np.asarray(surface_triangles, dtype=np.float32)
            v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
            fn = np.cross(v1 - v0, v2 - v0)
            nl = np.linalg.norm(fn, axis=1, keepdims=True)
            fn = np.where(nl > 1e-12, fn / np.maximum(nl, 1e-12), np.array([0.0, 0.0, 1.0], dtype=np.float32))
            self._mesh_vertices = np.ascontiguousarray(tris.reshape(-1, 3), dtype=np.float32)
            self._mesh_normals = np.ascontiguousarray(np.repeat(fn, 3, axis=0), dtype=np.float32)
            self._mesh_faces = np.ascontiguousarray(np.arange(len(tris) * 3, dtype=np.uint32).reshape(-1, 3))
            self._mesh_faces_count = int(self._mesh_faces.size)
            self._feature_edges = None
            self._feature_edges_count = 0
            self._vbo_dirty = True
        else:
            self._mesh_vertices_src = None
            self._mesh_vertices = None
            self._mesh_normals = None
            self._mesh_faces = None
            self._mesh_faces_count = 0
            self._feature_edges = None
            self._feature_edges_count = 0
            self._vbo_dirty = True

        b_min, b_max = self._compute_bounds()
        self._center = 0.5 * (b_min + b_max)
        self._radius = max(float(np.linalg.norm(b_max - b_min)) * 0.5, 10.0)
        self._collision_labels = set(collision_labels or set())
        self.update()

    def _compute_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        pts = []
        if self._mesh_vertices is not None and len(self._mesh_vertices) > 0:
            pts.append(self._mesh_vertices.astype(np.float64))
        for ch in with_transformers(self._project.channels):
            if ch.enabled:
                c = np.array([ch.placement.x_mm, ch.placement.y_mm, ch.placement.z_mm], dtype=float)
                h = np.array([ch.driver.pkg_length_mm * 0.5, ch.driver.pkg_width_mm * 0.5, ch.driver.pkg_height_mm * 0.5])
                pts.append(np.vstack([c - h, c + h]))
        nz = np.asarray((self._project.shell.nozzle_exit_mm + [0.0, 0.0, 0.0])[:3], dtype=float)
        pts.append(nz[None, :])
        arr = np.vstack(pts)
        return arr.min(axis=0), arr.max(axis=0)

    def _rotation_matrix(self) -> np.ndarray:
        az = np.deg2rad(self.azimuth_deg)
        el = np.deg2rad(self.elevation_deg)
        ca, sa = np.cos(az), np.sin(az)
        ce, se = np.cos(el), np.sin(el)
        rz = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
        rx = np.array([[1.0, 0.0, 0.0], [0.0, ce, -se], [0.0, se, ce]])
        return rx @ rz

    def _draw_viewcube(self, p: QPainter, w: int, is_light: bool) -> None:
        """Draw an interactive Autodesk Fusion-style 3D rotating ViewCube at top-right."""
        rot = self._rotation_matrix()
        cx, cy = float(w) - 66.0, 68.0
        s = 26.0
        persp_k = 6.5

        def _proj(pt3: np.ndarray) -> tuple[float, float, float]:
            rp = rot @ pt3
            pf = persp_k / max(persp_k + float(rp[1]), 1.0)
            return cx + float(rp[0]) * s * pf, cy - float(rp[2]) * s * pf, float(rp[1])

        # Home reset button (top-left of cube)
        self._vc_home_rect = QRectF(cx - 56.0, cy - 48.0, 22.0, 22.0)
        home_hot = self._vc_hovered_id == "home"
        p.setPen(QPen(QColor("#38bdf8") if home_hot else QColor("#64748b" if not is_light else "#94a3b8"), 1.2))
        p.setBrush(QColor("#0284c7") if home_hot else QColor(40, 48, 60, 210) if not is_light else QColor(255, 255, 255, 230))
        p.drawRoundedRect(self._vc_home_rect, 4, 4)
        p.setPen(QColor("#ffffff") if home_hot else (QColor("#e2e8f0") if not is_light else QColor("#0f172a")))
        p.setFont(QFont("Segoe UI Symbol", 11))
        p.drawText(self._vc_home_rect, Qt.AlignmentFlag.AlignCenter, "⌂")

        # Subtle RGB XYZ axes radiating from the cube's (-1,-1,-1) corner
        orig_c = np.array([-1.0, -1.0, -1.0], dtype=float)
        ox, oy, _ = _proj(orig_c)
        p.setFont(QFont("Segoe UI", 7, QFont.Weight.Bold))
        for vec, col, ax_lbl in (
            (np.array([2.55, 0.0, 0.0]), QColor("#ef4444"), "X"),
            (np.array([0.0, 2.55, 0.0]), QColor("#22c55e"), "Y"),
            (np.array([0.0, 0.0, 2.55]), QColor("#3b82f6"), "Z"),
        ):
            ex, ey, _ = _proj(orig_c + vec)
            p.setPen(QPen(col, 1.5))
            p.drawLine(QPointF(ox, oy), QPointF(ex, ey))
            p.drawText(QPointF(ex + 2, ey + 2), ax_lbl)

        # Back-to-front sorted visible cube faces
        visible: list[tuple[float, str, np.ndarray, tuple, float, float]] = []
        for lbl, nrm, az, el, corners in _VIEWCUBE_FACES:
            rn = rot @ np.asarray(nrm, dtype=float)
            if rn[1] < -0.02:
                visible.append((float(rn[1]), lbl, rn, corners, az, el))
        visible.sort(key=lambda item: item[0], reverse=True)

        self._vc_face_polys = []
        src_quad = QPolygonF([QPointF(0.0, 0.0), QPointF(40.0, 0.0), QPointF(40.0, 40.0), QPointF(0.0, 40.0)])
        p.setFont(QFont("Yu Gothic UI", 16, QFont.Weight.Bold))

        for _, lbl, rn, corners, az, el in visible:
            pts2d = [QPointF(*_proj(np.asarray(c, dtype=float))[:2]) for c in corners]
            poly = QPolygonF(pts2d)
            self._vc_face_polys.append((lbl, poly, az, el))

            hot = self._vc_hovered_id == f"face:{lbl}"
            if hot:
                fill = QColor(56, 189, 248, 225)
                border = QColor("#e0f2fe")
                txt_col = QColor("#0f172a")
            else:
                light = float(np.clip(0.45 + (-rn[1]) * 0.35 + rn[2] * 0.22, 0.28, 0.96))
                if is_light:
                    v = int(170 + light * 75)
                    fill = QColor(v, v + 3 if v < 252 else 255, v + 7 if v < 248 else 255, 242)
                    border = QColor("#64748b")
                    txt_col = QColor("#1e293b")
                else:
                    v = int(42 + light * 72)
                    fill = QColor(v, v + 6, v + 14, 240)
                    border = QColor("#94a3b8")
                    txt_col = QColor("#f1f5f9")

            p.setPen(QPen(border, 1.25))
            p.setBrush(fill)
            p.drawPolygon(poly)

            # Perspective-mapped face label via quadToQuad
            xform = QTransform()
            if QTransform.quadToQuad(src_quad, poly, xform):
                p.save()
                p.setTransform(xform, combine=True)
                p.setPen(txt_col)
                p.drawText(QRectF(0.0, 0.0, 40.0, 40.0), Qt.AlignmentFlag.AlignCenter, lbl)
                p.restore()
            else:
                center = (pts2d[0] + pts2d[1] + pts2d[2] + pts2d[3]) * 0.25
                p.setPen(txt_col)
                p.setFont(QFont("Yu Gothic UI", 9, QFont.Weight.Bold))
                p.drawText(QRectF(center.x() - 12, center.y() - 10, 24, 20), Qt.AlignmentFlag.AlignCenter, lbl)
                p.setFont(QFont("Yu Gothic UI", 16, QFont.Weight.Bold))

        # Clickable visible corners for isometric views
        self._vc_corner_pts = []
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                for sz in (-1.0, 1.0):
                    c3 = np.array([sx, sy, sz], dtype=float)
                    rc = rot @ c3
                    if rc[1] < -0.25:
                        px, py, _ = _proj(c3)
                        cid = f"corner:{int(sx)},{int(sy)},{int(sz)}"
                        c_az = float(np.rad2deg(np.arctan2(-sx, -sy)))
                        c_el = 35.264 * sz
                        self._vc_corner_pts.append((cid, QPointF(px, py), c_az, c_el))
                        if self._vc_hovered_id == cid:
                            p.setPen(QPen(QColor("#e0f2fe"), 1.2))
                            p.setBrush(QColor(56, 189, 248, 235))
                            p.drawEllipse(QPointF(px, py), 5.5, 5.5)

    def _hit_test_viewcube(self, pos: QPointF) -> Optional[tuple[str, Optional[float], Optional[float]]]:
        if self._vc_home_rect.contains(pos):
            return ("home", None, None)
        for cid, cpt, az, el in self._vc_corner_pts:
            if float(np.hypot(pos.x() - cpt.x(), pos.y() - cpt.y())) <= 9.0:
                return (cid, az, el)
        for lbl, poly, az, el in reversed(self._vc_face_polys):
            if poly.containsPoint(pos, Qt.FillRule.OddEvenFill):
                return (f"face:{lbl}", az, el)
        return None

    def _project_point_screen(self, pt: np.ndarray) -> tuple[float, float]:
        w = max(self.width(), 1)
        h = max(self.height(), 1)
        rot = self._rotation_matrix()
        rel = pt - self._center
        rp = rot @ rel
        cam_dist = (self._radius * 2.9) / max(self.zoom, 0.25)
        fov_tan = np.tan(np.deg2rad(18.0))
        # Match OpenGL rx(-90) @ rx(el) @ rz(az): depth z_eye = cam_dist + rp[1]
        z_eye = cam_dist + rp[1]
        if abs(z_eye) < 0.1:
            z_eye = 0.1
        f = (h * 0.5) / fov_tan
        sx = w * 0.5 + self.pan_x + (rp[0] / z_eye) * f
        sy = h * 0.5 + self.pan_y - (rp[2] / z_eye) * f
        return float(sx), float(sy)

    def initializeGL(self) -> None:  # noqa: N802
        if not _HAS_GL:
            return
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthFunc(GL.GL_LEQUAL)
        GL.glEnable(GL.GL_NORMALIZE)
        GL.glShadeModel(GL.GL_SMOOTH)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        GL.glEnable(GL.GL_LINE_SMOOTH)
        GL.glHint(GL.GL_LINE_SMOOTH_HINT, GL.GL_NICEST)

        # Two-point studio lighting + soft ambient (matching Fusion shaded viewport)
        GL.glEnable(GL.GL_LIGHTING)
        GL.glEnable(GL.GL_LIGHT0)
        GL.glEnable(GL.GL_LIGHT1)
        GL.glLightModeli(GL.GL_LIGHT_MODEL_TWO_SIDE, GL.GL_TRUE)
        GL.glLightModelfv(GL.GL_LIGHT_MODEL_AMBIENT, (0.24, 0.26, 0.30, 1.0))

        GL.glLightfv(GL.GL_LIGHT0, GL.GL_POSITION, (0.55, 0.45, 0.90, 0.0))
        GL.glLightfv(GL.GL_LIGHT0, GL.GL_DIFFUSE, (0.95, 0.97, 1.00, 1.0))
        GL.glLightfv(GL.GL_LIGHT0, GL.GL_SPECULAR, (1.00, 1.00, 1.00, 1.0))

        GL.glLightfv(GL.GL_LIGHT1, GL.GL_POSITION, (-0.75, -0.35, 0.35, 0.0))
        GL.glLightfv(GL.GL_LIGHT1, GL.GL_DIFFUSE, (0.42, 0.46, 0.54, 1.0))
        GL.glLightfv(GL.GL_LIGHT1, GL.GL_SPECULAR, (0.35, 0.38, 0.45, 1.0))

    def resizeGL(self, w: int, h: int) -> None:  # noqa: N802
        if not _HAS_GL:
            return
        GL.glViewport(0, 0, max(w, 1), max(h, 1))
        if self._resize_hook is not None:
            self._resize_hook()

    def _get_selected_channel(self):
        if not self._selected_channel_id:
            return None
        for ch in with_transformers(self._project.channels):
            if ch.id == self._selected_channel_id and ch.enabled:
                return ch
        return None

    def _draw_gl_transform_gizmo(self) -> None:
        """Draw Fusion-style 3-axis XYZ arrows and 3-axis rotation arcs over the selected driver."""
        ch = self._get_selected_channel()
        if ch is None or not self.xray_mode or not self.gizmo_enabled:
            return
        o = np.array([ch.placement.x_mm, ch.placement.y_mm, ch.placement.z_mm], dtype=float)
        arrow_len = 6.2
        cone_len = 1.6
        arc_r = 4.6
        arc_angles = np.linspace(np.deg2rad(18.0), np.deg2rad(78.0), 16)

        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_LIGHTING)

        axes_defs = (
            ("tx", np.array([1.0, 0.0, 0.0]), (0.95, 0.25, 0.25)),
            ("ty", np.array([0.0, 1.0, 0.0]), (0.18, 0.85, 0.38)),
            ("tz", np.array([0.0, 0.0, 1.0]), (0.24, 0.56, 0.98)),
        )
        for hname, dvec, base_rgb in axes_defs:
            hot = hname in (self._active_gizmo_handle, self._hovered_gizmo_handle)
            rgb = (1.0, 0.92, 0.35) if hot else base_rgb
            shaft_r = 0.22 if hot else 0.15
            cone_r = 0.54 if hot else 0.44
            _set_material((rgb[0], rgb[1], rgb[2], 0.98), specular=(0.95, 0.95, 0.95, 1.0), shininess=80.0)
            p_mid = o + dvec * (arrow_len - cone_len)
            p_tip = o + dvec * arrow_len
            _draw_cylinder(o, p_mid, shaft_r, shaft_r, segments=12)
            _draw_cylinder(p_mid, p_tip, cone_r, 0.0, segments=16, cap1=False)

        GL.glDisable(GL.GL_LIGHTING)
        arc_defs = (
            ("rx", (0.95, 0.25, 0.25), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
            ("ry", (0.18, 0.85, 0.38), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])),
            ("rz", (0.24, 0.56, 0.98), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])),
        )
        for hname, base_rgb, u_ax, v_ax in arc_defs:
            hot = hname in (self._active_gizmo_handle, self._hovered_gizmo_handle)
            rgb = (1.0, 0.92, 0.35) if hot else base_rgb
            GL.glLineWidth(4.5 if hot else 2.8)
            GL.glColor4f(rgb[0], rgb[1], rgb[2], 0.96)
            GL.glBegin(GL.GL_LINE_STRIP)
            for t in arc_angles:
                pt = o + arc_r * (np.cos(t) * u_ax + np.sin(t) * v_ax)
                GL.glVertex3f(float(pt[0]), float(pt[1]), float(pt[2]))
            GL.glEnd()

        GL.glEnable(GL.GL_LIGHTING)
        GL.glEnable(GL.GL_DEPTH_TEST)

    def _set_perspective(self, w: int, h: int, cam_dist: float, fov_deg: float = 36.0) -> None:
        aspect = float(max(w, 1)) / float(max(h, 1))
        # Tight near/far planes eliminate depth-buffer Z-fighting on thin shell walls
        near = max(cam_dist * 0.2, 2.0)
        far = max(cam_dist * 4.5, 120.0)
        top = near * float(np.tan(np.deg2rad(fov_deg * 0.5)))
        right = top * aspect
        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glLoadIdentity()
        GL.glFrustum(-right, right, -top, top, near, far)

    def _draw_gl_grid(self, z_floor: float, is_light: bool) -> None:
        GL.glDisable(GL.GL_LIGHTING)
        half = 38.0
        step = 2.5
        vals = np.arange(-half, half + step * 0.5, step)
        ox, oy = float(self._center[0]), float(self._center[1])
        GL.glLineWidth(1.0)
        GL.glBegin(GL.GL_LINES)
        for i, v in enumerate(vals):
            if i % 4 == 0:
                GL.glColor4f(*(0.55, 0.60, 0.68, 0.65) if is_light else (0.30, 0.35, 0.44, 0.70))
            else:
                GL.glColor4f(*(0.75, 0.78, 0.84, 0.45) if is_light else (0.20, 0.24, 0.30, 0.55))
            GL.glVertex3f(ox - half, oy + float(v), z_floor)
            GL.glVertex3f(ox + half, oy + float(v), z_floor)
            GL.glVertex3f(ox + float(v), oy - half, z_floor)
            GL.glVertex3f(ox + float(v), oy + half, z_floor)
        GL.glEnd()

        # Red X and Green Y main axes
        GL.glLineWidth(1.8)
        GL.glBegin(GL.GL_LINES)
        GL.glColor4f(0.92, 0.26, 0.26, 0.9)
        GL.glVertex3f(ox - half, oy, z_floor)
        GL.glVertex3f(ox + half, oy, z_floor)
        GL.glColor4f(0.18, 0.78, 0.38, 0.9)
        GL.glVertex3f(ox, oy - half, z_floor)
        GL.glVertex3f(ox, oy + half, z_floor)
        GL.glEnd()

    def _draw_gl_keepouts(self) -> None:
        bodies = keepout_bodies(self._project)
        if not bodies:
            return
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        for kb in bodies:
            hx = kb.driver.pkg_length_mm * 0.5
            hy = kb.driver.pkg_width_mm * 0.5
            hz = kb.driver.pkg_height_mm * 0.5
            is_pcb = kb.id.endswith("pcb")
            col = (0.16, 0.72, 0.42, 0.42) if is_pcb else (0.95, 0.65, 0.14, 0.42)
            GL.glPushMatrix()
            GL.glTranslatef(float(kb.placement.x_mm), float(kb.placement.y_mm), float(kb.placement.z_mm))
            GL.glRotatef(float(kb.placement.yaw_deg), 0.0, 0.0, 1.0)
            GL.glRotatef(float(kb.placement.rot_y_deg), 0.0, 1.0, 0.0)
            GL.glRotatef(float(kb.placement.rot_x_deg), 1.0, 0.0, 0.0)
            _set_material(col, spec=0.25, shiny=24.0)
            GL.glBegin(GL.GL_QUADS)
            for nx, ny, nz, verts in (
                (0, 0, 1, ((-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz))),
                (0, 0, -1, ((-hx, hy, -hz), (hx, hy, -hz), (hx, -hy, -hz), (-hx, -hy, -hz))),
                (0, 1, 0, ((-hx, hy, hz), (hx, hy, hz), (hx, hy, -hz), (-hx, hy, -hz))),
                (0, -1, 0, ((-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz))),
                (1, 0, 0, ((hx, -hy, hz), (hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz))),
                (-1, 0, 0, ((-hx, hy, hz), (-hx, hy, -hz), (-hx, -hy, -hz), (-hx, -hy, hz))),
            ):
                GL.glNormal3f(nx, ny, nz)
                for vx, vy, vz in verts:
                    GL.glVertex3f(vx, vy, vz)
            GL.glEnd()
            GL.glPopMatrix()
        GL.glDisable(GL.GL_BLEND)

    def _draw_gl_drivers(self) -> None:
        GL.glEnable(GL.GL_LIGHTING)
        nozzle = np.asarray((self._project.shell.nozzle_exit_mm + [0.0, 0.0, 0.0])[:3], dtype=float)
        nozzle_r = max(float(self._project.shell.nozzle_inner_diameter_mm) * 0.5, 1.5)
        nozzle_dir = get_nozzle_normal(self._project)

        # Build orthonormal plane basis around nozzle exit for guaranteed non-overlapping multi-bore packing
        ref_ax = np.array([0.0, 0.0, 1.0]) if abs(nozzle_dir[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        nu = np.cross(ref_ax, nozzle_dir)
        nu /= max(float(np.linalg.norm(nu)), 1e-6)
        nv = np.cross(nozzle_dir, nu)

        row_of = {c.id: i for i, c in enumerate(self._project.channels)}
        enabled_chs = [
            (row_of[transformer_owner_id(c.id)], c) for c in with_transformers(self._project.channels) if c.enabled
        ]
        # BCD drivers couple mechanically to the shell wall — no sound-bore tube or nozzle port
        acoustic_chs = [(i, c) for i, c in enabled_chs if c.driver.driver_type != DriverType.BCD]
        bcd_chs = [(i, c) for i, c in enabled_chs if c.driver.driver_type == DriverType.BCD]

        # Group acoustic drivers by Way: 'Direct' gets individual ports, shared Ways share one merged nozzle port
        groups: list[tuple[str, list[tuple[int, object]]]] = []
        group_map: dict[str, list[tuple[int, object]]] = {}
        for item in acoustic_chs:
            _, ch = item
            mg = ch.acoustic.merge_group if ch.acoustic.merge_group else "Direct"
            if mg == "Direct":
                groups.append((f"direct:{ch.id}", [item]))
            else:
                if mg not in group_map:
                    group_map[mg] = []
                    groups.append((f"way:{mg}", group_map[mg]))
                group_map[mg].append(item)

        desired_radii: list[float] = []
        group_centers: list[np.ndarray] = []
        for _, items in groups:
            r_list = [
                float(np.clip((ch.acoustic.tubes[0].inner_diameter_mm if ch.acoustic.tubes else 1.5) * 0.5 + 0.16, 0.48, 1.25))
                for _, ch in items
            ]
            if len(r_list) == 1:
                desired_radii.append(r_list[0])
            else:
                desired_radii.append(float(np.clip(np.sqrt(sum(r * r for r in r_list)) * 0.85, 0.65, 1.35)))
            pos_mean = np.mean(
                [np.array([ch.placement.x_mm, ch.placement.y_mm, ch.placement.z_mm], dtype=float) for _, ch in items],
                axis=0,
            )
            group_centers.append(pos_mean)

        packed_ports = pack_nozzle_bores(nozzle_r * 0.88, desired_radii, wall_margin_mm=0.14, bore_gap_mm=0.14) if groups else []
        port_order = assign_non_crossing_ports(group_centers, nozzle, nozzle_dir, packed_ports) if groups else []

        ch_to_port: dict[str, tuple[float, float, float, float]] = {}
        bore_ports_draw: list[tuple[float, float, float, tuple[float, float, float]]] = []
        for (_, items), port_idx in zip(groups, port_order):
            u_off, v_off, r_port = packed_ports[port_idx]
            lead_idx, lead_ch = items[0]
            lead_sel = any(c.id in self._selected_channel_ids for _, c in items)
            lead_coll = any(c.label in self._collision_labels for _, c in items)
            lead_col = QColor("#facc15") if lead_sel else (QColor("#ef4444") if lead_coll else QColor(CHANNEL_COLORS[lead_idx % len(CHANNEL_COLORS)]))
            bore_ports_draw.append((u_off, v_off, r_port, (float(lead_col.redF()), float(lead_col.greenF()), float(lead_col.blueF()))))
            for _, ch in items:
                own_r = float(np.clip((ch.acoustic.tubes[0].inner_diameter_mm if ch.acoustic.tubes else 1.5) * 0.5 + 0.16, 0.48, 1.25))
                tube_r = min(own_r, r_port) * (0.72 if len(items) > 1 else 0.96)
                ch_to_port[ch.id] = (u_off, v_off, r_port, tube_r)

        tube_specs: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, tuple[float, float, float], tuple[np.ndarray, np.ndarray], str]] = []
        all_boxes = [_driver_aabb(ch) for _, ch in enabled_chs]
        ch_id_to_box_idx = {ch.id: li for li, (_, ch) in enumerate(enabled_chs)}

        # Precompute mean center per adjacent cluster so bonded members render strictly parallel
        adj_members: dict[str, list[np.ndarray]] = {}
        for _, ch in enabled_chs:
            ag = ch.placement.adjacent_group
            if ag:
                adj_members.setdefault(ag, []).append(
                    np.array([ch.placement.x_mm, ch.placement.y_mm, ch.placement.z_mm], dtype=float)
                )
        adj_centers: dict[str, np.ndarray] = {
            ag: np.mean(pts, axis=0) for ag, pts in adj_members.items() if len(pts) >= 2
        }

        # Pass 1a: draw BCD drivers (mechanical wall coupling, zero acoustic tube/port)
        bcd_wave_items: list[tuple[object, tuple[float, float, float]]] = []
        for idx, ch in bcd_chs:
            is_coll = ch.label in self._collision_labels
            is_sel = (ch.id in self._selected_channel_ids) or (ch.id == self._selected_channel_id)
            col = QColor("#facc15") if is_sel else (QColor("#ef4444") if is_coll else QColor(CHANNEL_COLORS[idx % len(CHANNEL_COLORS)]))
            r, g, b = float(col.redF()), float(col.greenF()), float(col.blueF())
            ag = ch.placement.adjacent_group
            aim_pt = nozzle
            if ag in adj_centers:
                ch_pos = np.array([ch.placement.x_mm, ch.placement.y_mm, ch.placement.z_mm], dtype=float)
                aim_pt = nozzle + (ch_pos - adj_centers[ag])
            draw_realistic_driver(ch, aim_pt, (r, g, b), is_selected=is_sel, is_collision=is_coll)
            if not ch.is_transformer:
                bcd_wave_items.append((ch, (r, g, b)))

        # Pass 1b: draw all acoustic drivers and collect spout poses + world AABBs
        acoustic_ch_objs: list[object] = []
        for idx, ch in acoustic_chs:
            u_off, v_off, _r_port, tube_r = ch_to_port[ch.id]
            is_coll = ch.label in self._collision_labels
            is_sel = (ch.id in self._selected_channel_ids) or (ch.id == self._selected_channel_id)
            col = QColor("#facc15") if is_sel else (QColor("#ef4444") if is_coll else QColor(CHANNEL_COLORS[idx % len(CHANNEL_COLORS)]))
            r, g, b = float(col.redF()), float(col.greenF()), float(col.blueF())

            port_center = nozzle + u_off * nu + v_off * nv
            ag = ch.placement.adjacent_group
            aim_pt = port_center
            if ag in adj_centers:
                ch_pos = np.array([ch.placement.x_mm, ch.placement.y_mm, ch.placement.z_mm], dtype=float)
                aim_pt = port_center + (ch_pos - adj_centers[ag])
            spout_pt, spout_dir = draw_realistic_driver(
                ch, aim_pt, (r, g, b), is_selected=is_sel, is_collision=is_coll
            )
            mg = ch.acoustic.merge_group if ch.acoustic.merge_group else "Direct"
            own_box = all_boxes[ch_id_to_box_idx[ch.id]]
            tube_specs.append((spout_pt, spout_dir, port_center, tube_r, (r, g, b), own_box, mg))
            acoustic_ch_objs.append(ch)

        # Pass 2: route flexible curved sound-bore tubes around neighboring drivers (incl. BCD) & tubes
        # Cache routed centerlines so pure camera orbit/pan/zoom skips routing math completely
        cache_key = (
            tuple(round(float(v), 3) for v in nozzle),
            tuple(round(float(v), 4) for v in nozzle_dir),
            tuple(
                (
                    ch.id,
                    round(float(ch.placement.x_mm), 3),
                    round(float(ch.placement.y_mm), 3),
                    round(float(ch.placement.z_mm), 3),
                    round(float(ch.placement.rot_x_deg), 2),
                    round(float(ch.placement.rot_y_deg), 2),
                    round(float(ch.placement.yaw_deg), 2),
                    ch.acoustic.merge_group,
                    round(float(ch.acoustic.tubes[0].inner_diameter_mm if ch.acoustic.tubes else 1.5), 3),
                )
                for _, ch in enabled_chs
            ),
        )
        if cache_key != self._tube_cache_key:
            self._tube_cache_key = cache_key
            self._tube_curve_cache = {}

        routed_tubes: list[tuple[np.ndarray, float, str]] = []
        wave_items: list[tuple[object, np.ndarray, float, tuple[float, float, float]]] = []
        for list_i, (spout_pt, spout_dir, port_center, tube_r, rgb, own_box, mg) in enumerate(tube_specs):
            curve = self._tube_curve_cache.get(list_i)
            if curve is None:
                other_boxes = [box for box in all_boxes if box is not own_box]
                # Don't penalize tubes in the same merged Way from converging at the shared nozzle port
                other_tubes = [(pts, tr) for pts, tr, t_mg in routed_tubes if not (mg != "Direct" and t_mg == mg)]
                tube_start = spout_pt - 0.35 * spout_dir
                tube_end = port_center - 0.28 * nozzle_dir
                curve = route_flexible_bore_curve(
                    tube_start,
                    tube_end,
                    start_dir=spout_dir,
                    end_dir=nozzle_dir,
                    tube_r=tube_r,
                    obstacle_boxes=other_boxes,
                    obstacle_tubes=other_tubes,
                    n_pts=24,
                )
                self._tube_curve_cache[list_i] = curve
            routed_tubes.append((curve, tube_r, mg))
            wave_items.append((acoustic_ch_objs[list_i], curve, tube_r, rgb))
            draw_3d_tube(curve, tube_r, (rgb[0], rgb[1], rgb[2], 0.88), segments=14)

        # Machined multi-bore nozzle exit collar & recessed sound-bore baffle
        draw_nozzle_faceplate(nozzle, nozzle_dir, nozzle_r, bore_ports_draw)
        if self._wave_anim_enabled:
            self._draw_gl_wavefronts(wave_items, bcd_wave_items, nozzle, nozzle_dir, nozzle_r)

    def _upload_shell_vbos(self) -> None:
        """Upload static STEP shell mesh & feature edges to GPU VBOs once per mesh change."""
        if not _HAS_GL or self._vbo_failed:
            return
        self._vbo_dirty = False
        if self._mesh_vertices is None or self._mesh_normals is None or self._mesh_faces is None:
            return
        try:
            if self._vbo_verts == 0:
                bufs = GL.glGenBuffers(4)
                self._vbo_verts, self._vbo_norms, self._ebo_faces, self._vbo_edges = [int(b) for b in bufs]
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo_verts)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, self._mesh_vertices.nbytes, self._mesh_vertices, GL.GL_STATIC_DRAW)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo_norms)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, self._mesh_normals.nbytes, self._mesh_normals, GL.GL_STATIC_DRAW)
            GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self._ebo_faces)
            GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, self._mesh_faces.nbytes, self._mesh_faces, GL.GL_STATIC_DRAW)
            if self._feature_edges is not None and len(self._feature_edges) > 0:
                GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo_edges)
                GL.glBufferData(GL.GL_ARRAY_BUFFER, self._feature_edges.nbytes, self._feature_edges, GL.GL_STATIC_DRAW)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
            GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, 0)
        except Exception:
            self._vbo_failed = True
            self._vbo_verts = self._vbo_norms = self._ebo_faces = self._vbo_edges = 0
            try:
                GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
                GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, 0)
            except Exception:
                pass

    def _draw_gl_shell(self, is_light: bool) -> None:
        if self._mesh_vertices is None or self._mesh_normals is None or self._mesh_faces is None:
            return
        if self._vbo_dirty:
            self._upload_shell_vbos()

        use_vbo = (not self._vbo_failed) and (self._vbo_verts != 0) and (self._ebo_faces != 0)
        if self.section_mode:
            GL.glClipPlane(GL.GL_CLIP_PLANE0, (0.0, 1.0, 0.0, -float(self._center[1])))
            GL.glEnable(GL.GL_CLIP_PLANE0)
        GL.glEnable(GL.GL_LIGHTING)
        GL.glEnableClientState(GL.GL_VERTEX_ARRAY)
        GL.glEnableClientState(GL.GL_NORMAL_ARRAY)
        if use_vbo:
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo_verts)
            GL.glVertexPointer(3, GL.GL_FLOAT, 0, ctypes.c_void_p(0))
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo_norms)
            GL.glNormalPointer(GL.GL_FLOAT, 0, ctypes.c_void_p(0))
            GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self._ebo_faces)
            idx_ptr = ctypes.c_void_p(0)
        else:
            GL.glVertexPointer(3, GL.GL_FLOAT, 0, self._mesh_vertices)
            GL.glNormalPointer(GL.GL_FLOAT, 0, self._mesh_normals)
            idx_ptr = self._mesh_faces

        if self.xray_mode:
            GL.glDepthMask(GL.GL_FALSE)
            if is_light:
                GL.glMaterialfv(GL.GL_FRONT_AND_BACK, GL.GL_AMBIENT_AND_DIFFUSE, (0.28, 0.42, 0.58, 0.16))
            else:
                GL.glMaterialfv(GL.GL_FRONT_AND_BACK, GL.GL_AMBIENT_AND_DIFFUSE, (0.34, 0.52, 0.72, 0.18))
            GL.glMaterialfv(GL.GL_FRONT_AND_BACK, GL.GL_SPECULAR, (0.12, 0.14, 0.18, 0.15))
            GL.glMaterialf(GL.GL_FRONT_AND_BACK, GL.GL_SHININESS, 20.0)
            GL.glDrawElements(GL.GL_TRIANGLES, self._mesh_faces_count, GL.GL_UNSIGNED_INT, idx_ptr)
            GL.glDepthMask(GL.GL_TRUE)
        else:
            # Fusion-authentic glossy dark graphite shaded body
            GL.glEnable(GL.GL_POLYGON_OFFSET_FILL)
            GL.glPolygonOffset(1.0, 1.0)
            if is_light:
                GL.glMaterialfv(GL.GL_FRONT_AND_BACK, GL.GL_AMBIENT_AND_DIFFUSE, (0.38, 0.40, 0.43, 1.0))
            else:
                GL.glMaterialfv(GL.GL_FRONT_AND_BACK, GL.GL_AMBIENT_AND_DIFFUSE, (0.30, 0.31, 0.33, 1.0))
            GL.glMaterialfv(GL.GL_FRONT_AND_BACK, GL.GL_SPECULAR, (0.85, 0.87, 0.90, 1.0))
            GL.glMaterialf(GL.GL_FRONT_AND_BACK, GL.GL_SHININESS, 72.0)
            GL.glDrawElements(GL.GL_TRIANGLES, self._mesh_faces_count, GL.GL_UNSIGNED_INT, idx_ptr)
            GL.glDisable(GL.GL_POLYGON_OFFSET_FILL)

        if use_vbo:
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
            GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, 0)
        GL.glDisableClientState(GL.GL_NORMAL_ARRAY)
        GL.glDisableClientState(GL.GL_VERTEX_ARRAY)

        # Crisp B-Rep feature edges (Fusion style black seam lines)
        if self._feature_edges is not None and self._feature_edges_count > 0:
            GL.glDisable(GL.GL_LIGHTING)
            GL.glLineWidth(1.2 if not self.xray_mode else 0.8)
            if self.xray_mode:
                GL.glColor4f(*(0.15, 0.25, 0.38, 0.25) if is_light else (0.62, 0.78, 0.94, 0.22))
            else:
                GL.glColor4f(0.05, 0.06, 0.07, 0.90)
            GL.glEnableClientState(GL.GL_VERTEX_ARRAY)
            if use_vbo and self._vbo_edges != 0:
                GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo_edges)
                GL.glVertexPointer(3, GL.GL_FLOAT, 0, ctypes.c_void_p(0))
                GL.glDrawArrays(GL.GL_LINES, 0, self._feature_edges_count)
                GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
            else:
                GL.glVertexPointer(3, GL.GL_FLOAT, 0, self._feature_edges)
                GL.glDrawArrays(GL.GL_LINES, 0, self._feature_edges_count)
            GL.glDisableClientState(GL.GL_VERTEX_ARRAY)

        if self.section_mode:
            GL.glDisable(GL.GL_CLIP_PLANE0)

    def paintGL(self) -> None:  # noqa: N802
        if not _HAS_GL:
            return
        w = max(self.width(), 1)
        h = max(self.height(), 1)
        is_light = self._theme == "light"
        # Restore full OpenGL state every frame (QPainter overpaint modifies GL state)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthFunc(GL.GL_LEQUAL)
        GL.glDepthMask(GL.GL_TRUE)
        GL.glEnable(GL.GL_NORMALIZE)
        GL.glShadeModel(GL.GL_SMOOTH)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        GL.glEnable(GL.GL_LIGHTING)
        GL.glEnable(GL.GL_LIGHT0)
        GL.glEnable(GL.GL_LIGHT1)
        GL.glLightModeli(GL.GL_LIGHT_MODEL_TWO_SIDE, GL.GL_TRUE)
        GL.glLightModelfv(GL.GL_LIGHT_MODEL_AMBIENT, (0.24, 0.26, 0.30, 1.0))

        if is_light:
            GL.glClearColor(0.92, 0.93, 0.95, 1.0)
        else:
            GL.glClearColor(0.13, 0.16, 0.20, 1.0)
        GL.glClearDepth(1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)

        cam_dist = (self._radius * 2.9) / max(self.zoom, 0.25)
        self._set_perspective(w, h, cam_dist)
        GL.glMatrixMode(GL.GL_MODELVIEW)
        GL.glLoadIdentity()

        pan_scale = cam_dist / max(float(h), 1.0) * 0.65
        GL.glTranslatef(float(self.pan_x) * pan_scale, -float(self.pan_y) * pan_scale, -cam_dist)
        # Map Z-up world coordinates to OpenGL Y-up view
        GL.glRotatef(-90.0, 1.0, 0.0, 0.0)
        GL.glRotatef(float(self.elevation_deg), 1.0, 0.0, 0.0)
        GL.glRotatef(float(self.azimuth_deg), 0.0, 0.0, 1.0)
        GL.glTranslatef(-float(self._center[0]), -float(self._center[1]), -float(self._center[2]))

        b_min, _ = self._compute_bounds()
        self._draw_gl_grid(float(b_min[2]) - 1.2, is_light)

        if self.xray_mode:
            self._draw_gl_drivers()
            self._draw_gl_keepouts()
            self._draw_gl_shell(is_light)
            self._draw_gl_transform_gizmo()
        else:
            # Solid mode: render real drivers, tubes, and machined nozzle exit with true depth testing!
            self._draw_gl_shell(is_light)
            self._draw_gl_drivers()
            self._draw_gl_keepouts()
            if self.gizmo_enabled:
                self._draw_gl_transform_gizmo()
        if self.plane_pick_mode and self._hovered_plane_preview is not None:
            self._draw_gl_plane_preview()

        # Clean 2D overlay (ViewCube, XYZ gizmo, clickable driver center markers)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        self._last_screen_centers = {}
        self._gizmo_screen_handles = {}
        if self.xray_mode or self.section_mode or self.gizmo_enabled:
            for ch in with_transformers(self._project.channels):
                if not ch.enabled:
                    continue
                sx, sy = self._project_point_screen(np.array([ch.placement.x_mm, ch.placement.y_mm, ch.placement.z_mm]))
                self._last_screen_centers[ch.id] = (sx, sy)
                is_sel = (ch.id in self._selected_channel_ids) or (ch.id == self._selected_channel_id)
                p.setBrush(QColor("#facc15") if is_sel else QColor("#ffffff"))
                p.setPen(QPen(QColor("#0f172a"), 1.2))
                p.drawEllipse(QPointF(sx, sy), 4.6 if is_sel else 3.2, 4.6 if is_sel else 3.2)
                if is_sel and len(self._selected_channel_ids) <= 1:
                    p.setPen(QColor("#fde047"))
                    p.setFont(QFont("Yu Gothic UI", 8, QFont.Weight.Bold))
                    p.drawText(QPointF(sx + 8, sy - 6), f"{ch.label} ({ch.placement.x_mm:.1f}, {ch.placement.y_mm:.1f}, {ch.placement.z_mm:.1f})")

            # Multi-selection dashed gold connector and summary badge
            if len(self._selected_channel_ids) >= 2:
                sel_pts = [self._last_screen_centers[cid] for cid in self._selected_channel_ids if cid in self._last_screen_centers]
                if len(sel_pts) >= 2:
                    p.setPen(QPen(QColor("#facc15"), 1.5, Qt.PenStyle.DashLine))
                    for i in range(len(sel_pts) - 1):
                        p.drawLine(QPointF(sel_pts[i][0], sel_pts[i][1]), QPointF(sel_pts[i + 1][0], sel_pts[i + 1][1]))
                badge_txt = f"複数選択: {len(self._selected_channel_ids)} ドライバ (右クリックでWay共有/隣接)"
                pill_w = 310.0
                pill_r = QRectF(12.0, 12.0, min(pill_w, w - 24.0), 24.0)
                p.setPen(QPen(QColor("#facc15"), 1.1))
                p.setBrush(QColor(15, 23, 42, 220))
                p.drawRoundedRect(pill_r, 5, 5)
                p.setPen(QColor("#fef08a"))
                p.setFont(QFont("Yu Gothic UI", 8, QFont.Weight.Bold))
                p.drawText(pill_r, Qt.AlignmentFlag.AlignCenter, badge_txt)

            # Cache projected screen segments for the selected driver's 3-axis gizmo
            sel_ch = self._get_selected_channel()
            if sel_ch is not None and self.gizmo_enabled:
                o = np.array([sel_ch.placement.x_mm, sel_ch.placement.y_mm, sel_ch.placement.z_mm], dtype=float)
                arrow_len = 6.2
                arc_r = 4.6
                arc_angles = np.linspace(np.deg2rad(18.0), np.deg2rad(78.0), 12)
                so = self._project_point_screen(o)
                self._gizmo_screen_handles["free"] = [so]
                free_hot = self._active_gizmo_handle == "free" or self._hovered_gizmo_handle == "free"
                p.setBrush(QColor(250, 204, 21, 140) if free_hot else QColor(56, 189, 248, 80))
                p.setPen(QPen(QColor("#fde047") if free_hot else QColor("#38bdf8"), 1.6))
                p.drawRect(QRectF(so[0] - 6.0, so[1] - 6.0, 12.0, 12.0))
                p.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
                for hname, dvec, lbl_txt, lbl_col in (
                    ("tx", np.array([1.0, 0.0, 0.0]), "X", QColor("#f87171")),
                    ("ty", np.array([0.0, 1.0, 0.0]), "Y", QColor("#4ade80")),
                    ("tz", np.array([0.0, 0.0, 1.0]), "Z", QColor("#60a5fa")),
                ):
                    tip = self._project_point_screen(o + dvec * arrow_len)
                    self._gizmo_screen_handles[hname] = [so, tip]
                    hot = hname in (self._active_gizmo_handle, self._hovered_gizmo_handle)
                    p.setPen(QColor("#fde047") if hot else lbl_col)
                    p.drawText(QPointF(tip[0] + 4, tip[1] + 4), lbl_txt)
                for hname, u_ax, v_ax in (
                    ("rx", np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
                    ("ry", np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])),
                    ("rz", np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])),
                ):
                    self._gizmo_screen_handles[hname] = [
                        self._project_point_screen(o + arc_r * (np.cos(t) * u_ax + np.sin(t) * v_ax))
                        for t in arc_angles
                    ]

        # Live numeric readout pill while dragging a gizmo handle
        if self._active_gizmo_handle and self._gizmo_readout_text and self._gizmo_readout_pos is not None:
            rx_p = float(self._gizmo_readout_pos.x()) + 14.0
            ry_p = float(self._gizmo_readout_pos.y()) - 18.0
            pill = QRectF(rx_p, ry_p, max(len(self._gizmo_readout_text) * 7.5 + 16.0, 96.0), 22.0)
            p.setPen(QPen(QColor("#facc15"), 1.0))
            p.setBrush(QColor(15, 23, 42, 230))
            p.drawRoundedRect(pill, 4, 4)
            p.setPen(QColor("#fef08a"))
            p.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
            p.drawText(pill, Qt.AlignmentFlag.AlignCenter, self._gizmo_readout_text)

        # Top-center banner pill during interactive 3D plane-pick mode
        if self.plane_pick_mode:
            banner_txt = "出力平面を選択: 3Dモデルの面をクリック (Escでキャンセル)"
            pill_w = 360.0
            pill_rect = QRectF(max(w * 0.5 - pill_w * 0.5, 12.0), 12.0, min(pill_w, w - 24.0), 26.0)
            p.setPen(QPen(QColor("#22d3ee"), 1.2))
            p.setBrush(QColor(15, 23, 42, 225))
            p.drawRoundedRect(pill_rect, 6, 6)
            p.setPen(QColor("#cffafe"))
            p.setFont(QFont("Yu Gothic UI", 9, QFont.Weight.Bold))
            p.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, banner_txt)

        # Top-left HUD pill during 3D acoustic wave animation
        if self._wave_anim_enabled:
            if self._wave_anim_mode == "impulse":
                w_txt = "音波アニメ: インパルス波伝搬"
            else:
                spl_txt = ""
                if self._sim_result is not None and self._sim_result.freqs.size > 0:
                    f_arr = np.asarray(self._sim_result.freqs, dtype=float)
                    idx = int(np.argmin(np.abs(np.log10(np.maximum(f_arr, 1.0)) - np.log10(max(self._wave_anim_freq_hz, 20.0)))))
                    spl_txt = f" | Total {float(self._sim_result.total_spl_db[idx]):.1f} dB"
                w_txt = f"音波アニメ: {self._wave_anim_freq_hz:.0f} Hz{spl_txt}"
            w_rect = QRectF(12.0, 12.0, max(len(w_txt) * 8.2 + 24.0, 210.0), 26.0)
            p.setPen(QPen(QColor("#22d3ee"), 1.1))
            p.setBrush(QColor(15, 23, 42, 225))
            p.drawRoundedRect(w_rect, 6, 6)
            p.setPen(QColor("#a5f3fc"))
            p.setFont(QFont("Yu Gothic UI", 9, QFont.Weight.Bold))
            p.drawText(w_rect, Qt.AlignmentFlag.AlignCenter, w_txt)

        # Bottom-left XYZ gizmo
        rot = self._rotation_matrix()
        ox, oy = 34.0, h - 32.0
        p.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
        for vec, col, name in (
            (np.array([1.0, 0.0, 0.0]), QColor("#ef4444"), "X"),
            (np.array([0.0, 1.0, 0.0]), QColor("#22c55e"), "Y"),
            (np.array([0.0, 0.0, 1.0]), QColor("#3b82f6"), "Z"),
        ):
            rv = rot @ vec
            ex, ey = ox + float(rv[0]) * 20.0, oy - float(rv[2]) * 20.0
            p.setPen(QPen(col, 2.0))
            p.drawLine(QPointF(ox, oy), QPointF(ex, ey))
            p.drawText(QPointF(ex + 3, ey + 3), name)

        # Top-right interactive 3D ViewCube (Fusion style)
        self._draw_viewcube(p, w, is_light)
        p.end()

    def _hit_test_driver(self, pos: QPointF, radius_px: float = 18.0) -> Optional[str]:
        best_id: Optional[str] = None
        best_d2 = radius_px * radius_px
        px, py = float(pos.x()), float(pos.y())
        for ch_id, (sx, sy) in self._last_screen_centers.items():
            d2 = (px - sx) ** 2 + (py - sy) ** 2
            if d2 <= best_d2:
                best_d2 = d2
                best_id = ch_id
        return best_id

    @staticmethod
    def _dist_point_to_segment(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
        dx, dy = x2 - x1, y2 - y1
        len2 = dx * dx + dy * dy
        if len2 < 1e-6:
            return float(np.hypot(px - x1, py - y1))
        t = float(np.clip(((px - x1) * dx + (py - y1) * dy) / len2, 0.0, 1.0))
        return float(np.hypot(px - (x1 + t * dx), py - (y1 + t * dy)))

    def _hit_test_gizmo(self, pos: QPointF, threshold_px: float = 11.0) -> Optional[str]:
        if not self._gizmo_screen_handles:
            return None
        px, py = float(pos.x()), float(pos.y())
        # Check center view-plane free-move handle first
        free_pts = self._gizmo_screen_handles.get("free")
        if free_pts:
            fx, fy = free_pts[0]
            if float(np.hypot(px - fx, py - fy)) <= 9.0:
                return "free"
        best_handle: Optional[str] = None
        best_d = threshold_px
        for hname, poly in self._gizmo_screen_handles.items():
            if hname == "free":
                continue
            for i in range(len(poly) - 1):
                d = self._dist_point_to_segment(px, py, poly[i][0], poly[i][1], poly[i + 1][0], poly[i + 1][1])
                if d <= best_d:
                    best_d = d
                    best_handle = hname
        return best_handle

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        pos = event.position()
        if event.button() == Qt.MouseButton.LeftButton:
            vc_hit = self._hit_test_viewcube(pos)
            if vc_hit is not None:
                self._vc_pressing = True
                self._vc_dragged = False
                self._vc_press_pos = pos
                self._vc_hovered_id = vc_hit[0]
                self._last_pos = pos
                self._drag_button = event.button()
                self.update()
                return
            if self.plane_pick_mode and self._mesh_vertices is not None and self._mesh_faces is not None:
                ro, rd = self._screen_to_world_ray(pos)
                res = pick_mesh_plane(ro, rd, self._mesh_vertices, self._mesh_faces)
                if res is not None:
                    center_list = [round(float(v), 2) for v in res["center"]]
                    normal_list = [round(float(v), 4) for v in res["normal"]]
                    self.set_plane_pick_mode(False)
                    self.nozzle_plane_picked.emit(center_list, normal_list)
                    return
            sel_ch = self._get_selected_channel()
            if self.gizmo_enabled:
                gizmo_hit = self._hit_test_gizmo(pos)
                if gizmo_hit is not None and sel_ch is not None:
                    self._active_gizmo_handle = gizmo_hit
                    self._dragging_driver_id = sel_ch.id
                    self._gizmo_drag_start_pt = pos
                    pl = sel_ch.placement
                    self._gizmo_drag_start_vals = (
                        float(pl.x_mm), float(pl.y_mm), float(pl.z_mm),
                        float(pl.rot_x_deg), float(pl.rot_y_deg), float(pl.yaw_deg),
                    )
                    self._gizmo_readout_pos = pos
                    self._last_pos = pos
                    self._drag_button = event.button()
                    self.drag_started.emit(sel_ch.id)
                    self.update()
                    return
            hit_id = self._hit_test_driver(pos)
            if hit_id is not None:
                ctrl_held = bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
                if ctrl_held:
                    if hit_id in self._selected_channel_ids:
                        if len(self._selected_channel_ids) > 1:
                            self._selected_channel_ids.remove(hit_id)
                    else:
                        self._selected_channel_ids.append(hit_id)
                    self._selected_channel_id = self._selected_channel_ids[-1]
                    self.selection_changed.emit(list(self._selected_channel_ids))
                    self.driver_selected.emit(self._selected_channel_id)
                    self._active_gizmo_handle = None
                    self._dragging_driver_id = None
                    self._last_pos = None
                    self._drag_button = None
                    self.update()
                    return
                self._selected_channel_ids = [hit_id]
                self._selected_channel_id = hit_id
                self.selection_changed.emit(list(self._selected_channel_ids))
                self.driver_selected.emit(hit_id)
                if self.gizmo_enabled:
                    ch = next((c for c in with_transformers(self._project.channels) if c.id == hit_id), None)
                    self._active_gizmo_handle = "free"
                    self._dragging_driver_id = hit_id
                    self._gizmo_drag_start_pt = pos
                    if ch is not None:
                        pl = ch.placement
                        self._gizmo_drag_start_vals = (
                            float(pl.x_mm), float(pl.y_mm), float(pl.z_mm),
                            float(pl.rot_x_deg), float(pl.rot_y_deg), float(pl.yaw_deg),
                        )
                    self._gizmo_readout_pos = pos
                    self._last_pos = pos
                    self._drag_button = event.button()
                    self.drag_started.emit(hit_id)
                else:
                    self._active_gizmo_handle = None
                    self._dragging_driver_id = None
                    self._last_pos = None
                    self._drag_button = None
                self.update()
                return
        elif event.button() == Qt.MouseButton.RightButton:
            self._right_press_pos = pos
            self._right_dragged = False
        self._active_gizmo_handle = None
        self._dragging_driver_id = None
        self._last_pos = pos
        self._drag_button = event.button()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        pos = event.position()
        if self._last_pos is None:
            vc_hit = self._hit_test_viewcube(pos)
            vc_id = vc_hit[0] if vc_hit is not None else None
            if self.plane_pick_mode and vc_id is None and self._mesh_vertices is not None and self._mesh_faces is not None:
                now = time.monotonic()
                if now - self._last_plane_hover_ts >= 0.045:
                    self._last_plane_hover_ts = now
                    ro, rd = self._screen_to_world_ray(pos)
                    res = pick_mesh_plane(ro, rd, self._mesh_vertices, self._mesh_faces)
                    self._hovered_plane_preview = res
                    self.setCursor(Qt.CursorShape.CrossCursor)
                    self.update()
                return
            hov = None if (vc_id is not None or not self.gizmo_enabled) else self._hit_test_gizmo(pos)
            if vc_id != self._vc_hovered_id or hov != self._hovered_gizmo_handle:
                self._vc_hovered_id = vc_id
                self._hovered_gizmo_handle = hov
                self.setCursor(
                    Qt.CursorShape.PointingHandCursor
                    if (vc_id is not None or hov is not None)
                    else Qt.CursorShape.ArrowCursor
                )
                self.update()
            return
        delta = pos - self._last_pos
        self._last_pos = pos

        if self._vc_pressing and self._drag_button == Qt.MouseButton.LeftButton:
            if self._vc_press_pos is not None:
                dist = float(np.hypot(pos.x() - self._vc_press_pos.x(), pos.y() - self._vc_press_pos.y()))
                if dist > 4.0:
                    self._vc_dragged = True
            if self._vc_dragged:
                self.azimuth_deg = (self.azimuth_deg + delta.x() * 0.7) % 360.0
                self.elevation_deg = float(np.clip(self.elevation_deg + delta.y() * 0.7, -89.0, 89.0))
                self.update()
            return

        if self._dragging_driver_id is not None and self._drag_button == Qt.MouseButton.LeftButton:
            ch = next((c for c in with_transformers(self._project.channels) if c.id == self._dragging_driver_id), None)
            if ch is None:
                return
            handle = self._active_gizmo_handle
            if handle in ("tx", "ty", "tz") and self._gizmo_drag_start_pt is not None and self._gizmo_drag_start_vals is not None:
                axis_idx = {"tx": 0, "ty": 1, "tz": 2}[handle]
                dvec = np.zeros(3, dtype=float)
                dvec[axis_idx] = 1.0
                sx0, sy0, sz0 = self._gizmo_drag_start_vals[:3]
                p0_world = np.array([sx0, sy0, sz0], dtype=float)
                p0_s = np.array(self._project_point_screen(p0_world), dtype=float)
                p1_s = np.array(self._project_point_screen(p0_world + dvec), dtype=float)
                axis_px = p1_s - p0_s
                len2 = float(np.dot(axis_px, axis_px))
                # Guard against extreme foreshortening when axis points toward camera
                if len2 < 16.0:
                    return
                delta_total = np.array([float(pos.x() - self._gizmo_drag_start_pt.x()), float(pos.y() - self._gizmo_drag_start_pt.y())])
                mm_delta = float(np.dot(delta_total, axis_px)) / len2
                new_val = round(self._gizmo_drag_start_vals[axis_idx] + mm_delta, 2)
                if axis_idx == 0:
                    ch.placement.x_mm = new_val
                    self._gizmo_readout_text = f"X: {new_val:.2f} mm (Δ{mm_delta:+.2f})"
                elif axis_idx == 1:
                    ch.placement.y_mm = new_val
                    self._gizmo_readout_text = f"Y: {new_val:.2f} mm (Δ{mm_delta:+.2f})"
                else:
                    ch.placement.z_mm = new_val
                    self._gizmo_readout_text = f"Z: {new_val:.2f} mm (Δ{mm_delta:+.2f})"
                self._gizmo_readout_pos = pos
                self.driver_moved.emit(ch.id)
                self.update()
                return

            if handle in ("rx", "ry", "rz") and self._gizmo_drag_start_pt is not None and self._gizmo_drag_start_vals is not None:
                poly = self._gizmo_screen_handles.get(handle) or []
                if len(poly) >= 2:
                    mid = len(poly) // 2
                    t_vec = np.array([poly[mid][0] - poly[mid - 1][0], poly[mid][1] - poly[mid - 1][1]], dtype=float)
                    t_len = max(float(np.linalg.norm(t_vec)), 1e-3)
                    t_unit = t_vec / t_len
                else:
                    t_unit = np.array([1.0, 0.0], dtype=float)
                delta_total = np.array([float(pos.x() - self._gizmo_drag_start_pt.x()), float(pos.y() - self._gizmo_drag_start_pt.y())])
                deg_delta = round(float(np.dot(delta_total, t_unit)) * 0.75, 1)
                idx_map = {"rx": (3, "rot_x_deg", "Rx"), "ry": (4, "rot_y_deg", "Ry"), "rz": (5, "yaw_deg", "Rz")}
                v_idx, attr, lbl = idx_map[handle]
                raw_deg = self._gizmo_drag_start_vals[v_idx] + deg_delta
                wrapped = ((raw_deg + 180.0) % 360.0) - 180.0
                setattr(ch.placement, attr, round(wrapped, 1))
                self._gizmo_readout_text = f"{lbl}: {wrapped:+.1f}° (Δ{deg_delta:+.1f}°)"
                self._gizmo_readout_pos = pos
                self.driver_moved.emit(ch.id)
                self.update()
                return

            # Exact 1:1 perspective view-plane free drag (follows current viewpoint with zero drift)
            rot = self._rotation_matrix()
            if self._gizmo_drag_start_pt is not None and self._gizmo_drag_start_vals is not None:
                p0 = np.array(self._gizmo_drag_start_vals[:3], dtype=float)
                rp = rot @ (p0 - self._center)
                cam_dist = (self._radius * 2.9) / max(self.zoom, 0.25)
                z_eye = max(cam_dist + float(rp[1]), 0.1)
                f = (max(float(self.height()), 1.0) * 0.5) / float(np.tan(np.deg2rad(18.0)))
                mm_per_px = z_eye / max(f, 1.0)
                dx_px = float(pos.x() - self._gizmo_drag_start_pt.x())
                dy_px = float(pos.y() - self._gizmo_drag_start_pt.y())
                cam_right = rot.T @ np.array([1.0, 0.0, 0.0])
                cam_up = rot.T @ np.array([0.0, 0.0, 1.0])
                p_new = p0 + (dx_px * mm_per_px) * cam_right + (-dy_px * mm_per_px) * cam_up
                ch.placement.x_mm = round(float(p_new[0]), 2)
                ch.placement.y_mm = round(float(p_new[1]), 2)
                ch.placement.z_mm = round(float(p_new[2]), 2)
                self._gizmo_readout_text = f"視点平面: ({ch.placement.x_mm:.1f}, {ch.placement.y_mm:.1f}, {ch.placement.z_mm:.1f}) mm"
                self._gizmo_readout_pos = pos
            else:
                cam_dist = (self._radius * 2.9) / max(self.zoom, 0.25)
                f = (max(float(self.height()), 1.0) * 0.5) / float(np.tan(np.deg2rad(18.0)))
                mm_per_px = cam_dist / max(f, 1.0)
                world_delta = (float(delta.x()) * mm_per_px) * (rot.T @ np.array([1.0, 0.0, 0.0])) + (-float(delta.y()) * mm_per_px) * (rot.T @ np.array([0.0, 0.0, 1.0]))
                ch.placement.x_mm = round(ch.placement.x_mm + float(world_delta[0]), 2)
                ch.placement.y_mm = round(ch.placement.y_mm + float(world_delta[1]), 2)
                ch.placement.z_mm = round(ch.placement.z_mm + float(world_delta[2]), 2)
            self.driver_moved.emit(ch.id)
            self.update()
            return

        if self._drag_button == Qt.MouseButton.LeftButton:
            self.azimuth_deg = (self.azimuth_deg + delta.x() * 0.6) % 360.0
            self.elevation_deg = float(np.clip(self.elevation_deg + delta.y() * 0.6, -89.0, 89.0))
            self.update()
        elif self._drag_button in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            if self._drag_button == Qt.MouseButton.RightButton and self._right_press_pos is not None:
                if float(np.hypot(pos.x() - self._right_press_pos.x(), pos.y() - self._right_press_pos.y())) > 4.0:
                    self._right_dragged = True
            self.pan_x += delta.x()
            self.pan_y += delta.y()
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._vc_pressing:
            was_dragged = self._vc_dragged
            self._vc_pressing = False
            self._vc_dragged = False
            self._vc_press_pos = None
            if not was_dragged:
                vc_hit = self._hit_test_viewcube(event.position())
                if vc_hit is not None:
                    _, az, el = vc_hit
                    if az is None or el is None:
                        self.fit_view()
                    else:
                        self.set_view(az, el)
        elif event.button() == Qt.MouseButton.RightButton and not self._right_dragged:
            hit_id = self._hit_test_driver(event.position())
            if hit_id is not None:
                if hit_id not in self._selected_channel_ids:
                    self._selected_channel_ids = [hit_id]
                    self._selected_channel_id = hit_id
                    self.selection_changed.emit(list(self._selected_channel_ids))
                    self.driver_selected.emit(hit_id)
            self.context_menu_requested.emit(event.globalPosition().toPoint(), hit_id or self._selected_channel_id)
        self._right_press_pos = None
        self._right_dragged = False
        self._last_pos = None
        self._drag_button = None
        self._dragging_driver_id = None
        self._active_gizmo_handle = None
        self._gizmo_drag_start_pt = None
        self._gizmo_drag_start_vals = None
        self._gizmo_readout_text = ""
        self._gizmo_readout_pos = None
        self.update()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self.fit_view()

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        step = event.angleDelta().y()
        factor = 1.12 if step > 0 else (1.0 / 1.12)
        self.zoom = float(np.clip(self.zoom * factor, 0.35, 5.0))
        self.update()
