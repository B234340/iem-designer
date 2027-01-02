"""3D Shell template inspector, 3-view orthographic projection, packing, and Fusion script export."""

from typing import Optional

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from iem_designer.engine.io_measurements import load_cad_template_summary
from iem_designer.engine.layout import (
    audit_driver_layout,
    auto_pack_drivers,
    auto_pack_drivers_checked,
    estimate_internal_cavity_volume_mm3,
    export_fusion360_script,
    export_layout_guide_stl,
)
from iem_designer.models import IEMProject, TubeSegment, transformer_owner_id, with_transformers

from .collapsible import CollapsibleSection, make_guide_banner
from .plot_panel import CHANNEL_COLORS
from .workers import FunctionWorker, shutdown_worker


class ShellPanel(QWidget):
    """Inspector for STEP/STL shell metadata, 3-view ortho, packing, and CAD exports."""

    nozzle_applied = Signal()
    pick_plane_requested = Signal()

    def __init__(self, project: IEMProject, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._project = project
        self._shell_summary: Optional[dict] = None
        self._updating = False
        self._worker: Optional[FunctionWorker] = None
        self.view_3d = None  # Main interactive 3D viewport lives in center canvas

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        layout = QVBoxLayout(inner)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addWidget(
            make_guide_banner("中央3D画面のドライバ丸点をドラッグして配置できます。下のボタンで自動配置やFusion出力ができます。")
        )

        # CAD template loader
        cad_group = QGroupBox("シェルテンプレート (STEP / STL)")
        cad_layout = QVBoxLayout(cad_group)

        self.btn_load_cad = QPushButton("CAD シェル読込 (.step / .stl)...")
        self.btn_load_cad.clicked.connect(self._load_cad)
        cad_layout.addWidget(self.btn_load_cad)

        self.lbl_info = QLabel("シェル未読込")
        self.lbl_info.setWordWrap(True)
        cad_layout.addWidget(self.lbl_info)

        # Compact 3-view orthographic projection inside collapsible section to reduce clutter
        ortho_wrap = QWidget()
        ortho_lay = QVBoxLayout(ortho_wrap)
        ortho_lay.setContentsMargins(0, 0, 0, 0)
        self.view_widget = pg.GraphicsLayoutWidget()
        self.view_widget.setMinimumHeight(200)
        self.view_widget.setMaximumHeight(230)
        self.plot_xy = self.view_widget.addPlot(row=0, col=0, title="XY (上面)")
        self.plot_xz = self.view_widget.addPlot(row=0, col=1, title="XZ (正面)")
        self.plot_yz = self.view_widget.addPlot(row=1, col=0, colspan=2, title="YZ (側面)")
        for p in (self.plot_xy, self.plot_xz, self.plot_yz):
            p.setAspectLocked(True)
            p.showGrid(x=True, y=True, alpha=0.2)
        _shell_brush = pg.mkBrush(100, 116, 139, 95)
        self._shell_scatter_xy = pg.ScatterPlotItem(pen=None, symbol="o", size=2, brush=_shell_brush, pxMode=True)
        self._shell_scatter_xz = pg.ScatterPlotItem(pen=None, symbol="o", size=2, brush=_shell_brush, pxMode=True)
        self._shell_scatter_yz = pg.ScatterPlotItem(pen=None, symbol="o", size=2, brush=_shell_brush, pxMode=True)
        self.plot_xy.addItem(self._shell_scatter_xy)
        self.plot_xz.addItem(self._shell_scatter_xz)
        self.plot_yz.addItem(self._shell_scatter_yz)
        self._plotted_shell_id: Optional[tuple] = None
        self._drv_box_items: list[tuple] = []
        self._drv_route_items: list[tuple] = []
        ortho_lay.addWidget(self.view_widget)
        cad_layout.addWidget(CollapsibleSection("3面図 (XY / XZ / YZ) を表示", ortho_wrap, collapsed=True))
        layout.addWidget(cad_group)

        # Driver 3D placement group
        plc_group = QGroupBox("ドライバ座標 & 干渉チェック")
        plc_form = QFormLayout(plc_group)

        self.combo_ch = QComboBox()
        self.combo_ch.currentIndexChanged.connect(self._load_selected_placement)
        plc_form.addRow("対象:", self.combo_ch)

        self.spin_x = self._coord_spin()
        self.spin_y = self._coord_spin()
        self.spin_z = self._coord_spin()
        xyz_row = QHBoxLayout()
        xyz_row.addWidget(self.spin_x)
        xyz_row.addWidget(self.spin_y)
        xyz_row.addWidget(self.spin_z)
        plc_form.addRow("中心 XYZ:", xyz_row)

        self.spin_rx = self._rot_spin()
        self.spin_ry = self._rot_spin()
        self.spin_rz = self._rot_spin()
        rxyz_row = QHBoxLayout()
        rxyz_row.addWidget(self.spin_rx)
        rxyz_row.addWidget(self.spin_ry)
        rxyz_row.addWidget(self.spin_rz)
        plc_form.addRow("回転 Rx/Ry/Rz (°):", rxyz_row)

        self.spin_nx = self._coord_spin()
        self.spin_ny = self._coord_spin()
        self.spin_nz = self._coord_spin()
        nxyz_row = QHBoxLayout()
        nxyz_row.addWidget(self.spin_nx)
        nxyz_row.addWidget(self.spin_ny)
        nxyz_row.addWidget(self.spin_nz)
        plc_form.addRow("ノズル出口:", nxyz_row)

        self.btn_pick_plane = QPushButton("3Dモデルから出力面を選択...")
        self.btn_pick_plane.setToolTip("3Dビューポート上の平面をクリックして、音導管の出力位置と法線方向を一致させます (P)")
        self.btn_pick_plane.clicked.connect(self.pick_plane_requested.emit)
        plc_form.addRow("", self.btn_pick_plane)

        self.lbl_nozzle_normal = QLabel("法線: (-0.196, 0.001, 0.981)")
        self.lbl_nozzle_normal.setStyleSheet("color: #94a3b8; font-size: 11px;")
        plc_form.addRow("", self.lbl_nozzle_normal)

        self.lbl_audit = QLabel("監査待機中")
        self.lbl_audit.setWordWrap(True)
        plc_form.addRow(self.lbl_audit)
        layout.addWidget(plc_group)

        # Nozzle dimensions & CAD actions (2-column grid for zero clipping)
        nozzle_group = QGroupBox("ノズル & Fusion 連携")
        nozzle_form = QFormLayout(nozzle_group)

        self.spin_nozzle_len = QDoubleSpinBox()
        self.spin_nozzle_len.setRange(1.0, 25.0)
        self.spin_nozzle_len.setSingleStep(0.5)
        self.spin_nozzle_len.setDecimals(1)
        self.spin_nozzle_len.setSuffix(" mm")
        self.spin_nozzle_len.valueChanged.connect(self._update_shell_model)

        self.spin_nozzle_id = QDoubleSpinBox()
        self.spin_nozzle_id.setRange(0.5, 6.0)
        self.spin_nozzle_id.setSingleStep(0.05)
        self.spin_nozzle_id.setDecimals(2)
        self.spin_nozzle_id.setSuffix(" mm")
        self.spin_nozzle_id.valueChanged.connect(self._update_shell_model)

        nozzle_form.addRow("ノズル長:", self.spin_nozzle_len)
        nozzle_form.addRow("ノズル内径:", self.spin_nozzle_id)

        act_grid = QGridLayout()
        self.btn_auto_pack = QPushButton("重ならないよう自動配置")
        self.btn_auto_pack.setToolTip("シェル内部の空きスペースにドライバ同士が干渉しないよう自動で並べます")
        self.btn_sync_bores = QPushButton("3D距離を音道長へ反映")
        self.btn_sync_bores.setToolTip("3Dの曲線音道長を計算し、音響シミュレーションの音道長に反映します")
        self.btn_sync_vol = QPushButton("空き容積をベントへ反映")
        self.btn_sync_vol.setToolTip("推定内部体積を全チャンネルのヘルムホルツ共鳴体積に反映します")
        self.btn_export_stl = QPushButton("3Dガイド STL 出力...")
        self.btn_export_stl.setToolTip("ドライバと曲線音道の形状をFusion確認用STLとして保存します")
        self.btn_fusion_py = QPushButton("Fusion 自動生成スクリプト (.py)...")
        self.btn_fusion_py.setToolTip("Fusion 360で曲線音道パイプを自動作成するPythonスクリプトを保存します")
        self.btn_auto_pack.clicked.connect(self._auto_pack)
        self.btn_sync_bores.clicked.connect(self._sync_computed_bores)
        self.btn_sync_vol.clicked.connect(self._sync_cavity_volume)
        self.btn_export_stl.clicked.connect(self._export_guide_stl)
        self.btn_fusion_py.clicked.connect(self._export_fusion_script)

        act_grid.addWidget(self.btn_auto_pack, 0, 0)
        act_grid.addWidget(self.btn_sync_bores, 0, 1)
        act_grid.addWidget(self.btn_sync_vol, 1, 0)
        act_grid.addWidget(self.btn_export_stl, 1, 1)
        act_grid.addWidget(self.btn_fusion_py, 2, 0, 1, 2)
        nozzle_form.addRow(act_grid)
        layout.addWidget(nozzle_group)

        # Internal hardware keep-outs (Crossover PCB / 2-Pin or MMCX socket)
        ko_group = QGroupBox("内部ハードウェア Keep-out (PCB / ソケット)")
        ko_form = QFormLayout(ko_group)
        self.chk_ko_pcb = QCheckBox("クロスオーバー PCB を確保 (7.0×5.0×1.8 mm)")
        self.chk_ko_socket = QCheckBox("コネクタソケットを確保")
        self.combo_ko_socket_type = QComboBox()
        self.combo_ko_socket_type.addItem("2-Pin 0.78mm (5.2×3.8×3.2 mm)", "2pin_078")
        self.combo_ko_socket_type.addItem("MMCX (4.6×4.6×3.8 mm)", "mmcx")
        for w in (self.chk_ko_pcb, self.chk_ko_socket):
            w.stateChanged.connect(self._on_keepouts_edited)
        self.combo_ko_socket_type.currentIndexChanged.connect(self._on_keepouts_edited)
        ko_form.addRow(self.chk_ko_pcb)
        ko_form.addRow(self.chk_ko_socket)
        ko_form.addRow("ソケット種別:", self.combo_ko_socket_type)
        layout.addWidget(ko_group)

        layout.addStretch(1)
        scroll.setWidget(inner)
        outer.addWidget(scroll)
        self.set_project(project)

    def _coord_spin(self) -> QDoubleSpinBox:
        sb = QDoubleSpinBox()
        sb.setRange(-40.0, 40.0)
        sb.setSingleStep(0.5)
        sb.setDecimals(1)
        sb.setSuffix("")
        sb.valueChanged.connect(self._on_placement_edited)
        return sb

    def _rot_spin(self) -> QDoubleSpinBox:
        sb = QDoubleSpinBox()
        sb.setRange(-180.0, 180.0)
        sb.setSingleStep(1.0)
        sb.setDecimals(1)
        sb.setWrapping(True)
        sb.valueChanged.connect(self._on_placement_edited)
        return sb

    def set_project(self, project: IEMProject) -> None:
        self._project = project
        self._updating = True
        self.spin_nozzle_len.setValue(project.shell.nozzle_length_mm)
        self.spin_nozzle_id.setValue(project.shell.nozzle_inner_diameter_mm)
        nx, ny, nz = (project.shell.nozzle_exit_mm + [0.0, 0.0, 0.0])[:3]
        self.spin_nx.setValue(nx)
        self.spin_ny.setValue(ny)
        self.spin_nz.setValue(nz)
        self._update_nozzle_normal_label()
        ko = project.hardware_keepouts
        self.chk_ko_pcb.setChecked(ko.pcb.enabled)
        self.chk_ko_socket.setChecked(ko.socket.enabled)
        s_idx = self.combo_ko_socket_type.findData(ko.socket_type)
        if s_idx >= 0:
            self.combo_ko_socket_type.setCurrentIndex(s_idx)

        self.combo_ch.clear()
        for ch in with_transformers(project.channels):
            self.combo_ch.addItem(ch.label, ch.id)
        self._updating = False

        self._load_selected_placement(0)

        if project.shell.source_path:
            try:
                self._shell_summary = load_cad_template_summary(project.shell.source_path)
            except Exception as exc:
                self._shell_summary = None
                self.lbl_info.setText(f"読込失敗: {project.shell.source_path}\n{exc}")
        else:
            self._shell_summary = None
            self.lbl_info.setText("シェル未読込")
        self._refresh_views_and_audit()

    def refresh_layout_only(self, audit=None) -> None:
        """Refresh driver combo labels, ortho overlay, and audit without re-parsing STEP/STL."""
        prev_idx = self.combo_ch.currentIndex()
        self._updating = True
        self.combo_ch.clear()
        bodies = with_transformers(self._project.channels)
        for ch in bodies:
            self.combo_ch.addItem(ch.label, ch.id)
        if bodies:
            idx = min(max(prev_idx, 0), len(bodies) - 1)
            self.combo_ch.setCurrentIndex(idx)
        self._updating = False
        self._load_selected_placement(self.combo_ch.currentIndex())
        self._update_nozzle_normal_label()
        self._refresh_views_and_audit(audit=audit)

    def _update_nozzle_normal_label(self) -> None:
        raw = getattr(self._project.shell, "nozzle_normal_mm", None) or [-0.196, 0.0008, 0.9806]
        nnx, nny, nnz = (list(raw) + [0.0, 0.0, 1.0])[:3]
        self.lbl_nozzle_normal.setText(f"法線: ({nnx:+.3f}, {nny:+.3f}, {nnz:+.3f})")

    def _load_selected_placement(self, row: int) -> None:
        bodies = with_transformers(self._project.channels)
        if not (0 <= row < len(bodies)):
            return
        self._updating = True
        pl = bodies[row].placement
        self.spin_x.setValue(pl.x_mm)
        self.spin_y.setValue(pl.y_mm)
        self.spin_z.setValue(pl.z_mm)
        self.spin_rx.setValue(pl.rot_x_deg)
        self.spin_ry.setValue(pl.rot_y_deg)
        self.spin_rz.setValue(pl.yaw_deg)
        self._updating = False

    def _on_placement_edited(self) -> None:
        if self._updating:
            return
        row = self.combo_ch.currentIndex()
        bodies = with_transformers(self._project.channels)
        if 0 <= row < len(bodies):
            pl = bodies[row].placement
            pl.x_mm = float(self.spin_x.value())
            pl.y_mm = float(self.spin_y.value())
            pl.z_mm = float(self.spin_z.value())
            pl.rot_x_deg = float(self.spin_rx.value())
            pl.rot_y_deg = float(self.spin_ry.value())
            pl.yaw_deg = float(self.spin_rz.value())
        self._project.shell.nozzle_exit_mm = [
            float(self.spin_nx.value()),
            float(self.spin_ny.value()),
            float(self.spin_nz.value()),
        ]
        self._refresh_views_and_audit()
        self.nozzle_applied.emit()

    def _update_shell_model(self) -> None:
        if self._updating:
            return
        self._project.shell.nozzle_length_mm = float(self.spin_nozzle_len.value())
        self._project.shell.nozzle_inner_diameter_mm = float(self.spin_nozzle_id.value())

    def load_cad_file(self, path: str) -> bool:
        try:
            summary = load_cad_template_summary(path)
        except Exception:
            return False
        self._project.shell.source_path = path
        self._shell_summary = summary
        if summary.get("suggested_nozzle_id_mm") is not None:
            self.spin_nozzle_id.setValue(float(summary["suggested_nozzle_id_mm"]))
        self._refresh_views_and_audit()
        return True

    def _load_cad(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Fusion Exported CAD Shell",
            "",
            "CAD Shell Files (*.step *.stp *.stl);;STEP Files (*.step *.stp);;STL Files (*.stl);;All Files (*.*)",
        )
        if not path:
            return
        if not self.load_cad_file(path):
            QMessageBox.warning(self, "読込失敗", "STEP / STL ファイルを解析できませんでした。")

    def _refresh_views_and_audit(self, audit=None) -> None:
        shell_id = (
            (self._shell_summary.get("path"), self._shell_summary.get("triangle_count"))
            if self._shell_summary is not None
            else None
        )
        if shell_id != self._plotted_shell_id:
            self._plotted_shell_id = shell_id
            if self._shell_summary is not None:
                s = self._shell_summary
                dx, dy, dz = s["dimensions_mm"]
                if s["format"] == "step":
                    solids = ", ".join(s.get("solid_names") or []) or "(unnamed)"
                    id_txt = (
                        f"{s['suggested_nozzle_id_mm']:.2f} mm"
                        if s.get("suggested_nozzle_id_mm") is not None
                        else "n/a"
                    )
                    self.lbl_info.setText(
                        f"STEP | {solids}\n"
                        f"外形: {dx:.1f} × {dy:.1f} × {dz:.1f} mm | 検出ノズル内径: {id_txt}"
                    )
                else:
                    self.lbl_info.setText(
                        f"{s['format'].upper()} | {s['triangle_count']:,} tris | "
                        f"{dx:.1f} × {dy:.1f} × {dz:.1f} mm"
                    )

                pts: np.ndarray = s["sample_points"]
                step = max(len(pts) // 1200, 1)
                pts_d = pts[::step]
                self._shell_scatter_xy.setData(pts_d[:, 0], pts_d[:, 1])
                self._shell_scatter_xz.setData(pts_d[:, 0], pts_d[:, 2])
                self._shell_scatter_yz.setData(pts_d[:, 1], pts_d[:, 2])
            else:
                self._shell_scatter_xy.setData([], [])
                self._shell_scatter_xz.setData([], [])
                self._shell_scatter_yz.setData([], [])

        nx, ny, nz = (self._project.shell.nozzle_exit_mm + [0.0, 0.0, 0.0])[:3]
        active_idx = 0
        row_of = {ch.id: i for i, ch in enumerate(self._project.channels)}
        for ch in with_transformers(self._project.channels):
            if not ch.enabled:
                continue
            color = CHANNEL_COLORS[row_of[transformer_owner_id(ch.id)] % len(CHANNEL_COLORS)]
            pen = pg.mkPen(color, width=1.6)
            route_pen = pg.mkPen(color, width=1.0)
            cx, cy, cz = ch.placement.x_mm, ch.placement.y_mm, ch.placement.z_mm
            hx, hy, hz = ch.driver.pkg_length_mm * 0.5, ch.driver.pkg_width_mm * 0.5, ch.driver.pkg_height_mm * 0.5

            if active_idx >= len(self._drv_box_items):
                self._drv_box_items.append((
                    self.plot_xy.plot(pen=pen),
                    self.plot_xz.plot(pen=pen),
                    self.plot_yz.plot(pen=pen),
                ))
                self._drv_route_items.append((
                    self.plot_xy.plot(pen=route_pen),
                    self.plot_xz.plot(pen=route_pen),
                    self.plot_yz.plot(pen=route_pen),
                ))
            bxy, bxz, byz = self._drv_box_items[active_idx]
            rxy, rxz, ryz = self._drv_route_items[active_idx]
            bxy.setPen(pen); bxz.setPen(pen); byz.setPen(pen)
            rxy.setPen(route_pen); rxz.setPen(route_pen); ryz.setPen(route_pen)
            bxy.setData([cx - hx, cx + hx, cx + hx, cx - hx, cx - hx], [cy - hy, cy - hy, cy + hy, cy + hy, cy - hy])
            bxz.setData([cx - hx, cx + hx, cx + hx, cx - hx, cx - hx], [cz - hz, cz - hz, cz + hz, cz + hz, cz - hz])
            byz.setData([cy - hy, cy + hy, cy + hy, cy - hy, cy - hy], [cz - hz, cz - hz, cz + hz, cz + hz, cz - hz])
            rxy.setData([cx, nx], [cy, ny])
            rxz.setData([cx, nx], [cz, nz])
            ryz.setData([cy, ny], [cz, nz])
            for it in (bxy, bxz, byz, rxy, rxz, ryz):
                it.show()
            if ch.is_transformer:  # no sound path to the nozzle
                for it in (rxy, rxz, ryz):
                    it.hide()
            active_idx += 1

        for k in range(active_idx, len(self._drv_box_items)):
            for it in (*self._drv_box_items[k], *self._drv_route_items[k]):
                it.hide()

        if audit is None:
            audit = audit_driver_layout(self._project, self._shell_summary)
        lines = ["状態: OK (干渉なし)"] if not audit.warnings else list(audit.warnings)
        for ch in self._project.channels:
            if ch.id in audit.channel_bore_lengths_mm:
                lines.append(f"  • {ch.label} 音道 ≈ {audit.channel_bore_lengths_mm[ch.id]:.1f} mm")
        self.lbl_audit.setText("\n".join(lines))

    def _sync_computed_bores(self) -> None:
        audit = audit_driver_layout(self._project, self._shell_summary)
        inner_d = float(self.spin_nozzle_id.value())
        for ch in self._project.channels:
            if ch.id in audit.channel_bore_lengths_mm:
                bore_len = audit.channel_bore_lengths_mm[ch.id]
                ch_id = ch.acoustic.tubes[0].inner_diameter_mm if ch.acoustic.tubes else min(inner_d, 2.0)
                ch.acoustic.tubes = [TubeSegment(length_mm=bore_len, inner_diameter_mm=ch_id)]
        self.nozzle_applied.emit()

    def _on_keepouts_edited(self) -> None:
        if self._updating:
            return
        ko = self._project.hardware_keepouts
        ko.pcb.enabled = self.chk_ko_pcb.isChecked()
        ko.socket.enabled = self.chk_ko_socket.isChecked()
        s_type = str(self.combo_ko_socket_type.currentData() or "2pin_078")
        ko.apply_socket_preset(s_type)
        self._refresh_views_and_audit()
        self.nozzle_applied.emit()

    def shutdown_worker(self) -> None:
        shutdown_worker(self._worker, timeout_ms=3000)

    def _export_guide_stl(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Guide STL", f"{self._project.name}_guide.stl", "STL (*.stl);;All Files (*.*)"
        )
        if not path:
            return
        try:
            export_layout_guide_stl(self._project, path)
            self.lbl_audit.setText(self.lbl_audit.text() + f"\nSTL出力: {path}")
        except Exception as exc:
            QMessageBox.warning(self, "STL 出力失敗", f"STL を出力できませんでした:\n{exc}")

    def _auto_pack(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        self.lbl_audit.setText("自動配置を計算中...")
        snap = self._project.model_copy(deep=True)
        summary = self._shell_summary

        def _on_done(result) -> None:
            ok, packed, msg = result
            if not ok:
                self.lbl_audit.setText(msg)
                QMessageBox.warning(self, "自動配置を中止しました", msg)
                return
            for src, dst in zip(packed.channels, self._project.channels):
                dst.placement = src.placement
                dst.transformer_placement = src.transformer_placement
            self._load_selected_placement(self.combo_ch.currentIndex())
            self._refresh_views_and_audit()
            self.nozzle_applied.emit()

        def _on_fail(err: str) -> None:
            self.lbl_audit.setText(f"自動配置エラー: {err}")
            QMessageBox.warning(self, "自動配置エラー", err)

        self._worker = FunctionWorker(lambda: auto_pack_drivers_checked(snap, summary), self)
        self._worker.finished_ok.connect(_on_done)
        self._worker.failed.connect(_on_fail)
        self._worker.start()

    def _sync_cavity_volume(self) -> None:
        vol_mm3 = estimate_internal_cavity_volume_mm3(self._project, self._shell_summary)
        for ch in self._project.channels:
            ch.acoustic.vent.cavity_volume_mm3 = vol_mm3
        self.lbl_audit.setText(self.lbl_audit.text() + f"\n残余体積 ≈ {vol_mm3:.0f} mm³ を反映")
        self.nozzle_applied.emit()

    def _export_fusion_script(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Fusion 360 Script", f"{self._project.name}_fusion.py", "Python (*.py);;All Files (*.*)"
        )
        if not path:
            return
        try:
            export_fusion360_script(self._project, path)
            self.lbl_audit.setText(self.lbl_audit.text() + f"\nFusion .py 出力: {path}")
        except Exception as exc:
            QMessageBox.warning(self, "Fusion スクリプト出力失敗", f"スクリプトを出力できませんでした:\n{exc}")
