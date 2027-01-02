"""Floating Fusion-style 3-axis Move / Rotate precision HUD overlay."""

from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

from iem_designer.models import IEMProject, with_transformers


class TransformOverlayWidget(QFrame):
    """Compact translucent floating Move / Rotate panel for 3-axis precision adjustments."""

    transform_changed = Signal(str)
    channel_switched = Signal(str)
    auto_pack_requested = Signal()
    closed_by_user = Signal()

    def __init__(self, project: IEMProject, parent=None):
        super().__init__(parent)
        self._project = project
        self._updating = False
        self._theme = "dark"
        self.setObjectName("TransformOverlayWidget")
        self.setFixedWidth(252)

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(4)

        # Header
        hdr = QHBoxLayout()
        hdr.setSpacing(4)
        self.lbl_title = QLabel("移動 / 回転 (Move)")
        self.lbl_title.setObjectName("hudTitle")
        self.btn_close = QPushButton("×")
        self.btn_close.setFixedSize(22, 22)
        self.btn_close.setToolTip("閉じる (M)")
        self.btn_close.clicked.connect(self._on_close_clicked)
        hdr.addWidget(self.lbl_title)
        hdr.addStretch(1)
        hdr.addWidget(self.btn_close)
        root.addLayout(hdr)

        # Target driver selector
        target_row = QHBoxLayout()
        target_row.setSpacing(6)
        target_row.addWidget(QLabel("対象:"))
        self.combo_target = QComboBox()
        self.combo_target.currentIndexChanged.connect(self._on_target_changed)
        target_row.addWidget(self.combo_target, 1)
        root.addLayout(target_row)

        # Step precision selector
        step_row = QHBoxLayout()
        step_row.setSpacing(6)
        step_row.addWidget(QLabel("刻み幅:"))
        self.combo_step = QComboBox()
        self.combo_step.addItem("精密 (0.1mm / 1°)", (0.1, 1.0))
        self.combo_step.addItem("標準 (0.5mm / 5°)", (0.5, 5.0))
        self.combo_step.addItem("粗動 (1.0mm / 15°)", (1.0, 15.0))
        self.combo_step.currentIndexChanged.connect(self._apply_step_size)
        step_row.addWidget(self.combo_step, 1)
        root.addLayout(step_row)

        # 3-axis Position & Rotation Grid
        grid = QGridLayout()
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(5)

        self.spin_x = self._make_pos_spin()
        self.spin_y = self._make_pos_spin()
        self.spin_z = self._make_pos_spin()
        self.spin_rx = self._make_rot_spin()
        self.spin_ry = self._make_rot_spin()
        self.spin_rz = self._make_rot_spin()

        hdr_pos = QLabel("位置 (mm)")
        hdr_pos.setObjectName("hudSubHeader")
        hdr_pos.setMinimumHeight(16)
        hdr_rot = QLabel("回転 (°)")
        hdr_rot.setObjectName("hudSubHeader")
        hdr_rot.setMinimumHeight(16)
        grid.addWidget(hdr_pos, 0, 1)
        grid.addWidget(hdr_rot, 0, 2)
        grid.setRowMinimumHeight(0, 18)

        axes = (
            ("X", "#ef4444", self.spin_x, self.spin_rx),
            ("Y", "#22c55e", self.spin_y, self.spin_ry),
            ("Z", "#3b82f6", self.spin_z, self.spin_rz),
        )
        for row_i, (ax_name, color_hex, sp_pos, sp_rot) in enumerate(axes, start=1):
            lbl = QLabel(ax_name)
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl.setFixedWidth(18)
            lbl.setStyleSheet(f"color: {color_hex}; font-weight: bold;")
            grid.addWidget(lbl, row_i, 0)
            grid.addWidget(sp_pos, row_i, 1)
            grid.addWidget(sp_rot, row_i, 2)
        root.addLayout(grid)

        self.chk_auto_sync_bore = QCheckBox("3D距離を音道長へ自動連動")
        self.chk_auto_sync_bore.setChecked(True)
        self.chk_auto_sync_bore.setToolTip("3Dでドライバを動かしたとき、音道長とFRグラフをリアルタイムで更新します")
        root.addWidget(self.chk_auto_sync_bore)

        # Actions
        act_row = QHBoxLayout()
        act_row.setSpacing(5)
        self.btn_auto_pack = QPushButton("自動配置")
        self.btn_auto_pack.setToolTip("全ドライバをシェル内部へ干渉ゼロで自動配置")
        self.btn_auto_pack.clicked.connect(self.auto_pack_requested.emit)
        self.btn_reset_rot = QPushButton("回転0°")
        self.btn_reset_rot.setToolTip("Rx / Ry / Rz をすべて 0° に戻します")
        self.btn_reset_rot.clicked.connect(self._reset_rotation)
        self.btn_ok = QPushButton("OK")
        self.btn_ok.setDefault(True)
        self.btn_ok.clicked.connect(self._on_close_clicked)
        act_row.addWidget(self.btn_auto_pack)
        act_row.addWidget(self.btn_reset_rot)
        act_row.addStretch(1)
        act_row.addWidget(self.btn_ok)
        root.addLayout(act_row)

        self._apply_step_size()
        self.set_theme("dark")
        self.set_project(project)

    def _make_pos_spin(self) -> QDoubleSpinBox:
        sb = QDoubleSpinBox()
        sb.setRange(-50.0, 50.0)
        sb.setDecimals(2)
        sb.setSingleStep(0.1)
        sb.valueChanged.connect(self._on_spin_edited)
        return sb

    def _make_rot_spin(self) -> QDoubleSpinBox:
        sb = QDoubleSpinBox()
        sb.setRange(-180.0, 180.0)
        sb.setDecimals(1)
        sb.setSingleStep(1.0)
        sb.setWrapping(True)
        sb.valueChanged.connect(self._on_spin_edited)
        return sb

    def _apply_step_size(self) -> None:
        data = self.combo_step.currentData()
        if not data:
            return
        pos_step, rot_step = float(data[0]), float(data[1])
        for sb in (self.spin_x, self.spin_y, self.spin_z):
            sb.setSingleStep(pos_step)
        for sb in (self.spin_rx, self.spin_ry, self.spin_rz):
            sb.setSingleStep(rot_step)

    def set_theme(self, theme: str) -> None:
        self._theme = "light" if theme == "light" else "dark"
        if self._theme == "light":
            self.setStyleSheet(
                """
                QFrame#TransformOverlayWidget {
                    background-color: rgba(255, 255, 255, 240);
                    border: 1px solid #cbd5e1;
                    border-radius: 10px;
                    color: #0f172a;
                }
                QLabel#hudTitle { font-weight: 600; font-size: 12px; color: #0f172a; }
                QLabel#hudSubHeader { font-size: 10px; color: #64748b; }
                QPushButton {
                    background-color: #f1f5f9;
                    border: 1px solid #cbd5e1;
                    border-radius: 5px;
                    padding: 2px 8px;
                    color: #0f172a;
                }
                QPushButton:hover { background-color: #e2e8f0; }
                """
            )
        else:
            self.setStyleSheet(
                """
                QFrame#TransformOverlayWidget {
                    background-color: rgba(22, 26, 34, 232);
                    border: 1px solid #2e3748;
                    border-radius: 10px;
                    color: #e2e8f0;
                }
                QLabel#hudTitle { font-weight: 600; font-size: 12px; color: #f8fafc; }
                QLabel#hudSubHeader { font-size: 10px; color: #94a3b8; }
                QDoubleSpinBox, QComboBox {
                    background-color: #11151c;
                    border: 1px solid #2c3445;
                    border-radius: 5px;
                    padding: 2px 4px;
                    color: #f1f5f9;
                }
                QPushButton {
                    background-color: #252c3b;
                    border: 1px solid #343e52;
                    border-radius: 5px;
                    padding: 2px 8px;
                    color: #e2e8f0;
                }
                QPushButton:hover { background-color: #2f384b; }
                """
            )

    def set_project(self, project: IEMProject) -> None:
        self._project = project
        prev_id = self.current_channel_id()
        self._updating = True
        self.combo_target.clear()
        for ch in with_transformers(project.channels):
            self.combo_target.addItem(ch.label, ch.id)
        if prev_id is not None:
            idx = next((i for i, c in enumerate(with_transformers(project.channels)) if c.id == prev_id), 0)
            if project.channels:
                self.combo_target.setCurrentIndex(idx)
        self._updating = False
        self.sync_from_model()

    def current_channel_id(self) -> Optional[str]:
        val = self.combo_target.currentData()
        return str(val) if val is not None else None

    def set_channel_by_id(self, ch_id: str) -> None:
        idx = next((i for i, c in enumerate(with_transformers(self._project.channels)) if c.id == ch_id), -1)
        if idx >= 0:
            self._updating = True
            self.combo_target.setCurrentIndex(idx)
            self._updating = False
            self.sync_from_model()

    def sync_from_model(self) -> None:
        row = self.combo_target.currentIndex()
        if not (0 <= row < len(with_transformers(self._project.channels))):
            return
        pl = with_transformers(self._project.channels)[row].placement
        self._updating = True
        self.spin_x.setValue(float(pl.x_mm))
        self.spin_y.setValue(float(pl.y_mm))
        self.spin_z.setValue(float(pl.z_mm))
        self.spin_rx.setValue(float(pl.rot_x_deg))
        self.spin_ry.setValue(float(pl.rot_y_deg))
        self.spin_rz.setValue(float(pl.yaw_deg))
        self._updating = False

    def _on_target_changed(self, row: int) -> None:
        if self._updating or not (0 <= row < len(with_transformers(self._project.channels))):
            return
        self.sync_from_model()
        self.channel_switched.emit(with_transformers(self._project.channels)[row].id)

    def _on_spin_edited(self) -> None:
        if self._updating:
            return
        row = self.combo_target.currentIndex()
        if not (0 <= row < len(with_transformers(self._project.channels))):
            return
        ch = with_transformers(self._project.channels)[row]
        ch.placement.x_mm = float(self.spin_x.value())
        ch.placement.y_mm = float(self.spin_y.value())
        ch.placement.z_mm = float(self.spin_z.value())
        ch.placement.rot_x_deg = float(self.spin_rx.value())
        ch.placement.rot_y_deg = float(self.spin_ry.value())
        ch.placement.yaw_deg = float(self.spin_rz.value())
        self.transform_changed.emit(ch.id)

    def _reset_rotation(self) -> None:
        row = self.combo_target.currentIndex()
        if not (0 <= row < len(with_transformers(self._project.channels))):
            return
        ch = with_transformers(self._project.channels)[row]
        ch.placement.rot_x_deg = 0.0
        ch.placement.rot_y_deg = 0.0
        ch.placement.yaw_deg = 0.0
        self.sync_from_model()
        self.transform_changed.emit(ch.id)

    def _on_close_clicked(self) -> None:
        self.hide()
        self.closed_by_user.emit()
