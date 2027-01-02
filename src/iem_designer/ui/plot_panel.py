"""pyqtgraph-based Frequency Response, Error, Acoustic Transfer, Impedance & Group Delay plots."""

from typing import Optional

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QRectF, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from iem_designer.engine.diagnostics import (
    ToleranceResult,
    compute_csd_waterfall,
    compute_impulse_and_step,
    compute_phase_coherence,
)
from iem_designer.engine.synthesizer import SimulationResult

CHANNEL_COLORS = [
    "#38bdf8",  # sky
    "#a78bfa",  # violet
    "#fb923c",  # orange
    "#4ade80",  # green
    "#f472b6",  # pink
    "#facc15",  # yellow
    "#2dd4bf",  # teal
]

_LOG_TICKS = [
    (np.log10(20), "20"),
    (np.log10(50), "50"),
    (np.log10(100), "100"),
    (np.log10(200), "200"),
    (np.log10(500), "500"),
    (np.log10(1000), "1k"),
    (np.log10(2000), "2k"),
    (np.log10(5000), "5k"),
    (np.log10(10000), "10k"),
    (np.log10(20000), "20k"),
]


class LogFreqAxis(pg.AxisItem):
    """AxisItem displaying Hz labels for log10(freq) coordinates (or linear ms mode)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.linear_mode: bool = False

    def tickStrings(self, values, scale, spacing):
        if self.linear_mode:
            return [f"{v:.1f}" for v in values]
        labels = []
        for v in values:
            freq = 10.0**v
            if freq >= 1000:
                labels.append(f"{freq/1000:.0f}k" if freq % 1000 < 50 else f"{freq/1000:.1f}k")
            else:
                labels.append(f"{freq:.0f}")
        return labels


class PlotPanel(QWidget):
    """Two-panel plot with switchable modes for FR/Error/Acoustic and Z/Group Delay."""

    cursor_readout = Signal(str)
    peak_edit_toggled = Signal(bool)
    peak_selected = Signal(int)
    peak_edit_dragged = Signal(int, float, float)
    region_edit_toggled = Signal(bool)
    region_bounds_changed = Signal(float, float)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._last_result: Optional[SimulationResult] = None
        self._last_logf: Optional[np.ndarray] = None
        self._last_labels: dict[str, str] = {}
        self._last_target_db: Optional[np.ndarray] = None
        self._last_measurements: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._last_peq_db: Optional[np.ndarray] = None
        self._snapshot_a: Optional[SimulationResult] = None
        self._tolerance_res: Optional[ToleranceResult] = None
        self._sweep_overlays: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._peak_edit_active: bool = False
        self._detected_peaks: list = []
        self._peak_edits: dict[int, object] = {}
        self._selected_peak_idx: int = -1
        self._dragging_peak_idx: int = -1
        self._region_edit_active: bool = False
        self._updating_region_item: bool = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        # Clean compact single-row toolbar
        bar = QHBoxLayout()
        bar.setContentsMargins(8, 5, 8, 2)
        bar.setSpacing(6)
        self.lbl_top_mode = QLabel("Top Plot:")
        self.lbl_top_mode.hide()
        self.combo_top_mode = QComboBox()
        self.combo_top_mode.addItems([
            "周波数特性 (FR)",
            "ターゲット誤差 (dB)",
            "音道伝達特性 (dB)",
            "A/B 差分 (dB)",
        ])
        self.combo_top_mode.currentIndexChanged.connect(self._redraw)
        bar.addWidget(self.combo_top_mode)

        self.chk_show_drivers = QCheckBox("各ドライバ")
        self.chk_show_drivers.setChecked(True)
        self.chk_show_drivers.toggled.connect(self._redraw)
        bar.addSpacing(4)
        bar.addWidget(self.chk_show_drivers)

        self.btn_show_z = QPushButton("詳細グラフ (Z/位相/CSD)")
        self.btn_show_z.setCheckable(True)
        self.btn_show_z.setChecked(False)
        self.btn_show_z.setToolTip("インピーダンス / 位相 / 群遅延 / インパルス・ステップ / CSD ウォーターフォールのサブグラフを表示・非表示")
        self.btn_show_z.toggled.connect(self._on_toggle_z_plot)
        bar.addSpacing(4)
        bar.addWidget(self.btn_show_z)

        self.btn_peak_edit = QPushButton("ピーク編集")
        self.btn_peak_edit.setCheckable(True)
        self.btn_peak_edit.setChecked(False)
        self.btn_peak_edit.setToolTip("計算後FR上のピークをクリック選択・ドラッグ（横: 周波数移動 / 縦: 抑え込み）して再最適化します")
        self.btn_peak_edit.toggled.connect(self._on_peak_edit_toggled)
        bar.addSpacing(4)
        bar.addWidget(self.btn_peak_edit)

        self.btn_region_edit = QPushButton("区域編集")
        self.btn_region_edit.setCheckable(True)
        self.btn_region_edit.setChecked(False)
        self.btn_region_edit.setToolTip("FRグラフ上で周波数帯域をドラッグ選択し、持ち上げ・押し下げして再最適化します")
        self.btn_region_edit.toggled.connect(self._on_region_edit_toggled)
        bar.addSpacing(4)
        bar.addWidget(self.btn_region_edit)

        self.lbl_bot_mode = QLabel("Bottom Plot:")
        self.lbl_bot_mode.hide()
        self.combo_bot_mode = QComboBox()
        self.combo_bot_mode.addItems([
            "インピーダンス (Ω) & 位相 (°)",
            "音響位相 (°) & 群遅延 (ms)",
            "インパルス & ステップ応答 (ms)",
            "CSD ウォーターフォール (減衰スペクトル)",
        ])
        self.combo_bot_mode.currentIndexChanged.connect(self._redraw)
        self.combo_bot_mode.hide()
        bar.addWidget(self.combo_bot_mode)

        self.lbl_quality_badge = QLabel("")
        self.lbl_quality_badge.setStyleSheet("color: #94a3b8; font-size: 11px; padding: 0 6px;")
        bar.addWidget(self.lbl_quality_badge)

        bar.addStretch(1)
        self.btn_snap_a = QPushButton("A案保存")
        self.btn_clear_a = QPushButton("A案クリア")
        self.btn_clear_a.setEnabled(False)
        self.btn_clear_a.hide()
        self.btn_snap_a.clicked.connect(self.capture_snapshot_a)
        self.btn_clear_a.clicked.connect(self.clear_snapshot_a)
        bar.addWidget(self.btn_snap_a)
        bar.addWidget(self.btn_clear_a)
        layout.addLayout(bar)

        pg.setConfigOptions(antialias=True, background="#13161c", foreground="#cbd5e1")

        self.graphics = pg.GraphicsLayoutWidget()
        self.graphics.ci.layout.setContentsMargins(6, 4, 8, 4)
        self.graphics.ci.layout.setSpacing(6)
        layout.addWidget(self.graphics, stretch=1)

        # Top plot (clean Squiglink-style full-height FR canvas)
        fr_bottom = LogFreqAxis(orientation="bottom")
        fr_bottom.setTicks([_LOG_TICKS])
        self.fr_plot = self.graphics.addPlot(
            row=0, col=0, axisItems={"bottom": fr_bottom}
        )
        self.fr_plot.setLabel("left", "SPL", units="dB", color="#94a3b8")
        self.fr_plot.setLabel("bottom", "周波数", units="Hz", color="#94a3b8")
        self.fr_plot.showGrid(x=True, y=True, alpha=0.12)
        self.fr_plot.setXRange(np.log10(20), np.log10(20000), padding=0.01)
        self.fr_legend = self.fr_plot.addLegend(
            offset=(12, -10),
            colCount=4,
            labelTextSize="8pt",
            brush=pg.mkBrush(19, 22, 28, 200),
            pen=pg.mkPen(43, 50, 66, 180),
        )
        self.fr_legend.anchor(itemPos=(0, 1), parentPos=(0, 1), offset=(12, -10))

        # Bottom plot (hidden by default so FR stays spacious!)
        self._z_bottom_axis = LogFreqAxis(orientation="bottom")
        self._z_bottom_axis.setTicks([_LOG_TICKS])
        self.z_plot = self.graphics.addPlot(
            row=1, col=0, axisItems={"bottom": self._z_bottom_axis}
        )
        self.z_plot.setLabel("left", "インピーダンス", units="Ω", color="#94a3b8")
        self.z_plot.setLabel("bottom", "周波数", units="Hz", color="#94a3b8")
        self.z_plot.showGrid(x=True, y=True, alpha=0.12)
        self.z_plot.setXLink(self.fr_plot)
        self.z_legend = self.z_plot.addLegend(
            offset=(12, -10),
            colCount=3,
            labelTextSize="8pt",
            brush=pg.mkBrush(19, 22, 28, 200),
            pen=pg.mkPen(43, 50, 66, 180),
        )
        self.z_legend.anchor(itemPos=(0, 1), parentPos=(0, 1), offset=(12, -10))

        # Secondary Y axis for phase/group delay
        self.phase_view = pg.ViewBox()
        self.z_plot.showAxis("right")
        self.z_plot.scene().addItem(self.phase_view)
        self.z_plot.getAxis("right").linkToView(self.phase_view)
        self.phase_view.setXLink(self.z_plot)
        self.z_plot.getAxis("right").setLabel("位相", units="°", color="#94a3b8")
        self.phase_view.setYRange(-90, 90, padding=0.05)
        self.z_plot.vb.sigResized.connect(self._update_phase_view)

        # Crosshair lines
        pen_cross = pg.mkPen("#475569", width=1, style=Qt.PenStyle.DashLine)
        self.fr_vline = pg.InfiniteLine(angle=90, movable=False, pen=pen_cross)
        self.z_vline = pg.InfiniteLine(angle=90, movable=False, pen=pen_cross)
        self.fr_plot.addItem(self.fr_vline, ignoreBounds=True)
        self.z_plot.addItem(self.z_vline, ignoreBounds=True)

        # Reusable primary curves (legend entries added dynamically only when active!)
        self.fr_total_curve = self.fr_plot.plot(pen=pg.mkPen("#f8fafc", width=2.8))
        self.target_curve = self.fr_plot.plot(
            pen=pg.mkPen("#f59e0b", width=1.8, style=Qt.PenStyle.DashLine)
        )
        self.peq_curve = self.fr_plot.plot(
            pen=pg.mkPen("#ec4899", width=1.9, style=Qt.PenStyle.DashDotLine)
        )
        self.snap_a_fr_curve = self.fr_plot.plot(
            pen=pg.mkPen("#94a3b8", width=1.7, style=Qt.PenStyle.DashLine)
        )
        self.tol_upper_curve = self.fr_plot.plot(pen=pg.mkPen(None))
        self.tol_lower_curve = self.fr_plot.plot(pen=pg.mkPen(None))
        self.tol_fill = pg.FillBetweenItem(
            self.tol_lower_curve, self.tol_upper_curve, brush=pg.mkBrush(56, 189, 248, 42)
        )
        self.fr_plot.addItem(self.tol_fill)
        # Interactive FR peak sculpting overlays
        self.sculpt_preview_curve = self.fr_plot.plot(
            pen=pg.mkPen("#22d3ee", width=2.1, style=Qt.PenStyle.DashLine)
        )
        self.sculpt_preview_curve.hide()
        self.peak_markers = pg.ScatterPlotItem(size=11, hoverable=True, symbol="o")
        self.peak_markers.sigClicked.connect(self._on_peak_marker_clicked)
        self.peak_markers.hide()
        self.fr_plot.addItem(self.peak_markers)
        self.peak_target_markers = pg.ScatterPlotItem(size=11, symbol="t1")
        self.peak_target_markers.hide()
        self.fr_plot.addItem(self.peak_target_markers)
        self._peak_arrow_curves: list[pg.PlotDataItem] = []
        self.region_selector = pg.LinearRegionItem(
            values=[float(np.log10(200.0)), float(np.log10(1000.0))],
            brush=pg.mkBrush(56, 189, 248, 45),
            pen=pg.mkPen("#38bdf8", width=1.6),
        )
        self.region_selector.sigRegionChanged.connect(self._on_region_selector_changed)
        self.region_selector.hide()
        self.fr_plot.addItem(self.region_selector)
        self._saved_region_items: list[pg.LinearRegionItem] = []
        self.graphics.viewport().installEventFilter(self)
        self.z_total_curve = self.z_plot.plot(pen=pg.mkPen("#38bdf8", width=2.3))
        self.snap_a_z_curve = self.z_plot.plot(
            pen=pg.mkPen("#94a3b8", width=1.4, style=Qt.PenStyle.DashLine)
        )
        self.step_curve = self.z_plot.plot(
            pen=pg.mkPen("#f59e0b", width=1.8, style=Qt.PenStyle.DashLine)
        )
        self.step_curve.hide()
        # Thermal LUT for CSD waterfall heatmap
        _csd_pos = np.array([0.0, 0.35, 0.68, 0.88, 1.0])
        _csd_cols = np.array([
            [15, 20, 32, 255],
            [30, 64, 145, 255],
            [20, 184, 166, 255],
            [245, 158, 11, 255],
            [254, 249, 195, 255],
        ], dtype=np.ubyte)
        self.csd_image = pg.ImageItem()
        self.csd_image.setLookupTable(pg.ColorMap(_csd_pos, _csd_cols).getLookupTable(0.0, 1.0, 256))
        self.csd_image.setZValue(-10)
        self.csd_image.hide()
        self.z_plot.addItem(self.csd_image)
        self.z_phase_curve = pg.PlotCurveItem(
            pen=pg.mkPen("#94a3b8", width=1.3, style=Qt.PenStyle.DashLine)
        )
        self.phase_view.addItem(self.z_phase_curve)

        self._channel_fr_curves: dict[str, pg.PlotDataItem] = {}
        self._channel_z_curves: dict[str, pg.PlotDataItem] = {}
        self._measured_curves: dict[str, pg.PlotDataItem] = {}
        self._sweep_curves: dict[str, pg.PlotDataItem] = {}
        self._last_top_mode: Optional[int] = None
        self._last_bot_mode: Optional[int] = None
        self._fr_y_manual: bool = False
        self.fr_plot.vb.sigRangeChangedManually.connect(self._on_fr_range_changed_manually)

        # Hide secondary Z plot by default so FR gets maximum vertical breathing room
        self.z_plot.setVisible(False)
        self.phase_view.setVisible(False)
        self.graphics.ci.layout.setRowStretchFactor(0, 1)
        self.graphics.ci.layout.setRowStretchFactor(1, 0)

        self._proxy = pg.SignalProxy(
            self.fr_plot.scene().sigMouseMoved, rateLimit=30, slot=self._on_mouse_moved
        )

    def _on_fr_range_changed_manually(self, mask=None) -> None:
        if mask is None or (len(mask) >= 2 and mask[1]):
            self._fr_y_manual = True

    def _on_peak_edit_toggled(self, active: bool) -> None:
        self._peak_edit_active = bool(active)
        if active and self.combo_top_mode.currentIndex() != 0:
            self.combo_top_mode.setCurrentIndex(0)
        self._refresh_peak_overlays()
        self.peak_edit_toggled.emit(bool(active))

    def _on_region_edit_toggled(self, active: bool) -> None:
        self._region_edit_active = bool(active)
        if active and self.combo_top_mode.currentIndex() != 0:
            self.combo_top_mode.setCurrentIndex(0)
        self.region_selector.setVisible(bool(active) and self.combo_top_mode.currentIndex() == 0)
        self.region_edit_toggled.emit(bool(active))

    def _on_region_selector_changed(self) -> None:
        if self._updating_region_item or not self._region_edit_active:
            return
        lo, hi = self.region_selector.getRegion()
        f_lo = float(np.clip(10.0 ** float(min(lo, hi)), 20.0, 20000.0))
        f_hi = float(np.clip(10.0 ** float(max(lo, hi)), 20.0, 20000.0))
        self.region_bounds_changed.emit(f_lo, f_hi)

    def set_region_edit_state(
        self,
        active: bool,
        f_low_hz: float,
        f_high_hz: float,
        saved_regions: list,
        preview_freqs: Optional[np.ndarray],
        preview_db: Optional[np.ndarray],
    ) -> None:
        """Update active LinearRegionItem, saved boost/cut overlays, and preview curve."""
        self._region_edit_active = bool(active)
        if self.btn_region_edit.isChecked() != self._region_edit_active:
            self.btn_region_edit.blockSignals(True)
            self.btn_region_edit.setChecked(self._region_edit_active)
            self.btn_region_edit.blockSignals(False)
        self._updating_region_item = True
        lo = float(np.log10(np.clip(min(f_low_hz, f_high_hz), 20.0, 20000.0)))
        hi = float(np.log10(np.clip(max(f_low_hz, f_high_hz), 20.0, 20000.0)))
        self.region_selector.setRegion((lo, hi))
        self._updating_region_item = False
        self.region_selector.setVisible(self._region_edit_active and self.combo_top_mode.currentIndex() == 0)

        for item in self._saved_region_items:
            self.fr_plot.removeItem(item)
        self._saved_region_items.clear()
        if self.combo_top_mode.currentIndex() == 0:
            for reg in saved_regions or []:
                is_boost = float(reg.delta_db) >= 0.0
                col = QColor(34, 197, 94, 34) if is_boost else QColor(244, 63, 94, 34)
                pen = pg.mkPen("#22c55e" if is_boost else "#f43f5e", width=1.0, style=Qt.PenStyle.DotLine)
                item = pg.LinearRegionItem(
                    values=[
                        float(np.log10(np.clip(min(reg.f_low_hz, reg.f_high_hz), 20.0, 20000.0))),
                        float(np.log10(np.clip(max(reg.f_low_hz, reg.f_high_hz), 20.0, 20000.0))),
                    ],
                    brush=pg.mkBrush(col),
                    pen=pen,
                    movable=False,
                )
                self.fr_plot.addItem(item)
                self._saved_region_items.append(item)

        if (self._region_edit_active or self._peak_edit_active) and preview_freqs is not None and preview_db is not None and len(preview_freqs) == len(preview_db):
            self.sculpt_preview_curve.setData(np.log10(np.maximum(preview_freqs, 1.0)), preview_db)
            self.sculpt_preview_curve.show()
        elif not (self._region_edit_active or self._peak_edit_active) or preview_db is None:
            self.sculpt_preview_curve.clear()
            self.sculpt_preview_curve.hide()

    def _on_peak_marker_clicked(self, _plot, points) -> None:
        if not self._peak_edit_active or not points:
            return
        idx = points[0].data()
        if isinstance(idx, int):
            self._selected_peak_idx = idx
            self.peak_selected.emit(idx)

    def set_peak_edit_state(
        self,
        active: bool,
        peaks: list,
        edits: dict,
        selected_idx: int,
        preview_freqs: Optional[np.ndarray],
        preview_db: Optional[np.ndarray],
    ) -> None:
        """Update peak markers, edit target arrows, and sculpted target preview curve."""
        self._peak_edit_active = bool(active)
        if self.btn_peak_edit.isChecked() != self._peak_edit_active:
            self.btn_peak_edit.blockSignals(True)
            self.btn_peak_edit.setChecked(self._peak_edit_active)
            self.btn_peak_edit.blockSignals(False)
        self._detected_peaks = list(peaks or [])
        self._peak_edits = dict(edits or {})
        self._selected_peak_idx = int(selected_idx)
        if active and preview_freqs is not None and preview_db is not None and len(preview_freqs) == len(preview_db):
            self.sculpt_preview_curve.setData(np.log10(np.maximum(preview_freqs, 1.0)), preview_db)
            self.sculpt_preview_curve.show()
        else:
            self.sculpt_preview_curve.clear()
            self.sculpt_preview_curve.hide()
        self._refresh_peak_overlays()

    def _refresh_peak_overlays(self) -> None:
        for item in self._peak_arrow_curves:
            self.fr_plot.removeItem(item)
        self._peak_arrow_curves.clear()
        if not self._peak_edit_active or self.combo_top_mode.currentIndex() != 0 or not self._detected_peaks:
            self.peak_markers.hide()
            self.peak_target_markers.hide()
            return

        spots = []
        tgt_spots = []
        for idx, pk in enumerate(self._detected_peaks):
            is_sel = idx == self._selected_peak_idx
            is_ed = idx in self._peak_edits
            brush = pg.mkBrush("#facc15") if is_sel else (pg.mkBrush("#22d3ee") if is_ed else pg.mkBrush("#fb7185"))
            pen = pg.mkPen("#0f172a", width=1.6 if is_sel else 1.1)
            spots.append({
                "pos": (float(np.log10(max(pk.freq_hz, 1.0))), float(pk.spl_db)),
                "size": 14 if is_sel else 11,
                "brush": brush,
                "pen": pen,
                "data": idx,
            })
            if is_ed:
                ed = self._peak_edits[idx]
                x0 = float(np.log10(max(pk.freq_hz, 1.0)))
                y0 = float(pk.spl_db)
                x1 = float(np.log10(max(ed.target_freq_hz, 1.0)))
                y1 = float(pk.spl_db + ed.delta_db)
                tgt_spots.append({
                    "pos": (x1, y1),
                    "size": 12 if is_sel else 10,
                    "brush": pg.mkBrush("#22d3ee"),
                    "pen": pg.mkPen("#0f172a", width=1.2),
                })
                arrow = self.fr_plot.plot(
                    [x0, x1],
                    [y0, y1],
                    pen=pg.mkPen("#22d3ee", width=1.5, style=Qt.PenStyle.DashLine),
                )
                self._peak_arrow_curves.append(arrow)

        self.peak_markers.setData(spots)
        self.peak_markers.show()
        if tgt_spots:
            self.peak_target_markers.setData(tgt_spots)
            self.peak_target_markers.show()
        else:
            self.peak_target_markers.hide()

    def _hit_test_peak(self, scene_pos, max_px: float = 18.0) -> int:
        if not self._detected_peaks:
            return -1
        best_idx = -1
        best_d2 = max_px * max_px
        for idx, pk in enumerate(self._detected_peaks):
            ed = self._peak_edits.get(idx)
            fx = float(np.log10(max(ed.target_freq_hz if ed is not None else pk.freq_hz, 1.0)))
            fy = float(pk.spl_db + (ed.delta_db if ed is not None else 0.0))
            sp = self.fr_plot.vb.mapViewToScene(pg.Point(fx, fy))
            dx = float(sp.x() - scene_pos.x())
            dy = float(sp.y() - scene_pos.y())
            d2 = dx * dx + dy * dy
            if d2 <= best_d2:
                best_d2 = d2
                best_idx = idx
            elif ed is not None:
                sp0 = self.fr_plot.vb.mapViewToScene(pg.Point(float(np.log10(max(pk.freq_hz, 1.0))), float(pk.spl_db)))
                d2_0 = float(sp0.x() - scene_pos.x()) ** 2 + float(sp0.y() - scene_pos.y()) ** 2
                if d2_0 <= best_d2:
                    best_d2 = d2_0
                    best_idx = idx
        return best_idx

    def eventFilter(self, obj, event):  # noqa: N802
        if obj is self.graphics.viewport() and self._peak_edit_active and self.combo_top_mode.currentIndex() == 0:
            et = event.type()
            if et == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
                scene_pos = self.graphics.mapToScene(event.position().toPoint())
                if self.fr_plot.sceneBoundingRect().contains(scene_pos):
                    hit = self._hit_test_peak(scene_pos)
                    if hit >= 0:
                        self._dragging_peak_idx = hit
                        self._selected_peak_idx = hit
                        self.peak_selected.emit(hit)
                        self.fr_plot.vb.setMouseEnabled(x=False, y=False)
                        return True
            elif et == QEvent.Type.MouseMove and self._dragging_peak_idx >= 0:
                scene_pos = self.graphics.mapToScene(event.position().toPoint())
                mp = self.fr_plot.vb.mapSceneToView(scene_pos)
                pk = self._detected_peaks[self._dragging_peak_idx]
                new_freq = float(np.clip(10.0 ** float(mp.x()), 40.0, 18000.0))
                new_delta = float(np.clip(float(mp.y()) - float(pk.spl_db), -18.0, 6.0))
                self.peak_edit_dragged.emit(self._dragging_peak_idx, new_freq, new_delta)
                return True
            elif et == QEvent.Type.MouseButtonRelease and self._dragging_peak_idx >= 0:
                self._dragging_peak_idx = -1
                self.fr_plot.vb.setMouseEnabled(x=True, y=True)
                return True
        return super().eventFilter(obj, event)

    def _on_toggle_z_plot(self, show: bool) -> None:
        self.z_plot.setVisible(show)
        self.combo_bot_mode.setVisible(show)
        self.graphics.ci.layout.setRowStretchFactor(0, 3 if show else 1)
        self.graphics.ci.layout.setRowStretchFactor(1, 2 if show else 0)
        self.phase_view.setVisible(show)
        self._update_phase_view()
        self._refresh_peak_overlays()
        self._redraw()

    def _update_phase_view(self) -> None:
        self.phase_view.setGeometry(self.z_plot.vb.sceneBoundingRect())
        self.phase_view.linkedViewChanged(self.z_plot.vb, self.phase_view.XAxis)

    def set_theme(self, theme: str) -> None:
        """Synchronize pyqtgraph canvas and Total curve color with modern Dark/Light theme."""
        is_light = theme == "light"
        bg = "#ffffff" if is_light else "#13161c"
        fg = "#475569" if is_light else "#94a3b8"
        total_col = "#0f172a" if is_light else "#f8fafc"
        self.graphics.setBackground(bg)
        for p in (self.fr_plot, self.z_plot):
            for axis_name in ("left", "bottom", "right"):
                ax = p.getAxis(axis_name)
                if ax is not None:
                    ax.setPen(fg)
                    ax.setTextPen(fg)
        for lg in (self.fr_legend, self.z_legend):
            lg.setBrush(pg.mkBrush(255, 255, 255, 215) if is_light else pg.mkBrush(19, 22, 28, 200))
            lg.setPen(pg.mkPen(203, 213, 225, 200) if is_light else pg.mkPen(43, 50, 66, 180))
        self.fr_total_curve.setPen(pg.mkPen(total_col, width=2.8))
        self.fr_plot.update()
        self.z_plot.update()

    def capture_snapshot_a(self) -> None:
        """Save the current simulation as Snapshot A for A/B comparison."""
        if self._last_result is None:
            return
        self._snapshot_a = self._last_result
        self.btn_clear_a.setEnabled(True)
        self.btn_clear_a.show()
        self._redraw()

    def clear_snapshot_a(self) -> None:
        """Clear saved Snapshot A comparison curve."""
        self._snapshot_a = None
        self.btn_clear_a.setEnabled(False)
        self.btn_clear_a.hide()
        self._redraw()

    def set_tolerance_band(self, tol: Optional[ToleranceResult]) -> None:
        """Show or clear Monte Carlo P05–P95 confidence band on the FR plot."""
        self._tolerance_res = tol
        self._redraw()

    def set_sweep_overlays(self, overlays: Optional[dict[str, tuple[np.ndarray, np.ndarray]]]) -> None:
        """Display or clear advanced sweep overlay curves on the FR plot."""
        self._sweep_overlays = dict(overlays) if overlays else {}
        self._redraw()

    def clear_sweep_overlays(self) -> None:
        self._sweep_overlays = {}
        self._redraw()

    def set_anim_cursor(self, freq_hz: float, mode: str = "sweep") -> None:
        """Move a cyan playback cursor synchronized with the 3D wavefront animation."""
        anim_pen = pg.mkPen("#22d3ee", width=1.6, style=Qt.PenStyle.SolidLine)
        self.fr_vline.setPen(anim_pen)
        self.z_vline.setPen(anim_pen)
        if mode == "impulse":
            if self.combo_bot_mode.currentIndex() == 2:
                # Cycle softly across 0..8 ms when impulse plot is open
                cur_x = float(self.z_vline.value())
                nxt_x = (cur_x + 0.18) % 8.0
                self.z_vline.setPos(nxt_x)
            return
        if freq_hz > 0.0:
            x = float(np.log10(np.clip(freq_hz, 20.0, 20000.0)))
            self.fr_vline.setPos(x)
            if self.combo_bot_mode.currentIndex() in (0, 1, 3):
                self.z_vline.setPos(x)

    def clear_anim_cursor(self) -> None:
        default_pen = pg.mkPen("#475569", width=1, style=Qt.PenStyle.DashLine)
        self.fr_vline.setPen(default_pen)
        self.z_vline.setPen(default_pen)

    def update_simulation(
        self,
        result: SimulationResult,
        channel_labels: dict[str, str],
        target_db: Optional[np.ndarray] = None,
        measured_freqs: Optional[np.ndarray] = None,
        measured_db: Optional[np.ndarray] = None,
        measurements: Optional[dict[str, tuple[np.ndarray, np.ndarray]]] = None,
        peq_corrected_db: Optional[np.ndarray] = None,
    ) -> None:
        """Cache latest data and render using the selected top/bottom modes."""
        self._last_result = result
        self._last_logf = np.log10(result.freqs)
        self._last_labels = channel_labels
        self._last_target_db = target_db
        self._last_peq_db = peq_corrected_db

        if measurements is not None:
            self._last_measurements = measurements
        elif measured_freqs is not None and measured_db is not None and len(measured_freqs) > 0:
            self._last_measurements = {"Measured": (measured_freqs, measured_db)}
        else:
            self._last_measurements = {}

        self._redraw()

    def _clear_dynamic_curves(self) -> None:
        for d, plot, legend in (
            (self._channel_fr_curves, self.fr_plot, self.fr_legend),
            (self._measured_curves, self.fr_plot, self.fr_legend),
            (self._sweep_curves, self.fr_plot, self.fr_legend),
            (self._channel_z_curves, self.z_plot, self.z_legend),
        ):
            for key in list(d.keys()):
                item = d.pop(key)
                legend.removeItem(item)
                plot.removeItem(item)

    def _redraw(self) -> None:
        if self._last_result is None or self._last_logf is None:
            return
        res = self._last_result
        logf = self._last_logf
        labels = self._last_labels
        top_mode = self.combo_top_mode.currentIndex()
        bot_mode = self.combo_bot_mode.currentIndex()

        if top_mode != self._last_top_mode or bot_mode != self._last_bot_mode:
            if top_mode != self._last_top_mode:
                self._fr_y_manual = False
            self._clear_dynamic_curves()
            self._last_top_mode = top_mode
            self._last_bot_mode = bot_mode
        else:
            # Remove stale measured/sweep/channel curves only if keys changed
            active_m = set(self._last_measurements.keys())
            for k in list(self._measured_curves.keys()):
                if k not in active_m:
                    item = self._measured_curves.pop(k)
                    self.fr_legend.removeItem(item)
                    self.fr_plot.removeItem(item)
            active_s = set(self._sweep_overlays.keys())
            for k in list(self._sweep_curves.keys()):
                if k not in active_s:
                    item = self._sweep_curves.pop(k)
                    self.fr_legend.removeItem(item)
                    self.fr_plot.removeItem(item)
            active_fr_keys = set(res.channel_spl_db.keys()) if (top_mode == 0 and self.chk_show_drivers.isChecked()) else (
                set(res.channel_acoustic_db.keys()) if top_mode == 2 else set()
            )
            for k in list(self._channel_fr_curves.keys()):
                if k not in active_fr_keys:
                    item = self._channel_fr_curves.pop(k)
                    self.fr_legend.removeItem(item)
                    self.fr_plot.removeItem(item)
            active_z_keys = set(res.channel_spl_db.keys()) if (bot_mode == 2 and self.chk_show_drivers.isChecked()) else set()
            for k in list(self._channel_z_curves.keys()):
                if k not in active_z_keys:
                    item = self._channel_z_curves.pop(k)
                    self.z_legend.removeItem(item)
                    self.z_plot.removeItem(item)

        self.fr_legend.clear()
        self.z_legend.clear()

        show_drv = self.chk_show_drivers.isChecked()

        # --- TOP PLOT ---
        if top_mode == 0:
            self.fr_plot.setLabel("left", "SPL", units="dB", color="#94a3b8")
            self.fr_total_curve.setData(logf, res.total_spl_db)
            self.fr_legend.addItem(self.fr_total_curve, "Total")

            if self._last_target_db is not None and len(self._last_target_db) == len(logf):
                self.target_curve.setData(logf, self._last_target_db)
                self.fr_legend.addItem(self.target_curve, "Target")
            else:
                self.target_curve.clear()

            if self._last_peq_db is not None and len(self._last_peq_db) == len(logf):
                self.peq_curve.setData(logf, self._last_peq_db)
                self.fr_legend.addItem(self.peq_curve, "PEQ")
            else:
                self.peq_curve.clear()

            if self._snapshot_a is not None and len(self._snapshot_a.total_spl_db) == len(logf):
                self.snap_a_fr_curve.setData(logf, self._snapshot_a.total_spl_db)
                self.fr_legend.addItem(self.snap_a_fr_curve, "A案")
            else:
                self.snap_a_fr_curve.clear()

            if self._tolerance_res is not None:
                tlf = np.log10(self._tolerance_res.freqs)
                self.tol_upper_curve.setData(tlf, self._tolerance_res.p95_db)
                self.tol_lower_curve.setData(tlf, self._tolerance_res.p05_db)
                self.tol_fill.show()
            else:
                self.tol_upper_curve.clear()
                self.tol_lower_curve.clear()
                self.tol_fill.hide()

            if show_drv:
                for idx, ch_id in enumerate(res.channel_spl_db.keys()):
                    color = QColor(CHANNEL_COLORS[idx % len(CHANNEL_COLORS)])
                    color.setAlpha(185)
                    pen = pg.mkPen(color, width=1.35)
                    c = self._channel_fr_curves.get(ch_id)
                    if c is None:
                        c = self.fr_plot.plot(pen=pen)
                        self._channel_fr_curves[ch_id] = c
                    else:
                        c.setPen(pen)
                        c.show()
                    c.setData(logf, res.channel_spl_db[ch_id])
                    self.fr_legend.addItem(c, labels.get(ch_id, ch_id))

            for idx, (m_name, (mf, mdb)) in enumerate(self._last_measurements.items()):
                col = ["#22c55e", "#eab308", "#f43f5e", "#06b6d4"][idx % 4]
                pen = pg.mkPen(col, width=1.6, style=Qt.PenStyle.DotLine)
                cm = self._measured_curves.get(m_name)
                if cm is None:
                    cm = self.fr_plot.plot(pen=pen)
                    self._measured_curves[m_name] = cm
                else:
                    cm.setPen(pen)
                cm.setData(np.log10(mf), mdb)
                self.fr_legend.addItem(cm, f"実測: {m_name}")

            _sw_cols = ["#22d3ee", "#a3e635", "#f472b6", "#f59e0b", "#c084fc", "#2dd4bf"]
            for idx, (s_name, (sf, sdb)) in enumerate(self._sweep_overlays.items()):
                col = _sw_cols[idx % len(_sw_cols)]
                pen = pg.mkPen(col, width=1.6, style=Qt.PenStyle.DashLine)
                cs = self._sweep_curves.get(s_name)
                if cs is None:
                    cs = self.fr_plot.plot(pen=pen)
                    self._sweep_curves[s_name] = cs
                else:
                    cs.setPen(pen)
                cs.setData(np.log10(np.maximum(sf, 1.0)), sdb)
                self.fr_legend.addItem(cs, s_name)

            finite_fr = res.total_spl_db[np.isfinite(res.total_spl_db)]
            if not self._fr_y_manual and finite_fr.size > 0 and float(finite_fr.max()) > -40:
                y_max = max(float(finite_fr.max()) + 8.0, 110.0)
                y_min = min(float(finite_fr.min()) - 10.0, y_max - 42.0)
                self.fr_plot.setYRange(y_min, y_max, padding=0.02)

        elif top_mode == 1:
            self.fr_plot.setLabel("left", "誤差", units="dB", color="#94a3b8")
            self.peq_curve.clear()
            self.snap_a_fr_curve.clear()
            if self._last_target_db is not None and len(self._last_target_db) == len(logf):
                err = res.total_spl_db - self._last_target_db
                self.fr_total_curve.setData(logf, err)
                self.target_curve.setData(logf, np.zeros_like(logf))
                self.fr_legend.addItem(self.fr_total_curve, "Sim - Target")
                if self._last_peq_db is not None:
                    self.peq_curve.setData(logf, self._last_peq_db - self._last_target_db)
                    self.fr_legend.addItem(self.peq_curve, "PEQ誤差")
                self.fr_plot.setYRange(-20.0, 20.0, padding=0.04)
            else:
                self.fr_total_curve.clear()
                self.target_curve.clear()

        elif top_mode == 2:
            self.fr_plot.setLabel("left", "伝達", units="dB", color="#94a3b8")
            self.fr_total_curve.clear()
            self.target_curve.setData(logf, np.zeros_like(logf))
            self.peq_curve.clear()
            self.snap_a_fr_curve.clear()
            for idx, (ch_id, curve_db) in enumerate(res.channel_acoustic_db.items()):
                color = CHANNEL_COLORS[idx % len(CHANNEL_COLORS)]
                pen = pg.mkPen(color, width=1.9)
                c = self._channel_fr_curves.get(ch_id)
                if c is None:
                    c = self.fr_plot.plot(pen=pen)
                    self._channel_fr_curves[ch_id] = c
                else:
                    c.setPen(pen)
                c.setData(logf, curve_db)
                self.fr_legend.addItem(c, labels.get(ch_id, ch_id))
            self.fr_plot.setYRange(-35.0, 20.0, padding=0.04)

        else:
            self.fr_plot.setLabel("left", "Δ SPL", units="dB", color="#94a3b8")
            self.peq_curve.clear()
            self.snap_a_fr_curve.clear()
            if self._snapshot_a is not None and len(self._snapshot_a.total_spl_db) == len(logf):
                diff_db = res.total_spl_db - self._snapshot_a.total_spl_db
                self.fr_total_curve.setData(logf, diff_db)
                self.target_curve.setData(logf, np.zeros_like(logf))
                self.fr_legend.addItem(self.fr_total_curve, "現在 - A案")
                lim = max(float(np.max(np.abs(diff_db))) * 1.2, 6.0)
                self.fr_plot.setYRange(-lim, lim, padding=0.04)
            else:
                self.fr_total_curve.clear()
                self.target_curve.clear()

        # Update compact live phase-coherence badge in toolbar
        p_coh = compute_phase_coherence(res)
        self.lbl_quality_badge.setText(f"位相整合: {p_coh.score_100:.0f}/100")
        self.lbl_quality_badge.setToolTip(
            f"クロスオーバー帯域の位相整合度: {p_coh.score_100:.1f}/100\n"
            f"平均コヒーレンス: {p_coh.mean_coherence:.2f} / 最大キャンセル: {p_coh.max_cancel_db:.1f} dB / "
            f"群遅延標準偏差: {p_coh.gd_std_ms:.2f} ms"
        )

        # --- BOTTOM PLOT ---
        if bot_mode in (0, 1):
            self.csd_image.hide()
            self.step_curve.hide()
            self.z_total_curve.show()
            self.z_phase_curve.show()
            self.phase_view.setVisible(self.z_plot.isVisible())
            self._z_bottom_axis.linear_mode = False
            self._z_bottom_axis.setTicks([_LOG_TICKS])
            self.z_plot.setXLink(self.fr_plot)
            self.z_plot.setLabel("bottom", "周波数", units="Hz", color="#94a3b8")
            if bot_mode == 0:
                self.z_plot.setLabel("left", "|Z|", units="Ω", color="#94a3b8")
                self.z_plot.getAxis("right").setLabel("位相", units="°", color="#94a3b8")
                self.z_total_curve.setData(logf, res.total_impedance_ohm)
                self.z_phase_curve.setData(logf, res.total_impedance_phase_deg)
                self.z_legend.addItem(self.z_total_curve, "|Z|")
                self.z_legend.addItem(self.z_phase_curve, "位相")
                if self._snapshot_a is not None and len(self._snapshot_a.total_impedance_ohm) == len(logf):
                    self.snap_a_z_curve.setData(logf, self._snapshot_a.total_impedance_ohm)
                    self.z_legend.addItem(self.snap_a_z_curve, "A案 |Z|")
                else:
                    self.snap_a_z_curve.clear()
                self.phase_view.setYRange(-90, 90, padding=0.05)

                finite_z = res.total_impedance_ohm[np.isfinite(res.total_impedance_ohm)]
                if finite_z.size > 0:
                    z_max = min(max(float(finite_z.max()) * 1.15, 25.0), 500.0)
                    self.z_plot.setYRange(0.0, z_max, padding=0.02)
            else:
                self.z_plot.setLabel("left", "群遅延", units="ms", color="#94a3b8")
                self.z_plot.getAxis("right").setLabel("位相", units="°", color="#94a3b8")
                gd_clip = np.clip(res.total_group_delay_ms, -5.0, 10.0)
                self.z_total_curve.setData(logf, gd_clip)
                self.z_phase_curve.setData(logf, res.total_phase_deg)
                self.snap_a_z_curve.clear()
                self.z_legend.addItem(self.z_total_curve, "群遅延")
                self.z_legend.addItem(self.z_phase_curve, "位相")
                self.z_plot.setYRange(-2.0, 5.0, padding=0.05)
                self.phase_view.setYRange(-180, 180, padding=0.05)
        elif bot_mode == 2:
            self.csd_image.hide()
            self.snap_a_z_curve.clear()
            self.z_phase_curve.hide()
            self.phase_view.setVisible(False)
            self.z_total_curve.show()
            self.step_curve.show()
            self.z_plot.setXLink(None)
            self._z_bottom_axis.linear_mode = True
            self._z_bottom_axis.setTicks(None)
            self.z_plot.setLabel("bottom", "時間", units="ms", color="#94a3b8")
            self.z_plot.setLabel("left", "正規化振幅", color="#94a3b8")
            self.z_plot.getAxis("right").setLabel("", color="#94a3b8")
            td = compute_impulse_and_step(res)
            self.z_total_curve.setData(td.time_ms, td.impulse)
            self.step_curve.setData(td.time_ms, td.step)
            self.z_legend.addItem(self.z_total_curve, f"インパルス (減衰20dB: {td.ringing_decay_20db_ms:.2f}ms)")
            self.z_legend.addItem(self.step_curve, "ステップ応答")
            if show_drv:
                active_ir_keys = set(td.channel_impulses.keys())
                for k in list(self._channel_z_curves.keys()):
                    if k not in active_ir_keys:
                        item = self._channel_z_curves.pop(k)
                        self.z_legend.removeItem(item)
                        self.z_plot.removeItem(item)
                for idx, (ch_id, ch_ir) in enumerate(td.channel_impulses.items()):
                    color = QColor(CHANNEL_COLORS[idx % len(CHANNEL_COLORS)])
                    color.setAlpha(155)
                    pen = pg.mkPen(color, width=1.1)
                    c = self._channel_z_curves.get(ch_id)
                    if c is None:
                        c = self.z_plot.plot(pen=pen)
                        self._channel_z_curves[ch_id] = c
                    else:
                        c.setPen(pen)
                    c.setData(td.time_ms, ch_ir)
                    self.z_legend.addItem(c, labels.get(ch_id, ch_id))
            self.z_plot.setXRange(0.0, float(td.time_ms[-1]), padding=0.01)
            self.z_plot.setYRange(-1.15, 1.15, padding=0.02)
        else:
            self.z_total_curve.hide()
            self.snap_a_z_curve.clear()
            self.step_curve.hide()
            self.z_phase_curve.hide()
            self.phase_view.setVisible(False)
            self.z_plot.setXLink(self.fr_plot)
            self._z_bottom_axis.linear_mode = False
            self._z_bottom_axis.setTicks([_LOG_TICKS])
            self.z_plot.setLabel("bottom", "周波数", units="Hz", color="#94a3b8")
            self.z_plot.setLabel("left", "減衰時間", units="ms", color="#94a3b8")
            self.z_plot.getAxis("right").setLabel("", color="#94a3b8")
            csd = compute_csd_waterfall(res)
            self.csd_image.setImage(csd.decay_db.T, autoLevels=False, levels=(-45.0, 0.0))
            x0 = float(np.log10(csd.freqs[0]))
            x1 = float(np.log10(csd.freqs[-1]))
            t_max = float(csd.times_ms[-1])
            self.csd_image.setRect(QRectF(x0, 0.0, x1 - x0, t_max))
            self.csd_image.show()
            self.z_plot.setYRange(0.0, t_max, padding=0.01)
            self.z_legend.addItem(self.z_total_curve, f"CSD クリーン度: {csd.resonance_ringing_score_100:.0f}/100 (-45〜0 dB)")

        self._update_phase_view()
        self._refresh_peak_overlays()

    def _on_mouse_moved(self, evt) -> None:
        if self._last_result is None or self._last_logf is None:
            return
        pos = evt[0]
        if self.fr_plot.sceneBoundingRect().contains(pos):
            mp = self.fr_plot.vb.mapSceneToView(pos)
            on_time_axis = False
        elif self.z_plot.sceneBoundingRect().contains(pos):
            mp = self.z_plot.vb.mapSceneToView(pos)
            on_time_axis = self.combo_bot_mode.currentIndex() == 2
        else:
            return

        x = float(mp.x())
        if on_time_axis:
            self.cursor_readout.emit(f"Time: {x:5.2f} ms  |  Amplitude: {float(mp.y()):+.2f}")
            return
        if x < self._last_logf[0] or x > self._last_logf[-1]:
            return
        self.fr_vline.setPos(x)
        self.z_vline.setPos(x)

        freq = 10.0**x
        idx = int(np.searchsorted(self._last_logf, x))
        idx = min(max(idx, 0), len(self._last_logf) - 1)
        spl = float(self._last_result.total_spl_db[idx])
        z_mag = float(self._last_result.total_impedance_ohm[idx])
        z_ph = float(self._last_result.total_impedance_phase_deg[idx])
        gd = float(self._last_result.total_group_delay_ms[idx])
        self.cursor_readout.emit(
            f"Freq: {freq:7.1f} Hz  |  SPL: {spl:5.1f} dB  |  |Z|: {z_mag:5.1f} Ω  |  "
            f"Z∠: {z_ph:+5.1f}°  |  GD: {gd:+.2f} ms"
        )
