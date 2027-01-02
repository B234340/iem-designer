"""Minimal Autodesk Fusion-faithful main window for IEM Designer.

Default startup view mirrors Fusion:
  - Center: Full-screen smooth-shaded 3D canvas with ground grid & ViewCube
  - Left: Compact Browser Tree dock
  - Top: Single slim ribbon toolbar
  - Right Inspector & Bottom FR/Z Plot: Dock widgets CLOSED by default; open on click!
"""

from pathlib import Path
import time
from typing import Optional

import numpy as np
from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QAction, QCloseEvent, QDragEnterEvent, QDropEvent, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDockWidget,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QStyle,
    QTabWidget,
    QToolBar,
    QWidget,
)

from iem_designer import __version__
from iem_designer.data import create_default_project, create_iem_preset, get_target_curve, list_iem_presets
from iem_designer.engine.exporters import export_bom_csv, export_simulation_fr_txt, export_spice_netlist
from iem_designer.engine.io_measurements import find_measurement_file_problems
from iem_designer.engine.layout import (
    audit_driver_layout,
    auto_pack_drivers,
    auto_pack_drivers_checked,
    separate_driver_way,
    separate_drivers_adjacent,
    share_driver_way,
    snap_drivers_adjacent,
)
from iem_designer.engine.report import export_design_report_html
from iem_designer.engine.synthesizer import compute_target_error_stats, simulate_project
from iem_designer.models import IEMProject, transformer_owner_id, with_transformers

from .browser_tree import BrowserTreeWidget
from .driver_editor import DriverEditorWidget
from .i18n import tr
from .icons import make_icon
from .measurement_panel import MeasurementPanel
from .optimize_panel import OptimizePanel
from .plot_panel import PlotPanel
from .shell_3d_widget import Shell3DWidget
from .shell_panel import ShellPanel
from .transform_panel import TransformOverlayWidget
from .workers import FunctionWorker, shutdown_worker

_MAX_HISTORY = 25
_AUTO_UNDO_COALESCE_S = 0.4


class _Document:
    """File identity of an opened project. Undo snapshots share it, so "Save As" updates them all."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = path


class MainWindow(QMainWindow):
    """Clean Fusion-faithful workbench with collapsible Inspector and Plot docks."""

    def __init__(self, project: Optional[IEMProject] = None, language: str = "ja"):
        super().__init__()
        self.project: IEMProject = project or create_default_project()
        self.language: str = language
        self._document = _Document()
        self._undo_stack: list[tuple[IEMProject, _Document]] = []
        self._redo_stack: list[tuple[IEMProject, _Document]] = []
        self._theme: str = "dark"
        self._saved_json: str = self.project.model_dump_json()
        self._dirty: bool = False
        self._last_committed_snapshot: tuple[IEMProject, _Document] = self._snapshot()
        self._last_auto_undo_ts: float = 0.0
        self._pack_worker: Optional[FunctionWorker] = None

        self.setAcceptDrops(True)
        self.setWindowTitle(f"IEM Designer v{__version__} — {self.project.name}")
        self.resize(1500, 900)

        self._build_menu()
        self._build_ribbon_toolbar()

        # Center: full-screen 3D viewport (just like Fusion!)
        self.main_3d_view = Shell3DWidget(self.project)
        self.setCentralWidget(self.main_3d_view)

        # Floating Fusion-style Move / Rotate HUD overlay (hidden until '移動 (M)' is toggled)
        self.transform_hud = TransformOverlayWidget(self.project, parent=self.main_3d_view)
        self.transform_hud.hide()

        # Compact floating mode pill for 3D acoustic wavefront animation
        self.wave_anim_bar = QWidget(self.main_3d_view)
        self.wave_anim_bar.setStyleSheet(
            "background-color: rgba(15, 23, 42, 220); border: 1px solid #22d3ee; border-radius: 6px;"
        )
        wb_lay = QHBoxLayout(self.wave_anim_bar)
        wb_lay.setContentsMargins(6, 3, 6, 3)
        self.combo_wave_mode = QComboBox()
        self.combo_wave_mode.setStyleSheet("border: none; color: #e2e8f0; background: transparent;")
        self.combo_wave_mode.addItem("スイープ (30Hz–16kHz)", "sweep")
        self.combo_wave_mode.addItem("100 Hz (低域)", "100hz")
        self.combo_wave_mode.addItem("1 kHz (中域)", "1khz")
        self.combo_wave_mode.addItem("6 kHz (高域)", "6khz")
        self.combo_wave_mode.addItem("インパルス波", "impulse")
        self.combo_wave_mode.currentIndexChanged.connect(
            lambda _: self.main_3d_view.set_wave_animation_mode(str(self.combo_wave_mode.currentData()))
        )
        wb_lay.addWidget(self.combo_wave_mode)
        self.wave_anim_bar.adjustSize()
        self.wave_anim_bar.hide()

        self.main_3d_view._resize_hook = self._position_transform_hud

        # Coalescing timer for 2D ortho plot refresh during high-frequency 3D drags
        self._layout_refresh_timer = QTimer(self)
        self._layout_refresh_timer.setSingleShot(True)
        self._layout_refresh_timer.setInterval(60)

        # Left Dock: compact Browser Tree (visible by default)
        self.browser_tree = BrowserTreeWidget(self.project)
        self.browser_dock = QDockWidget("ブラウザ", self)
        self.browser_dock.setWidget(self.browser_tree)
        self.browser_dock.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetMovable | QDockWidget.DockWidgetFeature.DockWidgetClosable
        )
        self.browser_dock.setMinimumWidth(190)
        self.browser_dock.setMaximumWidth(260)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.browser_dock)

        # Right Dock: Context Inspector Tabs (HIDDEN at startup to stay clean like Fusion!)
        self.tabs = QTabWidget()
        self.driver_editor = DriverEditorWidget(
            self.project,
            get_shell_summary=lambda: self.shell_panel._shell_summary,
        )
        self.measurement_panel = MeasurementPanel(
            self.project,
            get_shell_summary=lambda: self.shell_panel._shell_summary,
        )
        self.optimize_panel = OptimizePanel(
            self.project,
            get_target_info=lambda: (
                self.measurement_panel.target_curve_name(),
                self.measurement_panel.target_offset_db(),
            ),
            get_shell_summary=lambda: self.shell_panel._shell_summary,
        )
        self.shell_panel = ShellPanel(self.project)

        self.tabs.addTab(self.driver_editor, "")
        self.tabs.addTab(self.optimize_panel, "")
        self.tabs.addTab(self.measurement_panel, "")
        self.tabs.addTab(self.shell_panel, "")

        self.inspector_dock = QDockWidget("インスペクタ", self)
        self.inspector_dock.setWidget(self.tabs)
        self.inspector_dock.setMinimumWidth(390)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.inspector_dock)
        self.inspector_dock.hide()

        # Bottom Dock: Live FR/Z Plot (HIDDEN at startup; open with one click on 'FRグラフ'!)
        self.plot_panel = PlotPanel()
        self.plot_dock = QDockWidget("周波数特性 & インピーダンス (FR / Z)", self)
        self.plot_dock.setWidget(self.plot_panel)
        self.plot_dock.setMinimumHeight(300)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.plot_dock)
        self.plot_dock.visibilityChanged.connect(lambda vis: self.act_tb_plot.setChecked(vis))
        self.plot_dock.hide()

        # Wire signals
        self.browser_tree.channel_selected.connect(self._on_browser_channel_selected)
        self.browser_tree.channels_selected.connect(self._on_browser_channels_selected)
        self.browser_tree.channel_edit_requested.connect(self._on_browser_channel_edit_requested)
        self.browser_tree.channel_toggled.connect(self._on_browser_channel_toggled)
        self.browser_tree.section_selected.connect(self._open_inspector_tab)
        self.browser_tree.move_channel_requested.connect(self._start_move_for_channel_index)
        self.browser_tree.share_way_requested.connect(
            lambda idxs: self._share_way_for_ids([self.project.channels[i].id for i in idxs if 0 <= i < len(self.project.channels)])
        )
        self.browser_tree.separate_way_requested.connect(
            lambda idxs: self._separate_way_for_ids([self.project.channels[i].id for i in idxs if 0 <= i < len(self.project.channels)])
        )
        self.browser_tree.adjacent_snap_requested.connect(
            lambda idxs, mode: self._snap_adjacent_for_ids([self.project.channels[i].id for i in idxs if 0 <= i < len(self.project.channels)], mode)
        )
        self.browser_tree.separate_adjacent_requested.connect(
            lambda idxs: self._separate_adjacent_for_ids([self.project.channels[i].id for i in idxs if 0 <= i < len(self.project.channels)])
        )

        self.main_3d_view.driver_selected.connect(self._on_3d_driver_selected)
        self.main_3d_view.selection_changed.connect(self._on_3d_selection_changed)
        self.main_3d_view.driver_moved.connect(self._on_3d_driver_moved)
        self.main_3d_view.drag_started.connect(lambda _cid: self._push_undo())
        self.main_3d_view.context_menu_requested.connect(self._show_3d_context_menu)
        self.main_3d_view.nozzle_plane_picked.connect(self._on_nozzle_plane_picked)
        self.main_3d_view.wave_anim_tick.connect(self.plot_panel.set_anim_cursor)
        self._selected_channel_ids: list[str] = []

        self._esc_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        self._esc_shortcut.activated.connect(self._exit_move_mode)

        # Permanent Fusion-style status bar (mode badge + mouse/shortcut hints)
        self.lbl_mode_badge = QLabel("  選択モード  ")
        self.lbl_mode_badge.setStyleSheet(
            "background-color: #334155; color: #e2e8f0; border-radius: 3px; font-weight: bold; padding: 1px 6px;"
        )
        self.lbl_nav_hints = QLabel(
            "左ドラッグ: 回転 | 右ドラッグ: パン | Ctrl+クリック: 複数選択 | 右クリック: メニュー | M: 移動 | P: 出力面"
        )
        self.lbl_nav_hints.setStyleSheet("color: #94a3b8; font-size: 11px; padding-right: 8px;")
        self.lbl_file_warning = QLabel()
        self.lbl_file_warning.setStyleSheet(
            "background-color: #b45309; color: #ffffff; border-radius: 3px; font-weight: bold; padding: 1px 6px;"
        )
        self.lbl_file_warning.hide()
        self._file_problems: list[str] = []
        self._file_problem_box: Optional[QMessageBox] = None
        self.statusBar().addPermanentWidget(self.lbl_file_warning)
        self.statusBar().addPermanentWidget(self.lbl_mode_badge)
        self.statusBar().addPermanentWidget(self.lbl_nav_hints)

        self.transform_hud.transform_changed.connect(self._on_hud_transform_changed)
        self.transform_hud.channel_switched.connect(self._on_hud_channel_switched)
        self.transform_hud.auto_pack_requested.connect(self._run_auto_pack)
        self.transform_hud.closed_by_user.connect(lambda: self.act_tb_move.setChecked(False))

        self.driver_editor.project_changed.connect(self._on_project_mutated)
        self.measurement_panel.settings_changed.connect(self.recalculate)
        self.measurement_panel.tolerance_ready.connect(self.plot_panel.set_tolerance_band)
        self.measurement_panel.sweep_overlays_ready.connect(self.plot_panel.set_sweep_overlays)
        self.measurement_panel.project_updated.connect(self._on_project_replaced)
        self.optimize_panel.project_replaced.connect(self._on_project_replaced)
        self.optimize_panel.reference_loaded.connect(self.measurement_panel.add_measurement_file)
        self.shell_panel.nozzle_applied.connect(self._on_nozzle_applied)
        self.shell_panel.pick_plane_requested.connect(lambda: self.act_tb_plane_pick.setChecked(True))
        self._pending_bore_sync_id: Optional[str] = None
        self._layout_refresh_timer.timeout.connect(self._on_layout_refresh_timeout)
        self.plot_panel.cursor_readout.connect(self.statusBar().showMessage)
        self.plot_panel.peak_edit_toggled.connect(self._on_peak_edit_toggled)
        self.plot_panel.peak_selected.connect(self.optimize_panel.select_detected_peak)
        self.plot_panel.peak_edit_dragged.connect(self.optimize_panel.apply_peak_drag)
        self.optimize_panel.peak_preview_changed.connect(self.plot_panel.set_peak_edit_state)
        self.plot_panel.region_edit_toggled.connect(self._on_region_edit_toggled)
        self.plot_panel.region_bounds_changed.connect(self.optimize_panel.set_region_bounds_from_plot)
        self.optimize_panel.region_preview_changed.connect(self.plot_panel.set_region_edit_state)

        self.set_language(self.language)
        self._sync_main_3d()
        self.recalculate()

    def _build_menu(self) -> None:
        menu_bar = self.menuBar()
        self.file_menu = menu_bar.addMenu("")

        self.act_new = QAction("", self)
        self.act_new.triggered.connect(self._new_project)
        self.file_menu.addAction(self.act_new)

        self.preset_menu = self.file_menu.addMenu("IEM 構成テンプレート (Presets)")
        for p_name in list_iem_presets():
            act_p = QAction(p_name, self)
            act_p.triggered.connect(lambda _=False, n=p_name: self._load_preset_project(n))
            self.preset_menu.addAction(act_p)

        self.act_open = QAction("", self)
        self.act_open.triggered.connect(self._open_project)
        self.file_menu.addAction(self.act_open)

        self.file_menu.addSeparator()

        self.act_save = QAction("", self)
        self.act_save.setShortcut(QKeySequence.StandardKey.Save)
        self.act_save.triggered.connect(self._save_project)
        self.file_menu.addAction(self.act_save)

        self.act_save_as = QAction("", self)
        self.act_save_as.triggered.connect(self._save_project_as)
        self.file_menu.addAction(self.act_save_as)

        self.file_menu.addSeparator()

        self.act_spice = QAction("", self)
        self.act_spice.triggered.connect(self._quick_export_spice)
        self.file_menu.addAction(self.act_spice)

        self.act_bom = QAction("", self)
        self.act_bom.triggered.connect(self._quick_export_bom)
        self.file_menu.addAction(self.act_bom)

        self.act_fr = QAction("", self)
        self.act_fr.triggered.connect(self._quick_export_fr)
        self.file_menu.addAction(self.act_fr)

        self.act_report = QAction("設計仕様書レポート出力 (.html)...", self)
        self.act_report.triggered.connect(self._quick_export_report)
        self.file_menu.addAction(self.act_report)

        self.view_menu = menu_bar.addMenu("表示 / View")
        for label, mode in (("3Dキャンバスのみ", "3d"), ("作業パネルを全て表示", "split")):
            a = QAction(label, self)
            a.triggered.connect(lambda _=False, m=mode: self.set_workspace_mode(m))
            self.view_menu.addAction(a)
        self.view_menu.addSeparator()
        act_dark = QAction("Fusion Dark テーマ", self)
        act_dark.triggered.connect(lambda: self.set_theme("dark"))
        act_light = QAction("Fusion Light テーマ", self)
        act_light.triggered.connect(lambda: self.set_theme("light"))
        self.view_menu.addAction(act_dark)
        self.view_menu.addAction(act_light)

        self.lang_menu = menu_bar.addMenu("")
        act_ja = QAction("日本語 (Japanese)", self)
        act_ja.triggered.connect(lambda: self.set_language("ja"))
        act_en = QAction("English (英語)", self)
        act_en.triggered.connect(lambda: self.set_language("en"))
        self.lang_menu.addAction(act_ja)
        self.lang_menu.addAction(act_en)

        self.help_menu = menu_bar.addMenu("")
        self.act_about = QAction("", self)
        self.act_about.triggered.connect(self._show_about)
        self.help_menu.addAction(self.act_about)

    def _build_ribbon_toolbar(self) -> None:
        tb = QToolBar("Fusion Ribbon", self)
        tb.setMovable(False)
        tb.setIconSize(QSize(16, 16))
        tb.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, tb)
        self._tb_icon_actions: list[tuple[QAction, str]] = []

        def _add_btn(
            icon_name: str,
            text: str,
            slot,
            tip: str = "",
            shortcut: str | None = None,
            checkable: bool = False,
            checked: bool = False,
        ) -> QAction:
            act = QAction(make_icon(icon_name, "#cbd5e1", 18), text, self)
            act.setCheckable(checkable)
            act.setChecked(checked)
            act.triggered.connect(slot)
            if tip:
                act.setToolTip(tip)
            if shortcut:
                act.setShortcut(QKeySequence(shortcut))
            tb.addAction(act)
            self._tb_icon_actions.append((act, icon_name))
            return act

        self.act_tb_undo = _add_btn("undo", "", self.undo_project, "元に戻す (Ctrl+Z)", "Ctrl+Z")
        self.act_tb_redo = _add_btn("redo", "", self.redo_project, "やり直す (Ctrl+Y)", "Ctrl+Y")
        self.act_tb_undo.setEnabled(False)
        self.act_tb_redo.setEnabled(False)
        _add_btn("save", "保存", self._save_project, "設計を保存 (Ctrl+S)")
        tb.addSeparator()

        # Engineering workflow order (left -> right)
        _add_btn("shell", "シェル", lambda: self._open_inspector_tab(3), "STEP読込・自動配置・Fusion出力")
        _add_btn("driver", "ドライバ", lambda: self._open_inspector_tab(0), "ドライバ・音量・音道・ダンパーを編集")
        self.act_tb_move = _add_btn(
            "move",
            "移動 (M)",
            lambda _=False: None,
            "3軸座標・回転ギズモと精密移動パネルを開閉 (M)",
            shortcut="M",
            checkable=True,
            checked=False,
        )
        self.act_tb_move.toggled.connect(self._toggle_move_hud)
        self.act_tb_autopack = _add_btn("autopack", "自動配置", self._run_auto_pack, "全ドライバをシェル内部へ干渉ゼロで自動配置")
        self.act_tb_plane_pick = _add_btn(
            "plane",
            "出力面",
            lambda _=False: None,
            "3Dモデルの面をクリックして音導管の出力平面を一致させる (P)",
            shortcut="P",
            checkable=True,
            checked=False,
        )
        self.act_tb_plane_pick.toggled.connect(self._toggle_plane_pick_mode)
        _add_btn("optimize", "最適化", lambda: self._open_inspector_tab(1), "自動最適化・実機IEM再現・回路図")
        _add_btn("measure", "検証", lambda: self._open_inspector_tab(2), "ターゲット比較・公差解析・PEQ")
        tb.addSeparator()

        # View toggles
        self.act_tb_xray = _add_btn(
            "xray",
            "透視",
            self._toggle_xray,
            "ON: 半透明で内部ドライバを表示 / OFF: 光沢ソリッドボディ",
            checkable=True,
            checked=True,
        )
        self.act_tb_section = _add_btn(
            "section",
            "断面",
            self._toggle_section,
            "シェルを半分にカットしてソリッド状態の内部ドライバと音道を確認",
            checkable=True,
            checked=False,
        )
        self.act_tb_plot = _add_btn(
            "chart",
            "FR",
            lambda checked: self.plot_dock.setVisible(checked),
            "周波数特性 & インピーダンスグラフを開閉",
            checkable=True,
            checked=False,
        )
        self.act_tb_wave_anim = _add_btn(
            "play",
            "音波 (A)",
            lambda _=False: None,
            "3D音導管の音波伝搬・クロスオーバー分担アニメーションを再生/停止 (A)",
            shortcut="A",
            checkable=True,
            checked=False,
        )
        self.act_tb_wave_anim.toggled.connect(self._toggle_wave_animation)
        tb.addSeparator()

        # Verification & export
        _add_btn("play", "試聴", lambda: self.measurement_panel._play_audition(True), "このIEMの音をピンクノイズで試聴")
        _add_btn("export", "出力", self._quick_export_report, "HTML設計仕様書レポートを出力")

    def _toggle_xray(self, checked: bool) -> None:
        self.main_3d_view.set_xray_mode(checked)

    def _toggle_section(self, checked: bool) -> None:
        if checked and self.act_tb_xray.isChecked():
            self.act_tb_xray.setChecked(False)
            self.main_3d_view.set_xray_mode(False)
        self.main_3d_view.set_section_mode(checked)

    def _position_transform_hud(self) -> None:
        hud = self.transform_hud
        hud.adjustSize()
        x = max(self.main_3d_view.width() - hud.width() - 16, 10)
        y = max(self.main_3d_view.height() - hud.height() - 16, 44)
        hud.move(x, y)
        self.wave_anim_bar.adjustSize()
        self.wave_anim_bar.move(12, 46)

    def _toggle_wave_animation(self, checked: bool) -> None:
        self.wave_anim_bar.setVisible(checked)
        self.wave_anim_bar.adjustSize()
        self.wave_anim_bar.move(12, 46)
        if checked and not self.act_tb_xray.isChecked() and not self.act_tb_section.isChecked():
            self.act_tb_xray.setChecked(True)
            self.main_3d_view.set_xray_mode(True)
        self.main_3d_view.set_wave_animation(checked, mode=str(self.combo_wave_mode.currentData()))
        if not checked:
            self.plot_panel.clear_anim_cursor()

    def _toggle_move_hud(self, checked: bool) -> None:
        if checked and self.act_tb_plane_pick.isChecked():
            self.act_tb_plane_pick.setChecked(False)
        self.main_3d_view.set_move_mode(checked)
        if checked:
            self.lbl_mode_badge.setText("  移動モード — Escで終了  ")
            self.lbl_mode_badge.setStyleSheet(
                "background-color: #ca8a04; color: #0f172a; border-radius: 3px; font-weight: bold; padding: 1px 6px;"
            )
            if not self.main_3d_view.xray_mode:
                self.act_tb_xray.setChecked(True)
                self.main_3d_view.set_xray_mode(True)
            if not self.main_3d_view._selected_channel_id:
                first_ch = next((c for c in self.project.channels if c.enabled), None)
                if first_ch is not None:
                    self.main_3d_view.set_selected_channel_id(first_ch.id)
                    self.transform_hud.set_channel_by_id(first_ch.id)
            else:
                self.transform_hud.set_channel_by_id(self.main_3d_view._selected_channel_id)
            self._position_transform_hud()
            self.transform_hud.show()
            self.transform_hud.raise_()
        else:
            self.lbl_mode_badge.setText("  選択モード  ")
            self.lbl_mode_badge.setStyleSheet(
                "background-color: #334155; color: #e2e8f0; border-radius: 3px; font-weight: bold; padding: 1px 6px;"
            )
            self.transform_hud.hide()
        self.main_3d_view.update()

    def _toggle_plane_pick_mode(self, checked: bool) -> None:
        if checked and self.act_tb_move.isChecked():
            self.act_tb_move.setChecked(False)
        self.main_3d_view.set_plane_pick_mode(checked)
        if checked:
            self.lbl_mode_badge.setText("  出力平面選択 — Escで終了  ")
            self.lbl_mode_badge.setStyleSheet(
                "background-color: #0891b2; color: #f8fafc; border-radius: 3px; font-weight: bold; padding: 1px 6px;"
            )
            self.statusBar().showMessage("出力平面選択: 3Dモデルの平面をクリックして音導管出口を一致させてください (Escでキャンセル)")
        else:
            self.lbl_mode_badge.setText("  選択モード  ")
            self.lbl_mode_badge.setStyleSheet(
                "background-color: #334155; color: #e2e8f0; border-radius: 3px; font-weight: bold; padding: 1px 6px;"
            )
            self.statusBar().showMessage("選択モード")
        self.main_3d_view.update()

    def _on_nozzle_plane_picked(self, center_xyz: list[float], normal_xyz: list[float]) -> None:
        self._push_undo()
        self.project.shell.nozzle_exit_mm = [round(float(v), 2) for v in center_xyz[:3]]
        self.project.shell.nozzle_normal_mm = [round(float(v), 4) for v in normal_xyz[:3]]
        if self.act_tb_plane_pick.isChecked():
            self.act_tb_plane_pick.setChecked(False)
        self._sync_main_3d()
        self.shell_panel._updating = True
        self.shell_panel.spin_nx.setValue(self.project.shell.nozzle_exit_mm[0])
        self.shell_panel.spin_ny.setValue(self.project.shell.nozzle_exit_mm[1])
        self.shell_panel.spin_nz.setValue(self.project.shell.nozzle_exit_mm[2])
        self.shell_panel._updating = False
        self.shell_panel.refresh_layout_only()
        self.recalculate()
        c = self.project.shell.nozzle_exit_mm
        n = self.project.shell.nozzle_normal_mm
        self.statusBar().showMessage(
            f"出力平面を一致させました: 中心 ({c[0]:.2f}, {c[1]:.2f}, {c[2]:.2f}) mm / 法線 ({n[0]:+.3f}, {n[1]:+.3f}, {n[2]:+.3f})"
        )

    def _exit_move_mode(self) -> None:
        if self.act_tb_move.isChecked():
            self.act_tb_move.setChecked(False)
        if self.act_tb_plane_pick.isChecked():
            self.act_tb_plane_pick.setChecked(False)

    def _start_move_for_channel_index(self, row: int) -> None:
        if 0 <= row < len(self.project.channels):
            self._start_move_for_channel_id(self.project.channels[row].id)

    def _start_move_for_channel_id(self, ch_id: str) -> None:
        self.main_3d_view.set_selected_channel_id(ch_id)
        self.transform_hud.set_channel_by_id(ch_id)
        self.driver_editor.select_channel_by_id(transformer_owner_id(ch_id))
        idx = next((i for i, c in enumerate(with_transformers(self.project.channels)) if c.id == ch_id), 0)
        self.shell_panel.combo_ch.setCurrentIndex(idx)
        if self.act_tb_move.isChecked():
            self._toggle_move_hud(True)
        else:
            self.act_tb_move.setChecked(True)

    def _run_auto_pack(self) -> None:
        if self._pack_worker is not None and self._pack_worker.isRunning():
            self.statusBar().showMessage("自動配置を実行中です...")
            return
        self.statusBar().showMessage("自動配置を計算中...")
        snap = self.project.model_copy(deep=True)
        summary = self.shell_panel._shell_summary
        sync_bore = self.transform_hud.chk_auto_sync_bore.isChecked()

        def _work():
            return auto_pack_drivers_checked(snap, summary)

        def _on_done(result) -> None:
            ok, packed, msg = result
            if not ok:
                self.statusBar().showMessage(msg)
                QMessageBox.warning(self, "自動配置を中止しました", msg)
                return
            self._push_undo()
            if sync_bore:
                audit = audit_driver_layout(packed, self.shell_panel._shell_summary)
                if audit.shared_nozzle_length_mm is not None:
                    packed.shared_nozzle.length_mm = round(float(audit.shared_nozzle_length_mm), 2)
                for ch in packed.channels:
                    new_len = audit.channel_bore_lengths_mm.get(ch.id)
                    if ch.enabled and new_len is not None and ch.acoustic.tubes:
                        total_old = sum(float(t.length_mm) for t in ch.acoustic.tubes)
                        if total_old > 1e-3 and len(ch.acoustic.tubes) > 1:
                            scale = float(new_len) / total_old
                            for t in ch.acoustic.tubes:
                                t.length_mm = round(max(float(t.length_mm) * scale, 0.5), 2)
                        else:
                            ch.acoustic.tubes[0].length_mm = round(max(float(new_len), 0.5), 2)
            self._apply_project_no_history(packed)
            final_audit = audit_driver_layout(self.project, self.shell_panel._shell_summary)
            n_col = len(final_audit.collisions)
            n_oob = len(final_audit.out_of_bounds)
            self.statusBar().showMessage(f"自動配置完了: 干渉 {n_col} 件 / 外壁超過 {n_oob} 件")

        def _on_fail(err: str) -> None:
            self.statusBar().showMessage(f"自動配置エラー: {err}")
            QMessageBox.warning(self, "自動配置エラー", err)

        self._pack_worker = FunctionWorker(_work, self)
        self._pack_worker.finished_ok.connect(_on_done)
        self._pack_worker.failed.connect(_on_fail)
        self._pack_worker.start()

    def _share_way_for_ids(self, ch_ids: list[str]) -> None:
        if len(ch_ids) < 2:
            return
        self._push_undo()
        grp = share_driver_way(self.project, ch_ids, sync_crossover=True)
        self.driver_editor.set_project(self.project)
        self.browser_tree.refresh()
        self.browser_tree.select_channel_indices([i for i, c in enumerate(self.project.channels) if c.id in ch_ids])
        self._on_project_mutated()
        self.statusBar().showMessage(f"{len(ch_ids)} ドライバを [{grp}] としてWay共有・ネットワーク同期しました")

    def _separate_way_for_ids(self, ch_ids: list[str]) -> None:
        if not ch_ids:
            return
        self._push_undo()
        separate_driver_way(self.project, ch_ids)
        self.driver_editor.set_project(self.project)
        self.browser_tree.refresh()
        self.browser_tree.select_channel_indices([i for i, c in enumerate(self.project.channels) if c.id in ch_ids])
        self._on_project_mutated()
        self.statusBar().showMessage(f"{len(ch_ids)} ドライバを独立音道 (Direct) に分離しました")

    def _snap_adjacent_for_ids(self, ch_ids: list[str], mode: str = "side") -> None:
        if len(ch_ids) < 2:
            return
        self._push_undo()
        moved = snap_drivers_adjacent(self.project, ch_ids, mode=mode, gap_mm=0.15)
        self.transform_hud.sync_from_model()
        self.browser_tree.refresh()
        self.browser_tree.select_channel_indices([i for i, c in enumerate(self.project.channels) if c.id in ch_ids])
        audit = audit_driver_layout(self.project, self.shell_panel._shell_summary)
        self.shell_panel.refresh_layout_only(audit=audit)
        self._sync_main_3d(audit=audit)
        self.recalculate()
        lbl = "横並び" if mode == "side" else "上下スタック"
        self.statusBar().showMessage(f"隣接配置完了 ({lbl}): {', '.join(moved)}")

    def _separate_adjacent_for_ids(self, ch_ids: list[str]) -> None:
        if not ch_ids:
            return
        self._push_undo()
        separate_drivers_adjacent(self.project, ch_ids)
        self.browser_tree.refresh()
        self.browser_tree.select_channel_indices([i for i, c in enumerate(self.project.channels) if c.id in ch_ids])
        audit = audit_driver_layout(self.project, self.shell_panel._shell_summary)
        self.shell_panel.refresh_layout_only(audit=audit)
        self._sync_main_3d(audit=audit)
        self.recalculate()
        self.statusBar().showMessage(f"{len(ch_ids)} ドライバの隣接配置を解除しました")

    def _show_3d_context_menu(self, global_pos, ch_id: Optional[str]) -> None:
        menu = QMenu(self)
        # Sharing a Way or bonding side by side applies to drivers only; a transformer stands for its driver
        ch_id = transformer_owner_id(ch_id) if ch_id else ch_id
        sel_ids = list(dict.fromkeys(transformer_owner_id(i) for i in self._selected_channel_ids))
        if not sel_ids and ch_id:
            sel_ids = [ch_id]
        target_ch = next((c for c in self.project.channels if c.id == ch_id), None)
        if target_ch is None and sel_ids:
            target_ch = next((c for c in self.project.channels if c.id == sel_ids[-1]), None)
        if target_ch is None:
            target_ch = next((c for c in self.project.channels if c.enabled), None)

        has_adj_sel = any(
            c.id in sel_ids and bool(c.placement.adjacent_group)
            for c in self.project.channels
        )
        if len(sel_ids) >= 2:
            act_share = menu.addAction(f"Wayを共有（音道合流・ネットワーク同期） [{len(sel_ids)}基]")
            act_share.triggered.connect(lambda _=False, ids=sel_ids: self._share_way_for_ids(ids))
            act_sep = menu.addAction("Wayを分離（独立音道）")
            act_sep.triggered.connect(lambda _=False, ids=sel_ids: self._separate_way_for_ids(ids))
            menu.addSeparator()
            act_adj_side = menu.addAction("ドライバを隣接配置（横並び）")
            act_adj_side.triggered.connect(lambda _=False, ids=sel_ids: self._snap_adjacent_for_ids(ids, "side"))
            act_adj_stack = menu.addAction("ドライバを隣接配置（上下スタック）")
            act_adj_stack.triggered.connect(lambda _=False, ids=sel_ids: self._snap_adjacent_for_ids(ids, "stack"))
            if has_adj_sel:
                act_adj_sep = menu.addAction("隣接配置を解除")
                act_adj_sep.triggered.connect(lambda _=False, ids=sel_ids: self._separate_adjacent_for_ids(ids))
            menu.addSeparator()
        elif target_ch is not None and (
            target_ch.acoustic.merge_group not in ("", "Direct") or bool(target_ch.placement.adjacent_group)
        ):
            if target_ch.acoustic.merge_group not in ("", "Direct"):
                act_sep_one = menu.addAction(f"Wayを分離（独立音道） — {target_ch.acoustic.merge_group}")
                act_sep_one.triggered.connect(lambda _=False, ids=[target_ch.id]: self._separate_way_for_ids(ids))
            if target_ch.placement.adjacent_group:
                act_adj_sep_one = menu.addAction(f"隣接配置を解除 — {target_ch.placement.adjacent_group}")
                act_adj_sep_one.triggered.connect(lambda _=False, ids=[target_ch.id]: self._separate_adjacent_for_ids(ids))
            menu.addSeparator()

        if target_ch is not None:
            if self.act_tb_move.isChecked():
                act_move = menu.addAction("移動を終了 (Esc)")
                act_move.triggered.connect(self._exit_move_mode)
            else:
                act_move = menu.addAction(f"移動 / 回転 (M) — {target_ch.label}")
                act_move.triggered.connect(lambda _=False, cid=target_ch.id: self._start_move_for_channel_id(cid))

            def _reset_rot(cid: str = target_ch.id) -> None:
                c = next((x for x in self.project.channels if x.id == cid), None)
                if c is None:
                    return
                self._push_undo()
                c.placement.rot_x_deg = 0.0
                c.placement.rot_y_deg = 0.0
                c.placement.yaw_deg = 0.0
                self.transform_hud.sync_from_model()
                self._on_hud_transform_changed(cid)

            act_reset = menu.addAction("回転をリセット")
            act_reset.triggered.connect(_reset_rot)
            act_edit = menu.addAction("ドライバを編集...")
            act_edit.triggered.connect(lambda _=False, cid=target_ch.id: (self._open_inspector_tab(0), self.driver_editor.select_channel_by_id(cid)))
            menu.addSeparator()

        act_pack = menu.addAction("ドライバを自動配置")
        act_pack.triggered.connect(self._run_auto_pack)
        act_plane = menu.addAction("音導管の出力平面を選択 (P)")
        act_plane.triggered.connect(lambda: self.act_tb_plane_pick.setChecked(True))
        act_fit = menu.addAction("全体表示 (Fit)")
        act_fit.triggered.connect(self.main_3d_view.fit_view)
        act_xray = menu.addAction("透視表示を切替")
        act_xray.triggered.connect(self.act_tb_xray.trigger)
        act_sec = menu.addAction("断面カット表示を切替")
        act_sec.triggered.connect(self.act_tb_section.trigger)
        menu.exec(global_pos)

    def _on_hud_transform_changed(self, ch_id: str) -> None:
        audit = audit_driver_layout(self.project, self.shell_panel._shell_summary)
        self.main_3d_view.update_collisions({name for pair in audit.collisions for name in pair})
        self._pending_bore_sync_id = ch_id
        self._layout_refresh_timer.start()

    def _on_layout_refresh_timeout(self) -> None:
        audit = audit_driver_layout(self.project, self.shell_panel._shell_summary)
        self.shell_panel.refresh_layout_only(audit=audit)
        if self._pending_bore_sync_id and self.transform_hud.chk_auto_sync_bore.isChecked():
            ch_id = self._pending_bore_sync_id
            self._pending_bore_sync_id = None
            if audit.shared_nozzle_length_mm is not None:
                self.project.shared_nozzle.length_mm = round(float(audit.shared_nozzle_length_mm), 2)
            new_len = audit.channel_bore_lengths_mm.get(ch_id)
            ch = next((c for c in self.project.channels if c.id == ch_id), None)
            if ch is not None and new_len is not None and ch.acoustic.tubes:
                total_old = sum(float(t.length_mm) for t in ch.acoustic.tubes)
                if total_old > 1e-3 and len(ch.acoustic.tubes) > 1:
                    scale = float(new_len) / total_old
                    for t in ch.acoustic.tubes:
                        t.length_mm = round(max(float(t.length_mm) * scale, 0.5), 2)
                else:
                    ch.acoustic.tubes[0].length_mm = round(max(float(new_len), 0.5), 2)
                self.recalculate()
        else:
            self._pending_bore_sync_id = None

    def _on_hud_channel_switched(self, ch_id: str) -> None:
        self.main_3d_view.set_selected_channel_id(ch_id)
        self.driver_editor.select_channel_by_id(transformer_owner_id(ch_id))
        idx = next((i for i, c in enumerate(with_transformers(self.project.channels)) if c.id == ch_id), 0)
        self.shell_panel.combo_ch.setCurrentIndex(idx)

    def _open_inspector_tab(self, tab_idx: int) -> None:
        self.tabs.setCurrentIndex(tab_idx)
        self.inspector_dock.show()
        self.inspector_dock.raise_()
        # Auto-open FR/Z graph when entering acoustic design tabs (0=Driver, 1=Optimize, 2=Measure)
        if tab_idx in (0, 1, 2) and not self.plot_dock.isVisible():
            self.plot_dock.show()

    def set_workspace_mode(self, mode: str) -> None:
        """Switch dock visibility: '3d' (clean Fusion canvas) or 'split'/'plot' (with docks)."""
        if mode == "3d":
            self.inspector_dock.hide()
            self.plot_dock.hide()
        else:
            self.inspector_dock.show()
            self.plot_dock.show()

    def set_theme(self, theme: str) -> None:
        """Toggle between 'dark' (Fusion Dark) and 'light' (Fusion Light) QSS themes."""
        from .app import DARK_STYLESHEET, LIGHT_STYLESHEET

        self._theme = "light" if theme == "light" else "dark"
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(LIGHT_STYLESHEET if self._theme == "light" else DARK_STYLESHEET)
        self.main_3d_view.set_theme(self._theme)
        self.plot_panel.set_theme(self._theme)
        self.transform_hud.set_theme(self._theme)
        icon_col = "#334155" if self._theme == "light" else "#cbd5e1"
        for act, icon_name in getattr(self, "_tb_icon_actions", []):
            act.setIcon(make_icon(icon_name, icon_col, 18))

    @property
    def _current_file(self) -> Optional[Path]:
        return self._document.path

    def _snapshot(self) -> tuple[IEMProject, _Document]:
        return self.project.model_copy(deep=True), self._document

    def _open_document(self, project: IEMProject, path: Optional[Path] = None) -> None:
        """Switch to another project; undo returns to the previous one and to its own file."""
        self._push_undo()
        self._document = _Document(path)
        self._saved_json = project.model_dump_json()
        self._dirty = False
        self._apply_project_no_history(project)
        self._last_committed_snapshot = self._snapshot()
        self._refresh_title()

    def _restore_snapshot(self, snapshot: tuple[IEMProject, _Document]) -> None:
        project, self._document = snapshot
        self._apply_project_no_history(project)
        self._last_committed_snapshot = self._snapshot()
        self._dirty = self.project.model_dump_json() != self._saved_json
        self._refresh_title()

    def _refresh_title(self) -> None:
        mark = " *" if self._dirty else ""
        fname = f" [{self._current_file.name}]" if self._current_file is not None else ""
        self.setWindowTitle(f"IEM Designer v{__version__} — {self.project.name}{fname}{mark}")

    def _record_auto_undo_if_needed(self) -> None:
        """Push previous committed snapshot into undo stack for in-place widget edits (coalesced)."""
        now = time.monotonic()
        cur_json = self.project.model_dump_json()
        prev_json = self._last_committed_snapshot[0].model_dump_json()
        if cur_json != prev_json:
            if (now - self._last_auto_undo_ts) >= _AUTO_UNDO_COALESCE_S:
                self._undo_stack.append(self._last_committed_snapshot)
                if len(self._undo_stack) > _MAX_HISTORY:
                    self._undo_stack.pop(0)
                self._redo_stack.clear()
                self.act_tb_undo.setEnabled(True)
                self.act_tb_redo.setEnabled(False)
            self._last_auto_undo_ts = now
            self._last_committed_snapshot = self._snapshot()
        self._dirty = cur_json != self._saved_json
        self._refresh_title()

    def _push_undo(self) -> None:
        self._undo_stack.append(self._snapshot())
        if len(self._undo_stack) > _MAX_HISTORY:
            self._undo_stack.pop(0)
        self._redo_stack.clear()
        self._last_auto_undo_ts = 0.0
        self.act_tb_undo.setEnabled(True)
        self.act_tb_redo.setEnabled(False)

    def _shutdown_all_workers(self) -> None:
        shutdown_worker(self._pack_worker, timeout_ms=3000)
        for panel in (self.optimize_panel, self.shell_panel, self.measurement_panel):
            fn = getattr(panel, "shutdown_worker", None)
            if callable(fn):
                fn()

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        if self._dirty:
            reply = QMessageBox.question(
                self,
                "未保存の変更",
                f"プロジェクト「{self.project.name}」に未保存の変更があります。保存しますか？",
                QMessageBox.StandardButton.Save
                | QMessageBox.StandardButton.Discard
                | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Save,
            )
            if reply == QMessageBox.StandardButton.Cancel:
                event.ignore()
                return
            if reply == QMessageBox.StandardButton.Save:
                if not self._save_project():
                    event.ignore()
                    return
        self._shutdown_all_workers()
        super().closeEvent(event)

    def undo_project(self) -> None:
        if not self._undo_stack:
            return
        self._redo_stack.append(self._snapshot())
        prev = self._undo_stack.pop()
        self.act_tb_undo.setEnabled(bool(self._undo_stack))
        self.act_tb_redo.setEnabled(True)
        self._restore_snapshot(prev)

    def redo_project(self) -> None:
        if not self._redo_stack:
            return
        self._undo_stack.append(self._snapshot())
        nxt = self._redo_stack.pop()
        self.act_tb_undo.setEnabled(True)
        self.act_tb_redo.setEnabled(bool(self._redo_stack))
        self._restore_snapshot(nxt)

    def _on_browser_channels_selected(self, rows: list[int]) -> None:
        ids = [self.project.channels[r].id for r in rows if 0 <= r < len(self.project.channels)]
        self._selected_channel_ids = ids
        self.main_3d_view.set_selected_channel_ids(ids)
        if len(ids) >= 2:
            self.statusBar().showMessage(f"複数選択: {len(ids)} ドライバ — 右クリックでWay共有・分離・隣接配置")

    def _on_3d_selection_changed(self, ch_ids: list[str]) -> None:
        self._selected_channel_ids = list(ch_ids)
        idxs = [i for i, c in enumerate(self.project.channels) if c.id in ch_ids]
        self.browser_tree.select_channel_indices(idxs)
        if len(ch_ids) >= 2:
            self.statusBar().showMessage(f"複数選択: {len(ch_ids)} ドライバ — 右クリックでWay共有・分離・隣接配置")

    def _on_browser_channel_selected(self, row: int) -> None:
        self.driver_editor.select_channel_by_index(row)
        if 0 <= row < len(self.project.channels):
            ch = self.project.channels[row]
            self.main_3d_view.set_selected_channel_id(ch.id)
            self.transform_hud.set_channel_by_id(ch.id)
            self.shell_panel.combo_ch.setCurrentIndex(row)
            self.statusBar().showMessage(f"選択中: {ch.label} — M: 移動 | ダブルクリック/右クリック: 編集")

    def _on_browser_channel_edit_requested(self, row: int) -> None:
        self._on_browser_channel_selected(row)
        self._open_inspector_tab(0)

    def _on_browser_channel_toggled(self, row: int, enabled: bool) -> None:
        if 0 <= row < len(self.project.channels):
            self._push_undo()
            self.project.channels[row].enabled = enabled
            self.driver_editor.set_project(self.project)
            self._on_project_mutated()

    def _on_3d_driver_selected(self, ch_id: str) -> None:
        # Select cleanly without popping open the right inspector (Fusion behavior)
        self.driver_editor.select_channel_by_id(transformer_owner_id(ch_id))
        self.transform_hud.set_channel_by_id(ch_id)
        idx = next((i for i, c in enumerate(with_transformers(self.project.channels)) if c.id == ch_id), 0)
        self.shell_panel.combo_ch.setCurrentIndex(idx)
        ch = next((c for c in with_transformers(self.project.channels) if c.id == ch_id), None)
        if ch is not None:
            self.statusBar().showMessage(f"選択中: {ch.label} — M: 移動 | 右クリック: 操作メニュー")

    def _on_3d_driver_moved(self, ch_id: str) -> None:
        self.transform_hud.sync_from_model()
        audit = audit_driver_layout(self.project, self.shell_panel._shell_summary)
        self.main_3d_view.update_collisions({name for pair in audit.collisions for name in pair})
        self._pending_bore_sync_id = ch_id
        self._layout_refresh_timer.start()

    def _sync_main_3d(self, audit=None) -> None:
        if audit is None:
            audit = audit_driver_layout(self.project, self.shell_panel._shell_summary)
        coll_labels = {name for pair in audit.collisions for name in pair}
        summary = self.shell_panel._shell_summary
        pts = summary["sample_points"] if summary is not None else None
        tris = summary.get("surface_triangles") if summary is not None else None
        self.main_3d_view.set_scene(
            self.project,
            shell_points=pts,
            collision_labels=coll_labels,
            surface_triangles=tris,
            mesh_vertices=summary.get("mesh_vertices") if summary is not None else None,
            mesh_normals=summary.get("mesh_normals") if summary is not None else None,
            mesh_faces=summary.get("mesh_faces") if summary is not None else None,
            feature_edges=summary.get("feature_edges") if summary is not None else None,
        )

    def set_language(self, lang: str) -> None:
        self.language = lang if lang in ("ja", "en") else "en"
        self.file_menu.setTitle(tr("menu_file", self.language))
        self.lang_menu.setTitle(tr("menu_lang", self.language))
        self.help_menu.setTitle(tr("menu_help", self.language))

        self.act_new.setText(tr("act_new", self.language))
        self.act_open.setText(tr("act_open", self.language))
        self.act_save.setText(tr("act_save", self.language))
        self.act_save_as.setText(tr("act_save_as", self.language))
        self.act_spice.setText(tr("act_spice", self.language))
        self.act_bom.setText(tr("act_bom", self.language))
        self.act_fr.setText(tr("act_fr", self.language))
        self.act_about.setText(tr("act_about", self.language))

        self.tabs.setTabText(0, tr("tab_drivers", self.language))
        self.tabs.setTabText(1, tr("tab_optimize", self.language))
        self.tabs.setTabText(2, tr("tab_measure", self.language))
        self.tabs.setTabText(3, tr("tab_shell", self.language))

        self.plot_panel.lbl_top_mode.setText(tr("top_plot", self.language))
        self.plot_panel.lbl_bot_mode.setText(tr("bot_plot", self.language))
        self.plot_panel.btn_snap_a.setText(tr("btn_snap_a", self.language))
        self.plot_panel.btn_clear_a.setText(tr("btn_clear_a", self.language))

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        for url in event.mimeData().urls():
            path = url.toLocalFile()
            if path:
                self.handle_dropped_file(path)
        event.acceptProposedAction()

    def handle_dropped_file(self, path: str) -> str:
        p = Path(path)
        suffix = p.suffix.lower()
        name_lower = p.name.lower()

        if name_lower.endswith(".iem.json") or suffix == ".json":
            try:
                proj = IEMProject.load_json(p)
            except Exception as exc:
                QMessageBox.warning(self, "読込失敗", f"プロジェクトを読み込めませんでした:\n{exc}")
                return "error"
            self._open_document(proj, p)
            return "project"

        if suffix in {".step", ".stp", ".stl"}:
            if self.shell_panel.load_cad_file(str(p)):
                self._sync_main_3d()
                self.browser_tree.refresh()
                return "shell"
            return "error"

        if suffix in {".csv", ".txt", ".tsv"}:
            if self.inspector_dock.isVisible() and self.tabs.currentIndex() == 0:
                ok = self.driver_editor.load_custom_fr_file(str(p))
                return "driver_fr" if ok else "error"
            ok = self.measurement_panel.add_measurement_file(str(p))
            if ok:
                self.plot_dock.show()
                self._open_inspector_tab(2)
            return "measurement" if ok else "error"

        return "ignored"

    def _on_peak_edit_toggled(self, active: bool) -> None:
        self.optimize_panel.set_peak_edit_active(active)
        if active:
            self.plot_dock.show()
            self._open_inspector_tab(1)
            self.statusBar().showMessage(
                "ピーク編集モード: グラフ上のピークをクリック選択・ドラッグ（横: 周波数移動 / 縦: 抑え込み）し、「編集ピークに合わせて再最適化」を押してください"
            )

    def _on_region_edit_toggled(self, active: bool) -> None:
        self.optimize_panel.set_region_edit_active(active)
        if active:
            self.plot_dock.show()
            self._open_inspector_tab(1)
            self.statusBar().showMessage(
                "区域編集モード: グラフ上の青帯をドラッグして周波数範囲を選び、持ち上げ(+dB)／押し下げ(-dB)して再最適化してください"
            )

    def _on_project_mutated(self) -> None:
        self._record_auto_undo_if_needed()
        self.browser_tree.refresh()
        self.transform_hud.set_project(self.project)
        self.optimize_panel.refresh_schematic()
        audit = audit_driver_layout(self.project, self.shell_panel._shell_summary)
        self.shell_panel.refresh_layout_only(audit=audit)
        self._sync_main_3d(audit=audit)
        self.recalculate()

    def _on_project_replaced(self, new_project: IEMProject) -> None:
        self._push_undo()
        self._apply_project_no_history(new_project)
        self._last_committed_snapshot = self._snapshot()
        self._dirty = self.project.model_dump_json() != self._saved_json
        self._refresh_title()

    def _apply_project_no_history(self, new_project: IEMProject) -> None:
        self.project = new_project
        self.browser_tree.set_project(self.project)
        self.driver_editor.set_project(self.project)
        self.transform_hud.set_project(self.project)
        self.measurement_panel.set_project(self.project)
        self.optimize_panel.set_project(self.project)
        self.shell_panel.set_project(self.project)
        self._sync_main_3d()
        self.recalculate()

    def _on_nozzle_applied(self) -> None:
        self._record_auto_undo_if_needed()
        self.driver_editor.set_project(self.project)
        self.browser_tree.refresh()
        self._sync_main_3d()
        self.recalculate()

    def _refresh_file_warning(self) -> None:
        """Keep a status-bar warning while measurement files are unusable; pop up once for each new problem."""
        problems = find_measurement_file_problems(self.project)
        new = [p for p in problems if p not in self._file_problems]
        self._file_problems = problems
        self.lbl_file_warning.setVisible(bool(problems))
        self.lbl_file_warning.setText(f"⚠ 測定ファイル {len(problems)} 件を使えません（内蔵データで計算中）")
        self.lbl_file_warning.setToolTip("\n".join(problems))
        if self._file_problem_box is not None and (new or not problems):
            self._file_problem_box.close()
            self._file_problem_box = None
        if new:
            self._file_problem_box = QMessageBox(
                QMessageBox.Icon.Warning,
                "測定ファイルを使えません",
                "次の測定ファイルを使えないため、ドライバの内蔵データで計算しています。\n\n"
                + "\n".join(problems)
                + "\n\nファイルを元の場所に戻すか、「1. ドライバ」タブで指定し直してください。",
                QMessageBox.StandardButton.Ok,
                self,
            )
            self._file_problem_box.open()  # does not block loading or calculation

    def recalculate(self) -> None:
        self._refresh_file_warning()
        result = simulate_project(self.project)
        labels = {ch.id: ch.label for ch in self.project.channels}

        tgt_name = self.measurement_panel.target_curve_name()
        target_db: Optional[np.ndarray] = None
        stats: Optional[dict] = None
        if tgt_name:
            target_db = get_target_curve(
                tgt_name,
                result.freqs,
                offset_db=self.measurement_panel.target_offset_db(),
            )
            stats = compute_target_error_stats(result.freqs, result.total_spl_db, target_db)

        self.measurement_panel.update_analysis(result, target_db, stats)
        self.optimize_panel.set_simulation_result(result)
        self.main_3d_view.set_simulation_result(result)
        measurements = self.measurement_panel.get_measurements()
        peq_db = self.measurement_panel.get_peq_corrected_db()

        self.plot_panel.update_simulation(
            result=result,
            channel_labels=labels,
            target_db=target_db,
            measurements=measurements,
            peq_corrected_db=peq_db,
        )

    def _load_preset_project(self, preset_name: str) -> None:
        self._open_document(create_iem_preset(preset_name))

    def _new_project(self) -> None:
        self._open_document(create_default_project())

    def _open_project(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open IEM Project", "", "IEM Project (*.iem.json *.json);;All Files (*.*)"
        )
        if not path:
            return
        try:
            proj = IEMProject.load_json(path)
        except Exception as exc:
            QMessageBox.warning(self, "Open Failed", f"Failed to load project:\n{exc}")
            return
        self._open_document(proj, Path(path))

    def _save_project(self) -> bool:
        if self._current_file is None:
            return self._save_project_as()
        try:
            self.project.save_json(self._current_file)
        except Exception as exc:
            QMessageBox.warning(self, "保存失敗", f"プロジェクトを保存できませんでした:\n{exc}")
            return False
        self._saved_json = self.project.model_dump_json()
        self._dirty = False
        self._refresh_title()
        self.statusBar().showMessage(f"Saved: {self._current_file}", 3000)
        return True

    def _save_project_as(self) -> bool:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save IEM Project", f"{self.project.name}.iem.json", "IEM Project (*.iem.json *.json);;All Files (*.*)"
        )
        if not path:
            return False
        try:
            self.project.save_json(path)
        except Exception as exc:
            QMessageBox.warning(self, "保存失敗", f"プロジェクトを保存できませんでした:\n{exc}")
            return False
        self._document.path = Path(path)
        self._saved_json = self.project.model_dump_json()
        self._dirty = False
        self._refresh_title()
        self.statusBar().showMessage(f"Saved: {self._current_file}", 3000)
        return True

    def _quick_export_spice(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export SPICE Netlist", f"{self.project.name}.cir", "SPICE (*.cir)")
        if not path:
            return
        try:
            export_spice_netlist(self.project, path)
            self.statusBar().showMessage(f"SPICE 出力完了: {path}", 3000)
        except Exception as exc:
            QMessageBox.warning(self, "SPICE 出力失敗", f"SPICE ネットリストの出力に失敗しました:\n{exc}")

    def _quick_export_bom(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export BOM CSV", f"{self.project.name}_BOM.csv", "CSV (*.csv)")
        if not path:
            return
        try:
            export_bom_csv(self.project, path)
            self.statusBar().showMessage(f"BOM 出力完了: {path}", 3000)
        except Exception as exc:
            QMessageBox.warning(self, "BOM 出力失敗", f"BOM CSV の出力に失敗しました:\n{exc}")

    def _quick_export_fr(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export Simulated FR/Z", f"{self.project.name}.txt", "Text (*.txt)")
        if not path:
            return
        try:
            export_simulation_fr_txt(simulate_project(self.project), path)
            self.statusBar().showMessage(f"FR/Z 出力完了: {path}", 3000)
        except Exception as exc:
            QMessageBox.warning(self, "FR/Z 出力失敗", f"FR/Z テキストの出力に失敗しました:\n{exc}")

    def _quick_export_report(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Export HTML Design Report", f"{self.project.name}_report.html", "HTML Report (*.html)"
        )
        if not path:
            return
        try:
            sim = simulate_project(self.project)
            audit = audit_driver_layout(self.project, self.shell_panel._shell_summary)
            export_design_report_html(
                project=self.project,
                sim_result=sim,
                output_path=path,
                target_name=self.measurement_panel.target_curve_name(),
                target_offset_db=self.measurement_panel.target_offset_db(),
                tolerance_res=self.measurement_panel.latest_tolerance(),
                layout_audit=audit,
            )
            self.statusBar().showMessage(f"HTML レポート出力完了: {path}", 3000)
        except Exception as exc:
            QMessageBox.warning(self, "レポート出力失敗", f"HTML レポートの出力に失敗しました:\n{exc}")

    def _show_about(self) -> None:
        QMessageBox.information(
            self,
            tr("act_about", self.language),
            f"IEM Designer v{__version__}\n\n"
            "Clean Fusion-faithful workbench for multi-driver IEM acoustic,\n"
            "crossover, replication, audition, and 3D shell layout design.",
        )
