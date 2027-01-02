"""Auto-crossover optimizer, IEM Replicator, live schematic view, and SPICE/BOM export panel."""

from pathlib import Path
import threading
from typing import Optional

import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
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
    QProgressBar,
    QPushButton,
    QScrollArea,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from iem_designer.data.targets import get_target_curve
from iem_designer.engine.diagnostics import find_optimal_polarities
from iem_designer.engine.exporters import export_bom_csv, export_spice_netlist
from iem_designer.engine.io_measurements import load_fr_file
from iem_designer.engine.optimizer import optimize_crossover_to_target
from iem_designer.engine.replicator import (
    impedance_floor_note,
    OptimizationCancelled,
    recommend_driver_architecture,
    replicate_iem_from_fr,
    replicate_iem_with_3d_layout,
)
from iem_designer.models import IEMProject

from .collapsible import make_guide_banner
from .schematic_widget import SchematicWidget


class _OptWorker(QThread):
    """Run crossover optimization or IEM replication off the GUI thread."""

    finished_ok = Signal(object)
    failed = Signal(str)
    cancelled = Signal()
    progress_text = Signal(str)

    def __init__(self, fn, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._fn = fn

    def emit_progress(self, msg: str) -> None:
        self.progress_text.emit(str(msg))

    def run(self) -> None:
        try:
            self.finished_ok.emit(self._fn())
        except OptimizationCancelled:
            self.cancelled.emit()
        except Exception as exc:
            self.failed.emit(str(exc))


class OptimizePanel(QWidget):
    """Scrollable crossover optimizer, IEM Replicator, live schematic, and SPICE/BOM export."""

    project_replaced = Signal(object)
    reference_loaded = Signal(str)

    def __init__(
        self,
        project: IEMProject,
        get_target_info,
        get_shell_summary=None,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self._project = project
        self._get_target_info = get_target_info
        self._get_shell_summary = get_shell_summary
        self._backup_project: Optional[IEMProject] = None
        self._ref_freqs: Optional[np.ndarray] = None
        self._ref_db: Optional[np.ndarray] = None
        self._ref_path: Optional[str] = None
        self._worker: Optional[_OptWorker] = None
        self._cancel_event: Optional[threading.Event] = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        layout = QVBoxLayout(inner)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addWidget(
            make_guide_banner("目標カーブや実機FRに近づくように、部品値・極性・音道・ダンパーを自動計算します。")
        )

        # Optimizer group
        opt_group = QGroupBox("自動クロスオーバー最適化")
        opt_form = QFormLayout(opt_group)

        self.combo_snap = QComboBox()
        self.combo_snap.addItems(["Exact (丸めなし)", "E12 標準値", "E24 標準値"])
        self.combo_snap.setCurrentIndex(1)
        opt_form.addRow("部品系列:", self.combo_snap)

        self.spin_min_z = QDoubleSpinBox()
        self.spin_min_z.setRange(0.0, 32.0)
        self.spin_min_z.setSingleStep(1.0)
        self.spin_min_z.setDecimals(1)
        self.spin_min_z.setValue(6.0)
        self.spin_min_z.setSuffix(" Ω")
        self.spin_min_z.setToolTip("最適化・自動再現で許容する最小インピーダンス下限（アンプ保護）")
        opt_form.addRow("最小Z下限:", self.spin_min_z)

        chk_row = QHBoxLayout()
        self.chk_gain = QCheckBox("仮想ゲイン")
        self.chk_gain.setChecked(False)
        self.chk_gain.setToolTip("ソフト上の仮想ゲイン調整（パッシブ実機回路では再現できないため通常オフ推奨）")
        self.chk_damper = QCheckBox("ダンパー")
        self.chk_hf_peak_focus = QCheckBox("2kHz以上ピーク重視")
        self.chk_hf_peak_focus.setChecked(True)
        self.chk_hf_peak_focus.setToolTip("2kHz以上のピーク周波数・高さ・傾き誤差に高い重みを与えて再現精度を高めます")
        self.chk_phase_focus = QCheckBox("位相・群遅延整合")
        self.chk_phase_focus.setChecked(True)
        self.chk_phase_focus.setToolTip("クロスオーバー帯域の位相キャンセル低減と群遅延の平坦化を同時に最適化し、解像感・定位を高めます")
        chk_row.addWidget(self.chk_gain)
        chk_row.addWidget(self.chk_damper)
        chk_row.addWidget(self.chk_hf_peak_focus)
        chk_row.addWidget(self.chk_phase_focus)
        opt_form.addRow("対象変数:", chk_row)

        btn_grid = QGridLayout()
        self.btn_optimize = QPushButton("目標カーブに部品値を調整")
        self.btn_optimize.setToolTip("現在のクロスオーバーRLCとゲインを自動調整して目標FRとの誤差を最小化します")
        self.btn_auto_pol = QPushButton("位相の落ち込みを修正")
        self.btn_auto_pol.setToolTip("正相/逆相の全組み合わせを試し、一番きれいに繋がる極性を自動設定します")
        self.btn_undo = QPushButton("元に戻す (Undo)")
        self.btn_undo.setEnabled(False)
        self.btn_optimize.clicked.connect(self._run_optimize)
        self.btn_auto_pol.clicked.connect(self._run_auto_polarity)
        self.btn_undo.clicked.connect(self._undo)
        btn_grid.addWidget(self.btn_optimize, 0, 0)
        btn_grid.addWidget(self.btn_auto_pol, 0, 1)
        btn_grid.addWidget(self.btn_undo, 1, 0, 1, 2)
        opt_form.addRow(btn_grid)

        self.lbl_status = QLabel("「ターゲット最適化」で RLC 部品値を自動調整します。")
        self.lbl_status.setWordWrap(True)
        opt_form.addRow(self.lbl_status)

        self.lbl_vgain_warn = QLabel()
        self.lbl_vgain_warn.setWordWrap(True)
        self.lbl_vgain_warn.setStyleSheet(
            "background: rgba(245, 158, 11, 0.16); border: 1px solid #f59e0b; "
            "border-radius: 4px; color: #fbbf24; padding: 4px 6px; font-size: 11px;"
        )
        self.lbl_vgain_warn.hide()
        opt_form.addRow(self.lbl_vgain_warn)

        prog_row = QHBoxLayout()
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setFixedHeight(10)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.hide()
        self.btn_cancel = QPushButton("キャンセル")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.hide()
        self.btn_cancel.clicked.connect(self._cancel_running)
        prog_row.addWidget(self.progress_bar, 1)
        prog_row.addWidget(self.btn_cancel)
        opt_form.addRow(prog_row)
        layout.addWidget(opt_group)

        # IEM Replicator group
        rep_group = QGroupBox("IEM Replicator (実機IEM FR再現)")
        rep_layout = QVBoxLayout(rep_group)

        rep_grid = QGridLayout()
        self.btn_load_ref = QPushButton("実機IEMのFRを読込...")
        self.btn_load_ref.setToolTip("再現したいIEMのFR測定ファイル（CSV/TXT）を読み込みます")
        self.btn_recommend = QPushButton("おすすめ構成を提案")
        self.btn_recommend.setToolTip("目標FRの特徴から、合いやすいドライバ構成を上位3つ提案します")
        self.btn_replicate = QPushButton("目標IEMの音を自動再現")
        self.btn_replicate.setToolTip("ゲイン・RLC・音道長・内径・Knowlesダンパー色まで一括計算して再現レシピを出します")
        self.btn_load_ref.clicked.connect(self._load_reference_fr)
        self.btn_recommend.clicked.connect(self._run_recommend)
        self.btn_replicate.clicked.connect(self._run_replicate)
        rep_grid.addWidget(self.btn_load_ref, 0, 0)
        rep_grid.addWidget(self.btn_recommend, 0, 1)
        rep_grid.addWidget(self.btn_replicate, 1, 0, 1, 2)
        rep_layout.addLayout(rep_grid)

        rep_chk_row = QHBoxLayout()
        self.chk_rep_bores = QCheckBox("音道長・内径も最適化")
        self.chk_rep_bores.setChecked(True)
        self.chk_rep_dampers = QCheckBox("ダンパー色スナップ")
        self.chk_rep_dampers.setChecked(True)
        rep_chk_row.addWidget(self.chk_rep_bores)
        rep_chk_row.addWidget(self.chk_rep_dampers)
        rep_layout.addLayout(rep_chk_row)

        rep_adv_row = QHBoxLayout()
        self.chk_rep_comprehensive = QCheckBox("網羅最適化 (極性・2次・ノッチ)")
        self.chk_rep_comprehensive.setChecked(True)
        self.chk_rep_comprehensive.setToolTip("極性総当たり・2次フィルタ拡張・高域ノッチ挿入・多点リスタート・スナップ後再調整を行います")
        self.chk_rep_search_arch = QCheckBox("最適ドライバ構成も探索")
        self.chk_rep_search_arch.setChecked(False)
        self.chk_rep_search_arch.setToolTip("現在の構成に加えて上位3つのおすすめプリセットを比較し、最も一致度の高い構成を採用します")
        self.chk_rep_3d_codesign = QCheckBox("3D自動配置と併用")
        self.chk_rep_3d_codesign.setChecked(True)
        self.chk_rep_3d_codesign.setToolTip("音響再現に最適な音道長へ近づくよう3D自動配置を行い、実音道長でFRを再最適化します")
        rep_adv_row.addWidget(self.chk_rep_comprehensive)
        rep_adv_row.addWidget(self.chk_rep_search_arch)
        rep_adv_row.addWidget(self.chk_rep_3d_codesign)
        rep_layout.addLayout(rep_adv_row)

        rep_comp_row = QHBoxLayout()
        rep_comp_row.addWidget(QLabel("使用素子:"))
        self.chk_rep_comp_r = QCheckBox("抵抗 (R)")
        self.chk_rep_comp_r.setChecked(True)
        self.chk_rep_comp_c = QCheckBox("コンデンサ (C)")
        self.chk_rep_comp_c.setChecked(True)
        self.chk_rep_comp_l = QCheckBox("コイル (L)")
        self.chk_rep_comp_l.setChecked(True)
        self.chk_rep_comp_l.setToolTip("オフにするとコイルを使わずR/C・音道・ダンパーのみで再現します")
        self.chk_rep_comp_notch = QCheckBox("ノッチ (RLC)")
        self.chk_rep_comp_notch.setChecked(True)
        self.chk_rep_comp_notch.setToolTip("高域ピーク用のRLCノッチトラップを許可します（CとLが必要）")
        self.chk_rep_comp_c.toggled.connect(self._sync_rep_component_controls)
        self.chk_rep_comp_l.toggled.connect(self._sync_rep_component_controls)
        for w in (self.chk_rep_comp_r, self.chk_rep_comp_c, self.chk_rep_comp_l, self.chk_rep_comp_notch):
            rep_comp_row.addWidget(w)
        rep_comp_row.addStretch(1)
        rep_layout.addLayout(rep_comp_row)

        self.lbl_ref_file = QLabel("参照FR: (選択中のターゲットカーブを使用)")
        self.lbl_ref_file.setWordWrap(True)
        rep_layout.addWidget(self.lbl_ref_file)

        self.txt_recipe = QTextEdit()
        self.txt_recipe.setReadOnly(True)
        self.txt_recipe.setMinimumHeight(110)
        self.txt_recipe.setMaximumHeight(200)
        self.txt_recipe.setPlaceholderText("再現度スコア・レシピ (RLC / 音道 / ダンパー)...")
        rep_layout.addWidget(self.txt_recipe)
        layout.addWidget(rep_group)

        # Live schematic group
        sch_group = QGroupBox("ライブ回路図")
        sch_layout = QVBoxLayout(sch_group)
        self.schematic = SchematicWidget(self._project)
        sch_layout.addWidget(self.schematic)
        layout.addWidget(sch_group)

        # Export group
        exp_group = QGroupBox("回路・部品出力")
        exp_row = QHBoxLayout(exp_group)
        self.btn_spice = QPushButton("SPICE (.cir)...")
        self.btn_bom = QPushButton("BOM (.csv)...")
        self.btn_spice.clicked.connect(self._export_spice)
        self.btn_bom.clicked.connect(self._export_bom)
        exp_row.addWidget(self.btn_spice)
        exp_row.addWidget(self.btn_bom)
        layout.addWidget(exp_group)

        layout.addStretch(1)
        scroll.setWidget(inner)
        outer.addWidget(scroll)
        self._refresh_vgain_warning()

    def _refresh_vgain_warning(self) -> None:
        nz_chs = [
            f"{ch.label} ({ch.gain_offset_db:+.1f} dB)"
            for ch in self._project.channels
            if ch.enabled and abs(float(ch.gain_offset_db)) > 0.05
        ]
        if nz_chs:
            self.lbl_vgain_warn.setText(
                "⚠ 仮想ゲインが有効です（パッシブ実機と差が出る可能性あり）: " + ", ".join(nz_chs)
            )
            self.lbl_vgain_warn.show()
        else:
            self.lbl_vgain_warn.hide()

    def set_project(self, project: IEMProject) -> None:
        self._project = project
        self.schematic.set_project(project)
        self._refresh_vgain_warning()

    def refresh_schematic(self) -> None:
        self.schematic.set_project(self._project)

    def _sync_rep_component_controls(self) -> None:
        can_notch = self.chk_rep_comp_c.isChecked() and self.chk_rep_comp_l.isChecked()
        self.chk_rep_comp_notch.setEnabled(can_notch)

    def _selected_rep_components(self) -> set[str]:
        comps: set[str] = set()
        if self.chk_rep_comp_r.isChecked():
            comps.add("R")
        if self.chk_rep_comp_c.isChecked():
            comps.add("C")
        if self.chk_rep_comp_l.isChecked():
            comps.add("L")
        if self.chk_rep_comp_notch.isEnabled() and self.chk_rep_comp_notch.isChecked():
            comps.add("NOTCH")
        return comps

    def _current_snap(self) -> Optional[str]:
        snap_text = self.combo_snap.currentText()
        return "E12" if "E12" in snap_text else ("E24" if "E24" in snap_text else None)

    def _set_busy(self, busy: bool, status_text: str = "") -> None:
        for btn in (self.btn_optimize, self.btn_replicate, self.btn_auto_pol, self.btn_recommend):
            btn.setEnabled(not busy)
        self.progress_bar.setVisible(busy)
        self.btn_cancel.setVisible(busy)
        self.btn_cancel.setEnabled(busy)
        if status_text:
            self.lbl_status.setText(status_text)

    def _cancel_running(self) -> None:
        if self._cancel_event is not None:
            self._cancel_event.set()
        self.btn_cancel.setEnabled(False)
        self.lbl_status.setText("キャンセル中...")

    def _run_optimize(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        target_name, target_offset = self._get_target_info()
        if not target_name:
            QMessageBox.information(self, "ターゲット未選択", "「3. 測定・試聴」タブでターゲットカーブを選択してください。")
            return

        snap = self._current_snap()
        include_gain = self.chk_gain.isChecked()
        include_damper = self.chk_damper.isChecked()
        hf_focus = self.chk_hf_peak_focus.isChecked()
        phase_focus = self.chk_phase_focus.isChecked()
        min_z = float(self.spin_min_z.value())
        proj_copy = self._project.model_copy(deep=True)
        self._backup_project = self._project.model_copy(deep=True)
        self.btn_undo.setEnabled(True)
        self._set_busy(True, "クロスオーバー最適化を計算中...")

        cancel_ev = threading.Event()
        self._cancel_event = cancel_ev
        worker_holder: list[_OptWorker] = []

        def _work():
            w = worker_holder[0]
            return optimize_crossover_to_target(
                project=proj_copy,
                target_curve_name=target_name,
                target_offset_db=target_offset,
                snap_series=snap,
                include_gain=include_gain,
                include_damper=include_damper,
                high_freq_focus=hf_focus,
                phase_coherence_focus=phase_focus,
                allowed_components=self._selected_rep_components(),
                min_impedance_ohm=min_z,
                progress_cb=w.emit_progress,
                cancel_event=cancel_ev,
            )

        def _on_done(res) -> None:
            self._project = res.optimized_project
            self.schematic.set_project(self._project)
            self._refresh_vgain_warning()
            self._set_busy(
                False,
                f"RMSE: {res.initial_rmse_db:.2f} dB → {res.final_rmse_db:.2f} dB "
                f"(>2kHz: {res.final_hf_rmse_db:.2f} dB, {res.iterations} evals, snap={snap or 'Exact'})  "
                + impedance_floor_note(res.min_impedance_ohm, min_z),
            )
            self.project_replaced.emit(self._project)

        def _on_cancel() -> None:
            self._set_busy(False, "最適化をキャンセルしました。")

        def _on_fail(err: str) -> None:
            self._set_busy(False, f"最適化エラー: {err}")

        self._worker = _OptWorker(_work, self)
        worker_holder.append(self._worker)
        self._worker.progress_text.connect(self.lbl_status.setText)
        self._worker.finished_ok.connect(_on_done)
        self._worker.cancelled.connect(_on_cancel)
        self._worker.failed.connect(_on_fail)
        self._worker.start()

    def _load_reference_fr(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load Reference IEM FR (Squiglink / AutoEQ / REW)",
            "",
            "Measurement Files (*.csv *.txt *.tsv);;All Files (*.*)",
        )
        if not path:
            return
        try:
            freqs, db, _ = load_fr_file(path)
        except Exception as exc:
            QMessageBox.warning(self, "読込失敗", f"参照FRファイルを読み込めませんでした:\n{exc}")
            return
        self._ref_freqs = freqs
        self._ref_db = db
        self._ref_path = path
        self.lbl_ref_file.setText(f"参照FR: {Path(path).name} ({len(freqs)} pts)")
        self.reference_loaded.emit(path)

    def _run_auto_polarity(self) -> None:
        target_name, target_offset = self._get_target_info()
        if not target_name:
            QMessageBox.information(self, "ターゲット未選択", "ターゲットカーブを先に選択してください。")
            return
        candidates = find_optimal_polarities(self._project, target_name, target_offset)
        if not candidates:
            return
        best = candidates[0]
        self._backup_project = self._project.model_copy(deep=True)
        self.btn_undo.setEnabled(True)
        active_idx = [i for i, ch in enumerate(self._project.channels) if ch.enabled][:6]
        for ch_i, inv in zip(active_idx, best.polarities):
            self._project.channels[ch_i].invert_polarity = inv
        self.schematic.set_project(self._project)
        self.lbl_status.setText(
            f"最適極性: [{best.label}]  RMSE {best.rmse_db:.2f} dB  (最大ディップ {best.max_dip_db:+.1f} dB)"
        )
        self.project_replaced.emit(self._project)

    def _run_recommend(self) -> None:
        if self._ref_freqs is not None and self._ref_db is not None:
            ref_f, ref_db = self._ref_freqs, self._ref_db
        else:
            target_name, target_offset = self._get_target_info()
            if not target_name:
                return
            ref_f = np.geomspace(20.0, 20000.0, 256)
            ref_db = get_target_curve(target_name, ref_f, offset_db=target_offset)
        recs = recommend_driver_architecture(ref_f, ref_db)
        lines = ["Recommended Driver Architectures:"]
        for i, r in enumerate(recs, start=1):
            lines.append(f"{i}. {r['preset_name']} (score {r['score']:.1f})\n   {r['reason']}")
        self.txt_recipe.setPlainText("\n".join(lines))
        self.lbl_status.setText(f"おすすめ構成: {recs[0]['preset_name']}")

    def _run_replicate(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        if self._ref_freqs is not None and self._ref_db is not None:
            ref_f, ref_db = self._ref_freqs.copy(), self._ref_db.copy()
        else:
            target_name, target_offset = self._get_target_info()
            if not target_name:
                QMessageBox.information(self, "参照なし", "参照FRを読み込むかターゲットカーブを選択してください。")
                return
            ref_f = np.geomspace(20.0, 20000.0, 256)
            ref_db = get_target_curve(target_name, ref_f, offset_db=target_offset)

        snap = self._current_snap()
        opt_bores = self.chk_rep_bores.isChecked()
        opt_dampers = self.chk_rep_dampers.isChecked()
        hf_focus = self.chk_hf_peak_focus.isChecked()
        phase_focus = self.chk_phase_focus.isChecked()
        comp = self.chk_rep_comprehensive.isChecked()
        search_arch = self.chk_rep_search_arch.isChecked()
        use_3d_codesign = self.chk_rep_3d_codesign.isChecked()
        allowed_comps = self._selected_rep_components()
        min_z = float(self.spin_min_z.value())
        shell_summary = self._get_shell_summary() if self._get_shell_summary is not None else None
        proj_copy = self._project.model_copy(deep=True)
        self._backup_project = self._project.model_copy(deep=True)
        self.btn_undo.setEnabled(True)
        self._set_busy(True, "3D自動配置連動の自動再現を計算中..." if (use_3d_codesign and shell_summary is not None) else "網羅的自動再現を計算中...")

        cancel_ev = threading.Event()
        self._cancel_event = cancel_ev
        worker_holder: list[_OptWorker] = []

        def _work():
            w = worker_holder[0]
            if use_3d_codesign and shell_summary is not None:
                return replicate_iem_with_3d_layout(
                    project=proj_copy,
                    ref_freqs=ref_f,
                    ref_db=ref_db,
                    shell_summary=shell_summary,
                    optimize_bores=opt_bores,
                    optimize_dampers=opt_dampers,
                    snap_series=snap,
                    snap_dampers=opt_dampers,
                    high_freq_focus=hf_focus,
                    phase_coherence_focus=phase_focus,
                    comprehensive=comp,
                    search_architectures=search_arch,
                    allowed_components=allowed_comps,
                    min_impedance_ohm=min_z,
                    progress_cb=w.emit_progress,
                    cancel_event=cancel_ev,
                )
            return replicate_iem_from_fr(
                project=proj_copy,
                ref_freqs=ref_f,
                ref_db=ref_db,
                optimize_bores=opt_bores,
                optimize_dampers=opt_dampers,
                snap_series=snap,
                snap_dampers=opt_dampers,
                high_freq_focus=hf_focus,
                phase_coherence_focus=phase_focus,
                comprehensive=comp,
                search_architectures=search_arch,
                allowed_components=allowed_comps,
                min_impedance_ohm=min_z,
                progress_cb=w.emit_progress,
                cancel_event=cancel_ev,
            )

        def _on_done(rep) -> None:
            self._project = rep.replicated_project
            self.schematic.set_project(self._project)
            self.txt_recipe.setPlainText(rep.recipe_summary)
            self._refresh_vgain_warning()
            self._set_busy(
                False,
                f"再現完了! スコア {rep.match_score_100:.1f}/100  "
                f"(RMSE {rep.initial_rmse_db:.2f} → {rep.final_rmse_db:.2f} dB / >2kHz: {rep.hf_rmse_db:.2f} dB)  "
                + impedance_floor_note(rep.min_impedance_ohm, min_z),
            )
            self.project_replaced.emit(self._project)

        def _on_cancel() -> None:
            self._set_busy(False, "最適化をキャンセルしました。")

        def _on_fail(err: str) -> None:
            self._set_busy(False, f"再現エラー: {err}")

        self._worker = _OptWorker(_work, self)
        worker_holder.append(self._worker)
        self._worker.progress_text.connect(self.lbl_status.setText)
        self._worker.finished_ok.connect(_on_done)
        self._worker.cancelled.connect(_on_cancel)
        self._worker.failed.connect(_on_fail)
        self._worker.start()

    def shutdown_worker(self) -> None:
        from .workers import shutdown_worker

        shutdown_worker(self._worker, self._cancel_event, timeout_ms=3000)

    def _undo(self) -> None:
        if self._backup_project is None:
            return
        self._project = self._backup_project
        self._backup_project = None
        self.btn_undo.setEnabled(False)
        self.schematic.set_project(self._project)
        self._refresh_vgain_warning()
        self.lbl_status.setText("最適化前の状態に戻しました。")
        self.project_replaced.emit(self._project)

    def _export_spice(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Export SPICE Netlist", f"{self._project.name}.cir", "SPICE Netlist (*.cir *.sp);;All Files (*.*)"
        )
        if not path:
            return
        try:
            export_spice_netlist(self._project, path)
            self.lbl_status.setText(f"SPICE 出力完了: {path}")
        except Exception as exc:
            QMessageBox.warning(self, "SPICE 出力失敗", f"SPICE ネットリストの出力に失敗しました:\n{exc}")

    def _export_bom(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Bill of Materials", f"{self._project.name}_BOM.csv", "CSV Files (*.csv);;All Files (*.*)"
        )
        if not path:
            return
        try:
            export_bom_csv(self._project, path)
            self.lbl_status.setText(f"BOM 出力完了: {path}")
        except Exception as exc:
            QMessageBox.warning(self, "BOM 出力失敗", f"BOM CSV の出力に失敗しました:\n{exc}")
