"""Target curve, multi-measurement overlay, deviation analytics, and Auto-PEQ panel."""

from pathlib import Path
from typing import Optional

import numpy as np
from PySide6.QtCore import Signal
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
    QListWidget,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from iem_designer.data import list_target_names
from iem_designer.engine.audition import (
    design_complex_iem_fir,
    design_minimum_phase_fir,
    generate_pink_noise,
    play_wav_async,
    render_audition_wav,
    stop_playback,
)
from iem_designer.engine.advanced_sim import (
    analyze_electrical_stress_and_headroom,
    analyze_lr_image_shift,
    analyze_vent_and_isolation,
    apply_helmholtz_notch_to_peak,
    audit_3d_print_dfm,
    design_zobel_network,
    run_fit_sensitivity_sweep,
    run_zout_sweep,
)
from iem_designer.engine.diagnostics import ToleranceResult, run_monte_carlo_tolerance
from iem_designer.engine.exporters import export_simulation_fr_txt
from iem_designer.engine.io_measurements import load_fr_file, smooth_fr
from iem_designer.engine.measurement_capture import compute_lr_matching
from iem_designer.engine.peq import fit_peq_to_target, format_equalizer_apo
from iem_designer.engine.synthesizer import SimulationResult
from iem_designer.models import IEMProject

from .collapsible import CollapsibleSection, make_guide_banner
from .workers import FunctionWorker, shutdown_worker


class MeasurementPanel(QWidget):
    """Controls for Z_out, coupler, env, cable, overlays, Auto-PEQ, audition, and tolerance."""

    settings_changed = Signal()
    tolerance_ready = Signal(object)
    sweep_overlays_ready = Signal(object)
    project_updated = Signal(object)

    def __init__(self, project: IEMProject, get_shell_summary=None, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._project = project
        self._get_shell_summary = get_shell_summary
        # Each entry: {"name": str, "freqs": ndarray, "db": ndarray, "offset": float}
        self._measurements: list[dict] = []
        self._peq_corrected_db: Optional[np.ndarray] = None
        self._latest_sim: Optional[SimulationResult] = None
        self._latest_target_db: Optional[np.ndarray] = None
        self._latest_tolerance: Optional[ToleranceResult] = None
        self._active_workers: list[FunctionWorker] = []

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        layout = QVBoxLayout(inner)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addWidget(
            make_guide_banner("目標カーブとの比較・ピンクノイズ試聴・左右ばらつき予測ができます。詳細設定は下から開けます。")
        )

        # Source impedance & Target
        src_group = QGroupBox("出力インピーダンス & 目標カーブ")
        src_form = QFormLayout(src_group)
        self.spin_zout = QDoubleSpinBox()
        self.spin_zout.setRange(0.0, 200.0)
        self.spin_zout.setSingleStep(0.5)
        self.spin_zout.setDecimals(2)
        self.spin_zout.setSuffix(" Ω")
        self.spin_zout.setValue(project.source_impedance_ohm)
        self.spin_zout.valueChanged.connect(self._on_zout_changed)
        src_form.addRow("出力インピーダンス (Zout):", self.spin_zout)

        self.combo_target = QComboBox()
        self.combo_target.addItems(["None"] + list_target_names())
        idx = self.combo_target.findText(project.target_curve_name)
        if idx >= 0:
            self.combo_target.setCurrentIndex(idx)
        self.combo_target.currentTextChanged.connect(self._on_target_changed)
        src_form.addRow("目標カーブ:", self.combo_target)

        self.spin_target_offset = QDoubleSpinBox()
        self.spin_target_offset.setRange(40.0, 140.0)
        self.spin_target_offset.setSingleStep(1.0)
        self.spin_target_offset.setDecimals(1)
        self.spin_target_offset.setSuffix(" dB")
        self.spin_target_offset.setValue(100.0)
        self.spin_target_offset.valueChanged.connect(lambda _: self.settings_changed.emit())
        src_form.addRow("1 kHz 基準レベル:", self.spin_target_offset)
        layout.addWidget(src_group)

        # Precision Coupler / Environment / Cable group
        prec_group = QGroupBox("カプラ・環境・ケーブル (精密物理)")
        prec_form = QFormLayout(prec_group)

        self.combo_coupler = QComboBox()
        self.combo_coupler.addItem("IEC 711 標準 (11mm)", "iec711_std")
        self.combo_coupler.addItem("IEC 711 浅挿入 (14mm)", "iec711_shallow")
        self.combo_coupler.addItem("IEC 711 深挿入 (8mm)", "iec711_deep")
        self.combo_coupler.addItem("B&K 5128 広帯域", "bk5128")
        self.combo_coupler.addItem("簡易コンプライアンス", "simple")
        self.combo_coupler.currentIndexChanged.connect(self._on_coupler_changed)
        prec_form.addRow("カプラ:", self.combo_coupler)

        self.spin_depth = QDoubleSpinBox()
        self.spin_depth.setRange(4.0, 22.0)
        self.spin_depth.setSingleStep(0.5)
        self.spin_depth.setDecimals(1)
        self.spin_depth.setSuffix(" mm")
        self.spin_depth.setValue(project.coupler.insertion_depth_mm)
        self.spin_depth.valueChanged.connect(self._on_precision_changed)
        prec_form.addRow("挿入深度:", self.spin_depth)

        self.spin_leak = QDoubleSpinBox()
        self.spin_leak.setRange(0.0, 1.0)
        self.spin_leak.setSingleStep(0.05)
        self.spin_leak.setDecimals(2)
        self.spin_leak.setValue(project.coupler.seal_leak_ratio)
        self.spin_leak.valueChanged.connect(self._on_precision_changed)
        prec_form.addRow("音漏れ (0–1):", self.spin_leak)

        self.spin_temp = QDoubleSpinBox()
        self.spin_temp.setRange(-10.0, 50.0)
        self.spin_temp.setSingleStep(1.0)
        self.spin_temp.setDecimals(1)
        self.spin_temp.setSuffix(" °C")
        self.spin_temp.setValue(project.environment.temperature_c)
        self.spin_temp.valueChanged.connect(self._on_precision_changed)
        prec_form.addRow("気温:", self.spin_temp)

        self.spin_cable_r = QDoubleSpinBox()
        self.spin_cable_r.setRange(0.0, 20.0)
        self.spin_cable_r.setSingleStep(0.05)
        self.spin_cable_r.setDecimals(2)
        self.spin_cable_r.setSuffix(" Ω")
        self.spin_cable_r.setValue(project.cable.resistance_ohm)
        self.spin_cable_r.valueChanged.connect(self._on_precision_changed)
        prec_form.addRow("ケーブル抵抗:", self.spin_cable_r)

        self.spin_vdrive = QDoubleSpinBox()
        self.spin_vdrive.setRange(0.01, 10.0)
        self.spin_vdrive.setSingleStep(0.1)
        self.spin_vdrive.setDecimals(2)
        self.spin_vdrive.setSuffix(" Vrms")
        self.spin_vdrive.setValue(project.drive_voltage_vrms)
        self.spin_vdrive.valueChanged.connect(self._on_precision_changed)
        prec_form.addRow("入力電圧:", self.spin_vdrive)
        layout.addWidget(
            CollapsibleSection("詳細物理設定（カプラ・挿入深度・リーク・温度・ケーブル）", prec_group, collapsed=True)
        )

        # Deviation stats
        stats_group = QGroupBox("目標との誤差サマリー")
        stats_layout = QVBoxLayout(stats_group)
        self.lbl_stats = QLabel("シミュレーション待機中...")
        self.lbl_stats.setWordWrap(True)
        stats_layout.addWidget(self.lbl_stats)
        layout.addWidget(stats_group)

        # Multi-measurement overlay manager
        meas_group = QGroupBox("実測FRオーバーレイ (CSV / REW)")
        meas_layout = QVBoxLayout(meas_group)
        self.meas_list = QListWidget()
        self.meas_list.setMaximumHeight(90)
        meas_layout.addWidget(self.meas_list)

        btn_row = QHBoxLayout()
        self.btn_load = QPushButton("+ 実測FR読込...")
        self.btn_rm = QPushButton("− 削除")
        self.btn_load.clicked.connect(self._import_fr)
        self.btn_rm.clicked.connect(self._remove_fr)
        btn_row.addWidget(self.btn_load)
        btn_row.addWidget(self.btn_rm)
        meas_layout.addLayout(btn_row)

        smooth_form = QFormLayout()
        self.combo_smooth = QComboBox()
        self.combo_smooth.addItem("Off", 0)
        self.combo_smooth.addItem("1/24 oct", 24)
        self.combo_smooth.addItem("1/12 oct", 12)
        self.combo_smooth.addItem("1/6 oct", 6)
        self.combo_smooth.setCurrentIndex(2)
        self.combo_smooth.currentIndexChanged.connect(lambda _: self.settings_changed.emit())
        smooth_form.addRow("スムージング:", self.combo_smooth)
        meas_layout.addLayout(smooth_form)
        layout.addWidget(meas_group)

        # Auto-PEQ generator
        peq_group = QGroupBox("Auto-PEQ 生成 (Equalizer APO)")
        peq_layout = QVBoxLayout(peq_group)
        peq_top = QHBoxLayout()
        peq_top.addWidget(QLabel("バンド数:"))
        self.spin_peq_bands = QSpinBox()
        self.spin_peq_bands.setRange(1, 12)
        self.spin_peq_bands.setValue(6)
        peq_top.addWidget(self.spin_peq_bands)
        self.btn_gen_peq = QPushButton("PEQを生成")
        self.btn_gen_peq.clicked.connect(self._generate_peq)
        peq_top.addWidget(self.btn_gen_peq)
        peq_layout.addLayout(peq_top)

        self.chk_show_peq = QCheckBox("PEQ補正後カーブをグラフに表示")
        self.chk_show_peq.setChecked(True)
        self.chk_show_peq.stateChanged.connect(lambda _: self.settings_changed.emit())
        peq_layout.addWidget(self.chk_show_peq)

        self.txt_apo = QTextEdit()
        self.txt_apo.setReadOnly(True)
        self.txt_apo.setMaximumHeight(125)
        self.txt_apo.setPlaceholderText("Equalizer APO フィルタ設定がここに表示されます...")
        peq_layout.addWidget(self.txt_apo)
        layout.addWidget(
            CollapsibleSection("Auto-PEQ 生成（Equalizer APO 出力）", peq_group, collapsed=True)
        )

        # Export simulated FR
        self.btn_export_fr = QPushButton("シミュレーション FR / Z を出力 (.txt)...")
        self.btn_export_fr.clicked.connect(self._export_sim_fr)
        layout.addWidget(self.btn_export_fr)

        # Virtual audition & tolerance/LR diagnostics
        tools_group = QGroupBox("試聴 / 公差解析 / L-Rマッチング")
        tools_layout = QVBoxLayout(tools_group)

        aud_grid = QGridLayout()
        self.btn_play_iem = QPushButton("試聴: 設計IEM")
        self.btn_play_flat = QPushButton("試聴: フラット")
        self.btn_stop = QPushButton("停止")
        self.btn_play_iem.clicked.connect(lambda: self._play_audition(use_iem=True))
        self.btn_play_flat.clicked.connect(lambda: self._play_audition(use_iem=False))
        self.btn_stop.clicked.connect(stop_playback)
        aud_grid.addWidget(self.btn_play_iem, 0, 0)
        aud_grid.addWidget(self.btn_play_flat, 0, 1)
        aud_grid.addWidget(self.btn_stop, 1, 0, 1, 2)
        tools_layout.addLayout(aud_grid)

        diag_grid = QGridLayout()
        self.btn_mc = QPushButton("公差解析 (MC)")
        self.btn_mc_clear = QPushButton("帯表示クリア")
        self.btn_lr = QPushButton("L/R マッチング診断")
        self.btn_mc.clicked.connect(self._run_monte_carlo)
        self.btn_mc_clear.clicked.connect(self._clear_monte_carlo)
        self.btn_lr.clicked.connect(self._run_lr_match)
        diag_grid.addWidget(self.btn_mc, 0, 0)
        diag_grid.addWidget(self.btn_mc_clear, 0, 1)
        diag_grid.addWidget(self.btn_lr, 1, 0, 1, 2)
        tools_layout.addLayout(diag_grid)

        self.lbl_tools_status = QLabel("試聴・公差解析・左右マッチング解析を実行できます。")
        self.lbl_tools_status.setWordWrap(True)
        tools_layout.addWidget(self.lbl_tools_status)
        layout.addWidget(tools_group)

        # Advanced simulations inside a collapsed section to keep the panel clean
        adv_group = QGroupBox("高度設計シミュレーション")
        adv_layout = QVBoxLayout(adv_group)
        adv_grid = QGridLayout()
        self.btn_zout_sweep = QPushButton("Zout スイープ")
        self.btn_zobel = QPushButton("Zobel 自動設計")
        self.btn_fit_sweep = QPushButton("装着深度・リーク")
        self.btn_vent_sweep = QPushButton("ベント・遮音")
        self.btn_helmholtz = QPushButton("ヘルムホルツ音響ノッチ")
        self.btn_stress = QPushButton("部品定格・過入力")
        self.btn_lr_shift = QPushButton("L/R 音像ズレ感度")
        self.btn_dfm = QPushButton("3Dプリント DFM")
        self.btn_clear_sweep = QPushButton("スイープ表示クリア")

        self.btn_zout_sweep.clicked.connect(self._run_zout_sweep)
        self.btn_zobel.clicked.connect(self._run_zobel_design)
        self.btn_fit_sweep.clicked.connect(self._run_fit_sweep)
        self.btn_vent_sweep.clicked.connect(self._run_vent_sweep)
        self.btn_helmholtz.clicked.connect(self._run_helmholtz_notch)
        self.btn_stress.clicked.connect(self._run_stress_check)
        self.btn_lr_shift.clicked.connect(self._run_lr_shift)
        self.btn_dfm.clicked.connect(self._run_dfm_audit)
        self.btn_clear_sweep.clicked.connect(self._clear_sweeps)

        adv_grid.addWidget(self.btn_zout_sweep, 0, 0)
        adv_grid.addWidget(self.btn_zobel, 0, 1)
        adv_grid.addWidget(self.btn_fit_sweep, 1, 0)
        adv_grid.addWidget(self.btn_vent_sweep, 1, 1)
        adv_grid.addWidget(self.btn_helmholtz, 2, 0)
        adv_grid.addWidget(self.btn_stress, 2, 1)
        adv_grid.addWidget(self.btn_lr_shift, 3, 0)
        adv_grid.addWidget(self.btn_dfm, 3, 1)
        adv_grid.addWidget(self.btn_clear_sweep, 4, 0, 1, 2)
        adv_layout.addLayout(adv_grid)

        self.txt_adv_report = QTextEdit()
        self.txt_adv_report.setReadOnly(True)
        self.txt_adv_report.setMaximumHeight(140)
        self.txt_adv_report.setPlaceholderText("高度シミュレーション結果がここに表示されます...")
        adv_layout.addWidget(self.txt_adv_report)
        layout.addWidget(
            CollapsibleSection(
                "高度シミュレーション (Zout / Zobel / 装着 / ヘルムホルツ / 定格 / 定位 / DFM)",
                adv_group,
                collapsed=True,
            )
        )

        layout.addStretch(1)
        scroll.setWidget(inner)
        outer.addWidget(scroll)

    def set_project(self, project: IEMProject) -> None:
        self._project = project
        self.spin_zout.blockSignals(True)
        self.spin_zout.setValue(project.source_impedance_ohm)
        self.spin_zout.blockSignals(False)

        self.combo_target.blockSignals(True)
        idx = self.combo_target.findText(project.target_curve_name)
        self.combo_target.setCurrentIndex(idx if idx >= 0 else 0)
        self.combo_target.blockSignals(False)

        for w, val in (
            (self.spin_depth, project.coupler.insertion_depth_mm),
            (self.spin_leak, project.coupler.seal_leak_ratio),
            (self.spin_temp, project.environment.temperature_c),
            (self.spin_cable_r, project.cable.resistance_ohm),
            (self.spin_vdrive, project.drive_voltage_vrms),
        ):
            w.blockSignals(True)
            w.setValue(val)
            w.blockSignals(False)
        self.combo_coupler.blockSignals(True)
        c_idx = self.combo_coupler.findData(project.coupler.coupler_type)
        self.combo_coupler.setCurrentIndex(c_idx if c_idx >= 0 else 0)
        self.combo_coupler.blockSignals(False)

    def _on_coupler_changed(self) -> None:
        ctype = str(self.combo_coupler.currentData())
        self._project.coupler.coupler_type = ctype
        depth_map = {"iec711_shallow": 14.0, "iec711_std": 11.0, "iec711_deep": 8.0}
        if ctype in depth_map:
            self.spin_depth.blockSignals(True)
            self.spin_depth.setValue(depth_map[ctype])
            self.spin_depth.blockSignals(False)
            self._project.coupler.insertion_depth_mm = depth_map[ctype]
        self.settings_changed.emit()

    def _on_precision_changed(self) -> None:
        self._project.coupler.insertion_depth_mm = float(self.spin_depth.value())
        self._project.coupler.seal_leak_ratio = float(self.spin_leak.value())
        self._project.environment.temperature_c = float(self.spin_temp.value())
        self._project.cable.resistance_ohm = float(self.spin_cable_r.value())
        self._project.drive_voltage_vrms = float(self.spin_vdrive.value())
        self.settings_changed.emit()

    def update_analysis(
        self,
        sim_result: SimulationResult,
        target_db: Optional[np.ndarray],
        stats: Optional[dict],
    ) -> None:
        self._latest_sim = sim_result
        self._latest_target_db = target_db
        lines: list[str] = []
        if stats is None:
            lines.append("No target curve selected.")
        else:
            lines.append(
                f"RMSE (30–16k Hz): {stats['rmse_db']:.2f} dB   |   Max |Err|: {stats['max_abs_error_db']:.2f} dB"
            )
            for label, bias in stats["band_means_db"].items():
                lines.append(f"  • {label}: {bias:+.1f} dB")

        if sim_result.total_current_ma.size > 0:
            max_i = float(np.max(sim_result.total_current_ma))
            max_p = float(np.max(sim_result.total_power_mw))
            lines.append(
                f"Electrical ({sim_result.drive_voltage_vrms:.2f} Vrms): "
                f"Min |Z| {sim_result.min_impedance_ohm:.1f} Ω  |  Max {max_i:.1f} mA  |  {max_p:.1f} mW"
            )
            lines.append(
                f"Peak SPL: {sim_result.peak_spl_db:.1f} dB  |  Headroom (vs 130 dB): {sim_result.headroom_margin_db:+.1f} dB"
            )
        self.lbl_stats.setText("\n".join(lines))

    def _on_zout_changed(self, value: float) -> None:
        self._project.source_impedance_ohm = float(value)
        self.settings_changed.emit()

    def _on_target_changed(self, name: str) -> None:
        self._project.target_curve_name = name
        self.settings_changed.emit()

    def add_measurement_file(self, path: str) -> bool:
        """Programmatically import an FR measurement file (e.g. via drag & drop)."""
        try:
            freqs, db, _ = load_fr_file(path)
        except Exception:
            return False
        name = Path(path).stem
        self._measurements.append({"name": name, "freqs": freqs, "db": db})
        self.meas_list.addItem(f"{name} ({len(freqs)} pts)")
        self.settings_changed.emit()
        return True

    def _import_fr(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Import Frequency Response File",
            "",
            "Measurement Files (*.csv *.txt *.tsv);;All Files (*.*)",
        )
        if not path:
            return
        try:
            freqs, db, _ = load_fr_file(path)
        except Exception as exc:
            QMessageBox.warning(self, "Import Failed", f"Could not read FR file:\n{exc}")
            return
        name = Path(path).stem
        self._measurements.append({"name": name, "freqs": freqs, "db": db})
        self.meas_list.addItem(f"{name} ({len(freqs)} pts)")
        self.settings_changed.emit()

    def _remove_fr(self) -> None:
        row = self.meas_list.currentRow()
        if 0 <= row < len(self._measurements):
            self._measurements.pop(row)
            self.meas_list.takeItem(row)
            self.settings_changed.emit()

    def _generate_peq(self) -> None:
        if self._latest_sim is None or self._latest_target_db is None:
            QMessageBox.information(self, "No Target", "Select a target curve first.")
            return
        n_bands = int(self.spin_peq_bands.value())
        bands, corrected = fit_peq_to_target(
            self._latest_sim.freqs,
            self._latest_sim.total_spl_db,
            self._latest_target_db,
            num_bands=n_bands,
        )
        self._peq_corrected_db = corrected
        self.txt_apo.setPlainText(format_equalizer_apo(bands))
        self.settings_changed.emit()

    def _export_sim_fr(self) -> None:
        if self._latest_sim is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Simulated FR/Z",
            f"{self._project.name}_sim.txt",
            "REW Text (*.txt);;All Files (*.*)",
        )
        if not path:
            return
        export_simulation_fr_txt(self._latest_sim, path)

    def _play_audition(self, use_iem: bool) -> None:
        if self._latest_sim is None:
            return
        import tempfile
        pink = generate_pink_noise(duration_s=2.5, fs=48000, seed=1)
        if use_iem:
            sim = self._latest_sim
            if sim.total_pressure_complex.size == sim.freqs.size and sim.freqs.size > 1:
                fir = design_complex_iem_fir(sim.freqs, sim.total_pressure_complex, fs=48000)
            else:
                fir = design_minimum_phase_fir(sim.freqs, sim.total_spl_db, fs=48000)
        else:
            fir = None
        wav_path = Path(tempfile.gettempdir()) / ("iem_audition.wav" if use_iem else "iem_audition_flat.wav")
        render_audition_wav(pink, fir, wav_path, fs=48000)
        ok = play_wav_async(wav_path)
        self.lbl_tools_status.setText(
            f"Rendered {'IEM' if use_iem else 'Flat'} audition WAV ({'playing' if ok else 'saved'}): {wav_path.name}"
        )

    def _start_bg_task(self, fn, on_ok, status_label: str) -> None:
        self.lbl_tools_status.setText(f"{status_label}...")
        worker = FunctionWorker(fn, self)
        self._active_workers.append(worker)

        def _cleanup() -> None:
            if worker in self._active_workers:
                self._active_workers.remove(worker)

        worker.finished_ok.connect(lambda res: (_cleanup(), on_ok(res)))
        worker.failed.connect(lambda err: (_cleanup(), self.txt_adv_report.setPlainText(f"{status_label} エラー: {err}")))
        worker.start()

    def shutdown_worker(self) -> None:
        for w in list(self._active_workers):
            shutdown_worker(w, timeout_ms=3000)
        self._active_workers.clear()

    def _run_monte_carlo(self) -> None:
        snap = self._project.model_copy(deep=True)

        def _on_ok(tol: ToleranceResult) -> None:
            self._latest_tolerance = tol
            self.tolerance_ready.emit(tol)
            self.lbl_tools_status.setText(
                f"Monte Carlo ({tol.n_runs} runs): P05–P95 max spread {tol.max_spread_db:.2f} dB (mean {tol.mean_spread_db:.2f} dB)"
            )

        self._start_bg_task(lambda: run_monte_carlo_tolerance(snap, n_runs=36), _on_ok, "Monte Carlo 解析中")

    def _clear_monte_carlo(self) -> None:
        self._latest_tolerance = None
        self.tolerance_ready.emit(None)
        self.lbl_tools_status.setText("Cleared Monte Carlo confidence band.")

    def _run_lr_match(self) -> None:
        if len(self._measurements) < 2:
            self.lbl_tools_status.setText("Import at least 2 FR files (L and R) to evaluate L/R matching.")
            return
        m_l, m_r = self._measurements[0], self._measurements[1]
        res = compute_lr_matching(m_l["freqs"], m_l["db"], m_r["freqs"], m_r["db"])
        self.lbl_tools_status.setText(
            f"L/R Match ({m_l['name']} vs {m_r['name']}): "
            f"Max Δ {res['max_diff_db']:.2f} dB | RMSE {res['rms_diff_db']:.2f} dB [{res['grade']}]"
        )

    def _run_zout_sweep(self) -> None:
        snap = self._project.model_copy(deep=True)

        def _on_ok(res) -> None:
            self.txt_adv_report.setPlainText(res.summary)
            self.sweep_overlays_ready.emit({k: (res.freqs, v) for k, v in res.curves_db.items()})
            self.lbl_tools_status.setText("Zout スイープ完了")

        self._start_bg_task(lambda: run_zout_sweep(snap), _on_ok, "Zout スイープ計算中")

    def _run_zobel_design(self) -> None:
        res = design_zobel_network(self._project, snap_series="E12")
        self.txt_adv_report.setPlainText(res.summary)
        self.project_updated.emit(res.compensated_project)

    def _run_fit_sweep(self) -> None:
        snap = self._project.model_copy(deep=True)

        def _on_ok(res) -> None:
            self.txt_adv_report.setPlainText(res.summary)
            overlays = {k: (res.freqs, v) for k, v in res.depth_curves_db.items()}
            overlays.update({k: (res.freqs, v) for k, v in res.leak_curves_db.items()})
            self.sweep_overlays_ready.emit(overlays)
            self.lbl_tools_status.setText("装着深度・密閉リーク感度完了")

        self._start_bg_task(lambda: run_fit_sensitivity_sweep(snap), _on_ok, "装着感度計算中")

    def _run_vent_sweep(self) -> None:
        snap = self._project.model_copy(deep=True)

        def _on_ok(res) -> None:
            self.txt_adv_report.setPlainText(res.summary)
            self.sweep_overlays_ready.emit({k: (res.freqs, v) for k, v in res.curves_db.items()})
            self.lbl_tools_status.setText("ベント・遮音解析完了")

        self._start_bg_task(lambda: analyze_vent_and_isolation(snap), _on_ok, "ベント・遮音解析中")

    def _run_helmholtz_notch(self) -> None:
        updated, _pk, _spec, msg = apply_helmholtz_notch_to_peak(self._project)
        self.txt_adv_report.setPlainText(msg)
        self.project_updated.emit(updated)

    def _run_stress_check(self) -> None:
        res = analyze_electrical_stress_and_headroom(self._project, target_spl_db=115.0)
        self.txt_adv_report.setPlainText(res.summary)

    def _run_lr_shift(self) -> None:
        snap = self._project.model_copy(deep=True)

        def _on_ok(res) -> None:
            self.txt_adv_report.setPlainText(res.summary)
            self.lbl_tools_status.setText("L/R 音像ズレ診断完了")

        self._start_bg_task(lambda: analyze_lr_image_shift(snap, n_pairs=24), _on_ok, "L/R 音像ズレ計算中")

    def _run_dfm_audit(self) -> None:
        snap = self._project.model_copy(deep=True)
        shell = self._get_shell_summary() if self._get_shell_summary is not None else None

        def _on_ok(res) -> None:
            self.txt_adv_report.setPlainText(res.summary)
            self.lbl_tools_status.setText("3Dプリント DFM 診断完了")

        self._start_bg_task(lambda: audit_3d_print_dfm(snap, shell_summary=shell), _on_ok, "DFM 診断中")

    def _clear_sweeps(self) -> None:
        self.sweep_overlays_ready.emit(None)
        self.txt_adv_report.setPlainText("スイープ表示をクリアしました。")

    def latest_tolerance(self) -> Optional[ToleranceResult]:
        return self._latest_tolerance

    def target_curve_name(self) -> Optional[str]:
        name = self.combo_target.currentText()
        return None if name == "None" else name

    def target_offset_db(self) -> float:
        return float(self.spin_target_offset.value())

    def get_measurements(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        frac = int(self.combo_smooth.currentData())
        out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for item in self._measurements:
            out[item["name"]] = (item["freqs"], smooth_fr(item["freqs"], item["db"], fraction=frac))
        return out

    def get_peq_corrected_db(self) -> Optional[np.ndarray]:
        if self.chk_show_peq.isChecked() and self._peq_corrected_db is not None:
            return self._peq_corrected_db
        return None
