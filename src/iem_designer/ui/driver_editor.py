"""Driver, custom FR/Z, RLC/Zobel/Notch crossover, and multi-segment bore editor widget."""

from typing import Callable, Optional
from uuid import uuid4

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from iem_designer.engine.io_measurements import channel_measurement_file_problems
from iem_designer.data import (
    damper_names,
    filter_driver_preset_names,
    get_damper_resistance,
    get_driver_preset,
    is_driver_preset_name,
    list_driver_preset_names,
)
from iem_designer.engine.acoustics import C_SOUND, dd_cavity_summary, vent_helmholtz_hz
from iem_designer.engine.layout import estimate_internal_cavity_volume_mm3
from iem_designer.models import (
    AcousticPath,
    CrossoverNetwork,
    DDCavitySpec,
    DriverChannel,
    DriverPlacement,
    IEMProject,
    SharedNozzleBore,
    TubeSegment,
    VentSpec,
)
from iem_designer.models.crossover import TransformerElecSpec

from .collapsible import CollapsibleSection, make_guide_banner


def _make_spin(
    min_val: float,
    max_val: float,
    step: float,
    decimals: int = 2,
    suffix: str = "",
) -> QDoubleSpinBox:
    sb = QDoubleSpinBox()
    sb.setRange(min_val, max_val)
    sb.setSingleStep(step)
    sb.setDecimals(decimals)
    if suffix:
        sb.setSuffix(suffix)
    sb.setKeyboardTracking(False)
    return sb


class DriverEditorWidget(QWidget):
    """Left-pane editor for managing channels, custom FR/Z, crossover, and multi-segment bores."""

    project_changed = Signal()

    def __init__(
        self,
        project: IEMProject,
        parent: Optional[QWidget] = None,
        get_shell_summary: Optional[Callable[[], Optional[dict]]] = None,
    ):
        super().__init__(parent)
        self._project = project
        self._get_shell_summary = get_shell_summary
        self._updating = False

        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)
        outer.addWidget(
            make_guide_banner("1. ドライバを選択 → 2. 音量スライダーや音道・ダンパーを調整 → グラフがリアルタイムに変わります。")
        )

        # Compact single-row channel selector (full hierarchy lives in left Browser Tree)
        self.channel_list = QListWidget()  # hidden compatibility backing list
        self.channel_list.hide()
        self.channel_list.currentRowChanged.connect(self._on_channel_selected)

        sel_bar = QHBoxLayout()
        self.combo_channel = QComboBox()
        self.combo_channel.currentIndexChanged.connect(self._on_combo_channel_changed)
        self.btn_add = QPushButton("+ 追加")
        self.btn_remove = QPushButton("− 削除")
        self.btn_add.clicked.connect(self._add_channel)
        self.btn_remove.clicked.connect(self._remove_channel)
        sel_bar.addWidget(QLabel("チャンネル:"))
        sel_bar.addWidget(self.combo_channel, stretch=1)
        sel_bar.addWidget(self.btn_add)
        sel_bar.addWidget(self.btn_remove)
        outer.addLayout(sel_bar)

        # Scrollable inspector for selected channel
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll_inner = QWidget()
        form_root = QVBoxLayout(scroll_inner)
        form_root.setContentsMargins(2, 2, 2, 2)

        # Basic group: put 88-driver catalog & search right at the TOP so users see all drivers immediately!
        basic_group = QGroupBox("チャンネル & ドライバ")
        basic_form = QFormLayout(basic_group)

        filter_row = QHBoxLayout()
        self.combo_driver_cat = QComboBox()
        self.combo_driver_cat.addItems([
            f"All ({len(list_driver_preset_names())})",
            "Knowles",
            "Sonion",
            "Bellsing",
            "Langzhisheng",
            "Dynamic (DD)",
            "Planar",
            "EST / MEMS / Piezo",
            "BCD",
            "Planar / EST / BCD",
            "Woofer",
            "Mid / Full",
            "Tweeter",
            "Super-Tweeter",
        ])
        self.edit_driver_search = QLineEdit()
        self.edit_driver_search.setPlaceholderText("型番・方式で検索 (例: 30017, EST65, DLC, MEMS)...")
        self.combo_driver_cat.currentTextChanged.connect(self._refresh_driver_preset_list)
        self.edit_driver_search.textChanged.connect(self._refresh_driver_preset_list)
        filter_row.addWidget(self.combo_driver_cat)
        filter_row.addWidget(self.edit_driver_search, stretch=1)
        basic_form.addRow("絞り込み:", filter_row)

        self.combo_preset = QComboBox()
        self.combo_preset.addItems(list_driver_preset_names())
        self.combo_preset.currentTextChanged.connect(self._on_preset_changed)
        basic_form.addRow(f"ドライバ ({len(list_driver_preset_names())}種):", self.combo_preset)

        self.edit_label = QLineEdit()
        self.edit_label.textChanged.connect(self._apply_edits)
        basic_form.addRow("名前:", self.edit_label)

        flags_row = QHBoxLayout()
        self.chk_enabled = QCheckBox("有効")
        self.chk_solo = QCheckBox("ソロ")
        self.chk_invert = QCheckBox("逆相")
        for chk in (self.chk_enabled, self.chk_solo, self.chk_invert):
            chk.stateChanged.connect(self._apply_edits)
            flags_row.addWidget(chk)
        basic_form.addRow("状態:", flags_row)

        gain_row = QHBoxLayout()
        self.slider_gain = QSlider(Qt.Orientation.Horizontal)
        self.slider_gain.setRange(-300, 200)
        self.spin_gain = _make_spin(-30.0, 20.0, 0.5, 1, " dB")
        self.slider_gain.valueChanged.connect(self._on_gain_slider)
        self.spin_gain.valueChanged.connect(self._on_gain_spin)
        gain_row.addWidget(self.slider_gain, stretch=1)
        gain_row.addWidget(self.spin_gain)
        basic_form.addRow("音量:", gain_row)

        self.chk_use_measured_fr = QCheckBox("実測 / データシート FR・Z を使用")
        self.chk_use_measured_fr.stateChanged.connect(self._apply_edits)
        basic_form.addRow("特性データ:", self.chk_use_measured_fr)

        # Custom driver FR / Z CSV assignment
        fr_row = QHBoxLayout()
        self.btn_fr_load = QPushButton("FR読込...")
        self.btn_fr_clear = QPushButton("クリア")
        self.btn_fr_load.clicked.connect(lambda: self._pick_driver_csv("fr"))
        self.btn_fr_clear.clicked.connect(lambda: self._clear_driver_csv("fr"))
        fr_row.addWidget(self.btn_fr_load)
        fr_row.addWidget(self.btn_fr_clear)
        basic_form.addRow("独自FR読込:", fr_row)

        z_row = QHBoxLayout()
        self.btn_z_load = QPushButton("Z読込...")
        self.btn_z_clear = QPushButton("クリア")
        self.btn_z_load.clicked.connect(lambda: self._pick_driver_csv("z"))
        self.btn_z_clear.clicked.connect(lambda: self._clear_driver_csv("z"))
        z_row.addWidget(self.btn_z_load)
        z_row.addWidget(self.btn_z_clear)
        basic_form.addRow("独自Z読込:", z_row)

        self.lbl_custom_files = QLabel("内蔵プリセットのFR/Zモデルを使用中。")
        self.lbl_custom_files.setWordWrap(True)
        basic_form.addRow(self.lbl_custom_files)
        form_root.addWidget(basic_group)

        # Crossover group (RLC + Zobel + Notch)
        xover_group = QGroupBox("パッシブクロスオーバー (0 = 未使用)")
        xover_form = QFormLayout(xover_group)
        self.chk_xover_enabled = QCheckBox("クロスオーバー有効")
        self.chk_xover_enabled.stateChanged.connect(self._apply_edits)
        xover_form.addRow(self.chk_xover_enabled)

        self.spin_rs = _make_spin(0.0, 2000.0, 1.0, 2, " Ω")
        self.spin_cs = _make_spin(0.0, 500.0, 0.5, 2, " µF")
        self.spin_ls = _make_spin(0.0, 50.0, 0.1, 3, " mH")
        self.spin_rp = _make_spin(0.0, 500.0, 1.0, 2, " Ω")
        self.spin_cp = _make_spin(0.0, 500.0, 0.5, 2, " µF")
        self.spin_lp = _make_spin(0.0, 50.0, 0.1, 3, " mH")
        self.spin_zr = _make_spin(0.0, 500.0, 1.0, 2, " Ω")
        self.spin_zc = _make_spin(0.0, 500.0, 0.5, 2, " µF")
        self.spin_nr = _make_spin(0.0, 500.0, 1.0, 2, " Ω")
        self.spin_nl = _make_spin(0.0, 50.0, 0.1, 3, " mH")
        self.spin_nc = _make_spin(0.0, 500.0, 0.5, 2, " µF")

        for sb in (
            self.spin_rs,
            self.spin_cs,
            self.spin_ls,
            self.spin_rp,
            self.spin_cp,
            self.spin_lp,
            self.spin_zr,
            self.spin_zc,
            self.spin_nr,
            self.spin_nl,
            self.spin_nc,
        ):
            sb.valueChanged.connect(self._apply_edits)

        xover_form.addRow("直列 R (Rs):", self.spin_rs)
        xover_form.addRow("直列 C (Cs):", self.spin_cs)
        xover_form.addRow("直列 L (Ls):", self.spin_ls)
        xover_form.addRow("並列 R (Rp):", self.spin_rp)
        xover_form.addRow("並列 C (Cp):", self.spin_cp)
        xover_form.addRow("並列 L (Lp):", self.spin_lp)
        xover_form.addRow("Zobel R (Rz):", self.spin_zr)
        xover_form.addRow("Zobel C (Cz):", self.spin_zc)
        xover_form.addRow("Notch R (Rn):", self.spin_nr)
        xover_form.addRow("Notch L (Ln):", self.spin_nl)
        xover_form.addRow("Notch C (Cn):", self.spin_nc)
        form_root.addWidget(xover_group)

        # Multi-segment acoustic tube & damper group
        acoust_group = QGroupBox("音道チューブ & ダンパー")
        acoust_layout = QVBoxLayout(acoust_group)

        self.tube_list = QListWidget()
        self.tube_list.setMaximumHeight(92)
        self.tube_list.currentRowChanged.connect(self._on_tube_selected)
        acoust_layout.addWidget(self.tube_list)

        tbtn_row = QHBoxLayout()
        self.btn_tube_add = QPushButton("+ 区間追加")
        self.btn_tube_rm = QPushButton("− 削除")
        self.btn_tube_add.clicked.connect(self._add_tube_segment)
        self.btn_tube_rm.clicked.connect(self._remove_tube_segment)
        tbtn_row.addWidget(self.btn_tube_add)
        tbtn_row.addWidget(self.btn_tube_rm)
        acoust_layout.addLayout(tbtn_row)

        acoust_form = QFormLayout()
        self.spin_tube_len = _make_spin(0.5, 40.0, 0.5, 1, " mm")
        self.spin_tube_id = _make_spin(0.4, 6.0, 0.1, 2, " mm")
        self.combo_damper = QComboBox()
        self.combo_damper.addItems(damper_names() + ["Custom"])
        self.spin_damper_r = _make_spin(0.0, 10000.0, 100.0, 0, " Ωa")
        self.spin_damper_pos = _make_spin(0.0, 1.0, 0.05, 2, "")

        self.spin_tube_len.valueChanged.connect(self._apply_tube_segment_edit)
        self.spin_tube_id.valueChanged.connect(self._apply_tube_segment_edit)
        self.combo_damper.currentTextChanged.connect(self._on_damper_selected)
        self.spin_damper_r.valueChanged.connect(self._apply_edits)
        self.spin_damper_pos.valueChanged.connect(self._apply_edits)

        acoust_form.addRow("Segment Length:", self.spin_tube_len)
        acoust_form.addRow("Segment Inner Ø:", self.spin_tube_id)
        acoust_form.addRow("Knowles Damper:", self.combo_damper)
        acoust_form.addRow("Damper Resistance:", self.spin_damper_r)
        acoust_form.addRow("Damper Position (0–1):", self.spin_damper_pos)

        self.combo_merge = QComboBox()
        self.combo_merge.addItems(["Direct", "Merge A", "Merge B"])
        self.combo_merge.currentTextChanged.connect(self._apply_edits)
        acoust_form.addRow("Bore Routing (Y-Merge):", self.combo_merge)
        acoust_layout.addLayout(acoust_form)

        self.lbl_bore_summary = QLabel("Total bore: 0.0 mm")
        self.lbl_bore_summary.setWordWrap(True)
        acoust_layout.addWidget(self.lbl_bore_summary)
        form_root.addWidget(acoust_group)

        # Wrap advanced acoustic groups (Vent & Shared Nozzle) into collapsible section
        adv_acoust_wrap = QWidget()
        adv_acoust_lay = QVBoxLayout(adv_acoust_wrap)
        adv_acoust_lay.setContentsMargins(0, 0, 0, 0)

        # DD Dual-Cavity Coupled Acoustic Model group
        dd_group = QGroupBox("DD シェル内音響キャビティ (前後室・ベント・背面紙)")
        dd_form = QFormLayout(dd_group)
        self.chk_dd_cav_enabled = QCheckBox("DD デュアルキャビティを有効化")
        self.spin_dd_back_vol = _make_spin(20.0, 3000.0, 10.0, 1, " mm³")
        self.btn_dd_sync_shell_vol = QPushButton("3Dシェル容積を反映")
        self.btn_dd_sync_shell_vol.clicked.connect(self._sync_dd_back_volume_from_shell)
        dd_bv_row = QHBoxLayout()
        dd_bv_row.addWidget(self.spin_dd_back_vol, stretch=1)
        dd_bv_row.addWidget(self.btn_dd_sync_shell_vol)

        self.chk_dd_back_vent = QCheckBox("リアベント有効")
        self.spin_dd_bv_d = _make_spin(0.1, 3.0, 0.05, 2, " mm")
        self.spin_dd_bv_l = _make_spin(0.2, 10.0, 0.1, 1, " mm")
        self.spin_dd_bv_r = _make_spin(0.0, 5000.0, 50.0, 0, " Ωa")
        self.spin_dd_rear_paper = _make_spin(0.0, 5000.0, 50.0, 0, " Ωa")
        self.spin_dd_absorber = _make_spin(0.0, 100.0, 5.0, 0, " %")

        self.spin_dd_front_vol = _make_spin(5.0, 300.0, 5.0, 1, " mm³")
        self.chk_dd_front_vent = QCheckBox("フロントベント有効")
        self.spin_dd_fv_d = _make_spin(0.1, 2.5, 0.05, 2, " mm")
        self.spin_dd_fv_l = _make_spin(0.2, 8.0, 0.1, 1, " mm")
        self.spin_dd_fv_r = _make_spin(0.0, 5000.0, 50.0, 0, " Ωa")
        self.lbl_dd_cav_info = QLabel("リア fH: — Hz / フロント fH: — Hz / 実効リア容積: — mm³")
        self.lbl_dd_cav_info.setWordWrap(True)

        for w in (
            self.chk_dd_cav_enabled,
            self.spin_dd_back_vol,
            self.chk_dd_back_vent,
            self.spin_dd_bv_d,
            self.spin_dd_bv_l,
            self.spin_dd_bv_r,
            self.spin_dd_rear_paper,
            self.spin_dd_absorber,
            self.spin_dd_front_vol,
            self.chk_dd_front_vent,
            self.spin_dd_fv_d,
            self.spin_dd_fv_l,
            self.spin_dd_fv_r,
        ):
            if hasattr(w, "stateChanged"):
                w.stateChanged.connect(self._apply_edits)
            else:
                w.valueChanged.connect(self._apply_edits)

        dd_form.addRow(self.chk_dd_cav_enabled)
        dd_form.addRow("リア容積:", dd_bv_row)
        dd_form.addRow(self.chk_dd_back_vent)
        dd_form.addRow("リアベント径:", self.spin_dd_bv_d)
        dd_form.addRow("リアベント長:", self.spin_dd_bv_l)
        dd_form.addRow("リアメッシュ抵抗:", self.spin_dd_bv_r)
        dd_form.addRow("背面チューニング紙:", self.spin_dd_rear_paper)
        dd_form.addRow("吸音材充填率:", self.spin_dd_absorber)
        dd_form.addRow("フロント容積:", self.spin_dd_front_vol)
        dd_form.addRow(self.chk_dd_front_vent)
        dd_form.addRow("フロントベント径:", self.spin_dd_fv_d)
        dd_form.addRow("フロントベント長:", self.spin_dd_fv_l)
        dd_form.addRow("フロントメッシュ抵抗:", self.spin_dd_fv_r)
        dd_form.addRow("キャビティ指標:", self.lbl_dd_cav_info)
        adv_acoust_lay.addWidget(dd_group)

        # Front / Back Vent (Helmholtz) group
        vent_group = QGroupBox("Vent & Helmholtz Resonator (Front / Back)")
        vent_form = QFormLayout(vent_group)
        self.chk_vent_enabled = QCheckBox("Enable Vent Model")
        self.combo_vent_type = QComboBox()
        self.combo_vent_type.addItems(["front", "back"])
        self.spin_vent_d = _make_spin(0.1, 3.0, 0.1, 2, " mm")
        self.spin_vent_l = _make_spin(0.2, 10.0, 0.2, 1, " mm")
        self.spin_vent_vol = _make_spin(10.0, 2000.0, 10.0, 0, " mm³")
        self.spin_vent_r = _make_spin(0.0, 5000.0, 50.0, 0, " Ωa")
        self.lbl_vent_fh = QLabel("fH: — Hz")
        for w in (
            self.chk_vent_enabled,
            self.combo_vent_type,
            self.spin_vent_d,
            self.spin_vent_l,
            self.spin_vent_vol,
            self.spin_vent_r,
        ):
            if hasattr(w, "stateChanged"):
                w.stateChanged.connect(self._apply_edits)
            elif hasattr(w, "currentTextChanged"):
                w.currentTextChanged.connect(self._apply_edits)
            else:
                w.valueChanged.connect(self._apply_edits)
        vent_form.addRow(self.chk_vent_enabled)
        vent_form.addRow("Vent Type:", self.combo_vent_type)
        vent_form.addRow("Vent Diameter:", self.spin_vent_d)
        vent_form.addRow("Vent Length:", self.spin_vent_l)
        vent_form.addRow("Cavity Volume:", self.spin_vent_vol)
        vent_form.addRow("Mesh Damping:", self.spin_vent_r)
        vent_form.addRow("Helmholtz fH:", self.lbl_vent_fh)
        adv_acoust_lay.addWidget(vent_group)

        # Shared Y-merge exit nozzle group
        sn_group = QGroupBox("Shared Exit Nozzle (For Merge A / B)")
        sn_form = QFormLayout(sn_group)
        self.chk_sn_enabled = QCheckBox("Enable Shared Exit Nozzle")
        self.spin_sn_len = _make_spin(1.0, 20.0, 0.5, 1, " mm")
        self.spin_sn_id = _make_spin(1.0, 6.0, 0.1, 2, " mm")
        self.spin_sn_r = _make_spin(0.0, 5000.0, 50.0, 0, " Ωa")
        for w in (self.chk_sn_enabled, self.spin_sn_len, self.spin_sn_id, self.spin_sn_r):
            if hasattr(w, "stateChanged"):
                w.stateChanged.connect(self._apply_shared_nozzle)
            else:
                w.valueChanged.connect(self._apply_shared_nozzle)
        sn_form.addRow(self.chk_sn_enabled)
        sn_form.addRow("Shared Length:", self.spin_sn_len)
        sn_form.addRow("Shared Inner Ø:", self.spin_sn_id)
        sn_form.addRow("Shared Damper:", self.spin_sn_r)
        adv_acoust_lay.addWidget(sn_group)
        form_root.addWidget(
            CollapsibleSection("詳細音響設定（ベント・ヘルムホルツ共鳴 / Y字共通ノズル）", adv_acoust_wrap, collapsed=True)
        )

        # Extended crossover topology (parallel RC bypass, 3rd/4th-order stage 2, inductor DCR, EST transformer)
        ext_xo_wrap = QWidget()
        ext_xo_lay = QFormLayout(ext_xo_wrap)
        self.spin_rs_bypass_c = _make_spin(0.0, 220.0, 0.1, 2, " µF")
        self.spin_ls_dcr = _make_spin(0.0, 100.0, 0.5, 2, " Ω")
        self.spin_lp_dcr = _make_spin(0.0, 100.0, 0.5, 2, " Ω")
        self.spin_st2_cs = _make_spin(0.0, 220.0, 0.1, 2, " µF")
        self.spin_st2_ls = _make_spin(0.0, 20.0, 0.05, 3, " mH")
        self.spin_st2_cp = _make_spin(0.0, 220.0, 0.1, 2, " µF")
        self.spin_st2_lp = _make_spin(0.0, 20.0, 0.05, 3, " mH")
        self.chk_tf_enabled = QCheckBox("EST 昇圧トランス電気モデルを有効化")
        self.spin_tf_ratio = _make_spin(1.0, 50.0, 0.5, 1, " :1")
        self.spin_tf_max_v = _make_spin(0.1, 10.0, 0.1, 2, " Vrms")
        for w in (
            self.spin_rs_bypass_c,
            self.spin_ls_dcr,
            self.spin_lp_dcr,
            self.spin_st2_cs,
            self.spin_st2_ls,
            self.spin_st2_cp,
            self.spin_st2_lp,
            self.chk_tf_enabled,
            self.spin_tf_ratio,
            self.spin_tf_max_v,
        ):
            if hasattr(w, "stateChanged"):
                w.stateChanged.connect(self._apply_edits)
            else:
                w.valueChanged.connect(self._apply_edits)
        ext_xo_lay.addRow("Rs並列バイパス Cb:", self.spin_rs_bypass_c)
        ext_xo_lay.addRow("Ls DCR:", self.spin_ls_dcr)
        ext_xo_lay.addRow("Lp DCR:", self.spin_lp_dcr)
        ext_xo_lay.addRow("2段目 直列 Cs2:", self.spin_st2_cs)
        ext_xo_lay.addRow("2段目 直列 Ls2:", self.spin_st2_ls)
        ext_xo_lay.addRow("2段目 並列 Cp2:", self.spin_st2_cp)
        ext_xo_lay.addRow("2段目 並列 Lp2:", self.spin_st2_lp)
        ext_xo_lay.addRow(self.chk_tf_enabled)
        ext_xo_lay.addRow("トランス巻数比 N:", self.spin_tf_ratio)
        ext_xo_lay.addRow("トランス耐入力:", self.spin_tf_max_v)
        form_root.addWidget(
            CollapsibleSection("拡張クロスオーバー（RCバイパス / 3・4次 / DCR / ESTトランス）", ext_xo_wrap, collapsed=True)
        )

        form_root.addStretch(1)
        scroll.setWidget(scroll_inner)
        outer.addWidget(scroll, stretch=1)

        self.set_project(project)

    def set_project(self, project: IEMProject) -> None:
        self._project = project
        self._updating = True
        sn = project.shared_nozzle
        self.chk_sn_enabled.setChecked(sn.enabled)
        self.spin_sn_len.setValue(sn.length_mm)
        self.spin_sn_id.setValue(sn.inner_diameter_mm)
        self.spin_sn_r.setValue(sn.damper_resistance_ohm)
        self._updating = False
        self._refresh_list(select_row=0 if project.channels else -1)

    def select_channel_by_index(self, row: int) -> None:
        """Select a channel row programmatically (synced from browser tree or 3D view)."""
        if 0 <= row < len(self._project.channels):
            self._updating = True
            self.channel_list.setCurrentRow(row)
            self.combo_channel.setCurrentIndex(row)
            self._updating = False
            self._load_channel(self._project.channels[row])

    def select_channel_by_id(self, ch_id: str) -> None:
        """Select a channel by ID programmatically."""
        for idx, ch in enumerate(self._project.channels):
            if ch.id == ch_id:
                self.select_channel_by_index(idx)
                return

    def _on_combo_channel_changed(self, row: int) -> None:
        if self._updating:
            return
        if 0 <= row < len(self._project.channels):
            self.channel_list.setCurrentRow(row)

    def _on_gain_slider(self, val: int) -> None:
        if self._updating:
            return
        self._updating = True
        self.spin_gain.setValue(val / 10.0)
        self._updating = False
        self._apply_edits()

    def _on_gain_spin(self, val: float) -> None:
        if self._updating:
            return
        self._updating = True
        self.slider_gain.setValue(int(round(val * 10.0)))
        self._updating = False
        self._apply_edits()

    def _refresh_list(self, select_row: Optional[int] = None) -> None:
        prev_row = self.channel_list.currentRow()
        self._updating = True
        self.channel_list.clear()
        self.combo_channel.clear()
        for ch in self._project.channels:
            tag = " [S]" if ch.solo else (" [M]" if not ch.enabled else "")
            item = QListWidgetItem(f"{ch.label}{tag}")
            item.setData(Qt.ItemDataRole.UserRole, ch.id)
            self.channel_list.addItem(item)
            self.combo_channel.addItem(f"{ch.label}{tag}", ch.id)
        self._updating = False

        target_row = prev_row if select_row is None else select_row
        if self._project.channels:
            target_row = min(max(target_row, 0), len(self._project.channels) - 1)
            self._updating = True
            self.channel_list.setCurrentRow(target_row)
            self.combo_channel.setCurrentIndex(target_row)
            self._updating = False
            self._load_channel(self._project.channels[target_row])
        else:
            self._load_channel(None)

    def _current_channel(self) -> Optional[DriverChannel]:
        row = self.channel_list.currentRow()
        if 0 <= row < len(self._project.channels):
            return self._project.channels[row]
        return None

    def _on_channel_selected(self, row: int) -> None:
        if self._updating:
            return
        if 0 <= row < len(self._project.channels):
            self._load_channel(self._project.channels[row])
        else:
            self._load_channel(None)

    def _refresh_tube_list(self, ch: DriverChannel, select_row: int = 0) -> None:
        self._updating = True
        self.tube_list.clear()
        for idx, seg in enumerate(ch.acoustic.tubes, start=1):
            self.tube_list.addItem(f"#{idx}: {seg.length_mm:.1f} mm  ×  Ø{seg.inner_diameter_mm:.2f} mm")
        if ch.acoustic.tubes:
            r = min(max(select_row, 0), len(ch.acoustic.tubes) - 1)
            self.tube_list.setCurrentRow(r)
            seg = ch.acoustic.tubes[r]
            self.spin_tube_len.setValue(seg.length_mm)
            self.spin_tube_id.setValue(seg.inner_diameter_mm)
            self.spin_tube_len.setEnabled(True)
            self.spin_tube_id.setEnabled(True)
        else:
            self.spin_tube_len.setEnabled(False)
            self.spin_tube_id.setEnabled(False)
        self._updating = False
        self._update_bore_summary(ch)

    def _update_bore_summary(self, ch: DriverChannel) -> None:
        total_mm = sum(s.length_mm for s in ch.acoustic.tubes)
        if total_mm > 0:
            f_qtr = C_SOUND / (4.0 * total_mm * 1e-3)
            self.lbl_bore_summary.setText(
                f"Total bore: {total_mm:.1f} mm  |  Ideal λ/4 resonance: {f_qtr:.0f} Hz"
            )
        else:
            self.lbl_bore_summary.setText("No tube segments (direct coupling).")

    def _load_channel(self, ch: Optional[DriverChannel]) -> None:
        self._updating = True
        enabled = ch is not None
        for w in (
            self.edit_label,
            self.combo_preset,
            self.chk_enabled,
            self.chk_solo,
            self.chk_invert,
            self.spin_gain,
            self.chk_use_measured_fr,
            self.btn_fr_load,
            self.btn_fr_clear,
            self.btn_z_load,
            self.btn_z_clear,
            self.chk_xover_enabled,
            self.spin_rs,
            self.spin_cs,
            self.spin_ls,
            self.spin_rp,
            self.spin_cp,
            self.spin_lp,
            self.spin_zr,
            self.spin_zc,
            self.spin_nr,
            self.spin_nl,
            self.spin_nc,
            self.tube_list,
            self.btn_tube_add,
            self.btn_tube_rm,
            self.combo_damper,
            self.spin_damper_r,
            self.spin_damper_pos,
            self.combo_merge,
            self.chk_vent_enabled,
            self.combo_vent_type,
            self.spin_vent_d,
            self.spin_vent_l,
            self.spin_vent_vol,
            self.spin_vent_r,
        ):
            w.setEnabled(enabled)

        if ch is not None:
            self.edit_label.setText(ch.label)
            idx = self.combo_preset.findText(ch.driver.name)
            if idx >= 0:
                self.combo_preset.setCurrentIndex(idx)
            self.chk_enabled.setChecked(ch.enabled)
            self.chk_solo.setChecked(ch.solo)
            self.chk_invert.setChecked(ch.invert_polarity)
            self.spin_gain.setValue(ch.gain_offset_db)
            self.slider_gain.setValue(int(round(ch.gain_offset_db * 10.0)))
            self.chk_use_measured_fr.setChecked(ch.driver.use_measured_fr)
            self._update_custom_file_label(ch)

            xo = ch.crossover
            self.chk_xover_enabled.setChecked(xo.enabled)
            self.spin_rs.setValue(xo.series_r_ohm)
            self.spin_cs.setValue(xo.series_c_uf or 0.0)
            self.spin_ls.setValue(xo.series_l_mh or 0.0)
            self.spin_rp.setValue(xo.shunt_r_ohm or 0.0)
            self.spin_cp.setValue(xo.shunt_c_uf or 0.0)
            self.spin_lp.setValue(xo.shunt_l_mh or 0.0)
            self.spin_zr.setValue(xo.zobel_r_ohm or 0.0)
            self.spin_zc.setValue(xo.zobel_c_uf or 0.0)
            self.spin_nr.setValue(xo.notch_r_ohm or 0.0)
            self.spin_nl.setValue(xo.notch_l_mh or 0.0)
            self.spin_nc.setValue(xo.notch_c_uf or 0.0)
            self.spin_rs_bypass_c.setValue(xo.series_r_bypass_c_uf or 0.0)
            self.spin_ls_dcr.setValue(xo.series_l_dcr_ohm)
            self.spin_lp_dcr.setValue(xo.shunt_l_dcr_ohm)
            self.spin_st2_cs.setValue(xo.stage2_series_c_uf or 0.0)
            self.spin_st2_ls.setValue(xo.stage2_series_l_mh or 0.0)
            self.spin_st2_cp.setValue(xo.stage2_shunt_c_uf or 0.0)
            self.spin_st2_lp.setValue(xo.stage2_shunt_l_mh or 0.0)
            self.chk_tf_enabled.setChecked(xo.transformer.enabled)
            self.spin_tf_ratio.setValue(xo.transformer.turns_ratio)
            self.spin_tf_max_v.setValue(xo.transformer.max_input_vrms)

            ac = ch.acoustic
            d_idx = self.combo_damper.findText(ac.damper_name)
            self.combo_damper.setCurrentIndex(d_idx if d_idx >= 0 else self.combo_damper.count() - 1)
            self.spin_damper_r.setValue(ac.damper_resistance_ohm)
            self.spin_damper_pos.setValue(ac.damper_position_ratio)
            m_idx = self.combo_merge.findText(ac.merge_group)
            self.combo_merge.setCurrentIndex(m_idx if m_idx >= 0 else 0)
            v = ac.vent
            self.chk_vent_enabled.setChecked(v.enabled)
            vt_idx = self.combo_vent_type.findText(v.vent_type)
            self.combo_vent_type.setCurrentIndex(vt_idx if vt_idx >= 0 else 0)
            self.spin_vent_d.setValue(v.vent_diameter_mm)
            self.spin_vent_l.setValue(v.vent_length_mm)
            self.spin_vent_vol.setValue(v.cavity_volume_mm3)
            self.spin_vent_r.setValue(v.damping_ohm)
            self.lbl_vent_fh.setText(f"{vent_helmholtz_hz(v):.0f} Hz")
            dc = ac.dd_cavity
            self.chk_dd_cav_enabled.setChecked(dc.enabled)
            self.spin_dd_back_vol.setValue(dc.back_volume_mm3)
            self.chk_dd_back_vent.setChecked(dc.back_vent_enabled)
            self.spin_dd_bv_d.setValue(dc.back_vent_diameter_mm)
            self.spin_dd_bv_l.setValue(dc.back_vent_length_mm)
            self.spin_dd_bv_r.setValue(dc.back_vent_damping_ohm)
            self.spin_dd_rear_paper.setValue(dc.rear_tuning_paper_ohm)
            self.spin_dd_absorber.setValue(dc.absorber_fill_ratio * 100.0)
            self.spin_dd_front_vol.setValue(dc.front_volume_mm3)
            self.chk_dd_front_vent.setChecked(dc.front_vent_enabled)
            self.spin_dd_fv_d.setValue(dc.front_vent_diameter_mm)
            self.spin_dd_fv_l.setValue(dc.front_vent_length_mm)
            self.spin_dd_fv_r.setValue(dc.front_vent_damping_ohm)
            self._update_dd_cavity_info(dc)
            self._updating = False
            self._refresh_tube_list(ch, select_row=0)
            return

        self._updating = False

    def _update_custom_file_label(self, ch: DriverChannel) -> None:
        d = ch.driver
        if d.custom_fr_path:
            fr_txt = d.custom_fr_path
        elif d.use_measured_fr and d.fr_points:
            fr_txt = f"{d.fr_source} ({len(d.fr_points)} pts)"
        else:
            fr_txt = "Analytic 2nd-order model"
        if d.custom_z_path:
            z_txt = d.custom_z_path
        elif d.use_measured_fr and d.z_points:
            z_txt = f"Embedded Z table ({len(d.z_points)} pts)"
        else:
            z_txt = "Analytic RLC model"
        text = f"FR: {fr_txt}\nZ: {z_txt}"
        if d.data_status_label:
            text += f"\nドライバーデータ: {d.data_status_label}"
            if d.data_note:
                text += f"（{d.data_note}）"
        elif is_driver_preset_name(d.name):
            text += "\n⚠ 登録データの更新前に保存されたドライバーです。プリセットを選び直すと新しい値になります。"
        if d.needs_step_up_transformer:
            if d.transformer_size_label:
                text += f"\n昇圧トランス（別部品、最大{d.transformer_size_label}）が必要です。3D配置では独立した部品として扱います。"
            else:
                text += (
                    "\n⚠ 駆動には昇圧トランス（別部品）が必要です。寸法が未登録で3D配置に含まれないため、"
                    "置き場所を別途確保してください。"
                )
        for problem in channel_measurement_file_problems(ch):
            text += f"\n⚠ {problem}（内蔵データで計算中）"
        self.lbl_custom_files.setText(text)

    def _pick_driver_csv(self, kind: str) -> None:
        ch = self._current_channel()
        if ch is None:
            return
        path, _ = QFileDialog.getOpenFileName(
            self,
            f"Select Driver {kind.upper()} File",
            "",
            "Data Files (*.csv *.txt *.tsv);;All Files (*.*)",
        )
        if not path:
            return
        if kind == "fr":
            ch.driver.custom_fr_path = path
        else:
            ch.driver.custom_z_path = path
        self._update_custom_file_label(ch)
        self.project_changed.emit()

    def _clear_driver_csv(self, kind: str) -> None:
        ch = self._current_channel()
        if ch is None:
            return
        if kind == "fr":
            ch.driver.custom_fr_path = None
        else:
            ch.driver.custom_z_path = None
        self._update_custom_file_label(ch)
        self.project_changed.emit()

    def _on_tube_selected(self, row: int) -> None:
        if self._updating:
            return
        ch = self._current_channel()
        if ch is None or not (0 <= row < len(ch.acoustic.tubes)):
            return
        self._updating = True
        seg = ch.acoustic.tubes[row]
        self.spin_tube_len.setValue(seg.length_mm)
        self.spin_tube_id.setValue(seg.inner_diameter_mm)
        self._updating = False

    def _apply_tube_segment_edit(self) -> None:
        if self._updating:
            return
        ch = self._current_channel()
        row = self.tube_list.currentRow()
        if ch is None or not (0 <= row < len(ch.acoustic.tubes)):
            return
        seg = ch.acoustic.tubes[row]
        seg.length_mm = float(self.spin_tube_len.value())
        seg.inner_diameter_mm = float(self.spin_tube_id.value())
        self.tube_list.item(row).setText(f"#{row + 1}: {seg.length_mm:.1f} mm  ×  Ø{seg.inner_diameter_mm:.2f} mm")
        self._update_bore_summary(ch)
        self.project_changed.emit()

    def _add_tube_segment(self) -> None:
        ch = self._current_channel()
        if ch is None:
            return
        ch.acoustic.tubes.append(TubeSegment(length_mm=5.0, inner_diameter_mm=1.5))
        self._refresh_tube_list(ch, select_row=len(ch.acoustic.tubes) - 1)
        self.project_changed.emit()

    def _remove_tube_segment(self) -> None:
        ch = self._current_channel()
        row = self.tube_list.currentRow()
        if ch is None or not (0 <= row < len(ch.acoustic.tubes)):
            return
        ch.acoustic.tubes.pop(row)
        self._refresh_tube_list(ch, select_row=min(row, len(ch.acoustic.tubes) - 1))
        self.project_changed.emit()

    def _refresh_driver_preset_list(self) -> None:
        cat = self.combo_driver_cat.currentText()
        query = self.edit_driver_search.text()
        matches = filter_driver_preset_names(cat, query)
        ch = self._current_channel()
        current_name = ch.driver.name if ch is not None else self.combo_preset.currentText()

        self._updating = True
        self.combo_preset.clear()
        if matches:
            self.combo_preset.addItems(matches)
        if current_name and self.combo_preset.findText(current_name) >= 0:
            self.combo_preset.setCurrentText(current_name)
        self._updating = False

    def _on_preset_changed(self, preset_name: str) -> None:
        if self._updating:
            return
        ch = self._current_channel()
        if ch is None:
            return
        try:
            ch.driver = get_driver_preset(preset_name)
        except KeyError:
            return
        self._update_custom_file_label(ch)
        self.project_changed.emit()

    def _on_damper_selected(self, name: str) -> None:
        if self._updating:
            return
        ch = self._current_channel()
        if ch is None:
            return
        if name != "Custom":
            self._updating = True
            self.spin_damper_r.setValue(get_damper_resistance(name))
            self._updating = False
        self._apply_edits()

    def load_custom_fr_file(self, path: str) -> bool:
        """Assign a custom FR CSV/TXT file to the selected channel (e.g. via drag & drop)."""
        ch = self._current_channel()
        if ch is None:
            return False
        ch.driver.custom_fr_path = path
        self._update_custom_file_label(ch)
        self.project_changed.emit()
        return True

    def _apply_shared_nozzle(self) -> None:
        if self._updating:
            return
        self._project.shared_nozzle = SharedNozzleBore(
            enabled=self.chk_sn_enabled.isChecked(),
            length_mm=float(self.spin_sn_len.value()),
            inner_diameter_mm=float(self.spin_sn_id.value()),
            damper_resistance_ohm=float(self.spin_sn_r.value()),
        )
        self.project_changed.emit()

    def _update_dd_cavity_info(self, dc: DDCavitySpec) -> None:
        info = dd_cavity_summary(dc, env=self._project.environment)
        r_txt = f"{info['f_rear_vent_hz']:.0f} Hz" if info["f_rear_vent_hz"] > 0 else "密閉"
        f_txt = f"{info['f_front_vent_hz']:.0f} Hz" if info["f_front_vent_hz"] > 0 else "密閉"
        self.lbl_dd_cav_info.setText(
            f"リア fH: {r_txt} / フロント fH: {f_txt} / 実効リア容積: {info['eff_back_volume_mm3']:.1f} mm³"
        )

    def _sync_dd_back_volume_from_shell(self) -> None:
        shell_summary = self._get_shell_summary() if self._get_shell_summary is not None else None
        vol = estimate_internal_cavity_volume_mm3(self._project, shell_summary)
        self.spin_dd_back_vol.setValue(min(max(float(vol), 20.0), 3000.0))

    def _apply_edits(self) -> None:
        if self._updating:
            return
        ch = self._current_channel()
        if ch is None:
            return

        ch.label = self.edit_label.text().strip() or ch.label
        ch.enabled = self.chk_enabled.isChecked()
        ch.solo = self.chk_solo.isChecked()
        ch.invert_polarity = self.chk_invert.isChecked()
        ch.gain_offset_db = float(self.spin_gain.value())
        ch.driver.use_measured_fr = self.chk_use_measured_fr.isChecked()
        self._update_custom_file_label(ch)

        ch.crossover = CrossoverNetwork(
            enabled=self.chk_xover_enabled.isChecked(),
            series_r_ohm=float(self.spin_rs.value()),
            series_r_bypass_c_uf=float(self.spin_rs_bypass_c.value()) or None,
            series_c_uf=float(self.spin_cs.value()) or None,
            series_l_mh=float(self.spin_ls.value()) or None,
            series_l_dcr_ohm=float(self.spin_ls_dcr.value()),
            shunt_r_ohm=float(self.spin_rp.value()) or None,
            shunt_c_uf=float(self.spin_cp.value()) or None,
            shunt_l_mh=float(self.spin_lp.value()) or None,
            shunt_l_dcr_ohm=float(self.spin_lp_dcr.value()),
            stage2_series_c_uf=float(self.spin_st2_cs.value()) or None,
            stage2_series_l_mh=float(self.spin_st2_ls.value()) or None,
            stage2_shunt_c_uf=float(self.spin_st2_cp.value()) or None,
            stage2_shunt_l_mh=float(self.spin_st2_lp.value()) or None,
            zobel_r_ohm=float(self.spin_zr.value()) or None,
            zobel_c_uf=float(self.spin_zc.value()) or None,
            notch_r_ohm=float(self.spin_nr.value()) or None,
            notch_l_mh=float(self.spin_nl.value()) or None,
            notch_c_uf=float(self.spin_nc.value()) or None,
            transformer=TransformerElecSpec(
                enabled=self.chk_tf_enabled.isChecked(),
                turns_ratio=float(self.spin_tf_ratio.value()),
                max_input_vrms=float(self.spin_tf_max_v.value()),
            ),
        )

        vent = VentSpec(
            enabled=self.chk_vent_enabled.isChecked(),
            vent_type=self.combo_vent_type.currentText(),
            vent_diameter_mm=float(self.spin_vent_d.value()),
            vent_length_mm=float(self.spin_vent_l.value()),
            cavity_volume_mm3=float(self.spin_vent_vol.value()),
            damping_ohm=float(self.spin_vent_r.value()),
        )
        self.lbl_vent_fh.setText(f"{vent_helmholtz_hz(vent):.0f} Hz")
        dd_cav = DDCavitySpec(
            enabled=self.chk_dd_cav_enabled.isChecked(),
            front_volume_mm3=float(self.spin_dd_front_vol.value()),
            front_vent_enabled=self.chk_dd_front_vent.isChecked(),
            front_vent_diameter_mm=float(self.spin_dd_fv_d.value()),
            front_vent_length_mm=float(self.spin_dd_fv_l.value()),
            front_vent_damping_ohm=float(self.spin_dd_fv_r.value()),
            back_volume_mm3=float(self.spin_dd_back_vol.value()),
            back_vent_enabled=self.chk_dd_back_vent.isChecked(),
            back_vent_diameter_mm=float(self.spin_dd_bv_d.value()),
            back_vent_length_mm=float(self.spin_dd_bv_l.value()),
            back_vent_damping_ohm=float(self.spin_dd_bv_r.value()),
            rear_tuning_paper_ohm=float(self.spin_dd_rear_paper.value()),
            absorber_fill_ratio=float(self.spin_dd_absorber.value()) / 100.0,
            diaphragm_diameter_mm=ch.acoustic.dd_cavity.diaphragm_diameter_mm,
        )
        self._update_dd_cavity_info(dd_cav)
        ch.acoustic = AcousticPath(
            tubes=ch.acoustic.tubes,
            damper_name=self.combo_damper.currentText(),
            damper_resistance_ohm=float(self.spin_damper_r.value()),
            damper_position_ratio=float(self.spin_damper_pos.value()),
            vent=vent,
            dd_cavity=dd_cav,
            helmholtz_notch=ch.acoustic.helmholtz_notch,
            merge_group=self.combo_merge.currentText(),
        )

        row = self.channel_list.currentRow()
        if row >= 0:
            tag = " [S]" if ch.solo else (" [M]" if not ch.enabled else "")
            self.channel_list.item(row).setText(f"{ch.label}{tag}")
            self._updating = True
            self.combo_channel.setItemText(row, f"{ch.label}{tag}")
            self._updating = False

        self.project_changed.emit()

    def _add_channel_preset(self, preset_name: str) -> None:
        spec = get_driver_preset(preset_name)
        short = preset_name.split("(")[0].strip()
        new_ch = DriverChannel(
            id=f"ch_{uuid4().hex[:6]}",
            label=short or f"Driver {len(self._project.channels) + 1}",
            driver=spec,
            crossover=CrossoverNetwork(enabled=True, series_r_ohm=0.0),
            acoustic=AcousticPath(tubes=[TubeSegment(length_mm=8.0, inner_diameter_mm=1.5)]),
            placement=DriverPlacement(x_mm=10.5, y_mm=12.0, z_mm=7.5),
        )
        self._project.channels.append(new_ch)
        self._refresh_list(select_row=len(self._project.channels) - 1)
        self.project_changed.emit()

    def _add_channel(self) -> None:
        dlg = DriverPickerDialog(self)
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.selected_preset:
            self._add_channel_preset(dlg.selected_preset)

    def _remove_channel(self) -> None:
        row = self.channel_list.currentRow()
        if 0 <= row < len(self._project.channels):
            self._project.channels.pop(row)
            self._refresh_list(select_row=min(row, len(self._project.channels) - 1))
            self.project_changed.emit()


class DriverPickerDialog(QDialog):
    """Searchable modal catalog dialog displaying all built-in IEM drivers."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.selected_preset: Optional[str] = None
        all_names = list_driver_preset_names()
        self.setWindowTitle(f"ドライバを追加 ({len(all_names)}種類)")
        self.resize(460, 500)

        lay = QVBoxLayout(self)
        filter_row = QHBoxLayout()
        self.combo_cat = QComboBox()
        self.combo_cat.addItems([
            f"All ({len(all_names)})",
            "Knowles",
            "Sonion",
            "Bellsing",
            "Langzhisheng",
            "Dynamic (DD)",
            "Planar / EST / BCD",
            "Woofer",
            "Mid / Full",
            "Tweeter",
        ])
        self.edit_search = QLineEdit()
        self.edit_search.setPlaceholderText("型番・メーカーで検索 (例: 30017, 38D, EST, LCP)...")
        filter_row.addWidget(self.combo_cat)
        filter_row.addWidget(self.edit_search, 1)
        lay.addLayout(filter_row)

        self.list_widget = QListWidget()
        self.list_widget.itemDoubleClicked.connect(lambda _item: self._accept_current())
        lay.addWidget(self.list_widget, 1)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        btn_cancel = QPushButton("キャンセル")
        btn_add = QPushButton("追加")
        btn_add.setDefault(True)
        btn_cancel.clicked.connect(self.reject)
        btn_add.clicked.connect(self._accept_current)
        btn_row.addWidget(btn_cancel)
        btn_row.addWidget(btn_add)
        lay.addLayout(btn_row)

        self.combo_cat.currentTextChanged.connect(self._populate)
        self.edit_search.textChanged.connect(self._populate)
        self._populate()

    def _populate(self) -> None:
        cat = self.combo_cat.currentText()
        if cat.startswith("All"):
            cat = "All"
        names = filter_driver_preset_names(cat, self.edit_search.text())
        self.list_widget.clear()
        for name in names:
            d = get_driver_preset(name)
            text = (
                f"{name}   [{d.driver_type.value} | {d.pkg_length_mm:.1f}×{d.pkg_width_mm:.1f}×{d.pkg_height_mm:.1f}mm"
                f" | {d.data_status_label}]"
            )
            item = QListWidgetItem(text)
            item.setToolTip(d.data_note)
            item.setData(Qt.ItemDataRole.UserRole, name)
            self.list_widget.addItem(item)
        if self.list_widget.count() > 0:
            self.list_widget.setCurrentRow(0)

    def _accept_current(self) -> None:
        item = self.list_widget.currentItem()
        if item is not None:
            self.selected_preset = str(item.data(Qt.ItemDataRole.UserRole))
            self.accept()
