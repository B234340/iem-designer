"""Fusion-style left browser tree for shell, drivers (with quick enable checkboxes), and tools."""

from pathlib import Path
from typing import Optional

from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtWidgets import QAbstractItemView, QMenu, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget

from iem_designer.models import IEMProject


class BrowserTreeWidget(QWidget):
    """Hierarchical project browser tree mirroring Autodesk Fusion's left panel."""

    channel_selected = Signal(int)
    channels_selected = Signal(object)
    channel_edit_requested = Signal(int)
    channel_toggled = Signal(int, bool)
    section_selected = Signal(int)
    move_channel_requested = Signal(int)
    share_way_requested = Signal(object)
    separate_way_requested = Signal(object)
    adjacent_snap_requested = Signal(object, str)
    separate_adjacent_requested = Signal(object)

    def __init__(self, project: IEMProject, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._project = project
        self._updating = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setIndentation(14)
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._on_context_menu)
        self.tree.itemClicked.connect(self._on_item_clicked)
        self.tree.itemDoubleClicked.connect(self._on_item_double_clicked)
        self.tree.itemChanged.connect(self._on_item_changed)
        layout.addWidget(self.tree)

        self.set_project(project)

    def set_project(self, project: IEMProject) -> None:
        self._project = project
        self.refresh()

    def _selected_channel_indices(self) -> list[int]:
        out: list[int] = []
        for it in self.tree.selectedItems():
            meta = it.data(0, Qt.ItemDataRole.UserRole)
            if meta and meta[0] == "channel":
                idx = int(meta[1])
                if idx not in out:
                    out.append(idx)
        return out

    def select_channel_indices(self, indices: list[int]) -> None:
        """Mirror 3D viewport multi-selection inside the tree without emitting feedback signals."""
        idx_set = set(indices)
        self._updating = True
        try:
            self.tree.clearSelection()
            root_it = self.tree.invisibleRootItem()
            stack = [root_it.child(i) for i in range(root_it.childCount())]
            while stack:
                it = stack.pop()
                meta = it.data(0, Qt.ItemDataRole.UserRole)
                if meta and meta[0] == "channel" and int(meta[1]) in idx_set:
                    it.setSelected(True)
                for j in range(it.childCount()):
                    stack.append(it.child(j))
        finally:
            self._updating = False

    def refresh(self) -> None:
        """Rebuild the browser tree items from the current project state."""
        self._updating = True
        self.tree.clear()

        # Shell node
        shell_root = QTreeWidgetItem(self.tree, ["シェル"])
        shell_root.setData(0, Qt.ItemDataRole.UserRole, ("section", 3))
        shell_name = Path(self._project.shell.source_path).name if self._project.shell.source_path else "(未読込)"
        shell_item = QTreeWidgetItem(shell_root, [shell_name])
        shell_item.setData(0, Qt.ItemDataRole.UserRole, ("section", 3))
        shell_root.setExpanded(True)

        # Drivers node with quick check/uncheck mute toggle & shared Way badge
        drv_root = QTreeWidgetItem(self.tree, [f"ドライバ ({len(self._project.channels)})"])
        drv_root.setData(0, Qt.ItemDataRole.UserRole, ("section", 0))
        for idx, ch in enumerate(self._project.channels):
            badge = " [S]" if ch.solo else ""
            if ch.acoustic.merge_group and ch.acoustic.merge_group != "Direct":
                badge += f" [{ch.acoustic.merge_group}]"
            if ch.placement.adjacent_group:
                adj_lbl = "縦" if ch.placement.adjacent_mode == "stack" else "横"
                badge += f" [隣接:{adj_lbl}]"
            item = QTreeWidgetItem(drv_root, [f"{ch.label}{badge}"])
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(0, Qt.CheckState.Checked if ch.enabled else Qt.CheckState.Unchecked)
            item.setData(0, Qt.ItemDataRole.UserRole, ("channel", idx))
        drv_root.setExpanded(True)

        # Crossover & Optimization node
        xo_item = QTreeWidgetItem(self.tree, ["最適化・回路"])
        xo_item.setData(0, Qt.ItemDataRole.UserRole, ("section", 1))

        # Measurement / PEQ / Audition node
        meas_item = QTreeWidgetItem(self.tree, ["検証・試聴"])
        meas_item.setData(0, Qt.ItemDataRole.UserRole, ("section", 2))

        self._updating = False

    def _on_item_clicked(self, item: QTreeWidgetItem, column: int) -> None:
        if self._updating:
            return
        meta = item.data(0, Qt.ItemDataRole.UserRole)
        if not meta:
            return
        kind, value = meta
        if kind == "section":
            self.section_selected.emit(int(value))
        elif kind == "channel":
            sel_indices = self._selected_channel_indices()
            if sel_indices:
                self.channels_selected.emit(sel_indices)
            self.channel_selected.emit(int(value))

    def _on_item_double_clicked(self, item: QTreeWidgetItem, column: int) -> None:
        if self._updating:
            return
        meta = item.data(0, Qt.ItemDataRole.UserRole)
        if not meta:
            return
        kind, value = meta
        if kind == "channel":
            self.channel_edit_requested.emit(int(value))

    def _on_item_changed(self, item: QTreeWidgetItem, column: int) -> None:
        if self._updating:
            return
        meta = item.data(0, Qt.ItemDataRole.UserRole)
        if not meta or meta[0] != "channel":
            return
        idx = int(meta[1])
        enabled = item.checkState(0) == Qt.CheckState.Checked
        self.channel_toggled.emit(idx, enabled)

    def _on_context_menu(self, pos: QPoint) -> None:
        item = self.tree.itemAt(pos)
        if item is None:
            return
        meta = item.data(0, Qt.ItemDataRole.UserRole)
        if not meta or meta[0] != "channel":
            return
        idx = int(meta[1])
        sel_indices = self._selected_channel_indices()
        if idx not in sel_indices:
            self.tree.setCurrentItem(item)
            sel_indices = [idx]

        menu = QMenu(self)
        act_share = act_sep = act_adj_side = act_adj_stack = act_adj_sep = None
        has_adj = any(
            0 <= i < len(self._project.channels) and bool(self._project.channels[i].placement.adjacent_group)
            for i in sel_indices
        )
        if len(sel_indices) >= 2:
            act_share = menu.addAction("Wayを共有（音道合流・ネットワーク同期）")
            act_sep = menu.addAction("Wayを分離（独立音道）")
            menu.addSeparator()
            act_adj_side = menu.addAction("ドライバを隣接配置（横並び）")
            act_adj_stack = menu.addAction("ドライバを隣接配置（上下スタック）")
            if has_adj:
                act_adj_sep = menu.addAction("隣接配置を解除")
            menu.addSeparator()
        elif 0 <= idx < len(self._project.channels):
            added_sep = False
            if self._project.channels[idx].acoustic.merge_group not in ("", "Direct"):
                act_sep = menu.addAction("Wayを分離（独立音道）")
                added_sep = True
            if has_adj:
                act_adj_sep = menu.addAction("隣接配置を解除")
                added_sep = True
            if added_sep:
                menu.addSeparator()

        act_move = menu.addAction("移動 / 回転 (M)")
        act_toggle = menu.addAction("有効 / 無効を切替")
        act_edit = menu.addAction("ドライバを編集...")
        chosen = menu.exec(self.tree.viewport().mapToGlobal(pos))
        if chosen is None:
            return
        if chosen == act_share:
            self.share_way_requested.emit(sel_indices)
        elif chosen == act_sep:
            self.separate_way_requested.emit(sel_indices)
        elif chosen == act_adj_side:
            self.adjacent_snap_requested.emit(sel_indices, "side")
        elif chosen == act_adj_stack:
            self.adjacent_snap_requested.emit(sel_indices, "stack")
        elif chosen == act_adj_sep and act_adj_sep is not None:
            self.separate_adjacent_requested.emit(sel_indices)
        elif chosen == act_move:
            self.channel_selected.emit(idx)
            self.move_channel_requested.emit(idx)
        elif chosen == act_toggle:
            new_state = Qt.CheckState.Unchecked if item.checkState(0) == Qt.CheckState.Checked else Qt.CheckState.Checked
            item.setCheckState(0, new_state)
        elif chosen == act_edit:
            self.channel_edit_requested.emit(idx)
