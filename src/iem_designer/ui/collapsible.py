"""Reusable collapsible section and clear one-line guide banner widgets."""

from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QPushButton, QVBoxLayout, QWidget


def make_guide_banner(text: str) -> QLabel:
    """Create a subtle, high-clarity one-line guide explaining what the panel does."""
    lbl = QLabel(text)
    lbl.setWordWrap(True)
    lbl.setStyleSheet(
        "background-color: rgba(56, 189, 248, 0.14);"
        "border-left: 3px solid #38bdf8;"
        "padding: 6px 8px;"
        "border-radius: 3px;"
        "font-size: 11px;"
    )
    return lbl


class CollapsibleSection(QWidget):
    """Toggleable section that keeps advanced settings neatly tucked away by default."""

    def __init__(
        self,
        title: str,
        content_widget: QWidget,
        collapsed: bool = True,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self._title = title
        self._content = content_widget
        self._collapsed = collapsed

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(2)

        self.toggle_btn = QPushButton()
        self.toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.toggle_btn.setStyleSheet(
            "QPushButton { text-align: left; background-color: rgba(100,116,139,0.22);"
            "color: #93c5fd; font-weight: bold; padding: 5px 8px; border-radius: 4px; }"
            "QPushButton:hover { background-color: rgba(100,116,139,0.35); }"
        )
        self.toggle_btn.clicked.connect(self.toggle)

        layout.addWidget(self.toggle_btn)
        layout.addWidget(self._content)
        self._apply_state()

    def toggle(self) -> None:
        self._collapsed = not self._collapsed
        self._apply_state()

    def _apply_state(self) -> None:
        arrow = "▶" if self._collapsed else "▼"
        self.toggle_btn.setText(f"{arrow}  {self._title}")
        self._content.setVisible(not self._collapsed)
