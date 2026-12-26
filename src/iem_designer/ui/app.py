"""Application entry point and modern minimalist CAD Dark/Light themes for IEM Designer."""

import sys

from PySide6.QtWidgets import QApplication

from .main_window import MainWindow

DARK_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #13161c;
    color: #e2e8f0;
    font-family: "Yu Gothic UI", "Segoe UI", sans-serif;
    font-size: 12px;
}
QMenuBar {
    background-color: #11141a;
    color: #cbd5e1;
    border-bottom: 1px solid #222836;
    padding: 2px 6px;
}
QMenuBar::item {
    background: transparent;
    padding: 4px 10px;
    border-radius: 5px;
}
QMenuBar::item:selected {
    background-color: #232938;
    color: #f8fafc;
}
QMenu {
    background-color: #1b202b;
    border: 1px solid #2f384b;
    border-radius: 8px;
    padding: 4px;
    color: #e2e8f0;
}
QMenu::item {
    padding: 6px 16px;
    border-radius: 5px;
}
QMenu::item:selected {
    background-color: rgba(56, 189, 248, 0.22);
    color: #f0f9ff;
}
QMenu::separator {
    height: 1px;
    background: #2b3242;
    margin: 4px 8px;
}
QToolBar {
    background-color: #171b23;
    border-bottom: 1px solid #252b38;
    spacing: 4px;
    padding: 4px 10px;
}
QToolBar::separator {
    width: 1px;
    background-color: #2a3140;
    margin: 5px 6px;
}
QToolButton {
    background-color: transparent;
    color: #cbd5e1;
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 5px 10px;
    font-weight: 500;
}
QToolButton:hover {
    background-color: #232938;
    color: #f8fafc;
}
QToolButton:checked {
    background-color: rgba(56, 189, 248, 0.16);
    border: 1px solid #38bdf8;
    color: #e0f2fe;
}
QDockWidget {
    color: #94a3b8;
    font-weight: 600;
}
QDockWidget::title {
    background-color: #151921;
    border-bottom: 1px solid #222836;
    padding: 6px 10px;
    text-align: left;
    font-size: 11px;
    color: #94a3b8;
}
QTreeWidget {
    background-color: #161a22;
    border: none;
    color: #cbd5e1;
    padding: 6px 4px;
    outline: none;
}
QTreeWidget::item {
    height: 26px;
    border-radius: 6px;
    padding-left: 4px;
}
QTreeWidget::item:hover {
    background-color: #202634;
    color: #f1f5f9;
}
QTreeWidget::item:selected {
    background-color: rgba(56, 189, 248, 0.20);
    color: #e0f2fe;
}
QGroupBox {
    background-color: #1b202a;
    border: 1px solid #272f3f;
    border-radius: 8px;
    margin-top: 12px;
    padding: 12px 8px 8px 8px;
    font-weight: 600;
    color: #94a3b8;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
    font-size: 11px;
}
QLineEdit, QDoubleSpinBox, QSpinBox, QComboBox, QListWidget, QTextEdit {
    background-color: #12161e;
    border: 1px solid #2c3445;
    border-radius: 6px;
    padding: 4px 6px;
    color: #f1f5f9;
}
QLineEdit:focus, QDoubleSpinBox:focus, QSpinBox:focus, QComboBox:focus, QTextEdit:focus {
    border: 1px solid #38bdf8;
}
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button,
QSpinBox::up-button, QSpinBox::down-button {
    width: 16px;
    background-color: #1d2330;
    border: none;
    border-left: 1px solid #2c3445;
}
QDoubleSpinBox::up-button:hover, QDoubleSpinBox::down-button:hover,
QSpinBox::up-button:hover, QSpinBox::down-button:hover {
    background-color: #2a3345;
}
QPushButton {
    background-color: #252c3b;
    border: 1px solid #333d52;
    border-radius: 6px;
    padding: 5px 12px;
    color: #e2e8f0;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #2f384b;
    border-color: #475569;
    color: #f8fafc;
}
QPushButton:pressed {
    background-color: #1e2431;
}
QPushButton:disabled {
    color: #64748b;
    background-color: #1a1f29;
    border-color: #252c38;
}
QTabWidget::pane {
    border: none;
    background-color: #13161c;
}
QTabBar::tab {
    background-color: transparent;
    color: #94a3b8;
    padding: 7px 12px;
    border: none;
    border-bottom: 2px solid transparent;
    font-weight: 500;
}
QTabBar::tab:hover {
    color: #e2e8f0;
}
QTabBar::tab:selected {
    color: #38bdf8;
    border-bottom: 2px solid #38bdf8;
}
QSlider::groove:horizontal {
    height: 4px;
    background-color: #2a3142;
    border-radius: 2px;
}
QSlider::sub-page:horizontal {
    background-color: #38bdf8;
    border-radius: 2px;
}
QSlider::handle:horizontal {
    width: 12px;
    height: 12px;
    margin: -4px 0;
    border-radius: 6px;
    background-color: #e0f2fe;
    border: 1px solid #38bdf8;
}
QScrollBar:vertical {
    background: transparent;
    width: 7px;
    margin: 2px;
}
QScrollBar::handle:vertical {
    background: #2f384b;
    border-radius: 3px;
    min-height: 24px;
}
QScrollBar::handle:vertical:hover {
    background: #475569;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}
QStatusBar {
    background-color: #11141a;
    border-top: 1px solid #222836;
    color: #94a3b8;
    font-size: 11px;
}
"""

LIGHT_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #f8fafc;
    color: #1e293b;
    font-family: "Yu Gothic UI", "Segoe UI", sans-serif;
    font-size: 12px;
}
QMenuBar {
    background-color: #ffffff;
    color: #334155;
    border-bottom: 1px solid #e2e8f0;
    padding: 2px 6px;
}
QMenuBar::item {
    background: transparent;
    padding: 4px 10px;
    border-radius: 5px;
}
QMenuBar::item:selected {
    background-color: #e2e8f0;
    color: #0f172a;
}
QMenu {
    background-color: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    padding: 4px;
    color: #1e293b;
}
QMenu::item {
    padding: 6px 16px;
    border-radius: 5px;
}
QMenu::item:selected {
    background-color: rgba(2, 132, 199, 0.14);
    color: #0369a1;
}
QToolBar {
    background-color: #ffffff;
    border-bottom: 1px solid #e2e8f0;
    spacing: 4px;
    padding: 4px 10px;
}
QToolBar::separator {
    width: 1px;
    background-color: #e2e8f0;
    margin: 5px 6px;
}
QToolButton {
    background-color: transparent;
    color: #334155;
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 5px 10px;
    font-weight: 500;
}
QToolButton:hover {
    background-color: #f1f5f9;
    color: #0f172a;
}
QToolButton:checked {
    background-color: rgba(2, 132, 199, 0.14);
    border: 1px solid #0284c7;
    color: #0369a1;
}
QDockWidget::title {
    background-color: #f1f5f9;
    border-bottom: 1px solid #e2e8f0;
    padding: 6px 10px;
    font-size: 11px;
    color: #475569;
}
QTreeWidget {
    background-color: #ffffff;
    border: none;
    color: #1e293b;
    padding: 6px 4px;
    outline: none;
}
QTreeWidget::item {
    height: 26px;
    border-radius: 6px;
    padding-left: 4px;
}
QTreeWidget::item:hover {
    background-color: #f1f5f9;
}
QTreeWidget::item:selected {
    background-color: rgba(2, 132, 199, 0.14);
    color: #0369a1;
}
QGroupBox {
    background-color: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    margin-top: 12px;
    padding: 12px 8px 8px 8px;
    font-weight: 600;
    color: #64748b;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
    font-size: 11px;
}
QLineEdit, QDoubleSpinBox, QSpinBox, QComboBox, QListWidget, QTextEdit {
    background-color: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 4px 6px;
    color: #0f172a;
}
QPushButton {
    background-color: #f1f5f9;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 5px 12px;
    color: #1e293b;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #e2e8f0;
}
QTabBar::tab {
    background-color: transparent;
    color: #64748b;
    padding: 7px 12px;
    border: none;
    border-bottom: 2px solid transparent;
    font-weight: 500;
}
QTabBar::tab:selected {
    color: #0284c7;
    border-bottom: 2px solid #0284c7;
}
QStatusBar {
    background-color: #f1f5f9;
    border-top: 1px solid #e2e8f0;
    color: #475569;
    font-size: 11px;
}
"""


def main() -> int:
    """Launch the IEM Designer PySide6 desktop GUI."""
    app = QApplication(sys.argv)
    app.setApplicationName("IEM Designer")
    app.setStyleSheet(DARK_STYLESHEET)

    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
