"""Live QPainter passive crossover schematic renderer."""

from typing import Optional

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QWidget

from iem_designer.models import DriverChannel, IEMProject


class SchematicWidget(QWidget):
    """Draws a live simplified electrical schematic for the current IEM project."""

    def __init__(self, project: IEMProject, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._project = project
        self.setMinimumHeight(260)

    def set_project(self, project: IEMProject) -> None:
        self._project = project
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor("#0f172a"))

        active = [ch for ch in self._project.channels if ch.enabled]
        if not active:
            p.setPen(QColor("#9ca3af"))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No enabled driver channels")
            return

        w = self.width()
        h = self.height()
        row_h = max(62.0, min(95.0, (h - 32.0) / len(active)))
        y_top = 18.0
        bus_x = 92.0
        gnd_x = w - 26.0

        wire_pen = QPen(QColor("#cbd5e1"), 1.6)
        comp_pen = QPen(QColor("#38bdf8"), 1.8)
        label_pen = QPen(QColor("#e5e7eb"))
        val_pen = QPen(QColor("#fde68a"))
        drv_pen = QPen(QColor("#a78bfa"), 2.0)

        p.setFont(QFont("Segoe UI", 8))

        # Source Vin + Zout on the left
        mid_y = y_top + row_h * (len(active) - 1) * 0.5 + row_h * 0.45
        p.setPen(comp_pen)
        p.drawEllipse(QRectF(10, mid_y - 14, 28, 28))
        p.setPen(label_pen)
        p.drawText(QRectF(10, mid_y - 14, 28, 28), Qt.AlignmentFlag.AlignCenter, "Vin")
        p.setPen(wire_pen)
        p.drawLine(QPointF(38, mid_y), QPointF(48, mid_y))
        p.setPen(comp_pen)
        p.drawRect(QRectF(48, mid_y - 7, 30, 14))
        p.setPen(val_pen)
        p.drawText(QRectF(36, mid_y - 24, 54, 15), Qt.AlignmentFlag.AlignCenter, f"{self._project.source_impedance_ohm:.1f}Ω")
        p.setPen(wire_pen)
        p.drawLine(QPointF(78, mid_y), QPointF(bus_x, mid_y))

        # Vertical distribution bus
        y_first = y_top + row_h * 0.45
        y_last = y_top + row_h * (len(active) - 1) + row_h * 0.45
        p.drawLine(QPointF(bus_x, y_first), QPointF(bus_x, y_last))

        for idx, ch in enumerate(active):
            y = y_top + idx * row_h + row_h * 0.45
            self._draw_channel(p, ch, bus_x, y, gnd_x, wire_pen, comp_pen, drv_pen, label_pen, val_pen)

        # Ground bus on the right
        p.setPen(QPen(QColor("#64748b"), 2.0))
        p.drawLine(QPointF(gnd_x, y_first), QPointF(gnd_x, y_last + 14))
        p.drawLine(QPointF(gnd_x - 8, y_last + 14), QPointF(gnd_x + 8, y_last + 14))
        p.drawLine(QPointF(gnd_x - 5, y_last + 18), QPointF(gnd_x + 5, y_last + 18))

    def _draw_channel(
        self,
        p: QPainter,
        ch: DriverChannel,
        bus_x: float,
        y: float,
        gnd_x: float,
        wire_pen: QPen,
        comp_pen: QPen,
        drv_pen: QPen,
        label_pen: QPen,
        val_pen: QPen,
    ) -> None:
        xo = ch.crossover
        series_items: list[tuple[str, str]] = []
        if xo.enabled:
            if xo.series_r_ohm > 0:
                series_items.append(("R", f"{xo.series_r_ohm:.3g}Ω"))
            if xo.series_l_mh:
                series_items.append(("L", f"{xo.series_l_mh:.3g}mH"))
            if xo.series_c_uf:
                series_items.append(("C", f"{xo.series_c_uf:.3g}µF"))

        cur_x = bus_x
        p.setPen(wire_pen)
        p.drawLine(QPointF(cur_x, y), QPointF(cur_x + 14, y))
        cur_x += 14

        for kind, text in series_items:
            p.setPen(comp_pen)
            if kind == "R":
                p.drawRect(QRectF(cur_x, y - 6, 30, 12))
            elif kind == "L":
                for i in range(3):
                    p.drawArc(QRectF(cur_x + i * 10, y - 7, 10, 14), 0, 180 * 16)
            else:
                p.drawLine(QPointF(cur_x, y), QPointF(cur_x + 11, y))
                p.drawLine(QPointF(cur_x + 11, y - 9), QPointF(cur_x + 11, y + 9))
                p.drawLine(QPointF(cur_x + 17, y - 9), QPointF(cur_x + 17, y + 9))
                p.drawLine(QPointF(cur_x + 17, y), QPointF(cur_x + 30, y))
            p.setPen(val_pen)
            p.drawText(QRectF(cur_x - 8, y - 22, 46, 14), Qt.AlignmentFlag.AlignCenter, text)
            cur_x += 30
            p.setPen(wire_pen)
            p.drawLine(QPointF(cur_x, y), QPointF(cur_x + 10, y))
            cur_x += 10

        # Shunt summary tag if present
        shunt_tags: list[str] = []
        if xo.enabled:
            if xo.shunt_r_ohm:
                shunt_tags.append(f"Rp {xo.shunt_r_ohm:.3g}Ω")
            if xo.shunt_c_uf:
                shunt_tags.append(f"Cp {xo.shunt_c_uf:.3g}µF")
            if xo.shunt_l_mh:
                shunt_tags.append(f"Lp {xo.shunt_l_mh:.3g}mH")
            if xo.zobel_r_ohm and xo.zobel_c_uf:
                shunt_tags.append(f"Zob {xo.zobel_r_ohm:.2g}Ω/{xo.zobel_c_uf:.2g}µF")
            if xo.notch_l_mh and xo.notch_c_uf:
                shunt_tags.append("Notch")
        if shunt_tags:
            p.setPen(QPen(QColor("#34d399")))
            p.drawText(QRectF(bus_x + 14, y + 10, 220, 16), Qt.AlignmentFlag.AlignLeft, " || ".join(shunt_tags))

        # Driver box near right side
        drv_x = max(cur_x + 8, gnd_x - 122)
        p.setPen(wire_pen)
        p.drawLine(QPointF(cur_x, y), QPointF(drv_x, y))

        p.setPen(drv_pen)
        box = QRectF(drv_x, y - 16, 98, 32)
        p.drawRoundedRect(box, 5, 5)
        pol = "−/+" if ch.invert_polarity else "+/−"
        p.setPen(label_pen)
        p.drawText(box.adjusted(4, 2, -4, -14), Qt.AlignmentFlag.AlignCenter, ch.label[:14])
        p.setPen(QPen(QColor("#93c5fd")))
        p.drawText(box.adjusted(4, 15, -4, -1), Qt.AlignmentFlag.AlignCenter, f"{ch.driver.driver_type.value} {pol} {ch.gain_offset_db:+.1f}dB")

        p.setPen(wire_pen)
        p.drawLine(QPointF(drv_x + 98, y), QPointF(gnd_x, y))
