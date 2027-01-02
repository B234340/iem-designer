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
        self._theme: str = "dark"
        self._update_min_height()

    def set_project(self, project: IEMProject) -> None:
        self._project = project
        self._update_min_height()
        self.update()

    def set_theme(self, theme: str) -> None:
        self._theme = "light" if theme == "light" else "dark"
        self.update()

    def _update_min_height(self) -> None:
        n_active = sum(1 for ch in self._project.channels if ch.enabled)
        self.setMinimumHeight(max(220, n_active * 76 + 44))

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        is_light = self._theme == "light"
        p.fillRect(self.rect(), QColor("#f8fafc" if is_light else "#0f172a"))

        active = [ch for ch in self._project.channels if ch.enabled]
        if not active:
            p.setPen(QColor("#64748b" if is_light else "#9ca3af"))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No enabled driver channels")
            return

        w = max(self.width(), 320)
        h = self.height()
        row_h = max(72.0, min(98.0, (h - 32.0) / len(active)))
        y_top = 18.0
        bus_x = 86.0
        gnd_x = w - 22.0

        wire_pen = QPen(QColor("#475569" if is_light else "#cbd5e1"), 1.6)
        comp_pen = QPen(QColor("#0284c7" if is_light else "#38bdf8"), 1.8)
        label_pen = QPen(QColor("#0f172a" if is_light else "#e5e7eb"))
        val_pen = QPen(QColor("#b45309" if is_light else "#fde68a"))
        drv_pen = QPen(QColor("#7c3aed" if is_light else "#a78bfa"), 2.0)
        tag_col = QColor("#047857" if is_light else "#34d399")
        sub_col = QColor("#2563eb" if is_light else "#93c5fd")

        p.setFont(QFont("Segoe UI", 8))

        # Source Vin + Zout on the left
        mid_y = y_top + row_h * (len(active) - 1) * 0.5 + row_h * 0.45
        p.setPen(comp_pen)
        p.drawEllipse(QRectF(8, mid_y - 14, 28, 28))
        p.setPen(label_pen)
        p.drawText(QRectF(8, mid_y - 14, 28, 28), Qt.AlignmentFlag.AlignCenter, "Vin")
        p.setPen(wire_pen)
        p.drawLine(QPointF(36, mid_y), QPointF(46, mid_y))
        p.setPen(comp_pen)
        p.drawRect(QRectF(46, mid_y - 7, 28, 14))
        p.setPen(val_pen)
        p.drawText(QRectF(34, mid_y - 24, 52, 15), Qt.AlignmentFlag.AlignCenter, f"{self._project.source_impedance_ohm:.1f}Ω")
        p.setPen(wire_pen)
        p.drawLine(QPointF(74, mid_y), QPointF(bus_x, mid_y))

        # Vertical distribution bus
        y_first = y_top + row_h * 0.45
        y_last = y_top + row_h * (len(active) - 1) + row_h * 0.45
        p.drawLine(QPointF(bus_x, y_first), QPointF(bus_x, y_last))

        for idx, ch in enumerate(active):
            y = y_top + idx * row_h + row_h * 0.45
            self._draw_channel(p, ch, bus_x, y, gnd_x, wire_pen, comp_pen, drv_pen, label_pen, val_pen, tag_col, sub_col)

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
        tag_col: QColor,
        sub_col: QColor,
    ) -> None:
        xo = ch.crossover
        series_items: list[tuple[str, str]] = []
        if xo.enabled:
            if xo.series_r_ohm > 0:
                lbl = f"{xo.series_r_ohm:.3g}Ω"
                if xo.series_r_bypass_c_uf:
                    lbl += f"||{xo.series_r_bypass_c_uf:.2g}µF"
                series_items.append(("R", lbl))
            if xo.series_l_mh:
                lbl = f"{xo.series_l_mh:.3g}mH"
                if xo.series_l_dcr_ohm > 0:
                    lbl += f"({xo.series_l_dcr_ohm:.2g}Ω)"
                series_items.append(("L", lbl))
            if xo.series_c_uf:
                series_items.append(("C", f"{xo.series_c_uf:.3g}µF"))

        box_w = min(98.0, max(76.0, (gnd_x - bus_x) * 0.30))
        drv_x = gnd_x - box_w - 14.0
        avail_w = max(drv_x - bus_x - 20.0, 48.0)
        n_ser = len(series_items)
        step_w = min(38.0, avail_w / max(n_ser, 1))
        comp_w = max(18.0, step_w - 8.0)

        cur_x = bus_x
        p.setPen(wire_pen)
        p.drawLine(QPointF(cur_x, y), QPointF(cur_x + 10, y))
        cur_x += 10

        for kind, text in series_items:
            p.setPen(comp_pen)
            if kind == "R":
                p.drawRect(QRectF(cur_x, y - 6, comp_w, 12))
            elif kind == "L":
                arc_w = comp_w / 3.0
                for i in range(3):
                    p.drawArc(QRectF(cur_x + i * arc_w, y - 7, arc_w, 14), 0, 180 * 16)
            else:
                mid = cur_x + comp_w * 0.5
                p.drawLine(QPointF(cur_x, y), QPointF(mid - 3, y))
                p.drawLine(QPointF(mid - 3, y - 9), QPointF(mid - 3, y + 9))
                p.drawLine(QPointF(mid + 3, y - 9), QPointF(mid + 3, y + 9))
                p.drawLine(QPointF(mid + 3, y), QPointF(cur_x + comp_w, y))
            p.setPen(val_pen)
            p.drawText(QRectF(cur_x - 10, y - 22, comp_w + 20, 14), Qt.AlignmentFlag.AlignCenter, text)
            cur_x += comp_w
            p.setPen(wire_pen)
            p.drawLine(QPointF(cur_x, y), QPointF(cur_x + 8, y))
            cur_x += 8

        # Shunt / stage-2 / transformer summary tags below the rail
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
            if xo.stage2_series_c_uf or xo.stage2_series_l_mh or xo.stage2_shunt_c_uf or xo.stage2_shunt_l_mh:
                shunt_tags.append("St2")
            if xo.transformer.enabled:
                shunt_tags.append(f"TF 1:{xo.transformer.turns_ratio:.2g}")
        if shunt_tags:
            p.setPen(QPen(tag_col))
            p.drawText(
                QRectF(bus_x + 8, y + 12, max(gnd_x - bus_x - 16, 120.0), 16),
                Qt.AlignmentFlag.AlignLeft,
                " || ".join(shunt_tags),
            )

        # Wire to driver box clamped inside gnd_x
        p.setPen(wire_pen)
        p.drawLine(QPointF(cur_x, y), QPointF(drv_x, y))

        p.setPen(drv_pen)
        box = QRectF(drv_x, y - 16, box_w, 32)
        p.drawRoundedRect(box, 5, 5)
        pol = "−/+" if ch.invert_polarity else "+/−"
        p.setPen(label_pen)
        p.drawText(box.adjusted(4, 2, -4, -14), Qt.AlignmentFlag.AlignCenter, ch.label[:14])
        p.setPen(QPen(sub_col))
        p.drawText(
            box.adjusted(4, 15, -4, -1),
            Qt.AlignmentFlag.AlignCenter,
            f"{ch.driver.driver_type.value} {pol} {ch.gain_offset_db:+.1f}dB",
        )

        p.setPen(wire_pen)
        p.drawLine(QPointF(drv_x + box_w, y), QPointF(gnd_x, y))
