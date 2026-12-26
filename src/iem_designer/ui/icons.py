"""Minimalist HiDPI vector line icons rendered via QPainter (zero external assets)."""

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap


def make_icon(name: str, color: str = "#cbd5e1", size: int = 18) -> QIcon:
    """Return a crisp 2x HiDPI monochrome line icon for the modern CAD toolbar."""
    dpr = 2.0
    px_size = int(size * dpr)
    pm = QPixmap(px_size, px_size)
    pm.fill(Qt.GlobalColor.transparent)
    pm.setDevicePixelRatio(dpr)

    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    pen = QPen(QColor(color), 1.65, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)

    s = float(size)
    if name == "undo":
        path = QPainterPath(QPointF(s * 0.25, s * 0.42))
        path.lineTo(s * 0.62, s * 0.42)
        path.cubicTo(s * 0.82, s * 0.42, s * 0.82, s * 0.74, s * 0.58, s * 0.74)
        path.lineTo(s * 0.36, s * 0.74)
        p.drawPath(path)
        p.drawLine(QPointF(s * 0.40, s * 0.26), QPointF(s * 0.22, s * 0.42))
        p.drawLine(QPointF(s * 0.22, s * 0.42), QPointF(s * 0.40, s * 0.58))
    elif name == "redo":
        path = QPainterPath(QPointF(s * 0.75, s * 0.42))
        path.lineTo(s * 0.38, s * 0.42)
        path.cubicTo(s * 0.18, s * 0.42, s * 0.18, s * 0.74, s * 0.42, s * 0.74)
        path.lineTo(s * 0.64, s * 0.74)
        p.drawPath(path)
        p.drawLine(QPointF(s * 0.60, s * 0.26), QPointF(s * 0.78, s * 0.42))
        p.drawLine(QPointF(s * 0.78, s * 0.42), QPointF(s * 0.60, s * 0.58))
    elif name == "save":
        p.drawRoundedRect(QRectF(s * 0.18, s * 0.18, s * 0.64, s * 0.64), 2.0, 2.0)
        p.drawRect(QRectF(s * 0.32, s * 0.18, s * 0.36, s * 0.22))
        p.drawRect(QRectF(s * 0.30, s * 0.56, s * 0.40, s * 0.26))
    elif name == "shell":
        # Isometric cube wireframe
        top = QPainterPath(QPointF(s * 0.50, s * 0.15))
        top.lineTo(s * 0.82, s * 0.32)
        top.lineTo(s * 0.50, s * 0.50)
        top.lineTo(s * 0.18, s * 0.32)
        top.closeSubpath()
        p.drawPath(top)
        p.drawLine(QPointF(s * 0.18, s * 0.32), QPointF(s * 0.18, s * 0.68))
        p.drawLine(QPointF(s * 0.82, s * 0.32), QPointF(s * 0.82, s * 0.68))
        p.drawLine(QPointF(s * 0.50, s * 0.50), QPointF(s * 0.50, s * 0.85))
        p.drawLine(QPointF(s * 0.18, s * 0.68), QPointF(s * 0.50, s * 0.85))
        p.drawLine(QPointF(s * 0.82, s * 0.68), QPointF(s * 0.50, s * 0.85))
    elif name == "driver":
        # Concentric speaker driver icon
        p.drawEllipse(QRectF(s * 0.16, s * 0.16, s * 0.68, s * 0.68))
        p.drawEllipse(QRectF(s * 0.36, s * 0.36, s * 0.28, s * 0.28))
    elif name == "move":
        # 4-way precision move arrows
        p.drawLine(QPointF(s * 0.50, s * 0.16), QPointF(s * 0.50, s * 0.84))
        p.drawLine(QPointF(s * 0.16, s * 0.50), QPointF(s * 0.84, s * 0.50))
        p.drawLine(QPointF(s * 0.38, s * 0.28), QPointF(s * 0.50, s * 0.16))
        p.drawLine(QPointF(s * 0.62, s * 0.28), QPointF(s * 0.50, s * 0.16))
        p.drawLine(QPointF(s * 0.38, s * 0.72), QPointF(s * 0.50, s * 0.84))
        p.drawLine(QPointF(s * 0.62, s * 0.72), QPointF(s * 0.50, s * 0.84))
        p.drawLine(QPointF(s * 0.28, s * 0.38), QPointF(s * 0.16, s * 0.50))
        p.drawLine(QPointF(s * 0.28, s * 0.62), QPointF(s * 0.16, s * 0.50))
        p.drawLine(QPointF(s * 0.72, s * 0.38), QPointF(s * 0.84, s * 0.50))
        p.drawLine(QPointF(s * 0.72, s * 0.62), QPointF(s * 0.84, s * 0.50))
    elif name == "optimize":
        # Tuning sliders icon
        for y_f, x_knob in ((0.28, 0.38), (0.50, 0.65), (0.72, 0.46)):
            y = s * y_f
            p.drawLine(QPointF(s * 0.18, y), QPointF(s * x_knob - 2.6, y))
            p.drawLine(QPointF(s * x_knob + 2.6, y), QPointF(s * 0.82, y))
            p.drawEllipse(QPointF(s * x_knob, y), 2.3, 2.3)
    elif name == "measure":
        # Target crosshair / waveform icon
        p.drawEllipse(QRectF(s * 0.18, s * 0.18, s * 0.64, s * 0.64))
        p.drawLine(QPointF(s * 0.50, s * 0.12), QPointF(s * 0.50, s * 0.28))
        p.drawLine(QPointF(s * 0.50, s * 0.72), QPointF(s * 0.50, s * 0.88))
        p.drawLine(QPointF(s * 0.12, s * 0.50), QPointF(s * 0.28, s * 0.50))
        p.drawLine(QPointF(s * 0.72, s * 0.50), QPointF(s * 0.88, s * 0.50))
        p.drawEllipse(QPointF(s * 0.50, s * 0.50), 1.6, 1.6)
    elif name == "xray":
        # Eye icon
        path = QPainterPath(QPointF(s * 0.14, s * 0.50))
        path.quadTo(s * 0.50, s * 0.14, s * 0.86, s * 0.50)
        path.quadTo(s * 0.50, s * 0.86, s * 0.14, s * 0.50)
        p.drawPath(path)
        p.drawEllipse(QPointF(s * 0.50, s * 0.50), 2.6, 2.6)
    elif name == "section":
        # Half-sliced circle cutaway icon
        p.drawArc(QRectF(s * 0.16, s * 0.16, s * 0.68, s * 0.68), 90 * 16, 180 * 16)
        dash_pen = QPen(QColor(color), 1.5, Qt.PenStyle.DashLine)
        p.setPen(dash_pen)
        p.drawLine(QPointF(s * 0.50, s * 0.14), QPointF(s * 0.50, s * 0.86))
        p.setPen(pen)
        p.drawLine(QPointF(s * 0.50, s * 0.34), QPointF(s * 0.72, s * 0.34))
        p.drawLine(QPointF(s * 0.50, s * 0.50), QPointF(s * 0.80, s * 0.50))
        p.drawLine(QPointF(s * 0.50, s * 0.66), QPointF(s * 0.72, s * 0.66))
    elif name == "autopack":
        # 4 aligned squares inside a layout frame
        p.drawRoundedRect(QRectF(s * 0.18, s * 0.18, s * 0.28, s * 0.28), 1.2, 1.2)
        p.drawRoundedRect(QRectF(s * 0.54, s * 0.18, s * 0.28, s * 0.28), 1.2, 1.2)
        p.drawRoundedRect(QRectF(s * 0.18, s * 0.54, s * 0.28, s * 0.28), 1.2, 1.2)
        p.drawRoundedRect(QRectF(s * 0.54, s * 0.54, s * 0.28, s * 0.28), 1.2, 1.2)
    elif name == "chart":
        # Smooth frequency curve icon
        p.drawLine(QPointF(s * 0.18, s * 0.20), QPointF(s * 0.18, s * 0.82))
        p.drawLine(QPointF(s * 0.18, s * 0.82), QPointF(s * 0.84, s * 0.82))
        wave = QPainterPath(QPointF(s * 0.24, s * 0.62))
        wave.cubicTo(s * 0.40, s * 0.24, s * 0.56, s * 0.74, s * 0.80, s * 0.30)
        p.drawPath(wave)
    elif name == "play":
        tri = QPainterPath(QPointF(s * 0.30, s * 0.22))
        tri.lineTo(s * 0.78, s * 0.50)
        tri.lineTo(s * 0.30, s * 0.78)
        tri.closeSubpath()
        p.setBrush(QColor(color))
        p.drawPath(tri)
    elif name == "export":
        # Document + down arrow
        p.drawRoundedRect(QRectF(s * 0.22, s * 0.16, s * 0.56, s * 0.68), 2.0, 2.0)
        p.drawLine(QPointF(s * 0.34, s * 0.36), QPointF(s * 0.66, s * 0.36))
        p.drawLine(QPointF(s * 0.34, s * 0.52), QPointF(s * 0.66, s * 0.52))
        p.drawLine(QPointF(s * 0.34, s * 0.68), QPointF(s * 0.54, s * 0.68))
    elif name == "plane":
        # Tilted parallelogram plane + upward perpendicular normal arrow
        quad = QPainterPath(QPointF(s * 0.14, s * 0.70))
        quad.lineTo(s * 0.66, s * 0.70)
        quad.lineTo(s * 0.86, s * 0.46)
        quad.lineTo(s * 0.34, s * 0.46)
        quad.closeSubpath()
        p.drawPath(quad)
        p.drawLine(QPointF(s * 0.50, s * 0.58), QPointF(s * 0.50, s * 0.14))
        p.drawLine(QPointF(s * 0.37, s * 0.27), QPointF(s * 0.50, s * 0.14))
        p.drawLine(QPointF(s * 0.63, s * 0.27), QPointF(s * 0.50, s * 0.14))

    p.end()
    return QIcon(pm)
