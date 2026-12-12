"""Widget that paints the live camera image, keeping its aspect ratio."""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRect, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from signbridge.core.constants import FINGERTIP_INDICES, HAND_CONNECTIONS
from signbridge.ui.styles import ACCENT, BORDER, TEXT, TEXT_MUTED, VIEWFINDER


class CameraWidget(QWidget):
    """Paints the latest frame; overlays a message when idle or no hands."""

    # Illustrative positions in MediaPipe order, not recorded or detected data.
    IDLE_LANDMARKS = (
        (104, 170),
        (84, 139), (61, 119), (40, 100), (21, 86),
        (86, 93), (76, 62), (68, 40), (62, 22),
        (108, 88), (108, 52), (108, 29), (108, 10),
        (129, 94), (138, 64), (144, 43), (148, 26),
        (148, 108), (162, 85), (173, 68), (181, 54),
    )

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._image: QImage | None = None
        self._camera_on = False
        self._hands_detected = False
        self._pose_label: str | None = None
        self._source_name = "Camera"
        self.setAccessibleName("Camera preview")
        self.setMinimumSize(416, 300)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_camera_active(self, active: bool) -> None:
        self._camera_on = active
        if not active:
            self._image = None
            self._hands_detected = False
            self._pose_label = None
        self.update()

    def set_source_name(self, name: str) -> None:
        self._source_name = name
        self.setAccessibleName(f"{name} preview")
        self.update()

    def set_hands_detected(self, detected: bool) -> None:
        if detected != self._hands_detected:
            self._hands_detected = detected
            self.update()

    def set_frame(self, image: QImage) -> None:
        self._image = image
        self.update()

    def set_pose_label(self, label: str | None) -> None:
        if label != self._pose_label:
            self._pose_label = label
            self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        area = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        p.setPen(QColor(BORDER))
        p.setBrush(QColor(VIEWFINDER))
        p.drawRoundedRect(area, 12, 12)

        if self._image is None:
            if self._camera_on:
                self._draw_caption(p, area, f"Starting {self._source_name.lower()}…", 16, TEXT_MUTED)
            else:
                self._draw_idle(p, area)
            return

        img_size = self._image.size()
        target = QRect(0, 0, img_size.width(), img_size.height())
        target.setSize(img_size.scaled(self.size() - QSize(8, 8), Qt.AspectRatioMode.KeepAspectRatio))
        target.moveCenter(self.rect().center())
        p.drawImage(target, self._image)

        if self._pose_label or not self._hands_detected:
            font = QFont(self.font())
            font.setPixelSize(24 if self._pose_label else 13)
            p.setFont(font)
            msg = p.fontMetrics().elidedText(
                self._pose_label or "No hands detected", Qt.TextElideMode.ElideRight,
                max(0, target.width() - 48))
            badge = QRect(0, 0, p.fontMetrics().horizontalAdvance(msg) + 24,
                          44 if self._pose_label else 32)
            if target.height() < badge.height() or target.width() < 48:
                return
            badge.moveCenter(target.center())
            badge.moveBottom(target.bottom() - min(16, target.height() - badge.height()))
            p.setPen(Qt.PenStyle.NoPen)
            background = QColor(VIEWFINDER)
            background.setAlpha(220)
            p.setBrush(background)
            p.drawRoundedRect(badge, 8, 8)
            p.setPen(QColor(TEXT))
            p.drawText(badge, Qt.AlignmentFlag.AlignCenter, msg)

    def _draw_idle(self, p: QPainter, area: QRectF) -> None:
        illustration_size = min(224, int(area.height()) - 100)
        scale = illustration_size / 200
        center = area.center()
        top = center.y() - (illustration_size + 64) / 2
        frame = QRectF(center.x() - illustration_size / 2, top,
                       illustration_size, illustration_size)

        # Viewfinder corners mark the bounds of the illustrative capture area.
        p.setPen(QPen(QColor(BORDER), 1.5))
        for x, direction_x in ((frame.left(), 1), (frame.right(), -1)):
            for y, direction_y in ((frame.top(), 1), (frame.bottom(), -1)):
                corner = QPointF(x, y)
                p.drawLine(corner, corner + QPointF(16 * direction_x, 0))
                p.drawLine(corner, corner + QPointF(0, 16 * direction_y))

        points = [QPointF(frame.left() + x * scale, top + (y + 10) * scale)
                  for x, y in self.IDLE_LANDMARKS]
        connection_pen = QPen(QColor("#476A9F"), 1.5)
        connection_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(connection_pen)
        for a, b in HAND_CONNECTIONS:
            p.drawLine(points[a], points[b])
        for index, point in enumerate(points):
            tip = index in FINGERTIP_INDICES
            p.setPen(QPen(QColor(ACCENT), 1.5))
            p.setBrush(QColor(ACCENT if tip else VIEWFINDER))
            radius = 4 if tip else 3
            p.drawEllipse(point, radius, radius)

        caption_top = frame.bottom() + 16
        self._draw_caption(p, QRectF(area.x(), caption_top, area.width(), 28),
                           f"{self._source_name} is off", 20, TEXT)
        self._draw_caption(p, QRectF(area.x(), caption_top + 28, area.width(), 20),
                           f"Start {self._source_name.lower()} to see live hand landmarks", 13, TEXT_MUTED)

    def _draw_caption(self, p: QPainter, area: QRectF, text: str, size: int, color: str) -> None:
        font = QFont(self.font())
        font.setPixelSize(size)
        p.setFont(font)
        p.setPen(QColor(color))
        p.drawText(area, Qt.AlignmentFlag.AlignCenter, text)
