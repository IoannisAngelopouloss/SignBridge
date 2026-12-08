"""Widget that paints the live camera image, keeping its aspect ratio."""

from __future__ import annotations

from PySide6.QtCore import QRect, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter
from PySide6.QtWidgets import QSizePolicy, QWidget

from signbridge.core.constants import COLOR_CYAN
from signbridge.ui.styles import BORDER, SURFACE, TEXT_MUTED


class CameraWidget(QWidget):
    """Paints the latest frame; overlays a message when idle or no hands."""

    PLACEHOLDER = "Camera is off\nPress “Start Camera” to begin"

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._image: QImage | None = None
        self._camera_on = False
        self._hands_detected = False
        self.setMinimumSize(480, 300)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_camera_active(self, active: bool) -> None:
        self._camera_on = active
        if not active:
            self._image = None
            self._hands_detected = False
        self.update()

    def set_hands_detected(self, detected: bool) -> None:
        if detected != self._hands_detected:
            self._hands_detected = detected
            self.update()

    def set_frame(self, image: QImage) -> None:
        self._image = image
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        area = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        p.setPen(QColor(BORDER))
        p.setBrush(QColor(SURFACE))
        p.drawRoundedRect(area, 12, 12)

        if self._image is None:
            p.setPen(QColor(TEXT_MUTED))
            p.setFont(QFont(self.font().family(), 14))
            text = self.PLACEHOLDER if not self._camera_on else "Starting camera…"
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, text)
            return

        img_size = self._image.size()
        target = QRect(0, 0, img_size.width(), img_size.height())
        target.setSize(img_size.scaled(self.size() - QSize(8, 8), Qt.AspectRatioMode.KeepAspectRatio))
        target.moveCenter(self.rect().center())
        p.drawImage(target, self._image)

        if not self._hands_detected:
            msg = "No hands detected"
            p.setFont(QFont(self.font().family(), 13, QFont.Weight.DemiBold))
            w = p.fontMetrics().horizontalAdvance(msg) + 36
            badge = QRect(0, 0, w, 36)
            badge.moveCenter(target.center())
            badge.moveBottom(target.bottom() - 16)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(11, 18, 32, 200))
            p.drawRoundedRect(badge, 18, 18)
            p.setPen(QColor(COLOR_CYAN))
            p.drawText(badge, Qt.AlignmentFlag.AlignCenter, msg)
