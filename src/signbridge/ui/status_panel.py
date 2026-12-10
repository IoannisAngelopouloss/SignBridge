"""Detection information: hand count, handedness, confidence, FPS, resolution."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QGridLayout, QLabel, QWidget

from signbridge.core.constants import HANDEDNESS_LEFT, HANDEDNESS_RIGHT
from signbridge.vision.landmarks import FrameData


class StatusPanel(QFrame):
    """Read-only grid of live statistics. Labels are created once and only
    their text is updated (and only when it changed)."""

    ROWS = ("Hands detected", "Left hand", "Right hand", "FPS", "Resolution")

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("panel")
        grid = QGridLayout(self)
        grid.setContentsMargins(16, 12, 16, 12)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(4)
        grid.setColumnStretch(1, 1)
        title = QLabel("Detection")
        title.setObjectName("panelTitle")
        grid.addWidget(title, 0, 0, 1, 2)
        self._values: dict[str, QLabel] = {}
        for row, name in enumerate(self.ROWS, start=1):
            label = QLabel(name)
            label.setProperty("role", "secondary")
            label.setMinimumHeight(20)
            value = QLabel("—")
            if name in ("Hands detected", "FPS", "Resolution"):
                value.setProperty("role", "figure")
            value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            grid.addWidget(label, row, 0)
            grid.addWidget(value, row, 1)
            self._values[name] = value
        self.reset()

    def _set(self, key: str, text: str) -> None:
        label = self._values[key]
        if label.text() != text:
            label.setText(text)

    def update_detection(self, frame: FrameData) -> None:
        self._set("Hands detected", str(len(frame.hands)))
        for key, side in (("Left hand", HANDEDNESS_LEFT), ("Right hand", HANDEDNESS_RIGHT)):
            hand = frame.hand(side)
            self._set(key, f"detected · {hand.confidence:.0%}" if hand else "not detected")

    def update_stats(self, fps: float, width: int, height: int) -> None:
        self._set("FPS", f"{fps:.1f}")
        self._set("Resolution", f"{width} × {height}")

    def reset(self) -> None:
        for key in self.ROWS:
            self._set(key, "—")
