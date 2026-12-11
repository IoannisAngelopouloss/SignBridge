"""Top-level Track and Train mode selector."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QButtonGroup, QFrame, QHBoxLayout, QPushButton, QWidget


class ModeSelector(QFrame):
    """Exclusive selector for the application's current workspace mode."""

    changed = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("modeSelector")
        self.setAccessibleName("Application mode")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(2)
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)

        self.track_button = QPushButton("Track")
        self.track_button.setObjectName("modeSegment")
        self.track_button.setCheckable(True)
        self.track_button.setChecked(True)
        self.track_button.setAccessibleName("Track mode")
        self.track_button.setProperty("mode", "track")
        self.track_button.toggled.connect(self._on_toggled)
        layout.addWidget(self.track_button)
        self._group.addButton(self.track_button)

        self.train_button = QPushButton("Train")
        self.train_button.setObjectName("modeSegment")
        self.train_button.setCheckable(True)
        self.train_button.setAccessibleName("Train mode")
        self.train_button.setProperty("mode", "train")
        self.train_button.toggled.connect(self._on_toggled)
        layout.addWidget(self.train_button)
        self._group.addButton(self.train_button)

    def current_data(self) -> str:
        button = self._group.checkedButton()
        if button is None:
            return "track"
        return str(button.property("mode"))

    def _on_toggled(self, checked: bool) -> None:
        if checked:
            self.changed.emit(self.current_data())
