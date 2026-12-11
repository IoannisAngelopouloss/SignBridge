from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup, QFrame, QHBoxLayout, QPushButton, QSizePolicy, QWidget,
)


class SourceSelector(QFrame):
    changed = Signal()

    def __init__(self, options: list[tuple[str, str, str]], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("sourceSelector")
        self.setAccessibleName("Input source")
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(2)
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self._names: dict[str, str] = {}
        for index, (label, data, name) in enumerate(options):
            button = QPushButton(label)
            button.setObjectName("sourceSegment")
            button.setCheckable(True)
            button.setChecked(index == 0)
            button.setAccessibleName(name)
            button.setMinimumWidth(76)
            button.setProperty("source", data)
            button.toggled.connect(self._on_toggled)
            layout.addWidget(button)
            self._group.addButton(button)
            self._names[data] = name
        self.setVisible(len(options) > 1)

    def _on_toggled(self, checked: bool) -> None:
        if checked:
            self.changed.emit()

    def current_data(self) -> str:
        button = self._group.checkedButton()
        if button is None:
            return "camera"
        return str(button.property("source"))

    def current_name(self) -> str:
        return self._names.get(self.current_data(), "Camera")
