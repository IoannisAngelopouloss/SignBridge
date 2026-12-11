"""Dialog for assigning a Greek or custom label to a captured hand pose."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QGridLayout, QLabel, QLineEdit, QPushButton,
    QVBoxLayout, QWidget,
)

from signbridge.data.training_dataset import normalize_training_label

GREEK_LETTERS: tuple[str, ...] = (
    "Α", "Β", "Γ", "Δ", "Ε", "Ζ",
    "Η", "Θ", "Ι", "Κ", "Λ", "Μ",
    "Ν", "Ξ", "Ο", "Π", "Ρ", "Σ",
    "Τ", "Υ", "Φ", "Χ", "Ψ", "Ω",
)


class LabelPoseDialog(QDialog):
    """Collects one non-empty label for a captured pose."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Label captured pose")
        self.setModal(True)
        self.setMinimumWidth(420)

        heading = QVBoxLayout()
        heading.setSpacing(4)
        title = QLabel("Label captured pose")
        title.setObjectName("dialogTitle")
        subtitle = QLabel("Choose the Greek letter represented by this hand position.")
        subtitle.setProperty("role", "muted")
        subtitle.setWordWrap(True)
        heading.addWidget(title)
        heading.addWidget(subtitle)

        self.letter_buttons: dict[str, QPushButton] = {}
        grid = QGridLayout()
        grid.setSpacing(6)
        for index, letter in enumerate(GREEK_LETTERS):
            button = QPushButton(letter)
            button.setObjectName("greekLetter")
            button.setAccessibleName(f"Greek letter {letter}")
            button.clicked.connect(lambda _checked=False, value=letter: self.letter_input.setText(value))
            grid.addWidget(button, index // 6, index % 6)
            self.letter_buttons[letter] = button

        custom = QLabel("Or enter another label")
        custom.setProperty("role", "secondary")
        self.letter_input = QLineEdit()
        self.letter_input.setPlaceholderText("Letter or sign label")
        self.letter_input.setMaxLength(64)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        save = buttons.button(QDialogButtonBox.StandardButton.Save)
        save.setText("Save sample")
        save.setObjectName("primary")
        save.setEnabled(False)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self.letter_input.textChanged.connect(self._update_save_state)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(16)
        layout.addLayout(heading)
        layout.addLayout(grid)
        layout.addWidget(custom)
        layout.addWidget(self.letter_input)
        layout.addWidget(buttons)

    def selected_label(self) -> str:
        return normalize_training_label(self.letter_input.text())

    def _update_save_state(self, _text: str) -> None:
        save = self.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Save)
        save.setEnabled(bool(self.selected_label()))
