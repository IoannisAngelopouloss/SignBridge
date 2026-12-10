"""Dialog for the configurable settings."""

from __future__ import annotations

from dataclasses import replace

from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout,
    QLabel, QSpinBox, QVBoxLayout, QWidget,
)

from signbridge.core.config import AppConfig

RESOLUTIONS = ((640, 480), (1280, 720), (1920, 1080))


def _conf_spin(value: float) -> QDoubleSpinBox:
    spin = QDoubleSpinBox()
    spin.setRange(0.0, 1.0)
    spin.setSingleStep(0.05)
    spin.setDecimals(2)
    spin.setValue(value)
    return spin


class SettingsDialog(QDialog):
    """Edits a copy of the config; call :meth:`result_config` after accept()."""

    def __init__(self, config: AppConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self._config = config

        self.camera = QSpinBox(); self.camera.setRange(0, 9); self.camera.setValue(config.camera_index)
        self.hands = QSpinBox(); self.hands.setRange(1, 2); self.hands.setValue(config.max_hands)
        self.detect = _conf_spin(config.min_detection_confidence)
        self.presence = _conf_spin(config.min_presence_confidence)
        self.tracking = _conf_spin(config.min_tracking_confidence)
        self.resolution = QComboBox()
        self._sizes = list(RESOLUTIONS)
        current = (config.frame_width, config.frame_height)
        if current not in self._sizes:
            self._sizes.append(current)
        for w, h in self._sizes:
            self.resolution.addItem(f"{w} × {h}")
        self.resolution.setCurrentIndex(self._sizes.index(current))
        self.mirror = QCheckBox("Mirror the preview (selfie view)")
        self.mirror.setChecked(config.mirror_display)
        self.empty = QCheckBox("Record frames without hands")
        self.empty.setChecked(config.record_empty_frames)

        form = QFormLayout()
        form.setHorizontalSpacing(24)
        form.setVerticalSpacing(8)
        form.addRow("Camera index", self.camera)
        form.addRow("Maximum hands", self.hands)
        form.addRow("Detection confidence", self.detect)
        form.addRow("Presence confidence", self.presence)
        form.addRow("Tracking confidence", self.tracking)
        form.addRow("Camera resolution", self.resolution)
        form.addRow(self.mirror)
        form.addRow(self.empty)

        note = QLabel("Camera and detection changes apply the next time the camera starts.")
        note.setProperty("role", "muted")
        note.setWordWrap(True)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        save = buttons.button(QDialogButtonBox.StandardButton.Ok)
        save.setText("Save settings")
        save.setObjectName("primary")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(16)
        title = QLabel("Camera and tracking")
        title.setObjectName("panelTitle")
        layout.addWidget(title)
        layout.addLayout(form)
        layout.addWidget(note)
        layout.addWidget(buttons)
        self.setMinimumWidth(420)

    def result_config(self) -> AppConfig:
        width, height = self._sizes[self.resolution.currentIndex()]
        cfg = replace(
            self._config,
            camera_index=self.camera.value(), max_hands=self.hands.value(),
            min_detection_confidence=self.detect.value(),
            min_presence_confidence=self.presence.value(),
            min_tracking_confidence=self.tracking.value(),
            frame_width=width, frame_height=height,
            mirror_display=self.mirror.isChecked(),
            record_empty_frames=self.empty.isChecked(),
        )
        cfg.validate()
        return cfg
