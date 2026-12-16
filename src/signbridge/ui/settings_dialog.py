"""Dialog for the configurable settings."""

from __future__ import annotations

from dataclasses import replace

from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout,
    QFrame, QHBoxLayout, QLabel, QSpinBox, QVBoxLayout, QWidget,
)

from signbridge.core.config import AppConfig
from signbridge.core.constants import MAX_FACES

RESOLUTIONS = ((640, 480), (1280, 720), (1920, 1080))
FIELD_WIDTH = 168


def _conf_spin(value: float) -> QDoubleSpinBox:
    spin = QDoubleSpinBox()
    spin.setRange(0.0, 1.0)
    spin.setSingleStep(0.05)
    spin.setDecimals(2)
    spin.setValue(value)
    return spin


def _row_label(text: str) -> QLabel:
    label = QLabel(text)
    label.setProperty("role", "secondary")
    return label


def _section_title(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("sectionTitle")
    return label


def _rule() -> QFrame:
    line = QFrame()
    line.setObjectName("rule")
    line.setFixedHeight(1)
    return line


class SettingsDialog(QDialog):
    """Edits a copy of the config; call :meth:`result_config` after accept()."""

    def __init__(self, config: AppConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self._config = config

        self.camera = QSpinBox()
        self.camera.setRange(0, 9)
        self.camera.setValue(config.camera_index)
        self.hands = QSpinBox()
        self.hands.setRange(1, 2)
        self.hands.setValue(config.max_hands)
        self.detect = _conf_spin(config.min_detection_confidence)
        self.faces = QSpinBox()
        self.faces.setRange(1, MAX_FACES)
        self.faces.setValue(config.max_faces)
        self.pose_detect = _conf_spin(config.min_pose_detection_confidence)
        self.face_detect = _conf_spin(config.min_face_detection_confidence)
        self.presence = _conf_spin(config.min_presence_confidence)
        self.tracking = _conf_spin(config.min_tracking_confidence)
        self.resolution = QComboBox()
        self._sizes = list(RESOLUTIONS)
        current = (config.frame_width, config.frame_height)
        if current not in self._sizes:
            self._sizes.append(current)
        for width, height in self._sizes:
            self.resolution.addItem(f"{width} × {height}")
        self.resolution.setCurrentIndex(self._sizes.index(current))
        self.mirror = QCheckBox("Mirror the preview (selfie view)")
        self.mirror.setChecked(config.mirror_display)
        self.show_landmark_overlay = QCheckBox("Show landmarks on the preview")
        self.show_landmark_overlay.setChecked(config.show_landmark_overlay)
        self.show_landmark_overlay.setToolTip("Applies immediately. Detection and recording keep running.")
        self.stabilize_hand_overlay = QCheckBox("Stabilize hand overlay")
        self.stabilize_hand_overlay.setChecked(config.stabilize_hand_overlay)
        self.stabilize_hand_overlay.setToolTip(
            "Smooths small movements in the preview. Recorded landmarks stay unchanged."
        )
        self.stabilize_hand_overlay.setEnabled(config.show_landmark_overlay)
        self.show_landmark_overlay.toggled.connect(self.stabilize_hand_overlay.setEnabled)
        self.empty = QCheckBox("Record frames without landmarks")
        self.empty.setChecked(config.record_empty_frames)

        for control in (self.camera, self.hands, self.detect, self.faces, self.pose_detect,
                        self.face_detect, self.presence, self.tracking):
            control.setFixedWidth(FIELD_WIDTH)
            control.setProperty("role", "figure")
        self.resolution.setFixedWidth(FIELD_WIDTH)

        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(24)
        form.setVerticalSpacing(8)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint)
        form.addRow(_section_title("Camera and preview"))
        form.addRow(_row_label("Camera index"), self.camera)
        form.addRow(_row_label("Camera resolution"), self.resolution)
        form.addRow(self.mirror)
        form.addRow(self.show_landmark_overlay)
        form.addRow(self.stabilize_hand_overlay)
        form.addRow(_rule())
        form.addRow(_section_title("Detection"))
        form.addRow(_row_label("Maximum hands"), self.hands)
        form.addRow(_row_label("Hand detection threshold"), self.detect)
        form.addRow(_row_label("Body detection threshold"), self.pose_detect)
        form.addRow(_row_label("Face detection threshold"), self.face_detect)
        form.addRow(_row_label("Maximum faces"), self.faces)
        form.addRow(_row_label("Presence threshold"), self.presence)
        form.addRow(_row_label("Tracking threshold"), self.tracking)
        form.addRow(_rule())
        form.addRow(_section_title("Recording"))
        form.addRow(self.empty)

        panel = QFrame()
        panel.setObjectName("panel")
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(20, 16, 20, 16)
        panel_layout.addLayout(form)

        heading = QVBoxLayout()
        heading.setSpacing(4)
        title = QLabel("Camera and tracking")
        title.setObjectName("dialogTitle")
        subtitle = QLabel("Camera and detection changes apply the next time capture starts")
        subtitle.setProperty("role", "muted")
        subtitle.setWordWrap(True)
        heading.addWidget(title)
        heading.addWidget(subtitle)

        buttons = QDialogButtonBox()
        save = buttons.addButton("Save settings", QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton("Cancel", QDialogButtonBox.ButtonRole.RejectRole)
        save.setObjectName("primary")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        footer = QHBoxLayout()
        footer.addStretch(1)
        footer.addWidget(buttons)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(16)
        layout.addLayout(heading)
        layout.addWidget(panel)
        layout.addLayout(footer)
        self.setMinimumWidth(408)

    def result_config(self) -> AppConfig:
        width, height = self._sizes[self.resolution.currentIndex()]
        cfg = replace(
            self._config,
            camera_index=self.camera.value(), max_hands=self.hands.value(),
            min_detection_confidence=self.detect.value(),
            max_faces=self.faces.value(),
            min_pose_detection_confidence=self.pose_detect.value(),
            min_face_detection_confidence=self.face_detect.value(),
            min_presence_confidence=self.presence.value(),
            min_tracking_confidence=self.tracking.value(),
            frame_width=width, frame_height=height,
            mirror_display=self.mirror.isChecked(),
            show_landmark_overlay=self.show_landmark_overlay.isChecked(),
            stabilize_hand_overlay=self.stabilize_hand_overlay.isChecked(),
            record_empty_frames=self.empty.isChecked(),
        )
        cfg.validate()
        return cfg
