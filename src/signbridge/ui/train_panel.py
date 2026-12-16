"""Train Mode controls for datasets and recognition models."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QFrame, QGridLayout, QHeaderView, QLabel, QMenu, QPushButton,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from signbridge.vision.landmarks import FrameData

NO_SAVED_MODEL = "No saved model. Train from still poses, signing sequences, or both."


class TrainPanel(QFrame):
    """Owns collection controls and emits requested dataset actions."""

    capture_requested = Signal()
    export_zip_requested = Signal()
    clear_requested = Signal()
    sequences_requested = Signal()
    train_model_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("panel")

        self.capture_btn = QPushButton("Capture current pose")
        self.capture_btn.setObjectName("primary")
        self.capture_btn.setEnabled(False)
        self.status = QLabel("Start the camera to collect samples")
        self.status.setProperty("role", "muted")
        self.status.setWordWrap(True)
        self.motion_status = QLabel()
        self.motion_status.setProperty("role", "muted")
        self.motion_status.setWordWrap(True)

        self.total_label = QLabel("0")
        self.total_label.setProperty("role", "figure")
        self.count_table = QTableWidget(0, 3)
        self.count_table.setHorizontalHeaderLabels(("Label", "Poses", "Sequences"))
        self.count_table.verticalHeader().setVisible(False)
        self.count_table.setShowGrid(False)
        self.count_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.count_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.count_table.setMinimumHeight(150)
        header = self.count_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)

        self.export_zip_btn = QPushButton("Export dataset ZIP")
        self.include_images = QCheckBox("Include saved sequence images in ZIP")
        self.include_images.hide()
        self.clear_btn = QPushButton("Clear dataset")
        self.sequences_btn = QPushButton("Signing sequences…")
        self.train_model_btn = QPushButton("Train recognition model…")
        self.manage_model_btn = QPushButton("Manage model")
        model_menu = QMenu(self.manage_model_btn)
        self.import_model_action = model_menu.addAction("Import model…")
        self.export_model_action = model_menu.addAction("Export model…")
        model_menu.addSeparator()
        self.remove_model_action = model_menu.addAction("Remove saved model…")
        self.manage_model_btn.setMenu(model_menu)
        self.model_status = QLabel(NO_SAVED_MODEL)
        self.model_status.setTextFormat(Qt.TextFormat.PlainText)
        self.model_status.setProperty("role", "muted")
        self.model_status.setWordWrap(True)
        self.export_zip_btn.setEnabled(False)

        summary = QGridLayout()
        summary.setContentsMargins(0, 0, 0, 0)
        summary.setHorizontalSpacing(12)
        summary.setVerticalSpacing(4)
        summary.setColumnStretch(1, 1)
        total_name = QLabel("Total samples")
        total_name.setProperty("role", "secondary")
        summary.addWidget(total_name, 0, 0)
        summary.addWidget(self.total_label, 0, 1, alignment=Qt.AlignmentFlag.AlignRight)

        actions = QGridLayout()
        actions.setContentsMargins(0, 0, 0, 0)
        actions.setHorizontalSpacing(8)
        actions.addWidget(self.export_zip_btn, 0, 0, 1, 2)
        actions.addWidget(self.include_images, 1, 0, 1, 2)
        actions.addWidget(self.clear_btn, 2, 0, 1, 2)

        model_actions = QGridLayout()
        model_actions.setContentsMargins(0, 0, 0, 0)
        model_actions.setHorizontalSpacing(8)
        model_actions.addWidget(self.train_model_btn, 0, 0)
        model_actions.addWidget(self.manage_model_btn, 0, 1)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(8)
        title = QLabel("Training dataset")
        title.setObjectName("panelTitle")
        subtitle = QLabel("Collect labeled poses and signing sequences")
        subtitle.setProperty("role", "muted")
        layout.addWidget(title)
        layout.addWidget(subtitle)
        layout.addWidget(self.capture_btn)
        layout.addWidget(self.status)
        layout.addWidget(self.sequences_btn)
        layout.addWidget(self.motion_status)
        layout.addLayout(summary)
        layout.addWidget(self.count_table, 1)
        layout.addLayout(model_actions)
        layout.addWidget(self.model_status)
        layout.addLayout(actions)

        self.capture_btn.clicked.connect(self.capture_requested.emit)
        self.export_zip_btn.clicked.connect(self.export_zip_requested.emit)
        self.clear_btn.clicked.connect(self.clear_requested.emit)
        self.sequences_btn.clicked.connect(self.sequences_requested.emit)
        self.train_model_btn.clicked.connect(self.train_model_requested.emit)
        self.set_model_actions_enabled(True)

    def set_model_actions_enabled(self, idle: bool, *, saved: bool = False, unreadable: bool = False) -> None:
        self.train_model_btn.setEnabled(idle)
        self.manage_model_btn.setEnabled(idle)
        self.import_model_action.setEnabled(idle)
        self.export_model_action.setEnabled(idle and saved)
        self.remove_model_action.setEnabled(idle and (saved or unreadable))

    def set_sequence_count(self, count: int) -> None:
        self.sequences_btn.setText(f"Signing sequences ({count})…")

    def update_frame(self, frame: FrameData | None, camera_live: bool) -> None:
        has_hands = bool(frame and frame.hands)
        self.capture_btn.setEnabled(camera_live and has_hands)
        if not camera_live:
            self.status.setText("Start the camera to collect samples")
        elif frame is None:
            self.status.setText("Waiting for hand detection…")
        elif not has_hands:
            self.status.setText("No hands detected — position one or both hands in view")
        else:
            hand_count = len(frame.hands)
            noun = "hand" if hand_count == 1 else "hands"
            self.status.setText(f"Ready to capture {hand_count} {noun}")

    def set_dataset_summary(
        self, class_counts: dict[str, int], total: int, sequence_counts: dict[str, int] | None = None,
    ) -> None:
        sequence_counts = sequence_counts or {}
        labels = sorted(class_counts.keys() | sequence_counts.keys())
        self.total_label.setText(str(total))
        self.count_table.setRowCount(len(labels))
        for row, label in enumerate(labels):
            self.count_table.setItem(row, 0, QTableWidgetItem(label))
            for col, count in enumerate((class_counts.get(label, 0), sequence_counts.get(label, 0)), 1):
                count_item = QTableWidgetItem(str(count))
                count_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.count_table.setItem(row, col, count_item)

    def set_export_enabled(self, enabled: bool, *, has_saved_images: bool = False) -> None:
        self.export_zip_btn.setEnabled(enabled)
        self.include_images.setVisible(has_saved_images)
        self.include_images.setEnabled(enabled)
        if not has_saved_images:
            self.include_images.setChecked(False)

    def reset(self) -> None:
        self.capture_btn.setEnabled(False)
        self.status.setText("Start the camera to collect samples")
