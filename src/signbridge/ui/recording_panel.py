"""Recording controls: start/stop and JSON/CSV export."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QGridLayout, QGroupBox, QLabel, QPushButton, QWidget


class RecordingPanel(QGroupBox):
    """Emits request signals; the main window owns the recorder."""

    start_requested = Signal()
    stop_requested = Signal()
    export_json_requested = Signal()
    export_csv_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Data recording", parent)
        self.start_btn = QPushButton("● Start Recording")
        self.start_btn.setObjectName("primary")
        self.stop_btn = QPushButton("■ Stop Recording")
        self.stop_btn.setObjectName("danger")
        self.json_btn = QPushButton("Export JSON")
        self.csv_btn = QPushButton("Export CSV")
        self.status = QLabel("Idle")
        self.status.setProperty("role", "value")
        self.frames = QLabel("0")
        self.frames.setProperty("role", "value")

        grid = QGridLayout(self)
        grid.addWidget(self.start_btn, 0, 0)
        grid.addWidget(self.stop_btn, 0, 1)
        grid.addWidget(self.json_btn, 1, 0)
        grid.addWidget(self.csv_btn, 1, 1)
        for row, (name, widget) in enumerate((("Status", self.status), ("Captured frames", self.frames)), 2):
            muted = QLabel(name)
            muted.setProperty("role", "muted")
            grid.addWidget(muted, row, 0)
            grid.addWidget(widget, row, 1)

        self.start_btn.clicked.connect(self.start_requested)
        self.stop_btn.clicked.connect(self.stop_requested)
        self.json_btn.clicked.connect(self.export_json_requested)
        self.csv_btn.clicked.connect(self.export_csv_requested)
        self.update_state(camera_on=False, recording=False, has_data=False)

    def update_state(self, camera_on: bool, recording: bool, has_data: bool) -> None:
        self.start_btn.setEnabled(camera_on and not recording)
        self.stop_btn.setEnabled(recording)
        can_export = has_data and not recording
        self.json_btn.setEnabled(can_export)
        self.csv_btn.setEnabled(can_export)
        self.status.setText("Recording…" if recording else ("Stopped" if has_data else "Idle"))

    def set_frame_count(self, count: int) -> None:
        self.frames.setText(str(count))
