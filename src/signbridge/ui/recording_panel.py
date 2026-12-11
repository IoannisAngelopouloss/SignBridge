"""Recording controls: start/stop and JSON/CSV export."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QGridLayout, QLabel, QPushButton, QWidget


class RecordingPanel(QFrame):
    """Emits request signals; the main window owns the recorder."""

    start_requested = Signal()
    stop_requested = Signal()
    export_json_requested = Signal()
    export_csv_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("panel")
        self.record_btn = QPushButton("Start recording")
        self.json_btn = QPushButton("Export JSON")
        self.csv_btn = QPushButton("Export CSV")
        self.status = QLabel("Idle")
        self.frames = QLabel("0")
        self.frames.setProperty("role", "figure")
        self._recording = False

        grid = QGridLayout(self)
        grid.setContentsMargins(16, 12, 16, 12)
        grid.setSpacing(8)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        title = QLabel("Recording")
        title.setObjectName("panelTitle")
        grid.addWidget(title, 0, 0, 1, 2)
        grid.addWidget(self.record_btn, 1, 0, 1, 2)
        grid.addWidget(self.json_btn, 2, 0)
        grid.addWidget(self.csv_btn, 2, 1)
        for row, (name, widget) in enumerate((("Status", self.status), ("Captured frames", self.frames)), 3):
            muted = QLabel(name)
            muted.setProperty("role", "secondary")
            grid.addWidget(muted, row, 0)
            widget.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            grid.addWidget(widget, row, 1)

        self.record_btn.clicked.connect(self._on_record_clicked)
        self.json_btn.clicked.connect(self.export_json_requested)
        self.csv_btn.clicked.connect(self.export_csv_requested)
        self.update_state(camera_on=False, recording=False, has_data=False)

    def _on_record_clicked(self) -> None:
        if self._recording:
            self.stop_requested.emit()
        else:
            self.start_requested.emit()

    def update_state(self, camera_on: bool, recording: bool, has_data: bool) -> None:
        self._recording = recording
        self.record_btn.setText("Stop recording" if recording else "Start recording")
        self.record_btn.setEnabled(camera_on or recording)
        can_export = has_data and not recording
        self.json_btn.setEnabled(can_export)
        self.csv_btn.setEnabled(can_export)
        self.status.setText("Recording…" if recording else ("Stopped" if has_data else "Idle"))

    def set_frame_count(self, count: int) -> None:
        self.frames.setText(str(count))
