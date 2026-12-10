"""Main application window: wires camera worker, recorder and panels together."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QCloseEvent, QImage
from PySide6.QtWidgets import (
    QFileDialog, QFrame, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPushButton,
    QScrollArea, QSplitter, QStatusBar, QVBoxLayout, QWidget,
)

from signbridge.camera.camera_worker import CameraWorker
from signbridge.core.config import DEFAULT_EXPORT_DIR, AppConfig
from signbridge.core.constants import APP_NAME, APP_VERSION
from signbridge.data.exporter import export_csv, export_json
from signbridge.data.recorder import Recorder
from signbridge.data.schemas import SessionMetadata
from signbridge.ui.camera_widget import CameraWidget
from signbridge.ui.landmark_panel import LandmarkPanel
from signbridge.ui.recording_panel import RecordingPanel
from signbridge.ui.settings_dialog import SettingsDialog
from signbridge.ui.status_panel import StatusPanel
from signbridge.utils.logger import get_logger
from signbridge.vision.hand_tracker import model_missing_message
from signbridge.vision.landmarks import FrameData

log = get_logger(__name__)


def _pill(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("statusText")
    label.setProperty("state", "idle")
    return label


def _set_pill(label: QLabel, text: str, state: str) -> None:
    """Update status text, re-polishing only when its state changes."""
    label.setText(text)
    if label.property("state") != state:
        label.setProperty("state", state)
        label.style().unpolish(label)
        label.style().polish(label)


class MainWindow(QMainWindow):
    """Top-level window."""

    def __init__(self, config: AppConfig | None = None) -> None:
        super().__init__()
        self.config = config or AppConfig.load()
        self.recorder = Recorder(self.config.max_recording_frames, self.config.record_empty_frames)
        self._worker: CameraWorker | None = None
        self._unsaved = False
        self._hands_seen = False

        self.setWindowTitle(f"{APP_NAME} {APP_VERSION}")
        self.resize(1360, 820)
        self.setMinimumSize(900, 600)
        self._build_ui()
        self._refresh_buttons()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("root")
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self._build_topbar())

        self.camera_widget = CameraWidget()
        self.start_btn = QPushButton("Start camera")
        self.start_btn.setObjectName("primary")
        self.stop_btn = QPushButton("Stop camera")
        self.settings_btn = QPushButton("Settings")
        self.start_btn.clicked.connect(self.start_camera)
        self.stop_btn.clicked.connect(self.stop_camera)
        self.settings_btn.clicked.connect(self.open_settings)
        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        buttons.addWidget(self.start_btn)
        buttons.addWidget(self.stop_btn)
        buttons.addStretch(1)
        buttons.addWidget(self.settings_btn)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(24, 20, 0, 20)
        left_layout.setSpacing(12)
        heading = QVBoxLayout()
        heading.setSpacing(4)
        title = QLabel("Hand tracking")
        title.setObjectName("workspaceTitle")
        subtitle = QLabel("Capture and inspect 21 landmarks per hand")
        subtitle.setProperty("role", "secondary")
        heading.addWidget(title)
        heading.addWidget(subtitle)
        left_layout.addLayout(heading)
        left_layout.addWidget(self.camera_widget, 1)
        left_layout.addLayout(buttons)

        self.status_panel = StatusPanel()
        self.recording_panel = RecordingPanel()
        self.landmark_panel = LandmarkPanel()
        side = QWidget()
        side.setObjectName("inspector")
        side_layout = QVBoxLayout(side)
        side_layout.setContentsMargins(0, 20, 24, 20)
        side_layout.setSpacing(12)
        side_layout.addWidget(self.status_panel)
        side_layout.addWidget(self.recording_panel)
        side_layout.addWidget(self.landmark_panel, 1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(side)
        # Leave room for both scrollbars and platform-specific table fonts.
        scroll.setMinimumWidth(440)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left)
        splitter.addWidget(scroll)
        splitter.setHandleWidth(16)
        splitter.setSizes([920, 424])
        splitter.setChildrenCollapsible(False)
        outer.addWidget(splitter, 1)

        self.setCentralWidget(root)
        self.setStatusBar(QStatusBar())
        self.statusBar().setContentsMargins(20, 0, 20, 0)
        self.statusBar().setFixedHeight(32)
        privacy = QLabel("Landmarks only · No video stored")
        privacy.setProperty("role", "muted")
        self.statusBar().addPermanentWidget(privacy)
        self.statusBar().showMessage("Ready")

        rp = self.recording_panel
        rp.start_requested.connect(self.start_recording)
        rp.stop_requested.connect(self.stop_recording)
        rp.export_json_requested.connect(lambda: self.export("json"))
        rp.export_csv_requested.connect(lambda: self.export("csv"))

    def _build_topbar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("topbar")
        bar.setFixedHeight(60)
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(24, 0, 24, 0)
        layout.setSpacing(12)
        logo = QLabel(APP_NAME)
        logo.setObjectName("logo")
        version = QLabel(f"v{APP_VERSION}")
        version.setObjectName("version")
        self.camera_pill = _pill("Camera: off")
        self.detection_pill = _pill("Detection: idle")
        centre = Qt.AlignmentFlag.AlignVCenter
        layout.addWidget(logo, 0, centre)
        layout.addWidget(version, 0, centre)
        layout.addStretch(1)
        layout.addWidget(self.camera_pill, 0, centre)
        layout.addWidget(self.detection_pill, 0, centre)
        return bar

    def _refresh_buttons(self) -> None:
        running = self._worker is not None and self._worker.isRunning()
        self.start_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)
        self.recording_panel.update_state(
            camera_on=running, recording=self.recorder.is_recording,
            has_data=self.recorder.frame_count > 0)

    # -------------------------------------------------------------- camera
    def start_camera(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        needs_model = not self.config.model_path.is_file()
        if needs_model and not self.config.can_download_model:
            QMessageBox.warning(self, "Model missing", model_missing_message(self.config.model_path))
            return
        worker = CameraWorker(self.config, self)
        worker.camera_started.connect(self._on_camera_started)
        worker.frame_ready.connect(self._on_frame)
        worker.result_ready.connect(self._on_result)
        worker.stats_ready.connect(self.status_panel.update_stats)
        worker.camera_error.connect(self._on_camera_error)
        worker.finished.connect(self._on_worker_finished)
        self._worker = worker
        _set_pill(self.camera_pill, "Downloading hand model…" if needs_model else "Camera: starting…", "warn")
        self.camera_widget.set_camera_active(True)
        worker.start()
        self._refresh_buttons()

    def stop_camera(self) -> None:
        """Stop the camera (and any recording, keeping recorded data)."""
        if self.recorder.is_recording:
            self.stop_recording()
        if self._worker is not None and self._worker.isRunning():
            self._worker.requestInterruption()
            self.stop_btn.setEnabled(False)
            _set_pill(self.camera_pill, "Camera: stopping…", "warn")
        else:
            self._reset_live_views()
            self._refresh_buttons()

    def _reset_live_views(self) -> None:
        self.camera_widget.set_camera_active(False)
        self.status_panel.reset()
        self.landmark_panel.reset()
        _set_pill(self.camera_pill, "Camera: off", "idle")
        _set_pill(self.detection_pill, "Detection: idle", "idle")
        self._hands_seen = False

    def _on_camera_started(self, width: int, height: int) -> None:
        _set_pill(self.camera_pill, f"Camera: on · {width}×{height}", "ok")
        _set_pill(self.detection_pill, "Detection: no hands", "active")
        self.statusBar().showMessage("Camera started")

    def _on_camera_error(self, message: str) -> None:
        if self._worker is not None and self._worker.isInterruptionRequested():
            return
        log.error("Camera error: %s", message)
        if self.recorder.is_recording:
            self.stop_recording()
        _set_pill(self.camera_pill, "Camera: error", "error")
        QMessageBox.critical(self, "Camera error", message)

    def _on_worker_finished(self) -> None:
        """Worker thread ended (user stop, or after an error)."""
        sender = self.sender()
        if sender is not None and sender is not self._worker:
            return  # an old worker that stop_camera() already handled
        error_state = self.camera_pill.property("state") == "error"
        self._worker = None
        if sender is not None:
            sender.deleteLater()
        self._reset_live_views()
        if error_state:
            _set_pill(self.camera_pill, "Camera: error", "error")
        self._refresh_buttons()
        if getattr(self, "_close_after_stop", False):
            self.close()

    def _on_frame(self, image: QImage) -> None:
        self.camera_widget.set_frame(image)
        if self._worker is not None:
            self._worker.frame_consumed()

    def _on_result(self, frame: FrameData) -> None:
        if self.recorder.is_recording:
            still_recording = self.recorder.add(frame)
            self.recording_panel.set_frame_count(self.recorder.frame_count)
            if not still_recording:
                self._on_recording_auto_stopped()
        self.status_panel.update_detection(frame)
        self.landmark_panel.update_frame(frame)
        seen = bool(frame.hands)
        self.camera_widget.set_hands_detected(seen)
        if seen or self._hands_seen:
            count = len(frame.hands)
            summary = "1 hand" if count == 1 else f"{count} hands" if count else "no hands"
            _set_pill(self.detection_pill, f"Detection: {summary}", "ok" if seen else "active")
        self._hands_seen = seen

    # ----------------------------------------------------------- recording
    def _session_metadata(self) -> SessionMetadata:
        cfg = self.config
        size = self.status_panel._values["Resolution"].text()
        return SessionMetadata(source={
            "camera_index": cfg.camera_index,
            "resolution": size if size != "—" else f"{cfg.frame_width} × {cfg.frame_height}",
            "display_mirrored": cfg.mirror_display,
            "coordinates": "normalised [0,1], unmirrored camera image; "
                           "handedness = subject's own hand",
            "model": cfg.model_path.name,
            "max_hands": cfg.max_hands,
            "min_detection_confidence": cfg.min_detection_confidence,
            "min_presence_confidence": cfg.min_presence_confidence,
            "min_tracking_confidence": cfg.min_tracking_confidence,
        })

    def start_recording(self) -> None:
        if self._worker is None or self.recorder.is_recording:
            return
        if self._unsaved and QMessageBox.question(
                self, "Discard recording?",
                "The previous recording has not been exported. Discard it and start a new one?",
        ) != QMessageBox.StandardButton.Yes:
            return
        self.recorder.max_frames = self.config.max_recording_frames
        self.recorder.record_empty_frames = self.config.record_empty_frames
        self.recorder.start(self._session_metadata())
        self._unsaved = False
        self.recording_panel.set_frame_count(0)
        self.statusBar().showMessage("Recording landmarks…")
        self._refresh_buttons()

    def stop_recording(self) -> None:
        self.recorder.stop()
        self._unsaved = self.recorder.frame_count > 0
        self.statusBar().showMessage(f"Recording stopped: {self.recorder.frame_count} frames captured.")
        self._refresh_buttons()

    def _on_recording_auto_stopped(self) -> None:
        self._unsaved = True
        self.statusBar().showMessage("Recording stopped: frame limit reached. Export your data.")
        self._refresh_buttons()

    def export(self, fmt: str) -> Path | None:
        """Ask for a destination and export the last recording ('json' or 'csv')."""
        if self.recorder.frame_count == 0 or self.recorder.metadata is None:
            return None
        DEFAULT_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        suggested = str(DEFAULT_EXPORT_DIR / f"signbridge_{stamp}.{fmt}")
        path, _ = QFileDialog.getSaveFileName(
            self, f"Export {fmt.upper()}", suggested, f"{fmt.upper()} files (*.{fmt})")
        if not path:
            return None
        try:
            frames = self.recorder.frames
            if fmt == "json":
                out = export_json(frames, self.recorder.metadata, path)
            else:
                out = export_csv(frames, path)
        except OSError as exc:
            log.exception("Export failed")
            QMessageBox.critical(self, "Export failed", str(exc))
            return None
        self._unsaved = False
        self.statusBar().showMessage(f"Exported {len(frames)} frames to {out}")
        return out

    # ------------------------------------------------------------ settings
    def open_settings(self) -> None:
        dialog = SettingsDialog(self.config, self)
        if dialog.exec():
            try:
                self.config = dialog.result_config()
                self.config.save()
            except (ValueError, OSError) as exc:
                QMessageBox.warning(self, "Settings", f"Could not apply settings: {exc}")
                return
            self.statusBar().showMessage("Settings saved. They apply the next time the camera starts.")

    # --------------------------------------------------------------- close
    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 - Qt API
        if not getattr(self, "_close_after_stop", False) and (
            self._unsaved or (self.recorder.is_recording and self.recorder.frame_count)
        ):
            answer = QMessageBox.question(
                self, "Unexported recording",
                "You have recorded data that has not been exported. Quit anyway?")
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
        if self._worker is not None and self._worker.isRunning():
            self._close_after_stop = True
            self.stop_camera()
            event.ignore()
            return
        event.accept()
