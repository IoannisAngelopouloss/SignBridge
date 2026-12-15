"""Main application window: wires camera worker, recorder and panels together."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QCloseEvent, QImage
from PySide6.QtWidgets import (
    QDialog, QFileDialog, QFrame, QHBoxLayout, QLabel, QMainWindow, QMessageBox,
    QPushButton, QScrollArea, QSplitter, QStatusBar, QVBoxLayout, QWidget,
)

from signbridge.camera.camera_worker import CameraWorker
from signbridge.camera.screen_capture import (
    ScreenCapture, ScreenSource, screen_capture_supported, system_picker_required,
)
from signbridge.core.config import DEFAULT_EXPORT_DIR, AppConfig
from signbridge.core.constants import APP_NAME, APP_VERSION
from signbridge.data.exporter import export_csv, export_json
from signbridge.data.recorder import Recorder
from signbridge.data.schemas import SessionMetadata
from signbridge.data.sequence_store import SequenceStore
from signbridge.data.training_dataset import TrainingDataset, TrainingDatasetStore
from signbridge.data.training_exporter import export_training_csv, export_training_json
from signbridge.ui.camera_widget import CameraWidget
from signbridge.ui.capture_dialog import CapturePickerDialog
from signbridge.ui.label_dialog import LabelPoseDialog
from signbridge.ui.landmark_panel import LandmarkPanel
from signbridge.ui.mode_selector import ModeSelector
from signbridge.ui.recording_panel import RecordingPanel
from signbridge.ui.sequence_dialog import SequenceDialog
from signbridge.ui.settings_dialog import SettingsDialog
from signbridge.ui.source_selector import SourceSelector
from signbridge.ui.status_panel import StatusPanel
from signbridge.ui.train_panel import TrainPanel
from signbridge.utils.logger import get_logger
from signbridge.vision.hand_tracker import model_missing_message
from signbridge.vision.landmarks import FrameData
from signbridge.vision.pose_matcher import PoseMatcher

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

    def __init__(
        self,
        config: AppConfig | None = None,
        *,
        training_store: TrainingDatasetStore | None = None,
        sequence_store: SequenceStore | None = None,
    ) -> None:
        super().__init__()
        self.config = config or AppConfig.load()
        self.recorder = Recorder(self.config.max_recording_frames, self.config.record_empty_frames)
        self.training_store = training_store or TrainingDatasetStore()
        self.sequence_store = sequence_store or SequenceStore()
        self._sequence_dialog: SequenceDialog | None = None
        self._close_after_sequence = False
        self._imported_matcher: PoseMatcher | None = None
        self._worker: CameraWorker | None = None
        self._capture_live = False
        self._capture_size: tuple[int, int] | None = None
        self._screen: ScreenCapture | None = None
        self._unsaved = False
        self._hands_seen = False
        self._latest_frame: FrameData | None = None
        self._preview_frame: FrameData | None = None
        self.mode_selector = ModeSelector()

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
        options = [("Camera", "camera", "Camera")]
        if screen_capture_supported():
            options.append(("Screen", "screen", "Screen capture"))
        self.source_selector = SourceSelector(options)
        self.source_selector.changed.connect(self._on_source_changed)
        self.capture_btn = QPushButton("Start camera")
        self.capture_btn.setObjectName("primary")
        self.capture_btn.setProperty("mode", "start")
        self.settings_btn = QPushButton("Settings")
        self.capture_btn.clicked.connect(self.toggle_capture)
        self.settings_btn.clicked.connect(self.open_settings)
        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        buttons.addWidget(self.source_selector)
        buttons.addWidget(self.capture_btn)
        buttons.addStretch(1)
        buttons.addWidget(self.settings_btn)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(24, 20, 0, 20)
        left_layout.setSpacing(12)
        heading = QVBoxLayout()
        heading.setSpacing(4)
        self.workspace_title = QLabel("Landmark tracking")
        self.workspace_title.setObjectName("workspaceTitle")
        self.workspace_subtitle = QLabel("Inspect hand, body and face landmarks")
        self.workspace_subtitle.setProperty("role", "secondary")
        heading.addWidget(self.workspace_title)
        heading.addWidget(self.workspace_subtitle)
        left_layout.addLayout(heading)
        left_layout.addWidget(self.camera_widget, 1)
        left_layout.addLayout(buttons)

        self.status_panel = StatusPanel()
        self.recording_panel = RecordingPanel()
        self.import_training_btn = QPushButton("Import training data")
        self.import_training_btn.clicked.connect(self.import_training_dataset)
        self.train_panel = TrainPanel()
        self.landmark_panel = LandmarkPanel()
        side = QWidget()
        side.setObjectName("inspector")
        side_layout = QVBoxLayout(side)
        side_layout.setContentsMargins(0, 20, 24, 20)
        side_layout.setSpacing(12)
        side_layout.addWidget(self.status_panel)
        side_layout.addWidget(self.import_training_btn)
        side_layout.addWidget(self.recording_panel)
        side_layout.addWidget(self.train_panel)
        side_layout.addWidget(self.landmark_panel, 1)
        self.train_panel.setVisible(False)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(side)
        # Leave room for both scrollbars and platform-specific table fonts.
        scroll.setMinimumWidth(452)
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
        privacy = QLabel("Local processing · Images off by default")
        privacy.setProperty("role", "muted")
        self.statusBar().addPermanentWidget(privacy)
        self.statusBar().showMessage("Ready")

        rp = self.recording_panel
        rp.start_requested.connect(self.start_recording)
        rp.stop_requested.connect(self.stop_recording)
        rp.export_json_requested.connect(lambda: self.export("json"))
        rp.export_csv_requested.connect(lambda: self.export("csv"))
        self.mode_selector.changed.connect(self._on_mode_changed)
        self.train_panel.capture_requested.connect(self._capture_training_pose)
        self.train_panel.export_json_requested.connect(lambda: self.export_training_dataset("json"))
        self.train_panel.export_csv_requested.connect(lambda: self.export_training_dataset("csv"))
        self.train_panel.clear_requested.connect(self.clear_training_dataset)
        self.train_panel.sequences_requested.connect(self.open_sequences)
        self._refresh_dataset_summary()
        self.capture_btn.setFocus()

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
        layout.addWidget(self.mode_selector, 0, centre)
        layout.addStretch(1)
        layout.addWidget(self.camera_pill, 0, centre)
        layout.addWidget(self.detection_pill, 0, centre)
        return bar

    def _refresh_buttons(self) -> None:
        busy = self._worker is not None
        stopping = self._worker is not None and self._worker.isInterruptionRequested()
        self.source_selector.setEnabled(not busy)
        self.capture_btn.setEnabled(not stopping)
        self._update_capture_button()
        self.recording_panel.update_state(
            camera_on=self._capture_live, recording=self.recorder.is_recording,
            has_data=self.recorder.frame_count > 0)
        self.train_panel.set_export_enabled(self.training_store.sample_count > 0)
        self._refresh_train_capture_state()

    def _refresh_train_capture_state(self) -> None:
        self.train_panel.update_frame(self._latest_frame, camera_live=self._capture_live)

    def _update_capture_button(self) -> None:
        name = self._source_name()
        if self._worker is not None:
            text, mode = f"Stop {name.lower()}", "stop"
        else:
            text, mode = f"Start {name.lower()}", "start"
        self.capture_btn.setText(text)
        if self.capture_btn.property("mode") != mode:
            self.capture_btn.setProperty("mode", mode)
            self.capture_btn.style().unpolish(self.capture_btn)
            self.capture_btn.style().polish(self.capture_btn)

    def _source_name(self) -> str:
        return self.source_selector.current_name()

    def _on_source_changed(self) -> None:
        self.camera_widget.set_source_name(self._source_name())
        self._reset_live_views()
        self._refresh_buttons()

    def _on_mode_changed(self, mode: str) -> None:
        self.import_training_btn.setVisible(mode == "track")
        if mode == "train":
            if self.recorder.is_recording:
                self.stop_recording()
            self.recording_panel.setVisible(False)
            self.train_panel.setVisible(True)
            self.workspace_title.setText("Training dataset")
            self.workspace_subtitle.setText("Capture current hand poses and assign Greek labels")
        else:
            self.recording_panel.setVisible(True)
            self.train_panel.setVisible(False)
            self.workspace_title.setText("Landmark tracking")
            self.workspace_subtitle.setText("Inspect hand, body and face landmarks")
        self._update_pose_label()
        self._refresh_buttons()

    def toggle_capture(self) -> None:
        if self._worker is not None:
            self.stop_camera()
        else:
            self.start_camera()

    def start_camera(self) -> None:
        if self._worker is not None:
            return
        needs_model = not self.config.model_path.is_file()
        if needs_model and not self.config.can_download_model:
            QMessageBox.warning(self, "Model missing", model_missing_message(self.config.model_path))
            return
        if self.source_selector.current_data() == "screen":
            target = None
            if not system_picker_required():
                dialog = CapturePickerDialog(self)
                if not dialog.exec():
                    return
                target = dialog.selected_target()
                if target is None:
                    return
            try:
                capture = ScreenCapture(target, self)
                capture.start()
            except Exception as exc:
                self._on_camera_error(f"Could not start screen capture: {exc}")
                return
            self._screen = capture
            self._start_worker(capture)
        else:
            self._start_worker()

    def _start_worker(self, screen: ScreenSource | None = None) -> None:
        worker = CameraWorker(self.config, self, screen=screen)
        worker.camera_started.connect(self._on_camera_started)
        worker.frame_ready.connect(self._on_frame)
        worker.result_ready.connect(self._on_result)
        worker.stats_ready.connect(self.status_panel.update_stats)
        worker.camera_error.connect(self._on_camera_error)
        worker.source_ended.connect(self._on_source_ended)
        worker.models_unavailable.connect(self.landmark_panel.set_unavailable_models)
        worker.sequence_ended.connect(self._on_sequence_ended)
        worker.finished.connect(self._on_worker_finished)
        self._worker = worker
        status = (f"{self._source_name()}: starting…" if self.config.model_path.is_file()
                  else "Downloading hand model…")
        _set_pill(self.camera_pill, status, "warn")
        self.camera_widget.set_camera_active(True)
        worker.start()
        self._refresh_buttons()

    def stop_camera(self) -> None:
        """Stop capture (and any recording, keeping recorded data)."""
        self._capture_live = False
        self._sync_sequence_source()
        self.camera_widget.set_pose_label(None)
        self._refresh_train_capture_state()
        if self.recorder.is_recording:
            self.stop_recording()
        if self._worker is not None:
            self._worker.requestInterruption()
            _set_pill(self.camera_pill, f"{self._source_name()}: stopping…", "warn")
        else:
            self._stop_screen()
            self._reset_live_views()
        self._refresh_buttons()

    def _stop_screen(self) -> None:
        screen = self._screen
        if screen is None:
            return
        self._screen = None
        screen.release()
        screen.deleteLater()

    def _reset_live_views(self) -> None:
        self._capture_live = False
        self._sync_sequence_source()
        self._capture_size = None
        self._latest_frame = None
        self._preview_frame = None
        self.camera_widget.set_camera_active(False)
        self.status_panel.reset()
        self.landmark_panel.reset()
        self.train_panel.reset()
        _set_pill(self.camera_pill, f"{self._source_name()}: off", "idle")
        _set_pill(self.detection_pill, "Detection: idle", "idle")
        self._hands_seen = False

    def _on_camera_started(self, width: int, height: int) -> None:
        if self._worker is None or self._worker.isInterruptionRequested():
            return
        self._capture_live = True
        self._capture_size = (width, height)
        self._sync_sequence_source()
        name = self._source_name()
        _set_pill(self.camera_pill, f"{name}: on · {width}×{height}", "ok")
        _set_pill(self.detection_pill, "Detection: no hands", "active")
        self.statusBar().showMessage(f"{name} started")
        self._refresh_buttons()

    def _on_source_ended(self) -> None:
        if self._worker is not None and self._worker.isInterruptionRequested():
            return
        self._capture_live = False
        self._sync_sequence_source()
        self.camera_widget.set_pose_label(None)
        self._refresh_train_capture_state()
        if self.recorder.is_recording:
            self.stop_recording()
            self.statusBar().showMessage(
                f"Screen capture ended: {self.recorder.frame_count} frames recorded. "
                "Start again to choose a source.")
        else:
            self.statusBar().showMessage(
                "Screen capture ended. Start again to choose a source.")

    def _on_camera_error(self, message: str) -> None:
        if self._worker is not None and self._worker.isInterruptionRequested():
            return
        self._capture_live = False
        self._sync_sequence_source()
        self.camera_widget.set_pose_label(None)
        self._refresh_train_capture_state()
        name = self._source_name()
        log.error("%s error: %s", name, message)
        if self.recorder.is_recording:
            self.stop_recording()
        _set_pill(self.camera_pill, f"{name}: error", "error")
        QMessageBox.critical(self, f"{name} error", message)

    def _on_worker_finished(self) -> None:
        """Worker thread ended (user stop, or after an error)."""
        sender = self.sender()
        if sender is not None and sender is not self._worker:
            return  # an old worker that stop_camera() already handled
        error_state = self.camera_pill.property("state") == "error"
        self._worker = None
        self._stop_screen()
        if sender is not None:
            sender.deleteLater()
        self._reset_live_views()
        if error_state:
            _set_pill(self.camera_pill, f"{self._source_name()}: error", "error")
        self._refresh_buttons()
        if getattr(self, "_close_after_stop", False):
            self.close()

    def _on_frame(self, image: QImage, frame: FrameData) -> None:
        self._preview_frame = frame
        self.camera_widget.set_frame(image)
        self.camera_widget.set_hands_detected(bool(frame.hands))
        self._update_pose_label()
        if self._worker is not None:
            self._worker.frame_consumed()

    def _on_result(self, frame: FrameData) -> None:
        self._latest_frame = frame
        if self.recorder.is_recording:
            still_recording = self.recorder.add(frame)
            self.recording_panel.set_frame_count(self.recorder.frame_count)
            if not still_recording:
                self._on_recording_auto_stopped()
        self.status_panel.update_detection(frame)
        self._refresh_train_capture_state()
        self.landmark_panel.update_frame(frame)
        seen = bool(frame.hands)
        if seen or self._hands_seen:
            count = len(frame.hands)
            summary = "1 hand" if count == 1 else f"{count} hands" if count else "no hands"
            _set_pill(self.detection_pill, f"Detection: {summary}", "ok" if seen else "active")
        self._hands_seen = seen

    def _update_pose_label(self) -> None:
        frame = self._preview_frame
        label = None
        if self._capture_live and frame is not None and self.mode_selector.current_data() == "track":
            matcher = self._imported_matcher or self._working_matcher
            label = matcher.match(frame.hands, frame.aspect_ratio)
        self.camera_widget.set_pose_label(label)

    def import_training_dataset(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Import training data", str(DEFAULT_EXPORT_DIR), "Train datasets (*.json)")
        if not path:
            return
        try:
            dataset = TrainingDataset.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
            if not dataset.samples:
                raise ValueError("The dataset contains no labeled poses")
            matcher = PoseMatcher(dataset)
            if not matcher.has_usable_poses:
                raise ValueError("The dataset contains no usable hand poses")
        except (OSError, ValueError, OverflowError, RecursionError) as exc:
            QMessageBox.warning(self, "Import failed", f"Could not load the training data:\n{exc}")
            return
        self._imported_matcher = matcher
        self._update_pose_label()
        self.import_training_btn.setToolTip(f"Using {Path(path).name} for this session")
        self.statusBar().showMessage(
            f"Imported {dataset.sample_count} training samples from {Path(path).name}")

    def _capture_training_pose(self) -> None:
        frame = self._latest_frame
        if not self._capture_live:
            self.statusBar().showMessage("Start the camera before capturing a training pose")
            return
        if frame is None or not frame.hands:
            self.statusBar().showMessage("Capture requires at least one detected hand")
            return
        dialog = LabelPoseDialog(self)
        try:
            result = dialog.exec()
            label = dialog.selected_label()
        finally:
            dialog.deleteLater()
        if result != QDialog.DialogCode.Accepted:
            self.statusBar().showMessage("Training sample discarded")
            return
        if not label:
            self.statusBar().showMessage("Training sample discarded: label is required")
            return
        try:
            source = "camera" if self.source_selector.current_data() == "camera" else "screen_capture"
            sample = self.training_store.add(label, frame, source)
        except (OSError, ValueError) as exc:
            log.exception("Could not save training sample")
            QMessageBox.critical(self, "Training dataset", f"Could not save the sample:\n{exc}")
            return
        self._refresh_dataset_summary()
        message = f"Saved {sample.label} training sample"
        if len(sample.hands) == 1:
            message += f" ({sample.hands[0].handedness.lower()} hand)"
        self.statusBar().showMessage(message)

    def _refresh_dataset_summary(self) -> None:
        self._working_matcher = PoseMatcher(self.training_store.dataset)
        self.train_panel.set_dataset_summary(
            self.training_store.class_counts, self.training_store.sample_count)
        self.train_panel.set_export_enabled(self.training_store.sample_count > 0)

    def open_sequences(self) -> None:
        if self._sequence_dialog is None:
            dialog = SequenceDialog(self.sequence_store, self)
            dialog.count_changed.connect(self.train_panel.set_sequence_count)
            dialog.operation_finished.connect(self._on_sequence_operation_finished)
            self._sequence_dialog = dialog
        self._sync_sequence_source()
        self._sequence_dialog.refresh_catalog()
        self._sequence_dialog.show()
        self._sequence_dialog.raise_()
        self._sequence_dialog.activateWindow()

    def _sync_sequence_source(self) -> None:
        if self._sequence_dialog is None:
            return
        worker = self._worker if self._capture_live else None
        if worker is None:
            self._sequence_dialog.set_source(None)
        else:
            self._sequence_dialog.set_source(
                worker.sequence_recorder, self._session_metadata().source, worker.config.max_recording_frames,
            )

    def _on_sequence_ended(self) -> None:
        if self.sender() is self._worker and self._sequence_dialog is not None:
            self._sequence_dialog.check_progress()

    def _on_sequence_operation_finished(self) -> None:
        dialog = self._sequence_dialog
        if dialog is None:
            return
        if self._close_after_sequence:
            self._close_after_sequence = False
            if dialog.unsaved:
                self.open_sequences()
            else:
                self.close()
        elif not dialog.isVisible() and dialog.status.text():
            self.statusBar().showMessage(dialog.status.text())

    def export_training_dataset(self, fmt: str) -> Path | None:
        if self.training_store.sample_count == 0:
            return None
        DEFAULT_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        suggested = str(DEFAULT_EXPORT_DIR / f"signbridge_gsl_alphabet_{stamp}.{fmt}")
        path, _ = QFileDialog.getSaveFileName(
            self, f"Export training dataset {fmt.upper()}", suggested,
            f"{fmt.upper()} files (*.{fmt})")
        if not path:
            return None
        try:
            if fmt == "json":
                output = export_training_json(self.training_store.dataset, path)
            elif fmt == "csv":
                output = export_training_csv(self.training_store.dataset, path)
            else:
                raise ValueError(f"Unsupported training dataset format: {fmt}")
        except (OSError, ValueError) as exc:
            log.exception("Training dataset export failed")
            QMessageBox.critical(self, "Export failed", str(exc))
            return None
        self.statusBar().showMessage(
            f"Exported {self.training_store.sample_count} training samples to {output}")
        return output

    def clear_training_dataset(self) -> None:
        sample_count = self.training_store.sample_count
        if sample_count == 0 and not self.training_store.working_file_exists:
            return
        if sample_count:
            message = f"Remove all {sample_count} captured training samples?"
        else:
            message = "Remove the unreadable training dataset file?"
        answer = QMessageBox.question(
            self,
            "Clear training dataset",
            message,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            self.training_store.clear()
        except OSError as exc:
            log.exception("Could not clear training dataset")
            QMessageBox.critical(self, "Training dataset", f"Could not clear the dataset:\n{exc}")
            return
        self._refresh_dataset_summary()
        self.statusBar().showMessage("Training dataset cleared")

    # ----------------------------------------------------------- recording
    def _session_metadata(self) -> SessionMetadata:
        cfg = self._worker.config if self._worker is not None else self.config
        size = self.status_panel._values["Resolution"].text()
        is_camera = self.source_selector.current_data() == "camera"
        width, height = self._capture_size or (cfg.frame_width, cfg.frame_height)
        return SessionMetadata(source={
            "input": "camera" if is_camera else "screen_capture",
            **({"camera_index": cfg.camera_index} if is_camera else {}),
            "resolution": size if size != "—" else f"{width} × {height}",
            "display_mirrored": (self._worker.mirror_display if self._worker
                                 else cfg.mirror_display and is_camera),
            "coordinates": "normalised [0,1], unmirrored source image; "
                           "handedness = subject's own hand",
            "model": cfg.model_path.name,
            "pose_model": cfg.pose_model_path.name if cfg.pose_model_path.is_file() else None,
            "face_model": cfg.face_model_path.name if cfg.face_model_path.is_file() else None,
            "max_faces": cfg.max_faces,
            "min_pose_detection_confidence": cfg.min_pose_detection_confidence,
            "min_face_detection_confidence": cfg.min_face_detection_confidence,
            "max_hands": cfg.max_hands,
            "min_detection_confidence": cfg.min_detection_confidence,
            "min_presence_confidence": cfg.min_presence_confidence,
            "min_tracking_confidence": cfg.min_tracking_confidence,
        })

    def start_recording(self) -> None:
        if not self._capture_live or self.recorder.is_recording:
            return
        if self._unsaved and QMessageBox.question(
                self, "Discard recording?",
                "The previous recording has not been exported. Discard it and start a new one?",
        ) != QMessageBox.StandardButton.Yes:
            return
        if not self._capture_live:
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
        limit = "landmark" if self.recorder.point_limit_reached else "frame"
        self.statusBar().showMessage(f"Recording stopped: {limit} limit reached. Export your data.")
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
            self.statusBar().showMessage("Settings saved. They apply the next time capture starts.")

    # --------------------------------------------------------------- close
    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 - Qt API
        dialog = self._sequence_dialog
        if dialog is not None:
            dialog.finish_recording()
            if dialog.busy:
                self._close_after_sequence = True
                self.statusBar().showMessage("Finishing sequence dataset work before closing…")
                event.ignore()
                return
            if dialog.unsaved and not getattr(self, "_close_after_stop", False) and QMessageBox.question(
                    self, "Unsaved sequence", "Quit and discard the unsaved signing sequence?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
            ) != QMessageBox.StandardButton.Yes:
                self.open_sequences()
                event.ignore()
                return
        if not getattr(self, "_close_after_stop", False) and (
            self._unsaved or (self.recorder.is_recording and self.recorder.frame_count)
        ):
            answer = QMessageBox.question(
                self, "Unexported recording",
                "You have recorded data that has not been exported. Quit anyway?")
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
        if self._worker is not None:
            self._close_after_stop = True
            self.stop_camera()
            event.ignore()
            return
        self._stop_screen()
        event.accept()
