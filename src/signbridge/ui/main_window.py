"""Main application window: wires camera worker, recorder and panels together."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QCloseEvent, QImage
from PySide6.QtWidgets import (
    QComboBox, QDialog, QFileDialog, QFrame, QHBoxLayout, QInputDialog, QLabel, QMainWindow, QMessageBox,
    QPushButton, QScrollArea, QSplitter, QStatusBar, QVBoxLayout, QWidget,
)

from signbridge.camera.camera_worker import CameraWorker
from signbridge.camera.screen_capture import (
    ScreenCapture, ScreenSource, screen_capture_supported, system_picker_required,
)
from signbridge.core.config import DEFAULT_EXPORT_DIR, AppConfig
from signbridge.core.constants import APP_NAME, APP_VERSION
from signbridge.data.sequence import SequenceInfo, SigningSequence
from signbridge.data.sequence_store import SequenceCatalog, SequenceStore
from signbridge.data.training_archive import ImportedTrainingDataset, load_training_dataset
from signbridge.data.training_dataset import TrainingDatasetStore
from signbridge.ui.camera_widget import CameraWidget
from signbridge.ui.capture_dialog import CapturePickerDialog
from signbridge.ui.dataset_job import DatasetJob
from signbridge.ui.label_dialog import LabelPoseDialog
from signbridge.ui.landmark_panel import LandmarkPanel
from signbridge.ui.mode_selector import ModeSelector
from signbridge.ui.sequence_dialog import SequenceDialog
from signbridge.ui.settings_dialog import SettingsDialog
from signbridge.ui.source_selector import SourceSelector
from signbridge.ui.status_panel import StatusPanel
from signbridge.ui.train_panel import NO_SAVED_MODEL, TrainPanel
from signbridge.utils.logger import get_logger
from signbridge.vision.hand_tracker import model_missing_message
from signbridge.vision.landmarks import FrameData
from signbridge.vision.pose_matcher import PoseMatcher
from signbridge.vision.pose_model import (
    PoseRecognitionModel, PoseTrainingReport, default_pose_model_path, train_pose_model,
)
from signbridge.vision.sequence_matcher import SequenceMatcher, SequenceStream, SequenceTemplate
from signbridge.vision.sequence_model import LearnedSequenceMatcher, SequenceTrainingReport, train_sequence_model

log = get_logger(__name__)

POSE_MODEL_FILTER = "SignBridge model (*.json)"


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
        self.training_store = training_store or TrainingDatasetStore()
        self.sequence_store = sequence_store or SequenceStore()
        self._sequence_catalog = self._read_sequence_catalog()
        self._sequence_dialog: SequenceDialog | None = None
        self._close_after_sequence = False
        self._dataset_job: DatasetJob | None = None
        self._dataset_job_completion: tuple[str, Callable[[Any], None]] | None = None
        self._close_after_dataset_job = False
        self._imported_dataset: ImportedTrainingDataset | None = None
        self._imported_matcher: PoseMatcher | None = None
        self._imported_sequence_matcher: SequenceMatcher | None = None
        self._pose_model_path = default_pose_model_path()
        self._pose_model_error = False
        self._pose_model = self._load_pose_model()
        self._learned_sequence_matcher = self._sequence_matcher_for(self._pose_model)
        self._working_sequence_matcher = SequenceMatcher()
        self._sequence_templates: dict[str, tuple[SequenceInfo, SequenceTemplate | None]] = {}
        self._sequence_index_job: DatasetJob | None = None
        self._close_after_sequence_index = False
        self._sequence_label: str | None = None
        self._sequence_label_timer = QTimer(self)
        self._sequence_label_timer.setSingleShot(True)
        self._sequence_label_timer.setInterval(1200)
        self._sequence_label_timer.timeout.connect(self._clear_sequence_label)
        self._worker: CameraWorker | None = None
        self._capture_live = False
        self._capture_size: tuple[int, int] | None = None
        self._screen: ScreenCapture | None = None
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
        self.import_training_btn = QPushButton("Import training data")
        self.import_training_btn.clicked.connect(self.import_training_dataset)
        self.import_summary = QLabel()
        self.import_summary.setTextFormat(Qt.TextFormat.PlainText)
        self.import_summary.setWordWrap(True)
        self.import_summary.setProperty("role", "muted")
        self.import_summary.hide()
        self.pose_recognizer = QComboBox()
        self.pose_recognizer.setAccessibleName("Recognition method")
        self.pose_recognizer.addItem("Recognition: Match examples", "examples")
        if self._pose_model is not None:
            self.pose_recognizer.addItem("Recognition: Trained model", "model")
        self.pose_recognizer.currentIndexChanged.connect(self._recognizer_changed)
        self.pose_recognizer.setToolTip(
            "Could not load the saved model. Using example matching."
            if self._pose_model_error else "Track matches examples for any sample type the model wasn't trained on.")
        self.train_panel = TrainPanel()
        if self._pose_model_error:
            self.train_panel.model_status.setText("Could not load the saved model. Train a new one to replace it.")
        elif self._pose_model is not None:
            self.train_panel.model_status.setText(
                f"Saved model available in Track · {self._pose_model.summary()}.")
        self.landmark_panel = LandmarkPanel()
        side = QWidget()
        side.setObjectName("inspector")
        side_layout = QVBoxLayout(side)
        side_layout.setContentsMargins(0, 20, 24, 20)
        side_layout.setSpacing(12)
        side_layout.addWidget(self.status_panel)
        side_layout.addWidget(self.pose_recognizer)
        side_layout.addWidget(self.import_training_btn)
        side_layout.addWidget(self.import_summary)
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

        self.mode_selector.changed.connect(self._on_mode_changed)
        self.train_panel.capture_requested.connect(self._capture_training_pose)
        self.train_panel.export_zip_requested.connect(self.export_training_dataset)
        self.train_panel.clear_requested.connect(self.clear_training_dataset)
        self.train_panel.sequences_requested.connect(self.open_sequences)
        self.train_panel.train_model_requested.connect(self.train_recognition_model)
        self.train_panel.import_model_action.triggered.connect(self.import_pose_model)
        self.train_panel.export_model_action.triggered.connect(self.export_pose_model)
        self.train_panel.remove_model_action.triggered.connect(self.remove_pose_model)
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
        self._refresh_dataset_actions()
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
        self._reset_sequence_matching()
        self.import_training_btn.setVisible(mode == "track")
        self.pose_recognizer.setVisible(mode == "track")
        self.import_summary.setVisible(mode == "track" and self._imported_dataset is not None)
        if mode == "train":
            self.train_panel.setVisible(True)
            self.workspace_title.setText("Training dataset")
            self.workspace_subtitle.setText("Collect labeled hand poses and signing sequences")
        else:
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
        """Stop capture."""
        self._capture_live = False
        self._sync_sequence_source()
        self.camera_widget.set_pose_label(None)
        self._refresh_train_capture_state()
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
        self._reset_sequence_matching()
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
        self.statusBar().showMessage("Screen capture ended. Start again to choose a source.")

    def _on_camera_error(self, message: str) -> None:
        if self._worker is not None and self._worker.isInterruptionRequested():
            return
        self._capture_live = False
        self._sync_sequence_source()
        self.camera_widget.set_pose_label(None)
        self._refresh_train_capture_state()
        name = self._source_name()
        log.error("%s error: %s", name, message)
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
        self._match_sequence(frame)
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
        if self._capture_live and frame is not None:
            if self._sequence_label is not None:
                label = f"Sequence: {self._sequence_label}"
            elif self.mode_selector.current_data() == "track":
                if (self.pose_recognizer.currentData() == "model"
                        and self._pose_model is not None and self._pose_model.groups):
                    matcher = self._pose_model
                else:
                    matcher = self._imported_matcher or self._working_matcher
                label = matcher.match(frame.hands, frame.aspect_ratio)
        self.camera_widget.set_pose_label(label)

    def _active_sequence_matcher(self) -> SequenceStream:
        if self.mode_selector.current_data() == "track":
            if self.pose_recognizer.currentData() == "model" and self._learned_sequence_matcher is not None:
                return self._learned_sequence_matcher
            if self._imported_sequence_matcher is not None:
                return self._imported_sequence_matcher
        return self._working_sequence_matcher

    def _recognizer_changed(self) -> None:
        self._reset_sequence_matching()
        self._update_pose_label()

    def _clear_sequence_label(self) -> None:
        self._sequence_label_timer.stop()
        if self._sequence_label is not None:
            self._sequence_label = None
            self._update_pose_label()

    def _reset_sequence_matching(self) -> None:
        self._working_sequence_matcher.reset()
        if self._imported_sequence_matcher is not None:
            self._imported_sequence_matcher.reset()
        if self._learned_sequence_matcher is not None:
            self._learned_sequence_matcher.reset()
        self._clear_sequence_label()

    def _match_sequence(self, frame: FrameData) -> None:
        if not self._capture_live:
            return
        if self._sequence_dialog is not None and self._sequence_dialog.recording:
            self._reset_sequence_matching()
            return
        if (label := self._active_sequence_matcher().update(frame)) is not None:
            self._sequence_label = label
            self._sequence_label_timer.start()
            self._update_pose_label()

    def import_training_dataset(self) -> None:
        if self._dataset_job is not None:
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Import training data", str(DEFAULT_EXPORT_DIR), "Train datasets (*.zip *.json)")
        if not path:
            return

        def load() -> tuple[ImportedTrainingDataset, PoseMatcher, SequenceMatcher]:
            dataset = load_training_dataset(Path(path))
            matcher = PoseMatcher(dataset.poses)
            if not dataset.sequences and not matcher.has_usable_poses:
                raise ValueError("The dataset contains no usable hand poses")
            return dataset, matcher, SequenceMatcher.from_sequences(dataset.sequences)

        def imported(result: tuple[ImportedTrainingDataset, PoseMatcher, SequenceMatcher]) -> None:
            dataset, matcher, sequence_matcher = result
            self._imported_dataset = dataset
            self._imported_matcher = matcher
            self._imported_sequence_matcher = sequence_matcher
            self._reset_sequence_matching()
            self._update_pose_label()
            name = Path(path).name
            counts = f"Poses: {dataset.poses.sample_count} · Sequences: {len(dataset.sequences)}"
            self.import_summary.setText(f"{name}\n{counts}")
            labels = Counter(sequence.info.options.label for sequence in dataset.sequences)
            details = ["Using this dataset for the current Track session."]
            if labels:
                details.extend([f"Motion examples ready: {sequence_matcher.template_count}",
                                "Imported sequences:"])
                details.extend(f"{label}: {count}" for label, count in sorted(labels.items())[:12])
                if len(labels) > 12:
                    details.append(f"…and {len(labels) - 12} more labels")
            self.import_summary.setToolTip("<qt>" + "<br>".join(map(escape, details)) + "</qt>")
            self.import_summary.setVisible(self.mode_selector.current_data() == "track")
            self.statusBar().showMessage(f"Imported {name} · {counts}")

        self._run_dataset_job("Importing training data…", "Import failed", load, imported)

    def _load_pose_model(self) -> PoseRecognitionModel | None:
        try:
            return PoseRecognitionModel.load(self._pose_model_path)
        except FileNotFoundError:
            return None
        except (OSError, ValueError, RecursionError) as exc:
            self._pose_model_error = True
            log.warning("Could not load the saved recognition model: %s", exc)
            return None

    def train_recognition_model(self) -> None:
        if not self._dataset_ready_to_change():
            return
        current, file = "Current Train dataset", "SignBridge JSON or ZIP export"
        source, accepted = QInputDialog.getItem(
            self, "Train recognition model", "Training data for poses and signing sequences:",
            (current, file), editable=False,
        )
        if not accepted:
            return
        path = None
        if source == file:
            selected, _ = QFileDialog.getOpenFileName(
                self, "Choose training data", str(DEFAULT_EXPORT_DIR), "Train datasets (*.zip *.json)",
            )
            if not selected:
                return
            path = Path(selected)
        elif self.training_store.load_error:
            self.train_panel.model_status.setText("The current dataset could not be read. Choose an export or repair it.")
            return

        snapshot = self.training_store.dataset
        model_path = self._pose_model_path
        store = self.sequence_store

        def fit() -> tuple[PoseRecognitionModel | None, PoseTrainingReport, SequenceTrainingReport]:
            unreadable: Counter[str] = Counter()

            def working_sequences() -> Iterator[SigningSequence]:
                catalog = store.list_samples()
                if catalog.issues:
                    unreadable["Unknown label"] += len(catalog.issues)
                for sample in catalog.samples:
                    try:
                        yield store.load(sample.sequence_id)
                    except (OSError, ValueError, RecursionError) as exc:
                        unreadable[sample.options.label] += 1
                        log.warning("Could not load sequence %s for training: %s", sample.sequence_id, exc)

            if path is not None:
                imported = load_training_dataset(path)
                poses, sequences = imported.poses, imported.sequences
            else:
                poses, sequences = snapshot, working_sequences()
            pose_model, pose_report = train_pose_model(poses)
            sequence_model, sequence_report = train_sequence_model(sequences, unreadable=unreadable)
            model = (PoseRecognitionModel(pose_model.groups if pose_model else {}, sequence_model)
                     if pose_model or sequence_model else None)
            if model is not None:
                model.save(model_path)
            return model, pose_report, sequence_report

        def trained(result: tuple[PoseRecognitionModel | None, PoseTrainingReport, SequenceTrainingReport]) -> None:
            model, pose_report, sequence_report = result
            if model is None:
                message = "Model not trained: more usable still-pose examples or signing sequences are needed."
            else:
                self._set_pose_model(model)
                message = f"Model ready in Track · {model.summary()}"
            self.train_panel.model_status.setText(
                f"{message}\n\nStill poses\n{pose_report.summary()}\n\n"
                f"Signing sequences\n{sequence_report.summary()}")
            self.statusBar().showMessage(message)

        self._run_dataset_job("Training recognition model…", "Model training failed", fit, trained)

    @staticmethod
    def _sequence_matcher_for(model: PoseRecognitionModel | None) -> LearnedSequenceMatcher | None:
        return LearnedSequenceMatcher(model.sequence) if model is not None and model.sequence is not None else None

    def _set_pose_model(self, model: PoseRecognitionModel | None) -> None:
        self._pose_model = model
        self._learned_sequence_matcher = self._sequence_matcher_for(model)
        self._pose_model_error = False
        index = self.pose_recognizer.findData("model")
        if model is not None:
            if index < 0:
                self.pose_recognizer.addItem("Recognition: Trained model", "model")
                index = self.pose_recognizer.findData("model")
            self.pose_recognizer.setCurrentIndex(index)
        elif index >= 0:
            self.pose_recognizer.removeItem(index)
        self.pose_recognizer.setToolTip("Track matches examples for any sample type the model wasn't trained on.")
        self._refresh_dataset_actions()
        self._recognizer_changed()

    def import_pose_model(self) -> None:
        if self._dataset_job is not None:
            return
        selected, _ = QFileDialog.getOpenFileName(
            self, "Import recognition model", str(DEFAULT_EXPORT_DIR), POSE_MODEL_FILTER,
        )
        if not selected:
            return
        if (self._pose_model is not None or self._pose_model_error) and QMessageBox.question(
            self, "Replace saved model?", "Importing this model will replace the saved model on this device.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
        ) != QMessageBox.StandardButton.Yes:
            return
        source, destination = Path(selected), self._pose_model_path

        def load() -> PoseRecognitionModel:
            model = PoseRecognitionModel.load(source)
            model.save(destination)
            return model

        def imported(model: PoseRecognitionModel) -> None:
            self._set_pose_model(model)
            message = f"Model imported and ready in Track · {model.summary()}"
            self.train_panel.model_status.setText(message)
            self.statusBar().showMessage(message)

        self._run_dataset_job("Importing recognition model…", "Model import failed", load, imported)

    def export_pose_model(self) -> None:
        model = self._pose_model
        if self._dataset_job is not None or model is None:
            return
        directory = DEFAULT_EXPORT_DIR if DEFAULT_EXPORT_DIR.is_dir() else Path.home()
        selected, _ = QFileDialog.getSaveFileName(
            self, "Export recognition model", str(directory / "signbridge_model.json"), POSE_MODEL_FILTER,
        )
        if not selected:
            return
        destination = Path(selected)

        def save() -> None:
            resolved = destination.resolve()
            if (resolved == self.training_store.path.resolve()
                    or resolved.is_relative_to(self.sequence_store.root.resolve())):
                raise ValueError("Choose an export destination outside the working dataset.")
            model.save(destination)

        self._run_dataset_job(
            "Exporting recognition model…", "Model export failed", save,
            lambda _: self.statusBar().showMessage(f"Exported recognition model to {destination}"),
        )

    def remove_pose_model(self) -> None:
        if self._dataset_job is not None or (self._pose_model is None and not self._pose_model_error):
            return
        if QMessageBox.question(
            self, "Remove saved model?",
            "Remove the saved model from this device? Track will switch to Match examples. "
            "Your training dataset and any exported model files will be kept.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
        ) != QMessageBox.StandardButton.Yes:
            return

        def removed(_result: None) -> None:
            self._set_pose_model(None)
            self.train_panel.model_status.setText(NO_SAVED_MODEL)
            self.statusBar().showMessage("Saved model removed")

        path = self._pose_model_path
        self._run_dataset_job("Removing saved model…", "Could not remove model",
                              lambda: path.unlink(missing_ok=True), removed)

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
        self._set_sequence_catalog(self._sequence_catalog)

    def _read_sequence_catalog(self) -> SequenceCatalog:
        try:
            return self.sequence_store.list_samples()
        except OSError as exc:
            log.warning("Could not read the sequence catalog: %s", exc)
            return SequenceCatalog((), {self.sequence_store.root.name: str(exc)})

    def _set_sequence_catalog(self, catalog: SequenceCatalog) -> None:
        self._sequence_catalog = catalog
        counts = Counter(sample.options.label for sample in catalog.samples)
        self.train_panel.set_dataset_summary(
            self.training_store.class_counts, self.training_store.sample_count + len(catalog.samples), counts)
        self.train_panel.set_sequence_count(len(catalog.samples))
        self.train_panel.count_table.setToolTip(
            "Some sequences could not be read. Open Signing sequences and select Validate for details."
            if catalog.issues else "")
        self._refresh_dataset_actions()
        self._refresh_sequence_index()

    def _refresh_sequence_index(self) -> None:
        samples = self._sequence_catalog.samples
        active = {sample.sequence_id: sample for sample in samples}
        current = {
            sid: entry for sid, entry in self._sequence_templates.items() if active.get(sid) == entry[0]
        }
        if current.keys() != self._sequence_templates.keys():
            self._set_sequence_templates(current)
        pending = [sample for sample in samples if sample.sequence_id not in current]
        if pending or self._sequence_index_job is not None:
            message = "Preparing live sequence matching…"
        elif self._working_sequence_matcher.template_count:
            message = "Repeat a saved sign to test live sequence matching."
        elif samples:
            message = "No usable motion examples. Record one complete sign with hands visible."
        else:
            message = "Record a signing sequence to try live matching."
        self.train_panel.motion_status.setText(message)
        if not pending or self._sequence_index_job is not None:
            return

        def build() -> dict[str, tuple[SequenceInfo, SequenceTemplate | None]]:
            results = {}
            for sample in pending:
                template = None
                try:
                    sequence = self.sequence_store.load(sample.sequence_id)
                    if sequence.info == sample:
                        template = SequenceTemplate.from_sequence(sequence)
                except (OSError, ValueError, RecursionError) as exc:
                    log.warning("Could not index sequence %s: %s", sample.sequence_id, exc)
                results[sample.sequence_id] = (sample, template)
            return results

        job = DatasetJob(build, self)
        self._sequence_index_job = job
        job.finished.connect(self._on_sequence_index_finished, Qt.ConnectionType.QueuedConnection)
        job.start()

    def _set_sequence_templates(self, entries: dict[str, tuple[SequenceInfo, SequenceTemplate | None]]) -> None:
        self._sequence_templates = entries
        using_working = self._active_sequence_matcher() is self._working_sequence_matcher
        self._working_sequence_matcher = SequenceMatcher(
            tuple(template for _, template in entries.values() if template is not None))
        if using_working:
            self._clear_sequence_label()

    def _on_sequence_index_finished(self) -> None:
        job, self._sequence_index_job = self._sequence_index_job, None
        if job is None:
            return
        if job.error:
            self.train_panel.motion_status.setText("Could not prepare live sequence matching.")
        else:
            active = {sample.sequence_id: sample for sample in self._sequence_catalog.samples}
            current = self._sequence_templates | {
                sid: entry for sid, entry in job.result.items() if active.get(sid) == entry[0]
            }
            self._set_sequence_templates(current)
            if not self._close_after_sequence_index:
                self._refresh_sequence_index()
        job.deleteLater()
        if self._close_after_sequence_index:
            self._close_after_sequence_index = False
            self.close()

    def _refresh_dataset_actions(self) -> None:
        catalog = self._sequence_catalog
        idle = self._dataset_job is None
        has_samples = bool(self.training_store.sample_count or catalog.samples)
        self.train_panel.set_export_enabled(
            idle and has_samples,
            has_saved_images=any(sample.options.keep_images for sample in catalog.samples),
        )
        self.train_panel.sequences_btn.setEnabled(idle)
        self.train_panel.set_model_actions_enabled(
            idle, saved=self._pose_model is not None, unreadable=self._pose_model_error,
        )
        self.train_panel.clear_btn.setEnabled(
            idle and bool(has_samples or catalog.issues or self.training_store.working_file_exists))
        self.import_training_btn.setEnabled(idle)

    def open_sequences(self) -> None:
        if self._dataset_job is not None:
            return
        if self._sequence_dialog is None:
            dialog = SequenceDialog(self.sequence_store, self)
            dialog.catalog_changed.connect(self._set_sequence_catalog)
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
                worker.sequence_recorder, self._sequence_source_metadata(), worker.config.max_recording_frames,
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

    def _run_dataset_job(
        self, message: str, error_title: str, work: Callable[[], Any], success: Callable[[Any], None],
    ) -> None:
        job = DatasetJob(work, self)
        self._dataset_job = job
        self._dataset_job_completion = error_title, success
        if self._sequence_dialog is not None:
            self._sequence_dialog.setEnabled(False)
        self._refresh_dataset_actions()
        self.statusBar().showMessage(message)
        job.finished.connect(self._on_dataset_job_finished, Qt.ConnectionType.QueuedConnection)
        job.start()

    def _on_dataset_job_finished(self) -> None:
        job, self._dataset_job = self._dataset_job, None
        completion, self._dataset_job_completion = self._dataset_job_completion, None
        if job is None or completion is None:
            return
        error_title, success = completion
        if self._sequence_dialog is not None:
            self._sequence_dialog.setEnabled(True)
        self._refresh_dataset_actions()
        if job.error is not None:
            self.statusBar().showMessage(error_title)
            QMessageBox.warning(self, error_title, job.error)
        else:
            success(job.result)
        job.deleteLater()
        if self._close_after_dataset_job:
            self._close_after_dataset_job = False
            self.close()

    def _dataset_ready_to_change(self) -> bool:
        if self._dataset_job is not None:
            return False
        dialog = self._sequence_dialog
        if dialog is not None and (dialog.busy or dialog.recording or dialog.unsaved):
            self.statusBar().showMessage("Finish saving or discard the current sequence first.")
            return False
        return True

    def export_training_dataset(self) -> None:
        if not self._dataset_ready_to_change():
            return
        catalog = self._read_sequence_catalog()
        self._set_sequence_catalog(catalog)
        total = self.training_store.sample_count + len(catalog.samples)
        if not total:
            return
        if self.training_store.load_error is not None and self.training_store.working_file_exists:
            QMessageBox.warning(self, "Export failed", "The saved pose dataset could not be read.")
            return
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        suggested = str(DEFAULT_EXPORT_DIR / f"signbridge_training_{stamp}.zip")
        path, _ = QFileDialog.getSaveFileName(
            self, "Export training dataset ZIP", suggested, "ZIP files (*.zip)")
        if not path:
            return
        destination = Path(path)
        if destination.suffix.lower() != ".zip":
            destination = destination.with_name(destination.name + ".zip")
        dataset = self.training_store.dataset

        def exported(output: Path) -> None:
            self.statusBar().showMessage(f"Exported {total} training samples to {output}")

        try:
            resolved = destination.resolve()
            if (resolved == self.training_store.path.resolve()
                    or resolved.is_relative_to(self.sequence_store.root.resolve())):
                raise ValueError("Choose an export destination outside the working dataset")
        except (OSError, ValueError) as exc:
            log.exception("Training dataset export failed")
            QMessageBox.critical(self, "Export failed", str(exc))
            return
        include_images = self.train_panel.include_images.isChecked()
        self._run_dataset_job(
            "Exporting training dataset…", "Export failed",
            lambda: self.sequence_store.export(destination, poses=dataset, include_images=include_images),
            exported,
        )

    def clear_training_dataset(self) -> None:
        if not self._dataset_ready_to_change():
            return
        catalog = self._read_sequence_catalog()
        pose_count = self.training_store.sample_count
        sequence_count = len(catalog.samples)
        if not (pose_count or sequence_count or catalog.issues or self.training_store.working_file_exists):
            return
        message = (f"Remove the entire training dataset ({pose_count} poses, "
                   f"{sequence_count} sequences) and any saved sequence images?")
        if self._pose_model is not None or self._pose_model_error:
            message += " The saved model will be kept."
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
            self.sequence_store.clear()
            self.training_store.clear()
        except (OSError, ValueError) as exc:
            log.exception("Could not clear training dataset")
            QMessageBox.critical(self, "Training dataset", f"Could not clear the dataset:\n{exc}")
        else:
            self.statusBar().showMessage("Training dataset cleared")
        finally:
            self._sequence_catalog = self._read_sequence_catalog()
            self._refresh_dataset_summary()
            if self._sequence_dialog is not None:
                self._sequence_dialog.refresh_catalog()

    def _sequence_source_metadata(self) -> dict[str, Any]:
        cfg = self._worker.config if self._worker is not None else self.config
        size = self.status_panel._values["Resolution"].text()
        is_camera = self.source_selector.current_data() == "camera"
        width, height = self._capture_size or (cfg.frame_width, cfg.frame_height)
        return {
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
        }

    # ------------------------------------------------------------ settings
    def open_settings(self) -> None:
        dialog = SettingsDialog(self.config, self)
        if dialog.exec():
            try:
                config = dialog.result_config()
                config.save()
            except (ValueError, OSError) as exc:
                QMessageBox.warning(self, "Settings", f"Could not apply settings: {exc}")
                return
            self.config = config
            if self._worker is not None:
                self._worker.set_landmark_overlay(config.show_landmark_overlay)
                self._worker.set_hand_overlay_stabilization(config.stabilize_hand_overlay)
            self.statusBar().showMessage("Settings saved. Camera and detection changes apply on restart.")

    # --------------------------------------------------------------- close
    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 - Qt API
        if self._dataset_job is not None:
            self._close_after_dataset_job = True
            self.statusBar().showMessage("Finishing training dataset work before closing…")
            event.ignore()
            return
        if self._sequence_index_job is not None:
            self._close_after_sequence_index = True
            event.ignore()
            return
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
        if self._worker is not None:
            self._close_after_stop = True
            self.stop_camera()
            event.ignore()
            return
        self._stop_screen()
        event.accept()
