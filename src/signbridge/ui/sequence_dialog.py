"""Modeless sequence recorder and dataset browser."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from PySide6.QtCore import QThread, QTimer, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
    QListWidget, QListWidgetItem, QMessageBox, QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

from signbridge.core.config import DEFAULT_EXPORT_DIR
from signbridge.data.preprocessing import quality
from signbridge.data.sequence import (
    MAX_GAP_MS, MAX_SAMPLE_STRIDE, MAX_SEQUENCE_FRAMES, CapturedSequence, MetadataValue, RecordingOptions,
    SequenceInfo,
)
from signbridge.data.sequence_recorder import SequenceRecorder
from signbridge.data.sequence_store import SequenceCatalog, SequenceStore
from signbridge.utils.logger import get_logger

log = get_logger(__name__)
USER_ID = Qt.ItemDataRole.UserRole


class _DatasetJob(QThread):
    """Run one filesystem or preprocessing task, then hand the result to Qt."""

    def __init__(self, work: Callable[[], Any], parent: QWidget) -> None:
        super().__init__(parent)
        self.work = work
        self.result: Any = None
        self.error: str | None = None

    def run(self) -> None:
        try:
            self.result = self.work()
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__
            log.exception("Sequence dataset task failed")


class SequenceDialog(QDialog):
    count_changed = Signal(int)
    operation_finished = Signal()

    def __init__(self, store: SequenceStore, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.store = store
        self._source: SequenceRecorder | None = None
        self._recording: SequenceRecorder | None = None
        self._source_details: dict[str, MetadataValue] = {}
        self._max_frames = MAX_SEQUENCE_FRAMES
        self._pending: CapturedSequence | None = None
        self._catalog = SequenceCatalog((), {})
        self._job: _DatasetJob | None = None
        self._on_success: Callable[[Any], None] | None = None
        self.setWindowTitle("Signing sequences")
        self.resize(490, 530)

        self.label = QLineEdit()
        self.label.setMaxLength(120)
        self.label.setPlaceholderText("Enter the label for this sign")
        self.sample_every = QSpinBox()
        self.sample_every.setRange(1, MAX_SAMPLE_STRIDE)
        self.max_gap_ms = QSpinBox()
        self.max_gap_ms.setRange(1, 60_000)
        self.max_gap_ms.setValue(MAX_GAP_MS)
        self.max_gap_ms.setSuffix(" ms")
        self.max_gap_ms.setToolTip("Longer pauses break motion tracking between retained frames.")
        self.keep_images = QCheckBox("Keep unmirrored JPEG frames (no audio)")
        self.keep_images.setToolTip("Images stay on this device unless you export them.")
        controls = QFormLayout()
        controls.addRow("Sign label", self.label)
        controls.addRow("Keep every Nth frame", self.sample_every)
        controls.addRow("Maximum motion gap", self.max_gap_ms)
        controls.addRow(self.keep_images)
        self.record = QPushButton("Start sequence")
        self.record.setObjectName("primary")
        self.progress = QLabel("Start camera or screen capture to record motion.")
        self.progress.setWordWrap(True)
        self.retry = QPushButton("Retry save")
        self.discard = QPushButton("Discard unsaved sequence")
        recording_buttons = QHBoxLayout()
        for button in (self.record, self.retry, self.discard):
            recording_buttons.addWidget(button)

        self.summary = QLabel("Saved sequences: —")
        self.summary.setProperty("role", "figure")
        self.samples = QListWidget()
        self.inspect = QPushButton("Inspect")
        self.delete = QPushButton("Delete…")
        self.validate = QPushButton("Validate")
        self.export = QPushButton("Export ZIP…")
        self.include_images = QCheckBox("Include saved images when exporting")
        actions = QHBoxLayout()
        for button in (self.inspect, self.delete, self.validate, self.export):
            actions.addWidget(button)
        self.status = QLabel()
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)

        layout = QVBoxLayout(self)
        layout.addLayout(controls)
        layout.addLayout(recording_buttons)
        layout.addWidget(self.progress)
        layout.addWidget(self.summary)
        layout.addWidget(self.samples, 1)
        layout.addLayout(actions)
        layout.addWidget(self.include_images)
        layout.addWidget(self.status)
        for button in (self.record, self.retry, self.discard, self.inspect,
                       self.delete, self.validate, self.export):
            button.setAutoDefault(False)

        self.record.clicked.connect(self._toggle_recording)
        self.retry.clicked.connect(lambda: self._save_pending())
        self.discard.clicked.connect(self._discard_pending)
        self.inspect.clicked.connect(self._inspect_sample)
        self.delete.clicked.connect(self._delete_sample)
        self.validate.clicked.connect(self._validate_dataset)
        self.export.clicked.connect(self._export_dataset)
        self.samples.itemSelectionChanged.connect(self._refresh)
        self.label.textChanged.connect(self._refresh)
        self._timer = QTimer(self)
        self._timer.setInterval(125)
        self._timer.timeout.connect(self.check_progress)
        self._refresh()

    @property
    def busy(self) -> bool:
        return self._job is not None

    @property
    def recording(self) -> bool:
        return self._recording is not None

    @property
    def unsaved(self) -> bool:
        return self._pending is not None

    def set_source(self, recorder: SequenceRecorder | None,
                   details: dict[str, MetadataValue] | None = None,
                   max_frames: int = MAX_SEQUENCE_FRAMES) -> None:
        if recorder is not self._source and self._recording is not None:
            self.finish_recording("Capture ended.")
        self._source = recorder
        self._source_details = dict(details or {})
        self._max_frames = min(max_frames, MAX_SEQUENCE_FRAMES)
        self._refresh()

    def refresh_catalog(self) -> None:
        if not self.busy and not self.recording and not self.unsaved:
            self._run("Loading saved sequences…", self.store.list_samples, self._show_catalog)

    def _show_catalog(self, catalog: SequenceCatalog) -> None:
        self._catalog = catalog
        previous = self._selected()
        self.samples.clear()
        for info in catalog.samples:
            text = f"{info.options.label} · {info.frame_count} frames · {info.created_at[:10]}"
            item = QListWidgetItem(text)
            item.setData(USER_ID, info.sequence_id)
            item.setToolTip(f"{info.options.source} · {info.sequence_id}")
            self.samples.addItem(item)
            if info.sequence_id == previous:
                self.samples.setCurrentItem(item)
        self.summary.setText(f"Saved sequences: {len(catalog.samples)}")
        self.count_changed.emit(len(catalog.samples))
        if catalog.issues:
            self.status.setText(f"{len(catalog.issues)} invalid dataset entries. Use Validate for details.")

    def _selected(self) -> str | None:
        item = self.samples.currentItem()
        return item.data(USER_ID) if item else None

    def _refresh(self) -> None:
        ready = not self.busy and not self.recording
        self.record.setText("Stop and save" if self.recording else "Start sequence")
        self.record.setEnabled(self.recording or (
            ready and not self.unsaved and self._source is not None and bool(self.label.text().strip())
        ))
        for control in (self.label, self.sample_every, self.max_gap_ms, self.keep_images):
            control.setEnabled(ready and not self.unsaved)
        for button in (self.retry, self.discard):
            button.setVisible(self.unsaved and not self.busy)
        self.inspect.setEnabled(ready and self._selected() is not None)
        self.delete.setEnabled(self.inspect.isEnabled())
        self.validate.setEnabled(ready)
        self.export.setEnabled(ready and self.samples.count() > 0)
        self.include_images.setEnabled(self.export.isEnabled())
        if not self.recording:
            self.progress.setText("Motion sampling ready." if self._source is not None
                                  else "Start camera or screen capture to record motion.")

    def _toggle_recording(self) -> None:
        if self.recording:
            self.finish_recording()
        elif self._source is not None and not self.busy and not self.unsaved:
            source = self._source_details.get("input")
            try:
                self._source.start(RecordingOptions(
                    self.label.text(), "screen_capture" if source == "screen_capture" else "camera",
                    self.sample_every.value(), self.max_gap_ms.value(), self.keep_images.isChecked(),
                    self._max_frames, self._source_details,
                ))
            except ValueError as exc:
                self.status.setText(str(exc))
                return
            self._recording = self._source
            self.status.clear()
            self._timer.start()
            self.check_progress()
            self._refresh()

    def check_progress(self) -> None:
        if self._recording is not None:
            count, reason = self._recording.progress()
            self.progress.setText(f"Recording motion · {count} retained frames")
            if reason:
                self.finish_recording(reason)

    def finish_recording(self, reason: str = "") -> None:
        recorder, self._recording = self._recording, None
        if recorder is None:
            return
        self._timer.stop()
        reason = recorder.progress()[1] or reason
        self._pending = recorder.stop()
        if self._pending is None:
            self.status.setText(f"{reason} No frames were captured.".strip())
            self._refresh()
            return
        self._save_pending(reason)

    def _save_pending(self, reason: str = "") -> None:
        pending = self._pending
        if pending is None:
            return

        def saved(info: SequenceInfo) -> None:
            self._pending = None
            self._show_catalog(SequenceCatalog((info, *self._catalog.samples), self._catalog.issues))
            self.status.setText(
                f"{reason} Saved {pending.sequence.info.frame_count} frames.".strip()
            )

        self._run("Saving sequence…", lambda: self.store.save(pending), saved)

    def _discard_pending(self) -> None:
        if self._pending is not None and QMessageBox.question(
            self, "Discard sequence?", "Discard the unsaved frames?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        ) == QMessageBox.StandardButton.Yes:
            self._pending = None
            self.status.setText("Unsaved sequence discarded.")
            self._refresh()

    def _inspect_sample(self) -> None:
        sequence_id = self._selected()
        if sequence_id is None:
            return

        def work() -> str:
            sequence = self.store.load(sequence_id)
            report = quality(sequence)
            return (f"{sequence.info.options.label} ({report.duration_ms / 1000:.2f} s): "
                    f"{report.frames_with_left_hand} left / {report.frames_with_right_hand} right · "
                    f"{report.frames_with_pose} body · {report.frames_with_face} face · "
                    f"{report.frames_with_blendshapes} blendshapes · {report.empty_frames} empty · "
                    f"{report.timeline_breaks} timeline breaks.")

        self._run("Checking sample…", work, self.status.setText)

    def _delete_sample(self) -> None:
        sequence_id = self._selected()
        if sequence_id is None or QMessageBox.question(
            self, "Delete sequence?", "Permanently remove this recording and any saved images?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        ) != QMessageBox.StandardButton.Yes:
            return

        def work() -> SequenceCatalog:
            self.store.delete(sequence_id)
            return self.store.list_samples()

        def deleted(catalog: SequenceCatalog) -> None:
            self.status.setText("Sequence deleted.")
            self._show_catalog(catalog)

        self._run("Deleting sequence…", work, deleted)

    def _validate_dataset(self) -> None:
        def work() -> str:
            report = self.store.validate()
            valid = f"{len(report.samples)} valid sequences"
            if report.issues:
                identifier, issue = next(iter(report.issues.items()))
                return f"{valid}, {len(report.issues)} invalid. {identifier}: {issue}"
            return f"{valid}. No integrity errors found."

        self._run("Validating dataset…", work, self.status.setText)

    def _export_dataset(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Export signing sequences", str(DEFAULT_EXPORT_DIR / "signbridge_sequences.zip"),
            "Dataset archive (*.zip)",
        )
        if path:
            destination = Path(path)
            if destination.suffix.lower() != ".zip":
                destination = destination.with_name(destination.name + ".zip")
            include_images = self.include_images.isChecked()
            self._run("Exporting sequences and motion features…",
                      lambda: self.store.export(destination, include_images=include_images),
                      lambda result: self.status.setText(f"Exported to {result}"))

    def _run(self, message: str, work: Callable[[], Any], success: Callable[[Any], None]) -> None:
        if self.busy:
            return
        self.status.setText(message)
        self._on_success = success
        job = _DatasetJob(work, self)
        self._job = job
        job.finished.connect(self._job_finished)
        self._refresh()
        job.start()

    def _job_finished(self) -> None:
        job, self._job = self._job, None
        success, self._on_success = self._on_success, None
        if job is not None:
            if job.error:
                self.status.setText(job.error)
            elif success is not None:
                self.status.clear()
                success(job.result)
            job.deleteLater()
        self._refresh()
        self.operation_finished.emit()

    def reject(self) -> None:
        self.finish_recording()
        super().reject()
