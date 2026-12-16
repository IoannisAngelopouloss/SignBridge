"""Exercise the signing sequence workflow without real devices."""

from __future__ import annotations

import threading
import time
from zipfile import ZipFile

import pytest
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QFileDialog, QMessageBox

from signbridge.camera.camera_worker import CameraWorker
from signbridge.core.config import AppConfig
from signbridge.data.sequence_store import SequenceStore
from signbridge.data.training_dataset import TrainingDatasetStore
from signbridge.ui.main_window import MainWindow

from tests.test_signing_sequences import IMAGE, capture, timed
from tests.test_sequence_matcher import PATH, signing_frames


def wait_for(predicate):
    deadline = time.monotonic() + 5
    while not predicate() and time.monotonic() < deadline:
        loop = QEventLoop()
        QTimer.singleShot(10, loop.quit)
        loop.exec()
    assert predicate()


def test_sequence_ui_keeps_live_controls_responsive_while_saving_and_exports(
    qapp, tmp_path, monkeypatch,
):
    gui_thread = threading.get_ident()
    started = threading.Event()
    release = threading.Event()

    class SlowStore(SequenceStore):
        def save(self, data):
            assert threading.get_ident() != gui_thread
            started.set()
            assert release.wait(5)
            return super().save(data)

    store = SlowStore(tmp_path / "sequences")
    win = MainWindow(AppConfig(), training_store=TrainingDatasetStore(tmp_path / "static.json"),
                     sequence_store=store)
    try:
        # CameraWorker is never started: inject the live state and feed the same recorder
        # that the worker uses before preview rendering.
        worker = CameraWorker(win.config, win)
        win._worker = worker
        win._on_camera_started(48, 24)
        win.mode_selector.train_button.click()
        win.train_panel.sequences_btn.click()
        dialog = win._sequence_dialog
        wait_for(lambda: not dialog.busy)
        assert not dialog.record.isEnabled()
        dialog.label.setText("Γεια")
        dialog.sample_every.setValue(2)
        assert dialog.record.isEnabled()
        dialog.record.click()
        for n in range(1, 4):
            worker.sequence_recorder.add(timed(n), IMAGE)
        dialog.check_progress()
        assert "2 retained" in dialog.progress.text()
        dialog.record.click()
        wait_for(started.is_set)
        assert dialog.busy and "Saving" in dialog.status.text()
        assert win._capture_live
        timer_ran = []
        QTimer.singleShot(1, lambda: timer_ran.append(True))
        wait_for(lambda: bool(timer_ran))
        release.set()
        wait_for(lambda: not dialog.busy)
        assert win.train_panel.sequences_btn.text() == "Signing sequences (1)…"
        assert win.train_panel.total_label.text() == "1"
        assert win.train_panel.count_table.item(0, 0).text() == "Γεια"
        assert win.train_panel.count_table.item(0, 2).text() == "1"
        assert win.train_panel.export_zip_btn.isEnabled()
        assert win.train_panel.export_json_btn.isHidden()
        assert dialog.samples.count() == 1
        assert "Γεια" in dialog.samples.item(0).text()
        dialog.samples.setCurrentRow(0)
        dialog.inspect.click()
        wait_for(lambda: not dialog.busy)
        assert "2 left" in dialog.status.text()
        dialog.validate.click()
        wait_for(lambda: not dialog.busy)
        assert "No integrity errors" in dialog.status.text()
        monkeypatch.setattr(QFileDialog, "getSaveFileName",
                            lambda *args: (str(tmp_path / "sequences-export.zip"), ""))
        win.train_panel.export_zip_btn.click()
        wait_for(lambda: win._dataset_job is None)
        with ZipFile(tmp_path / "sequences-export.zip") as archive:
            assert "manifest.json" in archive.namelist()
            assert "dataset.json" in archive.namelist()
        monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.No)
        dialog.delete.click()
        assert dialog.samples.count() == 1
        monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes)
        dialog.delete.click()
        wait_for(lambda: not dialog.busy)
        assert dialog.samples.count() == 0
        assert win.train_panel.total_label.text() == "0"
        assert not win.train_panel.export_zip_btn.isEnabled()

        dialog.close()
        win.mode_selector.track_button.click()
        monkeypatch.setattr(QFileDialog, "getOpenFileName",
                            lambda *args: (str(tmp_path / "sequences-export.zip"), ""))
        monkeypatch.setattr(QMessageBox, "warning",
                            lambda *args: pytest.fail(args[2]))
        win.import_training_btn.click()
        wait_for(lambda: win._dataset_job is None)
        assert not win._imported_matcher.has_usable_poses
        assert win._imported_dataset.sequences[0].info.options.label == "Γεια"
    finally:
        release.set()
        wait_for(lambda: win._dataset_job is None)
        if win._sequence_dialog is not None:
            wait_for(lambda: not win._sequence_dialog.busy)
            win._sequence_dialog.close()
        win._worker = None
        win.close()


def test_mixed_dataset_exports_from_train_and_loads_in_track(qapp, tmp_path, monkeypatch):
    static = TrainingDatasetStore(tmp_path / "static.json")
    frame = timed(1)
    static.add("Α", frame, "camera")
    sequences = SequenceStore(tmp_path / "working-sequences")
    recorded = capture(timed(2, hands=0), timed(3), keep_images=True)
    sequences.save(recorded)
    win = MainWindow(AppConfig(), training_store=static, sequence_store=sequences)
    output = tmp_path / "training.zip"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(output), ""))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(output), ""))
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[2]))
    try:
        win.mode_selector.train_button.click()
        assert win.train_panel.total_label.text() == "2"
        assert win.train_panel.count_table.rowCount() == 2
        assert not win.train_panel.include_images.isHidden()
        assert not win.train_panel.include_images.isChecked()
        win.train_panel.include_images.setChecked(True)
        win.train_panel.export_zip_btn.click()
        wait_for(lambda: win._dataset_job is None)
        assert output.is_file()
        with ZipFile(output) as archive:
            assert any(name.endswith(".jpg") for name in archive.namelist())

        # Clear affects both local sample types; the exported ZIP is independent.
        monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes)
        win.train_panel.clear_btn.click()
        assert static.sample_count == 0
        assert not sequences.list_samples().samples
        assert win.train_panel.total_label.text() == "0"

        win.mode_selector.track_button.click()
        win.import_training_btn.click()
        wait_for(lambda: win._dataset_job is None)
        assert not warnings
        assert "Poses: 1 · Sequences: 1" in win.import_summary.text()
        assert win._imported_dataset.sequences == (recorded.sequence,)
        assert win._imported_matcher.match(frame.hands, frame.aspect_ratio) == "Α"
        assert static.sample_count == 0 and not sequences.list_samples().samples

        output.write_bytes(b"not a zip")
        win.import_training_btn.click()
        wait_for(lambda: win._dataset_job is None)
        assert "Invalid training ZIP" in warnings[0]
        assert win._imported_dataset.sequences == (recorded.sequence,)
    finally:
        wait_for(lambda: win._dataset_job is None)
        win.close()


def test_failed_save_can_be_retried_after_capture_ends(qapp, tmp_path):
    class TryAgain(SequenceStore):
        fail = True

        def save(self, data):
            if self.fail:
                raise OSError("Temporary storage failure")
            return super().save(data)

    store = TryAgain(tmp_path / "sequences")
    win = MainWindow(AppConfig(), training_store=TrainingDatasetStore(tmp_path / "static.json"),
                     sequence_store=store)
    try:
        worker = CameraWorker(win.config, win)
        win._worker = worker
        win._on_camera_started(48, 24)
        win.open_sequences()
        dialog = win._sequence_dialog
        wait_for(lambda: not dialog.busy)
        dialog.label.setText("test")
        dialog.record.click()
        worker.sequence_recorder.add(timed(1), IMAGE)
        win.stop_camera()
        wait_for(lambda: not dialog.busy)
        assert dialog.unsaved and "Temporary storage failure" in dialog.status.text()
        assert not dialog.record.isEnabled()
        store.fail = False
        dialog.retry.click()
        wait_for(lambda: not dialog.busy)
        assert not dialog.unsaved
        assert dialog.samples.count() == 1
    finally:
        if win._sequence_dialog is not None:
            wait_for(lambda: not win._sequence_dialog.busy)
            win._sequence_dialog.close()
        win._worker = None
        win.close()


def test_live_preview_matches_local_motion_in_train_and_zip_motion_in_track(tmp_path, monkeypatch):
    training = TrainingDatasetStore(tmp_path / "static.json")
    store = SequenceStore(tmp_path / "sequences")
    captured = capture(*signing_frames(PATH))
    store.save(captured)
    archive = store.export(tmp_path / "training.zip", poses=training.dataset)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(archive), ""))
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes)
    win = MainWindow(AppConfig(), training_store=training, sequence_store=store)
    try:
        win.mode_selector.train_button.click()
        win._capture_live = True
        wait_for(lambda: win._sequence_index_job is None)
        assert win._working_sequence_matcher.template_count == 1
        assert "Repeat a saved sign" in win.train_panel.motion_status.text()

        def replay(path):
            for frame in signing_frames(path):
                win._on_result(frame)
                win._on_frame(QImage(), frame)

        replay([PATH[0]] * len(PATH))
        assert win.camera_widget._pose_label is None
        replay(PATH)
        expected = f"Sequence: {captured.sequence.info.options.label}"
        assert win.camera_widget._pose_label == expected

        win.clear_training_dataset()
        assert win._working_sequence_matcher.template_count == 0
        assert win.camera_widget._pose_label is None
        win.mode_selector.track_button.click()
        win.import_training_btn.click()
        wait_for(lambda: win._dataset_job is None)
        replay(PATH)
        assert win.camera_widget._pose_label == expected
    finally:
        wait_for(lambda: win._sequence_index_job is None and win._dataset_job is None)
        win.close()
