import json
from dataclasses import replace

import pytest
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QFileDialog, QInputDialog, QMessageBox

from signbridge.core.config import AppConfig
from signbridge.data.sequence_store import SequenceStore
from signbridge.data.training_dataset import LabeledPose, TrainingDataset, TrainingDatasetStore
from signbridge.data.training_exporter import export_training_json
from signbridge.ui.main_window import MainWindow
from signbridge.vision.landmarks import HandData, Landmark
from signbridge.vision.pose_model import PoseRecognitionModel, train_pose_model


def hand(shape, n=0, side="Right"):
    points = []
    for i in range(21):
        x, y = {
            "A": (i * 0.02, (i % 4) * 0.005),
            "B": ((i % 4) * 0.005, i * 0.02),
            "C": (-i * 0.02, (i % 4) * 0.005),
        }[shape]
        points.append(Landmark(0.5 + x, 0.3 + y + (i % 3) * n * 0.0007, 0))
    return HandData(side, 0.99, tuple(points))


def dataset():
    samples = []
    for label, count in (("A", 5), ("B", 5), ("C", 4)):
        for i in range(count):
            number = len(samples) + 1
            samples.append(LabeledPose(str(number), label, "2026-01-01", float(number), number, "camera",
                                       (hand(label, i),), 1.0))
    return TrainingDataset(samples=tuple(samples))


def wait_for_training(window, qapp):
    for _ in range(250):
        qapp.processEvents()
        if window._dataset_job is None:
            return
        QTest.qWait(8)
    pytest.fail("Pose training did not finish")


def test_model_rejects_unknown_poses_and_round_trips(tmp_path):
    original = dataset()
    duplicate = replace(original.samples[-1], sample_id="duplicate")
    two_hand = replace(original.samples[0], sample_id="two", frame_number=99,
                       hands=(hand("A"), hand("A", side="Left")))
    model, report = train_pose_model(replace(original, samples=(*original.samples, duplicate, two_hand)))
    assert model is not None
    assert report.counts == {1: {"A": 5, "B": 5, "C": 4}, 2: {"A": 1}}
    assert "C: 4 usable · needs 1 more" in report.summary()
    path = tmp_path / "model.json"
    model.save(path)
    for recognizer in (model, PoseRecognitionModel.load(path)):
        assert recognizer.match((hand("A", 6),), 1.0) == "A"
        assert recognizer.match((hand("B", 6),), 1.0) == "B"
        assert recognizer.match((hand("C"),), 1.0) is None
        assert recognizer.match((hand("A"), hand("A", side="Left")), 1.0) is None
        assert recognizer.match((hand("A"),), None) is None
        assert recognizer.match((), 1.0) is None


def test_legacy_and_two_hand_models_reject_conflicting_captures():
    original = dataset()
    samples = tuple(replace(sample, hands=(hand(sample.label, side="Left"), *sample.hands),
                            aspect_ratio=None) for sample in original.samples)
    conflict = replace(samples[0], sample_id="conflict", label="B")
    failed, report = train_pose_model(replace(original, samples=(*samples, conflict)))
    assert failed is None
    assert report.counts == {2: {"A": 4, "B": 5, "C": 4}}

    model, _ = train_pose_model(replace(original, samples=samples))
    assert model is not None
    assert model.match(samples[0].hands, 1.7) == "A"
    assert model.match((hand("A"), hand("A", 1)), 1.0) is None


@pytest.mark.parametrize("source", ["current", "json", "zip"])
def test_train_model_activates_and_can_be_reselected_after_restart(
    source, tmp_path, monkeypatch, qapp, frame_factory,
):
    data = dataset()
    path = tmp_path / f"training.{source}"
    if source == "zip":
        SequenceStore(tmp_path / "export-sequences").export(path, poses=data)
    elif source == "json":
        export_training_json(data, path)
    destination = tmp_path / "working.json"
    export_training_json(data, destination)
    store = TrainingDatasetStore(destination)
    monkeypatch.setattr(QInputDialog, "getItem", lambda _window, _title, _prompt, options, **kwargs:
                        (options[source != "current"], True))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(path), ""))
    window = MainWindow(AppConfig(), training_store=store)
    try:
        window.mode_selector.train_button.click()
        window.train_panel.train_model_btn.click()
        wait_for_training(window, qapp)
        assert "Model ready in Track · 2 labels" in window.train_panel.model_status.text()
        assert "C: 4 usable · needs 1 more" in window.train_panel.model_status.text()
        window.mode_selector.track_button.click()
        assert window.pose_recognizer.currentData() == "model"
        window._capture_live = True
        window._preview_frame = replace(frame_factory(), hands=(hand("C"),), aspect_ratio=1.0)
        window._update_pose_label()
        assert window.camera_widget._pose_label is None
        window._sequence_label = "motion"
        window._update_pose_label()
        assert window.camera_widget._pose_label == "Sequence: motion"
        window._sequence_label = None
        window.pose_recognizer.setCurrentIndex(0)
        assert window.camera_widget._pose_label == "C"
    finally:
        window.close()

    reopened = MainWindow(AppConfig(), training_store=store)
    try:
        assert reopened.pose_recognizer.currentData() == "examples"
        reopened.pose_recognizer.setCurrentIndex(reopened.pose_recognizer.findData("model"))
        reopened._capture_live = True
        reopened._preview_frame = replace(frame_factory(), hands=(hand("B"),), aspect_ratio=1.0)
        reopened._update_pose_label()
        assert reopened.camera_widget._pose_label == "B"
    finally:
        reopened.close()


def test_failed_retraining_keeps_saved_model_and_invalid_model_falls_back(tmp_path, monkeypatch, qapp):
    path = tmp_path / "working.json"
    export_training_json(dataset(), path)
    monkeypatch.setattr(QInputDialog, "getItem", lambda *args, **kwargs: (args[3][0], True))
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: None)
    window = MainWindow(AppConfig(), training_store=TrainingDatasetStore(path))
    try:
        window.train_recognition_model()
        wait_for_training(window, qapp)
        saved = window._pose_model_path.read_bytes()
        previous = window._pose_model
        with monkeypatch.context() as patch:
            def fail(*args):
                raise OSError("No space left")

            patch.setattr("signbridge.data.atomic.os.replace", fail)
            window.train_recognition_model()
            wait_for_training(window, qapp)
        assert window._pose_model is previous
        assert window._pose_model_path.read_bytes() == saved
        assert window.pose_recognizer.currentData() == "model"

        window.training_store.clear()
        window.train_recognition_model()
        wait_for_training(window, qapp)
        assert "more usable still-pose examples" in window.train_panel.model_status.text()
        assert window._pose_model_path.read_bytes() == saved
        document = json.loads(saved)
        document["version"] = 200
        window._pose_model_path.write_text(json.dumps(document), encoding="utf-8")
    finally:
        window.close()

    reopened = MainWindow(AppConfig())
    try:
        assert reopened.pose_recognizer.currentData() == "examples"
        assert reopened.pose_recognizer.findData("model") == -1
        assert "Could not load" in reopened.pose_recognizer.toolTip()
    finally:
        reopened.close()


def test_manage_model_exports_removes_and_imports_without_touching_dataset(tmp_path, monkeypatch, qapp):
    working = tmp_path / "working.json"
    export_training_json(dataset(), working)
    window = MainWindow(AppConfig(), training_store=TrainingDatasetStore(working))
    exported = tmp_path / "portable.json"
    monkeypatch.setattr(QInputDialog, "getItem", lambda *args, **kwargs: (args[3][0], True))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(exported), ""))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(exported), ""))
    try:
        window.mode_selector.train_button.click()
        panel = window.train_panel
        assert panel.import_model_action.isEnabled()
        assert not panel.export_model_action.isEnabled()
        assert not panel.remove_model_action.isEnabled()
        panel.train_model_btn.click()
        wait_for_training(window, qapp)

        assert panel.export_model_action.isEnabled()
        panel.export_model_action.trigger()
        wait_for_training(window, qapp)
        assert PoseRecognitionModel.load(exported).match((hand("A"),), 1.0) == "A"

        monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.No)
        panel.remove_model_action.trigger()
        assert window._pose_model_path.is_file()
        assert window.pose_recognizer.currentData() == "model"

        monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes)
        panel.remove_model_action.trigger()
        wait_for_training(window, qapp)
        assert not window._pose_model_path.exists()
        assert exported.is_file()
        assert window.training_store.sample_count == 14
        assert window.pose_recognizer.currentData() == "examples"
        assert window.pose_recognizer.findData("model") == -1

        panel.import_model_action.trigger()
        wait_for_training(window, qapp)
        assert window.pose_recognizer.currentData() == "model"
        assert PoseRecognitionModel.load(window._pose_model_path).match((hand("B"),), 1.0) == "B"
        assert "Model imported" in panel.model_status.text()

        panel.clear_btn.click()
        assert window.training_store.sample_count == 0
        assert window._pose_model_path.is_file()
        assert window.pose_recognizer.currentData() == "model"
    finally:
        window.close()


def test_bad_import_keeps_previous_model(tmp_path, monkeypatch, qapp):
    window = MainWindow(AppConfig())
    model, _ = train_pose_model(dataset())
    model.save(window._pose_model_path)
    window._set_pose_model(model)
    original = window._pose_model_path.read_bytes()
    invalid = tmp_path / "not-a-model.json"
    invalid.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(invalid), ""))
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes)
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[1]))
    try:
        window.train_panel.import_model_action.trigger()
        wait_for_training(window, qapp)
        assert warnings == ["Model import failed"]
        assert window._pose_model_path.read_bytes() == original
        assert window._pose_model is model
    finally:
        window.close()
