"""Multimodal detection, recording and inspector tests without a webcam."""

import csv
import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from mediapipe.tasks.python import vision

from signbridge.camera import camera_worker
from signbridge.camera.screen_capture import ScreenCaptureEnded
from signbridge.core.config import AppConfig
from signbridge.data import recorder
from signbridge.data.exporter import export_csv, export_json
from signbridge.data.schemas import CSV_COLUMNS, SessionMetadata, extended_from_dict, frame_to_dict
from signbridge.data.sequence import RecordingOptions
from signbridge.data.training_dataset import TrainingDataset, TrainingDatasetStore
from signbridge.data.training_exporter import export_training_csv, export_training_json
from signbridge.ui.landmark_panel import LandmarkPanel
from signbridge.ui.settings_dialog import SettingsDialog
from signbridge.vision.drawing import draw_landmarks
from signbridge.vision.face_tracker import FaceTracker
from signbridge.vision.hand_tracker import HandTracker
from signbridge.vision.landmarks import Blendshape, FaceData, Landmark, PoseData, PoseLandmark
from signbridge.vision.pose_tracker import PoseTracker


@pytest.fixture
def modalities():
    pose = PoseData(
        (PoseLandmark(0.25, 0.5, -0.1, 0.9, 0.8),) * 33,
        (PoseLandmark(0.25, 0.5, -0.1),) * 33,
    )
    faces = (
        FaceData(
            (Landmark(0.25, 0.25, 0.02),) * 478,
            tuple(Blendshape(f"expression_{i}", i / 100) for i in range(52)),
            tuple(tuple(float(x) for x in row) for row in np.eye(4)),
        ),
        FaceData((Landmark(0.75, 0.5, -0.02),) * 478, (Blendshape("jawOpen", 0.8),)),
    )
    return pose, faces


def _patch_detector(monkeypatch, kind, *results):
    detector = Mock()
    detector.detect_for_video.side_effect = results
    create = Mock(return_value=detector)
    monkeypatch.setattr(kind, "create_from_options", create)
    return create, detector


def test_hand_tracker_preserves_complete_hands_and_ignores_incomplete_detections(monkeypatch, tmp_path):
    path = tmp_path / "hand.task"
    path.touch()
    monkeypatch.setenv("SIGNBRIDGE_MODEL_PATH", str(path))
    points = [SimpleNamespace(x=i / 40, y=.25, z=-.05) for i in range(21)]
    right = SimpleNamespace(category_name="Right", score=.95)
    left = SimpleNamespace(category_name="Left", score=.9)
    create, detector = _patch_detector(
        monkeypatch, vision.HandLandmarker,
        SimpleNamespace(hand_landmarks=[points, points, points, points[:-1]],
                        handedness=[[right], [left], [], [right]]),
        SimpleNamespace(hand_landmarks=[], handedness=[]),
    )
    blank = np.zeros((8, 8, 3), np.uint8)
    with HandTracker(AppConfig()) as tracker:
        hands = tracker.detect(blank, 42)
        assert [(hand.handedness, len(hand.landmarks)) for hand in hands] == [("Left", 21), ("Right", 21)]
        assert hands[0].landmarks[20] == (.5, .25, -.05)
        assert tracker.detect(blank, 42) == ()
    assert create.call_args.args[0].running_mode == vision.RunningMode.VIDEO
    assert [call.args[1] for call in detector.detect_for_video.call_args_list] == [42, 43]
    detector.close.assert_called_once()


def test_pose_tracker_video_options_and_missing_detection(monkeypatch, tmp_path, modalities):
    path = tmp_path / "pose.task"
    monkeypatch.setenv("SIGNBRIDGE_POSE_MODEL_PATH", str(path))
    pose, _ = modalities
    points = [SimpleNamespace(**p._asdict()) for p in pose.landmarks]
    world = [SimpleNamespace(x=p.x, y=p.y, z=p.z) for p in pose.world_landmarks]
    create, detector = _patch_detector(
        monkeypatch, vision.PoseLandmarker,
        SimpleNamespace(pose_landmarks=[points], pose_world_landmarks=[world]),
        SimpleNamespace(pose_landmarks=[points], pose_world_landmarks=[]),
        SimpleNamespace(pose_landmarks=[]),
    )
    frame = np.zeros((8, 8, 3), np.uint8)
    with PoseTracker(AppConfig(min_pose_detection_confidence=0.65)) as tracker:
        options = create.call_args.args[0]
        assert options.base_options.model_asset_path == str(path)
        assert options.running_mode == vision.RunningMode.VIDEO
        assert options.num_poses == 1 and options.min_pose_detection_confidence == 0.65
        assert tracker.detect(frame, 10) == pose
        assert tracker.detect(frame, 10) == replace(pose, world_landmarks=())
        assert tracker.detect(frame, 9) is None
    tracker.close()
    assert [call.args[1] for call in detector.detect_for_video.call_args_list] == [10, 11, 12]
    detector.close.assert_called_once_with()


def test_face_tracker_multiple_faces_and_partial_outputs(monkeypatch, tmp_path, modalities):
    path = tmp_path / "face.task"
    monkeypatch.setenv("SIGNBRIDGE_FACE_MODEL_PATH", str(path))
    _, faces = modalities
    create, detector = _patch_detector(
        monkeypatch, vision.FaceLandmarker,
        SimpleNamespace(
            face_landmarks=[face.landmarks for face in faces],
            face_blendshapes=[
                [SimpleNamespace(category_name=b.name, score=b.score) for b in face.blendshapes]
                for face in faces
            ],
            facial_transformation_matrixes=[np.eye(4)],
        ),
        SimpleNamespace(face_landmarks=[faces[0].landmarks]),
        SimpleNamespace(face_landmarks=[]),
    )
    frame = np.zeros((8, 8, 3), np.uint8)
    with FaceTracker(AppConfig(max_faces=2, min_face_detection_confidence=0.7)) as tracker:
        options = create.call_args.args[0]
        assert options.base_options.model_asset_path == str(path)
        assert options.running_mode == vision.RunningMode.VIDEO
        assert options.num_faces == 2 and options.min_face_detection_confidence == 0.7
        assert options.output_face_blendshapes and options.output_facial_transformation_matrixes
        detected = tracker.detect(frame, 8)
        assert detected == faces
        assert len(detected[0].landmarks) == 478 and len(detected[0].blendshapes) == 52
        assert tracker.detect(frame, 9) == (FaceData(faces[0].landmarks),)
        assert tracker.detect(frame, 10) == ()
    detector.close.assert_called_once_with()


def test_recording_json_and_csv_keep_modalities_and_legacy_hand_columns(tmp_path, frame_factory, modalities):
    pose, faces = modalities
    legacy = frame_factory()
    frame = replace(frame_factory(2, hands=0), pose=pose, faces=faces)
    rec = recorder.Recorder(record_empty_frames=False)
    rec.start(SessionMetadata(dataset={"notes": "preserve this"}))
    assert rec.add(legacy) and rec.add(frame) and rec.add(frame_factory(3, hands=0))
    assert rec.frames == (legacy, frame)
    json_path = export_json(rec.frames, rec.metadata, tmp_path / "track.json")
    doc = json.loads(json_path.read_text())
    assert doc["schema_version"] == doc["metadata"]["schema_version"] == "1.1"
    assert doc["metadata"]["modalities"] == ["hands", "pose", "faces"]
    assert doc["metadata"]["dataset"]["notes"] == "preserve this"
    assert doc["frames"][0] == frame_to_dict(legacy)
    assert extended_from_dict(doc["frames"][0]) == (None, ())
    assert extended_from_dict(doc["frames"][1]) == (pose, faces)

    csv_path = export_csv(rec.frames, tmp_path / "track.csv")
    with csv_path.open(newline="") as file:
        reader = csv.DictReader(file)
        assert tuple(reader.fieldnames[:len(CSV_COLUMNS)]) == CSV_COLUMNS
        rows = list(reader)
    assert len(rows) == 21 + 33 + 33 + 2 * 478 + 53 + 16
    assert (rows[0]["handedness"], rows[0]["landmark_name"]) == ("Left", "WRIST")
    body = next(row for row in rows if row["modality"] == "pose")
    assert (body["landmark_name"], body["visibility"], body["presence"]) == ("NOSE", "0.9", "0.8")
    last_face = next(row for row in rows if row["entity_index"] == "1" and row["modality"] == "face")
    assert last_face["x"] == "0.75"
    jaw = next(row for row in rows if row["landmark_name"] == "jawOpen")
    assert (jaw["modality"], jaw["entity_index"], jaw["value"]) == ("face_blendshape", "1", "0.8")
    matrix = next(row for row in rows if row["landmark_name"] == "MATRIX_3_3")
    assert (matrix["modality"], matrix["value"]) == ("face_transform", "1.0")


def test_labeled_dataset_keeps_old_samples_and_round_trips_new_data(tmp_path, frame_factory, modalities):
    store = TrainingDatasetStore(tmp_path / "dataset.json")
    old_sample = store.add("Α", replace(frame_factory(), aspect_ratio=1.5), "camera")
    legacy_doc = json.loads(store.path.read_text(encoding="utf-8"))
    assert legacy_doc["schema_version"] == "1.0"
    assert TrainingDataset.from_dict(legacy_doc).samples[0].aspect_ratio == 1.5
    pose, faces = modalities
    new_sample = store.add("Β", replace(frame_factory(2), pose=pose, faces=faces), "screen_capture")
    reloaded = TrainingDatasetStore(store.path)
    assert reloaded.load_error is None
    exported = export_training_json(reloaded.dataset, tmp_path / "train.json")
    doc = json.loads(exported.read_text(encoding="utf-8"))
    assert doc["schema_version"] == doc["samples"][1]["schema_version"] == "1.1"
    assert doc["samples"][0] == old_sample.to_dict()
    assert doc["samples"][1] == new_sample.to_dict()
    assert reloaded.dataset.samples[1].pose == pose and reloaded.dataset.samples[1].faces == faces

    csv_path = export_training_csv(reloaded.dataset, tmp_path / "train.csv")
    with csv_path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert rows[0]["sample_id"] == old_sample.sample_id and rows[0]["modality"] == "hand"
    face_rows = [row for row in rows if row["modality"] == "face"]
    assert len(face_rows) == 956
    assert all(row["sample_id"] == new_sample.sample_id and row["label"] == "Β" for row in face_rows)


def test_dense_recording_stops_at_point_limit(monkeypatch, frame_factory, modalities):
    monkeypatch.setattr(recorder, "MAX_RECORDING_POINTS", 478)
    rec = recorder.Recorder()
    rec.start()
    assert rec.add(replace(frame_factory(), faces=modalities[1][:1])) is False
    assert rec.point_limit_reached and rec.limit_reached and not rec.is_recording
    rec.start()
    assert not rec.point_limit_reached and rec.add(frame_factory())


@pytest.mark.parametrize("event", ["end", "partial_start", "missing_models"])
def test_worker_shares_frames_and_releases_resources(monkeypatch, tmp_path, modalities, event):
    pose, faces = modalities
    opened = []
    detected = []
    closed = []

    for env in ("SIGNBRIDGE_MODEL_PATH", "SIGNBRIDGE_POSE_MODEL_PATH", "SIGNBRIDGE_FACE_MODEL_PATH"):
        path = tmp_path / env
        if event != "missing_models" or env == "SIGNBRIDGE_MODEL_PATH":
            path.touch()
        monkeypatch.setenv(env, str(path))

    def tracker_type(name, output):
        class Tracker:
            def __init__(self, _config):
                if event == "partial_start" and name == "face":
                    raise RuntimeError("face initialization failed")
                opened.append(name)

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                closed.append(name)

            def detect_image(self, image, timestamp):
                detected.append((name, image, timestamp))
                return output
        return Tracker

    monkeypatch.setattr(camera_worker, "HandTracker", tracker_type("hand", ()))
    monkeypatch.setattr(camera_worker, "PoseTracker", tracker_type("pose", pose))
    monkeypatch.setattr(camera_worker, "FaceTracker", tracker_type("face", faces))
    monkeypatch.setattr(camera_worker, "time", SimpleNamespace(monotonic=lambda: 42, time=lambda: 123))
    frame = np.zeros((16, 20, 3), np.uint8)
    frame[0, 0] = (1, 2, 3)

    def end():
        raise ScreenCaptureEnded

    def read():
        return next(frames, end)()  # run the callback for this frame or signal source closure

    frames = iter((frame.copy, frame.copy))
    screen = SimpleNamespace(
        open=lambda: opened.append("screen"), read=read,
        release=lambda: closed.append("screen"), resolution=(20, 16),
    )
    worker = camera_worker.CameraWorker(AppConfig(), screen=screen)
    worker.sequence_recorder.start(RecordingOptions("test", "screen_capture"))
    results, previews, errors, ended, unavailable = [], [], [], [], []
    worker.result_ready.connect(results.append)
    worker.frame_ready.connect(lambda _image, result: previews.append(result))
    worker.camera_error.connect(errors.append)
    worker.source_ended.connect(lambda: ended.append(True))
    worker.models_unavailable.connect(unavailable.append)
    worker.run()
    sequence = worker.sequence_recorder.stop()

    assert closed == list(reversed(opened))
    if event == "partial_start":
        assert opened == ["screen", "hand", "pose"]
        assert not detected and not results and not ended
        assert sequence is None
        assert errors and "face initialization failed" in errors[0]
        return

    assert not errors and ended == [True]
    assert len(results) == 2 and previews == results[:1]  # preview throttle only
    assert sequence.sequence.frames == tuple(results)
    assert sequence.sequence.info.capture_id == results[0].capture_id == results[1].capture_id
    assert [result.capture_ms for result in results] == [0, 1]
    assert [result.timestamp for result in results] == [123, 123]
    assert results[0].aspect_ratio == 1.25
    if event == "missing_models":
        assert unavailable == [("Body", "Face")]
        assert results[0].pose is None and results[0].faces == ()
        assert opened == ["screen", "hand"]
        return

    assert opened == ["screen", "hand", "pose", "face"]
    assert unavailable == []
    assert results[0].pose == pose and results[0].faces == faces
    for start, timestamp in ((0, 0), (3, 1)):
        group = detected[start:start + 3]
        assert [name for name, _, _ in group] == opened[1:]
        assert all(image is group[0][1] and ts == timestamp for _, image, ts in group)
        assert group[0][1].numpy_view()[0, 0].tolist() == [3, 2, 1]


def test_preview_mirrors_body_and_face(frame_factory, modalities):
    pose, faces = modalities
    frame = replace(frame_factory(hands=0), pose=pose, faces=faces[:1])
    normal = draw_landmarks(np.zeros((101, 101, 3), np.uint8), frame)
    mirrored = draw_landmarks(np.zeros_like(normal), frame, mirror=True)
    assert normal[50, 25].tolist() == [125, 225, 85]
    assert normal[25, 25].tolist() == [230, 160, 247]
    assert mirrored[50, 75].tolist() == [125, 225, 85]
    assert mirrored[25, 75].tolist() == [230, 160, 247]


def test_landmark_inspector_pages_faces_and_clears_old_detection(qapp, frame_factory, modalities):
    pose, faces = modalities
    panel = LandmarkPanel()
    panel.update_frame(replace(frame_factory(), pose=pose, faces=faces))
    assert [panel._tabs.tabText(i) for i in range(4)] == [
        "Left Hand (21)", "Right Hand (21)", "Body (33)", "Face (478)",
    ]
    panel._tabs.setCurrentIndex(2)
    assert "33 landmarks" in panel._status.text()
    assert panel._body.item(11, 1).text() == "LEFT_SHOULDER"
    assert "Visibility: 90%" in panel._body.item(0, 1).toolTip()
    assert panel._body.item(0, 2).text() == "0.2500"
    panel._tabs.setCurrentIndex(3)
    assert "2 faces" in panel._status.text() and "478 landmarks" in panel._status.text()
    panel._blend_select.setCurrentIndex(51)
    assert panel._blend_score.text() == "0.510"
    panel._face_select.setCurrentIndex(1)
    panel._page.setValue(panel._page.maximum())
    assert panel._face.rowCount() < 478
    assert panel._face.item(21, 1).text() == "FACE_477"
    assert panel._face.item(21, 2).text() == "0.7500"
    assert panel._blend_select.currentText() == "jawOpen"
    assert panel._blend_score.text() == "0.800"

    panel.update_frame(frame_factory(2, hands=0))
    assert "Not detected" in panel._status.text()
    assert panel._blend_score.text() == "—"
    assert panel._face.item(21, 2).text() == "—"
    panel.set_unavailable_models(("Face",))
    assert "model unavailable" in panel._status.text()
    panel.reset()
    assert panel._page.value() == 1 and "model unavailable" not in panel._status.text()


def test_tracking_settings_round_trip(qapp, tmp_path):
    dialog = SettingsDialog(AppConfig())
    dialog.faces.setValue(3)
    dialog.pose_detect.setValue(0.65)
    dialog.face_detect.setValue(0.75)
    path = tmp_path / "settings.json"
    dialog.result_config().save(path)
    config = AppConfig.load(path)
    assert (config.max_faces, config.min_pose_detection_confidence,
            config.min_face_detection_confidence) == (3, 0.65, 0.75)
    with pytest.raises(ValueError, match="max_faces"):
        replace(config, max_faces=0).validate()


def test_unreadable_existing_dataset_is_not_overwritten(tmp_path, frame_factory, modalities):
    path = tmp_path / "dataset.json"
    store = TrainingDatasetStore(path)
    store.add("Α", replace(frame_factory(), faces=modalities[1]), "camera")
    document = json.loads(path.read_text(encoding="utf-8"))
    document["schema_version"] = "9.0"
    original = json.dumps(document)
    path.write_text(original, encoding="utf-8")
    store = TrainingDatasetStore(path)
    assert store.load_error is not None
    with pytest.raises(ValueError, match="was not overwritten"):
        store.add("Β", frame_factory(), "camera")
    assert path.read_text(encoding="utf-8") == original and store.sample_count == 0
