from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication, QEventLoop, QTimer

from signbridge.camera import camera_worker
from signbridge.camera.camera_manager import CameraError, CameraManager
from signbridge.camera.camera_worker import CameraWorker
from signbridge.camera.screen_capture import ScreenCaptureEnded
from signbridge.core.config import AppConfig
from signbridge.data.sequence import RecordingOptions


def test_invalid_camera_raises_clear_error():
    cam = CameraManager(index=97)
    with pytest.raises(CameraError) as err:
        cam.open()
    assert "camera" in str(err.value).lower()
    assert not cam.is_open
    cam.release()  # safe to repeat
    cam.release()


def _run_worker(config: AppConfig, timeout_ms: int = 15000) -> list[str]:
    app = QCoreApplication.instance()
    errors: list[str] = []
    worker = CameraWorker(config)
    loop = QEventLoop()
    worker.camera_error.connect(errors.append)
    worker.finished.connect(loop.quit)
    QTimer.singleShot(timeout_ms, loop.quit)
    worker.start()
    loop.exec()
    worker.stop()
    app.processEvents()
    assert not worker.isRunning()
    return errors


def test_worker_reports_missing_model(monkeypatch, tmp_path):
    monkeypatch.setenv("SIGNBRIDGE_MODEL_PATH", str(tmp_path / "missing.task"))
    errors = _run_worker(AppConfig())
    assert len(errors) == 1 and "setup_model.py" in errors[0]


def test_worker_reports_missing_camera_and_exits(monkeypatch, tmp_path):
    fake_model = tmp_path / "m.task"
    fake_model.write_bytes(b"x")  # exists, so the camera step is reached first
    monkeypatch.setenv("SIGNBRIDGE_MODEL_PATH", str(fake_model))
    errors = _run_worker(AppConfig(camera_index=97))
    assert len(errors) == 1 and "camera" in errors[0].lower()


def test_hiding_the_preview_overlay_keeps_landmarks_in_results_and_sequences(monkeypatch, frame_factory):
    frames = iter(np.zeros((96, 160, 3), dtype=np.uint8) for _ in range(2))
    # Keep the synthetic capture cadence independent of preview and tracker startup time.
    times = iter((0.0, 0.033, 0.034, 0.066, 0.067))
    monkeypatch.setattr(camera_worker, "time", SimpleNamespace(monotonic=lambda: next(times),
                                                              time=lambda: 100.0))

    def read():
        frame = next(frames, None)
        if frame is None:
            raise ScreenCaptureEnded
        return frame

    expected_hands = frame_factory(1).hands
    screen = SimpleNamespace(read=read)
    tracker = SimpleNamespace(detect_image=lambda *_: expected_hands)
    worker = CameraWorker(AppConfig(show_landmark_overlay=False), screen=screen)
    worker.sequence_recorder.start(RecordingOptions("Α", "screen_capture"))
    previews = []
    results = []

    def preview(image, _):
        previews.append(bool(np.frombuffer(image.constBits(), dtype=np.uint8).any()))
        worker.set_landmark_overlay(True)
        worker.frame_consumed()

    worker.frame_ready.connect(preview)
    worker.result_ready.connect(results.append)
    with pytest.raises(ScreenCaptureEnded):
        worker._loop(screen, tracker, None, None, announced=True)

    assert previews == [False, True]
    assert [frame.hands for frame in results] == [expected_hands, expected_hands]
    assert worker.sequence_recorder.stop().sequence.frames == tuple(results)


@pytest.mark.parametrize("mirror", [False, True])
def test_stabilization_changes_drawing_only(monkeypatch, frame_factory, mirror):
    base = frame_factory().hands[0]
    moved = replace(base, landmarks=tuple(point._replace(x=point.x + 0.002) for point in base.landmarks))
    frames = iter(np.zeros((96, 160, 3), dtype=np.uint8) for _ in range(2))
    times = iter((0.0, 0.033, 0.034, 0.066, 0.067))
    monkeypatch.setattr(camera_worker, "time", SimpleNamespace(monotonic=lambda: next(times),
                                                              time=lambda: 100.0))

    def read():
        frame = next(frames, None)
        if frame is None:
            raise ScreenCaptureEnded
        return frame

    detections = iter(((base,), (moved,)))
    worker = CameraWorker(AppConfig(stabilize_hand_overlay=True, mirror_display=mirror))
    worker.sequence_recorder.start(RecordingOptions("Α", "camera"))
    drawn, results, previews = [], [], []
    monkeypatch.setattr(camera_worker, "draw_landmarks",
                        lambda _image, frame, mirror: drawn.append((frame, mirror)))
    worker.result_ready.connect(results.append)

    def preview(_, frame):
        previews.append(frame)
        worker.frame_consumed()

    worker.frame_ready.connect(preview)
    with pytest.raises(ScreenCaptureEnded):
        worker._loop(SimpleNamespace(read=read), SimpleNamespace(detect_image=lambda *_: next(detections)),
                     None, None, announced=True)

    assert previews == results
    assert [frame.hands for frame in results] == [(base,), (moved,)]
    assert worker.sequence_recorder.stop().sequence.frames == tuple(results)
    assert drawn[0] == (results[0], mirror)
    assert drawn[1][1] == mirror
    assert base.landmarks[0].x < drawn[1][0].hands[0].landmarks[0].x < moved.landmarks[0].x
