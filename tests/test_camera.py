import pytest
from PySide6.QtCore import QCoreApplication, QEventLoop, QTimer

from signbridge.camera.camera_manager import CameraError, CameraManager
from signbridge.camera.camera_worker import CameraWorker
from signbridge.core.config import AppConfig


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
