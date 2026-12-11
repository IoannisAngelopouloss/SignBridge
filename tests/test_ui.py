import json

from signbridge.core.config import AppConfig
from signbridge.ui.main_window import MainWindow
from signbridge.ui.settings_dialog import SettingsDialog


def test_window_builds_and_buttons_initial_state(monkeypatch, tmp_path):
    win = MainWindow(AppConfig())
    assert win.capture_btn.isEnabled() and win.capture_btn.text() == "Start camera"
    rp = win.recording_panel
    assert not rp.record_btn.isEnabled() and not rp.json_btn.isEnabled()
    assert win.landmark_panel._left.rowCount() == 21


def test_results_update_panels_and_recording(frame_factory, monkeypatch, tmp_path):
    win = MainWindow(AppConfig())
    win._on_result(frame_factory(1, 2))
    assert win.status_panel._values["Hands detected"].text() == "2"
    left = win.landmark_panel._left
    assert left.item(0, 1).text() == "WRIST" and left.item(0, 2).text() == "0.2000"
    assert win.detection_pill.property("state") == "ok"

    win.recorder.start(win._session_metadata())  # simulate Start Recording
    for n in range(2, 6):
        win._on_result(frame_factory(n, 1 if n % 2 else 0))
    win.recorder.stop()
    assert win.recorder.frame_count == 4

    monkeypatch.setattr("signbridge.ui.main_window.QFileDialog.getSaveFileName",
                        staticmethod(lambda *a, **k: (str(tmp_path / "out.json"), "")))
    assert win.export("json") is not None
    doc = json.loads((tmp_path / "out.json").read_text())
    assert doc["metadata"]["frame_count"] == 4
    assert "unmirrored" in doc["metadata"]["source"]["coordinates"]

    win._on_result(frame_factory(9, 0))
    assert win.landmark_panel._left.item(0, 2).text() == "—"
    assert win.status_panel._values["Left hand"].text() == "not detected"


def test_settings_dialog_roundtrip():
    cfg = AppConfig(camera_index=1, max_hands=1, frame_width=640, frame_height=480)
    dlg = SettingsDialog(cfg)
    dlg.hands.setValue(2)
    out = dlg.result_config()
    assert (out.camera_index, out.max_hands, out.frame_width) == (1, 2, 640)
