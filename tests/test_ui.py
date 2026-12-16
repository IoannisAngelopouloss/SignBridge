
import json

from PySide6.QtWidgets import QDialog, QMessageBox

from signbridge.core.config import AppConfig
from signbridge.data.training_dataset import TrainingDatasetStore
from signbridge.ui.main_window import MainWindow
from signbridge.ui.settings_dialog import SettingsDialog
from signbridge.vision.landmarks import FrameData, HandData, Landmark


class FakeLabelDialog:
    accepted = True
    label = "  α  "

    def __init__(self, parent=None):
        self.parent = parent

    def exec(self):
        if self.accepted:
            return QDialog.DialogCode.Accepted
        return QDialog.DialogCode.Rejected

    def selected_label(self):
        return self.label

    def deleteLater(self):
        pass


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

    win.recorder.start(win._session_metadata())
    for n in range(2, 6):
        win._on_result(frame_factory(n, 1 if n % 2 else 0))
    win.recorder.stop()
    assert win.recorder.frame_count == 4

    monkeypatch.setattr(
        "signbridge.ui.main_window.QFileDialog.getSaveFileName",
        staticmethod(lambda *a, **k: (str(tmp_path / "out.json"), "")),
    )
    assert win.export("json") is not None
    doc = json.loads((tmp_path / "out.json").read_text())
    assert doc["metadata"]["frame_count"] == 4
    assert "unmirrored" in doc["metadata"]["source"]["coordinates"]

    win._on_result(frame_factory(9, 0))
    assert win.landmark_panel._left.item(0, 2).text() == "—"
    assert win.status_panel._values["Left hand"].text() == "not detected"


def test_mode_switches_panels_without_stopping_capture(frame_factory, tmp_path):
    win = MainWindow(
        AppConfig(),
        training_store=TrainingDatasetStore(tmp_path / "dataset.json"),
    )
    win.show()
    try:
        win._capture_live = True
        win._on_result(frame_factory(1, hands=1))
        worker = win._worker
        win.mode_selector.train_button.click()

        assert win.mode_selector.current_data() == "train"
        assert win.recording_panel.isHidden()
        assert win.train_panel.isVisible()
        assert win._worker is worker
        assert win._capture_live
    finally:
        win.close()


def test_entering_train_mode_stops_active_landmark_recording(tmp_path):
    win = MainWindow(
        AppConfig(),
        training_store=TrainingDatasetStore(tmp_path / "dataset.json"),
    )
    win.recorder.start(win._session_metadata())
    try:
        win.mode_selector.train_button.click()
        assert not win.recorder.is_recording
    finally:
        win._unsaved = False
        win.close()


def test_capture_rejects_frame_without_hands(frame_factory, tmp_path):
    win = MainWindow(
        AppConfig(),
        training_store=TrainingDatasetStore(tmp_path / "dataset.json"),
    )
    win._capture_live = True
    win._latest_frame = frame_factory(1, hands=0)
    try:
        win._capture_training_pose()

        assert win.training_store.sample_count == 0
        assert "hand" in win.statusBar().currentMessage().lower()
    finally:
        win.close()


def test_capture_saves_confirmed_label_and_discards_cancelled_label(
    frame_factory, monkeypatch, tmp_path
):
    win = MainWindow(
        AppConfig(),
        training_store=TrainingDatasetStore(tmp_path / "dataset.json"),
    )
    win._capture_live = True
    win._latest_frame = frame_factory(2, hands=1)
    try:
        monkeypatch.setattr(
            "signbridge.ui.main_window.LabelPoseDialog", FakeLabelDialog
        )
        win._capture_training_pose()

        assert win.training_store.sample_count == 1
        assert win.training_store.class_counts == {"Α": 1}
        assert win.training_store.dataset.samples[0].hands[0].handedness == "Left"
        assert win.statusBar().currentMessage() == "Saved Α training sample (left hand)"
        assert win.train_panel.total_label.text() == "1"
        assert win.train_panel.export_json_btn.isEnabled()

        FakeLabelDialog.accepted = False
        win._capture_training_pose()
        assert win.training_store.sample_count == 1
    finally:
        FakeLabelDialog.accepted = True
        win.close()


def test_training_dataset_export_and_clear_actions(monkeypatch, tmp_path):
    store = TrainingDatasetStore(tmp_path / "dataset.json")
    win = MainWindow(AppConfig(), training_store=store)
    landmarks = tuple(
        Landmark(0.2 + 0.02 * i, 0.3, 0.0) for i in range(21)
    )
    win._latest_frame = FrameData(
        1730000000.0, 9, (HandData("Right", 0.98, landmarks),)
    )
    store.add("Α", win._latest_frame, "camera")
    win._refresh_dataset_summary()
    output = tmp_path / "export.json"

    monkeypatch.setattr(
        "signbridge.ui.main_window.QFileDialog.getSaveFileName",
        staticmethod(lambda *args, **kwargs: (str(output), "")),
    )
    try:
        win.export_training_dataset("json")
        assert output.is_file()
        assert (
            json.loads(output.read_text(encoding="utf-8"))["samples"][0]["label"]
            == "Α"
        )

        monkeypatch.setattr(
            "signbridge.ui.main_window.QMessageBox.question",
            staticmethod(
                lambda *args, **kwargs: QMessageBox.StandardButton.Yes
            ),
        )
        win.clear_training_dataset()
        assert store.sample_count == 0
        assert not (tmp_path / "dataset.json").exists()
    finally:
        win.close()


def test_settings_dialog_roundtrip():
    cfg = AppConfig(
        camera_index=1,
        max_hands=1,
        frame_width=640,
        frame_height=480,
    )
    dlg = SettingsDialog(cfg)
    dlg.hands.setValue(2)
    dlg.stabilize_hand_overlay.setChecked(True)
    dlg.show_landmark_overlay.setChecked(False)
    assert not dlg.stabilize_hand_overlay.isEnabled()
    out = dlg.result_config()
    assert (out.camera_index, out.max_hands, out.frame_width) == (1, 2, 640)
    assert not out.show_landmark_overlay
    assert out.stabilize_hand_overlay
