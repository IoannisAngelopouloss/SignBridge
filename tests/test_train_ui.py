from PySide6.QtWidgets import QPushButton

from signbridge.ui.label_dialog import LabelPoseDialog
from signbridge.ui.mode_selector import ModeSelector
from signbridge.ui.train_panel import TrainPanel


def test_mode_selector_switches_between_track_and_train():
    selector = ModeSelector()
    changes = []
    selector.changed.connect(changes.append)

    assert selector.current_data() == "track"
    selector.train_button.click()

    assert selector.current_data() == "train"
    assert changes == ["train"]


def test_label_dialog_selects_greek_letter_and_normalizes_custom_label():
    dialog = LabelPoseDialog()

    dialog.letter_buttons["Α"].click()
    assert dialog.selected_label() == "Α"

    dialog.letter_input.setText("  β  ")
    assert dialog.selected_label() == "Β"


def test_train_panel_capture_requires_live_camera_and_detected_hands(frame_factory):
    panel = TrainPanel()

    panel.update_frame(frame_factory(1, hands=1), camera_live=False)
    assert not panel.capture_btn.isEnabled()

    panel.update_frame(frame_factory(2, hands=0), camera_live=True)
    assert not panel.capture_btn.isEnabled()

    panel.update_frame(frame_factory(3, hands=1), camera_live=True)
    assert panel.capture_btn.isEnabled()


def test_train_panel_displays_dataset_summary_and_export_state():
    panel = TrainPanel()

    panel.set_dataset_summary({"Α": 2, "Β": 1}, total=3)

    assert panel.total_label.text() == "3"
    assert panel.count_table.rowCount() == 2
    assert panel.count_table.item(0, 0).text() == "Α"
    assert panel.count_table.item(0, 1).text() == "2"
    assert panel.count_table.item(1, 0).text() == "Β"
    assert panel.count_table.item(1, 1).text() == "1"
    assert not panel.export_json_btn.isEnabled()
    assert not panel.export_csv_btn.isEnabled()

    panel.set_export_enabled(True)

    assert panel.export_json_btn.isEnabled()
    assert panel.export_csv_btn.isEnabled()


def test_train_panel_emits_action_signals(frame_factory):
    panel = TrainPanel()
    actions = []
    panel.capture_requested.connect(lambda: actions.append("capture"))
    panel.export_json_requested.connect(lambda: actions.append("json"))
    panel.export_csv_requested.connect(lambda: actions.append("csv"))
    panel.clear_requested.connect(lambda: actions.append("clear"))
    panel.update_frame(frame_factory(1, hands=1), camera_live=True)
    panel.set_export_enabled(True)

    for button in (
        panel.capture_btn,
        panel.export_json_btn,
        panel.export_csv_btn,
        panel.clear_btn,
    ):
        assert isinstance(button, QPushButton)
        button.click()

    assert actions == ["capture", "json", "csv", "clear"]
