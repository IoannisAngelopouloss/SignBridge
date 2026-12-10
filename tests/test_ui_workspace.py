from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QPushButton

from signbridge.core.config import AppConfig
from signbridge.ui.camera_widget import CameraWidget
from signbridge.ui.main_window import MainWindow
from signbridge.ui.styles import STYLESHEET


def test_workspace_fits_at_minimum_size(qapp):
    window = MainWindow(AppConfig())
    window.setStyleSheet(STYLESHEET)
    window.resize(900, 600)
    window.show()
    qapp.processEvents()
    try:
        assert window.start_btn.text() == "Start camera"
        assert window.start_btn.isEnabled()
        assert not window.recording_panel.start_btn.isEnabled()
        for button in (window.start_btn, window.stop_btn, window.settings_btn):
            assert window.rect().contains(button.mapTo(window, button.rect().bottomRight()))
        for index in range(2):
            tabs = window.landmark_panel._tabs
            tabs.setCurrentIndex(index)
            qapp.processEvents()
            assert tabs.currentWidget().horizontalScrollBar().maximum() == 0
        assert all(isinstance(button, QPushButton) for button in (
            window.settings_btn, window.recording_panel.json_btn, window.recording_panel.csv_btn,
        ))
    finally:
        window.close()


def test_preview_shows_landmark_schematic_only_when_camera_is_off(qapp):
    preview = CameraWidget()
    preview.resize(560, 400)
    idle = preview.grab().toImage()
    assert len(preview.IDLE_LANDMARKS) == 21

    preview.set_camera_active(True)
    starting = preview.grab().toImage()
    # The static diagram contributes more blue pixels than the starting state.
    def blue_pixels(image):
        return sum(
            color.blue() - color.red() > 45
            for y in range(0, image.height(), 2)
            for x in range(0, image.width(), 2)
            for color in (image.pixelColor(x, y),)
        )

    assert blue_pixels(idle) > blue_pixels(starting) + 60
    assert starting != idle
    frame = QImage(320, 180, QImage.Format.Format_RGB32)
    frame.fill(QColor("#526050"))
    preview.set_frame(frame)
    no_hands = preview.grab().toImage()
    preview.set_hands_detected(True)
    tracked = preview.grab().toImage()
    assert no_hands.pixelColor(no_hands.rect().center()) == QColor("#526050")
    assert tracked.pixelColor(tracked.rect().center()) == QColor("#526050")
    assert tracked != no_hands
    preview.set_camera_active(False)
    assert preview.grab().toImage() == idle
