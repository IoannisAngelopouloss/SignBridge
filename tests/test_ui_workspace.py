import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QPushButton

from signbridge.core.config import AppConfig
from signbridge.ui.camera_widget import CameraWidget
from signbridge.ui.main_window import MainWindow
from signbridge.ui.styles import STYLESHEET


@pytest.mark.parametrize(("scrollbar_width", "table_font_size"), [(8, 13), (24, 13), (24, 24)])
def test_workspace_fits_at_minimum_size(qapp, frame_factory, scrollbar_width, table_font_size):
    window = MainWindow(AppConfig())
    # Native font and scrollbar metrics can leave less room than on Linux CI.
    window.setStyleSheet(
        STYLESHEET + f"QScrollBar:vertical {{ width: {scrollbar_width}px; }}"
        f"QTableWidget {{ font-size: {table_font_size}px; }}"
    )
    window.resize(900, 600)
    window.show()
    qapp.processEvents()
    try:
        assert (window.width(), window.height()) == (900, 600)
        assert window.capture_btn.text() == "Start camera"
        assert window.capture_btn.isEnabled()
        assert not window.recording_panel.record_btn.isEnabled()
        for button in (window.capture_btn, window.settings_btn,
                       window.mode_selector.track_button,
                       window.mode_selector.train_button):
            assert window.rect().contains(button.mapTo(window, button.rect().bottomRight()))
        window.mode_selector.train_button.click()
        qapp.processEvents()
        assert window.train_panel.isVisible()
        assert window.recording_panel.isHidden()
        window.mode_selector.track_button.click()
        qapp.processEvents()
        assert window.recording_panel.isVisible()
        assert window.train_panel.isHidden()
        window.landmark_panel.update_frame(frame_factory(1, 2))
        for index in range(2):
            tabs = window.landmark_panel._tabs
            tabs.setCurrentIndex(index)
            qapp.processEvents()
            table = tabs.currentWidget()
            assert table.horizontalScrollBar().maximum() == 0
            for col in range(2, 5):
                # The delegate's size hint includes the font and cell padding.
                assert table.columnWidth(col) >= table.sizeHintForColumn(col)
        assert all(isinstance(button, QPushButton) for button in (
            window.settings_btn, window.recording_panel.json_btn, window.recording_panel.csv_btn,
        ))
    finally:
        window.close()


def test_tab_leaves_landmark_table(qapp):
    window = MainWindow(AppConfig())
    window.show()
    table = window.landmark_panel._tabs.currentWidget()
    try:
        for key in (Qt.Key.Key_Tab, Qt.Key.Key_Backtab):
            table.setFocus()
            qapp.processEvents()
            assert table.hasFocus()
            QTest.keyClick(table, key)
            assert not table.hasFocus()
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
