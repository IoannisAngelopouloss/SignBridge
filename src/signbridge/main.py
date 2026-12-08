"""SignBridge entry point."""

from __future__ import annotations

import os
import sys

import cv2  # noqa: F401  (imported first so we can undo its Qt plugin override below)

# Some OpenCV builds point Qt at their own bundled plugins, which breaks
# PySide6 ("could not load the Qt platform plugin xcb"). We never use OpenCV's
# GUI, so drop the override before Qt starts.
os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)

from PySide6.QtWidgets import QApplication  # noqa: E402

from signbridge.core.config import AppConfig  # noqa: E402
from signbridge.core.constants import APP_NAME  # noqa: E402
from signbridge.ui.main_window import MainWindow  # noqa: E402
from signbridge.ui.styles import STYLESHEET  # noqa: E402
from signbridge.utils.logger import configure_logging, get_logger  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Launch the desktop application and return the exit code."""
    configure_logging()
    log = get_logger(__name__)
    app = QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName(APP_NAME)
    app.setStyleSheet(STYLESHEET)
    window = MainWindow(AppConfig.load())
    window.show()
    log.info("SignBridge started")
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
