"""SignBridge entry point."""

from __future__ import annotations

import os
import sys

import cv2  # noqa: F401  (imported first so we can undo its Qt plugin override below)

# Some OpenCV builds point Qt at their own bundled plugins, which breaks
# PySide6 ("could not load the Qt platform plugin xcb"). We never use OpenCV's
# GUI, so drop the override before Qt starts.
os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)

if sys.platform == "linux":
    os.environ.setdefault("CPUPROFILE_FREQUENCY", "0")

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
    arguments = list(sys.argv if argv is None else argv)
    smoke_test = "--smoke-test" in arguments
    if smoke_test:
        arguments.remove("--smoke-test")
    app = QApplication(arguments)
    app.setApplicationName(APP_NAME)
    app.setStyleSheet(STYLESHEET)
    config = AppConfig() if smoke_test else AppConfig.load()
    window = MainWindow(config)
    window.show()
    if smoke_test:
        from contextlib import ExitStack

        import numpy as np

        from signbridge.vision.face_tracker import FaceTracker
        from signbridge.vision.hand_tracker import HandTracker
        from signbridge.vision.pipeline import TrackingPipeline
        from signbridge.vision.pose_tracker import PoseTracker

        app.processEvents()
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        try:
            with ExitStack() as resources:
                pipeline = TrackingPipeline(
                    resources.enter_context(HandTracker(config)),
                    resources.enter_context(PoseTracker(config)),
                    resources.enter_context(FaceTracker(config)),
                )
                pipeline.process(image, 0, 0)
                pipeline.process(image, 33, .033)
        finally:
            window.close()
        return 0
    log.info("SignBridge started")
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
