"""Thin, defensive wrapper around ``cv2.VideoCapture``."""

from __future__ import annotations

import sys

import cv2
import numpy as np

from signbridge.utils.logger import get_logger

log = get_logger(__name__)


class CameraError(RuntimeError):
    """Raised when the camera cannot be opened or read."""


def _permission_hint() -> str:
    if sys.platform == "darwin":
        return ("On macOS, allow camera access for your terminal / IDE in "
                "System Settings > Privacy & Security > Camera, then restart it.")
    if sys.platform == "win32":
        return ("On Windows, enable Settings > Privacy & security > Camera "
                "(including 'Let desktop apps access your camera').")
    return ("On Linux, check that /dev/video* exists and that your user is in "
            "the 'video' group.")


class CameraManager:
    """Opens a webcam and returns BGR frames."""

    def __init__(self, index: int = 0, width: int = 1280, height: int = 720) -> None:
        self.index = index
        self.requested_size = (width, height)
        self._cap: cv2.VideoCapture | None = None

    @property
    def is_open(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    @property
    def resolution(self) -> tuple[int, int]:
        """Actual (width, height) delivered by the driver."""
        if self._cap is None:
            return (0, 0)
        return (int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    def open(self) -> None:
        """Open the camera and verify that it delivers a frame.

        Raises:
            CameraError: if the device is missing, busy, or access is denied.
        """
        cap = cv2.VideoCapture(self.index)
        if not cap.isOpened():
            cap.release()
            raise CameraError(
                f"Could not open camera {self.index}. Is it connected and not in "
                f"use by another application?\n{_permission_hint()}")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.requested_size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.requested_size[1])
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # ignored by some backends
        self._cap = cap

        # Permission-denied cameras often "open" but never deliver frames.
        for _ in range(30):
            ok, _frame = cap.read()
            if ok:
                log.info("Camera %d opened at %dx%d", self.index, *self.resolution)
                return
        self.release()
        raise CameraError(
            f"Camera {self.index} opened but delivered no frames.\n{_permission_hint()}")

    def read(self) -> np.ndarray | None:
        """Return the next BGR frame, or None if reading failed."""
        if self._cap is None:
            return None
        ok, frame = self._cap.read()
        return frame if ok else None

    def release(self) -> None:
        """Release the device (safe to call repeatedly)."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
            log.info("Camera %d released", self.index)
