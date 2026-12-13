"""Shared MediaPipe image preparation and VIDEO timestamp handling."""

from __future__ import annotations

from typing import Generic, TypeVar

import cv2
import mediapipe as mp
import numpy as np


Result = TypeVar("Result")


def video_image(frame_bgr: np.ndarray) -> mp.Image:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)


class VideoTracker(Generic[Result]):
    """A detector owned by one thread and reusable for a capture session."""

    def __init__(self, landmarker) -> None:
        self._landmarker = landmarker
        self._last_ts_ms = -1

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> Result:
        """Detect on a standalone BGR frame (without mirroring it)."""
        return self.detect_image(video_image(frame_bgr), timestamp_ms)

    def detect_image(self, image: mp.Image, timestamp_ms: int) -> Result:
        """Detect on an already converted image shared across trackers."""
        timestamp_ms = max(self._last_ts_ms + 1, timestamp_ms)
        self._last_ts_ms = timestamp_ms
        return self._convert(self._landmarker.detect_for_video(image, timestamp_ms))

    @staticmethod
    def _convert(result) -> Result:
        raise NotImplementedError

    def close(self) -> None:
        """Release native resources once."""
        if self._landmarker is not None:
            landmarker, self._landmarker = self._landmarker, None
            landmarker.close()

    def __enter__(self) -> VideoTracker[Result]:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
