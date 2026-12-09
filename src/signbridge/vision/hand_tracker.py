"""MediaPipe Hand Landmarker wrapper (Tasks API, VIDEO running mode)."""

from __future__ import annotations

from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from signbridge.core.config import IS_PACKAGED, AppConfig
from signbridge.utils.logger import get_logger
from signbridge.vision.landmarks import HandData, Landmark

log = get_logger(__name__)


class ModelNotFoundError(FileNotFoundError):
    """Raised when the hand landmarker model file is missing."""


def model_missing_message(path: Path) -> str:
    if IS_PACKAGED:
        return f"The hand landmarker model was not found at:\n{path}\n\nCheck SIGNBRIDGE_MODEL_PATH."
    return (
        f"The hand landmarker model was not found at:\n{path}\n\n"
        "Download it once with:\n    python scripts/setup_model.py"
    )


class HandTracker:
    """Detects up to ``max_hands`` hands in BGR frames.

    The frame must be the *unmirrored* camera image: MediaPipe reports the
    subject's own left/right hand for such images, and a mirrored input would
    swap the labels.

    Not thread-safe: create and use it from a single thread.
    """

    def __init__(self, config: AppConfig) -> None:
        model_path = config.model_path
        if not model_path.is_file():
            raise ModelNotFoundError(model_missing_message(model_path))
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=config.max_hands,
            min_hand_detection_confidence=config.min_detection_confidence,
            min_hand_presence_confidence=config.min_presence_confidence,
            min_tracking_confidence=config.min_tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ts_ms = -1
        log.info("HandTracker ready (model=%s, max_hands=%d)", model_path.name, config.max_hands)

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> tuple[HandData, ...]:
        """Run detection on one frame.

        ``timestamp_ms`` must increase between calls; if it does not, it is
        nudged forward because MediaPipe VIDEO mode rejects non-monotonic times.
        Hands are returned left first, then right.
        """
        if timestamp_ms <= self._last_ts_ms:
            timestamp_ms = self._last_ts_ms + 1
        self._last_ts_ms = timestamp_ms

        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, timestamp_ms)

        hands: list[HandData] = []
        for lms, handed in zip(result.hand_landmarks, result.handedness):
            best = handed[0]
            hands.append(HandData(
                handedness=best.category_name,
                confidence=float(best.score),
                landmarks=tuple(Landmark(lm.x, lm.y, lm.z) for lm in lms),
            ))
        hands.sort(key=lambda h: h.handedness != "Left")
        return tuple(hands)

    def close(self) -> None:
        """Release native resources."""
        self._landmarker.close()

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
