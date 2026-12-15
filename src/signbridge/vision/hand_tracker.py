"""MediaPipe Hand Landmarker wrapper (Tasks API, VIDEO running mode)."""

from __future__ import annotations

from pathlib import Path

from mediapipe.tasks.python import BaseOptions, vision

from signbridge.core.config import IS_PACKAGED, AppConfig
from signbridge.core.constants import NUM_LANDMARKS
from signbridge.utils.logger import get_logger
from signbridge.vision.landmarks import HandData, Landmark
from signbridge.vision.video_tracker import VideoTracker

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


class HandTracker(VideoTracker[tuple[HandData, ...]]):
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
        super().__init__(vision.HandLandmarker.create_from_options(options))
        log.info("HandTracker ready (model=%s, max_hands=%d)", model_path.name, config.max_hands)

    @staticmethod
    def _convert(result: vision.HandLandmarkerResult) -> tuple[HandData, ...]:
        hands: list[HandData] = []
        for lms, handed in zip(result.hand_landmarks or (), result.handedness or ()):
            if len(lms) != NUM_LANDMARKS or not handed:
                continue
            best = max(handed, key=lambda category: category.score)
            if best.category_name not in ("Left", "Right"):
                continue
            hands.append(HandData(
                handedness=best.category_name,
                confidence=float(best.score),
                landmarks=tuple(Landmark(lm.x, lm.y, lm.z) for lm in lms),
            ))
        hands.sort(key=lambda h: h.handedness != "Left")
        return tuple(hands)
