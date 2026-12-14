"""Single-body tracking using the MediaPipe Tasks Pose Landmarker."""

from __future__ import annotations

from mediapipe.tasks.python import BaseOptions, vision

from signbridge.core.config import AppConfig
from signbridge.core.constants import POSE_LANDMARK_NAMES
from signbridge.vision.landmarks import PoseData, PoseLandmark
from signbridge.vision.video_tracker import VideoTracker


def _points(landmarks) -> tuple[PoseLandmark, ...]:
    return tuple(
        PoseLandmark(point.x, point.y, point.z,
                     getattr(point, "visibility", None), getattr(point, "presence", None))
        for point in landmarks
    )


class PoseTracker(VideoTracker[PoseData | None]):
    """Detect 33 landmarks and optional world coordinates for one person."""

    def __init__(self, config: AppConfig) -> None:
        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(config.pose_model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=config.min_pose_detection_confidence,
            min_pose_presence_confidence=config.min_presence_confidence,
            min_tracking_confidence=config.min_tracking_confidence,
        )
        super().__init__(vision.PoseLandmarker.create_from_options(options))

    @staticmethod
    def _convert(result: vision.PoseLandmarkerResult) -> PoseData | None:
        count = len(POSE_LANDMARK_NAMES)
        world = getattr(result, "pose_world_landmarks", None) or ()
        for index, landmarks in enumerate(result.pose_landmarks or ()):
            if len(landmarks) == count:
                points = (world[index] or ()) if index < len(world) else ()
                return PoseData(_points(landmarks), _points(points) if len(points) == count else ())
        return None
