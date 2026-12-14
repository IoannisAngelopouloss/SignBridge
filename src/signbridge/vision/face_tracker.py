"""Face mesh, blendshapes and transforms from the MediaPipe Tasks API."""

from __future__ import annotations

from mediapipe.tasks.python import BaseOptions, vision

from signbridge.core.config import AppConfig
from signbridge.core.constants import FACE_LANDMARK_NAMES
from signbridge.vision.landmarks import Blendshape, FaceData, Landmark
from signbridge.vision.video_tracker import VideoTracker


class FaceTracker(VideoTracker[tuple[FaceData, ...]]):
    """Detect up to the configured number of faces in the same source frame."""

    def __init__(self, config: AppConfig) -> None:
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(config.face_model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=config.max_faces,
            min_face_detection_confidence=config.min_face_detection_confidence,
            min_face_presence_confidence=config.min_presence_confidence,
            min_tracking_confidence=config.min_tracking_confidence,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        super().__init__(vision.FaceLandmarker.create_from_options(options))

    @staticmethod
    def _convert(result: vision.FaceLandmarkerResult) -> tuple[FaceData, ...]:
        blendshapes = getattr(result, "face_blendshapes", None) or ()
        matrices = getattr(result, "facial_transformation_matrixes", None)
        faces = []
        for index, points in enumerate(result.face_landmarks or ()):
            if len(points) != len(FACE_LANDMARK_NAMES):
                continue
            categories = (blendshapes[index] or ()) if index < len(blendshapes) else ()
            matrix = matrices[index] if matrices is not None and index < len(matrices) else None
            faces.append(FaceData(
                landmarks=tuple(Landmark(p.x, p.y, p.z) for p in points),
                blendshapes=tuple(Blendshape(c.category_name or str(c.index), float(c.score))
                                  for c in categories),
                transformation_matrix=(tuple(tuple(float(value) for value in row) for row in matrix)
                                       if matrix is not None else None),
            ))
        return tuple(faces)
