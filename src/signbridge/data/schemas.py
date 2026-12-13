"""Versioned landmark export fields and conversion helpers."""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterator

from signbridge.core.constants import (
    APP_NAME, APP_VERSION, FACE_LANDMARK_NAMES, LANDMARK_NAMES, POSE_LANDMARK_NAMES,
    SCHEMA_VERSION,
)
from signbridge.vision.landmarks import (
    Blendshape, FaceData, FrameData, HandData, Landmark, PoseData, PoseLandmark,
)

COORD_DECIMALS = 6

CSV_COLUMNS: tuple[str, ...] = (
    "timestamp", "frame_number", "modality", "hand_index", "handedness",
    "confidence", "landmark_index", "landmark_name", "x", "y", "z",
)

EXTENDED_CSV_FIELDS = ("entity_index", "visibility", "presence", "value")


def _default_dataset_block() -> dict[str, Any]:
    """Placeholders filled in by the Stage 2 dataset-collection tool."""
    return {
        "participant_id": None,   # anonymous ID, never a real name
        "sign_label": None,
        "video_id": None,
        "consent": None,
        "notes": None,
    }


@dataclass
class SessionMetadata:
    """Describes how and when a recording was made."""

    session_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    app: str = APP_NAME
    app_version: str = APP_VERSION
    schema_version: str = SCHEMA_VERSION
    modalities: list[str] = field(default_factory=lambda: ["hands"])
    source: dict[str, Any] = field(default_factory=dict)
    dataset: dict[str, Any] = field(default_factory=_default_dataset_block)

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "created_at": self.created_at,
            "app": self.app,
            "app_version": self.app_version,
            "schema_version": self.schema_version,
            "modalities": list(self.modalities),
            "source": self.source,
            "dataset": self.dataset,
        }


def hand_to_dict(hand: HandData) -> dict[str, Any]:
    """Serialise one hand with all 21 named landmarks."""
    return {
        "handedness": hand.handedness,
        "confidence": round(hand.confidence, COORD_DECIMALS),
        "landmarks": [
            {
                "index": i,
                "name": LANDMARK_NAMES[i],
                "x": round(lm.x, COORD_DECIMALS),
                "y": round(lm.y, COORD_DECIMALS),
                "z": round(lm.z, COORD_DECIMALS),
            }
            for i, lm in enumerate(hand.landmarks)
        ],
    }


def _round(value: float | None) -> float | None:
    return round(value, COORD_DECIMALS) if value is not None else None


def _point_dict(index: int, name: str, point: Landmark | PoseLandmark) -> dict[str, Any]:
    result = {"index": index, "name": name, "x": _round(point.x),
              "y": _round(point.y), "z": _round(point.z)}
    if isinstance(point, PoseLandmark):
        result.update(visibility=_round(point.visibility), presence=_round(point.presence))
    return result


def _point_list(points, names) -> list[dict[str, Any]]:
    return [_point_dict(i, names[i], point) for i, point in enumerate(points)]


def extended_to_dict(pose: PoseData | None, faces: tuple[FaceData, ...]) -> dict[str, Any]:
    """Serialize optional modalities, omitting those absent in this frame."""
    data: dict[str, Any] = {}
    if pose is not None:
        data["pose"] = {
            "landmarks": _point_list(pose.landmarks, POSE_LANDMARK_NAMES),
            "world_landmarks": _point_list(pose.world_landmarks, POSE_LANDMARK_NAMES),
        }
    if faces:
        data["faces"] = [
            {
                "landmarks": _point_list(face.landmarks, FACE_LANDMARK_NAMES),
                "blendshapes": [{"name": blend.name, "score": _round(blend.score)}
                                for blend in face.blendshapes],
                "transformation_matrix": (
                    [[_round(value) for value in row] for row in face.transformation_matrix]
                    if face.transformation_matrix is not None else None
                ),
            }
            for face in faces
        ]
    return data


def finite_number(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field_name} must be finite")
    return number


def _list(value: Any, field: str) -> list:
    if not isinstance(value, list):
        raise ValueError(f"{field} must be a list")
    return value


def _object(value: Any, field: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be an object")
    return value


def _read_points(data: Any, names: tuple[str, ...], point_type):
    points = _list(data, "landmarks")
    if len(points) != len(names):
        raise ValueError(f"expected {len(names)} landmarks")
    result = []
    for index, (point, name) in enumerate(zip(points, names)):
        point = _object(point, "landmark")
        if point.get("index") != index or point.get("name") != name:
            raise ValueError("landmark indices and names must match the model order")
        xyz = tuple(finite_number(point.get(axis), axis) for axis in ("x", "y", "z"))
        if point_type is PoseLandmark:
            scores = tuple(
                finite_number(point[key], key) if point.get(key) is not None else None
                for key in ("visibility", "presence")
            )
            result.append(PoseLandmark(*xyz, *scores))
        else:
            result.append(Landmark(*xyz))
    return tuple(result)


def extended_from_dict(data: dict[str, Any]) -> tuple[PoseData | None, tuple[FaceData, ...]]:
    """Read optional modalities, including legacy frames with neither key."""
    pose = None
    if data.get("pose") is not None:
        body = _object(data["pose"], "pose")
        world = _list(body.get("world_landmarks", []), "world_landmarks")
        pose = PoseData(
            _read_points(body.get("landmarks"), POSE_LANDMARK_NAMES, PoseLandmark),
            _read_points(world, POSE_LANDMARK_NAMES, PoseLandmark) if world else (),
        )
    faces = []
    for face in _list(data.get("faces", []), "faces"):
        face = _object(face, "face")
        blends = []
        for blend in _list(face.get("blendshapes", []), "blendshapes"):
            blend = _object(blend, "blendshape")
            name = blend.get("name")
            if not isinstance(name, str) or not name:
                raise ValueError("blendshape name must be non-empty text")
            blends.append(Blendshape(name, finite_number(blend.get("score"), "blendshape score")))
        matrix = face.get("transformation_matrix")
        if matrix is not None:
            rows = _list(matrix, "transformation_matrix")
            if len(rows) != 4 or any(len(_list(row, "matrix row")) != 4 for row in rows):
                raise ValueError("face transformation matrix must have 4 rows and 4 columns")
            matrix = tuple(tuple(finite_number(value, "matrix value") for value in row)
                           for row in rows)
        faces.append(FaceData(
            _read_points(face.get("landmarks"), FACE_LANDMARK_NAMES, Landmark),
            tuple(blends), matrix,
        ))
    return pose, tuple(faces)


def frame_to_dict(frame: FrameData) -> dict[str, Any]:
    """Serialise one frame, keeping the legacy hand fields intact."""
    return {
        "timestamp": round(frame.timestamp, 6),
        "frame_number": frame.frame_number,
        "hands": [hand_to_dict(h) for h in frame.hands],
        **extended_to_dict(frame.pose, frame.faces),
    }


def frame_to_csv_rows(frame: FrameData, *, extended: bool | None = None) -> Iterator[list[Any]]:
    """Yield legacy hand rows or extended rows for all recorded values."""
    extended = frame.has_extended_landmarks if extended is None else extended
    prefix = [round(frame.timestamp, 6), frame.frame_number]
    for hand_index, hand in enumerate(frame.hands):
        for i, lm in enumerate(hand.landmarks):
            yield prefix + [
                "hand", hand_index, hand.handedness, _round(hand.confidence),
                i, LANDMARK_NAMES[i], _round(lm.x), _round(lm.y), _round(lm.z),
            ] + ([hand_index, None, None, None] if extended else [])

    if not extended:
        return

    def point_rows(modality, entity, points, names):
        for i, lm in enumerate(points):
            yield prefix + [
                modality, None, None, None, i, names[i], _round(lm.x), _round(lm.y), _round(lm.z),
                entity, _round(getattr(lm, "visibility", None)),
                _round(getattr(lm, "presence", None)), None,
            ]

    if frame.pose is not None:
        yield from point_rows("pose", 0, frame.pose.landmarks, POSE_LANDMARK_NAMES)
        yield from point_rows("pose_world", 0, frame.pose.world_landmarks, POSE_LANDMARK_NAMES)
    for face_index, face in enumerate(frame.faces):
        yield from point_rows("face", face_index, face.landmarks, FACE_LANDMARK_NAMES)
        for i, blend in enumerate(face.blendshapes):
            yield prefix + [
                "face_blendshape", None, None, None, i, blend.name, None, None, None,
                face_index, None, None, _round(blend.score),
            ]
        for row, values in enumerate(face.transformation_matrix or ()):
            for col, value in enumerate(values):
                yield prefix + [
                    "face_transform", None, None, None, row * 4 + col, f"MATRIX_{row}_{col}",
                    None, None, None, face_index, None, None, _round(value),
                ]
