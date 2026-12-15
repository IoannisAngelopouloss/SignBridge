"""Versioned signing-sequence types and raw frame validation."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from signbridge.core.constants import APP_VERSION, MAX_FACES
from signbridge.data.schemas import extended_from_dict, extended_to_dict, finite_number, hand_from_dict, hand_to_dict
from signbridge.vision.landmarks import FrameData

SCHEMA_VERSION = "1.0"
DATASET_TYPE = "gsl_signing_sequences"
LANGUAGE = "gss"  # ISO 639-3: Greek Sign Language
MAX_SAMPLE_STRIDE = 30
MAX_GAP_MS = 300
MAX_SEQUENCE_FRAMES = 18_000
MAX_SEQUENCE_POINTS = 2_000_000
MAX_IMAGE_BYTES = 64 * 1024 * 1024
MAX_JPEG_BYTES = 8 * 1024 * 1024
TRACKS = ("left_hand", "right_hand", "pose", "face")
_ID = re.compile(r"[0-9a-f]{32}")
_SHA256 = re.compile(r"[0-9a-f]{64}")

MetadataValue = str | int | float | bool | None


def identifier(value: Any) -> str:
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError("Invalid sequence or capture identifier")
    return value


def integer(value: Any, name: str, minimum: int, maximum: int | None = None) -> int:
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"Invalid {name}: {value!r}")
    return value


def label_text(value: Any) -> str:
    if not isinstance(value, str) or not value.strip() or len(value.strip()) > 120:
        raise ValueError("Enter a sign label of 1–120 characters")
    if any(ord(char) < 32 for char in value.strip()):
        raise ValueError("The sign label cannot contain control characters")
    return value.strip()


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True, slots=True)
class RecordingOptions:
    label: str
    source: str
    sample_every: int = 1
    max_gap_ms: int = MAX_GAP_MS
    keep_images: bool = False
    max_frames: int = MAX_SEQUENCE_FRAMES
    source_details: dict[str, MetadataValue] = field(default_factory=dict)

    def validate(self) -> None:
        label_text(self.label)
        if self.source not in ("camera", "screen_capture"):
            raise ValueError("Unknown capture source")
        integer(self.sample_every, "sample_every", 1, MAX_SAMPLE_STRIDE)
        integer(self.max_gap_ms, "max_gap_ms", 1, 60_000)
        integer(self.max_frames, "max_frames", 1, MAX_SEQUENCE_FRAMES)
        if type(self.keep_images) is not bool:
            raise ValueError("keep_images must be a boolean")
        if not isinstance(self.source_details, dict):
            raise ValueError("source_details must be an object")
        for key, value in self.source_details.items():
            if not isinstance(key, str) or type(value) not in (str, int, float, bool, type(None)):
                raise ValueError("source_details must contain named scalar values")
            if type(value) is float:
                finite_number(value, key)


@dataclass(frozen=True, slots=True)
class SequenceInfo:
    sequence_id: str
    capture_id: str
    created_at: str
    options: RecordingOptions
    frame_count: int
    app_version: str = APP_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION, "dataset_type": DATASET_TYPE,
            "sequence_id": self.sequence_id, "capture_id": self.capture_id,
            "created_at": self.created_at, "app_version": self.app_version,
            "language": LANGUAGE, "label": self.options.label,
            "source": self.options.source, "source_details": self.options.source_details,
            "sample_every": self.options.sample_every, "max_gap_ms": self.options.max_gap_ms,
            "max_frames": self.options.max_frames, "keep_images": self.options.keep_images,
            "frame_count": self.frame_count,
        }

    @classmethod
    def from_dict(cls, data: Any) -> SequenceInfo:
        if not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Unsupported sequence schema version")
        if data.get("dataset_type") != DATASET_TYPE or data.get("language") != LANGUAGE:
            raise ValueError("Unsupported sequence dataset type or language")
        created_at = data.get("created_at")
        app_version = data.get("app_version")
        if not isinstance(created_at, str) or datetime.fromisoformat(created_at).utcoffset() is None:
            raise ValueError("created_at must be a date and time with a UTC offset")
        if not isinstance(app_version, str) or not app_version.strip():
            raise ValueError("Missing sequence app version")
        options = RecordingOptions(
            label_text(data.get("label")), data.get("source"), data.get("sample_every"),
            data.get("max_gap_ms"), data.get("keep_images"), data.get("max_frames"),
            data.get("source_details"),
        )
        options.validate()
        return cls(
            identifier(data.get("sequence_id")), identifier(data.get("capture_id")), created_at,
            options, integer(data.get("frame_count"), "frame_count", 1, options.max_frames),
            app_version,
        )


@dataclass(frozen=True, slots=True)
class SigningSequence:
    info: SequenceInfo
    frames: tuple[FrameData, ...]


@dataclass(frozen=True, slots=True)
class CapturedSequence:
    sequence: SigningSequence
    images: tuple[bytes, ...] = ()


def new_info(options: RecordingOptions, capture_id: str, count: int, created_at: str) -> SequenceInfo:
    return SequenceInfo(uuid4().hex, capture_id, created_at, options, count)


def point_count(frame: FrameData) -> int:
    return (sum(len(hand.landmarks) for hand in frame.hands)
            + sum(len(face.landmarks) for face in frame.faces)
            + (len(frame.pose.landmarks) + len(frame.pose.world_landmarks) if frame.pose else 0))


def raw_frame_to_dict(frame: FrameData, image_sha256: str | None) -> dict[str, Any]:
    return {
        "frame_number": frame.frame_number, "timestamp": frame.timestamp,
        "capture_ms": frame.capture_ms, "aspect_ratio": frame.aspect_ratio,
        "motion_breaks": list(frame.motion_breaks),
        "hands": [hand_to_dict(hand, decimals=None) for hand in frame.hands],
        **extended_to_dict(frame.pose, frame.faces, decimals=None),
        **({"image_sha256": image_sha256} if image_sha256 is not None else {}),
    }


def raw_frame_from_dict(data: Any, info: SequenceInfo) -> tuple[FrameData, str | None]:
    if not isinstance(data, dict):
        raise ValueError("Sequence frame must be an object")
    hands_data = data.get("hands")
    if not isinstance(hands_data, list) or len(hands_data) > 2:
        raise ValueError("Expected zero to two hands")
    hands = tuple(hand_from_dict(hand) for hand in hands_data)
    faces_data = data.get("faces", [])
    if not isinstance(faces_data, list) or len(faces_data) > MAX_FACES:
        raise ValueError(f"Expected zero to {MAX_FACES} faces")
    pose, faces = extended_from_dict(data)
    if pose and any(score is not None and not 0 <= score <= 1
                    for point in (*pose.landmarks, *pose.world_landmarks) for score in point[3:]):
        raise ValueError("Pose visibility and presence must be between 0 and 1")
    for face in faces:
        if len({blend.name for blend in face.blendshapes}) != len(face.blendshapes):
            raise ValueError("Duplicate blendshape name")
        if any(not 0 <= blend.score <= 1 for blend in face.blendshapes):
            raise ValueError("Blendshape score must be between 0 and 1")
    aspect_ratio = finite_number(data.get("aspect_ratio"), "aspect_ratio")
    if aspect_ratio <= 0:
        raise ValueError("aspect_ratio must be positive")
    checksum = data.get("image_sha256")
    if info.options.keep_images:
        if not isinstance(checksum, str) or not _SHA256.fullmatch(checksum):
            raise ValueError("Missing or invalid frame image checksum")
    elif checksum is not None:
        raise ValueError("Unexpected frame image reference")
    breaks = data.get("motion_breaks")
    if not isinstance(breaks, list) or breaks != [name for name in TRACKS if name in breaks]:
        raise ValueError("Invalid motion_breaks")
    return FrameData(
        finite_number(data.get("timestamp"), "timestamp"),
        integer(data.get("frame_number"), "frame_number", 1), hands, aspect_ratio, pose, faces,
        info.capture_id, integer(data.get("capture_ms"), "capture_ms", 0), tuple(breaks),
    ), checksum


def validate_order(current: FrameData, previous: FrameData | None, info: SequenceInfo) -> None:
    if current.capture_id != info.capture_id or current.capture_ms is None:
        raise ValueError("All frames must belong to one timed capture")
    if previous is not None and (
        current.frame_number <= previous.frame_number
        or (current.frame_number - previous.frame_number) % info.options.sample_every
        or previous.capture_ms is None or current.capture_ms <= previous.capture_ms
    ):
        raise ValueError("Frames must follow the configured sampling order and increasing capture time")
