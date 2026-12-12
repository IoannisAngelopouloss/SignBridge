"""Labeled hand-pose dataset types and persistent local storage."""

from __future__ import annotations

import json
import math
import uuid
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from signbridge.core.config import user_data_dir
from signbridge.core.constants import APP_VERSION, LANDMARK_NAMES
from signbridge.data.atomic import atomic_text_file
from signbridge.utils.logger import get_logger
from signbridge.vision.landmarks import FrameData, HandData, Landmark

log = get_logger(__name__)

TRAINING_SCHEMA_VERSION = "1.0"
TRAINING_DATASET_TYPE = "gsl_alphabet"
COORDINATE_SEMANTICS = (
    "normalised [0,1], unmirrored source image; "
    "handedness = subject's own hand"
)
VALID_SOURCES = frozenset({"camera", "screen_capture"})
VALID_HANDEDNESS = frozenset({"Left", "Right"})


def normalize_training_label(label: str) -> str:
    """Return a trimmed, uppercase label."""
    return label.strip().upper()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _finite_number(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field_name} must be finite")
    return number


def _positive_frame_number(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("frame_number must be a positive integer")
    return value


def _non_empty_text(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _hand_to_dict(hand: HandData) -> dict[str, Any]:
    return {
        "handedness": hand.handedness,
        "confidence": round(hand.confidence, 6),
        "landmarks": [
            {
                "index": index,
                "name": LANDMARK_NAMES[index],
                "x": round(landmark.x, 6),
                "y": round(landmark.y, 6),
                "z": round(landmark.z, 6),
            }
            for index, landmark in enumerate(hand.landmarks)
        ],
    }


def _hand_from_dict(data: dict[str, Any]) -> HandData:
    if not isinstance(data, dict):
        raise ValueError("hand data must be an object")
    handedness = _non_empty_text(data.get("handedness"), "handedness")
    if handedness not in VALID_HANDEDNESS:
        raise ValueError(f"unsupported handedness: {handedness}")
    confidence = _finite_number(data.get("confidence"), "confidence")
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence must be between 0 and 1")
    landmark_data = data.get("landmarks")
    if not isinstance(landmark_data, list) or len(landmark_data) != len(LANDMARK_NAMES):
        raise ValueError("each hand must contain exactly 21 landmarks")
    landmarks: list[Landmark] = []
    for expected_index, point in enumerate(landmark_data):
        if not isinstance(point, dict):
            raise ValueError("landmark data must be an object")
        if point.get("index") != expected_index:
            raise ValueError("landmark indices must be consecutive")
        if point.get("name") != LANDMARK_NAMES[expected_index]:
            raise ValueError("landmark names must match their indices")
        landmarks.append(Landmark(
            _finite_number(point.get("x"), "landmark x"),
            _finite_number(point.get("y"), "landmark y"),
            _finite_number(point.get("z"), "landmark z"),
        ))
    return HandData(
        handedness=handedness,
        confidence=confidence,
        landmarks=tuple(landmarks),
    )


@dataclass(frozen=True, slots=True)
class LabeledPose:
    """One labeled snapshot of the hands visible in a source frame."""

    sample_id: str
    label: str
    captured_at: str
    timestamp: float
    frame_number: int
    source: str
    hands: tuple[HandData, ...]
    aspect_ratio: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "label": self.label,
            "captured_at": self.captured_at,
            "timestamp": round(self.timestamp, 6),
            "frame_number": self.frame_number,
            "source": self.source,
            "hands": [_hand_to_dict(hand) for hand in self.hands],
            **({"aspect_ratio": self.aspect_ratio} if self.aspect_ratio is not None else {}),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LabeledPose":
        if not isinstance(data, dict):
            raise ValueError("sample data must be an object")
        sample_id = _non_empty_text(data.get("sample_id"), "sample_id")
        label = _non_empty_text(data.get("label"), "label")
        if normalize_training_label(label) != label:
            raise ValueError("label must already be trimmed and uppercase")
        captured_at = _non_empty_text(data.get("captured_at"), "captured_at")
        timestamp = _finite_number(data.get("timestamp"), "timestamp")
        frame_number = _positive_frame_number(data.get("frame_number"))
        source = _non_empty_text(data.get("source"), "source")
        if source not in VALID_SOURCES:
            raise ValueError(f"unsupported source: {source}")
        hands_data = data.get("hands")
        if not isinstance(hands_data, list) or not 1 <= len(hands_data) <= 2:
            raise ValueError("a sample must contain one or two hands")
        hands = tuple(_hand_from_dict(hand) for hand in hands_data)
        aspect_ratio = None
        if "aspect_ratio" in data:
            aspect_ratio = _finite_number(data["aspect_ratio"], "aspect_ratio")
            if aspect_ratio <= 0:
                raise ValueError("aspect_ratio must be positive")
        return cls(
            sample_id=sample_id,
            label=label,
            captured_at=captured_at,
            timestamp=timestamp,
            frame_number=frame_number,
            source=source,
            hands=hands,
            aspect_ratio=aspect_ratio,
        )


@dataclass(frozen=True, slots=True)
class TrainingDataset:
    """A versioned collection of labeled hand poses."""

    created_at: str = field(default_factory=_now)
    updated_at: str = field(default_factory=_now)
    participant_id: str = field(default_factory=lambda: f"participant-{uuid.uuid4().hex[:12]}")
    samples: tuple[LabeledPose, ...] = ()
    app_version: str = APP_VERSION

    @property
    def sample_count(self) -> int:
        return len(self.samples)

    @property
    def class_counts(self) -> dict[str, int]:
        return dict(sorted(Counter(sample.label for sample in self.samples).items()))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": TRAINING_SCHEMA_VERSION,
            "metadata": {
                "dataset_type": TRAINING_DATASET_TYPE,
                "created_at": self.created_at,
                "updated_at": self.updated_at,
                "app_version": self.app_version,
                "participant_id": self.participant_id,
                "sample_count": self.sample_count,
                "class_counts": self.class_counts,
                "coordinate_semantics": COORDINATE_SEMANTICS,
            },
            "samples": [sample.to_dict() for sample in self.samples],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainingDataset":
        if not isinstance(data, dict):
            raise ValueError("dataset document must be an object")
        if data.get("schema_version") != TRAINING_SCHEMA_VERSION:
            raise ValueError("unsupported training dataset schema")
        metadata = data.get("metadata")
        if not isinstance(metadata, dict):
            raise ValueError("dataset metadata must be an object")
        if metadata.get("dataset_type") != TRAINING_DATASET_TYPE:
            raise ValueError("unsupported training dataset type")
        if metadata.get("coordinate_semantics") != COORDINATE_SEMANTICS:
            raise ValueError("unsupported coordinate semantics")
        samples_data = data.get("samples")
        if not isinstance(samples_data, list):
            raise ValueError("dataset samples must be a list")
        samples = tuple(LabeledPose.from_dict(sample) for sample in samples_data)
        sample_ids = [sample.sample_id for sample in samples]
        if len(sample_ids) != len(set(sample_ids)):
            raise ValueError("sample IDs must be unique")
        dataset = cls(
            created_at=_non_empty_text(metadata.get("created_at"), "created_at"),
            updated_at=_non_empty_text(metadata.get("updated_at"), "updated_at"),
            participant_id=_non_empty_text(metadata.get("participant_id"), "participant_id"),
            app_version=_non_empty_text(metadata.get("app_version"), "app_version"),
            samples=samples,
        )
        if metadata.get("sample_count") != dataset.sample_count:
            raise ValueError("metadata sample_count does not match the samples")
        if metadata.get("class_counts") != dataset.class_counts:
            raise ValueError("metadata class_counts do not match the samples")
        return dataset


class TrainingDatasetStore:
    """Loads, updates, and atomically persists one working training dataset."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or (user_data_dir() / "datasets" / TRAINING_DATASET_TYPE / "dataset.json")
        self._load_error: str | None = None
        self._dataset = self._load()

    @property
    def dataset(self) -> TrainingDataset:
        return self._dataset

    @property
    def sample_count(self) -> int:
        return self._dataset.sample_count

    @property
    def class_counts(self) -> dict[str, int]:
        return self._dataset.class_counts

    @property
    def working_file_exists(self) -> bool:
        return self.path.exists()

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def add(self, label: str, frame: FrameData, source: str) -> LabeledPose:
        normalized = normalize_training_label(label)
        if not normalized:
            raise ValueError("A training label is required")
        if not frame.hands:
            raise ValueError("A training sample requires at least one detected hand")
        if len(frame.hands) > 2:
            raise ValueError("A training sample cannot contain more than two hands")
        if source not in VALID_SOURCES:
            raise ValueError(f"Unsupported training source: {source}")
        if not math.isfinite(frame.timestamp):
            raise ValueError("A training sample requires a finite timestamp")
        frame_number = _positive_frame_number(frame.frame_number)
        sample = LabeledPose(
            sample_id=uuid.uuid4().hex,
            label=normalized,
            captured_at=_now(),
            timestamp=frame.timestamp,
            frame_number=frame_number,
            source=source,
            hands=frame.hands,
            aspect_ratio=frame.aspect_ratio,
        )
        candidate = TrainingDataset(
            created_at=self._dataset.created_at,
            updated_at=_now(),
            participant_id=self._dataset.participant_id,
            samples=(*self._dataset.samples, sample),
            app_version=self._dataset.app_version,
        )
        previous = self._dataset
        self._dataset = candidate
        try:
            self.save()
        except BaseException:
            self._dataset = previous
            raise
        return sample

    def clear(self) -> None:
        self.path.unlink(missing_ok=True)
        self._dataset = TrainingDataset(
            created_at=_now(),
            updated_at=_now(),
            participant_id=self._dataset.participant_id,
            app_version=self._dataset.app_version,
        )
        self._load_error = None

    def save(self) -> None:
        with atomic_text_file(self.path) as fh:
            json.dump(self._dataset.to_dict(), fh, ensure_ascii=False, indent=2)
            fh.write("\n")

    def _load(self) -> TrainingDataset:
        if not self.path.is_file():
            return TrainingDataset()
        try:
            document = json.loads(self.path.read_text(encoding="utf-8"))
            dataset = TrainingDataset.from_dict(document)
        except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
            self._load_error = str(exc)
            log.warning("Ignoring unreadable training dataset %s: %s", self.path, exc)
            return TrainingDataset()
        return dataset
