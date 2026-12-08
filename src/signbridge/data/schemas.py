"""Export data format (schema version 1.0) and conversion helpers.

The format is designed to grow: new modalities (pose, face) become extra keys
on each frame / extra ``modality`` values in the CSV, and dataset information
lives in ``metadata.dataset``. Existing readers keep working.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterator

from signbridge.core.constants import APP_NAME, APP_VERSION, LANDMARK_NAMES, SCHEMA_VERSION
from signbridge.vision.landmarks import FrameData, HandData

COORD_DECIMALS = 6

CSV_COLUMNS: tuple[str, ...] = (
    "timestamp", "frame_number", "modality", "hand_index", "handedness",
    "confidence", "landmark_index", "landmark_name", "x", "y", "z",
)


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


def frame_to_dict(frame: FrameData) -> dict[str, Any]:
    """Serialise one frame (matches the project's documented JSON example)."""
    return {
        "timestamp": round(frame.timestamp, 6),
        "frame_number": frame.frame_number,
        "hands": [hand_to_dict(h) for h in frame.hands],
    }


def frame_to_csv_rows(frame: FrameData) -> Iterator[list[Any]]:
    """Yield one flat CSV row per landmark, ordered as ``CSV_COLUMNS``."""
    for hand_index, hand in enumerate(frame.hands):
        for i, lm in enumerate(hand.landmarks):
            yield [
                round(frame.timestamp, 6), frame.frame_number, "hand", hand_index,
                hand.handedness, round(hand.confidence, COORD_DECIMALS),
                i, LANDMARK_NAMES[i],
                round(lm.x, COORD_DECIMALS), round(lm.y, COORD_DECIMALS),
                round(lm.z, COORD_DECIMALS),
            ]
