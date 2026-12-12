"""Immutable, Qt-free data types describing detection results.

These are the single contract between the vision, camera, data and UI layers.
Future stages add sibling types (``PoseData``, ``FaceData``) to ``FrameData``
without changing the existing fields.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple


class Landmark(NamedTuple):
    """One normalised landmark. x/y in [0, 1] of the camera frame; z is depth
    relative to the wrist (smaller = closer to the camera)."""

    x: float
    y: float
    z: float


@dataclass(frozen=True, slots=True)
class HandData:
    """A detected hand: its label, confidence and 21 landmarks."""

    handedness: str  # "Left" or "Right" (the subject's own hand)
    confidence: float  # handedness classification score, 0..1
    landmarks: tuple[Landmark, ...]


@dataclass(frozen=True, slots=True)
class FrameData:
    """Everything detected in one camera frame."""

    timestamp: float  # Unix time (seconds) when the frame was processed
    frame_number: int  # 1-based counter since the camera was started
    hands: tuple[HandData, ...]
    aspect_ratio: float | None = None

    def hand(self, handedness: str) -> HandData | None:
        """Return the first hand with the given label, if any."""
        return next((h for h in self.hands if h.handedness == handedness), None)
