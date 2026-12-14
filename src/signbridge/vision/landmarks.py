"""Immutable, Qt-free data types describing detection results.

These are the single contract between the vision, camera, data and UI layers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple


class Landmark(NamedTuple):
    """One normalised landmark. x/y in [0, 1] of the camera frame; z is depth
    relative to the model’s origin (smaller = closer to the camera)."""

    x: float
    y: float
    z: float


@dataclass(frozen=True, slots=True)
class HandData:
    """A detected hand: its label, confidence and 21 landmarks."""

    handedness: str  # "Left" or "Right" (the subject's own hand)
    confidence: float  # handedness classification score, 0..1
    landmarks: tuple[Landmark, ...]


class PoseLandmark(NamedTuple):
    """XYZ plus the landmark-level scores, when MediaPipe provides them."""

    x: float
    y: float
    z: float
    visibility: float | None = None
    presence: float | None = None


@dataclass(frozen=True, slots=True)
class PoseData:
    """One body, with optional world coordinates in meters."""

    landmarks: tuple[PoseLandmark, ...]
    world_landmarks: tuple[PoseLandmark, ...] = ()


class Blendshape(NamedTuple):
    name: str
    score: float


@dataclass(frozen=True, slots=True)
class FaceData:
    """One face; optional scores and matrix refer to this face only."""

    landmarks: tuple[Landmark, ...]
    blendshapes: tuple[Blendshape, ...] = ()
    transformation_matrix: tuple[tuple[float, ...], ...] | None = None


@dataclass(frozen=True, slots=True)
class FrameData:
    """Everything detected in one camera frame."""

    timestamp: float  # Unix time (seconds) when the frame was processed
    frame_number: int  # 1-based counter since the camera was started
    hands: tuple[HandData, ...]
    aspect_ratio: float | None = None
    pose: PoseData | None = None
    faces: tuple[FaceData, ...] = ()
    capture_id: str | None = None
    capture_ms: int | None = None  # monotonic milliseconds since capture started
    motion_breaks: tuple[str, ...] = ()  # discontinuities observed between retained frames

    @property
    def has_extended_landmarks(self) -> bool:
        return self.pose is not None or bool(self.faces)

    def hand(self, handedness: str) -> HandData | None:
        """Return the first hand with the given label, if any."""
        return next((h for h in self.hands if h.handedness == handedness), None)
