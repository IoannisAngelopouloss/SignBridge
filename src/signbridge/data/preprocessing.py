"""Deterministic geometry and motion features derived from a raw sequence."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import combinations
from math import hypot

import numpy as np
from numpy.typing import NDArray

from signbridge.core.constants import FINGERTIP_INDICES
from signbridge.data.sequence import TRACKS, SigningSequence, validate_order
from signbridge.vision.landmarks import FrameData, Landmark, PoseLandmark

FEATURE_VERSION = "1.0"
POSE_SCORE_THRESHOLD = 0.5
TIPS = tuple(combinations(sorted(FINGERTIP_INDICES), 2))
MIN_SCALE = 1e-8
BLENDSHAPE_ORDER = (
    "_neutral", "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft",
    "browOuterUpRight", "cheekPuff", "cheekSquintLeft", "cheekSquintRight", "eyeBlinkLeft",
    "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight",
    "eyeLookOutLeft", "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft",
    "eyeSquintRight", "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft", "jawOpen",
    "jawRight", "mouthClose", "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft",
    "mouthFrownRight", "mouthFunnel", "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthPressLeft", "mouthPressRight", "mouthPucker", "mouthRight", "mouthRollLower",
    "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper", "mouthSmileLeft", "mouthSmileRight",
    "mouthStretchLeft", "mouthStretchRight", "mouthUpperUpLeft", "mouthUpperUpRight",
    "noseSneerLeft", "noseSneerRight",
)

# Subject-relative sides; distances use aspect-corrected XY divided by eye span.
FACE_MEASURES = {
    "left_brow_height": (334, 386), "right_brow_height": (105, 159),
    "inner_brow_width": (107, 336), "left_eyelid_opening": (386, 374),
    "right_eyelid_opening": (159, 145), "inner_lip_opening": (13, 14),
    "mouth_width": (61, 291),
}
Vector = tuple[float, float, float]
XY = tuple[float, float]
Points = tuple[Vector | None, ...]
Array = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class LandmarkFeatures:
    position: Points
    normalized: Points
    displacement: Points
    velocity: Points
    direction: Points


@dataclass(frozen=True, slots=True)
class HandFeatures:
    landmarks: LandmarkFeatures
    palm_forward: Vector | None
    palm_normal: Vector | None
    fingertip_distances: tuple[float | None, ...]
    fingertip_offsets: Points
    configuration_delta: Points


@dataclass(frozen=True, slots=True)
class FaceFeatures:
    landmarks: LandmarkFeatures
    measures: dict[str, float | None]
    measure_delta: dict[str, float | None]
    blendshapes: dict[str, float]
    blendshape_delta: dict[str, float]


@dataclass(frozen=True, slots=True)
class PoseFeatures:
    landmarks: LandmarkFeatures
    shoulder_axis: XY | None
    torso_up: XY | None


@dataclass(frozen=True, slots=True)
class FeatureFrame:
    frame_number: int
    elapsed_ms: int
    linked_tracks: tuple[str, ...]
    left_hand: HandFeatures | None
    right_hand: HandFeatures | None
    pose: PoseFeatures | None
    face: FaceFeatures | None
    right_wrist_from_left: XY | None
    left_wrist_from_shoulders: XY | None
    right_wrist_from_shoulders: XY | None
    left_wrist_from_face: XY | None
    right_wrist_from_face: XY | None


@dataclass(frozen=True, slots=True)
class SequenceQuality:
    frame_count: int
    duration_ms: int
    empty_frames: int
    frames_with_left_hand: int
    frames_with_right_hand: int
    frames_with_pose: int
    frames_with_partial_pose: int
    frames_with_face: int
    frames_with_blendshapes: int
    frames_with_ambiguous_hands: int
    frames_with_multiple_faces: int
    timeline_breaks: int
    track_breaks: dict[str, int]


def _usable(point: PoseLandmark) -> bool:
    return all(score is None or score >= POSE_SCORE_THRESHOLD for score in point[3:])


def _array(points: tuple[Landmark | PoseLandmark, ...], aspect: float) -> Array:
    return np.array([
        (p.x * aspect, p.y, p.z * aspect)
        if not isinstance(p, PoseLandmark) or _usable(p) else (np.nan, np.nan, np.nan)
        for p in points
    ], dtype=np.float64)


def _vector(point: Array) -> Vector | None:
    return (float(point[0]), float(point[1]), float(point[2])) if np.isfinite(point).all() else None


def _points(points: Array) -> Points:
    # Only the current frame is materialized; null points act as an explicit mask.
    return tuple((x, y, z) if valid else None
                 for (x, y, z), valid in zip(points.tolist(), np.isfinite(points).all(axis=1)))


def _unit(vector: Array) -> Array:
    norm = np.linalg.norm(vector, axis=-1, keepdims=True)
    return np.divide(vector, norm, out=np.zeros_like(vector), where=norm > MIN_SCALE)


def _normal(points: Array, origin: Array, span: Array) -> Array:
    scale = np.linalg.norm(span[:2])
    if not np.isfinite(scale) or scale <= MIN_SCALE or not np.isfinite(origin).all():
        return np.full_like(points, np.nan)
    return (points - origin) / scale


def _subject(frame: FrameData) -> tuple[Array | None, ...]:
    aspect = frame.aspect_ratio or 1.0
    sides = tuple([hand for hand in frame.hands if hand.handedness == side] for side in ("Left", "Right"))
    return (
        *(_array(group[0].landmarks, aspect) if len(group) == 1 else None for group in sides),
        _array(frame.pose.landmarks, aspect) if frame.pose else None,
        _array(frame.faces[0].landmarks, aspect) if len(frame.faces) == 1 else None,
    )


def _normalized(index: int, points: Array) -> Array:
    if index < 2:
        return _normal(points, points[0], points[5] - points[17])
    if index == 2:
        return _normal(points, (points[11] + points[12]) / 2, points[11] - points[12])
    return _normal(points, points[1], points[33] - points[263])


def _anchor(index: int, points: Array) -> Array:
    if index == 2:
        shoulders = (points[11] + points[12]) / 2
        return shoulders if np.isfinite(shoulders).all() else points[0]  # nose
    return points[0 if index < 2 else 1]


def _timeline_dt(current: FrameData, previous: FrameData | None, sample_every: int,
                 max_gap_ms: int) -> float | None:
    if (previous is None or previous.capture_ms is None or current.capture_ms is None
            or current.frame_number - previous.frame_number != sample_every
            or current.aspect_ratio != previous.aspect_ratio):
        return None
    ms = current.capture_ms - previous.capture_ms
    return ms / 1_000 if 0 < ms <= max_gap_ms else None


def _link(index: int, before: Array | None, after: Array | None, dt: float | None) -> bool:
    if dt is None or before is None or after is None:
        return False
    delta = _anchor(index, after) - _anchor(index, before)
    # Reject implausible association jumps using image height units.
    # This gate favors splitting questionable tracks over fabricating velocity.
    speed_limit = (4.0, 4.0, 2.0, 1.5)[index]
    return bool(np.isfinite(delta[:2]).all()
                and np.linalg.norm(delta[:2]) <= min(0.35, 0.04 + speed_limit * dt))


def _hands_may_have_swapped(before: tuple[Array | None, ...], after: tuple[Array | None, ...]) -> bool:
    left, right = before[:2]
    new_left, new_right = after[:2]
    if left is None or right is None or new_left is None or new_right is None:
        return False
    a, b, c, d = (item[0, :2] for item in (left, right, new_left, new_right))
    same = np.linalg.norm(a - c) + np.linalg.norm(b - d)
    swapped = np.linalg.norm(a - d) + np.linalg.norm(b - c)
    return bool(swapped + 0.08 < same)


def _landmark_features(points: Array, normalized: Array, old: Array | None,
                       dt: float | None) -> LandmarkFeatures:
    missing = (None,) * len(points)
    if old is None or dt is None:
        return LandmarkFeatures(_points(points), _points(normalized), missing, missing, missing)
    delta = points - old
    # Direction is null for missing or zero-length movements.
    directions = _unit(delta)
    directions[~np.any(directions, axis=1)] = np.nan
    return LandmarkFeatures(_points(points), _points(normalized), _points(delta),
                            _points(delta / dt), _points(directions))


def _hand(points: Array, norm: Array, features: LandmarkFeatures,
          old_norm: Array | None) -> HandFeatures:
    across = points[5] - points[17]
    forward = points[9] - points[0]
    distances = []
    offsets = []
    for a, b in TIPS:
        offset = norm[b] - norm[a]
        offsets.append(offset)
        length = float(np.linalg.norm(offset))
        distances.append(length if np.isfinite(length) else None)
    palm = np.cross(across, forward)
    return HandFeatures(
        features, _vector(_unit(forward)) if np.linalg.norm(forward) > MIN_SCALE else None,
        _vector(_unit(palm)) if np.linalg.norm(palm) > MIN_SCALE else None, tuple(distances),
        _points(np.array(offsets)), _points(norm - old_norm) if old_norm is not None else (None,) * len(points),
    )


def _face_measures(norm: Array) -> dict[str, float | None]:
    result = {}
    for name, (a, b) in FACE_MEASURES.items():
        delta = norm[b, :2] - norm[a, :2]
        distance = hypot(*delta)
        result[name] = distance if np.isfinite(distance) else None
    return result


def _xy(vector: Array) -> XY | None:
    return (float(vector[0]), float(vector[1])) if np.isfinite(vector[:2]).all() else None


def _axis_xy(delta: Array) -> XY | None:
    return _xy(_unit(delta)) if np.linalg.norm(delta) > MIN_SCALE else None


def _relative(point: Array | None, anchor: Array | None) -> XY | None:
    return _xy(point - anchor) if point is not None and anchor is not None else None


def iter_features(sequence: SigningSequence) -> Iterator[FeatureFrame]:
    """Yield fixed slots in capture order, with absent data represented as null."""
    info = sequence.info
    previous = None
    old: tuple[Array | None, ...] = (None,) * len(TRACKS)
    first_ms = sequence.frames[0].capture_ms if sequence.frames else None
    for frame in sequence.frames:
        validate_order(frame, previous, info)
        assert frame.capture_ms is not None and first_ms is not None
        dt = _timeline_dt(frame, previous, info.options.sample_every, info.options.max_gap_ms)
        current = _subject(frame)
        swapped = _hands_may_have_swapped(old, current) if dt is not None else False
        linked = []
        hands: list[HandFeatures | None] = [None, None]
        face = None
        pose = None
        for index, (track, points, prior) in enumerate(zip(TRACKS, current, old)):
            if points is None:
                continue
            if (track in frame.motion_breaks or (index < 2 and swapped)
                    or not _link(index, prior, points, dt)):
                prior = None
            else:
                linked.append(track)
            norm = _normalized(index, points)
            old_norm = _normalized(index, prior) if prior is not None else None
            features = _landmark_features(points, norm, prior, dt)
            if index < 2:
                hands[index] = _hand(points, norm, features, old_norm)
            elif index == 2:
                pose = PoseFeatures(
                    features, _axis_xy(points[11, :2] - points[12, :2]),
                    _axis_xy((points[11, :2] + points[12, :2] - points[23, :2] - points[24, :2]) / 2),
                )
            else:
                measures = _face_measures(norm)
                old_measures = _face_measures(old_norm) if old_norm is not None else {}
                measure_delta = {
                    name: value - old_measures[name]
                    if value is not None and old_measures.get(name) is not None else None
                    for name, value in measures.items()
                }
                blends = {x.name: x.score for x in sorted(frame.faces[0].blendshapes)}
                old_blends = ({x.name: x.score for x in previous.faces[0].blendshapes}
                              if previous is not None and prior is not None else {})
                face = FaceFeatures(features, measures, measure_delta, blends, {
                    name: score - old_blends[name] for name, score in blends.items() if name in old_blends
                })
        left, right, body, head = current
        left_wrist = left[0] if left is not None else None
        right_wrist = right[0] if right is not None else None
        shoulders = (body[11] + body[12]) / 2 if body is not None else None
        nose = head[1] if head is not None else None
        yield FeatureFrame(
            frame.frame_number, frame.capture_ms - first_ms, tuple(linked), hands[0], hands[1],
            pose, face, _relative(right_wrist, left_wrist),
            _relative(left_wrist, shoulders), _relative(right_wrist, shoulders),
            _relative(left_wrist, nose), _relative(right_wrist, nose),
        )
        previous, old = frame, current


def quality(sequence: SigningSequence) -> SequenceQuality:
    """Summarize observation coverage and observed capture interruptions."""
    previous = None
    counts = dict.fromkeys(TRACKS, 0)
    breaks = dict.fromkeys(TRACKS, 0)
    empty = multiple = partial = coefficients = ambiguous = gaps = 0
    info = sequence.info
    if not sequence.frames or len(sequence.frames) != info.frame_count:
        raise ValueError("Sequence frame count does not match the metadata")
    for frame in sequence.frames:
        validate_order(frame, previous, info)
        empty += not (frame.hands or frame.has_extended_landmarks)
        left = sum(hand.handedness == "Left" for hand in frame.hands)
        right = sum(hand.handedness == "Right" for hand in frame.hands)
        counts["left_hand"] += left == 1
        counts["right_hand"] += right == 1
        counts["pose"] += frame.pose is not None
        counts["face"] += bool(frame.faces)
        multiple += len(frame.faces) > 1
        ambiguous += left > 1 or right > 1
        partial += bool(frame.pose and not all(_usable(p) for p in frame.pose.landmarks))
        coefficients += any(face.blendshapes for face in frame.faces)
        for track in frame.motion_breaks:
            breaks[track] += 1
        if previous is not None:
            gaps += _timeline_dt(frame, previous, info.options.sample_every, info.options.max_gap_ms) is None
        previous = frame
    duration = (sequence.frames[-1].capture_ms or 0) - (sequence.frames[0].capture_ms or 0)
    return SequenceQuality(info.frame_count, duration, empty, counts["left_hand"],
                           counts["right_hand"], counts["pose"], partial, counts["face"],
                           coefficients, ambiguous, multiple, gaps, breaks)
