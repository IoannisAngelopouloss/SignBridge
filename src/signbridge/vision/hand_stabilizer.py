"""Adaptive hand smoothing for drawing only. Never fill gaps in detections."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from math import isfinite, pi

import numpy as np

from signbridge.core.constants import FINGERTIP_INDICES, NUM_LANDMARKS
from signbridge.vision.landmarks import FrameData, Landmark

MAX_GAP_MS = 100
WATCH_POINTS = (0, *sorted(FINGERTIP_INDICES))
MIN_CUTOFF_HZ = 2.0
SPEED_CUTOFF_HZ = 1.0
SPEED_GAIN = 2.0
MAX_SMOOTH_SPEED = 6.0  # palm widths per second
JUMP_IN_PALM_WIDTHS = 0.5


def _alpha(cutoff: float, dt: float) -> float:
    step = 2 * pi * cutoff * dt
    return step / (1 + step)


@dataclass(slots=True)
class _HandState:
    raw: np.ndarray
    smoothed: np.ndarray
    speed: float = 0.0


class HandOverlayStabilizer:
    """Keep a short history for each unambiguous hand in a single capture."""

    def __init__(self) -> None:
        self._states: dict[str, _HandState] = {}
        self._previous: tuple[str, float, int] | None = None

    def reset(self) -> None:
        self._states.clear()
        self._previous = None

    def update(self, frame: FrameData) -> FrameData:
        aspect = frame.aspect_ratio
        if (frame.capture_id is None or frame.capture_ms is None
                or aspect is None or not isfinite(aspect) or aspect <= 0):
            self.reset()
            return frame

        key = frame.capture_id, aspect
        dt_ms = 0 if self._previous is None else frame.capture_ms - self._previous[2]
        if (self._previous is None or self._previous[:2] != key or not 0 < dt_ms <= MAX_GAP_MS):
            self._states.clear()
        self._previous = (*key, frame.capture_ms)
        dt = dt_ms / 1000

        counts = Counter(hand.handedness for hand in frame.hands)
        points = {
            hand.handedness: np.asarray(hand.landmarks, dtype=float) * (aspect, 1, 1)
            for hand in frame.hands
            if counts[hand.handedness] == 1 and len(hand.landmarks) == NUM_LANDMARKS
        }
        # If both wrist assignments suggest a side swap, avoid blending the hands together.
        if len(points) == 2 and points.keys() == self._states.keys():
            left, right = points
            a, b = points[left][0, :2], points[right][0, :2]
            old_a, old_b = self._states[left].raw[0, :2], self._states[right].raw[0, :2]
            if np.dot(a - b, old_a - old_b) <= 0:
                self._states.clear()

        states = {}
        hands = []
        for hand in frame.hands:
            side = hand.handedness
            raw = points.get(side)
            if raw is None or not np.isfinite(raw).all():
                hands.append(hand)
                continue
            prior = self._states.get(side)
            state = _HandState(raw, raw)
            if prior is not None:
                palm = np.linalg.norm(raw[5, :2] - raw[17, :2])
                movement = float(np.linalg.norm((raw - prior.raw)[WATCH_POINTS, :2], axis=1).max())
                if 0 < palm and movement < min(JUMP_IN_PALM_WIDTHS, MAX_SMOOTH_SPEED * dt) * palm:
                    instant_speed = movement / (dt * palm)
                    speed = prior.speed + _alpha(SPEED_CUTOFF_HZ, dt) * (instant_speed - prior.speed)
                    # The instant estimate keeps the overlay responsive when movement begins.
                    alpha = max(_alpha(MIN_CUTOFF_HZ + SPEED_GAIN * speed, dt),
                                instant_speed / MAX_SMOOTH_SPEED)
                    smoothed = prior.smoothed + alpha * (raw - prior.smoothed)
                    state = _HandState(raw, smoothed, speed)
                    hand = replace(hand, landmarks=tuple(
                        Landmark(float(x), float(y), float(z))
                        for x, y, z in smoothed / (aspect, 1, 1)
                    ))
            states[side] = state
            hands.append(hand)
        self._states = states  # missing and ambiguous hands drop out immediately
        return replace(frame, hands=tuple(hands))
