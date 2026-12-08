"""OpenCV overlay drawing for hand skeletons."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from signbridge.core.constants import (
    BGR_LEFT_HAND,
    BGR_RIGHT_HAND,
    FINGERTIP_INDICES,
    HAND_CONNECTIONS,
    HANDEDNESS_LEFT,
)
from signbridge.vision.landmarks import HandData


def hand_color(handedness: str) -> tuple[int, int, int]:
    """BGR colour for a hand: cyan for Left, amber for Right."""
    return BGR_LEFT_HAND if handedness == HANDEDNESS_LEFT else BGR_RIGHT_HAND


def to_pixels(hand: HandData, width: int, height: int, mirror: bool) -> list[tuple[int, int]]:
    """Convert normalised landmarks to pixel coordinates.

    ``mirror=True`` is for a frame that was flipped horizontally for display
    while the landmarks still refer to the original camera image.
    """
    pts = []
    for lm in hand.landmarks:
        x = (1.0 - lm.x) if mirror else lm.x
        pts.append((int(round(x * (width - 1))), int(round(lm.y * (height - 1)))))
    return pts


def draw_hands(frame: np.ndarray, hands: Sequence[HandData], mirror: bool = False) -> np.ndarray:
    """Draw skeleton, joints and a label for each hand, in place.

    Args:
        frame: BGR image to draw on (modified in place and returned).
        hands: Detected hands.
        mirror: Set when ``frame`` is a horizontally flipped display copy.
    """
    h, w = frame.shape[:2]
    scale = max(1.0, w / 640.0)
    line_w = max(2, int(round(2 * scale)))
    for hand in hands:
        color = hand_color(hand.handedness)
        pts = to_pixels(hand, w, h, mirror)
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], color, line_w, cv2.LINE_AA)
        for i, p in enumerate(pts):
            radius = int(round((6 if i in FINGERTIP_INDICES else 4) * scale))
            cv2.circle(frame, p, radius, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, p, radius, color, max(1, line_w - 1), cv2.LINE_AA)
        label = f"{hand.handedness} {hand.confidence:.0%}"
        wx, wy = pts[0]
        cv2.putText(frame, label, (max(4, wx - 30), min(h - 8, wy + int(34 * scale))),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, color, line_w, cv2.LINE_AA)
    return frame
