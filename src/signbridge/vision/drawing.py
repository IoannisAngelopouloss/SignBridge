"""OpenCV overlay drawing for hands, body and face."""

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
from signbridge.vision.landmarks import FrameData, HandData

# The Tasks models use stable indices. Keep only the contours needed in the preview.
POSE_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28),
    (27, 29), (28, 30), (29, 31), (30, 32), (27, 31), (28, 32),
)
FACE_CONTOURS = (
    # Oval
    (10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365,
     379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93,
     234, 127, 162, 21, 54, 103, 67, 109, 10),
    # Eyes and brows
    (263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466, 263),
    (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246, 33),
    (276, 283, 282, 295, 285), (300, 293, 334, 296, 336),
    (46, 53, 52, 65, 55), (70, 63, 105, 66, 107),
    # Outer and inner lips
    (61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0,
     37, 39, 40, 185, 61),
    (78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13,
     82, 81, 80, 191, 78),
    (469, 470, 471, 472, 469), (474, 475, 476, 477, 474),  # irises
)
FACE_CONNECTIONS = tuple(edge for contour in FACE_CONTOURS for edge in zip(contour, contour[1:]))
FACE_CONTOUR_POINTS = tuple(sorted({index for contour in FACE_CONTOURS for index in contour}))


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


def draw_landmarks(frame: np.ndarray, result: FrameData, mirror: bool = False) -> np.ndarray:
    """Draw body and face contours under the existing hand overlay."""
    height, width = frame.shape[:2]

    def pixel(point):
        x = 1.0 - point.x if mirror else point.x
        return round(x * (width - 1)), round(point.y * (height - 1))

    if result.pose:
        color = (125, 225, 85)
        points = {
            index: pixel(point) for index, point in enumerate(result.pose.landmarks)
            if (point.visibility is None or point.visibility >= 0.5)
            and (point.presence is None or point.presence >= 0.5)
        }
        for a, b in POSE_CONNECTIONS:
            if a in points and b in points:
                cv2.line(frame, points[a], points[b], color, 2, cv2.LINE_AA)
        for point in points.values():
            cv2.circle(frame, point, 3, color, -1, cv2.LINE_AA)
    for face in result.faces:
        color = (230, 160, 247)
        points = {index: pixel(face.landmarks[index]) for index in FACE_CONTOUR_POINTS}
        for a, b in FACE_CONNECTIONS:
            cv2.line(frame, points[a], points[b], color, 1, cv2.LINE_AA)
        for point in points.values():
            cv2.circle(frame, point, 1, color, -1, cv2.LINE_AA)
    return draw_hands(frame, result.hands, mirror)
