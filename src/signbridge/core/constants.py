"""Application-wide constants: branding, landmark topology and colours."""

from __future__ import annotations

from signbridge import __version__

APP_NAME = "SignBridge"
APP_VERSION = __version__

# Version of the exported data format. Bump when the JSON/CSV layout changes.
SCHEMA_VERSION = "1.0"
MULTIMODAL_SCHEMA_VERSION = "1.1"

# MediaPipe hand model: 21 landmarks per hand, in this exact order.
LANDMARK_NAMES: tuple[str, ...] = (
    "WRIST",
    "THUMB_CMC", "THUMB_MCP", "THUMB_IP", "THUMB_TIP",
    "INDEX_MCP", "INDEX_PIP", "INDEX_DIP", "INDEX_TIP",
    "MIDDLE_MCP", "MIDDLE_PIP", "MIDDLE_DIP", "MIDDLE_TIP",
    "RING_MCP", "RING_PIP", "RING_DIP", "RING_TIP",
    "PINKY_MCP", "PINKY_PIP", "PINKY_DIP", "PINKY_TIP",
)
NUM_LANDMARKS = len(LANDMARK_NAMES)  # 21

FINGERTIP_INDICES: frozenset[int] = frozenset({4, 8, 12, 16, 20})

# Skeleton edges (21 connections) used when drawing a hand.
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),            # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),            # index
    (5, 9), (9, 10), (10, 11), (11, 12),       # middle
    (9, 13), (13, 14), (14, 15), (15, 16),     # ring
    (13, 17), (17, 18), (18, 19), (19, 20),    # pinky
    (0, 17),                                   # palm edge
)

HANDEDNESS_LEFT = "Left"
HANDEDNESS_RIGHT = "Right"

# Brand palette (hex strings for Qt).
COLOR_NAVY = "#0B1220"
COLOR_BLUE = "#2563EB"
COLOR_CYAN = "#22D3EE"
COLOR_AMBER = "#F59E0B"

# Hand overlay colours in OpenCV BGR order. Cyan vs. amber stay distinguishable
# on a live video background, unlike the brand blue.
BGR_LEFT_HAND = (238, 211, 34)   # #22D3EE
BGR_RIGHT_HAND = (11, 158, 245)  # #F59E0B

# MediaPipe pose indices are anatomical; face mesh vertices use stable indices.
POSE_LANDMARK_NAMES = (
    "NOSE", "LEFT_EYE_INNER", "LEFT_EYE", "LEFT_EYE_OUTER",
    "RIGHT_EYE_INNER", "RIGHT_EYE", "RIGHT_EYE_OUTER", "LEFT_EAR", "RIGHT_EAR",
    "MOUTH_LEFT", "MOUTH_RIGHT", "LEFT_SHOULDER", "RIGHT_SHOULDER",
    "LEFT_ELBOW", "RIGHT_ELBOW", "LEFT_WRIST", "RIGHT_WRIST",
    "LEFT_PINKY", "RIGHT_PINKY", "LEFT_INDEX", "RIGHT_INDEX",
    "LEFT_THUMB", "RIGHT_THUMB", "LEFT_HIP", "RIGHT_HIP", "LEFT_KNEE", "RIGHT_KNEE",
    "LEFT_ANKLE", "RIGHT_ANKLE", "LEFT_HEEL", "RIGHT_HEEL",
    "LEFT_FOOT_INDEX", "RIGHT_FOOT_INDEX",
)
FACE_LANDMARK_NAMES = tuple(f"FACE_{index:03d}" for index in range(478))
MAX_FACES = 4
