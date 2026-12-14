"""Synchronize MediaPipe Tasks detectors around one unmirrored source frame."""

from __future__ import annotations

import uuid

import numpy as np

from signbridge.vision.landmarks import FaceData, FrameData, HandData, PoseData
from signbridge.vision.video_tracker import VideoTracker, video_image


class TrackingPipeline:
    """Run initialized detectors for one capture; the caller owns their lifecycle."""

    def __init__(
        self, hand: VideoTracker[tuple[HandData, ...]], pose: VideoTracker[PoseData | None] | None,
        face: VideoTracker[tuple[FaceData, ...]] | None,
    ) -> None:
        self.hand = hand
        self.pose = pose
        self.face = face
        self.capture_id = uuid.uuid4().hex
        self._number = 0
        self._last_ms = -1

    def process(self, bgr: np.ndarray, capture_ms: int, timestamp: float) -> FrameData:
        # MediaPipe VIDEO requires strictly increasing integer timestamps.
        capture_ms = max(self._last_ms + 1, capture_ms)
        image = video_image(bgr)
        hands = self.hand.detect_image(image, capture_ms)
        pose = self.pose.detect_image(image, capture_ms) if self.pose else None
        faces = self.face.detect_image(image, capture_ms) if self.face else ()
        self._number += 1
        self._last_ms = capture_ms
        height, width = bgr.shape[:2]
        return FrameData(timestamp, self._number, hands, width / height, pose, faces,
                         self.capture_id, capture_ms)
