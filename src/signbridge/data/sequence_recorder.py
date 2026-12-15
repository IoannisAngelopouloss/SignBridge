"""Bounded capture tapped before preview rendering, independent of Qt."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from threading import Lock

import cv2
import numpy as np

from signbridge.data.sequence import (
    MAX_IMAGE_BYTES, MAX_JPEG_BYTES, MAX_SEQUENCE_POINTS, TRACKS, CapturedSequence, RecordingOptions,
    SigningSequence, label_text, new_info, now, point_count,
)
from signbridge.vision.landmarks import FrameData


@dataclass(slots=True)
class _Active:
    options: RecordingOptions
    created_at: str = field(default_factory=now)
    frames: list[FrameData] = field(default_factory=list)
    images: list[bytes] = field(default_factory=list)
    points: int = 0
    image_bytes: int = 0
    stop_reason: str = ""
    previous: FrameData | None = None
    breaks: set[str] = field(default_factory=set)


class SequenceRecorder:
    """The camera thread adds frames; the UI starts and detaches recordings.

    Slow image encoding takes place outside the lock. A frame still being
    encoded when recording stops is excluded from that recording.
    """

    def __init__(self) -> None:
        self._active: _Active | None = None
        self._lock = Lock()

    def start(self, options: RecordingOptions) -> None:
        options.validate()
        with self._lock:
            if self._active is not None:
                raise ValueError("A sequence is already recording")
            self._active = _Active(replace(options, label=label_text(options.label),
                                           source_details=dict(options.source_details)))

    def progress(self) -> tuple[int, str]:
        with self._lock:
            active = self._active
            return (len(active.frames), active.stop_reason) if active else (0, "")

    def add(self, frame: FrameData, bgr: np.ndarray) -> bool:
        """Return True once when a limit or encoding error ends collection."""
        with self._lock:
            active = self._active
            if active is None or active.stop_reason:
                return False
            if frame.capture_id is None or frame.capture_ms is None:
                active.stop_reason = "Source did not provide a capture timestamp."
                return True
            previous = active.previous
            if previous is not None:
                if (frame.capture_id != previous.capture_id or frame.frame_number <= previous.frame_number
                        or previous.capture_ms is None or frame.capture_ms <= previous.capture_ms):
                    active.stop_reason = "The source changed or returned a frame out of order."
                    return True
                if (frame.frame_number != previous.frame_number + 1
                        or frame.capture_ms - previous.capture_ms > active.options.max_gap_ms
                        or frame.aspect_ratio != previous.aspect_ratio):
                    active.breaks.update(TRACKS)
            active.previous = frame
            if active.frames and (frame.frame_number - active.frames[0].frame_number) % active.options.sample_every:
                for track, side in (("left_hand", "Left"), ("right_hand", "Right")):
                    if sum(hand.handedness == side for hand in frame.hands) != 1:
                        active.breaks.add(track)
                if frame.pose is None:
                    active.breaks.add("pose")
                if len(frame.faces) != 1:
                    active.breaks.add("face")
                return False
            points = point_count(frame)
            if active.points + points > MAX_SEQUENCE_POINTS:
                active.stop_reason = "Landmark limit reached."
                return True

        image = None
        error = ""
        if active.options.keep_images:
            try:
                ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
                if ok:
                    image = encoded.tobytes()
                else:
                    error = "Could not encode the captured image."
            except cv2.error:
                error = "Could not encode the captured image."

        with self._lock:
            if self._active is not active:
                return False
            if error:
                active.stop_reason = error
            elif image is not None and (len(image) > MAX_JPEG_BYTES
                                        or active.image_bytes + len(image) > MAX_IMAGE_BYTES):
                active.stop_reason = "Image storage limit reached."
            else:
                active.frames.append(replace(frame, motion_breaks=tuple(
                    track for track in TRACKS if track in active.breaks
                )))
                active.breaks.clear()
                active.points += points
                if image is not None:
                    active.images.append(image)
                    active.image_bytes += len(image)
                if len(active.frames) >= active.options.max_frames:
                    active.stop_reason = "Frame limit reached."
            return bool(active.stop_reason)

    def stop(self) -> CapturedSequence | None:
        with self._lock:
            active, self._active = self._active, None
        if active is None or not active.frames:
            return None
        capture_id = active.frames[0].capture_id
        assert capture_id is not None
        info = new_info(active.options, capture_id, len(active.frames), active.created_at)
        return CapturedSequence(SigningSequence(info, tuple(active.frames)), tuple(active.images))
