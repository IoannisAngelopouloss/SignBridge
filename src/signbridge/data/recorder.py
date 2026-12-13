"""In-memory landmark recorder (no Qt, no video: landmarks only)."""

from __future__ import annotations

from signbridge.data.schemas import SessionMetadata
from signbridge.utils.logger import get_logger
from signbridge.vision.landmarks import FrameData

log = get_logger(__name__)

# Bound the memory used by dense recordings. Hand-only recordings still
# reach the default frame limit long before this many stored points.
MAX_RECORDING_POINTS = 2_000_000


class Recorder:
    """Collects ``FrameData`` between ``start()`` and ``stop()``.

    Recorded frames stay available for export until the next ``start()`` or
    ``clear()``. Use from a single thread (the GUI thread).
    """

    def __init__(self, max_frames: int = 18_000, record_empty_frames: bool = True) -> None:
        self.max_frames = max_frames
        self.record_empty_frames = record_empty_frames
        self._frames: list[FrameData] = []
        self._recording = False
        self._metadata: SessionMetadata | None = None
        self.limit_reached = False
        self.point_limit_reached = False
        self._point_count = 0

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def frame_count(self) -> int:
        return len(self._frames)

    @property
    def metadata(self) -> SessionMetadata | None:
        return self._metadata

    @property
    def frames(self) -> tuple[FrameData, ...]:
        """Snapshot of the recorded frames."""
        return tuple(self._frames)

    def start(self, metadata: SessionMetadata | None = None) -> None:
        """Begin a new recording, discarding any previous one."""
        self._frames = []
        self.limit_reached = False
        self.point_limit_reached = False
        self._point_count = 0
        self._metadata = metadata or SessionMetadata()
        self._recording = True
        log.info("Recording started (session %s)", self._metadata.session_id)

    def add(self, frame: FrameData) -> bool:
        """Store a frame. Returns False when ignored or when recording ended
        because a recording limit was reached."""
        if not self._recording:
            return False
        if not self.record_empty_frames and not (frame.hands or frame.has_extended_landmarks):
            return True
        self._frames.append(frame)
        self._point_count += (
            sum(len(hand.landmarks) for hand in frame.hands)
            + sum(len(face.landmarks) for face in frame.faces)
            + (len(frame.pose.landmarks) + len(frame.pose.world_landmarks) if frame.pose else 0)
        )
        self.point_limit_reached = self._point_count >= MAX_RECORDING_POINTS
        if len(self._frames) >= self.max_frames or self.point_limit_reached:
            self.limit_reached = True
            self.stop()
            return False
        return True

    def stop(self) -> None:
        if self._recording:
            self._recording = False
            log.info("Recording stopped (%d frames)", len(self._frames))

    def clear(self) -> None:
        self.stop()
        self._frames = []
        self._metadata = None
        self.limit_reached = False
        self.point_limit_reached = False
        self._point_count = 0
