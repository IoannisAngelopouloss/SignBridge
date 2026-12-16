"""Background thread: capture -> detect -> draw -> signal the GUI.

All heavy work (camera I/O, MediaPipe, drawing) happens here so the GUI thread
only receives finished results through Qt signals.
"""

from __future__ import annotations

import threading
import time
from contextlib import ExitStack

import cv2
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from signbridge.camera.camera_manager import CameraError, CameraManager
from signbridge.camera.screen_capture import (
    ScreenCaptureEnded, ScreenCaptureError, ScreenSource,
)
from signbridge.core.config import AppConfig
from signbridge.core.model_assets import download_model, is_current_model
from signbridge.data.sequence_recorder import SequenceRecorder
from signbridge.utils.logger import get_logger
from signbridge.vision.drawing import draw_landmarks
from signbridge.vision.hand_stabilizer import HandOverlayStabilizer
from signbridge.vision.face_tracker import FaceTracker
from signbridge.vision.hand_tracker import (
    HandTracker,
    ModelNotFoundError,
    model_missing_message,
)
from signbridge.vision.pipeline import TrackingPipeline
from signbridge.vision.pose_tracker import PoseTracker

log = get_logger(__name__)

MAX_CONSECUTIVE_READ_FAILURES = 30  # ~1 s of failed reads => camera lost
STATS_INTERVAL_S = 0.5


class CameraWorker(QThread):
    """Runs the capture/detection loop until interrupted.

    Signals (all delivered to the GUI thread):
        frame_ready(QImage, FrameData): preview frame and its landmarks. A new
            image is sent only after the GUI calls :meth:`frame_consumed`.
        result_ready(FrameData): landmarks for every processed frame, for recording.
        stats_ready(float, int, int): FPS, frame width, frame height.
        camera_started(int, int): actual resolution once capture is live.
        camera_error(str): human-readable fatal error; the thread then exits.
        source_ended(): the shared screen or window closed; the thread then exits.
        models_unavailable(tuple): names of optional trackers without model files.
    """

    frame_ready = Signal(QImage, object)
    result_ready = Signal(object)
    stats_ready = Signal(float, int, int)
    camera_started = Signal(int, int)
    camera_error = Signal(str)
    source_ended = Signal()
    models_unavailable = Signal(object)
    sequence_ended = Signal()

    def __init__(self, config: AppConfig, parent=None, *, screen: ScreenSource | None = None) -> None:
        super().__init__(parent)
        self._config = config
        self._screen = screen
        self.sequence_recorder = SequenceRecorder()
        self.mirror_display = config.mirror_display and screen is None
        self._show_landmark_overlay = threading.Event()
        self.set_landmark_overlay(config.show_landmark_overlay)
        self._stabilize_hand_overlay = threading.Event()
        self.set_hand_overlay_stabilization(config.stabilize_hand_overlay)
        self._ui_ready = threading.Event()
        self._ui_ready.set()

    def frame_consumed(self) -> None:
        """Called by the GUI after it has displayed the last image."""
        self._ui_ready.set()

    def set_landmark_overlay(self, visible: bool) -> None:
        """Enable or disable preview drawing without interrupting capture."""
        if visible:
            self._show_landmark_overlay.set()
        else:
            self._show_landmark_overlay.clear()

    def set_hand_overlay_stabilization(self, enabled: bool) -> None:
        if enabled:
            self._stabilize_hand_overlay.set()
        else:
            self._stabilize_hand_overlay.clear()

    @property
    def config(self) -> AppConfig:
        return self._config

    def stop(self, timeout_ms: int = 5000) -> None:
        """Ask the loop to end and wait for the thread to finish."""
        self.requestInterruption()
        if not self.wait(timeout_ms):
            log.error("Camera thread did not stop within %d ms", timeout_ms)

    def run(self) -> None:  # noqa: D401 - QThread entry point
        cfg = self._config
        try:
            with ExitStack() as resources:
                model_path = cfg.model_path
                if cfg.can_download_model:
                    try:
                        if not is_current_model(model_path):
                            download_model(model_path, cancelled=self.isInterruptionRequested)
                    except (OSError, RuntimeError) as exc:
                        if self.isInterruptionRequested():
                            return
                        raise ModelNotFoundError(
                            f"Could not download the hand model: {exc}\n\n"
                            "Check your internet connection and start capture again to retry."
                        ) from exc
                elif not model_path.is_file():
                    raise ModelNotFoundError(model_missing_message(model_path))
                if self.isInterruptionRequested():
                    return
                source = self._screen or CameraManager(
                    cfg.camera_index, cfg.frame_width, cfg.frame_height
                )
                resources.callback(source.release)
                source.open()
                if self.isInterruptionRequested():
                    return
                hand = resources.enter_context(HandTracker(cfg))
                pose = resources.enter_context(PoseTracker(cfg)) if cfg.pose_model_path.is_file() else None
                face = resources.enter_context(FaceTracker(cfg)) if cfg.face_model_path.is_file() else None
                unavailable = tuple(name for name, tracker in (("Body", pose), ("Face", face))
                                    if tracker is None)
                if unavailable:
                    log.warning("Landmark model missing: %s", ", ".join(unavailable))
                    self.models_unavailable.emit(unavailable)
                width, height = source.resolution
                announced = width > 0 and height > 0
                if announced:
                    self.camera_started.emit(width, height)
                self._loop(source, hand, pose, face, announced)
        except ScreenCaptureEnded:
            self.source_ended.emit()
        except (CameraError, ScreenCaptureError, ModelNotFoundError) as exc:
            log.error("%s", exc)
            self.camera_error.emit(str(exc))
        except Exception as exc:  # last-resort guard: never crash the GUI
            log.exception("Unexpected error in camera worker")
            self.camera_error.emit(f"Unexpected error: {exc}")

    def _loop(self, source: CameraManager | ScreenSource, hand: HandTracker,
              pose: PoseTracker | None, face: FaceTracker | None, announced: bool) -> None:
        start = time.monotonic()
        pipeline = TrackingPipeline(hand, pose, face)
        stabilizer = HandOverlayStabilizer()
        failures = 0
        window_start = start
        window_frames = 0

        while not self.isInterruptionRequested():
            frame = source.read()
            if frame is None:
                failures += 1
                if self._screen is None and failures >= MAX_CONSECUTIVE_READ_FAILURES:
                    raise CameraError("The camera stopped responding (disconnected?).")
                time.sleep(0.03)
                continue
            failures = 0

            if not announced:
                self.camera_started.emit(frame.shape[1], frame.shape[0])
                announced = True

            result = pipeline.process(frame, int((time.monotonic() - start) * 1000), time.time())
            if self.sequence_recorder.add(result, frame):
                self.sequence_ended.emit()
            self.result_ready.emit(result)

            show_overlay = self._show_landmark_overlay.is_set()
            overlay = result
            if show_overlay and self._stabilize_hand_overlay.is_set():
                overlay = stabilizer.update(result)
            else:
                stabilizer.reset()

            if self._ui_ready.is_set():
                self._ui_ready.clear()
                display = cv2.flip(frame, 1) if self.mirror_display else frame
                if show_overlay:
                    draw_landmarks(display, overlay, mirror=self.mirror_display)
                self.frame_ready.emit(self._to_qimage(display), result)

            window_frames += 1
            now = time.monotonic()
            if now - window_start >= STATS_INTERVAL_S:
                fps = window_frames / (now - window_start)
                self.stats_ready.emit(fps, frame.shape[1], frame.shape[0])
                window_start, window_frames = now, 0

    @staticmethod
    def _to_qimage(bgr) -> QImage:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w, _ = rgb.shape
        # .copy() detaches the QImage from the numpy buffer owned by this thread.
        return QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
