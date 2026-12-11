"""Screen and window capture for Windows, macOS and Linux using Qt Multimedia."""

from __future__ import annotations

import ctypes
import sys
import threading
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from PySide6.QtCore import QObject, QThread, Signal
from PySide6.QtGui import QGuiApplication, QImage, QScreen
from PySide6.QtMultimedia import (
    QCapturableWindow, QMediaCaptureSession, QScreenCapture, QVideoFrame,
    QVideoSink, QWindowCapture,
)

from signbridge.utils.logger import get_logger

log = get_logger(__name__)

MACOS_CORE_GRAPHICS = (
    "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics"
)

SCREEN_RECORDING_REQUIRED = (
    "macOS has not granted Screen Recording permission. Open System Settings → "
    "Privacy & Security → Screen Recording, turn SignBridge on, then restart "
    "SignBridge and try again."
)


class ScreenSource(Protocol):
    resolution: tuple[int, int]

    def open(self) -> None: ...

    def read(self) -> np.ndarray | None: ...

    def release(self) -> None: ...


class ScreenCaptureEnded(Exception):
    pass


class ScreenCaptureError(RuntimeError):
    pass


@dataclass(frozen=True)
class CaptureTarget:
    kind: str
    label: str
    screen: QScreen | None = None
    window: QCapturableWindow | None = None


def screen_capture_supported() -> bool:
    return sys.platform in ("win32", "darwin", "linux")


def system_picker_required() -> bool:
    return sys.platform == "linux" and QGuiApplication.platformName().startswith("wayland")


def macos_screen_recording_granted() -> bool:
    """Whether macOS allows this app to capture screen content.

    Screen and window capture on macOS go through ScreenCaptureKit, which needs
    the Screen Recording permission. Returns True on other platforms and when
    the check cannot be performed, so it is only used to explain failures.
    """
    if sys.platform != "darwin":
        return True
    try:
        core_graphics = ctypes.cdll.LoadLibrary(MACOS_CORE_GRAPHICS)
        preflight = core_graphics.CGPreflightScreenCaptureAccess
        preflight.restype = ctypes.c_bool
        return bool(preflight())
    except Exception:
        log.debug("Could not query Screen Recording permission", exc_info=True)
        return True


def list_capture_targets() -> list[CaptureTarget]:
    targets: list[CaptureTarget] = []
    primary = QGuiApplication.primaryScreen()
    for index, screen in enumerate(QGuiApplication.screens(), 1):
        size = screen.geometry().size()
        primary_mark = " (Primary)" if screen is primary else ""
        targets.append(CaptureTarget(
            kind="screen",
            label=f"Display {index} — {size.width()}×{size.height()}{primary_mark}",
            screen=screen,
        ))
    try:
        windows = QWindowCapture.capturableWindows()
    except Exception:
        log.warning("Could not list capturable windows", exc_info=True)
        windows = []
    for window in windows:
        if not window.isValid():
            continue
        label = window.description().strip() or "Untitled window"
        targets.append(CaptureTarget(kind="window", label=label, window=window))
    return targets


class ScreenCapture(QObject):
    _stop_requested = Signal()

    def __init__(self, target: CaptureTarget | None = None,
                 parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.target = target
        self._screen_capture: QScreenCapture | None = None
        self._window_capture: QWindowCapture | None = None
        if target is not None and target.kind == "window":
            if target.window is None or not target.window.isValid():
                raise ScreenCaptureError("The selected window is no longer available.")
            window_capture = QWindowCapture(self)
            self._window_capture = window_capture
            capture: QScreenCapture | QWindowCapture = window_capture
        else:
            screen_capture = QScreenCapture(self)
            if target is not None and target.screen is not None:
                screen_capture.setScreen(target.screen)
            self._screen_capture = screen_capture
            capture = screen_capture
        self._session = QMediaCaptureSession(self)
        self._sink = QVideoSink(self)
        if self._window_capture is not None:
            self._session.setWindowCapture(self._window_capture)
            self._window_capture.setWindow(target.window)
        else:
            self._session.setScreenCapture(self._screen_capture)
        self._session.setVideoSink(self._sink)
        self._sink.videoFrameChanged.connect(self._on_frame)
        capture.errorOccurred.connect(self._on_error)
        capture.activeChanged.connect(self._on_active_changed)
        self._stop_requested.connect(self._stop)
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._fresh = False
        self._error: str | None = None
        self._ended = threading.Event()
        self._active = False
        self._started = False
        self._stopped = False
        self.resolution = (0, 0)

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        self._capture().start()

    def open(self) -> None:
        if not self._started:
            raise ScreenCaptureError("Screen capture was not started.")

    def read(self) -> np.ndarray | None:
        with self._lock:
            if self._error is not None:
                raise ScreenCaptureError(self._error)
            if self._ended.is_set():
                raise ScreenCaptureEnded
            if not self._fresh:
                return None
            self._fresh = False
            return self._frame

    def release(self) -> None:
        if QThread.currentThread() == self.thread():
            self._stop()
        else:
            self._stop_requested.emit()

    def _capture(self) -> QScreenCapture | QWindowCapture:
        return self._window_capture or self._screen_capture

    def _stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        self._capture().stop()

    def _on_frame(self, frame: QVideoFrame) -> None:
        if self._stopped:
            return
        image = frame.toImage()
        if image.isNull():
            return
        if image.format() != QImage.Format.Format_BGR888:
            image = image.convertToFormat(QImage.Format.Format_BGR888)
        width, height = image.width(), image.height()
        if width <= 0 or height <= 0:
            return
        stride = image.bytesPerLine()
        pixels = np.frombuffer(image.constBits(), dtype=np.uint8, count=image.sizeInBytes())
        bgr = pixels.reshape(height, stride)[:, :width * 3].reshape(height, width, 3).copy()
        with self._lock:
            self._frame = bgr
            self._fresh = True
            self.resolution = (width, height)

    def _on_error(self, error: object, message: str) -> None:
        if self._stopped:
            return
        detail = message.strip() or "Screen capture failed."
        if sys.platform == "darwin" and not macos_screen_recording_granted():
            log.error("Screen capture denied by macOS: %s", detail)
            with self._lock:
                self._error = SCREEN_RECORDING_REQUIRED
            return
        if self._window_capture is not None and error in (
                QWindowCapture.Error.CaptureFailed, QWindowCapture.Error.NotFound):
            log.info("Window capture ended: %s", detail)
            self._ended.set()
            return
        log.error("Screen capture error %s: %s", error, detail)
        with self._lock:
            self._error = detail

    def _on_active_changed(self, active: bool) -> None:
        if active:
            self._active = True
        elif self._active and not self._stopped:
            self._ended.set()
