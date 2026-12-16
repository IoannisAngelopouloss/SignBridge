"""User-configurable settings, with validation and JSON persistence."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from signbridge.core.constants import MAX_FACES
from signbridge.utils.logger import get_logger

log = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "assets" / "models" / "hand_landmarker.task"
POSE_MODEL_NAME = "pose_landmarker_lite.task"
FACE_MODEL_NAME = "face_landmarker.task"
IS_PACKAGED = getattr(sys, "frozen", False)


def user_config_dir() -> Path:
    """Return the per-user directory where settings are stored."""
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return base / "SignBridge"


def user_data_dir() -> Path:
    if sys.platform in {"win32", "darwin"}:
        return user_config_dir()
    return Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "SignBridge"


DEFAULT_EXPORT_DIR = (
    user_data_dir() / "exports" if IS_PACKAGED else PROJECT_ROOT / "datasets" / "exports"
)


@dataclass
class AppConfig:
    """Saved settings for capture, detection, recording, and the preview."""

    camera_index: int = 0
    max_hands: int = 2
    min_detection_confidence: float = 0.5
    min_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    frame_width: int = 1280
    frame_height: int = 720
    mirror_display: bool = True
    # Safety cap so a forgotten recording cannot exhaust memory (~10 min @ 30 FPS).
    max_recording_frames: int = 18_000
    record_empty_frames: bool = True

    max_faces: int = 1
    min_pose_detection_confidence: float = 0.5
    min_face_detection_confidence: float = 0.5
    show_landmark_overlay: bool = True
    stabilize_hand_overlay: bool = False

    @staticmethod
    def _model_path(filename: str, override_key: str) -> Path:
        override = os.environ.get(override_key)
        if override:
            return Path(override)
        if IS_PACKAGED:
            bundled = Path(sys._MEIPASS) / "assets" / "models" / filename
            if bundled.is_file():
                return bundled
            return user_data_dir() / "models" / filename
        return DEFAULT_MODEL_PATH.with_name(filename)

    @property
    def pose_model_path(self) -> Path:
        return self._model_path(POSE_MODEL_NAME, "SIGNBRIDGE_POSE_MODEL_PATH")

    @property
    def face_model_path(self) -> Path:
        return self._model_path(FACE_MODEL_NAME, "SIGNBRIDGE_FACE_MODEL_PATH")

    @property
    def model_path(self) -> Path:
        """Location of the hand landmarker model (override: SIGNBRIDGE_MODEL_PATH)."""
        return self._model_path(DEFAULT_MODEL_PATH.name, "SIGNBRIDGE_MODEL_PATH")

    @property
    def can_download_model(self) -> bool:
        return (IS_PACKAGED and not os.environ.get("SIGNBRIDGE_MODEL_PATH")
                and self.model_path == user_data_dir() / "models" / DEFAULT_MODEL_PATH.name)

    def validate(self) -> None:
        """Raise ``ValueError`` if any setting is out of range."""
        if self.camera_index < 0:
            raise ValueError("camera_index must be >= 0")
        if not 1 <= self.max_hands <= 2:
            raise ValueError("max_hands must be 1 or 2")
        if type(self.max_faces) is not int or not 1 <= self.max_faces <= MAX_FACES:
            raise ValueError(f"max_faces must be between 1 and {MAX_FACES}")
        for name in ("min_detection_confidence", "min_presence_confidence",
                     "min_tracking_confidence", "min_pose_detection_confidence",
                     "min_face_detection_confidence"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be between 0.0 and 1.0")
        if self.frame_width < 160 or self.frame_height < 120:
            raise ValueError("camera resolution is too small")
        if self.max_recording_frames < 1:
            raise ValueError("max_recording_frames must be >= 1")
        if type(self.show_landmark_overlay) is not bool:
            raise ValueError("show_landmark_overlay must be a boolean")
        if type(self.stabilize_hand_overlay) is not bool:
            raise ValueError("stabilize_hand_overlay must be a boolean")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AppConfig":
        """Build a config, ignoring unknown keys so old files keep working."""
        known = {f.name for f in fields(cls)}
        cfg = cls(**{k: v for k, v in data.items() if k in known})
        cfg.validate()
        return cfg

    @staticmethod
    def default_path() -> Path:
        return user_config_dir() / "settings.json"

    def save(self, path: Path | None = None) -> None:
        path = path or self.default_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | None = None) -> "AppConfig":
        """Load settings, falling back to defaults if missing or invalid."""
        path = path or cls.default_path()
        if not path.is_file():
            return cls()
        try:
            return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError) as exc:
            log.warning("Ignoring unreadable settings file %s: %s", path, exc)
            return cls()
