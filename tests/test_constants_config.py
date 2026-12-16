import json

import pytest

from signbridge.core.config import AppConfig
from signbridge.core.constants import HAND_CONNECTIONS, LANDMARK_NAMES, NUM_LANDMARKS


def test_landmark_topology():
    assert NUM_LANDMARKS == 21 == len(LANDMARK_NAMES) == len(set(LANDMARK_NAMES))
    assert LANDMARK_NAMES[0] == "WRIST" and LANDMARK_NAMES[4] == "THUMB_TIP"
    assert LANDMARK_NAMES[8] == "INDEX_TIP" and LANDMARK_NAMES[20] == "PINKY_TIP"
    assert len(HAND_CONNECTIONS) == 21
    assert all(0 <= a < 21 and 0 <= b < 21 and a != b for a, b in HAND_CONNECTIONS)


def test_defaults_are_valid():
    cfg = AppConfig()
    cfg.validate()
    assert cfg.max_hands == 2 and cfg.camera_index == 0


@pytest.mark.parametrize("field,value", [
    ("camera_index", -1), ("max_hands", 3), ("max_hands", 0),
    ("min_detection_confidence", 1.5), ("min_tracking_confidence", -0.1),
    ("frame_width", 10),
])
def test_invalid_values_rejected(field, value):
    with pytest.raises(ValueError):
        AppConfig(**{field: value}).validate()


def test_roundtrip_and_unknown_keys(tmp_path):
    path = tmp_path / "s.json"
    AppConfig(camera_index=2, max_hands=1, show_landmark_overlay=False,
              stabilize_hand_overlay=True).save(path)
    loaded = AppConfig.load(path)
    assert loaded.camera_index == 2 and not loaded.show_landmark_overlay
    assert loaded.stabilize_hand_overlay
    path.write_text(json.dumps({"camera_index": 1, "obsolete_key": True}))
    loaded = AppConfig.load(path)
    assert loaded.camera_index == 1 and loaded.show_landmark_overlay
    assert not loaded.stabilize_hand_overlay


def test_corrupt_settings_fall_back_to_defaults(tmp_path):
    path = tmp_path / "s.json"
    path.write_text("{not json")
    assert AppConfig.load(path) == AppConfig()
    path.write_text(json.dumps({"max_hands": 99}))
    assert AppConfig.load(path) == AppConfig()


def test_model_path_override(monkeypatch, tmp_path):
    monkeypatch.setenv("SIGNBRIDGE_MODEL_PATH", str(tmp_path / "m.task"))
    assert AppConfig().model_path == tmp_path / "m.task"
