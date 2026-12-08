from pathlib import Path

import numpy as np
import pytest

from signbridge.core.config import AppConfig, DEFAULT_MODEL_PATH
from signbridge.vision.drawing import draw_hands, to_pixels
from signbridge.vision.hand_tracker import HandTracker, ModelNotFoundError
from tests.conftest import make_hand


def test_drawing_changes_pixels_and_uses_colors():
    frame = np.zeros((480, 640, 3), np.uint8)
    draw_hands(frame, [make_hand("Left")])
    assert frame.any()
    # Left and right hands must be visually distinguishable.
    a = draw_hands(np.zeros_like(frame), [make_hand("Left")])
    b = draw_hands(np.zeros_like(frame), [make_hand("Right")])
    assert not np.array_equal(a, b)


def test_mirror_flips_x():
    hand = make_hand()
    normal = to_pixels(hand, 641, 481, mirror=False)
    mirrored = to_pixels(hand, 641, 481, mirror=True)
    assert normal[0][0] + mirrored[0][0] == 640 and normal[0][1] == mirrored[0][1]


def test_draw_no_hands_is_noop():
    frame = np.zeros((100, 100, 3), np.uint8)
    draw_hands(frame, [])
    assert not frame.any()


def test_missing_model_raises(monkeypatch, tmp_path):
    monkeypatch.setenv("SIGNBRIDGE_MODEL_PATH", str(tmp_path / "nope.task"))
    with pytest.raises(ModelNotFoundError) as err:
        HandTracker(AppConfig())
    assert "setup_model.py" in str(err.value)


@pytest.mark.skipif(not DEFAULT_MODEL_PATH.is_file(), reason="run scripts/setup_model.py first")
def test_real_model_runs_on_blank_frame():
    with HandTracker(AppConfig()) as tracker:
        assert tracker.detect(np.zeros((480, 640, 3), np.uint8), 0) == ()
        # Non-increasing timestamps must not crash VIDEO mode.
        assert tracker.detect(np.zeros((480, 640, 3), np.uint8), 0) == ()
