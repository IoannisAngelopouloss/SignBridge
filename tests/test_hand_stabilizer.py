from dataclasses import replace

import numpy as np
import pytest

from signbridge.vision.hand_stabilizer import HandOverlayStabilizer


def shift(hand, offset):
    return replace(hand, landmarks=tuple(point._replace(x=point.x + offset) for point in hand.landmarks))


def sample(frame_factory, index, offset=0, **changes):
    base = frame_factory(index)
    frame = replace(base, capture_id="test", capture_ms=index * 33, aspect_ratio=1.5,
                    hands=(shift(base.hands[0], offset),))
    return replace(frame, **changes)


def test_still_hand_jitter_reduces_and_fast_movement_passes_through(frame_factory):
    stabilizer = HandOverlayStabilizer()
    raw = [sample(frame_factory, index, 0.002 * (-1) ** index) for index in range(1, 21)]
    smoothed = [stabilizer.update(frame) for frame in raw]

    def jitter(frames):
        wrist = [frame.hands[0].landmarks[0].x for frame in frames]
        return np.percentile(np.abs(np.diff(wrist)), 95)

    assert jitter(smoothed) < 0.8 * jitter(raw)
    for index in range(21, 25):
        moved = sample(frame_factory, index, (index - 20) * 0.035)
        wrist = stabilizer.update(moved).hands[0].landmarks[0].x
        assert 0 < moved.hands[0].landmarks[0].x - wrist < 0.035  # under one frame behind

    for index in range(25, 29):
        moved = sample(frame_factory, index, 0.14 + (index - 24) * 0.06)
        assert stabilizer.update(moved) == moved


@pytest.mark.parametrize("reason", ["missing", "ambiguous", "gap", "different-source", "different-size"])
def test_tracking_resets_without_ghosting_or_blending_across_a_break(frame_factory, reason):
    stabilizer = HandOverlayStabilizer()
    initial = sample(frame_factory, 1)
    small_change = sample(frame_factory, 2, 0.003)
    assert stabilizer.update(initial) == initial
    assert stabilizer.update(small_change) != small_change
    next_frame = sample(frame_factory, 3, 0.006)

    if reason in ("missing", "ambiguous"):
        hands = () if reason == "missing" else (next_frame.hands[0],) * 2
        interrupted = replace(next_frame, hands=hands)
        assert stabilizer.update(interrupted) == interrupted
        next_frame = sample(frame_factory, 4, 0.006)
    elif reason == "gap":
        next_frame = replace(next_frame, capture_ms=200)
    elif reason == "different-source":
        next_frame = replace(next_frame, capture_id="new")
    else:
        next_frame = replace(next_frame, aspect_ratio=1.25)
    assert stabilizer.update(next_frame) == next_frame


def test_two_hands_with_swapped_wrist_positions_are_not_blended(frame_factory):
    base = sample(frame_factory, 1)
    left = base.hands[0]
    right = replace(shift(left, 0.01), handedness="Right")
    previous = replace(base, hands=(left, right))
    swapped = replace(sample(frame_factory, 2), hands=(
        replace(right, handedness="Left"), replace(left, handedness="Right"),
    ))
    stabilizer = HandOverlayStabilizer()
    stabilizer.update(previous)
    assert stabilizer.update(swapped) == swapped
