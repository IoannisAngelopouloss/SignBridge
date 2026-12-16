import pytest

from signbridge.data.training_dataset import TrainingDatasetStore
from signbridge.vision.landmarks import FrameData, HandData, Landmark
from signbridge.vision.pose_matcher import PoseMatcher
from tests.conftest import make_hand


def _opposite_hand(hand: HandData) -> HandData:
    side = "Left" if hand.handedness == "Right" else "Right"
    points = tuple(Landmark(1 - point.x, point.y, point.z) for point in hand.landmarks)
    return HandData(side, hand.confidence, points)


@pytest.mark.parametrize("aspect_ratio", [None, 16 / 9])
@pytest.mark.parametrize("side", ["Left", "Right"])
def test_saved_one_hand_pose_only_matches_same_side(tmp_path, aspect_ratio, side):
    store = TrainingDatasetStore(tmp_path / "dataset.json")
    hand = make_hand(side)
    store.add("Α", FrameData(1.0, 1, (hand,), aspect_ratio), "camera")
    matcher = PoseMatcher(TrainingDatasetStore(store.path).dataset)

    assert matcher.match((hand,), aspect_ratio) == "Α"
    assert matcher.match((_opposite_hand(hand),), aspect_ratio) is None
    other_side = "Right" if side == "Left" else "Left"
    relabeled = HandData(other_side, hand.confidence, hand.landmarks)
    assert matcher.match((relabeled,), aspect_ratio) is None


def test_mirrored_poses_can_have_distinct_labels_for_each_hand(tmp_path):
    store = TrainingDatasetStore(tmp_path / "dataset.json")
    right = make_hand("Right")
    left = _opposite_hand(right)
    store.add("Α", FrameData(1.0, 1, (left,), 16 / 9), "camera")
    store.add("Β", FrameData(2.0, 2, (right,)), "camera")
    matcher = PoseMatcher(store.dataset)

    assert matcher.match((left,), 16 / 9) == "Α"
    assert matcher.match((right,), 16 / 9) == "Β"


def test_same_hand_pose_matches_across_frame_aspect_ratios(tmp_path):
    store = TrainingDatasetStore(tmp_path / "dataset.json")
    wide = HandData("Right", 0.98, tuple(
        Landmark(0.1 + 0.002 * i, 0.3 + 0.008 * i, -0.001 * i) for i in range(21)
    ))
    tall = HandData("Right", 0.98, tuple(
        Landmark(0.1 + 0.032 * i, 0.3 + 0.008 * i, -0.016 * i) for i in range(21)
    ))
    store.add("Α", FrameData(1.0, 1, (wide,), 4.0), "camera")
    matcher = PoseMatcher(store.dataset)

    assert matcher.match((tall,), 0.25) == "Α"


def test_two_hand_pose_matches_in_reversed_detection_order(tmp_path, frame_factory):
    store = TrainingDatasetStore(tmp_path / "dataset.json")
    frame = frame_factory(1, hands=2)
    store.add("Α", frame, "camera")
    matcher = PoseMatcher(store.dataset)

    assert matcher.match(frame.hands[::-1]) == "Α"
    assert matcher.match(frame.hands[:1]) is None
