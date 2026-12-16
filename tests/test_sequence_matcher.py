from dataclasses import replace

from signbridge.vision.sequence_matcher import SequenceMatcher

from tests.test_signing_sequences import capture, timed


def signing_frames(path, *, step=40, origin=(0.0, 0.0), idle_hand=False):
    for index, (x, y) in enumerate(path, 1):
        frame = timed(index, ms=index * step, hands=2 if idle_hand else 1)
        hand, *rest = frame.hands
        hand = replace(hand, landmarks=tuple(
            point._replace(x=point.x + x + origin[0], y=point.y + y + origin[1])
            for point in hand.landmarks
        ))
        yield replace(frame, hands=(hand, *rest))


PATH = [(0.01 * i, 0.0007 * i * i) for i in range(19)]


def matches(matcher, frames):
    return [label for frame in frames if (label := matcher.update(frame)) is not None]


def test_motion_match_uses_order_and_rejects_still_poses_and_incomplete_signs():
    sequence = capture(*signing_frames(PATH)).sequence
    for path in (PATH[:10], list(reversed(PATH)), [PATH[-1]] * 23,
                 [(x, -y) for x, y in PATH]):
        assert not matches(SequenceMatcher.from_sequences((sequence,)), signing_frames(path))

    matcher = SequenceMatcher.from_sequences((sequence,))
    assert matches(matcher, signing_frames(PATH, step=30, origin=(0.07, 0.11), idle_hand=True)) == [
        sequence.info.options.label]
    matcher = SequenceMatcher.from_sequences((sequence,))
    assert matches(matcher, signing_frames(PATH, step=55)) == [sequence.info.options.label]


def test_motion_match_rejects_static_training_samples_and_ambiguous_labels():
    still = capture(*signing_frames([(0, 0)] * 15)).sequence
    assert SequenceMatcher.from_sequences((still,)).template_count == 0

    moving = capture(*signing_frames(PATH)).sequence
    clone = replace(moving, info=replace(moving.info, options=replace(moving.info.options, label="Άλλο")))
    matcher = SequenceMatcher.from_sequences((moving, clone))
    assert matcher.template_count == 2
    assert not matches(matcher, signing_frames(PATH))


def test_motion_match_never_joins_frames_from_two_captures():
    sequence = capture(*signing_frames(PATH)).sequence
    matcher = SequenceMatcher.from_sequences((sequence,))
    frames = list(signing_frames(PATH))
    assert not matches(matcher, frames[:9])
    assert not matches(matcher, (replace(frame, capture_id="b" * 32) for frame in frames[9:]))


def test_motion_match_can_recognize_fingers_moving_with_a_stationary_wrist():
    frames = []
    for index in range(19):
        frame = timed(index + 1)
        hand, = frame.hands
        points = list(hand.landmarks)
        for joint, offset in ((6, 0.005), (7, 0.010), (8, 0.014)):
            points[joint] = points[joint]._replace(y=points[joint].y + index * offset)
        frames.append(replace(frame, hands=(replace(hand, landmarks=tuple(points)),)))

    sequence = capture(*frames).sequence
    matcher = SequenceMatcher.from_sequences((sequence,))
    assert matches(matcher, frames) == [sequence.info.options.label]
