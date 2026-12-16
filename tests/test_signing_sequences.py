"""Camera-free tests of raw capture, motion, and the portable dataset."""

from __future__ import annotations

import json
from dataclasses import replace
from zipfile import ZipFile

import cv2
import numpy as np
import pytest

from signbridge.data.preprocessing import TIPS, iter_features, quality
from signbridge.data.sequence import LANGUAGE, RecordingOptions
from signbridge.data.sequence_recorder import SequenceRecorder
from signbridge.data.sequence_store import SequenceStore
from signbridge.data.training_archive import load_training_dataset
from signbridge.vision.landmarks import Blendshape, FaceData, Landmark, PoseData, PoseLandmark

from tests.conftest import make_frame, make_hand

CAPTURE_ID = "a" * 32
IMAGE = np.full((24, 48, 3), (10, 70, 180), np.uint8)


def timed(n, *, ms=None, hands=1, **fields):
    frame = replace(make_frame(n, hands if isinstance(hands, int) else 0),
                    aspect_ratio=2.0, capture_id=CAPTURE_ID,
                    capture_ms=n * 40 if ms is None else ms)
    return replace(frame, **fields) if isinstance(hands, int) else replace(frame, hands=hands, **fields)


def capture(*frames, **options):
    recorder = SequenceRecorder()
    recorder.start(RecordingOptions(" Δοκιμή ", "camera", **options))
    for frame in frames:
        recorder.add(frame, IMAGE)
    result = recorder.stop()
    assert result is not None
    return result


def face(opening, scores=()):
    points = [Landmark(0.5, 0.4, 0.0)] * 478
    for i, point in {
        33: (.4, .4), 263: (.6, .4), 386: (.58, .38), 374: (.58, .42),
        334: (.58, .35), 13: (.5, .47), 14: (.5, .47 + opening),
    }.items():
        points[i] = Landmark(*point, 0.0)
    return FaceData(tuple(points), tuple(Blendshape(*score) for score in scores))


def pose(x=0.0):
    points = [PoseLandmark(.5 + x, .5, 0, 0.85, 0.95)] * 33
    points[11] = PoseLandmark(.6 + x, .5, 0)
    points[12] = PoseLandmark(.4 + x, .5, 0)
    points[23] = PoseLandmark(.6 + x, .8, 0)
    points[24] = PoseLandmark(.4 + x, .8, 0)
    points[16] = PoseLandmark(.3 + x, .6, 0, 0.4, 0.99)
    return PoseData(tuple(points), tuple(points))


def test_motion_uses_capture_time_and_anatomical_hand_slots():
    left, right = timed(1, hands=2).hands
    moved = tuple(Landmark(p.x + .03, p.y, p.z) for p in left.landmarks)
    moved = moved[:8] + (moved[8]._replace(y=moved[8].y + .04),) + moved[9:]
    first = timed(10, ms=50, hands=(right, left))
    # A clock correction changes wall time but cannot reverse frame ordering or velocity.
    second = timed(11, ms=150, timestamp=first.timestamp - 3,
                   hands=(replace(left, landmarks=moved), right))
    start, end = iter_features(capture(first, second).sequence)
    assert end.linked_tracks == ("left_hand", "right_hand")
    assert start.left_hand.landmarks.displacement[0] is None
    assert end.elapsed_ms == 100
    assert end.left_hand.landmarks.displacement[0] == pytest.approx((.06, 0, 0))
    assert end.left_hand.landmarks.velocity[0] == pytest.approx((.6, 0, 0))
    assert end.left_hand.landmarks.direction[0] == pytest.approx((1, 0, 0))
    assert end.right_hand.landmarks.direction[0] is None
    assert end.left_hand.configuration_delta[5] == pytest.approx((0, 0, 0))
    assert end.left_hand.configuration_delta[8][1] > 0
    assert end.left_hand.palm_forward is not None
    assert len(end.left_hand.fingertip_distances) == len(TIPS) == 10
    assert end.left_hand.fingertip_distances[0] != start.left_hand.fingertip_distances[0]
    assert end.right_wrist_from_left == pytest.approx((.14, 0))


def test_face_expression_and_body_features_preserve_partial_observations():
    first = timed(1, faces=(face(.01, (("jawOpen", .1),)),), pose=pose())
    second = timed(2, faces=(face(.05, (("eyeBlinkLeft", .4), ("jawOpen", .6))),), pose=pose(.01))
    third = timed(3, faces=(face(.01), face(.06)), pose=None)
    sequence = capture(first, second, third).sequence
    _, moving, ambiguous = iter_features(sequence)
    assert moving.linked_tracks == ("left_hand", "pose", "face")
    assert moving.face.measures["left_brow_height"] > 0
    assert moving.face.measures["left_eyelid_opening"] > 0
    assert moving.face.measure_delta["inner_lip_opening"] == pytest.approx(.1)
    assert list(moving.face.blendshapes) == ["eyeBlinkLeft", "jawOpen"]
    assert moving.face.blendshape_delta == {"jawOpen": .5}
    assert moving.pose.landmarks.displacement[11] == pytest.approx((.02, 0, 0))
    assert moving.pose.landmarks.normalized[16] is None
    assert moving.pose.torso_up == pytest.approx((0, -1))
    assert moving.left_wrist_from_shoulders is not None
    assert moving.left_wrist_from_face is not None
    assert ambiguous.face is None
    assert len(sequence.frames[-1].faces) == 2
    report = quality(sequence)
    assert (report.frames_with_multiple_faces, report.frames_with_partial_pose) == (1, 2)
    assert report.frames_with_blendshapes == 2


def test_sampling_retains_empty_frames_and_breaks_on_skipped_occlusions_and_drops():
    source = (
        timed(1, hands=2), timed(2, hands=0), timed(3, hands=2),
        timed(4, hands=2), timed(5, hands=2),
        timed(9, hands=0), timed(10, hands=0), timed(11, hands=2),
        timed(12, hands=2, ms=900), timed(13, hands=2, ms=941),
    )
    sequence = capture(*source, sample_every=2).sequence
    result = tuple(iter_features(sequence))
    assert [frame.frame_number for frame in result] == [1, 3, 5, 9, 11, 13]
    assert [frame.linked_tracks for frame in result] == [
        (), (), ("left_hand", "right_hand"), (), (), (),
    ]
    assert sequence.frames[1].motion_breaks == ("left_hand", "right_hand", "pose", "face")
    report = quality(sequence)
    assert report.empty_frames == 1
    assert report.timeline_breaks == 2


def test_mislabeled_or_duplicate_hands_and_source_restart_do_not_create_motion():
    left, right = make_hand("Left"), make_hand("Right", offset=.2)
    swapped = (replace(right, handedness="Left"), replace(left, handedness="Right"))
    sequence = capture(timed(1, hands=(left, right)), timed(2, hands=swapped),
                       timed(3, hands=(left, swapped[0])), timed(4, hands=(left,))).sequence
    result = tuple(iter_features(sequence))
    assert all(not frame.linked_tracks for frame in result)
    assert result[2].left_hand is None
    assert quality(sequence).frames_with_ambiguous_hands == 1

    recorder = SequenceRecorder()
    recorder.start(RecordingOptions("A", "camera"))
    assert not recorder.add(timed(1), IMAGE)
    assert recorder.add(timed(2, capture_id="b" * 32), IMAGE)
    assert "source changed" in recorder.progress()[1]
    result = recorder.stop()
    assert result.sequence.frames[0].capture_id == CAPTURE_ID
    assert result.sequence.info.frame_count == 1


def test_store_roundtrip_export_and_delete_only_the_selected_sample(tmp_path):
    store = SequenceStore(tmp_path / "working")
    first = timed(2, faces=(face(.01),), pose=pose())
    sample = capture(first, timed(3, hands=0), keep_images=True, source_details={"camera_index": 0})
    info = store.save(sample)
    second = store.save(capture(timed(7)))
    assert store.load(info.sequence_id) == sample.sequence
    assert {s.sequence_id for s in store.list_samples().samples} == {info.sequence_id, second.sequence_id}
    assert store.validate().issues == {}
    image = cv2.imdecode(np.frombuffer(sample.images[0], dtype=np.uint8), cv2.IMREAD_COLOR)
    np.testing.assert_allclose(image, IMAGE, atol=3)

    output = store.export(tmp_path / "no-images.zip")
    prefix = f"samples/{info.sequence_id}"
    with ZipFile(output) as exported:
        manifest = json.loads(exported.read("manifest.json"))
        assert manifest["language"] == LANGUAGE
        assert manifest["sample_count"] == 2
        assert tuple(map(tuple, manifest["features"]["fingertip_pairs"])) == TIPS
        assert len(manifest["features"]["face_order"]) == 478
        assert len(manifest["features"]["blendshape_order"]) == 52
        assert not any(name.endswith(".jpg") for name in exported.namelist())
        assert not json.loads(exported.read(f"{prefix}/metadata.json"))["keep_images"]
        raw = [json.loads(line) for line in exported.read(f"{prefix}/frames.jsonl").splitlines()]
        features = [json.loads(line) for line in exported.read(f"{prefix}/features.jsonl").splitlines()]
        assert "image_sha256" not in raw[0]
        assert [f["frame_number"] for f in features] == [2, 3]
        assert len(raw[0]["faces"][0]["landmarks"]) == 478
        assert features[1]["face"] is None

    with ZipFile(store.export(tmp_path / "with-images.zip", include_images=True,
                              include_features=False)) as exported:
        assert exported.read(f"{prefix}/images/00000002.jpg") == sample.images[0]
        assert not any(name.endswith("features.jsonl") for name in exported.namelist())
        exported.extractall(tmp_path / "unpacked")
    restored = SequenceStore(tmp_path / "unpacked" / "samples")
    assert restored.load(info.sequence_id) == sample.sequence
    imported = load_training_dataset(tmp_path / "with-images.zip")
    assert not imported.poses.samples
    assert {s.info.sequence_id: s for s in imported.sequences}[info.sequence_id] == sample.sequence

    with pytest.raises(ValueError, match="identifier"):
        store.delete("../working")
    store.delete(info.sequence_id)
    assert store.list_samples().samples == (second,)
    assert not (store.root / info.sequence_id).exists()


def test_integrity_errors_do_not_replace_a_previous_export_or_save_bad_frames(tmp_path):
    store = SequenceStore(tmp_path / "working")
    sample = capture(timed(1), timed(2), keep_images=True)
    info = store.save(sample)
    existing = tmp_path / "existing.zip"
    existing.write_bytes(b"previous export")
    image = store.root / info.sequence_id / "images" / "00000001.jpg"
    payload = image.read_bytes()
    image.write_bytes(payload[:10] + b"bad" + payload[13:])
    assert "checksum mismatch" in store.validate().issues[info.sequence_id]
    with pytest.raises(ValueError, match="checksum mismatch"):
        store.export(existing)
    assert existing.read_bytes() == b"previous export"
    image.write_bytes(payload)

    raw = store.root / info.sequence_id / "frames.jsonl"
    first, second = map(json.loads, raw.read_text().splitlines())
    second["capture_ms"] = first["capture_ms"]
    raw.write_text(json.dumps(first) + "\n" + json.dumps(second) + "\n")
    with pytest.raises(ValueError, match="increasing capture time"):
        store.load(info.sequence_id)

    bad = capture(timed(1, aspect_ratio=float("nan")))
    with pytest.raises(ValueError, match="finite"):
        store.save(bad)
    assert not (store.root / bad.sequence.info.sequence_id).exists()
    assert not any(path.name.startswith(".save-") for path in store.root.iterdir())


def test_frame_limit_and_empty_recordings():
    recorder = SequenceRecorder()
    with pytest.raises(ValueError, match="sign label"):
        recorder.start(RecordingOptions("  ", "camera"))
    recorder.start(RecordingOptions("label", "camera"))
    assert recorder.stop() is None
    recorder.start(RecordingOptions("label", "camera", max_frames=1))
    assert recorder.add(timed(1), IMAGE)
    assert "Frame limit" in recorder.progress()[1]
    assert not recorder.add(timed(2), IMAGE)
    assert recorder.stop().sequence.info.frame_count == 1
