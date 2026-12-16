import json
from dataclasses import replace

from scripts.benchmark_hands import Measurements, annotations


def test_benchmark_distinguishes_misses_from_false_detections(tmp_path, frame_factory):
    base = replace(frame_factory(1), aspect_ratio=2.0)
    wrist = base.hands[0].landmarks[0]
    notes = tmp_path / "hands.json"
    notes.write_text(json.dumps({
        "segments": [
            {"start": 1, "end": 2, "hands": 1, "action": "still"},
            {"start": 3, "end": 3, "hands": 0, "action": "other"},
        ],
        "joints": [{"frame": 1, "side": "Left", "joint": "WRIST", "xy": [wrist.x, wrist.y]}],
    }))
    segments, joints = annotations(notes)
    missing = replace(base, frame_number=2, hands=())
    false_detection = replace(base, frame_number=3)
    measurements = Measurements()
    measurements.add(base, base, segments[0], joints[1])
    measurements.add(missing, missing, segments[0], ())
    measurements.add(false_detection, false_detection, segments[1], ())

    report = measurements.report()
    assert report["frames_with_hands"] == 2
    assert report["missed_hands"] == report["extra_hands"] == 1
    assert report["joint_error_mean_raw_and_stabilized"] == [0, 0]
    assert report["still_jitter_p95_raw_and_stabilized"] == [None, None]
