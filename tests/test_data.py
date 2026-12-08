import csv
import json

from signbridge.data.exporter import export_csv, export_json
from signbridge.data.recorder import Recorder
from signbridge.data.schemas import CSV_COLUMNS, SessionMetadata, frame_to_dict


def test_frame_dict_matches_documented_format(frame_factory):
    d = frame_to_dict(frame_factory(125, hands=2))
    assert set(d) == {"timestamp", "frame_number", "hands"}
    assert d["frame_number"] == 125 and len(d["hands"]) == 2
    hand = d["hands"][0]
    assert set(hand) == {"handedness", "confidence", "landmarks"}
    assert len(hand["landmarks"]) == 21
    assert set(hand["landmarks"][0]) == {"index", "name", "x", "y", "z"}
    assert hand["landmarks"][0]["name"] == "WRIST"
    json.dumps(d)  # must be serialisable


def test_recorder_lifecycle(frame_factory):
    rec = Recorder()
    assert not rec.add(frame_factory())  # ignored: not recording
    rec.start()
    assert rec.is_recording
    for n in range(5):
        assert rec.add(frame_factory(n))
    rec.stop()
    assert rec.frame_count == 5 and not rec.is_recording
    assert not rec.add(frame_factory(9))
    assert rec.frame_count == 5
    rec.start()  # new recording discards the old one
    assert rec.frame_count == 0


def test_recorder_limit_and_empty_frames(frame_factory):
    rec = Recorder(max_frames=3)
    rec.start()
    assert rec.add(frame_factory(1)) and rec.add(frame_factory(2))
    assert rec.add(frame_factory(3)) is False
    assert rec.limit_reached and not rec.is_recording and rec.frame_count == 3

    skip = Recorder(record_empty_frames=False)
    skip.start()
    skip.add(frame_factory(1, hands=0))
    skip.add(frame_factory(2, hands=1))
    assert skip.frame_count == 1


def test_json_export_roundtrip(tmp_path, frame_factory):
    frames = [frame_factory(1, 2), frame_factory(2, 0), frame_factory(3, 1)]
    out = export_json(frames, SessionMetadata(source={"camera_index": 0}), tmp_path / "x" / "r.json")
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["schema_version"] == "1.0"
    assert doc["metadata"]["frame_count"] == 3
    assert doc["metadata"]["dataset"]["sign_label"] is None
    assert [f["frame_number"] for f in doc["frames"]] == [1, 2, 3]
    assert doc["frames"][1]["hands"] == []
    assert all(len(h["landmarks"]) == 21 for f in doc["frames"] for h in f["hands"])
    assert not list((tmp_path / "x").glob("*.tmp"))  # no temp files left


def test_csv_export_rows(tmp_path, frame_factory):
    frames = [frame_factory(1, 2), frame_factory(2, 1), frame_factory(3, 0)]
    out = export_csv(frames, tmp_path / "r.csv")
    rows = list(csv.DictReader(out.open(encoding="utf-8")))
    assert tuple(rows[0].keys()) == CSV_COLUMNS
    assert len(rows) == (2 + 1) * 21
    assert rows[0]["landmark_name"] == "WRIST" and rows[0]["handedness"] == "Left"
    assert {r["modality"] for r in rows} == {"hand"}
    float(rows[5]["x"])
