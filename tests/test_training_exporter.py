import csv
import json

from signbridge.data.sequence_store import SequenceStore
from signbridge.data.training_archive import load_training_dataset
from signbridge.data.training_dataset import TrainingDatasetStore
from signbridge.data.training_exporter import (
    TRAINING_CSV_COLUMNS,
    export_training_csv,
    export_training_json,
)


def test_export_training_json_preserves_dataset_document(tmp_path, frame_factory):
    store = TrainingDatasetStore(tmp_path / "working.json")
    store.add("Α", frame_factory(4, hands=1), "camera")

    output = export_training_json(store.dataset, tmp_path / "exports" / "dataset.json")

    document = json.loads(output.read_text(encoding="utf-8"))
    assert document["schema_version"] == "1.0"
    assert document["metadata"]["dataset_type"] == "gsl_alphabet"
    assert document["metadata"]["sample_count"] == 1
    assert document["samples"][0]["label"] == "Α"
    assert len(document["samples"][0]["hands"][0]["landmarks"]) == 21
    assert load_training_dataset(output).poses.to_dict() == document

    sequences = SequenceStore(tmp_path / "sequences")
    archive = sequences.export(tmp_path / "poses.zip", poses=store.dataset)
    imported = load_training_dataset(archive)
    assert imported.poses.to_dict() == document
    assert imported.sequences == ()


def test_export_training_csv_writes_one_labeled_row_per_landmark(tmp_path, frame_factory):
    store = TrainingDatasetStore(tmp_path / "working.json")
    store.add("Α", frame_factory(5, hands=2), "camera")

    output = export_training_csv(store.dataset, tmp_path / "exports" / "dataset.csv")

    with output.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert tuple(rows[0]) == TRAINING_CSV_COLUMNS
    assert len(rows) == 2 * 21
    assert {row["label"] for row in rows} == {"Α"}
    assert {row["sample_id"] for row in rows} == {store.dataset.samples[0].sample_id}
    assert {row["source"] for row in rows} == {"camera"}
    assert {row["handedness"] for row in rows} == {"Left", "Right"}
    assert {row["landmark_index"] for row in rows} == {str(index) for index in range(21)}
    float(rows[0]["x"])
    float(rows[0]["y"])
    float(rows[0]["z"])
