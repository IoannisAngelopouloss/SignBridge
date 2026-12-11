import json
import pathlib
from dataclasses import FrozenInstanceError

import pytest

from signbridge.core.constants import APP_VERSION
from signbridge.data.training_dataset import (
    TrainingDatasetStore,
    normalize_training_label,
)


def test_normalize_training_label_trims_and_uppercases():
    assert normalize_training_label("  αβ  ") == "ΑΒ"


def test_add_creates_immutable_labeled_pose_and_persists_it(tmp_path, frame_factory):
    path = tmp_path / "dataset.json"
    store = TrainingDatasetStore(path)
    frame = frame_factory(7, hands=2)

    sample = store.add("  α ", frame, "camera")

    assert sample.label == "Α"
    assert sample.frame_number == 7
    assert sample.timestamp == frame.timestamp
    assert sample.source == "camera"
    assert len(sample.hands) == 2
    assert store.sample_count == 1
    assert path.is_file()
    with pytest.raises(FrozenInstanceError):
        sample.label = "Β"
    document = json.loads(path.read_text(encoding="utf-8"))
    assert document["schema_version"] == "1.0"
    assert document["metadata"]["dataset_type"] == "gsl_alphabet"
    assert document["metadata"]["sample_count"] == 1
    assert document["metadata"]["class_counts"] == {"Α": 1}
    assert document["samples"][0]["label"] == "Α"
    assert len(document["samples"][0]["hands"]) == 2


def test_store_reloads_persisted_samples(tmp_path, frame_factory):
    path = tmp_path / "dataset.json"
    first_store = TrainingDatasetStore(path)
    first_store.add("Α", frame_factory(3, hands=1), "camera")

    reloaded = TrainingDatasetStore(path)

    assert reloaded.sample_count == 1
    assert reloaded.class_counts == {"Α": 1}
    assert reloaded.dataset.samples[0].frame_number == 3
    assert len(reloaded.dataset.samples[0].hands[0].landmarks) == 21
    assert reloaded.dataset.app_version == APP_VERSION
    assert reloaded.dataset.created_at == first_store.dataset.created_at
    assert reloaded.dataset.updated_at == first_store.dataset.updated_at
    assert reloaded.dataset.participant_id == first_store.dataset.participant_id


def test_store_tracks_counts_for_repeated_labels(tmp_path, frame_factory):
    store = TrainingDatasetStore(tmp_path / "dataset.json")

    store.add("Α", frame_factory(1), "camera")
    store.add("α", frame_factory(2), "camera")
    store.add("Β", frame_factory(3), "camera")

    assert store.class_counts == {"Α": 2, "Β": 1}


def test_invalid_dataset_file_is_ignored(tmp_path):
    path = tmp_path / "dataset.json"
    path.write_text("not json", encoding="utf-8")

    store = TrainingDatasetStore(path)

    assert store.sample_count == 0
    assert store.class_counts == {}
    assert store.working_file_exists


def test_unsupported_schema_and_dataset_type_are_ignored(tmp_path, frame_factory):
    path = tmp_path / "dataset.json"
    store = TrainingDatasetStore(path)
    store.add("Α", frame_factory(1), "camera")
    document = json.loads(path.read_text(encoding="utf-8"))

    document["schema_version"] = "2.0"
    path.write_text(json.dumps(document), encoding="utf-8")
    assert TrainingDatasetStore(path).sample_count == 0

    document["schema_version"] = "1.0"
    document["metadata"]["dataset_type"] = "other"
    path.write_text(json.dumps(document), encoding="utf-8")
    assert TrainingDatasetStore(path).sample_count == 0


def test_malformed_sample_shapes_are_ignored(tmp_path, frame_factory):
    path = tmp_path / "dataset.json"
    store = TrainingDatasetStore(path)
    store.add("Α", frame_factory(1), "camera")

    original = path.read_text(encoding="utf-8")
    document = json.loads(original)

    document["samples"][0]["hands"] = []
    path.write_text(json.dumps(document), encoding="utf-8")
    assert TrainingDatasetStore(path).sample_count == 0

    document = json.loads(original)
    document["samples"][0]["hands"][0]["landmarks"].pop()
    path.write_text(json.dumps(document), encoding="utf-8")
    assert TrainingDatasetStore(path).sample_count == 0


def test_inconsistent_metadata_counts_are_ignored(tmp_path, frame_factory):
    path = tmp_path / "dataset.json"
    store = TrainingDatasetStore(path)
    store.add("Α", frame_factory(1), "camera")
    document = json.loads(path.read_text(encoding="utf-8"))
    document["metadata"]["sample_count"] = 2

    path.write_text(json.dumps(document), encoding="utf-8")

    assert TrainingDatasetStore(path).sample_count == 0


def test_clear_removes_samples_and_working_file(tmp_path, frame_factory):
    path = tmp_path / "dataset.json"
    store = TrainingDatasetStore(path)
    store.add("Α", frame_factory(1), "camera")

    store.clear()

    assert store.sample_count == 0
    assert store.class_counts == {}
    assert not path.exists()
    assert not store.working_file_exists


def test_failed_add_does_not_change_memory_or_disk(tmp_path, frame_factory, monkeypatch):
    path = tmp_path / "dataset.json"
    store = TrainingDatasetStore(path)
    store.add("Α", frame_factory(1), "camera")
    original = path.read_text(encoding="utf-8")

    def fail_save():
        raise OSError("disk unavailable")

    monkeypatch.setattr(store, "save", fail_save)
    with pytest.raises(OSError, match="disk unavailable"):
        store.add("Β", frame_factory(2), "camera")

    assert store.sample_count == 1
    assert store.class_counts == {"Α": 1}
    assert path.read_text(encoding="utf-8") == original


def test_failed_clear_does_not_change_memory_or_disk(tmp_path, frame_factory, monkeypatch):
    path = tmp_path / "dataset.json"
    store = TrainingDatasetStore(path)
    store.add("Α", frame_factory(1), "camera")
    original = path.read_text(encoding="utf-8")

    def fail_unlink(self, missing_ok=False):
        raise OSError("file locked")

    monkeypatch.setattr(pathlib.Path, "unlink", fail_unlink)
    with pytest.raises(OSError, match="file locked"):
        store.clear()

    assert store.sample_count == 1
    assert store.class_counts == {"Α": 1}
    assert path.read_text(encoding="utf-8") == original


def test_add_rejects_empty_label_and_frame_without_hands(tmp_path, frame_factory):
    store = TrainingDatasetStore(tmp_path / "dataset.json")

    with pytest.raises(ValueError, match="label"):
        store.add("   ", frame_factory(1), "camera")
    with pytest.raises(ValueError, match="hand"):
        store.add("Α", frame_factory(2, hands=0), "camera")
    assert store.sample_count == 0
