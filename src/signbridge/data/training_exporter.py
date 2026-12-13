"""JSON and CSV exports for labeled hand-pose datasets."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from signbridge.data.atomic import atomic_text_file
from signbridge.data.schemas import CSV_COLUMNS, EXTENDED_CSV_FIELDS, frame_to_csv_rows
from signbridge.data.training_dataset import TrainingDataset

# Track rows begin with timestamp, frame_number and modality.
LANDMARK_CSV_COLUMNS = CSV_COLUMNS[3:]
TRAINING_CSV_COLUMNS: tuple[str, ...] = (
    "sample_id", "label", "captured_at", "timestamp", "frame_number", "source",
    *LANDMARK_CSV_COLUMNS,
)


def export_training_json(dataset: TrainingDataset, path: Path | str) -> Path:
    """Write the canonical labeled dataset as UTF-8 JSON."""
    path = Path(path)
    with atomic_text_file(path) as fh:
        json.dump(dataset.to_dict(), fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    return path


def export_training_csv(dataset: TrainingDataset, path: Path | str) -> Path:
    """Write one row per landmark with its sample and label fields."""
    path = Path(path)
    with atomic_text_file(path) as fh:
        writer = csv.writer(fh)
        extended = dataset.has_extended_landmarks
        extra = ("modality", *EXTENDED_CSV_FIELDS) if extended else ()
        writer.writerow(TRAINING_CSV_COLUMNS + extra)
        for sample in dataset.samples:
            for timestamp, number, modality, *values in frame_to_csv_rows(
                sample.to_frame(), extended=extended
            ):
                split = len(LANDMARK_CSV_COLUMNS)
                prefix = [sample.sample_id, sample.label, sample.captured_at,
                          timestamp, number, sample.source]
                suffix = [modality, *values[split:]] if extended else []
                writer.writerow(prefix + values[:split] + suffix)
    return path
