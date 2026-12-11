"""JSON and CSV exports for labeled hand-pose datasets."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from signbridge.core.constants import LANDMARK_NAMES
from signbridge.data.atomic import atomic_text_file
from signbridge.data.training_dataset import TrainingDataset

TRAINING_CSV_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "label",
    "captured_at",
    "timestamp",
    "frame_number",
    "source",
    "hand_index",
    "handedness",
    "confidence",
    "landmark_index",
    "landmark_name",
    "x",
    "y",
    "z",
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
        writer.writerow(TRAINING_CSV_COLUMNS)
        for sample in dataset.samples:
            for hand_index, hand in enumerate(sample.hands):
                for landmark_index, landmark in enumerate(hand.landmarks):
                    writer.writerow([
                        sample.sample_id,
                        sample.label,
                        sample.captured_at,
                        round(sample.timestamp, 6),
                        sample.frame_number,
                        sample.source,
                        hand_index,
                        hand.handedness,
                        round(hand.confidence, 6),
                        landmark_index,
                        LANDMARK_NAMES[landmark_index],
                        round(landmark.x, 6),
                        round(landmark.y, 6),
                        round(landmark.z, 6),
                    ])
    return path
