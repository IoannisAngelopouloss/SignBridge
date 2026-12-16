"""Load portable training datasets for the current Track session."""

from __future__ import annotations

import json
import zlib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from signbridge.data.sequence import (
    DATASET_TYPE, LANGUAGE, MAX_JPEG_BYTES, SCHEMA_VERSION, SigningSequence, identifier,
)
from signbridge.data.sequence_store import (
    FRAMES_FILE, MANIFEST_FILE, METADATA_FILE, POSE_DATASET_FILE, read_sequence, read_sequence_info,
)
from signbridge.data.training_dataset import TrainingDataset


@dataclass(frozen=True, slots=True)
class ImportedTrainingDataset:
    poses: TrainingDataset
    sequences: tuple[SigningSequence, ...] = ()


def load_training_dataset(path: Path, *, include_sequences: bool = True) -> ImportedTrainingDataset:
    """Read a dataset; pose-only consumers can skip ZIP sequence payloads."""
    if path.suffix.lower() != ".zip":
        return ImportedTrainingDataset(
            TrainingDataset.from_dict(json.loads(path.read_text(encoding="utf-8")))
        )
    try:
        with ZipFile(path) as archive:
            return _load_archive(archive, include_sequences=include_sequences)
    except (BadZipFile, EOFError, KeyError, RuntimeError, zlib.error) as exc:
        raise ValueError(f"Invalid training ZIP: {exc}") from exc


def _read_json(archive: ZipFile, name: str, limit: int):
    with archive.open(name) as file:
        document = file.read(limit + 1)
    if len(document) > limit:
        raise ValueError(f"{name} exceeds the import size limit")
    return json.loads(document)


def _load_archive(archive: ZipFile, *, include_sequences: bool) -> ImportedTrainingDataset:
    names = archive.namelist()
    if len(names) != len(set(names)):
        raise ValueError("The training ZIP contains duplicate file names")
    manifest = _read_json(archive, MANIFEST_FILE, 16 * 1024 * 1024)
    if (not isinstance(manifest, dict) or manifest.get("schema_version") != SCHEMA_VERSION
            or manifest.get("dataset_type") != DATASET_TYPE or manifest.get("language") != LANGUAGE):
        raise ValueError("Unsupported training ZIP manifest")
    entries = manifest.get("samples")
    if (not isinstance(entries, list) or type(manifest.get("sample_count")) is not int
            or manifest["sample_count"] != len(entries)):
        raise ValueError("The training ZIP manifest has an invalid sequence count")

    poses = TrainingDataset()
    if "pose_dataset" in manifest:
        if manifest["pose_dataset"] != POSE_DATASET_FILE:
            raise ValueError("Invalid pose dataset path in the training ZIP")
        poses = TrainingDataset.from_dict(_read_json(archive, POSE_DATASET_FILE, 64 * 1024 * 1024))

    if not include_sequences:
        return ImportedTrainingDataset(poses)

    # Read members by their canonical names without extracting any archive paths.
    images: dict[str, set[str]] = defaultdict(set)
    for name in names:
        parts = name.split("/", 3)
        if len(parts) == 4 and parts[0] == "samples" and parts[2] == "images" and parts[3]:
            images[parts[1]].add(parts[3])

    sequences = []
    seen = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Invalid sequence entry in the training ZIP")
        sequence_id = identifier(entry.get("sequence_id"))
        if sequence_id in seen:
            raise ValueError("Sequence IDs in the training ZIP must be unique")
        seen.add(sequence_id)
        prefix = f"samples/{sequence_id}"
        with archive.open(f"{prefix}/{METADATA_FILE}") as file:
            info = read_sequence_info(file, sequence_id)
        if (entry.get("label") != info.options.label
                or entry.get("keep_images") is not info.options.keep_images):
            raise ValueError(f"Manifest does not match sequence metadata: {sequence_id}")

        def read_image(name: str) -> bytes:
            with archive.open(f"{prefix}/images/{name}") as file:
                return file.read(MAX_JPEG_BYTES + 1)

        with archive.open(f"{prefix}/{FRAMES_FILE}") as file:
            sequences.append(read_sequence(info, file, read_image, images.get(sequence_id, set())))
    if not poses.samples and not sequences:
        raise ValueError("The training ZIP contains no training samples")
    return ImportedTrainingDataset(poses, tuple(sequences))
