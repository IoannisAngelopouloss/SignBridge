"""Atomic per-sample storage, integrity checks and portable sequence exports."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields, is_dataclass
from pathlib import Path
from typing import IO, Any
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from signbridge.core.config import user_data_dir
from signbridge.core.constants import FACE_LANDMARK_NAMES, LANDMARK_NAMES, POSE_LANDMARK_NAMES
from signbridge.data.preprocessing import (
    BLENDSHAPE_ORDER, FEATURE_VERSION, TIPS, SequenceQuality, iter_features, quality,
)
from signbridge.data.sequence import (
    DATASET_TYPE, LANGUAGE, MAX_IMAGE_BYTES, MAX_JPEG_BYTES, MAX_SEQUENCE_POINTS, SCHEMA_VERSION,
    CapturedSequence, SequenceInfo, SigningSequence, identifier,
    now, point_count, raw_frame_from_dict, raw_frame_to_dict, validate_order,
)
from signbridge.data.training_dataset import TrainingDataset

MANIFEST_FILE = "manifest.json"
POSE_DATASET_FILE = "dataset.json"
METADATA_FILE = "metadata.json"
FRAMES_FILE = "frames.jsonl"
MAX_METADATA_BYTES = 64 * 1024
MAX_FRAME_BYTES = 1024 * 1024


@dataclass(frozen=True, slots=True)
class SequenceCatalog:
    samples: tuple[SequenceInfo, ...]
    issues: dict[str, str]


@dataclass(frozen=True, slots=True)
class DatasetValidation:
    samples: dict[str, SequenceQuality]
    issues: dict[str, str]


def _json_default(value: Any) -> dict[str, Any]:
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: getattr(value, field.name) for field in fields(value)}
    raise TypeError(f"Cannot serialize {type(value).__name__} as sequence JSON")


def _json(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"),
                       default=_json_default).encode("utf-8") + b"\n")


def _read_json_line(file: IO[bytes], limit: int, name: str) -> Any:
    line = file.readline(limit + 1)
    if not line or len(line) > limit:
        raise ValueError(f"{name} is missing or too large")
    return json.loads(line.decode("utf-8"))


def _regular(path: Path) -> Path:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing regular file: {path.name}")
    return path


def _image_name(frame_number: int) -> str:
    return f"{frame_number:08d}.jpg"


def _image_checksum(image: bytes) -> str:
    if (len(image) > MAX_JPEG_BYTES or len(image) < 4
            or not image.startswith(b"\xff\xd8") or not image.endswith(b"\xff\xd9")):
        raise ValueError("Invalid or oversized JPEG frame")
    return hashlib.sha256(image).hexdigest()


def read_sequence_info(file: IO[bytes], sequence_id: str) -> SequenceInfo:
    info = SequenceInfo.from_dict(_read_json_line(file, MAX_METADATA_BYTES, METADATA_FILE))
    if file.read(1):
        raise ValueError("Unexpected content after metadata")
    if info.sequence_id != sequence_id:
        raise ValueError("Sequence ID does not match the sample directory")
    return info


def read_sequence(
    info: SequenceInfo, file: IO[bytes], read_image: Callable[[str], bytes], image_names: set[str],
) -> SigningSequence:
    """Validate a sample's raw frames and optional images from disk or ZIP."""
    frames = []
    expected_images = set()
    image_bytes = points = 0
    for index in range(info.frame_count):
        try:
            document = _read_json_line(file, MAX_FRAME_BYTES, "Frame")
            frame, checksum = raw_frame_from_dict(document, info)
            validate_order(frame, frames[-1] if frames else None, info)
            points += point_count(frame)
            if points > MAX_SEQUENCE_POINTS:
                raise ValueError("Sequence exceeds the landmark limit")
            if checksum is not None:
                name = _image_name(frame.frame_number)
                if name not in image_names:
                    raise ValueError(f"Missing image: {name}")
                image = read_image(name)
                image_bytes += len(image)
                if image_bytes > MAX_IMAGE_BYTES or _image_checksum(image) != checksum:
                    raise ValueError(f"Image exceeds limits or checksum mismatch: {name}")
                expected_images.add(name)
            frames.append(frame)
        except (OSError, ValueError, RecursionError) as exc:
            raise ValueError(f"Frame line {index + 1}: {exc}") from exc
    if file.read(1):
        raise ValueError("Unexpected content after the declared frame count")
    if image_names != expected_images:
        raise ValueError("Unexpected files in the sample images directory")
    return SigningSequence(info, tuple(frames))


class SequenceStore:
    """One local directory per sample. No global mutable dataset index."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = root if root is not None else user_data_dir() / "datasets" / DATASET_TYPE

    def _sample_dir(self, sequence_id: str) -> Path:
        path = self.root / identifier(sequence_id)
        if path.is_symlink() or not path.is_dir():
            raise ValueError(f"Sample directory is missing or unsafe: {sequence_id}")
        return path

    def _read_info(self, directory: Path) -> SequenceInfo:
        with _regular(directory / METADATA_FILE).open("rb") as file:
            return read_sequence_info(file, directory.name)

    def list_samples(self) -> SequenceCatalog:
        """Read only small metadata files; identify malformed sample entries."""
        if not self.root.exists():
            return SequenceCatalog((), {})
        samples = []
        issues = {}
        for path in self.root.iterdir():
            if path.name.startswith("."):
                continue  # private staging or deletion directory
            try:
                samples.append(self._read_info(self._sample_dir(path.name)))
            except (OSError, ValueError, RecursionError) as exc:
                issues[path.name] = str(exc)
        return SequenceCatalog(tuple(sorted(samples, key=lambda x: (x.created_at, x.sequence_id),
                                            reverse=True)), issues)

    def save(self, capture: CapturedSequence) -> SequenceInfo:
        sequence = capture.sequence
        info = SequenceInfo.from_dict(sequence.info.to_dict())
        if len(sequence.frames) != info.frame_count:
            raise ValueError("Sequence frame count does not match metadata")
        images = capture.images
        if len(images) != (info.frame_count if info.options.keep_images else 0):
            raise ValueError("Image count does not match metadata")
        if sum(map(len, images)) > MAX_IMAGE_BYTES:
            raise ValueError("Images exceed the sample size limit")

        self.root.mkdir(parents=True, exist_ok=True)
        target = self.root / info.sequence_id
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"Sample already exists: {info.sequence_id}")
        with tempfile.TemporaryDirectory(dir=self.root, prefix=".save-") as staging:
            draft = Path(staging) / "sample"
            draft.mkdir()
            image_dir = draft / "images"
            if images:
                image_dir.mkdir()
            metadata = _json(info.to_dict())
            if len(metadata) > MAX_METADATA_BYTES:
                raise ValueError("Metadata exceeds the size limit")
            (draft / METADATA_FILE).write_bytes(metadata)
            previous = None
            points = 0
            with (draft / FRAMES_FILE).open("wb") as file:
                for index, frame in enumerate(sequence.frames):
                    validate_order(frame, previous, info)
                    points += point_count(frame)
                    if points > MAX_SEQUENCE_POINTS:
                        raise ValueError("Sequence exceeds the landmark limit")
                    checksum = _image_checksum(images[index]) if images else None
                    document = raw_frame_to_dict(frame, checksum)
                    raw_frame_from_dict(document, info)
                    line = _json(document)
                    if len(line) > MAX_FRAME_BYTES:
                        raise ValueError("Frame exceeds the size limit")
                    file.write(line)
                    if images:
                        (image_dir / _image_name(frame.frame_number)).write_bytes(images[index])
                    previous = frame
            draft.rename(target)
        return info

    def load(self, sequence_id: str) -> SigningSequence:
        """Load original landmarks and verify that the sample and images agree."""
        directory = self._sample_dir(sequence_id)
        info = self._read_info(directory)
        image_dir = directory / "images"
        if info.options.keep_images:
            if image_dir.is_symlink() or not image_dir.is_dir():
                raise ValueError("Missing or unsafe images directory")
            image_names = {child.name for child in image_dir.iterdir()}
        elif image_dir.exists() or image_dir.is_symlink():
            raise ValueError("Unexpected images directory")
        else:
            image_names = set()

        def read_image(name: str) -> bytes:
            with _regular(image_dir / name).open("rb") as image_file:
                return image_file.read(MAX_JPEG_BYTES + 1)

        with _regular(directory / FRAMES_FILE).open("rb") as file:
            return read_sequence(info, file, read_image, image_names)

    def clear(self) -> None:
        """Remove the working sequence catalog, including invalid entries."""
        if self.root.is_symlink():
            raise ValueError("Cannot clear an unsafe sequence dataset directory")
        if self.root.exists():
            if not self.root.is_dir():
                raise ValueError("Sequence dataset location is not a directory")
            removed = self.root.with_name(f".deleted-{self.root.name}-{uuid4().hex}")
            self.root.rename(removed)
            shutil.rmtree(removed)

    def delete(self, sequence_id: str) -> None:
        """Remove only the selected local sample, never an arbitrary path."""
        directory = self._sample_dir(sequence_id)
        removed = self.root / f".deleted-{sequence_id}-{uuid4().hex}"
        directory.rename(removed)
        try:
            shutil.rmtree(removed)
        except OSError as exc:
            raise OSError(f"Could not finish deleting the sample; files may remain at {removed}") from exc

    def validate(self) -> DatasetValidation:
        catalog = self.list_samples()
        issues = dict(catalog.issues)
        reports = {}
        for sample in catalog.samples:
            try:
                reports[sample.sequence_id] = quality(self.load(sample.sequence_id))
            except (OSError, ValueError, RecursionError) as exc:
                issues[sample.sequence_id] = str(exc)
        return DatasetValidation(reports, issues)

    def export(self, path: Path, *, include_images: bool = False, include_features: bool = True,
               poses: TrainingDataset | None = None) -> Path:
        """Create an atomic ZIP of validated samples with optional JPEGs and features."""
        if path.resolve().is_relative_to(self.root.resolve()):
            raise ValueError("Choose an export destination outside the working dataset")
        catalog = self.list_samples()
        if catalog.issues:
            name, issue = next(iter(catalog.issues.items()))
            raise ValueError(f"Invalid dataset entry {name}: {issue}")
        if not catalog.samples and (poses is None or not poses.samples):
            raise ValueError("There are no training samples to export")
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent, prefix=".export-") as staging:
            temporary = Path(staging) / "dataset.zip"
            manifest: dict[str, Any] = {
                "schema_version": SCHEMA_VERSION, "dataset_type": DATASET_TYPE,
                "language": LANGUAGE, "exported_at": now(),
                "sample_count": len(catalog.samples), "samples": [],
            }
            if include_features:
                manifest["features"] = {
                    "version": FEATURE_VERSION, "hand_order": LANDMARK_NAMES,
                    "pose_order": POSE_LANDMARK_NAMES, "face_order": FACE_LANDMARK_NAMES,
                    "fingertip_pairs": TIPS, "blendshape_order": BLENDSHAPE_ORDER,
                }
            with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=3) as archive:
                if poses is not None:
                    manifest["pose_dataset"] = POSE_DATASET_FILE
                    archive.writestr(POSE_DATASET_FILE, _json(poses.to_dict()))
                for sample in catalog.samples:
                    sequence = self.load(sample.sequence_id)
                    info = sequence.info.to_dict()
                    prefix = f"samples/{sample.sequence_id}"
                    export_images = include_images and sequence.info.options.keep_images
                    info["keep_images"] = export_images
                    archive.writestr(f"{prefix}/{METADATA_FILE}", _json(info))
                    source = self._sample_dir(sample.sequence_id)
                    if export_images or not sequence.info.options.keep_images:
                        archive.write(source / FRAMES_FILE, f"{prefix}/{FRAMES_FILE}")
                    else:
                        with archive.open(f"{prefix}/{FRAMES_FILE}", "w", force_zip64=True) as file:
                            for frame in sequence.frames:
                                file.write(_json(raw_frame_to_dict(frame, None)))
                    if export_images:
                        for frame in sequence.frames:
                            name = _image_name(frame.frame_number)
                            archive.write(source / "images" / name, f"{prefix}/images/{name}", ZIP_STORED)
                    if include_features:
                        with archive.open(f"{prefix}/features.jsonl", "w", force_zip64=True) as file:
                            for features in iter_features(sequence):
                                file.write(_json(features))
                    manifest["samples"].append({"sequence_id": sample.sequence_id, "label": info["label"],
                                                "keep_images": export_images,
                                                "quality": asdict(quality(sequence))})
                archive.writestr(MANIFEST_FILE, _json(manifest))
            os.replace(temporary, path)
        return path
