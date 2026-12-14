"""JSON and CSV export. Files are streamed to disk and written atomically."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Sequence

from signbridge.core.constants import MULTIMODAL_SCHEMA_VERSION
from signbridge.data.atomic import atomic_text_file
from signbridge.data.schemas import (
    CSV_COLUMNS,
    EXTENDED_CSV_FIELDS,
    SessionMetadata,
    frame_to_csv_rows,
    frame_to_dict,
)
from signbridge.vision.landmarks import FrameData


def export_json(frames: Sequence[FrameData], metadata: SessionMetadata, path: Path | str) -> Path:
    """Write ``{"schema_version", "metadata", "frames": [...]}`` as UTF-8 JSON."""
    path = Path(path)
    meta = metadata.to_dict()
    modalities = meta["modalities"]
    for name in ("pose", "faces"):
        if name not in modalities and any(getattr(frame, name) for frame in frames):
            modalities.append(name)
    if "pose" in modalities or "faces" in modalities:
        meta["schema_version"] = MULTIMODAL_SCHEMA_VERSION
    meta["frame_count"] = len(frames)
    with atomic_text_file(path) as fh:
        fh.write('{\n"schema_version": %s,\n"metadata": %s,\n"frames": [\n'
                 % (json.dumps(meta["schema_version"]), json.dumps(meta, indent=2)))
        for i, frame in enumerate(frames):
            if i:
                fh.write(",\n")
            fh.write(json.dumps(frame_to_dict(frame), separators=(",", ":")))
        fh.write("\n]\n}\n")
    return path


def export_csv(frames: Sequence[FrameData], path: Path | str) -> Path:
    """Write one row per landmark (long format). Frames without landmarks produce
    no rows; use the JSON export when empty frames matter."""
    path = Path(path)
    extended = any(frame.has_extended_landmarks for frame in frames)
    with atomic_text_file(path) as fh:
        writer = csv.writer(fh)
        writer.writerow(CSV_COLUMNS + (EXTENDED_CSV_FIELDS if extended else ()))
        for frame in frames:
            writer.writerows(frame_to_csv_rows(frame, extended=extended))
    return path
