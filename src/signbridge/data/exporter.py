"""JSON and CSV export. Files are streamed to disk and written atomically."""

from __future__ import annotations

import csv
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Iterator, Sequence

from signbridge.data.schemas import (
    CSV_COLUMNS,
    SessionMetadata,
    frame_to_csv_rows,
    frame_to_dict,
)
from signbridge.vision.landmarks import FrameData


@contextmanager
def _atomic_text_file(path: Path) -> Iterator[IO[str]]:
    """Write to a temp file next to ``path`` and rename on success, so a crash
    never leaves a half-written export."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            yield fh
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def export_json(frames: Sequence[FrameData], metadata: SessionMetadata, path: Path | str) -> Path:
    """Write ``{"schema_version", "metadata", "frames": [...]}`` as UTF-8 JSON."""
    path = Path(path)
    meta = metadata.to_dict()
    meta["frame_count"] = len(frames)
    with _atomic_text_file(path) as fh:
        fh.write('{\n"schema_version": %s,\n"metadata": %s,\n"frames": [\n'
                 % (json.dumps(metadata.schema_version), json.dumps(meta, indent=2)))
        for i, frame in enumerate(frames):
            if i:
                fh.write(",\n")
            fh.write(json.dumps(frame_to_dict(frame), separators=(",", ":")))
        fh.write("\n]\n}\n")
    return path


def export_csv(frames: Sequence[FrameData], path: Path | str) -> Path:
    """Write one row per landmark (long format). Frames without hands produce
    no rows; use the JSON export when empty frames matter."""
    path = Path(path)
    with _atomic_text_file(path) as fh:
        writer = csv.writer(fh)
        writer.writerow(CSV_COLUMNS)
        for frame in frames:
            writer.writerows(frame_to_csv_rows(frame))
    return path
