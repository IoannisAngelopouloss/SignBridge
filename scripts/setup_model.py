#!/usr/bin/env python3
"""Download the pinned MediaPipe hand, pose and face models into assets/models/."""

from __future__ import annotations

import argparse
import sys
import urllib.error
from pathlib import Path

from signbridge.core.config import DEFAULT_MODEL_PATH, FACE_MODEL_NAME, POSE_MODEL_NAME
from signbridge.core.model_assets import (
    FACE_MODEL_URL, MODEL_CHECKSUMS, MODEL_URL, POSE_MODEL_URL, download_model, is_current_model,
)

MODELS = {
    "hand": (DEFAULT_MODEL_PATH, MODEL_URL),
    "pose": (DEFAULT_MODEL_PATH.with_name(POSE_MODEL_NAME), POSE_MODEL_URL),
    "face": (DEFAULT_MODEL_PATH.with_name(FACE_MODEL_NAME), FACE_MODEL_URL),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    parser.add_argument("--model", choices=MODELS, help="download only this model")
    parser.add_argument("--url", help="override the URL for one model (defaults to hand)")
    parser.add_argument("--dest", type=Path, help="override the path for one model (defaults to hand)")
    args = parser.parse_args()
    selected = args.model or ("hand" if args.url or args.dest else None)
    for name in (selected,) if selected else MODELS:
        default_path, default_url = MODELS[name]
        dest, url = args.dest or default_path, args.url or default_url
        try:
            current = (is_current_model(dest, url) if url in MODEL_CHECKSUMS else dest.is_file())
            if current and not args.force:
                print(f"Model already present: {dest}")
                continue
            print(f"Downloading {name} landmarker model\n  from {url}\n  to   {dest}")
            download_model(dest, url)
        except (urllib.error.URLError, TimeoutError, RuntimeError, OSError) as exc:
            print(f"Could not download {name} model: {exc}", file=sys.stderr)
            return 1
        print(f"Done: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
