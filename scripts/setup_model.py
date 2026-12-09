#!/usr/bin/env python3
"""Download the MediaPipe Hand Landmarker model into assets/models/.

This is the only step of SignBridge that needs internet access. The model is
Google's official float16 bundle, as referenced from the MediaPipe docs:
https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker

Usage:
    python scripts/setup_model.py            # download if missing
    python scripts/setup_model.py --force    # re-download
"""

from __future__ import annotations

import argparse
import sys
import urllib.error
from pathlib import Path

from signbridge.core.model_assets import MODEL_URL, download_model

DEFAULT_DEST = Path(__file__).resolve().parents[1] / "assets" / "models" / "hand_landmarker.task"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    parser.add_argument("--url", default=MODEL_URL, help="override the model URL")
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST, help="output path")
    args = parser.parse_args()

    if args.dest.is_file() and not args.force:
        print(f"Model already present: {args.dest} ({args.dest.stat().st_size / 1e6:.1f} MB)")
        return 0
    print(f"Downloading hand landmarker model\n  from {args.url}\n  to   {args.dest}")
    try:
        download_model(args.dest, args.url)
    except (urllib.error.URLError, TimeoutError, RuntimeError, OSError) as exc:
        print(f"\nDownload failed: {exc}", file=sys.stderr)
        print("Check your internet connection / proxy, or download the file manually from the URL "
              "above and place it at the destination path.", file=sys.stderr)
        return 1
    print(f"Done: {args.dest} ({args.dest.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
