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
import urllib.request
import zipfile
from pathlib import Path

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
DEFAULT_DEST = Path(__file__).resolve().parents[1] / "assets" / "models" / "hand_landmarker.task"
MIN_EXPECTED_BYTES = 1_000_000  # the real file is several MB; guards against HTML error pages


def download(url: str, dest: Path) -> None:
    """Download ``url`` to ``dest`` via a temporary ``.part`` file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "SignBridge-setup/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp, open(part, "wb") as out:
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            while chunk := resp.read(64 * 1024):
                out.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r  {done / 1e6:5.1f} / {total / 1e6:.1f} MB", end="", flush=True)
        print()
        if part.stat().st_size < MIN_EXPECTED_BYTES:
            raise RuntimeError(f"Downloaded file is only {part.stat().st_size} bytes; refusing to use it.")
        if not zipfile.is_zipfile(part):
            print("  warning: file is not a ZIP bundle as expected for a .task model.")
        part.replace(dest)
    except BaseException:
        part.unlink(missing_ok=True)
        raise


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
        download(args.url, args.dest)
    except (urllib.error.URLError, TimeoutError, RuntimeError, OSError) as exc:
        print(f"\nDownload failed: {exc}", file=sys.stderr)
        print("Check your internet connection / proxy, or download the file manually from the URL "
              "above and place it at the destination path.", file=sys.stderr)
        return 1
    print(f"Done: {args.dest} ({args.dest.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
