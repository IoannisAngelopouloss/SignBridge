"""Download the pinned MediaPipe hand model to a writable directory."""

import hashlib
import tempfile
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"


def is_current_model(path: Path) -> bool:
    try:
        with path.open("rb") as file:
            digest = hashlib.sha256()
            for chunk in iter(lambda: file.read(64 * 1024), b""):
                digest.update(chunk)
            return digest.hexdigest() == MODEL_SHA256
    except FileNotFoundError:
        return False


def download_model(dest: Path, url: str = MODEL_URL, *,
                   cancelled: Callable[[], bool] | None = None) -> None:
    if cancelled and cancelled():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = None
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "SignBridge-setup/0.1"})
        with urllib.request.urlopen(request, timeout=30) as response:
            with tempfile.NamedTemporaryFile(dir=dest.parent, suffix=".part", delete=False) as file:
                part = Path(file.name)
                while True:
                    if cancelled and cancelled():
                        return
                    chunk = response.read(64 * 1024)
                    if not chunk:
                        break
                    file.write(chunk)
        if cancelled and cancelled():
            return
        if part.stat().st_size < 1_000_000 or not zipfile.is_zipfile(part):
            raise RuntimeError("The downloaded file is not a valid .task model bundle.")
        if url == MODEL_URL and not is_current_model(part):
            raise RuntimeError("The downloaded hand model did not match the expected checksum.")
        part.replace(dest)
    finally:
        if part is not None:
            part.unlink(missing_ok=True)
