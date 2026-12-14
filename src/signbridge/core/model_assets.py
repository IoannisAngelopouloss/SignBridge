"""Download the pinned MediaPipe models to a writable directory."""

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

POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)
FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
MODEL_CHECKSUMS = {
    MODEL_URL: MODEL_SHA256,
    POSE_MODEL_URL: "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a",
    FACE_MODEL_URL: "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
}


def is_current_model(path: Path, url: str = MODEL_URL) -> bool:
    try:
        with path.open("rb") as file:
            digest = hashlib.sha256()
            for chunk in iter(lambda: file.read(64 * 1024), b""):
                digest.update(chunk)
            return digest.hexdigest() == MODEL_CHECKSUMS[url]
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
        if url in MODEL_CHECKSUMS and not is_current_model(part, url):
            raise RuntimeError("The downloaded model did not match the expected checksum.")
        part.replace(dest)
    finally:
        if part is not None:
            part.unlink(missing_ok=True)
