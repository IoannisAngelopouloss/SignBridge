"""Replay a local clip through SignBridge and compare hand tracking settings."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict, deque
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from signbridge.core.config import AppConfig
from signbridge.core.constants import LANDMARK_NAMES
from signbridge.vision.face_tracker import FaceTracker
from signbridge.vision.hand_stabilizer import WATCH_POINTS, HandOverlayStabilizer
from signbridge.vision.hand_tracker import HandTracker
from signbridge.vision.pipeline import TrackingPipeline
from signbridge.vision.pose_tracker import PoseTracker


@dataclass(frozen=True)
class Segment:
    start: int
    end: int
    hands: int
    action: str


def annotations(path: Path | None) -> tuple[list[Segment], dict]:
    if path is None:
        return [], {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Annotations must be a JSON object")
    segments = [Segment(**item) for item in data.get("segments", [])]
    segments.sort(key=lambda segment: segment.start)
    last_end = 0
    for segment in segments:
        if (any(type(value) is not int for value in (segment.start, segment.end, segment.hands))
                or segment.start <= last_end or segment.end < segment.start
                or not 0 <= segment.hands <= 2 or segment.action not in ("still", "motion", "other")):
            raise ValueError(
                "Segments need non-overlapping inclusive frame ranges, a hand count of 0–2, "
                "and an action of still, motion or other"
            )
        last_end = segment.end
    points = defaultdict(list)
    for item in data.get("joints", []):
        x, y = item["xy"]
        if (type(item["frame"]) is not int or item["frame"] < 1
                or item["side"] not in ("Left", "Right")
                or not (0 <= x <= 1 and 0 <= y <= 1)):
            raise ValueError("Joint annotations need a positive frame, a hand side and normalized XY")
        points[item["frame"]].append((item["side"], LANDMARK_NAMES.index(item["joint"]), x, y))
    return segments, dict(points)


def cases(config: AppConfig, compare: bool):
    yield "baseline", config
    if compare:
        # Compare one knob at a time, in a known direction, even for custom baselines.
        for field, offset in (("min_detection_confidence", -0.10),
                              ("min_presence_confidence", -0.10),
                              ("min_tracking_confidence", 0.10)):
            value = round(min(1.0, max(0.0, getattr(config, field) + offset)), 2)
            if value != getattr(config, field):
                yield field, replace(config, **{field: value})


class Measurements:
    def __init__(self) -> None:
        self.observed = self.expected = self.missed = self.extra = 0
        self.jitter = ([], [])
        self.errors = ([], [])
        self.joints_expected = 0
        self.history = deque(maxlen=4)
        self.motion_errors = np.zeros(4)
        self.motion_windows = 0
        self.previous_segment = None

    def add(self, raw, stabilized, segment, joints) -> None:
        self.observed += bool(raw.hands)
        if segment is not None:
            self.expected += 1
            self.missed += max(0, segment.hands - len(raw.hands))
            self.extra += max(0, len(raw.hands) - segment.hands)

        aspect = raw.aspect_ratio
        raw_hands, smooth_hands = (self._hands(frame) for frame in (raw, stabilized))
        for side, index, x, y in joints:
            self.joints_expected += 1
            if side in raw_hands:
                target = (x * aspect, y)
                for errors, hands in zip(self.errors, (raw_hands, smooth_hands)):
                    errors.append(float(np.linalg.norm(hands[side][index] - target)))

        if segment is not self.previous_segment:
            self.history.clear()
        self.previous_segment = segment
        if segment is None or segment.action == "other":
            return
        if segment.action == "still" and self.history:
            for samples, before, current in zip(self.jitter, self.history[-1], (raw_hands, smooth_hands)):
                for side in before.keys() & current.keys():
                    samples.extend(np.linalg.norm((current[side] - before[side])[list(WATCH_POINTS)], axis=1))
        self.history.append((raw_hands, smooth_hands))
        if segment.action == "motion" and len(self.history) == self.history.maxlen:
            for side, current in smooth_hands.items():
                if all(side in before for before, _ in self.history):
                    for lag, (before, _) in enumerate(reversed(self.history)):
                        diff = (current - before[side])[list(WATCH_POINTS)]
                        self.motion_errors[lag] += np.square(diff).sum()
                    self.motion_windows += 1

    @staticmethod
    def _hands(frame):
        return {
            hand.handedness: np.asarray(hand.landmarks)[:, :2] * (frame.aspect_ratio, 1)
            for hand in frame.hands
            if sum(other.handedness == hand.handedness for other in frame.hands) == 1
        }

    def report(self) -> dict:
        return {
            "frames_with_hands": self.observed,
            "annotated_frames": self.expected,
            "missed_hands": self.missed if self.expected else None,
            "extra_hands": self.extra if self.expected else None,
            "annotated_joints": self.joints_expected,
            "matched_joints": len(self.errors[0]),
            "joint_error_mean_raw_and_stabilized": [
                round(float(np.mean(values)), 6) if values else None for values in self.errors
            ],
            "still_jitter_p95_raw_and_stabilized": [
                round(float(np.percentile(values, 95)), 6) if values else None for values in self.jitter
            ],
            "motion_lag_estimate_frames": int(self.motion_errors.argmin()) if self.motion_windows else None,
            "motion_lag_windows": self.motion_windows,
        }


def replay(clip: Path, config: AppConfig, segments: list[Segment], joints: dict) -> dict:
    with ExitStack() as stack:
        video = cv2.VideoCapture(str(clip))
        stack.callback(video.release)
        if not video.isOpened():
            raise ValueError(f"OpenCV could not open {clip}")
        fps = video.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("The clip has no usable frame rate")
        hand = stack.enter_context(HandTracker(config))
        pose = stack.enter_context(PoseTracker(config)) if config.pose_model_path.is_file() else None
        face = stack.enter_context(FaceTracker(config)) if config.face_model_path.is_file() else None
        pipeline = TrackingPipeline(hand, pose, face)
        stabilizer = HandOverlayStabilizer()
        metrics = Measurements()
        times = []
        index = 0
        last_ms = -1
        while True:
            ok, image = video.read()
            if not ok:
                break
            height, width = image.shape[:2]
            number = len(times) + 1
            position = video.get(cv2.CAP_PROP_POS_MSEC)
            if math.isfinite(position) and position >= 0 and round(position) > last_ms:
                capture_ms = round(position)
            else:
                capture_ms = 0 if last_ms < 0 else last_ms + max(1, round(1000 / fps))
            last_ms = capture_ms

            start = time.perf_counter()
            raw = pipeline.process(image, capture_ms, capture_ms / 1000)
            times.append(time.perf_counter() - start)
            while index < len(segments) and number > segments[index].end:
                index += 1
            segment = segments[index] if index < len(segments) and number >= segments[index].start else None
            metrics.add(raw, stabilizer.update(raw), segment, joints.get(number, ()))

        if not times:
            raise ValueError(f"No frames decoded from {clip}")
        if (segments and segments[-1].end > len(times)) or (joints and max(joints) > len(times)):
            raise ValueError("Annotations extend past the last decoded frame")
        return {
            "frames": len(times),
            "resolution": [width, height],
            "clip_fps": fps,
            "pipeline_ms_p95": round(float(np.percentile(times, 95)) * 1000, 2),
            "pipeline_fps": round(len(times) / sum(times), 1),
            "enabled_trackers": ["hand", *(["body"] if pose else []), *(["face"] if face else [])],
            "hand_thresholds": {
                "detection": config.min_detection_confidence,
                "presence": config.min_presence_confidence,
                "tracking": config.min_tracking_confidence,
            },
            **metrics.report(),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path, help="Local video file")
    parser.add_argument("--annotations", type=Path, help="JSON with expected hands and optional joint positions")
    parser.add_argument("--settings", type=Path, default=AppConfig.default_path(),
                        help="Settings JSON (by default, the app's saved settings if present)")
    parser.add_argument("--compare", action="store_true", help="Try three one-at-a-time threshold changes")
    args = parser.parse_args()
    try:
        if not args.clip.is_file():
            raise ValueError("Choose an existing local video file")
        segments, joints = annotations(args.annotations)
        config = AppConfig.load(args.settings)
        report = {name: replay(args.clip, candidate, segments, joints)
                  for name, candidate in cases(config, args.compare)}
    except (OSError, ValueError, RuntimeError, TypeError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
