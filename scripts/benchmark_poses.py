"""Compare still-pose recognizers on the same annotated, held-out local clips."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from signbridge.core.config import AppConfig
from signbridge.data.training_archive import load_training_dataset
from signbridge.vision.face_tracker import FaceTracker
from signbridge.vision.hand_tracker import HandTracker
from signbridge.vision.pipeline import TrackingPipeline
from signbridge.vision.pose_matcher import PoseMatcher
from signbridge.vision.pose_model import PoseDecision, PoseRecognitionModel, default_pose_model_path
from signbridge.vision.pose_tracker import PoseTracker


class Measurements:
    def __init__(self, *, diagnostics: bool = False) -> None:
        self.expected: Counter[str] = Counter()
        self.predicted: Counter[str] = Counter()
        self.correct: Counter[str] = Counter()
        self.false_events = 0
        self.annotated_seconds = 0.0
        self.previous_false: str | None = None
        self.times: list[float] = []
        self.decisions: Counter[tuple[str | None, PoseDecision]] | None = Counter() if diagnostics else None

    def add(
        self, expected: str | None, predicted: str | None, seconds: float,
        decision: PoseDecision | None = None,
    ) -> None:
        if self.decisions is not None and decision is not None:
            self.decisions[expected, decision] += 1
        self.annotated_seconds += seconds
        if expected is not None:
            self.expected[expected] += 1
        if predicted is not None:
            self.predicted[predicted] += 1
            if predicted == expected:
                self.correct[predicted] += 1
        false = predicted if predicted != expected else None
        if false is not None and false != self.previous_false:
            self.false_events += 1
        self.previous_false = false

    def report(self, pipeline_seconds: float) -> dict:
        report = {
            "labels": {
                label: {
                    "expected_frames": self.expected[label],
                    "precision": self.correct[label] / self.predicted[label] if self.predicted[label] else None,
                    "recall": self.correct[label] / self.expected[label] if self.expected[label] else None,
                }
                for label in sorted(self.expected.keys() | self.predicted.keys())
            },
            "annotated_seconds": self.annotated_seconds,
            "false_labels_per_minute": 60 * self.false_events / self.annotated_seconds,
            "recognition_ms_p95": float(np.percentile(self.times, 95)) * 1000,
            "tracking_and_recognition_fps": len(self.times) / (pipeline_seconds + sum(self.times)),
        }
        if self.decisions is not None:
            report["decision_diagnostics"] = [
                {"expected": expected, "top_label": decision.top_label, "prediction": decision.prediction,
                 "reason": decision.reason, "frames": count}
                for (expected, decision), count in self.decisions.most_common()
            ]
        return report


def read_clips(manifest: Path):
    entries = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(entries, list) or not entries:
        raise ValueError("The manifest needs a list of clips with annotated segments.")
    for entry in entries:
        clip = manifest.parent / entry["clip"]
        segments = sorted(
            ((item["start"], item["end"], item["label"]) for item in entry["segments"]),
            key=lambda item: item[0],
        )
        last_end = 0
        for start, end, label in segments:
            if (type(start) is not int or type(end) is not int or not last_end < start <= end
                    or (label is not None and (not isinstance(label, str) or not label.strip()))):
                raise ValueError("Use non-overlapping inclusive frame ranges with a label or null.")
            last_end = end
        if not segments:
            raise ValueError(f"No annotated frames for {clip}.")
        yield clip, segments


def replay(clip, segments, config, recognizers, metrics) -> float:
    with ExitStack() as stack:
        video = cv2.VideoCapture(str(clip))
        stack.callback(video.release)
        if not video.isOpened():
            raise ValueError(f"OpenCV could not open {clip}.")
        fps = video.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"No usable frame rate for {clip}.")
        hand = stack.enter_context(HandTracker(config))
        pose = stack.enter_context(PoseTracker(config)) if config.pose_model_path.is_file() else None
        face = stack.enter_context(FaceTracker(config)) if config.face_model_path.is_file() else None
        pipeline = TrackingPipeline(hand, pose, face)
        number = segment = 0
        last_ms = -1
        pipeline_seconds = 0.0
        for values in metrics.values():
            values.previous_false = None
        while True:
            ok, image = video.read()
            if not ok:
                break
            capture_ms = max(last_ms + 1, round(1000 * number / fps))
            last_ms = capture_ms
            number += 1
            started = perf_counter()
            frame = pipeline.process(image, capture_ms, capture_ms / 1000)
            pipeline_seconds += perf_counter() - started
            while segment < len(segments) and number > segments[segment][1]:
                segment += 1
            annotated = segment < len(segments) and number >= segments[segment][0]
            for name, recognizer in recognizers.items():
                values = metrics[name]
                started = perf_counter()
                if isinstance(recognizer, PoseRecognitionModel):
                    decision = recognizer.diagnose(frame.hands, frame.aspect_ratio)
                    predicted = decision.prediction
                else:
                    decision = None
                    predicted = recognizer.match(frame.hands, frame.aspect_ratio)
                values.times.append(perf_counter() - started)
                if annotated:
                    values.add(segments[segment][2], predicted, 1 / fps, decision)
                else:
                    values.previous_false = None
        if number < segments[-1][1]:
            raise ValueError(f"Annotations extend past the last decoded frame of {clip}.")
        return pipeline_seconds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="SignBridge dataset used for training")
    parser.add_argument("manifest", type=Path, help="JSON manifest for independent evaluation clips")
    parser.add_argument("--model", type=Path, default=default_pose_model_path(), help="Saved still-pose model")
    parser.add_argument("--settings", type=Path, default=AppConfig.default_path(), help="SignBridge settings JSON")
    args = parser.parse_args()
    try:
        dataset = load_training_dataset(args.dataset, include_sequences=False).poses
        baseline = PoseMatcher(dataset)
        if not baseline.has_usable_poses:
            raise ValueError("The dataset has no usable pose examples.")
        recognizers = {"examples": baseline, "model": PoseRecognitionModel.load(args.model)}
        metrics = {name: Measurements(diagnostics=name == "model") for name in recognizers}
        config = AppConfig.load(args.settings)
        seconds = sum(replay(clip, segments, config, recognizers, metrics)
                      for clip, segments in read_clips(args.manifest))
        print(json.dumps({name: values.report(seconds) for name, values in metrics.items()},
                         ensure_ascii=False, indent=2))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
