"""Fit static pose classifiers and store the portable recognition model."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from signbridge.core.config import user_data_dir
from signbridge.core.constants import NUM_LANDMARKS
from signbridge.data.atomic import atomic_text_file
from signbridge.data.training_dataset import LabeledPose, TrainingDataset
from signbridge.vision.landmarks import HandData
from signbridge.vision.pose_matcher import MAX_POSE_DISTANCE, pose_features
from signbridge.vision.sequence_model import SequenceRecognitionModel, model_array

MIN_CAPTURES = 5
MODEL_VERSION = 1
MODEL_TYPE = "signbridge.static_pose"
COMBINED_MODEL_TYPE = "signbridge.recognition"
COMBINED_MODEL_VERSION = 2
MAX_MODEL_BYTES = 8 * 1024 * 1024
REGULARIZATION = 0.01
MIN_SCORE_MARGIN = 0.25


def default_pose_model_path() -> Path:
    return user_data_dir() / "models" / "static_pose.json"


def _features(hands: tuple[HandData, ...], aspect: float) -> np.ndarray | None:
    if not math.isfinite(aspect) or aspect <= 0:
        return None
    sides = {hand.handedness for hand in hands}
    if len(sides) != len(hands) or not sides <= {"Left", "Right"}:
        return None
    return pose_features(hands, aspect)


@dataclass(frozen=True)
class PoseModelGroup:
    labels: tuple[str, ...]
    corrected: bool
    weights: np.ndarray
    bias: np.ndarray
    centers: np.ndarray
    radii: np.ndarray


@dataclass(frozen=True)
class PoseDecision:
    top_label: str | None
    prediction: str | None
    reason: str


@dataclass(frozen=True)
class PoseRecognitionModel:
    groups: dict[int, PoseModelGroup]
    sequence: SequenceRecognitionModel | None = None

    @property
    def label_count(self) -> int:
        return len({label for group in self.groups.values() for label in group.labels})

    def summary(self) -> str:
        if self.sequence is None:
            return f"{self.label_count} labels"
        return f"Still poses: {self.label_count} labels · Moving signs: {self.sequence.label_count}"

    def match(self, hands: tuple[HandData, ...], aspect_ratio: float | None = None) -> str | None:
        return self.diagnose(hands, aspect_ratio).prediction

    def diagnose(self, hands: tuple[HandData, ...], aspect_ratio: float | None = None) -> PoseDecision:
        if not hands:
            return PoseDecision(None, None, "no_hands")
        group = self.groups.get(len(hands))
        if group is None:
            return PoseDecision(None, None, "no_model_for_hand_count")
        if group.corrected and aspect_ratio is None:
            return PoseDecision(None, None, "missing_aspect_ratio")
        features = _features(hands, aspect_ratio if group.corrected else 1.0)
        if features is None:
            return PoseDecision(None, None, "invalid_hand_input")
        scores = features @ group.weights + group.bias
        best = int(scores.argmax())
        top = group.labels[best]
        second = np.partition(scores, -2)[-2]
        if scores[best] - second < MIN_SCORE_MARGIN:
            return PoseDecision(top, None, "low_margin")
        distance = np.sqrt(np.mean(np.square(features - group.centers[best])))
        if distance <= group.radii[best]:
            return PoseDecision(top, top, "accepted")
        return PoseDecision(top, None, "too_far")

    def save(self, path: Path) -> None:
        document = {
            "type": COMBINED_MODEL_TYPE if self.sequence is not None else MODEL_TYPE,
            "version": COMBINED_MODEL_VERSION if self.sequence is not None else MODEL_VERSION,
            "groups": {
                str(count): {
                    "labels": group.labels,
                    "corrected": group.corrected,
                    "weights": group.weights.tolist(),
                    "bias": group.bias.tolist(),
                    "centers": group.centers.tolist(),
                    "radii": group.radii.tolist(),
                }
                for count, group in self.groups.items()
            },
        }
        if self.sequence is not None:
            document["sequence"] = self.sequence.to_dict()
        payload = json.dumps(document, allow_nan=False, separators=(",", ":"))
        if len(payload.encode("utf-8")) > MAX_MODEL_BYTES:
            raise ValueError("The trained recognition model exceeds the size limit.")
        with atomic_text_file(path) as file:
            file.write(payload)

    @classmethod
    def load(cls, path: Path) -> PoseRecognitionModel:
        with path.open("rb") as file:
            payload = file.read(MAX_MODEL_BYTES + 1)
        if len(payload) > MAX_MODEL_BYTES:
            raise ValueError("The saved recognition model exceeds the size limit.")
        data = json.loads(payload)
        if not isinstance(data, dict) or type(data.get("version")) is not int:
            raise ValueError("Unsupported recognition model format.")
        format_key = data.get("type"), data["version"]
        if format_key == (MODEL_TYPE, MODEL_VERSION):
            sequence = None
        elif format_key == (COMBINED_MODEL_TYPE, COMBINED_MODEL_VERSION):
            sequence = SequenceRecognitionModel.from_dict(data.get("sequence"))
        else:
            raise ValueError("Unsupported recognition model format.")
        groups = data.get("groups")
        if not isinstance(groups, dict) or (not groups and sequence is None) or groups.keys() - {"1", "2"}:
            raise ValueError("Invalid pose model groups.")

        result = {}
        for key, raw in groups.items():
            if not isinstance(raw, dict):
                raise ValueError("Invalid pose model group.")
            labels = raw.get("labels")
            if (not isinstance(labels, list) or len(labels) < 2
                    or not all(isinstance(label, str) and label.strip() for label in labels)
                    or len(set(labels)) != len(labels) or type(raw.get("corrected")) is not bool):
                raise ValueError("Invalid pose model labels or feature settings.")
            count, classes = int(key), len(labels)
            dimensions = count * NUM_LANDMARKS * 3
            radii = model_array(raw, "radii", (classes,))
            if np.any((radii <= 0) | (radii > MAX_POSE_DISTANCE)):
                raise ValueError("Invalid pose model distances.")
            result[count] = PoseModelGroup(
                tuple(labels), raw["corrected"],
                model_array(raw, "weights", (dimensions, classes)), model_array(raw, "bias", (classes,)),
                model_array(raw, "centers", (classes, dimensions)), radii,
            )
        return cls(result, sequence)


@dataclass(frozen=True)
class PoseTrainingReport:
    counts: dict[int, dict[str, int]]

    def eligible_labels(self, count: int) -> tuple[str, ...]:
        return tuple(sorted(label for label, captures in self.counts.get(count, {}).items()
                            if captures >= MIN_CAPTURES))

    def summary(self) -> str:
        if not self.counts:
            return "No still pose captures."
        lines = []
        for count, labels in sorted(self.counts.items()):
            hand_count = "1 hand" if count == 1 else "2 hands"
            ready = len(self.eligible_labels(count)) >= 2
            lines.append(f"{hand_count}:" if ready else f"{hand_count}: needs two eligible labels.")
            for label, captures in sorted(labels.items()):
                status = (f"needs {MIN_CAPTURES - captures} more" if captures < MIN_CAPTURES
                          else "used for training" if ready else "enough captures")
                lines.append(f"  {label}: {captures} usable · {status}")
        return "\n".join(lines)


def train_pose_model(dataset: TrainingDataset) -> tuple[PoseRecognitionModel | None, PoseTrainingReport]:
    """Train separately per hand count; repeated saves of a frame count once."""
    counts: dict[int, dict[str, int]] = defaultdict(dict)
    by_capture: dict[tuple[str, float, int], list[LabeledPose]] = defaultdict(list)
    for sample in dataset.samples:
        counts[len(sample.hands)].setdefault(sample.label, 0)
        by_capture[sample.source, round(sample.timestamp, 6), sample.frame_number].append(sample)

    candidates: dict[int, dict[str, list[LabeledPose]]] = defaultdict(lambda: defaultdict(list))
    for captures in by_capture.values():
        # A frame with conflicting labels is ambiguous training data.
        if len({sample.label for sample in captures}) != 1:
            continue
        sample = captures[0]
        count = len(sample.hands)
        if _features(sample.hands, sample.aspect_ratio if sample.aspect_ratio is not None else 1.0) is not None:
            candidates[count][sample.label].append(sample)
            counts[count][sample.label] += 1

    report = PoseTrainingReport(dict(counts))
    groups = {}
    for count, by_label in candidates.items():
        labels = report.eligible_labels(count)
        if len(labels) < 2:
            continue
        corrected = all(sample.aspect_ratio is not None for label in labels for sample in by_label[label])
        blocks = [
            np.stack([_features(sample.hands, sample.aspect_ratio if corrected else 1.0)
                      for sample in by_label[label]])
            for label in labels
        ]
        centers = np.stack([block.mean(axis=0) for block in blocks])
        radii = np.array([np.sqrt(np.mean(np.square(block - center), axis=1)).max()
                          for block, center in zip(blocks, centers)])
        radii = np.clip(radii + 0.03, 0.04, MAX_POSE_DISTANCE)

        # Balanced multiclass ridge regression with an unpenalized intercept.
        x_mean = centers.mean(axis=0)
        gram = REGULARIZATION * np.eye(x_mean.size)
        for block in blocks:
            centered = block - x_mean
            gram += centered.T @ centered / (len(labels) * len(block))
        weights = np.linalg.solve(gram, (centers - x_mean).T / len(labels))
        bias = 1.0 / len(labels) - x_mean @ weights
        groups[count] = PoseModelGroup(labels, corrected, weights, bias, centers, radii)
    return (PoseRecognitionModel(groups) if groups else None), report
