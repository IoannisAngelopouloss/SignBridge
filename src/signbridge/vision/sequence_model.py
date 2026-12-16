"""Fit motion classifiers from ordered, normalized landmark sequences."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from math import sqrt

import numpy as np

from signbridge.core.constants import NUM_LANDMARKS
from signbridge.data.sequence import SigningSequence
from signbridge.vision.sequence_matcher import (
    MAX_DURATION_MS, MIN_DURATION_MS, MIN_MOTION, SPEED_WINDOWS, STEPS,
    SequenceStream, SequenceTemplate, _movement, _Timeline,
)

MIN_SEQUENCES = 3
VALUES_PER_HAND = NUM_LANDMARKS * 3 + 2
DIMENSIONS = STEPS * 2 * VALUES_PER_HAND
MIN_MARGIN = 0.18
MAX_RADIUS = 0.27
HAND_PATTERNS = {"left": (True, False), "right": (False, True), "both": (True, True)}
PATTERN_NAMES = {"left": "Left hand", "right": "Right hand", "both": "Both hands"}


def _vector(values: np.ndarray, present: np.ndarray, sides: tuple[bool, bool]) -> np.ndarray:
    return np.where(present[..., None], values, 0).ravel() / sqrt(STEPS * sum(sides))


def _visible(present: np.ndarray, sides: tuple[bool, bool]) -> bool:
    active = present[:, list(sides)]
    return bool(active[-1].all() and (active.sum(axis=0) >= 0.8 * STEPS).all())


def model_array(raw: dict, key: str, shape: tuple[int, ...]) -> np.ndarray:
    try:
        values = np.asarray(raw.get(key), dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid recognition model {key}.") from exc
    if (values.shape != shape or not np.isfinite(values).all()
            or np.max(np.abs(values)) > 1e6):
        raise ValueError(f"Invalid recognition model {key}.")
    return values


@dataclass(frozen=True)
class SequenceModelGroup:
    labels: tuple[str, ...]
    weights: np.ndarray
    bias: np.ndarray
    centers: np.ndarray
    radii: np.ndarray
    durations: tuple[int, ...]
    minimum_motion: np.ndarray


@dataclass(frozen=True)
class SequenceRecognitionModel:
    groups: dict[str, SequenceModelGroup]

    @property
    def label_count(self) -> int:
        return len({label for group in self.groups.values() for label in group.labels})

    def to_dict(self) -> dict:
        return {key: {
            "labels": group.labels,
            "weights": group.weights.tolist(),
            "bias": group.bias.tolist(),
            "centers": group.centers.tolist(),
            "radii": group.radii.tolist(),
            "durations": group.durations,
            "minimum_motion": group.minimum_motion.tolist(),
        } for key, group in self.groups.items()}

    @classmethod
    def from_dict(cls, data: object) -> SequenceRecognitionModel:
        if not isinstance(data, dict) or not data or data.keys() - HAND_PATTERNS.keys():
            raise ValueError("Invalid sequence model groups.")
        groups = {}
        for key, raw in data.items():
            if not isinstance(raw, dict):
                raise ValueError("Invalid sequence model group.")
            labels = raw.get("labels")
            durations = raw.get("durations")
            if (not isinstance(labels, list) or not labels
                    or not all(isinstance(label, str) and label.strip() for label in labels)
                    or len(set(labels)) != len(labels)
                    or not isinstance(durations, list) or len(durations) != len(labels)
                    or not all(type(ms) is int and MIN_DURATION_MS <= ms <= MAX_DURATION_MS for ms in durations)):
                raise ValueError("Invalid sequence model labels or durations.")
            classes = len(labels)
            radii = model_array(raw, "radii", (classes,))
            motion = model_array(raw, "minimum_motion", (classes,))
            if np.any((radii <= 0) | (radii > MAX_RADIUS)) or np.any(motion < MIN_MOTION):
                raise ValueError("Invalid sequence model rejection settings.")
            groups[key] = SequenceModelGroup(
                tuple(labels), model_array(raw, "weights", (DIMENSIONS, classes)),
                model_array(raw, "bias", (classes,)), model_array(raw, "centers", (classes, DIMENSIONS)),
                radii, tuple(durations), motion,
            )
        return cls(groups)


class LearnedSequenceMatcher(SequenceStream):
    """Classify recent motion windows and reject ambiguous or unfamiliar motion."""

    def __init__(self, model: SequenceRecognitionModel) -> None:
        self._groups = {HAND_PATTERNS[key]: group for key, group in model.groups.items()}
        self._windows = {
            sides: sorted({round(ms * factor) for ms in group.durations for factor in SPEED_WINDOWS})
            for sides, group in self._groups.items()
        }
        super().__init__(max(ms for group in model.groups.values() for ms in group.durations))

    def _score(self, timeline: _Timeline, now: int) -> str | None:
        sides = tuple(bool(side) for side in timeline.scales[-1])
        group = self._groups.get(sides)
        if group is None:
            return None
        scores: dict[str, float] = {}
        for window in self._windows[sides]:
            start = now - window
            if start < timeline.times[0] - 25:
                continue
            values, present = timeline.sample(max(start, int(timeline.times[0])), now, sides)
            if not _visible(present, sides):
                continue
            vector = _vector(values, present, sides)
            logits = np.einsum("i,ij->j", vector, group.weights) + group.bias
            best = int(logits.argmax())
            if len(logits) > 1 and logits[best] - np.partition(logits, -2)[-2] < MIN_MARGIN:
                continue
            duration = group.durations[best]
            if (not round(duration * min(SPEED_WINDOWS)) <= window <= round(duration * max(SPEED_WINDOWS))
                    or _movement(values, present) < group.minimum_motion[best]):
                continue
            delta = vector - group.centers[best]
            distance = np.linalg.norm(delta)
            ending = delta.reshape(STEPS, 2, VALUES_PER_HAND)[-1] * sqrt(STEPS * sum(sides))
            if distance > group.radii[best] or np.linalg.norm(ending, axis=1).max() > 0.22:
                continue
            label = group.labels[best]
            scores[label] = min(scores.get(label, float("inf")), float(distance))
        ranked = sorted(scores.items(), key=lambda item: item[1])
        if ranked and (len(ranked) == 1 or ranked[1][1] - ranked[0][1] >= 0.035):
            return ranked[0][0]
        return None


@dataclass(frozen=True)
class SequenceTrainingReport:
    counts: dict[str, Counter[str]]
    skipped: Counter[str]

    def summary(self) -> str:
        lines = []
        for key, counts in self.counts.items():
            lines.append(f"{PATTERN_NAMES[key]}:")
            for label, count in sorted(counts.items()):
                status = (f"needs {MIN_SEQUENCES - count} more" if count < MIN_SEQUENCES
                          else "used for training")
                lines.append(f"  {label}: {count} usable · {status}")
        for label, count in sorted(self.skipped.items()):
            lines.append(f"  {label}: {count} skipped (unreadable or insufficient visible motion)")
        return "\n".join(lines) if lines else "No signing sequences."


def _fit_group(labels: tuple[str, ...], samples: dict[str, list[SequenceTemplate]],
               sides: tuple[bool, bool]) -> SequenceModelGroup:
    blocks = [np.stack([_vector(item.values, item.present, sides) for item in samples[label]])
              for label in labels]
    centers = np.stack([block.mean(axis=0) for block in blocks])
    radii = np.clip([np.linalg.norm(block - center, axis=1).max() + 0.10
                     for block, center in zip(blocks, centers)], 0.13, MAX_RADIUS)
    durations = tuple(int(np.median([item.duration for item in samples[label]])) for label in labels)
    motion = np.array([max(MIN_MOTION, 0.8 * min(item.motion for item in samples[label])) for label in labels])

    # Class-balanced ridge fit. Use the smaller of sample space and feature space.
    classes = len(labels)
    weights = np.zeros((DIMENSIONS, classes))
    mean = centers.mean(axis=0)
    if classes > 1:
        x = np.concatenate([(block - mean) / sqrt(classes * len(block)) for block in blocks])
        if len(x) < DIMENSIONS:
            targets = np.concatenate([
                np.tile((row - 1 / classes) / sqrt(classes * len(block)), (len(block), 1))
                for row, block in zip(np.eye(classes), blocks)
            ])
            gram = x @ x.T
            gram.flat[::len(x) + 1] += 0.01
            weights = x.T @ np.linalg.solve(gram, targets)
        else:
            gram = x.T @ x
            gram.flat[::DIMENSIONS + 1] += 0.01
            weights = np.linalg.solve(gram, (centers - mean).T / classes)
    return SequenceModelGroup(labels, weights, 1 / classes - mean @ weights, centers, radii, durations, motion)


def train_sequence_model(
    sequences: Iterable[SigningSequence], *, unreadable: Counter[str] | None = None,
) -> tuple[SequenceRecognitionModel | None, SequenceTrainingReport]:
    samples: dict[str, dict[str, list[SequenceTemplate]]] = defaultdict(lambda: defaultdict(list))
    skipped = unreadable if unreadable is not None else Counter()
    seen = set()
    for sequence in sequences:
        if sequence.info.sequence_id in seen:
            continue
        seen.add(sequence.info.sequence_id)
        template = SequenceTemplate.from_sequence(sequence)
        if template is not None:
            sides = tuple(bool(side) for side in template.present.any(axis=0))
            if _visible(template.present, sides):
                key = next(key for key, pattern in HAND_PATTERNS.items() if pattern == sides)
                samples[key][template.label].append(template)
                continue
        skipped[sequence.info.options.label] += 1
    groups = {}
    counts = {}
    for key in HAND_PATTERNS:
        if key in samples:
            by_label = samples[key]
            counts[key] = Counter({label: len(items) for label, items in by_label.items()})
            labels = tuple(sorted(label for label, count in counts[key].items() if count >= MIN_SEQUENCES))
            if labels:
                groups[key] = _fit_group(labels, by_label, HAND_PATTERNS[key])
    report = SequenceTrainingReport(counts, skipped)
    return SequenceRecognitionModel(groups) if groups else None, report
