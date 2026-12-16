from __future__ import annotations

import numpy as np

from signbridge.core.constants import LANDMARK_NAMES
from signbridge.data.training_dataset import TrainingDataset
from signbridge.vision.landmarks import HandData

MAX_POSE_DISTANCE = 0.18
MIN_LABEL_MARGIN = 0.035


def pose_features(hands: tuple[HandData, ...], aspect_ratio: float = 1.0) -> np.ndarray | None:
    if not 1 <= len(hands) <= 2 or any(
        len(hand.landmarks) != len(LANDMARK_NAMES) for hand in hands
    ):
        return None

    ordered = sorted(hands, key=lambda hand: (hand.handedness, hand.landmarks[0].x))
    points = np.array([hand.landmarks for hand in ordered], dtype=np.float64)
    points[..., (0, 2)] *= aspect_ratio
    if not np.isfinite(points).all():
        return None

    wrists = points[:, :1, :]
    offsets = points - wrists
    size = np.max(np.linalg.norm(offsets[..., :2], axis=-1))
    if not np.isfinite(size) or size <= 1e-8:
        return None

    if len(hands) == 2:
        wrist_offset = wrists[:, :, :2] - wrists[:, :, :2].mean(axis=0)
        offsets[..., :2] += wrist_offset
    offsets[..., 2] *= 0.5

    features = offsets.reshape(-1) / size
    return features if np.isfinite(features).all() else None


class PoseMatcher:
    def __init__(self, dataset: TrainingDataset) -> None:
        poses: dict[tuple[int, str | None, bool], list[np.ndarray]] = {}
        labels: dict[tuple[int, str | None, bool], list[str]] = {}
        for sample in dataset.samples:
            features = pose_features(sample.hands, sample.aspect_ratio or 1.0)
            if features is not None:
                key = self._group_key(sample.hands, sample.aspect_ratio is not None)
                poses.setdefault(key, []).append(features)
                labels.setdefault(key, []).append(sample.label)
        self._groups = {
            key: (np.stack(group), np.array(labels[key])) for key, group in poses.items()
        }

    @staticmethod
    def _group_key(hands: tuple[HandData, ...], corrected: bool) -> tuple[int, str | None, bool]:
        side = hands[0].handedness if len(hands) == 1 else None
        return len(hands), side, corrected

    @property
    def has_usable_poses(self) -> bool:
        return bool(self._groups)

    def match(self, hands: tuple[HandData, ...], aspect_ratio: float | None = None) -> str | None:
        distance_groups = []
        label_groups = []
        for corrected in (False, True):
            group = self._groups.get(self._group_key(hands, corrected))
            if group is None or (corrected and aspect_ratio is None):
                continue
            features = pose_features(hands, (aspect_ratio or 1.0) if corrected else 1.0)
            if features is not None:
                poses, labels = group
                distance_groups.append(np.sqrt(np.mean(np.square(poses - features), axis=1)))
                label_groups.append(labels)
        if not distance_groups:
            return None

        distances = np.concatenate(distance_groups)
        labels = np.concatenate(label_groups)
        nearest = int(distances.argmin())
        best = distances[nearest]
        if best > MAX_POSE_DISTANCE:
            return None

        label = labels[nearest]
        if np.any((labels != label) & (distances < best + MIN_LABEL_MARGIN)):
            return None
        return str(label)
