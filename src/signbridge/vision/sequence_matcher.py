"""Match a recent hand trajectory to a complete recorded signing sequence."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from math import isfinite, sqrt

import numpy as np

from signbridge.core.constants import FINGERTIP_INDICES, NUM_LANDMARKS
from signbridge.data.sequence import SigningSequence
from signbridge.vision.landmarks import FrameData

STEPS = 16
MIN_DURATION_MS = 240
MAX_DURATION_MS = 12_000
MAX_GAP_MS = 300
SPEED_WINDOWS = (0.65, 0.8, 1.0, 1.2, 1.5)
MIN_MOTION = 0.09
MAX_DISTANCE = 0.19
LABEL_MARGIN = 0.045
SCORE_INTERVAL_MS = 65
SHAPE_WEIGHTS = np.tile((1.0, 1.0, 0.35), (NUM_LANDMARKS, 1))
SHAPE_WEIGHTS[list(FINGERTIP_INDICES)] *= 2


@dataclass(frozen=True, slots=True)
class _Observation:
    ms: int
    shape: np.ndarray
    wrist: np.ndarray
    scale: np.ndarray


def _observe(frame: FrameData) -> _Observation:
    shape = np.zeros((2, NUM_LANDMARKS * 3))
    wrists = np.zeros((2, 2))
    scales = np.zeros(2)
    aspect = frame.aspect_ratio or 1.0
    assert frame.capture_ms is not None
    if not isfinite(aspect) or aspect <= 0:
        return _Observation(frame.capture_ms, shape, wrists, scales)

    for side, label in enumerate(("Left", "Right")):
        hands = [hand for hand in frame.hands if hand.handedness == label]
        if len(hands) != 1 or len(hands[0].landmarks) != NUM_LANDMARKS:
            continue
        xyz = np.asarray(hands[0].landmarks) * (aspect, 1, aspect)
        if not np.isfinite(xyz).all():
            continue
        offsets = xyz - xyz[0]
        span = float(np.linalg.norm(offsets[[5, 9, 17], :2], axis=-1).mean())
        if not isfinite(span) or span < 1e-6:
            continue
        wrists[side] = xyz[0, :2]
        scales[side] = span
        shape[side] = (offsets * SHAPE_WEIGHTS).ravel() * (0.65 / (span * sqrt(offsets.size)))
    return _Observation(frame.capture_ms, shape, wrists, scales)


def _pack(shape: np.ndarray, wrists: np.ndarray, scales: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    present = scales > 0
    if not present.any():
        return np.concatenate((shape, wrists), axis=-1), present
    first = present.any(axis=1).argmax()
    origin = wrists[first, present[first]].mean(axis=0)
    travel = (wrists - origin) * (0.55 / np.median(scales[present]))
    return np.concatenate((shape, travel), axis=-1), present


class _Timeline:
    def __init__(self, rows: list[_Observation]) -> None:
        self.times = np.asarray([row.ms for row in rows])
        self.shapes = np.stack([row.shape for row in rows])
        self.wrists = np.stack([row.wrist for row in rows])
        self.scales = np.stack([row.scale for row in rows])

    def sample(self, start: int, end: int, sides: tuple[bool, bool] = (True, True)) -> tuple[np.ndarray, np.ndarray]:
        ticks = np.linspace(start, end, STEPS)
        right = self.times.searchsorted(ticks).clip(max=len(self.times) - 1)
        left = (right - 1).clip(min=0)
        span = self.times[right] - self.times[left]
        part = (ticks - self.times[left]) / np.maximum(span, 1)
        near = np.where(part < 0.5, left, right)
        # Never interpolate a hand through an unobserved frame or a long gap.
        blend = ((self.scales[left] > 0) & (self.scales[right] > 0) & (span[:, None] <= MAX_GAP_MS))

        def resample(values: np.ndarray) -> np.ndarray:
            mixed = values[left] + part[:, None, None] * (values[right] - values[left])
            return np.where(blend[:, :, None], mixed, values[near])

        scales = resample(self.scales[:, :, None])[:, :, 0] * sides
        return _pack(resample(self.shapes), resample(self.wrists), scales)


def _movement(values: np.ndarray, present: np.ndarray) -> float:
    return max((
        float(np.linalg.norm(path - path[0], axis=1).max())
        for side in range(2) if (path := values[present[:, side], side]).size
    ), default=0.0)


@dataclass(frozen=True, slots=True)
class SequenceTemplate:
    label: str
    duration: int
    values: np.ndarray
    present: np.ndarray
    motion: float

    @classmethod
    def from_sequence(cls, sequence: SigningSequence) -> SequenceTemplate | None:
        best: SequenceTemplate | None = None
        run: list[_Observation] = []

        def consider(rows: list[_Observation]) -> None:
            nonlocal best
            visible = [i for i, row in enumerate(rows) if row.scale.any()]
            if len(visible) < 4:
                return
            timeline = _Timeline(rows[visible[0]:visible[-1] + 1])
            values, mask = _pack(timeline.shapes, timeline.wrists, timeline.scales)

            def away_from(index: int) -> np.ndarray:
                return ((np.linalg.norm(values - values[index], axis=-1) > 0.09)
                        & mask & mask[index]).any(axis=1)

            # Trim waiting around the recorded sign while keeping its start and end poses.
            leading = np.flatnonzero(away_from(0))
            trailing = np.flatnonzero(away_from(-1))
            start_index = max(0, int(leading[0]) - 1) if leading.size else 0
            end_index = min(len(values) - 1, int(trailing[-1]) + 1) if trailing.size else len(values) - 1
            if end_index - start_index < 3 or timeline.times[end_index] - timeline.times[start_index] < MIN_DURATION_MS:
                start_index, end_index = 0, len(values) - 1
            start, end = int(timeline.times[start_index]), int(timeline.times[end_index])
            duration = end - start
            if not MIN_DURATION_MS <= duration <= MAX_DURATION_MS:
                return
            sampled, present = timeline.sample(start, end)
            motion = _movement(sampled, present)
            if present.any(axis=1).sum() < 0.8 * STEPS or motion < MIN_MOTION:
                return
            template = cls(sequence.info.options.label, duration, sampled, present, motion)
            if best is None or template.motion > best.motion:
                best = template

        for frame in sequence.frames:
            if frame.capture_ms is None:
                continue
            if run and frame.capture_ms - run[-1].ms > MAX_GAP_MS:
                consider(run)
                run = []
            run.append(_observe(frame))
        if run:
            consider(run)
        return best


class SequenceStream:
    """Keep live motion windows separate across sources and capture gaps."""

    def __init__(self, max_duration: int) -> None:
        self._lookback = int(max_duration * max(SPEED_WINDOWS)) + MAX_GAP_MS if max_duration else 0
        self._rows: deque[_Observation] = deque()
        self.reset()

    def reset(self) -> None:
        self._rows.clear()
        self._capture_id: str | None = None
        self._next_score = 0

    def update(self, frame: FrameData) -> str | None:
        now = frame.capture_ms
        if not self._lookback or now is None or frame.capture_id is None:
            return None
        if (frame.capture_id != self._capture_id
                or (self._rows and not 0 < now - self._rows[-1].ms <= MAX_GAP_MS)):
            self.reset()
        self._capture_id = frame.capture_id
        self._rows.append(_observe(frame))
        while now - self._rows[0].ms > self._lookback:
            self._rows.popleft()
        if len(self._rows) < 4 or now < self._next_score or not self._rows[-1].scale.any():
            return None
        self._next_score = now + SCORE_INTERVAL_MS
        label = self._score(_Timeline(list(self._rows)), now)
        if label is not None:
            self._rows.clear()
            self._next_score = now + 700
        return label

    def _score(self, timeline: _Timeline, now: int) -> str | None:
        raise NotImplementedError


class SequenceMatcher(SequenceStream):
    """Events are emitted only after a recent window matches a moving template."""

    def __init__(self, templates: tuple[SequenceTemplate, ...] = ()) -> None:
        grouped = defaultdict(list)
        for template in templates:
            sides = tuple(bool(side) for side in template.present.any(axis=0))
            grouped[round(template.duration / 50) * 50, sides].append(template)
        self.template_count = len(templates)
        self._groups = {
            duration: (np.array([t.label for t in items]), np.stack([t.values for t in items]),
                       np.stack([t.present for t in items]), np.array([t.motion for t in items]))
            for duration, items in grouped.items()
        }
        super().__init__(max((duration for duration, _ in grouped), default=0))

    @classmethod
    def from_sequences(cls, sequences: tuple[SigningSequence, ...]) -> SequenceMatcher:
        return cls(tuple(result for seq in sequences if (result := SequenceTemplate.from_sequence(seq)) is not None))

    def _score(self, timeline: _Timeline, now: int) -> str | None:
        scores: dict[str, float] = {}
        windows: dict[tuple[int, tuple[bool, bool]], tuple[np.ndarray, np.ndarray, float]] = {}
        for (duration, sides), (labels, templates, expected, motions) in self._groups.items():
            for factor in SPEED_WINDOWS:
                start = now - round(duration * factor)
                if start < timeline.times[0] - 25:
                    continue
                start = max(start, int(timeline.times[0]))
                key = start, sides
                if key not in windows:
                    sample, mask = timeline.sample(start, now, sides)
                    windows[key] = sample, mask, _movement(sample, mask)
                sample, mask, motion = windows[key]
                if motion < MIN_MOTION:
                    continue
                common = expected & mask
                enough = (common.sum(axis=1) >= 0.8 * expected.sum(axis=1)).all(axis=1)
                missing = expected & ~mask
                # The sign must finish in the expected hand configuration.
                end_errors = np.linalg.norm(templates[:, -1] - sample[-1], axis=-1)
                ends = ((end_errors * common[:, -1]).max(axis=1) <= 0.22) & ~missing[:, -1].any(axis=1)
                eligible = enough & ends & (motion >= 0.8 * motions)
                if not eligible.any():
                    continue
                errors = np.linalg.norm(templates[eligible] - sample, axis=-1)
                distance = ((errors * common[eligible]).sum(axis=(1, 2))
                            + 0.38 * missing[eligible].sum(axis=(1, 2)))
                distance /= expected[eligible].sum(axis=(1, 2))
                for label, score in zip(labels[eligible], distance):
                    scores[label] = min(scores.get(label, float("inf")), float(score))
        ranked = sorted(scores.items(), key=lambda item: item[1])
        if (ranked and ranked[0][1] <= MAX_DISTANCE
                and (len(ranked) == 1 or ranked[1][1] - ranked[0][1] >= LABEL_MARGIN)):
            return str(ranked[0][0])
        return None
