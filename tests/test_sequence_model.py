import json
from dataclasses import replace

import pytest
from PySide6.QtWidgets import QFileDialog, QInputDialog

from signbridge.core.config import AppConfig
from signbridge.data.sequence_store import SequenceStore
from signbridge.data.training_dataset import TrainingDatasetStore
from signbridge.data.training_exporter import export_training_json
from signbridge.ui.main_window import MainWindow
from signbridge.vision.pose_model import PoseRecognitionModel
from signbridge.vision.sequence_model import LearnedSequenceMatcher, train_sequence_model

from tests.test_pose_model import dataset, hand, wait_for_training
from tests.test_sequence_matcher import PATH, matches, signing_frames
from tests.test_signing_sequences import capture


def recordings(path, label):
    for speed in (36, 40, 45):
        clip = capture(*signing_frames(path, step=speed, origin=(speed / 1000, 0.1)))
        info = clip.sequence.info
        yield replace(clip, sequence=replace(clip.sequence, info=replace(
            info, options=replace(info.options, label=label))))


def test_learned_matcher_uses_motion_order_and_rejects_unknown_signs_after_reload(tmp_path):
    recordings_a = list(recordings(PATH, "Forward"))
    recordings_b = list(recordings(PATH[::-1], "Reverse"))
    still = next(recordings([PATH[0]] * len(PATH), "Still"))
    samples = [*recordings_a, *recordings_b, recordings_a[0], still]
    motion, report = train_sequence_model(clip.sequence for clip in samples)
    assert motion is not None
    assert report.counts == {"left": {"Forward": 3, "Reverse": 3}}
    assert report.skipped == {"Still": 1}

    path = tmp_path / "motion.json"
    PoseRecognitionModel({}, motion).save(path)
    saved = PoseRecognitionModel.load(path)
    assert not saved.groups and saved.sequence is not None
    for label, movement in (("Forward", PATH), ("Reverse", PATH[::-1])):
        frames = signing_frames([*movement, movement[-1]], step=49, origin=(0.1, 0.12))
        assert matches(LearnedSequenceMatcher(saved.sequence), frames) == [label]
    for movement in (PATH[:10], [PATH[-1]] * 23, [(x, -y) for x, y in PATH]):
        assert not matches(LearnedSequenceMatcher(saved.sequence), signing_frames(movement))
    frames = list(signing_frames([*PATH, PATH[-1]]))
    switched = [*frames[:9], *(replace(frame, capture_id="b" * 32) for frame in frames[9:])]
    assert not matches(LearnedSequenceMatcher(saved.sequence), switched)

    broken = json.loads(path.read_bytes())
    broken["sequence"]["left"]["durations"] = [0, 700]
    path.write_text(json.dumps(broken), encoding="utf-8")
    with pytest.raises(ValueError, match="durations"):
        PoseRecognitionModel.load(path)


def test_one_sign_can_train_but_needs_three_usable_sequences():
    clips = [clip.sequence for clip in recordings(PATH, "Forward")]
    model, report = train_sequence_model(clips[:2])
    assert model is None
    assert "Forward: 2 usable · needs 1 more" in report.summary()
    model, _ = train_sequence_model(clips)
    assert model is not None
    assert matches(LearnedSequenceMatcher(model), signing_frames([*PATH, PATH[-1]])) == ["Forward"]
    assert not matches(LearnedSequenceMatcher(model), signing_frames(PATH[::-1]))


@pytest.mark.parametrize("source,with_poses", [("working", True), ("zip", True), ("zip", False)])
def test_train_mode_fits_poses_and_sequences_then_track_uses_model(
    source, with_poses, tmp_path, monkeypatch, qapp,
):
    store = SequenceStore(tmp_path / "sequences")
    for clip in recordings(PATH, "Forward"):
        store.save(clip)
    poses = tmp_path / "working.json"
    export_training_json(dataset(), poses)
    pose_store = TrainingDatasetStore(poses)
    archive = tmp_path / "dataset.zip"
    if source == "zip":
        store.export(archive, poses=pose_store.dataset if with_poses else None)
        pose_store = TrainingDatasetStore(tmp_path / "empty.json")
        store = SequenceStore(tmp_path / "empty-sequences")
    monkeypatch.setattr(QInputDialog, "getItem", lambda *args, **kwargs: (args[3][source == "zip"], True))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(archive), ""))
    window = MainWindow(AppConfig(), training_store=pose_store, sequence_store=store)
    try:
        window.mode_selector.train_button.click()
        window.train_panel.train_model_btn.click()
        wait_for_training(window, qapp)
        assert f"Still poses: {2 if with_poses else 0} labels · Moving signs: 1" in window.train_panel.model_status.text()
        model = PoseRecognitionModel.load(window._pose_model_path)
        assert model.match((hand("A"),), 1.0) == ("A" if with_poses else None)
        window.mode_selector.track_button.click()
        window._capture_live = True
        window._preview_frame = next(signing_frames(PATH))
        for frame in signing_frames([*PATH, PATH[-1]], step=49):
            window._on_result(frame)
        assert window.camera_widget._pose_label == "Sequence: Forward"
        window.pose_recognizer.setCurrentIndex(0)
        assert window._sequence_label is None
        assert window._active_sequence_matcher() is not window._learned_sequence_matcher
    finally:
        window.close()
