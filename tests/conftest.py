import os

# Run Qt without a display (CI, headless servers).
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from signbridge.vision.landmarks import FrameData, HandData, Landmark


def make_hand(handedness: str = "Right", confidence: float = 0.98, offset: float = 0.0) -> HandData:
    """Deterministic synthetic hand used ONLY to test data plumbing/UI/export."""
    lms = tuple(Landmark(0.2 + 0.02 * i + offset, 0.3 + 0.01 * i, -0.001 * i) for i in range(21))
    return HandData(handedness, confidence, lms)


def make_frame(n: int = 1, hands: int = 1) -> FrameData:
    hs = [make_hand("Left"), make_hand("Right", 0.91, 0.1)][:hands]
    return FrameData(1730000000.0 + n / 30, n, tuple(hs))


@pytest.fixture
def frame_factory():
    return make_frame


@pytest.fixture(autouse=True)
def isolate_working_datasets(tmp_path, monkeypatch):
    """Keep default UI stores away from the developer's saved training data."""
    data_dir = tmp_path / "app-data"
    monkeypatch.setattr("signbridge.data.training_dataset.user_data_dir", lambda: data_dir)
    monkeypatch.setattr("signbridge.data.sequence_store.user_data_dir", lambda: data_dir)
    monkeypatch.setattr("signbridge.vision.pose_model.user_data_dir", lambda: data_dir)


@pytest.fixture(scope="session", autouse=True)
def qapp():
    """One QApplication for the whole test session (widgets need it)."""
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])
