"""Live table of the 21 landmarks of each hand."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QFontDatabase, QFontMetrics
from PySide6.QtWidgets import (
    QAbstractItemView, QFrame, QHeaderView, QLabel, QTableWidget, QTableWidgetItem,
    QTabWidget, QVBoxLayout, QWidget,
)

from signbridge.core.constants import (
    HANDEDNESS_LEFT, HANDEDNESS_RIGHT, LANDMARK_NAMES, NUM_LANDMARKS,
)
from signbridge.vision.landmarks import FrameData, HandData

HEADERS = ("#", "Landmark", "x", "y", "z")


class LandmarkTable(QTableWidget):
    """21-row table built once; updates only change item text."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(NUM_LANDMARKS, len(HEADERS), parent)
        self.setHorizontalHeaderLabels(HEADERS)
        self.verticalHeader().setVisible(False)
        self.verticalHeader().setDefaultSectionSize(28)
        self.setShowGrid(False)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setTabKeyNavigation(False)
        self.setAlternatingRowColors(True)
        header = self.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        header.setMinimumSectionSize(24)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        header.resizeSection(0, 28)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        figures = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        figures.setPixelSize(12)
        # Reserve room for a signed value and the delegate's cell padding.
        coordinate_width = QFontMetrics(figures).horizontalAdvance("-0.0000") + 16
        for col in range(2, len(HEADERS)):
            header.setSectionResizeMode(col, QHeaderView.ResizeMode.Interactive)
            header.resizeSection(col, coordinate_width)
        header.setStretchLastSection(True)
        for row in range(NUM_LANDMARKS):
            for col in range(len(HEADERS)):
                item = QTableWidgetItem("")
                if col != 1:
                    item.setFont(figures)
                if col == 0:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if col >= 2:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.setItem(row, col, item)
            self.item(row, 0).setText(str(row))
            self.item(row, 1).setText(LANDMARK_NAMES[row])
        for col in range(2, len(HEADERS)):
            self.horizontalHeaderItem(col).setTextAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._blank = False
        self.show_hand(None)

    def show_hand(self, hand: HandData | None) -> None:
        if hand is None:
            if not self._blank:  # clear only once, not on every empty frame
                for row in range(NUM_LANDMARKS):
                    for col in (2, 3, 4):
                        self.item(row, col).setText("—")
                self._blank = True
            return
        self._blank = False
        for row, lm in enumerate(hand.landmarks):
            self.item(row, 2).setText(f"{lm.x:.4f}")
            self.item(row, 3).setText(f"{lm.y:.4f}")
            self.item(row, 4).setText(f"{lm.z:+.4f}")


class LandmarkPanel(QFrame):
    """Tabs for the Left and Right hand tables."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("panel")
        self._left = LandmarkTable()
        self._right = LandmarkTable()
        self._tabs = QTabWidget()
        self._tabs.addTab(self._left, "Left hand")
        self._tabs.addTab(self._right, "Right hand")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)
        title = QLabel("Landmark coordinates")
        title.setObjectName("panelTitle")
        subtitle = QLabel("Normalised coordinates")
        subtitle.setProperty("role", "muted")
        layout.addWidget(title)
        layout.addWidget(subtitle)
        layout.addWidget(self._tabs)
        self.setMinimumHeight(280)

    def update_frame(self, frame: FrameData) -> None:
        self._left.show_hand(frame.hand(HANDEDNESS_LEFT))
        self._right.show_hand(frame.hand(HANDEDNESS_RIGHT))

    def reset(self) -> None:
        self._left.show_hand(None)
        self._right.show_hand(None)
