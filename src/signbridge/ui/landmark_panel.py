"""Live coordinates for hands, body and faces."""

from __future__ import annotations

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtGui import QFontDatabase, QFontMetrics
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QFrame, QHBoxLayout, QHeaderView, QLabel, QSpinBox,
    QTableWidget, QTableWidgetItem,
    QTabWidget, QVBoxLayout, QWidget,
)

from signbridge.core.constants import (
    FACE_LANDMARK_NAMES, HANDEDNESS_LEFT, HANDEDNESS_RIGHT, LANDMARK_NAMES, POSE_LANDMARK_NAMES,
)
from signbridge.vision.landmarks import FaceData, FrameData, HandData, Landmark, PoseLandmark

HEADERS = ("#", "Landmark", "x", "y", "z")
FACE_PAGE_SIZE = 24


class LandmarkTable(QTableWidget):
    """Coordinate cells built once; updates only change item text."""

    def __init__(self, names: tuple[str, ...] = LANDMARK_NAMES, *, rows: int | None = None) -> None:
        super().__init__(rows or len(names), len(HEADERS))
        self._names = names
        self._offset = -1
        self._blank = False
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
        header.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        header.setMinimumSectionSize(24)
        header.resizeSection(0, 36 if names[0].startswith("FACE_") else 28)
        # Let labels take the space left after reserving room for the numbers.
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        figures = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        figures.setPixelSize(12)
        # Reserve room for a signed value and the delegate's cell padding.
        coordinate_width = QFontMetrics(figures).horizontalAdvance("-0.0000") + 16
        for col in range(2, len(HEADERS)):
            header.resizeSection(col, coordinate_width)
        for row in range(self.rowCount()):
            for col in range(len(HEADERS)):
                item = QTableWidgetItem("")
                if col != 1:
                    item.setFont(figures)
                if col == 0:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if col >= 2:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.setItem(row, col, item)
        for col in range(2, len(HEADERS)):
            self.horizontalHeaderItem(col).setTextAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.set_page()
        self.show_points()

    def set_page(self, offset: int = 0) -> None:
        if offset == self._offset:
            return
        self._offset = offset
        for row in range(self.rowCount()):
            index = offset + row
            visible = index < len(self._names)
            self.setRowHidden(row, not visible)
            if visible:
                self.item(row, 0).setText(str(index))
                self.item(row, 1).setText(self._names[index])
                self.item(row, 1).setToolTip(self._names[index])

    def show_hand(self, hand: HandData | None) -> None:
        self.show_points(hand.landmarks if hand else ())

    def show_points(self, points: tuple[Landmark | PoseLandmark, ...] = ()) -> None:
        if not points and self._blank:
            return
        self._blank = not points
        for row in range(self.rowCount()):
            index = self._offset + row
            point = points[index] if index < len(points) else None
            values = ("—",) * 3 if point is None else (
                f"{point.x:.4f}", f"{point.y:.4f}", f"{point.z:+.4f}",
            )
            for col, value in enumerate(values, 2):
                item = self.item(row, col)
                if item.text() != value:
                    item.setText(value)
            if self._names is POSE_LANDMARK_NAMES:
                tooltip = ""
                if isinstance(point, PoseLandmark):
                    visibility = "—" if point.visibility is None else f"{point.visibility:.0%}"
                    presence = "—" if point.presence is None else f"{point.presence:.0%}"
                    tooltip = f"Visibility: {visibility} · Presence: {presence}"
                item = self.item(row, 1)
                full_tooltip = f"{item.text()}\n{tooltip}" if tooltip else item.text()
                if item.toolTip() != full_tooltip:
                    item.setToolTip(full_tooltip)


class LandmarkPanel(QFrame):
    """Coordinate and detection details, with a paged view for face data."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("panel")
        self._frame: FrameData | None = None
        self._unavailable: tuple[str, ...] = ()
        self._blend_names: tuple[str, ...] = ()
        self._left = LandmarkTable()
        self._right = LandmarkTable()
        self._body = LandmarkTable(POSE_LANDMARK_NAMES)
        self._face = LandmarkTable(FACE_LANDMARK_NAMES, rows=FACE_PAGE_SIZE)
        self._face_select = QComboBox()
        self._face_select.setAccessibleName("Detected face")
        self._page = QSpinBox()
        self._page.setAccessibleName("Face landmark page")
        self._page.setPrefix("Page ")
        self._page.setRange(1, (len(FACE_LANDMARK_NAMES) + FACE_PAGE_SIZE - 1) // FACE_PAGE_SIZE)
        controls = QHBoxLayout()
        controls.addWidget(self._face_select, 1)
        controls.addWidget(self._page)
        self._blend_select = QComboBox()
        self._blend_select.setAccessibleName("Facial blendshape")
        self._blend_select.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self._blend_select.setMinimumContentsLength(12)
        self._blend_score = QLabel("—")
        blend_row = QHBoxLayout()
        blend_label = QLabel("Blendshape")
        blend_label.setBuddy(self._blend_select)
        blend_row.addWidget(blend_label)
        blend_row.addWidget(self._blend_select, 1)
        blend_row.addWidget(self._blend_score)
        face_tab = QWidget()
        face_layout = QVBoxLayout(face_tab)
        face_layout.setContentsMargins(0, 4, 0, 0)
        face_layout.addLayout(controls)
        face_layout.addWidget(self._face)
        face_layout.addLayout(blend_row)

        self._tabs = QTabWidget()
        self._tabs.addTab(self._left, "Left Hand (21)")
        self._tabs.addTab(self._right, "Right Hand (21)")
        self._tabs.addTab(self._body, "Body (33)")
        self._tabs.addTab(face_tab, "Face (478)")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)
        title = QLabel("Landmark coordinates")
        title.setObjectName("panelTitle")
        self._status = QLabel("Normalised coordinates")
        self._status.setProperty("role", "muted")
        self._status.setWordWrap(True)
        layout.addWidget(title)
        layout.addWidget(self._status)
        layout.addWidget(self._tabs)
        self.setMinimumHeight(280)
        self._tabs.currentChanged.connect(self._refresh_tab)
        self._face_select.currentIndexChanged.connect(self._refresh_face)
        self._page.valueChanged.connect(self._refresh_face)
        self._blend_select.currentIndexChanged.connect(self._refresh_blend)
        self._refresh_face()

    def set_unavailable_models(self, names: tuple[str, ...]) -> None:
        self._unavailable = names
        self._refresh_tab()

    def update_frame(self, frame: FrameData) -> None:
        self._frame = frame
        self._left.show_hand(frame.hand(HANDEDNESS_LEFT))
        self._right.show_hand(frame.hand(HANDEDNESS_RIGHT))
        self._refresh_tab()

    def _refresh_tab(self) -> None:
        tab = self._tabs.currentIndex()
        frame = self._frame
        status = "Normalised coordinates"
        if tab == 2:
            pose = frame.pose if frame else None
            self._body.show_points(pose.landmarks if pose else ())
            if pose:
                status = f"Detected · {len(pose.landmarks)} landmarks · detection score unavailable"
                status += "\nHover a landmark name for visibility and presence."
            elif "Body" in self._unavailable:
                status = "Body model unavailable. Run scripts/setup_model.py."
            elif frame:
                status = "Not detected · 0 landmarks"
        elif tab == 3:
            self._refresh_face()
            if frame and frame.faces:
                count = len(frame.faces)
                quantity = "1 face" if count == 1 else f"{count} faces"
                suffix = " each" if count > 1 else ""
                status = (f"Detected · {quantity}, {len(frame.faces[0].landmarks)} landmarks{suffix}"
                          " · detection score unavailable")
            elif "Face" in self._unavailable:
                status = "Face model unavailable. Run scripts/setup_model.py."
            elif frame:
                status = "Not detected · 0 landmarks"
        elif frame:
            hand = frame.hand(HANDEDNESS_LEFT if tab == 0 else HANDEDNESS_RIGHT)
            status = (f"Detected · {len(hand.landmarks)} landmarks · {hand.confidence:.0%}"
                      if hand else "Not detected · 0 landmarks")
        if self._status.text() != status:
            self._status.setText(status)

    def _selected_face(self) -> FaceData | None:
        faces = self._frame.faces if self._frame else ()
        index = self._face_select.currentIndex()
        return faces[index] if 0 <= index < len(faces) else None

    def _refresh_face(self) -> None:
        faces = self._frame.faces if self._frame else ()
        labels = [f"Face {index + 1}" for index in range(len(faces))] or ["No face"]
        if self._face_select.count() != len(labels) or self._face_select.itemText(0) != labels[0]:
            selected = max(0, min(self._face_select.currentIndex(), len(labels) - 1))
            with QSignalBlocker(self._face_select):
                self._face_select.clear()
                self._face_select.addItems(labels)
                self._face_select.setCurrentIndex(selected)
        self._face_select.setEnabled(len(faces) > 1)
        self._page.setEnabled(bool(faces))
        face = self._selected_face()
        self._face.set_page((self._page.value() - 1) * FACE_PAGE_SIZE)
        self._face.show_points(face.landmarks if face else ())
        names = tuple(blend.name for blend in face.blendshapes) if face else ()
        if names != self._blend_names or not self._blend_select.count():
            previous = self._blend_select.currentText()
            self._blend_names = names
            with QSignalBlocker(self._blend_select):
                self._blend_select.clear()
                self._blend_select.addItems(names or ("Unavailable",))
                self._blend_select.setCurrentIndex(names.index(previous) if previous in names else 0)
        self._blend_select.setEnabled(bool(names))
        self._refresh_blend()

    def _refresh_blend(self) -> None:
        face = self._selected_face()
        index = self._blend_select.currentIndex()
        text = (f"{face.blendshapes[index].score:.3f}"
                if face and 0 <= index < len(face.blendshapes) else "—")
        if self._blend_score.text() != text:
            self._blend_score.setText(text)

    def reset(self) -> None:
        self._frame = None
        self._unavailable = ()
        self._left.show_hand(None)
        self._right.show_hand(None)
        self._body.show_points()
        self._page.setValue(1)
        self._refresh_face()
        self._refresh_tab()
