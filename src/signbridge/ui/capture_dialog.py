"""Dialog for choosing a display or window to capture with Qt Multimedia."""

from __future__ import annotations

import sys

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QPushButton, QTreeWidget,
    QTreeWidgetItem, QVBoxLayout, QWidget,
)

from signbridge.camera.screen_capture import (
    CaptureTarget, list_capture_targets, macos_screen_recording_granted,
)

TARGET_ROLE = Qt.ItemDataRole.UserRole


class CapturePickerDialog(QDialog):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Share screen or window")
        self._targets: list[CaptureTarget] = []

        title = QLabel("Share screen or window")
        title.setObjectName("panelTitle")
        note = QLabel(
            "Choose a display or an open window. SignBridge analyses the shared "
            "content but does not save the raw screen video.")
        note.setProperty("role", "muted")
        note.setWordWrap(True)

        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setRootIsDecorated(False)
        self.tree.setSelectionMode(QTreeWidget.SelectionMode.SingleSelection)
        self.tree.itemSelectionChanged.connect(self._update_share)
        self.tree.itemDoubleClicked.connect(self._on_double_click)

        self._empty = QLabel()
        self._empty.setProperty("role", "muted")
        self._empty.setWordWrap(True)
        self._empty.hide()

        refresh = QPushButton("Refresh")
        refresh.clicked.connect(self.refresh)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self._share = buttons.addButton("Share", QDialogButtonBox.ButtonRole.AcceptRole)
        self._share.setObjectName("primary")
        self._share.setDefault(True)
        buttons.rejected.connect(self.reject)
        self._share.clicked.connect(self.accept)

        row = QHBoxLayout()
        row.addWidget(refresh)
        row.addStretch(1)
        row.addWidget(buttons)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(14)
        layout.addWidget(title)
        layout.addWidget(note)
        layout.addWidget(self.tree, 1)
        layout.addWidget(self._empty)
        layout.addLayout(row)
        self.setMinimumSize(540, 440)
        self.refresh()

    def refresh(self) -> None:
        current = self.selected_target()
        current_key = (current.kind, current.label) if current else None
        self._targets = list_capture_targets()
        self.tree.clear()

        screens = [target for target in self._targets if target.kind == "screen"]
        windows = [target for target in self._targets if target.kind == "window"]
        self._add_group("Screens", screens, "No displays were found")
        self._add_group("Windows", windows, "No capturable windows")

        self.tree.expandAll()
        restore = None
        if current_key is not None:
            for target in self._targets:
                if (target.kind, target.label) == current_key:
                    restore = target
                    break
        if restore is None and screens:
            restore = screens[0]
        if restore is not None:
            self._select_target(restore.kind, restore.label)
        self._update_share()
        self._update_empty(windows)

    def selected_target(self) -> CaptureTarget | None:
        items = self.tree.selectedItems()
        if not items:
            return None
        target = items[0].data(0, TARGET_ROLE)
        return target if isinstance(target, CaptureTarget) else None

    def _add_group(self, label: str, targets: list[CaptureTarget],
                   empty_text: str) -> None:
        group = QTreeWidgetItem(self.tree, [label])
        group.setFlags(Qt.ItemFlag.ItemIsEnabled)
        font = group.font(0)
        font.setBold(True)
        group.setFont(0, font)
        if not targets:
            empty = QTreeWidgetItem(group, [empty_text])
            empty.setFlags(Qt.ItemFlag.NoItemFlags)
            return
        for target in targets:
            item = QTreeWidgetItem(group, [target.label])
            item.setData(0, TARGET_ROLE, target)
            item.setToolTip(0, target.label)

    def _select_target(self, kind: str, label: str) -> None:
        for group_index in range(self.tree.topLevelItemCount()):
            group = self.tree.topLevelItem(group_index)
            for child_index in range(group.childCount()):
                child = group.child(child_index)
                target = child.data(0, TARGET_ROLE)
                if isinstance(target, CaptureTarget) and (
                        target.kind == kind and target.label == label):
                    self.tree.setCurrentItem(child)
                    return

    def _update_empty(self, windows: list[CaptureTarget]) -> None:
        if sys.platform == "darwin" and not macos_screen_recording_granted():
            self._empty.setText(
                "SignBridge needs Screen Recording permission to list windows and "
                "capture the screen. Allow it in System Settings → Privacy & "
                "Security → Screen Recording, then select Refresh. macOS may "
                "ask you to restart SignBridge.")
            self._empty.show()
            return
        if windows:
            self._empty.hide()
            return
        if sys.platform == "darwin":
            self._empty.setText(
                "No capturable windows were found. Windows without a title and "
                "system panels such as the Dock cannot be captured.")
        else:
            self._empty.setText("No capturable windows are available.")
        self._empty.show()

    def _update_share(self) -> None:
        self._share.setEnabled(self.selected_target() is not None)

    def _on_double_click(self, item: QTreeWidgetItem, _column: int) -> None:
        if item.data(0, TARGET_ROLE) is not None:
            self.accept()
