"""Background work shared by dataset import, export, and sequence tools."""

from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QThread
from PySide6.QtWidgets import QWidget

from signbridge.utils.logger import get_logger

log = get_logger(__name__)


class DatasetJob(QThread):
    def __init__(self, work: Callable[[], Any], parent: QWidget) -> None:
        super().__init__(parent)
        self.work = work
        self.result: Any = None
        self.error: str | None = None

    def run(self) -> None:
        try:
            self.result = self.work()
        except Exception as exc:
            self.error = str(exc) or type(exc).__name__
            log.exception("Dataset task failed")
