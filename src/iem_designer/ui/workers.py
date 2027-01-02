"""Reusable background QThread worker and safe shutdown helper for long-running UI tasks."""

import threading
from typing import Any, Callable, Optional

from PySide6.QtCore import QThread, Signal


class FunctionWorker(QThread):
    """Run a pure Python callable off the GUI thread and emit result or error string."""

    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(self, fn: Callable[[], Any], parent=None):
        super().__init__(parent)
        self._fn = fn

    def run(self) -> None:
        try:
            res = self._fn()
        except Exception as exc:  # pragma: no cover - GUI error path
            self.failed.emit(str(exc))
            return
        self.finished_ok.emit(res)


def shutdown_worker(
    worker: Optional[QThread],
    cancel_event: Optional[threading.Event] = None,
    timeout_ms: int = 3000,
) -> None:
    """Cooperatively cancel and wait for a running QThread before widget/window destruction."""
    if worker is None:
        return
    if cancel_event is not None:
        cancel_event.set()
    try:
        if worker.isRunning():
            worker.wait(timeout_ms)
    except RuntimeError:
        # C++ object already deleted
        pass
