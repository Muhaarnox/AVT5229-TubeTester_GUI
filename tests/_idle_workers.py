"""Stand-ins for the threads of the window: one is made and started as the real
one is, and nothing runs."""
from __future__ import annotations

from typing import Any, Dict, Tuple, Type
from unittest.mock import MagicMock

from PySide6.QtCore import QThread, Signal


class IdleWorker:
    """What the window asks of a thread it has started; ``started_with`` -- what
    the last of its kind was given."""

    started_with: Dict[str, Any] = {}
    signals: Tuple[str, ...] = ()

    def __init__(self, *_args: Any, **kwargs: Any) -> None:
        type(self).started_with = kwargs
        for name in (*self.signals, "finished"):        # (the end of any thread)
            setattr(self, name, MagicMock())
        self.start = MagicMock()

    def isRunning(self) -> bool:
        return False

    def cleanup(self) -> bool:
        return True


def idle(worker: Type[QThread]) -> Type[IdleWorker]:
    """A kind of :class:`IdleWorker` with the signals of this one."""
    own = [name for kind in worker.__mro__[:worker.__mro__.index(QThread)]
           for name, value in vars(kind).items() if isinstance(value, Signal)]
    return type(f"Idle{worker.__name__}", (IdleWorker,), {"signals": tuple(own), "started_with": {}})
