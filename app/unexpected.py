"""An error nobody expected: raised in a slot of the window, by one of its
timers or in a thread of Python.

Qt hands it to ``sys.excepthook``, which prints it to a console - and whoever
runs the program from an icon has none. The button did nothing, without a word
and without a line in the log. Here it is written to the log whole, and told.
"""
from __future__ import annotations

import logging
import logging.handlers
import math
import sys
import threading
import time
import traceback
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from types import TracebackType
from typing import Callable, Dict, Iterator, Optional, Set, Tuple, Type

import shiboken6
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox

from i18n_setup import t

log = logging.getLogger(__name__)

# ── module local constants ──
# The packages of the program (``app/main.py`` runs under the last name).
_OURS = ("app", "lm19", "__main__")
# An error is told again once its place has been quiet for so long: a button
# pressed a second time speaks a second time, a timer that fails twice a second
# does not go on opening its box.
_QUIET_S = 1.0
# ... and once it has been told so often, for so long.
_TOLD_OFTEN = 3
_QUIET_LONG_S = 60.0
# So many boxes stand at once; the last of them counts what came beside.
_BOXES_AT_ONCE = 3
# The log has the stack of a place once, and of its repeats a line at these.
_COUNTED_AT = frozenset(10 ** power for power in range(1, 9))

# Where an error comes from: the module, the line, the kind of the error.
Place = Tuple[str, int, str]


def file_of_the_log() -> str:
    """The file the program logs to; empty: to none."""
    return next((handler.baseFilename for handler in logging.getLogger().handlers
                 if isinstance(handler, logging.handlers.RotatingFileHandler)), "")


def with_the_log(*said: str) -> str:
    """The parts of a message there are, and where the details stand."""
    path = file_of_the_log()
    return "\n\n".join(filter(None, (*said, path and t("msg.Unexpected_log", path=path))))


def note_the_unexpected() -> None:
    """The error being handled, told as any that nobody expected: where what
    follows it has to go on all the same."""
    sys.excepthook(*sys.exc_info())


@contextmanager
def whatever_fails() -> Iterator[None]:
    """Around a step whose failure must not keep the ones after it from being
    taken: it is told, and goes no further."""
    try:
        yield
    except Exception:
        note_the_unexpected()


def _place_of(kind: Type[BaseException], trace: Optional[TracebackType]) -> Place:
    """The last line of the program in the stack: a file that cannot be written
    fails on one line of ``pathlib``, whichever button was pressed. Of an error
    that has none, the last line there is."""
    lines = [(str(frame.f_globals.get("__name__", "")), line) for frame, line in traceback.walk_tb(trace)]
    ours = [at for at in lines if at[0].partition(".")[0] in _OURS]
    return (*(ours or lines or [("", 0)])[-1], kind.__name__)


def _put_over_what_shuts_the_rest(box: QMessageBox) -> None:
    """Show *box* where it can be closed: a window that shuts all the others
    leaves open those that are its own. When that one goes, the box stays, for
    nobody may have read it yet."""
    over = QApplication.activeModalWidget()
    box.setParent(over, box.windowFlags())
    if isinstance(over, QDialog):
        over.finished.connect(lambda _result: _put_over_what_shuts_the_rest(box)
                              if shiboken6.isValid(box) and box.isVisible() else None)
    box.show()


@dataclass
class _Heard:
    """Of the errors of one place."""

    last_s: float = -math.inf       # when one came last (``time.monotonic``)
    told: int = 0                   # how often it had a box of its own


class UnexpectedErrors(QObject):
    """Every one goes to the log, and the user is told: of one place not over
    and over, and of many not in a box each."""

    _came = Signal(object, str, float)

    def __init__(self, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        # What there is to say of the tester beside an error: the window
        # answers, once there is one.
        self.of_the_tester: Callable[[], str] = lambda: ""
        self._times: "Counter[Place]" = Counter()
        self._heard: Dict[Place, _Heard] = defaultdict(_Heard)
        # (nobody else holds a box without a parent; the last to open is last)
        self._open: Dict[Place, QMessageBox] = {}
        self._left_out: Set[Place] = set()
        # by the event loop, not in the middle of what has just failed - and
        # on the thread of the window whichever thread it failed on
        self._came.connect(self._tell, Qt.ConnectionType.QueuedConnection)

    def install(self) -> None:
        sys.excepthook = self.came
        threading.excepthook = lambda args: self.came(args.exc_type, args.exc_value, args.exc_traceback)

    def came(self, kind: Type[BaseException], error: Optional[BaseException],
             trace: Optional[TracebackType]) -> None:
        if issubclass(kind, (KeyboardInterrupt, SystemExit)):
            sys.__excepthook__(kind, error, trace)
            return
        place, what = _place_of(kind, trace), f"{kind.__name__}: {error}"
        self._times[place] += 1
        times = self._times[place]
        if times == 1:
            log.critical("An error nobody expected", exc_info=(kind, error, trace))
        elif times in _COUNTED_AT:
            log.critical("... and for the %dth time, %s line %d: %s", times, *place[:2], what)
        self._came.emit(place, what, time.monotonic())

    def _tell(self, place: Place, what: str, at_s: float) -> None:
        """In a box that shuts nothing: the buttons that take a voltage off
        stay in reach."""
        heard = self._heard[place]
        quiet_s, heard.last_s = at_s - heard.last_s, at_s
        # (a box goes unasked with a window that is deleted under it)
        self._open = {of: box for of, box in self._open.items() if shiboken6.isValid(box)}
        if place in self._open or quiet_s < (_QUIET_S if heard.told < _TOLD_OFTEN else _QUIET_LONG_S):
            return
        if len(self._open) >= _BOXES_AT_ONCE:
            self._left_out.add(place)
            list(self._open.values())[-1].setInformativeText(
                t("msg.More_in_the_log", count=len(self._left_out)))
            return
        heard.told += 1
        self._left_out.clear()
        of_the_tester = ""
        with whatever_fails():
            of_the_tester = self.of_the_tester()
        box = QMessageBox(QMessageBox.Icon.Critical, t("msg.Unexpected_title"),
                          with_the_log(t("msg.Unexpected_text", error=what), of_the_tester),
                          QMessageBox.StandardButton.Ok)
        box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        box.setModal(False)
        self._open[place] = box
        box.finished.connect(lambda _button: self._open.pop(place, None))
        _put_over_what_shuts_the_rest(box)

    def put_away(self) -> None:
        """The window has closed: what its boxes say of its buttons is no
        longer so."""
        for box in list(self._open.values()):
            if shiboken6.isValid(box):
                box.close()
