"""A box nobody answers fails the test that has come to it.

There is no person at the tests: a box a test has not foreseen waits for its
button until the time of that test is out, and with it ends the whole process
of the worker -- "worker crashed", without a word of what was asked, and the
tests it had still to run go to another. Here the call that opens such a box
raises, with the words of the box.

The program, or the loop of Qt the slot was called from, may swallow that.
Every box is therefore also recorded, and the test configuration fails the test
that has come to one (``raise_if_shown``, called after every test).

A test with a stand-in for the person -- ``monkeypatch``, the fixtures ``told``
and ``questions`` of ``tests/_at_the_window.py`` -- is not touched: the box of
the stand-in is not this one. A test that drives a real box itself says so
(``driven``).
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, List, Tuple

from PySide6 import QtWidgets

#: what is opened by a call of its class, without a box of one's own
STATIC: Dict[type, Tuple[str, ...]] = {
    QtWidgets.QMessageBox: ("question", "warning", "information", "critical"),
    QtWidgets.QFileDialog: ("getOpenFileName", "getOpenFileNames", "getSaveFileName",
                            "getExistingDirectory"),
    QtWidgets.QInputDialog: ("getDouble", "getInt", "getItem", "getText"),
    QtWidgets.QColorDialog: ("getColor",),
}

#: the boxes the tests have come to since the last check
shown: List[str] = []

_real_exec = QtWidgets.QDialog.exec
_driven = [False]


class NobodyAnswers(RuntimeError):
    """A box was opened that no test has foreseen."""


def _refuse(what: str) -> None:
    shown.append(what)
    raise NobodyAnswers(f"a box nobody answers: {what}")


def _refused(name: str) -> Callable[..., None]:
    def call(*args: Any, **more: Any) -> None:
        _refuse(f"{name}: " + " | ".join(str(arg) for arg in (*args, *more.values()) if isinstance(arg, str)))
    return call


def _exec(dialog: QtWidgets.QDialog) -> int:
    if _driven[0]:
        return _real_exec(dialog)
    words = dialog.text() if isinstance(dialog, QtWidgets.QMessageBox) else dialog.windowTitle()
    return _refuse(f"{type(dialog).__name__}: {words}")     # type: ignore[func-returns-value]


def install() -> None:
    """Refuse every box in this process."""
    for of, names in STATIC.items():
        for name in names:
            setattr(of, name, staticmethod(_refused(f"{of.__name__}.{name}")))
    QtWidgets.QDialog.exec = _exec      # type: ignore[method-assign]


@contextmanager
def driven() -> Iterator[None]:
    """For a test that opens a real box and closes it itself."""
    _driven[0] = True
    try:
        yield
    finally:
        _driven[0] = False


def raise_if_shown() -> None:
    """Fail when a box was come to since the last check; forget it."""
    boxes = list(shown)
    shown.clear()
    if boxes:
        raise AssertionError("the test has come to a box nobody answers: " + "; ".join(boxes))
