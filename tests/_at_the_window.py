"""Somebody at the window of the program, and the simulated tester behind it.

The threads are real and so is the port; what is not there is the person: the
boxes that only tell are written down, the ones that ask are answered by their
buttons.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Iterator, List, TYPE_CHECKING, Tuple, Union

import pytest

from lm19.protocol import encode_ug1
from tests._sim_rig import wait_for, window_on_a_tester

if TYPE_CHECKING:
    from PySide6.QtWidgets import QMessageBox

    from app.main_window import MainWindow
    from lm19.simulator.session import SimulatorSession

# What a reset leaves; the heater apart, which may stay on.
AT_REST = {"Ua": 0, "Ug2": 0, "Ug1": encode_ug1(-24.0)}


def stands(session: "SimulatorSession") -> Dict[str, int]:
    """What the tester is set to."""
    return {name: session.device._setpoint[name] for name in ("Ua", "Ug2", "Ug1", "Uh")}


def put_on(session: "SimulatorSession", **outputs: int) -> None:
    for name, value in outputs.items():
        session.device.set_raw(name, value)


def start_a_scan(window: "MainWindow", points: int = 2) -> None:
    """One of a few dozen points, some of them taken."""
    for name, value in (("ua_start", 50), ("ua_stop", 250), ("ua_step", 10), ("ug1_start", -14),
                        ("ug1_stop", -8), ("ug1_step", 2), ("ug2_start", 200), ("ug2_stop", 200)):
        getattr(window, name).setValue(value)
    window._run_scan()
    wait_for(lambda: len(window.plot_mgr.scan_points()) >= points, 8.0)


def start_a_short_scan(window: "MainWindow") -> None:
    """One of a few points, whose end does not take long to come."""
    for name, value in (("ua_start", 100), ("ua_stop", 150), ("ua_step", 50), ("ug1_start", -10), ("ug1_stop", -8),
                        ("ug1_step", 2), ("ug2_start", 200), ("ug2_stop", 200)):
        getattr(window, name).setValue(value)
    window._run_scan()


class Questions:
    """Stands for the person at the box: presses the button with the words of
    *answer* - with one of them, where several boxes are to come - or closes
    the box (``None``, or no such button), and remembers what it was asked.
    A box stands for a while: what goes on in the window meanwhile is
    *under_it*."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from PySide6.QtWidgets import QMessageBox

        self.answer: Union[str, Tuple[str, ...], None] = None
        self.asked: List[Dict[str, Any]] = []
        self.under_it: Callable[[], None] = lambda: None
        questions = self

        def exec_(box: "QMessageBox") -> int:
            questions.asked.append({
                "text": box.text(), "info": box.informativeText(), "title": box.windowTitle(),
                "default": box.defaultButton().text(), "buttons": {b.text() for b in box.buttons()}})
            questions.under_it()
            answers = (questions.answer,) if isinstance(questions.answer, str) else questions.answer or ()
            box._pressed = next((b for b in box.buttons() if b.text() in answers), box.escapeButton())
            return 0

        monkeypatch.setattr(QMessageBox, "exec", exec_)
        monkeypatch.setattr(QMessageBox, "clickedButton", lambda box: box._pressed)


@pytest.fixture
def questions(monkeypatch: pytest.MonkeyPatch) -> Questions:
    return Questions(monkeypatch)


def says_yes_after(monkeypatch: pytest.MonkeyPatch, does: Callable[[], None]) -> List[str]:
    """Every question of two buttons is answered with "yes", the first of them
    after something was done under it; the questions."""
    from PySide6.QtWidgets import QMessageBox

    asked: List[str] = []

    def question(_parent: Any, _title: str, text: str, *_more: Any) -> "QMessageBox.StandardButton":
        asked.append(text)
        if len(asked) == 1:
            does()
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, "question", staticmethod(question))
    return asked


@pytest.fixture
def told(monkeypatch: pytest.MonkeyPatch) -> List[tuple]:
    """Every dialog that only tells: which one, and its text."""
    from PySide6.QtWidgets import QMessageBox

    heard: List[tuple] = []
    for kind in ("critical", "warning", "information"):
        monkeypatch.setattr(QMessageBox, kind, staticmethod(
            lambda _parent, _title, text, *_more, _kind=kind: heard.append((_kind, text))))
    return heard


@pytest.fixture
def tester(window: "MainWindow") -> Iterator["SimulatorSession"]:
    """The window connected to a tester with a warm EL84 in it."""
    with window_on_a_tester(window) as session:
        yield session
