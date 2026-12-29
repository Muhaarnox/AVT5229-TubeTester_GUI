"""The top line of the window: one line for everything it has to say.

Several things are true at once - the port is open, a setpoint was not
confirmed, the screen stands without an anode - and none may be written over a
weightier one: "OK: Ua=0" over the emergency stop that keeps the buttons locked.
One that goes gives the line to the next, and does not leave it empty.
"""
from __future__ import annotations

from typing import Dict

from PySide6.QtWidgets import QLabel

# ── what a message is about that leaves with it, the first thing first ──
ABOUT_THE_STOP = "the emergency stop"
ABOUT_THE_SCREEN = "the screen"
ABOUT_AN_ANSWER = "the answer to a button"      # (it is gone in some seconds)
ABOUT_A_WRITE = "a write of "           # and the name of the output
ABOUT_A_TRIP = "a trip"
ABOUT_THE_RESET = "the reset"
ABOUT_THE_LINK = "the link"
ABOUT_THE_ANODE = "the anode"
ABOUT_A_REFUSAL = "a refusal"
ABOUT_THE_LOG = "the log of the port"
ABOUT_THE_LOAD = "the load of the stage"
ABOUT_THE_CARDS = "the cards of the tubes"
_THE_FIRST_THING_FIRST = (
    ABOUT_THE_STOP, ABOUT_THE_SCREEN, ABOUT_AN_ANSWER, ABOUT_A_WRITE, ABOUT_A_TRIP, ABOUT_THE_RESET,
    ABOUT_THE_LINK, ABOUT_THE_ANODE, ABOUT_A_REFUSAL, ABOUT_THE_LOG, ABOUT_THE_LOAD, ABOUT_THE_CARDS)
# ... and what is true with no tester as well
_OF_THE_PROGRAM = (ABOUT_THE_LOG, ABOUT_THE_LOAD, ABOUT_THE_CARDS)


def _rank(about: str) -> int:
    return next(place for place, kind in enumerate(_THE_FIRST_THING_FIRST)
                if about.startswith(kind))


class StatusLine:
    """What the line says: of the messages that are true now the one that
    matters most, of two alike the later; with none, how things stand."""

    def __init__(self, label: QLabel) -> None:
        self._label = label
        self._how_things_stand = label.text()
        self._for_now: Dict[str, str] = {}

    def say(self, text: str) -> None:
        """How things stand with nothing else to tell: the port that is open."""
        self._how_things_stand = text
        self._show()

    def say_for_now(self, about: str, text: str) -> None:
        """What is true for a while: whoever sees that it is no longer so calls
        ``no_longer``. Left standing, it told of a state that had gone."""
        self._for_now.pop(about, None)
        self._for_now[about] = text
        self._show()

    def no_longer(self, about: str) -> bool:
        """... and it goes, and the line says what stood behind it. Whether
        there was one to go."""
        gone = self._for_now.pop(about, None) is not None
        self._show()
        return gone

    def forget_the_tester(self) -> None:
        """Nobody is connected to it any more: what was true of it goes. (Left
        out of a list of these, "not confirmed - Ua" outlived the port and the
        next one.)"""
        self._for_now = {about: text for about, text in self._for_now.items() if about in _OF_THE_PROGRAM}
        self._show()

    def tells_of(self, about: str) -> bool:
        """Whether that is still so, shown at the moment or not."""
        return about in self._for_now

    def _show(self) -> None:
        latest_first = reversed(self._for_now)
        first = min(latest_first, key=_rank, default=None)
        self._label.setText(self._how_things_stand if first is None else self._for_now[first])
