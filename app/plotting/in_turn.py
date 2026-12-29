"""The drawings of several plots, one at a time.

Six plots drawn one after another over the scans of two tubes kept the window
deaf for five seconds, over four of them for ten - and the button that takes
the voltages off was among those that heard nothing. The plot in sight is drawn
at once, each of the others in its turn, and between them the window hears what
has come.
"""
from __future__ import annotations

from typing import Callable, Dict, Hashable, Optional

from PySide6.QtCore import QObject, QTimer

# ── module local constants ──
# Between two drawings: what somebody has pressed meanwhile comes first, and the
# window is painted. (A timer of no length may go before a click.)
_PAUSE_MS = 30


class DrawingsInTurn:
    """*in_sight* - the name of the plot somebody looks at, ``None`` when there
    is no window to be heard: everything is drawn at once then. *beside* - puts
    on the plots just drawn what stands there beside their curves."""

    def __init__(self, in_sight: Callable[[], Optional[Hashable]], beside: Callable[[], None]) -> None:
        self._in_sight, self._beside = in_sight, beside
        self._waits: Dict[Hashable, Callable[[], None]] = {}
        self._turn: Optional[QTimer] = None     # (made with the first that waits)

    def waits(self, name: Hashable) -> bool:
        """This plot shows what it was drawn with before."""
        return name in self._waits

    def draw(self, drawings: Dict[Hashable, Callable[[], None]], window: Optional[QObject]) -> None:
        """These, by the names of their plots: the one in sight now, the others
        in turn, after what waits already; a plot that waits is drawn once, as
        it was asked for last. *window* - they wait no longer than it lives."""
        self._waits.update(drawings)
        name = self._in_sight()
        if name is None:
            while self._waits:
                self._draw(next(iter(self._waits)))
        else:
            if self._turn is None:
                self._turn = QTimer(window)
                self._turn.setSingleShot(True)
                self._turn.setInterval(_PAUSE_MS)
                self._turn.timeout.connect(self._next)
            try:
                self._draw(name)
            finally:
                # (the others are not to wait for one that fails)
                self._turn.start()
        self._beside()

    def look_at(self, name: Optional[Hashable]) -> None:
        """Somebody has turned to this plot: it is drawn now, if it waits."""
        if name is not None and self.waits(name):
            self._draw(name)
            self._beside()

    def forget(self, *names: Hashable) -> None:
        """These were drawn by somebody else, or there is nothing to draw on
        them any more; none named - on none of them."""
        for name in names or tuple(self._waits):
            self._waits.pop(name, None)

    def _draw(self, name: Hashable) -> None:
        drawing = self._waits.pop(name, None)
        if drawing is not None:
            drawing()

    def _next(self) -> None:
        if not self._waits:
            return
        self._turn.start()      # (before it is drawn, for the same reason)
        self._draw(next(iter(self._waits)))
        self._beside()
