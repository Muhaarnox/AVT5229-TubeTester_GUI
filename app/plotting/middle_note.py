"""What a plot says of itself, wherever its axes stand: an empty one in its middle -
left without a word it reads as a broken one -, one that is drawn over at its top."""
from __future__ import annotations

from typing import List, Optional

import pyqtgraph as pg
from PySide6.QtCore import QRectF

from lm19.plot_style import COLOR_PLOT_NOTE

# ── module local constants ──
_IN_THE_MIDDLE = 0.5
_AT_THE_TOP = 0.0


class MiddleNote:
    """A line in the middle of the view of a plot, wherever its axes stand."""

    _HEIGHT = _IN_THE_MIDDLE

    def __init__(self, plot: pg.PlotWidget, color: str = COLOR_PLOT_NOTE) -> None:
        self._plot = plot
        self._color = color
        # (made when there is something to say)
        self._label: Optional[pg.LabelItem] = None

    @property
    def text(self) -> str:
        """What it says now; "" - nothing."""
        return self._label.text if self._label is not None and self._label.isVisible() else ""

    def say(self, text: str, along: float = _IN_THE_MIDDLE, size: Optional[int] = None) -> None:
        """``along`` - how far from the left edge of the view to the right one it
        stands; ``size`` - of its letters, points."""
        if self._label is None:
            self._label = pg.LabelItem(color=self._color)
            self._label.setParentItem(self._plot.getPlotItem().getViewBox())
        # (it would keep the size it was given before)
        self._label.opts.pop("size", None)
        self._label.setText(text, **({} if size is None else {"size": f"{size}pt"}))
        place = (along, self._HEIGHT)
        self._label.anchor(itemPos=place, parentPos=place)
        self._label.show()

    def rooms(self) -> List[QRectF]:
        """The room of what it says, on the scene; none - it says nothing."""
        return [self._label.mapRectToScene(self._label.itemRect())] if self.text else []

    def hide(self) -> None:
        if self._label is not None:
            self._label.hide()


class TopNote(MiddleNote):
    """The same at the top of the view."""

    _HEIGHT = _AT_THE_TOP
