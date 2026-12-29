"""The axes of a plot of figures, and of one that has none to show."""
from __future__ import annotations

from typing import Optional

import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QTextOption

from app.ui_theme import plot_label_font
from lm19.plot_style import COLOR_PLOT_NOTE

# ── module local constants ──
_SIDES = ("left", "bottom", "right")
# Where an empty plot stands, and what of its width a note on it may take.
_EMPTY_RANGE = (0.0, 1.0)
_NOTE_WIDTH_SHARE = 0.85


def numbers_in_the_unit_of_the_label(plot: pg.PlotWidget) -> None:
    """The numbers of the axes are in the unit the label names. Left to itself
    the library scales an axis of small figures, and says so by a factor after
    the label: "Pout, W (x0.001)"."""
    for side in _SIDES:
        plot.getAxis(side).enableAutoSIPrefix(False)


class EmptyPlot:
    """What a plot without a curve shows: why there is none, over axes without
    numbers - those the last stage left on them would be of nothing here."""

    def __init__(self, plot: pg.PlotWidget) -> None:
        self._plot = plot
        self._empty = False
        self._note: Optional[pg.TextItem] = None
        plot.getViewBox().sigResized.connect(self._fit)

    def say(self, why: str = "") -> None:
        """The plot, cleared by its owner, has no curve; ``why`` - in words."""
        self._empty = True
        self._numbers(False)
        self._plot.getViewBox().setRange(
            xRange=_EMPTY_RANGE, yRange=_EMPTY_RANGE, padding=0.0)
        self._note = None
        if not why:
            return
        note = pg.TextItem(why, color=COLOR_PLOT_NOTE, anchor=(0.5, 0.5))
        note.setFont(plot_label_font())
        note.textItem.document().setDefaultTextOption(
            QTextOption(Qt.AlignmentFlag.AlignHCenter))
        middle = sum(_EMPTY_RANGE) / 2.0
        note.setPos(middle, middle)
        self._plot.addItem(note, ignoreBounds=True)
        self._note = note
        self._fit()

    def has_curves(self) -> None:
        """The axes follow what is drawn, after a plot that was empty; those a
        user has set by hand stay."""
        self._note = None
        if self._empty:
            self._empty = False
            self._numbers(True)
            self._plot.getViewBox().enableAutoRange()

    def _numbers(self, shown: bool) -> None:
        for side in _SIDES:
            self._plot.getAxis(side).setStyle(showValues=shown)

    def _fit(self, *_resized: object) -> None:
        """A sentence is broken into lines the plot has room for."""
        if self._note is not None:
            self._note.setTextWidth(
                self._plot.getViewBox().width() * _NOTE_WIDTH_SHARE)
