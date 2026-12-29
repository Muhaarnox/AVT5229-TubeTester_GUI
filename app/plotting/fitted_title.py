"""A title laid in lines of the width its plot has.

pyqtgraph makes a plot at least as wide as its title is long, and gives the
title the height of one line. A title that names a measurement - by a name of
any length, the user has given it - pushed the end of the axis and the colour
scale past the edge of the window. Here the title is laid in as many lines as
the room beside the axes asks for, and anew when that room changes.
"""

from __future__ import annotations

import pyqtgraph as pg
from PySide6.QtCore import QRectF

# ── module local constants ──
# A view lower than this is not laid out yet: there is no room to measure.
_MIN_VIEW_PX = 20.0
# Widths that differ by less are one width: the title is not laid anew.
_SAME_WIDTH_PX = 1.0
_IN_THE_MIDDLE = "<center>{title}</center>"


class FittedTitle:
    """The title of one plot."""

    def __init__(self, plot: pg.PlotWidget) -> None:
        self._plot = plot
        item = plot.getPlotItem()
        # The text the plot was made with.
        self.made_with: str = item.titleLabel.text
        self._longest_line_px = 0.0
        self._one_line_px = 0.0
        # The window of the plot changes, or the plot does: a colour scale beside
        # it presses it against its title, and it grows out of the window.
        plot.sigDeviceRangeChanged.connect(self._fit)
        item.geometryChanged.connect(self._fit)
        # (a signal does not keep alive who listens to it)
        item.fitted_title = self

    def say(self, title: str) -> None:
        """Title the plot; ``title`` may hold markup and line breaks."""
        item = self._plot.getPlotItem()
        text = item.titleLabel.item
        text.setTextWidth(-1.0)
        item.setTitle(_IN_THE_MIDDLE.format(title=title))
        self._longest_line_px = text.document().idealWidth()
        self._one_line_px = item.titleLabel.maximumHeight()
        self._fit()

    def _room(self) -> float:
        """How wide the title may be: what the axes and a colour scale leave
        of the width of the window; before the plot has a size - as it will."""
        item = self._plot.getPlotItem()
        view = item.getViewBox().size()
        if view.height() < _MIN_VIEW_PX:
            return self._longest_line_px
        return min(self._longest_line_px,
                   self._plot.viewport().width() - (item.size().width() - view.width()))

    def _fit(self, *_args: object) -> None:
        label = self._plot.getPlotItem().titleLabel
        width = self._room()
        if not self._longest_line_px or abs(label.item.textWidth() - width) < _SAME_WIDTH_PX:
            return
        label.item.setTextWidth(width)
        # (it takes its new size there, and stands in the middle again)
        label.resizeEvent(None)
        height = max(self._one_line_px, label.item.boundingRect().height())
        label.setMaximumHeight(height)
        item = self._plot.getPlotItem()
        item.layout.setRowFixedHeight(0, height)
        if item.size().width() > self._plot.viewport().width():
            # (stretched by the title as it was, it is given its size by a
            # change of the window alone)
            item.setGeometry(QRectF(self._plot.viewport().rect()))
