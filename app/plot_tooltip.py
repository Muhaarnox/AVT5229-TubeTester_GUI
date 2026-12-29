"""A point of a plot held out to be read, and the hint beside it."""
from __future__ import annotations

from typing import Optional, Tuple

import pyqtgraph as pg
from PySide6.QtCore import QPointF, Qt
from PySide6.QtWidgets import QLabel

from app.ui_theme import plot_tooltip_stylesheet
from lm19.plot_style import COLOR_QPOINT, COLOR_ZONE

# ── module local constants ──
_RIGHT_OF_PX, _LEFT_OF_PX, _ABOVE_PX = 18, 10, 10
_FROM_THE_EDGE_PX = 5
_DOT_PX = 12
# Over the curves and the maps; the dot over its lines.
_LINES_Z, _DOT_Z = 1000, 1001


class PlotTooltip(QLabel):
    """A label on the viewport of the plot, over everything drawn there: right
    of the point it tells of, or left where there is no room, and never past
    the edge."""

    def __init__(self, plot: pg.PlotWidget) -> None:
        super().__init__(plot.viewport())
        self._plot = plot
        self.setStyleSheet(plot_tooltip_stylesheet())
        self.setTextFormat(Qt.TextFormat.RichText)
        self.hide()

    def show_at(self, x: float, y: float, text: str) -> None:
        """*text* beside the point (x, y) of the axes."""
        self.setText(text)
        self.adjustSize()
        view = self._plot.getPlotItem().vb
        at = self._plot.mapFromScene(view.mapViewToScene(QPointF(x, y)))
        room = self._plot.viewport().rect()
        left = at.x() + _RIGHT_OF_PX
        if left + self.width() > room.width():
            left = at.x() - self.width() - _LEFT_OF_PX
        top = at.y() - _ABOVE_PX
        if top + self.height() > room.height():
            top = room.height() - self.height() - _FROM_THE_EDGE_PX
        if top < 0:
            top = _FROM_THE_EDGE_PX
        self.move(int(max(left, _FROM_THE_EDGE_PX)), int(top))
        self.raise_()
        self.show()


def place_under(plot: pg.PlotWidget, pos: QPointF) -> Optional[Tuple[float, float]]:
    """The point of the axes under a position on the scene (of the mouse);
    ``None`` — it is past the plot."""
    if not plot.sceneBoundingRect().contains(pos):
        return None
    at = plot.getPlotItem().vb.mapSceneToView(pos)
    return at.x(), at.y()


class PointMark:
    """A dot on the point of a plot that is read, two lines across the plot
    through it and a hint beside it. Nothing of it moves the axes."""

    def __init__(self, plot: pg.PlotWidget) -> None:
        self._plot = plot
        across = pg.mkPen(COLOR_ZONE, width=1, style=Qt.PenStyle.DashLine)
        self.vertical = pg.InfiniteLine(angle=90, movable=False, pen=across)
        self.horizontal = pg.InfiniteLine(angle=0, movable=False, pen=across)
        self.dot = pg.ScatterPlotItem(size=_DOT_PX, brush=pg.mkBrush(COLOR_QPOINT),
                                      pen=pg.mkPen("w", width=2))
        for line in (self.vertical, self.horizontal):
            line.setZValue(_LINES_Z)
        self.dot.setZValue(_DOT_Z)
        self.tooltip = PlotTooltip(plot)
        self.visible = False
        self.hide()
        self.attach()

    def attach(self) -> None:
        """Put it on the plot (clearing a plot takes it off)."""
        for item in (self.vertical, self.horizontal, self.dot):
            self._plot.addItem(item, ignoreBounds=True)

    def _show_the_items(self, visible: bool) -> None:
        self.visible = visible
        for item in (self.vertical, self.horizontal, self.dot):
            item.setVisible(visible)

    def hide(self) -> None:
        self._show_the_items(False)
        self.tooltip.hide()

    def show_at(self, x: float, y: float, text: str) -> None:
        """Mark the point (x, y) of the axes, *text* beside it."""
        self.vertical.setPos(x)
        self.horizontal.setPos(y)
        self.dot.setData([x], [y])
        self._show_the_items(True)
        self.tooltip.show_at(x, y, text)
