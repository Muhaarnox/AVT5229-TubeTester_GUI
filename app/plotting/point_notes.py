"""The notes beside marked points of a plot, kept off one another, off the
legend and inside the plot.

A curve has a point worth a word or two - the load of the least distortion,
that of the most power. Their notes are tied to the points in the coordinates
of the data, and are of a size in pixels: two points close to each other laid
their notes one on the other, and a point near a corner laid its note on the
lines of the legend there. Each note is given a preferred side of its point;
once the plot has a size, one that is in the way of something goes to another
side, and with none free - the point itself may be under the legend - to the
nearest room there is: its colour tells whose it is. No note is left out:
there are few, and each is of a point the reader has asked about.
"""

from __future__ import annotations

from itertools import product
from typing import Iterator, List, Sequence, Tuple

import pyqtgraph as pg
from PySide6.QtCore import QObject, QPointF, QRectF, QTimer

from app.plotting.curve_labels import (
    _LAYOUT_DELAY_MS, _LAYOUT_OF_PLOT, _MIN_VIEW_PX, _SHARED_MARGIN_PX,
)

# ── module local constants ──
# The sides of its point a note may go to, by the share of its own size the
# point stands at: along - right of the point, over it, left of it; upright -
# above, below, and a height farther either way, clear of a note at the point.
_ALONG = (0.0, 0.5, 1.0)
_UPRIGHT = (1.0, 0.0, 2.0, -1.0)
# Room farther off is looked for at steps of these shares of the note.
_STEP_ALONG, _STEP_UPRIGHT = 0.25, 0.5
# A pixel of a note past the edge of the plot is not seen at all; one on
# another note or on the legend still shows through.
_PAST_THE_EDGE_COSTS = 4.0
# Overlaps smaller than this, square pixels, are the margins of the texts.
_TOUCHING_PX2 = 1.0

Anchor = Tuple[float, float]


def _overlap(one: QRectF, other: QRectF) -> float:
    shared = one.intersected(other)
    return shared.width() * shared.height()


class PointNotes:
    """The notes of the marked points of one plot. It stands where the curve
    labels of a line plot do: whoever takes a picture of the plot has them laid
    out for the size of the picture."""

    def __init__(self, plot: pg.PlotWidget) -> None:
        self._plot = plot
        self._notes: List[Tuple[pg.TextItem, Anchor]] = []
        # (owned by the plot: a layout that waited its turn must not come to
        # a plot that is gone)
        self._timer = QTimer(plot if isinstance(plot, QObject) else None)
        self._timer.setSingleShot(True)
        self._timer.setInterval(_LAYOUT_DELAY_MS)
        self._timer.timeout.connect(self.lay_out)
        view = plot.getPlotItem().getViewBox()
        view.sigRangeChanged.connect(self._ask_layout)
        view.sigResized.connect(self._ask_layout)
        setattr(plot.getPlotItem(), _LAYOUT_OF_PLOT, self)

    def put(self, notes: Sequence[pg.TextItem]) -> None:
        """The notes the plot carries from now on, on it already, each at its
        point and on the side it is best at; the first of them choose their
        places first."""
        self._notes = [(note, (note.anchor.x(), note.anchor.y())) for note in notes]
        self._ask_layout()

    def _ask_layout(self, *_args: object) -> None:
        if self._notes:
            self._timer.start()

    def lay_out(self) -> None:
        """Give every note the first of its places where it is in nobody's
        way, or the one where it is in the way of least."""
        plot_item = self._plot.getPlotItem()
        self._notes = [(note, best) for note, best in self._notes if note.scene() is not None]
        if plot_item is None or not self._notes:
            return
        view = plot_item.getViewBox()
        view.prepareForPaint()
        room = view.sceneBoundingRect()
        if room.width() < _MIN_VIEW_PX or room.height() < _MIN_VIEW_PX:
            return
        taken: List[QRectF] = []
        legend = getattr(plot_item, "legend", None)
        if legend is not None and legend.isVisible() and legend.items:
            taken.append(legend.sceneBoundingRect())
        for note, best in self._notes:
            place, anchor = self._place(view, note, best, room, taken)
            if (note.anchor.x(), note.anchor.y()) != anchor:
                note.setAnchor(anchor)
            taken.append(place)

    @staticmethod
    def _place(view: pg.ViewBox, note: pg.TextItem, best: Anchor, room: QRectF,
               taken: Sequence[QRectF]) -> Tuple[QRectF, Anchor]:
        """Where a note goes: its place in the scene and the anchor that puts
        it there."""
        at = view.mapViewToScene(note.pos())
        size = note.boundingRect()
        least = float("inf")
        for along, upright in _places(best, at, size, room):
            place = QRectF(at.x() - along * size.width(),
                           at.y() - upright * size.height() + _SHARED_MARGIN_PX,
                           size.width(), size.height() - 2 * _SHARED_MARGIN_PX)
            outside = place.width() * place.height() - _overlap(place, room)
            cost = (_PAST_THE_EDGE_COSTS * outside
                    + sum(_overlap(place, other) for other in taken))
            if cost < least:
                least, found = cost, (place, (along, upright))
            if cost < _TOUCHING_PX2:
                break
        return found


def _places(best: Anchor, at: QPointF, size: QRectF, room: QRectF) -> Iterator[Anchor]:
    """The anchors a note may have, the ones to be preferred first: its best,
    the other heights at that, the sides of its point; then all over the room,
    from the point outwards."""
    yield best
    yield from ((best[0], upright) for upright in _UPRIGHT)
    yield from product(_ALONG, _UPRIGHT)
    width, height = max(size.width(), 1.0), max(size.height(), 1.0)
    # (an anchor is told from the point to the corner of the note: a note at
    # the left edge of the room is to the left of its point)
    columns = [(at.x() - room.left()) / width - _STEP_ALONG * n
               for n in range(int(room.width() / width / _STEP_ALONG) + 1)]
    rows = [(at.y() - room.top()) / height - _STEP_UPRIGHT * n
            for n in range(int(room.height() / height / _STEP_UPRIGHT) + 1)]

    def off(anchor: Anchor) -> float:
        """How far from the point the middle of the note comes to stand."""
        return (((anchor[0] - 0.5) * width) ** 2 + ((anchor[1] - 0.5) * height) ** 2)

    yield from sorted(product(columns, rows), key=off)
