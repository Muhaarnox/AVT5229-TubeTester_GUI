"""The names of the lines that lie over the curves: of the limits of the tubes, of the
slopes their cards give.

A line goes on to the edges of the view, and its name stands somewhere along it. Put
there once, it was gone from the plot with the next zoom, or stood by another line; two
of them lay on each other, or under the legend. So each knows the places there are for
it, and they take them anew whenever the view changes (:func:`keep_apart`).
"""
from __future__ import annotations

from typing import List, Protocol, Sequence, Tuple

import pyqtgraph as pg
from PySide6.QtCore import QPointF, QRectF

from lm19.constants import MW_PER_W
from lm19.plot_style import COLOR_LIMIT, NAME_FILL

# ── module local constants ──
# Where the names stand, by the width of the view: that of the highest limit of the
# power over its hyperbola - nothing is measured there -, those of the others under
# theirs, from the right end on.
_OVER_THE_HYPERBOLA = 0.53
_UNDER_THE_HYPERBOLA = (1.0, 0.8, 0.6, 0.4, 0.2)
# The corner of a name that is put on the line: it goes on from there to the right and
# up, or to the left and down.
_TO_THE_RIGHT_AND_UP, _TO_THE_LEFT_AND_DOWN = (0, 1), (1, 0)
_UPRIGHT = 90
# The letters stand inside a margin of the item: two names may share it, pixels. A line
# takes so much to either side of itself.
_MARGIN_PX, _LINE_PX = 3.0, 1.0


class LineName(Protocol):
    """A text on the plot that has several places to stand at, the best first."""

    def places(self) -> Sequence[object]:
        """... in the view as it is; none - its line passes the view by."""

    def stand_at(self, place: object) -> None: ...

    def lines_over(self, inside: QRectF) -> List[QRectF]:
        """The strips of the view its line takes, where that is a straight one."""


class NameAlongALine(pg.InfLineLabel):
    """The name of a level or an upright line; ``along`` - how far along it, by the view,
    it may stand."""

    def __init__(self, line: pg.InfiniteLine, text: str, along: Sequence[float]) -> None:
        self._along = tuple(along)
        super().__init__(line, text, position=self._along[0], color=COLOR_LIMIT, fill=pg.mkBrush(*NAME_FILL))

    def places(self) -> Sequence[float]:
        across, up = self.line.getViewBox().viewRange()
        low, high = across if self.line.angle == _UPRIGHT else up
        return self._along if low <= self.line.value() <= high else ()

    def stand_at(self, place: float) -> None:
        self.setPosition(place)

    def lines_over(self, inside: QRectF) -> List[QRectF]:
        at = self.line.getViewBox().mapViewToScene(QPointF(self.line.value(), self.line.value()))
        return [QRectF(at.x() - _LINE_PX, inside.top(), 2.0 * _LINE_PX, inside.height()) if self.line.angle == _UPRIGHT
                else QRectF(inside.left(), at.y() - _LINE_PX, inside.width(), 2.0 * _LINE_PX)]


class NameOfAPower(pg.TextItem):
    """The name of a limit of the power, ``watts``, by its hyperbola; ``highest`` - of
    those on the plot."""

    def __init__(self, text: str, watts: float, highest: bool) -> None:
        super().__init__(text, color=COLOR_LIMIT, fill=pg.mkBrush(*NAME_FILL))
        self._power_mw, self._highest = watts * MW_PER_W, highest

    def places(self) -> List[Tuple[float, float, Tuple[int, int]]]:
        """Volts, milliamperes and the corner that is put there."""
        (ua_lo, ua_hi), (ia_lo, ia_hi) = self.getViewBox().viewRange()
        comes_in = max(ua_lo, self._power_mw / ia_hi) if ia_hi > 0 else ua_hi
        goes_out = min(ua_hi, self._power_mw / ia_lo) if ia_lo > 0 else ua_hi
        over = ua_lo + _OVER_THE_HYPERBOLA * (ua_hi - ua_lo)
        at = [(over, _TO_THE_RIGHT_AND_UP)] if self._highest and comes_in < over < goes_out else []
        at += [(min(goes_out, ua_lo + share * (ua_hi - ua_lo)), _TO_THE_LEFT_AND_DOWN) for share in _UNDER_THE_HYPERBOLA]
        return [(ua, self._power_mw / ua, corner) for ua, corner in at if ua > comes_in]

    def stand_at(self, place: Tuple[float, float, Tuple[int, int]]) -> None:
        ua, ia, corner = place
        self.setAnchor(corner)
        self.setPos(ua, ia)

    def lines_over(self, inside: QRectF) -> List[QRectF]:
        return []


def room_of(name: pg.TextItem) -> QRectF:
    """The room of a name on the scene. (It finds that when it is painted, and in a view
    of another size it has not been yet.)"""
    name.updateTransform(force=True)
    return name.sceneBoundingRect()


def _letters_in(room: QRectF) -> QRectF:
    return room.adjusted(_MARGIN_PX, _MARGIN_PX, -_MARGIN_PX, -_MARGIN_PX)


def keep_apart(names: Sequence[LineName], off: Sequence[QRectF], inside: QRectF) -> List[QRectF]:
    """Put each name at the first of its places where it lies whole ``inside`` the view,
    on none of the others and ``off`` these rooms - and, where there is such a one, struck
    through by none of the straight lines -, else at the best of them, and give back the
    rooms they take. One whose line is not in the view is not shown."""
    taken: List[QRectF] = []
    in_the_view = [name for name in names if name.places()]
    lines = [strip for name in in_the_view for strip in name.lines_over(inside)]

    def is_clear(name: LineName, place: object, of: Sequence[QRectF]) -> bool:
        name.stand_at(place)
        letters = _letters_in(room_of(name))
        return inside.contains(letters) and not any(
            letters.intersects(other) for other in (*off, *map(_letters_in, taken), *of))

    for name in names:
        places = name.places()
        name.setVisible(bool(places))
        if places:
            if not any(is_clear(name, place, of) for of in (lines, ()) for place in places):
                name.stand_at(places[0])
            taken.append(room_of(name))
    return taken
