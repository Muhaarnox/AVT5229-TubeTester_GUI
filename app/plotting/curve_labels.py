"""The labels at the ends of the curves of a line plot, laid out so that
none sits on another.

Tubes of one type lay their curves side by side, and the curves of low
currents end within a few pixels of each other: a label per curve, each
put at the end of its curve, piled into a heap nobody could read. Here
a label is tried at several places beside the end of its curve — the
first one no other label holds is taken — and a label that finds no
free place is not shown. Nor does one take a place where it reads as the
label of a neighbouring curve: those of curves that end together stand in
the order of the curves. Curves of one voltage that end in one place, those
of tubes much alike, have one label between them: "-1 -1 -1" stood in a row
there. The places are a matter of pixels while the
labels live in the coordinates of the data, so they are found again
whenever the view changes.

A label is hidden and shown by the filters of the plot like any other
item (``setVisible``); the layout leaves that alone and marks a label
it found no place for by its opacity.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import (
    Callable, Collection, Dict, Iterator, List, NamedTuple, Optional, Sequence, Set, Tuple,
)

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QObject, QPointF, QRectF, QTimer

from app.plotting.line_names import LineName, keep_apart
from i18n_setup import t
from lm19.label_formats import format_label
from lm19.plot_style import label_ink

# ── module local constants ──
# The label that names a screen level, and the label of an edge curve
# of a fan, choose their places before the labels of single curves do,
# however high those end.
_FIRST_RANK = 1.0e6
# Between the title of a plot and its note on the curve labels.
_TITLE_NOTE_SEPARATOR = "  ·  "
# Between the end of a curve and its label, and between two columns of
# labels, in pixels.
_GAP_PX = 6
# The text of a label stands inside a margin of its item; two labels may
# share that margin, so this much of the height does not count, at the
# top and at the bottom.
_SHARED_MARGIN_PX = 3
# How far over its curve, or under it, a label set back from its end stands, by the
# height of a line: with the digits next to it. (A line off, "-9" stood in the middle
# between two curves of a pentode, nearer to that of -10 V.)
_SET_BACK_BY = (2.0 / 3.0, 1.0)
# Ends of curves closer than this are at one height: no label of theirs has
# to stand above the other.
_SAME_HEIGHT_PX = 1.0
# Labels that overlap by less only touch: a place reckoned from the edge of
# another label is off that edge by the last bit of a number.
_TOUCHING_PX = 0.01
# Changes of the view come in bursts (a drag, a resize): the labels are
# laid out once after a burst.
_LAYOUT_DELAY_MS = 20
# A view smaller than this is not laid out yet: there is nothing to
# measure places against.
_MIN_VIEW_PX = 20.0
_SHOWN, _HIDDEN = 1.0, 0.0
# Under this name a plot keeps the layout of its curve labels, for
# whoever has the plot alone in hand.
_LAYOUT_OF_PLOT = "curve_labels_layout"


@dataclass(frozen=True)
class _Placed:
    """The room a label holds, in pixels, and the end of the curve it is of
    (none for what is no label: the legend)."""
    left: float
    right: float
    top: float
    bottom: float
    end: Optional[Tuple[float, float]] = None
    text: str = ""

    @property
    def middle(self) -> float:
        return (self.top + self.bottom) / 2.0

    @property
    def is_set_back(self) -> bool:
        """It stands over its curve or under it, not beyond the end of it."""
        return self.right <= self.end[0]


class _Crowd:
    """What a label is given its place among: the ends of the curves, with what the
    labels of them read, and the rooms taken by now. In arrays: four scans of a
    pentode have eight hundred curves, all asked about at every place tried."""

    def __init__(self, ends: Sequence[Tuple[float, float, str]], avoided: Sequence[_Placed]) -> None:
        self._numbers: Dict[str, int] = {}
        self._ends = np.array([(x, y, self._number(text)) for x, y, text in ends]).reshape(-1, 3).T
        # ... of the others than those that read so
        self._other_ends: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        # left, right, top, bottom, the height its curve ends at, what it reads
        self._rooms = np.empty((6, len(ends) + len(avoided)))
        self._taken = 0
        for room in avoided:
            self.take(room)

    def _number(self, text: str) -> int:
        return self._numbers.setdefault(text, len(self._numbers))

    def take(self, room: _Placed) -> None:
        # (what is no label is of no curve, and out of no order with any)
        self._rooms[:, self._taken] = (room.left, room.right, room.top, room.bottom,
                                       room.end[1] if room.end is not None else np.nan, self._number(room.text))
        self._taken += 1

    def edges_met(self, place: _Placed) -> Tuple[np.ndarray, np.ndarray]:
        """The upper and the lower edges of what is in the way there."""
        left, right, top, bottom, _end, _text = self._rooms[:, :self._taken]
        met = ((np.minimum(right, place.right) - np.maximum(left, place.left) > _TOUCHING_PX)
               & (np.minimum(bottom, place.bottom) - np.maximum(top, place.top) > _TOUCHING_PX))
        return top[met], bottom[met]

    def tells_apart(self, place: _Placed) -> bool:
        """A label is taken for the curve whose end its beginning stands nearest to:
        that is its own, and no other lies between the two; beside the labels of other
        curves it stands in the order the curves end in. (Labels that read alike say the
        same of either curve. In the second column "-6" stood at the very end of the
        curve of -7 V, which goes on farther to the right.)"""
        (x, y), middle = place.end, place.middle
        end_x, end_y = self._ends_of_others(place.text)
        own = math.hypot(place.left - x, middle - y) - _SAME_HEIGHT_PX
        if own > 0.0 and np.any((end_x - place.left) ** 2 + (end_y - middle) ** 2 < own ** 2):
            return False
        above, below = sorted((y, middle))
        if np.any((above + _SAME_HEIGHT_PX < end_y) & (end_y < below - _SAME_HEIGHT_PX)
                  & (np.abs(end_x - x) <= place.right - place.left)):
            return False
        left, right, top, bottom, ends_at, reads = self._rooms[:, :self._taken]
        # (in one column with it, or in the next one)
        beside = (place.left < right + 2 * _GAP_PX) & (left < place.right + 2 * _GAP_PX)
        apart, off = y - ends_at, middle - (top + bottom) / 2.0
        return not np.any(beside & (reads != self._number(place.text)) & (off * apart < 0.0)
                          & (np.abs(apart) > _SAME_HEIGHT_PX) & (np.abs(off) > _SAME_HEIGHT_PX))

    def _ends_of_others(self, text: str) -> Tuple[np.ndarray, np.ndarray]:
        if text not in self._other_ends:
            x, y, reads = self._ends
            others = reads != self._number(text)
            self._other_ends[text] = x[others], y[others]
        return self._other_ends[text]


def _places(end: Tuple[float, float], text: str, width: float, height: float,
            crowd: _Crowd) -> Iterator[_Placed]:
    """Where a label of this size may stand for a curve that ends here, best
    first: right of the end, or as little above or below that as the labels
    there leave it — a line at most; the same in a second column; a third
    column — and, for a curve that ends at the edge of the view, left of its
    end above and below the line: close to it, else a whole line off."""
    def at(left: float, middle: float) -> _Placed:
        return _Placed(left, left + width, middle - height / 2.0,
                       middle + height / 2.0, end, text)

    def aside(left: float, step: int) -> Optional[_Placed]:
        """The nearest free place of a column above (-1) or below (+1)."""
        place = at(left, end[1])
        while abs(place.middle - end[1]) <= height + _SAME_HEIGHT_PX:
            tops, bottoms = crowd.edges_met(place)
            if not len(tops):
                return place
            edge = float(tops.min() if step < 0 else bottoms.max())
            place = at(left, edge + step * height / 2.0)
        return None

    first = end[0] + _GAP_PX
    second = first + width + _GAP_PX
    for column in (first, second):
        yield at(column, end[1])
        for step in (-1, 1):
            place = aside(column, step)
            if place is not None:
                yield place
    yield at(second + width + _GAP_PX, end[1])
    for off, step in itertools.product(_SET_BACK_BY, (-1, 1)):
        yield at(end[0] - width - _GAP_PX, end[1] + step * off * height)


class _Lines:
    """The lines of a plot in the pixels of its scene. They are asked about by the
    few labels that find no place beyond the end of their curve."""

    def __init__(self, plot_item: pg.PlotItem) -> None:
        self._plot_item = plot_item
        # their points one curve after another, a gap between two: x, y, and
        # which curve a point is of
        self._points: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None

    def leave_it(self, place: _Placed) -> bool:
        """Whether a label set back from the end of its curve is read as the label of
        that one: no other goes through its room - a curve drops fast, and a line
        lower and a little to the left of its end stands another: "-10" stood on the
        curve of -9 V -, and none runs nearer to it."""
        if self._points is None:
            self._points = self._gathered()
        x, y, curve = self._points
        at_the_end = (np.abs(x - place.end[0]) < _SAME_HEIGHT_PX) & (np.abs(y - place.end[1]) < _SAME_HEIGHT_PX)
        x0, x1, y0, y1 = x[:-1], x[1:], y[:-1], y[1:]
        of_others = ~np.isin(curve[:-1], curve[at_the_end])
        with np.errstate(invalid="ignore", divide="ignore"):
            begins, ends = np.maximum(np.minimum(x0, x1), place.left), np.minimum(np.maximum(x0, x1), place.right)
            slope = np.where(x1 != x0, (y1 - y0) / (x1 - x0), 0.0)
            one, other = y0 + slope * (begins - x0), np.where(x1 != x0, y0 + slope * (ends - x0), y1)
            if np.any(of_others & (begins <= ends) & (np.minimum(one, other) < place.bottom)
                      & (np.maximum(one, other) > place.top)):
                return False
            # how far each stretch of a line is from the middle of the label
            middle, along_x, along_y = (place.left + place.right) / 2.0, x1 - x0, y1 - y0
            along = np.clip(((middle - x0) * along_x + (place.middle - y0) * along_y) / (along_x ** 2 + along_y ** 2), 0.0, 1.0)
            apart = np.hypot(x0 + along * along_x - middle, y0 + along * along_y - place.middle)
        apart = np.where(np.isnan(apart), np.inf, apart)            # (between two curves there is no line)
        return bool(apart[~of_others].min(initial=np.inf) <= apart[of_others].min(initial=np.inf))

    def _gathered(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        view = self._plot_item.getViewBox()
        origin, right, up = (view.mapViewToScene(QPointF(*point)) for point in ((0, 0), (1, 0), (0, 1)))
        gap = np.full((1, 2), np.nan)
        points = np.concatenate([gap, *(part for item in self._plot_item.listDataItems()
                                        if isinstance(item, pg.PlotDataItem) and item.isVisible()
                                        and item.getData()[0] is not None
                                        for part in (np.column_stack(item.getData()), gap))])
        x, y = points[:, 0], points[:, 1]
        return (origin.x() + (right.x() - origin.x()) * x + (up.x() - origin.x()) * y,
                origin.y() + (right.y() - origin.y()) * x + (up.y() - origin.y()) * y,
                np.cumsum(np.isnan(x)))


class _Face(NamedTuple):
    """How a label is written; the size of its text, ``None`` - that of the
    application."""

    bold: bool = False
    font_pt: Optional[int] = None


class _Looking(NamedTuple):
    """A label that looks for a place: what it may read, the first that finds one;
    where its curve ends, in the coordinates of the data; who chooses first; its
    colour. ``item`` - ``None`` until it first stands somewhere: of the eight hundred
    curves of four scans a sixth have room for a label, and each takes a millisecond
    to make."""

    readings: Tuple[str, ...]
    end: Tuple[float, float]
    rank: float
    ink: str
    face: _Face
    item: Optional[pg.TextItem]
    chosen: Optional["ChosenLabel"] = None


class _Standing(NamedTuple):
    """A label with its place, and the colours of the curves it is of: its own, and
    those of the same reading that end in the same place."""

    label: _Looking
    place: _Placed
    inks: Set[str]

    def is_at(self, x: float, y: float) -> bool:
        """Whether a curve ends nearer to its own than one label of them has room for:
        a line of its text up or down, its width aside."""
        place = self.place
        return abs(y - place.end[1]) <= place.bottom - place.top and abs(x - place.end[0]) <= place.right - place.left


def _text_item(text: str, color: object, face: _Face) -> pg.TextItem:
    item = pg.TextItem(text, color=color, anchor=(0, 0.5))
    if face != _Face():
        font = item.textItem.font()
        font.setBold(face.bold)
        if face.font_pt is not None:
            font.setPointSize(face.font_pt)
        item.setFont(font)
    return item


def _sides(rect: QRectF) -> Tuple[float, float, float, float]:
    return rect.left(), rect.right(), rect.top(), rect.bottom()


def labelled_title(title: str, what: str) -> str:
    """The title of a plot whose curves are labelled with bare numbers:
    ``title`` and a note that says of what the numbers are (``what`` —
    the name of the quantity with its unit, as an axis gives it)."""
    return title + _TITLE_NOTE_SEPARATOR + t(
        'plot.Curve_labels_note', what=what)


@dataclass
class LabelAsk:
    """A curve asking for its label.

    ``text`` — what the label reads. ``level`` — the screen voltage of
    the curve, ``None`` for a curve of a tube without a screen of its
    own. ``naming_text`` — what the label reads where the curve
    names its screen level; ``None`` — a label does not name it: the
    colour of the curve does, or nothing on this plot. ``ug2_key`` and
    ``ua_key`` — the keys the filters of the plot hide the curve by.
    ``first`` — the label chooses its place before the others (an edge
    curve of a fan).
    """
    series_id: int
    text: str
    level: Optional[float]
    end: Tuple[float, float]
    color: object
    ug2_key: Optional[float] = None
    naming_text: Optional[str] = None
    ua_key: Optional[float] = None
    first: bool = False


@dataclass
class ChosenLabel:
    """A label to make: for the curve of ``ask``, reading ``text``;
    ``names_level`` — it names the screen level of its curve."""
    ask: LabelAsk
    text: str
    names_level: bool
    rank: float


def _full_strength(_ask: LabelAsk) -> float:
    return _SHOWN


def _ink_of(color: object) -> str:
    """The ink of a label of a curve of this colour: two of one ink are of one
    colour to the eye."""
    return label_ink(pg.mkColor(color).name())


def choose_labels(asks: Sequence[LabelAsk]) -> List[ChosenLabel]:
    """The labels to make for the curves that asked: one each. (One for the same
    curve of several tubes, at the highest of their ends, left the others without
    a label - and beside them stood those of other curves: the "-3" of one tube at
    the end of the curve of -1 V of another.) Where labels name levels the top
    curve of each screen level of a tube does. Labels that would sit on one
    another, and those of curves that end in one place, are sorted out by the
    layout."""
    tops: Dict[Tuple[int, str], LabelAsk] = {}
    for ask in asks:
        if ask.level is None or ask.naming_text is None:
            continue
        level = format_label("ug2_value", ask.level)
        top = tops.get((ask.series_id, level))
        if top is None or ask.end[1] > top.end[1]:
            tops[(ask.series_id, level)] = ask
    naming = {id(ask) for ask in tops.values()}
    chosen = []
    for ask in asks:
        names_level = id(ask) in naming
        chosen.append(ChosenLabel(
            ask, ask.naming_text if names_level else ask.text, names_level,
            ask.end[1] + (_FIRST_RANK if names_level or ask.first else 0.0)))
    return chosen


def lay_out_labels_of(plot_item: pg.PlotItem) -> None:
    """Lay the curve labels of a plot out now, not once the burst of
    changes is over: a picture taken of a plot at a size it does not
    have on the screen is taken before any burst ends, and its labels
    would stand where the size of the window put them. A plot without
    curve labels is left alone."""
    layout = getattr(plot_item, _LAYOUT_OF_PLOT, None)
    if layout is not None:
        layout.lay_out()


class CurveLabels:
    """The curve-end labels of one plot and their layout."""

    def __init__(self, plot: pg.PlotWidget, *, ink: Optional[str] = None) -> None:
        """``ink`` - the colour of a label that is of no single curve; None -
        that of the axes."""
        self._plot = plot
        self._ink = pg.mkColor(ink or pg.getConfigOption("foreground"))
        self._labels: List[pg.TextItem] = []
        # what the curves of the last drawing asked for, and how a label is made
        # for one of them, of what size; those of the curves in sight - by the one
        # that asked and what it reads -, and of these the labels made so far
        self._asks: List[LabelAsk] = []
        self._make: Optional[Callable[[ChosenLabel], pg.TextItem]] = None
        self._font_pt: Optional[int] = None
        self._wanted: Dict[Tuple[int, str], ChosenLabel] = {}
        self._made: Dict[Tuple[int, str], pg.TextItem] = {}
        # how strongly that of a curve is drawn, 0 to 1
        self._strength: Callable[[LabelAsk], float] = _full_strength
        # the width of a text, and the height of its line, in pixels
        self._sizes: Dict[Tuple[str, _Face], Tuple[float, float]] = {}
        self._laying_out = False
        # what the labels keep off: the legend of the plot, and what else is
        # written there
        self._avoided: Optional[pg.GraphicsWidget] = None
        self._names: Callable[[], Sequence[LineName]] = tuple
        self._notes: Callable[[], Sequence[QRectF]] = tuple
        # Made now, while the plot is whole, and owned by it: a signal
        # of a plot being taken apart must find nothing to build on
        # it, and a layout that waited its turn must not come to a
        # plot that is gone.
        self._timer = QTimer(plot if isinstance(plot, QObject) else None)
        self._timer.setSingleShot(True)
        self._timer.setInterval(_LAYOUT_DELAY_MS)
        self._timer.timeout.connect(self.lay_out)
        view = plot.getPlotItem().getViewBox()
        view.sigRangeChanged.connect(self.ask_layout)
        view.sigResized.connect(self.ask_layout)
        setattr(plot.getPlotItem(), _LAYOUT_OF_PLOT, self)

    def add(self, x: float, y: float, text: str, color: object, *,
            bold: bool = False, rank: Optional[float] = None,
            font_pt: Optional[int] = None) -> pg.TextItem:
        """A label for the curve that ends at ``(x, y)``. Labels of a
        higher ``rank`` choose their places first (by default — those
        of the higher curves). ``font_pt`` — the size of its text;
        ``None`` — that of the application."""
        label = _text_item(text, color, _Face(bold, font_pt))
        label.own_color = label.color
        label.face = _Face(bold, font_pt)
        label.curve_end = (float(x), float(y))
        label.layout_rank = float(y) if rank is None else float(rank)
        label.setPos(x, y)
        # the end of the curve is in the bounds of the data already,
        # and a label that moved the view would be laid out for ever
        self._plot.addItem(label, ignoreBounds=True)
        self._labels.append(label)
        if not self._laying_out:
            self.ask_layout()
        return label

    def draw_as_strong(self, as_strong: Callable[[LabelAsk], float]) -> None:
        """Draw the labels of the curves as strongly as this says, 0 to 1. One that has
        found no place stays hidden, and has it when it finds one."""
        self._strength = as_strong
        for label in self._made.values():
            if label.opacity() > _HIDDEN:
                label.setOpacity(as_strong(label.ask))

    def clear(self) -> None:
        """Take every label off the plot."""
        for label in self._labels:
            self._plot.removeItem(label)
        self._labels = []
        self._asks, self._wanted, self._made = [], {}, {}
        self._strength = _full_strength
        self._sizes.clear()

    def label_curves(self, asks: Sequence[LabelAsk], make: Callable[[ChosenLabel], pg.TextItem],
                     font_pt: Optional[int] = None) -> None:
        """Label the curves of a drawing (:func:`choose_labels` says with
        what); ``make`` puts a label on the plot, once there is a place for it, and
        returns it, with its text of ``font_pt``."""
        self._asks, self._make, self._font_pt = list(asks), make, font_pt
        self.label_those(lambda _ask: True)

    def label_those(self, in_sight: Callable[[LabelAsk], bool]) -> None:
        """Label those of the curves that are ``in_sight``. The top one of a
        screen level names it: with that one hidden the next does."""
        self._wanted = {(id(chosen.ask), chosen.text): chosen for chosen in
                        choose_labels([ask for ask in self._asks if in_sight(ask)])}
        for key, label in self._made.items():
            label.setVisible(key in self._wanted)
        self.ask_layout()

    def asked_for(self) -> List[ChosenLabel]:
        """What the curves in sight are to be called, whether there is room for it or
        not."""
        return list(self._wanted.values())

    def forget_series(self, series_ids: Collection[int]) -> None:
        """The curves of these series are gone from the plot, and so is what
        they asked for (:meth:`label_those` labels what is left)."""
        for ask in self._asks:
            if ask.series_id in series_ids:
                for key in [key for key in self._made if key[0] == id(ask)]:
                    self._plot.removeItem(self._made.pop(key))
        self._asks = [ask for ask in self._asks if ask.series_id not in series_ids]

    def shown(self) -> List[pg.TextItem]:
        """The labels a reader of the plot sees."""
        return [label for label in self._labels
                if label.isVisible() and label.opacity() > _HIDDEN]

    def avoid(self, item: Optional[pg.GraphicsWidget]) -> None:
        """Keep the labels off ``item`` — the legend of the plot: a
        label under it cannot be read. The labels are laid out anew
        whenever the item moves, is resized, shown or hidden."""
        if item is self._avoided:
            return
        self._avoided = item
        if item is not None:
            item.geometryChanged.connect(self.ask_layout)
            item.visibleChanged.connect(self.ask_layout)
        self.ask_layout()

    def keep_off(self, names: Callable[[], Sequence[LineName]],
                 notes: Callable[[], Sequence[QRectF]] = tuple) -> None:
        """Keep the labels off what the lines over the curves are called: these
        ``names`` take their places before them, off the ``notes``, the rooms of what
        else is written on the plot. Both are asked for at every layout."""
        self._names, self._notes = names, notes

    def ask_layout(self, *_args: object) -> None:
        """Lay the labels out once the current burst of changes is
        over."""
        self._timer.start()

    def lay_out(self) -> None:
        """Give every label a place no other label holds, the labels of
        the highest rank first; a label left without one is not shown, nor one
        that another stands for: it reads the same, of a curve that ends in the
        same place. That one is of no single curve then, and in the ink of the
        plot unless they are all of one colour.
        A view that has no size yet leaves the labels where they are."""
        plot_item = self._plot.getPlotItem()
        if plot_item is None:
            # the plot was closed while a layout was waiting its turn
            return
        # a label taken off the plot by its series is no label any more
        self._labels = [label for label in self._labels
                        if label.scene() is not None]
        view = plot_item.getViewBox()
        # the range a view fits to new curves is worked out when it is
        # painted; the places are measured against it now
        view.prepareForPaint()
        inside = view.sceneBoundingRect()
        if inside.width() < _MIN_VIEW_PX or inside.height() < _MIN_VIEW_PX:
            return
        avoided = self._avoided
        rooms = list(self._notes())
        if avoided is not None and avoided.scene() is not None and avoided.isVisible():
            rooms.append(avoided.sceneBoundingRect())
        rooms += keep_apart(self._names(), rooms, inside)
        kept_off = [_Placed(*_sides(one)) for one in rooms]
        room = _Placed(*_sides(inside))
        # sorted() keeps the order of asking among equal ranks
        looking = sorted(self._looking(), key=lambda label: -label.rank)
        spots = [view.mapViewToScene(QPointF(*label.end)) for label in looking]
        ends = [(spot.x(), spot.y(), label.readings[0]) for label, spot in zip(looking, spots)]
        crowd, lines = _Crowd(ends, kept_off), _Lines(plot_item)
        standing: Dict[str, List[_Standing]] = {}
        for label, (x, y, _text) in zip(looking, ends):
            place = None
            for reading in label.readings:
                stands_for_it = next((other for other in standing.get(reading, ()) if other.is_at(x, y)), None)
                if stands_for_it is not None:
                    stands_for_it.inks.add(label.ink)
                    break
                place = self._free_place(room, self._size(reading, label.face), (x, y), reading, crowd, lines)
                if place is not None:
                    break
            if place is not None:
                crowd.take(place)
                standing.setdefault(place.text, []).append(_Standing(label, place, {label.ink}))
            elif label.item is not None:
                label.item.setOpacity(_HIDDEN)
        self._laying_out = True
        try:
            for one in itertools.chain.from_iterable(standing.values()):
                self._stand(one, view)
        finally:
            self._laying_out = False

    def _looking(self) -> Iterator[_Looking]:
        """Those of the curves in sight, and those put on the plot by themselves."""
        for key, chosen in self._wanted.items():
            # (one that says the screen level of its curve as well is twice as long)
            yield _Looking((chosen.text, chosen.ask.text) if chosen.names_level else (chosen.text,), chosen.ask.end,
                           chosen.rank, _ink_of(chosen.ask.color), _Face(chosen.names_level, self._font_pt),
                           self._made.get(key), chosen)
        of_curves = set(map(id, self._made.values()))
        for item in self._labels:
            if id(item) not in of_curves and item.isVisible():
                yield _Looking((item.toPlainText(),), item.curve_end, item.layout_rank, _ink_of(item.own_color),
                               item.face, item)

    def _size(self, text: str, face: _Face) -> Tuple[float, float]:
        if (text, face) not in self._sizes:
            whole = _text_item(text, self._ink, face).boundingRect()
            self._sizes[text, face] = whole.width(), max(1.0, whole.height() - 2 * _SHARED_MARGIN_PX)
        return self._sizes[text, face]

    def _stand(self, one: _Standing, view: pg.ViewBox) -> None:
        """Put a label at its place, made if it has not stood before."""
        chosen, item = one.label.chosen, one.label.item
        if item is None:
            item = self._made[id(chosen.ask), chosen.text] = self._make(chosen)
            item.ask = chosen.ask
        if item.toPlainText() != one.place.text:
            item.setText(one.place.text)
        color = item.own_color if len(one.inks) == 1 else self._ink
        if item.color != color:        # (to set it takes the text to be laid out anew)
            item.setColor(color)
        item.setOpacity(_SHOWN if chosen is None else self._strength(chosen.ask))
        at = view.mapSceneToView(QPointF(one.place.left, one.place.middle))
        item.setPos(at.x(), at.y())

    @staticmethod
    def _free_place(room: _Placed, size: Tuple[float, float], end: Tuple[float, float],
                    text: str, crowd: _Crowd, lines: _Lines) -> Optional[_Placed]:
        """The first place of a label of this ``size`` that lies in the ``room`` of the
        view, on no label placed before it and where it is not taken for the label
        of another curve; ``None`` — there is none."""
        for place in _places(end, text, *size, crowd):
            if (place.left < room.left or place.right > room.right
                    or place.top < room.top or place.bottom > room.bottom
                    or len(crowd.edges_met(place)[0])
                    or not crowd.tells_apart(place)
                    or (place.is_set_back and not lines.leave_it(place))):
                continue
            return place
        return None
