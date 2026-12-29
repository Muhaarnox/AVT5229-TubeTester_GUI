"""What the 2D plot shows of the limit of the screen power.

A reading at which the screen takes more than its tube may give it is marked, on
every measured curve in sight and on no other. The region over the limit is
filled only where all the curves in sight are of one tube at one screen voltage,
or with its screen going with the anode: at another screen voltage the limit
stands elsewhere, and over the curves taken there the region would say what is
not so. (A model of that tube at that voltage is no other.)
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Collection, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pyqtgraph as pg
from PySide6.QtGui import QColor, QPen

from app.plotting.context import RendererContext
from app.plotting.groups_2d import Groups2D, SeriesCurves
from app.plotting.legend import screens_text
from app.plotting.line_filters import LineFilters
from app.plotting.line_style import LineStyle
from app.plotting.middle_note import TopNote
from app.plotting.overlays import ScreenLimit, TubeLimits, put_over_the_curves
from i18n_setup import t
from lm19.label_formats import PARTS_SEPARATOR
from lm19.plot_style import COLOR_PG2, COLOR_PG2_INK
from lm19.plotting.grids import nominal_key, tracking_offset
from lm19.plotting.screen_power import BoundaryPoint, limit_boundary, over_the_limit, to_the_walls

# ── module local constants ──
# How strongly the region is drawn over the curves: its fill and its boundary;
# the marks of the readings over the limit and their size, pixels.
_FILL_ALPHA = 30
_LINE_ALPHA = 220
_MARK_ALPHA = 230
_MARK_SIZE = 7
_LINE_WIDTH = 2.0
# The boundary where it was measured, in long dashes, and where it is an
# estimate, in dots: the dash and the gap, in widths of the line.
_MEASURED, _ESTIMATED = (6.0, 2.5), (1.0, 2.5)
# Between two stretches of one line.
_GAP = float("nan")
# The words stand over the middle of the region: so many places along the plot
# are asked whether it is there.
_PLACES_ALONG = 101
_IN_THE_MIDDLE = 0.5


def _color(alpha: int) -> QColor:
    color = pg.mkColor(COLOR_PG2)
    color.setAlpha(alpha)
    return color


def _pen(dashes: Sequence[float]) -> QPen:
    pen = pg.mkPen(_color(_LINE_ALPHA), width=_LINE_WIDTH)
    pen.setDashPattern(list(dashes))
    return pen


@dataclass(frozen=True)
class _Family:
    """The measured curves of a series at one screen level - all of them, where it
    is of none (``level`` is ``None``) - and the limit of its tube; ``None`` - it
    has no screen, or its card gives no limit. ``ua_threshold`` - within what the
    readings of the anode are of one setting."""

    series_id: int
    level: Optional[float]
    curves: Sequence[Sequence[Dict]]
    limit: Optional[ScreenLimit]
    ua_threshold: float

    @cached_property
    def over(self) -> List[Dict]:
        """The readings over the limit."""
        return [] if self.limit is None else [
            point for curve in self.curves for point in over_the_limit(curve, self.limit.watts)]

    @cached_property
    def boundary(self) -> List[BoundaryPoint]:
        """The line the region over the limit lies above."""
        return [] if self.limit is None else limit_boundary(
            self.curves, self.limit.watts, self.ua_threshold)

    @cached_property
    def offset(self) -> Optional[float]:
        """How far the screen stands from the anode; ``None`` - it stands at a
        voltage of its own."""
        if self.level is not None:
            return None
        return tracking_offset([point for curve in self.curves for point in curve]) or 0.0

    @property
    def reads_its_screen(self) -> bool:
        return any("ig2" in point for curve in self.curves for point in curve)


class _OfAModel(NamedTuple):
    """The curves of a model at one screen level, the series it is fitted to and
    whether there is a limit for the tube of that."""

    series_id: int
    fitted_to: int
    level: Optional[float]
    is_limited: bool


def _by_level(curves: SeriesCurves, at_levels: bool) -> Dict[Optional[float], List[List[Dict]]]:
    """The curves of a series by their screen level; ``at_levels`` False - it is
    of none."""
    found: Dict[Optional[float], List[List[Dict]]] = {}
    for _ug1, level, points in curves.curves(at_levels):
        found.setdefault(level, []).append(points)
    return found


def _stretches(line: Sequence[BoundaryPoint], measured: bool) -> Tuple[List[float], List[float]]:
    """The parts of a boundary between two points it was measured at, or the
    others, parted by gaps."""
    uas: List[float] = []
    ias: List[float] = []
    for one, following in zip(line, line[1:]):
        if (one.measured and following.measured) is not measured:
            continue
        if not uas or uas[-1] != one.ua:
            uas += [_GAP, one.ua]
            ias += [_GAP, one.ia]
        uas.append(following.ua)
        ias.append(following.ia)
    return uas, ias


class ScreenPowerMarks:
    """The marks of the 2D plot, by the ``filters`` its curves are hidden by, in
    the ``style`` of the plots and with the readings taken for one as everywhere
    on them (``ctx``)."""

    def __init__(self, plot: pg.PlotWidget, filters: LineFilters, style: LineStyle, ctx: RendererContext) -> None:
        self._plot = plot
        self._filters = filters
        self._style = style
        self._ctx = ctx
        self._families: List[_Family] = []
        self._models: List[_OfAModel] = []
        # The boundary of the region that is drawn, from wall to wall; empty -
        # there is none.
        self._line: List[BoundaryPoint] = []
        self._words = ""
        self.note = TopNote(plot, COLOR_PG2_INK)
        plot.getPlotItem().getViewBox().sigRangeChanged.connect(self._hang_the_words)

    def take(self, groups: Groups2D, limits: TubeLimits, following: Collection[int]) -> None:
        """The curves that are on the plot now, and what the screens of their
        tubes may take; none - nothing is asked for. ``following`` - the series of
        no screen level of their own."""
        self._families, self._models = [], []
        if not limits.screens:
            return
        for sid, curves in {**groups.beside, **({0: groups.scan} if groups.scan is not None else {})}.items():
            by_level = _by_level(curves, sid not in following)
            if sid in limits.fitted_to:
                parent = limits.fitted_to[sid]
                self._models += [_OfAModel(sid, parent, level, parent in limits.screens) for level in by_level]
            else:
                self._families += [_Family(sid, level, of_level, limits.screens.get(sid), self._ctx.ua_cluster_thr)
                                   for level, of_level in by_level.items()]

    def drop(self, series_ids: Collection[int]) -> None:
        """These series were taken off the plot."""
        self._families = [family for family in self._families if family.series_id not in series_ids]
        self._models = [model for model in self._models if model.series_id not in series_ids]

    def forget(self) -> None:
        """There is nothing on the plot."""
        self._families, self._models, self._line, self._words = [], [], [], ""
        self.note.hide()

    # ── a drawing ──

    def draw(self) -> List[pg.GraphicsObject]:
        """Mark what is in sight now."""
        in_sight = [family for family in self._families if self._is_in_sight(family.series_id, family.level)]
        family = self._the_only_one(in_sight)
        self._line = [] if family is None else self._from_wall_to_wall(family)
        marks = self._region() if self._line else []
        over = [point for one in in_sight for point in one.over]
        if over:
            marks.append(pg.PlotDataItem(
                [p["ua"] for p in over], [p["ia"] for p in over], pen=None, symbol="o",
                symbolSize=_MARK_SIZE, symbolBrush=pg.mkBrush(_color(_MARK_ALPHA)),
                symbolPen=pg.mkPen(COLOR_PG2, width=1)))
        self._words = self._name_of(family) if self._line else self._what_the_marks_leave_out(in_sight)
        self._hang_the_words()
        return put_over_the_curves(self._plot, marks)

    def _is_in_sight(self, series_id: int, level: Optional[float]) -> bool:
        return self._filters.keeps_series(series_id) and self._filters.keeps_screen(level)

    def _the_only_one(self, in_sight: Sequence[_Family]) -> Optional[_Family]:
        """The family all the curves in sight are of; ``None`` - they are of
        several, or of none."""
        if len(in_sight) != 1:
            return None
        (family,) = in_sight
        others = [model for model in self._models if self._is_in_sight(model.series_id, model.level)
                  and not (model.fitted_to == family.series_id and self._is_one_level(model.level, family.level))]
        return None if others else family

    def _is_one_level(self, one: Optional[float], other: Optional[float]) -> bool:
        if one is None or other is None:
            return one is other
        return abs(one - other) <= self._ctx.ug2_cluster_thr

    def _from_wall_to_wall(self, family: _Family) -> List[BoundaryPoint]:
        (left, right), _currents = self._view()
        return to_the_walls(family.boundary, max(left, 0.0), right, family.offset)

    def _region(self) -> List[pg.GraphicsObject]:
        """All there is over the boundary, to the top of the plot."""
        _volts, (_bottom, top) = self._view()
        uas = [point.ua for point in self._line]
        region = pg.FillBetweenItem(
            pg.PlotDataItem(uas, [point.ia for point in self._line]), pg.PlotDataItem(uas, [top] * len(uas)),
            brush=pg.mkBrush(_color(_FILL_ALPHA)))
        return [region, *(
            pg.PlotDataItem(*_stretches(self._line, measured), connect="finite", pen=_pen(dashes))
            for measured, dashes in ((True, _MEASURED), (False, _ESTIMATED)))]

    def _view(self) -> List[List[float]]:
        return self._plot.getPlotItem().getViewBox().viewRange()

    # ── the words over it ──

    def _name_of(self, family: _Family) -> str:
        """What the region over the limit is of."""
        parts = [t("plot.Pg2_over_limit", limit=f"{family.limit.watts:g}")]
        if family.level is not None:
            # (called as the list of the levels calls it)
            ticked = self._filters.screens
            parts.append(screens_text([family.level if ticked is None else nominal_key(family.level, ticked[0])]))
        if family.limit.tube:
            parts.append(family.limit.tube)
        return PARTS_SEPARATOR.join(parts)

    def _what_the_marks_leave_out(self, in_sight: Sequence[_Family]) -> str:
        """Why no reading is marked, or none of some curves; "" - the marks say it
        all, or there is no curve in sight of a tube that has a limit."""
        limited = [family for family in in_sight if family.limit is not None]
        if not limited:
            of_models = [model for model in self._models if model.is_limited
                         and self._is_in_sight(model.series_id, model.level)]
            return t("plot.Pg2_measured_only") if of_models else ""
        read = [family for family in limited if family.reads_its_screen]
        if not read:
            return t("plot.Pg2_not_measured")
        said = [] if any(family.over for family in read) else [t("plot.Pg2_none_over")]
        if len(read) < len(limited):
            said.append(t("plot.Pg2_not_on_all"))
        return PARTS_SEPARATOR.join(said)

    def _hang_the_words(self, *_range: object) -> None:
        """They stand at the top of the plot, over the middle of what is in sight
        of the region, and go when nothing of it is: the view has changed."""
        along: Optional[float] = _IN_THE_MIDDLE
        if self._line:
            along = self._middle_of_the_region()
        if self._words and along is not None:
            self.note.say(self._words, along, self._style.label_font_pt())
        else:
            self.note.hide()

    def _middle_of_the_region(self) -> Optional[float]:
        """How far along the top of the plot, of its whole width; ``None`` - it
        does not come to the top anywhere, so it is not in sight."""
        (left, right), (_bottom, top) = self._view()
        places = np.linspace(left, right, _PLACES_ALONG)
        line = np.interp(places, [point.ua for point in self._line], [point.ia for point in self._line],
                         left=np.inf, right=np.inf)
        there = np.flatnonzero(line < top)
        return None if len(there) == 0 else float(there[0] + there[-1]) / 2.0 / (_PLACES_ALONG - 1)
