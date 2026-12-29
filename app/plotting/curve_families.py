"""The drawing of the Transfer and the Curves plots: a quantity over a voltage,
as families of curves — a curve per level of the other voltage, a family per
screen level of a series.

What is read (Ia, Ig2, Pa, Pg2, their ratio) is drawn through the measured
points; a slope (Gm, Rp, µ) — over the cells of the grid it is computed in.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Collection, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt

from app.plotting.context import RendererContext
from app.plotting.curve_labels import LabelAsk
from app.plotting.heat_map import why_no_slope
from app.plotting.legend import mark_sample, screens_text
from app.plotting.line_names import NameAlongALine
from app.plotting.line_filters import is_ticked
from app.plotting.line_plot import ALL_HIDDEN, JoinedCurves, LinePlot, SeriesShown
from app.plotting.line_style import SCAN_SYMBOL, Color, ColorRange, pen_style_of, places_of_tubes
from app.ui_theme import plot_label_font
from i18n_setup import t
from lm19.constants import IG2_NEAR_ZERO_MA, MW_PER_W
from lm19.curve_data import (
    CURVE_GM,
    CURVE_IA,
    CURVE_IA_PER_IG2,
    CURVE_IG2,
    CURVE_MU,
    CURVE_PA,
    CURVE_PG2,
    CURVE_READ_OFF_POINTS,
    CURVE_RP,
    CURVE_UA,
    CURVE_UG1,
    CURVE_UG2,
    CurveData,
    build_curves_fields,
)
from lm19.label_formats import PARTS_SEPARATOR, format_label, slice_label
from lm19.plot_look import LABEL_DETAIL_NAMED
from lm19.plot_style import (
    COLOR_LEGEND_NEUTRAL,
    COLOR_LIMIT,
    COLOR_PLOT_NOTE,
    SERIES_MARKERS,
    level_shades,
)
from lm19.plotting.grids import (
    BETWEEN_KEY,
    build_ia_grid,
    cluster_nominal,
    clustered_levels,
    compute_gm_rp_grids,
    filter_ug2_multi,
    grid_level_names,
    grid_nominals,
    has_screen,
    nominal_key,
    shared_ua_levels,
    slice_points,
    slopes_at_the_centres,
    steps_too_small_to_read,
)

# What is read off the screen grid: nothing to draw for a series that
# carries no readings of it.
_SCREEN_Y_PARAMS = (CURVE_IG2, CURVE_PG2, CURVE_IA_PER_IG2)
# The names of the axes.
Y_LABELS = {
    CURVE_GM: 'plot.Gm_mA_V',
    CURVE_RP: 'plot.Rp_kOhm',
    CURVE_MU: 'plot.mu',
    CURVE_IA: 'plot.Ia_mA',
    CURVE_IG2: 'plot.Ig2_mA',
    CURVE_PA: 'plot.Pa_W',
    CURVE_PG2: 'plot.Pig2_W',
    CURVE_IA_PER_IG2: 'plot.Ia_Ig2_ratio',
}
_X_LABELS = {CURVE_UA: 'plot.Ua_V', CURVE_UG1: 'plot.Ug1_V', CURVE_UG2: 'plot.Ug2_V'}

# ── module local constants ──
# The dots of the measured points, pixels.
CURVES_SYMBOL_SIZE = 4
# A slice along Ug1 is a line through the curves that run past its
# anode voltage: one curve there is one point, not a slice.
_CURVES_OF_A_SLICE = 2
# A curve is a line between two of its points at least.
_POINTS_OF_A_CURVE = 2
# How far along the plot the line of a nominal slope may have its name: out of the
# corner the legend stands in as it is.
_SLOPE_NAMED_AT = (0.75, 0.65, 0.55, 0.45, 0.35, 0.25, 0.15, 0.85)


def _by_series(points: Sequence[Dict]) -> Dict[int, List[Dict]]:
    by_sid: Dict[int, List[Dict]] = {}
    for p in points:
        by_sid.setdefault(p.get("series_id", 0), []).append(p)
    return by_sid


def _reads_the_screen(points: List[Dict]) -> bool:
    """True when the series was taken with a screen grid and its current
    was read: a triode has no screen, and a file of third-party data may
    hold a pentode without the screen current — drawn from such points
    it would be a line at zero that says "no current"."""
    return has_screen(points) and any("ig2" in p for p in points)


def ua_slice_levels(points: Sequence[Dict], ctx: RendererContext,
                    following: Collection[int]) -> List[float]:
    """The anode voltages a family along Ug1 is sliced at, one list
    for everything drawn together: for every series and every screen
    level of it, the voltages its curves have in common
    (:func:`shared_ua_levels`).

    One list, so that tubes measured on different grids are sliced
    at the same voltages and can be compared: a tube not measured at
    a voltage of another's grid gives the points between its own. A
    voltage a single curve was measured at (the end a scan gave it
    short of a limit, a point refined on it alone) is in no list.
    """
    levels: Set[float] = set()
    for sid, series in _by_series(points).items():
        for one_level in filter_ug2_multi(
                series, sid in following, None, ctx.ug2_cluster_thr).values():
            levels.update(shared_ua_levels(
                one_level, ctx.ua_cluster_thr, ctx.ug1_cluster_thr,
                at_least=_CURVES_OF_A_SLICE))
    return clustered_levels(levels, ctx.ua_cluster_thr)


@dataclass(frozen=True)
class NominalSlope:
    """The slope the card of a tube gives, mA/V, for the connection the ``series``
    were measured in; ``name`` - whose it is, "" - nothing else is there to take it
    for."""

    value: float
    series: FrozenSet[int]
    name: str = ""


# ── what a curve is made of ──

def read_values(points: Sequence[Dict], y_param: str) -> List[float]:
    """What the points read of a quantity (one of ``CURVE_READ_OFF_POINTS``)."""
    if y_param == CURVE_IA:
        return [p.get("ia", 0.0) for p in points]
    if y_param == CURVE_IG2:
        return [p.get("ig2", 0.0) for p in points]
    if y_param == CURVE_PA:
        return [p.get("ua", 0.0) * p.get("ia", 0.0) / MW_PER_W for p in points]
    if y_param == CURVE_PG2:
        return [p.get("ug2", 0.0) * p.get("ig2", 0.0) / MW_PER_W for p in points]
    if y_param == CURVE_IA_PER_IG2:
        # (no screen current, no ratio: the curve has a gap there)
        return [p.get("ia", 0.0) / p.get("ig2", 0.0)
                if p.get("ig2", 0.0) > IG2_NEAR_ZERO_MA else math.nan
                for p in points]
    return [0.0] * len(points)


def extra_of_points(points: Sequence[Dict]) -> Dict[str, np.ndarray]:
    """What the marker reads of a curve besides, at each of its points."""
    def of(key: str) -> np.ndarray:
        return np.array([p.get(key, 0.0) for p in points], dtype=float)

    ua, ia = of("ua"), of("ia")
    return {CURVE_UA: ua, CURVE_UG1: of("ug1"), CURVE_UG2: of("ug2"), CURVE_IA: ia,
            CURVE_IG2: of("ig2"), CURVE_PA: ua * ia / MW_PER_W}


def extra_of_cells(ua: object, ug1: object, ia: Sequence[float],
                   ug2: Optional[float] = None) -> Dict[str, np.ndarray]:
    """The same of a curve over the cells of a grid, one of whose voltages is
    one for all of it."""
    current = np.array(ia, dtype=float)
    ua, ug1 = (np.array(np.broadcast_to(np.asarray(volts, dtype=float), current.shape))
               for volts in (ua, ug1))
    extra = {CURVE_UG1: ug1, CURVE_UA: ua, CURVE_IA: current, CURVE_PA: ua * current / MW_PER_W}
    if ug2 is not None:
        extra[CURVE_UG2] = np.full(current.shape, ug2)
    return extra


def _midway(volts: Sequence[float]) -> List[float]:
    return [(one + following) / 2.0 for one, following in zip(volts, volts[1:])]


def _mean_of_the_corners(ia: np.ndarray) -> np.ndarray:
    """The current of each cell of a grid by those of its corners that were
    read."""
    corners = np.stack([ia[:-1, :-1], ia[:-1, 1:], ia[1:, :-1], ia[1:, 1:]])
    read = ~np.isnan(corners)
    count = read.sum(axis=0)
    total = np.where(read, corners, 0.0).sum(axis=0)
    return np.divide(total, count, out=np.full(total.shape, np.nan), where=count > 0)


@dataclass(frozen=True)
class _SlopeGrid:
    """A slope over the cells it is read in: ``values`` — a row per grid voltage
    ``ug1``, a column per anode voltage ``ua`` —, ``ia`` — the current of each
    cell, ``names`` — what the grid voltages are called. ``unread_ma`` — the steps
    of the current too small to read a slope, where much of it is without one
    (:func:`steps_too_small_to_read`)."""

    values: np.ndarray
    ia: np.ndarray
    ua: List[float]
    ug1: List[float]
    names: List[float]
    unread_ma: Tuple[float, ...] = ()

    @classmethod
    def of(cls, y_param: str, grid: Dict, names: List[float]) -> "_SlopeGrid":
        """Of the grid of the anode current ``grid``. Gm is read between two
        grid voltages, Rp between two anode voltages, µ — in the middle of the
        cell."""
        ua, ug1, ia = list(grid["ua_vals"]), list(grid["ug1_vals"]), grid["ia_grid"]
        read_by = {"coarse_from_ma": grid["coarse_from_ma"]}
        unread = steps_too_small_to_read(ua, ia, grid["measured"], **read_by)
        if y_param == CURVE_MU:
            gm, rp = slopes_at_the_centres(ua, ug1, ia, grid["measured"], **read_by)
            return cls(gm * rp, _mean_of_the_corners(ia), _midway(ua), _midway(ug1), _midway(names), unread)
        gm, rp = compute_gm_rp_grids(ua, ug1, ia, grid["measured"], **read_by)
        if y_param == CURVE_GM:
            return cls(gm, (ia[:-1] + ia[1:]) / 2.0, ua, _midway(ug1), _midway(names))
        return cls(rp, (ia[:, :-1] + ia[:, 1:]) / 2.0, _midway(ua), ug1, names, unread)


@dataclass(frozen=True)
class _Tube:
    """A series being drawn: its points, the style of its lines, the marker of
    the tube with its size (``None`` — plain dots). ``at_no_level`` — a triode,
    a screen that follows the anode."""

    sid: int
    points: List[Dict]
    pen_style: Qt.PenStyle
    marker: Optional[Tuple[Optional[str], int]]
    at_no_level: bool
    grid_levels: List[float]
    grid_names: Dict[float, float]

    @property
    def symbol(self) -> Tuple[Optional[str], int]:
        """What stands at its points, and its size: the marker of the tube when
        one is asked for, else plain dots."""
        return self.marker or (SCAN_SYMBOL, CURVES_SYMBOL_SIZE)

    def grid_name(self, ug1: float) -> float:
        """What the grid level of a reading is called
        (:func:`grid_level_names`)."""
        return self.grid_names[nominal_key(ug1, self.grid_levels)]


@dataclass(frozen=True)
class _Level:
    """One screen level of a tube: its voltage (``None`` — the tube is at none),
    the colour of its curves (``None`` — each has one of its own), what is added
    to their names under the mouse."""

    volts: Optional[float] = None
    color: Optional[Color] = None
    suffix: str = ""


@dataclass(frozen=True)
class _Line:
    """A curve to draw. It is taken at ``step`` of the quantity ``of`` ("ug1",
    "ua"), the ``turn``-th of its family; ``suffix`` is added to its full name,
    which the marker shows, ``mark`` — to its label. ``between`` — the points
    that were not measured: they stand between two measured points of their
    curve. ``ua_key`` — what the filter of the Transfer plot knows a slice by.
    ``first`` — its label chooses its place before the others."""

    xs: List[float]
    ys: List[float]
    of: str
    step: float
    turn: int
    extra: Dict[str, np.ndarray]
    suffix: str = ""
    mark: str = ""
    between: Sequence[bool] = ()
    ua_key: Optional[float] = None
    first: bool = False


def _only_at_the_measured(sizes: Union[int, List[int]], between: Sequence[bool]) -> Union[int, List[int]]:
    """The sizes of the symbols of a curve with nothing drawn at the points that
    were not measured; ``sizes`` is one size for all or a size per point."""
    if not any(between):
        return sizes
    per_point = sizes if isinstance(sizes, list) else [sizes] * len(between)
    return [0 if computed else size for size, computed in zip(per_point, between)]


# ── how the curves are coloured ──

@dataclass
class _FamiliesLook:
    """How the curves of one drawing are coloured — by the rules of the 2D plot.

    ``levels`` — the screen levels of each series that has a screen of
    its own, rising. ``color_range`` — the screen voltages the colour
    map spans where a curve is coloured by its screen voltage (the
    colour mode); ``None`` — no curve is. ``tube_colors`` — the colour
    of each series where several are shown: the colour of a tube
    without a screen, and — in the family mode — of every tube, its
    screen levels going from a light shade to a dark one. Empty for a
    series shown alone: it is coloured as it always was.
    """

    levels: Dict[int, List[float]] = field(default_factory=dict)
    color_range: Optional[ColorRange] = None
    tube_colors: Dict[int, str] = field(default_factory=dict)

    def by_screen(self, series_id: int) -> bool:
        """The curves of the series are coloured by their screen
        voltage."""
        return self.color_range is not None and series_id in self.levels

    @property
    def scale(self) -> Optional[ColorRange]:
        """The scale to show beside the curves; of a single voltage it would
        have no figure."""
        return (self.color_range if self.color_range is not None
                and self.color_range[0] < self.color_range[1] else None)

    def levels_to_name(self, series_id: int) -> Optional[List[float]]:
        """The screen levels the legend line of a tube names: those drawn in
        its shades, or the one no scale shows."""
        if self.shades(series_id) is None and (
                self.scale is not None or not self.by_screen(series_id)):
            return None
        return self.levels[series_id]

    def shades(self, series_id: int) -> Optional[List[str]]:
        """The shades the screen levels of a tube are drawn in (the
        family mode with several tubes); ``None`` — they are not."""
        tube = self.tube_colors.get(series_id)
        if tube is None or self.color_range is not None:
            return None
        if series_id not in self.levels:
            return None
        return level_shades(tube, len(self.levels[series_id]))


class FamiliesDrawing:
    """One drawing of a quantity over a voltage.

    When there are several series, each is drawn with a distinct pen style —
    and, with markers, a marker shape of its own; its legend line names the tube
    and the mode it was taken in. The colours follow the Ug2 mode of the 2D
    plot: in the colour mode a curve is coloured by its screen voltage on one
    scale for every series; in the family mode several tubes are a colour each
    with a shade per screen level. A curve is labelled with the bare number of
    what it is a curve of, and the labels do not sit on one another."""

    def __init__(self, shown: LinePlot, series: SeriesShown, ctx: RendererContext,
                 y_param: str, x_param: str, *,
                 is_transfer: bool = False, ua_values: Optional[Collection[float]] = None,
                 ua_levels: Optional[Sequence[float]] = None, ub_ref: Optional[float] = None,
                 screenless: Collection[int] = (), nominal_slopes: Sequence[NominalSlope] = ()) -> None:
        """``ua_values`` — the anode voltages of the slices to draw (``None`` —
        all); ``ua_levels`` — the slices there are, of the series out of sight
        as well (``None`` — those of the points drawn); ``ub_ref`` — the supply
        the analysis stands at; ``screenless`` — the series taken without a
        screen grid; ``nominal_slopes`` — those of the cards, lines across the
        curves of Gm."""
        self._shown = shown
        self._style = shown.style
        self._series = series
        self._captions = series.captions(shown.style)
        self._ctx = ctx
        self._y, self._x = y_param, x_param
        self._is_transfer = is_transfer
        self._ua_values = None if ua_values is None else tuple(ua_values)
        self._ub = ub_ref
        self._screenless = screenless
        self._nominal_slopes = nominal_slopes
        self._look = _FamiliesLook()
        self._places: Dict[int, int] = {}
        # The anode voltages a family along Ug1 is sliced at.
        self._ua_levels: List[float] = list(ua_levels or ())
        # The anode voltage the curves along Ug2 of each series are taken at.
        self._slices: Dict[int, float] = {}
        self._curves: List[CurveData] = []
        # Of the tube being drawn, the curves one filter takes in one colour: by
        # the screen level, the anode voltage of the slice, the colour.
        self._lines: Dict[Tuple[Optional[float], Optional[float], int], Tuple[JoinedCurves, Color]] = {}
        # The series that have a curve, drawn or not.
        self._with_curves: Set[int] = set()
        self._asks: List[LabelAsk] = []
        self._levels_named: Set[str] = set()
        # Of the families of a slope, by the series and the screen level:
        # ``_SlopeGrid.unread_ma``.
        self._unread_ma: Dict[Tuple[int, Optional[float]], Tuple[float, ...]] = {}

    @property
    def shows(self) -> Tuple[str, str, float]:
        """The quantity, the voltage it is drawn over, the width of its lines."""
        return self._y, self._x, self._series.line_width

    def draw(self, points: List[Dict]) -> None:
        """Draw the ``points``, in place of what is on the plot."""
        shown = self._shown
        shown.start_anew()
        shown.marker.set_fields(build_curves_fields(self._y, self._x))
        shown.widget.setLabel("bottom", t(_X_LABELS.get(self._x, _X_LABELS[CURVE_UA])))
        shown.widget.setLabel("left", t(Y_LABELS.get(self._y, Y_LABELS[CURVE_IA])))
        # the labels of the curves are bare numbers of the quantity the
        # curves are a family in: the title says which
        name = t('plot.Ia_vs_Ug1' if self._is_transfer else 'plot.Curves_title')
        what = t('plot.Ua_V' if self._x == CURVE_UG1 else 'plot.Ug1_V')
        if not points:
            shown.title(name, what)
            shown.stand_empty(ALL_HIDDEN if self._series.ids else "")
            shown.drawn([])
            return

        by_sid = _by_series(points)
        if len(by_sid) > 1:
            shown.legend()
        self._prepare(points, by_sid)
        shown.show_scale(self._look.scale)
        shown.title(name, what, self._with_the_slice(name), self._screens_named_nowhere())
        for sid in sorted(by_sid):
            self._draw_series(self._tube(sid, by_sid[sid], several=len(by_sid) > 1))
        if self._y == CURVE_GM:
            for slope in self._nominal_slopes:
                self._mark(slope)

        shown.finish_legend(self._series.legend_hidden)
        shown.say_on_top(self._unread_ma, why_no_slope)
        shown.label_curves(self._asks)
        shown.labels.lay_out()
        shown.drawn(self._curves)
        if not self._with_curves:
            self._note_nothing_to_plot()

    # ── what holds for all the series ──

    def _prepare(self, points: List[Dict], by_sid: Dict[int, List[Dict]]) -> None:
        every = {*self._series.ids, *by_sid}
        self._places = places_of_tubes(every, self._series.models)
        self._look = self._look_of(by_sid, every)
        if self._x == CURVE_UG2:
            self._slices = self._slices_along_the_screen(by_sid)
        elif self._x == CURVE_UG1 and self._y in CURVE_READ_OFF_POINTS and not self._ua_levels:
            self._ua_levels = ua_slice_levels(points, self._ctx, self._series.following)

    def _look_of(self, by_sid: Dict[int, List[Dict]], every: Set[int]) -> _FamiliesLook:
        """How the curves are coloured: a tube has its colour by its turn among
        ``every`` series on the plots. (Along the screen voltage no curve is of
        one, and none is coloured by it.)"""
        series = self._series
        levels = {} if self._x == CURVE_UG2 else {
            sid: sorted(filter_ug2_multi(
                pts, False, None, self._ctx.ug2_cluster_thr))
            for sid, pts in by_sid.items() if sid not in series.following}
        levels = {sid: found for sid, found in levels.items() if found}
        several = len(by_sid) > 1
        screens = sorted({level for found in levels.values() for level in found})
        # one series at one screen voltage has nothing a colour scale
        # could tell apart: its curves keep a colour each
        scaled = not series.families and bool(screens) and (several or len(screens) > 1)
        color_range = (screens[0], screens[-1]) if scaled else None
        tube_colors = self._style.tube_colors(every, series.colors) if several else {}
        if color_range is not None and tube_colors:
            tube_colors = self._style.off_the_scale(
                tube_colors, set(tube_colors) & set(series.following), screens, color_range)
        return _FamiliesLook(levels, color_range, tube_colors)

    def _screens_named_nowhere(self) -> List[float]:
        """The screen voltage of a series alone, taken at a single one."""
        found = list(self._look.levels.values())
        return found[0] if not self._look.tube_colors and found and len(found[0]) == 1 else []

    def _slices_along_the_screen(self, by_sid: Dict[int, List[Dict]]) -> Dict[int, float]:
        """The anode voltage the curves along Ug2 of each series are taken at.

        A curve along the screen voltage is taken at ONE anode voltage:
        the measured Ua nearest to the supply the analysis stands at
        (the middle Ua without one). Points of every Ua strung on one line by
        their screen voltage run back and forth across the plot. The curves
        along Ua are those of one screen level each: the slice is chosen among
        the voltages they share."""
        ctx = self._ctx
        slices: Dict[int, float] = {}
        for sid, points in by_sid.items():
            by_screen = self._levels_of_the_screen(points)
            ua_noms = cluster_nominal(
                sorted({level for group in by_screen.values()
                        for level in shared_ua_levels(
                            group, ctx.ua_cluster_thr, ctx.ug1_cluster_thr)}),
                threshold=ctx.ua_cluster_thr)
            if ua_noms:
                slices[sid] = (min(ua_noms, key=lambda ua: abs(ua - self._ub)) if self._ub
                               else ua_noms[len(ua_noms) // 2])
        return slices

    def _levels_of_the_screen(self, points: List[Dict]) -> Dict[float, List[Dict]]:
        """The points by their screen level; one without a reading of the screen
        has no place on its axis: a triode file carries no screen voltage."""
        return filter_ug2_multi(
            [p for p in points if "ug2" in p], False, None, self._ctx.ug2_cluster_thr)

    def _one_slice(self) -> Optional[float]:
        """The anode voltage every curve along Ug2 is taken at; ``None`` -
        there are none, or the tubes were not measured at one."""
        slices = set(self._slices.values())
        return (min(slices) if slices
                and max(slices) - min(slices) <= self._ctx.ua_cluster_thr else None)

    def _with_the_slice(self, name: str) -> str:
        """The name of the plot with the anode voltage its curves are taken
        at: said once there, not at the end of each of them."""
        ua = self._one_slice()
        return name if ua is None else PARTS_SEPARATOR.join(
            (name, slice_label(ua, LABEL_DETAIL_NAMED, t("common.V"))))

    # ── a series ──

    def _tube(self, sid: int, points: List[Dict], several: bool) -> _Tube:
        """The line of a tube as on the 2D plot: the scan solid, the first series
        beside it in the style the user chose for it, a model dashed and bare. A
        marker shape goes with the line style: both are the tube."""
        series, place = self._series, self._places.get(sid)
        marker: Optional[Tuple[Optional[str], int]] = None
        if place is None:
            marker = (None, 0)
        elif series.markers and several:
            marker = (SERIES_MARKERS[place % len(SERIES_MARKERS)], series.marker_size)
        grid_levels = grid_nominals(points, self._ctx.ug1_cluster_thr)
        return _Tube(sid, points, pen_style_of(sid, place, series.pen_style), marker,
                     sid in series.following, grid_levels,
                     grid_level_names(points, grid_levels, series.grid_steps.get(sid)))

    def _draw_series(self, tube: _Tube) -> None:
        if self._y in _SCREEN_Y_PARAMS and (
                tube.sid in self._screenless or not _reads_the_screen(tube.points)):
            return
        if self._x != CURVE_UG2:
            self._draw_levels(tube, self._lines_as_read if self._y in CURVE_READ_OFF_POINTS
                              else self._lines_of_a_slope)
        elif self._y in CURVE_READ_OFF_POINTS:
            self._draw_along_the_screen(tube)
        self._put_the_lines(tube)
        # (a tube that has no curve over these axes has no line in the
        # legend)
        if self._look.tube_colors and tube.sid in self._with_curves:
            self._name_in_the_legend(tube)

    def _name_in_the_legend(self, tube: _Tube) -> None:
        """The line of the tube: in its colour where a colour is a tube, neutral
        where the colours are screen voltages or curves."""
        look, series = self._look, self._series
        inked = COLOR_LEGEND_NEUTRAL if look.by_screen(tube.sid) else look.tube_colors[tube.sid]
        symbol, size = tube.marker or (None, 0)
        sample = self._shown.widget.plot(
            [], [], pen=pg.mkPen(inked, width=series.line_width, style=tube.pen_style),
            symbol=symbol, symbolSize=size, symbolBrush=inked)
        self._shown.put([sample], tube.sid)
        sample.legend_shades = look.shades(tube.sid)
        if symbol is not None:
            mark_sample(sample, symbol, size, inked, hollow=self._style.hollow(True))
        self._shown.legend().addItem(sample, self._captions.text(
            tube.sid, series.name(tube.sid), look.levels_to_name(tube.sid)))

    # ── the families of a series ──

    def _draw_levels(self, tube: _Tube,
                     lines_of: Callable[[_Tube, List[Dict], _Level], Optional[List[_Line]]]) -> None:
        """A family per screen level; ``lines_of`` — its curves, ``None`` where
        the points make none."""
        groups = filter_ug2_multi(
            tube.points, tube.at_no_level, None, self._ctx.ug2_cluster_thr)
        several = len(groups) > 1
        # The screen levels are named by legend entries: one series in
        # the family mode, a colour of the palette per level. A colour
        # scale, or the shades in the legend line of a tube, name them
        # otherwise.
        named = several and self._look.color_range is None and not self._look.tube_colors
        if named:
            self._shown.legend()
        for index, (volts, points) in enumerate(sorted(groups.items())):
            level = _Level(None if tube.at_no_level else volts,
                           self._level_color(tube, index, volts, several),
                           f" @ {volts:.0f}V" if several else "")
            lines = lines_of(tube, points, level)
            if lines is None:
                continue
            are_curves = [self._draw_curve(tube, level, line) for line in lines]
            if named and any(are_curves):
                self._name_a_level(level, tube.pen_style)

    def _level_color(self, tube: _Tube, index: int, volts: float,
                     several: bool) -> Optional[Color]:
        """The colour of the curves of one screen level; ``None`` — every curve
        takes a colour of its own."""
        look = self._look
        if tube.at_no_level or tube.sid not in look.levels:
            # no screen of its own: the colour of the tube among
            # several, a colour per curve alone
            return look.tube_colors.get(tube.sid)
        if look.color_range is not None:
            return self._style.screen_color(volts, look.color_range)
        shades = look.shades(tube.sid)
        if shades is not None:
            return shades[look.levels[tube.sid].index(volts)]
        return self._style.turn_of_the_palette(index) if several else None

    def _name_a_level(self, level: _Level, style: Qt.PenStyle) -> None:
        """The legend line of a screen level, in the ``style`` of its curves; each
        once: levels that read alike are one to the eye."""
        name = screens_text([level.volts])
        item = self._shown.widget.plot(
            [], [], pen=pg.mkPen(level.color, width=self._series.line_width, style=style),
            name=None if name in self._levels_named else name)
        self._levels_named.add(name)
        self._shown.put([item], level=level.volts)

    def _lines_of_a_slope(self, tube: _Tube, points: List[Dict],
                          level: _Level) -> Optional[List[_Line]]:
        """The curves of Gm, Rp or µ: over Ua — one per grid voltage, over Ug1 —
        one per anode voltage."""
        read = build_ia_grid(points, self._ctx.ug1_cluster_thr, self._ctx.ua_cluster_thr)
        if read is None:
            return None
        # what the curves are called by: the settings of the levels
        grid = _SlopeGrid.of(self._y, read, [tube.grid_name(ug1) for ug1 in read["ug1_vals"]])
        lines = []
        over_ua = self._x == CURVE_UA
        steps, nodes = (grid.names, grid.ua) if over_ua else (grid.ua, grid.ug1)
        values, ia = (grid.values, grid.ia) if over_ua else (grid.values.T, grid.ia.T)
        for turn, step in enumerate(steps):
            # (a cell no slope is read in is a gap of the curve: drawn on through
            # it, a line of 15 kOhm ran where the tube has 37, and the marker
            # read it)
            lines.append(_Line(
                list(nodes), values[turn].tolist(), "ug1" if over_ua else "ua", step, turn,
                extra_of_cells(*((nodes, step) if over_ua else (step, nodes)), ia[turn], level.volts),
                suffix=level.suffix))
        self._unread_ma[tube.sid, level.volts] = grid.unread_ma
        return lines

    def _lines_as_read(self, tube: _Tube, points: List[Dict], level: _Level) -> List[_Line]:
        """The curves through the readings: over Ua — one per grid level, over
        Ug1 — a slice per anode voltage.

        A curve passing a slice between two of its points gives the
        point of the line between them (:func:`slice_points`), so
        a slice carries every curve that reaches it. A point a single
        curve has at a voltage of its own belongs to no slice."""
        over_ua = self._x == CURVE_UA
        x_key, step_key = ("ua", "ug1") if over_ua else ("ug1", "ua")
        steps = tube.grid_levels
        if not over_ua:
            steps = self._ua_levels
            points = slice_points(points, steps, self._ctx.ua_cluster_thr,
                                  self._ctx.ug1_cluster_thr) if steps else []
        groups: Dict[float, List[Dict]] = {}
        for p in points:
            groups.setdefault(nominal_key(round(p.get(step_key, 0.0), 2), steps), []).append(p)

        near_ub = self._slice_near_the_supply(steps) if self._is_a_slice else None
        lines: List[_Line] = []
        for step in sorted(groups):
            curve = sorted(groups[step], key=lambda p: p.get(x_key, 0.0))
            if len(curve) < _POINTS_OF_A_CURVE:
                continue
            mark = f" {t('plot.Ua_near_ub')}" if near_ub is not None and step == near_ub else ""
            lines.append(_Line(
                [p[x_key] for p in curve], read_values(curve, self._y), step_key,
                tube.grid_name(step) if over_ua else step, len(lines), extra_of_points(curve),
                suffix=level.suffix + mark, mark=mark,
                between=[bool(p.get(BETWEEN_KEY)) for p in curve],
                ua_key=step if self._is_a_slice else None,
                # the curves of one screen level along Ug1 are a fan
                # of anode voltages: its two edges are labelled first
                first=self._x == CURVE_UG1 and step in (min(groups), max(groups))))
        return lines

    @property
    def _is_a_slice(self) -> bool:
        """The curves are the slices of the Transfer plot, which has a filter of
        them."""
        return self._is_transfer and self._x == CURVE_UG1

    def _slice_near_the_supply(self, steps: List[float]) -> Optional[float]:
        """The slice closest to Ub, to be marked — only when Ub
        actually falls inside the measured Ua span (a mark on a far
        slice would claim a reference the data does not reach)."""
        reach = self._ctx.ua_cluster_thr
        if not self._ub or not steps or not min(steps) - reach <= self._ub <= max(steps) + reach:
            return None
        return min(steps, key=lambda ua: abs(ua - self._ub))

    def _draw_along_the_screen(self, tube: _Tube) -> None:
        """Curves along the Ug2 axis, one per grid level, at the anode voltage of
        the series (:meth:`_slices_along_the_screen`). The label names that
        voltage where the title does not."""
        ua = self._slices.get(tube.sid)
        if ua is None:
            return
        at_slice = [p for group in self._levels_of_the_screen(tube.points).values()
                    for p in slice_points(group, [ua], self._ctx.ua_cluster_thr,
                                          self._ctx.ug1_cluster_thr)]
        named = " @ " + slice_label(ua, LABEL_DETAIL_NAMED, t("common.V"))
        mark = "" if self._one_slice() is not None else named
        groups: Dict[float, List[Dict]] = {}
        for p in at_slice:
            groups.setdefault(
                nominal_key(round(p.get("ug1", 0.0), 2), tube.grid_levels), []).append(p)
        level = _Level(color=self._look.tube_colors.get(tube.sid))
        for turn, step in enumerate(sorted(groups)):
            curve = sorted(groups[step], key=lambda p: p["ug2"])
            xs = [p["ug2"] for p in curve]
            # Readings of one level are one abscissa, and one abscissa
            # is not a curve along the axis: a tube measured at a single
            # screen voltage has no Ia(Ug2).
            if xs[-1] - xs[0] <= self._ctx.ug2_cluster_thr:
                continue
            self._draw_curve(tube, level, _Line(
                xs, read_values(curve, self._y), "ug1", tube.grid_name(step), turn,
                extra_of_points(curve), suffix=named, mark=mark,
                between=[bool(p.get(BETWEEN_KEY)) for p in curve]))

    # ── a curve ──

    def _is_asked_for(self, line: _Line) -> bool:
        """A slice out of sight is not drawn: of the thirty a scan may have five
        are shown, and the others took most of the time."""
        return (self._ua_values is None or line.ua_key is None
                or is_ticked(line.ua_key, (self._ua_values, self._ctx.ua_cluster_thr)))

    def _draw_curve(self, tube: _Tube, level: _Level, line: _Line) -> bool:
        """Lay one curve into the line of those like it and ask for its label.
        The line runs through the points that were not measured, and no symbol
        stands there; a value that is no number leaves a gap in it. Returns
        whether it is a curve at all - one that is not asked for is, too."""
        told = [place for place, y in enumerate(line.ys) if math.isfinite(y)]
        if len(told) < _POINTS_OF_A_CURVE:
            return False
        self._with_curves.add(tube.sid)
        if not self._is_asked_for(line):
            return True
        style = self._style
        color = level.color or style.turn_of_the_palette(line.turn)
        of_its_look, _color = self._lines.setdefault(
            (level.volts, line.ua_key, pg.mkColor(color).rgba()), (JoinedCurves(), color))
        of_its_look.add(line.xs, line.ys, _only_at_the_measured(
            style.point_sizes(tube.symbol[1], len(line.xs)), line.between))
        short = (style.end_label(line.step) if line.of == "ug1"
                 else slice_label(line.step, style.look.label_detail, t("common.V")))
        self._asks.append(LabelAsk(
            tube.sid, short + line.mark, level.volts, (line.xs[told[-1]], line.ys[told[-1]]), color,
            ug2_key=level.volts, ua_key=line.ua_key, first=line.first))
        self._curves.append(CurveData(
            x=np.array(line.xs, dtype=float), y=np.array(line.ys, dtype=float),
            label=format_label(line.of, line.step) + line.suffix,
            extra={**line.extra, "series_id": tube.sid}, screen_level=level.volts))
        return True

    def _put_the_lines(self, tube: _Tube) -> None:
        for (volts, ua_key, _rgba), (curves, color) in self._lines.items():
            self._shown.put([curves.put_on(
                self._shown.widget, pen=pg.mkPen(color, width=self._series.line_width, style=tube.pen_style),
                symbol=tube.symbol[0], **self._style.symbol_paint(color, tube.marker is not None))],
                tube.sid, volts, ua_key)
        self._lines.clear()

    # ── what is drawn over the curves ──

    def _mark(self, slope: NominalSlope) -> None:
        """A line of the card, while a curve of its tube is in sight."""
        line = pg.InfiniteLine(
            pos=slope.value, angle=0, pen=pg.mkPen(COLOR_LIMIT, width=1.5, style=Qt.PenStyle.DashLine))
        line.label = NameAlongALine(
            line, PARTS_SEPARATOR.join(filter(None, (f"S nom={slope.value:.1f}", slope.name))), _SLOPE_NAMED_AT)
        self._shown.widget.addItem(line)
        self._shown.put_while_any([line], slope.series)

    def _note_nothing_to_plot(self) -> None:
        """Say on the plot why it is empty - an empty plot reads as a broken
        one: the data hold no curves of the chosen axes (no screen sweep for
        an Ug2 axis), or the program draws none (a slope over the screen
        voltage) - then no data would help."""
        text = (t('plot.Curves_not_over_the_screen', y=self._y,
                  drawn=", ".join(CURVE_READ_OFF_POINTS))
                if self._x == CURVE_UG2 and self._y not in CURVE_READ_OFF_POINTS
                else t('plot.Curves_nothing_to_plot', y=self._y, x=self._x))
        plot = self._shown.widget
        note = pg.TextItem(text, color=COLOR_PLOT_NOTE, anchor=(0.5, 0.5))
        note.setFont(plot_label_font())
        (x_lo, x_hi), (y_lo, y_hi) = plot.getPlotItem().getViewBox().viewRange()
        note.setPos((x_lo + x_hi) / 2.0, (y_lo + y_hi) / 2.0)
        plot.addItem(note, ignoreBounds=True)
