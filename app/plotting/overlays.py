"""What is drawn over the curves and the maps: the zone of the next run, the
limits of the tube, the stage of the amplifier panel.

Each function takes a ``pg.PlotWidget`` (or its PlotItem) as the first
argument and draws directly into it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor

from app.plotting.line_names import NameAlongALine, NameOfAPower
from app.ui_theme import plot_label_font
from i18n_setup import t
from lm19.amplifier import fold_pp_composite, grid_cathode_voltage
from lm19.constants import MW_PER_W
from lm19.curve_data import CURVE_UG1
from lm19.label_formats import format_label, PARTS_SEPARATOR
from lm19.plot_style import (
    COLOR_CURVE_HALO, COLOR_LIMIT, COLOR_LOAD_LINE, COLOR_PP_COMPOSITE, COLOR_QPOINT,
    COLOR_SWING, COLOR_ZONE, DANGER_FILL_ALPHA, LOAD_LINE_CURVE_MIN_WIDTH, LOAD_LINE_HALO_ALPHA,
    LOAD_LINE_HALO_EXTRA_W, LOAD_LINE_MARKER_ALPHA, QPOINT_SIZE,
)


def _danger_brush() -> QBrush:
    """Translucent over-limit fill derived from COLOR_LIMIT."""
    c = pg.mkColor(COLOR_LIMIT)
    c.setAlpha(DANGER_FILL_ALPHA)
    return pg.mkBrush(c)


def put_over_the_curves(plot: pg.PlotWidget, items: List[object]) -> List[object]:
    """Put the marks of a limit or of a zone on the plot and give them back.
    They are no data - a view fitted to all there is on the plot is fitted to
    the curves - and most reach to the edges of the view they are drawn in: in
    a larger one they are to be drawn anew."""
    for item in items:
        plot.addItem(item, ignoreBounds=True)
    return items


@dataclass(frozen=True)
class ScreenLimit:
    """What the screen of a tube may take, ``watts``; ``tube`` - whose limit it is,
    where it is not said by the window."""

    watts: float
    tube: Optional[str] = None


@dataclass(frozen=True)
class PlaceLimits:
    """The limits of a ``tube`` that are places on the 2D plot; ``None`` - one that
    is not asked for."""

    tube: str = ""
    pa_max: Optional[float] = None
    ua_max: Optional[float] = None
    ia_max: Optional[float] = None


@dataclass(frozen=True)
class TubeLimits:
    """The limits of the tubes on the 2D plot; none - they are not asked for.

    ``places`` - those that are places on it, of the tube of every series; under
    ``None`` - of what has no curve there, for no list to hide. ``chosen`` - the tube
    whose limits the window shows: alone on the plot, they need no name there.
    ``screens`` - the limits of the screen power, of every series there is one for:
    that power is no place on the plot, each curve is held to that of its own tube
    (:class:`app.plotting.screen_power.ScreenPowerMarks`).
    ``fitted_to`` - of the series that are models, what each was fitted to: they
    have no readings to be over a limit."""

    places: Mapping[Optional[int], PlaceLimits] = field(default_factory=dict)
    chosen: str = ""
    screens: Mapping[int, ScreenLimit] = field(default_factory=dict)
    fitted_to: Mapping[int, int] = field(default_factory=dict)


def draw_the_limits_in_sight(plot: pg.PlotWidget, limits: TubeLimits,
                             in_sight: Callable[[int], bool]) -> List[object]:
    """Draw the limits of the tubes whose curves are ``in_sight``, to the edges of
    the view as it stands. What is over the limits of a tube alone is filled; of
    several, the filling of one would lie over the curves of another, and each line
    says whose it is instead - of every tube with that limit. (So does that of the
    only one where the window shows the limits of another tube. The limit of a tube
    without a card is that of the window, and has no name.)"""
    tubes = list(dict.fromkeys(
        of_a_tube for sid, of_a_tube in limits.places.items() if sid is None or in_sight(sid)))
    alone = len(tubes) == 1

    def each(limit: Callable[[PlaceLimits], Optional[float]]) -> Iterator[Tuple[float, str]]:
        """What it is for these tubes, from the highest down, each with the name its
        line needs."""
        whose: Dict[float, List[str]] = {}
        for of_a_tube in tubes:
            whose.setdefault(limit(of_a_tube) or 0.0, []).append(of_a_tube.tube)
        for value in sorted(whose, reverse=True):
            yield value, ("" if alone and whose[value] == [limits.chosen] else ", ".join(filter(None, whose[value])))

    marks: List[object] = []
    for turn, (watts, name) in enumerate(each(lambda tube: tube.pa_max)):
        marks += draw_pa_hyperbola(plot, watts, name, filled=alone, highest=not turn)
    for volts, name in each(lambda tube: tube.ua_max):
        marks += draw_ua_limit(plot, volts, name, filled=alone)
    for milliamperes, name in each(lambda tube: tube.ia_max):
        marks += draw_ia_limit(plot, milliamperes, name, filled=alone)
    return marks


def draw_zone_rect(plot: pg.PlotWidget, zone_rect: Optional[dict]) -> List[object]:
    """Draw the anode voltages the S/R/K zone lies between, and give the lines
    back. The view is left as it stands: every redraw comes here, and the user
    may have zoomed."""
    if not zone_rect or zone_rect.get("ua_min") is None or zone_rect.get("ua_max") is None:
        return []
    pen = pg.mkPen(COLOR_ZONE, width=1, style=Qt.PenStyle.DashLine)
    return put_over_the_curves(plot, [
        pg.InfiniteLine(pos=float(zone_rect[bound]), angle=90, pen=pen) for bound in ("ua_min", "ua_max")])


# Points of a drawn curve of constant power; the least voltage it is drawn at.
_POWER_POINTS = 120
_POWER_FROM_V = 1.0


def power_hyperbola(watts: float, ua_end: float, ia_top: float,
                    ua_begin: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """The curve of a constant anode power, volts and milliamperes: from
    where it comes in at the top of a plot - or at its beginning - to its end.
    Nothing where it passes over the plot."""
    comes_in = max(ua_begin, watts * MW_PER_W / ia_top) if ia_top > 0 else ua_end
    ua = np.linspace(comes_in, ua_end, _POWER_POINTS) if comes_in < ua_end else np.empty(0)
    return ua, watts * MW_PER_W / ua


def _named(limit: str, volts_or_watts: float, tube: str) -> str:
    """What a limit reads that has to say whose it is."""
    return format_label(limit, limit=volts_or_watts) + PARTS_SEPARATOR + tube


def draw_pa_hyperbola(plot: pg.PlotWidget, pa_max: Optional[float],
                      tube: str = "", filled: bool = True, highest: bool = True) -> List[object]:
    """Draw the hyperbola of Pa_max and - ``filled`` - what is over it. (The stretch
    that is over the view is not there: drawn along its upper edge, it read as another
    limit, with the name of this one beside it.)

    *tube* names the tube the limit belongs to when it is not the one
    the limit control stands for: the curve is then labelled with the
    limit and the tube, since the control shows another figure. ``highest`` - of
    several such limits.
    """
    if pa_max is None or pa_max <= 0:
        return []
    (ua_lo, ua_hi), (_ia_lo, ia_top) = plot.getPlotItem().getViewBox().viewRange()
    ua, ia = power_hyperbola(pa_max, ua_hi, ia_top, max(ua_lo, _POWER_FROM_V))
    if not len(ua):
        return []
    marks: List[object] = [] if not filled else [pg.FillBetweenItem(
        pg.PlotDataItem(ua, ia), pg.PlotDataItem(ua, np.full_like(ua, ia_top)), brush=_danger_brush())]
    marks.append(pg.PlotDataItem(ua, ia, pen=pg.mkPen(COLOR_LIMIT, width=1.5, style=Qt.PenStyle.DashLine)))
    if tube:
        marks.append(NameOfAPower(_named("pa_max", pa_max, tube), pa_max, highest))
    return put_over_the_curves(plot, marks)


# How far along its line the name of a limit may stand: that of the anode voltage
# from the top down, that of the current from the left edge on - by the right one the
# hyperbola has its own.
_NAME_ALONG = {90: (0.93, 0.87, 0.81, 0.75, 0.69, 0.63, 0.57),
               0: (0.12, 0.22, 0.32, 0.42, 0.52, 0.62, 0.72, 0.82, 0.9)}


def _limit_between(plot: pg.PlotWidget, edges: Tuple[pg.PlotDataItem, pg.PlotDataItem],
                   limit: float, angle: int, name: str, filled: bool) -> List[object]:
    """Draw a limit as a line, with its ``name`` if it has one, and - ``filled`` -
    what is past it: from it to the edge of the view."""
    line = pg.InfiniteLine(pos=limit, angle=angle, pen=pg.mkPen(COLOR_LIMIT, width=1.5, style=Qt.PenStyle.DashLine))
    if name:
        line.label = NameAlongALine(line, name, _NAME_ALONG[angle])
    return put_over_the_curves(plot, [
        *([pg.FillBetweenItem(*edges, brush=_danger_brush())] if filled else []), line])


def draw_ua_limit(plot: pg.PlotWidget, ua_max_limit: Optional[float], tube: str = "",
                  filled: bool = True) -> List[object]:
    """Draw Ua_max and what is past it; ``tube``, ``filled`` - as of
    :func:`draw_pa_hyperbola`."""
    if ua_max_limit is None or ua_max_limit <= 0:
        return []
    (_ua_lo, ua_hi), ia_view = plot.getPlotItem().getViewBox().viewRange()
    if ua_max_limit >= ua_hi:
        return []
    ia = np.array(ia_view)
    return _limit_between(
        plot, (pg.PlotDataItem(np.full_like(ia, ua_max_limit), ia), pg.PlotDataItem(np.full_like(ia, ua_hi), ia)),
        ua_max_limit, 90, _named("ua_max", ua_max_limit, tube) if tube else "", filled)


def draw_ia_limit(plot: pg.PlotWidget, ia_max_limit: Optional[float], tube: str = "",
                  filled: bool = True) -> List[object]:
    """Draw Ia_max and what is over it; ``tube``, ``filled`` - as of
    :func:`draw_pa_hyperbola`."""
    if ia_max_limit is None or ia_max_limit <= 0:
        return []
    ua_view, (_ia_lo, ia_hi) = plot.getPlotItem().getViewBox().viewRange()
    if ia_max_limit >= ia_hi:
        return []
    ua = np.array(ua_view)
    return _limit_between(
        plot, (pg.PlotDataItem(ua, np.full_like(ua, ia_max_limit)), pg.PlotDataItem(ua, np.full_like(ua, ia_hi))),
        ia_max_limit, 0, _named("ia_max", ia_max_limit, tube) if tube else "", filled)


# ── Q-point + swing markers for heatmap / line plots ──────────────

_SWING_SIZE = 8
_SWING_LINE_ALPHA, _SWING_END_ALPHA = 140, 200
# The band of the swing on a plot of lines: its filling and its edges.
_BAND_ALPHA, _BAND_EDGE_ALPHA = 25, 40
# What lies over what: on a map the way of the signal, its ends, the rest point
# and its name; on a plot of lines the band and the rest point in it.
_SIGNAL_Z, _ENDS_Z, _REST_Z, _REST_NAME_Z = 899, 900, 901, 902
_BAND_Z, _REST_IN_THE_BAND_Z = 50, 51


def draw_qpoint_on_heatmap(
    plot: pg.PlotWidget,
    analysis: Dict,
) -> list:
    """Draw Q-point and swing endpoints on a heatmap (axes Ua × Ug1).

    Returns list of items added (caller must store for later removal).
    """
    items: list = []
    ua_q = analysis.get("ua_0")
    ug1_q = analysis.get("ug1_0")
    if ua_q is None or ug1_q is None:
        return items

    # Swing endpoints
    pt_neg = analysis.get("pt_neg")
    pt_pos = analysis.get("pt_pos")
    if pt_neg and pt_pos:
        # (the axis is the grid-to-cathode voltage the tube was measured at,
        # and the drive of a stage with a cathode winding is not that)
        grid_neg, grid_pos = grid_cathode_voltage(pt_neg), grid_cathode_voltage(pt_pos)
        xs = [pt_neg["ua"], ua_q, pt_pos["ua"]]
        ys = [grid_neg, ug1_q, grid_pos]
        # Connecting line
        _hm_sw_rgb = pg.mkColor(COLOR_SWING).getRgb()[:3]
        pen = pg.mkPen(pg.mkColor(*_hm_sw_rgb, _SWING_LINE_ALPHA), width=2.5)
        line = pg.PlotCurveItem(xs, ys, pen=pen)
        line.setZValue(_SIGNAL_Z)
        plot.addItem(line)
        items.append(line)
        # Swing markers (triangles)
        swing_sc = pg.ScatterPlotItem(
            [pt_neg["ua"], pt_pos["ua"]],
            [grid_neg, grid_pos],
            size=_SWING_SIZE, symbol="t",
            brush=pg.mkBrush(*_hm_sw_rgb, _SWING_END_ALPHA),
            pen=pg.mkPen("w", width=1),
        )
        swing_sc.setZValue(_ENDS_Z)
        plot.addItem(swing_sc)
        items.append(swing_sc)

    # Q-point marker (red dot)
    q_sc = pg.ScatterPlotItem(
        [ua_q], [ug1_q], size=QPOINT_SIZE,
        brush=pg.mkBrush(COLOR_QPOINT),
        pen=pg.mkPen("w", width=2),
    )
    q_sc.setZValue(_REST_Z)
    plot.addItem(q_sc)
    items.append(q_sc)

    # "Q" label
    lbl = pg.TextItem("Q", color=COLOR_QPOINT, anchor=(0.5, -0.5))
    lbl.setFont(plot_label_font())
    lbl.setPos(ua_q, ug1_q)
    lbl.setZValue(_REST_NAME_Z)
    plot.addItem(lbl)
    items.append(lbl)

    return items


def draw_swing_range_lines(
    plot: pg.PlotWidget,
    analysis: Dict,
    x_param: str = CURVE_UG1,
) -> list:
    """Draw vertical swing-range lines on Transfer or Curves plots.

    x_param: "Ug1" or "Ua" — determines which analysis keys to use.
    Returns list of added items.
    """
    items: list = []
    pt_neg = analysis.get("pt_neg")
    pt_pos = analysis.get("pt_pos")
    if not pt_neg or not pt_pos:
        return items

    x_lo, x_hi = sorted(
        grid_cathode_voltage(point) if x_param == CURVE_UG1 else point["ua"]
        for point in (pt_neg, pt_pos))

    # Shaded region between swing limits
    _sr_rgb = pg.mkColor(COLOR_SWING).getRgb()[:3]
    fill_pen = pg.mkPen(pg.mkColor(*_sr_rgb, _BAND_EDGE_ALPHA))
    fill_brush = pg.mkBrush(pg.mkColor(*_sr_rgb, _BAND_ALPHA))
    region = pg.LinearRegionItem(
        values=(x_lo, x_hi), movable=False,
        pen=fill_pen, brush=fill_brush,
    )
    region.setZValue(_BAND_Z)
    plot.addItem(region)
    items.append(region)

    # Q-point vertical line
    q_val = analysis.get("ug1_0") if x_param == CURVE_UG1 else analysis.get("ua_0")
    if q_val is not None:
        q_pen = pg.mkPen(COLOR_QPOINT, width=1.5,
                         style=Qt.PenStyle.DashLine)
        q_line = pg.InfiniteLine(pos=q_val, angle=90, pen=q_pen)
        q_line.setZValue(_REST_IN_THE_BAND_Z)
        plot.addItem(q_line)
        items.append(q_line)

    return items


# ── the stage on the plots of lines ───────────────────────────────

@dataclass(frozen=True)
class StageOnThePlots:
    """The stage of the amplifier panel as far as the plots draw it: the points
    its load line meets the curves at, the ``analysis`` of it (the rest point,
    the ends of the swing; ``None`` — there is none), the ``composite`` curve of
    a push-pull pair and the bias it is mirrored around."""

    crossings: Sequence[Dict] = ()
    analysis: Optional[Dict] = None
    composite: Sequence[Dict] = ()
    bias: float = 0.0

    def swings_over(self, ua: float) -> bool:
        """The anode voltage is within the swing (one AT its end is part of the
        working region); so is every one where the swing is not known."""
        ends = [(self.analysis or {}).get(key) for key in ("pt_neg", "pt_pos")]
        if not all(ends):
            return True
        low, high = sorted(end["ua"] for end in ends)
        return low <= ua <= high


def _load_line_tint(alpha: int) -> QColor:
    """COLOR_LOAD_LINE with the given alpha (no raw RGB)."""
    c = pg.mkColor(COLOR_LOAD_LINE)
    c.setAlpha(alpha)
    return c


def _plot_over_a_halo(plot: pg.PlotWidget, xs: List[float], ys: List[float], width: float,
                      color: str, **symbols: object) -> List[pg.GraphicsObject]:
    """A curve of the stage has to stand out from the family of static curves
    it crosses: it lies on a light one, wider than itself."""
    return [plot.plot(xs, ys, pen=pg.mkPen(COLOR_CURVE_HALO, width=width + LOAD_LINE_HALO_EXTRA_W)),
            plot.plot(xs, ys, pen=pg.mkPen(color, width=width), **symbols)]


def _name_a_curve(plot: pg.PlotWidget, text: str, color: str, at: Tuple[float, float]) -> pg.TextItem:
    label = pg.TextItem(text, color=color, anchor=(0, 1))
    label.setFont(plot_label_font())
    label.setPos(*at)
    plot.addItem(label)
    return label


def draw_load_line(plot: pg.PlotWidget, stage: StageOnThePlots, line_width: float,
                   x_param: str = CURVE_UG1) -> List[pg.GraphicsObject]:
    """Draw where the load line meets the curves of Ia, over ``x_param``, and —
    where the stage is analysed — its rest point with a crosshair. Returns the
    items added, as the others here."""
    if not stage.crossings:
        return []
    # (over the grid the curves stand at its voltage to the cathode, and the
    # drive of a stage with a cathode winding is not that)
    xs = [grid_cathode_voltage(p) if x_param == CURVE_UG1 else p["ua"] for p in stage.crossings]
    ys = [p["ia"] for p in stage.crossings]
    items = _plot_over_a_halo(plot, xs, ys, max(line_width, LOAD_LINE_CURVE_MIN_WIDTH), COLOR_LOAD_LINE,
                              symbol="d", symbolSize=8,
                              symbolBrush=COLOR_LOAD_LINE, symbolPen=pg.mkPen("w", width=1))
    if len(xs) >= 2:
        items.append(plot.plot([xs[0], xs[-1]], [ys[0], ys[-1]],
                               pen=pg.mkPen(COLOR_LOAD_LINE, width=1, style=Qt.PenStyle.DotLine)))
    middle = len(xs) // 2
    items.append(_name_a_curve(plot, t('plot.Load_line_label'), COLOR_LOAD_LINE, (xs[middle], ys[middle])))

    analysis = stage.analysis or {}
    x_q = analysis.get("ug1_0" if x_param == CURVE_UG1 else "ua_0")
    y_q = analysis.get("ia_0")
    if x_q is None or y_q is None:
        return items
    items.append(plot.plot(
        [x_q], [y_q], pen=None,
        symbol="x", symbolSize=12,
        symbolBrush=pg.mkBrush(_load_line_tint(LOAD_LINE_MARKER_ALPHA)),
        symbolPen=pg.mkPen("w", width=2),
    ))
    cross_pen = pg.mkPen(_load_line_tint(LOAD_LINE_HALO_ALPHA), width=1)
    for at, angle in ((x_q, 90), (y_q, 0)):
        across = pg.InfiniteLine(pos=at, angle=angle, pen=cross_pen)
        plot.addItem(across)
        items.append(across)
    return items


def draw_pp_composite(plot: pg.PlotWidget, stage: StageOnThePlots, line_width: float) -> List[pg.GraphicsObject]:
    """PP composite transfer curve, folded into the positive quadrant.

    Solid branch — ``ia_composite >= 0`` as computed; dashed branch —
    the negative half mirrored around the bias (``fold_pp_composite``).
    For a matched pair the branches coincide; a visible gap between
    them is the even-harmonic residue of the pair. (The data-path composite at
    Ua=Ub, the same curve pp_distortion analyzes.)
    """
    if not stage.composite:
        return []
    items: List[pg.GraphicsObject] = []
    width = max(line_width, LOAD_LINE_CURVE_MIN_WIDTH)
    direct, mirrored = fold_pp_composite(list(stage.composite), stage.bias)
    end: Optional[Tuple[float, float]] = None
    if len(mirrored) >= 2:
        end = mirrored[-1]
    if len(direct) >= 2:
        end = direct[-1]
        items += _plot_over_a_halo(plot, [p[0] for p in direct], [p[1] for p in direct], width,
                                   COLOR_PP_COMPOSITE)
    if len(mirrored) >= 2:
        items.append(plot.plot([p[0] for p in mirrored], [p[1] for p in mirrored],
                               pen=pg.mkPen(COLOR_PP_COMPOSITE, width=width, style=Qt.PenStyle.DashLine)))
    if end is not None:
        items.append(_name_a_curve(plot, t('plot.Pp_composite_label'), COLOR_PP_COMPOSITE, end))
    return items
