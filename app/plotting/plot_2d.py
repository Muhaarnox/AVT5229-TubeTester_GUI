"""The drawing of the 2D plot: the anode current over the anode voltage, a curve
per grid level and — where the screen stood at levels — per screen level."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt

from app.plotting.curve_labels import LabelAsk
from app.plotting.groups_2d import Groups2D, SeriesCurves
from app.plotting.legend import mark_sample, screens_text
from app.plotting.line_names import LineName, NameAlongALine, NameOfAPower, keep_apart
from app.plotting.line_plot import JoinedCurves, LinePlot, SeriesShown
from app.plotting.line_style import SCAN_SYMBOL, Color, ColorRange, pen_style_of, places_of_tubes
from lm19.plot_style import COLOR_LEGEND_NEUTRAL, MODEL_DENSE_SAMPLES, SERIES_MARKERS, level_shades
from lm19.plotting.grids import (
    GridSteps,
    cluster_nominal,
    grid_level_names,
    grid_nominals,
    nominal_key,
)

if TYPE_CHECKING:
    from lm19.tube_model_base import TubeModelProtocol
    from lm19.tube_sim import ScanGrid

# ── module local constants ──
# The dots of the measured points of a scan and of what is drawn in few
# points beside it, pixels.
SCAN_SYMBOL_SIZE = 5
OVERLAY_SYMBOL_SIZE = 4
# ... of a series beside the scan, where no marker tells it.
_SYMBOL_BESIDE_A_SCAN = "s"
# A series beside the scan is drawn in thinner lines than it, down to a limit.
_OVERLAY_WIDTH_SHARE = 0.6
_OVERLAY_LEAST_WIDTH = 1.0
# A model is drawn from this anode voltage up, V.
_MODEL_FROM_UA_V = 0.1


@dataclass(frozen=True)
class _Stroke:
    """How the curves of a series are drawn: the width and the style of their
    lines, the symbol of their points (``None`` — they have none) — a
    ``marker`` that tells the tube, or a plain dot."""

    width: float
    style: Qt.PenStyle = Qt.PenStyle.SolidLine
    symbol: Optional[str] = SCAN_SYMBOL
    symbol_size: int = SCAN_SYMBOL_SIZE
    marker: bool = False


@dataclass
class _Line:
    """The curves of a series one filter takes, in one colour."""

    stroke: _Stroke
    color: Color
    name: Optional[str]                 # in the legend
    curves: JoinedCurves = field(default_factory=JoinedCurves)


class Drawing2D:
    """One drawing of the curves with their legend and their labels.

    Tubes shown together are told apart by their line style and, when asked
    for, their marker shape. The colour is the screen voltage in the colour
    mode (one scale for every series with a screen) and the tube in the
    family mode, where its screen levels go from a light shade to a
    dark one. A scan alone has every colour to itself."""

    def __init__(self, shown: LinePlot, groups: Groups2D, series: SeriesShown,
                 models: Mapping[int, "TubeModelProtocol"],
                 grids: Mapping[int, "ScanGrid"]) -> None:
        """``models`` — of the series that are fitted models; ``grids`` — what
        those were computed over."""
        self._shown = shown
        self._style = shown.style
        self._groups = groups
        self._series = series
        self._captions = series.captions(shown.style)
        self._models = models
        self._grids = grids
        self._asks: List[LabelAsk] = []
        # by the series, the screen level its filter knows it by, the colour
        self._lines: Dict[Tuple[int, Optional[float], int], _Line] = {}

        every = {*series.ids, *groups.beside, *([0] if groups.scan is not None else [])}
        self._places = places_of_tubes(every, series.models)
        screens = list(groups.screens_beside)
        if groups.scan is not None and 0 not in series.following:
            screens += groups.scan.screens
        # The screen voltages the colour map spans: one scale for every series.
        self._color_range: Optional[ColorRange] = (
            (min(screens), max(screens)) if screens else None)
        self._colors = self._style.tube_colors({0, *every}, series.colors)
        if not series.families and self._color_range is not None:
            # (among those on the plots: the colour kept for a scan that is not
            # there is free)
            self._colors.update(self._style.off_the_scale(
                {sid: self._colors[sid] for sid in every}, every & set(series.following),
                screens, self._color_range))

    def draw(self) -> None:
        groups, shown = self._groups, self._shown
        if groups.beside or self._series.families:
            shown.legend()
        if groups.beside:
            # (where no curve is coloured by its screen voltage the scale of
            # what was drawn before must not stay)
            shown.show_scale(None if self._series.families else self._color_range)
            if groups.scan is not None:
                # the scan leads the legend, as it leads the line styles
                self._name_in_the_legend(0, groups.scan)
            for series_id in sorted(groups.beside):
                self._name_in_the_legend(series_id, groups.beside[series_id])
                self._draw_series(series_id, groups.beside[series_id])
            if groups.scan is not None:
                self._draw_series(0, groups.scan)
        elif groups.scan is not None:
            self._draw_alone(groups.scan)
        else:
            shown.show_scale(None)
        shown.label_curves(self._asks)

    def screens_named_nowhere(self) -> List[float]:
        """The screen voltage of a scan alone, taken at a single one: no scale
        shows it, no legend names it."""
        groups = self._groups
        return (groups.scan.screens if groups.scan is not None and not groups.beside
                and self._of_one_screen and not self._series.families else [])

    # ── several series ──

    @property
    def _of_one_screen(self) -> bool:
        """Every curve coloured by its screen has the same one: a scale of a
        single voltage shows no figure, and the legend names it."""
        return self._color_range is not None and self._color_range[0] == self._color_range[1]

    def _colored_by_screen(self, series_id: int) -> bool:
        return (not self._series.families and self._color_range is not None
                and series_id not in self._series.following)

    def _shades(self, series_id: int, curves: SeriesCurves) -> Optional[List[str]]:
        """The shades the screen levels of a tube are drawn in; ``None`` — they
        are not."""
        if not self._series.families or series_id in self._series.following:
            return None
        return level_shades(str(self._colors[series_id]), len(curves.screens))

    def _stroke(self, series_id: int) -> _Stroke:
        """The lines of a series among others."""
        series, place = self._series, self._places.get(series_id)
        beside_a_scan = series_id != 0 and self._groups.scan is not None
        width = (max(_OVERLAY_LEAST_WIDTH, series.line_width * _OVERLAY_WIDTH_SHARE)
                 if beside_a_scan else series.line_width)
        style = pen_style_of(series_id, place, series.pen_style)
        if place is None:
            return _Stroke(width, style, None, 0)
        if series.markers:
            return _Stroke(width, style, SERIES_MARKERS[place % len(SERIES_MARKERS)],
                           series.marker_size, marker=True)
        if series_id == 0:
            return _Stroke(width, style)
        return _Stroke(width, style, _SYMBOL_BESIDE_A_SCAN if beside_a_scan else SCAN_SYMBOL,
                       OVERLAY_SYMBOL_SIZE)

    def _name_in_the_legend(self, series_id: int, curves: SeriesCurves) -> None:
        """The legend line of a tube: its line style and marker (drawn hollow
        where the curves carry it so), in the colour that stands for the tube
        (a neutral one where the colour of its curves is their screen voltage;
        the shades of its screen levels where it is drawn in them), and a text
        that names the tube, the mode it was taken in and those levels."""
        series, stroke = self._series, self._stroke(series_id)
        color = (COLOR_LEGEND_NEUTRAL if self._colored_by_screen(series_id)
                 else self._colors[series_id])
        item = self._shown.widget.plot(
            [], [], pen=pg.mkPen(color, width=stroke.width, style=stroke.style),
            symbol=stroke.symbol, symbolSize=stroke.symbol_size, symbolBrush=color)
        # what the sample of the legend draws its line in
        item.legend_shades = self._shades(series_id, curves)
        levels = (curves.screens if series_id not in series.following
                  and (series.families or self._of_one_screen) else None)
        self._shown.legend().addItem(
            item, self._captions.text(series_id, series.name(series_id), levels))
        if stroke.symbol is not None:
            mark_sample(item, stroke.symbol, stroke.symbol_size, color,
                        hollow=self._style.hollow(stroke.marker))
        self._shown.put([item], series_id)

    def _draw_series(self, series_id: int, curves: SeriesCurves) -> None:
        """The curves of a series among others."""
        stroke = self._stroke(series_id)
        by_screen = self._colored_by_screen(series_id)
        shades = self._shades(series_id, curves)
        # (the levels of tubes set alike differ by the noise of their readings:
        # on the scale, and in the list of the levels, they are one)
        alike = self._groups.screens_beside if by_screen and series_id != 0 else []
        for ug1, level, points in curves.curves(series_id not in self._series.following):
            key = nominal_key(level, alike) if alike else level
            if by_screen:
                color: Color = self._style.screen_color(key, self._color_range)
            elif shades is not None:
                color = shades[curves.screens.index(level)]
            else:
                color = self._colors[series_id]
            self._draw_curve(series_id, self._line_of(series_id, ug1, level, points), stroke, color,
                             curves.grid_names[ug1], level, key, by_screen=by_screen)
        self._put_the_lines()

    def _line_of(self, series_id: int, ug1: float, level: Optional[float],
                 points: List[Dict]) -> Tuple[List[float], List[float]]:
        """The points of a curve: as measured, or — of a model — computed close
        to one another."""
        model = self._models.get(series_id)
        if model is None:
            return [p["ua"] for p in points], [p["ia"] for p in points]
        uas = np.linspace(max(points[0]["ua"], _MODEL_FROM_UA_V), points[-1]["ua"],
                          MODEL_DENSE_SAMPLES).tolist()
        grid = self._grids.get(series_id)
        if level is not None:
            return uas, [model.ia(ua, ug1, level) for ua in uas]
        if grid:
            return uas, [model.ia(ua, ug1, ua + grid.ug2_offset) for ua in uas]
        return uas, [model.ia(ua, ug1, 0.0) for ua in uas]

    # ── a scan alone ──

    def _draw_alone(self, scan: SeriesCurves) -> None:
        """A colour of the palette per curve where the screen follows the
        anode; else the screen voltage on the scale, or a colour of the palette
        per screen level, which the legend then names. (Every curve is labelled:
        a label at one screen level alone left its neighbours — curves of other
        grid voltages at other levels — to be taken for it.)"""
        series, style = self._series, self._style
        at_levels = 0 not in series.following
        color_range = ((scan.screens[0], scan.screens[-1])
                       if at_levels and not series.families else None)
        self._shown.show_scale(color_range)
        named: Set[float] = set()
        for ug1, level, points in scan.curves(at_levels):
            name = None
            if color_range is not None:
                color: Color = style.screen_color(level, color_range)
            elif at_levels:
                color = style.turn_of_the_palette(scan.screens.index(level))
                if level not in named:
                    name = screens_text([level])
                    named.add(level)
            else:
                color = style.turn_of_the_palette(scan.grid_levels.index(ug1))
            self._draw_curve(0, self._line_of(0, ug1, level, points), _Stroke(series.line_width),
                             color, scan.grid_names[ug1], level, level,
                             by_screen=color_range is not None, name=name)
        self._put_the_lines()

    # ── a curve ──

    def _draw_curve(self, series_id: int, line: Tuple[List[float], List[float]], stroke: _Stroke,
                    color: Color, ug1: float, level: Optional[float], key: Optional[float],
                    by_screen: bool, name: Optional[str] = None) -> None:
        """Lay a curve of a series into the line of those like it and ask for
        its label: its grid voltage ``ug1``, said with the detail the look
        names, and — where the curve names its screen ``level`` and the look
        lets it — that level after it. ``key`` — the level its filter knows it
        by; ``by_screen`` — the colour is the screen voltage, and says it;
        ``name`` — in the legend."""
        xs, ys = line
        of_its_look = self._lines.setdefault(
            (series_id, key, pg.mkColor(color).rgba()), _Line(stroke, color, name))
        of_its_look.curves.add(xs, ys, self._style.point_sizes(stroke.symbol_size, len(xs)))
        self._asks.append(LabelAsk(
            series_id, self._style.end_label(ug1), level, (xs[-1], ys[-1]), color, ug2_key=key,
            naming_text=(self._style.end_label(ug1, level) if level is not None and not by_screen
                         and self._style.look.label_levels else None)))


    def _put_the_lines(self) -> None:
        for (series_id, key, _color), line in self._lines.items():
            stroke = line.stroke
            self._shown.put([line.curves.put_on(
                self._shown.widget, pen=pg.mkPen(line.color, width=stroke.width, style=stroke.style),
                symbol=stroke.symbol, name=line.name,
                **self._style.symbol_paint(line.color, stroke.marker))], series_id, key)
        self._lines.clear()


def draw_curve_of_the_scan(shown: LinePlot, curve: Sequence[Dict], scan: List[Dict],
                           at: Mapping[str, float], *, follows: bool, families: bool,
                           line_width: float, labelled: Set[float],
                           ug1_thr: float, ug2_thr: float, run: Optional[GridSteps],
                           screens: Optional[Tuple[float, float]] = None) -> None:
    """Put a curve on the plot as it is measured, before the scan is drawn as a
    whole: ``curve`` — its points, taken ``at`` these voltages, ``scan`` — all
    that is measured by now. ``follows`` — the screen follows the anode, or
    there is none; ``families`` — a colour is a screen level, not a point of the
    scale. ``labelled`` — the grid voltages that have their label: this one
    joins them. ``run`` — what the scan sets the grid to and ``screens`` —
    between what it takes the screen, where that is known: by the levels it had
    come to by then every one but the first was of the colour of the highest."""
    ug1, ug2 = round(at.get("ug1", 0.0), 2), round(at.get("ug2", 0.0), 2)
    grid_levels = grid_nominals(scan, ug1_thr)
    grid_level = nominal_key(ug1, grid_levels)
    readings = sorted({round(p.get("ug2", 0.0), 2) for p in scan})
    screen_levels = cluster_nominal(readings, threshold=ug2_thr)
    screen = nominal_key(ug2, screen_levels)
    color_range = None
    if follows or families:
        level, levels = (grid_level, grid_levels) if follows else (screen, screen_levels)
        color: Color = shown.style.turn_of_the_palette(
            levels.index(level) if level in levels else 0)
    else:
        ends = [*readings, *(screens or ())] or [0.0, 1.0]
        color_range = (min(ends), max(ends))
        color = shown.style.screen_color(ug2, color_range)

    points = sorted(curve, key=lambda p: p["ua"])
    xs, ys = [p["ua"] for p in points], [p["ia"] for p in points]
    drawn = [shown.widget.plot(
        xs, ys, pen=pg.mkPen(color, width=line_width), symbol=SCAN_SYMBOL,
        symbolSize=shown.style.point_sizes(OVERLAY_SYMBOL_SIZE, len(xs)), symbolBrush=color)]
    if ug1 not in labelled:
        names = grid_level_names(scan, grid_levels, run)
        drawn += shown.label_one((xs[-1], ys[-1]),
                                 shown.style.end_label(names.get(grid_level, ug1)), color)
        labelled.add(ug1)
    shown.put_late(drawn, 0, None if follows else screen)
    if color_range is not None:
        shown.show_scale(color_range)


# How a limit is drawn: it gives back what it has put on the plot.
Draw = Callable[[], Optional[List[pg.GraphicsObject]]]


class LimitsToTheEdges:
    """The limits of a tube on the plot, each drawn to the edges of the view."""

    def __init__(self, plot: pg.PlotWidget, drawn: Callable[[], None]) -> None:
        """``drawn`` - told that they have been: what else stands on the plot has to
        be given its place among them."""
        self._plot = plot
        self._drawn = drawn
        self._asked: List[Draw] = []
        self._marks: List[pg.GraphicsObject] = []
        # The view they were drawn to the edges of.
        self._reach: List[List[float]] = []
        plot.getPlotItem().getViewBox().sigRangeChanged.connect(self._keep_to_the_edges)

    def show(self, limits: Sequence[Draw]) -> None:
        """Draw these on the plot, whose own drawing is done."""
        self._asked = list(limits)
        self.draw_anew()

    def forget(self) -> None:
        """The plot was cleared, and the limits with it."""
        self._asked, self._marks = [], []

    def names(self) -> List[LineName]:
        """What is written beside them on the plot."""
        texts = [getattr(mark, "label", mark) for mark in self._marks]
        return [text for text in texts if isinstance(text, (NameAlongALine, NameOfAPower))]

    def draw_anew(self) -> None:
        """What one of them is drawn of has changed, or the view has."""
        for mark in self._marks:
            self._plot.removeItem(mark)
        self._reach = self._plot.getPlotItem().getViewBox().viewRange()
        self._marks = [mark for draw in self._asked for mark in draw() or ()]
        keep_apart(self.names(), (), self._plot.getPlotItem().getViewBox().sceneBoundingRect())
        self._drawn()

    def _keep_to_the_edges(self, *_args: object) -> None:
        """The view has changed: grown past the one the limits were drawn in - a
        zoom undone, an axis set anew - it would show them ending in the
        middle of the plot, the hyperbola of the power cut off flat."""
        if self._asked and not all(
                drawn[0] <= now[0] and now[1] <= drawn[1] for drawn, now in zip(
                    self._reach, self._plot.getPlotItem().getViewBox().viewRange())):
            self.draw_anew()
