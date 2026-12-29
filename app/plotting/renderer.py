"""``PlotRenderer`` — the plots of the measured data put together: the three plots
of lines (2D, Transfer, Curves) and the maps (Ia, Gm, Rp, µ, Pa), with the
voltage axes, the look and the working point they share."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from typing import (
    TYPE_CHECKING, Callable, Collection, Dict, Iterator, List, Mapping, Optional, Sequence, Set, Tuple,
)

import pyqtgraph as pg

from app.curve_marker import CurveMarker
from app.plotting import overlays
from app.plotting.context import RendererContext
from app.plotting.curve_families import FamiliesDrawing, NominalSlope, ua_slice_levels
from app.plotting.delta_plot import DELTA_IN_MA, DELTA_IN_PERCENT, draw_matching_curves
from app.plotting.groups_2d import Groups2D, SeriesCurves
from app.plotting.heat_map import (
    HeatMap,
    SelectSlice,
    current_map,
    details_of,
    power_map,
    slope_maps,
)
from app.plotting.line_filters import LineFilters
from app.plotting.line_plot import LinePlot, SeriesShown
from app.plotting.line_style import LineStyle
from app.plotting.overlays import StageOnThePlots
from app.plotting.plot_2d import Drawing2D, LimitsToTheEdges, draw_curve_of_the_scan
from app.plotting.screen_power import ScreenPowerMarks
from i18n_setup import t
from lm19.constants import (
    GRID_STANDS_WITHIN_V, UA_CLUSTER_THR, UG1_CLUSTER_THR, UG2_CLUSTER_THR, UG2_ZONE_TOLERANCE,
)
from lm19.curve_data import (
    CURVE_GM,
    CURVE_IA,
    CURVE_MU,
    CURVE_PA,
    CURVE_RP,
    CURVE_UA,
    CURVE_UG1,
    FIELDS_2D,
    FIELDS_TRANSFER,
    CurveData,
    build_curves_fields,
)
from lm19.label_formats import PARTS_SEPARATOR, format_label
from lm19.plot_look import PlotLook
from lm19.plot_style import DEFAULT_GRID_ALPHA, DEFAULT_LINE_WIDTH, PLOT_PADDING
from lm19.plotting.grids import GridSteps, filter_ug2_slice, nominal_key
from lm19.plotting.grouping import build_curves_2d

if TYPE_CHECKING:
    from lm19.tube_model_base import TubeModelProtocol
    from lm19.tube_sim import ScanGrid

__all__ = ["DELTA_IN_MA", "DELTA_IN_PERCENT", "PlotRenderer", "ia_axis_for"]

# The current axis set from data: this much above the largest current, and
# never shorter than the floor.
IA_AXIS_HEADROOM = 1.1
IA_AXIS_MIN_MA = 10.0
# A measurement pictured alone keeps an axis of the window it fills this share
# of: tubes of one type stay on one scale, sheet beside sheet.
_FILLS_ITS_AXIS = 0.5
# A view stands where it was set when its ends are off by less than this share
# of it.
_VIEW_AS_SET = 1e-6
# How near a curve a click has to be to hold the marker to it, pixels.
_MARKER_LOCK_PX = 15
# The plots of families among the maps that carry the stage of the panel.
_TRANSFER = "transfer"
_CURVES = "curves"

Axis = Tuple[float, float]


def ia_axis_for(max_ia_ma: float) -> float:
    """The top of the current axis that holds ``max_ia_ma``."""
    return max(IA_AXIS_MIN_MA, max_ia_ma * IA_AXIS_HEADROOM)


def _axis_for_one(axis: Axis, low: float, high: float, own: Optional[Axis] = None) -> Axis:
    """The axis a measurement from ``low`` to ``high`` is pictured on: that of
    the window, or - where it is cut off by it or takes a small part of it -
    its own (``own``; else from the zero the axis had to the end of the
    data)."""
    if axis[0] <= 0.0 <= axis[1]:
        low, high = min(low, 0.0), max(high, 0.0)
    if (axis[0] <= low and high <= axis[1]
            and high - low >= _FILLS_ITS_AXIS * (axis[1] - axis[0])):
        return axis
    return own or (low, high)


def _stands_as_set(view: Sequence[float], axis: Axis) -> bool:
    """The view of a plot is that of the axis it was given: nobody has zoomed
    it since."""
    span = axis[1] - axis[0]
    return (abs(view[0] - (axis[0] - PLOT_PADDING * span)) <= _VIEW_AS_SET * span
            and abs(view[1] - (axis[1] + PLOT_PADDING * span)) <= _VIEW_AS_SET * span)


class PlotRenderer:
    """All the plots of the measured data.

    ``on_2d``, ``on_transfer``, ``on_curves`` - the plots of lines
    (:class:`LinePlot`; the last two may be absent), ``maps`` - those of the
    maps there are, by their quantity. ``style`` and ``filters`` are one for all the
    plots of lines, ``ctx`` - for every drawing."""

    # The plot of the differences in the window of a match.
    render_matching_dialog = staticmethod(draw_matching_curves)

    def __init__(self, plot: pg.PlotWidget, contour_plot: pg.PlotWidget,
                 contour_image: pg.ImageItem, transfer_plot: Optional[pg.PlotWidget] = None,
                 gm_plot: Optional[pg.PlotWidget] = None, gm_image: Optional[pg.ImageItem] = None,
                 rp_plot: Optional[pg.PlotWidget] = None, rp_image: Optional[pg.ImageItem] = None,
                 mu_plot: Optional[pg.PlotWidget] = None, mu_image: Optional[pg.ImageItem] = None,
                 pa_map_plot: Optional[pg.PlotWidget] = None,
                 pa_map_image: Optional[pg.ImageItem] = None,
                 curves_plot: Optional[pg.PlotWidget] = None,
                 marker_lock_px: int = _MARKER_LOCK_PX,
                 ua_cluster_thr: float = UA_CLUSTER_THR,
                 ug1_cluster_thr: float = UG1_CLUSTER_THR,
                 ug2_cluster_thr: float = UG2_CLUSTER_THR) -> None:
        self.plot = plot
        self.transfer_plot = transfer_plot
        self.curves_plot = curves_plot
        self.contour_plot = contour_plot
        self.ctx = RendererContext(ua_cluster_thr=ua_cluster_thr, ug1_cluster_thr=ug1_cluster_thr,
                                   ug2_cluster_thr=ug2_cluster_thr)
        self.style = LineStyle()
        self.filters = LineFilters()
        # (the limits hear of a change of the view first: the labels of the
        # curves are laid out over what is drawn)
        self._limits = LimitsToTheEdges(plot, lambda: self.on_2d.labels.ask_layout())
        self._screen_power = ScreenPowerMarks(plot, self.filters, self.style, self.ctx)
        # The zone of the next run, and the series it stands over: while one of them
        # is in sight. ``None`` - whatever is.
        self._zone_lines: List[object] = []
        self._zone_of: Optional[Collection[int]] = None
        self._following_on_2d: Collection[int] = ()
        # Told when the lists may have hidden curves or brought them back: what
        # somebody else keeps on the 2D plot goes and comes with them (set by the
        # window).
        self.curves_hidden_or_shown: Optional[Callable[[], None]] = None

        def lines(widget: pg.PlotWidget, fields: Dict, **more: str) -> LinePlot:
            return LinePlot(widget, CurveMarker(widget, fields=fields, lock_px=marker_lock_px),
                            self.style, self.filters, **more)

        self.on_2d = lines(plot, FIELDS_2D)
        self.on_2d.labels.keep_off(self._limits.names, self._screen_power.note.rooms)
        self.on_transfer = None if transfer_plot is None else lines(
            transfer_plot, FIELDS_TRANSFER, empty_says="plot.Curves_no_data")
        self.on_curves = None if curves_plot is None else lines(
            curves_plot, build_curves_fields(CURVE_GM, CURVE_UA), empty_says="plot.Curves_no_data")
        # the maps by the quantity each shows
        self.maps: Dict[str, HeatMap] = {
            quantity: HeatMap(quantity, widget, image) for quantity, widget, image in (
                (CURVE_IA, contour_plot, contour_image), (CURVE_GM, gm_plot, gm_image),
                (CURVE_RP, rp_plot, rp_image), (CURVE_MU, mu_plot, mu_image),
                (CURVE_PA, pa_map_plot, pa_map_image)) if widget is not None}
        # the axes as last set (None before the first setting)
        self._ua_axis: Optional[Axis] = None
        self._ug1_axis: Optional[Axis] = None
        self._ia_axis: Optional[Axis] = None
        # The curves of the points last drawn on the 2D plot: they are the same
        # while only the look of it changes.
        self._groups: Optional[Groups2D] = None
        # ... and those it shows, until it is drawn anew.
        self._shown_on_2d: Optional[Groups2D] = None
        # What the runs of the series set the grid to, as it was last told.
        self._grid_steps: Mapping[int, GridSteps] = {}
        # What a plot of families shows: the quantity, the voltage it is drawn
        # over, the width of its lines.
        self._families: Dict[str, Tuple[str, str, float]] = {
            _TRANSFER: (CURVE_IA, CURVE_UG1, DEFAULT_LINE_WIDTH)}
        # What is drawn of the stage of the panel, by the plot it is on.
        self._qpoint_items: Dict[str, List[pg.GraphicsObject]] = {}
        # The stage of the amplifier panel as WorkingLineController computed it:
        # where its load line meets the curves, what it gives, the composite
        # curve of a pair (data path, mirrored around _pp_bias).
        self._load_line_intersections: List[Dict] = []
        self._load_line_analysis: Optional[Dict] = None
        self._pp_composite: List[Dict] = []
        self._pp_bias: float = 0.0
        # The series of the tube it is of and its screen level: it stands over the
        # curves of that tube, on the maps of that tube, and nowhere else. No
        # series - nobody has said.
        self._stage_of: Tuple[Collection[int], Optional[float]] = ((), None)
        # ... whether it stood over the curves when they were last asked.
        self._stage_stands = True
        # The series each map is of.
        self._maps_of: Dict[str, Optional[int]] = {}

    # ── what the drawings go by ──

    @property
    def track_sids(self) -> Set[int]:
        """The series of no screen level of their own."""
        return self.ctx.track_sids

    @track_sids.setter
    def track_sids(self, value: Set[int]) -> None:
        self.ctx.track_sids = value

    @property
    def ua_cluster_thr(self) -> float:
        return self.ctx.ua_cluster_thr

    @ua_cluster_thr.setter
    def ua_cluster_thr(self, value: float) -> None:
        self.ctx.ua_cluster_thr = value

    @property
    def ug1_cluster_thr(self) -> float:
        return self.ctx.ug1_cluster_thr

    @ug1_cluster_thr.setter
    def ug1_cluster_thr(self, value: float) -> None:
        self.ctx.ug1_cluster_thr = value

    @property
    def ug2_cluster_thr(self) -> float:
        return self.ctx.ug2_cluster_thr

    @ug2_cluster_thr.setter
    def ug2_cluster_thr(self, value: float) -> None:
        self.ctx.ug2_cluster_thr = value

    def lines(self) -> List[LinePlot]:
        """The plots of lines there are: 2D, Transfer, Curves."""
        return [shown for shown in (self.on_2d, self.on_transfer, self.on_curves)
                if shown is not None]

    def invalidate_cache(self) -> None:
        """Forget the curves of the points. Call when measurement data changes."""
        self._groups = None

    def clear(self) -> None:
        """Nothing is measured: every plot stands empty."""
        self._shown_on_2d, self._grid_steps = None, {}
        for shown in self.lines():
            shown.clear()
        self._limits.forget()
        self._screen_power.forget()
        self._clear_qpoint_items()
        for heat_map in self.maps.values():
            heat_map.clear()
            self._blank(heat_map)

    # ── the axes ──

    def configure_base(self) -> None:
        """Name the axes of the 2D and Transfer plots and of the map of the anode
        current, and draw their grids."""
        for shown, along in ((self.on_2d, 'plot.Ua_V'), (self.on_transfer, 'plot.Ug1_V')):
            if shown is not None:
                shown.widget.setLabel("left", t('plot.Ia_mA'))
                shown.widget.setLabel("bottom", t(along))
                shown.set_grid(DEFAULT_GRID_ALPHA)
        self.maps[CURVE_IA].configure()

    def configure_base_extended(self) -> None:
        """The same of the other plots; every map stands blank."""
        if self.on_curves is not None:
            self.on_curves.set_grid(DEFAULT_GRID_ALPHA)
        for heat_map in self.maps.values():
            if not heat_map.is_of_the_axes:
                heat_map.configure()
            self._blank(heat_map)

    def apply_ranges(self, ua_min: float, ua_max: float, ia_max: float, ug1_min: float, ug1_max: float) -> None:
        self.apply_ua_axis(ua_min, ua_max)
        self.apply_ug1_axis(ug1_min, ug1_max)
        self.apply_ia_axis(ia_max)

    def apply_ia_axis(self, ia_max: float) -> None:
        self._ia_axis = (0.0, ia_max)
        self.plot.setYRange(0, ia_max, padding=PLOT_PADDING)
        if self.transfer_plot is not None:
            self.transfer_plot.setYRange(0, ia_max, padding=PLOT_PADDING)

    def apply_ua_axis(self, ua_min: float, ua_max: float) -> None:
        self._ua_axis = (ua_min, ua_max)
        self.plot.setXRange(ua_min, ua_max, padding=PLOT_PADDING)
        self.contour_plot.setXRange(ua_min, ua_max, padding=PLOT_PADDING)
        self._blank_maps_follow_the_axes()

    def apply_ug1_axis(self, ug1_min: float, ug1_max: float) -> None:
        self._ug1_axis = (ug1_min, ug1_max)
        if self.transfer_plot is not None:
            self.transfer_plot.setXRange(ug1_min, ug1_max, padding=PLOT_PADDING)
        self.contour_plot.setYRange(ug1_min, ug1_max, padding=PLOT_PADDING)
        self._blank_maps_follow_the_axes()

    @contextmanager
    def axes_for_one(self, points: Sequence[Dict]) -> Iterator[None]:
        """The 2D and Transfer plots on the axes of one measurement while a
        report takes its pictures, and as they were after. The axes of the
        window are held to every tube on the plots and to the one picked for
        the next run: a small triode was pictured as lines along the zero of
        a power tube. A plot the user has zoomed is pictured as they left it.
        """
        before = []
        ia_top = max((p.get("ia", 0.0) for p in points), default=0.0)
        for plot, key, along in ((self.plot, "ua", self._ua_axis),
                                 (self.transfer_plot, "ug1", self._ug1_axis)):
            if plot is None or not points or along is None or self._ia_axis is None:
                continue
            view = plot.getPlotItem().getViewBox()
            as_set = (along, self._ia_axis)
            if not all(_stands_as_set(now, axis) for now, axis in zip(view.viewRange(), as_set)):
                continue
            of_data = [p[key] for p in points]
            before.append((view, view.viewRange()))
            view.setRange(
                xRange=_axis_for_one(along, min(of_data), max(of_data)),
                yRange=_axis_for_one(self._ia_axis, 0.0, ia_top, (0.0, ia_axis_for(ia_top))),
                padding=PLOT_PADDING)
        try:
            yield
        finally:
            for view, (x_range, y_range) in before:
                view.setRange(xRange=x_range, yRange=y_range, padding=0)

    def widen_axes(self, ua: Optional[Axis] = None, ug1: Optional[Axis] = None) -> None:
        """Widen the voltage axes to hold the given spans.

        Called when data appear on the plots: an axis set from the
        catalogue range of a tube cuts off whatever was measured beyond
        it. An axis is never narrowed here — that is left to the one who
        sets it (:meth:`apply_ua_axis`, :meth:`apply_ug1_axis`).
        """
        for span, axis, apply in ((ua, self._ua_axis, self.apply_ua_axis),
                                  (ug1, self._ug1_axis, self.apply_ug1_axis)):
            if span is None:
                continue
            low, high = min(span), max(span)
            if axis is not None:
                low, high = min(low, axis[0]), max(high, axis[1])
            if axis != (low, high):
                apply(low, high)

    # ── the look of the line plots ("View" window) ──

    @property
    def look(self) -> PlotLook:
        """What the user chose of the look of the line plots; the look the
        program starts with until one is applied."""
        return self.style.look

    def hide_legends(self, hidden: bool) -> None:
        """Switch the legends of the line plots off, or on again."""
        self.style.legends_hidden = hidden
        for shown in self.lines():
            shown.show_legend()

    def apply_look(self, look: PlotLook) -> None:
        """Take the look the user chose. What a drawing reads — labels,
        markers, colours, legend — is read at the next drawing; the
        grid, the text size and the preview in greys are set on the
        plots at once."""
        font_changed = look.font_pt != self.look.font_pt
        self.style.take(look)
        self.set_line_grid(look.grid_alpha())
        if font_changed:
            self.set_line_font(look.font_pt)
        self.set_grey_preview(look.grey_preview)

    def set_line_grid(self, alpha: Optional[float]) -> None:
        """Draw the grid of the line plots this dark; ``None`` — no
        grid."""
        for shown in self.lines():
            shown.set_grid(alpha)

    def set_line_font(self, point_size: int) -> None:
        """Write the line plots in this size (:meth:`LinePlot.write_in`)."""
        for shown in self.lines():
            shown.write_in(point_size)

    def set_grey_preview(self, shown: bool) -> None:
        """Show the line plots as a black-and-white printer would give
        them, or in their colours again."""
        for lines in self.lines():
            lines.set_grey_preview(shown)

    def update_heatmap_colorbars_cmap(self, cmap: pg.ColorMap) -> None:
        """Follow the list of the colour maps: the scales of the maps re-lut
        their linked images, those of the screen voltages go with the curves
        their next drawing recolours."""
        self.style.cmap = cmap
        for heat_map in self.maps.values():
            if heat_map.bar is not None:
                heat_map.bar.setColorMap(cmap)
        for shown in self.lines():
            shown.recolor_scale()

    # ── the filters of the line plots ──

    def set_sid_visibility(self, visible_sids: Collection[int]) -> None:
        """Leave these series on the line plots."""
        asked = frozenset(visible_sids)
        changed = self.filters.series != asked
        self.filters.series = asked
        self._show_what_is_left(self.lines() if changed else [])

    def set_ug2_visibility(self, checked_ug2: Collection[float],
                           ug2_cluster_thr: float) -> None:
        """Leave these screen levels on the line plots."""
        asked = (tuple(checked_ug2), ug2_cluster_thr)
        changed = self.filters.screens != asked
        self.filters.screens = asked
        self._show_what_is_left(self.lines() if changed else [])

    def set_transfer_ua_visibility(self, checked_ua: Collection[float],
                                   ua_cluster_thr: float) -> None:
        """Leave these anode voltages on the Transfer plot."""
        asked = (tuple(checked_ua), ua_cluster_thr)
        changed = self.filters.anodes != asked
        self.filters.anodes = asked
        self._show_what_is_left([self.on_transfer] if changed else [])

    def _show_what_is_left(self, of: Sequence[Optional[LinePlot]]) -> None:
        """Show what the filters leave ``of`` these plots. Said again a filter
        changes nothing - but for a plot drawn since: a drawing shows every
        curve."""
        if self.on_2d.drawn_anew or self.on_2d in of:
            self._limits.draw_anew()
        for shown in self.lines():
            if shown.drawn_anew or shown in of:
                shown.show_what_is_left()
            shown.drawn_anew = False
        self._show_the_zone()
        if self._stage_stands is not self._stage_is_in_sight():
            for name in self._families:
                self._put_the_stage_over(name)
        if self.curves_hidden_or_shown is not None:
            self.curves_hidden_or_shown()

    def keeps_screen(self, level: Optional[float]) -> bool:
        """The list of the screen levels leaves this one in sight."""
        return self.filters.keeps_screen(level)

    def keeps_curves(self, series_ids: Sequence[int], level: Optional[float]) -> bool:
        """The lists leave in sight the curves of the first of these series that
        has some on the 2D plot at this screen level, within what a stage takes
        for it; ``None`` - curves of no level."""
        for sid in series_ids:
            curves = None if self._shown_on_2d is None else self._shown_on_2d.of_series(sid)
            if curves is None:
                continue
            if level is None:
                return self.filters.keeps_series(sid)
            near = [v for v in curves.screens if abs(v - level) <= UG2_ZONE_TOLERANCE]
            if near:
                # (asked for by the level of the list, it stands at one of its own)
                return self.filters.keeps_series(sid) and self.filters.keeps_screen(nominal_key(level, near))
        return self.filters.keeps_series(series_ids[-1]) and self.filters.keeps_screen(level)

    # ── the 2D plot ──

    def render_plot_2d(self, points: List[Dict], series: SeriesShown = SeriesShown(), *,
                       limits: overlays.TubeLimits = overlays.TubeLimits(), zone_rect: Optional[Dict] = None,
                       zone_of: Optional[Collection[int]] = None,
                       models: Optional[Mapping[int, "TubeModelProtocol"]] = None,
                       grids: Optional[Mapping[int, "ScanGrid"]] = None) -> None:
        """Draw the 2D plot, with the ``limits`` of the tubes and the zone of the
        next S/R/K over it - over the series ``zone_of``, those of the tube of that
        run. ``models`` - of the ``series`` that are fitted models; ``grids`` - what
        those were computed over."""
        shown = self.on_2d
        shown.start_anew()
        self._grid_steps = series.grid_steps
        groups = self._shown_on_2d = self._groups_of(points, series)
        self._following_on_2d = series.following
        drawing = Drawing2D(shown, groups, series, models or {}, grids or {})
        drawing.draw()
        shown.widget.setLabel("bottom", t('plot.Ua_V'))
        shown.widget.setLabel("left", t('plot.Ia_mA'))
        shown.title(t('plot.Ia_vs_Ua'), t('plot.Ug1_V'), screens=drawing.screens_named_nowhere())
        shown.finish_legend(series.legend_hidden)

        self.draw_zone(zone_rect, zone_of)
        self._show_the_limits(limits, groups, series.following)
        shown.drawn(groups.marked)
        # everything that takes room on the plot is drawn: the labels
        # can be given their places
        shown.labels.lay_out()

    def _show_the_limits(self, limits: overlays.TubeLimits, groups: Groups2D, following: Collection[int]) -> None:
        """Draw the limits over the curves ``groups``. That of the screen power is
        a matter of each curve; the others are places on the plot, of the tubes in
        sight."""
        self._screen_power.take(groups, limits, following)
        self._limits.show([
            lambda: overlays.draw_the_limits_in_sight(
                self.plot, limits, lambda sid: self._leave_a_curve_of(sid, groups, following)),
            self._screen_power.draw])

    def _leave_a_curve_of(self, sid: int, groups: Optional[Groups2D], following: Collection[int]) -> bool:
        """The lists leave a curve of the series in sight, of those ``groups``: a
        pentode with none of its screen levels ticked has none, ticked itself or not."""
        curves = None if groups is None else groups.of_series(sid)
        return curves is not None and self.filters.keeps_series(sid) and (
            sid in following or any(map(self.filters.keeps_screen, curves.screens)))

    def draw_zone(self, zone_rect: Optional[Dict], zone_of: Optional[Collection[int]] = None) -> None:
        """The zone S/R/K will be taken in, in place of the one drawn before;
        ``zone_of`` - the series it stands over."""
        for line in self._zone_lines:
            self.plot.removeItem(line)
        self._zone_lines, self._zone_of = overlays.draw_zone_rect(self.plot, zone_rect), zone_of
        self._show_the_zone()

    def _show_the_zone(self) -> None:
        there = self._zone_of is None or any(
            self._leave_a_curve_of(sid, self._shown_on_2d, self._following_on_2d) for sid in self._zone_of)
        for line in self._zone_lines:
            line.setVisible(there)

    def _groups_of(self, points: List[Dict], series: SeriesShown) -> Groups2D:
        """The curves of the points: grouped anew only when these are others."""
        if self._groups is None or not self._groups.are_of(points):
            self._groups = Groups2D.of(
                points, series.following,
                self.marked_curves(points, series.following, series.labels, series.grid_steps),
                self.ug1_cluster_thr, self.ug2_cluster_thr, series.grid_steps)
        return self._groups

    def name_on_2d(self, sid: int, volts: float) -> Optional[float]:
        """What the 2D plot calls the curve of a series at this grid voltage; one
        it has not drawn (a filter keeps the series out, its scan goes on) is
        called by the setting of its run. ``None`` - there is none there."""
        drawn = None if self._shown_on_2d is None else self._shown_on_2d.name_at(sid, volts)
        run = self._grid_steps.get(sid)
        if drawn is not None or run is None:
            return drawn
        set_to = run.nearest(volts)
        return set_to if abs(set_to - volts) <= GRID_STANDS_WITHIN_V else None

    def marked_curves(self, points: List[Dict], following: Collection[int],
                      series_labels: Mapping[int, str],
                      grid_steps: Mapping[int, GridSteps]) -> List[CurveData]:
        """The curves of the points as the marker of the 2D plot reads them."""
        return build_curves_2d(
            points, following, {0: t("plot.Current_scan"), **(series_labels or {})},
            self.ug1_cluster_thr, self.ug2_cluster_thr, grid_steps)

    def render_curve_incremental(
            self, current_curve_points: List[Dict], all_points: List[Dict], event: Dict,
            ug2_mode_series: bool, labeled_ug1: Set[float], line_width: float = 2.0,
            run: Optional[GridSteps] = None, screens: Optional[Tuple[float, float]] = None,
            limits: overlays.TubeLimits = overlays.TubeLimits()) -> Set[float]:
        """Put the curve a scan has just measured on the 2D plot; the grid
        voltages that have their label by now. ``run`` - what the scan sets the
        grid to, ``screens`` - between what it takes the screen, ``limits`` - of
        the tubes on the plot, this one among them."""
        if run is not None:
            self._grid_steps = {**self._grid_steps, 0: run}
        if current_curve_points:
            draw_curve_of_the_scan(
                self.on_2d, current_curve_points, all_points, event,
                follows=0 in self.track_sids, families=ug2_mode_series, line_width=line_width,
                labelled=labeled_ug1, ug1_thr=self.ug1_cluster_thr,
                ug2_thr=self.ug2_cluster_thr, run=run, screens=screens)
            if limits.screens or limits.places:
                self._show_the_limits(limits, self._groups_with_the_scan(all_points), self.track_sids)
        return labeled_ug1

    def _groups_with_the_scan(self, scan: List[Dict]) -> Groups2D:
        """The curves on the 2D plot with those a scan under way has taken by now."""
        others = self._shown_on_2d or Groups2D.of([], (), [], self.ug1_cluster_thr, self.ug2_cluster_thr, {})
        return replace(others, scan=SeriesCurves.of(scan, self.ug1_cluster_thr, self.ug2_cluster_thr))

    def remove_series_items(self, sids: Collection[int]) -> None:
        """Take these series off the 2D plot."""
        self.on_2d.remove_series(set(sids))
        self._screen_power.drop(set(sids))
        self._limits.draw_anew()

    def read_these_curves(self, curves: Sequence[CurveData]) -> None:
        """The curves the marker of the 2D plot may read, of all that are on
        it: those of a scan join them as each is done."""
        self.on_2d.read(curves)

    # ── the Transfer and Curves plots ──

    def render_curves(self, points: List[Dict], y_param: str = CURVE_GM, x_param: str = CURVE_UA,
                      series: SeriesShown = SeriesShown(), *, nominal_slopes: Sequence[NominalSlope] = (),
                      ub_ref: Optional[float] = None, screenless: Collection[int] = ()) -> None:
        """Draw a quantity over a voltage on the Curves plot, as families of
        curves. ``nominal_slopes`` - those of the cards; ``ub_ref`` - the supply of
        the stage, which the curves along Ug2 are taken near; ``screenless`` - the
        ``series`` taken without a screen."""
        if self.on_curves is not None:
            self._draw_families(_CURVES, points, FamiliesDrawing(
                self.on_curves, series, self.ctx, y_param, x_param, ub_ref=ub_ref, screenless=screenless,
                nominal_slopes=nominal_slopes))

    def render_transfer(self, points: List[Dict], series: SeriesShown = SeriesShown(), *,
                        ua_values: Optional[Collection[float]] = None,
                        ua_levels: Optional[Sequence[float]] = None, ub_ref: Optional[float] = None) -> None:
        """Draw the anode current over the grid voltage on the Transfer plot, a
        curve for each anode voltage. ``ua_values`` - the voltages to draw, ``None``
        - all; ``ua_levels`` - all there are; ``ub_ref`` - the supply of the stage:
        the curve nearest to it is marked."""
        if self.on_transfer is not None:
            self._draw_families(_TRANSFER, points, FamiliesDrawing(
                self.on_transfer, series, self.ctx, CURVE_IA, CURVE_UG1, is_transfer=True,
                ua_values=ua_values, ua_levels=ua_levels, ub_ref=ub_ref))

    def _draw_families(self, name: str, points: List[Dict], drawing: FamiliesDrawing) -> None:
        drawing.draw(points)
        self._families[name] = drawing.shows
        self._qpoint_items.pop(name, None)      # (gone with the curves that were there)
        self._put_the_stage_over(name)

    def ua_slice_levels(self, points: List[Dict], track_sids: Set[int]) -> List[float]:
        """The anode voltages the Transfer plot is sliced at
        (:func:`app.plotting.curve_families.ua_slice_levels`)."""
        return ua_slice_levels(points, self.ctx, track_sids)

    # ── the maps ──

    def render_contour(self, points: List[Dict], select_ug2_slice: Optional[SelectSlice],
                       whose: str = "") -> None:
        """Draw the map of the anode current; ``whose`` it is - the name of the
        series where there are others on the plots (as for the other maps)."""
        subset, details = self._slice_of(points, select_ug2_slice, whose)
        picture = current_map(subset, self.ctx) if subset else None
        heat_map = self.maps[CURVE_IA]
        if picture is None:
            heat_map.clear()
            self._blank(heat_map, points)
        else:
            heat_map.show(picture, details, self.style.cmap)
        self._put_the_stage_on_the_map(CURVE_IA, points)

    def render_gm_rp(self, points: List[Dict], select_ug2_slice: Optional[SelectSlice] = None,
                     nominal_s: Optional[float] = None, whose: str = "") -> None:
        """Render Gm, Rp, and µ heatmaps.

        ``nominal_s`` (lamp-card S, mA/V) draws an iso-line on the Gm
        map — the locus of operating points where the tube meets its
        nominal transconductance.
        """
        if CURVE_GM not in self.maps or CURVE_RP not in self.maps:
            return
        subset, details = self._slice_of(points, select_ug2_slice, whose)
        pictures, why_blank = slope_maps(subset, self.ctx) if subset else ({}, "")
        for quantity in (CURVE_GM, CURVE_RP, CURVE_MU):
            heat_map = self.maps.get(quantity)
            if heat_map is None:
                continue
            heat_map.clear()
            # (Gm is read between two grid voltages: a flat curve has one)
            why = "" if quantity == CURVE_GM else why_blank
            if quantity in pictures:
                heat_map.show(pictures[quantity], PARTS_SEPARATOR.join(filter(None, (details, why))),
                              self.style.cmap)
            else:
                self._blank(heat_map, points, why)
            self._put_the_stage_on_the_map(quantity, points)
        if CURVE_GM in pictures and nominal_s is not None and nominal_s > 0:
            self.maps[CURVE_GM].draw_a_limit(
                pictures[CURVE_GM], nominal_s, f"S nom={nominal_s:.1f}")

    def render_pa_map(self, points: List[Dict], select_ug2_slice: Optional[SelectSlice] = None,
                      pa_max: Optional[float] = None, limits_of: Optional[str] = None,
                      whose: str = "") -> None:
        """Render Pa dissipation heatmap: color = Ua * Ia.

        ``pa_max`` (W) draws the dissipation-limit iso-line — everything
        on the hotter side of it exceeds the tube's rating. ``limits_of``
        names the tube of that limit when it is not the one selected, as on
        the curves.
        """
        heat_map = self.maps.get(CURVE_PA)
        if heat_map is None:
            return
        heat_map.clear()
        subset, details = self._slice_of(points, select_ug2_slice, whose)
        picture = power_map(subset, self.ctx) if subset else None
        self._put_the_stage_on_the_map(CURVE_PA, points)
        if picture is None:
            self._blank(heat_map, points)
            return
        heat_map.show(picture, details, self.style.cmap)
        if pa_max is not None and pa_max > 0:
            name = format_label("pa_max", limit=pa_max)
            heat_map.draw_a_limit(
                picture, pa_max, name + PARTS_SEPARATOR + limits_of if limits_of else name)

    def _slice_of(self, points: List[Dict], select: Optional[SelectSlice],
                  whose: str) -> Tuple[List[Dict], str]:
        """The points of the screen level the maps are of, and what a map says of
        itself."""
        at_no_level = self.ctx.at_no_level(points)
        subset = filter_ug2_slice(points, at_no_level, select, self.ug2_cluster_thr)
        return subset, details_of(whose, subset, at_no_level) if subset else ""

    def _blank(self, heat_map: HeatMap, points: Sequence[Dict] = (), why: str = "") -> None:
        """The map has no picture; ``points`` - those that do not make one, and
        ``why``, where it is known."""
        heat_map.blank(bool(points), why)
        self._stand_on_the_axes(heat_map)

    def _stand_on_the_axes(self, heat_map: HeatMap) -> None:
        """A blank map takes the voltage axes of the window (that of the anode
        current is on them always)."""
        if heat_map.is_of_the_axes:
            return
        if self._ua_axis is not None:
            heat_map.plot.setXRange(*self._ua_axis, padding=PLOT_PADDING)
        if self._ug1_axis is not None:
            heat_map.plot.setYRange(*self._ug1_axis, padding=PLOT_PADDING)

    def _blank_maps_follow_the_axes(self) -> None:
        """The voltage axes of the window were set anew."""
        for heat_map in self.maps.values():
            if heat_map.frame is None:
                self._stand_on_the_axes(heat_map)

    def set_heatmap_scale_locked(self, locked: bool) -> None:
        """Freeze/unfreeze the color scale of every heatmap."""
        for heat_map in self.maps.values():
            heat_map.lock_scale(bool(locked))

    # ── the stage of the amplifier panel ──

    def _stage(self) -> StageOnThePlots:
        return StageOnThePlots(self._load_line_intersections, self._load_line_analysis,
                               self._pp_composite, self._pp_bias)

    def draw_qpoint_all(self) -> None:
        """Put the stage of the panel on the plots in place of the one that
        stood there: its rest point and the ends of its swing on the maps, its
        line on the plots of families. With no stage nothing of it is left."""
        for key in self.maps:
            self._put_the_stage_on_the_map(key)
        for name in self._families:
            self._put_the_stage_over(name)

    def _put_the_stage_on_the_map(self, key: str, points: Sequence[Dict] = ()) -> None:
        """The rest point and the swing on a map of the tube the stage is of: on
        one of another tube they would stand where that one dissipates something
        else. ``points`` - those the map has just been drawn of."""
        if points:
            self._maps_of[key] = points[0].get("series_id", 0)
        self._take_the_stage_off(key)
        series, _level = self._stage_of
        if not series or self._maps_of.get(key) in (None, *series):
            self._keep_of_the_stage(key, overlays.draw_qpoint_on_heatmap(
                self.maps[key].plot, self._load_line_analysis or {}))

    def _stage_is_in_sight(self) -> bool:
        """The lists leave curves the stage stands over: of its tube, at its
        screen level."""
        series, level = self._stage_of
        return not series or any(self.keeps_curves((sid,), level) for sid in series)

    def _put_the_stage_over(self, name: str) -> None:
        """The load line, and the composite curve of a pair, over the curves of
        Ia of this plot; on the Transfer plot the swing as well: the slices of
        its tube out of it are faint. Nothing of it over the curves of other tubes
        alone."""
        self._take_the_stage_off(name)
        shown = self.on_transfer if name == _TRANSFER else self.on_curves
        if shown is None:
            return
        self._stage_stands = self._stage_is_in_sight()
        if not self._stage_stands:
            if name == _TRANSFER:
                shown.fade(lambda _series_id, _ua: False)
            return
        quantity, along, width = self._families[name]
        stage, items = self._stage(), []
        if shown.curves and quantity == CURVE_IA and along in (CURVE_UG1, CURVE_UA):
            items += overlays.draw_load_line(shown.widget, stage, width, along)
        if shown.curves and quantity == CURVE_IA and along == CURVE_UG1:
            # (a function of the grid voltage: over the anode voltage there is none)
            items += overlays.draw_pp_composite(shown.widget, stage, width)
        if name == _TRANSFER:
            items += overlays.draw_swing_range_lines(shown.widget, stage.analysis or {}, x_param=CURVE_UG1)
            series, _level = self._stage_of
            shown.fade(lambda series_id, ua: (not series or series_id in series) and not stage.swings_over(ua))
        self._keep_of_the_stage(name, items)

    def _keep_of_the_stage(self, name: str, items: List[pg.GraphicsObject]) -> None:
        if items:
            self._qpoint_items[name] = items

    def _clear_qpoint_items(self) -> None:
        """Take what is drawn of the stage off all plots."""
        for key in list(self._qpoint_items):
            self._take_the_stage_off(key)

    def _take_the_stage_off(self, key: str) -> None:
        """... off one of them."""
        lines = {_TRANSFER: self.transfer_plot, _CURVES: self.curves_plot}
        plot = lines[key] if key in lines else self.maps[key].plot
        for item in self._qpoint_items.pop(key, ()):
            try:
                plot.removeItem(item)
            except (RuntimeError, ReferenceError):
                # Qt: item already removed / parent destroyed.
                # AttributeError etc. (programming bugs) propagate.
                pass
