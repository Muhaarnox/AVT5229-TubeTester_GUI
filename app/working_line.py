"""Live working-line layer on the 2D plot.

Source of truth is the amp panel: the controller listens to its
controls, recomputes a LIGHT bundle via
``engine.compute_working_line`` on a debounce (the same math and
routing as full Analyze — unity is guaranteed by the engine) and
INCREMENTALLY updates its own pyqtgraph items — no full plot
re-render per tick (~446 ms full render vs single-digit ms bundle).

Method visibility: every number in the info line carries the label of
the method actually used; fallbacks change the label, never go silent.
"""

from __future__ import annotations

import logging
import time
from dataclasses import replace
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import pyqtgraph as pg
from PySide6.QtCore import QObject, QTimer
from PySide6.QtWidgets import QLabel

from i18n_setup import t
from lm19.amp_engine import (
    ENGINE_ERR_PP_NO_TUBE_B,
    ENGINE_ERR_PP_SCREENS_APART,
    HD_METHOD_5POINT,
    PP_LINE_CURVES,
    PP_LINE_DISPLAY,
    PP_LINE_MODEL,
    VIEW_ERR_NEEDS_UG2,
    VIEW_ERR_NO_DATA,
    VIEW_NOTE_FIXED_UG2,
    AmplifierEngine,
    AmpParams,
    WorkingLineView,
)
from lm19.amplifier import (
    KEY_GRID_CATHODE,
    KEY_SCREEN_CATHODE,
    CathodeFollowerLoadLine,
    LoadLine,
    PushPullLoadLine,
    TransformerLoadLine,
    figures_not_to_trust,
)
from lm19.amplifier.constants import CIRCUIT_PP
from lm19.plot_style import (
    COLOR_LOAD_LINE,
    COLOR_PP_COMPOSITE,
    COLOR_SWING,
    WORKING_LINE_FAMILY_ALPHA,
    COLOR_QPOINT,
    QPOINT_SIZE,
)
from app.stage_text import METHOD_AND_SOURCE_KEYS, hd2_alone_mark
from app.ui_theme import isect_label_font
from lm19.label_formats import NO_VALUE, as_set, curve_end_label, format_label, significant, warned
from lm19.constants import MS_PER_S, MW_PER_W, OHM_PER_KOHM

log = logging.getLogger(__name__)

# ── module local constants ──
# Coalescing window for spin ticks (with the debounce a ~200 ms tick
# is acceptable: perceived latency = debounce + tick).
WORKING_LINE_DEBOUNCE_MS = 200
# Budget for the lm19 recompute of the light bundle per tick.
# Measured on a real 2827-point pentode scan: data paths <= 2.7 ms;
# the heaviest UL-PP path (wrapped intersections + model-Chebyshev +
# family) peaks at 24.8 ms -> x2 headroom.
WORKING_LINE_RECOMPUTE_BUDGET_MS = 60
# Budget for the FULL tick (recompute + incremental item update).
# Measured: SE 10.2 / PP-Cheb 16.1 / UL-PP worst 69.6 ms -> x2
# headroom; below the ~200 ms perception ceiling with the debounce.
# Exceeding it logs a WARNING (visible degradation).
WORKING_LINE_TICK_BUDGET_MS = 150
# 2D swing markers
_SWING_MARK_ALPHA = 200      # swing-end triangles
_SWING_LINE_ALPHA = 160      # bold swing segment
_SWING_HALF_ALPHA = 140      # half-point squares (+/- swing/2)
_SWING_SEGMENT_WIDTH = 4.0
_SWING_MARK_SIZE = 10
_SWING_HALF_SIZE = 7
_KINK_SIZE = 9               # partner-cutoff marker (A->AB) on 2D
# A marker shows the grid-to-cathode voltage only where it differs from
# the drive voltage by more than the label resolution.
_MARKER_SHIFT_MIN_V = 0.05
# between the figures of the info line
_INFO_SEPARATOR = "  │  "
# Label of the drawn line of a push-pull stage, by where it comes from.
PP_LINE_KEYS = {
    PP_LINE_MODEL: "plot.Wl_line_joint",
    PP_LINE_CURVES: "plot.Wl_line_curves",
    PP_LINE_DISPLAY: "plot.Wl_line_display",
}
# What the info line says where no line is drawn, by the error of the view
# (one of ``ANALYSIS_ERRORS``).
NO_LINE_KEYS = {
    VIEW_ERR_NO_DATA: "plot.Wl_no_data",
    VIEW_ERR_NEEDS_UG2: "plot.Wl_needs_ug2",
    ENGINE_ERR_PP_NO_TUBE_B: "plot.Wl_no_tube_b",
    ENGINE_ERR_PP_SCREENS_APART: "plot.Wl_screens_apart",
}


def _stage_text(line: LoadLine, windings: Optional[Dict]) -> str:
    """The supply and the load of the stage whose line is drawn, by the names
    of its circuit. Those of a transformer are of its anode winding, as the
    panel is set: with a cathode winding (``windings``) the line is drawn at
    those of both, which the tube works into."""
    supply = as_set(line.ub)
    turns = 1.0 + (windings["cathode_winding"] if windings else 0.0)
    if isinstance(line, PushPullLoadLine):
        load = line.ra_aa / turns ** 2
        return t("plot.Wl_stage_pp", ub=supply, raa=significant(load),
                 tube=significant(replace(line, ra_aa=load).ra_per_tube))
    if isinstance(line, CathodeFollowerLoadLine):
        return t("plot.Wl_stage_cf", ub=supply, rk=as_set(line.rk), rl=as_set(line.rl))
    if isinstance(line, TransformerLoadLine):
        return t("plot.Wl_stage_se_xfmr", ub=supply,
                 ra=significant(line.ra_ac / turns ** 2),
                 rdc=as_set(line.ra_dc / turns * OHM_PER_KOHM))
    return t("plot.Wl_stage_se", ub=supply, ra=as_set(line.ra))


def _draw(item: pg.PlotDataItem, points: Optional[Sequence[Tuple[float, float]]]) -> None:
    """Points (Ua, Ia) by an item of the plot; none — nothing."""
    item.setData([point[0] for point in points or ()], [point[1] for point in points or ()])


def _both_ends(low: Optional[Dict], high: Optional[Dict]) -> List[Tuple[float, float]]:
    """... two that are drawn together or not at all."""
    return [(point["ua"], point["ia"]) for point in (low, high)] if low and high else []


class WorkingLineController(QObject):
    """Owns the line/Q/intersection items on the 2D plot.

    Wiring (main_window): amp-panel controls -> ``schedule()``;
    ``load_line_cb`` -> ``set_visible``; full Analyze ->
    ``apply_full_result``; scan-data change -> ``invalidate``;
    after a full 2D re-render -> ``reattach``.
    """

    def __init__(
        self,
        plot: pg.PlotWidget,
        engine: AmplifierEngine,
        get_params: Callable[[], AmpParams],
        info_label: Optional[QLabel] = None,
        renderer: Optional[object] = None,
        whose: Callable[[AmpParams], str] = lambda _params: "",
        in_sight: Callable[[Sequence[int], Optional[float]], bool] = lambda _series, _level: True,
    ) -> None:
        """``whose`` — the name of the tubes a stage is of, where the plot
        shows others beside them; "" where it does not. ``in_sight`` — whether
        the lists of the plot leave the curves a stage stands on: of the first of
        these series that has some at this screen level."""
        # A child of the plot it draws on: the controller and its debounce
        # timer go when the plot goes, so a recompute still pending then
        # never reads the controls of a window already deleted.
        super().__init__(plot)
        self._plot = plot
        self._engine = engine
        self._get_params = get_params
        self._info_label = info_label
        self._renderer = renderer
        self._whose = whose
        self._in_sight = in_sight
        # The curves the crossings stand on: whose they may be and their screen
        # level; None — a stage has its own on the plot.
        self._crossed: Optional[Tuple[Sequence[int], Optional[float]]] = None

        self._visible = False
        self._points_epoch = 0
        self._cache_key: Optional[tuple] = None
        self._view: Optional[WorkingLineView] = None
        self.last_recompute_ms: float = 0.0
        self.last_tick_ms: float = 0.0

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(WORKING_LINE_DEBOUNCE_MS)
        self._timer.timeout.connect(self._recompute)

        pen_line = pg.mkPen(COLOR_LOAD_LINE, width=2.0,
                            style=pg.QtCore.Qt.PenStyle.DashDotLine)
        pen_dc = pg.mkPen(COLOR_LOAD_LINE, width=1.0,
                          style=pg.QtCore.Qt.PenStyle.DotLine)
        self._line_item = pg.PlotDataItem(pen=pen_line)
        self._dc_item = pg.PlotDataItem(pen=pen_dc)
        self._isect_item = pg.PlotDataItem(
            pen=None, symbol="d", symbolSize=10,
            symbolBrush=COLOR_LOAD_LINE,
            symbolPen=pg.mkPen("w", width=1))
        self._q_item = pg.PlotDataItem(
            pen=None, symbol="x", symbolSize=QPOINT_SIZE,
            symbolBrush=COLOR_QPOINT,
            symbolPen=pg.mkPen("w", width=1))
        sw_mark = pg.mkColor(COLOR_SWING)
        sw_mark.setAlpha(_SWING_MARK_ALPHA)
        sw_line = pg.mkColor(COLOR_SWING)
        sw_line.setAlpha(_SWING_LINE_ALPHA)
        sw_half = pg.mkColor(COLOR_SWING)
        sw_half.setAlpha(_SWING_HALF_ALPHA)
        self._swing_item = pg.PlotDataItem(
            pen=pg.mkPen(sw_line, width=_SWING_SEGMENT_WIDTH),
            symbol="t", symbolSize=_SWING_MARK_SIZE,
            symbolBrush=sw_mark, symbolPen=pg.mkPen("w", width=1))
        self._swing_half_item = pg.PlotDataItem(
            pen=None, symbol="s", symbolSize=_SWING_HALF_SIZE,
            symbolBrush=sw_half, symbolPen=pg.mkPen("w", width=1))
        # A->AB kink: partner-cutoff point on the joint trajectory.
        self._kink_item = pg.PlotDataItem(
            pen=None, symbol="o", symbolSize=_KINK_SIZE,
            symbolBrush=COLOR_PP_COMPOSITE,
            symbolPen=pg.mkPen("w", width=1))
        self._items = [self._line_item, self._dc_item,
                       self._isect_item, self._q_item,
                       self._swing_item, self._swing_half_item,
                       self._kink_item]
        # Pool of dashed UL-family curves (size changes rarely — with
        # the Ug1 count; items are reused).
        self._family_items: List[pg.PlotDataItem] = []
        self._labels: List[pg.TextItem] = []
        # ... those of the crossings among them
        self._crossing_labels: List[pg.TextItem] = []
        self._plot.getPlotItem().getViewBox().sigRangeChanged.connect(
            self._show_the_labels_with_room)
        self._attached = False

    def _family_pen(self) -> pg.QtGui.QPen:
        c = pg.mkColor(COLOR_LOAD_LINE)
        c.setAlpha(WORKING_LINE_FAMILY_ALPHA)
        return pg.mkPen(c, width=1.0,
                        style=pg.QtCore.Qt.PenStyle.DashLine)

    def _render_family(self, view: WorkingLineView) -> None:
        fam = view.model_family
        while len(self._family_items) < len(fam):
            item = pg.PlotDataItem(pen=self._family_pen())
            self._family_items.append(item)
            if self._attached:
                self._plot.addItem(item)
        for item, (_g, ua, ia) in zip(self._family_items, fam):
            item.setData(ua, ia)
        for item in self._family_items[len(fam):]:
            item.setData([], [])

    # -- public slots / API ------------------------------------------

    @property
    def view(self) -> Optional[WorkingLineView]:
        """The working line as last computed; None before the first."""
        return self._view

    @property
    def shown(self) -> bool:
        """Whether the line is on the plot."""
        return self._visible

    def set_visible(self, visible: bool) -> None:
        self._visible = bool(visible)
        if not self._visible:
            self._clear_items()
            self._set_info("")
            self._feed_legacy(None)
            return
        # OFF->ON with unchanged parameters: _recompute would hit the
        # cache and NOT redraw the cleared items (the line and Q would be
        # gone until the first parameter change). The cached view is
        # valid — draw immediately, no debounce, no recompute.
        if (self._view is not None
                and self._params_key(self._get_params()) == self._cache_key):
            self._render_view(self._view)
            return
        self.schedule()

    def schedule(self, *_args: object) -> None:
        """Panel-control tick: coalesced by the debounce timer
        (last-write-wins — parameters are read when it fires)."""
        if not self._visible:
            return
        self._timer.start()

    def invalidate(self) -> None:
        """Scan data changed — the cache is invalid."""
        self._points_epoch += 1
        self._cache_key = None
        if self._visible:
            self._timer.start()

    def apply_full_result(self, view: Optional[WorkingLineView]) -> None:
        """Full Analyze already computed the view — show, no recompute."""
        if view is None:
            return
        self._cache_key = self._params_key(self._get_params())
        self._render_view(view)

    def reattach(self) -> None:
        """A full 2D re-render calls plot.clear() — re-add the items."""
        self._attached = False
        if self._visible and self._view is not None:
            self._attach()
            self._render_view(self._view)

    def go_with_the_curves(self) -> None:
        """The lists over the plot may have hidden curves of it or brought them
        back. A mark of a crossing names the grid voltage of the curve it stands
        on: among the curves of another screen level, left there alone, it would
        name one it does not stand on. The line, its rest point and its swing are
        the stage itself, and stay."""
        self._isect_item.setVisible(self._crossed is None or self._in_sight(*self._crossed))
        self._show_the_labels_with_room()

    # -- internals ---------------------------------------------------

    def _params_key(self, p: AmpParams) -> tuple:
        return (self._points_epoch, p.circuit, p.ub, p.ra, p.ug1_bias,
                p.half_swing, p.ug2_filter, p.hd_method, p.ul_tap,
                p.cathode_winding,
                p.screen_resistor, p.screen_supply, p.screen_bypass,
                p.ra_dc, p.cf_rk, p.cf_rl, p.pp_raa, p.pp_ra_dc,
                p.pp_matched, p.pp_tube_b_sid, p.series_id,
                tuple(p.sources))

    def _recompute(self) -> None:
        if not self._visible:
            return
        params = self._get_params()
        key = self._params_key(params)
        if key == self._cache_key and self._view is not None:
            return
        t0 = time.perf_counter()
        view = self._engine.compute_working_line(params)
        self.last_recompute_ms = (time.perf_counter() - t0) * MS_PER_S
        if self.last_recompute_ms > WORKING_LINE_RECOMPUTE_BUDGET_MS:
            log.warning(
                "working line recompute %.1f ms > budget %d ms "
                "(circuit=%s, method=%s)", self.last_recompute_ms,
                WORKING_LINE_RECOMPUTE_BUDGET_MS, params.circuit,
                params.hd_method)
        self._cache_key = key
        self._render_view(view)
        self.last_tick_ms = (time.perf_counter() - t0) * MS_PER_S
        if self.last_tick_ms > WORKING_LINE_TICK_BUDGET_MS:
            log.warning(
                "working line tick %.1f ms > budget %d ms",
                self.last_tick_ms, WORKING_LINE_TICK_BUDGET_MS)

    def _attach(self) -> None:
        if self._attached:
            return
        for it in self._items + self._family_items:
            self._plot.addItem(it)
        self._attached = True

    def _clear_items(self) -> None:
        for it in self._items + self._family_items:
            it.setData([], [])
        self._take_the_labels_off()

    def _take_the_labels_off(self) -> None:
        for lbl in self._labels:
            self._plot.removeItem(lbl)
        self._labels.clear()
        self._crossing_labels.clear()

    def _show_the_labels_with_room(self, *_range: object) -> None:
        """Of the labels of the crossings those that do not cover one another:
        towards the cut-off of a tube its crossings stand ever closer, and the
        last five of a follower were one blot. The marks all stay, and a label
        comes back when the view goes nearer."""
        box = self._plot.getPlotItem().getViewBox()
        (x_lo, x_hi), (y_lo, y_hi) = box.viewRange()
        if x_hi <= x_lo or y_hi <= y_lo:
            return
        if not self._isect_item.isVisible():
            for lbl in self._crossing_labels:
                lbl.setVisible(False)
            return
        x_scale = box.width() / (x_hi - x_lo)
        y_scale = box.height() / (y_hi - y_lo)
        shown: List[pg.QtCore.QRectF] = []
        for lbl in sorted(self._crossing_labels, key=lambda label: -label.pos().y()):
            # (all are tied to their points the same way: how the points stand
            # to one another is how the labels do)
            place = lbl.textItem.boundingRect().translated(
                lbl.pos().x() * x_scale, -lbl.pos().y() * y_scale)
            covered = any(place.intersects(other) for other in shown)
            lbl.setVisible(not covered)
            if not covered:
                shown.append(place)

    def _render_view(self, view: WorkingLineView) -> None:
        self._view = view
        if not self._visible:
            return
        self._attach()
        self._take_the_labels_off()
        params = self._get_params()

        if view.error is not None or not view.polyline:
            for it in self._items + self._family_items:
                it.setData([], [])
            self._set_info(self._info_text(view))
            self._feed_legacy(view)
            return

        _draw(self._line_item, view.polyline)
        _draw(self._dc_item, view.dc_polyline)
        self._crossed = None if view.model_family else (
            self._engine.series_crossed(params), params.ug2_filter)
        self._mark_the_crossings(view.intersections, params)
        q = self._q_for_marker(view)
        _draw(self._q_item, [q] if q is not None else [])
        # the ends of the swing with the segment between them, and the points
        # halfway to each
        swing = view.swing_geometry or {}
        _draw(self._swing_item, _both_ends(swing.get("pt_neg"), swing.get("pt_pos")))
        _draw(self._swing_half_item, _both_ends(swing.get("pt_low_half"), swing.get("pt_high_half")))
        self._mark_the_kink(view.pp_kink)
        self._render_family(view)

        whose = self._whose(params)
        self._set_info(_INFO_SEPARATOR.join(
            ([whose] if whose else []) + [self._info_text(view)]))
        if self._renderer is not None:
            self._renderer._stage_of = self._engine.series_of_the_tube(params), params.ug2_filter
        self._feed_legacy(view)

    def _mark_the_crossings(self, points: List[Dict], params: AmpParams) -> None:
        """Where the line of the stage ``params`` meets the curves of the grid
        voltages, each with its label."""
        _draw(self._isect_item, [(point["ua"], point["ia"]) for point in points])
        for point in points:
            self._crossing_labels.append(self._put_a_label(
                point, self._marker_text(point, self._name_of_the_curve(point, params)),
                COLOR_LOAD_LINE, (0.5, 1.3)))
        self._labels.extend(self._crossing_labels)
        self.go_with_the_curves()

    def _mark_the_kink(self, point: Optional[Dict]) -> None:
        """Where the other tube of a pair cuts off, A->AB (a joint line only;
        None = pure class A or display)."""
        _draw(self._kink_item, [(point["ua"], point["ia"])] if point else [])
        if point:
            self._labels.append(self._put_a_label(
                point, t("plot.Wl_kink"), COLOR_PP_COMPOSITE, (0, 1.2)))

    def _put_a_label(self, point: Dict, text: str, color: str, anchor: Tuple[float, float]) -> pg.TextItem:
        label = pg.TextItem(text, color=color, anchor=anchor)
        label.setFont(isect_label_font())
        label.setPos(point["ua"], point["ia"])
        self._plot.addItem(label)
        return label

    def _name_of_the_curve(self, point: Dict, params: AmpParams) -> Optional[float]:
        """What the plot calls the curve met at a crossing: a tester reads a
        grid set to -8 V as -8.06, and the crossing on the curve "-8" was
        "-8.1V"."""
        if self._renderer is None:
            return None
        return self._renderer.name_on_2d(params.series_id or 0, point.get(KEY_GRID_CATHODE, point["ug1"]))

    @staticmethod
    def _marker_text(point: Dict, curve: Optional[float] = None) -> str:
        """Label of a working-line marker: the drive voltage and, for a
        stage tied to transformer windings, the voltages the tube itself
        sees there — grid to cathode when the cathode moves, screen to
        cathode when the screen does. ``curve`` - the name of the curve met
        there: a grid voltage, instead of the reading of it."""
        drive = point["ug1"]
        ugk = point.get(KEY_GRID_CATHODE)
        moved = ugk is not None and abs(ugk - drive) >= _MARKER_SHIFT_MIN_V
        named = None if curve is None else curve_end_label(curve) + "V"
        lines = [format_label("ug1_short", drive) if moved or named is None else named]
        if moved:
            lines.append(format_label("stage_ugk", ugk) if named is None
                         else format_label("stage_ugk_of", grid=named))
        ug2k = point.get(KEY_SCREEN_CATHODE)
        if ug2k is not None:
            lines.append(format_label("stage_ug2k", ug2k))
        return "\n".join(lines)

    @staticmethod
    def _q_for_marker(view: WorkingLineView) -> Optional[Tuple[float, float]]:
        if view.q_ua is not None and view.q_ia is not None:
            return view.q_ua, view.q_ia
        hd = view.hd or {}
        if hd.get("ua_0") is not None and hd.get("ia_0") is not None:
            return hd["ua_0"], hd["ia_0"]
        # Method-independent geometry: the Q cross stays alive with a
        # failed HD on the resistive circuit (xfmr/PP get it from DC-Q).
        geo = view.swing_geometry or {}
        if geo.get("ua_0") is not None and geo.get("ia_0") is not None:
            return geo["ua_0"], geo["ia_0"]
        return None

    def _info_text(self, view: WorkingLineView) -> str:
        """Info line: every number carries its method label."""
        if view.error in NO_LINE_KEYS:
            return t(NO_LINE_KEYS[view.error], **view.error_params)
        ll = view.load_line
        parts: List[str] = []
        if ll is not None:
            windings = view.windings
            parts.append(_stage_text(ll, windings))
            if windings and (windings["load_tube_kohm"]
                             != windings["load_anode_kohm"]):
                # The line is drawn in the tube's own coordinates: with
                # a cathode winding its load is larger than the one the
                # transformer is specified with — name both.
                parts.append(t(
                    "amp.windings_load_line",
                    tube=f"{windings['load_tube_kohm']:.2f}",
                    anode=f"{windings['load_anode_kohm']:.2f}"))
        # Line-source visibility: the joint solve of the pair (on the
        # model or on the measured curves) vs the constructed straight
        # segments — the user must see which of them is drawn.
        if view.circuit == CIRCUIT_PP:
            parts.append(t(PP_LINE_KEYS[view.pp_line_source]))
        # Iq/Ua_q directly in the info line: it moves with the fields,
        # before any analysis.
        q = self._q_for_marker(view)
        if q is not None:
            parts.append(t("plot.Wl_q", ua=f"{q[0]:.0f}", ia=f"{q[1]:.1f}"))
        method = t(METHOD_AND_SOURCE_KEYS.get(view.method_used,
                                    METHOD_AND_SOURCE_KEYS[HD_METHOD_5POINT]))
        hd = view.hd
        if hd is not None:
            hd3 = hd.get("hd3")
            if figures_not_to_trust(hd):
                # (the panel says why)
                parts.append(warned(t("plot.Wl_not_to_trust")))
            parts.append(
                t("plot.Wl_hd_line",
                  thd=f"{hd.get('thd', 0.0):.2f}",
                  hd2_only=hd2_alone_mark(hd, t),
                  hd2=f"{hd.get('hd2', 0.0):.2f}",
                  # a third harmonic the method did not read is no zero —
                  # a dash, without the unit of a figure
                  hd3=NO_VALUE if hd3 is None else f"{hd3:.2f}%",
                  method=method))
            pout = hd.get("pout_mw")
            if pout:
                parts.append(t("plot.Wl_pout", pout=significant(pout / MW_PER_W)))
        elif view.hd_error:
            parts.append(t("plot.Wl_hd_error",
                           reason=t(f"plot.Wl_no_hd_{view.hd_error}"), method=method))
        if view.note == VIEW_NOTE_FIXED_UG2:
            parts.append(t("plot.Wl_note_fixed_ug2"))
        return _INFO_SEPARATOR.join(parts)

    def _set_info(self, text: str) -> None:
        if self._info_label is None:
            return
        self._info_label.setText(text)
        self._info_label.setVisible(bool(text))

    def _feed_legacy(self, view: Optional[WorkingLineView]) -> None:
        """Compatibility: the curves tab and other tabs Q markers
        read renderer._load_line_intersections/_load_line_analysis.

        analysis = hd + swing_geometry: THD/HD numbers stay
        method-specific (from hd), while the WORKING-POINT geometry
        (Q + swing points) comes from swing_geometry when present —
        geometry keys are display semantics (per-tube for PP), whereas
        e.g. the PP hd dict carries the COMPOSITE ia_0 (~0 for a
        matched pair), which printed "Q: Ia=0.0 mA" in the PDF report.
        The geometry is drawn ALWAYS (Chebyshev/DFT and hd=None alike).
        After the feed, Q/swing markers on heatmaps and Transfer are
        redrawn right here — without this call the markers would not
        appear on enable and would go stale on disable.
        """
        if self._renderer is None:
            return
        if view is None:
            self._renderer._load_line_intersections = []
            self._renderer._load_line_analysis = None
            self._renderer._pp_composite = []
            self._renderer._pp_bias = 0.0
            self._renderer.draw_qpoint_all()
            return
        self._renderer._load_line_intersections = list(view.intersections)
        # PP composite: an empty list for non-PP circuits resets the
        # curve (switching PP->SE must not leave a tail on Transfer).
        self._renderer._pp_composite = list(view.pp_composite)
        self._renderer._pp_bias = view.pp_bias
        geo = dict(view.swing_geometry) if view.swing_geometry else {}
        hd = dict(view.hd) if view.hd else {}
        analysis = {**hd, **geo} if (geo or hd) else None
        q = self._q_for_marker(view)
        if analysis is not None and q is not None:
            analysis.setdefault("ua_0", q[0])
            analysis.setdefault("ia_0", q[1])
        if analysis is not None:
            # Engine-resolved method — the same single source the info
            # line shows; the PDF distortion block prints it (method
            # visibility: the 5-point dict carries no "method" of its
            # own and auto-routing means the numbers are NOT 5-point).
            analysis["method"] = view.method_used
        self._renderer._load_line_analysis = analysis
        self._renderer.draw_qpoint_all()
