"""``PlotManager`` — the plots of the measured data in the window: the series on
them, the lists over them and the drawing."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from enum import IntEnum
from typing import (
    TYPE_CHECKING, Callable, Collection, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple, Type,
)

from PySide6.QtCore import QTimer

from app.plot_lists import (
    TRANSFER_VIEW_ALL,
    TRANSFER_VIEW_CUSTOM,
    TRANSFER_VIEW_DATASHEET,
    TRANSFER_VIEW_LOADLINE,
    PlotLists,
)
from app.plot_series import SeriesOnThePlots
from app.plotting.curve_families import NominalSlope
from app.plotting.in_turn import DrawingsInTurn
from app.plotting.line_plot import SeriesShown
from app.plotting.legend import LEGEND_MODE_KEYS
from app.plotting.overlays import PlaceLimits, ScreenLimit, TubeLimits
from app.ra_sweep_dialog import show_ra_sweep
from app.series_choice import SCAN_SERIES
from app.widget_factory import LEFT_ALONE_MS
from i18n_setup import t
from lm19.curve_data import CURVE_GM, CURVE_UA, CURVE_UG2
from lm19.label_formats import PARTS_SEPARATOR
from lm19.plot_look import PRESET_PRINT_BW, LookPreset, PlotLook, look_preset
from lm19.plot_style import SERIES_MARKER_SIZE
from lm19.quality import nominal_of
from lm19.tube_params import tube_of_reference_model

if TYPE_CHECKING:
    from PySide6.QtWidgets import QWidget

    from app.plotting import PlotRenderer
    from lm19.amp_engine import AmpParams
    from lm19.analysis import MeasuredSrk
    from lm19.config import LampConfig

# ── module local constants ──
# The limits that are places on the 2D plot: the box of each, the control that
# holds it, what a card calls it.
_PLACES = (("pa_max_cb", "pa_max_input", "pa_max"), ("ua_max_cb", "ua_max_input", "ua_max_limit"),
           ("ia_max_limit_cb", "ia_max_limit_input", "ia_max_limit"))

__all__ = ["TRANSFER_VIEW_ALL", "TRANSFER_VIEW_CUSTOM", "TRANSFER_VIEW_DATASHEET",
           "TRANSFER_VIEW_LOADLINE", "PlotManager", "PlotTab"]


class PlotTab(IntEnum):
    """The plots of the window, by the turn of their tabs."""
    ON_2D = 0
    TRANSFER = 1
    CONTOUR = 2
    GM_RP = 3
    PA_MAP = 4
    CURVES = 5


class _Of:
    """A name of a part of the manager, offered by the manager under the name the
    rest of the program knows it by: read, called and set through it."""

    def __init__(self, part: str, name: str) -> None:
        self._part, self._name = part, name

    def __get__(self, manager: Optional["PlotManager"], _owner: Type) -> object:
        return self if manager is None else getattr(getattr(manager, self._part), self._name)

    def __set__(self, manager: "PlotManager", value: object) -> None:
        setattr(getattr(manager, self._part), self._name, value)


class PlotManager:
    """What is on the plots of the window, and how it is drawn.

    ``series`` holds the points and what is known of them, ``lists`` — what
    the lists over the plots choose of them, ``renderer`` draws. How the user
    has asked for the plots is read off the other controls of the window
    through the ``w`` dict passed at construction time.
    """

    # What the window and its tools know the series by ...
    points = _Of("series", "points")
    series_labels = _Of("series", "labels")
    series_colors = _Of("series", "colors")
    series_ug2_track = _Of("series", "ug2_track")
    series_meta = _Of("series", "meta")
    series_models = _Of("series", "models")
    series_grids = _Of("series", "grids")
    series_model_parents = _Of("series", "model_parents")
    scan_tube_type = _Of("series", "scan_tube_type")
    scan_mode = _Of("series", "scan_mode")
    scan_grid_steps = _Of("series", "scan_grid_steps")
    take_the_run = _Of("series", "take_the_run")
    # ... what they ask of them ...
    series_list = _Of("series", "listed")
    series_sources = _Of("series", "sources")
    series_name = _Of("series", "name")
    series_topology = _Of("series", "topology")
    series_lamp_id = _Of("series", "lamp_id")
    series_tube_type = _Of("series", "tube_type")
    measured_series = _Of("series", "measured")
    allocate_series_id = _Of("series", "free_id")
    # ... and of the lists. (The controls of the window and the renderer are
    # one for them and for the manager.)
    w = _Of("lists", "widgets")
    renderer = _Of("lists", "renderer")
    refresh_lamp_combos = _Of("lists", "refresh_lamps")
    refresh_ug2_combos = _Of("lists", "refresh_screens")
    chosen_ug2_level = _Of("lists", "chosen_level")
    ug2_calc_level = _Of("lists", "calc_level")

    def __init__(self, plot_renderer: "PlotRenderer", widgets: Dict) -> None:
        self.series = SeriesOnThePlots(self._is_armed_to_follow)
        self.lists = PlotLists(widgets, self.series, plot_renderer, self._catalogue_ug2)
        # Whether the lamp of the selector is a triode.
        self.is_triode = False
        # The live-layer controller re-adds its items after a full
        # re-render (plot.clear() removes them).
        self.working_line_reattach: Optional[Callable[[], None]] = None
        # Whether a scan is under way: its points are those of its curves so
        # far (set by the window).
        self.a_scan_goes_on: Callable[[], bool] = lambda: False
        # Set by the window: the catalogue entry of the tube a series was
        # measured on, when it is another tube than the one picked for the
        # next run (None otherwise).
        self.lamp_of_data: Optional[Callable[[int], Optional["LampConfig"]]] = None
        # sid -> the S/R/K measured on the tube of that series: they stand
        # beside those of the stage computed on it (set by the window)
        self.srk_of_series: Optional[Callable[[int], List["MeasuredSrk"]]] = None

        self.legend_hidden = False
        self.current_curve_points: List[Dict] = []
        self.labeled_ug1: Set[float] = set()
        # The one series the line plots show while a report of it takes
        # their pictures (``only_series``); None — the plots show what the
        # Lamps filter leaves.
        self._only_series: Optional[int] = None
        # The series each plot of lines was last drawn without.
        self._left_out: Dict[PlotTab, Set[int]] = {}
        # The slices the Transfer plot was last drawn with; None — with all.
        self._slices_drawn: Optional[List[float]] = None
        # ... and since its filter was last applied: it shows every slice of it.
        self._transfer_drawn_anew = False
        # Where the supply stood when that plot was drawn.
        self._supply_drawn: Optional[Tuple[float, bool]] = None
        self._supply_settles: Optional[QTimer] = None   # (made with its first change)
        self._in_turn = DrawingsInTurn(self._plot_in_sight, self._apply_the_filters)
        # The preset the plots are drawn with for a report just now;
        # None — they are drawn as the user set them.
        self._drawn_for_print: Optional[LookPreset] = None

    # ------------------------------------------------------------------
    # The series
    # ------------------------------------------------------------------

    def _is_armed_to_follow(self) -> bool:
        """The window is set up for a run whose screen follows the anode, or for
        a tube without one."""
        track = self.w.get("ug2_track_radio")
        return self.is_triode or (track is not None and track.isChecked())

    def set_triode(self, is_triode: bool) -> None:
        """Whether the lamp of the selector is a triode."""
        self.is_triode = is_triode
        self.renderer.invalidate_cache()

    def invalidate_cache(self) -> None:
        """Clear renderer grouping caches (call when points change)."""
        self.renderer.invalidate_cache()

    def scan_points(self) -> List[Dict]:
        """The points of the current scan — without the overlays and the
        model series that share the plot with it."""
        return self.series.points_of(SCAN_SERIES)

    def set_scan_ug2_track(self, is_track: bool) -> None:
        """Record whether the current scan (sid 0) sweeps Ug2 along Ua.

        The flag belongs to the data, not to the scan-setup radio: once a
        scan is on the plot the user is free to arm the next run in the
        other Ug2 mode, and the drawn curves must keep the grouping they
        were measured with.  Without the record, re-arming "Ug2 sweep"
        after a triode-connected scan regroups it by (Ug1, Ug2) — where
        Ug2 = Ua + offset is unique per point — so every curve falls
        apart into isolated symbols on the next full re-render.
        """
        self.series.ug2_track[SCAN_SERIES] = bool(is_track)
        self.renderer.invalidate_cache()

    def replace_overlay_series(
        self,
        overlay_points: List[Dict],
        series_labels: Dict[int, str],
        series_colors: Dict[int, str],
        series_ug2_track: Optional[Dict[int, bool]] = None,
        series_meta: Optional[Dict[int, Dict]] = None,
    ) -> None:
        """Swap every overlay series (sid != 0) for a new set
        (:meth:`SeriesOnThePlots.replace_those_beside_the_scan`)."""
        self.series.replace_those_beside_the_scan(
            overlay_points, series_labels, series_colors, series_ug2_track, series_meta)

    def drop_models_of(self, parents: Iterable[int]) -> Set[int]:
        """Remove the models fitted to the series ``parents`` with all
        they put on the plot: the data they describe is going away, and
        a model left behind would be taken for a model of whatever comes
        in its place. Returns the series removed."""
        gone = self.series.models_of(parents)
        if gone:
            self.series.drop(gone)
            self.renderer.remove_series_items(gone)
        return gone

    def report_series(self) -> Optional[int]:
        """The ONE series a measurement report is about: the series of
        calculation, a model standing for the series it was fitted to;
        without a choice — the current scan, else the first measured
        series. ``None`` — there is no measured series."""
        measured = self.series.measured()
        if not measured:
            return None
        chosen = self.lists.calc_series()
        chosen = self.series.model_parents.get(chosen, chosen)
        return chosen if chosen in measured else measured[0]

    def calc_series_id(self) -> int:
        """The series the maps and the limits are drawn for (the
        current scan when none is chosen)."""
        return self.lists.calc_series() or SCAN_SERIES

    # ------------------------------------------------------------------
    # The tube of the data: its limits, its catalogue values
    # ------------------------------------------------------------------

    def _tube_of_the_data(self, sid: Optional[int] = None) -> Optional["LampConfig"]:
        """The card of the tube whose data are shown - or of the one the series
        ``sid`` was measured on -, when it is another tube than the one picked
        for the next run."""
        if self.lamp_of_data is None:
            return None
        return self.lamp_of_data(self.calc_series_id() if sid is None else sid)

    def _limit(self, widget_key: str, field: str, sid: Optional[int] = None) -> float:
        """A limit drawn on the plots: that of the tube whose data are
        shown (of the series ``sid``) when it is another tube than the one
        picked for the next run, else the value of the limit control — which
        stays the limit of the tube about to be scanned. A limit the card of
        that other tube does not have is zero: nothing is drawn."""
        lamp = self._tube_of_the_data(sid)
        if lamp is None:
            return self.w[widget_key].value()
        return float(getattr(lamp, field, None) or 0.0)

    def _limit_asked(self, box_key: str, widget_key: str, field: str, sid: Optional[int] = None) -> Optional[float]:
        """The same of a limit that has a box to be drawn by; ``None`` — it is
        not ticked."""
        return self._limit(widget_key, field, sid) if self.w[box_key].isChecked() else None

    def _chosen_tube(self) -> str:
        """The tube picked for the next run, whose limits the controls hold."""
        return getattr(self.w.get("nominal_lamp"), "tube_type", "")

    def _whose_card(self, sid: Optional[int]) -> str:
        """The tube the limits and the slope drawn for a series are of; "" - it was
        measured on one there is no card of: they are those of the window, and of no
        tube on the plot. (Named by the tube chosen, 12 W of an EL84 stood over a
        6V6.) ``None`` - what the window holds; the scan before its first run is of
        that tube, too."""
        another, chosen = self._tube_of_the_data(sid), self._chosen_tube()
        if another is not None:
            return another.tube_type
        own = chosen if sid is None else self.series.tube_type(sid)
        return chosen if own == chosen or (sid == SCAN_SERIES and not own) else ""

    def _tube_of_limits(self) -> Optional[str]:
        """The tube the drawn limits belong to, when it is not the one
        the limit controls stand for (None otherwise)."""
        lamp = self._tube_of_the_data()
        return lamp.tube_type if lamp is not None else None

    def _catalogue_ug2(self) -> float:
        """The screen voltage of the catalogue point of the tube whose
        data are shown (by the same rule as the limits); zero when no
        tube is known or its card names none."""
        lamp = self._tube_of_the_data() or self.w.get("nominal_lamp")
        return float(getattr(lamp, "ug2", 0.0) or 0.0)

    def _nominal_s(self, sid: Optional[int] = None) -> Optional[float]:
        """The nominal slope drawn as a reference: the catalogue value of the tube
        whose data are shown (of the series ``sid``; by the same rule as the limits)
        for the connection those data were taken in. A pentode wired as a triode has
        another slope than its pentode card says: the line is drawn at the value the
        card gives for that connection, and not at all where it gives none."""
        lamp = self._tube_of_the_data(sid) or self.w.get("nominal_lamp")
        if lamp is None:
            return self.w.get("nominal_s")
        nominal = nominal_of(lamp, self.series.topology(self.calc_series_id() if sid is None else sid))
        slope = getattr(nominal, "s", 0.0) if nominal is not None else 0.0
        return slope if slope > 0 else None

    def _nominal_slopes(self) -> List[NominalSlope]:
        """Those of every tube on the plots, each for the connection it was measured
        in. Named by the tube, and by the connection where it was measured in two:
        11 mA/V of an EL84 over the curves of an ECC82 were taken for a slope that
        one should have, and so they are over its own with the screen on the anode -
        whether the card gives a slope for that connection or not."""
        series_of: Dict[Tuple[str, str], Set[int]] = {}
        for sid in self.series.ids():
            series_of.setdefault((self._whose_card(sid), self.series.topology(sid)), set()).add(sid)
        connections = Counter(tube for tube, _mode in series_of)
        slopes = {of: self._nominal_s(min(series)) for of, series in series_of.items()}
        return [NominalSlope(slope, frozenset(series_of[tube, mode]), PARTS_SEPARATOR.join(filter(None, (
                    tube if set(connections) != {self._chosen_tube()} else "",
                    t(LEGEND_MODE_KEYS[mode]) if connections[tube] > 1 else ""))))
                for (tube, mode), slope in slopes.items() if slope is not None]

    # ------------------------------------------------------------------
    # What the lists leave of the points
    # ------------------------------------------------------------------

    def points_in_sight(self) -> List[Dict]:
        """Those of the shown points whose curves are seen: of the screen
        levels ticked, where the tube stood at levels."""
        following = self.series.following()
        return [p for p in self.shown_points()
                if p.get("series_id", SCAN_SERIES) in following
                or self.renderer.keeps_screen(p.get("ug2", 0.0))]

    def shown_points(self) -> List[Dict]:
        """The points of the series the Lamps filter leaves on the line
        plots."""
        return self._get_display_points()

    def _get_display_points(self, also: Optional[Collection[int]] = None) -> List[Dict]:
        """Filter points by lamp_display for line plots; those of the series of
        *also* are let through.

        Ug2 filtering is handled via visibility toggle on existing plot
        items, not by re-filtering point data.
        """
        if self._only_series is not None:
            # a report of one series takes its pictures: the plots show
            # that series and nothing else, whatever the Lamps filter says
            return self.series.points_of(self._only_series)
        return self.lists.shown_points(also)

    def select_ug2_calc(self, points: List[Dict]) -> float:
        """The level of the calculations as ``filter_ug2_slice`` asks for it: 0 -
        there is none."""
        return self.lists.calc_level() or 0.0

    # ------------------------------------------------------------------
    # A choice in a list
    # ------------------------------------------------------------------

    def on_display_filter_changed(self) -> None:
        """Called when lamp_display selection changes.

        Instant visibility toggle on existing plot items — no re-render, but
        of a plot that was drawn without a lamp ticked now: there is nothing of
        it there to show.
        """
        lamp = self.w.get("lamp_display_combo")
        if lamp is None:
            return
        ticked = set(lamp.checked_values())
        without = [tab for tab, left_out in self._left_out.items() if left_out & ticked]
        if without:
            self._draw(*without)
        else:
            self.renderer.set_sid_visibility(ticked)

    def on_ug2_display_changed(self) -> None:
        """Called when ug2_display_combo checkboxes toggle.

        2D + Transfer + Curves: instant visibility toggle, no recomputation.
        """
        self._apply_ug2_visibility()

    def on_calc_series_changed(self) -> None:
        """Called when lamp_calc_combo changes.

        The maps are of that series, and so are the limits and the nominal
        slope of its tube, which stand on the other plots as well.
        """
        self.lists.calc_series_chosen()
        self.render_2d_only()
        self.render_slice_plots()

    def on_ug2_calc_changed(self) -> None:
        """Called when ug2_calc_combo changes.

        Re-renders 2D/load-line and all Ug2-calc dependent plots so load-line
        intersections and analysis are recalculated for the selected Ug2.
        """
        self.lists.level_chosen()
        if self.points:
            self.render_all()

    def on_transfer_view_changed(self) -> None:
        """View preset combo changed → re-check Ua set + visibility."""
        self.lists.apply_the_view()
        self._apply_ua_visibility()

    def on_ua_display_changed(self) -> None:
        """User toggled a Ua checkbox → the view becomes Custom + visibility."""
        self.lists.anode_chosen()
        self._apply_ua_visibility()

    # ------------------------------------------------------------------
    # The filters of the line plots
    # ------------------------------------------------------------------

    def _apply_the_filters(self) -> None:
        """A drawing shows every curve: leave in sight those the lists leave
        ticked. (The anode voltages of the Transfer plot when it was drawn: in the
        middle of a scan its list has slices that plot will have at the end.)"""
        self._apply_lamp_visibility()
        self._apply_ug2_visibility()
        if self._transfer_drawn_anew:
            self._transfer_drawn_anew = False
            self._apply_ua_visibility()

    def _apply_lamp_visibility(self) -> None:
        """Toggle 2D/Transfer/Curves items visibility based on the Lamps
        filter; while a report takes the pictures of one series, that one is
        shown whatever the filter says."""
        shown = ([self._only_series] if self._only_series is not None
                 else self.lists.ticked_lamps())
        if shown is not None:
            self.renderer.set_sid_visibility(set(shown))

    def _apply_ug2_visibility(self) -> None:
        """Toggle 2D/Transfer/Curves items visibility based on ug2_display_combo.
        The levels are those of the data on the plots, whatever tube is
        chosen for the next run."""
        combo = self.w.get("ug2_display_combo")
        if combo is not None and combo.all_values():
            self.renderer.set_ug2_visibility(
                combo.checked_values(), self.renderer.ug2_cluster_thr)

    def _apply_ua_visibility(self) -> None:
        """Leave the ticked slices on the Transfer plot. One ticked since it was
        drawn is not there to show: the plot is drawn anew."""
        ticked = self.lists.ticked_anodes()
        if ticked is None or self._in_turn.waits(PlotTab.TRANSFER):
            return
        if self._slices_drawn is not None and set(ticked).difference(self._slices_drawn):
            self._render_transfer(self._get_display_points())
        self.renderer.set_transfer_ua_visibility(ticked, self.renderer.ua_cluster_thr)
        self._transfer_drawn_anew = False       # (nor is it at the next curve of a scan)

    # ------------------------------------------------------------------
    # The drawings: all the plots, or those a change reaches
    # ------------------------------------------------------------------

    def _render_nothing(self) -> None:
        """Empty every plot: with no points left, whatever one of them
        still shows belongs to data that are gone. The limits of the 2D
        plot stay on it."""
        self._in_turn.forget()
        self.renderer.clear()
        limits = (self.w.get(box) for box, _control, _of_the_card in _PLACES)
        if any(box is not None and box.isChecked() for box in limits):
            self._render_2d([])

    def _sync_track_sids(self) -> None:
        """Push the series of no screen level into renderer for methods that
        read them."""
        self.renderer.track_sids = self.series.following()

    def render_all(self) -> None:
        if self.points:
            self._draw(*PlotTab)
        else:
            self._render_nothing()
        self._update_amplifier_tab()

    def _draw(self, *tabs: PlotTab) -> None:
        """Draw these plots anew: the one in sight now, each of the others in
        its turn. (It takes the points as they are then - and those of a lamp
        unticked since: hidden like on the plot in sight, it is there when it is
        ticked again.)"""
        self._sync_track_sids()
        asked_for, calculated = self.lists.ticked_lamps(), self.lists.calc_points

        def shown() -> List[Dict]:
            return self._get_display_points(also=asked_for)

        drawings: Dict[PlotTab, Callable[[], None]] = {
            PlotTab.ON_2D: lambda: self._render_2d(shown()),
            PlotTab.TRANSFER: lambda: self._render_transfer(shown()),
            PlotTab.CONTOUR: lambda: self._render_contour(calculated()),
            PlotTab.GM_RP: lambda: self._render_gm_rp(calculated()),
            PlotTab.PA_MAP: lambda: self._render_pa_map(calculated()),
            PlotTab.CURVES: lambda: self._render_curves(shown())}
        self._in_turn.draw({tab: drawings[tab] for tab in tabs}, window=self.w.get("plot_tabs"))

    def _plot_in_sight(self) -> Optional[PlotTab]:
        """The plot of the tab that is open, that of a scan with none open;
        ``None`` - there is no window on the screen."""
        tabs = self.w.get("plot_tabs")
        if tabs is None or not tabs.window().isVisible():
            return None
        turn = tabs.currentIndex()
        return PlotTab(turn) if 0 <= turn < len(PlotTab) else PlotTab.ON_2D

    def on_plot_tab_changed(self, _turn: int) -> None:
        """Somebody turns to another plot: it may still wait to be drawn."""
        self._in_turn.look_at(self._plot_in_sight())

    def render_2d_only(self) -> None:
        """Re-render only the 2D Ia(Ua) plot."""
        if self.points:
            self._draw(PlotTab.ON_2D)
        else:
            self._render_nothing()

    def render_2d_and_pa(self) -> None:
        """Re-render 2D plot and Pa map (Pa max affects both)."""
        if self.points:
            self._draw(PlotTab.ON_2D, PlotTab.PA_MAP)
        else:
            self._render_nothing()

    def render_line_plots(self) -> None:
        """Re-render the plots of lines — 2D, Transfer, Curves: what
        tells the tubes on them apart was changed."""
        if self.points:
            self._draw(PlotTab.ON_2D, PlotTab.TRANSFER, PlotTab.CURVES)

    def render_slice_plots(self) -> None:
        """Re-render plots that depend on Ug2 calc: contour, Gm/Rp, Pa map, curves."""
        if self.points:
            self._draw(PlotTab.CONTOUR, PlotTab.GM_RP, PlotTab.PA_MAP, PlotTab.CURVES)

    def render_curves_only(self) -> None:
        """Re-render only the Curves tab (called when Y/X combo changes)."""
        if self.points:
            self._draw(PlotTab.CURVES)

    def on_supply_changed(self, *_volts: object) -> None:
        """The stage has been put on another supply, by a figure being typed or
        step by step: what is drawn by it waits until nobody touches it."""
        if self._supply_settles is None:
            self._supply_settles = QTimer(self.w.get("plot_tabs"))
            self._supply_settles.setSingleShot(True)
            self._supply_settles.setInterval(LEFT_ALONE_MS)
            self._supply_settles.timeout.connect(self._follow_the_supply)
        self._supply_settles.start()

    def _follow_the_supply(self) -> None:
        """One view of the Transfer plot is of the slices around the supply, the
        nearest is marked on it in any, and the curves along the screen voltage
        are taken at the anode voltage nearest to it."""
        if not self.points or self.lists.supply_among_the_anodes() == self._supply_drawn:
            return
        self.lists.apply_the_view()
        self._draw(PlotTab.TRANSFER, *([PlotTab.CURVES] if self._over_the_curves() == CURVE_UG2 else []))

    # ------------------------------------------------------------------
    # For a report
    # ------------------------------------------------------------------

    def _draw_the_lines_at_once(self) -> None:
        """For its pictures: nothing of them may wait for its turn."""
        if not self.points:
            return
        self._sync_track_sids()
        points = self._get_display_points()
        self._render_2d(points)
        self._render_transfer(points)
        self._render_curves(points)
        self._apply_the_filters()

    @contextmanager
    def print_look(self) -> Iterator[None]:
        """The line plots drawn for a black-and-white printer while a
        report takes their pictures, and as the user set them after —
        also when the taking fails. Only what a print needs is changed:
        the tubes in greys, the Ug2 colour scale without its light end,
        a marker shape per tube, lines and markers not smaller than
        those of the print; labels, grid, legend and text size stay as
        the user set them."""
        preset = look_preset(PRESET_PRINT_BW)
        shown = self.renderer.look
        self._drawn_for_print = preset
        try:
            self.renderer.apply_look(preset.for_print(shown))
            self._draw_the_lines_at_once()
            yield
        finally:
            self._drawn_for_print = None
            self.renderer.apply_look(shown)
            self.render_line_plots()

    @contextmanager
    def only_series(self, sid: int) -> Iterator[None]:
        """The line plots showing the series ``sid`` alone, on axes it is
        seen on, while a report of it takes their pictures, and as they were
        after — also when the taking fails."""
        self._only_series = sid
        try:
            with self.renderer.axes_for_one(self._get_display_points()):
                self._draw_the_lines_at_once()
                yield
        finally:
            self._only_series = None
            self.render_line_plots()

    # ------------------------------------------------------------------
    # How the user has asked for the plots of lines
    # ------------------------------------------------------------------

    def _plot_look(self) -> PlotLook:
        """The look the "View" window reads (the look the program
        starts with where there is no window)."""
        dialog = self.w.get("plot_style_dialog")
        return dialog.look() if dialog is not None else PlotLook()

    def apply_look(self) -> None:
        """Hand the look the user chose to the renderer and redraw the
        plots it is for."""
        self.renderer.apply_look(self._plot_look())
        self.render_line_plots()

    def _overlay_style(self) -> int:
        """The line style the first series shown from Compare takes
        (the "Overlay" list); the first of the styles where there is no
        list to ask."""
        combo = self.w.get("overlay_pen_style")
        return int(combo.currentIndex()) if combo is not None else 0

    def _line_width(self) -> float:
        """The width of the curves: the one the user set — and not
        less than that of the print the plots are drawn for."""
        width = self.w["plot_line_width"].value()
        preset = self._drawn_for_print
        return width if preset is None else max(width, preset.line_width)

    def _series_markers_asked(self) -> bool:
        """The user asked for a marker shape per tube (a print always
        has one)."""
        if self._drawn_for_print is not None:
            return self._drawn_for_print.markers
        box = self.w.get("series_markers_cb")
        return bool(box is not None and box.isChecked())

    def _series_marker_size(self) -> int:
        """The size of those markers the user set, in pixels — and not
        less than that of the print the plots are drawn for."""
        spin = self.w.get("series_marker_size")
        size = int(spin.value()) if spin is not None else SERIES_MARKER_SIZE
        preset = self._drawn_for_print
        return size if preset is None else max(size, preset.marker_size)

    def _tube_colors_given(self) -> Optional[Dict[int, str]]:
        """The colours the series brought with them (those of the
        Compare table) — used while the palette of the tubes is the
        standard one they were chosen against."""
        return (self.series.colors
                if self.renderer.look.tubes_follow_their_table() else None)

    def _ug2_families_asked(self) -> bool:
        """The Ug2 mode of the plots is "families" (it is, too, where
        there is no switch to ask)."""
        box = self.w.get("ug2_mode_series")
        return bool(box is None or box.isChecked())

    def _shown_series(self, points: List[Dict], following: Set[int]) -> SeriesShown:
        """What each of the plots of lines is told alike: of the series among
        ``points``, and of how the user has asked for them. ``following`` - those
        without a screen level of their own."""
        return SeriesShown(
            labels=self.series.labels,
            tubes=self.series.tubes_in_a_legend(points),
            modes=self.series.modes(points),
            # (an empty plot says that no lamp is ticked where there are some:
            # a scan under way is not one yet)
            ids=self.series.ids() if points or not self.a_scan_goes_on() else (),
            models=set(self.series.models),
            following=following,
            colors=self._tube_colors_given(),
            families=self._ug2_families_asked(),
            line_width=self._line_width(),
            pen_style=self._overlay_style(),
            markers=self._series_markers_asked(),
            marker_size=self._series_marker_size(),
            grid_steps=self.series.grid_steps(),
            legend_hidden=self.legend_hidden,
        )

    def _screen_limits(self) -> Dict[int, ScreenLimit]:
        """What the screen of each tube on the plots may take, by its series: a
        curve is over the limit of the tube it was measured on, whichever tube
        the calculations are of. A triode is not there - with one picked for the
        next run the control still holds the limit of the tube before it -, nor
        is a tube whose card gives no such limit, nor a model, which has no
        readings; none at all - they are not asked for."""
        limits: Dict[int, ScreenLimit] = {}
        if self.w["pg2_max_cb"].isChecked():
            for sid in filter(self.series.has_screen, self.series.measured()):
                watts = self._limit("pg2_max_input", "pig2_max", sid)
                if watts > 0:
                    another = self._tube_of_the_data(sid)
                    limits[sid] = ScreenLimit(watts, None if another is None else another.tube_type)
        return limits

    def _limits_asked(self) -> TubeLimits:
        """The limits ticked over the 2D plot, of the tube of every series on it."""
        return TubeLimits(places=self._place_limits(), chosen=self._chosen_tube(),
                          screens=self._screen_limits(), fitted_to=self.series.model_parents)

    def _place_limits(self) -> Dict[Optional[int], PlaceLimits]:
        """Those that are places on that plot, by the series. Under ``None`` - of
        what has no curve there for a list to hide: of a scan under way until its
        first one is done, of the tube of the window on an empty plot."""
        if not any(self.w[box].isChecked() for box, _field, _of_the_card in _PLACES):
            return {}
        places: Dict[Optional[int], PlaceLimits] = {sid: self._limits_of(sid) for sid in self.series.ids()}
        if self.a_scan_goes_on() and not self.lists.knows_the_lamp(SCAN_SERIES):
            places.pop(SCAN_SERIES, None)
            return {None: self._limits_of(SCAN_SERIES), **places}
        return places or {None: self._limits_of(None)}

    def _limits_of(self, sid: Optional[int]) -> PlaceLimits:
        return PlaceLimits(self._whose_card(sid), *(
            self._limit_asked(box, control, of_the_card, sid) for box, control, of_the_card in _PLACES))

    # ------------------------------------------------------------------
    # The plots one by one
    # ------------------------------------------------------------------

    def _zone_of_the_run(self) -> Dict[str, object]:
        """The zone the next run will take S/R/K in, and the series it stands over:
        over the data of another tube than the one that run is of, it is a zone of
        nothing shown. That of a scan under way is there from its start on."""
        return {"zone_rect": {bound: self.w["zone_" + bound].value()
                              for bound in ("ua_min", "ua_max", "ug1_min", "ug1_max")},
                "zone_of": [sid for sid in self.series.ids() if self._tube_of_the_data(sid) is None]
                if self.points and not self.a_scan_goes_on() else None}

    def show_the_zone(self) -> None:
        """Its fields say another: its lines go there, and nothing else is
        drawn anew."""
        if self.points:
            self.renderer.draw_zone(**self._zone_of_the_run())

    def _note_who_is_left_out(self, tab: PlotTab, points: List[Dict]) -> None:
        self._left_out[tab] = set(self.series.ids()).difference(self.series.ids(points))

    def _of_runs_that_are_over(self, points: List[Dict]) -> List[Dict]:
        """Without a scan under way: the 2D plot alone is drawn as it goes, the
        others when it is done. (Drawn anew meanwhile, for another supply of the
        stage, another limit, they would show a stump of it until then.) A report
        of that scan has the curves it has taken."""
        if self._only_series is not None or not self.a_scan_goes_on():
            return points
        return [p for p in points if p.get("series_id", SCAN_SERIES) != SCAN_SERIES]

    def _render_2d(self, points: List[Dict]) -> None:
        self._in_turn.forget(PlotTab.ON_2D)
        self._note_who_is_left_out(PlotTab.ON_2D, points)
        self.renderer.render_plot_2d(
            points, self._shown_series(points, self.series.following()), limits=self._limits_asked(),
            models=self.series.models, grids=self.series.grids, **self._zone_of_the_run())
        # The line is owned by WorkingLineController (incremental
        # items; the old full-render path cost 446 ms/tick).
        if self.working_line_reattach is not None:
            self.working_line_reattach()

    def _render_transfer(self, points: List[Dict]) -> None:
        self._in_turn.forget(PlotTab.TRANSFER)
        self._note_who_is_left_out(PlotTab.TRANSFER, points)
        points = self._of_runs_that_are_over(points)
        self._transfer_drawn_anew = True
        self._slices_drawn = self.lists.ticked_anodes()
        self._supply_drawn = self.lists.supply_among_the_anodes()
        self.renderer.render_transfer(
            points, self._shown_series(points, self.series.following(points)), ua_values=self._slices_drawn,
            ua_levels=self.lists.anodes_there_are(), ub_ref=self.lists.supply())

    def _over_the_curves(self) -> str:
        """The voltage the curves of the Curves plot are drawn over."""
        combo = self.w.get("curves_x_combo")
        return combo.currentText() if combo else CURVE_UA

    def _render_curves(self, points: List[Dict]) -> None:
        self._in_turn.forget(PlotTab.CURVES)
        self._note_who_is_left_out(PlotTab.CURVES, points)
        points = self._of_runs_that_are_over(points)
        y_combo = self.w.get("curves_y_combo")
        self.renderer.render_curves(
            points, y_combo.currentText() if y_combo else CURVE_GM, self._over_the_curves(),
            self._shown_series(points, self.series.following(points)), nominal_slopes=self._nominal_slopes(),
            ub_ref=self.lists.supply(), screenless=self.series.screenless(points))

    def _whose_maps(self) -> str:
        """The series the maps are of, by the name its list gives it; "" with
        one measurement on the plots: there is no other to take it for."""
        if len(self.series.measured()) < 2:
            return ""
        return self.series.listed().get(self.calc_series_id(), "")

    def _render_contour(self, points: List[Dict]) -> None:
        self._in_turn.forget(PlotTab.CONTOUR)
        self.renderer.render_contour(
            self._of_runs_that_are_over(points), self.select_ug2_calc, whose=self._whose_maps())

    def _render_gm_rp(self, points: List[Dict]) -> None:
        self._in_turn.forget(PlotTab.GM_RP)
        self.renderer.render_gm_rp(
            self._of_runs_that_are_over(points),
            select_ug2_slice=self.select_ug2_calc,
            nominal_s=self._nominal_s(),
            whose=self._whose_maps(),
        )

    def _render_pa_map(self, points: List[Dict]) -> None:
        self._in_turn.forget(PlotTab.PA_MAP)
        self.renderer.render_pa_map(
            self._of_runs_that_are_over(points),
            select_ug2_slice=self.select_ug2_calc,
            pa_max=self._limit_asked("pa_max_cb", "pa_max_input", "pa_max"),
            limits_of=self._tube_of_limits(),
            whose=self._whose_maps(),
        )

    # ------------------------------------------------------------------
    # Amplifier tab
    # ------------------------------------------------------------------

    def _update_amplifier_tab(self) -> None:
        """Push data to ``AmplifierEngine`` and trigger analysis.

        Data flows through the engine (via ``MainWindow``); signal wiring
        happens in ``AmplifierController.update``.
        """
        engine = self.w.get("amp_engine")
        if engine is None:
            return
        listed = self.series_list()
        engine.set_data(
            self.points,
            # (the current scan carries no label of its own, and a document
            # names it in its own words)
            series_labels={sid: listed.get(sid, own)
                           for sid, own in self.series_labels.items()},
            srk=({} if self.srk_of_series is None else
                 {sid: self.srk_of_series(sid) for sid in self.measured_series()}),
            is_triode=self.is_triode,
            series_models=self.series_models,
            series_model_parents=self.series_model_parents,
            scan_mode=self.scan_mode or None,
            series_tubes={sid: self.series_tube_type(sid) for sid in listed},
            series_grids=self.series.grid_steps(),
        )

        # Populate control panel combos, then trigger analysis
        panel = self.w.get("amp_control_panel")
        if panel is not None:
            # Which series to analyse, and which is the second tube of a
            # pair: every series on the plot, the current scan among them
            # (it carries no label of its own).
            panel.set_series_items(
                listed, current_sid=panel.selected_series_id(),
                contents=engine.series_contents(),
                # (a model of the reference is of its own tube, whatever
                # series it was laid over)
                fitted_to={
                    sid: parent for sid, parent in self.series_model_parents.items()
                    if tube_of_reference_model(self.series_models.get(sid)) is None})

            # Data-source combo — the models that belong to the series
            # being analysed
            panel.set_available_models(
                engine.models_for_series(panel.selected_series_id()))
            self.lists.tell_whether_a_level_counts()

            if self.points:
                # the bias field holds every level the data were taken at
                levels = [p["ug1"] for p in self.points]
                panel.hold_bias_levels(min(levels), max(levels))

            panel.settings_changed.emit()

    def give_the_stage_back_to_the_scan(self) -> None:
        """The scan under way has a curve: a stage that stood on it before,
        and since then on a measurement shown beside it, is of the scan again -
        its limits and its curves with it, not at the end of the scan. The
        curves that follow do not compute it anew: an analysis holds the
        window, and with it the emergency stop, for up to a second or two."""
        panel = self.w.get("amp_control_panel")
        if panel is not None and panel.waits_for_the_scan():
            self._update_amplifier_tab()

    def on_srk_changed(self) -> None:
        """S/R/K have been measured, or the measured ones are gone: the stage
        has those of its tube beside it."""
        if self.points:
            self._update_amplifier_tab()

    # ------------------------------------------------------------------
    # A scan under way
    # ------------------------------------------------------------------

    def render_curve_incremental(self, event: Dict) -> None:
        self._sync_track_sids()
        # (the lists were filled anew with what this curve has added: the scan
        # itself, another screen voltage)
        self._apply_the_filters()
        # Colours and the Ug2 scale of a curve of the scan come from the
        # scan alone, as in the full render: an overlay measured at
        # another screen voltage must not stretch the scale.
        self.labeled_ug1 = self.renderer.render_curve_incremental(
            self.current_curve_points,
            self.scan_points(),
            event,
            ug2_mode_series=self._ug2_families_asked(),
            labeled_ug1=self.labeled_ug1,
            line_width=self.w["plot_line_width"].value(),
            run=self.series.scan_grid_steps,
            screens=self.series.scan_screens,
            limits=self._limits_asked(),
        )

    def update_scan_marker(self) -> None:
        """Rebuild 2D marker CurveData from completed scan points so
        tooltip works on already-measured curves during scanning."""
        self.renderer.read_these_curves(self.renderer.marked_curves(
            self.points, self.series.following(), self.series.labels, self.series.grid_steps()))

    # ------------------------------------------------------------------
    # Legend toggle
    # ------------------------------------------------------------------

    def toggle_legend(self) -> None:
        """One switch for the three plots of lines: their legends are placed and
        written by the same choices."""
        self.legend_hidden = not self.legend_hidden
        self.w["legend_toggle_btn"].setText(
            t('plot.Show_legend') if self.legend_hidden else t('plot.Hide_legend'))
        self.renderer.hide_legends(self.legend_hidden)

    def show_legend(self) -> None:
        """Show the legends again where they were hidden."""
        if self.legend_hidden:
            self.toggle_legend()

    # ------------------------------------------------------------------
    # Clear
    # ------------------------------------------------------------------

    def clear_all(self) -> None:
        """Clear all plot data including imported series."""
        self.series.clear()
        self.current_curve_points = []
        self.labeled_ug1 = set()
        self.renderer.invalidate_cache()
        self.refresh_ug2_combos([])
        self.refresh_lamp_combos()
        # (the limits stay on the empty plot)
        self._render_nothing()
        # the analysis must not go on with what was just removed
        self._update_amplifier_tab()

    def clear_series(self, sids: List[int]) -> None:
        """Remove specific series by their IDs.

        2D: removes items directly (instant), but where it was drawn without the
        one that is left.
        Transfer/Curves: lightweight re-render.
        Heatmaps: untouched (driven by calc combo).
        """
        if not sids:
            return
        # the models fitted to a removed series go with it
        gone = set(sids) | self.series.models_of(sids)
        calc_gone = self.lists.calc_series() in gone
        self.series.drop(gone)
        # 2D: remove items directly (no full re-render)
        self.renderer.remove_series_items(gone)
        self.renderer.invalidate_cache()
        self.lists.refresh_what_is_left()
        # Transfer + Curves: re-render with updated points
        if self.points:
            self._sync_track_sids()
            display_pts = self._get_display_points()
            if self._left_out.get(PlotTab.ON_2D, set()).intersection(self.series.ids(display_pts)):
                self._render_2d(display_pts)
            self._render_transfer(display_pts)
            self._render_curves(display_pts)
            self._apply_the_filters()
        if calc_gone or not self.points:
            # the maps were drawn from the series that is gone
            self.render_all()
        else:
            self._update_amplifier_tab()

    # ------------------------------------------------------------------
    # Ra sweep dialog
    # ------------------------------------------------------------------

    def show_ra_sweep(self, parent: Optional["QWidget"] = None,
                      params: Optional["AmpParams"] = None,
                      plot_loads: Sequence[float] = ()) -> None:
        """The "HD/Pout vs Ra" dialog of the stage of the panel on what is on the
        plots (:func:`app.ra_sweep_dialog.show_ra_sweep`)."""
        show_ra_sweep(parent, self.points, params, self.w.get("app_config"), plot_loads,
                      run=self.series.grid_steps().get((params.series_id if params else None) or SCAN_SERIES))
