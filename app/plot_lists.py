"""The lists over the plots: what the line plots show, and what the maps and the
stage of the amplifier are computed for.

The lamps and the screen levels in sight, the anode voltages of the Transfer
plot with the presets of its view, the lamp and the screen level of the
calculations. A list is filled anew whenever the data change; what the user
has chosen in it stays while the data have it.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Collection, Dict, List, Optional, Tuple

from PySide6.QtCore import QSignalBlocker
from PySide6.QtWidgets import QComboBox

from app.plot_series import SeriesOnThePlots
from app.series_choice import SCAN_SERIES, StandsOnTheScan
from i18n_setup import t
from lm19.analysis import select_analysis_points
from lm19.constants import UG2_ROUND
from lm19.plotting.grids import clustered_levels, level_to_start_with, screen_levels
from lm19.protocol import UA_RESOLUTION_V, UG2_RESOLUTION_V

if TYPE_CHECKING:
    from app.plotting import PlotRenderer

# Transfer view presets (contract vocabulary): production and tests
# import the constants, not literals.
TRANSFER_VIEW_ALL = "all"
TRANSFER_VIEW_DATASHEET = "datasheet"
TRANSFER_VIEW_LOADLINE = "loadline"
TRANSFER_VIEW_CUSTOM = "custom"
TRANSFER_VIEW_MODES = frozenset({
    TRANSFER_VIEW_ALL, TRANSFER_VIEW_DATASHEET,
    TRANSFER_VIEW_LOADLINE, TRANSFER_VIEW_CUSTOM,
})
DATASHEET_UA_SLICES = 5     # datasheet-style Ia(Ug1) shows a few Ua only
LOADLINE_UA_NEIGHBORS = 1   # slices around Ua≈Ub in the load-line preset


def _point_in_series(p: Dict, series_ids: List[int]) -> bool:
    """Check if point belongs to one of the given series."""
    return p.get("series_id", SCAN_SERIES) in series_ids


def filter_by_series(
    points: List[Dict], checked_ids: Optional[List[int]], total_count: int,
) -> List[Dict]:
    """Filter points keeping only those whose series matches *checked_ids*.

    Returns all points unchanged when everything is checked.
    """
    if checked_ids is None or len(checked_ids) >= total_count:
        return points
    return [p for p in points if _point_in_series(p, checked_ids)]


def filter_by_calc_series(
    points: List[Dict], series_id_or_none: Optional[int],
) -> List[Dict]:
    """Filter points for calc heatmaps by selected lamp_calc series.

    series_id_or_none: None → empty (no selection), int → specific series.
    """
    if series_id_or_none is None:
        return []
    return select_analysis_points(points, series_id=series_id_or_none)


def datasheet_ua_slices(nominals: List[float],
                        count: int = DATASHEET_UA_SLICES) -> List[float]:
    """Evenly spaced Ua subset including both endpoints (datasheet preset).

    Index-based spacing (not value-based) so a non-uniform Ua grid still
    yields *count* actually-existing slices.

    A slice at no anode voltage is left out: with nothing on its anode a
    tube draws nothing, and its "curve" is a line along the axis — one of
    the few slices spent on it, and one such line for every screen level
    of a pentode. Most scans start at zero volts. (It stays when it is
    all there is.)
    """
    s = sorted(nominals)
    s = [ua for ua in s if ua >= UA_RESOLUTION_V] or s
    if len(s) <= count:
        return s
    n = len(s)
    idxs = sorted({round(i * (n - 1) / (count - 1)) for i in range(count)})
    return [s[i] for i in idxs]


def loadline_ua_slices(nominals: List[float], ub: float,
                       neighbors: int = LOADLINE_UA_NEIGHBORS) -> List[float]:
    """Nominal nearest to Ub ± *neighbors* slices (load-line preset)."""
    s = sorted(nominals)
    if not s:
        return []
    idx = min(range(len(s)), key=lambda i: abs(s[i] - ub))
    return s[max(0, idx - neighbors):idx + neighbors + 1]


class PlotLists:
    """The lists, by the widgets of the window: any of them may be absent."""

    def __init__(self, widgets: Dict, series: SeriesOnThePlots, renderer: "PlotRenderer",
                 catalogue_ug2: Callable[[], float]) -> None:
        """``catalogue_ug2`` — the screen voltage of the catalogue point of the
        tube whose data are shown."""
        self.widgets = widgets
        self._series = series
        self.renderer = renderer
        self._catalogue_ug2 = catalogue_ug2
        # the list "calculate for": whether it goes back to the scan
        self._calc_of_the_scan = StandsOnTheScan()
        # The screen level the list of calculation levels was last put on by
        # the program itself; None — the level standing there was chosen by
        # somebody (the user, a settings file) and stays while the data have
        # it.
        self._ug2_level_put_here: Optional[str] = None

    def _show(self, *names: str) -> None:
        """Keep selectors visible even for a single source to avoid UI jumps."""
        for name in names:
            widget = self.widgets.get(name)
            if widget is not None:
                widget.setVisible(True)

    # ── the lamps ──

    def refresh_lamps(self, keep_choice: bool = False) -> None:
        """Populate lamp_display and lamp_calc from current data. New data
        come with every tube ticked; ``keep_choice`` - the tubes on the plots
        are those that were there, with more of the scan that is under way or
        with one more beside them: one the user has hidden stays so."""
        sources = self._series.sources()
        display = self.widgets.get("lamp_display_combo")
        if display is not None:
            hidden = set(display.unchecked_values()) if keep_choice else set()
            offered = {source["series_id"]: source["label"] for source in sources}
            display.set_string_items(list(offered.items()), checked_keys=offered.keys() - hidden)
            self._show("lamp_display_combo", "_source_label")

        calc: Optional[QComboBox] = self.widgets.get("lamp_calc_combo")
        if calc is not None:
            listed = [source["series_id"] for source in sources]
            with QSignalBlocker(calc):
                stood_on = self._calc_of_the_scan.series_of(calc.currentData(), listed)
                calc.clear()
                for source in sources:
                    calc.addItem(source["label"], userData=source["series_id"])
                if sources:
                    calc.setCurrentIndex(listed.index(stood_on) if stood_on in listed else 0)
            self._show("lamp_calc_combo", "_calc_lamp_label")

    def refresh_what_is_left(self) -> None:
        """Some of the series are gone. What the user has hidden stays so,
        unless it is all that is left: a plot without a curve would look as if
        there were nothing to show."""
        self.refresh_lamps(keep_choice=True)
        self.refresh_screens(self._series.points, keep_choice=True)
        choices = [self.widgets.get(name) for name in (
            "lamp_display_combo", "ug2_display_combo", "transfer_ua_combo")]
        if any(choice is not None and choice.all_values() and not choice.checked_values()
               for choice in choices):
            self.refresh_lamps()
            self.refresh_screens(self._series.points)

    def ticked_lamps(self) -> Optional[List[int]]:
        """The series ticked in the Lamps filter; ``None`` - there is no
        filter to ask, or nothing in it yet."""
        lamp = self.widgets.get("lamp_display_combo")
        # hidden, not "not visible": the plots are redrawn from other
        # tabs too (the "View" window, a report), and a filter that held
        # only while its tab was shown let the unticked lamps back
        if lamp is None or lamp.isHidden() or not lamp.all_values():
            return None
        return lamp.checked_values()

    def knows_the_lamp(self, series_id: int) -> bool:
        """The series is in the Lamps filter, ticked or not. (A scan under way is
        from its first curve on.)"""
        lamp = self.widgets.get("lamp_display_combo")
        return lamp is not None and series_id in lamp.all_values()

    def shown_points(self, also: Optional[Collection[int]] = None) -> List[Dict]:
        """The points of the series the Lamps filter leaves on the line plots,
        and of those of *also*."""
        ticked = self.ticked_lamps()
        if ticked is None:
            return self._series.points
        return filter_by_series(self._series.points, sorted({*ticked, *(also or ())}),
                                len(self.widgets["lamp_display_combo"].all_values()))

    def calc_series(self) -> Optional[int]:
        """The series of the calculations; ``None`` — none is chosen."""
        combo = self.widgets.get("lamp_calc_combo")
        return combo.currentData() if combo is not None else None

    def calc_points(self) -> List[Dict]:
        """The points the maps are drawn from."""
        if self.widgets.get("lamp_calc_combo") is None:
            return self._series.points
        return filter_by_calc_series(self._series.points, self.calc_series())

    def calc_series_chosen(self) -> None:
        """The user has put the list of the calculations on another series."""
        self._calc_of_the_scan.chosen()
        self.tell_whether_a_level_counts()

    # ── the screen levels ──

    def refresh_screens(self, points: List[Dict], keep_choice: bool = False) -> None:
        """Populate ug2_display and ug2_calc with clustered Ug2 from points.

        Excludes Ug2 values from ug2-tracking series (triode / triode-connected)
        so the combos only show discrete Ug2 setpoints.
        Controls always stay visible; if no discrete Ug2 values exist the
        combos are simply cleared. ``keep_choice`` - what is unticked stays so
        (:meth:`refresh_lamps`).
        """
        # Choke point: every data-change path already calls this refresh,
        # so the Transfer Ua-filter combo is refreshed here too rather
        # than duplicating the call at all 8 call sites.
        self.refresh_anodes(points, keep_choice)
        self.tell_whether_a_level_counts()

        following = self._series.following(points)
        at_levels = [p for p in points if p.get("series_id", SCAN_SERIES) not in following]
        spread = self.renderer.ug2_cluster_thr
        display = self.widgets.get("ug2_display_combo")
        if display is not None:
            # named by their settings, as the levels an analysis is asked
            # for (grids.screen_levels)
            display.set_items(
                clustered_levels((round(p.get("ug2", 0.0), UG2_ROUND) for p in at_levels),
                                 spread, setting_step=UG2_RESOLUTION_V),
                unchecked=display.unchecked_values() if keep_choice and at_levels else (),
                tol=spread)
            self._show("ug2_display_combo", "_ug2_display_label")
        calc = self.widgets.get("ug2_calc_combo")
        if calc is not None:
            # The levels an analysis can be asked at — screen voltages, by
            # the rule the optimizer gets its levels by: the readings of a
            # series without a screen are no level, and asked at their "0"
            # a model of a pentode was a tube cut off (the voltage the user
            # gives such a series stands in the recipe of the stage).
            self._offer_levels(calc, screen_levels(at_levels, spread))
            self._show("ug2_calc_combo", "_ug2_calc_label")

    def _offer_levels(self, calc: QComboBox, levels: List[float]) -> None:
        """The levels of the calculations: the one chosen stays while it is one
        of them. Without one the list stands on the level nearest to the
        catalogue point of the tube whose data these are — not the lowest,
        which the list starts with."""
        with QSignalBlocker(calc):
            chosen = self.chosen_level()
            calc.clear()
            for level in levels:
                calc.addItem(f"{level:g}", userData=level)
            if not levels:
                return
            at = calc.findText(chosen) if chosen else -1
            if at < 0:
                at = levels.index(level_to_start_with(levels, self._catalogue_ug2()))
                self._ug2_level_put_here = calc.itemText(at)
            calc.setCurrentIndex(at)

    def tell_whether_a_level_counts(self) -> None:
        """The list of the screen level of the calculations is alive while the
        maps or the stage are of a tube whose screen stood at levels: beside a
        pentode on the plots it offered its levels for the map of a triode, and
        a choice of one changed nothing."""
        calc = self.widgets.get("ug2_calc_combo")
        if calc is None:
            return
        panel = self.widgets.get("amp_control_panel")
        of_the_stage = panel.selected_series_id() if panel is not None else None
        calculated = {self.calc_series() or SCAN_SERIES, of_the_stage or SCAN_SERIES}
        at_levels = set(self._series.ids()) - self._series.following()
        alive = not self._series.points or bool(calculated & at_levels)
        calc.setEnabled(alive)
        calc.setToolTip(t("tip.Ug2_calc_combo" if alive else "tip.Ug2_calc_none"))

    def chosen_level(self) -> str:
        """The level of the calculations as it is written in its list; none
        for one the program put the list on: that is no choice. (A scan brings
        its screen levels one by one, and the list would stay on the first of
        them.)"""
        combo = self.widgets.get("ug2_calc_combo")
        level = combo.currentText() if combo is not None else ""
        return "" if level == self._ug2_level_put_here else level

    def level_chosen(self) -> None:
        """The level was chosen by somebody: the refresh of the list moves it
        with its signals held."""
        self._ug2_level_put_here = None

    def calc_level(self) -> Optional[float]:
        """The screen level the maps and the stage are computed at, V;
        ``None`` - the data on the plots have none."""
        combo = self.widgets.get("ug2_calc_combo")
        return None if combo is None else combo.currentData()

    # ── the anode voltages of the Transfer plot ──

    def refresh_anodes(self, points: List[Dict], keep_choice: bool = False) -> None:
        """Populate the Transfer Ua-filter combo with clustered Ua nominals,
        then re-apply the active view preset.

        Data refresh REBUILDS the item list all-checked (``set_items``),
        so in Custom mode the manual selection resets to "all" — the same
        semantics as the Ug2 display filter (new data may carry a
        different Ua grid, stale checks would be meaningless) — but for
        ``keep_choice``, as there. Presets other than Custom are
        re-applied on the new grid.
        """
        combo = self.widgets.get("transfer_ua_combo")
        if combo is None:
            return
        combo.set_items(self.anode_levels(points),
                        unchecked=combo.unchecked_values() if keep_choice else (),
                        tol=self.renderer.ua_cluster_thr)
        self.apply_the_view()

    def anode_levels(self, points: List[Dict]) -> List[float]:
        """The anode voltages the Transfer plot is sliced at — the list
        the renderer slices by (``ua_slice_levels``): what the curves of
        each series have in common at each of its screen levels. A
        voltage a single curve was measured at (the end a scan gave it
        short of a limit, a point refined on it alone) is not a slice of
        the family."""
        return self.renderer.ua_slice_levels(points, self._series.following(points))

    def anodes_there_are(self) -> List[float]:
        """The slices of the Transfer plot, ticked or not."""
        combo = self.widgets.get("transfer_ua_combo")
        return combo.all_values() if combo is not None else []

    def ticked_anodes(self) -> Optional[List[float]]:
        """Those of them that are ticked; ``None`` - there is no list to ask, or
        nothing in it yet."""
        return self.widgets["transfer_ua_combo"].checked_values() if self.anodes_there_are() else None

    def supply(self) -> float:
        """Ub reference for the load-line preset and the ≈Ub accent."""
        panel = self.widgets.get("amp_control_panel")
        return 0.0 if panel is None else float(panel.ub_spin.value())

    def supply_among_the_anodes(self) -> Optional[Tuple[float, bool]]:
        """Where the supply stands among the slices of the Transfer plot: the
        nearest of them, and whether it is between the first and the last;
        ``None`` - there are none."""
        levels = self.anodes_there_are()
        if not levels:
            return None
        supply, reach = self.supply(), self.renderer.ua_cluster_thr
        return (min(levels, key=lambda ua: abs(ua - supply)),
                min(levels) - reach <= supply <= max(levels) + reach)

    def _view(self) -> str:
        view = self.widgets.get("transfer_view_combo")
        mode = view.currentData() if view is not None else None
        return mode if mode in TRANSFER_VIEW_MODES else TRANSFER_VIEW_ALL

    def apply_the_view(self) -> None:
        """Set the Ua-combo checked subset from the active view preset.

        Custom is user-managed — checks are left untouched.
        """
        values, mode = self.anodes_there_are(), self._view()
        if not values or mode == TRANSFER_VIEW_CUSTOM:
            return
        if mode == TRANSFER_VIEW_DATASHEET:
            values = datasheet_ua_slices(values)
        elif mode == TRANSFER_VIEW_LOADLINE:
            values = loadline_ua_slices(values, self.supply())
        self.widgets["transfer_ua_combo"].set_checked_values(values)

    def anode_chosen(self) -> None:
        """User toggled a Ua checkbox → the view becomes Custom."""
        view = self.widgets.get("transfer_view_combo")
        if view is None:
            return
        idx = view.findData(TRANSFER_VIEW_CUSTOM)
        if idx >= 0 and view.currentIndex() != idx:
            with QSignalBlocker(view):
                view.setCurrentIndex(idx)
