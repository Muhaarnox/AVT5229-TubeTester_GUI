"""The lists that choose what the line plots show: the tubes and the screen
levels on the 2D, Transfer and Curves plots alike, the anode voltages on
Transfer.

Each list used to show and hide the curves by itself: a tube ticked again
brought back the screen levels another list had hidden, the plots of Transfer
and Curves knew nothing of the tubes, a triode chosen for the next run
switched the list of the screen levels off, and the marker saw no triode
beside a pentode. A curve is in sight while every list leaves it.
"""
from __future__ import annotations

from typing import Callable, Dict, Iterable, Iterator, List, Optional, Set, Tuple
from unittest.mock import MagicMock

import pyqtgraph as pg
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog

from app.main_window import MainWindow
from app.plot_lists import TRANSFER_VIEW_ALL
from app.plot_manager import PlotManager, PlotTab
from app.plotting.legend import LEGEND_MODE_KEYS
from app.plotting.line_filters import LineFilters
from i18n_setup import t
from lm19.config import find_lamp
from lm19.constants import TOPOLOGY_PENTODE, TOPOLOGY_TRIODE_CONNECTED
from lm19.curve_data import CURVE_IA, CURVE_PA, CURVE_UA, CURVE_UG2
from lm19.plotting.grids import RUN_MODE_KEY
from lm19.scan.events import SCAN_EVENT_CURVE_DONE
from lm19.tube_model_base import ScanGrid
from lm19.tube_sim import load_model
from tests._sim_rig import time_passes
from tests._plots import asked_labels, curves_of, lines_of

# ── module local constants ──
SCAN, STRONG, WEAK, AS_A_TRIODE = 0, 1, 2, 3
SERIES = {STRONG, WEAK, AS_A_TRIODE}
SCREENS_V = (150.0, 200.0, 250.0)
UG1_LEVELS_V = (-10.0, -8.0, -6.0, -4.0)
UA_V = tuple(range(50, 301, 50))
# (Transfer shows a few of its slices until told otherwise)
CURVES_OF_A_PENTODE = {"2D": len(UG1_LEVELS_V), "Curves": len(UG1_LEVELS_V),
                       "Transfer": 5}


def _pentode(sid: int, share: float) -> List[Dict]:
    """An EL84: 48 mA at 250 V on both and -7.3 V, 10 mA/V there."""
    return [{"ua": float(ua), "ug1": ug1, "ug2": screen, "series_id": sid,
             "ia": share * 0.9 * max(0.0, screen / 19.0 + ug1 + ua / 180.0) ** 1.5 * 2.6,
             "ig2": 5.0, "lamp_type": "EL84", "lamp_id": f"E{sid}", RUN_MODE_KEY: TOPOLOGY_PENTODE}
            for screen in SCREENS_V for ug1 in UG1_LEVELS_V for ua in UA_V]


def _triode_connected(sid: int) -> List[Dict]:
    return [dict(point, ug2=point["ua"], ia=2.4 * max(0.0, point["ua"] / 19.0 + point["ug1"]) ** 1.5,
                 **{RUN_MODE_KEY: TOPOLOGY_TRIODE_CONNECTED})
            for point in _pentode(sid, 1.0) if point["ug2"] == SCREENS_V[0]]


@pytest.fixture
def shown(window: MainWindow) -> MainWindow:
    """Two pentodes and one of them triode-connected, sent from Compare."""
    window.curves_y_combo.setCurrentText(CURVE_IA)
    window.curves_x_combo.setCurrentText(CURVE_UA)
    window._on_compare_show_main_plot(
        _pentode(STRONG, 1.0) + _pentode(WEAK, 0.7) + _triode_connected(AS_A_TRIODE),
        {sid: f"run {sid}" for sid in SERIES}, {},
        {STRONG: False, WEAK: False, AS_A_TRIODE: True})
    return window


def _tick(combo, values: Iterable[float], on: bool) -> None:
    """A click on the check marks of these lines of a list."""
    model = combo._model
    for item in (model.item(row) for row in range(model.rowCount())):
        if item.data(Qt.ItemDataRole.UserRole) in set(values):
            item.setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)


def _stores(window: MainWindow) -> Dict[str, Dict[int, list]]:
    renderer = window.plot_renderer
    return {"2D": renderer.on_2d.by_series, "Transfer": renderer.on_transfer.by_series,
            "Curves": renderer.on_curves.by_series}


def _count_of_curves(items: Iterable[object]) -> int:
    return sum(len(curve.x) > 1 for curve in curves_of(items))


def _in_sight(window: MainWindow) -> Dict[str, Dict[int, int]]:
    """How many curves of each tube are seen on each plot."""
    return {name: {sid: _count_of_curves(item for item in items if item.isVisible())
                   for sid, items in store.items()}
            for name, store in _stores(window).items()}


def _read_by_the_markers(window: MainWindow) -> Dict[str, Dict[int, int]]:
    renderer = window.plot_renderer
    found = {}
    for name, marker in (("2D", renderer.on_2d.marker), ("Transfer", renderer.on_transfer.marker),
                         ("Curves", renderer.on_curves.marker)):
        of = [curve.extra["series_id"] for curve in marker._curves]
        found[name] = {sid: of.count(sid) for sid in SERIES}
    return found


def _expected(tubes: Set[int], screens: Set[float]) -> Dict[str, Dict[int, int]]:
    return {name: {sid: (0 if sid not in tubes else
                         per_level * (1 if sid == AS_A_TRIODE else len(screens)))
                   for sid in SERIES}
            for name, per_level in CURVES_OF_A_PENTODE.items()}


def _legend_lines(plot: pg.PlotWidget) -> List[str]:
    legend = plot.getPlotItem().legend
    return [label.text for _sample, label in legend.items] if legend.isVisible() else []


def _labelled(window: MainWindow) -> Dict[int, int]:
    """How many curves of each tube are to have a label on the 2D plot; none that is
    not there stands on it."""
    renderer = window.plot_renderer
    asked = asked_labels(renderer.plot)
    assert {label.curve_end for label in renderer.on_2d.labels.shown()} <= {label.end for label in asked}
    sids = [label.series_id for label in asked]
    return {sid: sids.count(sid) for sid in SERIES}


Step = Callable[[MainWindow], None]


def _without(*sids: int) -> Step:
    return lambda window: _tick(window.lamp_display_combo, sids, False)


def _with(*sids: int) -> Step:
    return lambda window: _tick(window.lamp_display_combo, sids, True)


def _levels_off(*screens: float) -> Step:
    return lambda window: _tick(window.ug2_display_combo, screens, False)


def _levels_on(*screens: float) -> Step:
    return lambda window: _tick(window.ug2_display_combo, screens, True)


class TestACurveIsSeenWhileEveryListLeavesIt:

    @pytest.mark.parametrize("steps, tubes, screens", [
        ([], SERIES, set(SCREENS_V)),
        ([_without(WEAK)], {STRONG, AS_A_TRIODE}, set(SCREENS_V)),
        ([_levels_off(150.0, 250.0)], SERIES, {200.0}),
        ([_levels_off(150.0, 250.0), _without(WEAK), _with(WEAK)], SERIES, {200.0}),
        ([_without(WEAK), _levels_off(150.0), _levels_on(150.0)],
         {STRONG, AS_A_TRIODE}, set(SCREENS_V)),
        ([_without(STRONG), _levels_off(200.0)], {WEAK, AS_A_TRIODE}, {150.0, 250.0}),
    ], ids=["all ticked", "a tube off", "one level left", "a tube off and on over a level",
            "a level off and on over a tube", "both"])
    def test_whatever_was_touched_last(
            self, shown: MainWindow, steps: List[Step], tubes: Set[int],
            screens: Set[float]) -> None:
        for step in steps:
            step(shown)
        assert _in_sight(shown) == _expected(tubes, screens)
        # ... and after the plots are drawn anew by any other control
        shown.plot_line_width.setValue(shown.plot_line_width.value() + 0.5)
        seen = _in_sight(shown)
        assert {name: {sid: seen[name].get(sid, 0) for sid in SERIES} for name in seen} == (
            _expected(tubes, screens))

    @pytest.mark.parametrize("steps, tubes, screens", [
        ([], SERIES, set(SCREENS_V)),
        ([_levels_off(150.0, 200.0, 250.0)], {AS_A_TRIODE}, {0.0}),
        ([_without(STRONG)], {WEAK, AS_A_TRIODE}, set(SCREENS_V)),
        ([_without(AS_A_TRIODE), _levels_off(150.0)], {STRONG, WEAK}, {200.0, 250.0}),
    ], ids=["all ticked", "the triode connection alone", "a tube off", "both"])
    def test_the_marker_reads_what_is_seen(
            self, shown: MainWindow, steps: List[Step], tubes: Set[int],
            screens: Set[float]) -> None:
        """A tube whose screen follows its anode is of no screen level: it was
        looked for among the levels ticked, and not found."""
        for step in steps:
            step(shown)
        assert _read_by_the_markers(shown) == _expected(tubes, screens)

    def test_the_levels_are_those_of_the_data_not_of_the_tube_chosen(
            self, shown: MainWindow) -> None:
        """A triode chosen for the next run beside the pentodes on the plots."""
        shown.lamp_combo.setCurrentText("ECC82")
        assert find_lamp(shown.lamps, shown.lamp_combo.currentText()).is_triode
        _tick(shown.ug2_display_combo, [150.0, 250.0], False)
        assert _in_sight(shown) == _expected(SERIES, {200.0})


class TestAListThatWasNotAsked:

    def test_hides_nothing(self) -> None:
        """A renderer nobody has told anything, and a curve of no level."""
        filters = LineFilters()
        assert filters.keeps_screen(250.0) and filters.keeps_screen(None)
        filters.screens = ((200.0,), 2.0)
        assert [filters.keeps_screen(level) for level in (198.0, 200.0, 202.5, None)] == [
            True, True, False, True]


class TestATubeTickedAgain:

    def test_comes_back_after_a_drawing_made_without_it(self, shown: MainWindow) -> None:
        _tick(shown.lamp_display_combo, [WEAK], False)
        shown.plot_line_width.setValue(3.0)
        assert WEAK not in _stores(shown)["2D"]
        _tick(shown.lamp_display_combo, [WEAK], True)
        assert _in_sight(shown) == _expected(SERIES, set(SCREENS_V))

    @pytest.mark.parametrize("one_plot_anew", [
        lambda window: window.curves_y_combo.setCurrentText(CURVE_PA),
        lambda window: window.transfer_view_combo.setCurrentIndex(
            window.transfer_view_combo.findData(TRANSFER_VIEW_ALL)),
        lambda window: window.plot_mgr.clear_series([AS_A_TRIODE]),
        lambda window: (window.amp_control_panel.ub_spin.setValue(60.0), time_passes(0.4))],
        ids=["another quantity", "another view", "a series taken off", "another supply"])
    def test_and_after_one_plot_was_drawn_without_it(self, shown: MainWindow, one_plot_anew: Step) -> None:
        """The 2D plot had it, hidden, and spoke for the others: on Transfer
        and Curves there was nothing of it to show."""
        slices = shown.transfer_ua_combo
        _tick(slices, slices.all_values()[1:2], False)
        shown.plot_line_width.setValue(shown.plot_line_width.value() + 0.5)     # (drawn without that slice)
        _tick(shown.lamp_display_combo, [WEAK], False)
        one_plot_anew(shown)
        _tick(shown.lamp_display_combo, [WEAK], True)
        seen = _in_sight(shown)
        assert all(seen[name][WEAK] == seen[name][STRONG] > 0 for name in seen), seen

    def test_the_one_left_alone_is_ticked_and_drawn(self, shown: MainWindow) -> None:
        """The others were taken off, and the 2D plot, drawn without it, stood
        empty beside the mark in the list."""
        shown.lamp_calc_combo.setCurrentIndex(shown.lamp_calc_combo.findData(WEAK))
        _tick(shown.lamp_display_combo, [WEAK], False)
        shown.plot_line_width.setValue(shown.plot_line_width.value() + 0.5)
        shown.plot_mgr.clear_series([STRONG, AS_A_TRIODE])
        assert shown.lamp_display_combo.checked_values() == [WEAK]
        seen = _in_sight(shown)
        assert all(seen[name][WEAK] > 0 for name in seen), seen

    def test_with_none_ticked_the_plots_say_so(self, shown: MainWindow) -> None:
        def said() -> List[str]:
            return [plot.note.text for plot in (shown.plot_renderer.on_transfer, shown.plot_renderer.on_curves)]

        _tick(shown.lamp_display_combo, SERIES, False)
        assert said() == [t("plot.Curves_all_hidden")] * 2
        _tick(shown.lamp_display_combo, [WEAK], True)
        assert said() == [""] * 2

    def test_the_others_keep_their_lines_meanwhile(self, shown: MainWindow) -> None:
        """A tube is known by its line: the second one was dashed, and solid
        as soon as the first was hidden and the plot drawn anew."""
        def lines() -> Dict[Tuple[str, int], Set[Tuple[object, str]]]:
            return {(name, sid): {(item.opts["pen"].style(), item.opts["pen"].color().name())
                                  for item in items if isinstance(item, pg.PlotDataItem)}
                    for name, store in _stores(shown).items() for sid, items in store.items()
                    if sid != STRONG}

        for mode in (shown.ug2_mode_color, shown.ug2_mode_series):
            mode.setChecked(True)
            before = lines()
            _tick(shown.lamp_display_combo, [STRONG], False)
            shown.plot_line_width.setValue(shown.plot_line_width.value() + 0.5)
            assert lines() == before
            _tick(shown.lamp_display_combo, [STRONG], True)


class TestWhatGoesWithTheCurves:

    def _plots(self, window: MainWindow) -> Dict[str, pg.PlotWidget]:
        return {"2D": window.plot, "Transfer": window.transfer_plot, "Curves": window.curves_plot}

    def _scales(self, window: MainWindow) -> List[bool]:
        renderer = window.plot_renderer
        bars = [lines_of(renderer, plot).scale
                for plot in (window.plot, window.transfer_plot, window.curves_plot)]
        return [bar.isVisible() for bar in bars]

    def test_the_line_of_a_hidden_tube_leaves_the_legend(self, shown: MainWindow) -> None:
        for name, plot in self._plots(shown).items():
            assert len(_legend_lines(plot)) == len(SERIES), name
        _tick(shown.lamp_display_combo, [WEAK], False)
        for name, plot in self._plots(shown).items():
            assert len(_legend_lines(plot)) == 2, name
            assert not any(f"E{WEAK}" in line for line in _legend_lines(plot)), name
        _tick(shown.lamp_display_combo, [WEAK], True)
        for name, plot in self._plots(shown).items():
            lines = _legend_lines(plot)
            assert [f"E{sid}" in line for sid, line in zip(sorted(SERIES), lines)] == [True] * 3, name

    def test_a_legend_switched_off_stays_off(self, shown: MainWindow) -> None:
        shown.legend_toggle_btn.click()
        _tick(shown.lamp_display_combo, [WEAK], False)
        assert not any(plot.getPlotItem().legend.isVisible() for plot in self._plots(shown).values())

    def test_the_scale_leaves_with_the_last_curve_coloured_by_it(self, shown: MainWindow) -> None:
        assert self._scales(shown) == [True] * 3
        _tick(shown.lamp_display_combo, [STRONG, WEAK], False)
        assert self._scales(shown) == [False] * 3
        _tick(shown.lamp_display_combo, [STRONG], True)
        assert self._scales(shown) == [True] * 3
        shown.ug2_mode_series.setChecked(True)
        _tick(shown.lamp_display_combo, [WEAK], True)
        assert self._scales(shown) == [False] * 3

    @pytest.mark.parametrize("maps_of", [STRONG, AS_A_TRIODE])
    def test_and_with_the_last_tube_taken_off(self, shown: MainWindow, maps_of: int) -> None:
        """(With the tube the maps are of everything is drawn anew; of any
        other only its curves are taken off.)"""
        shown.lamp_calc_combo.setCurrentIndex(shown.lamp_calc_combo.findData(maps_of))
        assert self._scales(shown) == [True] * 3
        shown.plot_mgr.clear_series([STRONG])
        assert self._scales(shown) == [True] * 3
        shown.plot_mgr.clear_series([WEAK])
        assert self._scales(shown) == [False] * 3

    @pytest.mark.parametrize("empty", [
        lambda window: window.plot_mgr.clear_all(),
        lambda window: (_tick(window.lamp_display_combo, SERIES, False),
                        window.plot_line_width.setValue(3.0))],
        ids=["cleared", "every tube unticked and the plots drawn anew"])
    def test_a_plot_without_curves_is_bare(self, shown: MainWindow, empty: Step) -> None:
        """The scale stood on beside it, and the legend was an empty frame."""
        empty(shown)
        assert self._scales(shown) == [False] * 3
        for name, plot in self._plots(shown).items():
            assert not plot.getPlotItem().legend.isVisible(), name
            assert not lines_of(shown.plot_renderer, plot).labels.shown(), name

    def test_the_labels_of_a_tube_go_and_come_with_its_curves(self, shown: MainWindow) -> None:
        """Every curve has its own: one label for the same curve of both pentodes
        stood at the one that ends higher, and the other tube had none."""
        of_a_pentode = len(UG1_LEVELS_V) * len(SCREENS_V)
        everyone = {STRONG: of_a_pentode, WEAK: of_a_pentode, AS_A_TRIODE: len(UG1_LEVELS_V)}
        assert _labelled(shown) == everyone
        _tick(shown.lamp_display_combo, [STRONG], False)
        assert _labelled(shown) == {**everyone, STRONG: 0}
        _tick(shown.lamp_display_combo, [STRONG], True)
        assert _labelled(shown) == everyone

    def test_and_with_the_tube_taken_off(self, shown: MainWindow) -> None:
        shown.plot_renderer.remove_series_items({STRONG})
        assert _labelled(shown) == {STRONG: 0, WEAK: len(UG1_LEVELS_V) * len(SCREENS_V),
                                    AS_A_TRIODE: len(UG1_LEVELS_V)}

    def test_a_series_taken_off_asks_for_no_label_any_more(self, shown: MainWindow) -> None:
        shown.plot_mgr.clear_series([STRONG])
        assert {ask.series_id for ask in shown.plot_renderer.on_2d.labels._asks} == {WEAK, AS_A_TRIODE}
        assert sum(_labelled(shown).values()) == len(UG1_LEVELS_V) * (len(SCREENS_V) + 1)
        assert _read_by_the_markers(shown)["2D"] == _expected({WEAK, AS_A_TRIODE}, set(SCREENS_V))["2D"]


class TestCurvesAlongTheScreen:

    def test_are_of_the_tubes_that_have_them_and_of_no_screen_level(
            self, shown: MainWindow) -> None:
        """Along Ug2 the screen voltage is the axis: a scale of it beside the
        plot coloured nothing, and the legend named the tube tied as a triode,
        which has no such curve."""
        shown.curves_x_combo.setCurrentText(CURVE_UG2)
        renderer = shown.plot_renderer
        drawn = {sid: _count_of_curves(items)
                 for sid, items in renderer.on_curves.by_series.items()}
        assert {sid: count for sid, count in drawn.items() if count} == {
            STRONG: len(UG1_LEVELS_V), WEAK: len(UG1_LEVELS_V)}
        lines = _legend_lines(shown.curves_plot)
        assert [f"E{sid}" in line for sid, line in zip((STRONG, WEAK), lines)] == [True] * len(lines)
        assert len(lines) == 2
        # ... each in the colour of its curves: no scale gives them theirs
        for sid, (sample, _label) in zip((STRONG, WEAK), shown.curves_plot.getPlotItem().legend.items):
            of_its_curves = {pg.mkPen(curve.opts["pen"]).color().name()
                             for curve in curves_of(renderer.on_curves.by_series[sid])}
            assert of_its_curves == {pg.mkPen(sample.item.opts["pen"]).color().name()}
        bar = renderer.on_curves.scale
        assert not bar.isVisible()
        # ... and the list of the tubes hides them there too
        _tick(shown.lamp_display_combo, [STRONG], False)
        assert len(_legend_lines(shown.curves_plot)) == 1


class TestAScanUnderWay:
    """The curves of a scan come one by one beside the tubes sent from Compare,
    and the lists are filled anew after each: the marker read none of them, a
    list forgot what was hidden, and a tube ticked again had everything drawn
    anew in the middle of the run."""

    @pytest.fixture
    def under_way(self, shown: MainWindow) -> Iterator[MainWindow]:
        shown.scan_in_progress = True
        shown.plot_mgr.set_scan_ug2_track(False)
        shown.plot_mgr.scan_mode = TOPOLOGY_PENTODE
        yield shown
        shown.scan_in_progress = False

    @staticmethod
    def _measure(window: MainWindow, ug1: float, screen: float) -> None:
        """One more curve, as the run tells of it."""
        for point in _pentode(SCAN, 0.5):
            if (point["ug1"], point["ug2"]) == (ug1, screen):
                window._on_point(point)
        window._on_point({"event": SCAN_EVENT_CURVE_DONE, "ug1": ug1, "ug2": screen})

    @staticmethod
    def _seen(window: MainWindow) -> int:
        return _in_sight(window)["2D"].get(SCAN, 0)

    @staticmethod
    def _read(window: MainWindow, sid: int) -> int:
        return sum(curve.extra["series_id"] == sid for curve in window.plot_renderer.on_2d.marker._curves)

    def test_its_curves_are_read_by_the_marker_as_they_come(self, under_way: MainWindow) -> None:
        for done, ug1 in enumerate(UG1_LEVELS_V[:3], start=1):
            self._measure(under_way, ug1, 200.0)
            assert (self._seen(under_way), self._read(under_way, SCAN)) == (done, done)
        assert self._read(under_way, AS_A_TRIODE) == len(UG1_LEVELS_V)

    def test_what_was_hidden_stays_so(self, under_way: MainWindow) -> None:
        self._measure(under_way, -10.0, 150.0)
        _tick(under_way.lamp_display_combo, [WEAK], False)
        _tick(under_way.ug2_display_combo, [150.0], False)
        assert self._seen(under_way) == 0
        self._measure(under_way, -8.0, 150.0)
        self._measure(under_way, -10.0, 200.0)
        assert under_way.lamp_display_combo.checked_values() == [SCAN, STRONG, AS_A_TRIODE]
        assert under_way.ug2_display_combo.checked_values() == [200.0, 250.0]
        assert (self._seen(under_way), self._read(under_way, SCAN)) == (1, 1)
        assert _in_sight(under_way)["2D"][WEAK] == self._read(under_way, WEAK) == 0
        _tick(under_way.ug2_display_combo, [150.0], True)
        assert self._seen(under_way) == 3
        # ... the end of the run brings no other data
        under_way.scan_in_progress = False
        points = under_way.plot_mgr.scan_points()
        under_way._save_and_display_measurement(
            {"tube_type": "EL84", "lamp_id": "L1", "timestamp": "2026-01-02T03:04:05", "points": points},
            points)
        assert under_way.lamp_display_combo.checked_values() == [SCAN, STRONG, AS_A_TRIODE]
        assert _in_sight(under_way)["2D"] == {
            SCAN: 3, STRONG: len(UG1_LEVELS_V) * len(SCREENS_V), AS_A_TRIODE: len(UG1_LEVELS_V)}

    def test_the_lists_are_left_alone_while_they_are_of_the_same(self, under_way: MainWindow) -> None:
        """Filled anew at every curve, an open list was taken from under the
        hand of the user."""
        self._measure(under_way, -10.0, 150.0)
        filled: List[str] = []
        for name in ("lamp_display_combo", "ug2_display_combo"):
            getattr(under_way, name).model().rowsInserted.connect(lambda *_, name=name: filled.append(name))
        self._measure(under_way, -8.0, 150.0)
        assert filled == []
        under_way._on_manual_add_to_main_plot([dict(point) for point in _pentode(SCAN, 0.4)])
        assert "lamp_display_combo" in filled

    def test_a_tick_does_not_draw_the_plots_anew(
            self, under_way: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
        self._measure(under_way, -10.0, 150.0)
        drawn = self._drawings_of(under_way, monkeypatch)
        for on in (False, True):
            _tick(under_way.lamp_display_combo, [WEAK], on)
        assert not drawn

    @staticmethod
    def _drawings_of(window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> List[str]:
        drawn: List[str] = []
        for name in ("_render_2d", "_render_transfer", "_render_curves"):
            monkeypatch.setattr(window.plot_mgr, name, lambda _points, name=name: drawn.append(name))
        return drawn

    def test_nor_do_the_slices_the_next_curves_bring(
            self, window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
        """A slice ticked by the user has the Transfer plot drawn anew; after it
        each curve of the scan did, that reached farther than the one before."""
        def measured(ug1: float, upto: float) -> None:
            for point in _pentode(SCAN, 0.5):
                if (point["ug1"], point["ug2"]) == (ug1, 200.0) and point["ua"] <= upto:
                    window._on_point(point)
            window._on_point({"event": SCAN_EVENT_CURVE_DONE, "ug1": ug1, "ug2": 200.0})

        window.scan_in_progress = True
        window.plot_mgr.scan_mode = TOPOLOGY_PENTODE
        window.plot_mgr._slices_drawn = [275.0]     # (by the data before)
        measured(-10.0, 150.0)
        measured(-8.0, 200.0)
        slices = window.transfer_ua_combo
        for on in (False, True):
            _tick(slices, [100.0], on)
        assert slices.checked_values() == [50.0, 100.0, 150.0]
        drawn = self._drawings_of(window, monkeypatch)
        measured(-6.0, 250.0)       # (the second to come to 200 V)
        assert slices.checked_values() == [50.0, 100.0, 150.0, 200.0] and not drawn
        window.scan_in_progress = False

    def test_the_plots_of_families_wait_for_its_end(self, under_way: MainWindow) -> None:
        """Those of the other tubes are drawn there meanwhile."""
        for ug1 in UG1_LEVELS_V:
            self._measure(under_way, ug1, 150.0)
        under_way.plot_line_width.setValue(under_way.plot_line_width.value() + 0.5)
        meanwhile = _in_sight(under_way)
        assert meanwhile["2D"][SCAN] == len(UG1_LEVELS_V)
        for name in ("Transfer", "Curves"):
            assert meanwhile[name].get(SCAN, 0) == 0 < meanwhile[name][STRONG], name
        under_way.scan_in_progress = False
        under_way.plot_mgr.render_all()
        assert all(seen[SCAN] > 0 for seen in _in_sight(under_way).values())

    def test_a_report_of_it_has_what_it_has_measured(self, under_way: MainWindow) -> None:
        for ug1 in UG1_LEVELS_V:
            self._measure(under_way, ug1, 150.0)
        with under_way.plot_mgr.only_series(SCAN):
            pictured = _in_sight(under_way)
        assert all(seen.get(SCAN, 0) > 0 for seen in pictured.values()), pictured
        assert _in_sight(under_way)["Transfer"].get(SCAN, 0) == 0

    def test_and_say_so_where_there_is_nothing_else(self, window: MainWindow) -> None:
        """Another supply of the stage had a stump of the scan drawn on
        Transfer, and it stood there to the end."""
        window.scan_in_progress = True
        window.plot_mgr.scan_mode = TOPOLOGY_PENTODE
        for ug1 in UG1_LEVELS_V[:2]:
            self._measure(window, ug1, 150.0)
        window.amp_control_panel.ub_spin.setValue(60.0)
        time_passes(0.4)
        window.plot_line_width.setValue(window.plot_line_width.value() + 0.5)
        window.plot_mgr._draw(*PlotTab)             # (whatever else asks for them)
        renderer = window.plot_renderer
        assert self._seen(window) == 2
        assert [shown.note.text for shown in (renderer.on_transfer, renderer.on_curves)] == [
            t("plot.Curves_no_data")] * 2
        assert {shown.note.text for shown in renderer.maps.values()} == {t("plot.Map_no_data")}
        window.scan_in_progress = False

    def test_the_scale_stays_with_its_curves(self, under_way: MainWindow) -> None:
        """Its curves are coloured by their screens before anything else is."""
        for screen in SCREENS_V:
            self._measure(under_way, -10.0, screen)
        _tick(under_way.lamp_display_combo, [STRONG, WEAK], False)
        assert under_way.plot_renderer.on_2d.scale.isVisible()
        _tick(under_way.lamp_display_combo, [SCAN], False)
        assert not under_way.plot_renderer.on_2d.scale.isVisible()


def _points_by_hand(window: MainWindow, _patch: pytest.MonkeyPatch) -> None:
    window._on_manual_add_to_main_plot([
        dict(point) for point in _pentode(SCAN, 0.5) if point["ug2"] == SCREENS_V[1]])


def _a_model(window: MainWindow, patch: pytest.MonkeyPatch) -> None:
    grid = ScanGrid(ua=(50.0, 300.0, 50.0), ug1=(-10.0, -4.0, 2.0), ug2=(150.0, 250.0, 50.0), uh=6.3, ih=0.76)
    dialog = MagicMock()
    dialog.return_value.exec.return_value = QDialog.DialogCode.Accepted
    dialog.return_value.results_multi.return_value = [(load_model("EL84"), grid, "a model")]
    patch.setattr("app.model_dialog.ModelDialog", dialog)
    window._show_model_dialog()


class TestATubeMoreOrLess:
    """The tubes on the plots stay: a model of one, the points taken by hand, a
    tube taken off - each brought back everything the user had hidden."""

    @pytest.mark.parametrize("change", [
        _points_by_hand, _a_model, lambda window, _patch: window.plot_mgr.clear_series([AS_A_TRIODE])],
        ids=["points of the Manual tab", "a model", "a tube taken off"])
    def test_what_was_hidden_stays_so(self, shown: MainWindow, monkeypatch: pytest.MonkeyPatch,
                                      change: Callable[[MainWindow, pytest.MonkeyPatch], None]) -> None:
        _tick(shown.lamp_display_combo, [WEAK], False)
        _tick(shown.ug2_display_combo, [SCREENS_V[0]], False)
        change(shown, monkeypatch)
        assert shown.lamp_display_combo.unchecked_values() == [WEAK]
        assert shown.ug2_display_combo.unchecked_values() == [SCREENS_V[0]]
        seen = _in_sight(shown)["2D"]
        assert seen.get(WEAK, 0) == 0 and seen[STRONG] == len(UG1_LEVELS_V) * (len(SCREENS_V) - 1)

    def test_unless_it_is_all_that_is_left(self, shown: MainWindow) -> None:
        """A plot without a curve would look as if there were nothing on it."""
        _tick(shown.lamp_display_combo, [WEAK], False)
        shown.plot_mgr.clear_series([STRONG, AS_A_TRIODE])
        assert shown.lamp_display_combo.checked_values() == [WEAK]
        assert _in_sight(shown)["2D"] == {WEAK: len(UG1_LEVELS_V) * len(SCREENS_V)}


class TestAnotherChoiceInCompare:

    def test_is_shown_whole(self, shown: MainWindow) -> None:
        """What was hidden is of the tubes that were there: those sent now take
        their numbers."""
        _tick(shown.lamp_display_combo, [WEAK], False)
        _tick(shown.ug2_display_combo, [150.0], False)
        shown._on_compare_show_main_plot(
            _pentode(STRONG, 0.9) + _pentode(WEAK, 0.6), {sid: f"run {sid}" for sid in (STRONG, WEAK)},
            {}, {STRONG: False, WEAK: False})
        assert _in_sight(shown)["2D"] == {
            sid: len(UG1_LEVELS_V) * len(SCREENS_V) for sid in (STRONG, WEAK)}


class TestTheReportOfOneSeries:

    def test_it_is_pictured_whatever_the_list_says(self, shown: MainWindow) -> None:
        """A report is of the series of calculation, ticked or not."""
        _tick(shown.lamp_display_combo, [WEAK], False)
        manager: PlotManager = shown.plot_mgr
        with manager.only_series(WEAK):
            assert _in_sight(shown)["2D"] == {WEAK: len(UG1_LEVELS_V) * len(SCREENS_V)}
        assert _in_sight(shown)["2D"] == {
            sid: count for sid, count in _expected(SERIES, set(SCREENS_V))["2D"].items() if sid != WEAK}


class TestOneScreenVoltage:
    """A scan at a single screen voltage: the scale beside it had no figure
    on it, and nothing on the plot said the voltage."""

    @pytest.fixture
    def scan(self, window: MainWindow) -> MainWindow:
        window.plot_mgr.points = [dict(p, series_id=0) for p in _pentode(STRONG, 1.0)
                                  if p["ug2"] == 200.0]
        window.plot_mgr.set_scan_ug2_track(False)
        window.plot_mgr.scan_mode = TOPOLOGY_PENTODE
        window.plot_mgr.refresh_lamp_combos()
        window.plot_mgr.refresh_ug2_combos(window.plot_mgr.points)
        window.plot_mgr.render_all()
        return window

    def _names_it(self, plot: pg.PlotWidget) -> bool:
        said = t("plot.Legend_screen_levels", levels="200")
        return said in plot.getPlotItem().titleLabel.text or any(
            said in line for line in ([] if plot.getPlotItem().legend is None else _legend_lines(plot)))

    @pytest.mark.parametrize("families", [False, True], ids=["as colour", "families"])
    def test_every_plot_names_it_and_none_shows_a_bare_scale(
            self, scan: MainWindow, families: bool) -> None:
        scan.ug2_mode_series.setChecked(families)
        assert [self._names_it(plot) for plot in (
            scan.plot, scan.transfer_plot, scan.curves_plot)] == [True] * 3
        bar: Optional[pg.ColorBarItem] = scan.plot_renderer.on_2d.scale
        assert bar is None or not bar.isVisible()

    def test_beside_another_tube_the_legend_does(self, scan: MainWindow) -> None:
        scan._on_compare_show_main_plot(
            _triode_connected(AS_A_TRIODE), {AS_A_TRIODE: "run"}, {}, {AS_A_TRIODE: True})
        said = t("plot.Legend_screen_levels", levels="200")
        for plot in (scan.plot, scan.transfer_plot, scan.curves_plot):
            of_the_scan, of_the_triode = _legend_lines(plot)
            assert said in of_the_scan
            assert t(LEGEND_MODE_KEYS[TOPOLOGY_TRIODE_CONNECTED]) in of_the_triode
            assert said not in of_the_triode and said not in plot.getPlotItem().titleLabel.text
