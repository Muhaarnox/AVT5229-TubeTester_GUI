"""The limit of the screen power on the 2D plot, asked of the points themselves.

A reading is marked while its curve is in sight and its own screen takes more
than its own tube may, and only then - whatever the lists over the plot hide, and
in whatever order. A region computed at one screen voltage was painted over the
curves of all the others, and stayed over them with its own curves hidden: it was
compared with what its hint said of it, and never with the readings under it.

The region over the limit is true of one family of curves. It is there while one
is in sight, says of which screen voltage it is, and every reading of the family
lies on its own side of it. Where a scan was cut short it is asked of the readings
of the whole one: what is over the limit may not look as if it were allowed.
"""
from __future__ import annotations

from collections import Counter
from typing import Callable, Collection, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyqtgraph as pg
import pytest
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QPainterPath
from PySide6.QtWidgets import QApplication

from app.checkable_combo import CheckableComboBox
from app.main_window import MainWindow
from app.plotting import PlotRenderer
from app.plotting.context import RendererContext
from app.plotting.groups_2d import Groups2D
from app.plotting.line_filters import LineFilters
from app.plotting.line_plot import SeriesShown
from app.plotting.line_style import LineStyle
from app.plotting.overlays import ScreenLimit, TubeLimits
from app.plotting.screen_power import ScreenPowerMarks
from i18n_setup import t
from lm19.config import find_lamp
from lm19.constants import UG1_CLUSTER_THR, UG2_CLUSTER_THR
from lm19.label_formats import PARTS_SEPARATOR
from lm19.plot_look import PlotLook
from lm19.plot_style import COLOR_PG2, COLOR_PG2_INK
from lm19.tube_model_base import ScanGrid
from lm19.tube_sim import quick_pentode
from tests._plots import line_renderer
from tests._real_data import (
    EL84_ER_L1_PENT, EL84_SOVTEK_L1_PENT, EL84_SOVTEK_L1_TRI, EL84_SOVTEK_L2_PENT, real_points,
)

# ── module local constants ──
LIMIT_W = 2.0
# The records on the plots, by their series: two connections of one lamp, a tube
# held to another limit (the curves of a second lamp do for it), one without a
# screen.
PENTODE, TIED, ANOTHER, TRIODE = 1, 2, 3, 4
RECORDS = {PENTODE: ("EL84", EL84_SOVTEK_L1_PENT), TIED: ("EL84", EL84_SOVTEK_L1_TRI),
           ANOTHER: ("6P18P", EL84_SOVTEK_L2_PENT), TRIODE: ("6S19P", "triode_6S19P_real.json")}
OF_NO_LEVEL = {TIED, TRIODE}
# A reading so near to the limit may fall on either side of a line drawn between
# readings.
NEAR = 0.03
# The current axis: over every reading of the records.
TOP_MA = 200.0

Place = Tuple[float, float]


def _watts(point: Dict) -> float:
    return point.get("ug2", 0.0) * point.get("ig2", 0.0) / 1000.0


def _place(point: Dict) -> Place:
    return round(point["ua"], 6), round(point["ia"], 6)


def _is_of_the_limit(brush: object) -> bool:
    return pg.mkBrush(brush).color().name() == COLOR_PG2


def _marks(plot: pg.PlotWidget) -> "Counter[Place]":
    """The places of the readings marked on the plot."""
    found: "Counter[Place]" = Counter()
    for item in plot.getPlotItem().listDataItems():
        if item.opts["pen"] is None and item.isVisible() and _is_of_the_limit(item.opts["symbolBrush"]):
            found.update((round(x, 6), round(y, 6)) for x, y in zip(*(axis.tolist() for axis in item.getData())))
    return found


def _region(plot: pg.PlotWidget) -> Optional[QPainterPath]:
    """The region over the limit; ``None`` - there is none on the plot."""
    found = [item.path() for item in plot.getPlotItem().items
             if isinstance(item, pg.FillBetweenItem) and _is_of_the_limit(item.brush())]
    assert len(found) < 2
    return found[0] if found else None


def _note(plot: pg.PlotWidget) -> Optional[pg.LabelItem]:
    """The words over the plot of that region; ``None`` - there are none."""
    found = [item for item in plot.getPlotItem().getViewBox().childItems()
             if isinstance(item, pg.LabelItem) and item.isVisible() and item.opts["color"] == COLOR_PG2_INK]
    assert len(found) < 2
    return found[0] if found else None


def _words(plot: pg.PlotWidget) -> str:
    note = _note(plot)
    return "" if note is None else note.text


def _tick(combo: CheckableComboBox, values: Sequence[object]) -> None:
    """What clicks in a list leave ticked: an item says of each by itself."""
    model = combo.model()
    for row in range(model.rowCount()):
        item = model.item(row)
        state = item.checkState().__class__
        item.setCheckState(state.Checked if item.data(Qt.ItemDataRole.UserRole) in values
                           else state.Unchecked)


def _thinned(points: List[Dict]) -> List[Dict]:
    """Every other curve of a scan: a window draws four of them in no time."""
    grids = sorted({round(p["ug1"]) for p in points})[::2]
    return [p for p in points if round(p["ug1"]) in grids]


@pytest.fixture
def shown(window: MainWindow) -> MainWindow:
    """The four records on the plots, and the limit asked for."""
    points = [dict(p, series_id=sid, lamp_type=tube, lamp_id=f"L{sid}")
              for sid, (tube, name) in RECORDS.items() for p in _thinned(real_points(name))]
    window.lamp_combo.setCurrentText("EL84")
    window._on_compare_show_main_plot(points, {sid: f"record {sid}" for sid in RECORDS}, {},
                                      {sid: sid in OF_NO_LEVEL for sid in RECORDS})
    window.pg2_max_cb.setChecked(True)
    return window


def _over(window: MainWindow, limits: Optional[Dict[int, float]] = None) -> "Counter[Place]":
    """The readings that are to be marked: by what is ticked in the lists, and by
    each reading against the card of its own tube (``limits`` - by another figure)."""
    lamps, levels = window.lamp_display_combo.checked_values(), window.ug2_display_combo.checked_values()
    found: "Counter[Place]" = Counter()
    for point in window.plot_mgr.points:
        sid = point["series_id"]
        if sid not in lamps or sid == TRIODE:
            continue
        if sid not in OF_NO_LEVEL and min((abs(point["ug2"] - v) for v in levels), default=99.0) > UG2_CLUSTER_THR:
            continue
        if _watts(point) > (limits or {}).get(sid, find_lamp(window.lamps, RECORDS[sid][0]).pig2_max):
            found[_place(point)] += 1
    return found


LEVELS: Dict[str, Callable[[List[float]], List[float]]] = {
    "every level": lambda levels: levels, "the highest": lambda levels: levels[-1:],
    "two in the middle": lambda levels: levels[3:5], "no level": lambda _levels: []}
LAMPS = {"every lamp": list(RECORDS), "the pentode": [PENTODE], "another type and the triode": [ANOTHER, TRIODE]}


@pytest.mark.smoke_ui
class TestEveryReadingIsAskedForItself:

    @pytest.mark.parametrize("lamps", LAMPS.values(), ids=LAMPS)
    @pytest.mark.parametrize("levels", LEVELS.values(), ids=LEVELS)
    def test_marked_are_those_in_sight_over_their_own_limit(
            self, shown: MainWindow, levels: Callable[[List[float]], List[float]], lamps: List[int]) -> None:
        every = shown.ug2_display_combo.all_values()
        assert len(every) == 7 and _marks(shown.plot) == _over(shown)
        _tick(shown.ug2_display_combo, levels(every))
        assert _marks(shown.plot) == _over(shown)
        _tick(shown.lamp_display_combo, lamps)
        assert _marks(shown.plot) == _over(shown)
        # ... and brought back the other way round
        _tick(shown.ug2_display_combo, every)
        _tick(shown.lamp_display_combo, list(RECORDS))
        assert _marks(shown.plot) == _over(shown)

    def test_the_records_have_what_is_to_be_told_apart(self, shown: MainWindow) -> None:
        """Readings over the limit in each record with a screen, at several levels
        of the pentodes, and two tubes with two limits."""
        over = Counter((point["series_id"], round(point["ug2"], -1) * (point["series_id"] not in OF_NO_LEVEL))
                       for point in shown.plot_mgr.points
                       if point["series_id"] != TRIODE
                       and _watts(point) > find_lamp(shown.lamps, RECORDS[point["series_id"]][0]).pig2_max)
        assert {sid for sid, _level in over} == {PENTODE, TIED, ANOTHER}
        assert all(sum(sid == pentode for sid, _level in over) >= 3 for pentode in (PENTODE, ANOTHER))
        assert find_lamp(shown.lamps, "EL84").pig2_max != find_lamp(shown.lamps, RECORDS[ANOTHER][0]).pig2_max

    def test_the_field_holds_the_tube_chosen_in_the_window(self, shown: MainWindow) -> None:
        """... and the others are held to their cards."""
        before = _marks(shown.plot)
        shown.pg2_max_input.setValue(1.2)
        assert _marks(shown.plot) == _over(shown, {PENTODE: 1.2, TIED: 1.2}) != before
        shown.lamp_combo.setCurrentText(RECORDS[ANOTHER][0])
        shown.pg2_max_input.setValue(3.0)
        assert _marks(shown.plot) == _over(shown, {ANOTHER: 3.0})

    def test_without_its_box_there_is_nothing(self, shown: MainWindow) -> None:
        _tick(shown.lamp_display_combo, [TIED])
        assert _marks(shown.plot) and _region(shown.plot) is not None and _words(shown.plot)
        shown.pg2_max_cb.setChecked(False)
        assert not _marks(shown.plot) and _region(shown.plot) is None
        assert _words(shown.plot) == ""

    def test_a_series_taken_off_the_plot_takes_its_marks_with_it(self, shown: MainWindow) -> None:
        shown.plot_mgr.clear_series([ANOTHER])
        assert _marks(shown.plot) == _over(shown)
        shown.plot_mgr.clear_series([PENTODE, TRIODE])
        assert _marks(shown.plot) == _over(shown) and _region(shown.plot) is not None
        shown.plot_mgr.clear_all()
        assert not _marks(shown.plot) and _region(shown.plot) is None
        assert _words(shown.plot) == ""


def _drawn(name: str, *, tied: bool = False, limit_w: float = LIMIT_W, top_ma: float = TOP_MA,
           taken: Callable[[float], bool] = lambda _ua: True) -> Tuple[PlotRenderer, List[Dict]]:
    """A record on the plots of a renderer, with the limit of its screen: every
    reading of it stands on the axes. ``taken`` - the anode voltages its scan went
    to; all the points of the record."""
    renderer = line_renderer()
    renderer.apply_ranges(0.0, 300.0, top_ma, -12.0, 0.0)
    points = [dict(p, series_id=0) for p in real_points(name)]
    renderer.track_sids = {0} if tied else set()
    renderer.render_plot_2d([p for p in points if taken(p["ua"])],
                            SeriesShown(following={0} if tied else set(), ids=(0,)),
                            limits=TubeLimits(screens={0: ScreenLimit(limit_w)}))
    return renderer, points


def _leave(renderer: PlotRenderer, *levels: float) -> None:
    renderer.set_ug2_visibility(levels, UG2_CLUSTER_THR)


class TestTheRegionOfOneFamily:

    @pytest.mark.parametrize("name", [EL84_SOVTEK_L1_PENT, EL84_ER_L1_PENT])
    @pytest.mark.parametrize("level", [175.0, 200.0, 225.0, 250.0])
    def test_every_reading_of_it_lies_on_its_own_side(self, name: str, level: float) -> None:
        renderer, points = _drawn(name)
        _leave(renderer, level)
        region, sides = _region(renderer.plot), Counter()
        for point in points:
            # (with nothing on the anode every curve reads the same current)
            if abs(point["ug2"] - level) > UG2_CLUSTER_THR or point["ua"] < 1.0 \
                    or abs(_watts(point) / LIMIT_W - 1.0) < NEAR:
                continue
            is_over = _watts(point) > LIMIT_W
            sides[is_over] += 1
            assert region.contains(QPointF(point["ua"], point["ia"])) is is_over, point
        assert sides[True] and sides[False] > 50

    def test_so_do_those_of_a_screen_tied_to_the_anode(self) -> None:
        renderer, points = _drawn(EL84_SOVTEK_L1_TRI, tied=True)
        region = _region(renderer.plot)
        over = [p for p in points if _watts(p) > (1.0 + NEAR) * LIMIT_W]
        assert len(over) > 5 and all(region.contains(QPointF(p["ua"], p["ia"])) for p in over)
        within = [p for p in points if _watts(p) < (1.0 - NEAR) * LIMIT_W]
        assert not any(region.contains(QPointF(p["ua"], p["ia"])) for p in within)

    def test_it_is_there_while_one_family_is_in_sight(self) -> None:
        """Over the curves of another screen voltage it would say what is not so."""
        renderer, _points = _drawn(EL84_SOVTEK_L1_PENT)
        assert _region(renderer.plot) is None and _words(renderer.plot) == ""
        _leave(renderer, 250.0)
        assert _region(renderer.plot) is not None
        _leave(renderer, 200.0, 250.0)
        assert _region(renderer.plot) is None and _words(renderer.plot) == ""
        _leave(renderer, 200.0)
        assert _region(renderer.plot) is not None

    def test_beside_curves_without_a_limit_it_is_not_there(self) -> None:
        """A triode has no screen: its curves are in sight as well."""
        renderer = line_renderer()
        points = [dict(p, series_id=sid) for sid, name in ((1, EL84_SOVTEK_L1_TRI), (2, "triode_6S19P_real.json"))
                  for p in real_points(name)]
        renderer.render_plot_2d(points, SeriesShown(following={1, 2}, ids=(1, 2)),
                                limits=TubeLimits(screens={1: ScreenLimit(LIMIT_W)}))
        assert _marks(renderer.plot) and _region(renderer.plot) is None
        renderer.set_sid_visibility({1})
        assert _region(renderer.plot) is not None

    def test_a_series_taken_off_is_forgotten_whatever_the_lists_say(self) -> None:
        """... and the region of the one that is left is there."""
        renderer = line_renderer()
        points = [dict(p, series_id=sid) for sid, name in ((1, EL84_SOVTEK_L1_TRI), (2, "triode_EL84_ER_L1_real.json"))
                  for p in real_points(name)]
        renderer.render_plot_2d(points, SeriesShown(following={1, 2}, ids=(1, 2)),
                                limits=TubeLimits(screens={1: ScreenLimit(1.2), 2: ScreenLimit(1.2)}))
        of_each = {sid: Counter(_place(p) for p in points if p["series_id"] == sid and _watts(p) > 1.2)
                   for sid in (1, 2)}
        assert all(of_each.values()) and _marks(renderer.plot) == of_each[1] + of_each[2]
        assert _region(renderer.plot) is None
        renderer.remove_series_items({1})
        assert _marks(renderer.plot) == of_each[2] and _region(renderer.plot) is not None

    def test_its_edge_says_where_it_was_measured(self) -> None:
        """In long dashes where curves run on both sides of it at one anode
        voltage, in dots where none runs over it: there it is foretold."""
        renderer, points = _drawn(EL84_ER_L1_PENT)
        _leave(renderer, 250.0)
        edges = {pg.mkPen(item.opts["pen"]).dashPattern()[0]: [x for x in item.getData()[0].tolist() if x == x]
                 for item in renderer.plot.getPlotItem().listDataItems()
                 if item.opts["pen"] is not None and pg.mkPen(item.opts["pen"]).color().name() == COLOR_PG2}
        dot, dash = sorted(edges)
        assert dash > 4.0 * dot
        dashed, dotted = edges[dash], edges[dot]
        curves: Dict[int, List[Place]] = {}
        for p in points:
            if abs(p["ug2"] - 250.0) < 3.0:
                curves.setdefault(round(p["ug1"]), []).append((p["ua"], _watts(p)))
        # (a curve is known between its readings)
        on_both = {ua: len({np.interp(ua, *zip(*sorted(curve))) > LIMIT_W for curve in curves.values()
                            if min(curve)[0] <= ua <= max(curve)[0]}) == 2 for ua in range(10, 301, 10)}
        asked = Counter()
        for ua in range(20, 300, 10):
            # (where a stretch ends a curve crosses the limit between two readings)
            if not on_both[ua - 10] == on_both[ua] == on_both[ua + 10]:
                continue
            asked[on_both[ua]] += 1
            there, away = (dashed, dotted) if on_both[ua] else (dotted, dashed)
            assert any(abs(x - ua) < 3.0 for x in there) and not any(abs(x - ua) < 3.0 for x in away), ua
        assert asked[True] > 3 and asked[False] > 3

    def test_with_every_reading_over_the_limit_it_reaches_under_them(self) -> None:
        """A limit set low: left without its region the plot was white under the
        coolest curve, as if all there were allowed."""
        low = 0.5
        renderer, points = _drawn(EL84_SOVTEK_L1_PENT, limit_w=low)
        _leave(renderer, 250.0)
        of_it = [p for p in points if abs(p["ug2"] - 250.0) < 3.0 and p["ua"] > 1.0]
        assert min(map(_watts, of_it)) > low
        region = _region(renderer.plot)
        for point in of_it:
            assert region.contains(QPointF(point["ua"], point["ia"]))
            assert region.contains(QPointF(point["ua"], 0.99 * point["ia"]))
        assert not region.contains(QPointF(200.0, 1.0))
        assert t("plot.Pg2_over_limit", limit="0.5") in _words(renderer.plot)

    def test_with_no_reading_over_the_limit_nothing_is_drawn(self) -> None:
        renderer, points = _drawn(EL84_SOVTEK_L1_PENT)
        assert max(_watts(p) for p in points if abs(p["ug2"] - 100.0) < 3.0) < LIMIT_W
        _leave(renderer, 100.0)
        assert _region(renderer.plot) is None and not _marks(renderer.plot)


class TestTheCurvesOfAModel:
    """Nobody has read them: they are neither marked, nor is a region made of
    them. And curves in sight they are all the same."""

    ONE, OTHER, MODEL = 1, 2, 9
    GRID = ScanGrid(ua=(0.0, 300.0, 10.0), ug1=(-12.0, 0.0, 2.0), ug2=(200.0, 250.0, 50.0))

    def _drawn(self, fitted_to: int, limited: Collection[int] = (ONE, OTHER)) -> PlotRenderer:
        """The scans of two lamps at 250 V on the screen, and a model fitted to one
        of them and computed at 200 V as well."""
        model, _points = quick_pentode("EL84")
        records = {self.ONE: EL84_SOVTEK_L1_PENT, self.OTHER: EL84_SOVTEK_L2_PENT}
        scans = [dict(p, series_id=sid) for sid, name in records.items() for p in real_points(name)
                 if p["ug2"] > 240.0]
        self.measured = {sid: Counter(_place(p) for p in scans if p["series_id"] == sid and _watts(p) > LIMIT_W)
                         for sid in (self.ONE, self.OTHER)}
        computed = [dict(p, series_id=self.MODEL) for p in model.generate_scan(self.GRID)]
        assert all(self.measured.values()) and any(_watts(p) > LIMIT_W for p in computed)
        renderer = line_renderer()
        renderer.apply_ranges(0.0, 300.0, TOP_MA, -12.0, 0.0)
        renderer.render_plot_2d(
            scans + computed, SeriesShown(ids=(self.ONE, self.OTHER, self.MODEL), models={self.MODEL}),
            models={self.MODEL: model}, grids={self.MODEL: self.GRID},
            limits=TubeLimits(screens=dict.fromkeys(limited, ScreenLimit(LIMIT_W)), fitted_to={self.MODEL: fitted_to}))
        return renderer

    def test_are_not_marked(self) -> None:
        renderer = self._drawn(self.ONE)
        assert _marks(renderer.plot) == self.measured[self.ONE] + self.measured[self.OTHER]
        renderer.set_sid_visibility({self.ONE, self.MODEL})
        assert _marks(renderer.plot) == self.measured[self.ONE]

    @pytest.mark.parametrize("fitted_to, there", [(ONE, True), (OTHER, False)])
    def test_leave_the_region_of_their_own_tube_where_it_is(self, fitted_to: int, there: bool) -> None:
        """... and over those of another tube it would say what is not so."""
        renderer = self._drawn(fitted_to)
        renderer.set_sid_visibility({self.ONE, self.MODEL})
        _leave(renderer, 250.0)
        assert (_region(renderer.plot) is not None) is there
        # at another screen voltage they are others, whosever they be
        _leave(renderer, 200.0, 250.0)
        assert _region(renderer.plot) is None
        renderer.set_sid_visibility({self.ONE})
        assert _region(renderer.plot) is not None

    def test_left_alone_they_have_no_region_and_the_plot_says_why(self) -> None:
        renderer = self._drawn(self.ONE)
        renderer.set_sid_visibility({self.MODEL})
        for levels in ((200.0, 250.0), (250.0,)):
            _leave(renderer, *levels)
            assert not _marks(renderer.plot) and _region(renderer.plot) is None
            assert _words(renderer.plot) == t("plot.Pg2_measured_only")
        # (hidden as well it is not the reason why nothing is there)
        renderer.set_sid_visibility(set())
        assert _words(renderer.plot) == ""
        renderer.set_sid_visibility({self.MODEL})
        renderer.remove_series_items({self.MODEL})
        assert _words(renderer.plot) == ""
        # (that of a tube without a limit has nothing to say)
        renderer = self._drawn(self.ONE, limited=(self.OTHER,))
        renderer.set_sid_visibility({self.MODEL})
        assert _words(renderer.plot) == ""


class TestTheWordsOverThePlot:

    def test_they_name_the_limit_and_the_screen_voltage_as_its_list_does(self) -> None:
        """The curves read 249 V, and the list of the levels calls them 250."""
        renderer, points = _drawn(EL84_SOVTEK_L1_PENT)
        assert {round(p["ug2"]) for p in points if p["ug2"] > 240.0} == {249}
        for level in (200.0, 250.0):
            _leave(renderer, level)
            said = _words(renderer.plot)
            assert t("plot.Pg2_over_limit", limit="2") in said and f"{level:.0f}" in said
        tied, _points = _drawn(EL84_SOVTEK_L1_TRI, tied=True)
        assert _words(tied.plot) == t("plot.Pg2_over_limit", limit="2")

    def test_they_name_a_tube_the_window_does_not(self) -> None:
        renderer = line_renderer()
        points = [dict(p, series_id=1) for p in real_points(EL84_SOVTEK_L1_TRI)]
        renderer.render_plot_2d(points, SeriesShown(following={1}, ids=(1,)),
                                limits=TubeLimits(screens={1: ScreenLimit(LIMIT_W, "6P14P")}))
        assert "6P14P" in _words(renderer.plot)

    def test_with_nothing_marked_they_say_why(self) -> None:
        """An empty plot reads as "all is well", and nobody may have measured
        the current of the screen."""
        renderer, points = _drawn(EL84_SOVTEK_L1_PENT)
        _leave(renderer, 100.0)
        assert _words(renderer.plot) == t("plot.Pg2_none_over")
        _leave(renderer)
        assert _words(renderer.plot) == ""
        unread = [{key: value for key, value in p.items() if key != "ig2"} for p in points]
        renderer = line_renderer()
        renderer.render_plot_2d(unread, limits=TubeLimits(screens={0: ScreenLimit(LIMIT_W)}))
        assert _words(renderer.plot) == t("plot.Pg2_not_measured")
        renderer.render_plot_2d(unread)
        assert _words(renderer.plot) == ""

    def test_of_a_lamp_whose_screen_nobody_read_they_say_so_beside_another(self) -> None:
        """A file of another program may have no screen current: beside a lamp that
        has its marks, or needs none, one without them read as within its limit."""
        read = [dict(p, series_id=1) for p in real_points(EL84_SOVTEK_L1_PENT)]
        unread = [{key: value for key, value in dict(p, series_id=2).items() if key != "ig2"} for p in read]
        renderer = line_renderer()
        renderer.render_plot_2d(read + unread, SeriesShown(ids=(1, 2)),
                                limits=TubeLimits(screens=dict.fromkeys((1, 2), ScreenLimit(LIMIT_W))))
        _leave(renderer, 100.0)
        assert _words(renderer.plot) == PARTS_SEPARATOR.join((t("plot.Pg2_none_over"), t("plot.Pg2_not_on_all")))
        _leave(renderer, 250.0)
        assert _marks(renderer.plot) and _words(renderer.plot) == t("plot.Pg2_not_on_all")
        renderer.set_sid_visibility({2})
        assert _words(renderer.plot) == t("plot.Pg2_not_measured")

    @pytest.mark.smoke_ui
    def test_of_a_triode_nothing_is_said(self, window: MainWindow) -> None:
        """Its box is put away as it stood, and the field behind it holds the
        limit of the tube chosen before."""
        window.lamp_combo.setCurrentText("EL84")
        window.pg2_max_cb.setChecked(True)
        window.lamp_combo.setCurrentText("6S19P")
        points = [dict(p, series_id=1, lamp_type="6S19P", lamp_id="L1") for p in real_points("triode_6S19P_real.json")]
        window._on_compare_show_main_plot(points, {1: "one"}, {}, {1: True})
        assert window.pg2_max_cb.isChecked() and window.pg2_max_input.value() > 0.0
        assert _words(window.plot) == ""

    @staticmethod
    def _box(renderer: PlotRenderer) -> QRectF:
        """Where they stand on the plot, volts and milliamperes."""
        view = renderer.plot.getPlotItem().getViewBox()
        return view.mapSceneToView(_note(renderer.plot).sceneBoundingRect()).boundingRect()

    def test_they_stand_over_what_is_in_sight_of_the_region(self, qapp: QApplication) -> None:
        renderer, _points = _drawn(EL84_SOVTEK_L1_TRI, tied=True, top_ma=100.0)
        plot = renderer.plot
        plot.resize(900, 500)
        plot.show()

        def at_the_top() -> List[int]:
            _volts, (_bottom, top) = plot.getPlotItem().getViewBox().viewRange()
            return [ua for ua in range(0, 301) if _region(plot).contains(QPointF(ua, 0.999 * top))]

        # (the screen takes the more the higher the anode stands: on the left the
        # region begins over the plot)
        assert at_the_top()[0] > 100 and at_the_top()[-1] >= 299
        for left, right in ((0.0, 300.0), (100.0, 220.0), (200.0, 300.0)):
            plot.setXRange(left, right, padding=0.0)
            qapp.processEvents()
            seen = [ua for ua in at_the_top() if left <= ua <= right]
            box = self._box(renderer)
            assert box.left() < (seen[0] + seen[-1]) / 2.0 < box.right(), (left, right)
            assert left <= box.left() and box.right() <= right
        # ... and with nothing of it in sight they would be of something else
        plot.setXRange(0.0, at_the_top()[0] - 20.0, padding=0.0)
        qapp.processEvents()
        assert _words(plot) == ""
        plot.setXRange(0.0, 300.0, padding=0.0)
        assert _words(plot)

    def test_their_letters_are_those_of_the_labels(self) -> None:
        renderer, _points = _drawn(EL84_SOVTEK_L1_PENT)

        def height(look: PlotLook) -> float:
            renderer.apply_look(look)
            _leave(renderer, 200.0)
            _leave(renderer, 250.0)
            return _note(renderer.plot).item.boundingRect().height()

        usual = height(PlotLook())
        assert height(PlotLook(font_pt=2 * PlotLook().font_pt)) > 1.5 * usual
        assert height(PlotLook()) == usual


class TestWhatIsPutOnThePlot:

    def test_all_of_it_is_given_back(self) -> None:
        """Whoever draws the limits anew takes off what the last drawing gave."""
        plot = pg.PlotWidget()
        points = [dict(p, series_id=0) for p in real_points(EL84_SOVTEK_L1_TRI)]
        marks = ScreenPowerMarks(plot, LineFilters(), LineStyle(), RendererContext())
        marks.take(Groups2D.of(points, {0}, [], UG1_CLUSTER_THR, UG2_CLUSTER_THR, {}),
                   TubeLimits(screens={0: ScreenLimit(LIMIT_W)}), {0})
        before = list(plot.getPlotItem().items)
        given = marks.draw()
        assert len(given) == 4 and [item for item in plot.getPlotItem().items if item not in before] == given


class TestToTheEdgesOfThePlot:

    def test_more_anode_current_is_over_the_limit_up_to_the_top(self) -> None:
        """It ended level with the hottest curve, and the plot above read as
        allowed."""
        renderer, points = _drawn(EL84_SOVTEK_L1_PENT)
        _leave(renderer, 250.0)
        hottest = max(p["ia"] for p in points if abs(p["ug2"] - 250.0) < 3.0)
        assert hottest < 0.9 * TOP_MA
        for ia in (hottest + 1.0, TOP_MA):
            assert _region(renderer.plot).contains(QPointF(150.0, ia))
        renderer.apply_ia_axis(2.0 * TOP_MA)
        assert _region(renderer.plot).contains(QPointF(150.0, 2.0 * TOP_MA))

    @pytest.mark.parametrize("name, level, limit_w, taken", [
        (EL84_SOVTEK_L1_PENT, 250.0, LIMIT_W, lambda ua: ua > 95.0),
        (EL84_ER_L1_PENT, 200.0, LIMIT_W, lambda ua: ua > 95.0),
        (EL84_SOVTEK_L1_PENT, 250.0, LIMIT_W, lambda ua: ua < 155.0),
        (EL84_SOVTEK_L1_TRI, None, 1.2, lambda ua: ua < 155.0),
        (EL84_SOVTEK_L1_TRI, None, LIMIT_W, lambda ua: ua < 255.0),
    ], ids=["from 100 V on", "another lamp", "up to 150 V", "tied up to 150 V", "tied up to 250 V"])
    def test_past_the_ends_of_a_scan_no_overload_looks_allowed(
            self, name: str, level: Optional[float], limit_w: float, taken: Callable[[float], bool]) -> None:
        """A scan that begins at 100 V has no curve on the left of it, and a
        level line there let a screen take half as much again as it may. What the
        whole scan read there says which side is which."""
        renderer, points = _drawn(name, tied=level is None, limit_w=limit_w, taken=taken)
        if level is not None:
            _leave(renderer, level)
            points = [p for p in points if abs(p["ug2"] - level) < 3.0]
        region = _region(renderer.plot)
        beyond = [p for p in points if not taken(p["ua"]) and p["ua"] > 1.0]
        over = [p for p in beyond if _watts(p) > (1.0 + NEAR) * limit_w]
        assert len(over) > 3 and all(region.contains(QPointF(p["ua"], p["ia"])) for p in over)
        # ... and it is no wall: a screen that keeps well under its limit is let be
        cool = [p for p in beyond if _watts(p) < 0.7 * limit_w]
        assert len(cool) > 3 and sum(region.contains(QPointF(p["ua"], p["ia"])) for p in cool) < 0.15 * len(cool)


class TestTheScanUnderWay:

    def test_the_marks_come_with_its_curves(self) -> None:
        """A curve comes as it is measured: left without its marks it read as one
        within the limit."""
        renderer = line_renderer()
        renderer.apply_ranges(0.0, 300.0, 100.0, -12.0, 0.0)
        limits = TubeLimits(screens={0: ScreenLimit(LIMIT_W)})
        points = [dict(p, series_id=0) for p in real_points(EL84_SOVTEK_L1_PENT) if p["ug2"] > 210.0]
        curves: Dict[Tuple[int, int], List[Dict]] = {}
        for point in points:
            curves.setdefault((round(point["ug2"], -1), round(point["ug1"])), []).append(point)
        taken: List[Dict] = []
        met = 0
        for (screen, grid), curve in curves.items():
            taken += curve
            renderer.render_curve_incremental(curve, taken, {"ug1": float(grid), "ug2": float(screen)}, False, set(),
                                              limits=limits)
            expected = Counter(_place(p) for p in taken if _watts(p) > LIMIT_W)
            assert _marks(renderer.plot) == expected
            met += bool(expected)
        assert 0 < met < len(curves)

    def test_a_scan_with_the_screen_on_the_anode_has_its_region_as_it_goes(self) -> None:
        """Its curves are of one family, though the screen reads another voltage
        at every point of them."""
        renderer = line_renderer()
        renderer.apply_ranges(0.0, 300.0, TOP_MA, -12.0, 0.0)
        renderer.track_sids = {0}
        points = [dict(p, series_id=0) for p in real_points(EL84_SOVTEK_L1_TRI)]
        taken: List[Dict] = []
        for grid in sorted({round(p["ug1"]) for p in points}):
            curve = [p for p in points if round(p["ug1"]) == grid]
            taken += curve
            renderer.render_curve_incremental(curve, taken, {"ug1": float(grid), "ug2": 0.0}, False, set(),
                                              limits=TubeLimits(screens={0: ScreenLimit(LIMIT_W)}))
        region = _region(renderer.plot)
        assert region is not None
        assert all(region.contains(QPointF(p["ua"], p["ia"])) for p in points if _watts(p) > (1.0 + NEAR) * LIMIT_W)

    @pytest.mark.smoke_ui
    def test_the_window_asks_for_them(self, window: MainWindow) -> None:
        window.lamp_combo.setCurrentText("EL84")
        window.pg2_max_cb.setChecked(True)
        plots = window.plot_mgr
        plots.scan_tube_type = "EL84"
        plots.set_scan_ug2_track(False)
        points = [dict(p, series_id=0) for p in real_points(EL84_SOVTEK_L1_PENT)
                  if p["ug2"] > 240.0 and -9.5 < p["ug1"] < -7.5]
        plots.points = list(points)
        plots.current_curve_points = list(points)
        plots.render_curve_incremental({"ug1": -8.0, "ug2": 250.0})
        assert _marks(window.plot) == Counter(_place(p) for p in points if _watts(p) > LIMIT_W)
        assert _marks(window.plot)
