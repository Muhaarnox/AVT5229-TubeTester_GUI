"""What the plots of the Compare tab say: which curve is whose and of what.

The plot of the ticked measurements: the names of its curves lay one on another
and were cut at the edge, "-8.1V" for a grid set to -8; the line styles of the
screen levels came round after five, and a triode was drawn in the one of the
first; two rows of the table ten apart were of one colour. The window of the
difference said neither which tube was taken from which nor at what screen
voltage, and showed ten per cent of difference where the reading makes one
step. The trend of a lamp never had the current it is titled with, and joined
a pentode with the same tube tied as a triode.
"""
from __future__ import annotations

from itertools import combinations
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pyqtgraph as pg
import pytest
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication, QColorDialog, QDialog, QLabel

from app.compare_tab import CompareTab
from app.compare_table import _COL_COLOR
from app.compare_words import legend_names
from app.plotting.curve_labels import _SHARED_MARGIN_PX
from app.plotting.legend import LEGEND_MODE_KEYS
from i18n_setup import t
from lm19.config import LampConfig, find_lamp, load_lamps
from lm19.constants import (
    TOPOLOGY_PENTODE, TOPOLOGY_TRIODE_CONNECTED,
)
from lm19.plot_style import COLOR_ZONE, LEVEL_DASHES, SERIES_PALETTE
from lm19.quality import DELTA_SHARE_FROM_MA
from tests._plots import curves_on, is_whole
from tests._tubes_to_match import anode_current, compare_tab, measurement, scan, told  # noqa: F401

pytestmark = pytest.mark.usefixtures("qapp")

# ── module local constants ──
NINE_SCREENS_V = tuple(range(100, 301, 25))
GRIDS_V = (-10.0, -8.0, -6.0)
ANODES_V = tuple(range(50, 301, 50))
SIZE = QRectF(0.0, 0.0, 1300.0, 420.0)


def _as_read(points: List[Dict]) -> List[Dict]:
    """A tester holds the grid a few hundredths of a volt below its setting,
    at one level a little more than at the next."""
    return [dict(p, ug1=round(p["ug1"] - (0.04 if p["ua"] < 200.0 else 0.03)
                              - 0.01 * (round(5.0 * abs(p["ug1"])) % 4), 2)) for p in points]


def _tied(lamp: str, *, day: int = 1, offset: float = 0.0, **run: Any) -> Dict:
    points = [dict(p, ug2=p["ua"] + offset, ia=anode_current(p["ua"], p["ug1"], max(p["ua"] + offset, 1.0)))
              for p in scan(GRIDS_V, ANODES_V, ug2=None)]
    return measurement(lamp, points, day=day, mode=TOPOLOGY_TRIODE_CONNECTED, **run)


def _pentode(lamp: str, screens: Tuple[float, ...] = (250.0,), grids: Tuple[float, ...] = GRIDS_V,
             strength: float = 1.0, **run: Any) -> Dict:
    return measurement(lamp, _as_read([p for screen in screens for p in scan(
        grids, ANODES_V, ug2=screen, strength=strength)]), **run)


def _tick(tab: CompareTab, *rows: int) -> None:
    for row in rows:
        tab.table.item(row, 0).setCheckState(Qt.CheckState.Checked)


def _legend(tab: CompareTab) -> Dict[str, Any]:
    return {label.text: pg.mkPen(sample.item.opts["pen"])
            for sample, label in tab.curves.plot.getPlotItem().legend.items}


def _pattern(pen: Any) -> Tuple:
    return (pen.style(), *pen.dashPattern())


class TestThePlotOfTheTicked:

    def test_every_screen_level_is_drawn_in_a_line_of_its_own(self) -> None:
        tab = compare_tab([_pentode("L1", NINE_SCREENS_V)])
        _tick(tab, 0)
        gray = pg.mkColor(COLOR_ZONE).name()
        of_levels = {text: _pattern(pen) for text, pen in _legend(tab).items()
                     if pen.color().name() == gray}
        assert list(of_levels) == [t("plot.Legend_screen_levels", levels=f"{v}") for v in NINE_SCREENS_V]
        assert len(set(of_levels.values())) == len(NINE_SCREENS_V)
        # ... and the curves are drawn as the legend says
        assert {_pattern(pg.mkPen(curve.opts["pen"])) for curve in curves_on(tab.curves.plot)} == set(of_levels.values())
        assert len(LEVEL_DASHES) > len(NINE_SCREENS_V)      # (one is left for the tubes without)

    def test_the_curves_of_a_level_are_one_line_parted_by_gaps(self) -> None:
        """A line each, four large scans kept the window deaf for four seconds:
        the time goes with the lines, not with the points."""
        tab = compare_tab([_pentode("L1", (150.0, 250.0)), _tied("L2")])
        _tick(tab, 0, 1)
        curves = curves_on(tab.curves.plot)
        assert sorted((len(curve.x), *sorted(set(curve.x))) for curve in curves) == [
            (len(ANODES_V), *ANODES_V)] * (3 * len(GRIDS_V))
        with_points = [item for item in tab.curves.plot.listDataItems()
                       if item.getData()[0] is not None and len(item.getData()[0])]
        assert len(with_points) == 3 and all(item.opts["connect"] == "finite" for item in with_points)

    def test_a_solid_line_is_a_tube_without_levels_where_there_is_one(self) -> None:
        tab = compare_tab([_pentode("L1", NINE_SCREENS_V), _tied("L2")])
        _tick(tab, 0, 1)
        color = {row: tab.table.item(row, _COL_COLOR).text() for row in (0, 1)}
        solid = [pg.mkPen(curve.opts["pen"]).color().name() for curve in curves_on(tab.curves.plot)
                 if pg.mkPen(curve.opts["pen"]).style() == Qt.PenStyle.SolidLine]
        assert set(solid) == {color[1]} and len(solid) == len(GRIDS_V)
        patterns = {_pattern(pen) for text, pen in _legend(tab).items() if "Ug2" in text}
        assert len(patterns) == len(NINE_SCREENS_V)

    def _shown(self, tab: CompareTab) -> Dict[str, List[Tuple[QRectF, str]]]:
        """The names on the plot at a size of the window: the room of the text
        and the colour of each."""
        plot_item = tab.curves.plot.getPlotItem()
        plot_item.setGeometry(SIZE)
        plot_item.layout.activate()
        tab.curves.end_labels.lay_out()
        found: Dict[str, List[Tuple[QRectF, str]]] = {}
        for label in tab.curves.end_labels.shown():
            room = label.sceneBoundingRect().adjusted(0, _SHARED_MARGIN_PX, 0, -_SHARED_MARGIN_PX)
            found.setdefault(label.toPlainText(), []).append((room, label.color.name()))
        return found

    def test_the_names_of_the_curves_lie_on_nothing_and_are_whole(self) -> None:
        tab = compare_tab([_pentode("L1"), _pentode("L2", strength=0.97)])
        _tick(tab, 0, 1)
        shown = self._shown(tab)
        volts = t("common.V")
        # the curves of the two end together, a voltage at a time; the uppermost
        # says its screen too
        assert {text: len(at) for text, at in shown.items()} == {
            f"−6 {volts} · 250 {volts}": 1, f"−8 {volts}": 1, f"−10 {volts}": 1}
        rooms = [room for at in shown.values() for room, _color in at]
        view = tab.curves.plot.getPlotItem().getViewBox().sceneBoundingRect()
        assert all(view.contains(room) for room in rooms)
        legend = tab.curves.legend.sceneBoundingRect()
        for one, other in [*combinations(rooms, 2), *((room, legend) for room in rooms)]:
            both = one.intersected(other)
            assert both.width() * both.height() < 1.0

    def test_a_name_makes_way_for_the_legend_put_over_it(self) -> None:
        tab = compare_tab([_pentode("L1"), _pentode("L2", strength=0.97)])
        _tick(tab, 0, 1)
        room, _color = next(iter(self._shown(tab).values()))[0]
        legend = tab.curves.legend
        # (as a hand drags it there)
        legend.autoAnchor(legend.parentItem().mapFromScene(room.topRight()) - QPointF(legend.width() / 2.0, 0.0))
        covered = legend.sceneBoundingRect()
        assert covered.contains(room.center())
        for at in self._shown(tab).values():
            for room, _color in at:
                both = room.intersected(tab.curves.legend.sceneBoundingRect())
                assert both.width() * both.height() < 1.0
        assert tab.curves.legend.sceneBoundingRect() == covered

    def test_a_grid_stepped_by_two_tenths_keeps_its_curves(self) -> None:
        """Levels nearer than the usual spread of one were taken in pairs, on
        the plot, under the marker and in the check for dead data alike."""
        grids = (-1.0, -0.8, -0.6, -0.4)
        tab = compare_tab([_pentode("L1", grids=grids)])
        _tick(tab, 0)
        assert [len(curve.x) for curve in curves_on(tab.curves.plot)] == [len(ANODES_V)] * len(grids)
        assert {round(float(curve.extra["Ug1"][0]), 2) for curve in tab.curves.marker._curves} == set(grids)
        assert len(self._shown(tab)) == len(grids)

    def test_a_long_legend_goes_in_two_columns(self) -> None:
        tab = compare_tab([_pentode("L1", NINE_SCREENS_V)])
        _tick(tab, 0)
        assert tab.curves.legend.columnCount == 2
        tab.table.item(0, 0).setCheckState(Qt.CheckState.Unchecked)
        tab.rows.entries.append(_pentode("L2"))
        tab.rows.render()
        _tick(tab, 1)
        assert tab.curves.legend.columnCount == 1


class TestTheColoursOfTheTicked:

    def _colors(self, tab: CompareTab, *rows: int) -> List[str]:
        return [tab.table.item(row, _COL_COLOR).text() for row in rows]

    @pytest.fixture
    def tab(self) -> CompareTab:
        """The colours come round after as many rows as there are of them."""
        rows = 2 * len(SERIES_PALETTE) + 1
        return compare_tab([_pentode(f"L{n}", day=1 + n) for n in range(rows)])

    def test_two_rows_shown_together_are_told_apart(self, tab: CompareTab) -> None:
        twins = (0, len(SERIES_PALETTE), 2 * len(SERIES_PALETTE))
        assert len(set(self._colors(tab, *twins))) == 1
        _tick(tab, *twins)
        colors = self._colors(tab, *twins)
        assert len(set(colors)) == 3 and set(colors) <= set(SERIES_PALETTE)
        assert colors[0] == SERIES_PALETTE[0], "the first keeps its colour"
        assert {pg.mkPen(curve.opts["pen"]).color().name() for curve in curves_on(tab.curves.plot)} == set(colors)

    def test_on_the_main_plots_too(self, tab: CompareTab) -> None:
        sent: List[Tuple] = []
        tab.show_on_main_plot.connect(lambda *given: sent.append(given))
        tab.table.selectRow(0)
        tab.table.setSelectionMode(tab.table.SelectionMode.MultiSelection)
        tab.table.selectRow(len(SERIES_PALETTE))
        tab._show_selected_on_main_plot()
        ((_points, _labels, colors, _tracks, _meta),) = sent
        assert len(colors) == 2 and len(set(colors.values())) == 2

    def test_a_colour_the_user_has_picked_stays(
            self, tab: CompareTab, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(QColorDialog, "getColor", staticmethod(
            lambda *_a, **_k: QColor(SERIES_PALETTE[0])))
        tab.rows._edit_color(1, _COL_COLOR)
        _tick(tab, 0, 1)
        assert self._colors(tab, 0, 1) == [SERIES_PALETTE[0]] * 2


@pytest.fixture
def dialogs(monkeypatch: pytest.MonkeyPatch) -> List[QDialog]:
    """The windows that were opened, instead of a user before them."""
    opened: List[QDialog] = []
    monkeypatch.setattr(QDialog, "exec", lambda dialog: opened.append(dialog) or 0)
    return opened


def _plots(dialog: QDialog) -> List[pg.PlotWidget]:
    return dialog.findChildren(pg.PlotWidget)


def _said(dialog: QDialog) -> str:
    return "\n".join(label.text() for label in dialog.findChildren(QLabel))


class TestTheDifferenceOfTwo:

    def test_which_less_which_and_at_which_screen(self, dialogs: List[QDialog]) -> None:
        tab = compare_tab([_pentode("L1", (150.0, 250.0)), _pentode("L2", (150.0, 250.0), strength=0.9)])
        _tick(tab, 0, 1)
        tab._show_matching()
        (dialog,) = dialogs
        in_ma, in_percent = _plots(dialog)
        first, second = legend_names(tab.rows.entries)
        assert t("plot.Delta_Ia_of", a=first, b=second) in in_ma.getPlotItem().titleLabel.text
        # the first draws more: above zero
        assert all(curve.y.min() >= 0.0 for curve in curves_on(in_ma))
        # a colour a screen voltage, said in the window and alike on both plots
        colors = {pg.mkPen(curve.opts["pen"]).color().name() for curve in curves_on(in_ma)}
        assert len(colors) == 2 == len(curves_on(in_ma)) // len(GRIDS_V)
        assert colors == {pg.mkPen(curve.opts["pen"]).color().name() for curve in curves_on(in_percent)}
        said = _said(dialog)
        for color in colors:
            assert color in said
        assert f"150 {t('common.V')}" in said and f"250 {t('common.V')}" in said

    def test_a_long_title_leaves_the_plot_in_the_window(
            self, dialogs: List[QDialog], qapp: QApplication) -> None:
        """What the shares are of takes a line longer than the plot is wide,
        and so do two runs of one lamp with names of their own."""
        runs = [_pentode("L1", day=day) for day in (1, 2)]
        for run, name in zip(runs, ("before the repair of the supply", "thirty minutes warm")):
            run["name"] = run["data"]["name"] = f"6P14P-ER Pentod 1-11, the second bench, {name}"
        tab = compare_tab(runs)
        _tick(tab, 0, 1)
        tab._show_matching()
        dialogs[0].show()
        qapp.processEvents()
        assert [is_whole(plot) for plot in _plots(dialogs[0])] == [True, True]

    def test_of_a_current_too_small_there_is_no_share(self, dialogs: List[QDialog]) -> None:
        """One step of the reading is ten per cent of 0.1 mA: two tubes that
        read alike to a step stood ten per cent apart there."""
        tab = compare_tab([_tied("L1"), _tied("L2")])
        for p in tab.rows.entries[1]["points"]:
            p["ia"] += 0.01
        _tick(tab, 0, 1)
        tab._show_matching()
        in_ma, in_percent = _plots(dialogs[0])
        shares = np.concatenate([item.getOriginalDataset()[1] for item in in_percent.listDataItems()
                                 if item.getData()[0] is not None])
        assert np.isnan(shares).any() and np.isfinite(shares).any()
        assert np.nanmax(np.abs(shares)) <= 100.0 * 0.01 / DELTA_SHARE_FROM_MA + 1e-6
        # with no screen level of its own a curve has a colour of its own
        assert len({pg.mkPen(curve.opts["pen"]).color().name() for curve in curves_on(in_ma)}) == len(GRIDS_V)
        assert t("plot.Delta_colors") not in _said(dialogs[0])


class TestTheTrendOfALamp:

    @pytest.fixture
    def lamps(self) -> List[LampConfig]:
        return load_lamps()

    def _trend(self, lamps: List[LampConfig], *entries: Dict) -> CompareTab:
        tab = compare_tab(entries, get_lamps=lambda: lamps)
        _tick(tab, *range(len(entries)))
        tab._show_aging_trend()
        return tab

    @staticmethod
    def _lines(plot: pg.PlotWidget) -> List[Tuple[str, List[Tuple[float, float]]]]:
        """The lines of a plot of the trend: colour and points."""
        return [(pg.mkPen(item.opts["pen"]).color().name(), list(zip(*item.getOriginalDataset())))
                for item in plot.listDataItems()]

    def test_a_line_for_each_section_of_a_double_tube(
            self, lamps: List[LampConfig], dialogs: List[QDialog]) -> None:
        """Two scans of one ECC82, a section each and two minutes apart, were
        one line, by which the tube had lost six per cent."""
        card = find_lamp(lamps, "ECC82")
        around = (card.ug1 - 1.0, card.ug1, card.ug1 + 1.0)
        runs = []
        for day, section, strength in ((1, 1, 1.0), (2, 2, 0.94), (3, 1, 0.98)):
            points = scan(around, (card.ua - 50.0, card.ua, card.ua + 50.0), strength=strength)
            run = measurement("L1", [{k: v for k, v in p.items() if k not in ("ug2", "ig2")} for p in points], day=day,
                              srk={"s": 2.2 * strength, "r": 7.7, "k": 17.0})
            run["lamp_type"] = "ECC82"
            run["data"] = {**(run.get("data") or {}), "scan": {"an": section}}
            runs.append(run)
        self._trend(lamps, *runs)
        of_ia, of_s = _plots(dialogs[0])
        for plot in (of_ia, of_s):
            assert sorted([x for x, _y in points] for _color, points in self._lines(plot)) == [[0, 2], [1]]
        assert all(t("report.Section", an=section) in _said(dialogs[0]) for section in (1, 2))

    def test_the_current_at_the_point_of_the_card(
            self, lamps: List[LampConfig], dialogs: List[QDialog]) -> None:
        card = find_lamp(lamps, "EL84")
        around = (card.ug1 - 1.0, card.ug1, card.ug1 + 1.0)
        runs = [measurement("L1", scan(around, (card.ua - 50.0, card.ua, card.ua + 50.0),
                                       ug2=card.ug2, strength=strength),
                            day=day, srk={"s": 11.0 * strength, "r": 38.0, "k": 400.0})
                for day, strength in ((1, 1.0), (2, 0.8))]
        self._trend(lamps, *runs)
        of_ia, of_s = _plots(dialogs[0])
        assert of_ia.getPlotItem().titleLabel.text == t("compare.Ia_at_op")
        ((_color, points),) = self._lines(of_ia)
        expected = anode_current(card.ua, card.ug1, card.ug2)
        assert points == [(0, pytest.approx(expected, rel=0.02)),
                          (1, pytest.approx(0.8 * expected, rel=0.02))]
        assert [value for _at, value in self._lines(of_s)[0][1]] == pytest.approx([11.0, 8.8])

    def test_a_connection_has_a_line_of_its_own(
            self, lamps: List[LampConfig], dialogs: List[QDialog]) -> None:
        """S "fell" from 11.3 to 8.4 in two days: of a pentode, and of the
        same tube with its screen fifty volts below the anode."""
        srk = [{"s": s, "r": 2.0, "k": 20.0} for s in (11.3, 11.5, 11.2, 8.4)]
        self._trend(lamps, _pentode("L1", day=1, srk=srk[0]), _tied("L1", day=2, srk=srk[1]),
                    _pentode("L1", day=3, srk=srk[2]), _tied("L1", day=4, offset=-50.0, srk=srk[3]))
        of_s = _plots(dialogs[0])[-1]
        lines = self._lines(of_s)
        assert [points for _color, points in lines] == [
            [(0, 11.3), (2, 11.2)], [(1, 11.5)], [(3, 8.4)]]
        assert len({color for color, _points in lines}) == 3
        said = _said(dialogs[0])
        for color, _points in lines:
            assert color in said
        tied = t(LEGEND_MODE_KEYS[TOPOLOGY_TRIODE_CONNECTED])
        assert t(LEGEND_MODE_KEYS[TOPOLOGY_PENTODE]) in said
        assert tied in said and f"{tied} · Ug2 = Ua −50 {t('common.V')}" in said

    def test_what_is_not_on_the_plots_is_said(
            self, lamps: List[LampConfig], dialogs: List[QDialog]) -> None:
        """A scan without S/R/K, or one short of the point, went unseen."""
        srk: Optional[Dict] = {"s": 11.3, "r": 38.0, "k": 430.0}
        self._trend(lamps, _pentode("L1", day=1, srk=srk), _pentode("L1", day=2),
                    measurement("L1", scan(GRIDS_V, (50.0, 100.0)), day=3))
        said = _said(dialogs[0])
        assert t("compare.Aging_without_srk", count=2, total=3) in said
        assert t("compare.Aging_without_ia", count=1, total=3) in said

    def test_with_nothing_to_draw_the_window_says_so(
            self, lamps: List[LampConfig], dialogs: List[QDialog]) -> None:
        self._trend(lamps, measurement("L1", scan(GRIDS_V, (50.0, 100.0)), day=1),
                    _tied("L1", day=2, offset=-50.0))
        assert not _plots(dialogs[0])
        assert t("msg.No_aging_data") in _said(dialogs[0])
        # (and tells no colours of lines that are not there)
        assert SERIES_PALETTE[0] not in _said(dialogs[0])
