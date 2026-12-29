"""The limit lines and the zone of the 2D plot, as they are drawn.

A limit of the anode voltage is a dashed upright line in the colour of a
limit, the danger fill beyond it to the edge of the view; a limit of the
anode current a level line with the fill above it; the anode power a
hyperbola with the fill above it. A limit that is not set, not positive or
beyond the view draws nothing. The zone of S/R/K is two dashed upright
lines. None of them moves the view: they are drawn at every redraw, and the
user may have zoomed.
"""
from __future__ import annotations

from typing import Any, Iterator, List

import pyqtgraph as pg
import pytest
from PySide6.QtWidgets import QApplication

from app.plotting.overlays import (
    draw_ia_limit,
    draw_pa_hyperbola,
    draw_ua_limit,
    draw_zone_rect,
)
from lm19.plot_style import COLOR_LIMIT, COLOR_ZONE, DANGER_FILL_ALPHA

# the view the overlays are drawn into: anode 0-400 V, current 0-100 mA
UA_VIEW = (0.0, 400.0)
IA_VIEW = (0.0, 100.0)


@pytest.fixture
def plot(qapp: QApplication) -> Iterator[pg.PlotWidget]:
    made = pg.PlotWidget()
    made.getPlotItem().getViewBox().setRange(xRange=UA_VIEW, yRange=IA_VIEW, padding=0)
    yield made
    made.close()


def _items(plot: pg.PlotWidget, kind: type) -> List[Any]:
    return [item for item in plot.getPlotItem().items if isinstance(item, kind)]


def _is_danger(fill: pg.FillBetweenItem) -> bool:
    colour, limit = fill.brush().color(), pg.mkColor(COLOR_LIMIT)
    return (colour.rgb(), colour.alpha()) == (limit.rgb(), DANGER_FILL_ALPHA)


def _bounds(fill: pg.FillBetweenItem) -> List[List[float]]:
    """The x and y spans of the two curves the fill lies between."""
    spans = []
    for curve in fill.curves:
        xs, ys = curve.getData()
        spans.append([float(min(xs)), float(max(xs)), float(min(ys)), float(max(ys))])
    return spans


class TestTheLimitOfTheAnodeVoltage:

    def test_a_line_at_it_and_the_danger_beyond_it(self, plot) -> None:
        draw_ua_limit(plot, 300.0)
        line, = _items(plot, pg.InfiniteLine)
        assert (line.value(), line.angle) == (300.0, 90)
        assert line.pen.color().rgb() == pg.mkColor(COLOR_LIMIT).rgb()
        fill, = _items(plot, pg.FillBetweenItem)
        assert _is_danger(fill)
        assert _bounds(fill) == [[300.0, 300.0, *IA_VIEW], [400.0, 400.0, *IA_VIEW]]

    @pytest.mark.parametrize("limit", [None, 0.0, -50.0, UA_VIEW[1], 450.0],
                             ids=["not set", "zero", "negative", "at the edge", "beyond"])
    def test_none_drawn(self, plot, limit) -> None:
        draw_ua_limit(plot, limit)
        assert _items(plot, pg.InfiniteLine) == []
        assert _items(plot, pg.FillBetweenItem) == []

    def test_just_inside_the_edge_it_is_drawn(self, plot) -> None:
        draw_ua_limit(plot, UA_VIEW[1] - 0.5)
        assert len(_items(plot, pg.InfiniteLine)) == 1


class TestTheLimitOfTheAnodeCurrent:

    def test_a_level_line_at_it_and_the_danger_above_it(self, plot) -> None:
        draw_ia_limit(plot, 60.0)
        line, = _items(plot, pg.InfiniteLine)
        assert (line.value(), line.angle) == (60.0, 0)
        fill, = _items(plot, pg.FillBetweenItem)
        assert _is_danger(fill)
        assert _bounds(fill) == [[*UA_VIEW, 60.0, 60.0], [*UA_VIEW, 100.0, 100.0]]

    @pytest.mark.parametrize("limit", [None, 0.0, IA_VIEW[1], 120.0],
                             ids=["not set", "zero", "at the edge", "beyond"])
    def test_none_drawn(self, plot, limit) -> None:
        draw_ia_limit(plot, limit)
        assert _items(plot, pg.InfiniteLine) == []
        assert _items(plot, pg.FillBetweenItem) == []


class TestTheLimitOfTheAnodePower:

    def test_the_danger_lies_above_the_hyperbola(self, plot) -> None:
        """12 W: 120 mA at 100 V is off the view, 30 mA at 400 V."""
        draw_pa_hyperbola(plot, 12.0)
        fill, = _items(plot, pg.FillBetweenItem)
        assert _is_danger(fill)
        xs, ys = fill.curves[0].getData()
        assert list(ys) == pytest.approx([min(12.0e3 / x, IA_VIEW[1]) for x in xs])
        assert set(fill.curves[1].getData()[1]) == {IA_VIEW[1]}

    @pytest.mark.parametrize("limit", [None, 0.0], ids=["not set", "zero"])
    def test_none_drawn(self, plot, limit) -> None:
        draw_pa_hyperbola(plot, limit)
        assert _items(plot, pg.FillBetweenItem) == []


class TestTheZoneOfSrk:

    def test_two_lines(self, plot) -> None:
        draw_zone_rect(plot, {"ua_min": 150.0, "ua_max": 250.0})
        lines = _items(plot, pg.InfiniteLine)
        assert sorted((line.value(), line.angle) for line in lines) == [
            (150.0, 90), (250.0, 90)]
        assert {line.pen.color().rgb() for line in lines} == {pg.mkColor(COLOR_ZONE).rgb()}

    @pytest.mark.parametrize("zone", [None, {}, {"ua_min": 150.0}],
                             ids=["none", "empty", "one bound"])
    def test_no_zone_draws_nothing(self, plot, zone) -> None:
        draw_zone_rect(plot, zone)
        assert _items(plot, pg.InfiniteLine) == []


class TestTheMarksAreNoData:

    @pytest.mark.parametrize("draw", [
        lambda plot: draw_pa_hyperbola(plot, 12.0, "EL84"),
        lambda plot: draw_ua_limit(plot, 300.0),
        lambda plot: draw_ia_limit(plot, 60.0),
        lambda plot: draw_zone_rect(plot, {"ua_min": 150.0, "ua_max": 450.0}),
    ], ids=["the anode power", "the anode voltage", "the anode current", "the zone"])
    def test_the_view_stands_and_all_there_is_is_the_curve(self, plot, draw) -> None:
        """"View all" of a plot is all of its curves: fitted to the marks of
        the limits, drawn to the edges of the last view, it would never come
        back from it."""
        box = plot.getPlotItem().getViewBox()
        plot.plot([100.0, 200.0], [10.0, 20.0])
        draw(plot)
        assert box.viewRange() == [list(UA_VIEW), list(IA_VIEW)]
        plot.getPlotItem().autoRange()
        (left, right), (bottom, top) = box.viewRange()
        assert 50.0 < left < 100.0 and 200.0 < right < 250.0
        assert 0.0 < bottom < 10.0 and 20.0 < top < 30.0
