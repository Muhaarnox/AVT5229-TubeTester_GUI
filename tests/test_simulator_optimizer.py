"""The optimizer and its Pareto plot, run on a measured tube.

The optimizer sweeps supply, bias and load over the measured family
and reports the trade-off between output power and distortion. Two
things have to hold for the picture to mean anything:

* the front really is a front -- no point on it is beaten on BOTH
  axes by some other point of the grid, and along it more power costs
  more distortion;
* what the plot draws is what the optimizer returned, and a click
  gives back the settings of the point under the cursor.

Measured data rather than synthetic curves, because a front computed
from a formula can be smooth in ways a scan never is: here the grid
is cut by the power limit and quantised by whole-volt setpoints.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Dict, List

import pytest


from tests._sim_rig import open_link, run_and_stamp, scan_settings
from lm19.amplifier.constants import (
    CIRCUIT_SE,
    HD_METHOD_5POINT,
    OPT_TARGET_BALANCED,
    OPT_TARGET_MIN_THD,
)
from lm19.optimizer import (
    OptimizerConstraints,
    optimize_measurements,
)
from lm19.scan.settings import ScanRange
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import FAST_SETTLE_SCALE, virtual_timebase

pytest.importorskip("PySide6")

TUBE = "6N6P"
UA = ScanRange(start=40.0, stop=280.0, step=20.0)
UG1 = ScanRange(start=-14.0, stop=-2.0, step=2.0)
TUBE_PA_MAX_W = 4.8
_SETTLE_S = 0.15

# A grid small enough to run in a test and wide enough to have a
# trade-off in it: several loads, several biases, one supply.
UB = 200.0
CONSTRAINTS = OptimizerConstraints(
    target=OPT_TARGET_BALANCED,
    pa_max_w=TUBE_PA_MAX_W,
    circuit=CIRCUIT_SE,
    hd_method=HD_METHOD_5POINT,
    ug1_range=(-12.0, -4.0),
    ra_range=(2.0, 20.0),
    ug1_steps=9,
    ra_steps=10,
)

_THD_CEILING_PCT = 70.0
_MW_PER_W = 1000.0
# Dominance is compared with a margin, so float noise on two equal
# points cannot read as one beating the other.
_DOMINANCE_EPS = 1e-9
# The refined swing may be trimmed, but a collapse to a whisper is
# how a minimum-distortion target is won without an amplifier.
_MIN_SWING_KEPT = 0.5
# Sampling stride for the blank-canvas check (see plot pins).
_PIXEL_SAMPLE_STRIDE = 11
# Floating-point slack on a limit that the optimizer itself applies.
_LIMIT_SLACK = 1.001
# Quantisation for comparing plotted coordinates with computed ones.
_COORD_NDIGITS = 6
_SAME_NUMBER_REL = 1e-6
# More colours than a blank canvas with a frame would show.
_MIN_DISTINCT_COLOURS = 3


@pytest.fixture(scope="module")
def points() -> List[Dict]:
    own = SimulatorSession()
    own.set_noise(False)
    with virtual_timebase(own, settle_scale=FAST_SETTLE_SCALE):
        link = open_link(own, TUBE, "L1")
        measured = run_and_stamp(link, scan_settings(
            ua=UA, ug1=UG1, is_triode=True,
            settle_s=_SETTLE_S, pa_max_w=TUBE_PA_MAX_W,
        ))
    assert measured, "the scan collected nothing"
    return measured


@pytest.fixture(scope="module")
def result(points):
    out = optimize_measurements(points, UB, CONSTRAINTS)
    assert out.error is None, out.error
    return out


class TestTheSweepFoundSomething:
    def test_the_grid_was_evaluated(self, result):
        assert result.grid_points, "the optimizer evaluated nothing"

    def test_some_points_are_usable(self, result):
        assert any(point.valid for point in result.grid_points)

    def test_a_best_point_was_chosen(self, result):
        assert result.best is not None
        assert result.best.valid

    def test_the_numbers_are_physical(self, result):
        for point in result.pareto_front:
            assert 0.0 < point.thd < _THD_CEILING_PCT, point.thd
            assert point.pout_mw > 0.0, point.pout_mw
            assert point.ra > 0.0

    def test_the_best_point_respects_the_power_limit(self, result):
        """A recommendation that melts the tube is not a recommendation."""
        best = result.best
        limit_mw = TUBE_PA_MAX_W * _MW_PER_W * _LIMIT_SLACK
        assert best.pa_mw <= limit_mw, (best.pa_mw, limit_mw)

    def test_the_reported_dissipation_matches_the_reported_point(self,
                                                                 result):
        """Pa is Ua x Ia at the very point the row shows, or it is noise."""
        for point in result.pareto_front:
            assert point.pa_mw == pytest.approx(point.ua_0 * point.ia_0,
                                                rel=_SAME_NUMBER_REL), point


class TestTheFrontIsAFront:
    def test_nothing_on_the_front_is_beaten_on_both_axes(self, result):
        """The defining property: more power AND less distortion."""
        front = result.pareto_front
        assert front, "no Pareto front"
        grid = [p for p in result.grid_points if p.valid]
        for candidate in front:
            for other in grid:
                beats = (other.pout_mw > candidate.pout_mw + _DOMINANCE_EPS
                         and other.thd < candidate.thd - _DOMINANCE_EPS)
                assert not beats, (
                    (candidate.pout_mw, candidate.thd),
                    (other.pout_mw, other.thd))

    def test_more_power_costs_more_distortion(self, result):
        """Along the front the trade-off is monotone, or it is not one."""
        ordered = sorted(result.pareto_front, key=lambda p: p.pout_mw)
        thd = [p.thd for p in ordered]
        assert thd == sorted(thd), thd

    def test_the_front_is_drawn_from_the_grid(self, result):
        grid = {(p.ug1, p.ra, p.half_swing) for p in result.grid_points}
        for point in result.pareto_front:
            assert (point.ug1, point.ra, point.half_swing) in grid

    def test_every_front_point_carries_its_method(self, result):
        """Each number shown has to say how it was obtained."""
        for point in result.pareto_front:
            assert point.hd_method, point


class TestRefinementImprovesWithoutCheating:
    """Least distortion is trivially won by turning the signal off."""

    @pytest.fixture(scope="class")
    def pair(self, points):
        from lm19.optimizer import refine_optimum

        constraints = replace(CONSTRAINTS, target=OPT_TARGET_MIN_THD)
        coarse = optimize_measurements(points, UB, constraints)
        assert coarse.best is not None
        refined = refine_optimum(coarse.best, points, None, constraints)
        assert refined is not None, "refinement produced nothing"
        return coarse.best, refined

    def test_the_refined_point_is_usable(self, pair):
        _, refined = pair
        assert refined.valid
        assert refined.thd > 0.0, "a distortion of exactly zero is not a result"
        assert refined.pout_mw > 0.0

    def test_the_signal_was_not_turned_down_to_win(self, pair):
        """The swing may shrink a little; it may not collapse."""
        coarse, refined = pair
        assert refined.half_swing > coarse.half_swing * _MIN_SWING_KEPT, (
            coarse.half_swing, refined.half_swing)

    def test_it_actually_improved_the_target(self, pair):
        coarse, refined = pair
        assert refined.thd <= coarse.thd, (coarse.thd, refined.thd)


class TestThePlotShowsTheResult:
    @pytest.fixture
    def tab(self, qapp, result):
        from app.amplifier_tab import AmplifierTab

        widget = AmplifierTab()
        widget.render_pareto(result)
        return widget

    def test_the_front_reaches_the_plot(self, tab, result):
        drawn = []
        for item in tab.pareto_plot.listDataItems():
            xs, ys = item.getData()
            if xs is None:
                continue
            drawn.append({(round(float(x), _COORD_NDIGITS),
                           round(float(y), _COORD_NDIGITS))
                          for x, y in zip(xs, ys)})
        expected = {(round(p.pout_mw / _MW_PER_W, _COORD_NDIGITS),
                     round(p.thd, _COORD_NDIGITS))
                    for p in result.pareto_front}
        assert any(expected <= series for series in drawn), (
            "the Pareto front is not among the plotted series")

    def test_the_axes_say_what_they_show(self, tab):
        item = tab.pareto_plot.getPlotItem()
        left = item.getAxis("left").labelText
        bottom = item.getAxis("bottom").labelText
        assert left.strip() and bottom.strip()
        assert "amp." not in left + bottom, (left, bottom)

    def test_the_picture_is_not_blank(self, tab):
        from app.export_manager import render_plot_pixmap

        pixmap = render_plot_pixmap(tab.pareto_plot)
        assert pixmap is not None and not pixmap.isNull()
        image = pixmap.toImage()
        colours = {image.pixel(x, y)
                   for x in range(0, image.width(),
                                  _PIXEL_SAMPLE_STRIDE)
                   for y in range(0, image.height(),
                                  _PIXEL_SAMPLE_STRIDE)}
        assert len(colours) >= _MIN_DISTINCT_COLOURS, len(colours)

    def test_a_click_returns_a_point_of_the_front(self, tab, result):
        """What the click hands back is a setting, not a pixel."""
        front = result.refined_pareto or result.pareto_front
        assert front, "nothing clickable"
        target = front[len(front) // 2]
        nearest = tab.pareto_plot.nearest_to(target.pout_mw / _MW_PER_W,
                                           target.thd)
        assert nearest is not None
        assert nearest.ra == pytest.approx(target.ra)
        assert nearest.ug1 == pytest.approx(target.ug1)
