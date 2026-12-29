"""The forecast of the next point of a sweep (``lm19/scan/forecast.py``):
the estimates, which limit an estimate crosses, and the shorter step that
ends a curve just below a limit.

The curves here follow the laws real tubes follow — a three-halves power
law for the triode, a knee and a plateau for the pentode — because the
point of a forecast is how far it is from what the tube then does.
"""
from __future__ import annotations

from dataclasses import fields
from types import SimpleNamespace
from typing import Dict, List, Sequence
from unittest.mock import MagicMock, patch

import pytest

from tests.scan_test_helpers import (
    ScanRange,
    _HEATER,
    _make_mock_client,
    _make_scan_settings,
    run_scan,
)
from lm19.scan import events, sweepers
from lm19.scan.approach import ceilings

from lm19.scan.forecast import (
    APPROACH_MIN_STEP_V,
    ANODE_AIM_SHARE,
    CROSSES_IA,
    CROSSES_IG2,
    CROSSES_PA,
    CROSSES_PG2,
    Limits,
    _baseline,
    crossing,
    extrapolated,
    grown_along,
    over_grid,
    predicted,
    scaled_from,
    shorter_step,
    value_at,
)
from lm19.scan.settings import (
    _PREDICT_MAX_OVER_LIMIT,
    _QUADRATIC_MIN_BASELINE_V,
)

# ── a triode of the 6N6P kind and a pentode of the EL84 kind ──
MU = 20.0
PERVEANCE = 2.2          # mA / V^1.5
PLATEAU_KNEE_V = 40.0    # the anode voltage scale of the pentode's knee
SCREEN_MU = 19.0


def triode_ia(ua: float, ug1: float) -> float:
    drive = ua / MU + ug1
    return PERVEANCE * drive ** 1.5 if drive > 0 else 0.0


def pentode_ia(ua: float, ug1: float, ug2: float = 250.0) -> float:
    drive = ug2 / SCREEN_MU + ug1
    if drive <= 0:
        return 0.0
    knee = ua / (ua + PLATEAU_KNEE_V)
    return 3.0 * drive ** 1.5 * knee * (1.0 + ua / 2000.0)


def curve(law, ug1: float, uas: List[float]) -> List[Dict]:
    return [{"ua": ua, "ug1": ug1, "ia": law(ua, ug1)} for ua in uas]


def _points(pairs: List, key: str = "ia") -> List[Dict]:
    return [{"ua": ua, key: value} for ua, value in pairs]


class TestAlongTheCurve:

    def test_one_point_says_nothing(self) -> None:
        assert extrapolated(_points([(100, 5.0)]), "ia", 125) is None

    def test_two_points_are_continued_by_a_line(self) -> None:
        assert extrapolated(_points([(100, 4.0), (125, 6.0)]), "ia",
                            150) == pytest.approx(8.0)

    def test_three_points_are_continued_by_a_parabola(self) -> None:
        # y = x^2 / 100 exactly
        points = _points([(10, 1.0), (20, 4.0), (30, 9.0)])
        assert extrapolated(points, "ia", 40) == pytest.approx(16.0)

    def test_only_the_last_three_points_count(self) -> None:
        points = _points([(0, 500.0), (10, 1.0), (20, 4.0), (30, 9.0)])
        assert extrapolated(points, "ia", 40) == pytest.approx(16.0)

    def test_an_estimate_is_never_below_zero(self) -> None:
        assert extrapolated(_points([(100, 4.0), (125, 1.0)]), "ia",
                            175) == 0.0

    def test_points_at_one_abscissa_say_nothing(self) -> None:
        assert extrapolated(_points([(100, 4.0), (100, 6.0)]), "ia",
                            125) is None

    @pytest.mark.parametrize("ug1", [-2.0, -4.0, -6.0])
    def test_on_a_triode_it_is_within_a_few_percent_and_not_far_below(
            self, ug1: float) -> None:
        measured = curve(triode_ia, ug1, [150.0, 175.0, 200.0])
        actual = triode_ia(225.0, ug1)
        estimate = extrapolated(measured, "ia", 225.0)
        assert actual > 1.0, "the curve is above cutoff"
        assert 0.97 * actual <= estimate <= 1.05 * actual

    def test_on_a_plateau_it_does_not_run_below_the_tube(self) -> None:
        measured = curve(pentode_ia, -7.0, [150.0, 175.0, 200.0])
        actual = pentode_ia(225.0, -7.0)
        estimate = extrapolated(measured, "ia", 225.0)
        assert 0.99 * actual <= estimate <= 1.03 * actual


def _bent(span: float) -> List[Dict]:
    """Three readings of a current that bends upward, over ``span`` volts
    of anode: 1, 2 and 5 mA at even steps."""
    return _points([(200.0, 1.0), (200.0 + span / 2, 2.0), (200.0 + span, 5.0)])


class TestTheGuardsOfTheEstimate:
    """An estimate made of noise is not made: a parabola over too narrow a
    span of anode, or one that goes below zero, gives way to the line, and
    an estimate many times over the limit is dropped."""

    def test_a_parabola_over_the_span_it_needs(self) -> None:
        # the last chord 12 mA/V, the bend 16 mA/V^2: 5 + 3 + 2 mA
        span = _QUADRATIC_MIN_BASELINE_V
        assert extrapolated(_bent(span), "ia", 200.0 + 1.5 * span) == pytest.approx(10.0)

    def test_over_a_narrower_span_the_line(self) -> None:
        # the same three readings over four fifths of that span: the line
        # of the last two (5 mA + 3 mA), not the parabola (10 mA)
        span = 0.8 * _QUADRATIC_MIN_BASELINE_V
        assert extrapolated(_bent(span), "ia", 200.0 + 1.5 * span) == pytest.approx(8.0)

    def test_a_parabola_below_zero_gives_way_to_the_line(self) -> None:
        """A current that falls ever faster: the parabola says -9 mA at
        160 V, the line of the last two 1 mA."""
        points = _points([(100.0, 9.0), (110.0, 8.5), (120.0, 7.0)])
        assert extrapolated(points, "ia", 160.0) == pytest.approx(1.0)

    def test_and_a_line_below_zero_is_zero(self) -> None:
        points = _points([(200.0, 10.0), (180.0, 5.0), (160.0, 1.0)], key="ig2")
        assert extrapolated(points, "ig2", 140.0) == 0.0

    @pytest.mark.parametrize("share, kept", [(1.03, True), (0.97, False)],
                             ids=["under the drop", "over it"])
    def test_an_estimate_many_times_over_the_limit_is_dropped(self, share, kept) -> None:
        """y = x^2/100 continued to 16: kept under the multiple of the
        limit, dropped over it."""
        points = _points([(10.0, 1.0), (20.0, 4.0), (30.0, 9.0)], key="ig2")
        limit = share * 16.0 / _PREDICT_MAX_OVER_LIMIT
        estimate = extrapolated(points, "ig2", 40.0, limit)
        assert (estimate == pytest.approx(16.0)) if kept else estimate is None


class TestFromTheCurveBefore:

    def test_a_measured_curve_is_read_between_its_points_only(self) -> None:
        points = _points([(100, 4.0), (150, 8.0), (125, 5.0)])
        assert value_at(points, "ia", 112.5) == pytest.approx(4.5)
        assert value_at(points, "ia", 150) == pytest.approx(8.0)
        assert value_at(points, "ia", 151) is None
        assert value_at(points, "ia", 99) is None
        assert value_at(_points([(100, 4.0)]), "ia", 100) == 4.0
        assert value_at([], "ia", 100) is None

    def test_the_shape_before_is_scaled_to_the_last_point(self) -> None:
        before = _points([(100, 10.0), (150, 30.0)])
        last = {"ua": 100, "ia": 15.0}
        assert scaled_from(before, last, "ia", 150) == pytest.approx(45.0)

    def test_a_curve_before_that_did_not_reach_says_nothing(self) -> None:
        before = _points([(100, 10.0), (125, 20.0)])
        assert scaled_from(before, {"ua": 100, "ia": 15.0}, "ia", 150) is None
        assert scaled_from(before, {"ua": 75, "ia": 15.0}, "ia", 125) is None

    def test_a_ratio_of_noise_to_noise_says_nothing(self) -> None:
        before = _points([(100, 0.01), (150, 0.02)])
        assert scaled_from(before, {"ua": 100, "ia": 0.03}, "ia", 150) is None

    def test_one_point_of_a_triode_curve_is_enough_with_the_curve_before(
            self) -> None:
        before = curve(triode_ia, -5.0, [150.0, 175.0, 200.0])
        this = curve(triode_ia, -4.0, [150.0])
        actual = triode_ia(175.0, -4.0)
        assert extrapolated(this, "ia", 175.0) is None
        estimate = predicted(this, "ia", 175.0, before)
        # the shape of a curve nearer cutoff rises faster: the estimate
        # errs to the high side, which is the safe one
        assert actual <= estimate <= 1.25 * actual

    def test_the_larger_of_the_estimates_is_taken(self) -> None:
        # this curve: by its ratio 12 x 1.2 = 14.4 at 150, by a line 14
        this = _points([(100, 10.0), (125, 12.0)])
        steep = _points([(125, 10.0), (150, 20.0)])      # shape: 24 at 150
        flat = _points([(125, 10.0), (150, 10.5)])       # shape: 12.6
        assert predicted(this, "ia", 150, steep) == pytest.approx(24.0)
        assert predicted(this, "ia", 150, flat) == pytest.approx(14.4)
        assert predicted(this, "ia", 150) == pytest.approx(14.4)

    def test_nothing_measured_says_nothing(self) -> None:
        assert predicted([], "ia", 150, _points([(100, 1.0), (150, 2.0)])) is None
        assert predicted(_points([(100, 1.0)]), "ia", 150) is None

    @pytest.mark.parametrize("grid", [-1.0, -3.0, -6.0])
    @pytest.mark.parametrize("step", [25.0, 50.0])
    def test_on_a_triode_the_estimate_does_not_read_low(
            self, grid: float, step: float) -> None:
        """A triode's current is a power law above the anode voltage
        where it starts to conduct. Two points of it continued by their
        ratio are not below the third, however coarse the step — where
        the line through them reads low by a third and more."""
        start = 75.0
        while triode_ia(start, grid) < 0.5:
            start += 25.0
        measured = curve(triode_ia, grid, [start, start + step])
        ahead = start + 2 * step
        actual = triode_ia(ahead, grid)
        assert predicted(measured, "ia", ahead) >= 0.999 * actual
        assert grown_along(measured, "ia", ahead) >= 0.999 * actual

    def test_where_the_line_through_the_same_points_does(self) -> None:
        measured = curve(triode_ia, -6.0, [125.0, 175.0])
        actual = triode_ia(225.0, -6.0)
        assert extrapolated(measured, "ia", 225.0) < 0.9 * actual
        assert predicted(measured, "ia", 225.0) >= actual

    def test_a_curve_still_at_cut_off_cannot_be_estimated(self) -> None:
        """The lower of its two points draws next to nothing: a ratio of
        it means nothing, and a line through the two would stand in for
        an estimate it is not."""
        measured = _points([(100, 0.02), (150, 0.8)])
        assert extrapolated(measured, "ia", 200) is not None
        assert predicted(measured, "ia", 200) is None

    def test_the_curve_before_stands_in_for_one_at_cut_off(self) -> None:
        measured = _points([(100, 0.02), (150, 0.8)])
        before = _points([(150, 0.5), (200, 2.0)])
        assert predicted(measured, "ia", 200, before) == pytest.approx(3.2)

    def test_no_estimate_is_below_what_the_curve_has_measured(self) -> None:
        """Along a climb the currents do not fall: a curve whose last
        point reads lower than the one before it — noise, or a plateau —
        is not forecast below its last point."""
        falling = _points([(100, 20.0), (150, 19.0)])
        assert predicted(falling, "ia", 200) == pytest.approx(19.0)
        before = _points([(150, 10.0), (200, 6.0)])
        assert predicted(falling, "ia", 200, before) == pytest.approx(19.0)
        # a curve of one point has only the curve before to go by, and
        # that one falls: scaled to this curve it would promise 11.4 mA
        # where 19 mA is already flowing
        one = _points([(150, 19.0)])
        assert scaled_from(before, one[-1], "ia", 200) == pytest.approx(11.4)
        assert predicted(one, "ia", 200, before) == pytest.approx(19.0)

    def test_a_slope_is_not_taken_between_points_two_volts_apart(
            self) -> None:
        """A curve brought up to a limit ends on short steps. Its last
        two points are two volts apart and their difference is noise:
        continued over forty volts it decided the forecast. The estimate
        is made from the last point and one a quarter of the step ahead
        away or further."""
        measured = _points([(200, 40.0), (250, 48.0), (258, 50.9),
                            (260, 50.8)])
        estimate = predicted(measured, "ia", 300)
        # by the last two points alone the current would be falling
        assert extrapolated(measured[-2:], "ia", 300) < 50.8
        # the base is the point at 250 V: ten volts off, a quarter of 40
        assert [p["ua"] for p in _baseline(measured, 300)] == [200, 250, 260]
        ratio = 50.8 * (50.8 / 48.0) ** (40.0 / 10.0)
        assert grown_along(measured, "ia", 300) == pytest.approx(ratio)
        # ...and the larger of the ratio and the curve through the base
        assert estimate == pytest.approx(max(ratio, extrapolated(
            _baseline(measured, 300), "ia", 300)))
        assert estimate >= ratio > 60.0

    def test_the_base_of_an_estimate_is_far_enough_or_the_farthest(
            self) -> None:
        points = _points([(250, 48.0), (258, 50.9), (260, 50.8)])
        assert [p["ua"] for p in _baseline(points, 300)] == [250, 260]
        # a short step ahead needs no more than a short base
        assert [p["ua"] for p in _baseline(points, 264)] == [250, 258, 260]
        # no point stands far enough: the farthest there is serves
        near = _points([(258, 50.9), (260, 50.8)])
        assert [p["ua"] for p in _baseline(near, 300)] == [258, 260]
        assert _baseline([], 300) == []


class TestACurveThatHasNoPointYet:

    def _curves(self, law, grids: List[float]) -> List:
        return [(ug1, curve(law, ug1, [200.0, 225.0, 250.0]))
                for ug1 in grids]

    def test_one_curve_before_says_nothing(self) -> None:
        assert over_grid(self._curves(pentode_ia, [-9.0]), "ia", 250.0,
                         -8.0) is None

    def test_two_curves_before_are_continued_by_a_line(self) -> None:
        curves = [(-9.0, _points([(250, 20.0)])), (-8.0, _points([(250, 30.0)]))]
        assert over_grid(curves, "ia", 250, -7.0) == pytest.approx(40.0)

    @pytest.mark.parametrize("law", [triode_ia, pentode_ia])
    def test_three_curves_before_give_the_next_within_a_few_percent(
            self, law) -> None:
        curves = self._curves(law, [-6.0, -5.0, -4.0])
        actual = law(250.0, -3.0)
        estimate = over_grid(curves, "ia", 250.0, -3.0)
        assert actual > 5.0
        assert 0.97 * actual <= estimate <= 1.05 * actual

    def test_only_the_last_three_curves_count(self) -> None:
        curves = ([(-20.0, _points([(250, 900.0)]))]
                  + self._curves(pentode_ia, [-6.0, -5.0, -4.0]))
        assert over_grid(curves, "ia", 250.0, -3.0) == pytest.approx(
            over_grid(curves[1:], "ia", 250.0, -3.0))

    def test_a_curve_that_did_not_reach_is_passed_over(self) -> None:
        """A curve cut short below that anode voltage has nothing to say
        about it; the ones before it that reached still do."""
        reaching = self._curves(pentode_ia, [-7.0, -6.0, -5.0])
        cut_short = (-4.5, curve(pentode_ia, -4.5, [200.0, 225.0]))
        assert over_grid(reaching + [cut_short], "ia", 250.0,
                         -4.0) == pytest.approx(
            over_grid(reaching, "ia", 250.0, -4.0))

    def test_an_anode_voltage_the_curves_did_not_reach_says_nothing(
            self) -> None:
        assert over_grid(self._curves(pentode_ia, [-6.0, -5.0, -4.0]),
                         "ia", 275.0, -3.0) is None


class TestWhetherALimitIsSet:
    """Asked of the fields of ``Limits`` — here too: a list of limits
    kept by hand would go on passing when one is added."""

    def test_none_is(self) -> None:
        assert not Limits().any_set()

    @pytest.mark.parametrize("limit", [f.name for f in fields(Limits)])
    def test_each_one_alone_is(self, limit: str) -> None:
        assert Limits(**{limit: 0.5}).any_set()

    @pytest.mark.parametrize("limit", [f.name for f in fields(Limits)])
    def test_each_one_alone_makes_a_sweep_walk(self, limit: str) -> None:
        """What a sweep holds of each limit lands in its ``Limits``, and
        one of them alone is a limit to walk towards."""
        on_the_sweep = limit.rsplit("_", 1)[0] + "_limit"
        ctx = _ctx()
        assert not sweepers._has_limits(ctx)
        assert sweepers._limits(ctx) == Limits()
        setattr(ctx, on_the_sweep, 0.5)
        assert sweepers._has_limits(ctx)
        assert sweepers._limits(ctx) == Limits(**{limit: 0.5})


class TestTheAnodeSideOfTheLimits:

    def test_a_curve_without_a_screen_is_held_to_both_of_them(self) -> None:
        ctx = _ctx(pa_w=12.0, pg2_w=2.0, ig2_ma=32.0, ia_ma=180.0)
        assert sweepers._anode_limits(ctx) == Limits(pa_w=12.0, ia_ma=180.0)

    def test_a_reading_is_over_the_power_or_over_the_current(self) -> None:
        ctx = _ctx(pa_w=12.0, ia_ma=180.0)
        # 100 mA at 100 V is 10 W: under both
        assert sweepers._over_anode(ctx, {"ua": 100.0, "ia": 100.0}) is None
        assert sweepers._over_anode(ctx, {"ua": 121.0, "ia": 100.0}) == (
            CROSSES_PA)
        # 181 mA at 50 V is 9 W: under the power, over the current
        assert sweepers._over_anode(ctx, {"ua": 50.0, "ia": 181.0}) == (
            CROSSES_IA)
        assert sweepers._over_anode(ctx, {"ua": 50.0, "ia": 180.0}) is None
        # the power is named first
        assert sweepers._over_anode(ctx, {"ua": 100.0, "ia": 190.0}) == (
            CROSSES_PA)

    def test_a_current_that_is_not_held_is_not_over(self) -> None:
        ctx = _ctx(pa_w=12.0)
        assert sweepers._over_anode(ctx, {"ua": 50.0, "ia": 230.0}) is None

    def test_each_anode_side_limit_has_both_of_its_statuses(self) -> None:
        """A curve ended on its way up, and one that could not be
        started, are told by the limit — for each limit of the anode
        side, and no two the same."""
        anode_side = set(ceilings(sweepers._anode_limits(
            _ctx(pa_w=1.0, pg2_w=1.0, ig2_ma=1.0, ia_ma=1.0))))
        assert anode_side == {CROSSES_PA, CROSSES_IA}
        assert set(sweepers._ENDED_ON_THE_WAY_UP) == anode_side
        assert anode_side <= set(sweepers._NOT_STARTED)
        every = set(ceilings(Limits(**{f.name: 1.0 for f in fields(Limits)})))
        assert set(sweepers._NOT_STARTED) == every
        told = (list(sweepers._ENDED_ON_THE_WAY_UP.values())
                + list(sweepers._NOT_STARTED.values()))
        assert len(set(told)) == len(told)
        assert set(told) <= events.SCAN_CURVE_STATUSES


class TestWhichLimitIsCrossed:

    LIMITS = Limits(pa_w=10.0, pg2_w=2.0, ig2_ma=15.0)

    def test_the_anode_power(self) -> None:
        assert crossing(41.0, None, 250.0, 0.0, self.LIMITS) == CROSSES_PA
        assert crossing(40.0, None, 250.0, 0.0, self.LIMITS) is None

    def test_the_screen_power(self) -> None:
        assert crossing(1.0, 10.1, 100.0, 200.0, self.LIMITS) == CROSSES_PG2
        assert crossing(1.0, 10.0, 100.0, 200.0, self.LIMITS) is None

    def test_the_screen_current(self) -> None:
        assert crossing(1.0, 15.1, 100.0, 50.0, self.LIMITS) == CROSSES_IG2
        assert crossing(1.0, 15.0, 100.0, 50.0, self.LIMITS) is None

    def test_the_anode_power_is_named_first(self) -> None:
        assert crossing(50.0, 20.0, 250.0, 200.0, self.LIMITS) == CROSSES_PA

    def test_a_limit_that_is_not_set_is_not_crossed(self) -> None:
        assert crossing(500.0, 500.0, 250.0, 250.0, Limits()) is None

    def test_what_could_not_be_estimated_crosses_nothing(self) -> None:
        assert crossing(None, None, 250.0, 250.0, self.LIMITS) is None
        assert crossing(None, 20.0, 250.0, 200.0, self.LIMITS) == CROSSES_IG2

    def test_a_screen_at_zero_has_no_power_to_cross(self) -> None:
        assert crossing(1.0, 14.0, 100.0, 0.0, self.LIMITS) is None

    # 180 mA at 50 V is 9 W: under the anode power, at the anode current
    # the instrument is kept under
    WITH_RANGE = Limits(pa_w=10.0, pg2_w=2.0, ig2_ma=15.0, ia_ma=180.0)

    def test_the_anode_current_of_the_instrument(self) -> None:
        assert crossing(180.1, None, 50.0, 0.0, self.WITH_RANGE) == CROSSES_IA
        assert crossing(180.0, None, 50.0, 0.0, self.WITH_RANGE) is None
        # not set, it is not crossed
        assert crossing(190.0, None, 50.0, 0.0, self.LIMITS) is None
        # and a current that could not be estimated crosses nothing
        assert crossing(None, None, 50.0, 0.0, Limits(ia_ma=180.0)) is None

    def test_the_anode_side_is_named_before_the_screen(self) -> None:
        # the power before the current, both before the screen
        assert crossing(250.0, 20.0, 50.0, 200.0, self.WITH_RANGE) == (
            CROSSES_PA)
        assert crossing(190.0, 20.0, 50.0, 200.0, self.WITH_RANGE) == (
            CROSSES_IA)

    def test_what_a_tube_is_led_to_is_short_of_every_limit(self) -> None:
        """... of those of the screen by twice as much: it has the least power to
        spare, and a curve was ended at 95 % of it where a walk stops at 90."""
        aim = self.WITH_RANGE.aimed_at()
        assert crossing(175.0, None, 50.0, 0.0, self.WITH_RANGE) is None
        assert crossing(175.0, None, 50.0, 0.0, aim) == CROSSES_IA
        assert crossing(39.0, None, 250.0, 0.0, aim) == CROSSES_PA
        assert crossing(37.0, None, 250.0, 0.0, aim) is None            # (92 %)
        assert crossing(1.0, 9.2, 100.0, 200.0, aim) == CROSSES_PG2     # (92 %)
        assert crossing(1.0, 13.8, 100.0, 50.0, aim) == CROSSES_IG2     # (92 %)
        assert Limits().aimed_at() == Limits()


class TestTheShorterStep:

    def test_it_is_the_longest_step_the_forecast_lets_through(self) -> None:
        # refused from 141.6 V on
        assert shorter_step(lambda ua: ua >= 141.6, 125.0, 150.0) == 141.0

    def test_it_is_on_the_grid_of_the_anode_supply(self) -> None:
        ua = shorter_step(lambda ua: ua > 137.99, 125.0, 150.0)
        assert ua == 137.0 and ua == int(ua)

    def test_a_step_too_short_to_be_worth_taking_is_not_taken(self) -> None:
        assert APPROACH_MIN_STEP_V == 2.0
        assert shorter_step(lambda ua: ua >= 127.0, 125.0, 150.0) is None
        assert shorter_step(lambda ua: ua >= 127.5, 125.0, 150.0) == 127.0

    def test_a_forecast_that_refuses_everything_gives_no_step(self) -> None:
        assert shorter_step(lambda ua: True, 125.0, 150.0) is None

    def test_downwards_it_stops_above_what_is_refused(self) -> None:
        assert shorter_step(lambda ua: ua <= 58.3, 75.0, 50.0) == 59.0

    def test_on_a_triode_the_shorter_step_lands_just_below_the_limit(
            self) -> None:
        ug1, limit_w = -2.0, 5.76
        measured = curve(triode_ia, ug1, [100.0, 125.0, 150.0])
        limits = Limits(pa_w=limit_w)

        def crosses(ua: float, held_to: Limits) -> bool:
            return crossing(predicted(measured, "ia", ua), None, ua, 0.0,
                            held_to) is not None

        assert not crosses(150.0, limits) and crosses(175.0, limits)
        ua = shorter_step(lambda at: crosses(at, limits.aimed_at()),
                          150.0, 175.0)
        assert ua is not None and 150.0 < ua < 175.0
        reached_w = ua * triode_ia(ua, ug1) / 1000.0
        # what the tube then dissipates: under the limit, and close to it
        assert 0.88 * limit_w <= reached_w <= limit_w
        # the grid step that was not taken would have been well over it
        assert 175.0 * triode_ia(175.0, ug1) / 1000.0 > 1.15 * limit_w


# ── what the sweeps ask the forecast ──

def _ctx(pa_w: float = 0.0, pg2_w: float = 0.0, ig2_ma: float = 0.0,
         ua_values: Sequence[float] = (150.0, 175.0, 200.0, 225.0, 250.0),
         ia_ma: float = 0.0) -> SimpleNamespace:
    """What the helpers of the sweeps read of their context."""
    return SimpleNamespace(pa_limit=pa_w, pg2_limit=pg2_w, ig2_limit=ig2_ma,
                           ia_limit=ia_ma, ua_values=list(ua_values))


def _pentode_curve(ug1: float, uas: Sequence[float],
                   screen_share: float = 0.12) -> List[Dict]:
    return [{"ua": ua, "ug1": ug1, "ia": pentode_ia(ua, ug1),
             "ig2": screen_share * pentode_ia(ua, ug1) * (300.0 / (ua + 50.0))}
            for ua in uas]


class TestTheStepOfASweep:

    def test_a_curve_with_no_point_is_not_forecast(self) -> None:
        assert sweepers._forecast_step(_ctx(pa_w=1.0), [], 150.0) == (
            None, None)

    def test_a_step_under_the_limit_is_let_through(self) -> None:
        measured = curve(triode_ia, -2.0, [100.0, 125.0, 150.0])
        assert sweepers._forecast_step(_ctx(pa_w=50.0), measured,
                                       175.0) == (None, None)

    def test_a_step_over_the_anode_limit_is_named_with_a_shorter_one(
            self) -> None:
        measured = curve(triode_ia, -2.0, [100.0, 125.0, 150.0])
        reason, shorter = sweepers._forecast_step(
            _ctx(pa_w=5.76), measured, 175.0)
        assert reason == CROSSES_PA
        assert 150.0 < shorter < 175.0
        assert shorter * triode_ia(shorter, -2.0) / 1000.0 <= 5.76
        # it aims below the limit by the room left for the estimate, and
        # not further below than a volt of the anode supply makes it
        aimed_w = shorter * predicted(measured, "ia", shorter) / 1000.0
        assert 0.9 * 5.76 <= aimed_w <= ANODE_AIM_SHARE * 5.76

    def test_the_screen_is_forecast_only_where_it_follows_the_anode(
            self) -> None:
        measured = _pentode_curve(-6.0, [100.0, 125.0, 150.0])
        powers = [point["ua"] * point["ig2"] / 1000.0 for point in measured]
        assert powers == sorted(powers), "the screen power rises with Ua"
        # a limit the measured points are under and the next step is not
        ctx = _ctx(pg2_w=1.05 * powers[-1])
        # a screen that rises with the anode is on its way over its power
        assert sweepers._forecast_step(
            ctx, measured, 175.0, screen_at=lambda ua: ua)[0] == CROSSES_PG2
        # without a screen to follow the anode only the anode is asked
        assert sweepers._forecast_step(ctx, measured, 175.0) == (None, None)

    def test_the_curve_before_stands_in_while_this_one_has_one_point(
            self) -> None:
        before = curve(triode_ia, -3.0, [100.0, 125.0, 150.0, 175.0])
        this = curve(triode_ia, -2.0, [150.0])
        ctx = _ctx(pa_w=5.76)
        assert sweepers._forecast_step(ctx, this, 175.0, before)[0] == CROSSES_PA

    def test_a_step_that_cannot_be_estimated_is_not_let_through(
            self) -> None:
        """A curve of one point with no curve before it: nothing says
        what the next point holds. That is not "crosses nothing" — the
        step is told apart, and the sweep walks it."""
        this = curve(triode_ia, -2.0, [150.0])
        ctx = _ctx(pa_w=5.76)
        assert sweepers._forecast_step(ctx, this, 175.0) == (
            sweepers._NO_ESTIMATE, None)
        # nor with a curve before it that ended lower
        short = curve(triode_ia, -3.0, [100.0, 125.0, 150.0])
        assert sweepers._forecast_step(ctx, this, 175.0, short) == (
            sweepers._NO_ESTIMATE, None)

    def test_with_no_limit_set_there_is_nothing_to_estimate_for(
            self) -> None:
        this = curve(triode_ia, -2.0, [150.0])
        assert sweepers._forecast_step(_ctx(), this, 175.0) == (None, None)

    def test_a_step_over_the_anode_current_of_the_instrument_is_named(
            self) -> None:
        """This triode draws 28.4 mA at 150 V and 38.6 mA at 175 V; the
        anode power is far away."""
        measured = curve(triode_ia, -2.0, [100.0, 125.0, 150.0])
        reason, shorter = sweepers._forecast_step(
            _ctx(pa_w=50.0, ia_ma=33.0), measured, 175.0)
        assert reason == CROSSES_IA
        assert 150.0 < shorter < 175.0
        assert triode_ia(shorter, -2.0) <= 33.0
        aimed = predicted(measured, "ia", shorter)
        assert 0.9 * 33.0 <= aimed <= ANODE_AIM_SHARE * 33.0

    def test_the_anode_current_alone_is_a_limit_to_estimate_for(
            self) -> None:
        """With the instrument's range the only limit set, a step that
        cannot be estimated is still not let through."""
        this = curve(triode_ia, -2.0, [150.0])
        assert sweepers._forecast_step(_ctx(ia_ma=33.0), this, 175.0) == (
            sweepers._NO_ESTIMATE, None)
        measured = curve(triode_ia, -2.0, [100.0, 125.0, 150.0])
        assert sweepers._forecast_step(_ctx(ia_ma=33.0), measured,
                                       175.0)[0] == CROSSES_IA

    def test_a_screen_that_is_watched_has_to_be_estimated_too(self) -> None:
        """Where the screen follows the anode and has a limit, an anode
        current that can be estimated is not enough."""
        measured = [{"ua": 100.0, "ia": 10.0, "ig2": 0.02},
                    {"ua": 150.0, "ia": 14.0, "ig2": 0.04}]
        ctx = _ctx(pa_w=50.0, pg2_w=2.0)
        assert sweepers._forecast_step(
            ctx, measured, 200.0, None, lambda ua: ua) == (
                sweepers._NO_ESTIMATE, None)
        # without a screen to follow only the anode is asked about
        assert sweepers._forecast_step(ctx, measured, 200.0) == (None, None)

    def test_the_points_off_the_grid_are_left_out_by_identity(self) -> None:
        on_grid = {"ua": 150.0, "ia": 1.0}
        short = {"ua": 150.0, "ia": 1.0}      # equal, and another point
        assert sweepers._without([on_grid, short], [short]) == [on_grid]
        assert sweepers._without([on_grid, short], [short])[0] is on_grid
        assert sweepers._without([on_grid], []) == [on_grid]


class TestTheGridPointNotAbove:

    GRID = [50.0, 75.0, 100.0, 125.0]

    @pytest.mark.parametrize("value, index", [
        (100.0, 2), (118.0, 2), (124.9, 2), (125.0, 3), (400.0, 3),
        (50.0, 0), (10.0, 0), (74.999, 1)])
    def test_it_is_the_highest_one_at_or_below(self, value: float,
                                               index: int) -> None:
        assert sweepers._grid_idx_at_or_below(value, self.GRID) == index


class TestTheEntryOfACurve:
    """Three curves measured at one screen voltage, the grid opening by a
    volt each time; the next one is to be entered from above."""

    UAS = [150.0, 175.0, 200.0, 225.0, 250.0]

    def _curves(self) -> List:
        return [(ug1, _pentode_curve(ug1, self.UAS))
                for ug1 in (-8.0, -7.0, -6.0)]

    def _next_pa(self, ua: float) -> float:
        return ua * pentode_ia(ua, -5.0) / 1000.0

    def test_it_is_lowered_to_where_the_anode_power_is_forecast_under(
            self) -> None:
        limit = (self._next_pa(200.0) + self._next_pa(225.0)) / 2.0
        idx = sweepers._entry_below_the_limit(
            _ctx(pa_w=limit, ua_values=self.UAS), self._curves(), -5.0, 4)
        assert self.UAS[idx] == 200.0

    def test_an_entry_already_under_the_limit_stays(self) -> None:
        assert sweepers._entry_below_the_limit(
            _ctx(pa_w=10.0 * self._next_pa(250.0), ua_values=self.UAS),
            self._curves(), -5.0, 3) == 3

    def test_without_two_curves_before_nothing_is_changed(self) -> None:
        ctx = _ctx(pa_w=0.001, pg2_w=0.001, ua_values=self.UAS)
        assert sweepers._entry_below_the_limit(
            ctx, self._curves()[:1], -5.0, 4) == 4
        assert sweepers._entry_below_the_limit(ctx, [], -5.0, 4) == 4

    def test_it_is_never_lowered_below_the_first_point_of_the_grid(
            self) -> None:
        assert sweepers._entry_below_the_limit(
            _ctx(pa_w=0.001, ua_values=self.UAS), self._curves(), -5.0, 4) == 0

    def test_the_anode_current_of_the_instrument_does_not_lower_it(
            self) -> None:
        """A lower anode voltage is the way round the anode power. The
        current a pentode draws hardly falls with it, so a current
        forecast over the instrument's range is no reason to enter
        lower — the walk of the grid finds out what the entry holds."""
        ctx = _ctx(ia_ma=0.5 * pentode_ia(250.0, -5.0), ua_values=self.UAS)
        assert sweepers._entry_below_the_limit(
            ctx, self._curves(), -5.0, 4) == 4


@pytest.mark.parametrize("down, safe", [([], ""), ([{"ua": 150.0}], "last safe Ua=150")],
                         ids=["no point on the way down", "one"])
def test_the_log_names_no_safe_anode_voltage_nobody_read(
        down: List[Dict], safe: str, caplog: pytest.LogCaptureFixture) -> None:
    curve = sweepers._Curve(-5.0, 250.0, down=down, ended_by=CROSSES_PG2,
                            ended_at={"ua": 125.0, "ig2": 9.0})
    ctx = _ctx(pg2_w=2.0)
    ctx.stop_status = lambda: events.CURVE_STATUS_USER_STOP
    sweepers._log_the_curve(ctx, curve, events.CURVE_STATUS_PG2_BREAK,
                            sweepers._OF_A_SCREEN_LEVEL)
    assert "Pg2 break at Ua=125" in caplog.text
    assert safe in caplog.text and "Ua=0" not in caplog.text


class TestTheScreenPowerOnTheWayDown:
    """A pentode whose screen takes over the current of its anode as the
    anode voltage falls, swept down from the screen voltage in ten-volt
    steps. One curve: none before it tells where the knee is."""

    UG2 = 100.0
    LIMIT_W = 1.05
    CATHODE_MA = 24.0

    @staticmethod
    def _ig2_ma(ua: float) -> float:
        return 2.0 + 400.0 / (ua + 20.0)

    def _scan(self) -> tuple:
        state = {"Ua": 0.0, "Ug1": 0.0, "Ug2": 0.0}
        screen_power_seen: List[float] = []

        def set_param(name: str, value: float, delay: float = 0.05) -> None:
            state[name] = float(value)

        def get_param(name: str, real: bool = False) -> int:
            if name == "Er":
                return 0
            if name in ("Ua", "Ug1", "Ug2"):
                return int(state[name])
            ig2 = self._ig2_ma(state["Ua"])
            if name == "Ia":
                return int(round((self.CATHODE_MA - ig2) * 100.0))
            if name == "Ig2":
                screen_power_seen.append(state["Ug2"] * ig2 / 1000.0)
                return int(round(ig2 * 100.0))
            return _HEATER.get(name, 0)

        client = _make_mock_client()
        client.set_param = MagicMock(side_effect=set_param)
        client.get_param = MagicMock(side_effect=get_param)
        settings = _make_scan_settings(
            ua=ScanRange(0, 100, 10), ug1=ScanRange(-4, -4, 0),
            ug2=ScanRange(self.UG2, self.UG2, 0), is_triode=False,
            ug2_track_ua=False, pig2_max_w=self.LIMIT_W, pig2_over_pct=0)
        with patch("time.sleep"):
            points = run_scan(client, settings)
        return points, screen_power_seen

    def test_the_step_that_would_cross_the_limit_is_not_taken(self) -> None:
        """... and the one before it, which for all that is known could bring
        a quarter of the 15 mA of the anode, is taken in parts."""
        points, seen = self._scan()
        assert max(seen) <= self.LIMIT_W
        assert min(point["ua"] for point in points) == 30.0
        # the curve came close to the limit: it was not cut early
        assert max(seen) > 0.9 * self.LIMIT_W

    def test_taken_in_whole_steps_the_tube_is_put_over_it(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The control: with the way down not walked the same sweep
        finds the limit by crossing it."""
        monkeypatch.setattr(sweepers, "_has_limits", lambda ctx: False)
        monkeypatch.setattr(sweepers, "_has_screen_limits",
                            lambda ctx: False)
        _points, seen = self._scan()
        assert max(seen) > 1.1 * self.LIMIT_W


class TestTheClimb:
    """Where a curve climbed upwards goes next."""

    GRID = [100.0, 125.0, 150.0]

    def test_with_nothing_refused_it_takes_the_grid_point_by_point(
            self) -> None:
        climb = sweepers._Climb(self.GRID)
        taken = []
        while climb.more():
            assert climb.target() == self.GRID[len(taken)]
            taken.append(climb.step(None, None))
        assert taken == self.GRID

    def test_it_starts_where_it_is_told(self) -> None:
        climb = sweepers._Climb(self.GRID, 1)
        assert climb.target() == 125.0
        assert climb.step(None, None) == 125.0
        assert climb.step(None, None) == 150.0
        assert not climb.more()

    def test_a_shorter_step_does_not_move_the_target(self) -> None:
        climb = sweepers._Climb(self.GRID)
        assert climb.step(CROSSES_PA, 88.0) == 88.0
        assert climb.target() == 100.0 and climb.more()
        # asked again from the closer point, the grid point may pass
        assert climb.step(None, None) == 100.0
        assert climb.target() == 125.0

    def test_a_refused_step_with_no_shorter_one_ends_the_curve(self) -> None:
        climb = sweepers._Climb(self.GRID)
        assert climb.step(CROSSES_PA, None) is None

    def test_only_so_many_shorter_steps_are_taken_towards_one_point(
            self) -> None:
        allowed = sweepers._MAX_SHORT_STEPS
        assert allowed >= 2
        climb = sweepers._Climb(self.GRID)
        taken = [climb.step(CROSSES_PA, 80.0 + number)
                 for number in range(allowed)]
        assert taken == [80.0 + number for number in range(allowed)]
        assert climb.step(CROSSES_PA, 99.0) is None

    def test_the_count_starts_again_at_every_grid_point(self) -> None:
        allowed = sweepers._MAX_SHORT_STEPS
        climb = sweepers._Climb(self.GRID)
        for number in range(allowed):
            assert climb.step(CROSSES_PG2, 80.0 + number) is not None
        assert climb.step(None, None) == 100.0
        for number in range(allowed):
            assert climb.step(CROSSES_PG2, 110.0 + number) is not None
        assert climb.step(CROSSES_PG2, 124.0) is None
