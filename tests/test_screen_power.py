"""The line over which the screen of a tube takes more than it may.

It is asked of a tube whose line is known by a formula, and of real scans: there
every reading says by itself on which side of it it belongs, and a scan that its
protection has cut short, or that began late, is held against the same scan taken
whole.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pytest

from lm19.plotting.grids import curves_of, filter_ug2_multi
from lm19.plotting.screen_power import BoundaryPoint, limit_boundary, over_the_limit, pg2_w, to_the_walls
from tests._real_data import (
    EL84_ER_L1_PENT, EL84_SOVTEK_L1_PENT, EL84_SOVTEK_L1_TRI, EL84_SOVTEK_L2_PENT, real_points,
)

# ── module local constants ──
LIMIT_W = 2.0
SCREEN_V = 250.0
# The anode current of the tube of the formula grows as this power of what its
# screen takes: far enough from the first for a line that takes it for the first
# to be seen.
GROWS_AS = 0.7
ANODES_V = tuple(float(ua) for ua in range(10, 301, 10))
GRIDS_V = tuple(float(ug1) for ug1 in range(-12, -3))
# A scan lets a screen this far over its limit, and ends its curve there.
CUT_AT_W = 1.1 * LIMIT_W
# Between two curves the line is taken straight.
STRAIGHT_COSTS = 0.02


def _parting(ua: float) -> float:
    """What the anode of that tube takes when its screen takes a watt."""
    return 6.0 * ua ** 0.35


def _point(ua: float, ug1: float) -> Dict:
    watts = 0.14 * 1.45 ** (ug1 + 12.0) * (ua + 60.0) ** -0.5 / 60.0 ** -0.5
    return {"ua": ua, "ug1": ug1, "ug2": SCREEN_V, "ig2": 1000.0 * watts / SCREEN_V,
            "ia": _parting(ua) * watts ** GROWS_AS}


def _curves(grids: Sequence[float] = GRIDS_V, cut: float = CUT_AT_W) -> List[List[Dict]]:
    """... its curves, without what lies over ``cut``."""
    taken = [[p for p in (_point(ua, ug1) for ua in ANODES_V) if pg2_w(p) <= cut] for ug1 in grids]
    return [curve for curve in taken if curve]


def _true_line(ua: float) -> float:
    return _parting(ua) * LIMIT_W ** GROWS_AS


def _of_a_level(name: str, level: float) -> List[List[Dict]]:
    (points,) = [of_one for screen, of_one in filter_ug2_multi(real_points(name), False, None).items()
                 if abs(screen - level) < 5.0]
    return list(curves_of(points).values())


def _tied(name: str) -> List[List[Dict]]:
    return list(curves_of(real_points(name)).values())


class TestATubeOfAFormula:

    def test_the_curves_stop_short_of_a_part_of_the_line(self) -> None:
        """... or nothing of it would have to be foretold."""
        line = limit_boundary(_curves(), LIMIT_W)
        measured = [point for point in line if point.measured]
        assert 2 < len(measured) < len(line) / 2

    def test_the_line_is_that_of_the_tube_all_along(self) -> None:
        line = limit_boundary(_curves(), LIMIT_W)
        assert {round(point.ua) for point in line} >= set(map(round, ANODES_V))
        for point in line:
            assert point.ia == pytest.approx(_true_line(point.ua), rel=STRAIGHT_COSTS), point

    def test_it_is_read_between_the_two_curves_nearest_to_it(self) -> None:
        """... however far over the limit the others go: across all of them the
        anode current does not grow in a straight line."""
        line = limit_boundary(_curves(grids=range(-12, 1), cut=100.0 * LIMIT_W), LIMIT_W)
        assert all(point.measured for point in line) and len(line) > len(ANODES_V)
        for point in line:
            assert point.ia == pytest.approx(_true_line(point.ua), rel=STRAIGHT_COSTS), point

    def test_it_is_measured_where_readings_stand_on_both_sides_of_it(self) -> None:
        curves = _curves()
        said = {point.ua: point.measured for point in limit_boundary(curves, LIMIT_W)}
        for ua in ANODES_V:
            watts = [pg2_w(p) for curve in curves for p in curve if p["ua"] == ua]
            assert said[ua] is (min(watts) <= LIMIT_W < max(watts)), ua

    def test_of_a_single_curve_it_is_measured_where_that_goes_over(self) -> None:
        (curve,) = _curves(grids=(-4.0,), cut=10.0 * LIMIT_W)
        line = limit_boundary([curve], LIMIT_W)
        (met,) = [point for point in line if point.measured]
        before, after = (next(p for p in points if (pg2_w(p) > LIMIT_W) is over)
                         for points, over in ((curve[::-1], True), (curve, False)))
        assert before["ua"] < met.ua < after["ua"] and before["ia"] < met.ia < after["ia"]
        # (nothing says how its current parts elsewhere but the curve itself)
        for point, reading in zip([p for p in line if not p.measured], curve):
            assert point.ia == pytest.approx(reading["ia"] * LIMIT_W / pg2_w(reading))

    def test_with_no_screen_over_the_limit_there_is_no_line(self) -> None:
        assert limit_boundary(_curves(cut=0.9 * LIMIT_W), LIMIT_W) == []
        assert limit_boundary([], LIMIT_W) == []

    def test_with_every_screen_over_it_the_line_runs_under_them(self) -> None:
        """Asked for a lower limit a plot may have nothing but readings over it: what
        is under them is not all allowed."""
        hot = _curves(grids=(-1.0, 0.0), cut=10.0 * LIMIT_W)
        assert min(pg2_w(p) for curve in hot for p in curve) > LIMIT_W
        line = limit_boundary(hot, LIMIT_W)
        assert [point.ua for point in line] == list(ANODES_V) and not any(point.measured for point in line)
        for point in line:
            # (nothing says there how the current parts: the estimate errs to the
            # safe side of the line of the tube)
            assert 0.6 * _true_line(point.ua) < point.ia < _true_line(point.ua), point
            assert _true_line(point.ua) < min(p["ia"] for curve in hot for p in curve if p["ua"] == point.ua)

    def test_two_curves_that_cross_at_the_knee_do_not_lift_the_line_beside_it(self) -> None:
        """They say that a screen takes a lesser share of a greater current. It does
        not: carried on over the next voltages that let one take a quarter more than
        it may."""
        def reading(ua: float, ug1: float, ia: float, watts: float) -> Dict:
            return {"ua": ua, "ug1": ug1, "ug2": SCREEN_V, "ig2": 1000.0 * watts / SCREEN_V, "ia": ia}

        cold = [reading(50.0, -6.0, 10.0, 0.75 * LIMIT_W), reading(100.0, -6.0, 20.0, 0.5 * LIMIT_W)]
        line = limit_boundary([cold, [reading(50.0, -5.0, 30.0, 1.25 * LIMIT_W)]], LIMIT_W)
        assert [point.measured for point in line] == [True, False] and line[-1].ia == pytest.approx(40.0)

    def test_with_nothing_on_the_anode_a_tube_does_not_say_how_its_current_parts(self) -> None:
        """There it takes a milliampere or two whatever the screen takes: read for
        the way the two grow, it bent the line beside."""
        at_zero = [{"ua": 0.0, "ug1": ug1, "ug2": SCREEN_V, "ig2": ig2, "ia": ia}
                   for ug1, ig2, ia in ((-12.0, 4.0, 1.8), (-11.0, 7.0, 1.9), (-10.0, 9.0, 2.0), (-9.0, 14.0, 2.1))]
        curves = _curves()
        with_zero = [[at_zero[n], *curve] if n < len(at_zero) else curve for n, curve in enumerate(curves)]
        beside = [point for point in limit_boundary(with_zero, LIMIT_W) if point.ua >= ANODES_V[0]]
        assert beside == limit_boundary(curves, LIMIT_W)[-len(beside):] and len(beside) >= len(ANODES_V)

    def test_two_curves_side_by_side_tell_of_their_noise_and_are_not_asked(self) -> None:
        """At a tenth of a volt apart the screens take the same within a few parts
        of a hundred, and a hundredth is the noise of a reading: how the anode
        current grows with that power is read between curves farther apart."""
        noisy = [[dict(p, ig2=p["ig2"] * (1.01 if n % 2 else 0.99)) for p in curve]
                 for n, curve in enumerate(_curves(grids=np.arange(-12.0, -4.45, 0.1), cut=10.0 * LIMIT_W))]
        line = limit_boundary(noisy, LIMIT_W)
        foretold = [point for point in line if not point.measured]
        assert len(foretold) > 20
        for point in foretold:
            assert point.ia == pytest.approx(_true_line(point.ua), rel=0.08), point

    def test_how_the_current_parts_is_read_next_to_the_limit(self) -> None:
        """The channel of the screen reads half a milliampere too much: next to
        nothing at the limit, and a good part of what a cold screen takes."""
        too_much_ma = 0.5
        shifted = [[dict(p, ig2=p["ig2"] + too_much_ma) for p in curve]
                   for curve in _curves(grids=np.arange(-12.0, -4.2, 0.8), cut=10.0 * LIMIT_W)]
        foretold = [point for point in limit_boundary(shifted, LIMIT_W) if not point.measured]
        assert len(foretold) > 15
        true_w = LIMIT_W - too_much_ma * SCREEN_V / 1000.0
        for point in foretold:
            assert point.ia == pytest.approx(_parting(point.ua) * true_w ** GROWS_AS, rel=0.07), point

    def test_from_a_screen_that_takes_next_to_nothing_it_is_not_foretold(self) -> None:
        """Past the end of the hot curves a cold one goes on alone: what it reads
        of its screen is noise, and there is no line there."""
        hot, cold = _curves(cut=10.0 * LIMIT_W), _curves(grids=(-15.0,))[0]
        assert max(pg2_w(p) for p in cold) < 0.1 * LIMIT_W
        until = 100.0
        line = limit_boundary([cold, *([p for p in curve if p["ua"] <= until] for curve in hot)], LIMIT_W)
        assert len(line) >= 10 and max(point.ua for point in line) == until

    def test_it_goes_from_the_first_reading_to_the_last(self) -> None:
        """A tester reads one setting of the anode as 299 on one curve and as 300
        on the next: ended at their mean, the line left readings past it."""
        curves = [[dict(p, ua=p["ua"] + 0.5 * (n % 2) * (p["ua"] in (ANODES_V[0], ANODES_V[-1]))) for p in curve]
                  for n, curve in enumerate(_curves())]
        line = limit_boundary(curves, LIMIT_W)
        assert (line[0].ua, line[-1].ua) == (ANODES_V[0], ANODES_V[-1] + 0.5)

    def test_a_reading_at_the_limit_is_within_it(self) -> None:
        at_it = {"ua": 100.0, "ug1": -5.0, "ug2": SCREEN_V, "ig2": 1000.0 * LIMIT_W / SCREEN_V, "ia": 30.0}
        assert over_the_limit([at_it], LIMIT_W) == []
        over = dict(at_it, ig2=1.001 * at_it["ig2"])
        assert over_the_limit([at_it, over], LIMIT_W) == [over]


def _current(line: Sequence[BoundaryPoint], ua: float) -> float:
    """(past the ends of the line it has none)"""
    return float(np.interp(ua, [point.ua for point in line], [point.ia for point in line], left=np.nan, right=np.nan))


class TestPastTheEndsOfAScan:
    """Nobody has measured there. What is drawn is an estimate, and it may take
    away from what a screen is allowed, not add to it."""

    MEASURED = [BoundaryPoint(100.0, 50.0, True), BoundaryPoint(200.0, 60.0, True)]

    def test_at_a_fixed_screen_it_falls_as_a_space_charge_lets_it_and_goes_on_level(self) -> None:
        """... by the law of three halves: a quarter of the voltage, an eighth of
        the current."""
        line = to_the_walls(self.MEASURED, 0.0, 300.0)
        assert [_current(line, ua) for ua in (0.0, 25.0, 100.0, 200.0, 300.0)] == pytest.approx(
            [0.0, 50.0 / 8.0, 50.0, 60.0, 60.0], rel=0.01)
        assert len(line) > 10

    def test_with_the_screen_tied_the_current_of_the_limit_goes_as_one_over_its_voltage(self) -> None:
        """The power is that voltage by a part of the current that stays."""
        for offset in (0.0, -50.0):
            line = to_the_walls(self.MEASURED, 80.0, 400.0, offset)
            for end, uas in ((self.MEASURED[0], (80.0, 90.0)), (self.MEASURED[1], (250.0, 300.0, 400.0))):
                for ua in uas:
                    assert _current(line, ua) * (ua + offset) == pytest.approx(end.ia * (end.ua + offset), rel=0.01)
            assert (line[0].ua, line[-1].ua) == pytest.approx((80.0, 400.0))

    def test_to_an_anode_at_nothing_it_goes_up_and_does_not_break(self) -> None:
        """There is no screen voltage left there, and no current is too much."""
        for offset in (0.0, -50.0):
            line = to_the_walls(self.MEASURED, 0.0, 200.0, offset)
            uas, ias = zip(*((point.ua, point.ia) for point in line))
            assert np.isfinite([*uas, *ias]).all() and list(uas) == sorted(uas)
            assert ias[0] == pytest.approx(10.0 * self.MEASURED[0].ia)

    @pytest.mark.parametrize("offset", [None, 0.0])
    def test_all_it_adds_is_an_estimate_and_what_was_there_stays(self, offset: Optional[float]) -> None:
        line = to_the_walls(self.MEASURED, 50.0, 300.0, offset)
        assert [point for point in line if point.measured] == self.MEASURED and len(line) > 3
        assert len({point.ua for point in line}) == len(line)
        assert to_the_walls(self.MEASURED, 100.0, 200.0, offset) == self.MEASURED
        # (a view that shows a part of the curves takes nothing away)
        assert to_the_walls(self.MEASURED, 120.0, 150.0, offset) == self.MEASURED
        assert to_the_walls([], 0.0, 300.0, offset) == []

    @pytest.mark.parametrize("name", [EL84_SOVTEK_L1_PENT, EL84_SOVTEK_L2_PENT, EL84_ER_L1_PENT])
    @pytest.mark.parametrize("level", [200.0, 250.0])
    def test_a_scan_that_began_late_lets_no_screen_take_more(self, name: str, level: float) -> None:
        """Held against the line the whole scan measured there. (Drawn level it
        stood up to several times over that, drawn straight to nothing - up to a
        fifth.)"""
        whole = _of_a_level(name, level)
        late = [[p for p in curve if p["ua"] > 95.0] for curve in whole]
        line = to_the_walls(limit_boundary([curve for curve in late if curve], LIMIT_W), 0.0, 300.0)
        measured = [point for point in limit_boundary(whole, LIMIT_W) if point.measured and 15.0 < point.ua < 95.0]
        assert len(measured) > 3
        shares = [_current(line, point.ua) / point.ia for point in measured]
        assert max(shares) < 1.05 and np.median(shares) > 0.4, shares


class TestRealScans:

    @pytest.mark.parametrize("name, level", [
        (name, level) for name in (EL84_SOVTEK_L1_PENT, EL84_ER_L1_PENT) for level in (150.0, 200.0, 250.0)
    ] + [(EL84_SOVTEK_L1_TRI, None)], ids=str)
    def test_every_reading_lies_on_its_own_side(self, name: str, level: float) -> None:
        curves = _tied(name) if level is None else _of_a_level(name, level)
        line = limit_boundary(curves, LIMIT_W)
        uas, ias = [point.ua for point in line], [point.ia for point in line]
        assert len(line) > 20
        sides = {True: 0, False: 0}
        for point in (p for curve in curves for p in curve):
            # (with nothing on the anode the current of every curve is the same)
            if not max(1.0, uas[0]) <= point["ua"] <= uas[-1]:
                continue
            is_over = pg2_w(point) > LIMIT_W
            sides[is_over] += 1
            if abs(pg2_w(point) / LIMIT_W - 1.0) > 0.03:
                assert bool(point["ia"] > np.interp(point["ua"], uas, ias)) is is_over, point
        assert sides[True] and sides[False] > 50

    def test_a_scan_cut_short_foretells_the_line_of_the_whole_one(self) -> None:
        """A protection ends the hot curves, and with them the readings over the
        limit: the line past there is that of the scan that has them."""
        whole = _of_a_level(EL84_SOVTEK_L1_PENT, 200.0)
        until = 120.0
        hot = [any(p["ua"] > until and pg2_w(p) > LIMIT_W for p in curve) for curve in whole]
        cut = [[p for p in curve if p["ua"] <= until or not is_hot] for curve, is_hot in zip(whole, hot)]
        measured = {point.ua: point.ia for point in limit_boundary(whole, LIMIT_W) if point.measured}
        foretold = [point for point in limit_boundary(cut, LIMIT_W) if point.ua > until and point.ua in measured]
        assert len(foretold) > 8 and not any(point.measured for point in foretold)
        for point in foretold:
            assert point.ia == pytest.approx(measured[point.ua], rel=0.06), point

    def test_the_line_goes_up_with_the_anode_at_a_fixed_screen_and_down_with_one_tied_to_it(self) -> None:
        def ends(line: List[BoundaryPoint]) -> List[float]:
            return [np.mean([point.ia for point in part]) for part in (line[3:8], line[-5:])]

        low, high = ends(limit_boundary(_of_a_level(EL84_SOVTEK_L1_PENT, 200.0), LIMIT_W))
        assert high > 1.5 * low
        low, high = ends([p for p in limit_boundary(_tied(EL84_SOVTEK_L1_TRI), LIMIT_W) if p.ua > 100.0])
        assert high < 0.7 * low
