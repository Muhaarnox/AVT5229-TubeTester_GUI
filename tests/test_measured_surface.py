"""A tube as it was measured — the surface Ia(Ua, Ug1).

The reference tube below follows the space-charge law
``ia = K * (ua + MU*ug1)^1.5``; its "measurement" is that law sampled on
a grid of anode voltages and grid levels, with the oddities real scans
have: curves that end early, repeated readings, a scan that starts above
zero volts.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pytest

from lm19.amplifier.distortion import build_pair_surfaces
from lm19.amplifier.measured_surface import (
    END_NODES,
    FRAGMENT_LEVEL_V,
    MIN_LEVELS,
    MeasuredCurve,
    MeasuredSurface,
)
from lm19.constants import SPACE_CHARGE_EXPONENT
from lm19.tube_sim import quick_triode

MU = 17.0
K = 0.002
LEVELS = [float(g) for g in range(-16, 1, 2)]
UA_FIRST, UA_LAST, UA_STEP = 10.0, 400.0, 10.0
UA = np.arange(UA_FIRST, UA_LAST + 1.0, UA_STEP)
EXACT = 1e-12


# written out here, not taken from the code under test
THREE_HALVES = 1.5


def _tube(ua, grid):
    return K * np.maximum(np.asarray(ua, dtype=float) + MU * grid,
                          0.0) ** THREE_HALVES


def _curves() -> List[Tuple[float, np.ndarray, np.ndarray]]:
    return [(g, UA, _tube(UA, g)) for g in LEVELS]


@pytest.fixture(scope="module")
def surface() -> MeasuredSurface:
    built = MeasuredSurface.from_curves(_curves())
    assert built is not None
    return built


def _index(level: float) -> np.ndarray:
    return np.array([LEVELS.index(level)])


class TestInsideTheScan:

    def test_measured_nodes_come_back_as_measured(
        self, surface: MeasuredSurface,
    ) -> None:
        index = np.arange(len(LEVELS))
        for ua in (10.0, 150.0, 400.0):
            assert surface.current_on_level(
                np.full(index.size, ua), index) == pytest.approx(
                    _tube(ua, np.array(LEVELS)), abs=EXACT)

    def test_linear_between_the_nodes_of_a_curve(
        self, surface: MeasuredSurface,
    ) -> None:
        got = surface.current_on_level(np.array([203.0]), _index(-4.0))[0]
        expected = 0.7 * _tube(200.0, -4.0) + 0.3 * _tube(210.0, -4.0)
        assert got == pytest.approx(expected, abs=EXACT)
        # the chord, not the law itself
        assert abs(got - _tube(203.0, -4.0)) > 1e-6

    def test_the_root_is_linear_between_the_levels(self, surface: MeasuredSurface) -> None:
        """... and closer to the tube than the chord is."""
        got = surface.current(np.array([200.0]), np.array([-5.5]))[0]
        low, high = _tube(200.0, -6.0), _tube(200.0, -4.0)
        assert got == pytest.approx((0.75 * np.sqrt(low) + 0.25 * np.sqrt(high)) ** 2,
                                    abs=EXACT)
        truth = _tube(200.0, -5.5)
        assert abs(got - truth) < abs(0.75 * low + 0.25 * high - truth) / 2.0

    def test_on_a_level_both_readings_agree(
        self, surface: MeasuredSurface,
    ) -> None:
        ua = np.array([37.0, 203.0, 391.0])
        for level in (LEVELS[0], -8.0, LEVELS[-1]):
            assert surface.current(ua, np.full(3, level)) == pytest.approx(
                surface.current_on_level(ua, np.repeat(_index(level), 3)),
                abs=EXACT)

    def test_many_points_in_one_pass(self, surface: MeasuredSurface) -> None:
        ua = np.array([300.0, 250.0, 260.0, 399.0])
        level = np.array([-15.0, -9.5, -3.0, -0.5])
        together = surface.current(ua, level)
        apart = [surface.current(ua[i:i + 1], level[i:i + 1])[0]
                 for i in range(4)]
        assert together.tolist() == apart
        assert np.all(np.diff(together) > 0.0)


class TestOutsideTheScan:

    def test_below_the_first_node_along_the_head(
        self, surface: MeasuredSurface,
    ) -> None:
        """The scan starts at ten volts: under it the curve goes on down
        the slope of its first nodes, and stops at no current."""
        top = _index(LEVELS[-1])
        head = np.polyfit(UA[:END_NODES], _tube(UA[:END_NODES], 0.0), 1)[0]
        first = _tube(UA_FIRST, 0.0)
        assert surface.current_on_level(np.array([9.0]), top)[0] == (
            pytest.approx(first - 1.0 * head, rel=1e-9))
        assert first - 1.0 * head > 0.0
        # this curve bends upwards: its head slope is steeper than the
        # chord to the origin, and the continuation runs out of current
        # before the anode voltage does
        assert head > first / UA_FIRST
        assert surface.current_on_level(np.array([0.0]), top)[0] == 0.0

    def test_a_plateau_goes_on_flat_below_its_first_reading(self) -> None:
        """A hot pentode curve scanned from eighty volts up: nothing
        measured says where its knee is, and none is made up."""
        ua = np.array([80.0, 120.0, 160.0, 200.0, 250.0, 300.0])
        flat = np.array([40.0, 40.2, 40.4, 40.6, 40.8, 41.0])
        surface = MeasuredSurface.from_curves(
            [(-6.0, ua, flat), (-4.0, ua, flat + 20.0)])
        got = surface.current_on_level(np.array([40.0]), np.array([0]))[0]
        assert got == pytest.approx(40.0 - 40.0 * 0.005, rel=1e-9)
        assert got > 39.0
        assert surface.outside_scan(
            np.array([40.0, 80.0, 150.0, 330.0]),
            np.zeros(4, dtype=int)).tolist() == [40.0, 0.0, -70.0, 30.0]

    def test_above_the_last_node_along_the_tail(
        self, surface: MeasuredSurface,
    ) -> None:
        top = _index(LEVELS[-1])
        last = _tube(UA_LAST, 0.0)
        beyond = surface.current_on_level(np.array([UA_LAST + 50.0]), top)[0]
        # the curve goes on rising — not held at its last reading ...
        assert beyond > last * 1.05
        # ... along the slope of its last nodes, which a convex curve
        # outruns a little
        tail = np.polyfit(UA[-END_NODES:], _tube(UA[-END_NODES:], 0.0), 1)[0]
        assert beyond == pytest.approx(last + 50.0 * tail, rel=1e-9)
        assert beyond == pytest.approx(_tube(UA_LAST + 50.0, 0.0), rel=0.02)

    def test_how_far_outside_is_reported(
        self, surface: MeasuredSurface,
    ) -> None:
        """Volts past either end of the scan; inside it — the margin to
        the nearer end, negative."""
        index = np.array([0, 0, len(LEVELS) - 1, 0, 0])
        assert surface.outside_scan(
            np.array([UA_LAST + 35.0, UA_LAST - 1.0, UA_LAST,
                      UA_FIRST - 4.0, UA_FIRST + 3.0]),
            index).tolist() == [35.0, -1.0, 0.0, 4.0, -3.0]

    def test_a_curve_that_ends_early_has_its_own_end(self) -> None:
        """Hot curves stop where the dissipation limit stopped the scan."""
        curves = _curves()
        short = UA <= 200.0
        curves[-1] = (LEVELS[-1], UA[short], _tube(UA[short], LEVELS[-1]))
        surface = MeasuredSurface.from_curves(curves)
        top, cold = len(LEVELS) - 1, 0
        assert surface.scanned_to[top] == 200.0
        assert surface.scanned_to[cold] == UA_LAST
        assert surface.outside_scan(
            np.array([260.0, 260.0]),
            np.array([top, cold])).tolist() == [60.0, -140.0]
        # a reading between two levels rests on measurement only where
        # both of them were scanned
        start, end = surface.scan_span_at(np.array([-1.0, -9.0]))
        assert end.tolist() == [200.0, UA_LAST]
        assert start.tolist() == [UA_FIRST, UA_FIRST]
        got = surface.current_on_level(np.array([260.0]), np.array([top]))[0]
        # a straight continuation of a curve that bends upwards: a few
        # percent short sixty volts on, far from the last reading held
        assert got == pytest.approx(_tube(260.0, 0.0), rel=0.05)
        assert got < _tube(260.0, 0.0)
        assert got > _tube(200.0, 0.0) * 1.2

    def test_a_falling_end_is_not_continued(self) -> None:
        """A curve that droops at its end (a kink, noise) is held, not
        sent down to zero."""
        ua = np.array([100.0, 200.0, 300.0, 400.0, 500.0, 600.0])
        surface = MeasuredSurface.from_curves([
            (-2.0, ua, np.array([6.0, 10.0, 14.0, 13.8, 13.4, 13.0])),
            (0.0, ua, np.array([8.0, 12.0, 16.0, 15.8, 15.4, 15.0]))])
        assert surface.current_on_level(
            np.array([601.0, 900.0]), np.array([0, 0])).tolist() == [13.0, 13.0]
        # a rising end of the same length is continued
        rising = MeasuredSurface.from_curves([
            (-2.0, ua, np.array([6.0, 10.0, 13.0, 13.4, 13.8, 14.2])),
            (0.0, ua, np.array([8.0, 12.0, 15.0, 15.4, 15.8, 16.2]))])
        assert rising.current_on_level(
            np.array([601.0, 900.0]), np.array([0, 0])) == pytest.approx([14.204, 15.4])

    def test_above_the_highest_level_the_highest_curve(
        self, surface: MeasuredSurface,
    ) -> None:
        assert surface.current(np.array([200.0]), np.array([3.0]))[0] == (
            pytest.approx(_tube(200.0, LEVELS[-1]), abs=EXACT))

    def test_below_the_lowest_level_towards_cutoff(
        self, surface: MeasuredSurface,
    ) -> None:
        """The law of this tube IS the space-charge law: fitted to its
        two lowest curves it gives the tube itself."""
        for ua, level in ((400.0, -18.0), (400.0, -21.0), (350.0, -19.0)):
            assert surface.current(
                np.array([ua]), np.array([level]))[0] == pytest.approx(
                    _tube(ua, level), abs=1e-9)
        assert SPACE_CHARGE_EXPONENT == THREE_HALVES
        # past cutoff: nothing, not a negative current
        assert surface.current(np.array([300.0]), np.array([-40.0]))[0] == 0.0
        # where the lowest curve carries nothing, nothing below it
        assert surface.current(np.array([100.0]), np.array([-17.0]))[0] == 0.0

    def test_no_rise_with_the_grid_holds_the_lowest_curve(self) -> None:
        ua = np.array([100.0, 200.0])
        surface = MeasuredSurface.from_curves([
            (-4.0, ua, np.array([5.0, 6.0])),
            (-2.0, ua, np.array([5.0, 6.0]))])
        assert surface.current(np.array([200.0]), np.array([-9.0]))[0] == 6.0


class TestHowFarAReadingStandsOutside:
    """Of the curves it is read off, not of those beside them: a hot curve
    ends early, and the one below it is none the shorter for that."""

    #: last anode voltage scanned, by grid level
    ENDS = {-6.0: 300.0, -4.0: 260.0, -2.0: 200.0}

    @staticmethod
    def _ending_at(ends: Dict[float, float]) -> MeasuredSurface:
        curves = []
        for level, last in ends.items():
            ua = np.arange(20.0, last + 1.0, 20.0)
            curves.append((level, ua, _tube(ua, level)))
        built = MeasuredSurface.from_curves(curves)
        assert built is not None
        return built

    @pytest.fixture()
    def ragged(self) -> MeasuredSurface:
        return self._ending_at(self.ENDS)

    @pytest.mark.parametrize("level, ua, volts", [
        (-6.0, 310.0, 10.0), (-4.0, 310.0, 50.0), (-2.0, 310.0, 110.0),
        (-6.0, 250.0, -50.0), (-2.0, 15.0, 5.0)])
    def test_on_a_level_by_its_own_curve(
            self, ragged: MeasuredSurface, level: float, ua: float,
            volts: float) -> None:
        assert ragged.outside_scan_at(ua, level) == pytest.approx(volts)

    @pytest.mark.parametrize("beside", (-0.04, 0.04))
    def test_a_bias_beside_a_level_stands_on_it(
            self, ragged: MeasuredSurface, beside: float) -> None:
        assert ragged.outside_scan_at(250.0, -6.0 + beside) == -50.0
        assert ragged.outside_scan_at(310.0, -4.0 + beside) == 50.0

    @pytest.mark.parametrize("level, volts", ((-5.0, 50.0), (-3.0, 110.0)))
    def test_between_two_by_the_shorter(
            self, ragged: MeasuredSurface, level: float,
            volts: float) -> None:
        assert ragged.outside_scan_at(310.0, level) == pytest.approx(volts)

    def test_above_the_highest_level_by_its_curve(
            self, ragged: MeasuredSurface) -> None:
        assert ragged.outside_scan_at(210.0, -1.0) == pytest.approx(10.0)
        # ... alone, also where the one below it is the shorter
        other = self._ending_at({-6.0: 200.0, -4.0: 260.0, -2.0: 300.0})
        assert other.outside_scan_at(290.0, -1.0) == pytest.approx(-10.0)

    def test_below_the_lowest_by_the_two_it_is_fitted_to(
            self, ragged: MeasuredSurface) -> None:
        assert ragged.outside_scan_at(310.0, -8.0) == pytest.approx(50.0)


class TestBuilding:

    def test_repeated_readings_are_averaged(self) -> None:
        surface = MeasuredSurface.from_curves([
            (0.0, np.array([10.0, 10.0, 20.0]), np.array([1.0, 3.0, 4.0])),
            (-2.0, np.array([10.0, 20.0]), np.array([0.5, 1.0]))])
        assert surface.levels.tolist() == [-2.0, 0.0]      # sorted
        assert surface.current_on_level(
            np.array([10.0]), np.array([1]))[0] == 2.0

    def test_curves_keep_their_own_nodes_on_the_common_grid(self) -> None:
        """Curves scanned at different anode voltages: each is read
        exactly at its own nodes and linearly between them."""
        surface = MeasuredSurface.from_curves([
            (-2.0, np.array([0.0, 100.0, 300.0]), np.array([0.0, 4.0, 6.0])),
            (0.0, np.array([0.0, 50.0, 250.0]), np.array([0.0, 5.0, 9.0]))])
        assert {0.0, 50.0, 100.0, 250.0, 300.0} <= set(surface.ua.tolist())
        low, high = np.array([0]), np.array([1])
        assert surface.current_on_level(np.array([200.0]), low)[0] == 5.0
        assert surface.current_on_level(np.array([150.0]), high)[0] == 7.0

    @pytest.mark.parametrize("curves", [
        [],
        [(0.0, np.array([10.0, 20.0]), np.array([1.0, 2.0]))],
        [(0.0, np.array([]), np.array([])),
         (-2.0, np.array([10.0, 20.0]), np.array([1.0, 2.0]))],
    ])
    def test_one_level_is_not_a_surface(self, curves) -> None:
        assert MeasuredSurface.from_curves(curves) is None
        assert MIN_LEVELS == 2

    def test_a_single_reading_per_level_is_held(self) -> None:
        """A hot curve the scan left after its first point: nothing
        says how its current depends on the anode voltage."""
        surface = MeasuredSurface.from_curves([
            (-2.0, np.array([250.0]), np.array([4.0])),
            (0.0, np.array([250.0]), np.array([9.0]))])
        assert surface.current_on_level(
            np.array([0.0, 125.0, 250.0, 400.0]),
            np.array([1, 1, 1, 1])).tolist() == [9.0, 9.0, 9.0, 9.0]
        assert surface.current(np.array([100.0]), np.array([-1.0]))[0] == 6.25

    def test_single_readings_next_to_whole_curves(self) -> None:
        ua = np.array([0.0, 100.0, 200.0, 300.0])
        surface = MeasuredSurface.from_curves([
            (-4.0, ua, np.array([0.0, 4.0, 5.0, 5.5])),
            (-2.0, np.array([250.0]), np.array([12.0]))])
        assert surface.current_on_level(
            np.array([50.0, 250.0]), np.array([0, 0])).tolist() == [2.0, 5.25]
        assert surface.current_on_level(
            np.array([50.0, 300.0]), np.array([1, 1])).tolist() == [12.0, 12.0]
        assert surface.outside_scan(
            np.array([50.0, 250.0]), np.array([1, 1])).tolist() == [200.0, 0.0]

    def test_pieces_of_one_curve_are_joined(self) -> None:
        """A curve the scan took in two runs: its grid voltage read a
        hair differently each time, and the anode voltages of the two
        runs do not overlap."""
        cold = (-9.0, np.array([0.0, 150.0, 300.0]),
                np.array([0.0, 20.0, 22.0]))
        low = (-7.06, np.array([140.0, 200.0, 260.0]),
               np.array([52.0, 54.0, 56.0]))
        high = (-6.97, np.array([270.0, 300.0]), np.array([56.5, 57.5]))
        surface = MeasuredSurface.from_curves([high, cold, low])
        assert surface.levels.tolist() == pytest.approx([-9.0, -7.015])
        assert (surface.scanned_from[1], surface.scanned_to[1]) == (
            140.0, 300.0)
        assert surface.current_on_level(
            np.array([200.0, 265.0, 300.0]),
            np.array([1, 1, 1])).tolist() == pytest.approx(
                [54.0, 56.25, 57.5])
        assert high[0] - low[0] <= FRAGMENT_LEVEL_V

    def test_close_levels_scanned_side_by_side_stay_apart(self) -> None:
        """Two curves a tenth of a volt apart over the SAME anode
        voltages are two levels, however close."""
        ua = np.array([0.0, 150.0, 300.0])
        surface = MeasuredSurface.from_curves([
            (-7.1, ua, np.array([0.0, 50.0, 52.0])),
            (-7.0, ua, np.array([0.0, 51.0, 53.0]))])
        assert surface.levels.tolist() == [-7.1, -7.0]

    def test_single_readings_a_step_apart_are_not_a_curve(self) -> None:
        """A transfer characteristic taken in fine grid steps: one
        reading per level, each at its own anode voltage. Close levels,
        anode voltages apart — and still nothing to join."""
        surface = MeasuredSurface.from_curves([
            (-7.1, np.array([240.0]), np.array([50.0])),
            (-7.0, np.array([250.0]), np.array([52.0])),
            (-6.9, np.array([260.0]), np.array([54.0]))])
        assert surface.levels.tolist() == [-7.1, -7.0, -6.9]
        assert surface.current_on_level(np.full(3, 300.0), np.arange(3)).tolist() == [50.0, 52.0, 54.0]

    def test_a_single_reading_joins_the_curve_it_belongs_to(self) -> None:
        surface = MeasuredSurface.from_curves([
            (-9.0, np.array([0.0, 150.0, 300.0]), np.array([0.0, 20.0, 22.0])),
            (-7.04, np.array([140.0, 200.0, 260.0]),
             np.array([52.0, 54.0, 56.0])),
            (-6.96, np.array([300.0]), np.array([57.0]))])
        assert surface.levels.tolist() == pytest.approx([-9.0, -7.0])
        assert surface.scanned_to[1] == 300.0

    def test_pieces_further_apart_are_two_levels(self) -> None:
        surface = MeasuredSurface.from_curves([
            (-7.5, np.array([140.0, 260.0]), np.array([50.0, 52.0])),
            (-7.0, np.array([270.0, 300.0]), np.array([56.5, 57.5]))])
        assert surface.levels.tolist() == [-7.5, -7.0]
        assert 0.5 > FRAGMENT_LEVEL_V

    def test_all_readings_at_one_anode_voltage(self) -> None:
        """A transfer characteristic and nothing else."""
        surface = MeasuredSurface.from_curves([
            (g, np.array([250.0]), np.array([10.0 + g])) for g in
            (-6.0, -4.0, -2.0)])
        assert surface.current(
            np.array([30.0, 250.0, 500.0]),
            np.array([-5.0, -3.0, -2.0])) == pytest.approx(
                [(4.0 ** 0.5 + 6.0 ** 0.5) ** 2 / 4.0,
                 (6.0 ** 0.5 + 8.0 ** 0.5) ** 2 / 4.0, 8.0])


# ── a triode past its scan ──

class TestPastTheScanOfATriode:
    """The current of a triode goes by one voltage, ``ua + MU*ug1``: what a
    scan did not reach on one curve it read on the next."""

    POWER_LIMIT_W = 2.0
    SCAN_TOP_V = 200.0

    @classmethod
    def _cut_short(cls) -> List[Tuple[float, np.ndarray, np.ndarray]]:
        """... as a scan leaves it: to 200 V, the hot curves to the power
        limit."""
        curves = []
        for level, ua, ia in _curves():
            kept = (ua <= cls.SCAN_TOP_V) & (ua * ia <= 1000.0 * cls.POWER_LIMIT_W)
            curves.append((level, ua[kept], ia[kept]))
        return curves

    def test_each_curve_goes_on_as_the_one_above_it(self) -> None:
        triode = MeasuredSurface.from_curves(self._cut_short(), of_a_triode=True)
        pentode = MeasuredSurface.from_curves(self._cut_short())
        assert triode is not None and pentode is not None
        # the one just under the highest, one in the middle, one all but cut
        # off where the scan ended
        for level, volts in ((-2.0, 30.0), (-8.0, 100.0), (-12.0, 150.0)):
            index = _index(level)
            ua = triode.scanned_to[index] + volts
            truth = _tube(ua, level)
            along_the_next = triode.current_on_level(ua, index)
            along_the_slope = pentode.current_on_level(ua, index)
            assert along_the_next == pytest.approx(truth, rel=0.01)
            assert truth - along_the_slope > 4.0 * abs(along_the_next - truth)
            assert triode.outside_scan(ua, index) == pytest.approx(volts)

    def test_one_that_ends_cut_off_stands_as_far_from_the_next_as_those_do(self) -> None:
        """At 200 V a grid of -14 V lets nothing through, at -12 V hardly
        anything: no current says how far the two curves are apart."""
        surface = MeasuredSurface.from_curves(self._cut_short(), of_a_triode=True)
        assert surface is not None
        index = _index(-14.0)
        assert surface.current_on_level(np.array([self.SCAN_TOP_V]), index)[0] == 0.0
        for ua in (280.0, 340.0):
            assert surface.current_on_level(np.array([ua]), index)[0] == pytest.approx(
                _tube(ua, -14.0), rel=0.05)

    def test_a_single_reading_goes_on_too(self) -> None:
        curves = self._cut_short()
        level, ua, ia = curves[4]
        curves[4] = (level, ua[-1:], ia[-1:])
        surface = MeasuredSurface.from_curves(curves, of_a_triode=True)
        assert surface is not None
        at = ua[-1:] + 60.0
        assert surface.current_on_level(at, _index(level)) == pytest.approx(
            _tube(at, level), rel=0.02)

    @pytest.mark.parametrize("tube, levels, watts, worst", [
        ("12AU7", range(-30, 1, 2), 2.9, 0.09), ("12AX7", [0.5 * k for k in range(-8, 1)], 1.1, 0.03)])
    def test_of_a_tube_whose_mu_is_no_constant(
            self, tube: str, levels: Sequence[float], watts: float, worst: float) -> None:
        """Sixty volts past the end of a scan to 300 V or to the power of the
        tube, at every grid where it carries a milliampere there."""
        model, _points = quick_triode(tube)

        def truth(ua: np.ndarray, level: float) -> np.ndarray:
            return np.array([max(float(model.ia(float(u), float(level), 0.0)), 0.0) for u in ua])

        curves = []
        for level in levels:
            ua = np.arange(10.0, 301.0, 10.0)
            ia = np.round(truth(ua, level), 2)
            kept = ua * ia <= 1000.0 * watts
            curves.append((float(level), ua[kept], ia[kept]))
        surface = MeasuredSurface.from_curves(curves, of_a_triode=True)
        assert surface is not None
        off = {}
        for index, level in enumerate(surface.levels):
            ua = surface.scanned_to[[index]] + 60.0
            carried = truth(ua, level)
            if carried[0] >= 1.0 and ua[0] <= surface.taken_to[index]:
                off[level] = float((surface.current_on_level(ua, np.array([index])) / carried)[0]) - 1.0
        assert len(off) >= 4 and max(map(abs, off.values())) < worst, off

    def test_the_highest_has_its_slope(self) -> None:
        surface = MeasuredSurface.from_curves(self._cut_short(), of_a_triode=True)
        assert surface is not None
        assert surface.taken_to[-1] == surface.scanned_to[-1]
        assert np.all(surface.taken_to[:-1] > surface.scanned_to[:-1])

    @pytest.mark.parametrize("screen, taken_on", [
        ({}, True), ({"ug2": 250.0}, False)], ids=["a triode", "a pentode"])
    def test_of_the_curves_of_a_pair(self, screen: Dict[str, float], taken_on: bool) -> None:
        """A screen at a supply of its own: the anode hardly steers the
        current, and the next curve is met on its knee."""
        points = [{"ug1": level, "ua": float(u), "ia": float(i), **screen}
                  for level, ua, ia in self._cut_short() for u, i in zip(ua, ia)]
        surfaces = build_pair_surfaces(points)
        assert surfaces is not None
        assert bool(np.any(surfaces[0].taken_to > surfaces[0].scanned_to)) is taken_on


class TestTheEndOfACurveIsReadToAWholeVolt:
    """A curve comes to the limit of its power by short steps, and the tester
    drops the fraction of a volt: its last readings stand a volt or two apart,
    each up to a volt off by itself. One ECC88 read an S of 88 to 120 % of its
    own from scan to scan, for a curve that ended ten volts short of the point
    was taken on by the last two of them."""

    PA_MW = 1500.0
    FALLS_SHORT = 12.0

    def _scanned(self, off: Sequence[float]) -> List[Tuple[float, np.ndarray, np.ndarray]]:
        """The levels of the tube up to the power of its anode: 10 V steps, and
        four short ones at the end. Told whole volts, the anode reads *off* less
        at each of these."""
        curves = []
        for level in (-6.0, -5.0, -4.0, -3.0, -2.0):
            told = np.arange(10.0, 400.0, 1.0)
            under = told[told * _tube(told, level) <= self.PA_MW]
            end = float(under[-1])
            steps = np.concatenate((np.arange(10.0, end - 5.0, 10.0), [end - 4.0, end - 2.0, end - 1.0, end]))
            read = steps.copy()
            read[-4:] -= off
            curves.append((level, read, _tube(steps, level)))
        return curves

    @pytest.mark.parametrize("off", [
        (0.0, 0.0, 0.0, 0.0), (0.9, 0.0, 0.9, 0.0), (0.0, 0.9, 0.0, 0.9), (0.9, 0.9, 0.0, 0.0)])
    def test_it_goes_on_from_its_end_as_a_whole(self, off: Tuple[float, ...]) -> None:
        curves = self._scanned(off)
        for (level, curve) in MeasuredCurve.family(curves, of_a_triode=True)[:-1]:
            ua = curve.scanned_to + self.FALLS_SHORT
            assert curve.current(ua) == pytest.approx(float(_tube(ua, level)), rel=0.02), level

    def test_by_its_last_readings_alone_it_would_be_far_off(self) -> None:
        """(the case is a case)"""
        level, ua, ia = self._scanned((0.0, 0.9, 0.0, 0.9))[0]
        at = float(ua[-1]) + self.FALLS_SHORT
        chord = ia[-1] + (ia[-1] - ia[-2]) / (ua[-1] - ua[-2]) * self.FALLS_SHORT
        assert abs(chord / float(_tube(at, level)) - 1.0) > 0.05

    def test_the_slope_of_its_end_is_that_of_a_stretch_of_volts(self) -> None:
        """... of the hottest curve, which has none above it."""
        slopes = [MeasuredCurve.family(self._scanned(off), of_a_triode=True)[-1][1].tail_slope
                  for off in ((0.0, 0.0, 0.0, 0.0), (0.9, 0.0, 0.9, 0.0), (0.0, 0.9, 0.0, 0.9))]
        assert max(slopes) == pytest.approx(min(slopes), rel=0.08)

    def test_the_two_are_laid_over_where_both_were_read(self) -> None:
        """The next curve begins where this one has little left: below its
        first reading it has no slope to compare with. (Held there at that
        reading, it took the current four per cent too far up.)"""
        begins, late = -np.inf, []
        for level, ua, ia in self._scanned((0.0,) * 4):
            late.append((level, ua[ua >= begins], ia[ua >= begins]))
            begins = float(ua[-1]) - 33.0
        for (level, curve) in MeasuredCurve.family(late, of_a_triode=True)[:-1]:
            ua = curve.scanned_to + self.FALLS_SHORT
            assert curve.current(ua) == pytest.approx(float(_tube(ua, level)), rel=0.005), level
