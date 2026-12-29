"""The transconductance read off measured curves is that of the rest
point.

A scan stops where the anode dissipation reaches its limit, so the hot
curves end below the supply voltage — where the rest point of a
transformer stage stands. Each level used to give the mean of its
readings inside a window around the rest anode voltage: a curve cut
inside the window gave the current of its end, a lower anode voltage,
and the slope across the levels came out a fifth too small (7.8 against
9.8 mA/V on a triode-connected EL84). And a straight line across six or
seven levels of a bent curve is the slope of a wide stretch of it.
"""

from __future__ import annotations

from typing import Dict, List

import pytest

import lm19.amplifier.stage_params as stage_params
from lm19.amp_engine import (
    WARN_GM_ONE_SIDED,
    AmplifierEngine,
    AmpParams,
)
from lm19.amplifier import (
    KEY_GM_ONE_SIDED,
    build_stage_load_line,
    find_intersections,
    interp_intersection,
)
from lm19.amplifier.constants import (
    CIRCUIT_CF,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    HD_METHOD_5POINT,
    Q_WINDOW_UA_V,
)
from lm19.amplifier.stage_params import (
    GM_LEVELS_ONE_SIDE,
    GM_LEVELS_PER_SIDE,
    _current_at,
    _levels_across,
    _levels_around,
    _numerical_gm_ra,
    _slope_at,
    model_gm_ra,
)
from lm19.constants import SOURCE_MEASUREMENTS
from lm19.tube_sim import ScanGrid, load_model

pytestmark = [pytest.mark.smoke_analysis]

# ── module local constants ──
TUBE = "EL84"
UB = 250.0
LOAD_KOHM = 5.0
WINDING_KOHM = 0.2
SCAN_PA_LIMIT_W = 12.0
MW_PER_W = 1000.0
# the two scans of one tube agree, and each agrees with the tube
SAME_TUBE = 0.03


@pytest.fixture(scope="module")
def tube() -> object:
    return load_model(TUBE)


@pytest.fixture(scope="module")
def whole(tube: object) -> List[Dict]:
    """A triode-connected scan, every curve to its end."""
    scan = tube.generate_scan(ScanGrid(
        ua=(0, 300, 10), ug1=(-20, 0, 1.0), ug2=None, ug2_track_ua=True,
        uh=6.3, ih=0.76))
    return [dict(p, ug2=0.0) for p in scan]


@pytest.fixture(scope="module")
def cut(whole: List[Dict]) -> List[Dict]:
    """The same scan as a tester takes it: every curve stops where the
    anode dissipation reaches the limit."""
    return [p for p in whole
            if p["ua"] * p["ia"] / MW_PER_W <= SCAN_PA_LIMIT_W]


def _measured(points: List[Dict], circuit: str, bias: float) -> Dict:
    line = build_stage_load_line(circuit, UB, LOAD_KOHM, ra_dc=WINDING_KOHM)
    crossings = find_intersections(points, line, ug1_bias=bias)
    figures = _numerical_gm_ra(points, crossings, bias)
    assert figures is not None
    rest = interp_intersection(crossings, bias)
    return {**figures, "ua": rest["ua"]}


def _of_the_tube(tube: object, ua: float, bias: float) -> float:
    """Slope of the triode-connected tube at a point, from the tube
    itself: the screen follows the anode."""
    step = 0.01
    return (tube.ia(ua, bias + step, ua) - tube.ia(ua, bias - step, ua)) / (
        2.0 * step)


# ── the acceptance: a scan cut by the dissipation limit ───────────────

class TestAScanCutByTheDissipationLimit:

    def test_the_hot_curves_end_below_the_rest_point(
            self, cut: List[Dict]) -> None:
        """What the case is made of: at the rest voltage of the
        transformer stage the curves above the bias are no longer
        there, those below are."""
        reach = {level: max(p["ua"] for p in cut if p["ug1"] == level)
                 for level in (-10.0, -8.0, -6.0, -4.0)}
        assert reach[-10.0] > 243.0 > reach[-6.0] > reach[-4.0]

    @pytest.mark.parametrize("bias", [-10.0, -9.0, -8.0])
    def test_the_slope_is_that_of_the_whole_scan(
            self, whole: List[Dict], cut: List[Dict], bias: float) -> None:
        of_whole = _measured(whole, CIRCUIT_SE_XFMR, bias)
        of_cut = _measured(cut, CIRCUIT_SE_XFMR, bias)
        assert of_cut["gm"] == pytest.approx(of_whole["gm"], rel=SAME_TUBE)

    @pytest.mark.parametrize("bias", [-10.0, -9.0, -8.0])
    def test_and_that_of_the_tube(
            self, tube: object, cut: List[Dict], bias: float) -> None:
        of_cut = _measured(cut, CIRCUIT_SE_XFMR, bias)
        assert of_cut["gm"] == pytest.approx(
            _of_the_tube(tube, of_cut["ua"], bias), rel=SAME_TUBE)

    @pytest.mark.parametrize("circuit", [CIRCUIT_SE, CIRCUIT_SE_XFMR])
    @pytest.mark.parametrize("bias", [-12.0, -10.0, -8.0])
    def test_a_whole_scan_gives_the_slope_of_the_tube(
            self, tube: object, whole: List[Dict], circuit: str,
            bias: float) -> None:
        figures = _measured(whole, circuit, bias)
        assert figures["gm"] == pytest.approx(
            _of_the_tube(tube, figures["ua"], bias), rel=SAME_TUBE)
        assert figures[KEY_GM_ONE_SIDED] is False


# ── the current of a level at the rest anode voltage ──────────────────

def _curve(first: float, last: float, step: float = 10.0,
           slope: float = 0.05, at_zero: float = 2.0) -> List[Dict]:
    """A straight curve: ia = at_zero + slope * ua."""
    count = int(round((last - first) / step)) + 1
    return [{"ua": first + n * step, "ia": at_zero + slope * (first + n * step)}
            for n in range(count)]


class TestTheCurrentOfALevelAtTheRestVoltage:

    def test_inside_the_curve_it_is_read_between_two_readings(self) -> None:
        assert _current_at(_curve(0.0, 300.0), 243.0) == pytest.approx(
            2.0 + 0.05 * 243.0)

    def test_a_curve_that_ends_short_is_continued_along_its_slope(
            self) -> None:
        """Not read at its end: that is the current of another
        voltage."""
        ended = _curve(0.0, 230.0)
        assert _current_at(ended, 243.0) == pytest.approx(2.0 + 0.05 * 243.0)
        assert _current_at(ended, 243.0) != pytest.approx(ended[-1]["ia"])

    def test_a_curve_that_starts_above_is_continued_down(self) -> None:
        assert _current_at(_curve(250.0, 300.0), 243.0) == pytest.approx(
            2.0 + 0.05 * 243.0)

    def test_no_further_than_the_window(self) -> None:
        ended = _curve(0.0, 230.0)
        assert _current_at(ended, 230.0 + Q_WINDOW_UA_V) is not None
        assert _current_at(ended, 230.0 + Q_WINDOW_UA_V + 0.5) is None
        started = _curve(250.0, 300.0)
        assert _current_at(started, 250.0 - Q_WINDOW_UA_V) is not None
        assert _current_at(started, 250.0 - Q_WINDOW_UA_V - 0.5) is None

    def test_a_continued_current_does_not_go_below_zero(self) -> None:
        falling = [{"ua": 220.0, "ia": 0.5}, {"ua": 230.0, "ia": 0.1}]
        assert _current_at(falling, 240.0) == 0.0

    def test_a_single_reading_is_all_its_curve_says(self) -> None:
        assert _current_at([{"ua": 240.0, "ia": 7.0}], 243.0) == 7.0
        assert _current_at([{"ua": 240.0, "ia": 7.0}], 300.0) is None

    def test_the_readings_need_not_be_in_order(self) -> None:
        curve = list(reversed(_curve(0.0, 300.0)))
        assert _current_at(curve, 243.0) == pytest.approx(2.0 + 0.05 * 243.0)


# ── which levels the slope is read from ───────────────────────────────

LEVELS = [-12.0, -10.0, -8.0, -6.0, -4.0, -2.0]


class TestTheLevelsTheSlopeIsReadFrom:

    def test_as_many_from_below_as_from_above(self) -> None:
        assert _levels_around(LEVELS, -7.0) == (
            [-10.0, -8.0, -6.0, -4.0], False)
        assert GM_LEVELS_PER_SIDE == 2

    def test_of_those_that_draw_about_its_current_there_are_more(self) -> None:
        """Each of them reads its anode up to a volt off, by itself: of two to
        a side the S of a 6S19P wandered by 13 % from scan to scan. Near the
        cut-off the curve bends too much for it."""
        steady = {float(-u): 200.0 - 6.0 * u for u in range(8, 25)}
        assert _levels_across(steady, -15.0) == ([-19.0, -18.0, -17.0, -16.0, -15.0, -14.0, -13.0, -12.0, -11.0], False)
        assert _levels_across(steady, -10.5)[0] == [-13.0, -12.0, -11.0, -10.0, -9.0, -8.0]
        near_the_cut_off = {float(-u): 0.3 * max(18.0 - u, 0.0) ** 2 for u in range(8, 25)}
        assert _levels_across(near_the_cut_off, -15.0) == ([-17.0, -16.0, -15.0, -14.0, -13.0], False)

    def test_none_or_one_give_what_they_have(self) -> None:
        assert _levels_across({}, -2.0) == ([], False)
        assert _levels_across({-3.0: 5.0}, -2.0) == ([-3.0], True)

    def test_the_level_the_grid_stands_on_is_one_of_them(self) -> None:
        assert _levels_around(LEVELS, -8.0) == (
            [-12.0, -10.0, -8.0, -6.0, -4.0], False)

    def test_the_shorter_side_sets_the_count_and_never_two(self) -> None:
        """Two levels are a straight line: between the last level and the one
        before it the slope of an ECC83 read a tenth high."""
        assert _levels_around(LEVELS, -3.0) == ([-6.0, -4.0, -2.0], False)
        assert _levels_around(LEVELS, -11.0) == ([-12.0, -10.0, -8.0], False)
        assert _levels_around(LEVELS, -4.0) == ([-8.0, -6.0, -4.0, -2.0][1:], False)
        assert _levels_around([-4.0, -2.0], -3.0) == ([-4.0, -2.0], False)

    def test_one_side_alone_is_flagged(self) -> None:
        assert _levels_around(LEVELS, -1.0) == ([-6.0, -4.0, -2.0], True)
        assert _levels_around(LEVELS, -13.0) == ([-12.0, -10.0, -8.0], True)
        assert GM_LEVELS_ONE_SIDE == 3

    def test_on_the_last_level_the_others_are_one_side(self) -> None:
        assert _levels_around(LEVELS, -2.0) == (
            [-8.0, -6.0, -4.0, -2.0], True)

    def test_a_single_level_is_no_side(self) -> None:
        assert _levels_around([-8.0], -8.0) == ([-8.0], False)
        assert _levels_around([], -8.0) == ([], False)


# ── the slope at the rest grid voltage ────────────────────────────────

def _bent(grid: float) -> float:
    """A characteristic whose bend changes along it: a square law with
    a cubic term, cut off at -14 V."""
    return 0.4 * (grid + 14.0) ** 2 + 0.03 * (grid + 14.0) ** 3


def _its_slope(grid: float) -> float:
    return 0.8 * (grid + 14.0) + 0.09 * (grid + 14.0) ** 2


class TestTheSlopeAtTheRestGridVoltage:

    @pytest.mark.parametrize("grid", [-7.0, -8.6, -9.9, -6.2])
    def test_between_levels_it_is_the_slope_there(self, grid: float) -> None:
        levels = [-10.0, -8.0, -6.0, -4.0]
        slope = _slope_at(levels, [_bent(u) for u in levels], grid)
        assert slope == pytest.approx(_its_slope(grid), rel=1e-9)
        # a straight line through the same levels gives one slope for
        # every grid voltage: that of their middle
        middle = _its_slope(-7.0)
        if grid != -7.0:
            assert slope != pytest.approx(middle, rel=0.02)

    def test_a_parabola_would_miss_the_change_of_the_bend(self) -> None:
        """What the cubic is for: the four levels fitted with a degree
        less give another slope at the same point."""
        import numpy as np
        levels = [-10.0, -8.0, -6.0, -4.0]
        currents = [_bent(u) for u in levels]
        parabola = np.polyfit(levels, currents, 2)
        missed = float(np.polyval(np.polyder(parabola), -9.9))
        assert missed != pytest.approx(_its_slope(-9.9), rel=0.02)

    @pytest.mark.parametrize("grid", [-2.0, -1.0, -3.5])
    def test_at_the_end_of_levels_of_one_side(self, grid: float) -> None:
        """Three levels have a parabola to give: exact on a square
        law."""
        levels = [-6.0, -4.0, -2.0]
        square = [0.4 * (u + 14.0) ** 2 for u in levels]
        assert _slope_at(levels, square, grid) == pytest.approx(
            0.8 * (grid + 14.0), rel=1e-9)

    def test_two_levels_give_their_straight_line(self) -> None:
        assert _slope_at([-8.0, -6.0], [10.0, 16.0], -7.3) == pytest.approx(
            3.0, rel=1e-12)


# ── one side alone: flagged, and said ─────────────────────────────────

class TestLevelsOnOneSideOfTheRestPoint:

    @pytest.fixture(scope="class")
    def edge(self, whole: List[Dict]) -> List[Dict]:
        """A scan whose grid levels end at the bias: nothing hotter was
        measured."""
        return [p for p in whole if p["ug1"] <= -8.0]

    def test_the_figures_carry_the_flag(
            self, tube: object, edge: List[Dict]) -> None:
        figures = _measured(edge, CIRCUIT_SE_XFMR, -8.0)
        assert figures[KEY_GM_ONE_SIDED] is True
        # continued from the colder levels, still the slope of the tube
        assert figures["gm"] == pytest.approx(
            _of_the_tube(tube, figures["ua"], -8.0), rel=0.06)

    def _analysis(self, points: List[Dict], circuit: str = CIRCUIT_SE_XFMR,
                  bias: float = -8.0) -> object:
        engine = AmplifierEngine()
        engine.set_data(points, is_triode=True)
        result = engine.analyze(AmpParams(
            circuit=circuit, ub=UB, ra=LOAD_KOHM, ra_dc=WINDING_KOHM,
            cf_rk=3.0, cf_rl=10.0, ug1_bias=bias, half_swing=2.0,
            hd_method=HD_METHOD_5POINT, series_id=0,
            sources=[SOURCE_MEASUREMENTS], pa_max=100.0))
        return result.per_source[SOURCE_MEASUREMENTS]

    def test_the_panel_says_the_gain_is_an_estimate(
            self, edge: List[Dict]) -> None:
        source = self._analysis(edge)
        assert source.stage is not None
        assert source.stage[KEY_GM_ONE_SIDED] is True
        assert {"code": WARN_GM_ONE_SIDED} in source.warnings

    def test_levels_on_both_sides_say_nothing(
            self, whole: List[Dict]) -> None:
        source = self._analysis(whole, bias=-9.0)
        assert source.stage[KEY_GM_ONE_SIDED] is False
        assert WARN_GM_ONE_SIDED not in [w["code"] for w in source.warnings]

    def test_a_follower_carries_the_flag_too(
            self, monkeypatch: pytest.MonkeyPatch,
            whole: List[Dict]) -> None:
        real = stage_params._numerical_gm_ra

        def one_sided(*args: object, **kwargs: object) -> Dict:
            figures = real(*args, **kwargs)
            assert figures is not None
            return {**figures, KEY_GM_ONE_SIDED: True}

        monkeypatch.setattr(stage_params, "_numerical_gm_ra", one_sided)
        source = self._analysis(whole, circuit=CIRCUIT_CF, bias=-9.0)
        assert source.stage is not None
        assert source.stage[KEY_GM_ONE_SIDED] is True
        assert {"code": WARN_GM_ONE_SIDED} in source.warnings

    def test_figures_of_a_model_are_not_flagged(
            self, tube: object, edge: List[Dict]) -> None:
        figures = model_gm_ra(tube, 240.0, -8.0, 240.0)
        assert not figures.get(KEY_GM_ONE_SIDED)
