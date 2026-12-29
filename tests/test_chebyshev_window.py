"""Points at the edge of the swing window of a Chebyshev fit, and the
accuracy of the crossings a model is read at.

A polynomial fit over the swing window gives the harmonics of a sine
drive only if every point enters at its own drive voltage. Measured
levels sit exactly on the edges of the window when the swing was chosen
by them; a swing set by hand, or the points of a stage with feedback
(their drive voltages fall wherever the feedback puts them), do not.
And an edge with no point near it is read where the polynomial runs past
its last point: the nearest point beyond such an edge joins the fit.

The transfer curves below are cubic polynomials: a fit of degree three
or more through exact points returns their coefficients to rounding, so
the harmonics are known in closed form.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pytest

from lm19.amp_engine import AmplifierEngine, AmpParams, SourceResult
from lm19.amplifier import (
    build_stage_load_line,
    compute_distortion_chebyshev,
    compute_distortion_chebyshev_pp,
    find_intersections_model,
)
from lm19.amplifier.constants import (
    CHEBYSHEV_BOUNDARY,
    CHEBYSHEV_EDGE_COVER,
    CIRCUIT_PP,
    CIRCUIT_SE,
    HD_METHOD_5POINT,
    HD_METHOD_CHEBYSHEV,
    MIN_CHEBYSHEV_HARMONIC,
)
from lm19.amplifier.chebyshev import _chebyshev_window
from lm19.amplifier.roots import _chord_root
from lm19.constants import BISECT_TOLERANCE_V, SOURCE_MEASUREMENTS
from tests._coupling_stubs import LinearValve
from tests._real_data import EL84_ER_L1_PENT, real_points

# ── a cubic transfer curve ──
REST_MA = 30.0
A1, A2, A3 = 2.0, 0.08, 0.004           # mA/V, mA/V^2, mA/V^3
BIAS = -8.0
LEVELS = [float(g) for g in range(-16, 1)]
UB = 250.0
RAA = 8.0
EXACT = 1e-9
# a swing of a few levels is read off the curve through the crossings: not the
# cubic itself, and this near it
READ_BETWEEN = 5e-3

# ── a measured EL84 whose levels stand sparse around the swing ──
SCENE_UB = 300.0
SCENE_RA_KOHM = 5.0
SCENE_UG2 = 249.0
SCENE_BIAS = -9.0
SCENE_SWINGS = (1.8, 1.9, 2.0)
NO_PA_LIMIT_W = 1000.0
# Chebyshev against 5-point on the same crossings: 5.94 against 5.46 %
# at 1.9 V. The polynomial run past the last level read 0.88 % there.
SCENE_AGREE_REL = 0.15


def _current(grid: float, bias: float = BIAS) -> float:
    x = grid - bias
    return REST_MA + A1 * x + A2 * x * x + A3 * x ** 3


def _harmonics(swing: float) -> Dict[str, float]:
    """Harmonics of ``_current`` under a sine of amplitude ``swing``."""
    c1 = A1 * swing + 0.75 * A3 * swing ** 3
    return {"hd2": 100.0 * 0.5 * A2 * swing ** 2 / c1,
            "hd3": 100.0 * 0.25 * A3 * swing ** 3 / c1}


def _crossings(levels: List[float], bias: float = BIAS) -> List[Dict]:
    return [{"ug1": g, "ua": UB - 5.0 * (g - bias), "ia": _current(g, bias)}
            for g in levels]


def _taken(u: List[float]) -> List[bool]:
    return [bool(taken) for taken in _chebyshev_window(np.array(u))]


class TestWhichPointsTheFitTakes:

    def test_inside_and_just_beyond_the_edges(self) -> None:
        u = np.array([-1.2, -CHEBYSHEV_BOUNDARY, -1.0, 0.0, 1.0, 1.04, 1.06])
        assert list(_chebyshev_window(u)) == [
            False, True, True, True, True, True, False]
        assert CHEBYSHEV_BOUNDARY > 1.0


class TestAnEdgeNoPointCovers:
    """With no point within ``CHEBYSHEV_EDGE_COVER`` of an edge, the
    nearest point beyond it joins the fit — that one, not the next."""

    def test_the_nearest_point_beyond_joins(self) -> None:
        assert _taken([-1.0, -0.4, 0.3, 0.9, 1.2, 1.5]) == [
            True, True, True, True, True, False]

    def test_the_lower_edge_alike(self) -> None:
        assert _taken([1.0, 0.4, -0.3, -0.9, -1.2, -1.5]) == [
            True, True, True, True, True, False]

    def test_both_edges_open_take_a_point_each(self) -> None:
        assert _taken([-2.2, -1.6, -0.5, 0.0, 0.5, 1.7, 2.3]) == [
            False, True, True, True, True, True, False]

    def test_the_order_of_the_points_does_not_matter(self) -> None:
        assert _taken([1.5, -0.4, 1.2, -1.0, 0.9, 0.3]) == [
            False, True, True, True, True, True]

    def test_a_point_at_the_cover_holds_the_edge(self) -> None:
        """Both ends of the cover: a point on it covers the edge, one a
        hair short of it does not."""
        at_cover = 1.0 - CHEBYSHEV_EDGE_COVER
        assert _taken([-1.0, 0.0, at_cover, 1.3]) == [True, True, True, False]
        short = float(np.nextafter(at_cover, 0.0))
        assert _taken([-1.0, 0.0, short, 1.3]) == [True, True, True, True]
        assert _taken([-at_cover, 0.0, 1.0, -1.3]) == [True, True, True, False]
        assert _taken([-short, 0.0, 1.0, -1.3]) == [True, True, True, True]

    def test_nothing_beyond_adds_nothing(self) -> None:
        assert _taken([-1.0, 0.0, 0.5]) == [True, True, True]

    def test_the_cover_is_the_margin_of_the_window(self) -> None:
        assert CHEBYSHEV_EDGE_COVER == pytest.approx(CHEBYSHEV_BOUNDARY - 1.0)
        assert CHEBYSHEV_EDGE_COVER > 0.0


class TestSingleEnded:

    @pytest.mark.parametrize("swing", (3.85, 3.0, 2.9, 5.75))
    def test_a_swing_just_short_of_a_level(self, swing: float) -> None:
        """3.85 V: the levels at 4 V lie 4 % beyond the edges and belong
        to the fit — at 4 V, where they were read."""
        got = compute_distortion_chebyshev(
            _crossings(LEVELS), ug1_bias=BIAS, half_swing=swing, ub=UB)
        assert got is not None
        expected = _harmonics(swing)
        assert got["half_swing"] == swing
        assert got["manual_swing_clamped"] is False
        assert got["hd2"] == pytest.approx(expected["hd2"], rel=EXACT)
        assert got["hd3"] == pytest.approx(expected["hd3"], rel=EXACT)
        assert got["i_max"] == pytest.approx(
            _current(BIAS + swing), rel=EXACT)
        assert got["i_min"] == pytest.approx(
            _current(BIAS - swing), rel=EXACT)
        # a point moved onto the edge would be off by a tenth of this
        assert expected["hd2"] > 5.0 and expected["hd3"] > 0.3

    def test_an_open_edge_takes_the_level_beyond_it(self) -> None:
        """Bias between the levels: 3.9 V below it a level stands 2.6 %
        beyond the edge and covers it. Above it the last level inside
        stands at 0.82 of the swing — the edge is open — and the level
        7.9 % beyond it joins the fit; the one after it does not."""
        bias, swing = -8.1, 3.8
        points = _crossings(LEVELS, bias)
        u = (np.array(LEVELS) - bias) / swing
        used = np.array(LEVELS)[_chebyshev_window(u)]
        assert (used[0] - bias) / swing == pytest.approx(-3.9 / 3.8)
        assert (used[-2] - bias) / swing < 1.0 - CHEBYSHEV_EDGE_COVER
        assert (used[-1] - bias) / swing == pytest.approx(4.1 / 3.8)
        assert list(used) == [g for g in LEVELS if -12.0 <= g <= -4.0]
        got = compute_distortion_chebyshev(
            points, ug1_bias=bias, half_swing=swing, ub=UB)
        expected = _harmonics(swing)
        assert got["hd2"] == pytest.approx(expected["hd2"], rel=EXACT)
        assert got["hd3"] == pytest.approx(expected["hd3"], rel=EXACT)

    def test_three_levels_inside_and_one_beyond_each_edge(self) -> None:
        """A swing between levels with three of them inside: too few for
        a fit, and read off the curve that goes on through the level beyond
        each edge."""
        swing = 1.5
        inside = [g for g in LEVELS
                  if abs(g - BIAS) <= CHEBYSHEV_BOUNDARY * swing]
        assert len(inside) < MIN_CHEBYSHEV_HARMONIC + 1
        got = compute_distortion_chebyshev(
            _crossings(LEVELS), ug1_bias=BIAS, half_swing=swing, ub=UB)
        assert got is not None
        expected = _harmonics(swing)
        assert got["half_swing"] == swing
        assert got["hd2"] == pytest.approx(expected["hd2"], rel=READ_BETWEEN)
        assert got["hd3"] == pytest.approx(expected["hd3"], rel=READ_BETWEEN)
        assert got["i_max"] == pytest.approx(
            _current(BIAS + swing), rel=READ_BETWEEN)
        assert got["i_min"] == pytest.approx(
            _current(BIAS - swing), rel=READ_BETWEEN)

    def test_the_points_beyond_the_edges_carry_a_narrow_window(self) -> None:
        """Three levels inside 1.95 V are too few for a fit; with the two
        just beyond the edges there are enough."""
        swing = 1.95
        inside = [g for g in LEVELS if abs(g - BIAS) <= swing]
        assert len(inside) < MIN_CHEBYSHEV_HARMONIC + 1
        got = compute_distortion_chebyshev(
            _crossings(LEVELS), ug1_bias=BIAS, half_swing=swing, ub=UB)
        assert got is not None
        expected = _harmonics(swing)
        assert got["hd2"] == pytest.approx(expected["hd2"], rel=EXACT)
        assert got["hd3"] == pytest.approx(expected["hd3"], rel=EXACT)

    def test_levels_on_the_edges_as_before(self) -> None:
        got = compute_distortion_chebyshev(
            _crossings(LEVELS), ug1_bias=BIAS, half_swing=4.0, ub=UB)
        expected = _harmonics(4.0)
        assert got["hd2"] == pytest.approx(expected["hd2"], rel=EXACT)
        assert got["hd3"] == pytest.approx(expected["hd3"], rel=EXACT)


class TestAMeasuredStageWithSparseLevels:
    """EL84 of a real scan, single-ended 300 V / 5 kOhm at -9 V, read as
    the panel reads it. The levels stand a volt apart: over 1.8 to 2.0 V
    of swing three of them lie inside the window and the upper edge has
    none near it — the next level stands half a swing past it."""

    @pytest.fixture(scope="class")
    def engine(self) -> AmplifierEngine:
        engine = AmplifierEngine()
        engine.set_data(real_points(EL84_ER_L1_PENT), series_labels={},
                        srk=None, is_triode=False, series_models=None)
        return engine

    @staticmethod
    def _read(engine: AmplifierEngine, swing: float,
              method: str) -> SourceResult:
        params = AmpParams(
            circuit=CIRCUIT_SE, ub=SCENE_UB, ra=SCENE_RA_KOHM,
            ug1_bias=SCENE_BIAS, half_swing=swing, ug2_filter=SCENE_UG2,
            hd_method=method, series_id=0, sources=[SOURCE_MEASUREMENTS],
            pa_max=NO_PA_LIMIT_W)
        return engine.analyze(params).per_source[SOURCE_MEASUREMENTS]

    @pytest.mark.parametrize("swing", SCENE_SWINGS)
    def test_chebyshev_reads_what_5point_reads(
            self, engine: AmplifierEngine, swing: float) -> None:
        own = self._read(engine, swing, HD_METHOD_CHEBYSHEV)
        five_point = self._read(engine, swing, HD_METHOD_5POINT)
        assert own.method_used == HD_METHOD_CHEBYSHEV
        assert own.dist["thd"] == pytest.approx(
            five_point.dist["thd"], rel=SCENE_AGREE_REL)

    def test_the_figure_grows_with_the_swing(
            self, engine: AmplifierEngine) -> None:
        figures = [self._read(engine, swing, HD_METHOD_CHEBYSHEV).dist["thd"]
                   for swing in SCENE_SWINGS]
        assert figures == sorted(figures)


class TestPushPull:
    """The pair: its composite is the odd part of the same cubic."""

    @staticmethod
    def _measured() -> List[Dict]:
        return [{"ug1": g, "ua": ua, "ia": _current(g)}
                for g in LEVELS for ua in (UB - 100.0, UB, UB + 100.0)]

    @staticmethod
    def _third(swing: float) -> float:
        c1 = 2.0 * A1 * swing + 1.5 * A3 * swing ** 3
        return 100.0 * 0.5 * A3 * swing ** 3 / c1

    @pytest.mark.parametrize("swing", (3.85, 4.0, 5.75, 2.9))
    def test_a_swing_just_short_of_a_level(self, swing: float) -> None:
        line = build_stage_load_line(CIRCUIT_PP, UB, RAA)
        got = compute_distortion_chebyshev_pp(
            self._measured(), line, ug1_bias=BIAS, half_swing=swing)
        assert got is not None
        assert got["half_swing"] == swing
        assert got["hd3"] == pytest.approx(self._third(swing), rel=1e-7)
        assert got["hd2"] < 1e-7
        assert got["i_max"] == pytest.approx(
            _current(BIAS + swing) - _current(BIAS - swing), rel=1e-7)
        assert self._third(swing) > 0.3

    def test_three_levels_inside_and_one_beyond_each_edge(self) -> None:
        """The twin of the single-ended pin: the composite of the pair is
        read the same way."""
        swing = 1.5
        line = build_stage_load_line(CIRCUIT_PP, UB, RAA)
        inside = [g for g in LEVELS
                  if abs(g - BIAS) <= CHEBYSHEV_BOUNDARY * swing]
        assert len(inside) < MIN_CHEBYSHEV_HARMONIC + 1
        got = compute_distortion_chebyshev_pp(
            self._measured(), line, ug1_bias=BIAS, half_swing=swing)
        assert got is not None
        assert got["half_swing"] == swing
        assert got["hd3"] == pytest.approx(self._third(swing), rel=1e-7)
        assert got["hd2"] < 1e-7
        assert got["i_max"] == pytest.approx(
            _current(BIAS + swing) - _current(BIAS - swing), rel=1e-7)


class TestCrossingsOfAModel:
    """Where a model meets the load line: on the chord of the last
    bracket of the bisection, not in its middle."""

    S_MA_V, RI_KOHM = 2.0, 8.0
    RA_KOHM = 20.0

    def test_the_zero_of_the_chord(self) -> None:
        lo = np.array([10.0, 10.0, 10.0, 10.0])
        hi = np.array([11.0, 11.0, 11.0, 11.0])
        d_lo = np.array([-1.0, -3.0, 0.0, 2.0])
        d_hi = np.array([1.0, 1.0, 5.0, 2.0])
        got = _chord_root(lo, hi, d_lo, d_hi)
        assert list(got) == pytest.approx([10.5, 10.75, 10.0, 10.5])

    def test_a_linear_tube_is_met_exactly(self) -> None:
        """Its residual IS a straight line: the crossings come out to
        rounding, far inside the width the bisection stops at."""
        valve = LinearValve(self.S_MA_V, self.RI_KOHM, screen_mu=1.0)
        line = build_stage_load_line(CIRCUIT_SE, UB, self.RA_KOHM)
        levels = [-9.0, -7.0, -5.0, -3.0]
        found = find_intersections_model(
            valve, line, levels, ug2=0.0, ua_range=(1.0, UB))
        assert [p["ug1"] for p in found] == levels
        for p in found:
            # S*g + ua/Ri = (Ub - ua)/Ra
            ua = (UB / self.RA_KOHM - self.S_MA_V * p["ug1"]) / (
                1.0 / self.RI_KOHM + 1.0 / self.RA_KOHM)
            assert p["ua"] == pytest.approx(ua, abs=1e-9)
            assert p["ia"] == pytest.approx(
                (UB - ua) / self.RA_KOHM, abs=1e-9)
        assert BISECT_TOLERANCE_V > 1e-4
