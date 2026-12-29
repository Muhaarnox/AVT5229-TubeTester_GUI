"""Operating points an optimizer must not offer.

An optimizer looks for extremes, and the extremes of a calculation that
went wrong are the first it finds. Three kinds reached its results as
valid points: a stage whose circuit did not solve at part of the cycle
(a pair "delivering" 50 W where its fundamental carries 2 W), harmonics
larger than the fundamental (THD of 130–230 %), and a pair read for the
larger part where its tubes were never measured — a third-party scan
whose top curve came in pieces of a few readings gave megawatts.

Two things stand against them. A measured curve is continued along the
slope of its end no farther than it was scanned, and past that reach
its whole current counts as read off the continuation. And a point
whose figures cannot be trusted is never valid, does not reach the
result, and the result says that some were left out.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pytest

import lm19.optimizer as optimizer
import lm19.optimizer_point as optimizer_point
from lm19.amplifier import (
    NO_COUPLING,
    build_pair_surfaces,
    build_stage_load_line,
    compute_distortion_chebyshev_pp,
    figures_not_to_trust,
    find_intersections_model,
    pp_distortion,
    stage_composite,
)
from lm19.amplifier.constants import (
    BEYOND_SCAN_SHARE_MAX,
    KEY_GUESSED_SHARE,
    THD_NOT_A_STAGE_PCT,
    UNTRUSTED_BEYOND_SCAN,
    UNTRUSTED_NOT_A_STAGE,
    UNTRUSTED_NOT_SOLVED,
    CIRCUIT_PP,
    CIRCUIT_SE,
    HD_METHOD_5POINT,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_DFT,
    OPT_TARGET_MAX_POUT,
    OPT_TARGET_MIN_THD,
)
from lm19.amplifier.measured_surface import MeasuredSurface
from lm19.optimizer import (
    OPT_ERR_NO_VALID_POINTS,
    OPT_WARN_UNTRUSTED_POINTS_DROPPED,
    UNTRUSTED_REASONS,
    OptimizerConstraints,
    OptPoint,
)
from lm19.tube_sim import quick_pentode
from tests._fixtures import figures, figures_of_a_pair

pytestmark = [pytest.mark.smoke_analysis]

FIXTURES = Path(__file__).resolve().parent / "spice_test_data" / "converted"

PENTODE = quick_pentode("EL84")[0]
SCREEN_V = 250.0
LEVELS = [round(-14.0 + k, 1) for k in range(13)]
NO_PA_LIMIT_W = 1000.0


# a sound point: a watt at five per cent
SOUND = dict(pout_mw=1000.0, thd=5.0, hd2=4.0, hd3=3.0, half_swing=3.0)


def _figures(**extra: object) -> Dict:
    return figures(**{**SOUND, "ua_0": 250.0, "ia_0": 40.0, **extra})


def _figures_of_a_pair(**extra: object) -> Dict:
    return figures_of_a_pair(**{**SOUND, "ia_0": 0.0, "iq_per_tube": 30.0, **extra})


class TestFiguresNotToTrust:

    def test_the_reasons(self) -> None:
        assert UNTRUSTED_REASONS == {
            UNTRUSTED_NOT_SOLVED, UNTRUSTED_NOT_A_STAGE,
            UNTRUSTED_BEYOND_SCAN}
        assert "" not in UNTRUSTED_REASONS

    def test_sound_figures_are_trusted(self) -> None:
        assert figures_not_to_trust(_figures()) == ""
        assert figures_not_to_trust(_figures(
            n_not_converged=0, **{KEY_GUESSED_SHARE: 0.0})) == ""

    def test_a_cycle_not_solved_all_the_way(self) -> None:
        """One sample left unsolved is enough: the figure stands on the
        anode held where it could not be."""
        assert figures_not_to_trust(
            _figures(n_not_converged=1)) == UNTRUSTED_NOT_SOLVED

    def test_harmonics_larger_than_the_fundamental(self) -> None:
        assert figures_not_to_trust(
            _figures(thd=THD_NOT_A_STAGE_PCT)) == ""
        assert figures_not_to_trust(_figures(
            thd=THD_NOT_A_STAGE_PCT + 0.01)) == UNTRUSTED_NOT_A_STAGE

    def test_a_signal_read_mostly_off_the_scan(self) -> None:
        assert figures_not_to_trust(_figures(
            **{KEY_GUESSED_SHARE: BEYOND_SCAN_SHARE_MAX})) == ""
        assert figures_not_to_trust(_figures(
            **{KEY_GUESSED_SHARE: BEYOND_SCAN_SHARE_MAX + 0.01},
        )) == UNTRUSTED_BEYOND_SCAN
        # what the next curve of a triode tells there is a reading
        assert figures_not_to_trust(_figures(
            anode_beyond_scan_fraction=0.9, **{KEY_GUESSED_SHARE: 0.1})) == ""
        # a visible share alone is a warning, not a refusal
        assert BEYOND_SCAN_SHARE_MAX > 0.15


# ── a point carries the reason ──

LINE = build_stage_load_line(CIRCUIT_SE, 300.0, 5.0)
CROSSINGS = find_intersections_model(PENTODE, LINE, LEVELS, ug2=SCREEN_V)


def _single(dist: Dict, **limits: object) -> OptPoint:
    return optimizer_point._build_opt_point(
        dist, optimizer_point.StageSetting(300.0, SCREEN_V, -7.0, 5.0, NO_COUPLING), LINE,
        OptimizerConstraints(circuit=CIRCUIT_SE, pa_max_w=NO_PA_LIMIT_W,
                             **limits), HD_METHOD_5POINT,
        max_swing=optimizer_point._reach_of(CROSSINGS, -7.0))


def _pair(monkeypatch, dist: Dict, **limits: object) -> OptPoint:
    monkeypatch.setattr(optimizer_point.PairOfTubes, "figures",
                        lambda *args: dist)
    pair = _pair_of([], None, **limits)
    return pair.point(optimizer_point.StageSetting(300.0, SCREEN_V, -9.0, 8.0, NO_COUPLING))


def _pair_of(tube_a: List[Dict], tube_b: Optional[List[Dict]],
             **limits: object) -> optimizer_point.PairOfTubes:
    return optimizer_point.PairOfTubes(
        tube_a, tube_b,
        OptimizerConstraints(circuit=CIRCUIT_PP, pa_max_w=NO_PA_LIMIT_W, pp_ra_dc=0.1,
                             **limits),
        HD_METHOD_5POINT, ug2_filter=None, ug2_supply=300.0, model=None)


WRONG = [
    (dict(n_not_converged=3), UNTRUSTED_NOT_SOLVED),
    (dict(thd=150.0), UNTRUSTED_NOT_A_STAGE),
    ({KEY_GUESSED_SHARE: 2.0}, UNTRUSTED_BEYOND_SCAN),
]


class TestAPointCarriesTheReason:

    @pytest.mark.parametrize("wrong, reason", WRONG)
    def test_a_single_tube(self, wrong: Dict, reason: str) -> None:
        point = _single(_figures(**wrong))
        assert (point.untrusted, point.valid) == (reason, False)

    @pytest.mark.parametrize("wrong, reason", WRONG)
    def test_a_pair(self, monkeypatch, wrong: Dict, reason: str) -> None:
        point = _pair(monkeypatch, _figures_of_a_pair(**wrong))
        assert (point.untrusted, point.valid) == (reason, False)

    def test_sound_points_carry_none(self, monkeypatch) -> None:
        single = _single(_figures())
        pair = _pair(monkeypatch, _figures_of_a_pair())
        assert (single.untrusted, single.valid) == ("", True)
        assert (pair.untrusted, pair.valid) == ("", True)

    def test_it_is_not_one_a_smaller_swing_may_rescue(
            self, monkeypatch) -> None:
        """Over the distortion limit AND not to be trusted: the point
        does not stay a candidate of the swing phase."""
        capped = _single(_figures(), thd_max_pct=1.0)
        assert (capped.valid, capped.cap_only_fail) == (False, True)
        for point in (
                _single(_figures(n_not_converged=3), thd_max_pct=1.0),
                _pair(monkeypatch, _figures_of_a_pair(n_not_converged=3), thd_max_pct=1.0)):
            assert point.untrusted == UNTRUSTED_NOT_SOLVED
            assert (point.valid, point.cap_only_fail) == (False, False)
            assert optimizer._swing_sweep_candidates(
                [point], OptimizerConstraints()) == []


    def test_but_one_read_past_the_scan_is(self, monkeypatch) -> None:
        """A smaller signal stays where the tubes were measured."""
        point = _pair(monkeypatch, _figures_of_a_pair(**{KEY_GUESSED_SHARE: 2.0}))
        assert (point.untrusted, point.valid) == (UNTRUSTED_BEYOND_SCAN, False)
        assert point.too_wide and point.cap_only_fail
        assert optimizer._swing_sweep_candidates([point], OptimizerConstraints()) == [point]

    @pytest.mark.parametrize("target, louder_mw, tried", [
        (OPT_TARGET_MAX_POUT, 500.0, ["over", "past"]), (OPT_TARGET_MAX_POUT, 9000.0, []),
        (OPT_TARGET_MIN_THD, 500.0, ["past"]), (OPT_TARGET_MIN_THD, 9000.0, ["past"])])
    def test_it_is_tried_at_narrower_swings(self, target: str, louder_mw: float, tried: List[str]) -> None:
        """However little it bends where nobody measured it. One that gives less
        at its widest than the best gives already has no more to give; it may
        have less distortion, though."""
        points = {
            "good": _point(2.0, louder_mw), "over": replace(_point(8.0, 4000.0, valid=False), cap_only_fail=True),
            "past": replace(_point(1.0, 3000.0, untrusted=UNTRUSTED_BEYOND_SCAN), cap_only_fail=True)}
        asked: List[OptPoint] = []
        optimizer._tried_at_narrower(
            list(points.values()), lambda point, _swing: asked.append(point),
            OptimizerConstraints(target=target, thd_max_pct=5.0), lambda: False)
        names = {id(point): name for name, point in points.items()}
        assert list(dict.fromkeys(names[id(point)] for point in asked)) == tried

    def test_it_is_chosen_by_what_it_gives_there(self) -> None:
        """Its figures at the widest swing are of a pair nobody has measured."""
        loud, sound = (replace(_point(3.0, mw, untrusted=UNTRUSTED_BEYOND_SCAN), cap_only_fail=True)
                       for mw in (20000.0, 9000.0))
        tried = {id(loud): [_point(2.0, 1000.0), _point(3.0, 8000.0, valid=False)], id(sound): [_point(2.0, 5000.0)]}
        assert optimizer._swing_sweep_candidates(
            [loud, sound], OptimizerConstraints(target=OPT_TARGET_MAX_POUT), tried) == [sound, loud]


class TestAScanThatEndsAtThePowerOfItsTube:
    """From 100 V up, as an EL84 is scanned: its hot levels have a reading or
    two. Over the widest swing the most of the signal of a pair is read past
    them, and for 9 of 21 such scans the answer was "no valid points"."""

    @pytest.mark.parametrize("target, least_w", [(OPT_TARGET_MAX_POUT, 0.0), (OPT_TARGET_MIN_THD, 2.0)])
    def test_a_pair_is_offered_at_a_swing_it_was_measured_at(self, target: str, least_w: float) -> None:
        whole = quick_pentode("EL84")[1]
        cut = [p for p in whole if p["ua"] >= 100.0 and p["ua"] * p["ia"] <= 12000.0]
        asked = OptimizerConstraints(
            target=target, circuit=CIRCUIT_PP, pa_max_w=12.0, pout_min_w=least_w,
            ug1_range=(-13.0, -7.0), ra_range=(4.0, 12.0), ug1_steps=4, ra_steps=4)
        result = optimizer.optimize_pp(cut, 250.0, asked, ug2_filter=SCREEN_V)
        best = result.best
        assert result.error is None and best.pout_mw > 3000.0
        assert 0.5 < best.half_swing / best.max_swing < 0.95
        assert not any(point.untrusted for point in result.grid_points)
        # ... and what is told of it is what the whole scan tells
        there = optimizer_point.PairOfTubes(
            whole, None, asked, HD_METHOD_CHEBYSHEV, ug2_filter=SCREEN_V, ug2_supply=SCREEN_V, model=None,
        ).point(optimizer_point.StageSetting(250.0, SCREEN_V, best.ug1, best.ra, NO_COUPLING, best.half_swing))
        assert best.pout_mw == pytest.approx(there.pout_mw, rel=0.15)


# ── the result leaves them out ──

def _point(thd: float, pout_mw: float, *, valid: bool = True,
           untrusted: str = "") -> OptPoint:
    return OptPoint(
        ub=300.0, ug2=SCREEN_V, ug1=-7.0, ra=5.0, thd=thd, hd2=thd, hd3=0.0,
        pout_mw=pout_mw, pa_mw=10000.0, ia_0=40.0, ua_0=250.0,
        amp_class="A", max_swing=5.0, valid=valid and not untrusted,
        untrusted=untrusted)


def _at_another_swing(_point: OptPoint, _half_swing: float) -> OptPoint:
    raise AssertionError("a run any figure does for takes no point anew")


class TestTheResultLeavesThemOut:

    def test_they_do_not_reach_it(self) -> None:
        good = _point(2.0, 3000.0)
        weak = _point(1.0, 500.0)
        over = _point(4.0, 9000.0, valid=False)
        absurd = _point(0.1, 1.45e9, untrusted=UNTRUSTED_BEYOND_SCAN)
        unsolved = _point(0.5, 49900.0, untrusted=UNTRUSTED_NOT_SOLVED)
        result = optimizer._build_result(
            [good, absurd, weak, over, unsolved],
            OptimizerConstraints(target=OPT_TARGET_MAX_POUT), _at_another_swing)
        assert result.grid_points == [good, weak, over]
        assert result.best is good
        assert set(map(id, result.pareto_front)) == {id(good), id(weak)}
        assert result.warnings == [OPT_WARN_UNTRUSTED_POINTS_DROPPED]
        assert result.error is None

    @pytest.mark.parametrize("held", [True, False])
    def test_one_past_the_scan_is_told_of_where_it_holds_the_stage(self, held: bool) -> None:
        """Said at every run of a pair on curves, it was read by nobody."""
        good = replace(_point(2.0, 3000.0), half_swing=3.0)
        past = _point(0.1, 9000.0, untrusted=UNTRUSTED_BEYOND_SCAN)
        asked: List[Tuple[OptPoint, float]] = []

        def at_swing(point: OptPoint, swing: float) -> OptPoint:
            asked.append((point, swing))
            return replace(point, untrusted=UNTRUSTED_BEYOND_SCAN if held else "")

        result = optimizer._build_result([good, past], OptimizerConstraints(target=OPT_TARGET_MAX_POUT), at_swing)
        assert result.best is good and result.grid_points == [good]
        assert (good, good.max_swing) in asked
        assert (OPT_WARN_UNTRUSTED_POINTS_DROPPED in result.warnings) is held

    def test_nothing_left_out_nothing_said(self) -> None:
        points = [_point(2.0, 3000.0), _point(4.0, 9000.0, valid=False)]
        result = optimizer._build_result(
            points, OptimizerConstraints(target=OPT_TARGET_MAX_POUT),
            _at_another_swing)
        assert result.grid_points == points
        assert result.warnings == []

    def test_all_of_them_left_out(self) -> None:
        result = optimizer._build_result(
            [_point(150.0, 5.0e6, untrusted=UNTRUSTED_NOT_A_STAGE)],
            OptimizerConstraints(), _at_another_swing)
        assert result.error == OPT_ERR_NO_VALID_POINTS
        assert result.grid_points == [] and result.best is None
        assert result.warnings == [OPT_WARN_UNTRUSTED_POINTS_DROPPED]

    def test_a_run_says_so(self, monkeypatch) -> None:
        """A run of the spectrum method, with the solve said to fail at
        the hot end of the grid."""
        real = optimizer_point.single_ended_figures

        def half_solved(method, crossings, line, ug1_bias, *args, **kwargs):
            dist = real(method, crossings, line, ug1_bias, *args, **kwargs)
            if dist is not None and ug1_bias > -6.5:
                dist["n_not_converged"] = 7
            return dist

        monkeypatch.setattr(optimizer_point, "single_ended_figures", half_solved)
        result = optimizer.optimize_model(
            PENTODE, OptimizerConstraints(
                circuit=CIRCUIT_SE, pa_max_w=NO_PA_LIMIT_W,
                hd_method=HD_METHOD_DFT, ug1_range=(-10.0, -4.0),
                ug1_steps=4, ra_range=(4.0, 6.0), ra_steps=2, swing_steps=1,
                ub_range=(300.0, 300.0), ub_steps=1),
            ug1_values=LEVELS, ug2=SCREEN_V)
        assert result.error is None
        assert OPT_WARN_UNTRUSTED_POINTS_DROPPED in result.warnings
        assert result.grid_points
        assert {p.ug1 for p in result.grid_points} == {-10.0, -8.0}
        assert all(not p.untrusted for p in result.grid_points)

# ── a measured curve is continued no farther than it was scanned ──

def _surface(curves: List[tuple]) -> MeasuredSurface:
    return MeasuredSurface.from_curves([
        (level, np.asarray(ua, dtype=float), np.asarray(ia, dtype=float))
        for level, ua, ia in curves])


class TestTheReachOfACurve:

    # a piece of a hot curve: five readings over 40 V, rising 0.5 mA/V
    PIECE = (-1.0, [100.0, 110.0, 120.0, 130.0, 140.0],
             [50.0, 55.0, 60.0, 65.0, 70.0])
    COLD = (-20.0, [0.0, 100.0, 200.0, 300.0], [0.0, 1.0, 2.0, 3.0])

    def _piece(self, ua: float) -> float:
        surface = _surface([self.COLD, self.PIECE])
        return float(surface.current_on_level(
            np.array([ua]), np.array([1]))[0])

    def test_within_its_own_length_the_slope_is_followed(self) -> None:
        assert self._piece(160.0) == pytest.approx(80.0)
        assert self._piece(180.0) == pytest.approx(90.0)
        assert self._piece(80.0) == pytest.approx(40.0)
        assert self._piece(60.0) == pytest.approx(30.0)

    def test_past_it_the_current_is_held(self) -> None:
        assert self._piece(181.0) == pytest.approx(90.0)
        assert self._piece(440.0) == pytest.approx(90.0)
        assert self._piece(59.0) == pytest.approx(30.0)
        assert self._piece(0.0) == pytest.approx(30.0)

    def test_a_whole_curve_reaches_as_far_as_it_was_scanned(self) -> None:
        """Scanned from zero to the supply, a curve is followed to twice
        the supply — as far as an anode of a pair can go."""
        surface = _surface([self.COLD, self.PIECE])
        cold = [float(surface.current_on_level(
            np.array([ua]), np.array([0]))[0]) for ua in (450.0, 600.0, 900.0)]
        assert cold == pytest.approx([4.5, 6.0, 6.0])

    def test_one_reading_is_held_everywhere(self) -> None:
        surface = _surface([self.COLD, (-1.0, [120.0], [60.0])])
        assert [float(surface.current_on_level(
            np.array([ua]), np.array([1]))[0])
                for ua in (0.0, 120.0, 400.0)] == pytest.approx([60.0] * 3)


# ── past the reach of a curve the whole current is off the scan ──

MU, RA_KOHM = 4.0, 0.8
TRIODE_LEVELS = [-100.0 + 10.0 * k for k in range(11)]
HOT_ABOVE_V = -40.0     # the levels a power limit cut short
CUT_AT_V = 100.0


def _triode_scan(cut_short: bool) -> List[Dict]:
    """A straight-line triode scanned to 400 V — or, ``cut_short``, with
    its hot curves ending at 100 V as a power limit leaves them."""
    points: List[Dict] = []
    for level in TRIODE_LEVELS:
        top = CUT_AT_V if cut_short and level > HOT_ABOVE_V else 400.0
        for ua in range(0, int(top) + 1, 20):
            points.append({
                "ua": float(ua), "ug1": level, "series_id": 0,
                "ia": max(0.0, (ua + MU * level) / RA_KOHM)})
    return points


WHOLE, CUT = _triode_scan(False), _triode_scan(True)
PAIR_LINE = build_stage_load_line(CIRCUIT_PP, 300.0, 8.0, ra_dc=0.1)
HOT_BIAS = -20.0


def _lost_volts(tube_a: List[Dict], tube_b: List[Dict]) -> float:
    composite = stage_composite(tube_a, tube_b, PAIR_LINE, ug1_bias=HOT_BIAS)
    assert len(composite) >= 5
    return max(point["scan_below_v"] for point in composite)


class TestPastTheReachOfEitherTube:
    """At rest both anodes stand near the supply — 200 V above where
    the hot curves of the cut scan end, twice their length: the curves
    above them ended there too, and tell a part of it at most."""

    def test_curves_scanned_all_the_way_lose_nothing(self) -> None:
        assert _lost_volts(WHOLE, WHOLE) <= 0.0

    def test_tube_a_past_its_reach(self) -> None:
        assert _lost_volts(CUT, WHOLE) > 10.0

    def test_tube_b_past_its_reach(self) -> None:
        assert _lost_volts(WHOLE, CUT) > 10.0

    @pytest.mark.parametrize("tube_a, tube_b, reason", [
        (WHOLE, WHOLE, ""),
        (CUT, WHOLE, UNTRUSTED_BEYOND_SCAN),
        (WHOLE, CUT, UNTRUSTED_BEYOND_SCAN),
    ], ids=["whole", "A cut short", "B cut short"])
    def test_the_optimizer_does_not_offer_such_a_pair(
            self, tube_a, tube_b, reason: str) -> None:
        point = _pair_of(tube_a, tube_b).point(optimizer_point.StageSetting(
            300.0, 0.0, HOT_BIAS, 8.0, NO_COUPLING, half_swing=15.0))
        assert point is not None
        assert point.untrusted == reason
        assert point.valid is (reason == "")


# ── a pair read where its tubes were not measured ──

REAL_TRIODE = json.loads((FIXTURES / "triode_300B_curvetracedata.json")
                         .read_text(encoding="utf-8"))["points"]


class TestAPairOffItsScan:
    """The scan of a 300B from a curve tracer: every curve ends where
    the tube reaches its power limit, so the hot ones stop at a hundred
    volts or so, and the top one came in pieces."""

    @staticmethod
    def _run(method: str, **windings: object):
        seen: Dict[str, List[OptPoint]] = {}
        real = optimizer._build_result

        def spy(all_points, constraints, at_swing):
            seen["all"] = list(all_points)
            return real(all_points, constraints, at_swing)

        optimizer._build_result = spy
        try:
            result = optimizer.optimize_pp(
                REAL_TRIODE, ub=350.0, constraints=OptimizerConstraints(
                    circuit=CIRCUIT_PP, pa_max_w=40.0, hd_method=method,
                    ug1_range=(-100.0, 0.0), ug1_steps=11,
                    ra_range=(1.0, 10.0), ra_steps=6, swing_steps=2,
                    **windings))
        finally:
            optimizer._build_result = real
        return result, seen["all"]

    @pytest.mark.parametrize("method", [HD_METHOD_5POINT,
                                        HD_METHOD_CHEBYSHEV])
    @pytest.mark.parametrize("windings", [{}, {"cathode_winding": 0.1}],
                             ids=["plain", "cathode winding"])
    def test_what_is_offered_is_a_stage(self, method: str,
                                        windings: Dict) -> None:
        result, evaluated = self._run(method, **windings)
        left_out = [p for p in evaluated if p.untrusted]
        # (of those past the scan it is told where they hold the stage offered)
        told = OPT_WARN_UNTRUSTED_POINTS_DROPPED in result.warnings
        assert left_out and (told or {p.untrusted for p in left_out} == {UNTRUSTED_BEYOND_SCAN})
        assert result.error is None and result.best is not None
        assert len(result.grid_points) == len(evaluated) - len(left_out)
        assert len(result.grid_points) > len(evaluated) // 3
        for point in result.grid_points:
            assert point.thd <= THD_NOT_A_STAGE_PCT
            # two 300B at 350 V do not make fifty watts
            assert point.pout_mw < 50_000.0
        # the bias of what is left stands where the tube was measured at
        # this supply
        assert result.best.ug1 <= -40.0

    def test_a_piece_among_whole_curves_is_no_hole_in_the_pair(self) -> None:
        """The levels of a single reading between -10 V and the top: held at
        what they read, they made a pair of 18 W one of half a watt for the
        method that fits all of the characteristic."""
        line = build_stage_load_line(CIRCUIT_PP, 350.0, 4.6, ra_dc=0.1)
        assert len([p for p in REAL_TRIODE if p["ug1"] == -4.89]) == 1
        five, fitted = (read(REAL_TRIODE, line, -80.0)
                        for read in (pp_distortion, compute_distortion_chebyshev_pp))
        assert five["half_swing"] == pytest.approx(fitted["half_swing"]) and five["half_swing"] > 79.0
        assert fitted["pout_mw"] == pytest.approx(five["pout_mw"], rel=0.01)
        assert fitted["thd"] == pytest.approx(five["thd"], abs=0.1)

    def test_past_its_reach_the_whole_current_is_off_the_scan(self) -> None:
        """A bias the hot curves were never scanned at this supply for:
        the share of the signal read off the continuation is above any
        doubt."""
        line = build_stage_load_line(CIRCUIT_PP, 250.0, 5.0, ra_dc=0.1)
        surfaces = build_pair_surfaces(REAL_TRIODE, None, None)
        composite = stage_composite(
            REAL_TRIODE, None, line, ug1_bias=-5.0, surfaces=surfaces)
        assert composite
        # volts past the reach of the curves read, at the hot end
        assert max(p["scan_below_v"] for p in composite) > 20.0
