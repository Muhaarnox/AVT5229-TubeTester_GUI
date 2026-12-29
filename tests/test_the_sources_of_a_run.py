"""What a run of the optimizer asks a stage at, and what it is told of it.

The grid, the search of the swing and the refinement ask one source for their
points: a tube on its measured curves, a tube on its model, a pair. A setting has
to reach it whole, and what it could not do has to come out in the result - a
level, a swing or a warning lost on the way leaves a run that ends as if all
was well.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pytest

import lm19.optimizer_point as optimizer_point
from lm19.amplifier import NO_COUPLING, StageCoupling
from lm19.amplifier.constants import (
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    HD_METHOD_5POINT,
    HD_METHOD_AUTO,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_DFT,
    OPT_TARGET_MAX_POUT,
)
from lm19.optimizer import (
    optimize_measurements,
    optimize_model,
    optimize_pp,
    refine_optimum,
    refine_pareto_front,
)
from lm19.optimizer_point import (
    OPT_WARN_SCREEN_POWER_UNKNOWN,
    OptimizerConstraints,
    OptPoint,
    PairOfTubes,
    StageSetting,
    TubeOnModel,
)
from lm19.optimizer_refine import _Refinement, _setup_refine_xbounds
from lm19.stage_fields import StageFields
from lm19.tube_sim import ScanGrid, TubeModel, quick_pentode
from tests._fixtures import screen_current

SUPPLY_V = SCREEN_V = 250.0


@pytest.fixture(scope="module")
def pentode() -> Tuple[TubeModel, List[Dict]]:
    return quick_pentode("EL84")


def _asked(circuit: str, **more: Any) -> OptimizerConstraints:
    base: Dict[str, Any] = dict(
        circuit=circuit, hd_method=HD_METHOD_5POINT, pa_max_w=1000.0,
        ug1_range=(-10.0, -6.0), ug1_steps=3, ra_range=(4.0, 8.0), ra_steps=2,
        swing_steps=1)
    return OptimizerConstraints(**{**base, **more})


class TestThePlaceAStageIsAskedAt:

    def test_a_pair_is_driven_by_what_its_field_holds(self, pentode: Tuple) -> None:
        """A search goes over any swing; the panel shows two places of it, and
        the figures are to be those of the stage it shows."""
        asked = _asked(CIRCUIT_PP, pp_raa=8.0, fields=StageFields(swing=2))
        pair = PairOfTubes(pentode[1], None, asked, HD_METHOD_5POINT,
                           ug2_filter=SCREEN_V, ug2_supply=SCREEN_V, model=None)
        between, below = (pair.point(StageSetting(
            300.0, SCREEN_V, -9.0, 8.0, NO_COUPLING, half_swing=swing))
            for swing in (4.567, 4.56))
        assert between.half_swing == 4.56
        assert (between.thd, between.pout_mw) == (below.thd, below.pout_mw)

    def test_each_screen_level_has_the_grid_levels_it_was_scanned_at(
            self, pentode: Tuple, monkeypatch: pytest.MonkeyPatch) -> None:
        """A model asked at the levels of another screen gives the crossings
        of a tube nobody measured."""
        model, _points = pentode
        spans = {200.0: (-14.0, -2.0, 2.0), 250.0: (-15.0, -3.0, 3.0)}
        points = [p for screen, span in spans.items() for p in model.generate_scan(
            ScanGrid(ua=(20, 400, 20), ug1=span, ug2=(screen, screen, 1.0)))]
        real, levels_at = optimizer_point.find_stage_intersections, {}

        def spy(stage: Any, line: Any, levels: Sequence[float], *,
                ug2: float, **more: Any) -> List[Dict]:
            levels_at.setdefault(ug2, set()).add(tuple(sorted(levels)))
            return real(stage, line, levels, ug2=ug2, **more)

        monkeypatch.setattr(optimizer_point, "find_stage_intersections", spy)
        found = optimize_measurements(
            points, SUPPLY_V, _asked(CIRCUIT_SE_XFMR, hd_method=HD_METHOD_CHEBYSHEV),
            ug2_values=list(spans), model=model)
        assert found.grid_points
        assert levels_at == {
            screen: {tuple(sorted({p["ug1"] for p in points if p["ug2"] == screen}))}
            for screen in spans}


class TestTheStageOfARefinement:

    @pytest.mark.parametrize("sweeps", [
        dict(ub_range=(200.0, 320.0), ug2_range=(180.0, 260.0)),
        dict(ub_range=(200.0, 320.0)), dict(ug2_range=(180.0, 260.0)), {}])
    def test_is_the_point_it_sets_out_from(
            self, pentode: Tuple, sweeps: Dict[str, Tuple[float, float]]) -> None:
        """The numbers a search moves are laid out in one place and read back
        in another: the first stage it tries is the one it was given."""
        asked = _asked(CIRCUIT_SE_XFMR, **sweeps)
        best = OptPoint(
            ub=262.0, ug2=221.0, ug1=-7.5, ra=6.25, thd=3.0, hd2=2.0, hd3=1.0,
            pout_mw=900.0, pa_mw=9000.0, ia_0=36.0, ua_0=250.0, amp_class="A",
            max_swing=7.0, half_swing=4.4, ul_tap=0.43, cathode_winding=0.1)
        varied = dict(vary_ub="ub_range" in sweeps, vary_ug2="ug2_range" in sweeps)
        numbers, _bounds = _setup_refine_xbounds(best, asked, has_swing=True, **varied)
        refinement = _Refinement(
            best, TubeOnModel(pentode[0], lambda _ug2: [], asked, HD_METHOD_CHEBYSHEV),
            asked, moves_the_screen=varied["vary_ug2"], cancelled=None)
        assert refinement.setting_of(np.array(numbers)) == StageSetting(
            262.0, 221.0, -7.5, 6.25,
            StageCoupling(screen_tap=0.43, cathode_winding=0.1), half_swing=4.4)

    def test_of_a_pair_of_two_is_of_both(self, pentode: Tuple) -> None:
        """Of one tube twice the second harmonic cancels."""
        points = pentode[1]
        weaker = [{**p, "ia": 0.8 * p["ia"], "ig2": 0.8 * p["ig2"]} for p in points]
        asked = _asked(CIRCUIT_PP, pp_raa=8.0, ra_range=(6.0, 10.0))
        best = optimize_pp(points, SUPPLY_V, asked, points_b=weaker, ug2_filter=SCREEN_V).best
        refined = refine_optimum(best, points, None, asked, ug2_filter=SCREEN_V, points_b=weaker)
        of_two, of_one = (PairOfTubes(
            points, second, asked, HD_METHOD_5POINT, ug2_filter=SCREEN_V,
            ug2_supply=SCREEN_V, model=None,
        ).point(StageSetting.of(refined, asked, refined.half_swing))
            for second in (weaker, None))
        assert (refined.hd2, refined.pout_mw) == (of_two.hd2, of_two.pout_mw)
        assert refined.hd2 > 0.1 > of_one.hd2

    def test_on_a_model_has_the_screen_current_of_the_scan(self, pentode: Tuple) -> None:
        """... beside it: as its grid has, and as the panel reads it. (The scan
        is of a tube whose screen takes half as much again.)"""
        model, points = pentode
        hungrier = [{**p, "ig2": 1.5 * p["ig2"]} for p in points]
        asked, levels = _asked(CIRCUIT_SE), sorted({p["ug1"] for p in points})
        best = optimize_model(model, asked, ug1_values=levels, ug2=SCREEN_V,
                              points=hungrier).best
        refined = refine_optimum(best, hungrier, model, asked, ug1_values=levels)
        taken = refined.ug2 * screen_current(
            hungrier, refined.ug1, refined.ua_0, refined.ug2)
        assert refined.pg2_mw == pytest.approx(taken, rel=1e-6)
        assert refined.pg2_mw > 1.2 * refined.ug2 * model.ig2(
            refined.ua_0, refined.ug1, refined.ug2)

    def test_is_the_last_one_after_a_cancel(self, pentode: Tuple) -> None:
        """A search takes hundreds of them, and the user has stopped waiting."""
        asked, tried = _asked(CIRCUIT_SE), []
        best = optimize_measurements(
            pentode[1], SUPPLY_V, asked, ug2_filter=SCREEN_V).best

        def cancelled() -> bool:
            tried.append(len(tried))
            return len(tried) > 3

        assert refine_optimum(best, pentode[1], None, asked, cancelled=cancelled) is None
        assert len(tried) == 4


class TestAPointIsRefinedOnWhatFoundIt:
    """The curves of a tube and a model fitted to them give one stage two
    figures. A grid on the curves whose front was refined on the model put the
    points of the two side by side, and first came those of whichever
    flattered."""

    # A tube weaker than the model at hand: no figure of the one is one of the other.
    LEVELS = [-12.0, -10.0, -8.0, -6.0, -4.0, -2.0]

    @pytest.fixture(scope="class")
    def weaker(self, pentode: Tuple) -> List[Dict]:
        return [{**p, "ia": 0.8 * p["ia"], "ig2": 0.8 * p["ig2"]} for p in pentode[1]]

    @pytest.mark.parametrize("method", [HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV, HD_METHOD_AUTO])
    def test_one_off_the_curves_whatever_model_is_at_hand(
            self, pentode: Tuple, weaker: List[Dict], method: str) -> None:
        asked = _asked(CIRCUIT_SE, hd_method=method, target=OPT_TARGET_MAX_POUT, ug2_range=(180.0, 260.0))
        front = optimize_measurements(
            weaker, SUPPLY_V, asked, ug2_filter=SCREEN_V, model=pentode[0]).pareto_front
        assert {point.on_model for point in front} == {False}
        with_it, without = (refine_pareto_front(
            front, weaker, model, asked, ug2_filter=SCREEN_V, ug1_values=self.LEVELS)
            for model in (pentode[0], None))
        assert with_it == without
        assert {point.on_model for point in with_it} == {False}
        assert {point.hd_method for point in with_it} == {front[0].hd_method}
        # (between the steps of the grid there is a better one all the same)
        assert max(p.pout_mw for p in with_it) > max(p.pout_mw for p in front)

    def test_one_off_a_model_on_the_model(self, pentode: Tuple, weaker: List[Dict]) -> None:
        asked = _asked(CIRCUIT_SE, hd_method=HD_METHOD_AUTO)
        best = optimize_model(pentode[0], asked, ug1_values=self.LEVELS, ug2=SCREEN_V, points=weaker).best
        refined = refine_optimum(best, weaker, pentode[0], asked, ug1_values=self.LEVELS)
        assert best.on_model and refined.on_model
        assert refined.hd_method == HD_METHOD_DFT

    def test_a_spectrum_is_always_that_of_the_model(self, pentode: Tuple, weaker: List[Dict]) -> None:
        asked = _asked(CIRCUIT_SE, hd_method=HD_METHOD_DFT)
        best = optimize_measurements(weaker, SUPPLY_V, asked, ug2_filter=SCREEN_V, model=pentode[0]).best
        refined = refine_optimum(best, weaker, pentode[0], asked, ug2_filter=SCREEN_V, ug1_values=self.LEVELS)
        assert best.on_model and refined.on_model
        assert refined.hd_method == HD_METHOD_DFT

    def test_the_model_tells_of_a_screen_nobody_read(self, pentode: Tuple, weaker: List[Dict]) -> None:
        """... in the refinement as in the grid: its card is held to all the
        same, though the figures are those of the curves."""
        unread = [{key: value for key, value in p.items() if key != "ig2"} for p in weaker]
        asked = _asked(CIRCUIT_SE, pg2_max_w=2.0)
        best = optimize_measurements(unread, SUPPLY_V, asked, ug2_filter=SCREEN_V, model=pentode[0]).best
        refined = refine_optimum(best, unread, pentode[0], asked, ug2_filter=SCREEN_V, ug1_values=self.LEVELS)
        assert not refined.on_model
        assert 0.0 < refined.pg2_mw <= 2000.0 and best.pg2_mw > 0.0


class TestWhatTheCardCouldNotHold:

    @pytest.mark.parametrize("limit_w, told", [(2.0, True), (0.0, False)])
    def test_is_said_of_a_model_that_knows_no_screen_current(
            self, pentode: Tuple, limit_w: float, told: bool) -> None:
        """A model fitted to a scan without it: the limit of the screen was
        asked for and is not held."""
        model, _points = pentode
        blind = replace(model, koren=replace(model.koren, kg2=None))
        found = optimize_model(
            blind, _asked(CIRCUIT_SE, pg2_max_w=limit_w),
            ug1_values=[-12.0, -10.0, -8.0, -6.0, -4.0, -2.0, 0.0], ug2=SCREEN_V)
        assert found.best is not None
        assert (OPT_WARN_SCREEN_POWER_UNKNOWN in found.warnings) is told
