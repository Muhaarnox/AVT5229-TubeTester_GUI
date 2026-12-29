"""The refinement of an offered stage ends when it is there, and says so only
when it is not.

What a step of it had to change to count was one figure for every target: a
thousandth of a per cent of distortion — and a microwatt of a stage of five
watts. Nearly every run for the most power ended "not converged" beside a result
that no longer moved, and the warning was read past when it meant something.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, List, Optional, Tuple

import pytest
import scipy.optimize

import lm19.optimizer_point as optimizer_point
import lm19.optimizer_refine as optimizer_refine
from lm19.amplifier.constants import (
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    HD_METHOD_5POINT,
    HD_METHOD_CHEBYSHEV,
    OPT_TARGET_BALANCED,
    OPT_TARGET_MAX_POUT,
    OPT_TARGET_MIN_THD,
)
from lm19.constants import MW_PER_W
from lm19.optimizer import (
    OPT_WARN_NM_NOT_CONVERGED,
    OptimizerConstraints,
    OptimizerResult,
    OptPoint,
    optimize_model,
    optimize_pp,
    refine_pareto_front,
)
from lm19.stage_fields import StageFields
from lm19.tube_sim import load_model

# (a refinement solves the stage some hundred times)
pytestmark = pytest.mark.timeout(60)

TARGETS = [OPT_TARGET_MIN_THD, OPT_TARGET_MAX_POUT, OPT_TARGET_BALANCED]
STAGES: Dict[str, Dict] = {
    # a preamplifier of milliwatts and an output stage of watts
    CIRCUIT_SE: dict(tube="12AU7", levels=range(-14, 1), pa=2.75, loads=(5.0, 100.0),
                     floor=0.01),
    CIRCUIT_SE_XFMR: dict(tube="EL84", levels=range(-16, 1), pa=12.0, loads=(2.0, 12.0),
                          floor=1.0),
    CIRCUIT_PP: dict(tube="EL84", levels=range(-16, 1), pa=12.0, loads=(4.0, 16.0),
                     floor=0.5),
}
SCREEN_V = 250.0


def _asked(circuit: str, target: str) -> OptimizerConstraints:
    stage = STAGES[circuit]
    return OptimizerConstraints(
        target=target, circuit=circuit, hd_method=HD_METHOD_5POINT,
        pa_max_w=stage["pa"], pout_min_w=stage["floor"], ra_dc=0.2,
        ug1_range=(float(stage["levels"][0]), 0.0), ra_range=stage["loads"],
        ub_range=(200.0, 300.0), ub_steps=2, ra_steps=4, ug1_steps=6, swing_steps=2,
        # (what the fields of the panel hold: a run started there has them)
        fields=StageFields(ub=2, ug1=2, ug2=0, load=2, swing=2, winding=1))


def _curves(circuit: str) -> Optional[List[Dict]]:
    """The scan a pair is solved beside; a single tube needs its model alone."""
    if circuit != CIRCUIT_PP:
        return None
    model = load_model(STAGES[circuit]["tube"])
    return [{"ua": float(ua), "ug1": float(level), "ug2": SCREEN_V,
             "ia": model.ia(float(ua), float(level), SCREEN_V),
             "ig2": model.ig2(float(ua), float(level), SCREEN_V)}
            for level in STAGES[circuit]["levels"] for ua in range(20, 301, 40)]


def _run(circuit: str, constraints: OptimizerConstraints) -> OptimizerResult:
    stage = STAGES[circuit]
    model = load_model(stage["tube"])
    if circuit == CIRCUIT_PP:
        return optimize_pp(_curves(circuit), ub=250.0, constraints=constraints,
                           ug2_filter=SCREEN_V, model=model)
    return optimize_model(model, constraints,
                          ug1_values=[float(v) for v in stage["levels"]], ug2=SCREEN_V)


def _refined(circuit: str, constraints: OptimizerConstraints,
             front: List[OptPoint], warnings: List[str],
             max_points: int = 3) -> List[OptPoint]:
    stage = STAGES[circuit]
    return refine_pareto_front(
        front, _curves(circuit), load_model(stage["tube"]), constraints,
        ug2_filter=SCREEN_V if circuit == CIRCUIT_PP else None,
        ug1_values=[float(v) for v in stage["levels"]], max_points=max_points,
        max_workers=1, warnings_out=warnings)


class TestAnOrdinaryRun:

    @pytest.mark.parametrize("circuit", sorted(STAGES))
    @pytest.mark.parametrize("target", TARGETS)
    def test_ends_there(self, circuit: str, target: str) -> None:
        constraints, warnings = _asked(circuit, target), []
        result = _run(circuit, constraints)
        front = _refined(circuit, constraints, result.pareto_front, warnings)
        assert OPT_WARN_NM_NOT_CONVERGED not in warnings
        # ... and it is no worse than where it set out from
        best = min(optimizer_point._score(point, constraints) for point in front)
        assert best <= optimizer_point._score(result.best, constraints)

    @pytest.mark.parametrize("target, power, thd", [
        (OPT_TARGET_MIN_THD, None, 2.0), (OPT_TARGET_MAX_POUT, 5000.0, None),
        (OPT_TARGET_MAX_POUT, 5.0, None)])
    def test_what_counts_is_a_share_of_what_is_sought(
            self, target: str, power: Optional[float], thd: Optional[float]) -> None:
        """Of five watts five milliwatts, of five milliwatts five microwatts;
        the figure that is not sought has no say."""
        points = [OptPoint(
            ub=250.0, ug2=0.0, ug1=-6.0, ra=47.0, thd=thd or other, hd2=2.0, hd3=0.1,
            pout_mw=power or 100.0 * other, pa_mw=700.0, ia_0=4.0, ua_0=150.0,
            amp_class="A", max_swing=6.0) for other in (0.5, 7.0)]
        constraints = OptimizerConstraints(target=target)
        told_apart = [optimizer_point._score_told_apart(p, constraints) for p in points]
        assert told_apart == pytest.approx([1e-3 * (thd or power)] * 2)


    def test_the_search_is_told_that_share(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        """... of the point it sets out from, in milliwatts for the power."""
        search, told = scipy.optimize.minimize, []

        def spy(*args: Any, options: Dict[str, float], **kwargs: Any) -> Any:
            told.append(options["fatol"])
            return search(*args, options=options, **kwargs)

        monkeypatch.setattr(scipy.optimize, "minimize", spy)
        constraints = _asked(CIRCUIT_SE_XFMR, OPT_TARGET_MAX_POUT)
        front = _run(CIRCUIT_SE_XFMR, constraints).pareto_front
        _refined(CIRCUIT_SE_XFMR, constraints, front, [])
        shares = {round(1e-3 * point.pout_mw, 6) for point in front}
        assert told and {round(share, 6) for share in told} <= shares


class TestTheStepsOfTheFieldsCostItNothing:
    """Over the steps of the fields a search folds up against a limit where it
    first meets it. Set out once more from there, it goes on along it."""

    @pytest.mark.parametrize("circuit, loads", [
        (CIRCUIT_SE, (0.5, 200.0)), (CIRCUIT_PP, (0.5, 50.0))])
    def test_the_least_distortion_is_at_the_least_power_asked_for(
            self, circuit: str, loads: Tuple[float, float]) -> None:
        constraints = replace(
            _asked(circuit, OPT_TARGET_MIN_THD), hd_method=HD_METHOD_CHEBYSHEV,
            ra_range=loads, ub_steps=3, ra_steps=8, ug1_steps=8, swing_steps=3)
        result = _run(circuit, constraints)
        front = _refined(circuit, constraints, result.pareto_front, [], max_points=8)
        best = min(front, key=lambda point: point.thd)
        floor_mw = constraints.pout_min_w * MW_PER_W
        assert floor_mw <= best.pout_mw <= 1.05 * floor_mw


class TestARunThatDidNotGetThere:

    @pytest.mark.parametrize("target", TARGETS)
    def test_is_told_of(self, target: str, monkeypatch: pytest.MonkeyPatch) -> None:
        constraints, warnings = _asked(CIRCUIT_SE, target), []
        result = _run(CIRCUIT_SE, constraints)
        monkeypatch.setattr(optimizer_refine, "REFINE_MAX_ITER", 4)
        _refined(CIRCUIT_SE, constraints, result.pareto_front, warnings)
        assert warnings == [OPT_WARN_NM_NOT_CONVERGED]
