"""The optimizer and the windings of the output transformer.

A screen tap and a cathode winding act through the tube model. The
questions asked here of every run: are the stage model and the load
line built from the same windings; does a point carry the windings it
was really computed with; does a run that cannot compute with them say
so instead of labelling its points; and does the engine, given a point,
reproduce its numbers.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

import pytest

import lm19.optimizer as optimizer
import lm19.optimizer_point as optimizer_point
from lm19.amp_engine import AmplifierEngine, AmpParams
from lm19.amplifier import (
    FOLLOWER_COUPLING,
    KEY_GRID_CATHODE,
    NO_COUPLING,
    TRANSFORMER_CIRCUITS,
    StageCoupling,
    pp_joint_trajectory,
)
from lm19.amplifier.constants import (
    CIRCUIT_CF,
    CIRCUIT_PP,
    CIRCUIT_SE_XFMR,
    CIRCUITS,
    HD_METHOD_5POINT,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_DFT,
    TAP_SWEEP_CUSTOM,
)
from lm19.constants import MODEL_TYPE_KOREN, SOURCE_MEASUREMENTS
from lm19.optimizer import (
    OPT_WARN_UL_SWEEP_SKIPPED,
    OPT_WARN_WINDINGS_NOT_APPLIED,
    OptimizerConstraints,
    OptimizerResult,
    OptPoint,
)

# One screen level in the scan; supply voltages off it so that a model
# pivoted on the wrong one shows.
UG2 = 250.0
UB = 300.0
UB_GRID = (290.0, 310.0)
TAP = 0.4
REVERSED_TAP = -0.3
GAMMA = 0.1
RAA = 8.0
PP_RA_DC = 0.15
RA = 5.2
RA_DC = 0.07
NO_PA_LIMIT_W = 1000.0
# An applied point is the stage the optimizer computed, by the same
# code: its numbers are the same but for the last digits. A swing rounded
# to a tenth of a volt on the way already moves them by 1-2 %.
FIDELITY_REL = 1e-9

Wrap = Tuple[Optional[StageCoupling], float, float]
Line = Tuple[str, float, float, float, Optional[StageCoupling]]


def _spy_stage_assembly(
    monkeypatch: pytest.MonkeyPatch,
) -> Tuple[List[Wrap], List[Line]]:
    """Record every stage model and every load line the optimizer builds."""
    wraps: List[Wrap] = []
    lines: List[Line] = []
    real_wrap = optimizer_point.wrap_model_for_stage
    real_line = optimizer_point.build_stage_load_line

    def wrap(model, coupling, *, ub, ug2_supply):
        wraps.append((coupling, float(ub), float(ug2_supply)))
        return real_wrap(model, coupling, ub=ub, ug2_supply=ug2_supply)

    def line(circuit, ub, ra, *, ra_dc=0.0, cf_rk=0.0, cf_rl=0.0,
             coupling=None):
        lines.append((circuit, float(ub), float(ra), float(ra_dc), coupling))
        return real_line(circuit, ub, ra, ra_dc=ra_dc, cf_rk=cf_rk,
                         cf_rl=cf_rl, coupling=coupling)

    monkeypatch.setattr(optimizer_point, "wrap_model_for_stage", wrap)
    monkeypatch.setattr(optimizer_point, "build_stage_load_line", line)
    return wraps, lines


def _coupled(wraps: List[Wrap]) -> List[Wrap]:
    return [w for w in wraps if w[0] is not None and not w[0].is_identity]


def _line_couplings(lines: List[Line]) -> Set[StageCoupling]:
    return {line[4] if line[4] is not None else NO_COUPLING
            for line in lines}


def _pp(**overrides: object) -> OptimizerConstraints:
    fields: Dict[str, object] = dict(
        circuit=CIRCUIT_PP, pp_raa=RAA, pp_ra_dc=PP_RA_DC,
        pa_max_w=NO_PA_LIMIT_W, hd_method=HD_METHOD_DFT,
        ug1_range=(-12.0, -9.0), ug1_steps=3,
        ra_range=(RAA, RAA), ra_steps=1, swing_steps=1,
    )
    fields.update(overrides)
    return OptimizerConstraints(**fields)


def _se(**overrides: object) -> OptimizerConstraints:
    fields: Dict[str, object] = dict(
        circuit=CIRCUIT_SE_XFMR, ra_dc=RA_DC,
        pa_max_w=NO_PA_LIMIT_W, hd_method=HD_METHOD_DFT,
        ug1_range=(-9.0, -6.0), ug1_steps=3,
        ra_range=(RA, RA), ra_steps=1, swing_steps=1,
    )
    fields.update(overrides)
    return OptimizerConstraints(**fields)


def _run_pp(el84, constraints: OptimizerConstraints,
            **kwargs: object) -> OptimizerResult:
    model, points = el84
    kwargs.setdefault("model", model)
    return optimizer.optimize_pp(
        points, ub=UB, constraints=constraints, ug2_filter=UG2, **kwargs)


def _run_se(el84, constraints: OptimizerConstraints, *, ub: float = UB,
            **kwargs: object) -> OptimizerResult:
    model, points = el84
    kwargs.setdefault("model", model)
    return optimizer.optimize_measurements(
        points, ub=ub, constraints=constraints, ug2_filter=UG2, **kwargs)


def _codes(result: OptimizerResult) -> Set[str]:
    codes = set(result.warnings)
    if result.warning:
        codes.add(result.warning)
    return codes


def _windings(points: List[OptPoint]) -> Set[Tuple[float, float]]:
    return {(p.ul_tap, p.cathode_winding) for p in points}


class TestResolveCathodeWindings:

    def test_fixed_value(self) -> None:
        assert optimizer._resolve_cathode_windings(
            OptimizerConstraints(cathode_winding=GAMMA)) == [GAMMA]
        assert optimizer._resolve_cathode_windings(
            OptimizerConstraints()) == [0.0]

    def test_range_is_swept_in_equal_steps(self) -> None:
        constraints = OptimizerConstraints(
            cathode_winding=0.33, cathode_winding_range=(0.0, 0.2),
            cathode_winding_steps=5)
        assert optimizer._resolve_cathode_windings(constraints) == [
            0.0, 0.05, 0.1, 0.15, 0.2]

    def test_a_winding_has_no_negative_turns(self) -> None:
        assert optimizer._resolve_cathode_windings(
            OptimizerConstraints(cathode_winding=-0.2)) == [0.0]
        assert optimizer._resolve_cathode_windings(OptimizerConstraints(
            cathode_winding_range=(-0.2, 0.1),
            cathode_winding_steps=3)) == [0.0, 0.05, 0.1]

    @pytest.mark.parametrize("value_range,steps", [
        ((0.1, 0.3), 1), ((0.1, 0.1), 4), ((0.1, 0.05), 4)])
    def test_degenerate_range_is_one_value(
        self, value_range: Tuple[float, float], steps: int,
    ) -> None:
        assert optimizer._resolve_cathode_windings(OptimizerConstraints(
            cathode_winding_range=value_range,
            cathode_winding_steps=steps)) == [0.1]


class TestFixedScreenTap:

    def test_a_reversed_winding_is_kept(self) -> None:
        assert optimizer._resolve_ul_taps(
            OptimizerConstraints(ul_tap_manual=REVERSED_TAP)) == [REVERSED_TAP]

    @pytest.mark.parametrize("asked,taken", [(1.6, 1.0), (-1.6, -1.0)])
    def test_a_screen_winding_is_no_longer_than_the_anode_winding(
        self, asked: float, taken: float,
    ) -> None:
        assert optimizer._resolve_ul_taps(
            OptimizerConstraints(ul_tap_manual=asked)) == [taken]


class TestPushPullGrid:

    @pytest.mark.parametrize("method", (HD_METHOD_DFT, HD_METHOD_CHEBYSHEV))
    @pytest.mark.parametrize("tap,gamma", [
        (0.0, GAMMA), (REVERSED_TAP, GAMMA), (TAP, GAMMA), (TAP, 0.0)])
    def test_stage_is_built_from_the_windings_asked_for(
        self, el84, monkeypatch, method: str, tap: float, gamma: float,
    ) -> None:
        wraps, lines = _spy_stage_assembly(monkeypatch)
        result = _run_pp(el84, _pp(
            hd_method=method, ul_tap_manual=tap, cathode_winding=gamma,
            ub_range=UB_GRID, ub_steps=2))
        assert result.best is not None
        asked = StageCoupling(screen_tap=tap, cathode_winding=gamma)
        coupled = _coupled(wraps)
        assert {w[0] for w in coupled} == {asked}
        assert {w[2] for w in coupled} == {UG2}
        assert sorted({w[1] for w in coupled}) == list(UB_GRID)
        assert _line_couplings(lines) == {asked}
        assert {(line[1], line[2], line[3]) for line in lines} == {
            (ub, RAA, PP_RA_DC) for ub in UB_GRID}
        # every point says what it was computed with
        assert _windings(result.grid_points) == {(tap, gamma)}
        assert _codes(result).isdisjoint({
            OPT_WARN_WINDINGS_NOT_APPLIED, OPT_WARN_UL_SWEEP_SKIPPED})

    def test_a_cathode_winding_changes_the_optimum(self, el84) -> None:
        plain = _run_pp(el84, _pp()).best
        wound = _run_pp(el84, _pp(cathode_winding=GAMMA)).best
        assert plain is not None and wound is not None
        assert wound.thd < 0.5 * plain.thd
        assert 0.0 < wound.thd < 70.0 and wound.pout_mw > 0.0

    def test_cathode_winding_sweep(self, el84) -> None:
        result = _run_pp(el84, _pp(
            ul_tap_manual=TAP, cathode_winding=0.33,
            cathode_winding_range=(0.0, 0.2), cathode_winding_steps=3))
        assert _windings(result.grid_points) == {
            (TAP, 0.0), (TAP, 0.1), (TAP, 0.2)}

    def test_both_sweeps_cross(self, el84) -> None:
        result = _run_pp(el84, _pp(
            ul_tap_mode=TAP_SWEEP_CUSTOM, ul_tap_range=(0.0, 0.4), ul_tap_steps=2,
            cathode_winding_range=(0.0, 0.1), cathode_winding_steps=2))
        assert _windings(result.grid_points) == {
            (0.0, 0.0), (0.4, 0.0), (0.0, 0.1), (0.4, 0.1)}

    def test_swing_sweep_keeps_each_point_on_its_own_windings(
        self, el84, monkeypatch,
    ) -> None:
        """Candidates of different windings are re-evaluated side by
        side: each needs the model AND the line of its own windings."""
        wraps, lines = _spy_stage_assembly(monkeypatch)
        calls: List[Tuple[StageCoupling, StageCoupling, float]] = []
        real = optimizer_point.PairOfTubes.figures

        def spy(pair, setting, ll, model):
            if setting.half_swing is not None:
                calls.append((
                    setting.windings,
                    StageCoupling(
                        screen_tap=0.0,
                        cathode_winding=round(
                            model.beta / (1.0 - model.beta), 6)),
                    round(ll.ra_aa / RAA, 6)))
            return real(pair, setting, ll, model)

        monkeypatch.setattr(optimizer_point.PairOfTubes, "figures", spy)
        gammas = (0.05, 0.15)
        result = _run_pp(el84, _pp(
            cathode_winding_range=gammas, cathode_winding_steps=2,
            swing_steps=3))
        assert result.best is not None
        assert {c[0].cathode_winding for c in calls} == set(gammas)
        for recorded, of_model, load_ratio in calls:
            assert of_model.cathode_winding == pytest.approx(
                recorded.cathode_winding, abs=1e-5)
            assert load_ratio == pytest.approx(
                (1.0 + recorded.cathode_winding) ** 2, abs=1e-5)


class TestDriveReachesTheMeasuredGridRange:
    """Without a swing of its own a grid point is driven as far as the
    tube was measured. That reach is a grid-to-CATHODE swing: with a
    cathode winding the drive that gets the grid there is larger."""

    BIAS = -10.0

    def _point(self, el84, **windings: float) -> OptPoint:
        result = _run_pp(el84, _pp(
            ug1_range=(self.BIAS, self.BIAS), ug1_steps=1, **windings))
        assert len(result.grid_points) == 1
        return result.grid_points[0]

    def test_grid_swing_is_the_same_with_and_without_the_winding(
        self, el84,
    ) -> None:
        model, _points = el84
        plain = self._point(el84)
        wound = self._point(el84, cathode_winding=GAMMA)
        assert wound.max_swing > 1.5 * plain.max_swing
        coupling = StageCoupling(cathode_winding=GAMMA)
        stage_model = optimizer_point.wrap_model_for_stage(
            model, coupling, ub=UB, ug2_supply=UG2)
        load_line = optimizer_point.build_stage_load_line(
            CIRCUIT_PP, UB, RAA, ra_dc=PP_RA_DC, coupling=coupling)
        trajectory = pp_joint_trajectory(
            stage_model, load_line, self.BIAS, wound.max_swing, UG2,
            n_points=5)
        ends = trajectory["points"]
        grid_swing = ends[-1][KEY_GRID_CATHODE] - ends[2][KEY_GRID_CATHODE]
        assert grid_swing == pytest.approx(plain.max_swing, abs=0.05)

    def test_without_a_cathode_winding_the_reach_is_the_drive(
        self, el84,
    ) -> None:
        plain = self._point(el84)
        tapped = self._point(el84, ul_tap_manual=TAP)
        assert tapped.max_swing == plain.max_swing

    def test_an_explicit_swing_is_taken_as_given(
        self, el84, monkeypatch,
    ) -> None:
        """... and how far the point can be driven stands beside it."""
        monkeypatch.setattr(optimizer_point, "pair_auto_drive_swing", lambda *a, **k: 3.0)
        model, points = el84
        pair = optimizer_point.PairOfTubes(
            points, None, _pp(), HD_METHOD_DFT, ug2_filter=UG2, ug2_supply=UG2, model=model)
        point = pair.point(optimizer_point.StageSetting(
            UB, UG2, self.BIAS, RAA, StageCoupling(cathode_winding=GAMMA), half_swing=7.0))
        assert (point.half_swing, point.max_swing) == (7.0, 3.0)


class TestRunsThatCannotApplyWindings:
    """No tube model of a matched pair, or a method that works on the
    measured composite: the windings are dropped as a whole, the points
    carry none, and the result says so."""

    @staticmethod
    def _mismatched(el84) -> Dict[str, object]:
        _model, points = el84
        return {"points_b": [dict(p, ia=0.9 * p["ia"]) for p in points]}

    @pytest.mark.parametrize("case", ("five_point", "no_model", "mismatched"))
    @pytest.mark.parametrize("request_fields", [
        {"ul_tap_manual": TAP}, {"ul_tap_manual": REVERSED_TAP},
        {"cathode_winding": GAMMA},
        {"ul_tap_manual": REVERSED_TAP, "cathode_winding": GAMMA}])
    def test_windings_are_dropped_and_reported(
        self, el84, monkeypatch, case: str, request_fields: Dict[str, float],
    ) -> None:
        method = HD_METHOD_5POINT if case == "five_point" else HD_METHOD_DFT
        extra: Dict[str, object] = {}
        if case == "no_model":
            extra["model"] = None
        elif case == "mismatched":
            extra.update(self._mismatched(el84))
        wraps, lines = _spy_stage_assembly(monkeypatch)
        result = _run_pp(el84, _pp(hd_method=method, **request_fields),
                         **extra)
        plain = _run_pp(el84, _pp(hd_method=method), **extra)
        assert result.best is not None and plain.best is not None
        assert OPT_WARN_WINDINGS_NOT_APPLIED in _codes(result)
        assert OPT_WARN_WINDINGS_NOT_APPLIED not in _codes(plain)
        assert not _coupled(wraps)
        assert _line_couplings(lines) == {NO_COUPLING}
        assert _windings(result.grid_points) == {(0.0, 0.0)}
        # the numbers are those of the stage without windings
        assert result.best.thd == plain.best.thd
        assert result.best.pout_mw == plain.best.pout_mw

    @pytest.mark.parametrize("sweep", [
        {"cathode_winding_range": (0.0, 0.2)},
        {"ul_tap_mode": TAP_SWEEP_CUSTOM}])
    def test_a_sweep_that_cannot_run_is_reported(
        self, el84, sweep: Dict[str, object],
    ) -> None:
        result = _run_pp(el84, _pp(hd_method=HD_METHOD_5POINT, **sweep))
        assert OPT_WARN_UL_SWEEP_SKIPPED in _codes(result)
        assert OPT_WARN_WINDINGS_NOT_APPLIED not in _codes(result)
        assert _windings(result.grid_points) == {(0.0, 0.0)}

class TestRefinement:

    def test_the_point_is_refined_with_its_own_windings(
        self, el84, monkeypatch,
    ) -> None:
        model, points = el84
        constraints = _pp(ul_tap_manual=REVERSED_TAP, cathode_winding=GAMMA,
                          ub_range=UB_GRID, ub_steps=2)
        best = _run_pp(el84, constraints).best
        assert best is not None
        wraps, lines = _spy_stage_assembly(monkeypatch)
        refined = optimizer.refine_optimum(
            best, points, model, constraints, ug2_filter=UG2)
        assert refined is not None
        asked = StageCoupling(screen_tap=REVERSED_TAP, cathode_winding=GAMMA)
        assert {w[0] for w in wraps} == {asked}
        assert _line_couplings(lines) == {asked}
        assert {w[2] for w in wraps} == {UG2}
        # model and line follow the supply voltage together
        assert {(w[0], w[1]) for w in wraps} <= {
            (line[4], line[1]) for line in lines}
        assert {w[1] for w in wraps} - set(UB_GRID)
        assert (refined.ul_tap, refined.cathode_winding) == (
            REVERSED_TAP, GAMMA)

    def test_the_point_decides_not_the_request(self, el84, monkeypatch) -> None:
        """A point computed without windings is refined without them,
        whatever the constraints ask for: it is the point's stage that
        is being refined."""
        model, points = el84
        constraints = _pp(ul_tap_manual=TAP, cathode_winding=GAMMA,
                          hd_method=HD_METHOD_5POINT)
        best = _run_pp(el84, constraints).best
        assert best is not None and best.cathode_winding == 0.0
        wraps, lines = _spy_stage_assembly(monkeypatch)
        refined = optimizer.refine_optimum(
            best, points, model, constraints, ug2_filter=UG2)
        assert refined is not None
        assert wraps and not _coupled(wraps)
        assert _line_couplings(lines) == {NO_COUPLING}
        assert (refined.ul_tap, refined.cathode_winding) == (0.0, 0.0)


class TestSingleEndedTransformerStage:

    COUPLING = StageCoupling(screen_tap=TAP, cathode_winding=GAMMA)

    def test_measurements_with_a_model(self, el84, monkeypatch) -> None:
        wraps, lines = _spy_stage_assembly(monkeypatch)
        result = _run_se(el84, _se(
            ul_tap_manual=TAP, cathode_winding=GAMMA,
            ub_range=UB_GRID, ub_steps=2))
        assert result.best is not None
        coupled = _coupled(wraps)
        assert {w[0] for w in coupled} == {self.COUPLING}
        assert {(w[1], w[2]) for w in coupled} == {
            (ub, UG2) for ub in UB_GRID}
        assert _line_couplings(lines) == {self.COUPLING}
        assert {(line[1], line[2], line[3]) for line in lines} == {
            (ub, RA, RA_DC) for ub in UB_GRID}
        assert _windings(result.grid_points) == {(TAP, GAMMA)}
        assert OPT_WARN_WINDINGS_NOT_APPLIED not in _codes(result)

    def test_model_grid(self, el84, monkeypatch) -> None:
        model, points = el84
        levels = sorted({round(p["ug1"], 1) for p in points})
        wraps, lines = _spy_stage_assembly(monkeypatch)
        result = optimizer.optimize_model(
            model,
            _se(ul_tap_manual=TAP, cathode_winding=GAMMA,
                ub_range=UB_GRID, ub_steps=2,
                ug2_range=(UG2, UG2), ug2_steps=1),
            ug1_values=levels)
        assert result.best is not None
        coupled = _coupled(wraps)
        assert {w[0] for w in coupled} == {self.COUPLING}
        assert {(w[1], w[2]) for w in coupled} == {
            (ub, UG2) for ub in UB_GRID}
        assert _line_couplings(lines) == {self.COUPLING}
        assert _windings(result.grid_points) == {(TAP, GAMMA)}

    def test_without_a_model_the_windings_are_dropped(
        self, el84, monkeypatch,
    ) -> None:
        wraps, lines = _spy_stage_assembly(monkeypatch)
        constraints = _se(ul_tap_manual=TAP, cathode_winding=GAMMA,
                          hd_method=HD_METHOD_5POINT)
        # (measured to 300 V, and the anode swings above the supply)
        result = _run_se(el84, constraints, model=None, ub=200.0)
        plain = _run_se(el84, _se(hd_method=HD_METHOD_5POINT), model=None, ub=200.0)
        assert result.grid_points and plain.grid_points
        assert OPT_WARN_WINDINGS_NOT_APPLIED in _codes(result)
        assert OPT_WARN_WINDINGS_NOT_APPLIED not in _codes(plain)
        assert not _coupled(wraps)
        assert _line_couplings(lines) == {NO_COUPLING}
        assert _windings(result.grid_points) == {(0.0, 0.0)}
        assert [p.thd for p in result.grid_points] == [
            p.thd for p in plain.grid_points]

    def test_the_drive_reaches_the_measured_grid_levels(self, el84) -> None:
        """Same rule as in the engine: intersections sit at the measured
        grid-to-cathode levels, so the swing a cathode winding allows is
        a drive swing several times the plain one."""
        bias = dict(ug1_range=(-7.0, -7.0), ug1_steps=1)
        plain = _run_se(el84, _se(**bias)).grid_points
        wound = _run_se(el84, _se(cathode_winding=GAMMA, **bias)).grid_points
        assert len(plain) == len(wound) == 1
        assert wound[0].max_swing > 1.5 * plain[0].max_swing

    def test_model_grid_reaches_the_measured_grid_levels(self, el84) -> None:
        """Twin of the measurements run: the model grid looks for the
        stage at the measured grid-to-cathode levels as well."""
        model, points = el84
        levels = sorted({round(p["ug1"], 1) for p in points})
        base = dict(ug1_range=(-7.0, -7.0), ug1_steps=1,
                    ub_range=(UB, UB), ub_steps=1,
                    ug2_range=(UG2, UG2), ug2_steps=1)
        plain = optimizer.optimize_model(
            model, _se(**base), ug1_values=levels).grid_points
        wound = optimizer.optimize_model(
            model, _se(cathode_winding=GAMMA, **base),
            ug1_values=levels).grid_points
        assert len(plain) == len(wound) == 1
        assert wound[0].max_swing > 1.5 * plain[0].max_swing

    def test_refinement_rests_the_screen_on_the_points_level(
        self, el84, monkeypatch,
    ) -> None:
        model, points = el84
        constraints = _se(ul_tap_manual=TAP, cathode_winding=GAMMA)
        best = _run_se(el84, constraints).best
        assert best is not None and best.ug2 == UG2
        wraps, lines = _spy_stage_assembly(monkeypatch)
        refined = optimizer.refine_optimum(
            best, points, model, constraints, ug2_filter=UG2,
            ug1_values=sorted({round(p["ug1"], 1) for p in points}))
        assert refined is not None
        assert {w[0] for w in wraps} == {self.COUPLING}
        assert {(w[1], w[2]) for w in wraps} == {(UB, UG2)}
        assert _line_couplings(lines) == {self.COUPLING}
        assert (refined.ul_tap, refined.cathode_winding) == (TAP, GAMMA)

    def test_swing_candidates_of_one_load_keep_their_own_bias(
        self, el84, monkeypatch,
    ) -> None:
        """The AC line of a transformer stage runs through a rest point
        that depends on the bias: two candidates with the same load and
        different biases do not share an intersection family."""
        model, points = el84
        levels = sorted({round(p["ug1"], 1) for p in points})
        biases: List[float] = []
        real = optimizer_point.find_stage_intersections

        def spy(stage_model, load_line, grid_levels, **kwargs):
            biases.append(kwargs.get("ug1_bias"))
            return real(stage_model, load_line, grid_levels, **kwargs)

        monkeypatch.setattr(optimizer_point, "find_stage_intersections", spy)

        def run(swing_steps: int) -> OptimizerResult:
            biases.clear()
            return optimizer.optimize_model(
                model,
                _se(ub_range=(UB, UB), ub_steps=1,
                    ug2_range=(UG2, UG2), ug2_steps=1,
                    swing_steps=swing_steps),
                ug1_values=levels)

        grid = run(swing_steps=1)
        grid_calls = len(biases)
        candidates = {p.ug1 for p in grid.grid_points
                      if p.valid or p.cap_only_fail}
        assert len(candidates) >= 2
        run(swing_steps=3)
        assert set(biases[grid_calls:]) == candidates


class TestCircuitsWithoutATransformer:

    @pytest.mark.parametrize(
        "circuit", sorted(CIRCUITS - TRANSFORMER_CIRCUITS))
    def test_windings_are_reported_as_not_applied(
        self, el84, monkeypatch, circuit: str,
    ) -> None:
        model, points = el84
        levels = sorted({round(p["ug1"], 1) for p in points})
        wraps, lines = _spy_stage_assembly(monkeypatch)
        base = dict(circuit=circuit, cf_rk=1.0, ra_range=(4.0, 4.0),
                    ub_range=(UB, UB), ub_steps=1,
                    ug2_range=(UG2, UG2), ug2_steps=1)
        asked = optimizer.optimize_model(
            model, _se(ul_tap_manual=TAP, cathode_winding=GAMMA, **base),
            ug1_values=levels)
        plain = optimizer.optimize_model(
            model, _se(**base), ug1_values=levels)
        assert asked.grid_points and plain.grid_points
        assert OPT_WARN_WINDINGS_NOT_APPLIED in _codes(asked)
        assert OPT_WARN_WINDINGS_NOT_APPLIED not in _codes(plain)
        # the windings asked for reach neither object; a follower is
        # built with the one coupling that is its own
        own = FOLLOWER_COUPLING if circuit == CIRCUIT_CF else NO_COUPLING
        assert wraps and {w[0] for w in wraps} == {own}
        assert _line_couplings(lines) == {own}
        assert _windings(asked.grid_points) == {(0.0, 0.0)}


class TestAppliedPointReproducesTheOptimizer:
    """Acceptance: the engine, given the point, shows its numbers."""

    @staticmethod
    def _engine(el84) -> AmplifierEngine:
        model, points = el84
        engine = AmplifierEngine()
        engine.set_data(points, series_labels={}, srk=None, is_triode=False,
                        series_models={0: model})
        return engine

    @pytest.mark.parametrize("tap,gamma", [
        (0.0, GAMMA), (TAP, GAMMA), (REVERSED_TAP, GAMMA)])
    def test_push_pull(self, el84, tap: float, gamma: float) -> None:
        best = _run_pp(el84, _pp(
            ul_tap_manual=tap, cathode_winding=gamma, swing_steps=3)).best
        assert best is not None
        result = self._engine(el84).analyze(AmpParams(
            ub=best.ub, ug1_bias=best.ug1, half_swing=best.half_swing,
            circuit=CIRCUIT_PP, pp_raa=best.ra, pp_ra_dc=PP_RA_DC,
            ug2_filter=best.ug2, hd_method=HD_METHOD_DFT, series_id=0,
            sources=[SOURCE_MEASUREMENTS], pa_max=NO_PA_LIMIT_W,
            ul_tap=best.ul_tap or None,
            cathode_winding=best.cathode_winding or None))
        dist = result.pp_dist
        assert dist is not None
        assert dist["thd"] == pytest.approx(best.thd, rel=FIDELITY_REL)
        assert dist["pout_mw"] == pytest.approx(
            best.pout_mw, rel=FIDELITY_REL)

    def test_single_ended_transformer(self, el84) -> None:
        best = _run_se(el84, _se(
            ul_tap_manual=TAP, cathode_winding=GAMMA, swing_steps=3)).best
        assert best is not None
        result = self._engine(el84).analyze(AmpParams(
            ub=best.ub, ug1_bias=best.ug1, half_swing=best.half_swing,
            circuit=CIRCUIT_SE_XFMR, ra=best.ra, ra_dc=RA_DC,
            ug2_filter=best.ug2, hd_method=HD_METHOD_DFT, series_id=0,
            sources=[MODEL_TYPE_KOREN], pa_max=NO_PA_LIMIT_W,
            ul_tap=best.ul_tap, cathode_winding=best.cathode_winding))
        dist = result.per_source[MODEL_TYPE_KOREN].dist
        assert dist is not None
        assert dist["thd"] == pytest.approx(best.thd, rel=FIDELITY_REL)
        assert dist["pout_mw"] == pytest.approx(
            best.pout_mw, rel=FIDELITY_REL)

    def test_single_ended_transformer_beside_the_measured_curves(
        self, el84,
    ) -> None:
        """The state a fit leaves the panel in: the scan, its model in
        a series of its own, both ticked. The model column is the stage
        the optimizer computed — with its windings."""
        model, points = el84
        best = _run_se(el84, _se(
            ul_tap_manual=TAP, cathode_winding=GAMMA, swing_steps=3)).best
        assert best is not None
        fitted = 7
        engine = AmplifierEngine()
        engine.set_data(
            points + [dict(p, series_id=fitted) for p in points],
            series_labels={}, srk=None, is_triode=False,
            series_models={fitted: model},
            series_model_parents={fitted: 0})
        result = engine.analyze(AmpParams(
            ub=best.ub, ug1_bias=best.ug1, half_swing=best.half_swing,
            circuit=CIRCUIT_SE_XFMR, ra=best.ra, ra_dc=RA_DC,
            ug2_filter=best.ug2, hd_method=HD_METHOD_DFT, series_id=0,
            sources=[SOURCE_MEASUREMENTS, MODEL_TYPE_KOREN],
            pa_max=NO_PA_LIMIT_W,
            ul_tap=best.ul_tap, cathode_winding=best.cathode_winding))
        dist = result.per_source[MODEL_TYPE_KOREN].dist
        assert dist is not None
        assert dist["thd"] == pytest.approx(best.thd, rel=FIDELITY_REL)
        assert dist["pout_mw"] == pytest.approx(
            best.pout_mw, rel=FIDELITY_REL)

    def test_refined_single_ended_point(self, el84) -> None:
        """The refinement evaluates off the grid: its point has to be
        the same stage — the model with the windings, on their line."""
        model, points = el84
        constraints = _se(ul_tap_manual=TAP, cathode_winding=GAMMA,
                          swing_steps=3)
        best = _run_se(el84, constraints).best
        assert best is not None
        refined = optimizer.refine_optimum(
            best, points, model, constraints, ug2_filter=UG2,
            ug1_values=sorted({round(p["ug1"], 1) for p in points}))
        assert refined is not None
        result = self._engine(el84).analyze(AmpParams(
            ub=refined.ub, ug1_bias=refined.ug1,
            half_swing=refined.half_swing,
            circuit=CIRCUIT_SE_XFMR, ra=refined.ra, ra_dc=RA_DC,
            ug2_filter=refined.ug2, hd_method=HD_METHOD_DFT, series_id=0,
            sources=[MODEL_TYPE_KOREN], pa_max=NO_PA_LIMIT_W,
            ul_tap=refined.ul_tap, cathode_winding=refined.cathode_winding))
        dist = result.per_source[MODEL_TYPE_KOREN].dist
        assert dist is not None
        assert dist["thd"] == pytest.approx(refined.thd, rel=FIDELITY_REL)
        assert dist["pout_mw"] == pytest.approx(
            refined.pout_mw, rel=FIDELITY_REL)

    def test_refined_push_pull_point(self, el84) -> None:
        model, points = el84
        constraints = _pp(cathode_winding=GAMMA, swing_steps=3)
        best = _run_pp(el84, constraints).best
        assert best is not None
        refined = optimizer.refine_optimum(
            best, points, model, constraints, ug2_filter=UG2)
        assert refined is not None
        result = self._engine(el84).analyze(AmpParams(
            ub=refined.ub, ug1_bias=refined.ug1,
            half_swing=refined.half_swing,
            circuit=CIRCUIT_PP, pp_raa=refined.ra, pp_ra_dc=PP_RA_DC,
            ug2_filter=refined.ug2, hd_method=HD_METHOD_DFT, series_id=0,
            sources=[SOURCE_MEASUREMENTS], pa_max=NO_PA_LIMIT_W,
            cathode_winding=refined.cathode_winding))
        dist = result.pp_dist
        assert dist is not None
        assert dist["thd"] == pytest.approx(refined.thd, rel=FIDELITY_REL)
        assert dist["pout_mw"] == pytest.approx(
            refined.pout_mw, rel=FIDELITY_REL)
