"""A push-pull pair is computed from its tube model when there is one.

"auto" takes the model whenever a fitted model of a matched pair
exists — in the analysis and in the optimizer: a model has no limit on
how many measured levels fit into the swing and gives the harmonics up
to the ninth. An unset swing means to a model method what it means to
the methods on measured curves: as far as the tube was measured.

(The pair on measured curves alone — both tubes solved together, each
at its own anode voltage — is pinned in
tests/test_pair_on_measured_curves.py.)
"""

from __future__ import annotations

import copy
from typing import Dict, List, Optional, Set, Tuple

import pytest

import lm19.amp_engine as amp_engine
import lm19.amp_figures as amp_figures
import lm19.amplifier.pair_on_model as pair_on_model
import lm19.optimizer as optimizer
import lm19.optimizer_point as optimizer_point
from lm19.amp_engine import (
    DEFAULT_HALF_SWING_V,
    AmplifierEngine,
    AmpParams,
    pair_method_runs_on_model,
    resolve_hd_method,
)
from lm19.amplifier import (
    NO_COUPLING,
    StageCoupling,
    build_stage_load_line,
    compute_distortion_dft_pp,
    grid_cathode_voltage,
    pair_auto_drive_swing,
    wrap_model_for_stage,
)
from lm19.amplifier.constants import (
    CIRCUIT_PP,
    CIRCUIT_SE,
    HD_METHOD_5POINT,
    HD_METHOD_AUTO,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_CHEBYSHEV_PP,
    HD_METHOD_DFT,
    HD_METHOD_DFT_PP,
    PP_COMPOSITE_METHODS,
)
from lm19.constants import (
    MODEL_TYPE_KOREN,
    SOURCE_MEASUREMENTS,
    TOPOLOGY_TRIODE,
)
from lm19.optimizer import OptimizerConstraints
from lm19.tube_sim import quick_pentode, quick_triode
from tests._coupling_stubs import LinearValve
from tests._fixtures import calls_of

# ── a linear triode pair, class A ──
# ia = S*ug + ua/RI. Neither resistance is round, the bias sits between
# cut-off and zero grid, the swing keeps both tubes conducting.
S_MA_V = 2.2
RI_KOHM = 7.5
UB = 260.0
BIAS = -8.0
RAA = 12.0
RA_DC = 0.0
GAMMA = 0.15
LEVELS = [float(g) for g in range(-20, 1)]
UA_GRID = [4.0 * k for k in range(151)]
NO_PA_LIMIT_W = 1000.0


def _linear_triode() -> LinearValve:
    valve = LinearValve(S_MA_V, RI_KOHM, screen_mu=1.0)
    valve.topology = TOPOLOGY_TRIODE        # no screen for windings to move
    return valve


def _measured(valve: LinearValve) -> List[Dict]:
    return [{"ug1": g, "ua": ua, "ia": max(valve.ia(ua, g), 0.0)}
            for g in LEVELS for ua in UA_GRID]


def _line(coupling: Optional[StageCoupling] = None, raa: float = RAA):
    return build_stage_load_line(
        CIRCUIT_PP, UB, raa, ra_dc=RA_DC, coupling=coupling)


# ── real tubes ──
REAL_UB = 250.0
REAL_BIAS = -8.0
REAL_RAA = 40.0
REAL_SWING = 5.0


@pytest.fixture(scope="module")
def triode() -> Tuple[object, List[Dict]]:
    return quick_triode("12AU7")


@pytest.fixture(scope="module")
def pentode() -> Tuple[object, List[Dict]]:
    return quick_pentode("EL84")


def _engine(points: List[Dict], model: Optional[object] = None,
            is_triode: bool = True) -> AmplifierEngine:
    engine = AmplifierEngine()
    engine.set_data(points, series_labels={}, srk=None, is_triode=is_triode,
                    series_models={0: model} if model is not None else None)
    return engine


def _pair(**overrides: object) -> AmpParams:
    fields: Dict[str, object] = dict(
        circuit=CIRCUIT_PP, ub=REAL_UB, ug1_bias=REAL_BIAS,
        pp_raa=REAL_RAA, pp_ra_dc=0.1, half_swing=REAL_SWING,
        hd_method=HD_METHOD_AUTO, series_id=0,
        sources=[SOURCE_MEASUREMENTS], pa_max=NO_PA_LIMIT_W)
    fields.update(overrides)
    return AmpParams(**fields)


def _real_line(raa: float = REAL_RAA):
    return build_stage_load_line(CIRCUIT_PP, REAL_UB, raa, ra_dc=0.1)


class TestWhichMethodsSolveThePair:

    def test_auto(self) -> None:
        assert resolve_hd_method(
            HD_METHOD_AUTO, SOURCE_MEASUREMENTS) == HD_METHOD_CHEBYSHEV
        assert resolve_hd_method(
            HD_METHOD_AUTO, MODEL_TYPE_KOREN) == HD_METHOD_DFT
        assert resolve_hd_method(
            HD_METHOD_AUTO, SOURCE_MEASUREMENTS,
            pair_model=True) == HD_METHOD_DFT
        assert resolve_hd_method(
            HD_METHOD_AUTO, SOURCE_MEASUREMENTS,
            pair_model=False) == HD_METHOD_CHEBYSHEV

    @pytest.mark.parametrize("method", (
        HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV, HD_METHOD_DFT))
    def test_a_method_picked_by_hand_stays(self, method: str) -> None:
        for pair_model in (False, True):
            assert resolve_hd_method(
                method, SOURCE_MEASUREMENTS, pair_model=pair_model) == method

    def test_what_runs_on_the_model(self, triode) -> None:
        model, _points = triode
        wound = wrap_model_for_stage(
            model, StageCoupling(cathode_winding=GAMMA), ub=REAL_UB,
            ug2_supply=0.0)
        assert pair_method_runs_on_model(HD_METHOD_DFT, model, True)
        assert pair_method_runs_on_model(HD_METHOD_DFT, wound, True)
        assert pair_method_runs_on_model(HD_METHOD_CHEBYSHEV, wound, True)
        # Chebyshev of a plain pair reads the composite
        assert not pair_method_runs_on_model(HD_METHOD_CHEBYSHEV, model, True)
        assert not pair_method_runs_on_model(HD_METHOD_5POINT, wound, True)
        # no model, or no model of the second tube
        assert not pair_method_runs_on_model(HD_METHOD_DFT, None, True)
        assert not pair_method_runs_on_model(HD_METHOD_DFT, model, False)
        assert not pair_method_runs_on_model(HD_METHOD_CHEBYSHEV, wound, False)


class TestAutoTakesTheModelOfThePair:

    def _routing(self, monkeypatch) -> List[Dict]:
        seen: List[Dict] = []
        real = amp_figures.resolve_hd_method

        def spy(method, source, **kwargs):
            seen.append(dict(kwargs, source=source))
            return real(method, source, **kwargs)

        monkeypatch.setattr(amp_figures, "resolve_hd_method", spy)
        return seen

    def test_matched_pair_with_a_model(self, triode, monkeypatch) -> None:
        model, points = triode
        seen = self._routing(monkeypatch)
        result = _engine(points, model).analyze(_pair())
        assert [call["pair_model"] for call in seen] == [True]
        source = result.per_source[SOURCE_MEASUREMENTS]
        assert source.method_used == HD_METHOD_DFT
        assert result.pp_dist["method"] == HD_METHOD_DFT_PP
        by_hand = _engine(points, model).analyze(
            _pair(hd_method=HD_METHOD_DFT))
        assert result.pp_dist["pout_mw"] == by_hand.pp_dist["pout_mw"]
        assert result.pp_dist["thd"] == by_hand.pp_dist["thd"]

    def test_no_model(self, triode, monkeypatch) -> None:
        _model, points = triode
        seen = self._routing(monkeypatch)
        result = _engine(points).analyze(_pair())
        assert [call["pair_model"] for call in seen] == [False]
        assert result.pp_dist["method"] == HD_METHOD_CHEBYSHEV_PP

    def test_mismatched_pair(self, triode, monkeypatch) -> None:
        model, points = triode
        second = [dict(p, series_id=5, ia=0.9 * p["ia"]) for p in points]
        engine = AmplifierEngine()
        engine.set_data(points + second, series_labels={}, srk=None,
                        is_triode=True, series_models={0: model})
        seen = self._routing(monkeypatch)
        result = engine.analyze(
            _pair(pp_matched=False, pp_tube_b_sid=5))
        assert [call["pair_model"] for call in seen] == [False]
        assert result.pp_dist["method"] in PP_COMPOSITE_METHODS

    def test_the_live_line_follows_the_same_rule(self, triode) -> None:
        model, points = triode
        view = _engine(points, model).compute_working_line(_pair())
        assert view.method_used == HD_METHOD_DFT

    def test_a_single_ended_stage_is_not_a_pair(
        self, triode, monkeypatch,
    ) -> None:
        model, points = triode
        seen = self._routing(monkeypatch)
        result = _engine(points, model).analyze(AmpParams(
            circuit=CIRCUIT_SE, ub=REAL_UB, ug1_bias=REAL_BIAS, ra=47.0,
            hd_method=HD_METHOD_AUTO, series_id=0,
            sources=[SOURCE_MEASUREMENTS], pa_max=NO_PA_LIMIT_W))
        assert seen and not any(call.get("pair_model") for call in seen)
        assert result.per_source[SOURCE_MEASUREMENTS].method_used == (
            HD_METHOD_CHEBYSHEV)

    def test_with_or_without_the_model_it_is_one_pair(self, triode) -> None:
        """The curves alone give the pair the model gives — the choice
        of "auto" is about reach and harmonics, not about another
        answer."""
        model, points = triode
        by_curves = _engine(points).analyze(_pair())          # no model
        by_model = _engine(points, model).analyze(_pair())
        assert by_curves.pp_dist["method"] in PP_COMPOSITE_METHODS
        assert by_model.pp_dist["method"] == HD_METHOD_DFT_PP
        assert by_curves.pp_dist["pout_mw"] == pytest.approx(
            by_model.pp_dist["pout_mw"], rel=0.05)
        assert 0.0 < by_model.pp_dist["thd"] < 70.0


class TestAnUnsetSwingMeansAsFarAsMeasured:

    @pytest.mark.parametrize("bias, reach", ((BIAS, 8.0), (-15.0, 15.0), (-3.5, 3.5), (LEVELS[0], 20.0)))
    def test_reach_of_the_measured_levels(self, bias: float, reach: float) -> None:
        """Up to the highest: the tube that conducts comes to it. The other
        is cut off by then, and how far down it was measured holds nobody:
        a pair at -15 V was driven by 5."""
        valve = _linear_triode()
        assert pair_auto_drive_swing(
            valve, _measured(valve), _line(), bias, 0.0) == pytest.approx(reach)

    @pytest.mark.parametrize("bias", (LEVELS[-1], 3.0))
    def test_no_room_inside_the_measured_levels(self, bias: float) -> None:
        valve = _linear_triode()
        assert pair_auto_drive_swing(valve, _measured(valve), _line(), bias, 0.0) is None

    def test_no_points_no_swing(self) -> None:
        assert pair_auto_drive_swing(_linear_triode(), [], _line(), BIAS, 0.0) is None

    def test_a_level_known_already_is_not_looked_for_again(self) -> None:
        assert pair_auto_drive_swing(
            _linear_triode(), [], _line(), BIAS, 0.0, highest_level=-2.0) == pytest.approx(6.0)

    def test_a_cathode_winding_stretches_the_reach_into_drive(
        self, monkeypatch,
    ) -> None:
        valve = _linear_triode()
        coupling = StageCoupling(cathode_winding=GAMMA)
        stage = wrap_model_for_stage(valve, coupling, ub=UB, ug2_supply=0.0)
        asked: List[Tuple] = []
        real = pair_on_model.pp_drive_swing_for_grid_swing

        def spy(model, line, bias, ug2, grid_swing):
            asked.append((model, line, bias, ug2, grid_swing))
            return real(model, line, bias, ug2, grid_swing)

        monkeypatch.setattr(pair_on_model, "pp_drive_swing_for_grid_swing", spy)
        line = _line(coupling)
        got = pair_auto_drive_swing(stage, _measured(valve), line, BIAS, 0.0)
        assert asked == [(stage, line, BIAS, 0.0, pytest.approx(8.0))]
        # exact on a linear pair: the cathodes cancel this share
        shear = 1.0 + 2.0 * S_MA_V * line.feedback * line.ra_per_tube / (
            1.0 + 2.0 * line.ra_per_tube / RI_KOHM)
        assert got == pytest.approx(8.0 * shear, rel=1e-6)
        assert got > 12.0

    def test_the_analysis_runs_the_model_that_far(self, triode) -> None:
        model, points = triode
        levels = sorted({p["ug1"] for p in points})
        reach = min(REAL_BIAS - levels[0], levels[-1] - REAL_BIAS)
        result = _engine(points, model).analyze(_pair(half_swing=None))
        assert result.pp_dist["method"] == HD_METHOD_DFT_PP
        assert result.pp_dist["half_swing"] == pytest.approx(reach)
        assert reach != DEFAULT_HALF_SWING_V
        # ... the same swing the methods on measured curves take
        by_curves = _engine(points).analyze(
            _pair(half_swing=None, hd_method=HD_METHOD_5POINT))
        assert by_curves.pp_dist["half_swing"] == pytest.approx(reach)

    @pytest.mark.parametrize("method, winding", [
        (HD_METHOD_DFT, None), (HD_METHOD_AUTO, None),
        (HD_METHOD_CHEBYSHEV, GAMMA), (HD_METHOD_DFT, GAMMA),
    ])
    def test_every_model_method_asks_the_same_helper(
        self, triode, monkeypatch, method: str, winding: Optional[float],
    ) -> None:
        model, points = triode
        asked: List[Tuple] = []

        def stub(stage, pts, line, bias, ug2, **kwargs):
            asked.append((line.ra_aa, bias))
            return 5.5

        monkeypatch.setattr(amp_figures, "pair_auto_drive_swing", stub)
        result = _engine(points, model).analyze(_pair(
            half_swing=None, hd_method=method, cathode_winding=winding))
        assert asked[0] == (pytest.approx(REAL_RAA * (1.0 + (winding or 0.0)) ** 2), REAL_BIAS)
        assert result.pp_dist["half_swing"] == 5.5

    def test_the_reach_of_a_pentode_is_read_at_its_screen_level(
        self, pentode, monkeypatch,
    ) -> None:
        model, points = pentode
        asked: List[Tuple] = []

        def stub(stage, pts, line, bias, ug2, **kwargs):
            asked.append((bias, ug2, kwargs["ug2_filter"]))
            return 3.5

        monkeypatch.setattr(amp_figures, "pair_auto_drive_swing", stub)
        result = _engine(points, model, is_triode=False).analyze(_pair(
            ub=300.0, pp_raa=8.0, ug1_bias=-11.0, ug2_filter=250.0,
            half_swing=None))
        assert asked and set(asked) == {(-11.0, 250.0, 250.0)}
        assert result.pp_dist["half_swing"] == 3.5

    def test_a_swing_that_was_asked_for_is_taken_as_given(
        self, triode, monkeypatch,
    ) -> None:
        model, points = triode
        monkeypatch.setattr(
            amp_figures, "pair_auto_drive_swing",
            lambda *a, **k: pytest.fail("the swing was given"))
        result = _engine(points, model).analyze(_pair(half_swing=4.5))
        assert result.pp_dist["half_swing"] == 4.5

    def test_without_room_the_model_still_gets_a_swing(
        self, triode, monkeypatch,
    ) -> None:
        model, points = triode
        monkeypatch.setattr(
            amp_figures, "pair_auto_drive_swing", lambda *a, **k: None)
        result = _engine(points, model).analyze(_pair(half_swing=None))
        assert result.pp_dist["half_swing"] == DEFAULT_HALF_SWING_V


class TestAPairIsSolvedNoMoreThanItHasTo:
    """A run with windings went through sixty thousand points at a fiftieth of
    a second each: half of it looking for the drive that takes the grid where it
    was measured, by a solve of the pair for every drive tried, and most of the
    rest solving a whole cycle that two tubes alike do four times over."""

    WINDINGS = [None, StageCoupling(screen_tap=0.43),
                StageCoupling(screen_tap=0.43, cathode_winding=0.1),
                StageCoupling(cathode_winding=1.0)]
    # (a stage in class A and one deep in AB)
    STAGES = [(-7.0, 3.0), (-12.5, 11.0)]
    UB, SCREEN = 300.0, 250.0

    def _pair(self, model: object, windings: Optional[StageCoupling]) -> Tuple:
        line = build_stage_load_line(CIRCUIT_PP, self.UB, 8.0, ra_dc=0.1, coupling=windings)
        if windings is None:
            return model, line
        return wrap_model_for_stage(model, windings, ub=self.UB,
                                    ug2_supply=self.SCREEN), line

    @pytest.mark.parametrize("bias, swing", STAGES)
    @pytest.mark.parametrize("windings", WINDINGS)
    def test_the_drive_comes_of_one_solve(
            self, pentode, monkeypatch, windings: Optional[StageCoupling],
            bias: float, swing: float) -> None:
        stage, line = self._pair(pentode[0], windings)
        solved = calls_of(monkeypatch, pair_on_model, "_pp_joint_solve_vec")
        drive = pair_on_model.pp_drive_swing_for_grid_swing(
            stage, line, bias, self.SCREEN, swing)
        assert len(solved) == (1 if line.feedback else 0)
        path = pair_on_model.pp_joint_trajectory(
            stage, line, bias, drive, self.SCREEN, n_points=5)["points"]
        grid = [grid_cathode_voltage(point) for point in path]
        assert grid[-1] - grid[2] == pytest.approx(swing, abs=0.005)
        assert (drive > 2.0 * swing) is bool(line.feedback)

    @pytest.mark.parametrize("bias, swing", STAGES)
    @pytest.mark.parametrize("windings", WINDINGS)
    def test_a_quarter_of_a_cycle_tells_the_whole(
            self, pentode, monkeypatch, windings: Optional[StageCoupling],
            bias: float, swing: float) -> None:
        """The same tube in the place of the second, told apart by nothing, is
        solved over the whole cycle."""
        (stage, line), (twin, _line) = (self._pair(model, windings) for model in (
            pentode[0], copy.deepcopy(pentode[0])))
        solved = calls_of(monkeypatch, pair_on_model, "_pp_joint_solve_vec")
        quarter, whole = (compute_distortion_dft_pp(
            stage, line, bias, swing, self.SCREEN, model_b=second)
            for second in (None, twin))
        lengths = [len(call["ug1_a"]) for call in solved]
        assert lengths[1] == 4 * (lengths[0] - 1)
        assert set(quarter) == set(whole) and whole["thd"] > 0.0
        for key, value in whole.items():
            if key == pair_on_model.KEY_CYCLE:
                for name, path in value.items():
                    assert quarter[key][name] == pytest.approx(path, rel=1e-3, abs=1e-3), name
            elif isinstance(value, float):
                assert quarter[key] == pytest.approx(value, rel=1e-3, abs=1e-4), key
            else:
                assert quarter[key] == value, key


class TestTheSweepFollowsTheNumbers:

    @pytest.mark.parametrize("method, on_model", [
        (HD_METHOD_AUTO, True), (HD_METHOD_DFT, True),
        (HD_METHOD_CHEBYSHEV, False), (HD_METHOD_5POINT, False),
    ])
    def test_plain_pair_with_a_model(
        self, triode, monkeypatch, method: str, on_model: bool,
    ) -> None:
        model, points = triode
        calls: List[str] = []
        real_model = amp_engine.sweep_pp_amplitude_model
        real_data = amp_engine.sweep_pp_amplitude

        def model_spy(stage, line, bias, **kwargs):
            assert stage is model
            calls.append(kwargs["hd_method"])
            return real_model(stage, line, bias, **kwargs)

        def data_spy(*args, **kwargs):
            calls.append("")
            return real_data(*args, **kwargs)

        monkeypatch.setattr(amp_engine, "sweep_pp_amplitude_model", model_spy)
        monkeypatch.setattr(amp_engine, "sweep_pp_amplitude", data_spy)
        result = _engine(points, model).analyze(_pair(hd_method=method))
        assert calls == [HD_METHOD_DFT if on_model else ""]
        assert result.per_source[SOURCE_MEASUREMENTS].sweep_amp

    def test_the_sweep_ends_near_the_panel_number(self, triode) -> None:
        """Side by side on the screen: the sweep at the swing of the
        panel gives the panel's power, not fourteen times as much."""
        model, points = triode
        result = _engine(points, model).analyze(_pair())
        sweep = result.per_source[SOURCE_MEASUREMENTS].sweep_amp
        nearest = min(sweep, key=lambda row: abs(
            row["half_swing"] - result.pp_dist["half_swing"]))
        scale = (result.pp_dist["half_swing"] / nearest["half_swing"]) ** 2
        assert nearest["pout_mw"] * scale == pytest.approx(
            result.pp_dist["pout_mw"], rel=0.15)


class TestOptimizerRunsThePairOnItsModel:

    @staticmethod
    def _constraints(**overrides: object) -> OptimizerConstraints:
        fields: Dict[str, object] = dict(
            circuit=CIRCUIT_PP, pp_raa=REAL_RAA, pp_ra_dc=0.1,
            pa_max_w=NO_PA_LIMIT_W, hd_method=HD_METHOD_AUTO,
            ug1_range=(-10.0, -6.0), ug1_steps=3,
            ra_range=(REAL_RAA, REAL_RAA), ra_steps=1, swing_steps=1)
        fields.update(overrides)
        return OptimizerConstraints(**fields)

    @staticmethod
    def _codes(result: object) -> Set[str]:
        codes = set(result.warnings)
        if result.warning:
            codes.add(result.warning)
        return codes

    def test_method_table(self) -> None:
        resolve = optimizer._resolve_methods
        assert resolve(HD_METHOD_AUTO, True, pair_on_model=True)[:2] == (
            HD_METHOD_DFT, HD_METHOD_DFT)
        assert resolve(HD_METHOD_AUTO, True)[:2] == (
            HD_METHOD_CHEBYSHEV, HD_METHOD_DFT)
        assert resolve(HD_METHOD_AUTO, False)[:2] == (
            HD_METHOD_CHEBYSHEV, HD_METHOD_CHEBYSHEV)
        for method in (HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV, HD_METHOD_DFT):
            assert resolve(method, True, pair_on_model=True) == resolve(
                method, True)

    @pytest.mark.parametrize("with_model, mismatched, expected", [
        (True, False, True), (False, False, False), (True, True, False),
    ])
    def test_the_pair_tells_the_rule_what_it_has(
        self, triode, monkeypatch, with_model: bool, mismatched: bool,
        expected: bool,
    ) -> None:
        model, points = triode
        seen: List[bool] = []
        real = optimizer._resolve_methods

        def spy(method, has_model, **kwargs):
            seen.append(kwargs.get("pair_on_model", False))
            return real(method, has_model, **kwargs)

        monkeypatch.setattr(optimizer, "_resolve_methods", spy)
        optimizer.optimize_pp(
            points, ub=REAL_UB, constraints=self._constraints(),
            model=model if with_model else None,
            points_b=([dict(p, ia=0.9 * p["ia"]) for p in points]
                      if mismatched else None))
        assert seen == [expected]

    def test_auto_with_a_model_is_the_model_run(self, triode) -> None:
        model, points = triode
        auto = optimizer.optimize_pp(
            points, ub=REAL_UB, constraints=self._constraints(), model=model)
        by_hand = optimizer.optimize_pp(
            points, ub=REAL_UB, model=model,
            constraints=self._constraints(hd_method=HD_METHOD_DFT))
        assert auto.grid_points
        assert {p.hd_method for p in auto.grid_points} == {HD_METHOD_DFT_PP}
        assert [(p.ug1, p.pout_mw, p.thd) for p in auto.grid_points] == [
            (p.ug1, p.pout_mw, p.thd) for p in by_hand.grid_points]

    def test_a_point_without_a_swing_is_driven_as_far_as_measured(
        self, triode, monkeypatch,
    ) -> None:
        model, points = triode
        asked: List[Tuple] = []

        def stub(stage, pts, line, bias, ug2, **kwargs):
            asked.append((stage, bias, kwargs["ug2_filter"]))
            return 5.5

        monkeypatch.setattr(optimizer_point, "pair_auto_drive_swing", stub)
        line = _real_line()
        dist = optimizer_point.PairOfTubes(
            points, None, OptimizerConstraints(circuit=CIRCUIT_PP), HD_METHOD_DFT,
            ug2_filter=None, ug2_supply=line.ub, model=model).figures(
            optimizer_point.StageSetting(line.ub, 0.0, REAL_BIAS, line.ra_aa, NO_COUPLING),
            line, model)
        assert asked == [(model, REAL_BIAS, None)]
        assert dist["half_swing"] == 5.5

    def test_the_reach_of_a_pentode_is_read_at_its_screen_level(
        self, pentode, monkeypatch,
    ) -> None:
        model, points = pentode
        asked: List[Tuple] = []

        def stub(stage, pts, line, bias, ug2, **kwargs):
            asked.append((bias, ug2, kwargs["ug2_filter"]))
            return 3.5

        monkeypatch.setattr(optimizer_point, "pair_auto_drive_swing", stub)
        line = build_stage_load_line(CIRCUIT_PP, 300.0, 8.0, ra_dc=0.1)
        dist = optimizer_point.PairOfTubes(
            points, None, OptimizerConstraints(circuit=CIRCUIT_PP), HD_METHOD_DFT,
            ug2_filter=250.0, ug2_supply=250.0, model=model).figures(
            optimizer_point.StageSetting(300.0, 250.0, -11.0, 8.0, NO_COUPLING), line, model)
        assert asked == [(-11.0, 250.0, 250.0)]
        assert dist["half_swing"] == 3.5
