"""Stages of small currents: a voltage amplifier on hundreds of kilohms.

Two things matter there and nowhere else.

The residual the solve of a stage stops at is one for every stage, so it
has to be small beside the smallest signal. To an output tube a hundredth
of a milliampere is nothing; in a pentode on a quarter-megohm load, with a
screen resistor that divides its slope by seventeen, it is the whole signal
current: stopped there, most samples would stay where they started.

The internal resistance of a small-signal pentode is above a megohm, and a
screen that follows its current multiplies it. A model gives its own,
however large; measured curves, which cannot resolve such a slope, say so.

The tube is linear (ia = S*(ugk + ug2k/M) + uak/Rp, ig2 = sigma*ia), with
the figures of the handbook example for a 6J7, so every number has a
closed form.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pytest

from app.amplifier_report import format_source_results, warning_text
from i18n_setup import t as amp_t
from lm19 import optimizer_point
from lm19.amp_engine import (
    WARN_RA_UNRESOLVED,
    WARN_STAGE_LATCHES,
    WARN_ZOUT_NEGATIVE,
    AmplifierEngine,
    AmpParams,
    SourceResult,
)
from lm19.amplifier import (
    KEY_RA_UNRESOLVED,
    NO_COUPLING,
    CathodeFollowerLoadLine,
    PushPullLoadLine,
    ResistiveLoadLine,
    StageCoupling,
    circuit_solver,
    compute_distortion,
    compute_distortion_chebyshev_pp_model,
    compute_distortion_dft,
    compute_distortion_dft_pp,
    compute_stage_params,
    dft,
    model_gm_ra,
    pair_on_model,
    wrap_model_for_stage,
)
from lm19.amplifier.constants import (
    CIRCUIT_CF,
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    FIXED_POINT_CONVERGENCE_MA,
    HD_METHOD_5POINT,
    HD_METHOD_AUTO,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_DFT,
    MIN_B1_MA,
    MIN_SIGNAL_POWER_SHARE,
    MIN_SOLVED_B1_MA,
    MODEL_RA_CEILING_KOHM,
)
from lm19.amplifier.stage_params import _follower_stage_params
from lm19.constants import MAX_RA_KOHM, SOURCE_MEASUREMENTS
from lm19.optimizer import OptimizerConstraints, OptPoint
from lm19.tube_sim import quick_pentode, quick_triode
from tests._coupling_stubs import LinearValve
from tests._fixtures import figures, figures_of_a_pair

# ── the handbook's 6J7, as a linear valve ──
GM = 0.85                   # mA/V
MU_T = 20.0                 # screen volts per grid volt
SIGMA = 0.25                # screen current per anode current (m = 4)
RP_KOHM = 4000.0
RL_KOHM = 250.0
RS_KOHM = 1500.0            # the screen dropping resistor
UB = 250.0
BIAS = -2.5
SWING = 0.25
UG2_SCAN = 100.0
LOOP = 1.0 + GM * RS_KOHM * SIGMA / MU_T
NO_PA_LIMIT_W = 1000.0
# what a sample of a stage solve used to be left at: a hundredth of a
# milliampere
LOOSE_MA = 0.01


def _valve(rp: float = RP_KOHM) -> LinearValve:
    return LinearValve(GM, rp, MU_T, sigma=SIGMA)


def _measured(valve: Optional[LinearValve] = None) -> List[Dict]:
    valve = valve or _valve()
    levels = [-6.0 + 0.25 * k for k in range(25)]
    return [{"ug1": g, "ua": ua, "ug2": UG2_SCAN,
             "ia": max(valve.ia(ua, g, UG2_SCAN), 0.0),
             "ig2": max(valve.ig2(ua, g, UG2_SCAN), 0.0)}
            for g in levels for ua in [5.0 * k for k in range(61)]]


def _engine(valve: Optional[LinearValve] = None, *,
            with_model: bool = True) -> AmplifierEngine:
    valve = valve or _valve()
    engine = AmplifierEngine()
    engine.set_data(_measured(valve), series_labels={}, srk=None,
                    is_triode=False,
                    series_models={0: valve} if with_model else None)
    return engine


def _params(**overrides: object) -> AmpParams:
    fields: Dict[str, object] = dict(
        circuit=CIRCUIT_SE, ub=UB, ra=RL_KOHM, ug1_bias=BIAS,
        half_swing=SWING, ug2_filter=UG2_SCAN, hd_method=HD_METHOD_DFT,
        series_id=0, sources=[SOURCE_MEASUREMENTS], pa_max=NO_PA_LIMIT_W,
        screen_resistor=RS_KOHM, amp_steps=2, ra_steps=2)
    fields.update(overrides)
    return AmpParams(**fields)


def _source(result: object) -> SourceResult:
    return result.per_source[SOURCE_MEASUREMENTS]


def _codes(result: object) -> Set[str]:
    return {w["code"] for w in _source(result).warnings}


def _rest_current(dc_kohm: float) -> float:
    return ((GM * BIAS + GM * UB / MU_T + UB / RP_KOHM)
            / (LOOP + dc_kohm / RP_KOHM))


def _signal_current(ac_kohm: float, bypassed: bool) -> float:
    return GM * SWING / ((1.0 if bypassed else LOOP) + ac_kohm / RP_KOHM)


class TestTheNumbersOfTheStage:

    def test_the_signal_is_a_hundredth_of_a_milliampere(self) -> None:
        signal = _signal_current(RL_KOHM, bypassed=False)
        assert 0.5 < _rest_current(RL_KOHM) < 0.6
        assert 0.5 * LOOSE_MA < signal < 2.0 * LOOSE_MA
        # and the stage is far above the old cap of the tube's resistance
        assert RP_KOHM > 4.0 * MAX_RA_KOHM
        assert RP_KOHM * LOOP > 60.0 * MAX_RA_KOHM


class TestTheFigure:
    """A sample is solved to a nanoampere: small against any signal."""

    def test_small_against_the_smallest_signal_the_analysis_takes(
        self,
    ) -> None:
        assert FIXED_POINT_CONVERGENCE_MA <= 1e-4 * MIN_B1_MA
        assert FIXED_POINT_CONVERGENCE_MA < 1e-3 * LOOSE_MA


# a tube of small currents for the solvers themselves
_S = 0.05                   # mA/V: the slope a screen resistor leaves
_RI = 4000.0
_I0 = 0.6
_R = 250.0


def _tube_current(ua: np.ndarray, grid: np.ndarray) -> np.ndarray:
    return _I0 + _S * np.asarray(grid) + np.asarray(ua) / _RI


class TestSolversSolveSmallCurrents:

    def test_single_ended_solve(self) -> None:
        phase = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
        drive = BIAS + SWING * np.cos(phase)

        def line(ua: np.ndarray) -> np.ndarray:
            return (UB - np.asarray(ua)) / _R

        def solved(grid: np.ndarray) -> np.ndarray:
            return (UB / _R - _I0 - _S * grid) / (1.0 / _RI + 1.0 / _R)

        start = float(solved(np.array(BIAS)))
        ua, open_samples, _worst = circuit_solver._newton_solve_vec(
            _tube_current, line, drive, start, 30)
        assert open_samples == 0
        assert ua == pytest.approx(solved(drive), abs=1e-3)
        # most samples start inside a hundredth of a milliampere of the
        # line: left there, they would be volts from where they belong
        first = np.abs(_tube_current(start, drive) - line(start))
        inside = first < LOOSE_MA
        assert inside.sum() > len(drive) // 2
        assert np.max(np.abs(solved(drive) - start)[inside]) > 1.0

    def test_the_solve_of_a_pair(self) -> None:
        swing = SWING * np.cos(
            np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False))
        rest = 240.0
        _ia, _ib, ua_a, ua_b, open_samples, _worst = (
            circuit_solver._pp_joint_solve_vec(
                _tube_current, _tube_current, BIAS + swing, BIAS - swing,
                rest, rest, _R, 20))
        # v = R * (ia_a - ia_b), both anodes moved by it
        half = 2.0 * _S * swing / (2.0 / _RI + 1.0 / _R)
        assert open_samples == 0
        assert rest - ua_a == pytest.approx(half, abs=1e-3)
        assert ua_b - rest == pytest.approx(half, abs=1e-3)
        assert np.max(np.abs(half)) > 5.0
        assert np.max(np.abs(2.0 * _S * swing)) < 5.0 * LOOSE_MA

    def test_a_tolerance_handed_to_the_pair_is_the_one_used(self) -> None:
        swing = np.array([0.2, -0.2])
        _ia, _ib, ua_a, _ua_b, _open, _worst = circuit_solver._pp_joint_solve_vec(
            _tube_current, _tube_current, BIAS + swing, BIAS - swing,
            240.0, 240.0, _R, 20, 1.0)
        # a milliampere is more than these samples start with: they stay
        assert ua_a == pytest.approx([240.0, 240.0])


class TestTheFigureIsTightEnough:
    """Solved a thousand times tighter, the distortion does not move —
    least of all where it is small: a stage with heavy feedback keeps
    its distortion a thousand times below its signal."""

    @staticmethod
    def _thd(engine: AmplifierEngine, params: AmpParams) -> float:
        return next(iter(engine.analyze(params).per_source.values())
                    ).dist["thd"]

    @pytest.mark.parametrize("case", ["follower", "cathode_winding", "plain"])
    def test_tighter_changes_nothing(self, monkeypatch, case: str) -> None:
        if case == "follower":
            model, points = quick_triode("12AU7")
            params = AmpParams(
                circuit=CIRCUIT_CF, ub=250.0, cf_rk=22.0, cf_rl=0.0,
                ug1_bias=-4.0, half_swing=20.0, hd_method=HD_METHOD_DFT,
                series_id=0, sources=[model.model_type], amp_steps=2)
        else:
            model, points = quick_pentode("EL84")
            windings = (dict(cathode_winding=0.1, half_swing=14.0)
                        if case == "cathode_winding"
                        else dict(half_swing=5.0))
            params = AmpParams(
                circuit=CIRCUIT_SE_XFMR, ub=300.0, ra=5.2, ra_dc=0.05,
                ug1_bias=-7.0, ug2_filter=250.0, hd_method=HD_METHOD_DFT,
                series_id=0, sources=[model.model_type], amp_steps=2,
                ra_steps=2, **windings)
        engine = AmplifierEngine()
        engine.set_data(points, series_labels={}, srk=None,
                        is_triode=case == "follower",
                        series_models={0: model})
        as_it_is = self._thd(engine, params)
        monkeypatch.setattr(circuit_solver, "FIXED_POINT_CONVERGENCE_MA",
                            1e-3 * FIXED_POINT_CONVERGENCE_MA)
        tighter = self._thd(engine, params)
        assert as_it_is == pytest.approx(tighter, rel=2e-4)
        assert 0.0 < as_it_is < 70.0
        if case != "plain":
            assert as_it_is < 0.5


class TestSmallSignalStage:
    """The analysis of the stage, method by the model's own samples."""

    @pytest.mark.parametrize("bypassed", [False, True])
    def test_single_ended(self, bypassed: bool) -> None:
        result = _engine().analyze(_params(screen_bypass=bypassed))
        dist = _source(result).dist
        rest = _rest_current(RL_KOHM)
        swing = _signal_current(RL_KOHM, bypassed)
        assert dist["ia_0"] == pytest.approx(rest, rel=1e-4)
        assert dist["ua_0"] == pytest.approx(UB - RL_KOHM * rest, abs=0.02)
        assert (dist["i_max"] - dist["i_min"]) / 2.0 == pytest.approx(
            swing, rel=1e-3)
        assert dist["pout_fund_mw"] == pytest.approx(
            0.5 * swing ** 2 * RL_KOHM, rel=1e-3)
        # a linear tube does not distort
        assert dist["thd"] < 0.01
        assert dist["n_not_converged"] == 0

    @pytest.mark.parametrize("bypassed", [False, True])
    def test_a_pair(self, bypassed: bool) -> None:
        raa = 1000.0
        result = _engine().analyze(_params(
            circuit=CIRCUIT_PP, pp_raa=raa, pp_ra_dc=0.1,
            screen_bypass=bypassed))
        dist = result.pp_dist
        swing = _signal_current(raa / 2.0, bypassed)
        assert dist["i_max"] == pytest.approx(2.0 * swing, rel=1e-3)
        assert dist["pout_fund_mw"] == pytest.approx(
            swing ** 2 * raa / 2.0, rel=1e-3)
        assert dist["thd"] < 0.01

    def test_dissipation_under_signal(self) -> None:
        """Averaged over the cycle: the rest dissipation less what goes
        to the load — the mean of (U0 - u*sin)(I0 + i*sin)."""
        result = _engine().analyze(_params())
        rest = _rest_current(RL_KOHM)
        swing = _signal_current(RL_KOHM, bypassed=False)
        expected = (UB - RL_KOHM * rest) * rest - RL_KOHM * swing ** 2 / 2.0
        average = _source(result).pa_avg
        assert average["pa_avg_mw"] == pytest.approx(expected, rel=2e-5)
        # the signal's share is what the old tolerance swallowed
        assert RL_KOHM * swing ** 2 / 2.0 > 1e-4 * expected
        assert average["ia_peak"] == pytest.approx(rest + swing, rel=1e-4)


class TestInternalResistanceOfAModel:

    def test_megohms_are_megohms(self) -> None:
        params = model_gm_ra(_valve(), 120.0, BIAS, UG2_SCAN)
        assert params["ra"] == pytest.approx(RP_KOHM, rel=1e-6)
        assert params["gm"] == pytest.approx(GM, rel=1e-6)
        assert params["mu"] == pytest.approx(GM * RP_KOHM, rel=1e-6)

    def test_a_screen_that_follows_its_current_multiplies_them(self) -> None:
        stage = wrap_model_for_stage(
            _valve(), StageCoupling(screen_resistor=RS_KOHM),
            ub=UB, ug2_supply=UB)
        params = model_gm_ra(stage, 120.0, BIAS)
        assert params["ra"] == pytest.approx(RP_KOHM * LOOP, rel=1e-6)
        assert params["gm"] == pytest.approx(GM / LOOP, rel=1e-6)

    def test_a_flat_curve_gets_the_ceiling(self) -> None:
        params = model_gm_ra(_valve(rp=1.0e15), 120.0, BIAS, UG2_SCAN)
        assert params["ra"] == MODEL_RA_CEILING_KOHM
        assert math.isfinite(params["mu"])
        # ... which is a current source to any load a stage can have
        assert MODEL_RA_CEILING_KOHM >= 1000.0 * MAX_RA_KOHM
        steep = model_gm_ra(_valve(rp=3.0 * MODEL_RA_CEILING_KOHM),
                            120.0, BIAS, UG2_SCAN)
        assert steep["ra"] == MODEL_RA_CEILING_KOHM

    @pytest.mark.parametrize("bypassed", [False, True])
    def test_the_gain_of_the_stage(self, bypassed: bool) -> None:
        stage = _source(_engine().analyze(
            _params(screen_bypass=bypassed))).stage
        loop = 1.0 if bypassed else LOOP
        assert stage["gain"] == pytest.approx(
            GM * RL_KOHM / (loop + RL_KOHM / RP_KOHM), rel=1e-6)
        assert stage["ra"] == pytest.approx(RP_KOHM * loop, rel=1e-6)
        assert stage[KEY_RA_UNRESOLVED] is False

    def test_the_handbook_factor_by_the_analysis(self) -> None:
        """The loss of gain of the stage without its screen capacitor."""
        # from "Radiotron Designer's Handbook, 4th ed.", see SOURCES_INDEX.md
        # eqn (1a): B = 1 + Rs*gm / (m * mu_t * (1 + RL/rp))
        engine = _engine()
        held = _source(engine.analyze(_params(screen_bypass=True))).stage
        following = _source(engine.analyze(_params())).stage
        factor = 1.0 + RS_KOHM * GM / (
            (1.0 / SIGMA) * MU_T * (1.0 + RL_KOHM / RP_KOHM))
        assert held["gain"] / following["gain"] == pytest.approx(
            factor, rel=1e-6)
        # "B is about 16.5" for these figures
        assert factor == pytest.approx(16.5, rel=0.04)

    def test_a_flat_model_is_a_current_source_and_says_nothing(self) -> None:
        flat = _valve(rp=1.0e15)
        result = _engine(flat).analyze(_params(
            screen_resistor=None, ug1_bias=-4.5))
        stage = _source(result).stage
        assert stage["gain"] == pytest.approx(GM * RL_KOHM, rel=1e-3)
        assert stage[KEY_RA_UNRESOLVED] is False
        assert WARN_RA_UNRESOLVED not in _codes(result)


class TestAScreenWindingInAntiPhase:
    """The screen falls as the anode rises: positive feedback, stronger here
    than the megohms of the tube. The model gave a negative internal resistance,
    which was thrown away, and the gain and the output impedance were read off
    the measured curves - of the tube without the winding."""

    TAP, LOAD_KOHM = -0.10, 100.0
    # the load carries the screen current by its share of the turns
    THROUGH = 1.0 + TAP * SIGMA
    RI_KOHM = 1.0 / (THROUGH * (GM * TAP / MU_T + 1.0 / RP_KOHM))

    def _analysed(self, load: float, **more: object) -> object:
        return _engine().analyze(_params(
            circuit=CIRCUIT_SE_XFMR, ra=load, ra_dc=0.2, ul_tap=self.TAP,
            screen_resistor=None, **more))

    def test_the_gain_and_the_impedance_are_those_of_the_stage(self) -> None:
        result = self._analysed(self.LOAD_KOHM)
        stage, dist = _source(result).stage, _source(result).dist
        assert self.RI_KOHM < -2.0 * self.LOAD_KOHM
        assert stage["method"] == "model"
        assert stage["ra"] == stage["zout"] == pytest.approx(self.RI_KOHM, rel=1e-6)
        gain = GM * self.THROUGH * self.LOAD_KOHM / (1.0 + self.LOAD_KOHM / self.RI_KOHM)
        assert stage["gain"] == pytest.approx(gain, rel=1e-6)
        assert stage["df"] is None
        # ... the one the swing of the anode shows
        assert (dist["ua_max"] - dist["ua_min"]) / (2.0 * SWING) == pytest.approx(gain, rel=1e-3)
        (warning,) = [w for w in _source(result).warnings if w["code"] == WARN_ZOUT_NEGATIVE]
        assert f"{-self.RI_KOHM:.1f}" in warning_text(warning)

    def test_on_a_load_above_it_the_stage_latches(self) -> None:
        result = self._analysed(-1.5 * self.RI_KOHM)
        assert _source(result).stage is None
        assert WARN_STAGE_LATCHES in _codes(result)
        assert WARN_ZOUT_NEGATIVE not in _codes(result)

    @pytest.mark.parametrize("share_of_ri, said", [(0.5, WARN_ZOUT_NEGATIVE), (1.5, WARN_STAGE_LATCHES)])
    def test_both_are_said_of_a_pair_as_well(self, share_of_ri: float, said: str) -> None:
        """Each of its tubes rests on half of the load from anode to anode. The
        pair showed its harmonics, 40 % of them, and nothing beside."""
        result = _engine().analyze(_params(
            circuit=CIRCUIT_PP, pp_raa=-2.0 * share_of_ri * self.RI_KOHM, pp_ra_dc=0.2, ul_tap=self.TAP,
            screen_resistor=None))
        codes = {w["code"] for w in result.per_source[result.pp_source].warnings}
        assert codes & {WARN_ZOUT_NEGATIVE, WARN_STAGE_LATCHES} == {said}

    def test_neither_is_said_of_a_winding_in_phase(self) -> None:
        result = _engine().analyze(_params(
            circuit=CIRCUIT_SE_XFMR, ra=self.LOAD_KOHM, ra_dc=0.2, ul_tap=0.2,
            screen_resistor=None))
        assert _source(result).stage["zout"] > 0.0
        assert not {WARN_ZOUT_NEGATIVE, WARN_STAGE_LATCHES} & _codes(result)


def test_the_small_signal_figures_of_a_pair_are_of_both_its_tubes() -> None:
    """At rest both conduct, and each sees half of the load: by the quarter that
    is left to one of them alone the gain came out 21 for 42, and the damping
    factor half of its own."""
    model, points = quick_triode("12AU7")
    engine = AmplifierEngine()
    engine.set_data(points, series_labels={}, srk=None, is_triode=True, series_models={0: model})
    result = engine.analyze(AmpParams(
        circuit=CIRCUIT_PP, ub=250.0, pp_raa=40.0, pp_ra_dc=0.05, ug1_bias=-8.0, half_swing=1.0,
        hd_method=HD_METHOD_DFT, series_id=0, sources=[SOURCE_MEASUREMENTS], pa_max=NO_PA_LIMIT_W,
        amp_steps=2, ra_steps=2))
    path = result.working_line.pp_trajectory
    near = [p for p in path if abs(p["ug1"] + 8.0) <= 0.3]
    seen = (near[0]["ua"] - near[-1]["ua"]) / (near[-1]["ug1"] - near[0]["ug1"])
    stage = result.per_source[result.pp_source].stage
    assert stage["gain"] == pytest.approx(seen, rel=0.01)
    assert stage["df"] == pytest.approx(20.0 / stage["ra"], rel=1e-6)


class TestInternalResistanceOffMeasuredCurves:
    """Curves too flat to give it: the limit is used, and said."""

    DATA = dict(screen_resistor=None, ug1_bias=-4.5,
                hd_method=HD_METHOD_AUTO)

    def _analysed(self, rp: float = RP_KOHM, **overrides: object) -> object:
        fields = dict(self.DATA)
        fields.update(overrides)
        return _engine(_valve(rp), with_model=False).analyze(
            _params(**fields))

    def test_the_limit_is_used_and_said(self) -> None:
        result = self._analysed()
        stage = _source(result).stage
        assert stage["ra"] == MAX_RA_KOHM
        assert stage[KEY_RA_UNRESOLVED] is True
        warning = next(w for w in _source(result).warnings
                       if w["code"] == WARN_RA_UNRESOLVED)
        assert warning["ra"] == f"{MAX_RA_KOHM:.0f}"
        # the gain is that of the limit: a lower bound
        assert stage["gain"] == pytest.approx(
            stage["gm"] * RL_KOHM / (1.0 + RL_KOHM / MAX_RA_KOHM), rel=1e-9)
        assert stage["gain"] < 0.9 * stage["gm"] * RL_KOHM / (
            1.0 + RL_KOHM / RP_KOHM)

    @pytest.mark.parametrize("rp, unresolved", [
        (750.0, False), (1100.0, True)])
    def test_both_sides_of_the_limit(self, rp: float,
                                     unresolved: bool) -> None:
        """(The curves of this valve are parallel lines, and those of a tube of
        one shape: read as such, its resistance comes out a sixth high.)"""
        result = self._analysed(rp)
        stage = _source(result).stage
        assert stage[KEY_RA_UNRESOLVED] is unresolved
        assert (WARN_RA_UNRESOLVED in _codes(result)) is unresolved
        assert stage["ra"] == pytest.approx(
            MAX_RA_KOHM if unresolved else rp, rel=0.2)

    def test_a_pair_shows_neither_figure_and_says_nothing_of_them(self) -> None:
        result = self._analysed(
            circuit=CIRCUIT_PP, pp_raa=500.0, pp_ra_dc=0.1, ug1_bias=-4.6,
            hd_method=HD_METHOD_5POINT)
        assert _source(result).stage[KEY_RA_UNRESOLVED] is True
        assert WARN_RA_UNRESOLVED not in _codes(result)

    def test_a_follower_says_it_too(self) -> None:
        result = self._analysed(circuit=CIRCUIT_CF, cf_rk=250.0, cf_rl=250.0)
        assert _source(result).stage[KEY_RA_UNRESOLVED] is True
        assert WARN_RA_UNRESOLVED in _codes(result)

    def test_the_follower_formulas_hand_the_flag_on(self) -> None:
        line = CathodeFollowerLoadLine(ub=UB, rk=250.0, rl=250.0)
        tube = {"gm": GM, "ra": MAX_RA_KOHM, "mu": GM * MAX_RA_KOHM}
        resolved = {"tube": tube, "method": "numerical", "srk_check": None,
                    "srk_divergence_pct": None}
        assert _follower_stage_params(line, 125.0, {
            **resolved, KEY_RA_UNRESOLVED: True}, tube)[KEY_RA_UNRESOLVED] is True
        assert _follower_stage_params(
            line, 125.0, resolved, tube)[KEY_RA_UNRESOLVED] is False

    def test_a_tube_whose_slope_can_be_read_says_nothing(self) -> None:
        for model, points, triode in (
                (*quick_triode("12AU7"), True),
                (*quick_pentode("EL84"), False)):
            engine = AmplifierEngine()
            engine.set_data(points, series_labels={}, srk=None,
                            is_triode=triode)
            result = engine.analyze(AmpParams(
                circuit=CIRCUIT_SE, ub=250.0, ra=10.0 if triode else 5.0,
                ug1_bias=-8.0, half_swing=2.0, series_id=0,
                ug2_filter=None if triode else 250.0,
                sources=[SOURCE_MEASUREMENTS]))
            stage = _source(result).stage
            assert stage is not None and stage["ra"] < MAX_RA_KOHM / 2.0
            assert stage[KEY_RA_UNRESOLVED] is False
            assert WARN_RA_UNRESOLVED not in _codes(result)

    def test_parameters_from_a_manual_measurement_are_not_flagged(
        self,
    ) -> None:
        """A measured S and R are their own source: megohms measured
        on the bench are kept as they are."""
        megohms = 2500.0
        line = ResistiveLoadLine(UB, RL_KOHM)
        on_the_line = [
            {"ug1": grid, "ua": ua, "ia": line.ia_at_ua(ua)}
            for grid, ua in ((-4.75, 160.0), (-4.5, 130.0), (-4.25, 100.0))]
        stage = compute_stage_params(
            on_the_line, line, ug1_bias=-4.5,
            srk={"s": GM, "r": megohms, "k": GM * megohms})
        assert stage["ra"] == megohms > MAX_RA_KOHM
        assert stage[KEY_RA_UNRESOLVED] is False
        assert stage["gain"] == pytest.approx(
            GM * RL_KOHM / (1.0 + RL_KOHM / megohms), rel=1e-9)


class TestTheWarningIsReadable:

    def test_the_text_carries_the_limit(self) -> None:
        text = warning_text({"code": WARN_RA_UNRESOLVED,
                             "ra": f"{MAX_RA_KOHM:.0f}"})
        assert f"{MAX_RA_KOHM:.0f}" in text
        assert "%{" not in text and "amp." not in text

# ── when a signal is too small ──

def _on_a_line(slope_ma_v: float, rest_ma: float, load_kohm: float,
               supply: float = UB) -> List[Dict]:
    """Crossings of a straight transfer characteristic with a resistive
    load, at three measured grid levels a volt apart."""
    points = []
    for grid in (-3.0, -2.0, -1.0):
        current = rest_ma + slope_ma_v * (grid + 2.0)
        points.append({"ug1": grid, "ia": current,
                       "ua": supply - load_kohm * current})
    return points


class TestTheFloorOfASignal:
    """Two floors, each of what the currents were taken with. Five
    ordinates READ off the crossings need a fundamental above one count
    of a measured current; a stage SOLVED from a model needs it above
    the residual of the solve, a thousand times lower. Neither is the
    figure of an output tube."""

    def test_the_two_floors(self) -> None:
        assert MIN_SOLVED_B1_MA == FIXED_POINT_CONVERGENCE_MA
        assert MIN_SOLVED_B1_MA <= 1e-3 * MIN_B1_MA

    @pytest.mark.parametrize("share, read", [(1.05, True), (0.95, False)])
    def test_five_ordinates_need_a_count_of_the_measured_current(
        self, share: float, read: bool,
    ) -> None:
        # a swing of a volt on a straight line: the fundamental is the
        # slope
        crossings = _on_a_line(share * MIN_B1_MA, 0.5, RL_KOHM)
        dist = compute_distortion(crossings, ug1_bias=-2.0, half_swing=1.0)
        assert (dist is not None) is read

    # a screen resistor of three megohms leaves the pair a signal well
    # under a hundredth of a milliampere at a drive of 0.12 V
    WEAK = dict(screen_resistor=3000.0, half_swing=0.12)
    WEAK_LOOP = 1.0 + GM * 3000.0 * SIGMA / MU_T

    @pytest.mark.parametrize("method", [HD_METHOD_DFT, HD_METHOD_CHEBYSHEV])
    def test_a_pair_on_its_model_is_solved_below_a_count(
        self, method: str,
    ) -> None:
        raa = 1000.0
        result = _engine().analyze(_params(
            circuit=CIRCUIT_PP, pp_raa=raa, pp_ra_dc=0.1, hd_method=method,
            **self.WEAK))
        dist = result.pp_dist
        assert dist is not None, result.pp_dist_error
        per_tube = GM * 0.12 / (self.WEAK_LOOP + (raa / 2.0) / RP_KOHM)
        assert 2.0 * per_tube < 0.7 * MIN_B1_MA
        # the polynomial method reads the peak at its outermost node
        assert dist["i_max"] == pytest.approx(2.0 * per_tube, rel=2e-3)
        assert dist["pout_fund_mw"] == pytest.approx(
            per_tube ** 2 * raa / 2.0, rel=2e-3)
        assert dist["thd"] < 0.05

    def test_the_single_ended_stage_too(self) -> None:
        result = _engine().analyze(_params(**self.WEAK))
        dist = _source(result).dist
        swing = GM * 0.12 / (self.WEAK_LOOP + RL_KOHM / RP_KOHM)
        assert swing < 0.35 * MIN_B1_MA
        assert (dist["i_max"] - dist["i_min"]) / 2.0 == pytest.approx(
            swing, rel=1e-3)

    def _solved(self, kind: str) -> Tuple[Optional[Dict], float]:
        """A stage solved by one of the model methods, and the
        fundamental of its signal current (mA)."""
        engine = _engine()
        if kind == "single_dft":
            params = _params()
            model = engine.stage_model(params, _valve(), UG2_SCAN)
            dist = compute_distortion_dft(
                model, engine._make_load_line(params), ug1_bias=BIAS,
                half_swing=SWING, ug2=UG2_SCAN, ub=UB)
            return dist, _signal_current(RL_KOHM, bypassed=False)
        raa = 1000.0
        params = _params(circuit=CIRCUIT_PP, pp_raa=raa, pp_ra_dc=0.1)
        model = engine.stage_model(params, _valve(), UG2_SCAN)
        solver = (compute_distortion_dft_pp if kind == "pair_dft"
                  else compute_distortion_chebyshev_pp_model)
        dist = solver(model, engine._make_load_line(params), BIAS,
                      half_swing=SWING, ug2=UG2_SCAN)
        return dist, 2.0 * _signal_current(raa / 2.0, bypassed=False)

    @pytest.mark.parametrize("kind", ["single_dft", "pair_dft", "pair_chebyshev"])
    def test_a_solved_stage_stops_at_the_residual_of_the_solve(
        self, monkeypatch, kind: str,
    ) -> None:
        """Both sides of the floor, for every method that takes it."""
        dist, fundamental = self._solved(kind)
        assert dist is not None and fundamental > 100.0 * MIN_SOLVED_B1_MA
        solver = dft if kind == "single_dft" else pair_on_model
        monkeypatch.setattr(solver, "MIN_SOLVED_B1_MA",
                            0.97 * fundamental)
        assert self._solved(kind)[0] is not None
        monkeypatch.setattr(solver, "MIN_SOLVED_B1_MA",
                            1.03 * fundamental)
        assert self._solved(kind)[0] is None


class TestASignalSmallAgainstItsStage:
    """The five-ordinate result is marked when its signal says nothing
    about the stage: the power it delivers is a ten-thousandth of what
    the tube dissipates at rest. A share, not a figure in milliwatts."""

    def test_the_share_is_a_milliwatt_of_a_ten_watt_tube(self) -> None:
        assert MIN_SIGNAL_POWER_SHARE * 10.0e3 == pytest.approx(1.0)

    @staticmethod
    def _marked(slope: float, rest: float, load: float) -> Tuple[bool, Dict]:
        dist = compute_distortion(
            _on_a_line(slope, rest, load), ug1_bias=-2.0, half_swing=1.0)
        assert dist is not None
        return dist["insufficient_signal"], dist

    @pytest.mark.parametrize("share, marked", [(0.95, True), (1.05, False)])
    def test_both_sides_of_the_share(self, share: float,
                                     marked: bool) -> None:
        rest, load = 50.0, 4.0
        dissipated = (UB - load * rest) * rest
        # the power of a swing of the slope on a straight line
        slope = math.sqrt(
            share * MIN_SIGNAL_POWER_SHARE * dissipated * 2.0 / load)
        flag, dist = self._marked(slope, rest, load)
        assert flag is marked
        assert dist["pout_mw"] == pytest.approx(
            share * MIN_SIGNAL_POWER_SHARE * dissipated, rel=1e-9)

    def test_a_voltage_amplifier_at_work_is_not_marked(self) -> None:
        """A third of a milliwatt into a quarter of a megohm."""
        flag, dist = self._marked(0.05, 0.55, RL_KOHM)
        assert not flag
        assert dist["pout_mw"] < 0.5
        assert dist["i_max"] - dist["i_min"] <= 0.1001
        # an output tube that delivers nearly three times as much is:
        # ten watts of dissipation, under a milliwatt of signal
        flag, dist = self._marked(1.34, 50.0, 1.0)
        assert flag and dist["pout_mw"] > 0.85

    def test_the_stage_of_the_handbook_shows_its_distortion(self) -> None:
        engine = _engine()
        result = engine.analyze(_params(
            hd_method=HD_METHOD_5POINT, half_swing=1.0))
        source = _source(result)
        assert source.method_used == HD_METHOD_5POINT
        assert source.dist["insufficient_signal"] is False
        assert source.dist["pout_mw"] < 1.0
        html = format_source_results(source, 2.0,
                                     ug2_filter=UG2_SCAN)
        assert "THD=" in html
        assert amp_t("amp.insufficient_signal") not in html
        # the dissipation under signal is computed for it too
        assert source.pa_avg is not None


class TestTheOptimizerKeepsSmallStages:
    """A point is dropped for a signal negligible against ITS stage."""

    CROSSINGS = _on_a_line(0.05, 0.55, RL_KOHM)
    # the target that weighs distortion against the logarithm of power
    BALANCED = "balanced"

    @staticmethod
    def _dist(pout_mw: float, ua_0: float, ia_0: float) -> Dict:
        return figures(pout_mw=pout_mw, ua_0=ua_0, ia_0=ia_0, thd=1.0,
                       hd2=0.8, hd3=0.6, half_swing=1.0)

    def _point(self, pout_mw: float, ua_0: float,
               ia_0: float) -> Optional[OptPoint]:
        return optimizer_point._build_opt_point(
            self._dist(pout_mw, ua_0, ia_0),
            optimizer_point.StageSetting(UB, UG2_SCAN, -2.0, RL_KOHM, NO_COUPLING),
            ResistiveLoadLine(UB, RL_KOHM), OptimizerConstraints(pa_max_w=NO_PA_LIMIT_W),
            HD_METHOD_5POINT, max_swing=optimizer_point._reach_of(self.CROSSINGS, -2.0))

    def test_a_voltage_amplifier_is_a_point(self) -> None:
        point = self._point(0.3, 112.0, 0.55)
        assert point is not None and point.pout_mw == 0.3
        # the same third of a milliwatt out of an output tube is not
        assert self._point(0.3, 250.0, 48.0) is None

    @pytest.mark.parametrize("share, kept", [(1.05, True), (0.95, False)])
    def test_both_sides_of_the_share(self, share: float, kept: bool) -> None:
        ua_0, ia_0 = 250.0, 48.0
        pout = share * MIN_SIGNAL_POWER_SHARE * ua_0 * ia_0
        assert (self._point(pout, ua_0, ia_0) is not None) is kept

    @pytest.mark.parametrize("share, kept", [(1.05, True), (0.95, False)])
    def test_a_pair_by_the_same_share(
        self, share: float, kept: bool,
    ) -> None:
        rest = 30.0
        pout = share * MIN_SIGNAL_POWER_SHARE * UB * rest
        point = optimizer_point._build_pair_point(
            figures_of_a_pair(
                pout_mw=pout, ia_0=0.0, iq_per_tube=rest, thd=1.0, hd2=0.1, hd3=0.9,
                half_swing=1.0),
            optimizer_point.StageSetting(UB, UG2_SCAN, -2.0, 8.0, NO_COUPLING),
            PushPullLoadLine(UB, ra_aa=8.0),
            OptimizerConstraints(pa_max_w=NO_PA_LIMIT_W, circuit=CIRCUIT_PP))
        assert (point is not None) is kept

    def test_the_balance_tells_fractions_of_a_milliwatt_apart(self) -> None:
        constraints = OptimizerConstraints(target=self.BALANCED)
        weak, strong = (self._point(power, 112.0, 0.55)
                        for power in (0.1, 0.5))
        gap = optimizer_point._score(weak, constraints) - optimizer_point._score(
            strong, constraints)
        assert gap == pytest.approx(
            constraints.balanced_weight * math.log10(5.0))
        strong.pout_mw = 0.0
        assert math.isfinite(optimizer_point._score(strong, constraints))
        assert optimizer_point.POUT_LOG_FLOOR_MW < 1e-3 * 0.1
