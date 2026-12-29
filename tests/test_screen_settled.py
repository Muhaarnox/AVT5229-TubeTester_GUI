"""A bypassed screen resistor under a signal that lasts.

The capacitor across the resistor holds a voltage, and there are two of
them. While a signal has only begun it is the drop of the REST current:
the numbers of the analysis. Once the signal has lasted, it is the drop
of the screen current averaged over the cycle — in class AB a larger
one, so the screen stands lower and the stage gives less. The analysis
shows that second state next to the first.

The settled drop is the root of

    drop - Rg2 * mean_screen_current(screen held at feed - drop) = 0

Here it is found by brute force from the circuit alone — the tube
model, the load, a bracketed root search of scipy — and the code under
test has to land on it.
"""

from __future__ import annotations

import logging
import math
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pytest
from scipy.optimize import brentq

from lm19 import amp_figures, amp_stage, amp_summaries, ltspice_verify
from lm19.amp_engine import (
    SETTLED_SWEEP_STEPS,
    WARN_DFT_NEWTON_NOT_CONVERGED,
    WARN_SCREEN_OUTSIDE_MEASURED,
    AmplifierEngine,
    AmpParams,
    AnalysisResult,
    SourceResult,
)
from lm19.amplifier import (
    CoupledStageModel,
    StageCoupling,
    build_stage_load_line,
    compute_distortion_dft,
    compute_distortion_dft_pp,
    settle_held_screen,
    stage_holding_drop,
    stage_params,
    sweep_amplitude,
    sweep_pp_amplitude_model,
    sweeps,
    wrap_model_for_stage,
)
from lm19.amplifier.constants import (
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    HD_METHOD_5POINT,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_DFT,
    HD_METHOD_DFT_PP,
)
from lm19.constants import SOURCE_MEASUREMENTS
from lm19.ltspice_raw import LTSPICE_EXE
from lm19.ltspice_verify import LtspiceVerifyError, build_verify_netlist
from lm19.spice_export import export_spice_from_model
from tests._coupling_stubs import LinearValve

# ── the stages ──
TUBE = "EL84"
UB = 300.0
US = 290.0                  # what feeds the screen resistor
UG2_SCAN = 250.0
NO_PA_LIMIT_W = 1000.0
OHM_PER_KOHM = 1000.0
# (circuit, loads, bias, half-swing, screen resistor kOhm)
Stage = Tuple[str, Dict[str, float], float, float, float]
SE_STAGE: Stage = (CIRCUIT_SE, {"ra": 3.0}, -8.0, 4.0, 22.0)
XFMR_STAGE: Stage = (
    CIRCUIT_SE_XFMR, {"ra": 5.2, "ra_dc": 0.07}, -8.0, 5.0, 22.0)
PAIR_A_STAGE: Stage = (
    CIRCUIT_PP, {"pp_raa": 8.0, "pp_ra_dc": 0.1}, -7.0, 4.0, 22.0)
PAIR_AB_STAGE: Stage = (
    CIRCUIT_PP, {"pp_raa": 8.0, "pp_ra_dc": 0.1}, -11.0, 9.0, 22.0)
STAGES = (SE_STAGE, XFMR_STAGE, PAIR_A_STAGE, PAIR_AB_STAGE)
STAGE_IDS = ["se", "se_transformer", "pair_class_a", "pair_class_ab"]
# The summary walks the swing on a few tens of points and averages the
# cycle over a few tens of phases; the brute force below takes hundreds.
# They agree on the held drop (tens of volts) to within this.
DROP_V = 0.15
PHASES = 240


def _params(stage: Stage, **overrides: object) -> AmpParams:
    circuit, loads, bias, swing, resistor = stage
    fields: Dict[str, object] = dict(
        circuit=circuit, ub=UB, ug1_bias=bias, half_swing=swing,
        ug2_filter=UG2_SCAN, hd_method=HD_METHOD_DFT, series_id=0,
        sources=[SOURCE_MEASUREMENTS], pa_max=NO_PA_LIMIT_W,
        screen_resistor=resistor, screen_supply=US, screen_bypass=True,
        amp_steps=6, ra_steps=2, ra_min_factor=0.9, ra_max_factor=1.1,
        **loads)
    fields.update(overrides)
    return AmpParams(**fields)


def _engine(el84) -> AmplifierEngine:
    model, points = el84
    engine = AmplifierEngine()
    engine.set_data(points, series_labels={}, srk=None, is_triode=False,
                    series_models={0: model})
    return engine


@pytest.fixture(scope="module")
def analysed(el84) -> Callable[..., AnalysisResult]:
    """The analysis of a stage, made once for all the tests that only read
    it: it takes a second, and most of them read the same four."""
    done: List[Tuple[AmpParams, AnalysisResult]] = []

    def analysis(stage: Stage, **overrides: object) -> AnalysisResult:
        params = _params(stage, **overrides)
        for asked, result in done:
            if asked == params:
                return result
        done.append((params, _engine(el84).analyze(params)))
        return done[-1][1]

    return analysis


def _source(result: object) -> SourceResult:
    return result.per_source[SOURCE_MEASUREMENTS]


def _dist(result: object) -> Dict:
    dist = (result.pp_dist if result.circuit == CIRCUIT_PP
            else _source(result).dist)
    assert dist is not None
    return dist


# ── the circuit, by brute force ──

def _rest_and_walk(
    tube: object, stage: Stage, screen: float,
) -> Callable[[float], float]:
    """Screen current (mA) of one tube of ``stage`` at a drive offset
    from the bias, the screen held at ``screen`` volts: the circuit
    equation of the stage solved for that one drive."""
    circuit, loads, bias, _swing, _resistor = stage

    def at_rest(dc_kohm: float) -> float:
        return brentq(lambda ua: tube.ia(ua, bias, screen)
                      - (UB - ua) / dc_kohm, 1.0, UB)

    if circuit == CIRCUIT_SE:
        load = loads["ra"]

        def anode(drive: float) -> float:
            return brentq(lambda ua: tube.ia(ua, bias + drive, screen)
                          - (UB - ua) / load, 0.0, UB)

        return lambda drive: tube.ig2(anode(drive), bias + drive, screen)
    if circuit == CIRCUIT_SE_XFMR:
        ua_rest = at_rest(loads["ra_dc"])
        ia_rest = tube.ia(ua_rest, bias, screen)
        load = loads["ra"]

        def anode(drive: float) -> float:
            # the AC line through the rest point
            return brentq(
                lambda ua: tube.ia(ua, bias + drive, screen)
                - (ia_rest - (ua - ua_rest) / load), 0.0, 3.0 * UB)

        return lambda drive: tube.ig2(anode(drive), bias + drive, screen)
    ua_rest = at_rest(loads["pp_ra_dc"])
    load = loads["pp_raa"] / 4.0

    def half_primary(drive: float) -> float:
        # both anodes follow the voltage across half the primary
        return brentq(
            lambda v: load * (
                tube.ia(max(ua_rest - v, 0.0), bias + drive, screen)
                - tube.ia(ua_rest + v, bias - drive, screen)) - v,
            -ua_rest, ua_rest)

    return lambda drive: tube.ig2(
        max(ua_rest - half_primary(drive), 0.0), bias + drive, screen)


def _mean_screen_current(tube: object, stage: Stage, screen: float) -> float:
    swing = stage[3]
    current = _rest_and_walk(tube, stage, screen)
    phase = (np.arange(PHASES) + 0.5) * np.pi / PHASES
    return float(np.mean([max(current(swing * math.cos(p)), 0.0)
                          for p in phase]))


def _rest_drop(tube: object, stage: Stage) -> float:
    """Volts the resistor drops at rest: the screen follows its current
    there, capacitor or not."""
    circuit, loads, bias, _swing, resistor = stage
    dc_kohm = loads.get("ra_dc", loads.get("pp_ra_dc", loads.get("ra")))

    def screen_at(ua: float) -> float:
        return brentq(
            lambda s: s - US + resistor * tube.ig2(ua, bias, s), 0.0, US)

    ua = brentq(lambda ua: tube.ia(ua, bias, screen_at(ua))
                - (UB - ua) / dc_kohm, 1.0, UB)
    return US - screen_at(ua)


def _settled_drop(tube: object, stage: Stage) -> float:
    resistor = stage[4]
    return brentq(
        lambda drop: drop - resistor * _mean_screen_current(
            tube, stage, US - drop), 0.0, US, xtol=1e-4)


# ── a stage that holds a given drop ──

class TestHoldingADrop:

    S, RI, SCREEN_MU, SIGMA = 4.0, 40.0, 10.0, 0.2
    RESISTOR, TAP, CATHODE = 3.3, 0.3, 0.1

    def _following(self) -> CoupledStageModel:
        valve = LinearValve(self.S, self.RI, self.SCREEN_MU, sigma=self.SIGMA)
        stage = wrap_model_for_stage(
            valve, StageCoupling(screen_tap=self.TAP,
                                 cathode_winding=self.CATHODE,
                                 screen_resistor=self.RESISTOR),
            ub=UB, ug2_supply=US)
        assert isinstance(stage, CoupledStageModel)
        assert stage.screen_follows_current
        return stage

    def test_it_holds_what_it_is_given(self) -> None:
        following = self._following()
        held = stage_holding_drop(following, 12.5)
        assert held.screen_drop == 12.5
        assert held.screen_bypassed and not held.screen_follows_current
        # the screen stands that far below what feeds it, at any anode
        ua = np.array([120.0, 250.0, 310.0])
        assert held.screen_voltage(ua) == pytest.approx(
            following.screen_feed_voltage(ua) - 12.5)
        assert np.ptp(following.screen_feed_voltage(ua)) > 10.0

    def test_everything_else_stays(self) -> None:
        following = self._following()
        held = stage_holding_drop(following, 12.5)
        assert held.base_model is following.base_model
        assert (held.ub, held.ug2_supply, held.beta, held.kappa,
                held.screen_resistor) == (
            following.ub, following.ug2_supply, following.beta,
            following.kappa, following.screen_resistor)
        assert following.beta > 0.0 and following.kappa > 0.0

    def test_a_held_stage_takes_another_drop(self) -> None:
        once = stage_holding_drop(self._following(), 12.5)
        twice = stage_holding_drop(once, 20.0)
        assert (once.screen_drop, twice.screen_drop) == (12.5, 20.0)
        assert twice.screen_voltage(250.0) == pytest.approx(
            once.screen_voltage(250.0) - 7.5)


# ── the root search ──

class TestSettling:
    """A mean screen current that falls in a straight line as the
    screen sags, ``mean = M0 - slope * (drop - HELD)``: the settled drop
    has a closed form, whatever the loop gain ``resistor * slope``."""

    RESISTOR = 22.0
    HELD = 26.0             # volts the capacitor holds at rest
    RISEN = 2.3             # mA: mean current with the rest drop held
    FALLEN = 0.9            # mA: a mean current below that of rest

    def _stage(self) -> CoupledStageModel:
        valve = LinearValve(4.0, 40.0, 10.0, sigma=0.2)
        following = wrap_model_for_stage(
            valve, StageCoupling(screen_resistor=self.RESISTOR),
            ub=UB, ug2_supply=US)
        return stage_holding_drop(following, self.HELD)

    def _mean(self, mean_held: float, slope: float,
              walks: Optional[List[float]] = None,
              ) -> Callable[[CoupledStageModel], Optional[float]]:
        def mean(stage: CoupledStageModel) -> Optional[float]:
            if walks is not None:
                walks.append(stage.screen_drop)
            return mean_held - slope * (stage.screen_drop - self.HELD)
        return mean

    def _root(self, mean_held: float, slope: float) -> float:
        return (self.RESISTOR * (mean_held + slope * self.HELD)
                / (1.0 + self.RESISTOR * slope))

    @pytest.mark.parametrize("mean_held", [RISEN, FALLEN])
    @pytest.mark.parametrize("loop_gain", [0.0, 0.2, 0.9, 3.0, 25.0])
    def test_it_lands_on_the_root(
        self, mean_held: float, loop_gain: float,
    ) -> None:
        slope = loop_gain / self.RESISTOR
        settled = settle_held_screen(
            self._stage(), self._mean(mean_held, slope))
        assert settled is not None
        root = self._root(mean_held, slope)
        assert settled.screen_drop == pytest.approx(root, abs=2e-3)
        # the two cases settle on either side of the rest drop
        assert (root > self.HELD) == (mean_held == self.RISEN)
        assert abs(root - self.HELD) > 0.2

    @pytest.mark.parametrize("loop_gain", [3.0, 25.0])
    def test_where_stepping_from_drop_to_drop_runs_away(
        self, loop_gain: float,
    ) -> None:
        """The reason for a search inside a bracket."""
        slope = loop_gain / self.RESISTOR
        mean = self._mean(self.RISEN, slope)
        drop = self.HELD
        for _ in range(12):
            drop = self.RESISTOR * mean(stage_holding_drop(self._stage(),
                                                           drop))
        assert abs(drop - self._root(self.RISEN, slope)) > 100.0

    def test_a_few_walks_are_enough(self) -> None:
        walks: List[float] = []
        settle_held_screen(self._stage(), self._mean(
            self.RISEN, 3.0 / self.RESISTOR, walks))
        # the two ends of the bracket and the chord between them
        assert walks[0] == self.HELD
        assert 3 <= len(walks) <= 5

    def test_a_stage_already_settled_is_handed_back(self) -> None:
        stage = self._stage()
        walks: List[float] = []
        mean = self._mean(self.HELD / self.RESISTOR, 0.01, walks)
        assert settle_held_screen(stage, mean) is stage
        assert walks == [self.HELD]

    @pytest.mark.parametrize("failing_walk", [1, 2, 3])
    def test_a_walk_that_fails_fails_the_search(
        self, failing_walk: int,
    ) -> None:
        calls: List[float] = []
        good = self._mean(self.RISEN, 3.0 / self.RESISTOR, calls)

        def mean(stage: CoupledStageModel) -> Optional[float]:
            value = good(stage)
            return None if len(calls) == failing_walk else value

        assert settle_held_screen(self._stage(), mean) is None
        assert len(calls) == failing_walk

    def test_a_current_that_rises_as_the_screen_sags_has_no_bracket(
        self,
    ) -> None:
        """Not a screen: the far end of the bracket has the same sign."""
        rising = self._mean(self.RISEN, -2.0 / self.RESISTOR)
        assert settle_held_screen(self._stage(), rising) is None

    def test_a_current_that_jumps_is_settled_at_the_jump(self) -> None:
        jump = self.HELD + 9.0

        def mean(stage: CoupledStageModel) -> float:
            return 2.2 if stage.screen_drop < jump else 1.0

        settled = settle_held_screen(self._stage(), mean)
        assert settled is not None
        assert settled.screen_drop == pytest.approx(jump, abs=2e-3)

    def test_what_is_handed_back_is_the_stage_holding_that_drop(self) -> None:
        stage = self._stage()
        settled = settle_held_screen(
            stage, self._mean(self.RISEN, 0.5 / self.RESISTOR))
        assert settled is not stage and settled.screen_bypassed
        assert settled.base_model is stage.base_model
        assert settled.screen_resistor == self.RESISTOR
        assert stage.screen_drop == self.HELD      # the stage is not touched

    def test_a_search_that_does_not_close_is_no_answer(
        self, monkeypatch,
    ) -> None:
        monkeypatch.setattr(stage_params, "_SETTLE_MAX_ITER", 1)
        monkeypatch.setattr(stage_params, "_SETTLE_TOLERANCE_V", 1e-12)

        def curved(stage: CoupledStageModel) -> float:
            return self.RISEN / (1.0 + 0.05 * (stage.screen_drop - self.HELD))

        assert settle_held_screen(self._stage(), curved) is None


# ── the summary of the screen feed ──

class TestSettledSummary:

    @pytest.mark.parametrize("stage", STAGES, ids=STAGE_IDS)
    def test_the_drop_the_capacitor_settles_on(
        self, el84, analysed, stage,
    ) -> None:
        tube = el84[0]
        feed = _source(analysed(stage)).screen_feed
        rest = _rest_drop(tube, stage)
        settled = _settled_drop(tube, stage)
        assert feed["drop_rest_v"] == pytest.approx(rest, abs=0.02)
        assert feed["drop_rest_v"] + feed["sag_v"] == pytest.approx(
            settled, abs=DROP_V)
        # the screen current of the settled stage is the one its
        # resistor carries
        assert settled == pytest.approx(stage[4] * _mean_screen_current(
            tube, stage, US - settled), abs=1e-3)

    @pytest.mark.parametrize("stage", STAGES, ids=STAGE_IDS)
    def test_what_goes_with_it(self, analysed, stage) -> None:
        resistor = stage[4]
        feed = _source(analysed(stage)).screen_feed
        drop = feed["drop_rest_v"] + feed["sag_v"]
        assert feed["settled_screen_v"] == pytest.approx(
            feed["screen_rest_v"] - feed["sag_v"])
        assert feed["settled_screen_v"] == pytest.approx(US - drop, abs=0.02)
        assert feed["settled_ig2_mean_ma"] == pytest.approx(drop / resistor)
        # the capacitor takes the alternating part of the current
        assert feed["resistor_signal_mw"] == pytest.approx(
            resistor * (drop / resistor) ** 2)
        assert feed["resistor_signal_mw"] > feed["resistor_rest_mw"]
        assert "settled_unsolved" not in feed

    def test_the_stages_sag_by_volts_to_tens_of_volts(self, analysed) -> None:
        sags = [_source(analysed(stage)).screen_feed["sag_v"]
                for stage in STAGES]
        assert all(sag > 1.0 for sag in sags)
        # a pair in class AB draws far more under signal than at rest
        assert sags[-1] > 10.0 > max(sags[:-1])

    def test_the_first_order_figure_overstates_it(self, analysed) -> None:
        """The drop of the current that has risen with the screen still
        at rest: the screen current falls as the screen sags."""
        feed = _source(analysed(PAIR_AB_STAGE)).screen_feed
        first_order = PAIR_AB_STAGE[4] * (
            feed["ig2_mean_ma"] - feed["ig2_rest_ma"])
        assert feed["sag_v"] < 0.8 * first_order

    @pytest.mark.parametrize("stage", STAGES, ids=STAGE_IDS)
    def test_the_numbers_of_the_settled_stage(
        self, el84, analysed, stage,
    ) -> None:
        """The distortion of the stage that holds the settled drop, by
        the method the numbers of the panel came from."""
        circuit, loads, bias, swing, resistor = stage
        engine = _engine(el84)
        params = _params(stage)
        result = analysed(stage)
        feed = _source(result).screen_feed
        line = engine._make_load_line(params)
        model = engine.stage_model(params, el84[0], UG2_SCAN)
        settled = stage_holding_drop(
            model, feed["drop_rest_v"] + feed["sag_v"])
        if circuit == CIRCUIT_PP:
            by_hand = compute_distortion_dft_pp(
                settled, line, bias, half_swing=swing, ug2=UG2_SCAN)
        else:
            by_hand = compute_distortion_dft(
                settled, line, ug1_bias=bias, half_swing=swing,
                ug2=UG2_SCAN, ub=UB)
        assert feed["settled_thd"] == pytest.approx(by_hand["thd"], rel=1e-6)
        assert feed["settled_pout_mw"] == pytest.approx(
            by_hand["pout_mw"], rel=1e-6)
        # labelled the way the panel labels its own numbers
        assert feed["settled_method"] == by_hand["method"]
        assert feed["settled_method"] == _dist(result)["method"]
        # not the numbers of the panel
        assert feed["settled_pout_mw"] < 0.999 * _dist(result)["pout_mw"]

    def test_class_ab_loses_a_tenth_of_its_power(self, analysed) -> None:
        result = analysed(PAIR_AB_STAGE)
        feed = _source(result).screen_feed
        panel = _dist(result)
        assert feed["settled_pout_mw"] < 0.9 * panel["pout_mw"]
        assert 0.0 < feed["settled_thd"] < 70.0
        assert feed["settled_thd"] != pytest.approx(panel["thd"], rel=0.05)

    @pytest.mark.parametrize("method", [HD_METHOD_DFT, HD_METHOD_CHEBYSHEV])
    def test_the_method_of_the_panel_computes_them(
        self, analysed, method: str,
    ) -> None:
        """... and they carry the label the panel prints for its own
        numbers: a pair names the variant of the method it ran."""
        result = analysed(PAIR_AB_STAGE, hd_method=method)
        source = _source(result)
        assert source.method_used == method
        label = _dist(result)["method"]
        assert label != method
        assert source.screen_feed["settled_method"] == label
        assert source.screen_feed["settled_thd"] > 0.0

    def test_the_warning_names_where_the_screen_settles(
        self, analysed,
    ) -> None:
        """Held by its capacitor the screen has two voltages — at rest
        and under a sustained signal — and both lie off the one level
        the tube was measured at."""
        source = _source(analysed(PAIR_AB_STAGE))
        feed = source.screen_feed
        warning = next(w for w in source.warnings
                       if w["code"] == WARN_SCREEN_OUTSIDE_MEASURED)
        assert feed["screen_rest_v"] - feed["settled_screen_v"] > 10.0
        assert warning["screen"] == (
            f"{feed['settled_screen_v']:.0f}…"
            f"{feed['screen_rest_v']:.0f}")
        assert warning["measured"] == f"{UG2_SCAN:.0f}"

    @pytest.mark.parametrize("method", [
        HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV, HD_METHOD_DFT])
    @pytest.mark.parametrize("stage", [SE_STAGE, XFMR_STAGE],
                             ids=[CIRCUIT_SE, "se_transformer"])
    def test_a_single_ended_stage_by_every_method(
        self, analysed, stage, method: str,
    ) -> None:
        """The methods that read the crossings get those of the
        SETTLED stage: its numbers are not those of the panel."""
        result = analysed(stage, hd_method=method)
        source = _source(result)
        feed = source.screen_feed
        assert source.method_used == method
        assert feed["settled_method"] == method
        assert feed["settled_pout_mw"] < 0.995 * source.dist["pout_mw"]
        assert 0.0 < feed["settled_thd"] < 70.0

    def test_numbers_off_the_measured_curves_have_no_settled_twin(
        self, analysed,
    ) -> None:
        """Five ordinates of a pair are read off its measured curves,
        which know nothing of the resistor: there is nothing to settle
        them with. Where the screen settles is still said."""
        result = analysed(PAIR_AB_STAGE, hd_method=HD_METHOD_5POINT)
        feed = _source(result).screen_feed
        # the swing is the one the five ordinates could take
        assert feed["half_swing"] == _dist(result)["half_swing"]
        assert feed["sag_v"] > 1.0
        assert "settled_thd" not in feed and "settled_method" not in feed

    @pytest.mark.parametrize("stage", STAGES, ids=STAGE_IDS)
    def test_a_screen_that_follows_its_current_has_one_state(
        self, analysed, stage,
    ) -> None:
        feed = _source(analysed(stage, screen_bypass=False)).screen_feed
        assert not [key for key in feed if key.startswith("settled")]
        assert "sag_v" not in feed

    def test_the_state_is_that_of_the_swing_analysed(
        self, el84, monkeypatch,
    ) -> None:
        """Left unset, the swing is the one the method took: the screen
        settles under THAT signal."""
        asked: List[float] = []
        real = amp_stage.Stage.settled_model

        def settled_model(stage, half_swing):
            asked.append(half_swing)
            return real(stage, half_swing)

        monkeypatch.setattr(amp_stage.Stage, "settled_model", settled_model)
        result = _engine(el84).analyze(_params(PAIR_A_STAGE, half_swing=None))
        taken = _dist(result)["half_swing"]
        assert taken > 1.0 and taken != PAIR_A_STAGE[3]
        assert _source(result).screen_feed["half_swing"] == taken
        # the sweep asks first, swing by swing; the summary asks last
        assert asked[-1] == taken and asked[0] < taken

    def test_a_state_that_is_not_found_is_said(
        self, el84, monkeypatch, caplog,
    ) -> None:
        monkeypatch.setattr(amp_stage, "settle_held_screen",
                            lambda stage, mean: None)
        with caplog.at_level(logging.WARNING, logger=amp_summaries.__name__):
            result = _engine(el84).analyze(_params(PAIR_AB_STAGE))
        feed = _source(result).screen_feed
        assert feed["settled_unsolved"] is True
        assert not [key for key in feed
                    if key.startswith("settled") and key != "settled_unsolved"]
        assert "sag_v" not in feed and "resistor_signal_mw" not in feed
        # what does not depend on it stays
        assert feed["screen_min_v"] == pytest.approx(feed["screen_rest_v"])
        assert any("settles" in record.message for record in caplog.records)
        assert _source(result).sweep_amp_settled == []


class TestOpenSamplesOfTheSettledSolveAreSaid:
    """The settled numbers come from a solve of their own. Samples it
    could not close reach the warnings of the panel like those of the
    panel's own numbers — once."""

    @staticmethod
    def _routing(open_samples: int):
        def routed(*args, **kwargs):
            return amp_figures.Figures(
                {"thd": 5.0, "pout_mw": 9000.0, "half_swing": 9.0,
                 "n_not_converged": open_samples, "n_samples": 1024},
                None, HD_METHOD_DFT)
        return routed

    def _warned(self, el84, monkeypatch, open_samples: int,
                already: bool = False) -> List[Dict]:
        real = amp_figures.figures_of_a_pair
        calls: List[int] = []

        def routed(stage, swing, told):
            calls.append(1)
            if len(calls) == 1:
                # the numbers of the panel
                figures = real(stage, swing, told)
                if already:
                    figures.dist["n_not_converged"] = 7
                return figures
            return self._routing(open_samples)()

        monkeypatch.setattr(amp_figures, "figures_of_a_pair", routed)
        result = _engine(el84).analyze(_params(PAIR_AB_STAGE))
        assert len(calls) == 2
        feed = _source(result).screen_feed
        assert feed["settled_open_samples"] == open_samples
        assert feed["settled_samples"] == 1024
        return [w for w in _source(result).warnings
                if w["code"] == WARN_DFT_NEWTON_NOT_CONVERGED]

    def test_they_are_said(self, el84, monkeypatch) -> None:
        warned = self._warned(el84, monkeypatch, 3)
        assert warned == [{"code": WARN_DFT_NEWTON_NOT_CONVERGED, "n": 3,
                           "n_samples": 1024}]

    def test_a_closed_solve_says_nothing(self, el84, monkeypatch) -> None:
        assert self._warned(el84, monkeypatch, 0) == []

    def test_said_once_when_the_panel_says_it_too(
        self, el84, monkeypatch,
    ) -> None:
        warned = self._warned(el84, monkeypatch, 3, already=True)
        assert len(warned) == 1 and warned[0]["n"] == 7

    def test_the_real_solves_close(self, analysed) -> None:
        for stage in STAGES:
            source = _source(analysed(stage))
            assert source.screen_feed["settled_open_samples"] == 0
            assert not [w for w in source.warnings
                        if w["code"] == WARN_DFT_NEWTON_NOT_CONVERGED]


class TestEngineSettlesTheStageItAnalysed:

    @pytest.mark.parametrize("stage", STAGES, ids=STAGE_IDS)
    def test_the_stage_model_and_its_own_walk(
        self, el84, stage, monkeypatch,
    ) -> None:
        circuit, _loads, bias, swing, resistor = stage
        seen: List[Tuple[CoupledStageModel, Optional[float]]] = []
        real = amp_stage.settle_held_screen

        def settle(model, mean_screen_current):
            seen.append((model, mean_screen_current(model)))
            return real(model, mean_screen_current)

        monkeypatch.setattr(amp_stage, "settle_held_screen", settle)
        result = _engine(el84).analyze(_params(stage))
        feed = _source(result).screen_feed
        # once for the numbers of the panel, once per swing of the sweep
        assert len(seen) == 1 + SETTLED_SWEEP_STEPS
        model = seen[0][0]
        assert all(other is model for other, _mean in seen)
        assert isinstance(model, CoupledStageModel) and model.screen_bypassed
        assert model.screen_resistor == resistor
        assert model.ug2_supply == US
        assert model.screen_drop == pytest.approx(feed["drop_rest_v"])
        # one of the walks it is given is that of the swing of the
        # panel, the others those of the sweep: all different
        means = [mean for _model, mean in seen]
        assert sum(mean == pytest.approx(feed["ig2_mean_ma"])
                   for mean in means) >= 1
        assert max(means) - min(means) > 0.02

    def test_no_capacitor_nothing_to_settle(self, el84, monkeypatch) -> None:
        monkeypatch.setattr(
            amp_stage, "settle_held_screen",
            lambda *args: pytest.fail("nothing holds a drop here"))
        for overrides in ({"screen_bypass": False},
                          {"screen_resistor": None}):
            result = _engine(el84).analyze(
                _params(PAIR_AB_STAGE, **overrides))
            assert _source(result).sweep_amp_settled == []


# ── the amplitude sweep of the settled stage ──

class TestSettledSweep:

    @pytest.mark.parametrize("stage", STAGES, ids=STAGE_IDS)
    def test_it_shares_the_axis_of_the_sweep_at_rest(
        self, analysed, stage,
    ) -> None:
        source = _source(analysed(stage))
        rest, settled = source.sweep_amp, source.sweep_amp_settled
        assert len(settled) == SETTLED_SWEEP_STEPS
        assert len(rest) == 6
        for row in (0, -1):
            assert settled[row]["half_swing"] == pytest.approx(
                rest[row]["half_swing"])
        assert settled[-1]["half_swing"] > 3.0 * settled[0]["half_swing"]

    @pytest.mark.parametrize("stage", STAGES, ids=STAGE_IDS)
    def test_a_small_signal_leaves_the_screen_where_it_rests(
        self, analysed, stage,
    ) -> None:
        source = _source(analysed(stage))
        rest, settled = source.sweep_amp[0], source.sweep_amp_settled[0]
        assert settled["pout_mw"] == pytest.approx(rest["pout_mw"], rel=5e-3)
        assert settled["thd"] == pytest.approx(rest["thd"], rel=0.02)

    def test_a_large_one_does_not(self, analysed) -> None:
        source = _source(analysed(PAIR_AB_STAGE))
        rest, settled = source.sweep_amp[-1], source.sweep_amp_settled[-1]
        assert settled["pout_mw"] < 0.93 * rest["pout_mw"]

    def test_the_pair_is_swept_to_the_swing_it_works_at(self, analysed) -> None:
        """Class AB: one tube is cut off for half the cycle long before
        the swing the stage works at; the sweep does not stop there."""
        source = _source(analysed(PAIR_AB_STAGE))
        assert source.headroom["swing_pos"] > PAIR_AB_STAGE[3]
        assert source.headroom["max_swing"] < PAIR_AB_STAGE[3]
        for rows in (source.sweep_amp, source.sweep_amp_settled):
            assert rows[-1]["half_swing"] == pytest.approx(
                source.headroom["swing_pos"])

    @pytest.mark.parametrize("stage", [SE_STAGE, PAIR_AB_STAGE],
                             ids=[CIRCUIT_SE, "pair_class_ab"])
    def test_every_row_is_the_stage_settled_under_that_swing(
        self, el84, analysed, stage,
    ) -> None:
        circuit, _loads, bias, _swing, _resistor = stage
        engine = _engine(el84)
        params = _params(stage)
        source = _source(analysed(stage))
        line = engine._make_load_line(params)
        at_rest = engine._stage(SOURCE_MEASUREMENTS, params, el84[1], line)
        for row in (source.sweep_amp_settled[4], source.sweep_amp_settled[-1]):
            swing = row["half_swing"]
            settled = at_rest.settled_model(swing)
            assert settled.screen_drop > at_rest.model.screen_drop
            if circuit == CIRCUIT_PP:
                by_hand = compute_distortion_dft_pp(
                    settled, line, bias, half_swing=swing, ug2=UG2_SCAN)
            else:
                by_hand = compute_distortion_dft(
                    settled, line, ug1_bias=bias, half_swing=swing,
                    ug2=UG2_SCAN)
            assert row["thd"] == pytest.approx(by_hand["thd"], rel=1e-6)
            assert row["pout_mw"] == pytest.approx(
                by_hand["pout_mw"], rel=1e-6)

    def test_a_pair_read_off_its_curves_has_no_settled_sweep(
        self, analysed,
    ) -> None:
        source = _source(analysed(PAIR_AB_STAGE, hd_method=HD_METHOD_5POINT))
        assert source.sweep_amp and source.sweep_amp_settled == []


class TestTheSweepsTakeAStatePerSwing:
    """``settle`` of the two sweep functions: a model for every swing."""

    def _pieces(self, el84, stage: Stage):
        engine = _engine(el84)
        params = _params(stage)
        line = engine._make_load_line(params)
        model = engine.stage_model(params, el84[0], UG2_SCAN)
        return engine, params, line, model

    def test_single_ended_rows_come_from_the_settled_stage(
        self, el84, monkeypatch,
    ) -> None:
        engine, params, line, model = self._pieces(el84, SE_STAGE)
        deeper = stage_holding_drop(model, model.screen_drop + 30.0)
        crossed: List[object] = []
        real = sweeps.find_stage_intersections

        def crossings(stage, *args, **kwargs):
            crossed.append(stage)
            return real(stage, *args, **kwargs)

        monkeypatch.setattr(sweeps, "find_stage_intersections", crossings)
        asked: List[float] = []

        def settle(half_swing: float) -> CoupledStageModel:
            asked.append(half_swing)
            return deeper

        common = dict(ug1_bias=SE_STAGE[2], ug2_filter=UG2_SCAN, steps=3,
                      model=model, model_ug2=UG2_SCAN,
                      hd_method=HD_METHOD_DFT)
        settled = sweep_amplitude(el84[1], line, settle=settle, **common)
        # the crossings of the stage itself give the range, those of
        # the settled stage every row
        assert crossed == [model, deeper, deeper, deeper]
        assert asked == [row["half_swing"] for row in settled]
        at_rest = sweep_amplitude(el84[1], line, **common)
        assert [row["half_swing"] for row in at_rest] == asked
        # thirty volts less on the screen is another stage
        assert settled[-1]["pout_mw"] < 0.95 * at_rest[-1]["pout_mw"]
        by_hand = sweep_amplitude(el84[1], line, **dict(common, model=deeper))
        # ... the one the deeper drop makes, over the swings of the stage
        assert settled[0]["pout_mw"] == pytest.approx(
            by_hand[0]["pout_mw"], rel=1e-6)

    def test_a_swing_without_a_state_is_left_out(self, el84) -> None:
        engine, params, line, model = self._pieces(el84, SE_STAGE)
        calls: List[float] = []

        def settle(half_swing: float) -> Optional[CoupledStageModel]:
            calls.append(half_swing)
            return None if len(calls) == 2 else model

        rows = sweep_amplitude(
            el84[1], line, ug1_bias=SE_STAGE[2], ug2_filter=UG2_SCAN,
            steps=4, model=model, model_ug2=UG2_SCAN,
            hd_method=HD_METHOD_DFT, settle=settle)
        assert len(calls) == 4 and len(rows) == 3
        assert calls[1] not in [row["half_swing"] for row in rows]

    def test_the_curves_have_nothing_to_settle(self, el84) -> None:
        engine, params, line, _model = self._pieces(el84, SE_STAGE)
        plain = build_stage_load_line(CIRCUIT_SE, UB, SE_STAGE[1]["ra"])
        common = dict(ug1_bias=SE_STAGE[2], ug2_filter=UG2_SCAN, steps=4)
        rows = sweep_amplitude(
            el84[1], plain,
            settle=lambda swing: pytest.fail("no model, no state"), **common)
        assert len(rows) >= 2
        assert rows == sweep_amplitude(el84[1], plain, **common)

    def test_pair_rows_come_from_the_settled_stage(
        self, el84, monkeypatch,
    ) -> None:
        engine, params, line, model = self._pieces(el84, PAIR_AB_STAGE)
        deeper = stage_holding_drop(model, model.screen_drop + 30.0)
        solved: List[object] = []
        real = sweeps.compute_distortion_dft_pp

        def solver(stage, *args, **kwargs):
            solved.append(stage)
            return real(stage, *args, **kwargs)

        monkeypatch.setattr(sweeps, "compute_distortion_dft_pp", solver)
        asked: List[float] = []

        def settle(half_swing: float) -> Optional[CoupledStageModel]:
            asked.append(half_swing)
            return None if len(asked) == 1 else deeper

        rows = sweep_pp_amplitude_model(
            model, line, PAIR_AB_STAGE[2], ug2=UG2_SCAN, max_swing=9.0,
            steps=3, hd_method=HD_METHOD_DFT_PP, settle=settle)
        assert len(asked) == 3 and solved == [deeper, deeper]
        assert [row["half_swing"] for row in rows] == asked[1:]
        at_rest = sweep_pp_amplitude_model(
            model, line, PAIR_AB_STAGE[2], ug2=UG2_SCAN, max_swing=9.0,
            steps=3, hd_method=HD_METHOD_DFT_PP)
        assert solved[2:] == [model] * 3
        assert rows[-1]["pout_mw"] < 0.9 * at_rest[-1]["pout_mw"]


# ── the settled run of the verification netlist ──

def _netlist(**overrides: object) -> str:
    fields: Dict[str, object] = dict(
        sub_path="model.sub", sub_name="EL84", pentode=True, ub=UB,
        ra_ohm=8000.0, bias_v=-11.0, amp_v=9.0, ug2_v=US,
        ra_dc_ohm=100.0, screen_resistor_ohm=22000.0, screen_bypass=True)
    fields.update(overrides)
    return build_verify_netlist(CIRCUIT_PP, **fields)


def _values(netlist: str, prefix: str) -> List[float]:
    return [float(line.split()[-1]) for line in netlist.splitlines()
            if line.startswith(prefix)]


class TestSettledRunOfTheNetlist:

    PERIOD_S = 1.0 / ltspice_verify.VERIFY_F0_HZ

    def test_the_capacitor_follows_the_mean_current(self) -> None:
        held = _values(_netlist(), "Cg2")
        settled = _values(_netlist(screen_settled=True), "Cg2")
        assert len(held) == len(settled) == 2
        # twenty signal periods against a hundred seconds
        assert settled == pytest.approx(
            [20.0 * self.PERIOD_S / 22000.0] * 2, rel=1e-5)
        assert all(h > 1000.0 * s for h, s in zip(held, settled))

    def test_the_run_waits_for_it(self) -> None:
        def tran(netlist: str) -> List[float]:
            line = [l for l in netlist.splitlines()
                    if l.startswith(".tran")][0]
            return [float(token) for token in line.split()[1:]]

        _zero, end, start, step = tran(_netlist(screen_settled=True))
        _zero, end_held, start_held, step_held = tran(_netlist())
        # ten time constants of twenty periods each
        assert start == pytest.approx(200.0 * self.PERIOD_S)
        assert end - start == pytest.approx(end_held - start_held)
        assert step == step_held and start > 10.0 * start_held

    def test_everything_else_is_the_same_circuit(self) -> None:
        def body(netlist: str) -> List[str]:
            return [line for line in netlist.splitlines()
                    if not line.startswith(("Cg2", ".tran"))]

        assert body(_netlist(screen_settled=True)) == body(_netlist())

    @pytest.mark.parametrize("overrides", [
        {"screen_bypass": False},
        {"screen_resistor_ohm": 0.0},
        {"two_tone": {"f1": 60.0, "a1": 4.0, "f2": 7000.0, "a2": 1.0}},
    ])
    def test_only_a_bypassed_resistor_settles(
        self, overrides: Dict[str, object],
    ) -> None:
        with pytest.raises(LtspiceVerifyError):
            _netlist(screen_settled=True, **overrides)

    def test_a_triode_has_no_screen_to_settle(self) -> None:
        with pytest.raises(LtspiceVerifyError):
            build_verify_netlist(
                CIRCUIT_PP, sub_path="model.sub", sub_name="T", pentode=False,
                ub=UB, ra_ohm=8000.0, bias_v=-8.0, amp_v=4.0,
                screen_resistor_ohm=22000.0, screen_bypass=True,
                screen_settled=True)


requires_ltspice = pytest.mark.skipif(
    not ltspice_verify.ltspice_available(),
    reason=f"LTspice not found at {LTSPICE_EXE}")


@pytest.mark.ltspice
@requires_ltspice
class TestSettledStateAgainstLTspice:
    """The circuit itself, run until its capacitor has settled."""

    # Measured: distortion within 0.6 %, power within 0.2 % (the
    # single-ended transformer stage, whose feed choke still carries
    # the rest current of the first cycles, is not among these).
    THD_REL = 0.02
    POWER_REL = 0.01

    @pytest.mark.parametrize("stage", [SE_STAGE, PAIR_A_STAGE, PAIR_AB_STAGE],
                             ids=[CIRCUIT_SE, "pair_class_a", "pair_class_ab"])
    def test_distortion_and_power(self, el84, tmp_path, stage) -> None:
        circuit, loads, bias, swing, resistor = stage
        model = el84[0]
        result = _engine(el84).analyze(_params(stage, screen_supply=UB))
        feed = _source(result).screen_feed
        panel = _dist(result)
        sub = tmp_path / "model.sub"
        export_spice_from_model(str(sub), model, tube_type=TUBE)
        load_ohm = OHM_PER_KOHM * loads.get("pp_raa", loads.get("ra"))
        cir = tmp_path / "settled.cir"
        cir.write_text(build_verify_netlist(
            circuit, sub_path=sub.name,
            sub_name=ltspice_verify.subckt_name_of(sub), pentode=True,
            ub=UB, ra_ohm=load_ohm, bias_v=bias, amp_v=swing, ug2_v=UB,
            ra_dc_ohm=OHM_PER_KOHM * loads.get("pp_ra_dc", 0.0),
            screen_resistor_ohm=OHM_PER_KOHM * resistor,
            screen_bypass=True, screen_settled=True), encoding="ascii")
        ltspice_verify._run_ltspice_batch(cir, exe=LTSPICE_EXE, stop=None)
        four = ltspice_verify.parse_four_table(
            ltspice_verify.read_ltspice_log(cir.with_suffix(".log")))
        ltspice_verify._cleanup_raw(cir)
        engine = _engine(el84)
        params = _params(stage, screen_supply=UB)
        line = engine._make_load_line(params)
        stage_model = engine.stage_model(params, model, UG2_SCAN)
        settled = stage_holding_drop(
            stage_model, feed["drop_rest_v"] + feed["sag_v"])
        if circuit == CIRCUIT_PP:
            expected = compute_distortion_dft_pp(
                settled, line, bias, half_swing=swing, ug2=UG2_SCAN)
        else:
            expected = compute_distortion_dft(
                settled, line, ug1_bias=bias, half_swing=swing,
                ug2=UG2_SCAN, ub=UB)
        simulated_mw = four["fund_v"] ** 2 / (2.0 * load_ohm) * OHM_PER_KOHM
        assert feed["settled_thd"] == pytest.approx(expected["thd"], rel=1e-6)
        assert four["thd_pct"] == pytest.approx(
            expected["thd"], rel=self.THD_REL)
        assert simulated_mw == pytest.approx(
            expected["pout_fund_mw"], rel=self.POWER_REL)
        if stage is PAIR_AB_STAGE:
            # the state the panel shows is another one: the run tells
            assert abs(simulated_mw / panel["pout_fund_mw"] - 1.0) > 0.1
