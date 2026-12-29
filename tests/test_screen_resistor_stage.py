"""A resistor in series with the screen, in the analysis of a stage.

The tube is linear (ia = S*(ugk + ug2k/M) + uak/Ri, ig2 = sigma*ia), so
that every number of the stage has a closed form written from its
circuit and from nothing in the code under test:

    rest         ia*(LOOP + Rdc/Ri) = S*bias + S*Us/M + Ub/Ri
    no capacitor dia = S*dug / (LOOP + Rac/Ri)
    capacitor    dia = S*dug / (1 + Rac/Ri)
    LOOP = 1 + S*Rs*sigma/M

``Rdc`` is what the rest current of a tube drops on, ``Rac`` what one
tube works into under signal. The resistor is fed from a voltage of its
own, equal neither to the anode supply nor to the screen voltage the
tube was measured at: a mixed-up supply cannot hide.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pytest
from scipy.optimize import brentq

from lm19 import amp_stage, ltspice_verify, optimizer
from lm19.amp_engine import (
    ENGINE_WARNING_CODES,
    WARN_COUPLING_NEEDS_MODEL,
    WARN_SCREEN_CURRENT_UNKNOWN,
    WARN_SCREEN_OUTSIDE_MEASURED,
    WARN_SCREEN_RESISTOR_NEEDS_MODEL,
    WARN_SCREEN_RESISTOR_NOT_APPLICABLE,
    AmplifierEngine,
    AmpParams,
    SourceResult,
    numbers_lack_screen_resistor,
    numbers_lack_windings,
)
from lm19.amp_summaries import screen_feed_summary
from lm19.amplifier import (
    FOLLOWER_COUPLING,
    KEY_SCREEN_CATHODE,
    SCREEN_RESISTOR_CIRCUITS,
    CoupledStageModel,
    PushPullLoadLine,
    ResistiveLoadLine,
    StageCoupling,
    TransformerLoadLine,
    pp_joint_trajectory,
    sweep_ra,
    sweeps,
)
from lm19.amplifier.constants import (
    CIRCUIT_CF,
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    CIRCUITS,
    HD_METHOD_5POINT,
    HD_METHOD_DFT,
)
from lm19.constants import (
    MODEL_TYPE_KOREN,
    SOURCE_MEASUREMENTS,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
)
from lm19.ltspice_verify import (
    LtspiceVerifyError,
    VerifyRequest,
    build_verify_netlist,
    ltspice_available,
    run_verification,
    stage_fields_from_analysis,
)
from lm19.optimizer import (
    OPT_WARN_SCREEN_RESISTOR_NOT_APPLIED,
    OptimizerConstraints,
    OptimizerResult,
)
from lm19.tube_sim import quick_pentode, quick_triode
from tests._coupling_stubs import LinearValve

# ── a linear output pentode ──
S_MA_V = 4.0
RI_KOHM = 40.0
SCREEN_MU = 10.0
SIGMA = 0.2
UB = 300.0
US = 280.0                  # what feeds the screen resistor
UG2_SCAN = 250.0            # the screen voltage the tube was measured at
RS_KOHM = 3.3
LOOP = 1.0 + S_MA_V * RS_KOHM * SIGMA / SCREEN_MU
LEVELS = [float(g) for g in range(-30, -9)]
UA_GRID = [10.0 * k for k in range(33)]
NO_PA_LIMIT_W = 1000.0
# the rest point is found by bisection to a hundredth of a volt
REST_MA = 1e-3
REST_V = 5e-3
SIGNAL_REL = 1e-4


@dataclass(frozen=True)
class Stage:
    """A circuit, its loads and where it is driven."""

    circuit: str
    loads: Tuple[Tuple[str, float], ...]
    bias: float
    swing: float
    dc_kohm: float          # what the rest current of a tube drops on
    ac_kohm: float          # what one tube works into under signal
    tubes: int

    @property
    def fields(self) -> Dict[str, float]:
        return dict(self.loads)


SE = Stage(CIRCUIT_SE, (("ra", 5.0),), -20.0, 3.0, 5.0, 5.0, 1)
XFMR = Stage(CIRCUIT_SE_XFMR, (("ra", 5.0), ("ra_dc", 0.1)),
             -22.0, 3.0, 0.1, 5.0, 1)
# a pair in class A: each tube works into half the anode-to-anode load
PP = Stage(CIRCUIT_PP, (("pp_raa", 8.0), ("pp_ra_dc", 0.1)),
           -22.0, 2.0, 0.1, 4.0, 2)
STAGES = (SE, XFMR, PP)
STAGE_IDS = [stage.circuit for stage in STAGES]


def _rest_current(stage: Stage, supply: float = US) -> float:
    return ((S_MA_V * stage.bias + S_MA_V * supply / SCREEN_MU + UB / RI_KOHM)
            / (LOOP + stage.dc_kohm / RI_KOHM))


def _signal_current(stage: Stage, bypassed: bool) -> float:
    """Amplitude of the anode current of one tube."""
    return S_MA_V * stage.swing / (
        (1.0 if bypassed else LOOP) + stage.ac_kohm / RI_KOHM)


def _valve(sigma: float = SIGMA) -> LinearValve:
    return LinearValve(S_MA_V, RI_KOHM, SCREEN_MU, sigma=sigma)


def _measured(valve: Optional[LinearValve] = None) -> List[Dict]:
    valve = valve or _valve()
    return [{"ug1": g, "ua": ua, "ug2": UG2_SCAN,
             "ia": max(valve.ia(ua, g, UG2_SCAN), 0.0),
             "ig2": max(valve.ig2(ua, g, UG2_SCAN), 0.0)}
            for g in LEVELS for ua in UA_GRID]


def _engine(model: Optional[object] = None, *, with_model: bool = True,
            points: Optional[List[Dict]] = None,
            is_triode: bool = False) -> AmplifierEngine:
    engine = AmplifierEngine()
    if model is None and with_model:
        model = _valve()
    engine.set_data(
        points if points is not None else _measured(),
        series_labels={}, srk=None, is_triode=is_triode,
        series_models={0: model} if model is not None else None)
    return engine


def _params(stage: Stage, **overrides: object) -> AmpParams:
    fields: Dict[str, object] = dict(
        circuit=stage.circuit, ub=UB, ug1_bias=stage.bias,
        half_swing=stage.swing, ug2_filter=UG2_SCAN,
        hd_method=HD_METHOD_DFT, series_id=0, sources=[SOURCE_MEASUREMENTS],
        pa_max=NO_PA_LIMIT_W, screen_resistor=RS_KOHM, screen_supply=US,
        # the sweeps of the full analysis are not the subject here
        amp_steps=2, ra_steps=2, ra_min_factor=0.9, ra_max_factor=1.1,
        **stage.fields)
    fields.update(overrides)
    return AmpParams(**fields)


def _source(result: object) -> SourceResult:
    return result.per_source[SOURCE_MEASUREMENTS]


def _dist(result: object) -> Dict:
    dist = (result.pp_dist if result.circuit == CIRCUIT_PP
            else _source(result).dist)
    assert dist is not None, (result.error, _source(result).dist_error)
    return dist


def _codes(result: object) -> Set[str]:
    return {w["code"] for w in _source(result).warnings}


def _analysed(stage: Stage, **overrides: object) -> object:
    result = _engine().analyze(_params(stage, **overrides))
    assert result.error is None
    return result


class TestTheNumbersOfTheStages:

    @pytest.mark.parametrize("stage", STAGES, ids=STAGE_IDS)
    def test_they_are_working_stages(self, stage: Stage) -> None:
        rest = _rest_current(stage)
        swing = _signal_current(stage, bypassed=True)
        assert rest - swing > 5.0           # class A, far from cut-off
        assert UB - stage.dc_kohm * rest - stage.ac_kohm * swing > 50.0
        assert 10.0 < RS_KOHM * SIGMA * rest < 30.0
        # the feedback through the screen is worth a fifth of the slope
        assert 1.2 < LOOP < 1.4
        assert len({UB, US, UG2_SCAN}) == 3
        assert stage.bias - stage.swing > LEVELS[0]
        assert stage.bias + stage.swing < LEVELS[-1]


class TestRestPoint:

    @pytest.mark.parametrize("bypassed", [False, True])
    @pytest.mark.parametrize("stage", STAGES, ids=STAGE_IDS)
    def test_the_screen_rests_below_its_supply_by_its_own_drop(
        self, stage: Stage, bypassed: bool,
    ) -> None:
        result = _analysed(stage, screen_bypass=bypassed)
        feed = _source(result).screen_feed
        assert feed is not None
        screen_current = SIGMA * _rest_current(stage)
        assert feed["supply_v"] == US
        assert feed["resistor_kohm"] == RS_KOHM
        assert feed["bypassed"] is bypassed
        assert feed["ig2_rest_ma"] == pytest.approx(
            screen_current, abs=REST_MA)
        assert feed["drop_rest_v"] == pytest.approx(
            RS_KOHM * screen_current, abs=REST_V)
        assert feed["screen_rest_v"] == pytest.approx(
            US - RS_KOHM * screen_current, abs=REST_V)
        assert feed["resistor_rest_mw"] == pytest.approx(
            RS_KOHM * screen_current ** 2, rel=1e-3)
        assert feed["pg2_rest_mw"] == pytest.approx(
            (US - RS_KOHM * screen_current) * screen_current, rel=1e-3)
        # the dissipation of the screen shown with the stage is this one
        assert _source(result).pg2_mw == feed["pg2_rest_mw"]

    @pytest.mark.parametrize("stage", STAGES, ids=STAGE_IDS)
    def test_the_stage_rests_where_the_dropped_screen_puts_it(
        self, stage: Stage,
    ) -> None:
        dist = _dist(_analysed(stage))
        rest = _rest_current(stage)
        current = dist.get("iq_per_tube", dist["ia_0"])
        assert current == pytest.approx(rest, abs=REST_MA)
        # the screen on the measured level would carry a third less
        on_measured_level = (
            (S_MA_V * stage.bias + S_MA_V * UG2_SCAN / SCREEN_MU
             + UB / RI_KOHM) / (1.0 + stage.dc_kohm / RI_KOHM))
        assert abs(on_measured_level - rest) > 2.0

    @pytest.mark.parametrize("stage", STAGES, ids=STAGE_IDS)
    def test_unset_the_resistor_hangs_on_the_anode_supply(
        self, stage: Stage,
    ) -> None:
        feed = _source(_analysed(stage, screen_supply=None)).screen_feed
        screen_current = SIGMA * _rest_current(stage, supply=UB)
        assert feed["supply_v"] == UB
        assert feed["screen_rest_v"] == pytest.approx(
            UB - RS_KOHM * screen_current, abs=REST_V)
        assert abs(screen_current - SIGMA * _rest_current(stage)) > 1.0


class TestSignal:

    @pytest.mark.parametrize("bypassed", [False, True])
    @pytest.mark.parametrize("stage", STAGES, ids=STAGE_IDS)
    def test_current_and_power(self, stage: Stage, bypassed: bool) -> None:
        dist = _dist(_analysed(stage, screen_bypass=bypassed))
        swing = _signal_current(stage, bypassed)
        assert (dist["i_max"] - dist["i_min"]) / 2.0 == pytest.approx(
            stage.tubes * swing, rel=SIGNAL_REL)
        assert dist["pout_fund_mw"] == pytest.approx(
            0.5 * stage.tubes * swing ** 2 * stage.ac_kohm, rel=SIGNAL_REL)
        assert dist["thd"] < 0.01

    @pytest.mark.parametrize("bypassed", [False, True])
    @pytest.mark.parametrize("stage", STAGES, ids=STAGE_IDS)
    def test_gain(self, stage: Stage, bypassed: bool) -> None:
        result = _analysed(stage, screen_bypass=bypassed)
        loop = 1.0 if bypassed else LOOP
        assert _source(result).stage["gain"] == pytest.approx(
            S_MA_V * stage.ac_kohm / (loop + stage.ac_kohm / RI_KOHM),
            rel=SIGNAL_REL)
        assert _source(result).stage["gm"] == pytest.approx(
            S_MA_V / loop, rel=SIGNAL_REL)

    @pytest.mark.parametrize("stage", STAGES, ids=STAGE_IDS)
    def test_the_capacitor_decides(self, stage: Stage) -> None:
        without = _dist(_analysed(stage))["pout_fund_mw"]
        with_one = _dist(_analysed(stage, screen_bypass=True))["pout_fund_mw"]
        share = ((1.0 + stage.ac_kohm / RI_KOHM)
                 / (LOOP + stage.ac_kohm / RI_KOHM)) ** 2
        assert without / with_one == pytest.approx(share, rel=SIGNAL_REL)
        assert share < 0.7

    @pytest.mark.parametrize("stage", STAGES, ids=STAGE_IDS)
    def test_without_the_capacitor_the_screen_moves(
        self, stage: Stage,
    ) -> None:
        feed = _source(_analysed(stage)).screen_feed
        rest = SIGMA * _rest_current(stage)
        swing = SIGMA * _signal_current(stage, bypassed=False)
        assert feed["half_swing"] == stage.swing
        assert feed["screen_min_v"] == pytest.approx(
            US - RS_KOHM * (rest + swing), abs=REST_V)
        assert feed["screen_max_v"] == pytest.approx(
            US - RS_KOHM * (rest - swing), abs=REST_V)
        assert feed["screen_max_v"] - feed["screen_min_v"] > 5.0
        assert feed["ig2_mean_ma"] == pytest.approx(rest, abs=REST_MA)
        # the resistor carries the alternating current too
        assert feed["resistor_signal_mw"] == pytest.approx(
            RS_KOHM * (rest ** 2 + swing ** 2 / 2.0), rel=1e-3)
        assert feed["resistor_signal_mw"] > feed["resistor_rest_mw"] + 1.0
        assert "sag_v" not in feed

    @pytest.mark.parametrize("stage", STAGES, ids=STAGE_IDS)
    def test_with_the_capacitor_it_stands_still(self, stage: Stage) -> None:
        feed = _source(_analysed(stage, screen_bypass=True)).screen_feed
        rest = SIGMA * _rest_current(stage)
        assert feed["screen_min_v"] == feed["screen_max_v"] == pytest.approx(
            US - RS_KOHM * rest, abs=REST_V)
        assert feed["ig2_mean_ma"] == pytest.approx(rest, abs=REST_MA)
        # the capacitor takes the alternating part
        assert feed["resistor_signal_mw"] == pytest.approx(
            RS_KOHM * rest ** 2, rel=1e-3)
        # a linear tube in class A draws on average what it draws at
        # rest: a signal that lasts leaves the screen where it is
        assert feed["sag_v"] == pytest.approx(0.0, abs=REST_V)
        assert feed["settled_screen_v"] == pytest.approx(
            feed["screen_rest_v"], abs=REST_V)
        assert feed["settled_ig2_mean_ma"] == pytest.approx(rest, abs=REST_MA)

    @pytest.mark.parametrize("stage", STAGES, ids=STAGE_IDS)
    def test_the_points_of_the_line_carry_the_moving_screen(
        self, stage: Stage,
    ) -> None:
        following = _analysed(stage).working_line.intersections
        held = _analysed(
            stage, screen_bypass=True).working_line.intersections
        # the linear law goes below zero where a tube is cut off
        conducting = [point for point in following if point["ia"] > 1.0]
        assert len(conducting) >= 3 and len(held) >= 3
        assert all(KEY_SCREEN_CATHODE in point for point in following)
        for point in conducting:
            assert point[KEY_SCREEN_CATHODE] == pytest.approx(
                US - RS_KOHM * SIGMA * point["ia"], abs=1e-6)
        # a screen that stands still is no news at every point
        assert not any(KEY_SCREEN_CATHODE in point for point in held)

    @pytest.mark.parametrize("stage", STAGES, ids=STAGE_IDS)
    def test_without_a_known_swing_only_the_rest_point(
        self, stage: Stage, monkeypatch,
    ) -> None:
        engine, asked = _engine(), _params(stage)
        monkeypatch.setattr(
            amp_stage.Stage, "screen_over_a_cycle",
            lambda *args, **kwargs: pytest.fail("the swing is not known"))
        feed = screen_feed_summary(
            engine._stage(SOURCE_MEASUREMENTS, asked, _measured(),
                          engine._make_load_line(asked)), None)
        assert feed["screen_rest_v"] == pytest.approx(
            US - RS_KOHM * SIGMA * _rest_current(stage), abs=REST_V)
        assert "screen_min_v" not in feed and "ig2_mean_ma" not in feed


class TestCurvedTube:
    """What a linear tube cannot show: a mean current that rises with
    the signal."""

    RESISTOR = 4.7
    BIAS = -11.0
    SWING = 9.0
    # a drive that does not yet take a tube of the pair to its cut-off
    MODERATE_SWING = 5.0

    @pytest.fixture(scope="class")
    def el84(self) -> Tuple[object, List[Dict]]:
        return quick_pentode("EL84")

    def _run(self, el84, **overrides: object) -> Tuple[AmplifierEngine,
                                                        AmpParams, object]:
        model, points = el84
        engine = _engine(model, points=points)
        swing = overrides.pop("half_swing", self.SWING)
        params = AmpParams(
            circuit=CIRCUIT_PP, ub=UB, pp_raa=8.0, pp_ra_dc=0.1,
            ug1_bias=self.BIAS, half_swing=swing, ug2_filter=UG2_SCAN,
            hd_method=HD_METHOD_DFT, series_id=0,
            sources=[SOURCE_MEASUREMENTS], pa_max=NO_PA_LIMIT_W,
            screen_resistor=self.RESISTOR, screen_supply=US, **overrides)
        return engine, params, engine.analyze(params)

    def _mean_screen_current(self, engine: AmplifierEngine,
                             params: AmpParams, model: object) -> float:
        """Average over a cycle, on a path and a phase grid far finer
        than those of the summary."""
        stage = engine.stage_model(params, model, UG2_SCAN)
        line = engine._make_load_line(params)
        path = pp_joint_trajectory(
            stage, line, params.ug1_bias, params.half_swing, UG2_SCAN,
            n_points=801)["points"]
        drive = np.array([p["ug1"] for p in path])
        current = np.maximum(stage.ig2_array(
            np.array([p["ua"] for p in path]), drive), 0.0)
        phase = np.linspace(0.0, np.pi, 4001)
        at = params.ug1_bias + params.half_swing * np.cos(phase)
        along = np.interp(at, drive, current)
        area = float(np.sum((along[1:] + along[:-1]) * np.diff(phase)) / 2.0)
        return area / np.pi

    def test_the_first_cycles_of_a_signal(self, el84) -> None:
        """The capacitor still holds the drop of the rest current: the
        screen stands where it rests while its current has risen."""
        engine, params, result = self._run(el84, screen_bypass=True)
        feed = _source(result).screen_feed
        mean = self._mean_screen_current(engine, params, el84[0])
        assert feed["ig2_mean_ma"] == pytest.approx(mean, rel=2e-3)
        assert feed["ig2_mean_ma"] > feed["ig2_rest_ma"] + 0.3
        # the numbers of the analysis keep the screen where it rests
        assert feed["screen_min_v"] == feed["screen_max_v"] == pytest.approx(
            feed["screen_rest_v"])
        # ... and a signal that lasts does not leave it there: the drop
        # of the risen current is an upper bound of how far it goes
        assert 1.0 < feed["sag_v"] < self.RESISTOR * (
            feed["ig2_mean_ma"] - feed["ig2_rest_ma"])

    def test_without_the_capacitor_the_screen_dips_at_the_peak(
        self, el84,
    ) -> None:
        engine, params, result = self._run(el84)
        feed = _source(result).screen_feed
        assert (feed["screen_min_v"] < feed["screen_rest_v"] - 5.0
                < feed["screen_rest_v"] < feed["screen_max_v"])
        assert feed["ig2_mean_ma"] == pytest.approx(
            self._mean_screen_current(engine, params, el84[0]), rel=2e-3)
        # mean of the square, not the square of the mean
        assert feed["resistor_signal_mw"] > (
            self.RESISTOR * feed["ig2_mean_ma"] ** 2 * 1.05)

    def test_the_feedback_through_the_screen_lowers_the_distortion(
        self, el84,
    ) -> None:
        """At a moderate drive. A pair driven to the cut-off of its tubes
        compresses sooner when the screen gives way to its own current."""
        drive = {"half_swing": self.MODERATE_SWING}
        following = _dist(self._run(el84, **drive)[2])
        held = _dist(self._run(el84, screen_bypass=True, **drive)[2])
        assert following["thd"] < 0.95 * held["thd"]
        assert following["pout_fund_mw"] < 0.95 * held["pout_fund_mw"]
        for dist in (following, held):
            assert 0.0 < dist["thd"] < 70.0 and dist["pout_fund_mw"] > 0.0


class SquareLawPentode(LinearValve):
    """ia = K*(ugk + ug2k/M + uak/MU)^2 above cut-off, ig2 = sigma*ia: a
    curved tube whose currents depend on the anode voltage — the path
    its anode takes under signal matters to its screen current."""

    def __init__(self, k_ma_v2: float, screen_mu: float, anode_mu: float,
                 sigma: float) -> None:
        super().__init__(0.0, 1.0, screen_mu, sigma=sigma)
        self.k = k_ma_v2
        self.anode_mu = anode_mu

    def ia_array(self, ua, ug1, ug2=0.0) -> np.ndarray:
        ua_a, ug1_a, ug2_a = np.broadcast_arrays(
            np.asarray(ua, dtype=float), np.asarray(ug1, dtype=float),
            np.asarray(ug2, dtype=float))
        drive = np.maximum(
            ug1_a + ug2_a / self.screen_mu + ua_a / self.anode_mu, 0.0)
        return self.k * drive ** 2


class TestAPairIsSolvedTogether:
    """The mean screen current of a pair is read along the path the two
    tubes really take. On a curved tube that path is not the display
    line of one tube (half the anode-to-anode load through the rest
    point): the partner's current is not the mirror of the tube's own.
    The pair is solved here by brute force, from its circuit alone."""

    K, ANODE_MU = 0.5, 100.0
    RAA, RA_DC = 8.0, 0.1
    BIAS, SWING = -22.0, 4.0

    def _tube(self) -> SquareLawPentode:
        return SquareLawPentode(self.K, SCREEN_MU, self.ANODE_MU, SIGMA)

    def _mean_at(self, screen: float) -> float:
        """Screen current (mA) averaged over the cycle, the screen held
        at ``screen`` volts whatever its current."""
        tube = self._tube()
        ua_rest = brentq(
            lambda ua: tube.ia(ua, self.BIAS, screen)
            - (UB - ua) / self.RA_DC, 1.0, UB)
        load = self.RAA / 4.0

        def own_current(drive: float) -> float:
            # the voltage across half the primary: both anodes follow it
            v = brentq(
                lambda v: load * (
                    tube.ia(ua_rest - v, self.BIAS + drive, screen)
                    - tube.ia(ua_rest + v, self.BIAS - drive, screen)) - v,
                -ua_rest, ua_rest)
            return tube.ia(ua_rest - v, self.BIAS + drive, screen)

        phase = (np.arange(720) + 0.5) * np.pi / 720
        return SIGMA * float(np.mean([own_current(self.SWING * np.cos(p))
                                      for p in phase]))

    def _by_hand(self) -> Tuple[float, float, float]:
        """Screen current at rest and its mean over the cycle with the
        screen held where it rests (mA); how much lower the screen
        stands once the capacitor holds the drop of the mean current
        (V)."""
        tube = self._tube()

        def screen_at(ua: float) -> float:
            return brentq(
                lambda s: s - US + RS_KOHM * tube.ig2(ua, self.BIAS, s),
                0.0, US)

        ua_rest = brentq(
            lambda ua: tube.ia(ua, self.BIAS, screen_at(ua))
            - (UB - ua) / self.RA_DC, 1.0, UB)
        screen = screen_at(ua_rest)
        rest = SIGMA * tube.ia(ua_rest, self.BIAS, screen)
        settled_drop = brentq(
            lambda drop: drop - RS_KOHM * self._mean_at(US - drop), 0.0, US)
        return rest, self._mean_at(screen), settled_drop - RS_KOHM * rest

    def test_the_mean_screen_current_is_that_of_the_joint_path(self) -> None:
        tube = self._tube()
        result = _engine(tube, points=_measured(tube)).analyze(AmpParams(
            circuit=CIRCUIT_PP, ub=UB, pp_raa=self.RAA, pp_ra_dc=self.RA_DC,
            ug1_bias=self.BIAS, half_swing=self.SWING, ug2_filter=UG2_SCAN,
            hd_method=HD_METHOD_DFT, series_id=0,
            sources=[SOURCE_MEASUREMENTS], pa_max=NO_PA_LIMIT_W,
            screen_resistor=RS_KOHM, screen_supply=US, screen_bypass=True,
            amp_steps=2))
        feed = _source(result).screen_feed
        rest, mean, sag = self._by_hand()
        assert feed["ig2_rest_ma"] == pytest.approx(rest, rel=1e-3)
        assert feed["ig2_mean_ma"] == pytest.approx(mean, rel=1e-3)
        # a curved tube draws more on average than at rest
        assert mean - rest > 0.3
        # ... and settles lower than the drop of that rise: the screen
        # current falls as the screen sags
        assert feed["sag_v"] == pytest.approx(sag, rel=2e-3)
        assert 0.3 < sag < 0.9 * RS_KOHM * (mean - rest)
        assert feed["settled_ig2_mean_ma"] == pytest.approx(
            rest + sag / RS_KOHM, rel=1e-3)


# ── how the engine assembles the stage ──

Wrap = Tuple[Optional[StageCoupling], float, float, Optional[Tuple]]


def _spy_wraps(monkeypatch: pytest.MonkeyPatch) -> List[Wrap]:
    wraps: List[Wrap] = []
    real = amp_stage.wrap_model_for_stage

    def wrap(model, coupling, *, ub, ug2_supply, rest=None):
        wraps.append((coupling, float(ub), float(ug2_supply), rest))
        return real(model, coupling, ub=ub, ug2_supply=ug2_supply, rest=rest)

    monkeypatch.setattr(amp_stage, "wrap_model_for_stage", wrap)
    return wraps


def _line_facts(line: object) -> Tuple:
    if isinstance(line, PushPullLoadLine):
        return (CIRCUIT_PP, line.ub, line.ra_aa, line.ra_dc)
    if isinstance(line, TransformerLoadLine):
        return (CIRCUIT_SE_XFMR, line.ub, line.ra_ac, line.ra_dc)
    assert isinstance(line, ResistiveLoadLine)
    return (CIRCUIT_SE, line.ub, line.ra, line.ra)


class TestEngineAssemblesTheStage:

    @pytest.mark.parametrize("bypassed", [False, True])
    @pytest.mark.parametrize("stage", STAGES, ids=STAGE_IDS)
    def test_resistor_supply_and_rest_point_reach_the_model(
        self, stage: Stage, bypassed: bool, monkeypatch,
    ) -> None:
        wraps = _spy_wraps(monkeypatch)
        _engine().analyze(_params(stage, screen_bypass=bypassed))
        assert wraps
        expected = StageCoupling(screen_resistor=RS_KOHM,
                                 screen_bypassed=bypassed)
        assert {(w[0], w[1], w[2]) for w in wraps} == {(expected, UB, US)}
        load = stage.fields.get("pp_raa", stage.fields.get("ra"))
        for _coupling, _ub, _supply, rest in wraps:
            assert rest is not None
            line, bias = rest
            assert bias == stage.bias
            assert _line_facts(line) == (
                stage.circuit, UB, load, stage.dc_kohm)

    @pytest.mark.parametrize("stage", STAGES, ids=STAGE_IDS)
    def test_without_a_resistor_the_measured_screen_voltage_stays(
        self, stage: Stage, monkeypatch,
    ) -> None:
        wraps = _spy_wraps(monkeypatch)
        result = _engine().analyze(_params(
            stage, screen_resistor=None, screen_bypass=True))
        assert wraps
        for coupling, _ub, supply, rest in wraps:
            assert coupling.is_identity
            assert supply == UG2_SCAN and rest is None
        assert _source(result).screen_feed is None
        assert WARN_SCREEN_RESISTOR_NEEDS_MODEL not in _codes(result)

    @pytest.mark.parametrize(
        "stage", [XFMR, PP], ids=[XFMR.circuit, PP.circuit])
    def test_windings_and_resistor_are_one_coupling(
        self, stage: Stage, monkeypatch,
    ) -> None:
        wraps = _spy_wraps(monkeypatch)
        engine = _engine()
        params = _params(stage, ul_tap=0.3, cathode_winding=0.1)
        result = engine.analyze(params)
        expected = StageCoupling(screen_tap=0.3, cathode_winding=0.1,
                                 screen_resistor=RS_KOHM)
        assert {w[0] for w in wraps} == {expected}
        assert engine._stage_coupling(params) == expected
        source = _source(result)
        # both summaries: the windings, and the resistor behind the tap
        assert source.windings is not None
        assert source.screen_feed is not None
        feed, windings = source.screen_feed, source.windings
        assert windings["ug2k_rest_v"] == pytest.approx(
            feed["screen_rest_v"], abs=REST_V)
        assert windings["ug2k_min_v"] == pytest.approx(
            feed["screen_min_v"], abs=0.5)
        assert feed["screen_max_v"] - feed["screen_min_v"] > 5.0
        # with a capacitor: the rest point of the stage WITH its windings
        wraps.clear()
        engine.analyze(_params(stage, ul_tap=0.3, cathode_winding=0.1,
                               screen_bypass=True))
        load = stage.fields.get("pp_raa", stage.fields.get("ra"))
        assert wraps
        for _coupling, _ub, _supply, rest in wraps:
            circuit, ub, ac, dc = _line_facts(rest[0])
            assert (circuit, ub) == (stage.circuit, UB)
            assert ac == pytest.approx(load * 1.1 ** 2)
            assert dc == pytest.approx(stage.dc_kohm * 1.1)

    def test_a_resistor_alone_is_no_winding(self) -> None:
        for stage in STAGES:
            assert _source(_analysed(stage)).windings is None

    def test_a_triode_has_no_screen(self, monkeypatch) -> None:
        model, points = quick_triode("12AU7")
        wraps = _spy_wraps(monkeypatch)
        engine = _engine(model, points=points, is_triode=True)
        params = AmpParams(
            circuit=CIRCUIT_SE, ub=250.0, ra=20.0, ug1_bias=-6.0,
            half_swing=2.0, series_id=0, sources=[SOURCE_MEASUREMENTS],
            hd_method=HD_METHOD_DFT, screen_resistor=RS_KOHM)
        result = engine.analyze(params)
        plain = engine.analyze(AmpParams(
            circuit=CIRCUIT_SE, ub=250.0, ra=20.0, ug1_bias=-6.0,
            half_swing=2.0, series_id=0, sources=[SOURCE_MEASUREMENTS],
            hd_method=HD_METHOD_DFT))
        assert wraps and all(w[0].is_identity for w in wraps)
        assert _source(result).screen_feed is None
        assert _dist(result)["thd"] == _dist(plain)["thd"]
        assert not _codes(result) & {
            WARN_SCREEN_RESISTOR_NEEDS_MODEL,
            WARN_SCREEN_RESISTOR_NOT_APPLICABLE}
        follower = engine.analyze(AmpParams(
            circuit=CIRCUIT_CF, ub=250.0, cf_rk=20.0, cf_rl=20.0,
            ug1_bias=-6.0, half_swing=2.0, series_id=0,
            sources=[SOURCE_MEASUREMENTS], screen_resistor=RS_KOHM))
        assert WARN_SCREEN_RESISTOR_NOT_APPLICABLE not in _codes(follower)

    def test_a_cathode_follower_gets_none_and_says_so(
        self, monkeypatch,
    ) -> None:
        model, points = quick_pentode("EL84")
        wraps = _spy_wraps(monkeypatch)
        result = _engine(model, points=points).analyze(AmpParams(
            circuit=CIRCUIT_CF, ub=UB, cf_rk=5.0, cf_rl=10.0, ug1_bias=-8.0,
            half_swing=2.0, ug2_filter=UG2_SCAN, series_id=0,
            sources=[SOURCE_MEASUREMENTS], screen_resistor=RS_KOHM))
        assert wraps and {w[0] for w in wraps} == {FOLLOWER_COUPLING}
        assert WARN_SCREEN_RESISTOR_NOT_APPLICABLE in _codes(result)
        assert _source(result).screen_feed is None
        assert CIRCUIT_CF not in SCREEN_RESISTOR_CIRCUITS
        assert SCREEN_RESISTOR_CIRCUITS == CIRCUITS - {CIRCUIT_CF}

    def test_the_public_stage_model_is_the_same_stage(self) -> None:
        engine = _engine()
        for bypassed in (False, True):
            stage = engine.stage_model(
                _params(SE, screen_bypass=bypassed), _valve(), UG2_SCAN)
            assert isinstance(stage, CoupledStageModel)
            assert stage.screen_resistor == RS_KOHM
            assert stage.ug2_supply == US
            assert stage.screen_bypassed is bypassed
            if bypassed:
                assert stage.screen_drop == pytest.approx(
                    RS_KOHM * SIGMA * _rest_current(SE), abs=REST_V)


class TestWithoutAModel:
    """The screen behind a resistor stands at a voltage the tube was
    not measured at: without a model the resistor is dropped, visibly."""

    @pytest.mark.parametrize("bypassed", [False, True])
    @pytest.mark.parametrize("stage", STAGES, ids=STAGE_IDS)
    def test_dropped_and_said(self, stage: Stage, bypassed: bool) -> None:
        engine = _engine(with_model=False)
        method = dict(hd_method=HD_METHOD_5POINT)
        asked = engine.analyze(_params(
            stage, screen_bypass=bypassed, **method))
        plain = engine.analyze(_params(
            stage, screen_resistor=None, **method))
        assert WARN_SCREEN_RESISTOR_NEEDS_MODEL in _codes(asked)
        assert WARN_SCREEN_RESISTOR_NEEDS_MODEL not in _codes(plain)
        assert _source(asked).screen_feed is None
        assert engine._stage_coupling(_params(stage)).is_identity
        # the numbers are those of the stage on its measured screen level
        assert _dist(asked)["thd"] == _dist(plain)["thd"]
        assert _dist(asked)["pout_mw"] == _dist(plain)["pout_mw"]
        assert numbers_lack_screen_resistor(_source(asked))
        assert not numbers_lack_screen_resistor(_source(plain))
        assert not numbers_lack_windings(_source(asked))
        assert WARN_COUPLING_NEEDS_MODEL not in _codes(asked)

    def test_with_windings_both_are_named(self) -> None:
        engine = _engine(with_model=False)
        method = dict(hd_method=HD_METHOD_5POINT)
        both = engine.analyze(_params(PP, cathode_winding=0.1, **method))
        assert {WARN_SCREEN_RESISTOR_NEEDS_MODEL,
                WARN_COUPLING_NEEDS_MODEL} <= _codes(both)
        windings_only = engine.analyze(_params(
            PP, cathode_winding=0.1, screen_resistor=None, **method))
        assert WARN_COUPLING_NEEDS_MODEL in _codes(windings_only)
        assert WARN_SCREEN_RESISTOR_NEEDS_MODEL not in _codes(windings_only)

    def test_only_its_own_warning_flags_the_numbers(self) -> None:
        assert {WARN_SCREEN_RESISTOR_NEEDS_MODEL,
                WARN_SCREEN_RESISTOR_NOT_APPLICABLE} <= ENGINE_WARNING_CODES
        assert not numbers_lack_screen_resistor(SourceResult())
        for code in sorted(ENGINE_WARNING_CODES):
            flagged = numbers_lack_screen_resistor(
                SourceResult(warnings=[{"code": code}]))
            assert flagged is (code == WARN_SCREEN_RESISTOR_NEEDS_MODEL), code

    def test_a_model_without_screen_current_drops_nothing(self) -> None:
        silent = _valve(sigma=0.0)
        result = _engine(silent, points=_measured(silent)).analyze(
            _params(SE))
        assert WARN_SCREEN_CURRENT_UNKNOWN in _codes(result)
        assert _source(result).screen_feed["drop_rest_v"] == 0.0
        assert WARN_SCREEN_CURRENT_UNKNOWN not in _codes(_analysed(SE))


class TestScreenOutsideTheMeasuredLevels:

    def test_the_dropped_screen_is_compared_with_the_scan(self) -> None:
        result = _analysed(SE)
        feed = _source(result).screen_feed
        warning = next(w for w in _source(result).warnings
                       if w["code"] == WARN_SCREEN_OUTSIDE_MEASURED)
        assert feed["screen_max_v"] > UG2_SCAN + 10.0
        assert feed["screen_max_v"] - feed["screen_min_v"] > 1.0
        assert warning["screen"] == (
            f"{feed['screen_min_v']:.0f}…{feed['screen_max_v']:.0f}")
        assert warning["measured"] == f"{UG2_SCAN:.0f}"

    def test_a_screen_that_stands_still_reads_as_one_number(self) -> None:
        """A linear tube draws the same mean screen current under
        signal as at rest: held by its capacitor, the screen has one
        voltage, and the message names one."""
        result = _analysed(SE, screen_bypass=True)
        feed = _source(result).screen_feed
        warning = next(w for w in _source(result).warnings
                       if w["code"] == WARN_SCREEN_OUTSIDE_MEASURED)
        assert warning["screen"] == f"{feed['screen_rest_v']:.0f}"

    def test_a_screen_on_a_measured_level_is_no_news(self) -> None:
        # a stopper fed from just above the level: the drop brings the
        # screen onto it
        stopper = 0.1
        supply = UG2_SCAN + stopper * SIGMA * 22.0
        result = _analysed(SE, screen_resistor=stopper, screen_supply=supply,
                           screen_bypass=True)
        feed = _source(result).screen_feed
        assert abs(feed["screen_rest_v"] - UG2_SCAN) < 1.0
        assert WARN_SCREEN_OUTSIDE_MEASURED not in _codes(result)

    def test_with_a_tap_the_warning_comes_once(self) -> None:
        result = _analysed(XFMR, ul_tap=0.3)
        codes = [w["code"] for w in _source(result).warnings]
        assert codes.count(WARN_SCREEN_OUTSIDE_MEASURED) == 1


# ── sweeps: a held screen belongs to one rest point ──

CURVED_RESISTOR = 22.0


class TestSweepsFollowTheRestPoint:

    @pytest.fixture(scope="class")
    def el84(self) -> Tuple[object, List[Dict]]:
        return quick_pentode("EL84")

    def _held(self, el84, **overrides: object) -> Tuple[
            AmplifierEngine, AmpParams, object, object]:
        model, points = el84
        engine = _engine(model, points=points)
        fields: Dict[str, object] = dict(
            circuit=CIRCUIT_SE, ub=UB, ra=3.0, ug1_bias=-8.0, half_swing=3.0,
            ug2_filter=UG2_SCAN, hd_method=HD_METHOD_5POINT, series_id=0,
            sources=[SOURCE_MEASUREMENTS], pa_max=NO_PA_LIMIT_W,
            screen_resistor=CURVED_RESISTOR, screen_bypass=True,
            amp_steps=2, ra_steps=2)
        fields.update(overrides)
        params = AmpParams(**fields)
        stage = engine.stage_model(params, model, UG2_SCAN)
        assert stage.screen_bypassed is params.screen_bypass
        return engine, params, stage, engine._make_load_line(params)

    def test_the_load_sweep_asks_for_every_load(
        self, el84, monkeypatch,
    ) -> None:
        _engine_, params, stage, _line = self._held(el84)
        asked: List[Tuple] = []
        real = sweeps.stage_at_rest

        def spy(model, line, bias):
            asked.append((model, line.ra, bias))
            return real(model, line, bias)

        monkeypatch.setattr(sweeps, "stage_at_rest", spy)
        rows = sweep_ra(el84[1], UB, ra_min=2.0, ra_max=4.0,
                        ug1_bias=params.ug1_bias, half_swing=3.0, steps=3,
                        model=stage, model_ug2=UG2_SCAN)
        assert [row["ra"] for row in rows] == [2.0, 3.0, 4.0]
        assert [a[1] for a in asked] == [2.0, 3.0, 4.0]
        assert {a[2] for a in asked} == {params.ug1_bias}
        assert all(isinstance(a[0], CoupledStageModel) for a in asked)

    def test_the_load_sweep_without_a_bias_has_no_rest_point(
        self, el84, monkeypatch,
    ) -> None:
        _engine_, _params_, stage, _line = self._held(el84)
        monkeypatch.setattr(
            sweeps, "stage_at_rest",
            lambda *args: pytest.fail("no bias, no rest point"))
        sweep_ra(el84[1], UB, ra_min=2.0, ra_max=4.0, steps=2,
                 model=stage, model_ug2=UG2_SCAN)

    @pytest.mark.parametrize("load", [2.5, 8.0])
    def test_a_swept_load_is_the_stage_of_that_load(
        self, monkeypatch, load: float,
    ) -> None:
        """On the linear tube: a resistive load moves the rest point,
        and with it the drop the capacitor holds. (The screen current
        of the fitted pentode above does not depend on the anode
        voltage at all, so it could not tell.)"""
        held = _engine().stage_model(
            _params(SE, screen_bypass=True), _valve(), UG2_SCAN)
        assert held.screen_bypassed

        def rest_dissipation() -> float:
            return sweep_ra(
                _measured(), UB, ra_min=load, ra_max=load, ug1_bias=SE.bias,
                half_swing=SE.swing, steps=1, model=held,
                model_ug2=UG2_SCAN)[0]["pa_mw"]

        current = ((S_MA_V * SE.bias + S_MA_V * US / SCREEN_MU + UB / RI_KOHM)
                   / (LOOP + load / RI_KOHM))
        assert rest_dissipation() == pytest.approx(
            (UB - load * current) * current, rel=1e-3)
        # the screen held where the panel's load rests it is another stage
        monkeypatch.setattr(
            sweeps, "stage_at_rest", lambda model, line, bias: model)
        assert abs(rest_dissipation()
                   / ((UB - load * current) * current) - 1.0) > 5e-3

    def test_the_analysis_sweeps_its_own_stage(self, el84) -> None:
        """The load sweep of the full analysis, read next to the panel
        numbers: its point at the panel's load is the panel's stage."""
        for bypassed in (False, True):
            engine, params, _stage, _line = self._held(
                el84, screen_bypass=bypassed, ra_steps=3,
                ra_min_factor=0.5, ra_max_factor=1.5)
            result = engine.analyze(params)
            rows = _source(result).sweep_ra
            middle = min(rows, key=lambda row: abs(row["ra"] - params.ra))
            assert middle["ra"] == pytest.approx(params.ra)
            assert middle["thd"] == pytest.approx(
                _dist(result)["thd"], rel=1e-3)


# ── the optimizer does not compute the resistor, and says so ──

def _optimizer_codes(result: OptimizerResult) -> Set[str]:
    codes = set(result.warnings)
    if result.warning:
        codes.add(result.warning)
    return codes


class TestOptimizer:

    @pytest.fixture(scope="class")
    def el84(self) -> Tuple[object, List[Dict]]:
        return quick_pentode("EL84")

    @staticmethod
    def _constraints(circuit: str, **overrides: object) -> OptimizerConstraints:
        fields: Dict[str, object] = dict(
            circuit=circuit, pp_raa=8.0, pa_max_w=NO_PA_LIMIT_W,
            hd_method=HD_METHOD_DFT, ug1_range=(-10.0, -7.0), ug1_steps=2,
            ra_range=(5.0, 5.0), ra_steps=1, swing_steps=1)
        fields.update(overrides)
        return OptimizerConstraints(**fields)

    def _run(self, el84, entry: str, **overrides: object) -> OptimizerResult:
        model, points = el84
        if entry == "pair":
            return optimizer.optimize_pp(
                points, ub=UB, model=model, ug2_filter=UG2_SCAN,
                constraints=self._constraints(CIRCUIT_PP, **overrides))
        if entry == "measurements":
            return optimizer.optimize_measurements(
                points, ub=UB, model=model, ug2_filter=UG2_SCAN,
                constraints=self._constraints(CIRCUIT_SE_XFMR, **overrides))
        levels = sorted({round(p["ug1"], 1) for p in points})
        return optimizer.optimize_model(
            model, self._constraints(
                CIRCUIT_SE, ub_range=(UB, UB), ub_steps=1,
                ug2_range=(UG2_SCAN, UG2_SCAN), ug2_steps=1, **overrides),
            ug1_values=levels)

    @pytest.mark.parametrize("entry", ["pair", "measurements", "model"])
    def test_every_entry_says_so(self, el84, entry: str) -> None:
        asked = self._run(el84, entry, screen_resistor=RS_KOHM)
        plain = self._run(el84, entry)
        assert asked.grid_points and plain.grid_points
        assert OPT_WARN_SCREEN_RESISTOR_NOT_APPLIED in _optimizer_codes(asked)
        assert OPT_WARN_SCREEN_RESISTOR_NOT_APPLIED not in _optimizer_codes(
            plain)
        # the optimum is that of the stage without the resistor
        assert asked.best.thd == plain.best.thd
        assert asked.best.pout_mw == plain.best.pout_mw

# ── verification: the request and the netlist ──

def _elements(netlist: str) -> Dict[str, List[str]]:
    """Circuit elements of a netlist: name -> the rest of its line."""
    return {line.split()[0]: line.split()[1:]
            for line in netlist.splitlines()
            if line.strip() and line[0] not in "*."}


def _netlist(circuit: str, **overrides: object) -> Dict[str, List[str]]:
    fields: Dict[str, object] = dict(
        sub_path="tube.sub", sub_name="TUBE", pentode=True, ub=UB,
        ra_ohm=5000.0, bias_v=-8.0, amp_v=3.0, ug2_v=US,
        screen_resistor_ohm=1000.0 * RS_KOHM)
    fields.update(overrides)
    return _elements(build_verify_netlist(circuit, **fields))


class TestVerificationRequest:

    @pytest.mark.parametrize("stage", STAGES, ids=STAGE_IDS)
    def test_the_request_carries_the_screen_feed(self, stage: Stage) -> None:
        fields = stage_fields_from_analysis(
            _params(stage, screen_bypass=True))
        assert fields["screen_resistor_kohm"] == RS_KOHM
        assert fields["screen_supply"] == US
        assert fields["screen_bypass"] is True
        unset = stage_fields_from_analysis(_params(stage, screen_supply=None))
        assert unset["screen_supply"] == UB
        assert unset["screen_bypass"] is False

    @pytest.mark.parametrize("circuit", sorted(CIRCUITS))
    def test_no_resistor_no_feed(self, circuit: str) -> None:
        fields = stage_fields_from_analysis(AmpParams(
            circuit=circuit, ub=UB, screen_supply=US, screen_bypass=True))
        assert fields["screen_resistor_kohm"] == 0.0
        assert fields["screen_supply"] == 0.0
        assert fields["screen_bypass"] is False

    def test_a_cathode_follower_gets_none(self) -> None:
        fields = stage_fields_from_analysis(AmpParams(
            circuit=CIRCUIT_CF, ub=UB, screen_resistor=RS_KOHM,
            screen_bypass=True))
        assert fields["screen_resistor_kohm"] == 0.0
        assert fields["screen_bypass"] is False
        # and the request can be built from the mapping as it is
        VerifyRequest(circuit=CIRCUIT_CF, tube_type="tube",
                      topology=TOPOLOGY_PENTODE, points=[], **fields)


class TestVerificationNetlist:

    @pytest.mark.parametrize("circuit, screens", [
        (CIRCUIT_SE, ("g2",)), (CIRCUIT_SE_XFMR, ("g2",)),
        (CIRCUIT_PP, ("g2a", "g2b"))])
    def test_a_real_resistor_between_feed_and_screen(
        self, circuit: str, screens: Tuple[str, ...],
    ) -> None:
        elements = _netlist(circuit)
        tubes = [line for name, line in elements.items()
                 if name.startswith("X")]
        assert len(tubes) == len(screens)
        for screen in screens:
            far = f"{screen}f"
            assert elements[f"R{screen}"] == [far, screen, "3300"]
            assert elements[f"V{screen}"] == [far, "0", f"{US:g}"]
            assert f"C{screen}" not in elements
            # the tube's screen pin sits behind the resistor
            assert any(line[3] == screen for line in tubes)

    @pytest.mark.parametrize("circuit, screens", [
        (CIRCUIT_SE, ("g2",)), (CIRCUIT_SE_XFMR, ("g2",)),
        (CIRCUIT_PP, ("g2a", "g2b"))])
    def test_the_capacitor_stands_across_the_resistor(
        self, circuit: str, screens: Tuple[str, ...],
    ) -> None:
        elements = _netlist(circuit, screen_bypass=True)
        for screen in screens:
            far, node, farads = elements[f"C{screen}"]
            assert (far, node) == (f"{screen}f", screen)
            # far too large to move within a run of a fraction of a second
            assert float(farads) * 1000.0 * RS_KOHM == pytest.approx(
                ltspice_verify._DC_HOLD_S, rel=1e-4)
            assert ltspice_verify._DC_HOLD_S >= 100.0

    def test_with_a_tap_the_resistor_follows_the_winding(self) -> None:
        elements = _netlist(CIRCUIT_SE_XFMR, ul_tap=0.4)
        assert elements["Rg2"] == ["g2f", "g2", "3300"]
        assert "g2f" in elements["Ls"][:2] and "g2" not in elements["Ls"][:2]
        assert elements["Vg2"][:2] == ["sg2", "0"]

    def test_without_a_resistor_nothing_changes(self) -> None:
        assert (_netlist(CIRCUIT_PP, screen_resistor_ohm=0.0,
                         screen_bypass=True)
                == _netlist(CIRCUIT_PP, screen_resistor_ohm=0.0))
        elements = _netlist(CIRCUIT_SE, screen_resistor_ohm=0.0)
        assert elements["Vg2"] == ["g2", "0", f"{US:g}"]
        assert "Rg2" not in elements

    def test_where_it_is_not_computed_the_netlist_refuses(self) -> None:
        with pytest.raises(LtspiceVerifyError):
            _netlist(CIRCUIT_CF, cf_rk_ohm=5000.0)
        with pytest.raises(LtspiceVerifyError):
            _netlist(CIRCUIT_SE, screen_resistor_ohm=-1.0)

    def test_a_supply_without_a_resistor_feeds_nothing(
        self, tmp_path: Path, monkeypatch,
    ) -> None:
        model, points = quick_pentode("EL84")

        def no_ltspice(*args: object, **kwargs: object) -> None:
            raise ltspice_verify._Cancelled()

        monkeypatch.setattr(ltspice_verify, "_run_ltspice_batch", no_ltspice)
        run_verification(
            VerifyRequest(
                circuit=CIRCUIT_SE, tube_type="tube",
                topology=TOPOLOGY_PENTODE, points=points, model=model,
                ub=UB, ra_kohm=5.0, ug1_bias=-6.0, half_swing=2.0,
                ug2=UG2_SCAN, screen_supply=US, screen_bypass=True),
            workdir=str(tmp_path))
        elements = _elements(
            (tmp_path / "verify_run0.cir").read_text(encoding="ascii"))
        assert elements["Vg2"] == ["g2", "0", f"{UG2_SCAN:g}"]
        assert "Rg2" not in elements and "Cg2" not in elements

    @pytest.mark.parametrize("topology, resistor", [
        (TOPOLOGY_PENTODE, True), (TOPOLOGY_TRIODE, False)])
    def test_the_run_hands_the_feed_to_the_netlist(
        self, tmp_path: Path, monkeypatch, topology: str, resistor: bool,
    ) -> None:
        triode = topology == TOPOLOGY_TRIODE
        model, points = (quick_triode("12AU7") if triode
                         else quick_pentode("EL84"))

        def no_ltspice(*args: object, **kwargs: object) -> None:
            raise ltspice_verify._Cancelled()

        monkeypatch.setattr(ltspice_verify, "_run_ltspice_batch", no_ltspice)
        run_verification(
            VerifyRequest(
                circuit=CIRCUIT_SE, tube_type="tube", topology=topology,
                points=points, model=model, ub=UB, ra_kohm=5.0,
                ug1_bias=-6.0, half_swing=2.0,
                ug2=None if triode else UG2_SCAN,
                screen_resistor_kohm=RS_KOHM, screen_supply=US,
                screen_bypass=True),
            workdir=str(tmp_path))
        elements = _elements(
            (tmp_path / "verify_run0.cir").read_text(encoding="ascii"))
        assert ("Rg2" in elements) is resistor
        assert ("Cg2" in elements) is resistor
        if resistor:
            assert elements["Rg2"][2] == "3300"
            # fed from the resistor's supply, not the measured level
            assert elements["Vg2"] == ["g2f", "0", f"{US:g}"]


_THD_REL = 0.05
_POUT_REL = 0.02


@pytest.mark.ltspice
@pytest.mark.skipif(not ltspice_available(),
                    reason="LTspice is not installed here")
class TestAgainstLtspice:
    """Two routes to one number: the engine solves the screen behind
    its resistor inside the model, the netlist has the resistor."""

    RESISTOR = 22.0
    STAGES = {
        CIRCUIT_SE: dict(ra=3.0, ug1_bias=-8.0, half_swing=4.0),
        CIRCUIT_SE_XFMR: dict(ra=5.2, ra_dc=0.07, ug1_bias=-8.0,
                              half_swing=5.0),
        CIRCUIT_PP: dict(pp_raa=8.0, pp_ra_dc=0.1, ug1_bias=-10.0,
                         half_swing=8.0),
    }

    @pytest.fixture(scope="class")
    def el84(self) -> Tuple[object, List[Dict]]:
        return quick_pentode("EL84")

    def _both(self, el84, circuit: str, workdir: Path,
              **overrides: object) -> Tuple[Dict, object]:
        model, points = el84
        fields: Dict[str, object] = dict(
            circuit=circuit, ub=UB, ug2_filter=UG2_SCAN,
            hd_method=HD_METHOD_DFT, series_id=0,
            sources=([SOURCE_MEASUREMENTS] if circuit == CIRCUIT_PP
                     else [MODEL_TYPE_KOREN]),
            pa_max=NO_PA_LIMIT_W, screen_resistor=self.RESISTOR,
            amp_steps=2, ra_steps=2, **self.STAGES[circuit])
        fields.update(overrides)
        params = AmpParams(**fields)
        result = _engine(model, points=points).analyze(params)
        dist = (result.pp_dist if circuit == CIRCUIT_PP
                else next(iter(result.per_source.values())).dist)
        assert dist is not None
        verified = run_verification(
            VerifyRequest(
                circuit=circuit, tube_type="EL84", topology=TOPOLOGY_PENTODE,
                points=points, model=model, ub=params.ub,
                ug1_bias=params.ug1_bias, half_swing=params.half_swing,
                ug2=params.ug2_filter, **stage_fields_from_analysis(params)),
            workdir=str(workdir))
        assert verified.runs, verified.warnings
        return dist, verified.runs[0]

    @pytest.mark.parametrize("bypassed", [False, True])
    @pytest.mark.parametrize("circuit", sorted(SCREEN_RESISTOR_CIRCUITS))
    def test_engine_and_ltspice_agree(
        self, el84, tmp_path: Path, circuit: str, bypassed: bool,
    ) -> None:
        dist, run = self._both(el84, circuit, tmp_path,
                               screen_bypass=bypassed)
        assert run.thd_pct == pytest.approx(dist["thd"], rel=_THD_REL)
        assert run.pout_fund_mw == pytest.approx(
            dist["pout_fund_mw"], rel=_POUT_REL)
        assert 0.0 < dist["thd"] < 70.0 and dist["pout_fund_mw"] > 0.0

    def test_the_capacitor_changes_what_both_compute(
        self, el84, tmp_path: Path,
    ) -> None:
        """Discriminates a netlist or an engine that leaves the resistor
        out, or treats it as bypassed: at this resistor the capacitor
        is worth half the power."""
        following, run_following = self._both(
            el84, CIRCUIT_SE_XFMR, tmp_path / "following")
        held, run_held = self._both(
            el84, CIRCUIT_SE_XFMR, tmp_path / "held", screen_bypass=True)
        assert following["pout_fund_mw"] < 0.6 * held["pout_fund_mw"]
        assert run_following.pout_fund_mw < 0.6 * run_held.pout_fund_mw
        assert following["thd"] < held["thd"] / 2.0
        assert run_following.thd_pct < run_held.thd_pct / 2.0

    def test_with_a_cathode_winding(self, el84, tmp_path: Path) -> None:
        """The screen current follows the grid-to-cathode voltage, and
        the cathode moves with the output."""
        dist, run = self._both(el84, CIRCUIT_PP, tmp_path,
                               cathode_winding=0.1, screen_resistor=4.7,
                               half_swing=20.0)
        assert run.thd_pct == pytest.approx(dist["thd"], rel=_THD_REL)
        assert run.pout_fund_mw == pytest.approx(
            dist["pout_fund_mw"], rel=_POUT_REL)

    def test_behind_a_tap(self, el84, tmp_path: Path) -> None:
        dist, run = self._both(el84, CIRCUIT_PP, tmp_path,
                               ul_tap=0.43, screen_resistor=1.0)
        assert run.thd_pct == pytest.approx(dist["thd"], rel=_THD_REL)
        assert run.pout_fund_mw == pytest.approx(
            dist["pout_fund_mw"], rel=_POUT_REL)
