"""The cathode follower as a stage with all of its output fed back.

A follower is the limit of the winding model: the whole load sits in the
cathode, so the grid sees the drive less the entire output. Its bias is
the grid-to-cathode voltage at rest (the cathode itself stands tens of
volts above ground), its swing is the drive against ground, and its load
is the cathode resistor at rest and that resistor in parallel with the
external load for the signal.

The closed forms below are written from the circuit of a linear triode
(ia = S*ugk + uak/Ri) and from nothing in the code under test; linear
interpolation of its "measured" points is exact, so both the path on
measured curves and the path through a model have to hit them. Real
tubes are then checked the two ways against each other and against
LTspice.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pytest

import lm19.amp_stage as amp_stage
import lm19.optimizer as optimizer
import lm19.optimizer_point as optimizer_point
from lm19.amp_engine import (
    WARN_COUPLING_NEEDS_MODEL,
    WARN_COUPLING_NOT_APPLICABLE,
    AmplifierEngine,
    AmpParams,
)
from lm19.amp_summaries import follower_summary
from lm19.amplifier import (
    FOLLOWER_COUPLING,
    KEY_GRID_CATHODE,
    KEY_LOAD_CURRENT,
    NO_COUPLING,
    CathodeFollowerLoadLine,
    CoupledStageModel,
    StageCoupling,
    TransformerLoadLine,
    build_stage_load_line,
    compute_distortion,
    compute_distortion_chebyshev,
    compute_distortion_dft,
    compute_stage_params,
    find_intersections,
    find_stage_intersections,
    follower_ac_load,
    follower_rest_voltage,
    windings_need_model,
    wrap_model_for_stage,
)
from lm19.amplifier.constants import (
    BISECT_CONVERGENCE_V,
    CIRCUIT_CF,
    CIRCUIT_SE,
    CIRCUITS,
    DIST_ERR_FOLLOWER_SPARSE,
    HD_METHOD_5POINT,
    HD_METHOD_AUTO,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_DFT,
    SRK_CHECK_OK,
)
from lm19.amplifier.distortion import CurvesOfATube, data_rest_point
from lm19.amplifier.rest_point import _dc_rest_on_level
from lm19.constants import (
    MODEL_TYPE_KOREN,
    SOURCE_MEASUREMENTS,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
)
from lm19.ltspice_verify import (
    VerifyRequest,
    ltspice_available,
    run_verification,
    stage_fields_from_analysis,
)
from lm19.optimizer import OptimizerConstraints
from lm19.tube_sim import quick_pentode, quick_triode
from tests._coupling_stubs import LinearValve

# ── a linear triode as a follower ──
S_MA_V = 2.2
RI_KOHM = 7.5
MU = S_MA_V * RI_KOHM
UB = 260.0
BIAS = -5.5             # grid to cathode, between two measured levels
RK = 12.0
RL = 30.0
R_AC = RK * RL / (RK + RL)
HALF_SWING = 20.0       # drive against ground
LEVELS = [float(g) for g in range(-20, 1)]
UA_GRID = [4.0 * k for k in range(151)]
EXACT = 1e-9
MIN_CURRENT_MA = 0.5
# rest: S*BIAS + ua/RI = (UB - ua)/RK
UA_REST = (UB / RK - S_MA_V * BIAS) / (1.0 / RI_KOHM + 1.0 / RK)
IA_REST = (UB - UA_REST) / RK
# signal: the grid gets the drive less the output
_DENOMINATOR = S_MA_V + 1.0 / RI_KOHM + 1.0 / R_AC
GAIN = S_MA_V / _DENOMINATOR
NO_PA_LIMIT_W = 1000.0


def _ua_at(drive: float) -> float:
    return UA_REST - S_MA_V * (drive - BIAS) / _DENOMINATOR


def _ia_at(drive: float) -> float:
    return IA_REST - (_ua_at(drive) - UA_REST) / R_AC


def _valve() -> LinearValve:
    valve = LinearValve(S_MA_V, RI_KOHM, screen_mu=1.0)
    valve.topology = TOPOLOGY_TRIODE
    return valve


def _measured() -> List[Dict]:
    valve = _valve()
    return [{"ug1": g, "ua": ua, "ia": max(valve.ia(ua, g), 0.0)}
            for g in LEVELS for ua in UA_GRID]


def _line() -> CathodeFollowerLoadLine:
    return CathodeFollowerLoadLine(ub=UB, rk=RK, rl=RL)


def _stage_model(origin: Optional[float] = None):
    """The follower's stage model; its drive is counted from the rest
    point — the one the code finds, or ``origin`` handed in."""
    if origin is None:
        origin = follower_rest_voltage(_valve(), _line(), BIAS, 0.0)
    return wrap_model_for_stage(
        _valve(), FOLLOWER_COUPLING, ub=origin, ug2_supply=0.0)


class TestTheNumbersOfTheExample:

    def test_the_closed_form_is_a_follower(self) -> None:
        assert GAIN == pytest.approx(
            MU * R_AC / (RI_KOHM + (MU + 1.0) * R_AC))
        assert 0.85 < GAIN < 0.95
        # the tube's own equation holds at rest
        assert S_MA_V * BIAS + UA_REST / RI_KOHM == pytest.approx(IA_REST)
        # the cathode stands far above ground, the bias is a few volts
        assert UB - UA_REST > 90.0
        assert BIAS not in LEVELS


class TestCouplingOfAFollower:

    def test_all_of_the_output_and_nothing_else(self) -> None:
        coupling = FOLLOWER_COUPLING
        assert (coupling.beta, coupling.kappa) == (1.0, 0.0)
        assert (coupling.load_scale, coupling.dc_scale,
                coupling.total_turns) == (1.0, 1.0, 1.0)
        assert not coupling.is_identity
        assert NO_COUPLING.is_identity and not NO_COUPLING.follower

    @pytest.mark.parametrize("windings", [
        {"screen_tap": 0.4}, {"cathode_winding": 0.1},
        {"screen_tap": -0.2, "cathode_winding": 0.2},
    ])
    def test_a_follower_has_no_windings(self, windings: Dict) -> None:
        with pytest.raises(ValueError):
            StageCoupling(follower=True, **windings)
        with pytest.raises(ValueError):
            build_stage_load_line(CIRCUIT_CF, UB, 0.0, cf_rk=RK, cf_rl=RL,
                                  coupling=StageCoupling(**windings))

    @pytest.mark.parametrize("is_triode", (True, False))
    def test_the_measured_curves_stay_valid(self, is_triode: bool) -> None:
        """The screen is held on the cathode: nothing moves against it."""
        assert not windings_need_model(FOLLOWER_COUPLING, is_triode=is_triode)

    @pytest.mark.parametrize("coupling", (None, NO_COUPLING, FOLLOWER_COUPLING))
    def test_the_line_of_a_follower(self, coupling) -> None:
        line = build_stage_load_line(
            CIRCUIT_CF, UB, 99.0, ra_dc=5.0, cf_rk=RK, cf_rl=RL,
            coupling=coupling)
        assert isinstance(line, CathodeFollowerLoadLine)
        assert isinstance(line, TransformerLoadLine)
        assert (line.ra_dc, line.ra_ac) == (RK, pytest.approx(R_AC))
        assert (line.feedback, line.feedback_at_rest) == (1.0, True)
        assert (line.rk, line.rl) == (RK, RL)

    def test_signal_load(self) -> None:
        assert follower_ac_load(RK, RL) == pytest.approx(R_AC)
        assert follower_ac_load(RK, 0.0) == RK          # no external load
        assert follower_ac_load(RK, -1.0) == RK
        assert follower_ac_load(0.0, RL) == 0.0

    def test_the_stage_model_takes_the_whole_output_back(self) -> None:
        stage = _stage_model(origin=UA_REST)
        assert isinstance(stage, CoupledStageModel)
        assert (stage.beta, stage.kappa) == (1.0, 0.0)
        # at rest the drive IS the bias; a volt of output is a volt off
        assert stage.grid_voltage(UA_REST, BIAS) == pytest.approx(BIAS)
        assert stage.grid_voltage(UA_REST + 3.0, BIAS) == pytest.approx(
            BIAS + 3.0)


class TestRestPoint:

    def test_from_the_tube(self) -> None:
        """Found by bisection, to its convergence limit — a fraction of
        a millivolt of bias on a stage that takes all of it back."""
        found = follower_rest_voltage(_valve(), _line(), BIAS, 0.0)
        assert found == pytest.approx(UA_REST, abs=BISECT_CONVERGENCE_V)
        # another line (the signal load at rest, no feedback into the
        # bias) is volts away
        assert abs(follower_rest_voltage(
            _valve(), CathodeFollowerLoadLine(UB, R_AC, 0.0), BIAS, 0.0)
            - UA_REST) > 10.0

    def test_no_crossing_leaves_the_supply(self) -> None:
        """A bias the tube is cut off at draws nothing through Rk."""
        assert follower_rest_voltage(_valve(), _line(), -200.0, 0.0) == UB

    def test_from_the_measured_curves(self) -> None:
        rest = data_rest_point(_measured(), _line(), BIAS)
        assert rest is not None
        assert rest[0] == pytest.approx(UA_REST, rel=EXACT)
        assert rest[1] == pytest.approx(IA_REST, rel=EXACT)

    def test_it_lies_between_the_measured_levels(self) -> None:
        """Read off the curve of the nearest measured level alone it is
        another point — and referred to the supply (as a cathode winding
        is) it would be nowhere near."""
        line = _line()
        for level in (max(u for u in LEVELS if u < BIAS),
                      min(u for u in LEVELS if u > BIAS)):
            nearest = _dc_rest_on_level(CurvesOfATube(_measured()), level, UB, line.ra_dc)
            assert nearest is not None
            assert abs(nearest.ia - IA_REST) > 0.3
        as_winding = TransformerLoadLine(
            UB, ra_dc=RK, ra_ac=R_AC, feedback=1.0)
        other = data_rest_point(_measured(), as_winding, BIAS)
        assert other is None or abs(other[0] - UA_REST) > 20.0


class TestStagePoints:

    def _live(self, points: List[Dict]) -> List[Dict]:
        return [p for p in points if p["ia"] > MIN_CURRENT_MA]

    def _check(self, points: List[Dict], volts: float) -> None:
        """``volts`` — how closely the crossings are located."""
        live = self._live(points)
        assert len(live) >= 8
        for p in live:
            level = p[KEY_GRID_CATHODE]
            # the drive of a level, counted from the rest point
            assert p["ug1"] == pytest.approx(
                level - (p["ua"] - UA_REST), rel=1e-6, abs=1e-6)
            assert p["ua"] == pytest.approx(_ua_at(p["ug1"]), abs=volts)
            assert p["ia"] == pytest.approx(
                _ia_at(p["ug1"]), abs=volts / R_AC)
            assert KEY_LOAD_CURRENT not in p or p[KEY_LOAD_CURRENT] == (
                pytest.approx(p["ia"]))
        drives = [p["ug1"] for p in live]
        grids = [p[KEY_GRID_CATHODE] for p in live]
        # the drive runs ten times as far as the grid does
        assert (drives[-1] - drives[0]) == pytest.approx(
            (grids[-1] - grids[0]) / (1.0 - GAIN), abs=2.0 * volts)
        assert 1.0 / (1.0 - GAIN) > 8.0
        assert drives[-1] - drives[0] > 100.0

    def test_on_measured_curves(self) -> None:
        """Interpolation of a linear tube is exact."""
        found = find_intersections(_measured(), _line(), ug1_bias=BIAS)
        assert {p[KEY_GRID_CATHODE] for p in self._live(found)} <= set(LEVELS)
        self._check(found, volts=1e-6)

    def test_through_the_model(self) -> None:
        """A follower is steep along the anode voltage — its whole
        transconductance: a crossing a millivolt off reads microamps
        off. The working line it is met on runs through the rest point
        the bisection found, to its convergence limit."""
        found = find_stage_intersections(
            _stage_model(origin=UA_REST), _line(), LEVELS, ug2=0.0,
            ua_range=(0.1, UB), ug1_bias=BIAS)
        self._check(found, volts=BISECT_CONVERGENCE_V)
        # ... and the points lie on ONE straight line far closer than
        # that: the scatter of the crossings themselves
        live = sorted(self._live(found), key=lambda p: p["ug1"])
        drive = np.array([p["ug1"] for p in live])
        current = np.array([p["ia"] for p in live])
        fit = np.polyfit(drive, current, 1)
        assert np.max(np.abs(np.polyval(fit, drive) - current)) < 1e-7

    @pytest.mark.parametrize("through_model", (False, True))
    def test_the_drive_at_rest_is_the_bias(self, through_model: bool) -> None:
        """Not the grid-to-ground voltage, which is higher by the
        cathode's ninety-odd volts."""
        if through_model:
            found = find_stage_intersections(
                _stage_model(), _line(), LEVELS, ug2=0.0,
                ua_range=(0.1, UB), ug1_bias=BIAS)
        else:
            found = find_intersections(_measured(), _line(), ug1_bias=BIAS)
        live = sorted(self._live(found), key=lambda p: p["ua"])
        at_rest = float(np.interp(
            UA_REST, [p["ua"] for p in live], [p["ug1"] for p in live]))
        assert at_rest == pytest.approx(BIAS, abs=BISECT_CONVERGENCE_V)
        assert BIAS + (UB - UA_REST) - at_rest > 90.0


class TestPowerAndDistortion:

    def _expected_mw(self) -> float:
        swing_v = 2.0 * HALF_SWING * GAIN       # output, peak to peak
        return swing_v ** 2 / (8.0 * R_AC)

    def test_on_measured_curves(self) -> None:
        found = find_intersections(_measured(), _line(), ug1_bias=BIAS)
        dist = compute_distortion(found, ug1_bias=BIAS,
                                  half_swing=HALF_SWING, ub=UB)
        assert dist is not None
        assert dist["pout_mw"] == pytest.approx(self._expected_mw(), rel=1e-6)
        assert dist["thd"] < 1e-6
        assert dist["ia_0"] == pytest.approx(IA_REST, rel=1e-6)
        assert dist["ua_0"] == pytest.approx(UA_REST, rel=1e-6)

    def test_through_the_model(self) -> None:
        dist = compute_distortion_dft(
            _stage_model(), _line(), ug1_bias=BIAS, half_swing=HALF_SWING,
            ug2=0.0, ub=UB)
        assert dist is not None
        assert dist["pout_mw"] == pytest.approx(self._expected_mw(), rel=1e-4)
        assert dist["thd"] < 1e-3

    def test_the_series_line_would_give_another_power(self) -> None:
        """Rk + Rl in series and no feedback: the stage the follower
        used to be computed as."""
        series = S_MA_V * RI_KOHM * (RK + RL) / (RI_KOHM + RK + RL)
        assert abs(series - GAIN) > 5.0


class TestStageParameters:
    """Gain and output resistance of the stage; gm, ra and mu stay the
    tube's own."""

    ZOUT = (RI_KOHM / (MU + 1.0)) * RK / (RI_KOHM / (MU + 1.0) + RK)

    def _check(self, got: Optional[Dict], rel: float) -> None:
        assert got is not None
        assert got["gain"] == pytest.approx(GAIN, rel=rel)
        assert got["zout"] == pytest.approx(self.ZOUT, rel=rel)
        assert got["df"] == pytest.approx(RL / self.ZOUT, rel=rel)
        assert got["gm"] == pytest.approx(S_MA_V, rel=rel)
        assert got["ra"] == pytest.approx(RI_KOHM, rel=rel)
        assert got["mu"] == pytest.approx(MU, rel=rel)

    def test_from_measured_curves(self) -> None:
        # The readings where the valve conducts: a linear valve's curve
        # bends into a corner where its current reaches zero, which no
        # tube has, and the slope along the anode — read off the levels
        # around the rest point, the corner of one of them inside the
        # readings around it — would carry that corner.
        points = [p for p in _measured() if p["ia"] > 0.0]
        found = find_intersections(points, _line(), ug1_bias=BIAS)
        got = compute_stage_params(found, _line(), ug1_bias=BIAS,
                                   points=points)
        self._check(got, rel=0.02)

    def test_from_srk(self) -> None:
        found = find_intersections(_measured(), _line(), ug1_bias=BIAS)
        got = compute_stage_params(
            found, _line(), ug1_bias=BIAS,
            srk={"s": S_MA_V, "r": RI_KOHM, "k": MU})
        self._check(got, rel=1e-9)

    def test_from_the_stage_model(self) -> None:
        """A stage model has the feedback in its own slopes; it is not
        applied a second time, and the tube's parameters are still what
        comes out."""
        stage = _stage_model()
        found = find_stage_intersections(
            stage, _line(), LEVELS, ug2=0.0, ua_range=(0.1, UB),
            ug1_bias=BIAS)
        got = compute_stage_params(found, _line(), ug1_bias=BIAS,
                                   model=stage, model_ug2=0.0)
        self._check(got, rel=1e-4)

    def test_from_the_bare_model(self) -> None:
        found = find_intersections(_measured(), _line(), ug1_bias=BIAS)
        got = compute_stage_params(found, _line(), ug1_bias=BIAS,
                                   model=_valve(), model_ug2=0.0)
        self._check(got, rel=1e-4)

    def test_without_an_external_load(self) -> None:
        line = CathodeFollowerLoadLine(ub=UB, rk=RK, rl=0.0)
        found = find_intersections(_measured(), line, ug1_bias=BIAS)
        got = compute_stage_params(
            found, line, ug1_bias=BIAS,
            srk={"s": S_MA_V, "r": RI_KOHM, "k": MU})
        assert got["gain"] == pytest.approx(
            MU * RK / (RI_KOHM + (MU + 1.0) * RK))
        assert got["zout"] == pytest.approx(self.ZOUT)
        assert got["df"] is None

    def test_srk_is_checked_against_the_tube(self) -> None:
        points = _measured()
        found = find_intersections(points, _line(), ug1_bias=BIAS)
        got = compute_stage_params(
            found, _line(), ug1_bias=BIAS, points=points,
            srk={"s": S_MA_V, "r": RI_KOHM, "k": MU})
        assert got["srk_check"] == SRK_CHECK_OK


# ── real tubes ──
REAL_UB = 250.0
REAL_BIAS = -6.0
REAL_RK, REAL_RL = 10.0, 20.0
REAL_SWING = 30.0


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


def _follower(**overrides: object) -> AmpParams:
    fields: Dict[str, object] = dict(
        circuit=CIRCUIT_CF, ub=REAL_UB, ug1_bias=REAL_BIAS, cf_rk=REAL_RK,
        cf_rl=REAL_RL, half_swing=REAL_SWING, hd_method=HD_METHOD_AUTO,
        series_id=0, sources=[SOURCE_MEASUREMENTS], pa_max=NO_PA_LIMIT_W)
    fields.update(overrides)
    return AmpParams(**fields)


def _codes(result: object) -> Set[str]:
    return {w["code"] for source in result.per_source.values()
            for w in source.warnings}


class TestEngine:

    def test_the_stage_is_assembled_as_a_follower(
        self, triode, monkeypatch,
    ) -> None:
        model, points = triode
        wraps: List[Tuple] = []
        lines: List[Tuple] = []
        real_wrap = amp_stage.wrap_model_for_stage
        real_line = amp_stage.build_stage_load_line

        def wrap(tube, coupling, *, ub, ug2_supply, **rest):
            wraps.append((coupling, ub))
            return real_wrap(tube, coupling, ub=ub, ug2_supply=ug2_supply,
                             **rest)

        def line(circuit, ub, ra, **kwargs):
            lines.append((circuit, kwargs["cf_rk"], kwargs["cf_rl"],
                          kwargs.get("coupling")))
            return real_line(circuit, ub, ra, **kwargs)

        monkeypatch.setattr(amp_stage, "wrap_model_for_stage", wrap)
        monkeypatch.setattr(amp_stage, "build_stage_load_line", line)
        result = _engine(points, model).analyze(
            _follower(sources=[MODEL_TYPE_KOREN]))
        rest = follower_rest_voltage(
            model, CathodeFollowerLoadLine(REAL_UB, REAL_RK, REAL_RL),
            REAL_BIAS, 0.0)
        assert wraps and {w[0] for w in wraps} == {FOLLOWER_COUPLING}
        # the drive is counted from the rest point, not from the supply
        assert {round(w[1], 6) for w in wraps} == {round(rest, 6)}
        assert REAL_UB - rest > 40.0
        assert lines and {entry[:3] for entry in lines} == {
            (CIRCUIT_CF, REAL_RK, REAL_RL)}
        assert isinstance(result.load_line, CathodeFollowerLoadLine)

    def test_model_and_measured_curves_agree(self, triode) -> None:
        model, points = triode
        by_model = _engine(points, model).analyze(_follower(
            sources=[MODEL_TYPE_KOREN])).per_source[MODEL_TYPE_KOREN]
        by_curves = _engine(points).analyze(_follower(
            hd_method=HD_METHOD_5POINT)).per_source[SOURCE_MEASUREMENTS]
        assert by_model.method_used == HD_METHOD_DFT
        assert by_model.dist is not None and by_curves.dist is not None
        assert by_curves.dist["pout_mw"] == pytest.approx(
            by_model.dist["pout_mw"], rel=0.03)
        assert by_curves.stage["gain"] == pytest.approx(
            by_model.stage["gain"], rel=0.02)
        assert by_curves.stage["zout"] == pytest.approx(
            by_model.stage["zout"], rel=0.05)
        assert 0.85 < by_model.stage["gain"] < 1.0
        assert 0.0 < by_model.dist["thd"] < 5.0

    def test_the_tube_keeps_its_parameters(self, triode) -> None:
        model, points = triode
        stage = _engine(points, model).analyze(_follower(
            sources=[MODEL_TYPE_KOREN])).per_source[MODEL_TYPE_KOREN].stage
        # a 12AU7: kilohms and an amplification factor near twenty
        assert stage["ra"] > 4.0 and 12.0 < stage["mu"] < 25.0
        # ... while the stage is a follower
        assert stage["zout"] < 0.6

    def test_what_stands_where_against_ground(self, triode) -> None:
        model, points = triode
        source = _engine(points, model).analyze(_follower(
            sources=[MODEL_TYPE_KOREN])).per_source[MODEL_TYPE_KOREN]
        summary = source.follower
        gain = source.stage["gain"]
        # a follower has no windings to report
        assert source.windings is None
        assert summary["load_dc_kohm"] == REAL_RK
        assert summary["load_ac_kohm"] == pytest.approx(
            follower_ac_load(REAL_RK, REAL_RL))
        # the cathode stands on its resistor, the grid a bias below it
        assert summary["cathode_rest_v"] == pytest.approx(
            source.dist["ia_0"] * REAL_RK, rel=0.01)
        assert summary["ugk_rest_v"] == pytest.approx(REAL_BIAS, abs=0.01)
        assert summary["grid_ground_rest_v"] == pytest.approx(
            REAL_BIAS + summary["cathode_rest_v"])
        assert summary["cathode_rest_v"] > 40.0
        # the drive comes out at the cathode, a little of it at the grid
        assert summary["half_swing"] == REAL_SWING
        out_swing = summary["out_pos_v"] - summary["out_neg_v"]
        grid_swing = summary["ugk_pos_v"] - summary["ugk_neg_v"]
        assert out_swing == pytest.approx(2.0 * REAL_SWING * gain, rel=0.03)
        assert out_swing + grid_swing == pytest.approx(
            2.0 * REAL_SWING, rel=1e-6)
        assert summary["out_rest_v"] == pytest.approx(
            summary["cathode_rest_v"], abs=0.05)
        assert summary["out_neg_v"] < summary["out_rest_v"] < (
            summary["out_pos_v"])

    def test_without_a_swing_only_the_rest_is_known(self, triode) -> None:
        model, points = triode
        engine, asked = _engine(points, model), _follower()
        stage = engine._stage(
            SOURCE_MEASUREMENTS, asked, points, engine._make_load_line(asked))
        assert stage.model is not None
        rest_only = follower_summary(stage, None)
        assert set(rest_only) == {
            "load_dc_kohm", "load_ac_kohm", "load_share", "cathode_rest_v",
            "ugk_rest_v", "grid_ground_rest_v"}

    @pytest.mark.parametrize("circuit", sorted(CIRCUITS - {CIRCUIT_CF}))
    def test_no_other_stage_has_the_summary(
        self, triode, circuit: str,
    ) -> None:
        model, points = triode
        result = _engine(points, model).analyze(_follower(
            circuit=circuit, ra=20.0, pp_raa=40.0, half_swing=4.0))
        assert all(source.follower is None
                   for source in result.per_source.values())

    def test_the_rest_point_sits_on_the_cathode_resistor(
        self, triode,
    ) -> None:
        model, points = triode
        for engine in (_engine(points, model), _engine(points)):
            view = engine.compute_working_line(_follower())
            assert view.q_ia == pytest.approx(
                (REAL_UB - view.q_ua) / REAL_RK, rel=0.01)
            at_bias = min(view.intersections,
                          key=lambda p: abs(p["ug1"] - REAL_BIAS))
            assert KEY_GRID_CATHODE in at_bias

    def test_a_pentode_follower_needs_no_model(self, pentode) -> None:
        """Its screen is held on the cathode, as it was measured."""
        model, points = pentode
        params = _follower(ub=300.0, ug1_bias=-7.0, cf_rk=2.0, cf_rl=4.0,
                           ug2_filter=250.0, hd_method=HD_METHOD_5POINT,
                           half_swing=None)
        by_curves = _engine(points, is_triode=False).analyze(params)
        source = by_curves.per_source[SOURCE_MEASUREMENTS]
        assert source.dist is not None
        assert WARN_COUPLING_NEEDS_MODEL not in _codes(by_curves)
        by_model = _engine(points, model, is_triode=False).analyze(_follower(
            ub=300.0, ug1_bias=-7.0, cf_rk=2.0, cf_rl=4.0,
            ug2_filter=250.0, half_swing=source.dist["half_swing"],
            sources=[MODEL_TYPE_KOREN]))
        reference = by_model.per_source[MODEL_TYPE_KOREN]
        assert source.dist["pout_mw"] == pytest.approx(
            reference.dist["pout_mw"], rel=0.05)
        assert source.stage["gain"] == pytest.approx(
            reference.stage["gain"], rel=0.03)

    def test_windings_set_on_the_panel_are_reported_and_left_out(
        self, triode,
    ) -> None:
        model, points = triode
        engine = _engine(points, model)
        plain = engine.analyze(_follower(sources=[MODEL_TYPE_KOREN]))
        asked = engine.analyze(_follower(
            sources=[MODEL_TYPE_KOREN], ul_tap=0.4, cathode_winding=0.1))
        assert WARN_COUPLING_NOT_APPLICABLE in _codes(asked)
        assert WARN_COUPLING_NOT_APPLICABLE not in _codes(plain)
        assert (asked.per_source[MODEL_TYPE_KOREN].dist["pout_mw"]
                == plain.per_source[MODEL_TYPE_KOREN].dist["pout_mw"])

    def test_a_small_swing_on_measured_curves_is_refused_aloud(
        self, triode,
    ) -> None:
        """The follower spreads the measured levels over ten times the
        drive: a few volts of it hold one curve. The model has no such
        limit."""
        model, points = triode
        result = _engine(points, model).analyze(_follower(
            half_swing=5.0, sources=[SOURCE_MEASUREMENTS, MODEL_TYPE_KOREN],
            series_id=None))
        measured = result.per_source[SOURCE_MEASUREMENTS]
        modelled = result.per_source[MODEL_TYPE_KOREN]
        assert measured.dist is None
        # a follower's own reason: the remedy is a model, not a scan
        assert measured.dist_error == DIST_ERR_FOLLOWER_SPARSE
        assert modelled.dist is not None and modelled.dist["thd"] > 0.0


class TestMethodsAgreeOnTheModel:
    """5-point and Chebyshev read the stage off its crossings with the
    working line; the sampled solve does not use them. A follower
    distorts by tenths of a percent: crossings scattered by the width
    of a bisection bracket, or a point moved onto the edge of the swing
    window, are errors of that size."""

    REL = 0.03

    @staticmethod
    def _stage(tube: Tuple[object, List[Dict]], ub: float, bias: float,
               rk: float, rl: float, ug2: float):
        model, points = tube
        line = CathodeFollowerLoadLine(ub, rk, rl)
        stage = wrap_model_for_stage(
            model, FOLLOWER_COUPLING,
            ub=follower_rest_voltage(model, line, bias, ug2),
            ug2_supply=ug2)
        measured = sorted({p["ug1"] for p in points})
        levels = [float(v) for v in np.arange(
            measured[0], measured[-1] + 1e-9, 0.5)]
        found = find_stage_intersections(
            stage, line, levels, ug2=ug2, ua_range=(1.0, ub),
            ug1_bias=bias)
        return stage, line, found

    @pytest.mark.parametrize("half_swing", (10.0, 20.0, 40.0))
    def test_triode(self, triode, half_swing: float) -> None:
        stage, line, found = self._stage(
            triode, REAL_UB, REAL_BIAS, REAL_RK, REAL_RL, 0.0)
        sampled = compute_distortion_dft(
            stage, line, ug1_bias=REAL_BIAS, half_swing=half_swing,
            ug2=0.0, ub=REAL_UB)
        fitted = compute_distortion_chebyshev(
            found, ug1_bias=REAL_BIAS, half_swing=half_swing, ub=REAL_UB)
        five = compute_distortion(
            found, ug1_bias=REAL_BIAS, half_swing=half_swing, ub=REAL_UB)
        assert 0.1 < sampled["thd"] < 2.0
        assert fitted["thd"] == pytest.approx(sampled["thd"], rel=self.REL)
        assert fitted["hd2"] == pytest.approx(sampled["hd2"], rel=self.REL)
        assert five["thd"] == pytest.approx(sampled["thd"], rel=self.REL)

    @pytest.mark.parametrize("half_swing", (20.0, 40.0))
    def test_pentode(self, pentode, half_swing: float) -> None:
        stage, line, found = self._stage(
            pentode, 300.0, -7.0, 2.0, 4.0, 250.0)
        sampled = compute_distortion_dft(
            stage, line, ug1_bias=-7.0, half_swing=half_swing,
            ug2=250.0, ub=300.0)
        fitted = compute_distortion_chebyshev(
            found, ug1_bias=-7.0, half_swing=half_swing, ub=300.0)
        assert 0.05 < sampled["thd"] < 1.0
        assert fitted["thd"] == pytest.approx(sampled["thd"], rel=self.REL)
        assert fitted["hd2"] == pytest.approx(sampled["hd2"], rel=self.REL)


class TestOptimizer:

    @staticmethod
    def _constraints(**overrides: object) -> OptimizerConstraints:
        fields: Dict[str, object] = dict(
            circuit=CIRCUIT_CF, cf_rk=REAL_RK, pa_max_w=NO_PA_LIMIT_W,
            hd_method=HD_METHOD_CHEBYSHEV,
            ug1_range=(-10.0, -4.0), ug1_steps=4,
            ra_range=(10.0, 40.0), ra_steps=3, swing_steps=1)
        fields.update(overrides)
        return OptimizerConstraints(**fields)

    def _runs(self, triode) -> Dict[str, object]:
        model, points = triode
        constraints = self._constraints()
        return {
            "curves": optimizer.optimize_measurements(
                points, ub=REAL_UB, constraints=constraints),
            "curves+model": optimizer.optimize_measurements(
                points, ub=REAL_UB, constraints=constraints, model=model),
            "model": optimizer.optimize_model(
                model, self._constraints(
                    ub_range=(REAL_UB, REAL_UB), ub_steps=1),
                ug1_values=sorted({p["ug1"] for p in points})),
        }

    def test_every_route_finds_points(self, triode) -> None:
        for name, result in self._runs(triode).items():
            assert result.error is None, name
            assert len(result.grid_points) >= 8, name
            assert all(0.0 < p.thd < 20.0 for p in result.grid_points), name
            assert {(p.ul_tap, p.cathode_winding)
                    for p in result.grid_points} == {(0.0, 0.0)}, name

    @pytest.mark.parametrize("on_model_grid", (False, True))
    def test_the_stage_model_follows_every_bias(
        self, triode, monkeypatch, on_model_grid: bool,
    ) -> None:
        model, points = triode
        wraps: List[Tuple] = []
        real = optimizer_point.wrap_model_for_stage

        def wrap(tube, coupling, *, ub, ug2_supply):
            wraps.append((coupling, round(ub, 3)))
            return real(tube, coupling, ub=ub, ug2_supply=ug2_supply)

        monkeypatch.setattr(optimizer_point, "wrap_model_for_stage", wrap)
        one_load = dict(ra_range=(20.0, 20.0), ra_steps=1)
        if on_model_grid:
            result = optimizer.optimize_model(
                model, self._constraints(
                    ub_range=(REAL_UB, REAL_UB), ub_steps=1, **one_load),
                ug1_values=sorted({p["ug1"] for p in points}))
        else:
            result = optimizer.optimize_measurements(
                points, ub=REAL_UB, constraints=self._constraints(**one_load),
                model=model)
        assert len(result.grid_points) == 4
        assert {w[0] for w in wraps} == {FOLLOWER_COUPLING}
        origins = {w[1] for w in wraps}
        expected = {round(follower_rest_voltage(
            model, CathodeFollowerLoadLine(REAL_UB, REAL_RK, 20.0),
            bias, 0.0), 3) for bias in (-10.0, -8.0, -6.0, -4.0)}
        assert origins == expected and len(origins) == 4

    def test_refinement_rebuilds_the_stage_where_it_evaluates(
        self, triode, monkeypatch,
    ) -> None:
        """Every point the search tries has a rest point of its own: the
        stage model is built for that bias and that load, not kept from
        the point the search started at."""
        model, points = triode
        constraints = self._constraints()
        best = optimizer.optimize_measurements(
            points, ub=REAL_UB, constraints=constraints, model=model).best
        rests: List[Tuple[float, float]] = []
        tried: List[Tuple[float, float]] = []
        real_rest = optimizer_point.follower_rest_voltage
        real_point = optimizer_point.TubeOnModel.point

        def rest(tube, line, bias, ug2):
            rests.append((round(bias, 9), round(line.rl, 9)))
            return real_rest(tube, line, bias, ug2)

        def point(tube, setting):
            tried.append((round(setting.ug1, 9), round(setting.ra, 9)))
            return real_point(tube, setting)

        monkeypatch.setattr(optimizer_point, "follower_rest_voltage", rest)
        monkeypatch.setattr(optimizer_point.TubeOnModel, "point", point)
        optimizer.refine_optimum(
            best, points, model, constraints,
            ug1_values=sorted({p["ug1"] for p in points}))
        assert rests == tried
        # the search did move, along both axes (the bias starts at the
        # edge of its range and has one way to go)
        assert len({bias for bias, _ in tried}) >= 2
        assert len({load for _, load in tried}) >= 3

    def test_points_on_curves_are_read_at_their_own_bias(
        self, triode, monkeypatch,
    ) -> None:
        _model, points = triode
        biases: List[Optional[float]] = []
        real = optimizer_point.find_intersections

        def spy(pts, line, **kwargs):
            biases.append(kwargs.get("ug1_bias"))
            return real(pts, line, **kwargs)

        monkeypatch.setattr(optimizer_point, "find_intersections", spy)
        optimizer.optimize_measurements(
            points, ub=REAL_UB,
            constraints=self._constraints(ra_range=(20.0, 20.0), ra_steps=1))
        assert sorted(set(biases)) == [-10.0, -8.0, -6.0, -4.0]

    @pytest.mark.parametrize("route", ("curves", "curves+model"))
    def test_the_analysis_reproduces_the_optimum(
        self, triode, route: str,
    ) -> None:
        model, points = triode
        best = self._runs(triode)[route].best
        assert best is not None
        engine = _engine(points, model if route != "curves" else None)
        source = engine.analyze(_follower(
            ub=best.ub, ug1_bias=best.ug1, cf_rl=best.ra,
            half_swing=best.half_swing or None,
            hd_method=HD_METHOD_CHEBYSHEV)).per_source[SOURCE_MEASUREMENTS]
        assert source.dist is not None, source.dist_error
        # (the point says what the load receives, the panel both)
        assert source.dist["pout_mw"] * source.follower["load_share"] == pytest.approx(
            best.pout_mw, rel=0.05)
        assert source.dist["thd"] == pytest.approx(best.thd, rel=0.05)

    @pytest.mark.parametrize("with_model", (True, False))
    def test_refinement_stays_a_follower(
        self, triode, with_model: bool,
    ) -> None:
        model, points = triode
        constraints = self._constraints()
        best = optimizer.optimize_measurements(
            points, ub=REAL_UB, constraints=constraints,
            model=model if with_model else None).best
        # the measured grid levels go along, as the application passes them
        refined = optimizer.refine_optimum(
            best, points, model if with_model else None, constraints,
            ug1_values=sorted({p["ug1"] for p in points}))
        assert refined is not None
        assert 0.0 < refined.thd < 20.0 and refined.pout_mw > 0.0
        assert (refined.ul_tap, refined.cathode_winding) == (0.0, 0.0)
        # ... and the refined point is the stage the analysis computes:
        # a point read off another line or another drive axis is not
        source = _engine(points, model if with_model else None).analyze(
            _follower(ub=refined.ub, ug1_bias=refined.ug1, cf_rl=refined.ra,
                      half_swing=refined.half_swing or None,
                      hd_method=HD_METHOD_CHEBYSHEV)
        ).per_source[SOURCE_MEASUREMENTS]
        assert source.dist is not None, source.dist_error
        assert source.dist["pout_mw"] * source.follower["load_share"] == pytest.approx(
            refined.pout_mw, rel=0.05)
        assert source.dist["thd"] == pytest.approx(refined.thd, rel=0.05)

    def test_refinement_reads_the_curves_at_the_bias_it_tries(
        self, triode, monkeypatch,
    ) -> None:
        """Without a model every trial has its own rest point on the
        measured curves; a fit that clamps a stray bias into its range
        would hide the difference."""
        _model, points = triode
        constraints = self._constraints()
        best = optimizer.optimize_measurements(
            points, ub=REAL_UB, constraints=constraints).best
        asked: List[Optional[float]] = []
        tried: List[float] = []
        real_find = optimizer_point.find_intersections
        real_point = optimizer_point.TubeOnCurves.point

        def find(pts, line, **kwargs):
            asked.append(kwargs.get("ug1_bias"))
            return real_find(pts, line, **kwargs)

        def point(tube, setting):
            tried.append(setting.ug1)
            return real_point(tube, setting)

        monkeypatch.setattr(optimizer_point, "find_intersections", find)
        monkeypatch.setattr(optimizer_point.TubeOnCurves, "point", point)
        optimizer.refine_optimum(best, points, None, constraints)
        assert asked == tried
        assert len(set(tried)) >= 2

    def test_far_cleaner_than_the_resistive_stage(self, triode) -> None:
        _model, points = triode
        follower = optimizer.optimize_measurements(
            points, ub=REAL_UB, constraints=self._constraints()).best
        resistive = optimizer.optimize_measurements(
            points, ub=REAL_UB,
            constraints=self._constraints(circuit=CIRCUIT_SE)).best
        assert follower.thd < 0.5 * resistive.thd


class TestResultLines:

    def test_what_the_panel_says(self, triode) -> None:
        from app.amplifier_report import follower_lines
        model, points = triode
        source = _engine(points, model).analyze(_follower(
            sources=[MODEL_TYPE_KOREN])).per_source[MODEL_TYPE_KOREN]
        lines = follower_lines(source.follower)
        assert len(lines) == 3
        summary = source.follower
        assert f"{REAL_RK:.2f}" in lines[0]
        assert f"{summary['load_ac_kohm']:.2f}" in lines[0]
        assert f"{summary['cathode_rest_v']:+.1f}" in lines[1]
        assert f"{summary['grid_ground_rest_v']:+.1f}" in lines[1]
        assert f"{REAL_BIAS:+.1f}" in lines[1]
        assert f"{REAL_SWING:.1f}" in lines[2]
        assert f"{summary['out_pos_v']:+.1f}" in lines[2]
        assert f"{summary['ugk_neg_v']:+.1f}" in lines[2]
        assert all("%{" not in line and "amp." not in line for line in lines)
        # each number under its own name
        from i18n_setup import t
        assert lines[1] == t(
            "amp.follower_rest_line",
            uk=f"{summary['cathode_rest_v']:+.1f}",
            ug=f"{summary['grid_ground_rest_v']:+.1f}",
            ugk=f"{REAL_BIAS:+.1f}")
        assert lines[2] == t(
            "amp.follower_swing_line", drive=f"{REAL_SWING:.1f}",
            lo=f"{summary['out_neg_v']:+.1f}",
            hi=f"{summary['out_pos_v']:+.1f}",
            gklo=f"{summary['ugk_neg_v']:+.1f}",
            gkhi=f"{summary['ugk_pos_v']:+.1f}")
        assert summary["cathode_rest_v"] - summary["grid_ground_rest_v"] > 1.0
        assert summary["out_pos_v"] - summary["out_neg_v"] > 10.0

    @pytest.mark.parametrize("on_the_model", [True, False])
    def test_where_the_screen_of_a_pentode_stands(self, pentode, on_the_model: bool) -> None:
        """As far above the CATHODE as the tube was measured: with that at 127 V
        the screen stands at 377 V to ground, on a supply of 250, and the panel
        said "Ug2=250V" and no more."""
        from app.amplifier_report import follower_lines
        from i18n_setup import t
        model, points = pentode
        source = _engine(points, model if on_the_model else None, is_triode=False).analyze(_follower(
            ub=250.0, cf_rk=3.0, cf_rl=1.0, ug1_bias=-7.5, half_swing=40.0,
            ug2_filter=250.0)).per_source[SOURCE_MEASUREMENTS]
        cathode = source.follower["cathode_rest_v"]
        assert 100.0 < cathode < 150.0
        assert t("amp.follower_screen_line", ug2="250", ground=f"{250.0 + cathode:.0f}") in follower_lines(source.follower)

    def test_rest_only(self) -> None:
        from app.amplifier_report import follower_lines
        lines = follower_lines({
            "load_dc_kohm": 10.0, "load_ac_kohm": 6.67,
            "cathode_rest_v": 70.4, "ugk_rest_v": -6.0,
            "grid_ground_rest_v": 64.4})
        assert len(lines) == 2

    def test_no_follower_no_lines(self) -> None:
        from app.amplifier_report import follower_lines
        assert follower_lines(None) == [] and follower_lines({}) == []

    def test_the_results_panel_carries_them(self, triode, monkeypatch) -> None:
        import app.amplifier_report as report
        model, points = triode
        source = _engine(points, model).analyze(_follower(
            sources=[MODEL_TYPE_KOREN])).per_source[MODEL_TYPE_KOREN]
        seen: List[object] = []
        monkeypatch.setattr(
            report, "follower_lines",
            lambda follower, dist: seen.append((follower, dist))
            or ["FOLLOWER-MARK"])
        html = report.format_source_results(
            source, NO_PA_LIMIT_W)
        assert len(seen) == 1
        assert seen[0][0] is source.follower and seen[0][1] is source.dist
        assert "FOLLOWER-MARK" in html


@pytest.mark.ltspice
@pytest.mark.skipif(not ltspice_available(),
                    reason="LTspice is not installed here")
class TestAgainstLtspice:
    """The follower in LTspice: the real circuit, its rest point found
    by the simulator, against the analysis."""

    # sampled solve against a transient run; another rest point, load or
    # feedback moves these by tens of percent
    THD_REL = 0.05
    POWER_REL = 0.01
    REST_REL = 0.01

    def _both(self, tube: str, is_triode: bool, workdir: Path,
              **stage: object) -> Tuple[Dict, object, object]:
        model, points = (quick_triode if is_triode else quick_pentode)(tube)
        params = _follower(sources=[model.model_type],
                           hd_method=HD_METHOD_DFT, **stage)
        source = _engine(points, model, is_triode=is_triode).analyze(
            params).per_source[model.model_type]
        assert source.dist is not None, source.dist_error
        verified = run_verification(
            VerifyRequest(
                circuit=CIRCUIT_CF, tube_type=tube,
                topology=TOPOLOGY_TRIODE if is_triode else TOPOLOGY_PENTODE,
                points=points, ub=params.ub, ug1_bias=params.ug1_bias,
                half_swing=params.half_swing, ug2=params.ug2_filter,
                model=model, **stage_fields_from_analysis(params)),
            workdir=str(workdir))
        assert verified.runs, verified.warnings
        return source.dist, source, verified.runs[0]

    @pytest.mark.parametrize("tube, is_triode, stage", [
        ("12AU7", True, dict(half_swing=30.0)),
        ("12AU7", True, dict(cf_rk=22.0, cf_rl=0.0, ug1_bias=-4.0,
                             half_swing=20.0)),
        ("EL84", False, dict(ub=300.0, ug1_bias=-7.0, cf_rk=2.0, cf_rl=4.0,
                             ug2_filter=250.0, half_swing=30.0)),
    ])
    def test_distortion_power_and_rest_current(
        self, tmp_path, tube: str, is_triode: bool, stage: Dict,
    ) -> None:
        dist, source, run = self._both(tube, is_triode, tmp_path, **stage)
        assert run.thd_pct == pytest.approx(dist["thd"], rel=self.THD_REL)
        assert run.pout_fund_mw == pytest.approx(
            dist["pout_fund_mw"], rel=self.POWER_REL)
        # the simulator finds the same rest point from the same bias
        assert run.ia_avg_ma == pytest.approx(
            source.follower["cathode_rest_v"] / source.follower[
                "load_dc_kohm"], rel=self.REST_REL)
        assert 0.0 < dist["thd"] < 5.0
