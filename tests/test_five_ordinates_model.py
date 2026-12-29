"""Five ordinates of a stage that has a model are read off the model.

The method takes the current of a stage at five drive voltages. On
measured curves they are read between the crossings of the load line
with the measured levels — there is nothing else. A stage with a model
has the model: its crossings at the measured levels set the window (the
bias, the swing), and the ordinates are then solved at their own drive
voltages. On the drive axis of a stage with feedback the measured
levels stand far apart, and a straight line between two of them is not
the stage — a cathode follower read that way showed 6 % of distortion
where its spectrum has 2.5 %.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pytest

import lm19.amp_figures as amp_figures
import lm19.amplifier.chebyshev as chebyshev_module
import lm19.amplifier.distortion as distortion_module
import lm19.amplifier.five_ordinates as five_ordinates_module
import lm19.optimizer as optimizer
import lm19.optimizer_point as optimizer_point
from lm19.amp_engine import (
    WARN_HD_FALLBACK_5POINT,
    AmplifierEngine,
    AmpParams,
)
from lm19.amplifier import (
    build_stage_load_line,
    compute_distortion,
    compute_distortion_model,
    find_intersections_model,
    model_ua_ceiling,
)
from lm19.amplifier import sweeps as sweeps_module
from lm19.amplifier.constants import (
    CIRCUIT_CF,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    HD_METHOD_5POINT,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_DFT,
    KEY_HD3_NOT_READ,
)
from lm19.amplifier.distortion import single_ended_figures
from lm19.constants import (
    MODEL_TYPE_KOREN,
    MODEL_UA_MAX_DEFAULT_V,
    MODEL_UA_MIN_V,
    SOURCE_MEASUREMENTS,
)
from lm19.optimizer import OptimizerConstraints
from lm19.tube_sim import quick_pentode, quick_triode
from tests._fixtures import calls_of

pytestmark = [pytest.mark.smoke_analysis]

UB = 300.0
LOAD_KOHM = 4.0
LINE = build_stage_load_line(CIRCUIT_SE, UB, LOAD_KOHM)
# crossings four volts apart: the ordinates at half the swing fall
# midway between them
SPARSE_LEVELS = [-8.0, -4.0, 0.0]
BIAS = -4.0


def _current(grid):
    """Current of the stub tube, mA: a cubic of the grid voltage that
    rises all the way from -8 V to 0."""
    return 60.0 + 8.0 * grid + 0.4 * grid ** 2 + 0.02 * grid ** 3


class _CurrentSource:
    """A tube whose current does not depend on its anode voltage: the
    crossing of any load line at a drive is the cubic itself."""

    def ia(self, ua: float, ug1: float, ug2: float = 0.0) -> float:
        return float(_current(ug1))

    def ia_array(self, ua, ug1, ug2: float = 0.0) -> np.ndarray:
        ua, ug1 = np.broadcast_arrays(
            np.asarray(ua, dtype=float), np.asarray(ug1, dtype=float))
        return _current(ug1) + 0.0 * ua


def _crossings(levels: List[float]) -> List[Dict]:
    return find_intersections_model(_CurrentSource(), LINE, levels)


def _five(bias: float, swing: float) -> Tuple[float, float]:
    """(HD2, HD3) of five ordinates of the cubic itself, per cent."""
    low, high = _current(bias - swing), _current(bias + swing)
    half = _current(bias + swing / 2.0) - _current(bias - swing / 2.0)
    b1 = ((high - low) + half) / 3.0
    b2 = (high + low - 2.0 * _current(bias)) / 4.0
    b3 = ((high - low) - 2.0 * half) / 6.0
    return abs(b2 / b1) * 100.0, abs(b3 / b1) * 100.0


class TestTheOrdinatesAreThoseOfTheModel:

    @pytest.mark.parametrize("swing", [None, 4.0, 3.0, 1.5])
    def test_they_are_the_cubic_itself(self, swing: Optional[float]) -> None:
        dist = compute_distortion_model(
            _CurrentSource(), LINE, _crossings(SPARSE_LEVELS),
            ug1_bias=BIAS, half_swing=swing)
        hd2, hd3 = _five(BIAS, 4.0 if swing is None else swing)
        assert dist["half_swing"] == pytest.approx(
            4.0 if swing is None else swing)
        assert dist["hd2"] == pytest.approx(hd2, rel=1e-4)
        assert dist["hd3"] == pytest.approx(hd3, rel=1e-4)
        assert hd3 > 0.1

    def test_between_the_crossings_they_are_not(self) -> None:
        """Three crossings joined by straight lines have no third
        harmonic to read: it is not read, and THD is HD2 alone."""
        between = compute_distortion(_crossings(SPARSE_LEVELS), ug1_bias=BIAS)
        assert between["hd3"] is None
        assert between[KEY_HD3_NOT_READ] is True
        assert between["thd"] == pytest.approx(between["hd2"])

    def test_a_bias_between_the_levels(self) -> None:
        dist = compute_distortion_model(
            _CurrentSource(), LINE, _crossings(SPARSE_LEVELS),
            ug1_bias=-5.0, half_swing=2.0)
        hd2, hd3 = _five(-5.0, 2.0)
        assert dist["ug1_0"] == pytest.approx(-5.0)
        assert dist["ia_0"] == pytest.approx(_current(-5.0), rel=1e-6)
        assert dist["hd2"] == pytest.approx(hd2, rel=1e-4)
        assert dist["hd3"] == pytest.approx(hd3, rel=1e-4)

    def test_the_window_is_that_of_the_crossings(self) -> None:
        """The swing asked for is held to what the measured levels
        leave around the bias — a model does not widen it."""
        dist = compute_distortion_model(
            _CurrentSource(), LINE, _crossings(SPARSE_LEVELS),
            ug1_bias=-5.0, half_swing=9.0)
        assert dist["half_swing"] == pytest.approx(3.0)
        assert dist["manual_swing_clamped"] is True
        assert dist["requested_half_swing"] == pytest.approx(9.0)
        assert dist["i_max"] == pytest.approx(_current(-2.0), rel=1e-6)

    def test_a_crossing_next_to_an_ordinate_is_not_taken_for_it(self) -> None:
        """A measured level may stand within the matching tolerance of
        an ordinate: the ordinate is still its own."""
        crossings = _crossings(SPARSE_LEVELS)
        # on either side of the ordinate: sorted, one of the two comes
        # before the model's own point
        for offset in (-0.004, 0.004):
            near = dict(_crossings([BIAS + offset])[0])
            near["ia"] += 5.0
            dist = compute_distortion_model(
                _CurrentSource(), LINE, crossings + [near],
                ug1_bias=BIAS, half_swing=2.0)
            assert dist["ia_0"] == pytest.approx(_current(BIAS), rel=1e-6)

    def test_an_ordinate_without_a_crossing_leaves_the_reading_between(
            self, monkeypatch) -> None:
        """The model crosses the line at the upper ordinates only: the five
        are then read between the crossings handed in, as on measured
        curves."""
        crossings = _crossings(SPARSE_LEVELS)
        monkeypatch.setattr(
            five_ordinates_module, "find_intersections_model",
            lambda *args, **kwargs: find_intersections_model(*args, **kwargs)[1:])
        dist = compute_distortion_model(_CurrentSource(), LINE, crossings, ug1_bias=BIAS)
        between = compute_distortion(crossings, ug1_bias=BIAS)
        assert between["hd3"] is None
        assert {name: dist[name] for name in between} == between

    def test_too_few_crossings_are_refused_as_ever(self) -> None:
        assert compute_distortion_model(
            _CurrentSource(), LINE, _crossings([-8.0, 0.0]),
            ug1_bias=BIAS) is None

    def test_the_search_is_given_what_the_stage_was_found_with(
            self, monkeypatch) -> None:
        seen = calls_of(monkeypatch, five_ordinates_module, "find_intersections_model")
        compute_distortion_model(
            _CurrentSource(), LINE, _crossings(SPARSE_LEVELS), ug1_bias=-5.0,
            half_swing=2.0, ug2=123.0, ua_range=(MODEL_UA_MIN_V, 456.0))
        assert len(seen) == 1
        call = seen[0]
        # the five, and the measured levels that are none of them
        assert call["ug1_values"] == pytest.approx([-7.0, -6.0, -5.0, -4.0, -3.0, -8.0, 0.0])
        assert call["load_line"] is LINE
        assert call["ug2"] == 123.0
        assert call["ua_range"] == (MODEL_UA_MIN_V, 456.0)
        assert call["ug1_bias"] == -5.0

# ── the engine ──

TRIODE = quick_triode("12AU7")[0]
PENTODE = quick_pentode("EL84")[0]
TRIODE_LEVELS = [float(g) for g in range(-20, 1)]
PENTODE_LEVELS = [round(-14.0 + k, 1) for k in range(13)]
SCREEN_V = 250.0

FOLLOWER = dict(circuit=CIRCUIT_CF, ub=250.0, cf_rk=22.0, cf_rl=47.0,
                ug1_bias=-6.0)


def _scan(model, levels: List[float], screen: float) -> List[Dict]:
    points: List[Dict] = []
    for level in levels:
        for ua in range(0, 451, 10):
            point = {"ua": float(ua), "ug1": level, "series_id": 0,
                     "ia": model.ia(float(ua), level, screen)}
            if screen:
                point["ug2"] = screen
                point["ig2"] = model.ig2(float(ua), level, screen)
            points.append(point)
    return points


def _engine(model, levels: List[float], screen: float) -> AmplifierEngine:
    engine = AmplifierEngine()
    engine.set_data(_scan(model, levels, screen), is_triode=not screen,
                    series_models={1: model}, series_model_parents={1: 0})
    return engine


@pytest.fixture(scope="module")
def triode_engine() -> AmplifierEngine:
    return _engine(TRIODE, TRIODE_LEVELS, 0.0)


@pytest.fixture(scope="module")
def pentode_engine() -> AmplifierEngine:
    return _engine(PENTODE, PENTODE_LEVELS, SCREEN_V)


def _source(engine: AmplifierEngine, source: str, method: str, screen: float,
            **stage: object):
    result = engine.analyze(AmpParams(
        hd_method=method, series_id=0, sources=[source],
        ug2_filter=screen or None, pa_max=100.0, amp_steps=2, ra_steps=2,
        **stage))
    return result.per_source[source]


class TestTheMethodsAgreeOnAStageWithFeedback:
    """Five ordinates, the polynomial fit and the spectrum of one model
    stage — the same stage."""

    @pytest.mark.parametrize("swing", [10.0, 30.0])
    def test_a_follower(self, triode_engine, swing: float) -> None:
        got = {method: _source(triode_engine, MODEL_TYPE_KOREN, method, 0.0,
                               half_swing=swing, **FOLLOWER).dist
               for method in (HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV,
                              HD_METHOD_DFT)}
        truth = got[HD_METHOD_DFT]
        assert 0.05 < truth["thd"] < 2.0
        for method in (HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV):
            assert got[method]["thd"] == pytest.approx(
                truth["thd"], rel=0.03), method
            assert got[method]["pout_mw"] == pytest.approx(
                truth["pout_mw"], rel=0.01), method

    def test_a_cathode_winding(self, pentode_engine) -> None:
        stage = dict(circuit=CIRCUIT_SE_XFMR, ub=250.0, ra=5.2, ra_dc=0.07,
                     cathode_winding=0.1, ug1_bias=-7.3, half_swing=8.0)
        five = _source(pentode_engine, MODEL_TYPE_KOREN, HD_METHOD_5POINT,
                       SCREEN_V, **stage).dist
        truth = _source(pentode_engine, MODEL_TYPE_KOREN, HD_METHOD_DFT,
                        SCREEN_V, **stage).dist
        assert five["thd"] == pytest.approx(truth["thd"], rel=0.05)
        assert five["pout_mw"] == pytest.approx(truth["pout_mw"], rel=0.01)

    def test_a_plain_stage_between_its_levels(self, pentode_engine) -> None:
        stage = dict(circuit=CIRCUIT_SE, ub=300.0, ra=5.0, ug1_bias=-7.3,
                     half_swing=3.3)
        five = _source(pentode_engine, MODEL_TYPE_KOREN, HD_METHOD_5POINT,
                       SCREEN_V, **stage).dist
        truth = _source(pentode_engine, MODEL_TYPE_KOREN, HD_METHOD_DFT,
                        SCREEN_V, **stage).dist
        assert five["thd"] == pytest.approx(truth["thd"], rel=0.01)


class TestTheOnePlaceTheyAreReadIn:
    """The panel, the sweeps and the optimizer ask one function for the
    figures of a stage."""

    @pytest.mark.parametrize("ua_max, reach", [
        (432.0, 432.0), (None, MODEL_UA_MAX_DEFAULT_V)])
    def test_of_a_stage_with_a_model(self, monkeypatch, ua_max: Optional[float], reach: float) -> None:
        calls = calls_of(monkeypatch, distortion_module, "compute_distortion_model")
        dist = single_ended_figures(
            HD_METHOD_5POINT, _crossings(SPARSE_LEVELS), LINE, BIAS, 3.0,
            ub=UB, model=_CurrentSource(), ug2=7.0, ua_max=ua_max)
        assert dist["hd3"] == pytest.approx(_five(BIAS, 3.0)[1], rel=1e-4)
        assert [(call["ua_range"], call["ug1_bias"], call["half_swing"], call["ug2"], call["ub"])
                for call in calls] == [((MODEL_UA_MIN_V, reach), BIAS, 3.0, 7.0, UB)]

    def test_of_measured_curves(self) -> None:
        crossings = _crossings(SPARSE_LEVELS)
        assert single_ended_figures(HD_METHOD_5POINT, crossings, LINE, BIAS) == compute_distortion(
            crossings, ug1_bias=BIAS)
        # crossings four volts apart leave a swing of three volts too few
        # of them: read between them, the stage is refused
        assert single_ended_figures(HD_METHOD_5POINT, crossings, LINE, BIAS, 3.0, ub=UB) is None


class TestTheEngineReadsThemOffTheModel:

    def test_a_model_source(self, pentode_engine, monkeypatch) -> None:
        calls = calls_of(monkeypatch, amp_figures, "single_ended_figures")
        stage = dict(circuit=CIRCUIT_SE, ub=300.0, ra=5.0, ug1_bias=-7.3,
                     half_swing=3.3)
        source = _source(pentode_engine, MODEL_TYPE_KOREN, HD_METHOD_5POINT,
                         SCREEN_V, **stage)
        assert source.method_used == HD_METHOD_5POINT
        assert len(calls) == 1
        call = calls[0]
        assert call["model"] is PENTODE
        assert (call["ug1_bias"], call["half_swing"]) == (-7.3, 3.3)
        assert (call["ug2"], call["ub"]) == (SCREEN_V, 300.0)
        points = [p for p in pentode_engine._all_points
                  if p["series_id"] == 0]
        assert call["ua_max"] == model_ua_ceiling(points, 300.0)

    def test_measured_curves_are_read_between_their_crossings(
            self, pentode_engine, monkeypatch) -> None:
        calls = calls_of(monkeypatch, amp_figures, "single_ended_figures")
        source = _source(
            pentode_engine, SOURCE_MEASUREMENTS, HD_METHOD_5POINT, SCREEN_V,
            circuit=CIRCUIT_SE, ub=300.0, ra=5.0, ug1_bias=-7.0,
            half_swing=3.0)
        assert source.dist is not None
        assert [(call["model"], call["ug2_filter"]) for call in calls] == [(None, SCREEN_V)]

    def test_a_method_that_refused_falls_back_on_the_model_too(
            self, pentode_engine, monkeypatch) -> None:
        monkeypatch.setattr(
            chebyshev_module, "compute_distortion_chebyshev",
            lambda *args, **kwargs: None)
        calls = calls_of(monkeypatch, amp_figures, "single_ended_figures")
        source = _source(
            pentode_engine, MODEL_TYPE_KOREN, HD_METHOD_CHEBYSHEV, SCREEN_V,
            circuit=CIRCUIT_SE, ub=300.0, ra=5.0, ug1_bias=-7.3,
            half_swing=3.3)
        assert source.method_used == HD_METHOD_5POINT
        assert WARN_HD_FALLBACK_5POINT in {w["code"] for w in source.warnings}
        assert [(call["method"], call["model"]) for call in calls] == [
            (HD_METHOD_CHEBYSHEV, PENTODE), (HD_METHOD_5POINT, PENTODE)]


# ── the sweeps ──

class TestTheSweepsReadThemOffTheModel:

    @pytest.mark.parametrize("with_model", [True, False])
    @pytest.mark.parametrize("sweep", [
        lambda scan, **stage: sweeps_module.sweep_amplitude(
            scan, build_stage_load_line(CIRCUIT_SE, 300.0, 5.0), -7.0, steps=3, **stage),
        lambda scan, **stage: sweeps_module.sweep_ra(
            scan, 300.0, 3.0, 8.0, ug1_bias=-7.0, half_swing=3.0, steps=2, **stage)],
        ids=["over the swing", "over the load"])
    def test_a_sweep_says_how_far_it_searched(self, monkeypatch, sweep, with_model: bool) -> None:
        calls = calls_of(monkeypatch, sweeps_module, "single_ended_figures")
        scan = _scan(PENTODE, PENTODE_LEVELS, SCREEN_V)
        model = PENTODE if with_model else None
        assert sweep(scan, ug2_filter=SCREEN_V, model=model, model_ug2=SCREEN_V)
        assert {(id(call["model"]), call["ua_max"]) for call in calls} == {
            (id(model), model_ua_ceiling(scan, 300.0) if with_model else None)}


# ── the optimizer ──

NO_PA_LIMIT_W = 1000.0
OPT_UB = 250.0


def _constraints(circuit: str, **overrides: object) -> OptimizerConstraints:
    fields: Dict[str, object] = dict(
        circuit=circuit, pa_max_w=NO_PA_LIMIT_W, hd_method=HD_METHOD_5POINT,
        ug1_range=(-10.0, -4.0), ug1_steps=3, ra_range=(15.0, 30.0),
        ra_steps=2, swing_steps=2)
    if circuit == CIRCUIT_CF:
        fields["cf_rk"] = 22.0
    fields.update(overrides)
    return OptimizerConstraints(**fields)


class TestTheOptimizerReadsThemOffTheModel:

    @pytest.mark.parametrize("ua_max", [432.0, None])
    @pytest.mark.parametrize("with_model", [True, False])
    def test_the_dispatcher(self, monkeypatch, with_model: bool,
                            ua_max: Optional[float]) -> None:
        """Off the model only when the crossings are said to be the
        model's — a model at hand next to measured crossings is not
        asked."""
        calls = calls_of(monkeypatch, optimizer_point, "single_ended_figures")
        model = _CurrentSource() if with_model else None
        optimizer_point._compute_dist(
            HD_METHOD_5POINT, _crossings(SPARSE_LEVELS), model, LINE,
            ug1_bias=BIAS, half_swing=3.0, ug2=7.0, ub=UB, model_ua_max=ua_max)
        assert [(call["model"], call["ua_max"], call["ug1_bias"], call["half_swing"],
                 call["ug2"], call["ub"]) for call in calls] == [
            (None if ua_max is None else model, ua_max, BIAS, 3.0, 7.0, UB)]

    @pytest.mark.parametrize("circuit", [CIRCUIT_SE, CIRCUIT_CF])
    def test_a_run_on_a_model(self, monkeypatch, circuit: str) -> None:
        calls = calls_of(monkeypatch, optimizer_point, "_compute_dist")
        result = optimizer.optimize_model(
            TRIODE, _constraints(
                circuit, ub_range=(OPT_UB, OPT_UB), ub_steps=1),
            ug1_values=TRIODE_LEVELS)
        assert result.error is None
        reach = optimizer_point._model_ua_max(OPT_UB, circuit)
        # (the grid asks at an unset swing, the search at swings of its own)
        assert {call["half_swing"] is None for call in calls} == {False, True}
        assert {call["model_ua_max"] for call in calls} == {reach}

    def test_a_run_on_curves_whose_line_the_bias_sets(
            self, monkeypatch) -> None:
        """A follower with a model next to its curves: the crossings are
        the model's, in the grid and in the swing phase."""
        calls = calls_of(monkeypatch, optimizer_point, "_compute_dist")
        result = optimizer.optimize_measurements(
            _scan(TRIODE, TRIODE_LEVELS, 0.0), ub=OPT_UB,
            constraints=_constraints(CIRCUIT_CF), model=TRIODE)
        assert result.error is None
        reach = optimizer_point._model_ua_max(OPT_UB, CIRCUIT_CF)
        # (the grid asks at an unset swing, the search at swings of its own)
        assert {call["half_swing"] is None for call in calls} == {False, True}
        assert {call["model_ua_max"] for call in calls} == {reach}

    @pytest.mark.parametrize("circuit, with_model", [
        (CIRCUIT_SE, True),     # the crossings are those of the curves
        (CIRCUIT_SE, False),
        (CIRCUIT_CF, False),    # a follower with nothing but its curves
    ])
    def test_measured_crossings_are_never_read_off_a_model(
            self, monkeypatch, circuit: str, with_model: bool) -> None:
        calls = calls_of(monkeypatch, optimizer_point, "_compute_dist")
        optimizer.optimize_measurements(
            _scan(TRIODE, TRIODE_LEVELS, 0.0), ub=OPT_UB,
            constraints=_constraints(circuit, ra_range=(15.0, 47.0)),
            model=TRIODE if with_model else None)
        assert calls
        assert {call["model_ua_max"] for call in calls} == {None}
