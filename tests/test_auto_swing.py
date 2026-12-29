"""A swing left unset means the same to every method: as far as the
tube was measured around the bias.

The methods that read the crossings of the load line with the measured
grid levels take the widest symmetric swing those levels leave. A method
that solves the stage from a tube model has no such edge of its own — a
single-ended stage, a transformer stage and a cathode follower are given
the same one, on the DRIVE axis: with feedback in the stage the drive
that reaches a measured grid level lies far beyond it.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import pytest

from lm19 import amp_figures
from lm19.amp_engine import (
    DEFAULT_HALF_SWING_V,
    AmplifierEngine,
    AmpParams,
)
from lm19.amplifier import KEY_GRID_CATHODE, stage_auto_drive_swing
from lm19.amplifier.constants import (
    CIRCUIT_CF,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    HD_METHOD_5POINT,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_DFT,
    MIN_SWING_V,
)
from lm19.constants import SOURCE_MEASUREMENTS
from lm19.tube_sim import quick_pentode, quick_triode
from tests._fixtures import calls_of

UB = 300.0
UG2 = 250.0
NO_PA_LIMIT_W = 1000.0
# (circuit, fields of the request, bias)
Stage = Tuple[str, Dict[str, float], float]
RESISTIVE: Stage = (CIRCUIT_SE, {"ra": 3.0}, -8.0)
TRANSFORMER: Stage = (CIRCUIT_SE_XFMR, {"ra": 5.2, "ra_dc": 0.07}, -8.0)
FOLLOWER: Stage = (CIRCUIT_CF, {"cf_rk": 2.2, "cf_rl": 10.0}, -8.0)
STAGES = (RESISTIVE, TRANSFORMER, FOLLOWER)
STAGE_IDS = ["resistive", "transformer", "follower"]


def _crossings(*drives: float) -> List[Dict]:
    return [{"ug1": drive, "ua": 200.0, "ia": 10.0} for drive in drives]


class TestReachOfTheMeasuredLevels:

    @pytest.mark.parametrize("bias, reach", [
        (-8.0, 4.0),            # the lower side is the short one
        (-5.0, 3.0),            # ... the upper side
        (-7.0, 5.0),            # the middle
    ])
    def test_the_shorter_side(self, bias: float, reach: float) -> None:
        crossings = _crossings(-4.0, -12.0, -2.0, -9.0)
        assert stage_auto_drive_swing(crossings, bias) == pytest.approx(reach)

    @pytest.mark.parametrize("bias", [-12.0, -2.0, -14.0, 0.5])
    def test_a_bias_at_the_edge_or_beyond_leaves_no_room(
        self, bias: float,
    ) -> None:
        assert stage_auto_drive_swing(
            _crossings(-12.0, -7.0, -2.0), bias) is None

    @pytest.mark.parametrize("room, found", [
        (1.5 * MIN_SWING_V, True), (0.5 * MIN_SWING_V, False)])
    def test_the_least_swing_worth_taking(self, room: float,
                                          found: bool) -> None:
        swing = stage_auto_drive_swing(
            _crossings(-12.0, -7.0, -2.0), -2.0 - room)
        assert (swing is not None) is found
        if found:
            assert swing == pytest.approx(room)

    def test_nothing_measured_nothing_to_reach(self) -> None:
        assert stage_auto_drive_swing([], -7.0) is None

    def test_it_is_the_drive_that_counts(self) -> None:
        """Points of a stage with feedback carry the grid-to-cathode
        level beside the drive that reaches it."""
        crossings = [
            {"ug1": drive, KEY_GRID_CATHODE: level, "ua": 200.0, "ia": 10.0}
            for drive, level in ((-40.0, -12.0), (-8.0, -8.0), (30.0, -4.0))]
        assert stage_auto_drive_swing(crossings, -8.0) == pytest.approx(32.0)


def _engine(triode: bool = False) -> Tuple[AmplifierEngine, object]:
    model, points = (quick_triode("12AU7") if triode
                     else quick_pentode("EL84"))
    engine = AmplifierEngine()
    engine.set_data(points, series_labels={}, srk=None, is_triode=triode,
                    series_models={0: model})
    return engine, model


def _params(stage: Stage, **overrides: object) -> AmpParams:
    circuit, loads, bias = stage
    fields: Dict[str, object] = dict(
        circuit=circuit, ub=UB, ug1_bias=bias, half_swing=None,
        ug2_filter=UG2, hd_method=HD_METHOD_DFT, series_id=0,
        sources=[SOURCE_MEASUREMENTS], pa_max=NO_PA_LIMIT_W,
        amp_steps=2, ra_steps=2, **loads)
    fields.update(overrides)
    return AmpParams(**fields)


def _crossings_of(engine: AmplifierEngine, params: AmpParams) -> List[Dict]:
    return engine._stage(
        SOURCE_MEASUREMENTS, params, engine._all_points,
        engine._make_load_line(params)).crossings


def _reach(engine: AmplifierEngine, params: AmpParams) -> float:
    """What the levels of the scan leave around the bias, on the drive
    axis of this stage: read off the crossings the engine itself hands
    to the methods that work on them."""
    drives = [point["ug1"] for point in _crossings_of(engine, params)]
    return min(params.ug1_bias - min(drives), max(drives) - params.ug1_bias)


def _dist(result: object) -> Dict:
    dist = result.per_source[SOURCE_MEASUREMENTS].dist
    assert dist is not None
    return dist


class TestAModelIsDrivenAsFarAsTheTubeWasMeasured:

    @pytest.mark.parametrize("stage", STAGES, ids=STAGE_IDS)
    def test_the_swing_it_takes(self, stage: Stage) -> None:
        engine, _model = _engine()
        params = _params(stage)
        reach = _reach(engine, params)
        taken = _dist(engine.analyze(params))["half_swing"]
        assert taken == pytest.approx(reach)
        # not the figure a model was once given for want of an edge
        assert abs(taken - DEFAULT_HALF_SWING_V) > 0.5

    def test_a_follower_is_driven_far_beyond_its_grid_levels(self) -> None:
        engine, _model = _engine()
        params = _params(FOLLOWER)
        levels = sorted({round(p["ug1"], 1) for p in engine._all_points})
        grid_reach = min(FOLLOWER[2] - levels[0], levels[-1] - FOLLOWER[2])
        taken = _dist(engine.analyze(params))["half_swing"]
        assert taken > 3.0 * grid_reach

    @pytest.mark.parametrize("stage", STAGES, ids=STAGE_IDS)
    def test_the_solver_is_handed_that_swing(
        self, stage: Stage, monkeypatch,
    ) -> None:
        engine, _model = _engine()
        params = _params(stage)
        reach = _reach(engine, params)
        calls = calls_of(monkeypatch, amp_figures, "single_ended_figures")
        engine.analyze(params)
        assert [(call["method"], call["half_swing"]) for call in calls] == [
            (HD_METHOD_DFT, pytest.approx(reach))]

    @pytest.mark.parametrize("stage", STAGES, ids=STAGE_IDS)
    def test_a_swing_that_is_set_is_the_swing(self, stage: Stage) -> None:
        engine, _model = _engine()
        taken = _dist(engine.analyze(_params(stage, half_swing=2.5)))
        assert taken["half_swing"] == 2.5

    @pytest.mark.parametrize("stage", [RESISTIVE, TRANSFORMER],
                             ids=["resistive", "transformer"])
    def test_every_method_takes_the_same(self, stage: Stage) -> None:
        """The bias sits on a measured level: the methods that read the
        crossings and the one that solves the model agree on the swing."""
        engine, _model = _engine()
        on_a_level = -9.0
        assert on_a_level in {p["ug1"] for p in engine._all_points}
        swings = {
            method: _dist(engine.analyze(_params(
                stage, hd_method=method, ug1_bias=on_a_level)))["half_swing"]
            for method in (HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV,
                           HD_METHOD_DFT)}
        assert swings[HD_METHOD_DFT] > 2.0
        assert swings[HD_METHOD_DFT] == pytest.approx(
            swings[HD_METHOD_5POINT])
        assert swings[HD_METHOD_DFT] == pytest.approx(
            swings[HD_METHOD_CHEBYSHEV])

    def test_a_triode_stage_too(self) -> None:
        engine, _model = _engine(triode=True)
        params = _params((CIRCUIT_SE, {"ra": 20.0}, -6.0), ug2_filter=None,
                         ub=250.0)
        taken = _dist(engine.analyze(params))["half_swing"]
        assert taken == pytest.approx(_reach(engine, params))
        assert taken > MIN_SWING_V

    def test_no_room_inside_the_levels_leaves_the_default(
        self, monkeypatch,
    ) -> None:
        """The bias at the lowest crossing: the methods that read the
        crossings give up there; a model still has a stage to solve."""
        engine, _model = _engine()
        params = _params(RESISTIVE)
        edge = min(point["ug1"] for point in _crossings_of(engine, params))
        calls = calls_of(monkeypatch, amp_figures, "single_ended_figures")
        engine.analyze(_params(RESISTIVE, ug1_bias=edge))
        assert [call["half_swing"] for call in calls] == [DEFAULT_HALF_SWING_V]

    @pytest.mark.parametrize("stage", STAGES, ids=STAGE_IDS)
    def test_the_line_on_the_plot_follows(self, stage: Stage) -> None:
        engine, _model = _engine()
        params = _params(stage)
        view = engine.compute_working_line(params)
        assert view.hd is not None
        assert view.hd["half_swing"] == pytest.approx(_reach(engine, params))


class TestTheSwingIsChosenInOnePlace:

    def test_what_the_engine_asks(self, monkeypatch) -> None:
        seen: List[Tuple[List[Dict], float]] = []

        def reach(crossings: List[Dict], bias: float) -> Optional[float]:
            seen.append((crossings, bias))
            return 1.75

        monkeypatch.setattr(amp_figures, "stage_auto_drive_swing", reach)
        engine, _model = _engine()
        params = _params(RESISTIVE)
        crossings = _crossings_of(engine, params)
        result = engine.analyze(params)
        assert _dist(result)["half_swing"] == 1.75
        assert seen[0][1] == RESISTIVE[2]
        assert [p["ug1"] for p in seen[0][0]] == [p["ug1"] for p in crossings]

    def test_a_set_swing_asks_nothing(self, monkeypatch) -> None:
        monkeypatch.setattr(
            amp_figures, "stage_auto_drive_swing",
            lambda *args: pytest.fail("the swing is set"))
        engine, _model = _engine()
        assert _dist(engine.analyze(
            _params(RESISTIVE, half_swing=2.0)))["half_swing"] == 2.0
