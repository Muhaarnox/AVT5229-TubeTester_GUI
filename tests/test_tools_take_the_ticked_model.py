"""The tools around the analysis take the model the analysis takes.

A model fitted to a scan lives in a series of its own: the scan itself
has none. Whatever gives ONE answer for a stage — the pair, the
optimizer, the bias search, the load search — computes it on the model
the user ticked for the analysed series. Asked by the series alone, the
tools found no model for a scan and went on with its measured curves,
and a pair computed on a ticked model was told it had none and lost its
windings.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
from unittest.mock import MagicMock

import pytest

from app.amplifier_controller import AmplifierController
from lm19.amp_engine import (
    WARN_COUPLING_NEEDS_MODEL,
    AmplifierEngine,
    AmpParams,
)
from lm19.amplifier.constants import (
    CIRCUIT_PP,
    CIRCUIT_SE,
    HD_METHOD_AUTO,
)
from lm19.constants import (
    MODEL_TYPE_DEMPWOLF,
    MODEL_TYPE_KOREN,
    SOURCE_MEASUREMENTS,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
)
from lm19.optimizer import OptimizerConstraints
from lm19.tube_sim import quick_pentode, quick_triode
from tests._main_window import stages_auto_q_weighs, window_of_tools

pytestmark = [pytest.mark.smoke_analysis]

# series on the plot: two measured tubes and the models fitted to them
SCAN_SID, OTHER_SID = 0, 1
MODEL_SID, OTHER_MODEL_SID, SECOND_TYPE_SID = 2, 3, 4
SCREEN_V = 250.0
SCREEN_TAP = 0.43


class _ModelOfAnotherType:
    """Stands for a fit of a second type: the lookup reads the type."""

    model_type = MODEL_TYPE_DEMPWOLF
    topology = TOPOLOGY_PENTODE


@pytest.fixture(scope="module")
def tubes() -> Dict[str, Tuple[object, List[Dict]]]:
    return {TOPOLOGY_PENTODE: quick_pentode("EL84"),
            TOPOLOGY_TRIODE: quick_triode("12AU7")}


def _tagged(points: List[Dict], sid: int) -> List[Dict]:
    return [dict(p, series_id=sid) for p in points]


def _engine(tubes, *, models: Dict[int, object],
            parents: Dict[int, int]) -> AmplifierEngine:
    engine = AmplifierEngine()
    engine.set_data(
        _tagged(tubes[TOPOLOGY_PENTODE][1], SCAN_SID)
        + _tagged(tubes[TOPOLOGY_TRIODE][1], OTHER_SID),
        series_labels={}, srk=None, is_triode=False,
        series_models=models, series_model_parents=parents)
    return engine


def _fitted(tubes) -> AmplifierEngine:
    """The scan with a model fitted to it — in a series of its own."""
    return _engine(tubes, models={MODEL_SID: tubes[TOPOLOGY_PENTODE][0]},
                   parents={MODEL_SID: SCAN_SID})


def _fitted_to_the_other_tube(tubes) -> AmplifierEngine:
    return _engine(
        tubes, models={OTHER_MODEL_SID: tubes[TOPOLOGY_PENTODE][0]},
        parents={OTHER_MODEL_SID: OTHER_SID})


def _stage(*sources: str, **fields: object) -> AmpParams:
    base: Dict[str, object] = dict(
        circuit=CIRCUIT_SE, ub=300.0, ra=5.0, ug1_bias=-8.0,
        half_swing=4.0, hd_method=HD_METHOD_AUTO, series_id=SCAN_SID,
        sources=list(sources), ug2_filter=SCREEN_V, pa_max=100.0,
        amp_steps=2)
    base.update(fields)
    return AmpParams(**base)


def _pair(*sources: str, **fields: object) -> AmpParams:
    base: Dict[str, object] = dict(
        circuit=CIRCUIT_PP, pp_raa=8.0, ug1_bias=-11.0, half_swing=6.0)
    base.update(fields)
    return _stage(*sources, **base)


class TestTheTickedModel:

    def test_a_scan_is_computed_on_the_model_ticked_for_it(
        self, tubes,
    ) -> None:
        model = _fitted(tubes).ticked_model(
            _stage(SOURCE_MEASUREMENTS, MODEL_TYPE_KOREN))
        assert model is tubes[TOPOLOGY_PENTODE][0]

    def test_no_model_ticked_means_the_measured_curves(self, tubes) -> None:
        assert _fitted(tubes).ticked_model(
            _stage(SOURCE_MEASUREMENTS)) is None

    def test_the_model_of_another_tube_is_not_taken(self, tubes) -> None:
        assert _fitted_to_the_other_tube(tubes).ticked_model(
            _stage(SOURCE_MEASUREMENTS, MODEL_TYPE_KOREN)) is None

    def test_the_points_of_a_model_come_with_their_model(self, tubes) -> None:
        model = _fitted(tubes).ticked_model(
            _stage(SOURCE_MEASUREMENTS, series_id=MODEL_SID))
        assert model is tubes[TOPOLOGY_PENTODE][0]

    def test_of_two_models_ticked_the_first_answers(self, tubes) -> None:
        second = _ModelOfAnotherType()
        engine = _engine(
            tubes,
            models={MODEL_SID: tubes[TOPOLOGY_PENTODE][0],
                    SECOND_TYPE_SID: second},
            parents={MODEL_SID: SCAN_SID, SECOND_TYPE_SID: SCAN_SID})
        assert engine.ticked_model(_stage(
            SOURCE_MEASUREMENTS, MODEL_TYPE_DEMPWOLF,
            MODEL_TYPE_KOREN)) is second
        assert engine.ticked_model(_stage(
            MODEL_TYPE_KOREN, MODEL_TYPE_DEMPWOLF,
        )) is tubes[TOPOLOGY_PENTODE][0]


class TestAPairOnATickedModelKeepsItsWindings:

    @staticmethod
    def _codes(result) -> set:
        return {w["code"] for w in
                result.per_source[SOURCE_MEASUREMENTS].warnings}

    def test_the_windings_act_on_the_pair(self, tubes) -> None:
        engine = _fitted(tubes)
        params = _pair(SOURCE_MEASUREMENTS, MODEL_TYPE_KOREN,
                       ul_tap=SCREEN_TAP)
        assert engine._stage_coupling(params).screen_tap == SCREEN_TAP
        result = engine.analyze(params)
        assert result.pp_source == MODEL_TYPE_KOREN
        assert WARN_COUPLING_NEEDS_MODEL not in self._codes(result)
        assert result.per_source[SOURCE_MEASUREMENTS].windings is not None

    def test_the_windings_change_its_numbers(self, tubes) -> None:
        engine = _fitted(tubes)
        sources = (SOURCE_MEASUREMENTS, MODEL_TYPE_KOREN)
        plain = engine.analyze(_pair(*sources)).pp_dist
        tapped = engine.analyze(_pair(*sources, ul_tap=SCREEN_TAP)).pp_dist
        # a screen tap takes power off a pentode pair
        assert 0.0 < tapped["pout_mw"] < 0.9 * plain["pout_mw"]

    def test_on_the_measured_curves_they_are_dropped_and_said_so(
        self, tubes,
    ) -> None:
        engine = _fitted(tubes)
        params = _pair(SOURCE_MEASUREMENTS, ul_tap=SCREEN_TAP)
        assert engine._stage_coupling(params).is_identity
        assert WARN_COUPLING_NEEDS_MODEL in self._codes(
            engine.analyze(params))

    def test_the_model_of_another_tube_does_not_carry_them(
        self, tubes,
    ) -> None:
        params = _pair(SOURCE_MEASUREMENTS, MODEL_TYPE_KOREN,
                       ul_tap=SCREEN_TAP)
        assert _fitted_to_the_other_tube(tubes)._stage_coupling(
            params).is_identity

    def test_an_unmatched_pair_has_no_model_of_a_pair(self, tubes) -> None:
        params = _pair(SOURCE_MEASUREMENTS, MODEL_TYPE_KOREN,
                       ul_tap=SCREEN_TAP, pp_matched=False,
                       pp_tube_b_sid=OTHER_SID)
        assert _fitted(tubes)._stage_coupling(params).is_identity


def _host(engine: AmplifierEngine, params: AmpParams) -> AmplifierController:
    return window_of_tools(engine, params, screen=SCREEN_V)


class TestTheToolsOfTheWindow:
    """Each tool is run on a scan with a ticked model and, the twin, on
    the same scan with the measurements alone."""

    TICKED = (SOURCE_MEASUREMENTS, MODEL_TYPE_KOREN)
    CURVES = (SOURCE_MEASUREMENTS,)

    @staticmethod
    def _expected(tubes, sources: Tuple[str, ...]) -> Optional[object]:
        return (tubes[TOPOLOGY_PENTODE][0]
                if MODEL_TYPE_KOREN in sources else None)

    @pytest.mark.parametrize("sources", [TICKED, CURVES])
    def test_the_bias_search(self, tubes, monkeypatch, sources) -> None:
        host = _host(_fitted(tubes), _stage(*sources))
        stages = stages_auto_q_weighs(monkeypatch, host)
        assert len(stages) > 10
        assert {id(stage) for stage in stages} == {id(self._expected(tubes, sources))}

    @pytest.mark.parametrize("sources", [TICKED, CURVES])
    def test_the_load_search(self, tubes, monkeypatch, sources) -> None:
        from lm19 import amp_engine
        host = _host(_fitted(tubes), _stage(*sources))
        seen: Dict[str, object] = {}

        def fake(points, ub, **kwargs):
            seen.update(kwargs)
            # a row to pick (a sweep without one opens a dialog)
            return [{"ra": 4.4, "thd": 1.0}]

        # the button takes the load sweep of the engine
        monkeypatch.setattr(amp_engine, "sweep_ra", fake)
        host.optimize_ra()
        assert seen["model"] is self._expected(tubes, sources)

    @pytest.mark.parametrize("sources", [TICKED, CURVES])
    def test_the_optimizer(self, tubes, monkeypatch, sources) -> None:
        import app.optimize_worker as optimize_worker
        host = _host(_fitted(tubes), _stage(*sources))
        constraints = OptimizerConstraints(circuit=CIRCUIT_SE,
                                           ub_range=(250.0, 350.0))
        host.panel.optimizer_constraints.return_value = (
            constraints)
        seen: Dict[str, object] = {}

        def worker(**kwargs):
            seen.update(kwargs)
            return MagicMock()

        monkeypatch.setattr(optimize_worker, "OptimizeWorker", worker)
        host.optimizer.run()
        expected = self._expected(tubes, sources)
        assert seen["model"] is expected
        assert seen["use_model_path"] is (expected is not None)

    @pytest.mark.parametrize("sources, key", [
        (TICKED, "amp.opt_mode_model"),
        (CURVES, "amp.opt_mode_measurements"),
    ])
    def test_the_mode_line_of_a_single_tube(self, tubes, sources, key: str) -> None:
        params = _stage(*sources)
        host = _host(_fitted(tubes), params)
        # the screen swept over a range of levels (a range of None is a
        # screen held at one level, a line of its own)
        host.panel.optimizer_constraints.return_value = (
            OptimizerConstraints(ub_range=(250.0, 350.0),
                                 ug2_range=(200.0, 300.0)))
        assert host.optimizer.mode_key(params) == key

    @pytest.mark.parametrize("sources, key", [
        (TICKED, "amp.opt_mode_pair_model"),
        (CURVES, "amp.opt_mode_pair_curves"),
    ])
    def test_the_mode_line_of_a_pair(self, tubes, sources, key: str) -> None:
        params = _pair(*sources)
        host = _host(_fitted(tubes), params)
        assert host.optimizer.mode_key(params) == key

    def test_the_model_of_another_tube_serves_no_tool(self, tubes) -> None:
        params = _stage(*self.TICKED)
        host = _host(_fitted_to_the_other_tube(tubes), params)
        assert host.stage.model(params) is None
