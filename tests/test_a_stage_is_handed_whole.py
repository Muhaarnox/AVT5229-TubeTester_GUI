"""The parts of an analysis take the stage they are handed as it is: both tubes of
its pair, the line its signal leaves it on, the levels its tube was measured at.
Each of these can be left out on the way without an error - and the figures of
another stage come out."""

from __future__ import annotations

from typing import Dict, List, Tuple

import pytest

from lm19 import amp_figures
from lm19.amp_engine import AmplifierEngine, AmpParams
from lm19.amp_stage import Stage
from lm19.amplifier import pair_composite
from lm19.amplifier.constants import (
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    HD_METHOD_5POINT,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_DFT,
    LIMIT_CURVE_ENDS,
    LIMIT_DATA,
)
from lm19.analysis import MeasuredSrk, Zone
from lm19.constants import MODEL_TYPE_KOREN, SOURCE_MEASUREMENTS
from lm19.tube_sim import ScanGrid, load_model
from tests._fixtures import calls_of

pytestmark = [pytest.mark.smoke_analysis]

SCREEN_V = 250.0
UB_V = 250.0
SOLVED_TO_V = 0.1


@pytest.fixture(scope="module")
def el84() -> Tuple[object, List[Dict]]:
    """The tube and its scan, wide enough for a stage with a transformer."""
    model = load_model("EL84")
    return model, model.generate_scan(ScanGrid(
        ua=(0, 500, 10), ug1=(-16, 0, 1), ug2=(SCREEN_V, SCREEN_V, 1),
        uh=6.3, ih=0.76))


def _engine(points: List[Dict], other: List[Dict] = (), model: object = None,
            ) -> AmplifierEngine:
    engine = AmplifierEngine()
    engine.set_data(
        [{**p, "series_id": 0} for p in points] + [{**p, "series_id": 1} for p in other],
        is_triode=False, series_models={2: model} if model else None,
        series_model_parents={2: 0})
    return engine


def _params(circuit: str, **asked: object) -> AmpParams:
    return AmpParams(**{**dict(
        circuit=circuit, ub=UB_V, ra=5.2, ra_dc=0.2, pp_raa=8.0, pp_ra_dc=0.1,
        ug1_bias=-7.0, half_swing=5.0, ug2_filter=SCREEN_V, amp_steps=3, ra_steps=3),
        **asked})


def _stage(engine: AmplifierEngine, params: AmpParams, source: str) -> Stage:
    return engine._stage(
        source, params, engine._points_of(params), engine._make_load_line(params))


class TestAPairOfTwo:

    def test_has_no_figures_for_a_reason_of_either_tube(
            self, el84: Tuple[object, List[Dict]], monkeypatch: pytest.MonkeyPatch) -> None:
        """The second tube was scanned no higher than under the bias."""
        points = el84[1]
        cold = [p for p in points if p["ug1"] < -9.0]
        asked = calls_of(monkeypatch, amp_figures, "diagnose_pp_distortion")
        result = _engine(points, cold).analyze(_params(
            CIRCUIT_PP, hd_method=HD_METHOD_5POINT, pp_matched=False, pp_tube_b_sid=1))
        assert result.pp_dist is None
        assert {len(call["points_b"]) for call in asked} == {len(cold)}
        alone = _engine(points).analyze(_params(CIRCUIT_PP, hd_method=HD_METHOD_5POINT))
        assert alone.pp_dist is not None and alone.pp_dist_error is None
        assert result.pp_dist_error

    @pytest.mark.parametrize("method", [HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV])
    def test_is_read_off_the_surfaces_kept_for_the_data(
            self, el84: Tuple[object, List[Dict]], method: str,
            monkeypatch: pytest.MonkeyPatch) -> None:
        """(put together anew at every bias they are most of the time of a search)"""
        points = el84[1]
        engine = _engine(points, [{**p, "ia": 0.9 * p["ia"]} for p in points])
        monkeypatch.setattr(
            pair_composite, "build_pair_surfaces",
            lambda *_a, **_k: pytest.fail("the engine keeps the surfaces of a pair"))
        stage = _stage(engine, _params(
            CIRCUIT_PP, hd_method=method, pp_matched=False, pp_tube_b_sid=1),
            SOURCE_MEASUREMENTS)
        assert amp_figures.figures_of(stage, 5.0, []).dist is not None


class TestTheEndsOfASwing:

    @pytest.mark.parametrize("source", [SOURCE_MEASUREMENTS, MODEL_TYPE_KOREN])
    def test_stand_on_the_line_of_the_signal(
            self, el84: Tuple[object, List[Dict]], source: str) -> None:
        """Where the anode is at its highest and at its lowest by the figures of
        the stage; the line of the tube at rest has its ends elsewhere."""
        model, points = el84
        params = _params(CIRCUIT_SE_XFMR, ub=200.0, ra=7.0, hd_method=(
            HD_METHOD_DFT if source == MODEL_TYPE_KOREN else HD_METHOD_5POINT))
        stage = _stage(_engine(points, model=model), params, source)
        dist = amp_figures.figures_of(stage, params.half_swing, []).dist
        low, rest, high = stage.ends_of_swing(params.half_swing)
        assert (low["ua"], high["ua"]) == pytest.approx(
            (dist["ua_max"], dist["ua_min"]), abs=SOLVED_TO_V)
        assert (rest["ua"], rest["ia"]) == pytest.approx(
            (dist["ua_0"], dist["ia_0"]), abs=SOLVED_TO_V)
        assert low["ug1"] == params.ug1_bias - params.half_swing
        # (the highest anode of the line at rest is that of the level nearest to
        # this end of the swing, and stands volts away)
        at_rest = min(stage.crossings, key=lambda p: abs(p["ug1"] - low["ug1"]))
        assert abs(at_rest["ug1"] - low["ug1"]) < 0.01
        assert abs(at_rest["ua"] - low["ua"]) > 20.0 * SOLVED_TO_V


class TestTheHeadroom:

    def test_tells_a_curve_cut_short_from_the_end_of_the_levels(
            self, el84: Tuple[object, List[Dict]]) -> None:
        """The hot curves end far below the line, as a scan ends them at the
        limit of the anode: there is a level to go on to, and no curve of it."""
        points = el84[1]
        cut_short = [p for p in points if p["ug1"] < -4.5 or p["ua"] <= 10.0]
        colder = [p for p in points if p["ug1"] < -4.5]
        limits = {}
        for name, scan in (("cut", cut_short), ("none", colder)):
            source = _engine(scan).analyze(_params(
                CIRCUIT_SE, ra=3.0, half_swing=2.0,
                hd_method=HD_METHOD_5POINT)).per_source[SOURCE_MEASUREMENTS]
            limits[name] = source.headroom["clip_pos"]
        assert limits == {"cut": LIMIT_CURVE_ENDS, "none": LIMIT_DATA}


class TestAStageOnAModel:

    def test_is_swept_to_the_swing_of_its_figures(
            self, el84: Tuple[object, List[Dict]]) -> None:
        """... also at a bias that leaves the levels next to no room: a model
        is computed past the last of them, the figures of the panel stand there,
        and the curve drawn beside them has to reach them."""
        model, points = el84
        at_the_edge = max(p["ug1"] for p in points) - 1.0
        source = _engine(points, model=model).analyze(_params(
            CIRCUIT_SE, ub=150.0, ra=3.0, ug1_bias=at_the_edge, half_swing=4.0,
            hd_method=HD_METHOD_DFT, sources=[MODEL_TYPE_KOREN])).per_source[MODEL_TYPE_KOREN]
        assert source.dist["half_swing"] == 4.0
        assert source.sweep_amp[-1]["half_swing"] == pytest.approx(4.0)
        assert source.sweep_amp[-1]["thd"] == pytest.approx(source.dist["thd"], rel=1e-3)

    def test_stands_beside_the_values_measured_on_its_tube(
            self, el84: Tuple[object, List[Dict]]) -> None:
        """The points generated from a model are a series of their own; its S, R
        and K are those of the series it was fitted to."""
        model, points = el84
        measured = MeasuredSrk(
            11.0, 40.0, 440.0, Zone(230.0, 270.0, -8.0, -6.0, ug2=SCREEN_V))
        engine = AmplifierEngine()
        engine.set_data(
            [{**p, "series_id": sid} for sid in (0, 2) for p in points], is_triode=False,
            srk={0: [measured]}, series_models={2: model}, series_model_parents={2: 0})
        for sid in (0, 2):
            params = _params(CIRCUIT_SE, ra=1.0, series_id=sid)
            stage = _stage(engine, params, SOURCE_MEASUREMENTS)
            assert (stage.model is not None) == (sid == 2)
            assert list(stage.measured_srk) == [measured], sid
