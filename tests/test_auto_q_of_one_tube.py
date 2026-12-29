""""Auto Q" weighs the rest points of the stage the panel shows, by its figures.

It had a sweep of its own: five ordinates whatever the method, every bias at the
widest swing the levels left it - next to none at their ends, and next to no
distortion.
"""
from __future__ import annotations

import re
from dataclasses import replace
from typing import Any, Dict, List, Optional

import pytest

from app.amplifier_report import format_source_results
from lm19 import amp_figures
from lm19.amp_engine import AmplifierEngine, AmpParams, SourceResult
from lm19.amplifier.constants import (
    CIRCUIT_CF, CIRCUIT_SE, CIRCUIT_SE_XFMR, HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV, HD_METHOD_DFT,
)
from lm19.constants import MODEL_TYPE_KOREN, MW_PER_W, SOURCE_MEASUREMENTS
from lm19.label_formats import AT_MOST_MARK
from lm19.tube_sim import ScanGrid, load_model
from tests._fixtures import calls_of

# (a press goes through a dozen biases: seconds of it, several times that
# beside the other workers of a parallel run)
pytestmark = [pytest.mark.usefixtures("qapp"), pytest.mark.timeout(60)]

EL84 = load_model("EL84")
SCREEN_V, PA_MAX_W, PG2_MAX_W = 250.0, 12.0, 2.0
SOURCES = (SOURCE_MEASUREMENTS, MODEL_TYPE_KOREN)
# a stage of each circuit, its anode among the curves of the scan
STAGES: Dict[str, Dict[str, float]] = {
    CIRCUIT_SE: dict(ub=250.0, ra=5.0, half_swing=3.0),
    CIRCUIT_SE_XFMR: dict(ub=180.0, ra=5.0, ra_dc=0.2, half_swing=2.0),
    CIRCUIT_CF: dict(ub=250.0, cf_rk=2.0, cf_rl=0.0, half_swing=40.0),
}


def _scan(with_ig2: bool = True) -> List[Dict]:
    points = []
    for ug1 in range(-14, 1):
        for ua in range(0, 301, 10):
            ia = float(EL84.ia(float(ua), float(ug1), SCREEN_V))
            if ua * ia > 1.2 * PA_MAX_W * MW_PER_W:
                break
            point = {"ua": float(ua), "ug1": float(ug1), "ug2": SCREEN_V, "ia": round(ia, 3), "series_id": 1}
            points.append({**point, "ig2": round(float(EL84.ig2(float(ua), float(ug1), SCREEN_V)), 3)} if with_ig2
                          else point)
    return points


def _engine(with_ig2: bool = True) -> AmplifierEngine:
    engine = AmplifierEngine()
    engine.set_data(_scan(with_ig2), series_models={9: EL84}, series_model_parents={9: 1})
    return engine


def _stage(circuit: str, source: str = SOURCE_MEASUREMENTS, **kw: Any) -> AmpParams:
    return AmpParams(**{**dict(circuit=circuit, ug1_bias=-7.3, pa_max=PA_MAX_W, pg2_max=PG2_MAX_W, series_id=1,
                               ug2_filter=SCREEN_V, sources=[source]), **STAGES[circuit], **kw})


def _shown(engine: AmplifierEngine, params: AmpParams) -> SourceResult:
    return next(iter(engine.analyze(params).per_source.values()))


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("circuit", STAGES)
class TestTheBiasFound:

    def test_the_panel_shows_what_it_was_picked_by(self, circuit: str, source: str) -> None:
        engine, stage = _engine(), _stage(circuit, source)
        found = engine.bias_of_least_distortion(stage)
        there = _shown(engine, replace(stage, ug1_bias=found["ug1"])).dist
        assert (there["thd"], there["pout_mw"]) == pytest.approx((found["thd"], found["pout_mw"]), rel=1e-6)
        assert found["thd"] < _shown(engine, stage).dist["thd"]

    def test_no_bias_around_it_distorts_less(self, circuit: str, source: str) -> None:
        engine, stage = _engine(), _stage(circuit, source)
        found = engine.bias_of_least_distortion(stage)
        for off in (-0.8, 0.8):
            beside = _shown(engine, replace(stage, ug1_bias=found["ug1"] + off))
            hot = beside.dist and beside.dist["ua_0"] * beside.dist["ia_0"] > PA_MAX_W * MW_PER_W
            assert beside.dist is None or hot or beside.dist["thd"] > found["thd"]
        # ... and a second press moves nothing
        assert engine.bias_of_least_distortion(replace(stage, ug1_bias=found["ug1"]))["ug1"] == found["ug1"]


def test_no_bias_opens_the_grid() -> None:
    """A model knows nothing of the current the grid draws past the cathode: at
    no bias at all a 12AU7 distorted three times less than where it may be
    driven."""
    model, swing = load_model("12AU7"), 4.0
    engine = AmplifierEngine()
    engine.set_data([dict(point, series_id=1) for point in model.generate_scan(
        ScanGrid(ua=(0.0, 300.0, 10.0), ug1=(-20.0, 0.0, 1.0)))],
        is_triode=True, series_models={9: model}, series_model_parents={9: 1})
    found = engine.bias_of_least_distortion(AmpParams(
        circuit=CIRCUIT_SE, ub=250.0, ra=22.0, ug1_bias=-8.0, half_swing=swing, pa_max=100.0, series_id=1,
        sources=[MODEL_TYPE_KOREN], hd_method=HD_METHOD_DFT))
    assert -5.0 < found["ug1"] <= -swing + 0.1


def test_half_a_distortion_is_no_least() -> None:
    """A swing of 1 V holds no level of the scan between the bias and its ends:
    there is no third harmonic to read, and what is left of the THD was the
    least of all. The model reads it anywhere."""
    found = {source: _engine().bias_of_least_distortion(
        _stage(CIRCUIT_SE, source, half_swing=1.0, hd_method=HD_METHOD_5POINT)) for source in SOURCES}
    assert found[SOURCE_MEASUREMENTS] is None
    assert found[MODEL_TYPE_KOREN]["hd3"] > 0.0


@pytest.mark.parametrize("circuit", STAGES)
def test_curves_and_their_model_lead_to_one_bias(circuit: str) -> None:
    read, modelled = (_engine().bias_of_least_distortion(_stage(circuit, source)) for source in SOURCES)
    assert read["ug1"] == pytest.approx(modelled["ug1"], abs=0.6)
    assert read["pout_mw"] == pytest.approx(modelled["pout_mw"], rel=0.05)


class TestTheSwingTheyAreComparedAt:

    @pytest.mark.parametrize("asked", [2.0, None])
    def test_is_that_of_the_panel(self, monkeypatch: pytest.MonkeyPatch, asked: Optional[float]) -> None:
        """Unset, the panel shows the widest there is: the middle of the levels
        alone holds that one, and half of it is taken."""
        engine, stage = _engine(), _stage(CIRCUIT_SE, half_swing=asked)
        shown = _shown(engine, stage).dist["half_swing"]
        figured = calls_of(monkeypatch, amp_figures, "single_ended_figures")
        found = engine.bias_of_least_distortion(stage)
        wanted = asked or shown / 2.0
        assert found["half_swing"] == pytest.approx(wanted)
        assert {round(call["half_swing"], 6) for call in figured if call["half_swing"]} == {round(wanted, 6)}

    def test_a_bias_whose_curves_do_not_hold_it_is_left_out(self) -> None:
        """Half a volt from the last level the swing is half a volt."""
        engine, stage = _engine(), _stage(CIRCUIT_SE, half_swing=6.0)
        found = engine.bias_of_least_distortion(stage)
        assert -8.1 <= found["ug1"] <= -5.9 and found["half_swing"] == pytest.approx(6.0)


@pytest.mark.parametrize("method", [HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV, HD_METHOD_DFT])
def test_they_are_figured_by_the_method_of_the_panel(monkeypatch: pytest.MonkeyPatch, method: str) -> None:
    figured = calls_of(monkeypatch, amp_figures, "single_ended_figures")
    _engine().bias_of_least_distortion(_stage(CIRCUIT_SE, MODEL_TYPE_KOREN, hd_method=method))
    used = {call["method"] for call in figured}
    # (one that has too few levels beside it gives way to five ordinates, as on the panel)
    assert len(figured) > 40 and method in used and used <= {method, HD_METHOD_5POINT}


class TestTheCard:

    @pytest.mark.parametrize("circuit", STAGES)
    def test_holds_the_anode(self, circuit: str) -> None:
        """The hotter the tube the less it distorts."""
        engine, stage = _engine(), _stage(circuit, MODEL_TYPE_KOREN, pg2_max=0.0, half_swing=1.0, pa_max=100.0)
        free = engine.bias_of_least_distortion(stage)
        taken_w = free["ua_0"] * free["ia_0"] / MW_PER_W
        held = engine.bias_of_least_distortion(replace(stage, pa_max=0.8 * taken_w))
        assert held["ua_0"] * held["ia_0"] / MW_PER_W <= 0.8 * taken_w
        assert engine.bias_of_least_distortion(replace(stage, pa_max=0.001)) is None

    def test_holds_the_screen(self) -> None:
        engine, stage = _engine(), _stage(CIRCUIT_SE, pg2_max=0.0, half_swing=1.0)
        free = engine.bias_of_least_distortion(stage)
        takes_w = _shown(engine, replace(stage, ug1_bias=free["ug1"])).pg2_mw / MW_PER_W
        held = engine.bias_of_least_distortion(replace(stage, pg2_max=0.8 * takes_w))
        assert _shown(engine, replace(stage, ug1_bias=held["ug1"])).pg2_mw / MW_PER_W <= 0.8 * takes_w


def test_the_screen_a_capacitor_holds_is_that_of_each_bias(monkeypatch: pytest.MonkeyPatch) -> None:
    """Behind a bypassed resistor it stands where the rest current puts it."""
    engine, stage = _engine(), _stage(CIRCUIT_SE, MODEL_TYPE_KOREN, screen_resistor=4.7, screen_bypass=True)
    figured = calls_of(monkeypatch, amp_figures, "single_ended_figures")
    engine.bias_of_least_distortion(stage)
    assert len({round(call["model"].screen_drop, 3) for call in figured}) > 40


class TestTheResistorOfTheBias:
    """The cathode carries the current of the screen beside that of the anode."""

    @staticmethod
    def _told(engine: AmplifierEngine, stage: AmpParams) -> str:
        return re.sub(r"<[^>]+>", "", format_source_results(_shown(engine, stage), PA_MAX_W))

    def test_is_that_of_both(self) -> None:
        engine, stage = _engine(), _stage(CIRCUIT_SE)
        dist = _shown(engine, stage).dist
        both_ma = dist["ia_0"] + float(EL84.ig2(dist["ua_0"], -7.3, SCREEN_V))
        told = re.search(r"Rk=(\d+)", self._told(engine, stage))
        assert float(told[1]) == pytest.approx(7300.0 / both_ma, rel=0.03)
        assert both_ma > 1.05 * dist["ia_0"]

    def test_unread_it_leaves_a_bound(self) -> None:
        told = self._told(_engine(with_ig2=False), _stage(CIRCUIT_SE))
        assert f"Rk={AT_MOST_MARK}" in told
