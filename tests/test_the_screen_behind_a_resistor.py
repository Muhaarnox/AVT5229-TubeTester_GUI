"""What the screen of a stage takes behind a resistor with a capacitor across it.

The capacitor holds the screen where the rest current has put it. The screen of
an EL84 on 330 V through 1 kOhm stands at 312 V and takes 7 W under the signal;
read at the 250 V its curves were measured at it was 3.3 - less than at rest -
and "Auto Q" kept to the limit of the card by that figure.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import pytest

from lm19.amp_engine import AmplifierEngine, AmpParams, SourceResult
from lm19.amplifier.constants import CIRCUIT_PP, CIRCUIT_SE_XFMR, HD_METHOD_CHEBYSHEV, HD_METHOD_DFT
from lm19.constants import MODEL_TYPE_KOREN
from lm19.tube_model_base import model_ig2_array
from lm19.tube_sim import ScanGrid, load_model
from tests.test_the_line_under_a_signal import _from_rest

TUBE = load_model("EL84")
UB, RA, RA_DC, BIAS, SWING, MEASURED_AT = 300.0, 5.2, 0.1, -7.5, 5.0, 250.0
# the supply of the screen, V, and its resistor, kOhm: above the level the tube
# was measured at, a little above it, below it
FEEDS = [(330.0, 1.0), (300.0, 0.47), (250.0, 4.7)]


@pytest.fixture(scope="module")
def engine() -> AmplifierEngine:
    made = AmplifierEngine()
    points = TUBE.generate_scan(ScanGrid(ua=(0.0, 300.0, 10.0), ug1=(-14.0, 0.0, 1.0),
                                         ug2=(MEASURED_AT, MEASURED_AT, 1.0)))
    made.set_data([dict(point, series_id=0) for point in points], series_models={1: TUBE},
                  series_model_parents={1: 0})
    return made


def _stage(supply: float, resistor: float, **more: Any) -> AmpParams:
    asked: Dict[str, Any] = dict(
        circuit=CIRCUIT_SE_XFMR, ub=UB, ra=RA, ra_dc=RA_DC, ug1_bias=BIAS, half_swing=SWING, series_id=0,
        ug2_filter=MEASURED_AT, screen_supply=supply, screen_resistor=resistor, screen_bypass=True,
        hd_method=HD_METHOD_DFT, sources=[MODEL_TYPE_KOREN])
    return AmpParams(**{**asked, **more})


def _source(engine: AmplifierEngine, params: AmpParams) -> SourceResult:
    return engine.analyze(params).per_source[MODEL_TYPE_KOREN]


def _by_hand(supply: float, resistor: float, bias: float = BIAS, swing: float = SWING) -> Tuple[float, float]:
    """W, at rest and under the signal: the screen where its own rest current
    puts it, then the stage followed in time with the screen held there."""
    screen, anode = supply, UB
    for _ in range(200):
        screen += 0.5 * (supply - resistor * TUBE.ig2(anode, bias, screen) - screen)
        anode += 0.5 * (UB - RA_DC * TUBE.ia(anode, bias, screen) - anode)
    at_rest = screen * TUBE.ig2(anode, bias, screen)
    grid = bias + swing * np.cos(2.0 * np.pi * (np.arange(256) + 0.5) / 256)
    _mean, along = _from_rest(TUBE, UB, RA, RA_DC, bias, swing, screen)
    return at_rest / 1000.0, screen * float(model_ig2_array(TUBE, along, grid, screen).mean()) / 1000.0


class TestWhatItTakes:

    @pytest.mark.parametrize("method", [HD_METHOD_DFT, HD_METHOD_CHEBYSHEV])
    @pytest.mark.parametrize("supply, resistor", FEEDS)
    def test_is_told_where_the_capacitor_holds_it(self, engine: AmplifierEngine, supply: float,
                                                  resistor: float, method: str) -> None:
        shown = _source(engine, _stage(supply, resistor, hd_method=method))
        rest_w, signal_w = _by_hand(supply, resistor)
        assert shown.pg2_mw / 1000.0 == pytest.approx(rest_w, rel=0.02)
        assert shown.pg2_signal_mw / 1000.0 == pytest.approx(signal_w, rel=0.05)

    def test_is_twice_what_its_curves_would_give(self, engine: AmplifierEngine) -> None:
        """... at the 250 V they are of: the two cannot be taken for one another."""
        there, at_the_level = (_source(engine, _stage(*feed)).pg2_signal_mw for feed in ((330.0, 1.0), (250.0, 0.0)))
        assert there > 1.8 * at_the_level

    def test_of_a_pair_too(self, engine: AmplifierEngine) -> None:
        """By the voltage and the mean current its line of the panel gives."""
        pair = _stage(330.0, 1.0, circuit=CIRCUIT_PP, pp_raa=8.0, pp_ra_dc=0.1)
        shown = next(iter(engine.analyze(pair).per_source.values()))
        feed = shown.screen_feed
        assert shown.pg2_signal_mw == pytest.approx(feed["screen_rest_v"] * feed["ig2_mean_ma"], rel=0.03)
        assert shown.pg2_mw == pytest.approx(feed["pg2_rest_mw"], rel=1e-6)


class TestAutoQ:

    @pytest.mark.parametrize("supply, resistor", FEEDS[:2])
    def test_keeps_the_screen_within_its_card(self, engine: AmplifierEngine, supply: float,
                                              resistor: float) -> None:
        free = engine.bias_of_least_distortion(_stage(supply, resistor, pa_max=100.0))
        limit_w = 0.8 * max(_by_hand(supply, resistor, free["ug1"]))
        held = engine.bias_of_least_distortion(_stage(supply, resistor, pa_max=100.0, pg2_max=limit_w))
        assert held is not None
        assert max(_by_hand(supply, resistor, held["ug1"])) <= 1.03 * limit_w

    @pytest.mark.parametrize("supply, resistor, swing", [(*FEEDS[2], SWING), (250.0, 10.0, SWING), (250.0, 10.0, 1.0)])
    def test_and_uses_all_of_it(self, engine: AmplifierEngine, supply: float, resistor: float, swing: float) -> None:
        """A screen whose resistor holds it below the level of the curves takes
        less than they tell, at rest too (a small signal adds nothing to that):
        weighed by them a stage was set some volts colder than its card asks
        for."""
        def found(**more: float) -> float:
            asked = _stage(supply, resistor, half_swing=swing, pa_max=100.0, **more)
            return max(_by_hand(supply, resistor, engine.bias_of_least_distortion(asked)["ug1"], swing))

        limit_w = 0.8 * found()
        assert 0.96 * limit_w <= found(pg2_max=limit_w) <= 1.03 * limit_w
