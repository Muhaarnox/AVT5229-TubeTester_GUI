"""A model that gives the screen another current than the tube took is told of,
where that current has a part in the figures of the stage.

With 22 kOhm in the lead of the screen an EL84 gave 0.61 W by Koren and 0.78 and
0.80 by the other two, and nothing said which of them to believe: the scan knows.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, List

import pytest

from lm19.amp_engine import WARN_SCREEN_CURRENT_OFF, AmplifierEngine, AmpParams
from lm19.amplifier.constants import (
    CIRCUIT_CF, CIRCUIT_PP, CIRCUIT_SE, CIRCUIT_SE_XFMR, HD_METHOD_5POINT, HD_METHOD_DFT,
)
from lm19.constants import MODEL_TYPE_KOREN, TOPOLOGY_TRIODE_CONNECTED
from lm19.tube_sim import load_model

pytestmark = [pytest.mark.smoke_analysis]

EL84 = load_model("EL84")
SCREEN_V = 250.0
RESISTOR = dict(screen_resistor=10.0, screen_supply=SCREEN_V)


def _scan(share: float = 1.0, tied: bool = False) -> List[Dict]:
    """The curves of an EL84 whose screen takes that share of its current."""
    points = []
    for ug1 in range(-14, 1):
        for ua in range(0, 301, 10):
            ug2 = float(ua) if tied else SCREEN_V
            ia = float(EL84.ia(float(ua), float(ug1), ug2))
            if ua * ia > 15_000.0:
                break
            points.append({"ua": float(ua), "ug1": float(ug1), "ug2": ug2, "ia": ia, "series_id": 1,
                           "ig2": share * float(EL84.ig2(float(ua), float(ug1), ug2)),
                           **({"ug2_mode": TOPOLOGY_TRIODE_CONNECTED} if tied else {})})
    return points


def _told(circuit: str, of_the_screen: float, points: List[Dict], method: str = HD_METHOD_DFT, **more: Any) -> List[Dict]:
    """... on a model that gives the screen ``of_the_screen`` times the current
    of the tube it was made of."""
    model = replace(EL84, koren=replace(EL84.koren, kg2=EL84.koren.kg2 / of_the_screen))
    engine = AmplifierEngine()
    engine.set_data(points, series_models={9: model}, series_model_parents={9: 1})
    params: Dict[str, Any] = dict(circuit=circuit, hd_method=method, ub=250.0, ra=5.0, ug1_bias=-7.3, half_swing=5.0,
                                  series_id=1, ug2_filter=SCREEN_V, sources=[MODEL_TYPE_KOREN])
    if circuit == CIRCUIT_PP:
        params.update(pp_raa=8.0, ug1_bias=-10.0)
    result = engine.analyze(AmpParams(**{**params, **more}))
    return [w for w in next(iter(result.per_source.values())).warnings if w["code"] == WARN_SCREEN_CURRENT_OFF]


@pytest.mark.parametrize("circuit, more", [
    (CIRCUIT_SE, RESISTOR), (CIRCUIT_SE_XFMR, RESISTOR), (CIRCUIT_SE_XFMR, dict(ul_tap=0.4)),
    (CIRCUIT_SE_XFMR, dict(cathode_winding=0.1)), (CIRCUIT_SE_XFMR, dict(RESISTOR, screen_bypass=True)),
    (CIRCUIT_PP, dict(ul_tap=0.4))])
@pytest.mark.parametrize("of_the_screen, told", [(0.6, True), (1.5, True), (0.88, False), (1.15, False), (1.0, False)])
def test_is_told_with_both_currents(circuit: str, more: Dict[str, Any], of_the_screen: float, told: bool) -> None:
    said = _told(circuit, of_the_screen, _scan(), **more)
    assert bool(said) is told
    for warning in said:
        assert float(warning["model"]) / float(warning["measured"]) == pytest.approx(of_the_screen, abs=0.05)


@pytest.mark.parametrize("circuit, more", [
    (CIRCUIT_SE, {}), (CIRCUIT_SE_XFMR, {}), (CIRCUIT_PP, {}),
    (CIRCUIT_CF, dict(cf_rk=2.0, cf_rl=0.0, half_swing=20.0)),
    # (read off the measured curves: the model has no part in it)
    (CIRCUIT_PP, dict(ul_tap=0.4, method=HD_METHOD_5POINT))])
def test_nothing_is_said_where_that_current_does_no_work(circuit: str, more: Dict[str, Any]) -> None:
    assert _told(circuit, 0.5, _scan(), **more) == []


def test_nor_of_a_current_the_tester_hardly_reads() -> None:
    assert _told(CIRCUIT_SE_XFMR, 1.0, _scan(share=0.02), **RESISTOR) == []
    assert _told(CIRCUIT_SE_XFMR, 1.0, _scan(share=0.2), **RESISTOR)


def test_nor_of_a_screen_on_its_anode() -> None:
    assert _told(CIRCUIT_SE_XFMR, 0.5, _scan(tied=True), ug2_filter=None, cathode_winding=0.1) == []
