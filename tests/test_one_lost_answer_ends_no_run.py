"""One answer of the tester lost on its way, or come spoiled, whatever it was
an answer to: a run asks again and goes on.

A single one ended a Health test after ten minutes, with ``Invalid response:
''``; only a snapshot was asked for twice.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional

import pytest

from lm19.app_config import AppConfig
from lm19.calibration import CalibrationData
from lm19.config import find_lamp, load_lamps
from lm19.health import default_deltas, run_health_test
from lm19.health_refs import REFERENCE_KIND_DATASHEET, resolve_reference
from lm19.protocol import LM19Serial
from lm19.scan.exceptions import GridNotHeldError
from lm19.scan.runner import run_scan
from lm19.scan.settings import ScanRange, ScanSettings
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import virtual_timebase
from lm19.srk import SrkSettings, fit_zone_to_limits, measure_srk
from tests._sim_rig import quick_link, warm_up

TUBE, UH_V = "EL84", 6.3
UA_V, UG1_V, UG2_V = 250.0, -7.3, 250.0
PA_MAX_W, PG2_MAX_W = 12.0, 2.0

Figures = Dict[str, float]


def _a_health_test(link: LM19Serial) -> Figures:
    cfg, lamp = AppConfig(), find_lamp(load_lamps(), TUBE)
    ua, ug1, ug2 = default_deltas(cfg, UA_V, UG1_V, UG2_V)
    health = run_health_test(
        client=link, lamp=lamp, cfg=cfg, calibration=CalibrationData(), lamp_id="L1", name="L1",
        reference_mode=REFERENCE_KIND_DATASHEET,
        reference=resolve_reference(REFERENCE_KIND_DATASHEET, TUBE, "L1", None, lamp),
        emission_enabled=True, warmup_s=0, measurement_plan={
            "op": {"ua": UA_V, "ug1": UG1_V, "ug2": UG2_V, "uh": UH_V, "ih": 0.0},
            "srk": {"delta_ua": ua, "delta_ug1": ug1, "delta_ug2": ug2, "points": 5, "repeats": 1},
            "bias_servo": {"enabled": True}})["health"]
    return {"index": health["index"], "current": health["raw"]["ia_op"]}


def _s_r_and_k(link: LM19Serial) -> Figures:
    settings = SrkSettings(ua_min=240.0, ua_max=260.0, ug1_min=UG1_V, ug1_max=-6.9, ug2=UG2_V, samples=3,
                           calibration=CalibrationData(), uh=UH_V, pa_limit_w=PA_MAX_W, pg2_limit_w=PG2_MAX_W)
    s, r, *_ = measure_srk(link, fit_zone_to_limits(link, settings).settings)
    return {"s": s, "r": r}


def _a_scan(link: LM19Serial) -> Figures:
    points = run_scan(link, ScanSettings(
        ua=ScanRange(50.0, 250.0, 100.0), ug1=ScanRange(-12.0, -8.0, 4.0), ug2=ScanRange(UG2_V, UG2_V, 1.0),
        uh=UH_V, ih=0.0, calibration=CalibrationData(), pa_max_w=PA_MAX_W, pig2_max_w=PG2_MAX_W))
    return {"points": len(points), "current": sum(point["ia"] for point in points)}


def _lost(_answer: str) -> str:
    return ""


def _cut_in_half(answer: str) -> str:
    return answer[:len(answer) // 2] + ";"


def _a_digit_short(answer: str) -> str:
    """An answer that is as good as any: ``Ug1=770;`` comes as ``Ug1=70;``."""
    name, _sign, value = answer.partition("=")
    return f"{name}={value[1:]}"


def _run(what: Callable[[LM19Serial], Figures], at: Optional[int] = None,
         comes: Callable[[str], str] = _lost, asked: Optional[List[str]] = None) -> Figures:
    """What comes of it when the answer to one of its questions, by its
    number, *comes* another way."""
    session = SimulatorSession()
    session.set_noise(False)
    session.insert(TUBE)
    questions: List[str] = asked if asked is not None else []

    def spoils(question: str, answer: str) -> str:
        questions.append(question)
        return comes(answer) if len(questions) - 1 == at else answer

    with virtual_timebase(session):
        link = quick_link(session)
        warm_up(session, UH_V)
        link.ser.spoils = spoils
        return what(link)


def _with_each_in_turn(what: Callable[[LM19Serial], Figures], comes: Callable[[str], str],
                       numbers: Dict[object, int]) -> Dict[object, object]:
    came_of_it: Dict[object, object] = {}
    for which, number in numbers.items():
        try:
            came_of_it[which] = _run(what, number, comes)
        except (ValueError, RuntimeError, GridNotHeldError) as exc:
            came_of_it[which] = f"{type(exc).__name__}: {exc}"
    return came_of_it


@pytest.mark.parametrize("comes", [_lost, _cut_in_half], ids=["lost", "spoiled"])
@pytest.mark.parametrize("what", [_a_health_test, _s_r_and_k, _a_scan], ids=lambda what: what.__name__.strip("_"))
def test_whatever_it_was_an_answer_to(what: Callable[[LM19Serial], Figures], comes: Callable[[str], str]) -> None:
    asked: List[str] = []
    whole = _run(what, asked=asked)
    # one of every kind the run asks: the last of it is lost, the first spoiled
    numbered = list(enumerate(asked))
    one_of_each = {question: number for number, question in (reversed(numbered) if comes is _cut_in_half else numbered)}
    assert {"?:Ms;", "?Er;", "?:Ua;", "?:Ug1;"} <= set(one_of_each)
    came_of_it = _with_each_in_turn(what, comes, one_of_each)
    assert {question: got for question, got in came_of_it.items() if got != pytest.approx(whole, rel=0.02)} == {}


@pytest.mark.parametrize("what, part, parts", [
    # (a scan asks two dozen times, and each is a scan of its own)
    pytest.param(_s_r_and_k, 0, 1, id="s_r_and_k"),
    *(pytest.param(_a_scan, part, 3, id=f"a_scan_{part}") for part in range(3))])
def test_a_bias_that_lost_a_digit_is_no_grid_that_let_go(
        what: Callable[[LM19Serial], Figures], part: int, parts: int) -> None:
    """It has no checksum: -7.7 V read as -0.7. Whichever of them it is."""
    asked: List[str] = []
    whole = _run(what, asked=asked)
    every = [number for number, question in enumerate(asked) if question == "?:Ug1;"][part::parts]
    assert every
    came_of_it = _with_each_in_turn(what, _a_digit_short, {number: number for number in every})
    assert {number: got for number, got in came_of_it.items() if got != pytest.approx(whole, rel=0.02)} == {}
