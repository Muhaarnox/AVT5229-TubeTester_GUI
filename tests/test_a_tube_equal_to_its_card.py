"""A tube that is its card reads as its card, on the tester of the user, for
every card there is.

Nearly every test of a measurement was made with one EL84, whose voltages are
round and whose current is large. A share of the anode voltage in fractions of
a volt, two milliamperes at two volts of bias, a tube that is heated by its
current: each hid a fault that the first other card showed.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import pytest

from lm19.app_config import AppConfig
from lm19.calibration import CalibrationData
from lm19.health import default_deltas, run_health_test
from lm19.health_refs import REFERENCE_KIND_DATASHEET, resolve_reference
from lm19.protocol import PARAM_IH, PARAM_UH, WIRE_STEP, LM19Serial
from lm19.safe_reset import put_on_anode
from lm19.scan.events import (
    CURVE_STATUS_COMPLETED,
    CURVE_STATUS_IA_FIRST,
    CURVE_STATUS_PA_FIRST,
    CURVE_STATUS_PA_PARTIAL,
    CURVE_STATUS_PG2_BREAK,
    CURVE_STATUS_PG2_FIRST,
    SCAN_EVENT_SUMMARY,
    COUNT_OFF_SETPOINT,
    COUNT_READ_AGAIN,
)
from lm19.scan.forecast import run_limits
from lm19.scan.runner import run_scan
from lm19.scan.settings import ScanRange, ScanSettings
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import virtual_timebase
from lm19.srk import SrkLimitError, SrkSettings, fit_zone_to_limits, measure_srk
from tests._card_tube import (
    HEALTHY_EMISSION,
    PER_SHARE_OF_THE_HEATER,
    CardTube,
    Connected,
    every_card,
)
from tests._sim_rig import GRID_OFF_V, quick_link, warm_up

CARDS = every_card()
# (its screen stands at its limit at the point of the card)
NO_ROOM_ABOVE = {"6AC7"}
# The most the tester gives an anode: the 6L6G of the card has 350 V.
MOST_V = 300.0
# What the tester reads its anode, its grid and its current to: a volt is lost
# now and then, and the difference of two currents is good to two steps.
VOLT, GRID_V, CURRENT_MA = 1.0, 0.02, 0.02
# A curve that a limit does not let begin.
STARTS_OVER_A_LIMIT = {CURVE_STATUS_PA_FIRST, CURVE_STATUS_PG2_FIRST, CURVE_STATUS_IA_FIRST}


@pytest.fixture(params=[True, False], ids=["ideal", "real"])
def tester(request: pytest.FixtureRequest):
    """A tester with this card's tube in it, warm; says how far the grid may
    stand from where it is told."""
    session = SimulatorSession()
    session.set_noise(False)
    session.set_ideal(request.param)

    def put_in(of: Connected) -> Tuple[LM19Serial, float]:
        link = quick_link(session)
        session.device.insert(CardTube(of.card))
        warm_up(session, of.card.uh, 0.0 if of.card.uh else of.card.ih)
        return link, 0.0 if session.ideal else GRID_OFF_V

    with virtual_timebase(session):
        yield put_in


def _point(of: Connected) -> Dict[str, float]:
    return {"ua": min(of.point.ua, MOST_V), "ug1": of.point.ug1, "ug2": 0.0 if of.card.is_triode else of.card.ug2,
            "uh": of.card.uh, "ih": 0.0 if of.card.uh else of.card.ih}


@pytest.mark.parametrize("of", CARDS, ids=str)
def test_by_health(of: Connected, tester) -> None:
    link, grid_off = tester(of)
    cfg, card, op = AppConfig(), of.card, _point(of)
    ua, ug1, ug2 = default_deltas(cfg, op["ua"], op["ug1"], op["ug2"])
    health = run_health_test(
        client=link, lamp=card, cfg=cfg, calibration=CalibrationData(), lamp_id="L1", name="L1",
        reference_mode=REFERENCE_KIND_DATASHEET,
        reference=resolve_reference(REFERENCE_KIND_DATASHEET, card.tube_type, "L1", None, card, tube_mode=of.mode),
        emission_enabled=True, warmup_s=0,
        measurement_plan={"an": card.measuring_anode, "op": op,
                          "srk": {"delta_ua": ua, "delta_ug1": ug1, "delta_ug2": ug2, "points": 5, "repeats": 1}})["health"]
    of_a_hundred = health["metrics"]
    # (a card may be of an anode the tester does not reach: the current is
    # worked out there. What is left is of a grid that stands a little deeper)
    assert of_a_hundred["ia_pct"] == pytest.approx(100.0, abs=1.0 + 100.0 * card.s * grid_off / card.ia)
    # (the S of a tube follows its current there, and that of this one does not)
    elsewhere = 0.0 if op["ua"] == card.ua else 1.0
    assert of_a_hundred["s_pct"] == pytest.approx(100.0, abs=elsewhere + (1.0 if not grid_off else 5.0))
    # (the heater stands within a step of what it reads)
    step = WIRE_STEP[PARAM_UH] / card.uh if card.uh else WIRE_STEP[PARAM_IH] / card.ih
    assert of_a_hundred["emission_ratio"] == pytest.approx(HEALTHY_EMISSION, abs=0.005 + PER_SHARE_OF_THE_HEATER * step)


@pytest.mark.parametrize("of", CARDS, ids=str)
def test_by_the_measurement_of_s_r_and_k(of: Connected, tester) -> None:
    link, grid_off = tester(of)
    cfg, card, op = AppConfig(), of.card, _point(of)
    top, open_to = min(op["ua"] + 10.0, card.limits["ua_max"]), min(op["ug1"] + 0.4, 0.0)
    limits = run_limits(card.pa_max or 0.0, cfg.scan_pa_over_pct, card.pig2_max or 0.0, cfg.scan_pig2_over_pct, 0.0)
    settings = SrkSettings(
        ua_min=top - 20.0, ua_max=top, ug1_min=open_to - 0.4, ug1_max=open_to, ug2=op["ug2"],
        calibration=CalibrationData(), is_triode=card.is_triode, uh=op["uh"], ih=op["ih"], an=card.measuring_anode,
        pa_limit_w=limits.pa_w, pg2_limit_w=limits.pg2_w)
    put_on_anode(link, card.measuring_anode)
    if card.tube_type in NO_ROOM_ABOVE:
        with pytest.raises(SrkLimitError):
            fit_zone_to_limits(link, settings)
        return
    zone = fit_zone_to_limits(link, settings).settings
    s, r, *_ = measure_srk(link, zone)
    of_the_grid, of_the_anode = zone.ug1_max - zone.ug1_min, zone.ua_max - zone.ua_min
    assert s == pytest.approx(card.s, rel=0.01 + (GRID_V / of_the_grid if grid_off else 0.0))
    current_apart = of_the_anode / CardTube(card).r
    if current_apart > 5 * CURRENT_MA:
        assert r == pytest.approx(CardTube(card).r, rel=0.01 + CURRENT_MA / current_apart + (VOLT / of_the_anode if grid_off else 0.0))


@pytest.mark.parametrize("of", CARDS, ids=str)
def test_by_a_scan(of: Connected, tester) -> None:
    """A curve each side of the point of the card and one through it. Every
    point lies on the characteristic, at the voltages it was read at."""
    link, grid_off = tester(of)
    cfg, card, op = AppConfig(), of.card, _point(of)
    step = max(1.0, round(abs(op["ug1"]) / 4.0, 1))
    told: List[Dict] = []
    points = run_scan(link, ScanSettings(
        ua=ScanRange(op["ua"] - 60.0, op["ua"], 30.0),
        ug1=ScanRange(max(op["ug1"] - 2 * step, -24.0), min(op["ug1"] + step, 0.0), step),
        ug2=ScanRange(op["ug2"], op["ug2"], 1.0), uh=op["uh"], ih=op["ih"], an=card.measuring_anode,
        is_triode=card.is_triode, calibration=CalibrationData(), pa_max_w=card.pa_max or 0.0,
        pa_over_pct=cfg.scan_pa_over_pct, pig2_max_w=card.pig2_max or 0.0, pig2_over_pct=cfg.scan_pig2_over_pct,
        ia_max_ma=card.limits["ia_max"] * cfg.ia_hw_margin_pct / 100.0), progress=told.append)
    ended, = [event for event in told if event.get("event") == SCAN_EVENT_SUMMARY]
    assert {curve["status"] for curve in ended["curves"]} <= {
        CURVE_STATUS_COMPLETED, CURVE_STATUS_PA_PARTIAL, CURVE_STATUS_PG2_BREAK, *STARTS_OVER_A_LIMIT}
    assert (ended[COUNT_OFF_SETPOINT], ended[COUNT_READ_AGAIN], ended["over_limit"]) == (0, 0, {})
    assert len(points) >= 5
    tube = CardTube(card)
    # what a volt of the anode, one of the screen and the last figure of the
    # grid are worth
    apart = 0.05 + (VOLT / tube.r + VOLT * tube.s_of_the_screen + GRID_V * card.s if grid_off else 0.0)
    for point in points:
        ia, ig2 = tube.currents(ua=point["ua"], ug1=point["ug1"], ug2=point["ug2"], uh=op["uh"], ih=op["ih"],
                                anode=card.measuring_anode)
        assert point["ia"] == pytest.approx(ia, abs=apart + 0.01 * ia), point
        assert point["ig2"] == pytest.approx(ig2, abs=apart + 0.01 * ig2), point
