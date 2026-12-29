"""A Health test made now is compared with the card as it is now.

The marks of the history ("taken against an earlier value of the card")
are worked out of a record. Read against the records the program really
writes, they invented a card: the current of a pentode with its screen on
the anode is that of both, and the record keeps the anode's alone; with
the bias servo the screen is scored at the point the servo took; a screen
set away from the anode is compared with nothing. So these tests run the
Health test itself, on the simulated instrument, and ask for no mark.
"""
from __future__ import annotations

import dataclasses
import time
from typing import Any, Dict, Iterator, List

import pytest

from app.health_history import COL_IA_PCT, COL_INDEX, earlier_card_notes
from lm19.app_config import AppConfig
from lm19.calibration import CalibrationData
from lm19.config import LampConfig, find_lamp, load_lamps
from lm19.constants import SIMULATED_PORT, TOPOLOGY_TRIODE_CONNECTED
from lm19.health import BIAS_SERVO_OK, run_health_test
from lm19.health_refs import REFERENCE_SOURCE_DATASHEET, resolve_reference
from lm19.protocol import LM19Serial
from lm19.scan.io import command_heater
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import virtual_timebase
from lm19.simulator.tube import simulated_tube_types
from tests._sim_rig import WARMED_UP_S

OWN_SCREEN, TIED, AWAY = "own screen", "screen on the anode", "screen away from the anode"
AWAY_V = -50.0


def _tubes(tied: bool) -> List[str]:
    """The pentodes on the simulated instrument: all of them, or those whose
    card has values for the triode connection."""
    lamps = load_lamps()
    cards = [find_lamp(lamps, name) for name in simulated_tube_types(lamps)]
    return [card.tube_type for card in cards if card is not None and not card.is_triode
            and (card.triode_connected is not None or not tied)]


@pytest.fixture(scope="module")
def config() -> AppConfig:
    # the program's own settings: what the operator keeps in the files
    # of the config has no say in whether a record is marked
    return AppConfig()


@pytest.fixture
def health_test(config: AppConfig) -> Iterator[Any]:
    session = SimulatorSession()
    session.set_noise(False)
    with virtual_timebase(session):
        def run(tube: str, screen: str = OWN_SCREEN, servo: bool = False) -> Dict:
            lamp = find_lamp(load_lamps(), tube)
            session.insert(tube, "L1")
            link = LM19Serial(SIMULATED_PORT)
            link.ser = session.open_port()
            command_heater(link, lamp.uh, lamp.ih)
            time.sleep(WARMED_UP_S)
            tied = screen != OWN_SCREEN
            nominal = lamp.nominal_for(TOPOLOGY_TRIODE_CONNECTED) if tied else lamp
            offset = AWAY_V if screen == AWAY else 0.0
            # within the reach of the instrument: a 6L6G is specified at 350 V
            ua = min(nominal.ua, 270.0)
            return run_health_test(
                client=link, lamp=lamp, cfg=config, calibration=CalibrationData(),
                lamp_id="L1", name="t", reference_mode=REFERENCE_SOURCE_DATASHEET,
                reference=resolve_reference(
                    REFERENCE_SOURCE_DATASHEET, tube, "L1", None, lamp,
                    tube_mode=TOPOLOGY_TRIODE_CONNECTED if tied else None,
                    screen_offset_v=offset if tied else None),
                emission_enabled=False, warmup_s=0,
                measurement_plan={
                    "ug2_track_ua": tied, "ug2_offset": offset,
                    "an": lamp.measuring_anode,
                    "op": {"ua": ua, "ug1": nominal.ug1, "ug2": lamp.ug2,
                           "uh": lamp.uh, "ih": lamp.ih},
                    "srk": {"delta_ua": 20, "delta_ug1": 0.4, "points": 3, "repeats": 1},
                    "bias_servo": {"enabled": servo}})
        yield run


class TestATestMadeNowHasNoMarks:

    @pytest.mark.parametrize("tube", ["EL84", "6P1P", "EF86", "KT88", "ECL82P"])
    def test_of_a_pentode(self, health_test: Any, tube: str) -> None:
        run = health_test(tube)
        assert run["health"]["metrics"]["screen_score"] is not None
        assert earlier_card_notes(run, find_lamp(load_lamps(), tube)) == {}

    @pytest.mark.parametrize("tube", _tubes(tied=True))
    def test_of_one_with_its_screen_on_the_anode(self, health_test: Any, tube: str) -> None:
        run = health_test(tube, TIED)
        assert run["health"]["cathode_current"] and run["health"]["metrics"]["ia_pct"]
        assert earlier_card_notes(run, find_lamp(load_lamps(), tube)) == {}

    @pytest.mark.parametrize("tube", ["EL84", "6P1P", "EL34"])
    def test_of_one_the_servo_moved(self, health_test: Any, tube: str) -> None:
        run = health_test(tube, servo=True)
        assert run["health"]["bias_servo"]["status"] == BIAS_SERVO_OK
        assert abs(run["health"]["metrics"]["bias_shift_v"]) > 0.0
        assert earlier_card_notes(run, find_lamp(load_lamps(), tube)) == {}

    def test_of_one_compared_with_nothing(self, health_test: Any) -> None:
        run = health_test("EL84", AWAY)
        assert run["health"]["metrics"]["ia_pct"] is None
        assert run["health"]["reference_screen_away_v"] == AWAY_V
        assert earlier_card_notes(run, find_lamp(load_lamps(), "EL84")) == {}


class TestTheSameTestAfterTheCardWasCorrected:
    """The other half: the same records are marked by a card that has other
    values, or the tests above prove nothing."""

    @pytest.mark.parametrize("screen", [OWN_SCREEN, TIED])
    def test_it_is_marked(self, health_test: Any, screen: str) -> None:
        run = health_test("EL84", screen)
        lamp = find_lamp(load_lamps(), "EL84")
        corrected: LampConfig = (
            dataclasses.replace(lamp, ia=1.2 * lamp.ia) if screen == OWN_SCREEN
            else dataclasses.replace(lamp, triode_connected=dataclasses.replace(
                lamp.triode_connected, ia=1.2 * lamp.triode_connected.ia)))
        assert {COL_IA_PCT, COL_INDEX} <= set(earlier_card_notes(run, corrected))
