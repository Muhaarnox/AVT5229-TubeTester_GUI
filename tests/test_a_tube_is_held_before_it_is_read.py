"""A Health test lets the tube stand at its operating point before it reads it.

Brought to its point, a tube is warm by its heater alone; its own power warms
it on, and for some minutes its current goes with that. Of eight tubes on the
tester the current read at once stood up to 5 % off what it came to, and after
three minutes none was off by more than 1 %. The tube of these tests does the
same, by a law of its own: the test has to find what it comes to.
"""
from __future__ import annotations

import dataclasses
import logging
import math
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple

import pytest

from lm19.app_config import AppConfig
from lm19.calibration import CalibrationData
from lm19.config import LampConfig, find_lamp, load_lamps
from lm19.constants import MW_PER_W, TOPOLOGY_PENTODE
from lm19.health import default_deltas, run_health_test
from lm19.health_events import (
    HEALTH_EVENT_LIVE_POINT,
    HEALTH_EVENT_OP_HOLD,
    HEALTH_EVENT_STEP,
    HEALTH_PHASE_SRK,
    STEP_BIAS_SERVO_OP,
    STEP_EMISSION_100,
    STEP_OP,
    STEP_OP_END,
)
from lm19.health_hold import (
    HOLD_KEY, HOLD_PA_PCT_KEY, HOLD_S_KEY, drift_of, held_alike, held_for, hold_at_the_point)
from lm19.health_refs import REFERENCE_KIND_DATASHEET, baseline_from_measurement, resolve_reference
from lm19.health_targets import _parse_health_targets
from lm19.health_tester import HealthRun
from lm19.protocol import PARAM_UH
from lm19.scan.exceptions import PROTECTION_OF_THE_ANODE, PROTECTION_OF_THE_SCREEN, HealthProtectionError
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import virtual_timebase
from tests._card_tube import CardTube
from tests._health_rig import health_config
from tests._sim_rig import quick_link, warm_up

CARDS = load_lamps()
EL84 = find_lamp(CARDS, "EL84")
CFG = AppConfig()
# (the card stands at the whole of its anode power: a tube a tenth weaker has room above it)
SOUND = 0.9
# Two readings of a current this near are one.
NEAR_PCT = 1.0
# A tube that warms up within the seconds a short test takes shows it in them.
QUICK = dict(short=0.12, within_s=10.0)


class _WarmsUp(CardTube):
    """A tube that is *short* of the current it comes to while its own power has
    not warmed it, and nears that current within so many seconds."""

    at_rest = False

    def __init__(self, *, short: float = 0.08, within_s: float = 50.0, emission: float = SOUND) -> None:
        super().__init__(EL84, emission=emission)
        self._short, self._within_s = short, within_s
        self._stood_s, self._draws = 0.0, False

    def advance(self, seconds: float) -> None:
        if self._draws:
            self._stood_s += seconds

    def currents(self, **stands: float) -> Tuple[float, float]:        # type: ignore[override]
        ia, ig2 = super().currents(**stands)
        self._draws = self._draws or ia > 5.0
        share = 1.0 - self._short * math.exp(-self._stood_s / self._within_s)
        return ia * share, ig2 * share


class _Jumps(CardTube):
    """A tube whose current is *times* as much all at once, so many seconds after
    it began to flow: a contact that comes and goes."""

    at_rest = False

    def __init__(self, times: float, after_s: float) -> None:
        super().__init__(EL84, emission=SOUND)
        self._times, self._after_s, self._stood_s, self._draws = times, after_s, 0.0, False

    advance = _WarmsUp.advance

    def currents(self, **stands: float) -> Tuple[float, float]:        # type: ignore[override]
        ia, ig2 = super().currents(**stands)
        self._draws = self._draws or ia > 5.0
        times = self._times if self._stood_s > self._after_s else 1.0
        return ia * times, ig2 * times


def _tested(tube: CardTube, *, hold_s: float, emission_enabled: bool = False, servo: bool = False,
            heard: Optional[Callable[[Any, Dict], None]] = None, stop: Optional[Callable[[], bool]] = None,
            cfg: Optional[AppConfig] = None, at_the_end: Optional[List[Any]] = None,
            reference: Optional[Dict] = None, lamp: LampConfig = EL84, **of_the_op: float) -> Dict:
    """What a test of *tube* comes to at the point of the card. *heard* -- gets
    the link to the tester and every event; *at_the_end* -- where the outputs
    stand when it is over, however that is; *of_the_op* -- what else its plan
    says of the point."""
    session = SimulatorSession()
    session.set_noise(False)
    session.set_ideal(True)
    cfg = cfg or health_config()
    with virtual_timebase(session):
        link = quick_link(session)
        session.device.insert(tube)
        warm_up(session, lamp.uh)
        op = {"ua": lamp.ua, "ug1": lamp.ug1, "ug2": lamp.ug2, "uh": lamp.uh, "ih": 0.0, HOLD_S_KEY: hold_s, **of_the_op}
        d_ua, d_ug1, d_ug2 = default_deltas(cfg, lamp.ua, lamp.ug1, lamp.ug2)
        try:
            return run_health_test(
                client=link, lamp=lamp, cfg=cfg, calibration=CalibrationData(), lamp_id="L1", name="L1",
                reference_mode=REFERENCE_KIND_DATASHEET,
                reference=reference or resolve_reference(REFERENCE_KIND_DATASHEET, lamp.tube_type, "L1", None, lamp,
                                                         tube_mode=TOPOLOGY_PENTODE),
                emission_enabled=emission_enabled, warmup_s=0, stop=stop,
                progress=(lambda event: heard(link, event)) if heard is not None else None,
                measurement_plan={"op": op, "bias_servo": {"enabled": servo}, "srk": {
                    "delta_ua": d_ua, "delta_ug1": d_ug1, "delta_ug2": d_ug2, "points": 3, "repeats": 1}})
        finally:
            if at_the_end is not None:
                at_the_end.append(link.get_param("Ug1", real=True) / 100.0)


def _held_at(card: LampConfig, reading: Callable[[int], Dict[str, float]], seconds: float = 2.0,
             pa_pct: float = CFG.health_op_hold_pa_pct, cfg: AppConfig = CFG) -> Dict:
    """What the hold keeps of a tube of *card* the tester reads so: *reading* --
    the point the n-th time it is read."""
    counted = iter(range(1_000))
    run = SimpleNamespace(
        lamp=card, cfg=cfg, stands=SimpleNamespace(told_ug1=card.ug1), stop=None, end_if_stopped=lambda: None,
        tell=lambda _event: None, end_over_a_power=lambda *_a, **_k: None, over_its_power=HealthRun.over_its_power,
        read=lambda _samples: reading(next(counted)), read_on_the_way=lambda: reading(next(counted)))
    run.held_under_w = lambda pct: HealthRun.held_under_w(run, pct)
    with virtual_timebase():
        return hold_at_the_point(run, seconds, pa_pct)


def _what_it_comes_to(emission: float = SOUND) -> float:
    return CardTube(EL84, emission=emission).currents(ua=EL84.ua, ug1=EL84.ug1, ug2=EL84.ug2, uh=EL84.uh)[0]


class TestTheCurrentThatIsRead:

    def test_at_once_it_is_that_of_a_cold_tube(self) -> None:
        test = _tested(_WarmsUp(**QUICK), hold_s=0.0)
        assert test["health"]["raw"]["ia_op"] < _what_it_comes_to() * 0.96
        assert drift_of(test).pct > 3.0

    def test_after_the_hold_it_is_the_one_the_tube_comes_to(self) -> None:
        test = _tested(_WarmsUp(), hold_s=180.0)
        assert test["health"]["raw"]["ia_op"] == pytest.approx(_what_it_comes_to(), rel=NEAR_PCT / 100.0)
        assert abs(drift_of(test).pct) < NEAR_PCT

    def test_a_tube_that_does_not_change_is_read_the_same_either_way(self) -> None:
        held, at_once = (_tested(CardTube(EL84, emission=SOUND), hold_s=seconds) for seconds in (120.0, 0.0))
        assert held["health"]["raw"]["ia_op"] == pytest.approx(at_once["health"]["raw"]["ia_op"], abs=0.05)
        assert held["health"]["index"] == pytest.approx(at_once["health"]["index"], abs=0.2)


class TestWhatTheRecordKeeps:

    def test_the_seconds_and_the_way_of_the_current(self) -> None:
        test = _tested(_WarmsUp(), hold_s=60.0)
        held = test["health"][HOLD_KEY]
        assert held["asked_s"] == 60.0 and held["held_s"] == pytest.approx(60.0, abs=1.5)
        since, currents = zip(*held["ia_ma"])
        assert list(since) == [0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0][:len(since)] and len(since) >= 6
        assert list(currents) == sorted(currents)
        # ... from what a cold tube draws to what is read of it then
        assert currents[0] < _what_it_comes_to() * 0.95
        assert currents[-1] == pytest.approx(test["health"]["raw"]["ia_op"], rel=0.01)

    @pytest.mark.parametrize("seconds", [0.0, 45.0])
    def test_the_conditions_and_the_plan_say_how_long(self, seconds: float) -> None:
        test = _tested(CardTube(EL84, emission=SOUND), hold_s=seconds)
        assert test["conditions"][HOLD_S_KEY] == test["measurement_plan"]["op"][HOLD_S_KEY] == seconds
        assert (test["health"][HOLD_KEY] is None) is (seconds == 0.0)
        assert held_for(test["conditions"]) == seconds

    def test_a_reference_says_how_its_tube_was_held(self) -> None:
        """A data sheet does not."""
        first = _tested(CardTube(EL84, emission=SOUND), hold_s=40.0)
        assert first["health"]["reference_hold_s"] is None
        again = _tested(CardTube(EL84, emission=SOUND), hold_s=0.0, reference=baseline_from_measurement(first))
        assert again["health"]["reference_hold_s"] == 40.0 and again["conditions"][HOLD_S_KEY] == 0.0


class TestWhileItStands:

    def test_it_is_read_every_second_or_so_and_told_of(self) -> None:
        events: List[Dict] = []
        test = _tested(_WarmsUp(), hold_s=30.0, heard=lambda _link, event: events.append(event))
        holds = [event for event in events if event["event"] == HEALTH_EVENT_OP_HOLD]
        since = [event["elapsed_s"] for event in holds]
        assert since == sorted(since) and since[-1] == pytest.approx(30.0, abs=1.5)
        assert max(after - before for before, after in zip(since, since[1:])) < 3.0
        assert {event["total_s"] for event in holds} == {30.0}
        # ... by how much the current has gone since the first of them
        first, last = holds[0], holds[-1]
        assert first["changed_pct"] == 0.0
        assert last["changed_pct"] == pytest.approx(100.0 * (last["point"]["ia"] / first["point"]["ia"] - 1.0))
        assert last["changed_pct"] > 2.0
        # before anything of the test is read there, and before its slopes
        order = [event["event"] for event in events]
        op = next(i for i, event in enumerate(events) if event["event"] == HEALTH_EVENT_LIVE_POINT)
        srk = next(i for i, event in enumerate(events)
                   if event["event"] == HEALTH_EVENT_STEP and event["step"] == HEALTH_PHASE_SRK)
        assert max(i for i, name in enumerate(order) if name == HEALTH_EVENT_OP_HOLD) < op < srk
        assert test["measurement_points"][0]["step"] == STEP_OP

    def test_without_a_hold_nobody_hears_of_one(self) -> None:
        events: List[str] = []
        _tested(_WarmsUp(), hold_s=0.0, heard=lambda _link, event: events.append(event["event"]))
        assert HEALTH_EVENT_OP_HOLD not in events

    def test_a_stop_ends_it_at_once(self) -> None:
        since: List[float] = []

        def hear(_link: Any, event: Dict) -> None:
            if event["event"] == HEALTH_EVENT_OP_HOLD:
                since.append(event["elapsed_s"])

        with pytest.raises(RuntimeError, match="stopped"):
            _tested(_WarmsUp(), hold_s=180.0, heard=hear, stop=lambda: len(since) >= 5)
        assert len(since) == 5 and since[-1] < 15.0

    def test_a_tube_over_the_power_the_way_is_ended_at_is_shut(self) -> None:
        """The test ends, the grid is back at its lock, and the trip says that it
        was in the hold and when."""
        cfg, at_the_end = health_config(), []
        with pytest.raises(HealthProtectionError, match="at the operating point") as trip:
            _tested(_Jumps(1.7, after_s=40.0), hold_s=600.0, cfg=cfg, at_the_end=at_the_end)
        payload = trip.value.payload
        assert payload.measured_w > payload.limit_w == EL84.pa_max * cfg.health_pa_safety_pct / 100.0
        assert 25.0 < payload.held_s < 45.0 and payload.target_ug1 == pytest.approx(EL84.ug1, abs=0.05)
        assert at_the_end == [pytest.approx(abs(cfg.ug1_after_stop), abs=0.2)]

    def test_a_heater_that_goes_meanwhile_ends_it(self) -> None:
        seen = []

        def hear(link: Any, event: Dict) -> None:
            if event["event"] == HEALTH_EVENT_OP_HOLD:
                seen.append(event)
                if len(seen) == 4:
                    link.set_param(PARAM_UH, 0)

        with pytest.raises(Exception) as end:
            _tested(CardTube(EL84, emission=SOUND), hold_s=120.0, heard=hear)
        assert len(seen) < 12, "looked at with every reading"
        assert type(end.value).__module__ == "lm19.scan.exceptions"

    @pytest.mark.parametrize("tube, stood_s", [
        (CardTube(EL84, emission=1.27), 0.0),                       # over it from the first
        (_WarmsUp(short=0.2, within_s=30.0, emission=1.3), 25.0)])  # ... and once it is warm
    def test_a_tube_far_over_its_rating_is_read_but_not_kept(self, tube: CardTube, stood_s: float) -> None:
        """A fifth over the 12 W of the card and below the power a test is ended
        at. It was not kept there before there was a hold either."""
        test = _tested(tube, hold_s=180.0)
        held = test["health"][HOLD_KEY]
        assert held["held_s"] == pytest.approx(stood_s, abs=3.0) and held["asked_s"] == 180.0
        assert held["cut"]["kind"] == PROTECTION_OF_THE_ANODE and held["cut"]["rating_w"] == EL84.pa_max
        assert held["cut"]["limit_w"] == pytest.approx(CFG.health_op_hold_pa_pct / 100.0 * EL84.pa_max)
        assert held["cut"]["limit_w"] < held["cut"]["power_w"] < CFG.health_pa_safety_pct / 100.0 * EL84.pa_max
        # what it is compared as is how long it did stand; what was asked for is in its plan
        assert test["conditions"][HOLD_S_KEY] == held["held_s"] and test["measurement_plan"]["op"][HOLD_S_KEY] == 180.0
        assert test["health"]["index"] is not None and test["measurement_points"][-1]["step"] == STEP_OP_END

    @pytest.mark.parametrize("emission, pa_pct, kept", [
        (1.10, None, True),         # as strong as the strongest of the bench: 109.5 %
        (1.10, 105.0, False), (1.27, 130.0, True)])
    def test_up_to_what_power_the_plan_says(self, emission: float, pa_pct: Optional[float], kept: bool) -> None:
        test = _tested(CardTube(EL84, emission=emission), hold_s=20.0,
                       **({} if pa_pct is None else {HOLD_PA_PCT_KEY: pa_pct}))
        held, asked = test["health"][HOLD_KEY], pa_pct or CFG.health_op_hold_pa_pct
        assert (held["cut"] is None) is kept
        assert kept or held["cut"]["limit_w"] == pytest.approx(asked / 100.0 * EL84.pa_max)
        # a test repeated by its plan is held alike
        assert test["measurement_plan"]["op"][HOLD_PA_PCT_KEY] == asked

    def test_nor_is_one_over_the_rating_of_its_screen(self) -> None:
        """... which bears it least of all: 1.6 W of 1.4."""
        greedy = dataclasses.replace(EL84, ig2=1.3 * EL84.ig2)
        held = _tested(CardTube(greedy, emission=SOUND), hold_s=180.0,
                       lamp=dataclasses.replace(EL84, pig2_max=1.4))["health"][HOLD_KEY]
        assert held["cut"]["kind"] == PROTECTION_OF_THE_SCREEN and held["held_s"] < 3.0
        assert held["cut"]["power_w"] == pytest.approx(greedy.ug2 * greedy.ig2 * SOUND / MW_PER_W, rel=0.03)
        assert held["cut"]["power_w"] > held["cut"]["limit_w"] == pytest.approx(
            CFG.health_op_hold_pig2_pct / 100.0 * held["cut"]["rating_w"])

    def test_a_card_that_works_over_its_own_rating_has_its_tube_kept(self) -> None:
        """A 6P18P works at 13.1 W of the 12 it is rated at."""
        card = find_lamp(CARDS, "6P18P")
        test = _tested(CardTube(card, emission=1.03), hold_s=30.0, lamp=card)
        held, first = test["health"][HOLD_KEY], test["measurement_points"][0]
        assert first["ua"] * first["ia"] / MW_PER_W > 1.1 * card.pa_max
        assert held["cut"] is None and test["conditions"][HOLD_S_KEY] == 30.0

    def test_no_card_has_its_own_tube_cut_and_every_one_a_tube_over_the_limit(self) -> None:
        """Of the whole catalogue: one that draws a twentieth more than its card is
        kept, so is one a hair under what its anode - its screen - is let, and one a
        hair over it is not."""
        assert len(CARDS) > 40
        for card in CARDS:
            its_own = {"ua": card.ua, "ug1": card.ug1, "ug2": card.ug2, "ia": 1.05 * card.ia, "ig2": 1.05 * card.ig2}
            assert _held_at(card, lambda _n, of=its_own: of)["cut"] is None, card.tube_type
            for kind, volts, current, limit_w in (
                    (PROTECTION_OF_THE_ANODE, "ua", "ia", (card.pa_max or 0.0) * CFG.health_op_hold_pa_pct / 100.0),
                    (PROTECTION_OF_THE_SCREEN, "ug2", "ig2", (card.pig2_max or 0.0) * CFG.health_op_hold_pig2_pct / 100.0)):
                if not limit_w or its_own[volts] <= 0:
                    continue
                drawing = {**its_own, "ia": 0.5 * card.ia, "ig2": 0.5 * card.ig2}
                under, over = ({**drawing, current: share * limit_w * MW_PER_W / its_own[volts]} for share in (0.99, 1.01))
                assert _held_at(card, lambda _n, of=under: of)["cut"] is None, card.tube_type
                assert _held_at(card, lambda _n, of=over: of)["cut"]["kind"] == kind, card.tube_type

    @pytest.mark.parametrize("ia, ig2, pa_pct, pig2_pct, kind", [
        (50.0, 5.0, 100.0, 110.0, PROTECTION_OF_THE_ANODE), (50.0, 5.0, 105.0, 110.0, None),    # 12.5 W of 12
        (40.0, 8.4, 120.0, 100.0, PROTECTION_OF_THE_SCREEN), (40.0, 8.4, 120.0, 110.0, None),   # 2.1 W of 2
        # a nought is no "watch nothing": within the ratings a tube is kept, over them it is not
        (50.0, 5.0, 0.0, 110.0, PROTECTION_OF_THE_ANODE), (40.0, 8.4, 120.0, 0.0, PROTECTION_OF_THE_SCREEN),
        (47.0, 7.8, 0.0, 0.0, None)])
    def test_by_the_two_limits(
            self, ia: float, ig2: float, pa_pct: float, pig2_pct: float, kind: Optional[str]) -> None:
        point = {"ua": 250.0, "ug1": -7.3, "ug2": 250.0, "ia": ia, "ig2": ig2}
        cut = _held_at(EL84, lambda _n: point, pa_pct=pa_pct, cfg=AppConfig(health_op_hold_pig2_pct=pig2_pct))["cut"]
        assert (cut and cut["kind"]) == kind

    def test_a_card_without_ratings_has_nothing_to_cut_it_by(self) -> None:
        """(The window says of such a card that nothing guards its tube.)"""
        card = dataclasses.replace(EL84, pa_max=None, pig2_max=None)
        twice = {"ua": card.ua, "ug1": card.ug1, "ug2": card.ug2, "ia": 2.0 * card.ia, "ig2": 2.0 * card.ig2}
        assert _held_at(card, lambda _n: twice)["cut"] is None

    def test_one_wild_reading_does_not_cut_it(self) -> None:
        sound = {"ua": 250.0, "ug1": -7.3, "ug2": 250.0, "ia": 40.0, "ig2": 4.0}
        told: List[int] = []
        held = _held_at(EL84, lambda n: told.append(n) or {**sound, "ia": 60.0 if n == 3 else 40.0}, seconds=8.0)
        assert 3 in told and held["cut"] is None and held["held_s"] == pytest.approx(8.0, abs=1.0)

    def test_the_seconds_are_those_of_the_plan_at_any_pace(self) -> None:
        """Three quarters of a second are three quarters."""
        assert _tested(CardTube(EL84, emission=SOUND), hold_s=0.75)["health"][HOLD_KEY]["held_s"] == pytest.approx(
            0.75, abs=1.0)


class TestTheEndOfTheTest:

    @pytest.mark.parametrize("servo", [False, True])
    def test_without_the_emission_the_point_is_read_once_more(self, servo: bool) -> None:
        test = _tested(CardTube(EL84, emission=SOUND), hold_s=0.0, servo=servo)
        *_before, last = test["measurement_points"]
        measured_at = [point for point in test["measurement_points"]
                       if point["step"] == (STEP_BIAS_SERVO_OP if servo else STEP_OP)][-1]
        assert last["step"] == STEP_OP_END
        assert (last["ua"], last["ug2"]) == (measured_at["ua"], measured_at["ug2"])
        assert last["ug1"] == pytest.approx(measured_at["ug1"], abs=0.021)
        assert drift_of(test).pct == pytest.approx(0.0, abs=0.3)

    def test_whoever_watches_the_test_sees_that_reading(self) -> None:
        shown: List[str] = []

        def hear(_link: Any, event: Dict) -> None:
            if event["event"] == HEALTH_EVENT_LIVE_POINT:
                shown.append(event["point"]["step"])

        test = _tested(CardTube(EL84, emission=SOUND), hold_s=0.0, heard=hear)
        assert shown == [point["step"] for point in test["measurement_points"]]
        assert shown[-1] == STEP_OP_END

    def test_with_it_the_emission_begins_with_that_reading(self) -> None:
        test = _tested(CardTube(EL84, emission=SOUND), hold_s=0.0, emission_enabled=True)
        steps = [point["step"] for point in test["measurement_points"]]
        assert STEP_OP_END not in steps and STEP_EMISSION_100 in steps
        assert drift_of(test).pct == pytest.approx(0.0, abs=0.3)

    @pytest.mark.parametrize("hold_s, told", [(0.0, True), (180.0, False)])
    def test_a_current_that_has_gone_far_is_written_down(
            self, hold_s: float, told: bool, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.WARNING, logger="lm19.health"):
            _tested(_WarmsUp(**QUICK), hold_s=hold_s)
        assert any("not settled" in record.getMessage() for record in caplog.records) is told

    @pytest.mark.parametrize("tube, told", [
        (_WarmsUp(short=0.3, within_s=25.0), True), (_WarmsUp(short=-0.2, within_s=25.0), True),
        (_WarmsUp(short=0.05, within_s=25.0), False)])
    def test_so_is_one_that_has_gone_far_while_it_was_held(
            self, tube: CardTube, told: bool, caplog: pytest.LogCaptureFixture) -> None:
        """The figures of the test itself stand together by then."""
        with caplog.at_level(logging.WARNING, logger="lm19.health"):
            test = _tested(tube, hold_s=180.0)
        assert abs(drift_of(test).pct) < NEAR_PCT
        assert ("while it was held" in caplog.text) is told


class TestHowLong:
    """The plan says it; one that does not is held as the configuration has it."""

    @pytest.mark.parametrize("asked, cfg, seconds", [
        ({HOLD_S_KEY: 60}, AppConfig(), 60.0),
        ({HOLD_S_KEY: 0}, AppConfig(), 0.0),
        ({HOLD_S_KEY: -5}, AppConfig(), 0.0),
        ({}, AppConfig(), AppConfig().health_op_hold_s),
        ({}, health_config(health_op_hold_enabled_default=False), 0.0),
        ({}, health_config(health_op_hold_enabled_default=True, health_op_hold_s=90.0), 90.0),
        ({}, None, 0.0),
    ])
    def test_by_the_plan_else_by_the_configuration(self, asked: Dict, cfg: Optional[AppConfig], seconds: float) -> None:
        assert _parse_health_targets({"op": asked}, EL84, cfg).hold_s == seconds

    @pytest.mark.parametrize("asked, cfg, pa_pct", [
        ({HOLD_PA_PCT_KEY: 115}, AppConfig(), 115.0), ({}, AppConfig(), AppConfig().health_op_hold_pa_pct),
        ({}, AppConfig(health_op_hold_pa_pct=108.0), 108.0), ({}, None, 100.0)])
    def test_so_goes_the_power_it_is_held_under(
            self, asked: Dict, cfg: Optional[AppConfig], pa_pct: float) -> None:
        assert _parse_health_targets({"op": asked}, EL84, cfg).hold_pa_pct == pa_pct

    def test_the_program_holds_a_tube_for_three_minutes_unless_told(self) -> None:
        """What was enough for every tube it was tried on. A strong sound tube is
        held, and one the test itself would be ended by is not come near to."""
        assert CFG.health_op_hold_enabled_default and CFG.health_op_hold_s == 180.0
        assert 110.0 < CFG.health_op_hold_pa_pct < CFG.health_pa_safety_pct
        assert 100.0 < CFG.health_op_hold_pig2_pct < CFG.health_pig2_safety_pct


class TestHowATestWasHeld:

    @pytest.mark.parametrize("conditions, seconds", [
        ({"ua": 250.0, HOLD_S_KEY: 180.0}, 180.0),
        ({"ua": 250.0, HOLD_S_KEY: 0.0}, 0.0),
        ({"ua": 250.0}, 0.0),                   # a test of before there was a hold
        ({}, None), (None, None), ("no conditions", None),
    ])
    def test_by_its_conditions(self, conditions: Any, seconds: Optional[float]) -> None:
        assert held_for(conditions) == seconds

    @pytest.mark.parametrize("one, other, alike", [
        (180.0, 180.0, True), (180.0, 145.0, True), (180.0, 140.0, False), (180.0, 0.0, False), (0.0, 0.0, True),
        # a tube goes the fastest at first: by three per cent and more in half a minute
        (0.0, 30.0, False), (30.0, 60.0, False), (1800.0, 1500.0, True),
        (None, 180.0, True), (180.0, None, True), (None, None, True)])
    def test_two_of_them(self, one: Optional[float], other: Optional[float], alike: bool) -> None:
        assert held_alike(one, other) is alike


def test_the_tube_of_these_tests_stands_under_the_limit_a_test_is_ended_at() -> None:
    assert EL84.ua * _what_it_comes_to() / MW_PER_W < EL84.pa_max * AppConfig().health_pa_safety_pct / 100.0
