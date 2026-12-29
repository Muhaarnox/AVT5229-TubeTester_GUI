"""The servo of a Health test brings the tube to the current of its reference, S
is measured there, and the figures of the test say which current is which.

Half a milliampere was near enough whatever the current: an ECC83 of 1.2 mA was
"at its reference" at 0.78. A tube nearly there was called out of reach for want
of probes; another was led so near to zero that S could not be measured, and its
test was lost. And a reference made of such a test held the current of the servo
at the bias of the plan: the same tube was weak, at 56 %, in its next test.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import pytest

from app.health_history import srk_of_another_current_text
from i18n_setup import t
from lm19.constants import TOPOLOGY_TRIODE_CONNECTED
from lm19.health import BIAS_SERVO_OK, BIAS_SERVO_UNREACHABLE, STEP_BIAS_SERVO, r_step_top
from lm19.health_events import STEP_R
from lm19.health_refs import build_reference_from_measurement
from lm19.scan.exceptions import ProtectionError
from tests._card_tube import CardTube, Connected, every_card, health_test_of

# (at no bias of its own a tube cannot be opened any further)
CARDS = [of for of in every_card() if of.card.ug1 < 0.0]
TIED = [Connected(of.card, TOPOLOGY_TRIODE_CONNECTED, of.card.nominal_for(TOPOLOGY_TRIODE_CONNECTED))
        for of in every_card() if not of.card.is_triode and of.card.nominal_for(TOPOLOGY_TRIODE_CONNECTED)]
# Straight about its point this one is over its screen on the way there.
OVER_ITS_SCREEN = {"KT66"}
# As near as it has to come where the grid can go on, and at the end of its way.
NEAR, AT_THE_END = 0.02, 0.05


def _named(name: str) -> Connected:
    return next(of for of in CARDS if of.card.tube_type == name)


def _servo(result: Dict) -> Dict:
    return result["health"]["bias_servo"]


class TestHowNearItComes:

    @pytest.mark.parametrize("of", CARDS, ids=str)
    def test_to_the_current_of_every_card(self, of: Connected) -> None:
        """A tube that has lost a seventh of its current."""
        said = _servo(health_test_of(of, CardTube(of.card, emission=0.85), servo=True))
        assert said["status"] == BIAS_SERVO_OK
        # a step of the grid is the least there is to go by
        a_step_ma = 0.04 * of.point.s
        assert abs(said["ia"] - said["ref_ia"]) <= max(NEAR * said["ref_ia"], a_step_ma)

    @pytest.mark.parametrize("share", (0.5, 0.65))
    def test_it_is_not_called_reached_far_from_it(self, share: float) -> None:
        ends: List[str] = []
        for of in CARDS:
            said = _servo(health_test_of(of, CardTube(of.card, emission=share), servo=True))
            ends.append(said["status"])
            if said["status"] == BIAS_SERVO_OK:
                assert abs(said["ia"] - said["ref_ia"]) <= AT_THE_END * said["ref_ia"], str(of)
            else:
                assert said["status"] == BIAS_SERVO_UNREACHABLE
        assert ends.count(BIAS_SERVO_OK) > len(CARDS) / 2

    def test_the_end_of_its_way_is_near_enough(self) -> None:
        """A grid that can go no further has brought some of them to three
        per cent of their current: they stay there."""
        short = []
        for of in CARDS:
            said = _servo(health_test_of(of, CardTube(of.card, emission=0.65), servo=True))
            if said["status"] == BIAS_SERVO_OK:
                short.append(1.0 - said["ia"] / said["ref_ia"])
        assert NEAR < max(short) <= AT_THE_END

    @pytest.mark.parametrize("name, share", [("ECC91", 0.8), ("PCC88", 0.5), ("ECC91", 0.65)])
    def test_it_leaves_room_for_the_steps_of_s(self, name: str, share: float) -> None:
        """... and where that is not enough it goes back, and the test goes
        on at the bias of the plan."""
        result = health_test_of(_named(name), CardTube(_named(name).card, emission=share), servo=True)
        assert result["srk"]["s"] > 0.0
        assert all(point["ug1"] < 0.0 for point in result["measurement_points"])

    def test_the_last_volts_are_halved_to_the_end(self) -> None:
        """A 6S19P went ten steps to its current, and there were two probes
        left for the last half a volt: 98.9 of 100 mA was "out of reach"."""
        of = _named("6S19P")
        result = health_test_of(of, CardTube(of.card, emission=0.7), servo=True)
        assert _servo(result)["status"] == BIAS_SERVO_OK
        probes = [p for p in result["measurement_points"] if p["step"].startswith(STEP_BIAS_SERVO)]
        assert len(probes) > 10


class TestAReferenceMadeOfSuchATest:

    WEAK = 0.7

    def _reference(self) -> Tuple[Connected, Dict, Dict]:
        of = _named("EL84")
        first = health_test_of(of, CardTube(of.card, emission=self.WEAK), servo=True)
        assert _servo(first)["status"] == BIAS_SERVO_OK
        return of, first, {"lamp_id": "L1", "conditions": first["conditions"],
                           "reference": build_reference_from_measurement(first)}

    def test_holds_the_current_of_its_point_and_that_of_its_slopes(self) -> None:
        of, _first, reference = self._reference()
        values = reference["reference"]
        assert values["ia"] == pytest.approx(self.WEAK * of.card.ia, rel=0.02)
        assert values["ig2"] == pytest.approx(self.WEAK * of.card.ig2, rel=0.05)
        assert values["ia_srk"] == pytest.approx(of.card.ia, rel=0.02)

    def test_the_tube_it_was_made_of_is_a_hundred_per_cent_of_it(self) -> None:
        of, _first, reference = self._reference()
        again = health_test_of(of, CardTube(of.card, emission=self.WEAK), servo=True, reference=reference)
        metrics = again["health"]["metrics"]
        assert _servo(again)["ref_ia"] == pytest.approx(of.card.ia, rel=0.02)
        for name in ("ia_pct", "ia_plan_pct", "s_pct", "r_pct"):
            assert metrics[name] == pytest.approx(100.0, abs=3.0), name
        assert again["health"]["index"] == pytest.approx(100.0, abs=3.0)
        assert srk_of_another_current_text(again) == ""

    def test_without_the_servo_its_slopes_are_said_to_be_of_another_current(self) -> None:
        of, first, reference = self._reference()
        plain = health_test_of(of, CardTube(of.card, emission=self.WEAK), reference=reference)
        assert plain["health"]["metrics"]["ia_pct"] == pytest.approx(100.0, abs=3.0)
        assert srk_of_another_current_text(plain) == t(
            "health.Result_srk_of_a_servo", ia=f"{first['health']['raw']['ia_op']:.1f}")

    def test_one_of_a_test_without_it_is_as_it_was(self) -> None:
        of = _named("EL84")
        values = build_reference_from_measurement(health_test_of(of, CardTube(of.card)))
        assert values["ia"] == pytest.approx(of.card.ia, rel=0.02) and values["ia_srk"] is None


class TestAScreenThatFollowsTheAnode:

    @pytest.mark.parametrize("of", [of for of in TIED if of.card.tube_type in OVER_ITS_SCREEN], ids=str)
    def test_one_past_the_power_of_its_screen_ends_itself(self, of: Connected) -> None:
        with pytest.raises(ProtectionError):
            health_test_of(of, CardTube(of.card, of.point))

    @pytest.mark.parametrize("of", [of for of in TIED if of.card.tube_type not in OVER_ITS_SCREEN], ids=str)
    def test_s_and_r_are_those_the_card_gives_the_two_together(self, of: Connected) -> None:
        """Those of the anode alone were set against them: a sixth too low for
        a 6F6S, and the index with them."""
        result = health_test_of(of, CardTube(of.card, of.point))
        metrics = result["health"]["metrics"]
        # (a card may give the one and not the other)
        told = {name: metrics[name] for name, value in (("s_pct", of.point.s), ("r_pct", of.point.r)) if value}
        assert told == pytest.approx(dict.fromkeys(told, 100.0), abs=2.0)
        share_of_the_anode = 1.0 - of.card.ig2 / of.card.ia
        assert not of.point.s or result["srk"]["s"] == pytest.approx(share_of_the_anode * of.point.s, rel=0.03)

    @pytest.mark.parametrize("above, reads_low", [(0.0, True), (40.0, False), (40.0, True)])
    def test_it_stands_as_far_from_it_at_both_steps_of_r(self, above: float, reads_low: bool) -> None:
        """At 40 V above the anode it stood at the most its supply gives for
        the upper step alone; and it followed the reading of the anode, a volt
        less than it was told."""
        of = next(of for of in TIED if of.card.tube_type == "EL84") if any(
            of.card.tube_type == "EL84" for of in TIED) else TIED[0]
        told: List[Tuple[str, int]] = []
        result = health_test_of(of, CardTube(of.card, of.point), screen_above=above, ua=255.0,
                                reads_low=reads_low, told=told)
        steps = [p for p in result["measurement_points"] if p["step"].startswith(STEP_R)]
        assert len(steps) == 2
        pairs = [(int(first[1]), int(second[1])) for first, second in zip(told, told[1:])
                 if first[0] == "Ua" and second[0] == "Ug2" and first[1] and second[1]]
        assert pairs and {ug2 - ua for ua, ug2 in pairs} == {int(above)}
        assert max(ug2 for _ua, ug2 in pairs) <= 300

    def test_the_step_goes_no_higher_than_the_screen_can_follow(self) -> None:
        card = _named("EL84").card
        assert r_step_top(card, 250.0, 40.0) == 260.0
        assert r_step_top(card, 250.0, -20.0) == r_step_top(card, 250.0) == card.ua_reach
