"""A step of a Health plan that is too much for the tube is taken narrower.

The powers of a tube are watched on its way to the point, and not on the steps
around it: those the program takes by itself are small. The fields take ten
volts of the grid and a hundred of the anode: an EL84 stood at 31 W of 12, with
3.5 W on a screen of 2, for three seconds, and a 6S19P went into the protection
of the tester -- of a plan that was called valid.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Tuple

import pytest

from app.main_window import MainWindow
from app.ui_theme import STYLE_INPUT_WARN
from i18n_setup import t
from lm19.app_config import AppConfig
from lm19.config import find_lamp, load_lamps
from lm19.constants import MW_PER_W, TOPOLOGY_TRIODE_CONNECTED
from lm19.health_events import STEP_R, STEP_S, STEP_SG2
from lm19.health_planning import compute_planned_steps
from lm19.health_targets import _parse_health_targets, srk_steps, steps_of_a_plan, trips_at_w
from lm19.protocol import decode_ug1
from lm19.scan.exceptions import PROTECTION_OF_THE_ANODE, PROTECTION_OF_THE_SCREEN
from tests._card_tube import CardTube, Connected, every_card, health_test_of

CFG = AppConfig()
TIED = [Connected(lamp, TOPOLOGY_TRIODE_CONNECTED, lamp.triode_connected)
        for lamp in load_lamps() if lamp.triode_connected is not None]
CARDS = every_card() + TIED
# As wide as the fields of the plan take them, each by itself.
WIDE = [{"delta_ug1": 10.0}, {"delta_ua": 100.0}, {"delta_ug2": 100.0}]
# (a reading is of a tube a little beside its point)
WITHIN = 1.03


def _tube(of: Connected, strength: float = 1.0) -> CardTube:
    return CardTube(of.card, of.point if of.mode == TOPOLOGY_TRIODE_CONNECTED else None, emission=strength)


def _powers(record: Dict) -> Dict[str, float]:
    """The most the tube came to on the steps around its point, W."""
    around = [point for point in record["measurement_points"]
              if str(point["step"]).startswith((STEP_S, STEP_R, STEP_SG2))]
    assert around
    return {PROTECTION_OF_THE_ANODE: max(point["ua"] * point["ia"] for point in around) / MW_PER_W,
            PROTECTION_OF_THE_SCREEN: max(point["ug2"] * (point.get("ig2") or 0.0) for point in around) / MW_PER_W}


# (one stronger still is ended on its way to the point)
@pytest.mark.parametrize("strength", [1.0, 1.15], ids=["as its card", "a strong one"])
@pytest.mark.parametrize("steps", WIDE, ids=lambda steps: next(iter(steps)))
@pytest.mark.parametrize("name", ["EL84", "6S19P", "ECC82", "KT88", "6AC7"])
def test_no_step_takes_the_tube_over_what_ends_a_test(name: str, steps: Dict[str, float], strength: float) -> None:
    """... nor over what the steps the program takes by itself come to: those
    are not narrowed, and of a steep tube they are over it too."""
    of = next(one for one in CARDS if one.card.tube_type == name)
    by_itself = _powers(health_test_of(of, _tube(of, strength), cfg=CFG))
    asked = _powers(health_test_of(of, _tube(of, strength), cfg=CFG, steps=steps))
    for kind, limit in trips_at_w(of.card, CFG).items():
        if limit:
            assert asked[kind] <= WITHIN * max(limit, by_itself[kind]), kind


@pytest.mark.parametrize("of", CARDS, ids=str)
def test_a_step_the_program_takes_by_itself_is_not_narrowed(of: Connected) -> None:
    """The S of a tube would be another than that of its tests before."""
    tied = of.mode == TOPOLOGY_TRIODE_CONNECTED
    plan = {"ug2_track_ua": tied, "op": {"ua": of.point.ua, "ug1": of.point.ug1, "ug2": of.point.ug2}}
    assert steps_of_a_plan(plan, of.card, CFG).held == ()


@pytest.mark.parametrize("steps, taken", [({"delta_ug1": 1.0}, 1.0), ({"delta_ug1": 10.0}, 1.52)])
def test_one_the_tube_bears_is_taken_as_it_is(steps: Dict[str, float], taken: float) -> None:
    """16.2 W of an EL84 at 250 V are 64.8 mA, 16.8 over its point: a volt and a
    half of a grid of 11.3 mA/V."""
    assert steps_of_a_plan({"srk": steps}, find_lamp(load_lamps(), "EL84"), CFG).delta_ug1 == pytest.approx(taken, abs=0.05)


def test_one_that_closes_the_tube_is_not_too_wide_for_it() -> None:
    """With no room above the point S is measured below it alone, whatever the
    power at the point is."""
    cfg = replace(CFG, health_delta_ug1_min_v=0.1)
    steps = steps_of_a_plan({"op": {"ua": 250.0, "ug2": 250.0, "ug1": 0.0}, "srk": {"delta_ug1": 3.0}},
                            find_lamp(load_lamps(), "EL84"), cfg)
    assert steps.s_from_below and steps.delta_ug1 == 0.5 and "ug1" not in {held.output for held in steps.held}


@pytest.mark.parametrize("read, taken, kind", [
    # 64.8 mA are the 16.2 W. A tube that draws more is steeper by as much, one
    # that is opened less is less steep, by about the root of it
    (dict(ia=55.2, ig2=6.3), (64.8 - 55.2) / (11.3 * 1.15), PROTECTION_OF_THE_ANODE),
    (dict(ia=24.0, ig2=2.8), (64.8 - 24.0) / (11.3 * 0.5 ** 0.5), PROTECTION_OF_THE_ANODE),
    # 9.6 mA of the screen are its 2.4 W, and it takes its share of what the
    # grid lets through
    (dict(ia=48.0, ig2=8.0), 48.0 * (9.6 / 8.0 - 1.0) / 11.3, PROTECTION_OF_THE_SCREEN)],
    ids=["a strong tube", "one opened less", "a greedy screen"])
def test_as_far_as_the_reading_of_the_point_lets_it(read: Dict[str, float], taken: float, kind: str) -> None:
    el84 = find_lamp(load_lamps(), "EL84")
    targets = _parse_health_targets({"srk": {"delta_ug1": 10.0}, "op": {"ug1": -12.0 if read["ia"] < 30.0 else el84.ug1}}, el84, CFG)
    held, = srk_steps(targets, CFG, read).held
    assert held.kind == kind and held.taken_v == pytest.approx(taken, rel=0.04)


def test_the_test_steps_where_its_plan_says() -> None:
    of = next(one for one in CARDS if one.card.tube_type == "EL84")
    told: List[Tuple[str, int]] = []
    steps = {"delta_ua": 100.0, "delta_ug1": 10.0, "delta_ug2": 100.0}
    record = health_test_of(of, _tube(of), cfg=CFG, told=told, steps=steps)
    planned = compute_planned_steps(plan={"srk": {**steps, "points": 3}}, lamp=of.card, emission_enabled=False,
                                    uh_ratio_default=0.8, cfg=CFG)
    for output, key, decode in (("Ua", "ua", float), ("Ug2", "ug2", float), ("Ug1", "ug1", decode_ug1)):
        sent = [decode(value) for name, value in told if name == output]
        for step in planned:
            assert any(value == pytest.approx(step[key], abs=0.6 if output != "Ug1" else 0.06) for value in sent), step
    # ... and its record names the steps it took: "Repeat test" loads them
    kept = record["measurement_plan"]["srk"]
    assert (kept["delta_ua"], kept["delta_ug1"], kept["delta_ug2"]) < (100.0, 10.0, 100.0)


def test_the_plan_says_so_before_the_test(window: MainWindow) -> None:
    tab, el84 = window.health_tab, find_lamp(load_lamps(), "EL84")
    tab.tube_combo.setCurrentText("EL84")
    tab.plan.delta_ug1.setValue(10.0)
    taken = steps_of_a_plan(tab.plan.measurement_plan(el84, 1), el84, window.app_config)
    held, = taken.held
    assert held.kind == PROTECTION_OF_THE_ANODE and 28.0 < held.power_w < 36.0
    said = tab.plan.validation_label.text()
    in_its_words = t("health.Plan_warn_step_held", name=t("common.Ug1"), asked="10", taken=f"{held.taken_v:g}",
                     what="Pa", power=f"{held.power_w:.1f}", limit="16.2")
    assert in_its_words in said
    # (it is the power that has narrowed it, and not the room below 0 V)
    low, high = min(taken.biases), max(taken.biases)
    assert t("health.Plan_warn_s_narrower", low=f"{low:.2f}", high=f"{high:.2f}") not in said
    assert tab.plan.delta_ug1.styleSheet() == STYLE_INPUT_WARN and tab.run.quick_btn.isEnabled()
    tab.plan.delta_ug1.setValue(0.72)
    assert in_its_words not in tab.plan.validation_label.text()
