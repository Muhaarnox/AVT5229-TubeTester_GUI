"""The steps ±δ of a Health test have one default.

A plan that names no steps took them from three places: the window filled
its plan in with a share of the config (5 % as shipped), the test itself
with a constant share (10 %), the preview of the steps with fixed volts
(25 / 0.84 / 13 V) — a plan without steps was previewed with one set and
measured with another. One rule now, ``health.default_deltas``: a share
of the voltage of each electrode within the limits of the config; the
window, the test and the preview take it, and the share of the program
is that of the shipped file.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Dict, List

import pytest


from lm19.app_config import AppConfig
from lm19.calibration import CalibrationData
from lm19.config import LampConfig, LampRange
from lm19.constants import TOPOLOGY_PENTODE
from lm19.health import default_deltas, run_health_test
from lm19.health_planning import compute_planned_steps
from lm19.health_refs import REFERENCE_SOURCE_DATASHEET
from tests._health_rig import FakeClient, health_config, health_lamp, make_health_tab

pytestmark = pytest.mark.usefixtures("no_waiting")

# ── module local constants ──
# a config whose steps differ from every shipped figure: the shares and
# the limits a step is held within
DELTAS = dict(
    health_delta_pct=8,
    health_delta_ua_min_v=12.0, health_delta_ua_max_v=40.0,
    health_delta_ug1_min_v=0.4, health_delta_ug1_max_v=1.6,
    health_delta_ug2_pct=6,
    health_delta_ug2_min_v=6.0, health_delta_ug2_max_v=30.0,
)
CONFIG = dataclasses.replace(AppConfig(), **DELTAS)
# an operating point and its steps by that config: 8 % of the anode and
# of the grid, 6 % of the screen
UA, UG1, UG2 = 250.0, -10.0, 200.0
STEPS = (20.0, 0.8, 12.0)
SHIPPED = Path(__file__).resolve().parents[1] / "config" / "health.json"


def _pentode(ua: float = UA, ug1: float = UG1,
             ug2: float = UG2) -> LampConfig:
    return LampConfig(
        tube_type="EL84", socket="B", anodes=1, warmup_s=120,
        topology=TOPOLOGY_PENTODE, uh=6.3, ih=0.76, ug1=ug1, ua=ua,
        ia=48.0, ug2=ug2, ig2=5.5, s=11.0, r=38.0, k=19.0,
        ranges={"ua": LampRange(0, 400, 10), "ug1": LampRange(-24, 0, 1),
                "ug2": LampRange(0, 400, 10)},
        limits={})


class TestTheRule:

    def test_a_share_of_each_electrode(self) -> None:
        assert default_deltas(CONFIG, UA, UG1, UG2) == pytest.approx(STEPS)

    @pytest.mark.parametrize("ua, ug1, ug2, steps", [
        # each held at the lower end of its limits ...
        (100.0, -2.0, 50.0, (12.0, 0.4, 6.0)),
        # ... and at the upper one
        (600.0, -30.0, 600.0, (40.0, 1.6, 30.0)),
        # a screen at no voltage takes the smallest step
        (UA, UG1, 0.0, (20.0, 0.8, 6.0)),
    ])
    def test_within_the_limits(self, ua: float, ug1: float, ug2: float,
                               steps: tuple) -> None:
        assert default_deltas(CONFIG, ua, ug1, ug2) == pytest.approx(steps)


class TestTheWindowFillsThePlanByIt:

    def test_the_plan_of_a_lamp(self, qapp) -> None:
        lamp = _pentode()
        tab = make_health_tab(CONFIG, lamps=[lamp], tube_type=lamp.tube_type, lamp_id="L1")
        try:
            tab.plan.fill_from(lamp)
            assert (tab.plan.delta_ua.value(), tab.plan.delta_ug1.value(),
                    tab.plan.delta_ug2.value()) == pytest.approx(STEPS)
        finally:
            tab.deleteLater()


class TestTheTestTakesItWhereThePlanNamesNone:
    """The steps the test records are those it measured with."""

    # the point of the plan: the screen below the anode, so a step of
    # the screen taken of the anode voltage is another step
    OP = {"ua": 250.0, "ug1": -7.3, "ug2": 200.0}

    @classmethod
    def _run(cls, plan_steps: Dict[str, float]) -> Dict[str, float]:
        measured = run_health_test(
            client=FakeClient(), lamp=health_lamp(), cfg=health_config(**DELTAS),
            calibration=CalibrationData(), lamp_id="D1", name="steps",
            reference_mode=REFERENCE_SOURCE_DATASHEET, emission_enabled=False, warmup_s=60,
            measurement_plan={"op": dict(cls.OP),
                              "srk": dict(points=5, repeats=3,
                                          **plan_steps)})
        return measured["measurement_plan"]["srk"]

    def test_a_plan_without_steps(self) -> None:
        """EL84 at 250 V / −7.3 V / 200 V: 20 V, 0.6 V (0.584 on the
        0.04 V step of the grid supply), 12 V."""
        srk = self._run({})
        assert (srk["delta_ua"], srk["delta_ug1"], srk["delta_ug2"]) == (
            pytest.approx((20.0, 0.6, 12.0)))

    def test_a_plan_with_steps_keeps_them(self) -> None:
        named = {"delta_ua": 25.0, "delta_ug1": 0.84, "delta_ug2": 13.0}
        srk = self._run(named)
        assert {key: srk[key] for key in named} == pytest.approx(named)


class TestThePreviewTakesIt:

    @staticmethod
    def _step(steps: List[Dict], label: str) -> Dict:
        return next(step for step in steps if step["step"] == label)

    def test_a_plan_without_steps(self) -> None:
        """The steps are of the point of the plan, not of the catalogue
        point of the lamp."""
        steps = compute_planned_steps(
            plan={"op": {"ua": UA, "ug1": UG1, "ug2": UG2},
                  "srk": {"points": 5, "repeats": 3}},
            lamp=_pentode(ua=300.0, ug1=-7.0, ug2=250.0),
            emission_enabled=False, uh_ratio_default=0.8, cfg=CONFIG)
        step_ua, step_ug1, step_ug2 = STEPS
        assert self._step(steps, "R-")["ua"] == pytest.approx(UA - step_ua)
        assert self._step(steps, "R+")["ua"] == pytest.approx(UA + step_ua)
        assert self._step(steps, "S-")["ug1"] == pytest.approx(UG1 - step_ug1)
        assert self._step(steps, "S+")["ug1"] == pytest.approx(UG1 + step_ug1)
        assert self._step(steps, "Sg2-")["ug2"] == pytest.approx(
            UG2 - step_ug2)
        assert self._step(steps, "Sg2+")["ug2"] == pytest.approx(
            UG2 + step_ug2)


class TestTheDefaultOfTheProgram:

    def test_the_share_is_that_of_the_shipped_file(self) -> None:
        """Without the key in the file the program steps as the file it
        ships does — it stepped by 10 % beside a file of 5 %."""
        shipped = json.loads(SHIPPED.read_text(encoding="utf-8"))
        assert AppConfig().health_delta_pct == shipped["delta_pct"]
