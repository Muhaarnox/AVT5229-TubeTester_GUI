"""What a Health test measures is the tube, and where it is not the test says so.

The emission of a worn ECC83 was read on its way down, two seconds after its
heater had been lowered: a hundredth of a milliampere in a second is nothing to
an EL84 and a per cent of that tube. A tube tested on half its heater got the
whole of it for the emission alone, and its cathode no time to follow. S of a
tube whose point is at no bias could not be measured at all. The steps of a
sweep were called one name, and the plan listed two of its five.
"""
from __future__ import annotations

import random
import statistics
import time
from typing import Any, Dict, List, Optional, Tuple

import pytest

from app.health_steps import lone_step_name, step_names
from i18n_setup import available_locales, locale_override, t
from lm19.analysis import noise_of_a_current, slope_at_the_first
from lm19.app_config import AppConfig, load_app_config
from lm19.calibration import CalibrationData
from lm19.config import LampConfig, find_lamp, load_lamps
from lm19.health import (
    EMISSION_MODE_SINGLE, EMISSION_MODE_SWEEP, KNEE_CONF_LOW, STEP_BIAS_SERVO, STEP_BIAS_SERVO_OP,
    STEP_BIAS_SERVO_RESTORE, default_deltas, heater_share_of, recorded_heater_off, run_health_test, step_of_s)
from lm19.health_events import (
    HEALTH_EVENT_LIVE_POINT, HEATER_SHARE_KEY, STEP_EMISSION_100, STEP_EMISSION_80, STEP_OP, STEP_R, STEP_S, STEP_SG2,
    STEP_SRK)
from lm19.health_planning import compute_planned_steps
from lm19.health_refs import REFERENCE_KIND_DATASHEET, resolve_reference
from lm19.health_targets import _ug1_steps_of_s
from lm19.protocol import encode_ug1, encode_uh
from lm19.scan import _read_measurement_point
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import virtual_timebase
from lm19.simulator.tube import SpecimenSpec
from tests._card_tube import CardTube, every_card, health_test_of
from tests._sim_rig import quick_link, warm_up

LAMPS = load_lamps()


def _lamp(name: str) -> LampConfig:
    lamp = find_lamp(LAMPS, name)
    assert lamp is not None
    return lamp


# What a cathode has settled at after so long, it stays at, s.
FOR_GOOD_S = 300.0


class _Tested:
    """A Health test of a specimen with its emission, on the simulated tester
    with a cathode that takes its time -- and what the same tube on the same
    tester settles at, the whole heater and the lowered one held for good."""

    def __init__(self, name: str, wear: float = 0.0, *, mode: str = EMISSION_MODE_SINGLE, heater: float = 1.0,
                 cfg: Optional[AppConfig] = None) -> None:
        self.lamp, self.events = _lamp(name), []
        lamp, cfg = self.lamp, cfg or AppConfig()
        session = SimulatorSession()
        session.set_noise(False)
        with virtual_timebase(session) as clock:
            link = quick_link(session)
            session.insert(name, SpecimenSpec("the tube", emission_wear=wear))
            warm_up(session, heater * lamp.uh, heater * lamp.ih if not lamp.uh else 0.0)
            began = clock.now
            deltas = default_deltas(cfg, lamp.ua, lamp.ug1, lamp.ug2)
            self.record = run_health_test(
                client=link, lamp=lamp, cfg=cfg, calibration=CalibrationData(), lamp_id="L1", name="L1",
                reference_mode=REFERENCE_KIND_DATASHEET,
                reference=resolve_reference(REFERENCE_KIND_DATASHEET, name, "L1", None, lamp),
                emission_enabled=True, warmup_s=lamp.warmup_s, progress=self.events.append,
                measurement_plan={
                    "an": 1, "op": {"ua": lamp.ua, "ug1": lamp.ug1, "ug2": lamp.ug2, "uh": lamp.uh, "ih": lamp.ih},
                    "srk": {"delta_ua": deltas[0], "delta_ug1": deltas[1], "delta_ug2": deltas[2], "points": 5, "repeats": 1},
                    "emission": {"enabled": True, "uh_ratio": 0.8, "mode": mode}, "bias_servo": {"enabled": False}})
            self.took_s = clock.now - began
            self.at: Dict[float, float] = {}
            for output, value in (("Ua", int(lamp.ua)), ("Ug2", int(lamp.ug2)), ("Ug1", encode_ug1(lamp.ug1))):
                link.set_param(output, value)
            for share in (1.0, 0.8):
                link.set_param("Uh", encode_uh(share * lamp.uh))
                time.sleep(FOR_GOOD_S)
                self.at[share] = _read_measurement_point(link, CalibrationData(), 5, 0.1)["ia"]

    @property
    def health(self) -> Dict:
        return self.record["health"]

    @property
    def settling(self) -> Dict:
        return self.health["raw"]["uh80_stabilization"]


class TestTheCurrentOfTheLoweredHeater:

    @pytest.mark.parametrize("name", ["ECC83", "6SL7", "ECC82", "EL84"])
    @pytest.mark.parametrize("wear", [0.0, 0.5, 0.75, 0.8])
    def test_is_the_one_it_settles_at(self, name: str, wear: float) -> None:
        """The current of a worn cathode stands still on its way down: at the
        moment it can no longer give it. (An ECC83 read then, or by the measure
        of a large current, was "in order".)"""
        tested = _Tested(name, wear)
        assert tested.settling["stable"]
        assert tested.health["metrics"]["emission_ratio"] == pytest.approx(tested.at[0.8] / tested.at[1.0], abs=0.02)

    def test_a_small_one_is_judged_by_its_own_measure(self) -> None:
        """A hundredth of a milliampere in a second is a per cent of an ECC83:
        with the least time set short, nothing else holds it."""
        tested = _Tested("ECC83", cfg=AppConfig(health_emission_stable_min_s=5))
        assert tested.settling["stable"]
        assert tested.health["metrics"]["emission_ratio"] == pytest.approx(tested.at[0.8] / tested.at[1.0], abs=0.015)

    def test_one_that_has_not_settled_is_not_called_so(self) -> None:
        cfg = AppConfig(health_emission_stable_min_s=5, health_emission_stable_max_s=5,
                        health_emission_stable_window_points=3)
        tested = _Tested("EL84", 0.8, cfg=cfg)
        assert not tested.settling["stable"] and tested.health["confidence"] == KNEE_CONF_LOW
        assert tested.settling["elapsed_s"] <= 5 + 3 * cfg.health_emission_sample_period_s + 1

    @pytest.mark.parametrize("least", [20, 50])
    def test_the_least_time_of_the_config_is_waited_for(self, least: int) -> None:
        """The field was read by nobody, but as the most there is."""
        cfg = AppConfig(health_emission_stable_min_s=least)
        assert _Tested("EL84", cfg=cfg).settling["elapsed_s"] >= least
        assert load_app_config().health_emission_stable_min_s == AppConfig().health_emission_stable_min_s


class TestATubeThatWasFoundOnALowHeater:

    def test_warms_through_before_its_whole_heater_is_read(self) -> None:
        """Its emission came out above one: the lowered heater, read last, had
        the warmer cathode."""
        cold = _Tested("ECC82", heater=0.6)
        ratio = cold.health["metrics"]["emission_ratio"]
        assert ratio <= 1.0 and ratio == pytest.approx(cold.at[0.8] / cold.at[1.0], abs=0.03)
        assert cold.health["raw"]["ia100"] == pytest.approx(cold.at[1.0], rel=0.03)
        # ... and the point it was tested at was read on the low one
        off = recorded_heater_off(cold.record)
        assert off is not None and off.pct == pytest.approx(60.0, abs=2.0)
        assert cold.health["raw"]["ia_op"] < 0.9 * cold.at[1.0]

    def test_one_on_its_own_heater_is_not_kept_waiting(self) -> None:
        warm = _Tested("ECC82")
        assert recorded_heater_off(warm.record) is None
        assert warm.took_s < _Tested("ECC82", heater=0.6).took_s - 5.0


class _Bending(CardTube):
    """A triode that is its card at the point of the card alone: from there on
    its current goes by the 3/2 law, as that of a tube does."""

    def currents(self, **at: Any) -> Tuple[float, float]:
        straight, screen = super().currents(**at)
        return self._point.ia * max(0.0, 1.0 + (straight / self._point.ia - 1.0) / 1.5) ** 1.5, screen


class TestSOfATubeAtNoBias:

    @pytest.mark.parametrize("ug1, delta, step, below", [
        (0.0, 0.5, 0.5, True), (-0.5, 0.5, 0.5, True), (0.0, 3.0, 0.5, True), (-0.6, 0.5, 0.5, False),
        (-8.0, 1.0, 1.0, False), (-2.0, 2.0, 1.96, False), (-2.0, 5.0, 1.96, False)])
    def test_the_steps_stay_under_zero(self, ug1: float, delta: float, step: float, below: bool) -> None:
        assert step_of_s(ug1, delta) == (pytest.approx(step), below)
        for points in (2, 3, 5, 9):
            steps = _ug1_steps_of_s(ug1, delta, points)
            assert len(set(steps)) == len(steps) >= 2 and max(steps) < 0.0 and ug1 not in steps
            assert max(steps) - min(steps) <= 2.0 * step + 1e-6
            assert (max(steps) < ug1) == below

    def test_a_bias_above_zero_is_an_error_of_the_program(self) -> None:
        with pytest.raises(ValueError):
            _ug1_steps_of_s(0.5, 1.0, 3)

    def test_the_slope_is_that_of_the_point_and_not_of_the_steps_below_it(self) -> None:
        """Of a curve that bends: 10 x² has the slope 40 at 2 and 30 between
        there and 1."""
        xs = [2.0, 1.5, 1.0]
        assert slope_at_the_first(xs, [10.0 * x * x for x in xs]) == pytest.approx(40.0)
        assert slope_at_the_first([2.0, 1.0], [40.0, 10.0]) is None      # (no telling how it bends)

    @pytest.mark.parametrize("reads_low", [False, True])
    @pytest.mark.parametrize("name", ["ECL82T"])
    @pytest.mark.parametrize("tube", [CardTube, _Bending])
    def test_a_card_with_its_point_there_can_be_tested(self, name: str, tube: type, reads_low: bool) -> None:
        """... on the tester of the user too, whose grid stands lower than it was
        told: with the point by its plan and the steps by their readings a new
        tube had four fifths of its S."""
        of = next(card for card in every_card() if card.card.tube_type == name)
        assert of.card.ug1 == 0.0
        test = health_test_of(of, tube(of.card), reads_low=reads_low)
        assert test["srk"]["s"] == pytest.approx(of.card.s, rel=0.04)
        # (its anode is read by whole volts, over a dozen of them)
        assert test["srk"]["r"] == pytest.approx(CardTube(of.card).r, rel=0.1 if reads_low else 0.05)
        assert all(point["ug1"] <= 0.0 for point in test["measurement_points"])

    def test_a_step_that_is_too_wide_is_cut_and_the_record_says_by_which_it_was_made(self) -> None:
        """Six volts down from the point run into the cut-off of the tube."""
        of = next(card for card in every_card() if card.card.tube_type == "ECL82T")
        wide = AppConfig(health_delta_ug1_min_v=3.0, health_delta_ug1_max_v=3.0)
        test = health_test_of(of, _Bending(of.card), cfg=wide)
        assert test["srk"]["s"] == pytest.approx(of.card.s, rel=0.04)
        assert test["measurement_plan"]["srk"]["delta_ug1"] == 0.5

    def test_and_is_told_as_less_sure_by_as_much_as_it_is(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The noise of the current weighs more in a slope read off to one side
        than in a difference over the same volts, and the ± of S is to say so."""
        noise, delta = random.Random(1), 0.5
        def current(volts: float) -> float:
            return 20.0 + 4.0 * volts + noise.gauss(0.0, 0.05)
        aside = [slope_at_the_first([0.0, -delta, -2.0 * delta], [current(v) for v in (0.0, -delta, -2.0 * delta)])
                 for _ in range(4000)]
        around = [(current(delta) - current(-delta)) / (2.0 * delta) for _ in range(4000)]
        less_sure = statistics.pstdev(aside) / statistics.pstdev(around)

        asked: List[float] = []
        monkeypatch.setattr("lm19.health_srk.estimate_srk_uncertainty",
                            lambda s, r, over_ua, over_ug1, *more, **named: asked.append(over_ug1) or {})
        for name in ("ECL82T", "ECC82"):
            of = next(card for card in every_card() if card.card.tube_type == name)
            test = health_test_of(of, CardTube(of.card))
            asked[-1] = test["measurement_plan"]["srk"]["delta_ug1"] / asked[-1]
        assert asked == [pytest.approx(less_sure, rel=0.05), pytest.approx(1.0)]


def test_the_noise_of_a_tube_is_that_of_its_current(monkeypatch: pytest.MonkeyPatch) -> None:
    """R of a KT88 at 155 mA was given within the noise of 30."""
    asked: List[float] = []
    for name in ("estimate_srk_uncertainty", "estimate_sg2_uncertainty"):
        monkeypatch.setattr(f"lm19.health_srk.{name}", lambda *_a, sigma_ia, **_k: asked.append(sigma_ia) or {})
    of = next(card for card in every_card() if card.card.tube_type == "KT88")
    test = health_test_of(of, CardTube(of.card))
    noise_ma = noise_of_a_current(test["health"]["raw"]["ia_op"])
    assert noise_ma > 0.2 and asked == [pytest.approx(noise_ma, rel=0.02)] * 2


class TestTheStepsAreCalledByWhatTheyAre:

    def test_every_level_of_a_sweep_by_its_heater(self) -> None:
        """All of them were "emission_80"."""
        points = _Tested("EL84", mode=EMISSION_MODE_SWEEP).record["measurement_points"]
        names = [name for name, point in zip(step_names(points), points)
                 if point["step"] in (STEP_EMISSION_100, STEP_EMISSION_80)]
        shares = [round(100.0 * heater_share_of(point, points)) for point in points if point["step"] == STEP_EMISSION_80]
        assert names == [t("health.step_emission_at", pct=pct) for pct in (100, *shares)]
        assert len(set(names)) == len(names) >= 4

    def test_while_it_runs_and_when_it_is_over_alike(self) -> None:
        tested = _Tested("EL84", mode=EMISSION_MODE_SWEEP)
        live = [event["point"] for event in tested.events if event.get("event") == HEALTH_EVENT_LIVE_POINT]
        assert [point[HEATER_SHARE_KEY] for point in live if point.get("step") == STEP_EMISSION_80] == [
            point[HEATER_SHARE_KEY] for point in tested.record["measurement_points"] if point["step"] == STEP_EMISSION_80]
        at = next(n for n, point in enumerate(live) if point.get("step") == STEP_EMISSION_80)
        assert lone_step_name(live[at], live[:at + 1]) in step_names(tested.record["measurement_points"])

    def test_of_a_record_that_does_not_keep_it_by_the_readings(self) -> None:
        points = [{"step": STEP_OP, "uh": 6.3}, {"step": STEP_EMISSION_100, "uh": 6.28}, {"step": STEP_EMISSION_80, "uh": 5.02}]
        assert step_names(points)[1:] == [t("health.step_emission_at", pct=100), t("health.step_emission_at", pct=80)]

    @pytest.mark.parametrize("mode, levels", [(EMISSION_MODE_SINGLE, 2), (EMISSION_MODE_SWEEP, 6)])
    @pytest.mark.parametrize("name", ["EL84", "ECC82", "ECL82T"])
    def test_the_plan_lists_the_steps_of_the_test(self, name: str, mode: str, levels: int) -> None:
        lamp, cfg = _lamp(name), AppConfig()
        deltas = default_deltas(cfg, lamp.ua, lamp.ug1, lamp.ug2)
        plan = {"op": {"ua": lamp.ua, "ug1": lamp.ug1, "ug2": lamp.ug2},
                "srk": {"delta_ua": deltas[0], "delta_ug1": deltas[1], "delta_ug2": deltas[2], "points": 5},
                "emission": {"uh_ratio": 0.8, "mode": mode}}
        planned = compute_planned_steps(plan=plan, lamp=lamp, emission_enabled=True, uh_ratio_default=0.8, cfg=cfg)
        assert len([step for step in planned if step["of"] in (STEP_EMISSION_100, STEP_EMISSION_80)]) == levels
        if name == "ECL82T":        # (at no bias: below it alone)
            assert [step["ug1"] for step in planned if step["of"] == STEP_S] == _ug1_steps_of_s(0.0, deltas[1], 3)
            return
        taken = _Tested(name, mode=mode).record["measurement_points"]
        for kind in (STEP_OP, STEP_EMISSION_100, STEP_EMISSION_80):
            asked = [step["uh"] for step in planned if step["of"] == kind]
            made = [point["uh"] for point in taken if point["step"] == kind]
            # (how far below the last of them a sweep goes on, the tube says)
            assert asked == pytest.approx(made[:len(asked)], abs=0.15) and asked, kind
        slopes = [step for step in planned if step["of"] in (STEP_S, STEP_R, STEP_SG2)]
        assert len(slopes) == len([point for point in taken if point["step"].startswith(STEP_SRK)])

    @pytest.mark.parametrize("code", available_locales())
    def test_in_words_of_the_language(self, code: str) -> None:
        points: List[Dict[str, Any]] = [{"step": step, "uh": 6.3} for step in (
            STEP_OP, STEP_BIAS_SERVO, STEP_BIAS_SERVO_OP, STEP_BIAS_SERVO_RESTORE, f"{STEP_S}1", f"{STEP_S}2",
            f"{STEP_R}1", f"{STEP_R}2", f"{STEP_SG2}1", f"{STEP_SG2}2", STEP_EMISSION_100, STEP_EMISSION_80)]
        with locale_override(code):
            for name, point in zip(step_names(points), points):
                assert name and name != point["step"] and "_" not in name and "health." not in name, point["step"]
