"""The plan of a Health test: how long its tube is held, and the point the card
gives for the connection it is wired in.

The tick and its seconds come from the configuration, go into the plan and come
back with a stored test. Wired as a triode an EL84 has its point at -9.2 V: left
at the -7.3 V of its pentode by the switch of the connection it drew 53 mA, and
its index read 120.
"""
from __future__ import annotations

import dataclasses
from typing import Any, Dict, Iterator, Optional

import pytest
from PySide6.QtWidgets import QApplication

from app.health_tab import HealthTab
from app.ui_theme import (
    HEALTH_PROGRESS_HOLD, HEALTH_PROGRESS_OP, HEALTH_PROGRESS_SRK, HEALTH_STEP_OP, STYLE_INPUT_WARN,
)
from i18n_setup import t
from lm19.app_config import AppConfig
from lm19.config import LampConfig, find_lamp, load_lamps
from lm19.constants import TOPOLOGY_PENTODE
from lm19.health import default_deltas
from lm19.health_events import (
    HEALTH_EVENT_OP_HOLD, HEALTH_EVENT_OP_RAMP, STEP_EMISSION_100, STEP_OP, STEP_OP_END,
)
from lm19.health_hold import HOLD_PA_PCT_KEY, HOLD_S_KEY
from lm19.health_refs import REFERENCE_KIND_DATASHEET, REFERENCE_KIND_PERSONAL
from tests._health_rig import health_lamp, make_health_tab

EL84 = find_lamp(load_lamps(), "EL84")
PENTODE_V, TRIODE_V = -7.3, -9.2


def _tab(cfg: Optional[AppConfig] = None, lamp: LampConfig = EL84, **given: Any) -> HealthTab:
    built = make_health_tab(cfg, lamps=[lamp], tube_type=lamp.tube_type, lamp_id="L1", **given)
    built.refresh_lamps()
    return built


@pytest.fixture
def tab(qapp: QApplication) -> Iterator[HealthTab]:
    built = _tab()
    yield built
    built.close()


def _plan_of(tab: HealthTab) -> Dict:
    return tab.plan.measurement_plan(EL84, 1)


class TestTheTickOfTheHold:

    @pytest.mark.parametrize("held, seconds", [(True, 180.0), (True, 90.0), (False, 120.0)])
    def test_the_configuration_sets_it(self, qapp: QApplication, held: bool, seconds: float) -> None:
        cfg = dataclasses.replace(AppConfig(), health_op_hold_enabled_default=held, health_op_hold_s=seconds)
        built = _tab(cfg)
        assert built.plan.hold.isChecked() is held and built.plan.hold_s.value() == seconds
        assert built.plan.hold_s.isEnabled() is held
        assert _plan_of(built)["op"][HOLD_S_KEY] == (seconds if held else 0.0)
        # ... and its hint says where the seconds come from
        assert t("tip.Health_plan_hold_s", default=f"{seconds:g}") == built.plan.hold_s.toolTip()
        built.close()

    def test_unticked_the_tube_is_not_held(self, tab: HealthTab) -> None:
        heard = []
        tab.plan.changed.connect(lambda: heard.append(_plan_of(tab)["op"][HOLD_S_KEY]))
        tab.plan.hold.setChecked(False)
        tab.plan.hold.setChecked(True)
        tab.plan.hold_s.setValue(60)
        assert heard == [0.0, 180.0, 60.0]

    def test_the_steps_say_how_long_it_stands(self, tab: HealthTab) -> None:
        tab.plan.hold_s.setValue(90)
        first = tab.steps.planned[0]
        assert (first["of"], first["details"]) == (STEP_OP, t("health.step_op_held_details", seconds="90"))
        tab.plan.hold.setChecked(False)
        assert tab.steps.planned[0]["details"] == t("health.step_op_details")

    def test_without_the_emission_the_last_step_is_the_point_again(self, tab: HealthTab) -> None:
        assert STEP_EMISSION_100 in [step["of"] for step in tab.steps.planned]
        tab.plan.emission_enabled.setChecked(False)
        assert tab.steps.planned[-1]["of"] == STEP_OP_END
        assert tab.steps.planned[-1]["step"] == t("health.step_op_end")

    def test_a_stored_test_brings_its_own(self, tab: HealthTab) -> None:
        tab.plan.hold_s.setValue(75)
        kept = _plan_of(tab)
        tab.plan.hold_s.setValue(240)
        tab.plan.load(kept)
        assert tab.plan.hold.isChecked() and tab.plan.hold_s.value() == 75 and _plan_of(tab) == kept

    @pytest.mark.parametrize("seconds", [None, 0.0])
    def test_one_that_was_not_held_is_made_again_without(self, tab: HealthTab, seconds: Optional[float]) -> None:
        """A test of before there was a hold says nothing of it. The seconds the
        next one will have stay in the field."""
        kept = _plan_of(tab)
        kept["op"].pop(HOLD_S_KEY)
        if seconds is not None:
            kept["op"][HOLD_S_KEY] = seconds
        tab.plan.load(kept)
        assert not tab.plan.hold.isChecked() and _plan_of(tab)["op"][HOLD_S_KEY] == 0.0
        assert tab.plan.hold_s.value() == AppConfig().health_op_hold_s

    def test_another_tube_goes_back_to_the_configuration(self, tab: HealthTab) -> None:
        tab.plan.hold.setChecked(False)
        tab.plan.hold_s.setValue(30)
        tab.plan.reset_btn.click()
        assert tab.plan.hold.isChecked() and tab.plan.hold_s.value() == AppConfig().health_op_hold_s


class TestThePowerItIsHeldUnder:
    """Beside the seconds: how much of its anode rating a tube may stand at while
    it is held. The configuration begins it, and is not written."""

    @pytest.mark.parametrize("anode, screen", [(120.0, 110.0), (108.0, 104.0)])
    def test_the_configuration_begins_it(self, qapp: QApplication, anode: float, screen: float) -> None:
        cfg = dataclasses.replace(AppConfig(), health_op_hold_pa_pct=anode, health_op_hold_pig2_pct=screen)
        built = _tab(cfg)
        field = built.plan.hold_pa
        assert field.value() == anode and field.text() == f"{t('health.Plan_hold_pa')}{anode:.0f} %"
        assert _plan_of(built)["op"][HOLD_PA_PCT_KEY] == anode
        # ... and the hints say what stands there
        assert field.toolTip() == t("tip.Health_plan_hold_pa", most=f"{cfg.health_pa_safety_pct:g}",
                                    screen=f"{screen:g}", default=f"{anode:g}")
        assert built.plan.hold.toolTip() == t("tip.Health_plan_hold", screen=f"{screen:g}")
        built.close()

    def test_what_is_set_there_goes_into_the_plan(self, tab: HealthTab) -> None:
        heard = []
        tab.plan.changed.connect(lambda: heard.append(_plan_of(tab)["op"][HOLD_PA_PCT_KEY]))
        tab.plan.hold_pa.setValue(125)
        tab.plan.hold_pa.stepUp()
        assert heard == [125.0, 130.0]

    def test_from_the_rating_to_the_power_a_test_is_ended_at(self, qapp: QApplication) -> None:
        built = _tab(dataclasses.replace(AppConfig(), health_pa_safety_pct=128.0))
        for asked, stands in ((90.0, 100.0), (150.0, 128.0)):
            built.plan.hold_pa.setValue(asked)
            assert built.plan.hold_pa.value() == stands
        built.close()

    def test_without_a_hold_there_is_nothing_to_set(self, tab: HealthTab) -> None:
        for held in (False, True):
            tab.plan.hold.setChecked(held)
            assert tab.plan.hold_pa.isEnabled() is held and tab.plan.hold_s.isEnabled() is held

    def test_a_stored_test_brings_its_own(self, tab: HealthTab) -> None:
        tab.plan.hold_pa.setValue(110)
        kept = _plan_of(tab)
        tab.plan.hold_pa.setValue(130)
        tab.plan.load(kept)
        assert tab.plan.hold_pa.value() == 110 and _plan_of(tab) == kept
        # one that does not say was not asked: it is made again as the configuration has it
        kept["op"].pop(HOLD_PA_PCT_KEY)
        tab.plan.load(kept)
        assert tab.plan.hold_pa.value() == AppConfig().health_op_hold_pa_pct

    def test_another_tube_goes_back_to_the_configuration(self, tab: HealthTab) -> None:
        tab.plan.hold_pa.setValue(130)
        tab.plan.reset_btn.click()
        assert tab.plan.hold_pa.value() == AppConfig().health_op_hold_pa_pct


class TestAReferenceHeldForAnotherTime:

    def _check(self, tab: HealthTab, reference: Dict) -> str:
        assert tab.plan.check(EL84, 1, reference)
        return tab.plan.validation_label.text()

    def _reference(self, **conditions: Any) -> Dict:
        return {"lamp_id": "L1", "source": "measured", "reference": {"ia": 47.0, "s": 11.0, "r": 38.0},
                "conditions": {"ua": 250.0, "ug1": PENTODE_V, "ug2": 250.0,
                               "ug2_mode": TOPOLOGY_PENTODE, **conditions}}

    def test_the_plan_says_so_and_marks_the_seconds(self, tab: HealthTab) -> None:
        said = self._check(tab, self._reference())
        assert t("health.Off_hold", own=t("health.Held_for", seconds="180"), ref=t("health.Held_not")) in said
        assert tab.plan.hold_s.styleSheet() == STYLE_INPUT_WARN
        tab.plan.hold.setChecked(False)
        assert self._check(tab, self._reference()).count(t("health.Held_not")) == 0
        assert tab.plan.hold_s.styleSheet() == ""

    def test_one_held_alike_is_no_matter(self, tab: HealthTab) -> None:
        assert t("health.Held_for", seconds="180") not in self._check(tab, self._reference(**{HOLD_S_KEY: 180.0}))

    def test_a_data_sheet_says_nothing_of_it(self, tab: HealthTab) -> None:
        tab.references.mode_combo.setCurrentIndex(tab.references.mode_combo.findData(REFERENCE_KIND_DATASHEET))
        assert t("health.Held_not") not in tab.plan.validation_label.text()
        assert tab.plan.hold_s.styleSheet() == ""
        assert tab.references.mode_combo.findData(REFERENCE_KIND_PERSONAL) >= 0


class TestTheRunShowsIt:

    def _hears(self, tab: HealthTab, elapsed: float, total: float = 180.0, changed: float = -3.14) -> None:
        tab.run.goes_on = True
        tab.run._on_progress({
            "event": HEALTH_EVENT_OP_HOLD, "elapsed_s": elapsed, "total_s": total, "changed_pct": changed,
            "point": {"ua": 249.0, "ug1": -7.32, "ug2": 249.0, "uh": 6.3, "ih": 0.76, "ia": 41.23, "ig2": 4.6}})

    def test_how_long_it_is_still_to_stand_and_where_its_current_goes(self, tab: HealthTab) -> None:
        self._hears(tab, 55.4)
        assert tab.run.progress_label.text() == t("health.Progress_op_hold", left=125, change="-3.1")
        self._hears(tab, 1.0, changed=-0.02)
        assert tab.run.progress_label.text() == t("health.Progress_op_hold", left=179, change="0.0")
        assert "41.2" in "".join(label.text() for label in tab.live_panel.findChildren(type(tab.run.live_state)))

    def test_the_bar_goes_from_the_ramp_to_the_slopes(self, tab: HealthTab) -> None:
        tab.run.goes_on = True
        tab.run._on_progress({"event": HEALTH_EVENT_OP_RAMP, "step_idx": 13, "total_steps": 13, "ug1": -7.3,
                              "target_ug1": -7.3, "ua": 250.0, "ug2": 250.0, "ia_ma": 41.0})
        assert tab.run.progress.value() == HEALTH_PROGRESS_HOLD
        filled = []
        for elapsed in (0.0, 90.0, 180.5):
            self._hears(tab, elapsed)
            filled.append(tab.run.progress.value())
        assert filled == [HEALTH_PROGRESS_HOLD, (HEALTH_PROGRESS_HOLD + HEALTH_PROGRESS_SRK) // 2, HEALTH_PROGRESS_SRK]
        assert HEALTH_PROGRESS_OP < HEALTH_PROGRESS_HOLD < HEALTH_PROGRESS_SRK

    def test_the_point_read_at_the_end_has_its_own_name(self, tab: HealthTab) -> None:
        """Even where the emission was planned and the tester had no heater to
        lower: the reading stood under its name."""
        tab.steps.begin()
        reading = {"ua": 250.0, "ug1": -7.3, "ug2": 250.0, "ia": 41.0, "ig2": 4.6}
        slopes = [{**reading, "step": step["of"] + str(n)} for n, step in enumerate(tab.steps.planned)
                  if step["of"].startswith("srk")]
        for point in ({**reading, "step": STEP_OP}, *slopes, {**reading, "step": STEP_OP_END}):
            tab.steps.add(point)
        assert t("health.step_op_end") in tab.steps.table.item(len(slopes) + 1, 0).text()
        assert t("health.step_op") in tab.steps.table.item(0, 0).text()

    def test_so_it_has_in_a_stored_test_and_the_colour_of_the_point(self, tab: HealthTab) -> None:
        reading = {"ua": 250.0, "ug1": -7.3, "ug2": 250.0, "ia": 41.0, "ig2": 4.6}
        tab.steps.show_a_record([{**reading, "step": STEP_OP}, {**reading, "step": STEP_OP_END}])
        first, last = (tab.steps.table.item(row, 0) for row in range(2))
        assert (first.text(), last.text()) == (t("health.step_op"), t("health.step_op_end"))
        assert first.background().color() == last.background().color() == HEALTH_STEP_OP


class TestThePointOfTheConnection:

    def _shown(self, tab: HealthTab) -> tuple:
        return tab.plan.ua_target.value(), tab.plan.ug1_target.value(), tab.plan.ug2_target.value()

    def test_the_grid_goes_to_that_of_the_triode_and_back(self, tab: HealthTab) -> None:
        assert self._shown(tab) == (250.0, PENTODE_V, 250.0)
        tab.plan.ug2_track_radio.setChecked(True)
        assert self._shown(tab)[:2] == (250.0, TRIODE_V)
        assert _plan_of(tab)["op"]["ug1"] == TRIODE_V and _plan_of(tab)["ug2_track_ua"]
        tab.plan.ug2_independent_radio.setChecked(True)
        assert self._shown(tab) == (250.0, PENTODE_V, 250.0)

    @pytest.fixture
    def deep(self, qapp: QApplication) -> Iterator[HealthTab]:
        """A tube of -20 V, and of -30 V as a triode: the steps of its grid are
        two as well (those of an EL84 are the least there are in both)."""
        built = _tab(lamp=dataclasses.replace(
            health_lamp(tied=dataclasses.replace(EL84.triode_connected, ug1=-30.0)), ug1=-20.0))
        yield built
        built.close()

    def _grid(self, tab: HealthTab) -> tuple:
        return tab.plan.ug1_target.value(), tab.plan.delta_ug1.value()

    def test_with_the_step_the_test_would_take_there(self, deep: HealthTab) -> None:
        pentode, triode = ((ug1, pytest.approx(default_deltas(AppConfig(), 250.0, ug1, 250.0)[1], abs=0.01))
                           for ug1 in (-20.0, -30.0))
        assert self._grid(deep) == pentode and pentode[1] != triode[1]
        deep.plan.ug2_track_radio.setChecked(True)
        assert self._grid(deep) == triode
        deep.plan.ug2_independent_radio.setChecked(True)
        assert self._grid(deep) == pentode

    def test_a_bias_set_by_hand_stays_and_its_step_with_it(self, deep: HealthTab) -> None:
        deep.plan.ug1_target.setValue(-24.0)
        kept = self._grid(deep)
        for connection in (deep.plan.ug2_track_radio, deep.plan.ug2_independent_radio):
            connection.setChecked(True)
            assert self._grid(deep) == kept

    def test_a_bias_typed_that_the_other_connection_has_too_stays(self, tab: HealthTab) -> None:
        """300 V on the screen, and for them the -9.2 V that are those of the
        triode: taken for the card's on the way back, the bias went to -7.3 V, and
        the tube was to stand at 169 % of its power."""
        tab.plan.ug2_target.setValue(300.0)
        tab.plan.ug1_target.setValue(TRIODE_V)
        tab.plan.ug2_track_radio.setChecked(True)
        tab.plan.ug2_independent_radio.setChecked(True)
        assert (tab.plan.ug1_target.value(), tab.plan.ug2_target.value()) == (TRIODE_V, 300.0)

    def test_so_does_one_of_a_stored_test(self, tab: HealthTab) -> None:
        plan = _plan_of(tab)
        plan["op"].update(ug1=TRIODE_V, ug2=300.0)
        tab.plan.load(plan)
        tab.plan.ug2_track_radio.setChecked(True)
        tab.plan.ug2_independent_radio.setChecked(True)
        assert (tab.plan.ug1_target.value(), tab.plan.ug2_target.value()) == (TRIODE_V, 300.0)

    def test_a_stored_test_made_at_the_point_of_the_card_goes_with_the_connection(self, tab: HealthTab) -> None:
        """Loaded over what was typed there."""
        stored = _plan_of(tab)
        tab.plan.ug1_target.setValue(-8.0)
        tab.plan.load(stored)
        tab.plan.ug2_track_radio.setChecked(True)
        assert self._shown(tab)[:2] == (250.0, TRIODE_V)

    def test_reset_makes_it_the_cards_again(self, tab: HealthTab) -> None:
        tab.plan.ug1_target.setValue(-8.0)
        tab.plan.reset_btn.click()
        tab.plan.ug2_track_radio.setChecked(True)
        assert tab.plan.ug1_target.value() == TRIODE_V

    def test_so_does_a_step_of_it(self, deep: HealthTab) -> None:
        deep.plan.delta_ug1.setValue(0.8)
        deep.plan.ug2_track_radio.setChecked(True)
        assert self._grid(deep) == (-30.0, 0.8)

    def test_a_stored_test_keeps_the_point_it_was_made_at(self, tab: HealthTab) -> None:
        """It was a triode at the bias of the pentode: that is the test to be
        made again."""
        plan = _plan_of(tab)
        plan.update(ug2_track_ua=True)
        tab.plan.load(plan)
        assert tab.plan.is_tied and tab.plan.ug1_target.value() == PENTODE_V
        # ... and back from it the point is that of the pentode
        tab.plan.ug2_independent_radio.setChecked(True)
        assert self._shown(tab) == (250.0, PENTODE_V, 250.0)

    def test_reset_in_the_triode_connection_leaves_the_screen_of_the_pentode_to_the_way_back(
            self, qapp: QApplication) -> None:
        """6AC7: 150 V on the screen of 300 V. The way back from its triode left
        those of the anode there."""
        card = dataclasses.replace(health_lamp(tied=EL84.triode_connected), ug2=210.0)
        built = _tab(lamp=card)
        built.plan.ug2_track_radio.setChecked(True)
        built.plan.reset_btn.click()
        assert built.plan.ug2_target.value() == 250.0
        built.plan.ug2_independent_radio.setChecked(True)
        assert built.plan.ug2_target.value() == 210.0
        built.close()

    def test_a_card_without_that_point_changes_nothing(self, qapp: QApplication) -> None:
        built = _tab(lamp=health_lamp())
        before = _plan_of(built)["op"]
        built.plan.ug2_track_radio.setChecked(True)
        assert _plan_of(built)["op"] == before
        built.close()

    def test_a_card_read_anew_brings_its_new_point(self, qapp: QApplication) -> None:
        """What the switch has put there is the card's, and not the user's."""
        cards = [EL84]
        built = make_health_tab(tube_type="EL84", lamp_id="L1", get_lamps=lambda: cards)
        built.refresh_lamps()
        built.plan.ug2_track_radio.setChecked(True)
        built.plan.ua_target.setValue(240.0)
        cards[0] = dataclasses.replace(EL84, triode_connected=dataclasses.replace(EL84.triode_connected, ug1=-9.0))
        built.refresh_lamps()
        assert built.plan.is_tied and built.plan.ug1_target.value() == -9.0
        assert built.plan.ua_target.value() == 240.0
        built.close()
