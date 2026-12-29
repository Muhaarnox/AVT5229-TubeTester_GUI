"""Old records load whole, carry no broken names on, and the line of the
reference says the reference the plan is checked against.

"Repeat test (load plan)" stopped with a TypeError on every record whose
plan held a δUg2 of null — a triode, a triode connection: 69 of 202
records of a user — and left the plan half loaded. A name "_L1" (the
default made before a tube type was chosen) came back from an old personal
reference and from a record loaded that way. And the line of the
reference was written on a change of the tube, the mode or the type
reference only: a lamp ID, a connection or a screen offset changed the
reference the plan was checked against — the plan warned of it — while
the line went on naming the one before, as it did right after the first
test of a lamp had made its personal reference.
"""
from __future__ import annotations

from typing import Any, Dict

import pytest
from PySide6.QtWidgets import QApplication

from app import health_tab as health_tab_module
from app.health_history import reference_no_values_line
from app.health_tab import HealthTab
from app.health_record_name import default_record_name, own_record_name
from i18n_setup import t
from lm19.config import load_lamps
from lm19.health_refs import save_personal_baseline
from tests._health_rig import make_health_tab

# ── module local constants ──
TUBE = "EL84"
FIRST_ID, SECOND_ID = "L1", "L2"
OLD_DEFAULT = "_" + FIRST_ID
OWN_NAME = "Bench EL84"
SCREEN_AWAY_V = 20.0
POINTS, REPEATS = 7, 4
PERSONAL = "personal"


@pytest.fixture
def tab(qapp: QApplication) -> Any:
    built = make_health_tab(lamps=load_lamps())
    index = built.tube_combo.findText(TUBE)
    assert index >= 0
    built.tube_combo.setCurrentIndex(index)
    built._on_tube_changed(TUBE)
    yield built
    built.close()


def _record(name: str, **plan: Any) -> Dict:
    measurement_plan = {
        "op": {"ua": 200.0, "ug1": -9.0, "ug2": None},
        "srk": {"delta_ua": 20.0, "delta_ug1": 0.5, "delta_ug2": None,
                "points": POINTS, "repeats": REPEATS},
        "emission": {"uh_ratio": None, "enabled": True},
    }
    measurement_plan.update(plan)
    return {"tube_type": TUBE, "lamp_id": FIRST_ID, "name": name,
            "measurement_plan": measurement_plan}


def _baseline(lamp_id: str, name: str = "") -> None:
    save_personal_baseline(TUBE, lamp_id, {
        "tube_type": TUBE, "lamp_id": lamp_id, "name": name,
        "timestamp": "2026-11-01T10:00:00", "source": "measured",
        "conditions": {"ua": 250.0, "ug1": -7.3, "ug2": 250.0},
        "reference": {"ia": 47.0, "s": 10.8, "r": 41.0, "k": 440.0}})


class TestAPlanWithEmptyValues:

    def test_it_loads_whole(self, tab: HealthTab) -> None:
        before = tab.plan.delta_ug2.value()
        tab._load_plan_from_measurement(_record(
            OWN_NAME, ug2_track_ua=True, ug2_offset=None))
        assert tab.plan.ua_target.value() == 200.0
        # the values after the empty ones are loaded as well
        assert tab.plan.points.value() == POINTS
        assert tab.plan.repeats.value() == REPEATS
        assert tab.plan.delta_ug2.value() == before
        assert tab.plan.ug2_track_radio.isChecked()
        assert tab.plan.ug2_offset.value() == 0.0


class TestTheNameOfAnOldRecord:

    @pytest.mark.parametrize("stored, lamp_id, own", [
        (OLD_DEFAULT, FIRST_ID, ""), (OLD_DEFAULT, SECOND_ID, OLD_DEFAULT),
        (f"  {OWN_NAME} ", FIRST_ID, OWN_NAME), (None, FIRST_ID, "")])
    def test_the_old_default_is_no_name(self, stored: Any, lamp_id: str,
                                        own: str) -> None:
        assert own_record_name(stored, lamp_id) == own

    @pytest.mark.parametrize("typed_before", ["", "Typed before"])
    def test_a_plan_loaded_from_it_names_the_record_by_its_lamp(
            self, tab: HealthTab, typed_before: str) -> None:
        """The name the program gives then follows the lamp — also when a
        name of one's own stood in the field before the plan was loaded:
        the loaded record replaces it, and it is the program's name."""
        # the field stands at another lamp, the one of the record comes in
        # with the plan
        tab.lamp_id_edit.setText(SECOND_ID)
        if typed_before:
            tab.name_edit.setText(typed_before)
        tab._load_plan_from_measurement(_record(OLD_DEFAULT))
        assert tab.name_edit.text() == default_record_name(TUBE, FIRST_ID)
        tab.lamp_id_edit.setText(SECOND_ID)
        assert tab.name_edit.text() == default_record_name(TUBE, SECOND_ID)

    def test_a_name_of_its_own_stays(self, tab: HealthTab) -> None:
        tab._load_plan_from_measurement(_record(OWN_NAME))
        assert tab.name_edit.text() == OWN_NAME
        tab.lamp_id_edit.setText(SECOND_ID)
        assert tab.name_edit.text() == OWN_NAME

    def test_a_personal_reference_named_so_does_not_bring_it_back(
            self, tab: HealthTab) -> None:
        _baseline(FIRST_ID, OLD_DEFAULT)
        tab.lamp_id_edit.setText(SECOND_ID)
        tab.lamp_id_edit.setText(FIRST_ID)
        assert tab.name_edit.text() == default_record_name(TUBE, FIRST_ID)


def _personal(tab: HealthTab) -> None:
    tab.references.mode_combo.setCurrentIndex(tab.references.mode_combo.findData(PERSONAL))


class TestTheLineOfTheReference:

    def test_it_follows_the_lamp_id(self, tab: HealthTab) -> None:
        _baseline(FIRST_ID)
        _personal(tab)
        tab.lamp_id_edit.setText(FIRST_ID)
        mine = t("health.Reference_personal_label", lamp=FIRST_ID)
        assert mine in tab.references.ref_info.text()
        tab.lamp_id_edit.setText(SECOND_ID)
        assert mine not in tab.references.ref_info.text()
        assert t("health.RefMode_datasheet") in tab.references.ref_info.text()

    def test_it_follows_the_connection_and_the_screen_offset(
            self, tab: HealthTab) -> None:
        away = reference_no_values_line(TUBE, SCREEN_AWAY_V)
        tab.plan.ug2_offset.setValue(SCREEN_AWAY_V)
        tab.plan.ug2_track_radio.setChecked(True)
        assert away in tab.references.ref_info.text()
        tab.plan.ug2_offset.setValue(0.0)
        assert away not in tab.references.ref_info.text()
        tab.plan.ug2_offset.setValue(SCREEN_AWAY_V)
        assert away in tab.references.ref_info.text()
        tab.plan.ug2_independent_radio.setChecked(True)
        assert away not in tab.references.ref_info.text()

    def test_it_names_the_reference_the_first_test_made(
            self, tab: HealthTab, monkeypatch: pytest.MonkeyPatch) -> None:
        _personal(tab)
        tab.lamp_id_edit.setText(FIRST_ID)
        assert t("health.RefMode_datasheet") in tab.references.ref_info.text()
        monkeypatch.setattr(health_tab_module, "save_with_recovery",
                            lambda *args, **kwargs: None)
        monkeypatch.setattr(tab.history, "reload", lambda *args: None)
        tab.run._on_finished({
            "tube_type": TUBE, "lamp_id": FIRST_ID, "name": "",
            "timestamp": "2026-11-30T12:00:00",
            "conditions": {"ua": 250.0, "ug1": -7.3, "ug2": 250.0},
            "srk": {"s": 10.8, "r": 41.0, "k": 442.8, "mu_g1g2": 20.1},
            "health": {"index": 95.0, "verdict": "good",
                       "raw": {"ia_op": 47.0},
                       "metrics": {"ia_pct": 98.0, "s_pct": 98.2}}})
        assert t("health.Reference_personal_label",
                 lamp=FIRST_ID) in tab.references.ref_info.text()
