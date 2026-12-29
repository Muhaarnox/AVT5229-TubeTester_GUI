"""Health says when a run is taken off the operating point of its reference.

The current and the transconductance of a tube belong to one operating
point. The test compared whatever point the plan named with the values
of the reference — the catalogue point, or the point a measured
reference was taken at — and said nothing: the same tube read "excellent"
at the catalogue anode voltage and "replace" seventy volts lower. The
figures are worked out at the point of the reference now
(``test_an_index_told_at_another_point``), and the plan, the result and the
history say that they are; a record of before compares two operating points,
and its reference is marked.
"""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path
from typing import Dict, List, Optional

import pytest
from PySide6.QtWidgets import QApplication

import lm19.health_refs as health_refs
from app.health_columns import HISTORY_COLUMNS
from app.health_history import (
    OFF_REFERENCE_MARK,
    extract_row_values,
    off_reference_text,
    operating_point_text,
)
from app.health_tab import HealthTab
from app.ui_theme import STYLE_INPUT_WARN
from i18n_setup import available_locales, locale_override, t
from lm19.calibration import CalibrationData
from lm19.config import LampConfig, find_lamp, load_lamps
from lm19.constants import TOPOLOGY_PENTODE, TOPOLOGY_TRIODE
from lm19.health import reference_gap, run_health_test
from lm19.health_refs import (
    REFERENCE_SOURCE_DATASHEET,
    reference_point,
    resolve_reference,
)
from lm19.protocol import UA_RESOLUTION_V, UG1_RESOLUTION_V, UG2_RESOLUTION_V
from tests._health_rig import FakeClient, health_config, health_lamp, make_health_tab

pytestmark = pytest.mark.usefixtures("no_waiting")

# the catalogue point of the lamp of ``health_lamp``
UA_V, UG1_V, UG2_V = 250.0, -7.3, 250.0
# a point a measured reference was taken at
REF_UA_V, REF_UG1_V, REF_UG2_V = 200.0, -5.0, 180.0
MODE_DATASHEET, MODE_TYPE = REFERENCE_SOURCE_DATASHEET, "type"
# the column of the history table that names the reference of a run
REF_COLUMN = [column.label_key
              for column in HISTORY_COLUMNS].index("health.col_Ref")


def _datasheet(lamp: LampConfig) -> Dict:
    return resolve_reference(MODE_DATASHEET, lamp.tube_type, "L1", None, lamp)


def _measured(**conditions: object) -> Dict:
    """A reference made of a measurement, with the conditions it keeps."""
    point = {"ua": REF_UA_V, "ug1": REF_UG1_V, "ug2": REF_UG2_V}
    point.update(conditions)
    return {"id": "nos", "label": "NOS", "source": "measured",
            "conditions": point,
            "reference": {"ia": 40.0, "s": 10.0, "r": 38.0, "k": 19.0}}


def _plan(ua: float = UA_V, ug1: float = UG1_V, ug2: float = UG2_V,
          **more: object) -> Dict:
    plan: Dict = {"op": {"ua": ua, "ug1": ug1, "ug2": ug2, "uh": 6.3,
                         "ih": 0.76},
                  "srk": {"delta_ua": 25, "delta_ug1": 0.84, "points": 5,
                          "repeats": 1}}
    plan.update(more)
    return plan


class TestThePointOfAReference:

    def test_the_catalogue_values_belong_to_the_catalogue_point(self) -> None:
        lamp = health_lamp()
        assert _datasheet(lamp)["source"] == REFERENCE_SOURCE_DATASHEET
        assert reference_point(_datasheet(lamp), lamp) == {
            "ua": UA_V, "ug1": UG1_V, "ug2": UG2_V}

    def test_a_triode_has_no_screen_in_its_point(self) -> None:
        lamp = health_lamp(TOPOLOGY_TRIODE)
        assert reference_point(_datasheet(lamp), lamp) == {
            "ua": UA_V, "ug1": UG1_V, "ug2": 0.0}

    def test_a_measured_reference_keeps_the_point_it_was_taken_at(
        self,
    ) -> None:
        assert reference_point(_measured(), health_lamp()) == {
            "ua": REF_UA_V, "ug1": REF_UG1_V, "ug2": REF_UG2_V}

    @pytest.mark.parametrize("reference", [
        None,
        {"reference": {"ia": 40.0}},
        {"source": "type_median", "reference": {"ia": 40.0}},
        {"source": "measured", "conditions": None},
        {"source": "measured", "conditions": {"ua": 200.0, "ug1": -5.0}},
        {"source": "measured", "conditions": {"ua": "high", "ug1": -5.0,
                                              "ug2": 180.0}},
        REFERENCE_SOURCE_DATASHEET,
    ])
    def test_a_reference_that_names_no_point_has_none(
        self, reference: object,
    ) -> None:
        assert reference_point(reference, health_lamp()) is None


class TestThePlanAgainstThePointOfItsReference:

    @staticmethod
    def _off(plan: Dict, reference: Optional[Dict] = None,
             lamp: Optional[LampConfig] = None) -> tuple:
        lamp = lamp or health_lamp()
        return reference_gap(
            plan, lamp, reference if reference is not None
            else _datasheet(lamp)).off

    def test_the_catalogue_plan_stands_at_the_catalogue_point(self) -> None:
        gap = reference_gap(_plan(), health_lamp(), _datasheet(health_lamp()))
        assert gap.off == ()
        assert gap.plan == gap.reference == {
            "ua": UA_V, "ug1": UG1_V, "ug2": UG2_V}

    def test_each_voltage_is_named_on_its_own(self) -> None:
        assert self._off(_plan(ua=180.0)) == ("ua",)
        assert self._off(_plan(ug1=-9.0)) == ("ug1",)
        assert self._off(_plan(ug2=200.0)) == ("ug2",)
        assert self._off(_plan(ua=180.0, ug1=-9.0, ug2=200.0)) == (
            "ua", "ug1", "ug2")

    @pytest.mark.parametrize("key, nominal, step", [
        ("ua", UA_V, UA_RESOLUTION_V),
        ("ug1", UG1_V, UG1_RESOLUTION_V),
        ("ug2", UG2_V, UG2_RESOLUTION_V),
    ])
    @pytest.mark.parametrize("sign", [1.0, -1.0])
    def test_one_step_of_the_setpoint_is_the_same_point(
        self, key: str, nominal: float, step: float, sign: float,
    ) -> None:
        # the screen cannot go above the anode-range limit of the lamp
        # used here; both sides are legal plans all the same
        within = _plan(**{key: nominal + sign * 0.99 * step})
        beyond = _plan(**{key: nominal + sign * 1.5 * step})
        assert self._off(within) == ()
        assert self._off(beyond) == (key,)

    @pytest.mark.parametrize("key, nominal, step", [
        ("ua", UA_V, UA_RESOLUTION_V),
        ("ug2", UG2_V, UG2_RESOLUTION_V),
    ])
    def test_exactly_one_step_is_still_the_same_point(
        self, key: str, nominal: float, step: float,
    ) -> None:
        # whole volts: the difference is exactly the step
        assert self._off(_plan(**{key: nominal - step})) == ()
        assert self._off(_plan(**{key: nominal - 2 * step})) == (key,)

    def test_a_triode_has_no_screen_to_stand_off(self) -> None:
        lamp = health_lamp(TOPOLOGY_TRIODE)
        assert self._off(_plan(ug2=123.0), lamp=lamp) == ()
        assert self._off(_plan(ua=180.0, ug2=123.0), lamp=lamp) == ("ua",)

    def test_a_measured_reference_is_compared_at_its_own_point(self) -> None:
        reference = _measured()
        assert self._off(_plan(), reference) == ("ua", "ug1", "ug2")
        assert self._off(
            _plan(REF_UA_V, REF_UG1_V, REF_UG2_V), reference) == ()

    def test_a_screen_that_follows_the_anode_stands_where_it_follows(
        self,
    ) -> None:
        tied = _plan(ua=UA_V, ug2=0.0, ug2_track_ua=True, ug2_offset=0.0)
        lowered = _plan(ua=UA_V, ug2=0.0, ug2_track_ua=True,
                        ug2_offset=-50.0)
        assert self._off(tied) == ()
        assert self._off(lowered) == ("ug2",)

    def test_a_reference_without_a_point_claims_nothing(self) -> None:
        gap = reference_gap(_plan(ua=180.0), health_lamp(),
                            {"reference": {"ia": 40.0}})
        assert gap.off == () and gap.reference is None
        assert gap.plan["ua"] == 180.0


def _run(plan: Dict, reference: Dict, lamp: Optional[LampConfig] = None,
         ) -> Dict:
    return run_health_test(
        client=FakeClient(), lamp=lamp or health_lamp(), cfg=health_config(),
        calibration=CalibrationData(), lamp_id="L1", name="point",
        reference_mode=MODE_DATASHEET, reference=reference,
        emission_enabled=False, warmup_s=1, measurement_plan=plan)


class TestTheRunRecordsIt:

    def test_a_run_at_the_point_of_its_reference(self) -> None:
        health = _run(_plan(), _datasheet(health_lamp()))["health"]
        assert health["off_reference_point"] == []
        assert health["reference_point"] == {
            "ua": UA_V, "ug1": UG1_V, "ug2": UG2_V}

    def test_a_run_off_it_names_the_voltages(self, caplog) -> None:
        with caplog.at_level(logging.WARNING, logger="lm19.health"):
            measurement = _run(_plan(ua=180.0), _datasheet(health_lamp()))
        health = measurement["health"]
        assert health["off_reference_point"] == ["ua"]
        assert health["reference_point"]["ua"] == UA_V
        assert measurement["conditions"]["ua"] == 180.0
        assert any("off the point of the reference" in record.getMessage()
                   and "worked out at that one" in record.getMessage() for record in caplog.records)

    def test_the_index_and_the_verdict_are_still_computed(self) -> None:
        health = _run(_plan(ua=180.0), _datasheet(health_lamp()))["health"]
        assert isinstance(health["index"], float)
        assert health["verdict"]

    def test_a_reference_without_a_point_records_none(self) -> None:
        health = _run(_plan(ua=180.0), {"reference": {
            "ia": 40.0, "s": 11.0, "r": 40.0, "k": 19.0}})["health"]
        assert health["reference_point"] is None
        assert health["off_reference_point"] == []

    def test_a_servo_run_is_judged_by_its_plan_bias(self) -> None:
        from lm19.health import BIAS_SERVO_OK

        # catalogue values with a current the tube does not give at the
        # catalogue bias: the servo has to move the bias to meet it
        reference = _datasheet(health_lamp())
        reference["reference"] = dict(reference["reference"], ia=40.0)
        measurement = _run(_plan(bias_servo={"enabled": True}), reference)
        servo = measurement["health"]["bias_servo"]
        assert servo["status"] == BIAS_SERVO_OK
        assert abs(servo["ug1"] - UG1_V) > UG1_RESOLUTION_V
        # the point compared is the planned one — the catalogue point
        assert measurement["health"]["off_reference_point"] == []


def _entry(off: List[str], *, mode: str = TOPOLOGY_PENTODE,
           reference_point_of: object = "catalogue") -> Dict:
    point = ({"ua": UA_V, "ug1": UG1_V, "ug2": UG2_V}
             if reference_point_of == "catalogue" else reference_point_of)
    return {
        "timestamp": "2026-11-28T10:00:00", "lamp_id": "L1", "name": "run",
        "health": {"reference_mode": MODE_DATASHEET, "index": 51.0,
                   "off_reference_point": off, "reference_point": point},
        "conditions": {"ua": 180.0, "ug1": UG1_V, "ug2": UG2_V,
                       "ug2_mode": mode},
    }


class TestTheHistoryMarksIt:

    def test_the_reference_cell_of_a_run_off_the_point_is_marked(
        self,
    ) -> None:
        assert extract_row_values(_entry(["ua"]))[REF_COLUMN] == (
            t("health.RefMode_datasheet") + OFF_REFERENCE_MARK)

    def test_a_run_at_the_point_is_not(self) -> None:
        """... and the cell calls it as the list of the plan does."""
        for locale in sorted(available_locales()):
            with locale_override(locale):
                assert extract_row_values(_entry([]))[REF_COLUMN] == t("health.RefMode_datasheet")

    def test_a_file_written_before_the_point_was_kept_is_not(self) -> None:
        entry = _entry([])
        del entry["health"]["off_reference_point"]
        del entry["health"]["reference_point"]
        assert extract_row_values(entry)[REF_COLUMN] == t("health.RefMode_datasheet")
        assert off_reference_text(entry) == ""

    @pytest.mark.parametrize("ua, marked", [(180.0, True), (UA_V, False)])
    def test_unless_the_card_of_its_tube_tells(self, ua: float, marked: bool) -> None:
        """A test against the data sheet kept no word of the point the sheet
        is of: at 180 V a good tube was "replace", and nothing said why."""
        entry = _entry([])
        entry["conditions"]["ua"] = ua
        del entry["health"]["off_reference_point"]
        del entry["health"]["reference_point"]
        card = find_lamp(load_lamps(), "EL84")
        assert extract_row_values(entry, lamp=card)[REF_COLUMN] == t("health.RefMode_datasheet") + (
            OFF_REFERENCE_MARK if marked else "")
        assert (t("health.Point_pentode", ua="250", ug1="-7.3", ug2="250") in off_reference_text(entry, card)) is marked

    def test_the_header_explains_the_mark_in_every_locale(self) -> None:
        import json
        folder = Path(__file__).resolve().parents[1] / "locales"
        for path in sorted(folder.glob("*.json")):
            texts = json.loads(path.read_text(encoding="utf-8"))
            assert OFF_REFERENCE_MARK.strip() in texts["tip"][
                "Health_col_ref"], path.name


class TestTheLineOfTheResult:

    def test_both_points_are_named(self) -> None:
        text = off_reference_text(_entry(["ua"]))
        assert text == t(
            "health.Result_off_reference",
            plan=t("health.Point_pentode", ua="180", ug1="-7.3", ug2="250"),
            ref=t("health.Point_pentode", ua="250", ug1="-7.3", ug2="250"))

    def test_a_triode_is_named_without_a_screen(self) -> None:
        text = off_reference_text(_entry(["ua"], mode=TOPOLOGY_TRIODE))
        assert text == t(
            "health.Result_off_reference",
            plan=t("health.Point_triode", ua="180", ug1="-7.3"),
            ref=t("health.Point_triode", ua="250", ug1="-7.3"))

    def test_a_run_at_the_point_has_no_line(self) -> None:
        assert off_reference_text(_entry([])) == ""

    def test_no_point_kept_means_no_line(self) -> None:
        assert off_reference_text(
            _entry(["ua"], reference_point_of=None)) == ""

    def test_a_point_that_cannot_be_read_gives_no_line_but_a_warning(
        self, caplog,
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="app.health_history"):
            assert off_reference_text(_entry(
                ["ua"], reference_point_of={"ua": "x", "ug1": 1.0,
                                            "ug2": 2.0})) == ""
        assert caplog.records

    def test_a_point_in_words(self) -> None:
        point = {"ua": 249.6, "ug1": -7.25, "ug2": 180.4}
        assert operating_point_text(point, False) == t(
            "health.Point_pentode", ua="250", ug1="-7.2", ug2="180")
        assert operating_point_text(point, True) == t(
            "health.Point_triode", ua="250", ug1="-7.2")


# ── the tab ──

@pytest.fixture
def tab(qapp: QApplication) -> HealthTab:
    # (a tube far from its power: what is told of that marks the same fields)
    lamp = dataclasses.replace(health_lamp(), pa_max=20.0)
    built = make_health_tab(lamps=[lamp], tube_type="EL84", lamp_id="L1")
    built.refresh_lamps()
    yield built
    built.close()


def _set_mode(tab: HealthTab, mode: str) -> None:
    tab.references.mode_combo.setCurrentIndex(tab.references.mode_combo.findData(mode))


def _warning_of(tab: HealthTab, point: Dict) -> str:
    return t("health.Plan_warn_carried",
             point=operating_point_text(point, False))


CATALOGUE = {"ua": UA_V, "ug1": UG1_V, "ug2": UG2_V}


class TestThePlanWarnsBeforeTheRun:

    def test_the_plan_of_the_lamp_stands_at_the_catalogue_point(
        self, tab,
    ) -> None:
        _set_mode(tab, MODE_DATASHEET)
        assert tab.plan.ua_target.value() == UA_V
        assert _warning_of(tab, CATALOGUE) not in (
            tab.plan.validation_label.text())
        assert tab.plan.ua_target.styleSheet() == ""

    def test_a_plan_moved_off_it_is_warned_and_its_field_marked(
        self, tab,
    ) -> None:
        _set_mode(tab, MODE_DATASHEET)
        tab.plan.ua_target.setValue(180.0)
        assert _warning_of(tab, CATALOGUE) in (
            tab.plan.validation_label.text())
        assert tab.plan.ua_target.styleSheet() == STYLE_INPUT_WARN
        assert tab.plan.ug1_target.styleSheet() == ""
        assert tab.plan.ug2_target.styleSheet() == ""
        # the test is still allowed: the plan is the user's to set
        assert tab._validate_plan() is True

    def test_every_voltage_marks_its_own_field(self, tab) -> None:
        _set_mode(tab, MODE_DATASHEET)
        tab.plan.ug1_target.setValue(UG1_V - 2.0)
        tab.plan.ug2_target.setValue(UG2_V - 40.0)
        assert tab.plan.ug1_target.styleSheet() == STYLE_INPUT_WARN
        assert tab.plan.ug2_target.styleSheet() == STYLE_INPUT_WARN
        assert tab.plan.ua_target.styleSheet() == ""

    def test_back_at_the_point_the_warning_goes(self, tab) -> None:
        _set_mode(tab, MODE_DATASHEET)
        tab.plan.ua_target.setValue(180.0)
        tab.plan.ua_target.setValue(UA_V)
        assert _warning_of(tab, CATALOGUE) not in (
            tab.plan.validation_label.text())
        assert tab.plan.ua_target.styleSheet() == ""

    def test_a_measured_reference_is_followed_to_its_point(
        self, tab,
    ) -> None:
        reference = dict(_measured(), tube_type="EL84", active=True)
        health_refs.save_type_ref("EL84", "nos", reference)
        tab.references.reload_type_refs("EL84")
        _set_mode(tab, MODE_TYPE)
        measured_at = {"ua": REF_UA_V, "ug1": REF_UG1_V, "ug2": REF_UG2_V}
        assert _warning_of(tab, measured_at) in (
            tab.plan.validation_label.text())
        tab.plan.ua_target.setValue(REF_UA_V)
        tab.plan.ug1_target.setValue(REF_UG1_V)
        tab.plan.ug2_target.setValue(REF_UG2_V)
        assert _warning_of(tab, measured_at) not in (
            tab.plan.validation_label.text())

    @pytest.mark.parametrize("change", ["reference", "lamp_id"])
    def test_another_reference_judges_the_plan_again(
        self, tab, monkeypatch, change: str,
    ) -> None:
        for ref_id in ("a", "b"):
            health_refs.save_type_ref("EL84", ref_id, dict(
                _measured(), id=ref_id, label=ref_id, tube_type="EL84"))
        tab.references.reload_type_refs("EL84")
        judged: List[int] = []
        monkeypatch.setattr(tab.plan, "check",
                            lambda *_plan: judged.append(1) or True)
        if change == "reference":
            tab.references.type_ref_combo.setCurrentIndex(
                1 - tab.references.type_ref_combo.currentIndex())
        else:
            tab.lamp_id_edit.setText("L2")
            tab.lamp_panel.lamp_id_changed.emit("L2")
        assert judged


class TestTheResultSaysIt:

    @staticmethod
    def _measurement(off: List[str]) -> Dict:
        entry = _entry(off)
        entry["health"].update(verdict="replace", metrics={}, raw={})
        entry["srk"] = {}
        return entry

    def test_a_run_off_the_point_has_a_line_of_its_own(self, tab) -> None:
        measurement = self._measurement(["ua"])
        tab.result.show_test(measurement)
        assert tab.result.off_point.text() == off_reference_text(measurement)
        assert tab.result.off_point.text().startswith("⚠")
        assert not tab.result.off_point.isHidden()
        assert "⚠" not in tab.result.verdict.text()

    def test_a_run_at_the_point_shows_no_line(self, tab) -> None:
        tab.result.show_test(self._measurement(["ua"]))
        tab.result.show_test(self._measurement([]))
        assert tab.result.off_point.isHidden()
        assert tab.result.off_point.text() == ""

    def test_the_line_does_not_set_the_width_of_the_panel(self, tab) -> None:
        tab.result.show_test(self._measurement([]))
        QApplication.processEvents()
        narrow = tab.result.verdict.parentWidget().minimumSizeHint().width()
        tab.result.show_test(self._measurement(["ua"]))
        QApplication.processEvents()
        assert tab.result.off_point.wordWrap()
        # (the index has a mark beside it as well)
        assert tab.result.verdict.parentWidget().minimumSizeHint(
            ).width() < narrow + 30

    def test_the_line_is_copied_with_the_result(self, tab) -> None:
        measurement = self._measurement(["ua"])
        tab.result.show_test(measurement)
        tab.result._copy()
        copied = QApplication.clipboard().text().split("\n")
        after = copied[copied.index(tab.result.verdict.text()) + 1:]
        assert off_reference_text(measurement) in after
