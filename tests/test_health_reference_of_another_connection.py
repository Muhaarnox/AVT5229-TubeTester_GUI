"""A Health reference that is not what the test is compared with by
right: measured in another connection of the tube, called by a wrong
name, or holding values no tube can have.

On a shelf of real references two were taken with the screen on the
anode; a pentode plan was "correct" against them (only the voltages were
compared). The baseline of a lamp read "Reference: datasheet (measured)"
— it carries neither a label nor an id. And a reference with a plate
resistance of −45 kOhm was compared with all the same.
"""
from __future__ import annotations

import logging
import math
from typing import Dict, Optional

import pytest

from app.health_history import (
    OFF_REFERENCE_MARK,
    bad_reference_values_text,
    connection_word,
    extract_row_values,
    off_connection_text,
    reference_title,
)
from app.plotting.legend import LEGEND_MODE_KEYS
from app.stage_text import LIST_SEPARATOR_KEY
from i18n_setup import t
from lm19 import health_refs
from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
    VERDICT_WEAK,
)
from lm19.health import plan_anode_power, reference_gap
from lm19.health_refs import (
    REFERENCE_BAD_VALUES_KEY,
    REFERENCE_SOURCE_DATASHEET,
    build_reference_from_measurement,
    reference_connection,
    reference_name,
    resolve_reference,
    usable_reference,
)
from tests.test_health_reference_point import (  # noqa: F401
    REF_COLUMN,
    UA_V,
    UG1_V,
    UG2_V,
    _datasheet,
    _plan,
    _run,
    _set_mode,
    tab,
)
from tests._health_rig import health_lamp

pytestmark = pytest.mark.usefixtures("no_waiting")

MODE_PERSONAL, MODE_TYPE = "personal", "type"


def _measured(mode: Optional[str], **more: object) -> Dict:
    """A reference made of a measurement taken at the catalogue point,
    in the connection ``mode`` (None — its conditions do not say)."""
    conditions: Dict = {"ua": UA_V, "ug1": UG1_V, "ug2": UG2_V}
    if mode is not None:
        conditions["ug2_mode"] = mode
    reference: Dict = {"source": "measured", "conditions": conditions,
                       "timestamp": "2026-05-01T10:00:00",
                       "reference": {"ia": 40.0, "s": 10.0, "r": 38.0,
                                     "k": 19.0}}
    reference.update(more)
    return reference


def _tied_plan() -> Dict:
    return _plan(ug2_track_ua=True, ug2_offset=0.0)


class TestTheConnectionOfAReference:

    @pytest.mark.parametrize("mode", [TOPOLOGY_PENTODE,
                                      TOPOLOGY_TRIODE_CONNECTED,
                                      TOPOLOGY_TRIODE])
    def test_a_measured_reference_says_it(self, mode: str) -> None:
        assert reference_connection(_measured(mode)) == mode

    @pytest.mark.parametrize("reference", [
        None, REFERENCE_SOURCE_DATASHEET, {"reference": {"ia": 40.0}},
        {"source": "type_median", "reference": {"ia": 40.0}},
        {"source": "measured", "conditions": None},
        {"source": "measured", "conditions": {"ua": 250.0}},
    ])
    def test_a_reference_that_does_not_say_has_none(
        self, reference: object,
    ) -> None:
        assert reference_connection(reference) is None

    def test_the_catalogue_reference_is_of_the_connection_asked_for(
        self,
    ) -> None:
        assert reference_connection(_datasheet(health_lamp())) is None


class TestThePlanAgainstTheConnectionOfItsReference:

    def test_a_pentode_plan_against_a_tied_reference(self) -> None:
        gap = reference_gap(_plan(), health_lamp(),
                            _measured(TOPOLOGY_TRIODE_CONNECTED))
        assert gap.connections == (TOPOLOGY_PENTODE,
                                   TOPOLOGY_TRIODE_CONNECTED)
        # the voltages are those of the plan: nothing else is "off"
        assert gap.off == ()

    def test_a_tied_plan_against_a_pentode_reference(self) -> None:
        gap = reference_gap(_tied_plan(), health_lamp(),
                            _measured(TOPOLOGY_PENTODE))
        assert gap.connections == (TOPOLOGY_TRIODE_CONNECTED,
                                   TOPOLOGY_PENTODE)

    @pytest.mark.parametrize("mode", [TOPOLOGY_PENTODE, None])
    def test_the_same_connection_or_one_not_said_is_no_gap(
        self, mode: Optional[str],
    ) -> None:
        assert reference_gap(_plan(), health_lamp(),
                             _measured(mode)).connections is None

    def test_the_catalogue_reference_is_never_of_another_connection(
        self,
    ) -> None:
        lamp = health_lamp()
        assert reference_gap(_plan(), lamp,
                             _datasheet(lamp)).connections is None

    def test_a_reference_without_a_point_still_says_its_connection(
        self,
    ) -> None:
        reference = {"source": "measured",
                     "conditions": {"ug2_mode": TOPOLOGY_TRIODE_CONNECTED},
                     "reference": {"ia": 40.0}}
        gap = reference_gap(_plan(), health_lamp(), reference)
        assert gap.reference is None and gap.off == ()
        assert gap.connections == (TOPOLOGY_PENTODE,
                                   TOPOLOGY_TRIODE_CONNECTED)

    def test_its_current_is_not_the_power_this_plan_will_dissipate(
        self,
    ) -> None:
        lamp = health_lamp()
        lamp.pa_max = 12.0
        same = _measured(TOPOLOGY_PENTODE)
        assert plan_anode_power(_plan(), lamp, same) is not None
        assert plan_anode_power(
            _plan(), lamp, _measured(TOPOLOGY_TRIODE_CONNECTED)) is None


class TestTheRunRecordsIt:

    def test_the_connection_of_the_reference_is_kept(self, caplog) -> None:
        with caplog.at_level(logging.WARNING, logger="lm19.health"):
            measurement = _run(_plan(), _measured(TOPOLOGY_TRIODE_CONNECTED))
        health = measurement["health"]
        assert health["reference_connection"] == TOPOLOGY_TRIODE_CONNECTED
        assert measurement["conditions"]["ug2_mode"] == TOPOLOGY_PENTODE
        assert any("two connections" in record.getMessage()
                   for record in caplog.records)
        # the figures are still computed: the user asked for this plan
        assert isinstance(health["index"], float)

    def test_a_run_in_the_connection_of_its_reference_keeps_none(
        self, caplog,
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="lm19.health"):
            measurement = _run(_plan(), _measured(TOPOLOGY_PENTODE))
        assert measurement["health"]["reference_connection"] is None
        assert not any("two connections" in record.getMessage()
                       for record in caplog.records)


def _entry(measured_in: Optional[str]) -> Dict:
    return {"timestamp": "2026-11-28T10:00:00", "lamp_id": "L1",
            "name": "run",
            "health": {"reference_mode": MODE_PERSONAL, "index": 51.0,
                       "off_reference_point": [],
                       "reference_connection": measured_in},
            "conditions": {"ua": UA_V, "ug1": UG1_V, "ug2": UG2_V,
                           "ug2_mode": TOPOLOGY_PENTODE}}


class TestTheResultAndTheHistorySayIt:

    def test_the_line_names_both_connections(self) -> None:
        text = off_connection_text(_entry(TOPOLOGY_TRIODE_CONNECTED))
        assert text == t(
            "health.Result_off_connection",
            plan=t(LEGEND_MODE_KEYS[TOPOLOGY_PENTODE]),
            ref=t(LEGEND_MODE_KEYS[TOPOLOGY_TRIODE_CONNECTED]))
        assert text.index(t(LEGEND_MODE_KEYS[TOPOLOGY_PENTODE])) < (
            text.index(t(LEGEND_MODE_KEYS[TOPOLOGY_TRIODE_CONNECTED])))

    def test_a_run_in_the_connection_of_its_reference_has_no_line(
        self,
    ) -> None:
        assert off_connection_text(_entry(None)) == ""
        older = _entry(None)
        del older["health"]["reference_connection"]
        assert off_connection_text(older) == ""

    def test_a_connection_without_a_word_stays_visible(self) -> None:
        assert connection_word("a new connection") == "a new connection"
        for mode, key in LEGEND_MODE_KEYS.items():
            assert connection_word(mode) == t(key)

    def test_the_reference_cell_of_the_history_is_marked(self) -> None:
        assert extract_row_values(_entry(TOPOLOGY_TRIODE_CONNECTED))[
            REF_COLUMN] == t("health.RefMode_personal") + OFF_REFERENCE_MARK
        assert extract_row_values(_entry(None))[REF_COLUMN] == t("health.RefMode_personal")

    def test_the_result_of_the_tab_shows_the_line(self, tab) -> None:
        entry = _entry(TOPOLOGY_TRIODE_CONNECTED)
        entry.update(srk={"s": 9.9, "r": 41.0, "k": 19.0},
                     tube_type="EL84")
        entry["health"].update(metrics={}, raw={"ia_op": 44.0},
                               verdict=VERDICT_WEAK)
        tab.result.show_test(entry)
        shown = "\n".join(
            label.text() for label in tab.findChildren(type(tab.references.ref_info)))
        assert off_connection_text(entry) in shown


class TestThePlanWarnsBeforeTheRun:

    @staticmethod
    def _warning() -> str:
        return t("health.Plan_warn_off_connection",
                 plan=connection_word(TOPOLOGY_PENTODE),
                 ref=connection_word(TOPOLOGY_TRIODE_CONNECTED))

    def test_a_plan_against_a_reference_of_another_connection(
        self, tab, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(
            tab.references, "resolve",
            lambda lamp: _measured(TOPOLOGY_TRIODE_CONNECTED))
        tab._validate_plan()
        assert self._warning() in tab.plan.validation_label.text()
        # the test is still allowed: the plan is the user's to set
        assert tab._validate_plan() is True

    def test_a_plan_in_the_connection_of_its_reference_is_not_warned(
        self, tab, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(tab.references, "resolve",
                            lambda lamp: _measured(TOPOLOGY_PENTODE))
        tab._validate_plan()
        assert self._warning() not in tab.plan.validation_label.text()


class TestValuesNoTubeCanHave:

    def test_they_are_taken_out_and_named(self, caplog) -> None:
        broken = _measured(TOPOLOGY_PENTODE, lamp_id="ER_L1")
        broken["reference"].update(r=-45.0, k=-147.0)
        with caplog.at_level(logging.WARNING, logger="lm19.health_refs"):
            usable = usable_reference(broken)
        assert usable["reference"] == {"ia": 40.0, "s": 10.0, "r": None,
                                       "k": None}
        assert usable[REFERENCE_BAD_VALUES_KEY] == {"r": -45.0, "k": -147.0}
        assert "ER_L1" in caplog.text
        # the file read is not rewritten in memory
        assert broken["reference"]["r"] == -45.0
        assert REFERENCE_BAD_VALUES_KEY not in broken

    @pytest.mark.parametrize("value", [0.0, -0.1, float("nan"),
                                       float("inf"), float("-inf")])
    @pytest.mark.parametrize("key", health_refs._REFERENCE_VALUE_KEYS)
    def test_every_value_has_to_be_a_positive_number(
        self, key: str, value: float,
    ) -> None:
        reference = _measured(TOPOLOGY_PENTODE)
        reference["reference"][key] = value
        usable = usable_reference(reference)
        assert usable["reference"][key] is None
        (named,) = usable[REFERENCE_BAD_VALUES_KEY].items()
        assert named[0] == key
        assert named[1] == value or math.isnan(value)

    def test_what_a_measurement_leaves_in_a_reference_is_among_them(self) -> None:
        """A value kept there and not looked at would be compared with,
        whatever it is. How far the grid stood from its bias is a distance, of
        either sign, and nothing is compared with it."""
        kept = set(build_reference_from_measurement({}))
        assert kept - {health_refs.REFERENCE_GRID_OFF_KEY} <= set(
            health_refs._REFERENCE_VALUE_KEYS)
        assert health_refs.REFERENCE_GRID_OFF_KEY not in health_refs._REFERENCE_VALUE_KEYS

    def test_a_sound_reference_comes_back_as_it_is(self) -> None:
        reference = _measured(TOPOLOGY_PENTODE)
        reference["reference"].update(emission_ratio=0.93, rh=8.3,
                                      note="kept", missing=None)
        assert usable_reference(reference) is reference
        assert REFERENCE_BAD_VALUES_KEY not in reference

    def test_what_is_no_value_of_a_tube_is_left_alone(self) -> None:
        reference = _measured(TOPOLOGY_PENTODE)
        reference["reference"].update(samples=-3, s=None)
        assert usable_reference(reference) is reference
        assert usable_reference({"source": "measured"}) == {
            "source": "measured"}

    @pytest.mark.parametrize("mode, loader", [
        (MODE_PERSONAL, "load_personal_baseline"),
        (MODE_TYPE, "load_type_ref"),
        (MODE_TYPE, "get_active_type_ref"),
    ])
    def test_every_measured_reference_is_resolved_through_it(
        self, mode: str, loader: str, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        broken = _measured(TOPOLOGY_PENTODE, id="nos")
        broken["reference"]["r"] = -45.0
        for name in ("load_personal_baseline", "load_type_ref",
                     "get_active_type_ref"):
            monkeypatch.setattr(health_refs, name, lambda *_a, **_k: None)
        monkeypatch.setattr(health_refs, "list_type_refs",
                            lambda *_a, **_k: [])
        monkeypatch.setattr(health_refs, loader, lambda *_a, **_k: broken)
        resolved = resolve_reference(mode, "EL84", "L1", "nos", health_lamp())
        assert resolved["reference"]["r"] is None
        assert resolved[REFERENCE_BAD_VALUES_KEY] == {"r": -45.0}

    def test_the_median_of_a_type_is_taken_of_what_tubes_can_have(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def reference(r: float) -> Dict:
            made = _measured(TOPOLOGY_PENTODE)
            made["reference"]["r"] = r
            return made

        for name in ("load_personal_baseline", "load_type_ref",
                     "get_active_type_ref"):
            monkeypatch.setattr(health_refs, name, lambda *_a, **_k: None)
        monkeypatch.setattr(
            health_refs, "list_type_refs",
            lambda *_a, **_k: [reference(40.0), reference(-45.0),
                               reference(42.0)])
        resolved = resolve_reference(MODE_TYPE, "EL84", "L1", None, health_lamp())
        # of 40 and 42 — not of −45, 40 and 42
        assert resolved["reference"]["r"] == 41.0

    def test_the_line_names_them(self) -> None:
        broken = _measured(TOPOLOGY_PENTODE)
        broken["reference"].update(r=-45.0, k=-147.0)
        text = bad_reference_values_text(usable_reference(broken))
        assert text == t("health.Reference_bad_values",
                         values=t(LIST_SEPARATOR_KEY).join(
                             ["k -147", "r -45"]))
        assert bad_reference_values_text(_measured(TOPOLOGY_PENTODE)) == ""


class TestWhatAReferenceIsCalled:

    def test_by_its_label_then_its_id_then_its_lamp(self) -> None:
        assert reference_name({"label": "NOS", "id": "nos",
                               "lamp_id": "L1"}) == "NOS"
        assert reference_name({"id": "nos", "lamp_id": "L1"}) == "nos"
        assert reference_name({"lamp_id": "PS_L2"}) == "PS_L2"
        assert reference_name({}) == REFERENCE_SOURCE_DATASHEET
        assert reference_name(None) == REFERENCE_SOURCE_DATASHEET

    def test_a_run_records_the_name(self) -> None:
        baseline = _measured(TOPOLOGY_PENTODE, lamp_id="PS_L2")
        assert _run(_plan(), baseline)["health"]["reference_label"] == "PS_L2"
        assert _run(_plan(), _datasheet(health_lamp()))["health"][
            "reference_label"] != "PS_L2"

    def test_the_baseline_of_a_lamp_is_not_called_the_data_sheet(
        self,
    ) -> None:
        baseline = _measured(TOPOLOGY_PENTODE, lamp_id="PS_L2")
        assert reference_title(baseline) == t(
            "health.Reference_personal_label", lamp="PS_L2")
        assert REFERENCE_SOURCE_DATASHEET not in reference_title(baseline)
        assert reference_title({"label": "NOS", "lamp_id": "L1"}) == "NOS"
        assert reference_title({"id": "nos"}) == "nos"
        assert reference_title({}) == REFERENCE_SOURCE_DATASHEET

    def test_the_tab_names_the_baseline_and_its_bad_values(
        self, tab,
    ) -> None:
        baseline = _measured(TOPOLOGY_PENTODE, lamp_id="L1",
                             tube_type="EL84")
        baseline["reference"]["r"] = -45.0
        health_refs.save_personal_baseline("EL84", "L1", baseline)
        _set_mode(tab, MODE_PERSONAL)
        tab.references.tell_of_the_one_chosen()
        shown = tab.references.ref_info.text()
        assert t("health.Reference_personal_label", lamp="L1") in shown
        assert bad_reference_values_text(
            usable_reference(baseline)) in shown
        assert t("health.RefMode_datasheet") not in shown
        # ... in words: the code of its source stood in brackets
        assert "(" not in shown.splitlines()[0]
