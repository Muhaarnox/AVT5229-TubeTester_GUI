"""The Ref column says what a Health test was compared with.

The first test of a lamp in the personal mode has no baseline to be
compared with: it is compared with the data sheet — the record said so in
its label and still wrote "personal" into the Ref column of the history,
and the same in the triode connection. The record now carries what the
reference was (``health.reference_kind``), and the column shows that; a
record written before it shows the mode it carries, as it did.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pytest

import lm19.health_refs as health_refs
from app.health_history import extract_row_values
from i18n_setup import t
from lm19.constants import TOPOLOGY_TRIODE_CONNECTED
from lm19.health_refs import (
    REFERENCE_KIND_DATASHEET,
    REFERENCE_KIND_PERSONAL,
    REFERENCE_KIND_TYPE,
    reference_kind,
    resolve_reference,
    save_personal_baseline,
    save_type_ref,
)
from tests._health_rig import TIED, health_lamp, health_plan, run_the_plan

pytestmark = pytest.mark.usefixtures("no_waiting")

LAMP_ID = "L1"
_VALUES = {"ia": 47.0, "s": 10.6, "r": 41.0, "k": 18.4, "rh": 7.9}


@pytest.fixture
def store(stores: Path) -> Path:
    return stores


def _resolved(mode: str, ref_id: Any = None) -> Dict:
    lamp = health_lamp(tied=TIED)
    return resolve_reference(mode, lamp.tube_type, LAMP_ID, ref_id, lamp)


def _baseline() -> None:
    lamp = health_lamp(tied=TIED)
    save_personal_baseline(lamp.tube_type, LAMP_ID, {
        "tube_type": lamp.tube_type, "lamp_id": LAMP_ID, "source": "measured",
        "conditions": {"ua": 250.0, "ug1": -7.3, "ug2": 250.0},
        "reference": dict(_VALUES)})


def _type_ref(ref_id: str) -> None:
    lamp = health_lamp(tied=TIED)
    save_type_ref(lamp.tube_type, ref_id, {
        "id": ref_id, "label": ref_id, "tube_type": lamp.tube_type,
        "active": False, "source": "measured",
        "conditions": {"ua": 250.0, "ug1": -7.3, "ug2": 250.0},
        "reference": dict(_VALUES)})


def _ref_cell(health: Dict) -> str:
    values = extract_row_values({"health": health, "conditions": {}})
    return str(values[-2])


class TestWhatAReferenceIs:

    def test_personal_without_a_baseline_is_the_data_sheet(
            self, store: Path) -> None:
        assert reference_kind(_resolved("personal")) == (
            REFERENCE_KIND_DATASHEET)

    def test_personal_with_a_baseline_is_the_baseline(
            self, store: Path) -> None:
        _baseline()
        assert reference_kind(_resolved("personal")) == (
            REFERENCE_KIND_PERSONAL)

    def test_type_without_references_is_the_data_sheet(
            self, store: Path) -> None:
        assert reference_kind(_resolved("type")) == REFERENCE_KIND_DATASHEET

    def test_a_reference_of_the_type_and_their_median(
            self, store: Path) -> None:
        _type_ref("ref_a")
        assert reference_kind(_resolved("type", "ref_a")) == (
            REFERENCE_KIND_TYPE)
        # no active one, no id asked for: the median of the type
        median = _resolved("type")
        assert median["source"] == health_refs.REFERENCE_SOURCE_TYPE_MEDIAN
        assert reference_kind(median) == REFERENCE_KIND_TYPE

    def test_personal_with_neither_falls_back_to_the_type(
            self, store: Path) -> None:
        _type_ref("ref_a")
        assert reference_kind(_resolved("personal")) == REFERENCE_KIND_TYPE

    def test_nothing_is_none(self) -> None:
        assert reference_kind(None) is None
        assert reference_kind({}) is None


class TestTheRecordAndTheColumn:

    @pytest.mark.parametrize("tied", [False, True])
    def test_a_first_personal_run_is_shown_against_the_data_sheet(
            self, store: Path, tied: bool) -> None:
        plan = (health_plan() if tied
                else health_plan(ua=250.0, ug1=-7.3, tied=False))
        lamp = health_lamp(tied=TIED)
        reference = resolve_reference(
            "personal", lamp.tube_type, LAMP_ID, None, lamp,
            tube_mode=TOPOLOGY_TRIODE_CONNECTED if tied else None)
        measurement = run_the_plan(lamp, plan, reference=reference)
        health = measurement["health"]
        health["reference_mode"] = "personal"
        assert health["reference_kind"] == REFERENCE_KIND_DATASHEET
        assert _ref_cell(health) == t("health.RefMode_datasheet")

    def test_a_run_against_the_baseline_is_shown_so(
            self, store: Path) -> None:
        _baseline()
        reference = _resolved("personal")
        measurement = run_the_plan(health_lamp(tied=TIED),
                                   health_plan(ua=250.0, ug1=-7.3, tied=False),
                                   reference=reference)
        assert measurement["health"]["reference_kind"] == (
            REFERENCE_KIND_PERSONAL)
        assert _ref_cell(measurement["health"]) == t("health.RefMode_personal")

    def test_a_record_written_before_shows_its_mode(self) -> None:
        assert _ref_cell({"reference_mode": "personal",
                          "reference_label": "Datasheet"}) == t("health.RefMode_personal")
