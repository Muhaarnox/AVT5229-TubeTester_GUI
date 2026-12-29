"""The name of a new Health record follows the tube and the lamp ID until
somebody names it.

The name field was filled once, when it was empty, as "<type>_<ID>" — at a
moment the tube type was not chosen yet: records came out "_L1" (67 of
them in a user's history), and the name did not follow a lamp ID typed
afterwards. The name the program offers now follows the type and the ID;
a name somebody typed stays; a type not chosen leaves no stray "_".
Records already saved are not touched.
"""
from __future__ import annotations

from typing import Any, List

import pytest
from PySide6.QtWidgets import QApplication

import lm19.health_refs as health_refs
from app.health_tab import HealthTab
from app.health_record_name import default_record_name
from lm19.config import LampConfig, load_lamps
from tests._health_rig import make_health_tab

FIRST_ID, SECOND_ID = "L1", "L2"


def _two_tubes() -> List[LampConfig]:
    lamps = load_lamps()
    assert len(lamps) >= 2
    return lamps[:2]


@pytest.fixture
def tab(qapp: QApplication) -> Any:
    built = make_health_tab(lamps=load_lamps())
    yield built
    built.close()


def _choose(tab: HealthTab, lamp: LampConfig) -> None:
    index = tab.tube_combo.findText(lamp.tube_type)
    assert index >= 0
    tab.tube_combo.setCurrentIndex(index)
    tab._on_tube_changed(lamp.tube_type)


class TestTheDefaultName:

    def test_type_and_id(self) -> None:
        assert default_record_name("EL84", FIRST_ID) == f"EL84_{FIRST_ID}"

    @pytest.mark.parametrize("tube, lamp, name", [
        ("", FIRST_ID, FIRST_ID), ("EL84", "", "EL84"), ("", "", ""),
        ("  ", FIRST_ID, FIRST_ID)])
    def test_what_is_not_known_leaves_no_stray_join(
            self, tube: str, lamp: str, name: str) -> None:
        assert default_record_name(tube, lamp) == name


class TestTheFieldFollowsTheLamp:

    def test_the_id_typed_after_the_type(self, tab: HealthTab) -> None:
        one, _other = _two_tubes()
        _choose(tab, one)
        tab.lamp_id_edit.setText(FIRST_ID)
        assert tab.name_edit.text() == f"{one.tube_type}_{FIRST_ID}"
        tab.lamp_id_edit.setText(SECOND_ID)
        assert tab.name_edit.text() == f"{one.tube_type}_{SECOND_ID}"

    def test_the_type_chosen_after_the_id(self, tab: HealthTab) -> None:
        one, other = _two_tubes()
        tab.tube_combo.setCurrentIndex(-1)
        tab.lamp_id_edit.setText(FIRST_ID)
        assert not tab.name_edit.text().startswith("_")
        _choose(tab, one)
        assert tab.name_edit.text() == f"{one.tube_type}_{FIRST_ID}"
        _choose(tab, other)
        assert tab.name_edit.text() == f"{other.tube_type}_{FIRST_ID}"

    def test_a_name_somebody_typed_stays(self, tab: HealthTab) -> None:
        one, other = _two_tubes()
        _choose(tab, one)
        tab.lamp_id_edit.setText(FIRST_ID)
        tab.name_edit.setText("before the rebuild")
        tab.lamp_id_edit.setText(SECOND_ID)
        _choose(tab, other)
        assert tab.name_edit.text() == "before the rebuild"

    def test_a_field_emptied_takes_the_name_again(
            self, tab: HealthTab) -> None:
        one, _other = _two_tubes()
        _choose(tab, one)
        tab.name_edit.setText("")
        tab.lamp_id_edit.setText(SECOND_ID)
        assert tab.name_edit.text() == f"{one.tube_type}_{SECOND_ID}"

    def test_the_baseline_of_the_lamp_names_its_records(
            self, tab: HealthTab) -> None:
        one, _other = _two_tubes()
        health_refs.save_personal_baseline(one.tube_type, SECOND_ID, {
            "tube_type": one.tube_type, "lamp_id": SECOND_ID,
            "name": "the baseline run", "reference": {}})
        _choose(tab, one)
        tab.lamp_id_edit.setText(FIRST_ID)
        tab.lamp_id_edit.setText(SECOND_ID)
        assert tab.name_edit.text() == "the baseline run"
        tab.lamp_id_edit.setText(FIRST_ID)
        assert tab.name_edit.text() == f"{one.tube_type}_{FIRST_ID}"
