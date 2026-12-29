"""Whose a reference is, and which of them a test is compared with.

The second half of a double triode read "good, 75 %" against the baseline of the
first; two lamps whose IDs differ in letters a file name cannot hold shared one
baseline. "Set active" marked a reference of the type, and the next test went
against the newest. The first test of a lamp stood for it for good, though it
was made on a cold heater and its record deleted since.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import pytest
from PySide6.QtCore import QPoint
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QApplication, QMenu, QMessageBox

from app import health_history_table, health_tab as health_tab_module
from app.health_tab import HealthTab
from i18n_setup import available_locales, locale_override, t
from lm19 import health_refs
from lm19.config import LampConfig, find_lamp, load_lamps
from lm19.constants import TOPOLOGY_TRIODE
from lm19.health import begun_before_it_was_warm
from lm19.health_measurements import (
    delete_health_measurement, list_health_entries, save_health_measurement)
from lm19.health_refs import (
    REFERENCE_KIND_PERSONAL,
    REFERENCE_KIND_TYPE,
    REFERENCE_SOURCE_DATASHEET,
    REFERENCE_SOURCE_TYPE_MEDIAN,
    delete_personal_baseline,
    list_type_refs,
    load_personal_baseline,
    save_personal_baseline,
    save_type_ref,
    unreadable_baseline,
)
from lm19.io_utils import read_record
from tests._health_rig import make_health_tab

DOUBLE = "ECC82"                    # two systems in one envelope
FIRST_MA, SECOND_MA = 10.4, 7.8     # what the two halves of one draw


def _test(lamp_id: str = "T1", an: int = 1, ia: float = FIRST_MA, s: Optional[float] = 2.2,
          day: int = 1, tube: str = DOUBLE) -> Dict:
    """The record of a Health test of a section of a lamp."""
    return {"tube_type": tube, "lamp_id": lamp_id, "name": f"box {lamp_id}",
            "timestamp": f"2026-03-{day:02d}T10:20:30",
            "conditions": {"ua": 250.0, "ug1": -8.5, "ug2": 0.0, "an": an, "ug2_mode": TOPOLOGY_TRIODE},
            "measurement_plan": {}, "measurement_points": [], "srk": {"s": s, "r": 7.7, "k": 17.0},
            "health": {"index": 98.0, "raw": {"ia_op": ia}, "metrics": {}}}


def _baseline(lamp_id: str = "T1", an: int = 1, ia: float = FIRST_MA, **more: Any) -> Dict:
    return {**health_refs.baseline_from_measurement(_test(lamp_id, an, ia)), **more}


def _current(baseline: Optional[Dict]) -> Optional[float]:
    return None if baseline is None else baseline["reference"]["ia"]


class TestTheTwoHalvesOfATube:

    def test_have_a_baseline_each(self) -> None:
        save_personal_baseline(DOUBLE, "T1", _baseline(an=1, ia=FIRST_MA))
        assert load_personal_baseline(DOUBLE, "T1", 2) is None
        save_personal_baseline(DOUBLE, "T1", _baseline(an=2, ia=SECOND_MA))
        assert [_current(load_personal_baseline(DOUBLE, "T1", an)) for an in (1, 2)] == [FIRST_MA, SECOND_MA]

    def test_one_kept_under_the_name_of_the_lamp_is_of_the_half_it_was_measured_on(self, stores: Path) -> None:
        """Before the halves were told apart the first test of the lamp made
        the only baseline there was, whichever half it was of."""
        old = save_personal_baseline(DOUBLE, "T1", _baseline(an=1))
        old.write_bytes(old.read_bytes().replace(b'"an": 1', b'"an": 2'))
        assert load_personal_baseline(DOUBLE, "T1", 1) is None
        assert _current(load_personal_baseline(DOUBLE, "T1", 2)) == FIRST_MA
        kept = old.read_bytes()
        save_personal_baseline(DOUBLE, "T1", _baseline(an=1, ia=SECOND_MA))
        assert old.read_bytes() == kept
        assert _current(load_personal_baseline(DOUBLE, "T1", 1)) == SECOND_MA

    def test_go_away_one_by_one(self) -> None:
        for an, ia in ((1, FIRST_MA), (2, SECOND_MA)):
            save_personal_baseline(DOUBLE, "T1", _baseline(an=an, ia=ia))
        assert delete_personal_baseline(DOUBLE, "T1", 2)
        assert load_personal_baseline(DOUBLE, "T1", 2) is None
        assert _current(load_personal_baseline(DOUBLE, "T1", 1)) == FIRST_MA


class TestTwoLamps:

    # "L1" and "B1" typed with letters of another alphabet: one file name
    ONE, OTHER = chr(0x41B) + "1", chr(0x411) + "1"

    def test_of_letters_a_file_name_cannot_hold_are_two(self) -> None:
        save_personal_baseline(DOUBLE, self.ONE, _baseline(self.ONE))
        assert load_personal_baseline(DOUBLE, self.OTHER) is None
        save_personal_baseline(DOUBLE, self.OTHER, _baseline(self.OTHER, ia=SECOND_MA))
        assert [_current(load_personal_baseline(DOUBLE, lamp)) for lamp in (self.ONE, self.OTHER)] == [
            FIRST_MA, SECOND_MA]

    def test_a_file_from_before_is_still_that_of_its_lamp(self) -> None:
        new = save_personal_baseline(DOUBLE, self.ONE, _baseline(self.ONE))
        old = new.with_name("_1.json")
        new.rename(old)
        assert _current(load_personal_baseline(DOUBLE, self.ONE)) == FIRST_MA
        assert load_personal_baseline(DOUBLE, self.OTHER) is None

    def test_one_of_them_that_cannot_be_read_does_not_stand_in_the_way_of_the_other(self) -> None:
        save_personal_baseline(DOUBLE, self.ONE, _baseline(self.ONE)).write_text("{", encoding="utf-8")
        assert unreadable_baseline(DOUBLE, self.ONE) is not None
        assert unreadable_baseline(DOUBLE, self.OTHER) is None

    def test_an_id_typed_in_another_case_is_one(self) -> None:
        save_personal_baseline(DOUBLE, "P1_L2", _baseline("P1_L2"))
        assert _current(load_personal_baseline(DOUBLE, "P1_l2")) == FIRST_MA


# ── the tab ──

@pytest.fixture
def lamp() -> LampConfig:
    found = find_lamp(load_lamps(), DOUBLE)
    assert found is not None and found.anodes == 2
    return found


@pytest.fixture
def tab(qapp: QApplication, lamp: LampConfig) -> Iterator[HealthTab]:
    built = make_health_tab(lamps=[lamp], tube_type=DOUBLE, lamp_id="T1")
    built.refresh_lamps()
    yield built
    built.close()


@pytest.fixture
def asked(monkeypatch: pytest.MonkeyPatch) -> List[Any]:
    """[the answer, what was asked or told...]"""
    heard: List[Any] = [QMessageBox.Yes]
    for kind in ("question", "warning"):
        monkeypatch.setattr(QMessageBox, kind, lambda _parent, _title, text, *_more, **_named: (
            heard.append(text), heard[0])[1])
    return heard


def _go_by(tab: HealthTab, mode: str) -> None:
    tab.references.mode_combo.setCurrentIndex(tab.references.mode_combo.findData(mode))


def _compared_with(tab: HealthTab, lamp: LampConfig) -> Dict:
    return tab.references.resolve(lamp)


def _choose(tab: HealthTab, monkeypatch: pytest.MonkeyPatch, words: str) -> None:
    """The entry of the context menu of the rows selected."""
    class _Menu(QMenu):
        def exec(self, *_args: object) -> QAction:    # noqa: A003
            return next(action for action in self.actions() if action.text() == words)

    monkeypatch.setattr(health_history_table, "QMenu", _Menu)
    tab.history._show_the_menu(QPoint(0, 0))


def _in_the_history(tab: HealthTab, *tests: Dict) -> None:
    for record in tests:
        save_health_measurement(record["tube_type"], record["lamp_id"], record)
    tab.history.reload()


def _row_of(tab: HealthTab, timestamp: str) -> int:
    from PySide6.QtCore import Qt
    return next(row for row in range(tab.table.rowCount())
                if tab.table.item(row, 0).data(Qt.ItemDataRole.UserRole)["timestamp"] == timestamp)


class TestThePlan:

    def test_of_the_second_half_is_not_compared_with_the_first(self, tab: HealthTab, lamp: LampConfig) -> None:
        save_personal_baseline(DOUBLE, "T1", _baseline(an=1))
        _go_by(tab, REFERENCE_KIND_PERSONAL)
        assert _compared_with(tab, lamp)["reference"]["ia"] == FIRST_MA
        tab.anode_group.button(2).click()
        assert _compared_with(tab, lamp)["source"] == REFERENCE_SOURCE_DATASHEET
        # ... and the tab says so of the half chosen
        assert t("health.RefMode_datasheet") in tab.references.ref_info.text()
        assert tab.references.baseline_info.text() == f"{t('health.Baseline_not_found')} ({t('report.Section', an=2)})"
        tab.anode_group.button(1).click()
        assert t("health.Reference_personal_label", lamp="T1") in tab.references.ref_info.text()

    @pytest.mark.parametrize("before, chosen, section", [("ECC83", "ECL86P", 2), ("ECL86P", "ECC83", 1)])
    def test_is_told_of_the_section_of_the_tube_chosen(self, before: str, chosen: str, section: int) -> None:
        """An ECL86P is measured on its second anode: the line spoke of the one
        the tube before had stood on, until an anode was clicked."""
        tab = make_health_tab(lamps=load_lamps(), tube_type=before, lamp_id="L1")
        tab.lamp_id_edit.setText("L1")
        tab.tube_combo.setCurrentText(chosen)
        assert tab.lamp_panel.anode() == section
        assert tab.references.baseline_info.text().endswith(f"({t('report.Section', an=section)})")

    def test_the_name_is_the_lamps_whichever_half_is_chosen(self, tab: HealthTab) -> None:
        save_personal_baseline(DOUBLE, "T1", _baseline(an=1, name="Luna, matched box"))
        tab.lamp_id_edit.setText("")
        tab.lamp_id_edit.setText("T1")
        tab.anode_group.button(2).click()
        assert tab.name_edit.text() == "Luna, matched box"

    def test_the_first_test_of_the_second_half_makes_its_baseline(
            self, tab: HealthTab, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(health_tab_module, "save_with_recovery", lambda *_a, **_k: Path("there.json"))
        save_personal_baseline(DOUBLE, "T1", _baseline(an=1))
        tab.run._on_finished(_test(an=2, ia=SECOND_MA))
        assert [_current(load_personal_baseline(DOUBLE, "T1", an)) for an in (1, 2)] == [FIRST_MA, SECOND_MA]

    def test_a_test_loaded_again_is_of_its_half(self, tab: HealthTab) -> None:
        save_personal_baseline(DOUBLE, "T1", _baseline(an=1))
        tab.anode_group.button(1).click()       # (the tab looks at it)
        assert t("health.Baseline_not_found") not in tab.references.baseline_info.text()
        tab._load_plan_from_measurement({**_test(an=2), "measurement_plan": {"an": 2, "op": {}}})
        assert t("health.Baseline_not_found") in tab.references.baseline_info.text()


class TestTheActiveReferenceOfTheType:

    @pytest.fixture(autouse=True)
    def _two_references(self, tab: HealthTab) -> None:
        for name, day, ia in (("older", 1, 9.0), ("newer", 9, 11.0)):
            save_type_ref(DOUBLE, name, {
                "id": name, "label": name, "timestamp": f"2026-04-{day:02d}T12:00:00", "active": False,
                "source": "measured", "reference": {"ia": ia, "s": 2.2}})
        _go_by(tab, REFERENCE_KIND_TYPE)
        tab.references.reload_type_refs(DOUBLE)

    def _pick(self, tab: HealthTab, name: str) -> None:
        tab.references.type_ref_combo.setCurrentIndex(tab.references.type_ref_combo.findData(name))

    def test_is_the_one_a_test_goes_by_from_then_on(self, tab: HealthTab, lamp: LampConfig) -> None:
        assert _compared_with(tab, lamp)["id"] == "newer"
        self._pick(tab, "older")
        tab.references.set_active_btn.click()
        assert _compared_with(tab, lamp)["id"] == "older"
        # ... when the tab is opened again, and the type chosen anew
        tab._on_tube_changed(DOUBLE)
        assert tab.references.type_ref_combo.currentData() == _compared_with(tab, lamp)["id"] == "older"

    def test_stands_for_a_lamp_without_a_baseline(self, tab: HealthTab, lamp: LampConfig) -> None:
        self._pick(tab, "older")
        tab.references.set_active_btn.click()
        self._pick(tab, "newer")
        _go_by(tab, REFERENCE_KIND_PERSONAL)
        assert _compared_with(tab, lamp)["id"] == "older" and "older" in tab.references.ref_info.text()

    def test_another_may_still_be_picked(self, tab: HealthTab, lamp: LampConfig) -> None:
        self._pick(tab, "older")
        tab.references.set_active_btn.click()
        self._pick(tab, "newer")
        assert _compared_with(tab, lamp)["id"] == "newer"


class TestABaselineAtTheWordOfTheUser:

    GOOD, BAD = "2026-03-05T10:20:30", "2026-03-01T10:20:30"

    @pytest.fixture(autouse=True)
    def _a_bad_first_test(self, tab: HealthTab) -> None:
        """The first test stands for the lamp; the second one is right."""
        first = _test(ia=6.0, day=1)
        save_personal_baseline(DOUBLE, "T1", health_refs.baseline_from_measurement(first))
        _in_the_history(tab, first, _test(ia=FIRST_MA, day=5))
        tab.anode_group.button(1).click()       # (the tab looks at it)

    @pytest.mark.parametrize("answer, current", [(QMessageBox.Yes, FIRST_MA), (QMessageBox.No, 6.0)])
    def test_is_made_of_the_row_chosen(self, tab: HealthTab, lamp: LampConfig, asked: List[Any],
                                       monkeypatch: pytest.MonkeyPatch, answer: Any, current: float) -> None:
        asked[0] = answer
        _go_by(tab, REFERENCE_KIND_PERSONAL)
        tab.table.selectRow(_row_of(tab, self.GOOD))
        _choose(tab, monkeypatch, t("health.ctx_Make_baseline"))
        assert _current(load_personal_baseline(DOUBLE, "T1")) == current
        assert "2026-03-01 10:20" in asked[1] and "2026-03-05 10:20" in asked[1]
        # the plan is checked against it at once
        assert _compared_with(tab, lamp)["reference"]["ia"] == current
        assert ("2026-03-05" in tab.references.ref_info.text()) is (answer == QMessageBox.Yes)

    def test_not_of_a_test_that_measured_nothing(self, tab: HealthTab, asked: List[Any],
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
        _in_the_history(tab, _test(ia=0.0, s=None, day=7))
        tab.table.selectRow(_row_of(tab, "2026-03-07T10:20:30"))
        _choose(tab, monkeypatch, t("health.ctx_Make_baseline"))
        assert _current(load_personal_baseline(DOUBLE, "T1")) == 6.0
        assert asked[1:] == [t("health.Baseline_lacks", figures="Ia, S")]

    @pytest.mark.parametrize("answer, goes", [(QMessageBox.Yes, True), (QMessageBox.No, False)])
    def test_goes_with_the_test_it_was_made_of(self, tab: HealthTab, asked: List[Any],
                                               monkeypatch: pytest.MonkeyPatch, answer: Any, goes: bool) -> None:
        def answered(_parent: object, _title: str, text: str, *_more: object) -> Any:
            asked.append(text)
            return answer if text == t("health.Baseline_of_the_deleted", lamps="T1") else QMessageBox.Yes

        monkeypatch.setattr(QMessageBox, "question", answered)
        tab.table.selectRow(_row_of(tab, self.BAD))
        _choose(tab, monkeypatch, t("health.ctx_Delete_selected", count=1))
        assert [record["timestamp"] for record in list_health_entries(DOUBLE)] == [self.GOOD]
        assert (load_personal_baseline(DOUBLE, "T1") is None) is goes
        assert (tab.references.baseline_info.text().startswith(t("health.Baseline_not_found"))) is goes

    def test_stays_with_another(self, tab: HealthTab, asked: List[Any], monkeypatch: pytest.MonkeyPatch) -> None:
        tab.table.selectRow(_row_of(tab, self.GOOD))
        _choose(tab, monkeypatch, t("health.ctx_Delete_selected", count=1))
        assert _current(load_personal_baseline(DOUBLE, "T1")) == 6.0
        assert t("health.Baseline_of_the_deleted", lamps="T1") not in asked


class TestTheFirstTestOfALamp:

    def test_that_measured_nothing_makes_no_baseline(self, tab: HealthTab, monkeypatch: pytest.MonkeyPatch) -> None:
        """An empty socket: every later test of the lamp read "N/A"."""
        monkeypatch.setattr(health_tab_module, "save_with_recovery", lambda *_a, **_k: Path("there.json"))
        tab.run._on_finished(_test("N1", ia=0.0, s=None))
        assert load_personal_baseline(DOUBLE, "N1") is None
        tab.run._on_finished(_test("N1", ia=SECOND_MA, day=2))
        assert _current(load_personal_baseline(DOUBLE, "N1")) == SECOND_MA

    @pytest.mark.parametrize("uh, makes", [(5.4, False), (6.2, True)])
    def test_on_a_heater_not_heated_through_makes_none(
            self, tab: HealthTab, monkeypatch: pytest.MonkeyPatch, uh: float, makes: bool) -> None:
        """"Yes" to "Measure?" at 85 % of the heater: against such a test the
        lamp, heated whole, was "strong, 108 %" from then on."""
        monkeypatch.setattr(health_tab_module, "save_with_recovery", lambda *_a, **_k: Path("there.json"))
        first = _test("N2", ia=FIRST_MA * (1.0 if makes else 0.8))
        first["measurement_plan"] = {"op": {"uh": 6.3, "ih": 0.0}}
        first["measurement_points"] = [{"step": "op", "ua": 250.0, "ug1": -8.5, "ug2": 0.0, "uh": uh, "ih": 0.3,
                                        "ia": first["health"]["raw"]["ia_op"]}]
        tab.run._on_finished(first)
        assert (load_personal_baseline(DOUBLE, "N2") is not None) is makes

    @pytest.mark.parametrize("unwarmed", [True, False])
    def test_nor_does_one_begun_before_the_tube_was_warm(
            self, tab: HealthTab, monkeypatch: pytest.MonkeyPatch, unwarmed: bool) -> None:
        """... which only the window knows: the readings of the heater are right."""
        monkeypatch.setattr(health_tab_module, "save_with_recovery", lambda *_a, **_k: Path("there.json"))
        tab.run._begun_unwarmed = unwarmed
        first = _test("N3")
        tab.run._on_finished(first)
        assert begun_before_it_was_warm(first) is unwarmed
        assert (load_personal_baseline(DOUBLE, "N3") is None) is unwarmed


class TestARecordThatIsNotDeleted:

    def test_is_named(self, tab: HealthTab, asked: List[Any], monkeypatch: pytest.MonkeyPatch) -> None:
        _in_the_history(tab, _test(day=3))

        def held(_self: Path, *_args: object, **_named: object) -> None:
            raise PermissionError("held by another program")

        monkeypatch.setattr(Path, "unlink", held)
        tab.table.selectRow(0)
        path = tab.history.entries[0]["_file_path"]
        _choose(tab, monkeypatch, t("health.ctx_Delete_selected", count=1))
        assert asked[-1] == t("health.Records_not_deleted", files=path)
        assert tab.table.rowCount() == 1

    def test_one_outside_the_store_is_no_record_of_it(self, tmp_path: Path) -> None:
        other = tmp_path / "config.json"
        other.write_text("{}", encoding="utf-8")
        assert not delete_health_measurement(str(other)) and other.exists()
        assert not delete_health_measurement(str(tmp_path / ".." / tmp_path.name / other.name)) and other.exists()


class TestTheLineOfTheReference:

    @pytest.mark.parametrize("locale", sorted(set(available_locales()) - {"en"}))
    def test_says_in_words_what_it_is(self, tab: HealthTab, locale: str) -> None:
        """In brackets stood the code of its source, in every language."""
        save_type_ref(DOUBLE, "good one", {
            "id": "good one", "label": "NOS", "timestamp": "2026-04-01T12:00:00", "active": True,
            "source": "measured", "reference": {"ia": 9.0, "s": 2.2}})
        with locale_override(locale):
            for reference in (list_type_refs(DOUBLE)[0], _baseline(),
                              {"source": REFERENCE_SOURCE_DATASHEET, "label": t("health.RefMode_datasheet")},
                              {"source": REFERENCE_SOURCE_TYPE_MEDIAN, "label": t("health.Type_median")}):
                tab.references.tell_of(reference)
                line = tab.references.ref_info.text()
                assert not any(code in line for code in (
                    "measured", REFERENCE_SOURCE_DATASHEET, REFERENCE_SOURCE_TYPE_MEDIAN)), line
                assert "%{" not in line and "Reference" not in line
            tab.references.look_at_the_baseline(DOUBLE, "T1")
            assert "Baseline" not in tab.references.baseline_info.text()

    def test_a_lamp_nobody_has_named_has_no_baseline(self, tab: HealthTab, lamp: LampConfig) -> None:
        """It was told of that of "L1", which it would be filed under, and
        compared with it."""
        save_personal_baseline(DOUBLE, "L1", _baseline("L1"))
        _go_by(tab, REFERENCE_KIND_PERSONAL)
        tab.lamp_id_edit.setText("")
        assert tab.references.baseline_info.text() == t("health.Baseline_not_found")
        assert _compared_with(tab, lamp)["source"] == REFERENCE_SOURCE_DATASHEET
        tab.lamp_id_edit.setText("L1")
        assert "2026-03-01 10:20" in tab.references.baseline_info.text()
        assert _compared_with(tab, lamp)["source"] != REFERENCE_SOURCE_DATASHEET

    def test_a_baseline_says_when_it_was_made(self, tab: HealthTab) -> None:
        tab.references.tell_of(_baseline())
        assert "2026-03-01 10:20" in tab.references.ref_info.text()


def test_the_plan_of_a_baseline_is_kept_whole() -> None:
    record = {**_test(), "measurement_plan": {"an": 1, "op": {"ua": 250.0}, "something": "new"}}
    path = save_personal_baseline(DOUBLE, "T1", health_refs.baseline_from_measurement(record))
    assert read_record(path)["measurement_plan"] == record["measurement_plan"]
