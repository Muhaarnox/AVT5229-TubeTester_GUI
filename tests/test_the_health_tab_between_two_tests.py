"""What the Health tab keeps of one test and takes over into the next.

A lamp chosen while a test went on put the plan of its own test over the steps
being measured. A record "tested again" kept the servo of the plan before, and
went to another pool than the test it repeated. A tube without a number was
filed as L1; and a baseline whose file could not be read was written over, with
the only figures of the tube when it was new.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List
from unittest.mock import MagicMock

import pytest
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from app import health_run, health_tab as health_tab_module
from app.connection_manager import READING_ON_ITS_WAY_S
from app.health_columns import StepsColumn
from app.health_history import _reference_cell
from app.health_tab import HealthTab
from i18n_setup import t
from lm19.config import load_lamps
from lm19.constants import TOPOLOGY_PENTODE
from lm19.health import EMISSION_MODE_SINGLE, EMISSION_MODE_SWEEP, EMISSION_VERDICT_NORMAL
from lm19.health_events import STEP_OP
from lm19.health_refs import (
    REFERENCE_KIND_DATASHEET,
    REFERENCE_KIND_PERSONAL,
    REFERENCE_KIND_TYPE,
    list_type_refs,
    load_personal_baseline,
    save_personal_baseline,
    save_type_ref,
    unreadable_baseline,
)
from lm19.label_formats import NO_VALUE
from lm19.safe_reset import ResetOutcome, outputs_to_reset
from tests._health_rig import health_lamp, health_plan, make_health_tab, run_the_plan

pytestmark = pytest.mark.usefixtures("no_waiting")

TUBE, OTHER = "EL84", "ECC83"
# a point of a test, as it was measured
POINT = {"step": STEP_OP, "ua": 250.0, "ug1": -7.3, "ug2": 250.0, "uh": 6.3, "ih": 0.76, "ia": 48.0, "ig2": 5.5}


@pytest.fixture
def tab(qapp: QApplication) -> Iterator[HealthTab]:
    built = make_health_tab(lamps=load_lamps(), tube_type=TUBE, lamp_id="A1")
    built.refresh_lamps()
    built.tube_combo.setCurrentText(TUBE)
    built.lamp_id_edit.setText("A1")
    yield built
    built.close()


@pytest.fixture
def asked(monkeypatch: pytest.MonkeyPatch) -> List[Any]:
    """[the answer, what was asked...]"""
    heard: List[Any] = [QMessageBox.No]
    for kind in ("question", "warning"):
        monkeypatch.setattr(QMessageBox, kind, lambda _parent, _title, text, *_more, **_named: (
            heard.append(text), heard[0])[1])
    return heard


def _column(tab: HealthTab, column: int) -> List[str]:
    return [tab.steps.table.item(row, column).text() for row in range(tab.steps.table.rowCount())]


def _steps(tab: HealthTab) -> List[str]:
    return _column(tab, StepsColumn.UA)


class TestTheStepsOnTheTable:

    def test_are_of_the_test_that_goes_on(self, tab: HealthTab) -> None:
        tab.run.goes_on = True
        before, count = _steps(tab), len(tab.steps.planned)
        tab.plan.ua_target.setValue(tab.plan.ua_target.value() - 50.0)
        tab.tube_combo.setCurrentText(OTHER)
        assert _steps(tab) == before and len(tab.steps.planned) == count

    def test_and_of_the_plan_when_none_does(self, tab: HealthTab) -> None:
        before = _steps(tab)
        tab.plan.ua_target.setValue(tab.plan.ua_target.value() - 50.0)
        assert _steps(tab) != before

    def test_and_of_how_the_emission_is_judged(self, tab: HealthTab) -> None:
        """The steps of a sweep were shown once another field was touched."""
        mode = tab.plan.emission_mode
        found = {}
        for code in (EMISSION_MODE_SWEEP, EMISSION_MODE_SINGLE):
            mode.setCurrentIndex(mode.findData(code))
            found[code] = _steps(tab)
        assert len(found[EMISSION_MODE_SWEEP]) > len(found[EMISSION_MODE_SINGLE])

    def test_a_test_begins_with_its_own_plan_on_it(self, tab: HealthTab, monkeypatch: pytest.MonkeyPatch) -> None:
        class _Worker:
            def __init__(self, **_given: Any) -> None:
                for name in ("progress", "finished_result", "failed", "protection_triggered", "finished"):
                    setattr(self, name, type("_", (), {"connect": lambda _self, _slot: None})())

            def start(self) -> None:
                pass

            def isRunning(self) -> bool:
                return False

        monkeypatch.setattr(health_run, "HealthWorker", _Worker)
        tab.steps.table.setRowCount(0)          # (a record of the history was looked at)
        tab._launch_health_worker(None, tab.ctx.get_lamps()[0], "A1", "", None)
        assert len(_steps(tab)) == len(tab.steps.planned) > 0

    def test_a_test_shows_its_own_points_and_no_others(self, tab: HealthTab, monkeypatch: pytest.MonkeyPatch) -> None:
        """... after the test before, and a record that was looked at."""
        monkeypatch.setattr(health_run, "HealthWorker", lambda **_asked: MagicMock())
        chosen: List[List[Any]] = []
        monkeypatch.setattr(tab.history, "choose", lambda records, **_look: chosen.append(list(records)))
        tab.steps.add(POINT)
        tab.steps.show_a_record([POINT])
        tab._launch_health_worker(None, tab.ctx.get_lamps()[0], "A1", "", None)
        assert chosen == [[]]                   # (nor does its row in the history stay marked)
        tab.steps.add({**POINT, "ia": 40.0})
        assert [text for text in _column(tab, StepsColumn.IA) if text != NO_VALUE] == ["40.00"]

    def test_a_test_that_is_over_has_no_plan_left_under_it(self, tab: HealthTab, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(health_tab_module, "save_health_measurement", lambda *_record: None)
        tab._on_test_finished({"tube_type": TUBE, "lamp_id": "A1", "timestamp": "2026-12-25T10:00:00",
                               "measurement_points": [POINT]})
        assert _column(tab, StepsColumn.IA) == ["48.00"]

    def test_another_kind_of_reference_shows_the_plan_again(self, tab: HealthTab) -> None:
        """... where a record of the history was looked at."""
        of_the_plan = _steps(tab)
        tab.steps.show_a_record([{**POINT, "ua": 100.0}])
        assert _steps(tab) != of_the_plan
        tab.references.mode_combo.setCurrentIndex(tab.references.mode_combo.findData(REFERENCE_KIND_TYPE))
        assert _steps(tab) == of_the_plan

    @pytest.mark.parametrize("points", (3, 5, 7, 9))
    def test_every_one_has_the_colour_of_its_kind(self, tab: HealthTab, points: int) -> None:
        tab.plan.points.setValue(points)
        tab._refresh_planned_info()
        plain = tab.steps.table.palette().base().color().name()
        colours = [tab.steps.table.item(row, 0).background().color().name() for row in range(tab.steps.table.rowCount())]
        assert len(colours) >= points and plain not in colours[1:points]


def test_a_triode_has_no_screen_to_be_set(tab: HealthTab) -> None:
    of_the_screen = (tab.plan.ug2_target, tab.plan.ug2_track_radio, tab.plan.delta_ug2)
    assert not any(field.isHidden() for field in of_the_screen)
    tab.tube_combo.setCurrentText(OTHER)
    assert all(field.isHidden() for field in of_the_screen)


def test_a_tube_without_a_card_has_neither_steps_nor_a_reference(tab: HealthTab) -> None:
    """The cards were read anew, and its one is not among them."""
    assert _steps(tab) and tab.references.ref_info.text() != t("health.Reference_none")
    tab.ctx.get_lamps = lambda: []
    tab._on_tube_changed(TUBE)
    assert _steps(tab) == [] and tab.references.ref_info.text() == t("health.Reference_none")


class TestWhatATestIsAskedFor:
    """The worker of a test is given what the tab shows when the button is
    pressed; and its record the day of the lamp that was tested, though the
    panel names the next one by then."""

    @pytest.fixture
    def given(self, tab: HealthTab, asked: List[Any], monkeypatch: pytest.MonkeyPatch) -> Dict[str, Any]:
        """The second section of a double triode, with every choice made another
        than it stands at first."""
        taken: Dict[str, Any] = {}
        asked[0] = QMessageBox.Yes              # (it is that tube which is in the socket)
        monkeypatch.setattr(health_run, "HealthWorker", lambda **asked: taken.update(asked) or MagicMock())
        monkeypatch.setattr(tab.run, "heater_is_ready", lambda *_asked: True)
        tab.ctx.get_client = lambda: MagicMock(is_open=lambda: True)
        tab.tube_combo.setCurrentText(OTHER)
        tab.lamp_id_edit.setText("B7")
        tab.lamp_panel.set_mfg_date("1962-05")
        tab.name_edit.setText("as bought")
        tab.anode_group.button(2).setChecked(True)
        tab.plan.emission_enabled.setChecked(not tab.plan.emission_enabled.isChecked())
        tab.references.mode_combo.setCurrentIndex(tab.references.mode_combo.findData(REFERENCE_KIND_PERSONAL))
        tab._start_test()
        return taken

    def test_is_what_the_tab_shows(self, tab: HealthTab, given: Dict[str, Any]) -> None:
        assert (given["lamp"].tube_type, given["lamp_id"], given["name"]) == (OTHER, "B7", "as bought")
        assert given["reference_mode"] == REFERENCE_KIND_PERSONAL
        assert given["reference"] == tab.references.resolve(given["lamp"]) and given["reference"]
        assert given["emission_enabled"] is tab.plan.emission_enabled.isChecked()
        assert given["measurement_plan"] == tab.plan.measurement_plan(given["lamp"], 2)
        assert given["measurement_plan"]["an"] == 2

    def test_its_record_has_the_day_of_the_lamp_tested(
            self, tab: HealthTab, given: Dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
        kept: List[Dict] = []
        monkeypatch.setattr(health_tab_module, "save_health_measurement",
                            lambda _tube, _lamp, record: kept.append(record))
        tab.lamp_panel.set_mfg_date("1971-03")
        tab.run._on_finished({"tube_type": OTHER, "lamp_id": "B7", "timestamp": "2026-12-25T10:00:00"})
        assert [record["mfg_date"] for record in kept] == ["1962-05"]

    def test_the_line_names_the_reference_of_the_moment_it_begins(
            self, tab: HealthTab, asked: List[Any], monkeypatch: pytest.MonkeyPatch) -> None:
        """A question may stand for long, and the files of the references are
        the user's."""
        given: List[Any] = []
        monkeypatch.setattr(tab, "_launch_health_worker", lambda *asked_for: given.append(asked_for[-1]))
        tab.ctx.get_client = lambda: MagicMock(is_open=lambda: True)

        def yes_after_it(*_asked: Any) -> bool:
            monkeypatch.setattr(tab.references, "resolve", lambda _lamp: {"label": "written meanwhile"})
            return True

        monkeypatch.setattr(tab.run, "heater_is_ready", yes_after_it)
        tab._start_test()
        assert given == [{"label": "written meanwhile"}]
        assert "written meanwhile" in tab.references.ref_info.text()

    @pytest.mark.parametrize("held, said", [("a stop", "msg.Emergency_write_block"), ("another run", "msg.Hw_busy")])
    def test_is_not_begun_when_the_tester_goes_under_a_question(
            self, tab: HealthTab, asked: List[Any], monkeypatch: pytest.MonkeyPatch, held: str, said: str) -> None:
        """The heater is asked about; the emergency stop is pressed while the
        box stands, or another run begins, and then "Yes" is."""
        began: List[Any] = []
        monkeypatch.setattr(tab, "_launch_health_worker", lambda *given: began.append(given))
        tab.ctx.get_client = lambda: MagicMock(is_open=lambda: True)

        def yes_after_it(*_asked: Any) -> bool:
            tab.ctx.get_write_locked = lambda: held == "a stop"
            tab.ctx.get_hw_busy = lambda: "scan" if held == "another run" else None
            return True

        monkeypatch.setattr(tab.run, "heater_is_ready", yes_after_it)
        tab._start_test()
        assert began == [] and asked[-1] == t(said)


class TestTheHeaterAfterATest:
    """The next test of the tube begins on it: it is taken off by the stop that
    is there for that, and by no other end."""

    @pytest.mark.parametrize("ends, keeps", [
        (lambda run: run._on_finished({"tube_type": TUBE, "lamp_id": "A1", "timestamp": "2026-12-25T10:00:00"}), True),
        (lambda run: run._on_failed("no answer"), True),
        (lambda run: run.stop_btn.click(), True),
        (lambda run: run.stop_all_btn.click(), False)], ids=["a result", "a failure", "the stop", "the stop of the heater"])
    def test_goes_by_how_it_ended(self, tab: HealthTab, monkeypatch: pytest.MonkeyPatch,
                                  ends: Callable[[Any], None], keeps: bool) -> None:
        asked_for: List[bool] = []
        tab.ctx.request_stop_keep_heater = lambda: asked_for.append(True)
        tab.ctx.request_stop_all = lambda: asked_for.append(False)
        monkeypatch.setattr(health_tab_module, "save_health_measurement", lambda *_record: None)
        monkeypatch.setattr(QMessageBox, "critical", lambda *_said: None)
        tab.run.goes_on = True
        ends(tab.run)
        assert asked_for == [keeps] and not tab.run.goes_on


class TestTheButtonAfterATest:
    """The plan of the next test is laid out while this one goes on, and the
    button is given back to a plan that can be run."""

    @pytest.mark.parametrize("ua, alive", [(250.0, True), (350.0, False)])
    def test_goes_by_the_plan_on_the_tab(
            self, tab: HealthTab, monkeypatch: pytest.MonkeyPatch, ua: float, alive: bool) -> None:
        monkeypatch.setattr(QMessageBox, "critical", lambda *_said: None)
        tab.run.goes_on = True
        tab.plan.ua_target.setValue(ua)
        tab.run._on_failed("no answer")
        assert tab.run.quick_btn.isEnabled() is alive


def test_a_window_that_closes_ends_the_test(tab: HealthTab) -> None:
    worker = tab.run.worker = MagicMock()       # (it runs)
    tab.shutdown()
    worker.cleanup.assert_called_once_with()


class TestTheLineAfterAStop:
    """The window tells the tab what it reads of the tester, and the line of a
    stop does not go on saying what is over."""

    @pytest.fixture
    def stopped(self, tab: HealthTab) -> HealthTab:
        """With the heater kept, and the outputs reset."""
        tab.run.goes_on = True
        tab._stop_keep_heater()
        assert tab.run.progress_label.text() == t("health.Stopped_resetting")
        tab.on_reset_outcome(ResetOutcome(zeroed=outputs_to_reset(reset_heater=False)))
        assert tab.run.progress_label.text() == t("health.Stopped_keep_heater")
        return tab

    def test_a_heater_seen_off_is_off(self, stopped: HealthTab) -> None:
        stopped.on_heater_seen_off()
        assert stopped.run.progress_label.text() == t("health.Stopped_heater_off")

    def test_a_heater_seen_on_is_not_off(self, stopped: HealthTab, monkeypatch: pytest.MonkeyPatch) -> None:
        """Told of a stop that had left it on, and of one that had not: there
        "heater off" stood over a preheat begun since."""
        later = time.monotonic() + READING_ON_ITS_WAY_S + 1.0
        with monkeypatch.context() as patched:
            patched.setattr("app.health_stop.time.monotonic", lambda: later)
            stopped.on_heater_seen_on()
            assert stopped.run.progress_label.text() == t("health.Stopped_keep_heater")
        stopped.on_heater_seen_off()
        stopped.on_heater_seen_on()             # (a reading that was on its way)
        assert stopped.run.progress_label.text() == t("health.Stopped_heater_off")
        monkeypatch.setattr("app.health_stop.time.monotonic", lambda: later)
        stopped.on_heater_seen_on()
        assert stopped.run.progress_label.text() == ""

    def test_over_a_voltage_seen_nothing_is_reset(self, stopped: HealthTab, monkeypatch: pytest.MonkeyPatch) -> None:
        """(A reading that was on its way when the reset answered is none.)"""
        stopped.on_voltages_seen()
        assert stopped.run.progress_label.text() == t("health.Stopped_keep_heater")
        later = time.monotonic() + READING_ON_ITS_WAY_S + 1.0
        monkeypatch.setattr("app.health_stop.time.monotonic", lambda: later)
        stopped.on_voltages_seen()
        assert stopped.run.progress_label.text() == ""


class TestARecordTestedAgain:

    @staticmethod
    def _record(**plan: Any) -> Dict:
        return {"tube_type": TUBE, "lamp_id": "B7", "mfg_date": "1971-03", "measurement_plan": {
            "op": {"ua": 250.0, "ug1": -7.3, "ug2": 250.0}, "srk": {}, "emission": {"enabled": True}, **plan}}

    def test_what_it_does_not_speak_of_it_was_tested_without(self, tab: HealthTab) -> None:
        tab.plan.bias_servo.setChecked(True)
        tab.plan.emission_mode.setCurrentIndex(tab.plan.emission_mode.findData(EMISSION_MODE_SWEEP))
        tab._load_plan_from_measurement(self._record())
        assert not tab.plan.bias_servo.isChecked()
        assert tab.plan.emission_mode.currentData() == EMISSION_MODE_SINGLE

    def test_what_it_does_it_is_tested_with(self, tab: HealthTab) -> None:
        tab._load_plan_from_measurement(self._record(
            bias_servo={"enabled": True}, emission={"enabled": True, "mode": EMISSION_MODE_SWEEP}))
        assert tab.plan.bias_servo.isChecked()
        assert tab.plan.emission_mode.currentData() == EMISSION_MODE_SWEEP

    def test_the_day_of_the_tube_comes_with_it(self, tab: HealthTab) -> None:
        tab._load_plan_from_measurement(self._record())
        assert (tab.lamp_panel.lamp_id(), tab.lamp_panel.mfg_date()) == ("B7", "1971-03")


class TestATubeWithoutANumber:

    def test_is_asked_about_and_a_no_begins_nothing(self, tab: HealthTab, asked: List[Any]) -> None:
        tab.lamp_id_edit.setText("")
        assert not tab._may_file_under(tab.lamp_panel.lamp_id())
        assert asked[1:] == [t("health.No_lamp_id", id="L1")]

    def test_a_yes_puts_the_number_where_it_is_seen(self, tab: HealthTab, asked: List[Any]) -> None:
        tab.lamp_id_edit.setText("")
        asked[0] = QMessageBox.Yes
        assert tab._may_file_under(tab.lamp_panel.lamp_id())
        assert tab.lamp_id_edit.text() == "L1"
        assert tab._may_file_under("L1") and len(asked) == 2        # (not asked again)

    def test_a_test_does_not_begin_without_the_answer(self, tab: HealthTab, asked: List[Any]) -> None:
        tab.ctx.get_client = lambda: type("_", (), {"is_open": lambda _self: True})()
        tab.lamp_id_edit.setText("")
        assert tab._validate_test_inputs() is None and len(asked) == 2
        tab.lamp_id_edit.setText("A1")
        assert tab._validate_test_inputs() is not None and len(asked) == 2


class TestTheNumberIsTakenWhenItHasBeenTyped:
    """What follows a number reads files and fills the history: a third of a
    second in which every letter held the window."""

    @staticmethod
    def _counted(tab: HealthTab, monkeypatch: pytest.MonkeyPatch) -> List[str]:
        taken: List[str] = []
        real = tab.references.look_at_the_baseline
        monkeypatch.setattr(tab.references, "look_at_the_baseline",
                            lambda tube, lamp: (taken.append(lamp), real(tube, lamp))[1])
        return taken

    def test_once_for_all_its_letters(self, tab: HealthTab, monkeypatch: pytest.MonkeyPatch) -> None:
        taken = self._counted(tab, monkeypatch)
        tab.lamp_id_edit.selectAll()
        QTest.keyClicks(tab.lamp_id_edit, "TX-15")
        assert taken == []
        QTest.qWait(health_tab_module._ID_TAKEN_AFTER_MS + 100)
        assert taken == ["TX-15"]

    def test_a_test_does_not_wait_for_that(self, tab: HealthTab, monkeypatch: pytest.MonkeyPatch,
                                           asked: List[Any]) -> None:
        taken = self._counted(tab, monkeypatch)
        tab.ctx.get_client = lambda: type("_", (), {"is_open": lambda _self: True})()
        tab.lamp_id_edit.selectAll()
        QTest.keyClicks(tab.lamp_id_edit, "TX-15")
        _lamp, lamp_id, name, _client = tab._validate_test_inputs()
        assert lamp_id == "TX-15" and "TX-15" in name and taken == ["TX-15"]

    def test_one_the_program_puts_there_at_once(self, tab: HealthTab, monkeypatch: pytest.MonkeyPatch) -> None:
        taken = self._counted(tab, monkeypatch)
        tab.lamp_id_edit.setText("Z9")
        assert taken == ["Z9"]


class TestABaselineThatCannotBeRead:

    @pytest.fixture
    def spoiled(self) -> Path:
        path = save_personal_baseline(TUBE, "A1", {"reference": {"ia": 38.6}})
        path.write_text('{"reference": {"ia": 38.6', encoding="utf-8")
        return path

    def test_is_not_written_over(self, tab: HealthTab, spoiled: Path, asked: List[Any],
                                 monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(health_tab_module, "save_with_recovery", lambda *_a, **_k: Path("there.json"))
        before = spoiled.read_bytes()
        tab.run._on_finished({**run_the_plan(health_lamp(), health_plan(ua=250.0, ug1=-7.3, tied=False)), "lamp_id": "A1"})
        assert spoiled.read_bytes() == before
        assert asked[1:] == [t("health.Baseline_unreadable_kept", path=str(spoiled))]

    def test_the_tab_says_so(self, tab: HealthTab, spoiled: Path) -> None:
        tab.references.look_at_the_baseline(TUBE, "A1")
        assert t("health.Baseline_unreadable") in tab.references.baseline_info.text()
        assert str(spoiled) in tab.references.baseline_info.toolTip()

    def test_one_that_is_there_and_one_that_is_not(self, tab: HealthTab, monkeypatch: pytest.MonkeyPatch,
                                                   asked: List[Any]) -> None:
        monkeypatch.setattr(health_tab_module, "save_with_recovery", lambda *_a, **_k: Path("there.json"))
        assert unreadable_baseline(TUBE, "N1") is None and load_personal_baseline(TUBE, "N1") is None
        result = run_the_plan(health_lamp(), health_plan(ua=250.0, ug1=-7.3, tied=False))
        tab.run._on_finished({**result, "lamp_id": "N1"})
        first = load_personal_baseline(TUBE, "N1")
        assert first["reference"]["ia"] == pytest.approx(result["health"]["raw"]["ia_op"])
        assert unreadable_baseline(TUBE, "N1") is None and asked[1:] == []


class TestAReferenceOfTheType:

    @staticmethod
    def _two(tab: HealthTab) -> None:
        for day in ("2026-12-01T10:15:00", "2026-12-20T18:40:00"):
            save_type_ref(TUBE, f"EL84_ref_{day[8:10]}", {
                "id": f"EL84_ref_{day[8:10]}", "label": "EL84_ref", "timestamp": day, "active": False,
                "reference": {"ia": 48.0}})
        tab.references.mode_combo.setCurrentIndex(tab.references.mode_combo.findData(REFERENCE_KIND_TYPE))
        tab.references.reload_type_refs(TUBE)

    def test_two_of_one_name_are_told_apart_by_their_day(self, tab: HealthTab) -> None:
        self._two(tab)
        shown = [tab.references.type_ref_combo.itemText(i) for i in range(tab.references.type_ref_combo.count())]
        assert sorted(shown) == ["EL84_ref · 2026-12-01 10:15", "EL84_ref · 2026-12-20 18:40"]

    @pytest.mark.parametrize("answer, left", [(QMessageBox.No, 2), (QMessageBox.Yes, 1)])
    def test_one_goes_at_the_word_of_the_user(self, tab: HealthTab, asked: List[Any], answer: Any, left: int) -> None:
        self._two(tab)
        asked[0], chosen = answer, tab.references.type_ref_combo.currentData()
        tab.references.delete_btn.click()
        assert len(asked) == 2 and "EL84_ref" in asked[1]
        ids = [ref["id"] for ref in list_type_refs(TUBE)]
        assert len(ids) == tab.references.type_ref_combo.count() == left and (chosen in ids) is (left == 2)

    def test_there_is_nothing_to_delete_in_another_mode(self, tab: HealthTab) -> None:
        self._two(tab)
        assert tab.references.delete_btn.isEnabled() and tab.references.set_active_btn.isEnabled()
        tab.references.mode_combo.setCurrentIndex(tab.references.mode_combo.findData(REFERENCE_KIND_DATASHEET))
        assert not tab.references.delete_btn.isEnabled() and not tab.references.set_active_btn.isEnabled()

    def test_the_history_names_the_one_a_test_was_compared_with(self) -> None:
        """One tube, 130 % and 79 %, and "type" beside both."""
        def cell(kind: str, label: str) -> str:
            return _reference_cell({"health": {"reference_kind": kind, "reference_label": label}})

        assert cell(REFERENCE_KIND_TYPE, "EL84_ref") == f"{t('health.RefMode_type')}: EL84_ref"
        assert cell(REFERENCE_KIND_DATASHEET, "Datasheet") == t("health.RefMode_datasheet")


class TestWhatIsSaidUnderTheVerdict:

    def test_a_tube_run_over_its_rating_comes_first_and_all_is_in_the_tooltip(self, tab: HealthTab) -> None:
        result = run_the_plan(health_lamp(), health_plan())
        result["health"].update(over_pa_max=True, pa_op_w=15.6, pa_max_w=12.0)
        tab.result.show_test(result)
        shown = tab.result.off_point.text().split("\n")
        assert shown[0] == t("health.Result_over_pa_max", pct="130", pa="15.60", pa_max="12.00") and len(shown) > 1
        for line in shown:
            assert line in tab.result.off_point.toolTip()

    @pytest.mark.parametrize("reserve, judged", [(18.0, "health.Reserve_used"), (34.0, "health.Reserve_healthy"),
                                                 (30.0, "health.Reserve_healthy"), (9.0, "health.Reserve_low")])
    def test_the_two_figures_of_the_emission_have_a_judgement_each(
            self, tab: HealthTab, reserve: float, judged: str) -> None:
        """"0.825 (reserve normal) reserve 18 %": two reserves, one of them
        normal and the other noticeably used."""
        result = run_the_plan(health_lamp(), health_plan())
        result["health"]["metrics"].update(
            emission_ratio=0.825, emission_verdict=EMISSION_VERDICT_NORMAL, emission_reserve_pct=reserve)
        tab.result.show_test(result)
        said = tab.result.emission.text()
        assert t("health.Result_em_reserve", pct=f"{reserve:.0f}", verdict=t(judged)) in said
        assert said.count(t("health.Emission_verdict_normal")) == 1

    def test_a_tube_without_records_offers_no_connection_of_the_one_before(
            self, tab: HealthTab) -> None:
        tab.history.shown = [{"lamp_id": "A1", "conditions": {"ug2_mode": TOPOLOGY_PENTODE}}]
        tab.matching._offer_the_connections()
        assert tab.match_panel.tube_mode_combo.count() == 1
        tab.history.shown = []
        tab.matching._offer_the_connections()
        assert tab.match_panel.tube_mode_combo.count() == 0


def test_the_first_row_of_a_plan_is_its_operating_point(tab: HealthTab) -> None:
    assert tab.steps.planned[0]["of"] == STEP_OP
