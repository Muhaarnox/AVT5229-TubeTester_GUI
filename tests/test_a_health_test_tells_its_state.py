"""What the Health tab says of the test that runs, waits or has failed.

The bar stood at 55 % beside the word "error". The button of the test was alive
while a test waited for its preheat, and a press was passed over without a word.
A sentence about the outputs a failed reset had left live took half of the
history. The powers on the panel were never marked, over the card or not. And
the phases were called by the words of the program.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, List, Optional

import pytest
from PySide6.QtWidgets import QApplication, QFormLayout, QLabel

from app import health_run, health_tab as health_tab_module
from app.checkable_combo import CheckableComboBox
from app.health_columns import HEALTH_VERDICT_KEYS
from app.health_heater import HeaterAnswer
from app.health_tab import HealthTab
from app.health_run import _PHASES
from app.live_panel import _PA_NORMAL, _PA_OVER, _PA_WARN, LivePanel
from i18n_setup import available_locales, locale_override, t
from lm19 import health_events
from lm19.config import find_lamp, load_lamps
from lm19.constants import VERDICT_GOOD, VERDICT_REPLACE
from lm19.health_events import HEALTH_EVENT_STEP, HEALTH_PHASE_SRK, STEP_OP
from lm19.label_formats import NO_VALUE, format_label, no_reading
from tests._health_rig import make_health_tab
from tests._main_window import half_window

pytestmark = pytest.mark.usefixtures("qapp")
TUBE = "EL84"


@pytest.fixture
def told(monkeypatch: pytest.MonkeyPatch) -> List[tuple]:
    said: List[tuple] = []
    for kind in ("warning", "critical", "information"):
        monkeypatch.setattr(health_tab_module.QMessageBox, kind, staticmethod(
            lambda _parent, title, text, *_a: said.append((title, text))))
    monkeypatch.setattr(health_run, "show_health_protection_dialog", lambda *_a: said.append(("protection", "")))
    return said


def _tab(**given: Any) -> HealthTab:
    tab = make_health_tab(lamps=load_lamps(), tube_type=TUBE, lamp_id="L1", **given)
    tab.refresh_lamps()
    tab.tube_combo.setCurrentText(TUBE)
    return tab


class TestAfterAFailure:

    @pytest.mark.parametrize("how", ["an error", "the protection", "no preheat", "a stop"])
    def test_the_bar_is_empty_and_the_button_alive(self, how: str, told) -> None:
        tab = _tab()
        tab.run.goes_on = True
        tab.run.quick_btn.setEnabled(False)
        tab.run._on_progress({"event": HEALTH_EVENT_STEP, "step": HEALTH_PHASE_SRK})
        assert tab.run.progress.value() > 0
        if how == "an error":
            tab.run._on_failed("the port has gone")
        elif how == "the protection":
            tab.run._on_protection_triggered(SimpleNamespace(kind="pa"))
        elif how == "a stop":
            tab.run.stop_btn.click()
        else:
            tab.run.waits_for_its_preheat = True
            tab.on_preheat_failed()
        assert tab.run.progress.value() == 0 and tab.run.quick_btn.isEnabled()

    def test_nor_does_a_preheat_that_never_ended_leave_it_full(self, told, monkeypatch) -> None:
        tab = _tab(get_preheat_done=lambda: False)
        tab.run.waits_for_its_preheat, tab.run._warmup_s = True, 60
        tab.run._preheat_began_s = -10_000.0
        monkeypatch.setattr(health_run.time, "monotonic", lambda: 0.0)
        tab.run.progress.setValue(99)
        tab.run._look_at_the_preheat()
        assert tab.run.progress.value() == 0 and told


class TestWhileATestWaitsForItsPreheat:

    def test_the_button_is_off_and_comes_back(self) -> None:
        asked: List[Any] = []
        done = [False]
        tab = _tab(request_start_preheat=lambda lamp: asked.append(lamp), get_preheat_enabled=lambda: True,
                   get_preheat_done=lambda: done[0], get_preheat_seconds=lambda _lamp: 60)
        assert tab.run.quick_btn.isEnabled()
        tab.run.preheat(find_lamp(load_lamps(), TUBE))
        assert asked and not tab.run.quick_btn.isEnabled()
        # ... whatever else is changed in the meantime
        tab.plan.ug1_target.setValue(-8.0)
        assert not tab.run.quick_btn.isEnabled()
        tab.run.stop_btn.click()
        assert tab.run.quick_btn.isEnabled()

    def test_its_minutes_are_counted_from_the_heater_at_its_level(self) -> None:
        """"141 s of 120, 0 s left" stood there for twenty seconds: the heater
        had been on its way up, and nobody had counted that in."""
        left: List[Optional[float]] = [None]
        tab = _tab(request_start_preheat=lambda lamp: None, get_preheat_enabled=lambda: True,
                   get_preheat_seconds=lambda _lamp: 60, get_preheat_left_s=lambda: left[0])
        tab.run.preheat(find_lamp(load_lamps(), TUBE))
        tab.run._look_at_the_preheat()
        assert tab.run.progress_label.text() == t("health.Preheat_rising", total=60)
        assert tab.run.progress.value() == 0
        left[0] = 45.2
        tab.run._look_at_the_preheat()
        assert tab.run.progress_label.text() == t("health.Preheat_progress", elapsed=14, remaining=45, total=60)
        assert 20 < tab.run.progress.value() < 30

    @pytest.mark.parametrize("ticked", [True, False])
    def test_the_question_of_the_heater_knows_of_the_emission(self, monkeypatch, ticked: bool) -> None:
        asked: List[bool] = []
        monkeypatch.setattr(health_run, "read_the_heater", lambda *_of: None)
        monkeypatch.setattr(health_run, "answer_of_the_heater",
                            lambda *_of, emission, **_more: asked.append(emission) or HeaterAnswer.GIVE_UP)
        tab = _tab()
        tab.plan.emission_enabled.setChecked(ticked)
        assert not tab.run.heater_is_ready(object(), find_lamp(load_lamps(), TUBE))
        assert asked == [ticked]

    def test_a_start_that_is_refused_afterwards_leaves_it_alive(self, monkeypatch) -> None:
        tab = _tab(request_start_preheat=lambda lamp: None, get_preheat_enabled=lambda: True,
                   get_preheat_done=lambda: True, get_preheat_seconds=lambda _lamp: 60)
        monkeypatch.setattr(tab, "_start_test", lambda preheated=False: None)
        tab.run.preheat(find_lamp(load_lamps(), TUBE))
        assert not tab.run.quick_btn.isEnabled()
        tab.run._look_at_the_preheat()
        assert tab.run.quick_btn.isEnabled()

    def test_a_plan_that_cannot_be_run_keeps_it_off(self) -> None:
        tab = _tab(get_client=lambda: SimpleNamespace(is_open=lambda: True))
        tab.plan.ua_target.setValue(400.0)
        assert not tab.run.quick_btn.isEnabled()
        tab.run.stop_btn.click()
        assert not tab.run.quick_btn.isEnabled()
        tab.plan.ua_target.setValue(250.0)
        assert tab.run.quick_btn.isEnabled()


class TestTheLineOfTheState:

    @pytest.mark.parametrize("code", available_locales())
    def test_a_long_one_wraps_and_the_history_keeps_its_place(self, code: str) -> None:
        with locale_override(code):
            tab = _tab()
            tab.resize(1500, 820)
            tab.show()
            QApplication.processEvents()
            column, line = tab._left_tabs.width(), tab.run.progress_label.height()
            tab.run.progress_label.setText(t("health.Stopped_not_reset", channels="Ug2, Ug1, Ua, Uh, Ih"))
            QApplication.processEvents()
            assert tab._left_tabs.width() == column
            assert tab.run.progress_label.height() >= tab.run.progress_label.heightForWidth(tab.run.progress_label.width()) >= line
            tab.close()

    @pytest.mark.parametrize("code", available_locales())
    def test_a_phase_is_told_in_words(self, code: str) -> None:
        phases = {value for name, value in vars(health_events).items() if name.startswith("HEALTH_PHASE_")}
        assert set(_PHASES) == phases
        with locale_override(code):
            tab = _tab()
            tab.run.goes_on = True
            for phase in sorted(phases):
                tab.run._on_progress({"event": HEALTH_EVENT_STEP, "step": phase})
                said = tab.run.progress_label.text()
                word, _begins = _PHASES[phase]
                assert t(word) in said and word not in said
                assert phase == HEALTH_PHASE_SRK or phase not in said.split()
            tab.close()

    def test_a_refusal_goes_by_the_name_of_what_was_refused(self, told) -> None:
        """The tester was busy, and the box was called "Reset all parameters"."""
        _tab(get_hw_busy=lambda: "scan").run.quick_btn.click()
        # (its button is off under an emergency stop: one begun by itself comes here)
        _tab(get_write_locked=lambda: True)._start_test()
        assert told == [(t("health.Quick_test"), t("msg.Hw_busy")),
                        (t("health.Quick_test"), t("msg.Emergency_write_block"))]


class TestTheReadingsOfTheTest:

    def test_the_powers_are_marked_at_the_card_and_at_the_end_of_the_test(self) -> None:
        tab = _tab()
        cfg, lamp = tab.ctx.get_app_config(), find_lamp(load_lamps(), TUBE)
        panel = tab.live_panel

        def looks(pa_w: float) -> str:
            panel.update_from_point({"ua": 250.0, "ug1": -7.3, "ug2": 250.0, "uh": 6.3, "ih": 0.7,
                                     "ia": 1000.0 * pa_w / 250.0, "ig2": 4.0})
            return panel.lbl_pa.styleSheet()

        ends_at = lamp.pa_max * cfg.health_pa_safety_pct / 100.0
        assert looks(0.8 * lamp.pa_max) == _PA_NORMAL
        assert looks((lamp.pa_max + ends_at) / 2.0) == _PA_WARN
        assert looks(1.02 * ends_at) == _PA_OVER
        # the next tube brings its own
        tab.tube_combo.setCurrentText("ECC83")
        assert looks(0.8 * lamp.pa_max) == _PA_OVER

    def test_and_so_is_that_of_the_screen(self) -> None:
        tab = _tab()
        cfg, lamp = tab.ctx.get_app_config(), find_lamp(load_lamps(), TUBE)

        def looks(pg2_w: float) -> str:
            tab.live_panel.update_from_point({"ua": 250.0, "ug1": -7.3, "ug2": 250.0, "uh": 6.3, "ih": 0.7,
                                              "ia": 30.0, "ig2": 1000.0 * pg2_w / 250.0})
            return tab.live_panel.lbl_pg2.styleSheet()

        ends_at = lamp.pig2_max * cfg.health_pig2_safety_pct / 100.0
        assert looks(0.8 * lamp.pig2_max) == _PA_NORMAL
        assert looks((lamp.pig2_max + ends_at) / 2.0) == _PA_WARN and looks(1.02 * ends_at) == _PA_OVER

    def test_one_that_has_not_come_is_in_the_unit_of_one_that_has(self) -> None:
        """The dash stood with a unit of the language beside "224 V"."""
        with locale_override("ru"):
            panel = LivePanel()
            for label, kind in ((panel.lbl_ua, "ua_unit"), (panel.lbl_ug1, "ug1_unit"), (panel.lbl_ug2, "ug2_unit"),
                                (panel.lbl_uh, "uh_unit"), (panel.lbl_ih, "ih_unit"), (panel.lbl_ia, "ia_unit"),
                                (panel.lbl_ig2, "ig2_unit"), (panel.lbl_pa, "pa_unit"), (panel.lbl_pg2, "pg2_unit")):
                unit = format_label(kind, 1.0).split()[-1]
                assert label.text().endswith(f"{NO_VALUE} {unit}") and no_reading(kind) == f"{NO_VALUE} {unit}"


class TestTheStepsOfTheTest:

    def test_a_voltage_is_written_alike_planned_and_measured(self) -> None:
        """"-7,3" of the plan stood over "-7.78" of a reading, in one column."""
        tab = _tab()

        def column(at: int) -> List[str]:
            return [tab.steps.table.item(row, at).text() for row in range(tab.steps.table.rowCount())]

        tab._refresh_planned_info()
        lamp = find_lamp(load_lamps(), TUBE)
        assert column(1)[0] == f"{lamp.ua:.0f}" and column(2)[0] == f"{lamp.ug1:.2f}"
        planned = column(2)
        tab.steps.show_a_record([
            {"step": STEP_OP, "ua": lamp.ua, "ug1": lamp.ug1, "ug2": lamp.ug2, "uh": 6.3, "ih": 0.76, "ia": 48.0, "ig2": 5.5}])
        assert (column(1), column(2)) == ([f"{lamp.ua:.0f}"], [planned[0]])
        tab.close()


class TestSmallWordsOfTheWindow:

    def test_a_list_without_a_name_says_what_is_chosen(self) -> None:
        """The list of lamps read "All: All"."""
        combo = CheckableComboBox(placeholder="")
        assert combo._summary_text() == t("plot.All")
        combo.set_string_items([("a", "L1"), ("b", "L2")])
        assert combo._summary_text() == t("plot.All")
        combo.set_string_items([("a", "L1"), ("b", "L2")], checked_keys=["b"])
        assert combo._summary_text() == "L2"
        combo.set_string_items([("a", "L1")], checked_keys=[])
        assert combo._summary_text() == NO_VALUE

    def test_the_list_of_the_lamps_is_one(self, window: Any) -> None:
        window.lamp_display_combo.set_string_items([("a", "L1"), ("b", "L2")])
        assert window.lamp_display_combo._summary_text() == t("plot.All")

    @pytest.mark.parametrize("is_triode", [True, False])
    def test_a_triode_has_no_row_of_the_screen(self, is_triode: bool) -> None:
        """"– Step:" was left of it."""
        from app.model_dialog import ModelDialog

        dialog = ModelDialog(is_triode=is_triode)
        form = next(form for form in dialog.findChildren(QFormLayout) if form.indexOf(dialog._ug2_label) >= 0)
        assert form.isRowVisible(dialog._ug2_label) == (not is_triode)
        row, _role = form.getWidgetPosition(dialog._ug2_label)
        fields = form.itemAt(row, QFormLayout.ItemRole.FieldRole).layout()
        for i in range(fields.count()):
            assert fields.itemAt(i).widget().isHidden() == is_triode
        dialog.close()

    # (the word the pinout keeps, and what the plate was called beside it)
    @pytest.mark.parametrize("code, others, kept", [
        ("zh-CN", ("\u9633\u6781", "\u677f\u6781"), {"pinout.electrode_a"}), ("ja", ("\u30a2\u30ce\u30fc\u30c9", "\u967d\u6975"), set())])
    def test_the_anode_has_one_name(self, code: str, others: tuple, kept: set) -> None:
        import json
        from pathlib import Path

        texts = json.loads((Path(__file__).resolve().parents[1] / "locales" / f"{code}.json").read_text(encoding="utf-8"))
        found = {f"{section}.{key}" for section, keys in texts.items() if isinstance(keys, dict)
                 for key, text in keys.items() if isinstance(text, str) and any(word in text for word in others)}
        assert found == kept

    @pytest.mark.parametrize("code", available_locales())
    @pytest.mark.parametrize("share, verdict", [(1.0, VERDICT_GOOD), (0.45, VERDICT_REPLACE)])
    def test_the_verdict_of_a_scan_is_in_words(self, code: str, share: float, verdict: str) -> None:
        """"Good" stood in the window in every language."""
        lamp = find_lamp(load_lamps(), TUBE)
        scan = [{"ua": lamp.ua, "ug1": lamp.ug1, "ug2": lamp.ug2, "ia": share * lamp.ia, "ig2": share * lamp.ig2}]
        host = half_window(quality_label=QLabel())
        with locale_override(code):
            host._update_quality_label(scan, lamp, {"s": share * lamp.s})
            assert t(HEALTH_VERDICT_KEYS[verdict]) in host.quality_label.text()
        assert (verdict in host.quality_label.text()) is (code == "en")
