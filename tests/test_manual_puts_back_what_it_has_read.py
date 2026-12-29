"""The Manual tab reads what the tester was told, sends what is asked, and says
in its record what it was measured on.

"Read All" took the readings for the setpoints: three rounds of it and of
"Apply All" led an anode from 250 V to 235. A zero went out through the
correction as 3 V, or 0.3 V of a heater. "7.3" typed for a bias was refused
without a word, the 350 V of a 6L6G became 300; and the record named neither
the anode nor the date the lamp was made.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List

import pytest
from PySide6.QtCore import QDate, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QTableWidget, QToolTip

from app.main_window import MainWindow
from app.manual_tab import ManualTab
from i18n_setup import t
from lm19.calibration import CAL_SET, CHANNEL_IH, CHANNEL_UA, CHANNEL_UG2, CHANNEL_UH
from lm19.constants import IA_RANGE_200MA
from lm19.protocol import (
    PARAM_AN, PARAM_IH, PARAM_UA, PARAM_UG1, PARAM_UG2, PARAM_UH, Snapshot, encode_ih, encode_ug1, encode_uh,
)
from lm19.simulator.session import SimulatorSession
from tests._fake_device import HoldsWhatItIsTold
from tests._sim_rig import wait_for


pytestmark = [pytest.mark.smoke_ui, pytest.mark.timeout(40)]

EL84 = {"ua": 250.0, "ug1": -7.3, "ug2": 250.0, "uh": 6.3, "ih": 0.0}


class _Remembers(HoldsWhatItIsTold):
    """... and reads what it holds, over a tube of some 48 mA."""

    def get_snapshot(self) -> Snapshot:
        held = {name: self.sets.get(name, 0) for name in (PARAM_UA, PARAM_UG1, PARAM_UG2, PARAM_UH, PARAM_IH)}
        return Snapshot(**{name.lower(): value for name, value in held.items()},
                        ia=4800, ig2=500, ia_range=IA_RANGE_200MA, er=0)


def _fields(tab: ManualTab) -> Dict[str, float]:
    return {name: getattr(tab, f"{name}_spin").value() for name in EL84}


def _holds(session: SimulatorSession) -> Dict[str, int]:
    return {name: session.device._setpoint[name]
            for name in (PARAM_UA, PARAM_UG1, PARAM_UG2, PARAM_UH, PARAM_IH, PARAM_AN)}


@pytest.fixture
def plain(window: MainWindow) -> Iterator[HoldsWhatItIsTold]:
    """The window with a tester that remembers, a warm EL84 chosen."""
    made = _Remembers()
    made.sets[PARAM_UH] = encode_uh(6.3)
    window.conn_mgr._client = made
    window._set_write_controls_locked(False)
    window.lamp_combo.setCurrentText("EL84")
    yield made
    window.conn_mgr._client = None


class TestReadAll:

    @pytest.mark.parametrize("gain, offset", [(1.0, 0.0), (1.02, 1.5)])
    def test_and_apply_all_leave_the_tester_as_it_was(
            self, window: MainWindow, tester: SimulatorSession, told: List[tuple],
            gain: float, offset: float) -> None:
        """Its outputs stand a volt or two off where they are told: a loaded
        supply does."""
        for channel in (CHANNEL_UA, CHANNEL_UG2):
            window.calibration.set_channel(channel, CAL_SET, gain, offset)
        tab = window.manual_tab
        tab.load_lamp_btn.click()
        tab.apply_all_btn.click()
        held, asked = _holds(tester), _fields(tab)
        assert held[PARAM_UA] == round(250.0 * gain + offset)
        for _round in range(3):
            tab.read_all_btn.click()
            assert _fields(tab) == pytest.approx({**asked, "ih": 0.0}, abs=0.5)
            tab.apply_all_btn.click()
            assert _holds(tester) == held
        assert told == [] and tab.heater_uh_radio.isChecked()
        tab.reset_all_btn.click()

    def test_of_a_tube_heated_by_its_current(self, window: MainWindow, plain: HoldsWhatItIsTold,
                                             told: List[tuple]) -> None:
        plain.sets.update({PARAM_UH: 0, PARAM_IH: encode_ih(0.3), PARAM_AN: 1})
        tab = window.manual_tab
        tab.heater_uh_radio.setChecked(True)
        tab.read_all_btn.click()
        assert told == [] and tab.heater_ih_radio.isChecked()
        assert (tab.uh_spin.value(), tab.ih_spin.value()) == (0.0, pytest.approx(0.3))


    def test_an_answer_that_lost_a_digit_stands_in_no_field(
            self, window: MainWindow, plain: HoldsWhatItIsTold, told: List[tuple],
            monkeypatch: pytest.MonkeyPatch) -> None:
        """An answer has no checksum: -7.3 V without its last digit is -0.73, and
        "Apply All" would put it on the grid under 250 V."""
        plain.sets.update({PARAM_UA: 250, PARAM_UG1: encode_ug1(-7.3), PARAM_UG2: 250})
        says, spoilt = plain.ask_setpoint, set()

        def ask_setpoint(name: str) -> int:
            first = name not in spoilt
            spoilt.add(name)
            return says(name) // 10 if first else says(name)

        monkeypatch.setattr(plain, "ask_setpoint", ask_setpoint)
        window.manual_tab.read_all_btn.click()
        assert told == [] and spoilt >= {PARAM_UA, PARAM_UG1, PARAM_UG2, PARAM_UH}
        assert _fields(window.manual_tab) == pytest.approx(EL84, abs=0.05)


class TestAZero:
    """What is to be off is told 0, whatever the correction makes of one."""

    @pytest.fixture
    def corrected(self, window: MainWindow, plain: HoldsWhatItIsTold) -> HoldsWhatItIsTold:
        for channel, offset in ((CHANNEL_UA, 3.0), (CHANNEL_UG2, 3.0), (CHANNEL_UH, 0.3), (CHANNEL_IH, 0.03)):
            window.calibration.set_channel(channel, CAL_SET, 1.0, offset)
        for name in ("ua", "ug2", "uh", "ih"):
            getattr(window.manual_tab, f"{name}_spin").setValue(0.0)
        plain.sets.update({PARAM_UA: 90, PARAM_UG2: 80, PARAM_UH: 60, PARAM_IH: 50})
        return plain

    @pytest.mark.parametrize("button, names", [
        ("apply_all_btn", (PARAM_UA, PARAM_UG2, PARAM_UH, PARAM_IH)),
        ("ua_btn", (PARAM_UA,)), ("ug2_btn", (PARAM_UG2,)), ("uh_btn", (PARAM_UH,))])
    def test_by_the_buttons_of_the_tab(self, window: MainWindow, corrected: HoldsWhatItIsTold,
                                       button: str, names: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(window.manual_tab, "_heater_ready_or_confirmed", lambda _client: True)
        getattr(window.manual_tab, button).click()
        assert {name: corrected.sets[name] for name in names} == dict.fromkeys(names, 0)

    def test_by_the_test_value_of_the_calibration(
            self, window: MainWindow, corrected: HoldsWhatItIsTold) -> None:
        tab = window.calibration_tab
        rows = [tab.coeff_table.item(row, 0).text() for row in range(tab.coeff_table.rowCount())]
        tab.coeff_table.setCurrentCell(next(i for i, text in enumerate(rows) if text.startswith("UA")), 0)
        tab.test_spin.setValue(0.0)
        tab.test_set_btn.click()
        assert corrected.sets[PARAM_UA] == 0

    def test_a_grid_at_zero_volts_is_corrected_as_any_bias(
            self, window: MainWindow, plain: HoldsWhatItIsTold) -> None:
        window.calibration.set_channel("ug1", CAL_SET, 1.0, -0.2)
        window.manual_tab.ug1_spin.setValue(0.0)
        window.manual_tab.ug1_btn.click()
        assert plain.sets[PARAM_UG1] == encode_ug1(-0.2)


class TestAFigureTyped:

    @pytest.mark.parametrize("typed, stands", [("7.3", -7.3), ("-7.3", -7.3), ("0", 0.0)])
    def test_for_a_bias_needs_no_minus(self, window: MainWindow, typed: str, stands: float) -> None:
        for field in (window.manual_tab.ug1_spin, window.ug1_start, window.zone_ug1_min):
            assert field.maximum() == 0.0
            field.selectAll()
            QTest.keyClicks(field, typed)
            QTest.keyClick(field, Qt.Key.Key_Return)
            assert field.value() == pytest.approx(stands)

    @pytest.mark.parametrize("typed", ["-30", "30", "-24.5", "-100"])
    def test_for_a_bias_deeper_than_there_is_becomes_the_deepest(
            self, window: MainWindow, plain: HoldsWhatItIsTold, typed: str) -> None:
        """Its last digit was refused: "-30" left -3 V in the field, which went
        to a tube with its anode fed."""
        deepest = window.manual_tab.ug1_spin.minimum()
        for field in (window.manual_tab.ug1_spin, window.ug1_start, window.zone_ug1_min):
            field.selectAll()
            QTest.keyClicks(field, typed)
            QTest.keyClick(field, Qt.Key.Key_Return)
            assert field.value() == pytest.approx(max(field.minimum(), -abs(float(typed))))
        window.manual_tab.ug1_btn.click()
        assert plain.sets[PARAM_UG1] == encode_ug1(deepest)

    @pytest.mark.parametrize("field, stood, typed", [
        ("ua_spin", 250.0, "350"), ("ua_spin", 250.0, "-5"), ("ug2_spin", 210.0, "2500"), ("uh_spin", 6.3, "63")])
    def test_past_the_top_is_none(self, window: MainWindow, monkeypatch: pytest.MonkeyPatch,
                                  field: str, stood: float, typed: str) -> None:
        """"350" stood as 35 V under a screen at 250 V, twice its power; and the
        top of the field is no better: "63" for a heater of 6.3 V."""
        said: List[str] = []
        monkeypatch.setattr("app.widget_factory.QToolTip.showText", lambda _at, text, *_more: said.append(text))
        spin = getattr(window.manual_tab, field)
        spin.setValue(stood)
        spin.selectAll()
        QTest.keyClicks(spin, typed)
        QTest.keyClick(spin, Qt.Key.Key_Return)
        assert spin.value() == pytest.approx(stood)
        wait_for(lambda: bool(said))
        assert said == [t("common.Field_goes", lowest=spin.textFromValue(0.0),
                          highest=spin.textFromValue(spin.maximum()))]

    @pytest.mark.parametrize("leave", ["Enter", "Tab", "another field", "the button beside it"])
    def test_why_it_is_none_is_told_wherever_one_goes_from_it(
            self, window: MainWindow, plain: HoldsWhatItIsTold, leave: str) -> None:
        """The word went with the focus: seen after Enter alone, and "350" left
        for "Set" sent the 100 V that stood there before."""
        tab, left = window.manual_tab, Qt.MouseButton.LeftButton
        window.show()
        window.tabs.setCurrentWidget(tab)
        window.activateWindow()
        assert QTest.qWaitForWindowActive(window)
        tab.ua_spin.setFocus()
        tab.ua_spin.setValue(100.0)
        tab.ua_spin.selectAll()
        QTest.keyClicks(tab.ua_spin, "350")
        {"Enter": lambda: QTest.keyClick(tab.ua_spin, Qt.Key.Key_Return),
         "Tab": lambda: QTest.keyClick(tab.ua_spin, Qt.Key.Key_Tab),
         "another field": lambda: QTest.mouseClick(tab.ug2_spin.lineEdit(), left),
         "the button beside it": lambda: QTest.mouseClick(tab.ua_btn, left)}[leave]()
        assert tab.ua_spin.value() == 100.0
        said = t("common.Field_goes", **{end: tab.ua_spin.textFromValue(volts) for end, volts in (
            ("lowest", 0.0), ("highest", tab.ua_spin.maximum()))})
        wait_for(lambda: QToolTip.isVisible() and QToolTip.text() == said)
        QTest.qWait(100)
        assert QToolTip.isVisible()

    def test_for_an_anode_stays_as_it_is(self, window: MainWindow) -> None:
        field = window.manual_tab.ua_spin
        field.selectAll()
        QTest.keyClicks(field, "173")
        QTest.keyClick(field, Qt.Key.Key_Return)
        assert field.value() == 173.0


class TestACardTheTesterDoesNotReach:

    def test_is_told_with_what_stands_instead(self, window: MainWindow, told: List[tuple]) -> None:
        window.lamp_combo.setCurrentText("6L6G")
        window.manual_tab.load_lamp_btn.click()
        assert window.manual_tab.ua_spin.value() == 300.0
        assert told == [("information", t("msg.Card_beyond_the_tester", tube="6L6G",
                                         asked="Ua = 350", stands="Ua = 300"))]

    def test_one_within_its_reach_fills_the_fields(self, window: MainWindow, told: List[tuple]) -> None:
        for tube in ("EL84", "PCC84", "ECC83"):
            window.lamp_combo.setCurrentText(tube)
            window.manual_tab.load_lamp_btn.click()
        assert told == []


class TestTheRecord:

    @pytest.fixture
    def saved(self, window: MainWindow, plain: HoldsWhatItIsTold, stores: Path,
              told: List[tuple]) -> Callable[..., List[Dict[str, Any]]]:
        """What the button writes to disk, of points taken on these anodes."""
        def record(*anodes: int) -> List[Dict[str, Any]]:
            for anode in anodes:
                plain.sets[PARAM_AN] = anode
                window.manual_tab.take_point_btn.click()
            window.manual_tab.save_btn.click()
            return [json.loads(path.read_text(encoding="utf-8"))
                    for path in sorted((stores / "measurements").rglob("*.json"))]

        return record

    def test_names_the_anode_and_the_date_of_the_lamp(
            self, window: MainWindow, saved: Callable[..., List[Dict]]) -> None:
        window.lamp_combo.setCurrentText("ECC83")
        window.lamp_panel.mfg_date_cb.setChecked(True)
        window.lamp_panel.mfg_date_edit.setDate(QDate(1962, 5, 1))
        record, = saved(2, 2)
        assert record["scan"]["an"] == 2 and record["mfg_date"] == "1962-05"
        assert len(record["points"]) == 2 and "an" not in record["points"][0]

    def test_of_two_anodes_there_are_two(
            self, window: MainWindow, saved: Callable[..., List[Dict]]) -> None:
        """On each of them stands a tube of its own."""
        window.lamp_combo.setCurrentText("ECC83")
        records = saved(1, 2, 1)
        assert sorted((record["scan"]["an"], len(record["points"])) for record in records) == [(1, 2), (2, 1)]

    def test_says_the_heater_it_was_set_by(self, window: MainWindow, plain: HoldsWhatItIsTold,
                                           saved: Callable[..., List[Dict]]) -> None:
        """Of a tube heated by its current the voltage is what that gives."""
        plain.sets.update({PARAM_UH: encode_uh(7.1), PARAM_IH: encode_ih(0.3)})
        window.lamp_combo.setCurrentText("PCC84")
        record, = saved(1)
        assert (record["scan"]["uh"], record["scan"]["ih"]) == (0.0, pytest.approx(0.3, abs=0.02))

    def test_a_point_is_shown_and_not_typed_over(self, window: MainWindow) -> None:
        assert window.manual_tab.points_table.editTriggers() == QTableWidget.EditTrigger.NoEditTriggers


def test_the_two_lines_of_a_tube_that_stands_still_are_two(window: MainWindow) -> None:
    """With one headroom both ran along one height, the screen's under the
    anode's."""
    chart = window.manual_tab.chart
    for _ in range(2):
        chart.add(48.0, 5.0)
    heights = [value / view.viewRange()[1][1] for value, view in (
        (48.0, chart.plot.getViewBox()), (5.0, chart.plot.getAxis("right").linkedView()))]
    assert abs(heights[0] - heights[1]) > 0.1 and max(heights) < 1.0       # (each within its own scale)
