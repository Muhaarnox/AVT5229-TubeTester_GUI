"""A button of the Manual tab, of the Calibration and of the window: what it
sends is what the tester ends up with, or the user is told that it is not.

The tester drops a command with a byte spoiled on the way without a word. The
voltages of a run were confirmed and those of a button were not: 250/250 V came
upon the bias of before (an EL84 at 25 W of 12), and 250 V stayed on under a
zero that was "written", on leads somebody was about to touch.
"""
from __future__ import annotations

from typing import Dict, Iterator, List, Tuple

import pytest
from PySide6.QtWidgets import QMessageBox

from app.calibration_tab import _CHANNEL_ROWS
from app.main_window import MainWindow
from i18n_setup import t
from lm19.calibration import CAL_READ, CHANNEL_UA, CHANNEL_UG1
from lm19.config import LampConfig, find_lamp
from lm19.protocol import (
    PARAM_IH,
    PARAM_UA,
    PARAM_UG1,
    PARAM_UG2,
    PARAM_UH,
    encode_ih,
    encode_ug1,
    encode_uh,
)
from tests._fake_device import HoldsWhatItIsTold
from tests.scan_test_helpers import _make_cal


AT_REST = {"ua": 0, "ug1": encode_ug1(-24.0), "ug2": 0, "uh": 63, "ih": 76, "ia": 0, "ia_range": 0,
           "ig2": 0, "an": 1, "er": 0}
AT_ITS_POINT = {PARAM_UA: 250, PARAM_UG2: 250, PARAM_UG1: encode_ug1(-7.3), PARAM_UH: encode_uh(6.3)}


class _Deaf(HoldsWhatItIsTold):
    """... that takes no command of one name at all."""

    deaf_to = ""

    def set_param(self, name: str, value: int) -> None:
        super().set_param(name, self.sets.get(name, 0) if name == self.deaf_to else value)


@pytest.fixture
def tester(window: MainWindow) -> Iterator[_Deaf]:
    """... and an EL84 in it, warm."""
    made = _Deaf()
    made.sets[PARAM_UH] = encode_uh(6.3)
    window.conn_mgr._client = made
    window._set_write_controls_locked(False)
    window.lamp_combo.setCurrentText("EL84")
    window.manual_tab._load_from_lamp()
    yield made
    window.conn_mgr._client = None


def _fed(tester: HoldsWhatItIsTold) -> List[Tuple[str, int]]:
    """The voltages that went to the tube, and the bias, in their order."""
    return [(name, value) for name, value in tester.writes
            if name in (PARAM_UA, PARAM_UG2, PARAM_UG1) and value]


def _by_the_calibration(window: MainWindow, channel: str, value: float) -> None:
    tab = window.calibration_tab
    tab.coeff_table.setCurrentCell(_CHANNEL_ROWS.index((channel, CAL_READ)), 0)
    tab.test_spin.setValue(abs(value))
    tab.test_set_btn.click()


# ── the bias comes before the voltages ─────────────────────────────────


class TestApplyAll:

    def test_a_bias_lost_on_the_way_is_sent_again_before_anything_is_fed(
            self, window: MainWindow, tester: _Deaf) -> None:
        tester.sets[PARAM_UG1] = encode_ug1(-1.0)           # of the tube before
        tester.lose_one(PARAM_UG1)
        window.manual_tab.apply_all_btn.click()
        assert tester.lost == [PARAM_UG1]
        assert _fed(tester) == [
            (PARAM_UG1, encode_ug1(-7.3)), (PARAM_UG1, encode_ug1(-7.3)), (PARAM_UA, 250), (PARAM_UG2, 250)]
        assert {name: tester.sets[name] for name in AT_ITS_POINT} == AT_ITS_POINT

    def test_over_a_bias_that_never_comes_nothing_is_fed(self, window: MainWindow, tester: _Deaf) -> None:
        tester.sets[PARAM_UG1] = encode_ug1(-1.0)
        tester.deaf_to = PARAM_UG1
        window.manual_tab.apply_all_btn.click()
        assert not tester.sets.get(PARAM_UA) and not tester.sets.get(PARAM_UG2)
        assert window.status_label.text().startswith(
            t("conn.Write_failed", channel=PARAM_UG1, message="").rstrip())

    @pytest.mark.parametrize("lost", [PARAM_UA, PARAM_UG2])
    def test_the_voltage_of_the_tube_before_comes_off_first(
            self, window: MainWindow, tester: _Deaf, lost: str) -> None:
        """The zeros it begins with were lost as well: the bias opened under
        the voltages of before."""
        tester.sets.update({PARAM_UA: 300, PARAM_UG2: 300, PARAM_UG1: encode_ug1(-24.0)})
        tester.lose_one(lost)
        seen: List[Dict[str, int]] = []
        send = tester.set_param

        def looks(name: str, value: int) -> None:
            if name == PARAM_UG1:
                seen.append(dict(tester.sets))
            send(name, value)

        tester.set_param = looks                            # type: ignore[method-assign]
        window.manual_tab.apply_all_btn.click()
        assert tester.lost == [lost]
        assert seen and all((held[PARAM_UA], held[PARAM_UG2]) == (0, 0) for held in seen)


# ── a zero that is not one ─────────────────────────────────────────────


def _on_the_manual_tab(window: MainWindow, name: str) -> None:
    field, button = {PARAM_UA: ("ua_spin", "ua_btn"), PARAM_UG2: ("ug2_spin", "ug2_btn"),
                     PARAM_UH: ("uh_spin", "uh_btn")}[name]
    getattr(window.manual_tab, field).setValue(0.0)
    getattr(window.manual_tab, button).click()


class TestAVoltageTakenOff:

    @pytest.mark.parametrize("name", [PARAM_UA, PARAM_UG2, PARAM_UH])
    def test_it_goes_though_the_command_was_lost(self, window: MainWindow, tester: _Deaf, name: str) -> None:
        tester.sets.update(AT_ITS_POINT)
        tester.lose_one(name)
        _on_the_manual_tab(window, name)
        assert tester.lost == [name] and tester.sets[name] == 0

    @pytest.mark.parametrize("name", [PARAM_UA, PARAM_UG2, PARAM_UH])
    def test_one_that_does_not_go_is_told(self, window: MainWindow, tester: _Deaf, name: str) -> None:
        tester.sets.update(AT_ITS_POINT)
        tester.deaf_to = name
        _on_the_manual_tab(window, name)
        assert tester.sets[name] == AT_ITS_POINT[name]
        assert window.status_label.text().startswith(
            t("conn.Write_failed", channel=name, message="").rstrip())

    def test_it_takes_two_answers_to_say_that_it_has_gone(self, window: MainWindow, tester: _Deaf,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
        """Hands go on the leads then, and one digit lost on the way makes 0
        of 50."""
        tester.sets.update({PARAM_UA: 50})
        tester.deaf_to = PARAM_UA
        asked: List[int] = []

        def misread(name: str) -> int:
            if name != PARAM_UA:
                return tester.sets.get(name, 0)
            asked.append(tester.sets[PARAM_UA])
            return 0 if len(asked) % 3 == 1 else asked[-1]      # (the first of every three)

        monkeypatch.setattr(tester, "ask_setpoint", misread)
        _on_the_manual_tab(window, PARAM_UA)
        assert len(asked) >= 3
        assert window.status_label.text().startswith(t("conn.Write_failed", channel=PARAM_UA, message="").rstrip())

    def test_on_the_calibration_it_goes_too(self, window: MainWindow, tester: _Deaf,
                                            told: List[tuple]) -> None:
        tester.sets.update({PARAM_UA: 200})
        tester.lose_one(PARAM_UA)
        _by_the_calibration(window, CHANNEL_UA, 0.0)
        assert tester.sets[PARAM_UA] == 0 and told == []

    def test_and_one_that_does_not_is_told_there(self, window: MainWindow, tester: _Deaf,
                                                 told: List[tuple]) -> None:
        tester.sets.update({PARAM_UA: 200})
        tester.deaf_to = PARAM_UA
        _by_the_calibration(window, CHANNEL_UA, 0.0)
        assert tester.sets[PARAM_UA] == 200
        assert [kind for kind, _text in told] == ["warning"] and PARAM_UA in told[0][1]

    def test_a_bias_too(self, window: MainWindow, tester: _Deaf, told: List[tuple]) -> None:
        tester.lose_one(PARAM_UG1)
        _by_the_calibration(window, CHANNEL_UG1, -12.0)
        assert tester.sets[PARAM_UG1] == encode_ug1(-12.0) and told == []

    def test_a_field_of_the_window(self, window: MainWindow, tester: _Deaf) -> None:
        """The heater of the Measure tab."""
        tester.sets.update(AT_ITS_POINT)
        tester.lose_one(PARAM_UH)
        assert window._send_from_a_control(PARAM_UH, 0) is True
        assert tester.sets[PARAM_UH] == 0


# ── the grid opened over a voltage, at the Calibration ─────────────────


class TestTheGridOfTheCalibration:
    """The test value of its grid went out over 250/250 V left on the Manual
    tab: 0 V there is a tube wide open."""

    LEFT_ON = dict(ua=250, ug2=250, ug1=encode_ug1(-7.3))

    @pytest.fixture
    def asked(self, monkeypatch: pytest.MonkeyPatch) -> List[str]:
        """What was asked; the answer is No, unless ``Yes`` is put into it."""
        heard: List[str] = []

        def question(_parent: object, _title: str, text: str, *_more: object) -> object:
            heard.append(text)
            return QMessageBox.Yes if heard[0] == "Yes" else QMessageBox.No

        monkeypatch.setattr(QMessageBox, "question", staticmethod(question))
        return heard

    @staticmethod
    def _seen(window: MainWindow, **reads: int) -> None:
        window.calibration_tab.update_live_params({**AT_REST, **reads})

    @pytest.mark.parametrize("answer", ["Yes", "No"])
    def test_it_asks_before_opening_the_tube_over_a_voltage(
            self, window: MainWindow, tester: _Deaf, asked: List[str], answer: str) -> None:
        tester.sets.update(AT_ITS_POINT)
        self._seen(window, **self.LEFT_ON)
        if answer == "Yes":
            asked.append(answer)
        _by_the_calibration(window, CHANNEL_UG1, 0.0)
        assert "250" in asked[-1] and len(asked) == (2 if answer == "Yes" else 1)
        assert (tester.sets[PARAM_UG1] == 0) is (answer == "Yes")

    @pytest.mark.parametrize("reads, bias", [
        ({}, 0.0), (LEFT_ON, -12.0), ({**LEFT_ON, "ua": 12, "ug2": 3}, 0.0),
        ({**LEFT_ON, "ug1": encode_ug1(-7.34)}, -7.3)],
        ids=["nothing stands", "closed further", "supplies that are off", "the same, read deeper"])
    def test_there_is_nothing_to_ask(self, window: MainWindow, tester: _Deaf, asked: List[str],
                                     reads: Dict[str, int], bias: float) -> None:
        self._seen(window, **reads)
        _by_the_calibration(window, CHANNEL_UG1, bias)
        assert asked == [] and tester.writes == [(PARAM_UG1, encode_ug1(bias))]

    @pytest.mark.parametrize("reads, bias, asks", [(-7.3, -7.1, True), (-7.6, -7.3, False), (-7.6, -6.9, True)])
    def test_what_it_reads_is_what_the_calibration_makes_of_it(
            self, window: MainWindow, tester: _Deaf, asked: List[str], reads: float, bias: float, asks: bool) -> None:
        """A tester whose own reading of the grid is 0.3 V too deep."""
        if reads == -7.6:
            window.calibration = _make_cal(CHANNEL_UG1, read_offset=0.3)
        self._seen(window, **{**self.LEFT_ON, "ug1": encode_ug1(reads)})
        _by_the_calibration(window, CHANNEL_UG1, bias)
        assert bool(asked) is asks


# ── one way of heating at a time ───────────────────────────────────────


class TestTheButtonsOfTheHeater:
    """"Set" beside the field that is not in force: 0 of an EL84's current put
    its heater out, 12.6 V left in the field of the voltage went to a PCC84 on
    0.3 A. Opening the port lit both."""

    @staticmethod
    def _offered(window: MainWindow) -> Tuple[bool, bool]:
        return window.manual_tab.uh_btn.isEnabled(), window.manual_tab.ih_btn.isEnabled()

    @pytest.mark.parametrize("tube, offered", [("EL84", (True, False)), ("PCC84", (False, True))])
    def test_the_one_in_force_alone(self, window: MainWindow, tester: _Deaf, tube: str,
                                    offered: Tuple[bool, bool]) -> None:
        window.lamp_combo.setCurrentText(tube)
        window.manual_tab._load_from_lamp()
        assert self._offered(window) == offered
        window._on_reset_all_clicked()
        assert self._offered(window) == (False, False)
        window._on_connected("COM7")
        assert self._offered(window) == offered

    def test_it_follows_the_switch_beside_them(self, window: MainWindow, tester: _Deaf) -> None:
        window.manual_tab.heater_ih_radio.click()
        assert self._offered(window) == (False, True)
        window._on_reset_all_clicked()
        window.manual_tab.heater_uh_radio.click()
        assert self._offered(window) == (False, False)
        window._on_connected("COM7")
        assert self._offered(window) == (True, False)


# ── a record put back into the fields ──────────────────────────────────


class TestARecordLoadedFromTheHistory:
    """Only its figures came over: the way of heating stayed that of the tube
    before - 250/250 V on an EL84 at 1.34 V of its heater - and nobody said
    whose they were."""

    @staticmethod
    def _load(window: MainWindow, card: LampConfig) -> None:
        """From the menu of the history."""
        window.health_tab._send_to_manual(dict(tube_type=card.tube_type, conditions=dict(
            ua=card.ua, ug1=card.ug1, ug2=card.ug2, uh=card.uh, ih=0.0 if card.uh > 0 else card.ih,
            an=card.measuring_anode)))

    @pytest.mark.parametrize("before, loaded", [("PCC84", "EL84"), ("EL84", "PCC84")])
    def test_brings_how_it_is_heated_and_says_whose_it_is(
            self, window: MainWindow, tester: _Deaf, told: List[tuple], before: str, loaded: str) -> None:
        window.lamp_combo.setCurrentText(before)
        window.manual_tab._load_from_lamp()
        card = find_lamp(window.lamps, loaded)
        self._load(window, card)
        tab = window.manual_tab
        assert (tab.ua_spin.value(), tab.ug2_spin.value()) == (card.ua, card.ug2)
        assert tab.heater_ih_radio.isChecked() is (card.uh <= 0)
        # the other tube is the user's to choose; he is told
        assert window.lamp_combo.currentText() == before
        assert [kind for kind, _text in told] == ["warning"]
        assert loaded in told[0][1] and before in told[0][1]

    def test_of_the_tube_that_is_chosen_there_is_nothing_to_say(
            self, window: MainWindow, tester: _Deaf, told: List[tuple]) -> None:
        self._load(window, find_lamp(window.lamps, "EL84"))
        assert told == []

    @pytest.mark.parametrize("before, loaded, heated_by", [
        ("PCC84", "EL84", PARAM_UH), ("EL84", "PCC84", PARAM_IH)])
    def test_and_applied_heats_the_tube_its_own_way(
            self, window: MainWindow, tester: _Deaf, told: List[tuple], before: str, loaded: str,
            heated_by: str) -> None:
        window.lamp_combo.setCurrentText(before)
        window.manual_tab._load_from_lamp()
        window.lamp_combo.setCurrentText(loaded)
        self._load(window, find_lamp(window.lamps, loaded))
        # (warm already, or it asks)
        tester.sets.update({PARAM_UH: encode_uh(6.3)} if heated_by == PARAM_UH else {PARAM_IH: encode_ih(0.3)})
        window.manual_tab.apply_all_btn.click()
        assert {name for name in (PARAM_UH, PARAM_IH) if tester.sets.get(name)} == {heated_by}
