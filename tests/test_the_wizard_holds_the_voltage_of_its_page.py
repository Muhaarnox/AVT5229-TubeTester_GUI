"""An output is live on the page of the calibration wizard that measures it,
and what stands on it is what the page says.

The wizard was driven by its tests through the methods of its pages, and a
person drives it by the keyboard, "Back" and the cross. So it was found to

* take Enter in any field for "Next": the reading of the meter typed at 50 V
  put 250 V on the leads still in the user's hands;
* leave the voltage of the page before under the one come back to: 250 V on a
  page that says 50, and on the one that asks to connect the meter;
* believe its own commands: the tester drops one with a spoiled byte without
  a word, and 250 V stood under "UA = 0 V";
* go on after it was closed: Escape in the middle of the stitch reset the
  outputs, and the stitch then put 129 V back on them;
* call an output off that was live: for one digit lost in an answer, or a
  voltage changed at the tester;
* put a voltage back on a short: the stitch went on with its next step over
  the trip of the one before, 197 V with no protection left to trip;
* end with a wrong calibration and no word of it: a reading of 42 V kept for
  a point set to 45, the voltage of the low point measured for the high one,
  a grid measured on its way, one wild reading in the mean, 8.2 typed for
  8.2 kOhm, 10 kOhm left in the field by whoever has connected 8.2.

The tester here does to the wizard what the real one does (``_Tester``), and
takes its time where that matters (``_SlowTester``).
"""

from __future__ import annotations

import importlib
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import pytest
from PySide6.QtCore import Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QLabel,
    QMessageBox,
    QPushButton,
    QWizard,
)
from serial import SerialException

import app.calibration_wizard as wizard_module
from app import calibration_load, calibration_pages, calibration_wire
from app.calibration_tab import _CHANNEL_ROWS, CalibrationTab
from app.calibration_wizard import _VOLTAGE_HIGH, _VOLTAGE_LOW, CalibrationWizard
from app.calibration_measure_pages import CurrentMeasurePage, MeasurePage
from app.calibration_pages import OutputPage
from app.calibration_stitch_page import RangeStitchPage
from app.ui_theme import STYLE_WARNING_BOLD
from i18n_setup import available_locales, t, translator_for
from lm19.app_config import AppConfig
from lm19.calibration import (
    CAL_READ,
    CHANNEL_IA_HIGH,
    CHANNEL_IA_LOW,
    IA_RANGE_CHANNELS,
    STILL_JUDGED_BY,
    STILL_WILD_SHARE,
    CalibrationData,
    fit_within_bounds,
    stitch_voltages,
)
from lm19.constants import IA_RANGE_200MA
from lm19.label_formats import NO_VALUE, WARNING_MARK, as_set, warned
from lm19.protocol import (
    ERR_FLAGS,
    BadReply,
    decode_ih,
    decode_ug1,
    decode_uh,
    encode_ug1,
)
from lm19.safe_reset import (
    COMMAND_TRIES,
    HEATER_OUTPUTS,
    HV_OUTPUTS,
    ResetOutcome,
)
from tests._fake_device import IaRangeHysteresis
from tests._ui_probe import interactive_children, tooltip_complaints

NEXT = QWizard.WizardButton.NextButton
BACK = QWizard.WizardButton.BackButton
CANCEL = QWizard.WizardButton.CancelButton
FINISH = QWizard.WizardButton.FinishButton

#: every channel a wizard is opened for, by the table it is opened from
CHANNELS = tuple(channel for channel, kind in _CHANNEL_ROWS
                 if kind == CAL_READ)
CURRENTS = tuple(channel for channel in CHANNELS
                 if channel in IA_RANGE_CHANNELS or channel == "ig2")
VOLTAGES = tuple(channel for channel in CHANNELS if channel not in CURRENTS)
R_OHM, R_W = 8_400.0, 25.0
#: the voltages the stitch puts on this resistor, one after another
WAY_OF_THE_STITCH = [*stitch_voltages(R_OHM)[0], *stitch_voltages(R_OHM)[2]]
SAMPLES = 3
#: how many readings a measurement of an output at rest takes
JUDGED = max(SAMPLES, STILL_JUDGED_BY)
LOCKED = encode_ug1(24.0)
SAFE = {"Ua": 0, "Ug2": 0, "Ug1": LOCKED, "Uh": 0, "Ih": 0}
OUTPUTS = HV_OUTPUTS + HEATER_OUTPUTS
OVER_IA = ERR_FLAGS[1][0]
#: how far off the grid comes back when it is asked for (bench: 0.03 V)
GRID_ANSWERS_OFF = 3
#: the ways out of a wizard that measures
WAYS = ("by Escape", "by the cross", "by Cancel")
ENTER = (Qt.Key.Key_Return, Qt.Key.Key_Enter)
#: the modules the wizard is made of
WIZARD = [importlib.import_module(f"app.{path.stem}")
          for path in sorted(Path(wizard_module.__file__).parent.glob("calibration_*.py"))
          if path.stem != "calibration_tab"]


def _speak(monkeypatch: pytest.MonkeyPatch, translated: Callable[..., str]) -> None:
    """The texts of every page by this translator."""
    for module in WIZARD:
        if hasattr(module, "t"):
            monkeypatch.setattr(module, "t", translated)


def _spoiled(what: str) -> BadReply:
    """An answer the protocol makes nothing of."""
    return BadReply(what, "Ua=2")


class _Tester(IaRangeHysteresis):
    """A resistor in the socket and every reading exact; what it was told,
    in order.

    As the real one it acknowledges nothing: a command it ``loses`` is gone
    without a word, and ``trip`` is what its protection does by itself: the
    ``error`` stands in its register until somebody turns the knob, and a
    voltage put on over it stays, for the anode trips no second time. Nor
    have its answers a checksum: one about a setpoint may come ``garbled``,
    a measured one ``misread``. It
    ``gives`` a share of what it was told: none, when its source is dead.
    ``on_read`` is called before each measured value, and the measured ones
    are ``off`` by so many units of the wire.
    """

    def __init__(self) -> None:
        self.ohm = R_OHM
        self.holds: Dict[str, int] = dict(SAFE)
        self.told: List[Tuple[str, int]] = []
        self.loses: Callable[[str], bool] = lambda _name: False
        self.garbled: Callable[[str, int], int] = lambda _name, answer: answer
        self.misread: Callable[[str, int], int] = lambda _name, value: value
        self.error = 0
        self.refuses = False
        self.silent = False
        self.trouble: type = TimeoutError
        self.gives = 1.0
        self.off = 0
        self.on_read: Optional[Callable[[], None]] = None

    def is_open(self) -> bool:
        return True

    def set_param(self, name: str, value: int) -> None:
        if self.refuses:
            raise OSError("pulled cable")
        self.told.append((name, value))
        if not self.loses(name):
            self.holds[name] = value
        # the firmware decides the range at every frame, read or not
        self.ia_range_for(self._ma("Ua"))

    def trip(self) -> None:
        self.holds.update(Ua=0, Ug2=0)
        self.error = OVER_IA

    def turn_the_knob(self) -> None:
        self.error = 0

    def _stands(self, name: str) -> float:
        """What is on an output, in the units of the wire."""
        return self.holds[name] * self.gives

    def _ma(self, source: str) -> float:
        return self._stands(source) / self.ohm * 1000.0

    def _answer(self, real: bool) -> None:
        if real and self.on_read is not None:
            self.on_read()
        if self.silent:
            raise self.trouble("no answer")

    def ask_setpoint(self, name: str) -> int:
        self._answer(False)
        return self.garbled(name, self.error if name == "Er" else (
            self.holds[name] + (GRID_ANSWERS_OFF if name == "Ug1" else 0)))

    def get_param(self, name: str, real: bool = False) -> int:
        assert real, "a setpoint is asked for with ask_setpoint"
        self._answer(True)
        return self.misread(name, self.off + int(round(
            self._ma("Ug2") * 100.0 if name == "Ig2"
            else self._stands(name))))

    def get_ia_real(self) -> Tuple[int, int]:
        self._answer(True)
        current = self._ma("Ua")
        return (self.misread("Ia", self.off + int(round(current * 100.0))),
                self.ia_range_for(current))

    def new(self) -> List[Tuple[str, int]]:
        """What it was told since it was last asked."""
        told, self.told = self.told, []
        return told


class _SlowTester(_Tester):
    """... whose outputs take their time, as they do on the bench: the anode
    and the screen go 560 V in a second, the grid let go from its lock
    discharges (tau 2.7 s, to 4.5 V beyond zero), and the firmware moves a
    heater by 1/255 of its range in a frame of 0.1 s."""

    UNITS_A_SECOND = {"Ua": 560.0, "Ug2": 560.0, "Ug1": 10_000.0,
                      "Uh": 6.0, "Ih": 10.0}
    GRID_RAIL, GRID_TAU_S = -450.0, 2.7

    def __init__(self) -> None:
        self.now = 0.0
        self.left: Dict[str, Tuple[float, float]] = {}
        super().__init__()

    def wait(self, seconds: float) -> None:
        self.now += seconds
        self.ia_range_for(self._ma("Ua"))

    def set_param(self, name: str, value: int) -> None:
        self.left[name] = (self._stands(name), self.now)
        super().set_param(name, value)

    def _stands(self, name: str) -> float:
        target = float(self.holds[name])
        start, since = self.left.get(name, (target, 0.0))
        passed = self.now - since
        if name == "Ug1" and target < start:
            return max(target, self.GRID_RAIL + (start - self.GRID_RAIL)
                       * math.exp(-passed / self.GRID_TAU_S))
        gone = self.UNITS_A_SECOND[name] * passed
        return (min(target, start + gone) if target > start
                else max(target, start - gone))


@pytest.fixture
def told(monkeypatch: pytest.MonkeyPatch) -> List[str]:
    """The texts of the dialogs; and nobody waits."""
    texts: List[str] = []
    monkeypatch.setattr(
        QMessageBox, "warning",
        lambda _parent, _title, text, *_more: texts.append(text))
    monkeypatch.setattr(calibration_pages.time, "sleep", lambda _s: None)
    return texts


def _meter(channel: str, tester: _Tester) -> float:
    """What a perfect meter shows on an output."""
    raw = tester._stands(channel.capitalize())
    if channel == "ug1":
        return abs(decode_ug1(raw))
    return {"uh": decode_uh, "ih": decode_ih}.get(channel, float)(raw)


class _Desk:
    """A wizard on the screen, used by its buttons and keys."""

    def __init__(self, channel: str,
                 calibration: Optional[CalibrationData] = None,
                 tester: Optional[_Tester] = None, interval_ms: int = 0,
                 resistor_ohm: float = R_OHM, resistor_w: float = R_W,
                 **more: Any) -> None:
        self.tester = tester or _Tester()
        self.outcomes: List[ResetOutcome] = []
        self.calibration = calibration or CalibrationData()
        self.wizard = CalibrationWizard(
            self.tester, self.calibration, channel,
            cal_samples=SAMPLES, cal_interval_ms=interval_ms,
            resistor_ohm=resistor_ohm, resistor_w=resistor_w,
            on_reset_outcome=self.outcomes.append, **{"write_guard": lambda: True, **more})
        self.wizard.show()
        self.wizard.activateWindow()
        assert QTest.qWaitForWindowActive(self.wizard)

    @property
    def page(self) -> Any:
        return self.wizard.currentPage()

    @property
    def at(self) -> int:
        """Which page is on the screen; -1 once the wizard is closed."""
        current = self.wizard.currentId()
        return self.wizard.pageIds().index(current) if current >= 0 else -1

    @property
    def last(self) -> int:
        return len(self.wizard.pageIds()) - 1

    def press(self, which: QWizard.WizardButton) -> None:
        button = self.wizard.button(which)
        assert button.isEnabled(), f"{which} cannot be pressed"
        button.click()
        QApplication.processEvents()

    def key(self, widget: Any, key: Qt.Key = Qt.Key.Key_Return) -> None:
        widget.setFocus()
        assert widget.hasFocus(), widget
        QTest.keyClick(widget, key)
        QApplication.processEvents()

    def type(self, field: QAbstractSpinBox, text: str) -> None:
        field.setFocus()
        field.selectAll()
        QTest.keyClicks(field, text)

    def set(self, volts: str) -> None:
        """A voltage of one's own for the load."""
        self.type(self.page.src_spin, volts)
        self.key(self.page.src_spin)

    def take_the_point(self) -> None:
        """Measure, and write down what the meter shows."""
        page = self.page
        page.measure_btn.click()
        assert page.dev_stats, page.dev_label.text()
        if page.meter_spin.isEnabled():
            output = (page.source_ch if isinstance(page, CurrentMeasurePage)
                      else page.channel)
            page.meter_spin.setValue(_meter(output, self.tester))

    def do_the_page(self) -> None:
        """What the page asks for: now "Next" goes on from it."""
        if isinstance(self.page, MeasurePage):
            self.take_the_point()
        elif isinstance(self.page, RangeStitchPage):
            self.page.run_btn.click()

    def close(self, way: str) -> None:
        if way == "by Escape":
            QTest.keyClick(self.wizard, Qt.Key.Key_Escape)
        elif way == "by the cross":
            self.wizard.close()
        else:
            self.wizard.button(CANCEL).click()

    def go(self, page: int) -> None:
        """Forward to a page, with the points taken on the way."""
        while self.at < page:
            self.do_the_page()
            before = self.at
            self.press(NEXT)
            assert self.at == before + 1, (before, self.at)


@pytest.fixture
def desk(qapp: QApplication, told: List[str]) -> Iterator[Callable[..., _Desk]]:
    made: List[_Desk] = []

    def build(channel: str, **more: Any) -> _Desk:
        made.append(_Desk(channel, **more))
        return made[-1]

    yield build
    for one in made:
        one.tester.on_read = None
        one.tester.refuses = one.tester.silent = False
        one.tester.loses = lambda _name: False
        one.tester.garbled = lambda _name, answer: answer
        one.tester.turn_the_knob()
        one.wizard.done(0)


@pytest.fixture
def on_its_own(desk: Callable[..., _Desk]) -> _Desk:
    """The low point with the tester's calibrated Ua for a reference."""
    calibration = CalibrationData()
    calibration.set_channel("ua", CAL_READ, 1.0, 0.0)
    one = desk(CHANNEL_IA_LOW, calibration=calibration)
    one.go(1)
    assert not one.page.meter_spin.isEnabled()
    return one


def _wanted(desk: _Desk) -> Dict[str, int]:
    """What the outputs are to hold on the page that is on the screen."""
    page, channel = desk.page, desk.wizard.channel
    if isinstance(page, RangeStitchPage):
        # (its voltages are its own, and the grid is opened with them)
        return {**SAFE, "Ug1": desk.tester.holds["Ug1"]}
    if not isinstance(page, OutputPage):
        return SAFE
    if isinstance(page, CurrentMeasurePage):
        source = "Ug2" if channel == "ig2" else "Ua"
        return {**SAFE, source: int(page.src_spin.value()), "Ug1": 0}
    target = (_VOLTAGE_LOW if desk.at == 1 else _VOLTAGE_HIGH)[channel]
    return {**SAFE, calibration_wire.DECODE[channel][0]:
            calibration_wire.ENCODE[channel](target)}


def _warns(label: QLabel) -> bool:
    return label.styleSheet() == STYLE_WARNING_BOLD


def _live(tester: _Tester) -> Tuple[str, ...]:
    """The outputs that are not at rest, in the order of a reset."""
    return tuple(name for name in OUTPUTS if tester.holds[name] != SAFE[name])


def _page_is_about(channel: str) -> str:
    """The output whose voltage is the one of the point (not the other
    channel of the heater, which the page takes off, nor the grid)."""
    return {CHANNEL_IA_LOW: "UA", CHANNEL_IA_HIGH: "UA",
            "ig2": "UG2"}.get(channel, channel.upper())


def _advice(one: _Desk) -> str:
    """How to go on from a page whose voltage is not there."""
    if isinstance(one.page, RangeStitchPage):
        return t("cal.Wiz_stitch_again")
    return (t("cal.Wiz_apply_again", apply=t("cal.Wiz_apply_voltage"))
            if isinstance(one.page, CurrentMeasurePage)
            else t("cal.Wiz_go_back_and_on"))


def _tripped(one: _Desk, what_happened: str) -> List[str]:
    """What a page says after a trip."""
    return [what_happened, one.wizard.at_rest(), t("cal.Wiz_clear_the_error"),
            _advice(one)]


#: what the register holds after ``_Tester.trip``, in words
def _over_ia() -> str:
    return t(ERR_FLAGS[1][2])


class TestWhichPageHoldsTheVoltage:

    @pytest.mark.parametrize("channel", CHANNELS)
    def test_forward_and_back_through_every_page(
            self, desk: Callable[..., _Desk], channel: str) -> None:
        """What the page on the screen says is what stands on the outputs,
        whichever way it was entered; the pages that ask for hands on the
        leads, and the result, find them reset."""
        one = desk(channel)
        for page in range(one.last + 1):
            one.go(page)
            assert one.tester.holds == _wanted(one), ("forward", page)
        for page in range(one.last - 1, -1, -1):
            one.press(BACK)
            assert one.at == page
            assert one.tester.holds == _wanted(one), ("back", page)
            if isinstance(one.page, MeasurePage):
                assert one.page._poll_timer.isActive()
        one.go(one.last)
        assert one.tester.holds == SAFE
        one.press(FINISH)
        assert one.tester.holds == SAFE

    @pytest.mark.parametrize("channel, low, high", (
        ("ua", "UA = 50 V", "UA = 250 V"), ("ug2", "UG2 = 50 V", "UG2 = 250 V"),
        ("ug1", "UG1 = \u22122 V", "UG1 = \u221220 V"),
        ("uh", "UH = 3 V", "UH = 12 V"), ("ih", "IH = 0.5 A", "IH = 2 A")))
    def test_the_page_of_a_voltage_names_what_stands(
            self, desk: Callable[..., _Desk], channel: str, low: str,
            high: str) -> None:
        one = desk(channel)
        for page, stands in ((1, low), (2, high)):
            one.go(page)
            assert one.page.info_label.text().endswith(stands)
            assert one.page.info_label.styleSheet() == ""

    def test_opened_it_commands_nothing(
            self, desk: Callable[..., _Desk]) -> None:
        """(The tab has reset the outputs before it.)"""
        assert desk(CHANNEL_IA_LOW).tester.new() == []

    def test_a_page_left_for_the_preparation_is_set_again(
            self, desk: Callable[..., _Desk]) -> None:
        one = desk("ua")
        one.go(1)
        one.press(BACK)
        assert one.tester.new() == [("Ua", 50), ("Ua", 0)]
        one.press(NEXT)
        assert one.tester.new() == [("Ua", 50)]

    def test_the_other_heater_channel_is_off_on_the_way_back_too(
            self, desk: Callable[..., _Desk]) -> None:
        one = desk("uh")
        one.go(2)
        one.tester.new()
        one.press(BACK)
        assert one.tester.new() == [("Ih", 0), ("Uh", 30)]

    def test_the_grid_rests_at_the_bias_the_program_resets_to(
            self, desk: Callable[..., _Desk]) -> None:
        one = desk(CHANNEL_IA_LOW, cutoff_bias_v=-18.0)
        assert "UG1 = \u221218 V" in one.page.outputs_note.text()
        one.go(1)
        one.press(BACK)
        assert one.tester.holds["Ug1"] == encode_ug1(18.0)


class TestTheTesterHasTheLastWord:
    """It acknowledges nothing: a command with a spoiled byte is dropped
    without a word."""

    @staticmethod
    def _is_honest(one: _Desk) -> bool:
        """A point that can be measured has its voltage. On any other page,
        and on a point that is closed, the outputs are at rest, and the page
        names those that are not."""
        page, live = one.page, _live(one.tester)
        if isinstance(page, RangeStitchPage):
            return _warns(page.status_label) or "Ua" not in live
        point = isinstance(page, MeasurePage)
        if point and page.isComplete():
            return one.tester.holds == _wanted(one)
        if not live:
            return True
        label = page.info_label if point else page.outputs_note
        named = one.outcomes[-1].failed
        return (set(live) <= set(named) and _warns(label)
                and t("cal.Wiz_reset_failed",
                      channels=", ".join(named).upper()) in label.text())

    def _walk(self, one: _Desk, heals: bool) -> None:
        """To the last page and back, as far as the pages let: without a
        stop where every loss ``heals``."""
        for _ in range(4 * one.last):
            assert self._is_honest(one), one.at
            if one.at == one.last:
                break
            if isinstance(one.page, RangeStitchPage):
                one.page.run_btn.click()
                assert self._is_honest(one), "after the stitch"
                assert one.page.result() or not heals
                one.page.skip_cb.setChecked(one.page.result() is None)
            elif one.page.isComplete():
                one.do_the_page()
            else:
                assert not heals
            # (a closed point: what it advises is to go back and on again)
            one.press(NEXT if one.wizard.button(NEXT).isEnabled() else BACK)
        assert one.at == one.last
        while one.at > 0:
            one.press(BACK)
            assert self._is_honest(one), ("back", one.at)

    # the whole page walked once for every command it sends
    @pytest.mark.timeout(30)
    @pytest.mark.parametrize("times", (1, COMMAND_TRIES))
    @pytest.mark.parametrize("channel", CHANNELS)
    def test_whichever_command_is_lost(
            self, desk: Callable[..., _Desk], told: List[str], channel: str,
            times: int) -> None:
        """250 V stood on the leads under "UA = 0 V". One lost copy is sent
        again and nobody hears of it; of one lost for good the page tells."""
        number, commands = 0, 1
        while number < commands:
            one, heard = desk(channel), [0]

            def loses(_name: str, gone: range = range(number, number + times),
                      heard: List[int] = heard) -> bool:
                heard[0] += 1
                return heard[0] - 1 in gone

            one.tester.loses = loses
            told.clear()
            self._walk(one, heals=times == 1)
            assert bool(told) <= (times > 1), told
            number, commands = number + 1, heard[0]
        assert commands >= 6

    @pytest.mark.parametrize("first", range(3))
    @pytest.mark.parametrize("spoiled", ("a digit lost", "no answer"))
    @pytest.mark.parametrize("channel", CHANNELS)
    def test_whichever_answer_is_spoiled(
            self, desk: Callable[..., _Desk], told: List[str], channel: str,
            spoiled: str, first: int) -> None:
        """"The voltage is off" was said of 290 V, for a digit lost in one
        answer. Every third is spoiled, never two running: nobody hears of
        it, and the tester is given the voltages it is given without that
        (and sent to rest once more where it had seemed not to be)."""
        clean, one, count = desk(channel), desk(channel), [first]

        def garbled(_name: str, answer: int) -> int:
            count[0] += 1
            if count[0] % 3:
                return answer
            if spoiled == "no answer":
                raise ValueError("Invalid response: ''")
            return int(str(answer)[1:] or 8)

        one.tester.garbled = garbled
        for each in (clean, one):
            self._walk(each, heals=True)
        put, wanted = ([(name, value) for name, value in each.tester.told
                        if value != SAFE[name]] for each in (one, clean))
        assert put == wanted and told == []
        assert count[0] >= 20

    @pytest.mark.parametrize("channel", CHANNELS)
    def test_a_silent_one_is_told_and_not_waited_for_again(
            self, desk: Callable[..., _Desk], channel: str) -> None:
        """Every question to it holds the window for a second and more: one
        that has not answered twice gets the commands of the reset, and the
        page names every output nobody has spoken for."""
        one = desk(channel)
        one.go(1)
        one.take_the_point()
        asked: List[str] = []

        def garbled(name: str, _answer: int) -> int:
            asked.append(name)
            raise ValueError("Invalid response: ''")

        one.tester.garbled = garbled
        one.tester.new()
        one.press(NEXT)
        assert asked == ["Er", "Er"]
        assert {name: value for name, value in one.tester.new()} == {
            name: SAFE[name] for name in one.outcomes[-1].failed}
        assert one.tester.holds == SAFE
        named = [calibration_wire.DECODE[ch][0] for ch
                 in wizard_module.outputs_driven_for(channel)]
        assert set(one.outcomes[-1].failed) == set(named)
        assert one.page.info_label.text().splitlines() == [
            t("cal.Wiz_error_setting", error=t("cal.Wiz_no_answer"),
              channel=_page_is_about(channel)),
            t("cal.Wiz_reset_failed",
              channels=", ".join(one.outcomes[-1].failed).upper()),
            _advice(one)]

    @pytest.mark.parametrize("channel", CHANNELS)
    def test_answers_that_go_on_saying_otherwise_are_believed(
            self, desk: Callable[..., _Desk], channel: str) -> None:
        """Nobody can say then what stands there: the outputs go to rest, and
        the page names the one that is not seen there."""
        one = desk(channel)
        one.go(1)
        source = _live(one.tester)[0]
        one.tester.garbled = lambda name, answer: (
            answer + 70 if name == source else answer)
        one.page._poll_live()
        assert one.tester.holds == SAFE
        assert one.outcomes[-1].failed == (source,)
        assert not one.page.isComplete()
        assert one.page.info_label.text().splitlines() == [
            t("cal.Wiz_voltage_gone", channel=source.upper()),
            t("cal.Wiz_reset_failed", channels=source.upper()), _advice(one)]

    def test_no_command_goes_past_the_question(self) -> None:
        """Every one of the wizard goes through ``bring`` or a confirmed
        reset: a new page that tells the tester something asks it too."""
        source = "".join(Path(module.__file__).read_text(encoding="utf-8") for module in WIZARD)
        assert ".set_param(" not in source
        assert source.count("zero_outputs(") == source.count(
            "confirm=not silent") == 1

    @pytest.mark.parametrize("way", WAYS)
    def test_closing_it_too(self, desk: Callable[..., _Desk],
                            told: List[str], way: str) -> None:
        one = desk("ua")
        one.go(2)
        one.tester.loses = lambda name: name == "Ua"
        one.close(way)
        assert one.tester.holds["Ua"] == 250
        assert one.outcomes[-1] == ResetOutcome(failed=("Ua",))
        assert told == [t("cal.Wiz_reset_failed", channels="UA")]

    @pytest.mark.parametrize("channel", ("ua", CHANNEL_IA_HIGH))
    @pytest.mark.parametrize("trouble", ("refuses", "silent"))
    def test_a_reset_nobody_confirms_stays_on_the_page(
            self, desk: Callable[..., _Desk], told: List[str], channel: str,
            trouble: str) -> None:
        """A dialog is gone with a click, and the page behind it said that
        the outputs were at rest: hands go on the leads there."""
        one = desk(channel)
        at_rest = one.page.outputs_note.text()
        one.go(1)
        setattr(one.tester, trouble, True)
        one.press(BACK)
        names = ("Ua",) if channel == "ua" else ("Ug1", "Ua")
        words = t("cal.Wiz_reset_failed", channels=", ".join(names).upper())
        assert one.page.outputs_note.text() == words
        assert _warns(one.page.outputs_note)
        assert one.outcomes[-1] == ResetOutcome(failed=names)
        assert told == [words]
        # ... until a reset gets through
        setattr(one.tester, trouble, False)
        one.press(NEXT)
        one.press(BACK)
        assert one.page.outputs_note.text() == at_rest
        assert not _warns(one.page.outputs_note)
        assert one.outcomes[-1] == ResetOutcome(zeroed=names)

    def test_the_page_says_it_before_the_dialog_stands_over_it(
            self, desk: Callable[..., _Desk],
            monkeypatch: pytest.MonkeyPatch) -> None:
        """It said 0 V there, under a dialog that said otherwise."""
        one = desk("ua")
        one.go(1)
        behind: List[str] = []
        monkeypatch.setattr(
            QMessageBox, "warning",
            lambda *_said: behind.append(one.page.outputs_note.text()))
        one.tester.loses = lambda name: name == "Ua"
        one.press(BACK)
        assert behind == [t("cal.Wiz_reset_failed", channels="UA")]

    @pytest.mark.parametrize("channel, volts", (
        ("ua", 250), (CHANNEL_IA_LOW, 109)))
    def test_the_result_says_it_too(
            self, desk: Callable[..., _Desk], channel: str,
            volts: int) -> None:
        one = desk(channel)
        one.go(2)
        one.take_the_point()
        one.tester.loses = lambda name: name == "Ua"
        one.press(NEXT)
        assert one.at == 3 and one.tester.holds["Ua"] == volts
        assert one.page.outputs_note.text() == t(
            "cal.Wiz_reset_failed", channels="UA")
        assert one.page.outputs_note.isVisibleTo(one.page)
        one.tester.loses = lambda _name: False
        one.press(BACK)
        one.press(NEXT)
        # (hands go on the leads now: what stands on them is said here too)
        assert one.page.outputs_note.text() == one.wizard.at_rest()


class TestAVoltageThatWentByItself:
    """It was taken off, and the page went on saying "Set: UG2 = 290 V"; a
    point measured then was a calibration of zero. Or it was changed at the
    tester: the page said that it was gone, and 290 V stood there. What is
    not as it was put goes to rest."""

    #: what becomes of the outputs of a page, and what the page then names
    CHANGES = (
        ("ua", {"Ua": 0}, "UA"), ("ua", {"Ua": 290}, "UA"),
        ("ug2", {"Ug2": 0}, "UG2"), ("ug2", {"Ug2": 290}, "UG2"),
        ("ug1", {"Ug1": LOCKED}, "UG1"), ("ug1", {"Ug1": 0}, "UG1"),
        ("uh", {"Uh": 0}, "UH"), ("uh", {"Ih": 90}, "IH"),
        ("ih", {"Ih": 0}, "IH"), ("ih", {"Uh": 63}, "UH"),
        (CHANNEL_IA_LOW, {"Ua": 0}, "UA"), (CHANNEL_IA_LOW, {"Ua": 290}, "UA"),
        (CHANNEL_IA_HIGH, {"Ug1": LOCKED}, "UG1"),
        (CHANNEL_IA_HIGH, {"Ua": 290}, "UA"),
        ("ig2", {"Ug2": 0}, "UG2"), ("ig2", {"Ug2": 290}, "UG2"))

    @pytest.fixture(autouse=True)
    def _and_no_dialog(self, told: List[str]) -> Iterator[None]:
        """(The page is under one's eyes, and says it all.)"""
        yield
        assert told == []

    @staticmethod
    def _is_told(one: _Desk, name: str) -> None:
        page = one.page
        assert page.info_label.text().splitlines() == [
            t("cal.Wiz_voltage_gone", channel=name), one.wizard.at_rest(),
            _advice(one)]
        assert one.tester.holds == SAFE and one.outcomes[-1].complete
        assert _warns(page.info_label) and not page.dev_stats
        assert not page.measure_btn.isEnabled()
        assert not one.wizard.button(NEXT).isEnabled()
        one.press(BACK)
        one.press(NEXT)
        assert page.isComplete() and one.tester.holds == _wanted(one)

    def test_every_channel_is_there(self) -> None:
        assert {channel for channel, *_ in self.CHANGES} == set(CHANNELS)

    @pytest.mark.parametrize("channel, change, name", CHANGES)
    def test_is_seen_by_the_next_look(
            self, desk: Callable[..., _Desk], channel: str,
            change: Dict[str, int], name: str) -> None:
        one = desk(channel)
        one.go(1)
        one.page._poll_live()
        assert one.page.isComplete()
        one.tester.holds.update(change)
        one.page._poll_live()
        # (said once, and the outputs are reset once)
        one.tester.new()
        one.page._poll_live()
        assert one.tester.new() == []
        self._is_told(one, name)

    @pytest.mark.parametrize("channel, change, name", CHANGES)
    def test_spoils_the_measurement_it_goes_in(
            self, desk: Callable[..., _Desk], channel: str,
            change: Dict[str, int], name: str) -> None:
        """(The reading of a dead output stands as still as any.)"""
        one = desk(channel)
        one.go(1)
        one.tester.on_read = lambda: one.tester.holds.update(change)
        one.page.measure_btn.click()
        one.tester.on_read = None
        assert one.page.dev_label.text() == ""
        self._is_told(one, name)

    @pytest.mark.parametrize("channel, change, name", CHANGES)
    def test_is_seen_at_the_last_reading_too(
            self, desk: Callable[..., _Desk], channel: str,
            change: Dict[str, int], name: str) -> None:
        """(Between two of the looks that are taken every second.)"""
        one, count = desk(channel), [0]
        one.go(1)

        def read() -> None:
            count[0] += 1
            if count[0] == 11:
                one.tester.holds.update(change)

        one.tester.on_read = read
        one.page.n_spin.setValue(11)
        one.page.measure_btn.click()
        one.tester.on_read = None
        self._is_told(one, name)

    @pytest.mark.parametrize("interval_ms, seen_at", (
        (200, 45), (100, 50), (1_000, 43), (0, 45)))
    def test_is_seen_within_a_second_of_a_long_one(
            self, desk: Callable[..., _Desk], interval_ms: int,
            seen_at: int) -> None:
        """A hundred readings, and nobody asked before the last."""
        one = desk("ua", interval_ms=interval_ms)
        one.go(1)
        count = [0]

        def read() -> None:
            count[0] += 1
            if count[0] == 43:
                one.tester.holds["Ua"] = 290

        one.tester.on_read = read
        one.page.n_spin.setValue(100)
        one.page.measure_btn.click()
        one.tester.on_read = None
        assert count[0] == seen_at
        self._is_told(one, "UA")

    def test_one_whose_error_cannot_be_read(
            self, desk: Callable[..., _Desk]) -> None:
        """(A tester that has just answered, and falls silent.)"""
        one = desk("ua")
        one.go(1)

        def garbled(name: str, answer: int) -> int:
            if name == "Er":
                raise ValueError("Invalid response: ''")
            return answer

        one.tester.garbled = garbled
        one.tester.holds["Ua"] = 0
        one.page._poll_live()
        one.tester.garbled = lambda _name, answer: answer
        self._is_told(one, "UA")

    def test_one_that_cannot_be_reset_is_named(
            self, desk: Callable[..., _Desk]) -> None:
        one = desk(CHANNEL_IA_LOW)
        one.go(1)
        one.tester.holds["Ua"] = 290
        one.tester.loses = lambda name: name == "Ua"
        one.page._poll_live()
        assert one.page.info_label.text().splitlines() == [
            t("cal.Wiz_voltage_gone", channel="UA"),
            t("cal.Wiz_reset_failed", channels="UA"), _advice(one)]
        assert one.outcomes[-1] == ResetOutcome(zeroed=("Ug1",),
                                                failed=("Ua",))

    @pytest.mark.parametrize("channel", CHANNELS)
    def test_a_tester_that_is_silent_has_not_said_so(
            self, desk: Callable[..., _Desk], channel: str) -> None:
        """What was put there stands, for all one knows, and nothing is to
        be commanded through a line that is gone."""
        one = desk(channel)
        one.go(1)
        before = one.page.info_label.text()
        one.tester.new()
        one.tester.silent = True
        one.page._poll_live()
        one.page.measure_btn.click()
        one.tester.silent = False
        assert one.tester.new() == [] and one.page.isComplete()
        assert one.page.info_label.text() == before
        assert one.wizard.button(NEXT).isEnabled()

    def test_next_does_not_go_on_from_it(
            self, desk: Callable[..., _Desk]) -> None:
        one = desk("ua")
        one.go(1)
        one.page.meter_spin.setValue(50.0)
        one.tester.on_read = lambda: one.tester.holds.update(Ua=0)
        one.press(NEXT)
        one.tester.on_read = None
        assert one.at == 1 and one.page.dev_label.text() == ""
        self._is_told(one, "UA")

    def test_is_set_again_with_the_button(
            self, desk: Callable[..., _Desk]) -> None:
        one = desk("ig2")
        one.go(1)
        one.tester.holds["Ug2"] = 0
        one.page._poll_live()
        assert not one.page.isComplete()
        one.page.apply_v_btn.click()
        assert one.page.isComplete() and one.tester.holds == _wanted(one)
        one.go(2)


class TestAfterATrip:
    """The error stands on the tester until somebody turns its knob, and the
    anode trips no second time. Whoever sent the voltage again, as a
    command that had got lost, or went on with the next one, put it back on
    the short; and "Apply" was advised, which cannot work then."""

    STANDS = ERR_FLAGS[1][0] | ERR_FLAGS[2][0]

    @property
    def words(self) -> str:
        return t("cal.Wiz_protection_stands", error=", ".join(
            t(key) for _mask, _short, key in ERR_FLAGS[1:3]))

    @staticmethod
    def _trip_at(one: _Desk, command: int, settling: bool) -> List[Tuple[str, int]]:
        """The output is shorted at the voltage that comes ``command``-th:
        at once, or while the program waits for it to settle. Returns what
        the tester is told from then on."""
        tell, put, after = one.tester.set_param, [0], []

        def set_param(name: str, value: int) -> None:
            if one.tester.error:
                after.append((name, value))
            tell(name, value)
            if name in ("Ua", "Ug2") and value:
                put[0] += 1
                if put[0] == command:
                    if settling:
                        QTimer.singleShot(0, one.tester.trip)
                    else:
                        one.tester.trip()

        one.tester.set_param = set_param    # type: ignore[method-assign]
        return after

    @pytest.mark.parametrize("channel", ("ua", "ug2", *CURRENTS))
    def test_no_voltage_is_sent_again(
            self, desk: Callable[..., _Desk], told: List[str],
            channel: str) -> None:
        """(The one that is not there was not lost on the way.)"""
        one = desk(channel)
        after = self._trip_at(one, 1, settling=False)
        one.press(NEXT)
        assert after and all(value == SAFE[name] for name, value in after)
        assert one.tester.holds == SAFE and told == []
        assert one.page.info_label.text().splitlines() == _tripped(one, t(
            "cal.Wiz_error_setting", channel=_page_is_about(channel),
            error=t("cal.Wiz_protection_stands", error=_over_ia())))
        assert not one.page.isComplete()
        # ... and nothing is, until the knob was turned
        one.press(BACK)
        one.press(NEXT)
        assert all(value == SAFE[name] for name, value in after)
        one.tester.turn_the_knob()
        one.press(BACK)
        one.press(NEXT)
        assert one.page.isComplete() and one.tester.holds == _wanted(one)

    @pytest.mark.parametrize("channel", ("ua", "ug2", *CURRENTS))
    def test_one_its_own_command_put_back_is_taken_off(
            self, desk: Callable[..., _Desk], channel: str) -> None:
        """A command is two copies, and the trip of the voltage before may
        come between them: the output holds what it was told, over the
        error. The page said "Set", and it stood on the short."""
        one = desk(channel)
        tell = one.tester.set_param

        def set_param(name: str, value: int) -> None:
            if name in ("Ua", "Ug2") and value:
                one.tester.trip()
            tell(name, value)

        one.tester.set_param = set_param    # type: ignore[method-assign]
        one.press(NEXT)
        assert one.tester.holds == SAFE and not one.page.isComplete()
        assert one.page.info_label.text().splitlines() == _tripped(one, t(
            "cal.Wiz_error_setting", channel=_page_is_about(channel),
            error=t("cal.Wiz_protection_stands", error=_over_ia())))

    @pytest.mark.parametrize("settling", (False, True))
    @pytest.mark.parametrize("step", range(1, len(WAY_OF_THE_STITCH) + 1))
    def test_the_stitch_puts_no_other_on_top(
            self, desk: Callable[..., _Desk], step: int,
            settling: bool) -> None:
        """Every one of its voltages in turn: to 129 V from below, 168 over
        the band, and down to 129 again."""
        one = desk(CHANNEL_IA_HIGH)
        one.go(3)
        one.page.run_btn.click()
        voltages = [value for name, value in one.tester.new() if name == "Ua" and value]
        assert voltages[-len(WAY_OF_THE_STITCH):] == WAY_OF_THE_STITCH
        after = self._trip_at(one, step, settling)
        one.page.run_btn.click()
        assert all(value == SAFE[name] for name, value in after), after
        assert one.tester.holds == SAFE and one.page.result() is None
        said = one.page.result_label.text().splitlines()
        assert said[0] in (
            t("cal.Wiz_not_stitched",
              error=t("cal.Wiz_protection_stands", error=_over_ia())),
            t("cal.Wiz_voltage_tripped", channel="UA", error=_over_ia()))
        assert said == _tripped(one, said[0])
        one.tester.turn_the_knob()
        one.page.run_btn.click()
        assert one.page.result()

    @pytest.mark.parametrize("measuring", (False, True))
    def test_the_page_names_the_error_and_how_it_goes(
            self, desk: Callable[..., _Desk], measuring: bool) -> None:
        """It said "wait until it has gone", and it never goes."""
        one = desk("ig2")
        one.go(1)
        if measuring:
            one.tester.on_read = one.tester.trip
            one.page.measure_btn.click()
            one.tester.on_read = None
        else:
            one.tester.trip()
            one.page._poll_live()
        assert one.page.info_label.text().splitlines() == _tripped(one, t(
            "cal.Wiz_voltage_tripped", channel="UG2", error=_over_ia()))
        assert one.tester.holds == SAFE
        one.tester.turn_the_knob()
        one.page.apply_v_btn.click()
        assert one.page.isComplete() and one.tester.holds == _wanted(one)

    @pytest.mark.parametrize("channel", CHANNELS)
    def test_a_point_is_not_put_on(
            self, desk: Callable[..., _Desk], channel: str) -> None:
        one = desk(channel)
        one.go(1)
        one.take_the_point()
        one.tester.error = self.STANDS
        one.press(NEXT)
        page = one.page
        assert page.info_label.text().splitlines() == _tripped(one, t(
            "cal.Wiz_error_setting", error=self.words,
            channel=_page_is_about(channel)))
        assert not page.isComplete() and one.tester.holds == SAFE
        # ... and is, once the error is gone
        one.tester.error = 0
        one.press(BACK)
        one.press(NEXT)
        assert page.isComplete() and one.tester.holds == _wanted(one)

    def test_nor_is_the_voltage_of_the_button(
            self, desk: Callable[..., _Desk]) -> None:
        one = desk(CHANNEL_IA_LOW)
        one.go(1)
        one.tester.error = self.STANDS
        one.tester.new()
        one.set("80")
        assert all(value == SAFE[name] for name, value in one.tester.new())
        assert not one.page.isComplete()
        one.tester.error = 0
        one.page.apply_v_btn.click()
        assert one.page.isComplete() and one.tester.holds["Ua"] == 80

    def test_the_stitch_does_not_begin(
            self, desk: Callable[..., _Desk]) -> None:
        one = desk(CHANNEL_IA_HIGH)
        one.go(3)
        one.tester.error = self.STANDS
        one.tester.new()
        one.page.run_btn.click()
        assert all(value == SAFE[name] for name, value in one.tester.new())
        assert one.page.result_label.text().splitlines() == _tripped(
            one, t("cal.Wiz_not_stitched", error=self.words))
        assert one.page.status_label.text() == ""
        one.tester.error = 0
        one.page.run_btn.click()
        assert one.page.result()


class TestEnter:

    @pytest.mark.parametrize("key", ENTER)
    @pytest.mark.parametrize("channel", CHANNELS)
    def test_presses_no_button_it_is_not_on(
            self, desk: Callable[..., _Desk], channel: str,
            key: Qt.Key) -> None:
        """Every field, choice and box of every page, and the page itself;
        and all is there for "Next" to go on."""
        one = desk(channel)
        seen = 0
        for page in range(one.last + 1):
            one.go(page)
            one.do_the_page()
            for widget in (one.page, *interactive_children(one.page)):
                if (not widget.isEnabled() or isinstance(widget, QPushButton)
                        or widget is getattr(one.page, "src_spin", None)):
                    continue
                one.tester.new()
                one.key(widget, key)
                assert one.at == page and one.wizard.isVisible(), widget
                assert one.tester.new() == []
                seen += 1
        assert seen >= (10 if channel in VOLTAGES else 13)

    @pytest.mark.parametrize("key", ENTER)
    def test_in_the_field_of_the_source_it_sets_the_voltage(
            self, desk: Callable[..., _Desk], key: Qt.Key) -> None:
        one = desk(CHANNEL_IA_LOW)
        one.go(1)
        one.tester.new()
        one.type(one.page.src_spin, "61.5")
        one.key(one.page.src_spin, key)
        assert one.tester.new() == [("Ua", 62), ("Ug1", 0)]
        assert one.at == 1 and not one.page.dev_stats

    def test_on_a_button_it_presses_that_button(
            self, desk: Callable[..., _Desk]) -> None:
        """Whoever goes by the keyboard gets there by Tab."""
        one = desk("ua")
        one.key(one.wizard.button(NEXT))
        assert one.at == 1
        one.key(one.page.measure_btn)
        assert one.page.dev_stats
        one.page.meter_spin.setValue(50.0)
        one.key(one.wizard.button(NEXT))
        assert one.at == 2

    def test_held_down_it_takes_one_step(self, on_its_own: _Desk) -> None:
        """With the tester for a reference it went through the whole wizard,
        290 V on the way, and wrote the calibration."""
        one = on_its_own
        one.press(BACK)
        one.tester.new()
        one.wizard.button(NEXT).setFocus()
        for _ in range(20):
            QTest.keyClick(one.wizard.focusWidget(), Qt.Key.Key_Return)
            QApplication.processEvents()
        assert one.at == 1 and not one.page.dev_stats
        assert one.tester.new() == [("Ua", 42), ("Ug1", 0)]

    def test_pressed_again_while_next_measures_it_closes_nothing(
            self, on_its_own: _Desk) -> None:
        """"Next", greyed out, gives the focus on: to "Cancel"."""
        def again() -> None:
            QTest.keyClick(on_its_own.wizard.focusWidget(),
                           Qt.Key.Key_Return)

        on_its_own.tester.on_read = again
        on_its_own.key(on_its_own.wizard.button(NEXT))
        on_its_own.tester.on_read = None
        assert on_its_own.wizard.isVisible() and on_its_own.at == 2


class TestWhereTheKeysGo:

    @pytest.mark.parametrize("channel", CHANNELS)
    def test_a_page_has_nothing_under_them(
            self, desk: Callable[..., _Desk], channel: str) -> None:
        """Qt offers the first field or button: that was the voltage of the
        load, "Run" of the stitch, the box of the result."""
        one = desk(channel)
        for page in range(1, one.last + 1):
            one.go(page)
            assert one.wizard.focusWidget() is one.page, ("forward", page)
        for page in range(one.last - 1, -1, -1):
            one.press(BACK)
            assert one.wizard.focusWidget() is one.page, ("back", page)

    @pytest.mark.parametrize("channel", CHANNELS)
    def test_the_figure_typed_after_measure_is_the_one_of_the_meter(
            self, desk: Callable[..., _Desk], channel: str) -> None:
        """The button, greyed out, gives the focus on to the number of
        readings, and "41.8" became 41 of them. Half of it is typed while
        the tester is still read."""
        one = desk(channel)
        one.go(1)
        page, halves = one.page, ["1", "4"]

        def type_on() -> None:
            if halves:
                QTest.keyClicks(one.wizard.focusWidget(), halves.pop())

        one.tester.on_read = type_on
        QTest.mouseClick(page.measure_btn, Qt.MouseButton.LeftButton)
        one.tester.on_read = None
        QTest.keyClicks(one.wizard.focusWidget(), ".8")
        assert page.meter_spin.value() == 41.8
        assert page.n_spin.value() == SAMPLES


class TestAVoltageTypedAndNotSet:

    @pytest.fixture
    def typed(self, desk: Callable[..., _Desk]) -> _Desk:
        one = desk(CHANNEL_IA_LOW)
        one.go(1)
        assert one.page.info_label.text() == t(
            "cal.Wiz_setting_source_voltage", source="UA", value=42)
        one.tester.new()
        one.type(one.page.src_spin, "80")
        return one

    @staticmethod
    def _can_go_on(one: _Desk) -> bool:
        measure = one.page.measure_btn.isEnabled()
        assert one.wizard.button(NEXT).isEnabled() is measure
        return measure

    def test_is_measured_by_nobody_and_the_page_says_why(
            self, typed: _Desk) -> None:
        """It was: 42 V, under a field with 80 and "9.5 mA" beside it."""
        assert not self._can_go_on(typed)
        assert typed.page.info_label.text() == " ".join((
            t("cal.Wiz_setting_source_voltage", source="UA", value=42),
            t("cal.Wiz_typed_not_set", value=80,
              apply=t("cal.Wiz_apply_voltage"))))
        assert _warns(typed.page.info_label)
        # (and no way on past the button that is greyed out)
        typed.page.meter_spin.setValue(80.0)
        typed.wizard.next()
        assert typed.at == 1 and not typed.page.dev_stats
        assert typed.tester.new() == []

    @pytest.mark.parametrize("by_enter", (False, True))
    def test_is_set_by_the_button_or_by_enter(
            self, typed: _Desk, by_enter: bool) -> None:
        if by_enter:
            typed.key(typed.page.src_spin)
        else:
            typed.page.apply_v_btn.click()
        assert typed.tester.new() == [("Ua", 80), ("Ug1", 0)]
        assert self._can_go_on(typed)
        assert typed.page.info_label.text() == t(
            "cal.Wiz_setting_source_voltage", source="UA", value=80)
        assert typed.page.info_label.styleSheet() == ""

    def test_the_old_figure_typed_back_is_set_already(
            self, typed: _Desk) -> None:
        typed.type(typed.page.src_spin, "42")
        assert self._can_go_on(typed) and typed.tester.new() == []

    def test_the_button_takes_a_figure_still_being_typed(
            self, typed: _Desk) -> None:
        """"61.5", and the button: only 61 had been read of it."""
        typed.type(typed.page.src_spin, "61.5")
        typed.page.apply_v_btn.click()
        assert typed.tester.holds["Ua"] == 62
        assert typed.page.src_spin.value() == 62 and self._can_go_on(typed)

    @pytest.mark.parametrize("channel", ("ua", CHANNEL_IA_LOW))
    def test_a_page_whose_voltage_nobody_may_write_cannot_be_measured(
            self, desk: Callable[..., _Desk], channel: str) -> None:
        """The voltage of the page before stands on the load."""
        free = [True]
        one = desk(channel, write_guard=lambda: free[0])
        one.go(1)
        one.take_the_point()
        free[0] = False
        for which, page in ((NEXT, 2), (BACK, 1)):
            one.press(which)
            assert one.at == page and not self._can_go_on(one)
            assert one.page.info_label.text() == t("msg.Hw_busy")

    @pytest.mark.parametrize("calibrated", (True, False))
    def test_nothing_of_it_moves_under_a_measurement(
            self, desk: Callable[..., _Desk], calibrated: bool) -> None:
        """Another voltage half way through was averaged with the first, and
        another reference chosen at the last reading had none to average."""
        calibration = CalibrationData()
        if calibrated:
            calibration.set_channel("ua", CAL_READ, 1.0, 0.0)
        one = desk(CHANNEL_IA_LOW, calibration=calibration)
        one.go(1)
        page = one.page
        page.ref_voltmeter_radio.setChecked(True)
        controls = interactive_children(page)
        seen: List[Any] = []

        def open_now() -> Any:
            return {one for one in controls if one.isEnabled()}

        def in_the_middle() -> None:
            seen.append(open_now())
            page._apply_voltage()

        before = open_now()
        one.tester.new()
        one.tester.on_read = in_the_middle
        page.measure_btn.click()
        one.tester.on_read = None
        # (the meter is read while its voltage stands)
        assert seen == [{page.meter_spin, page.n_spin}] * JUDGED
        assert one.tester.new() == []
        assert open_now() == before
        assert {page.src_spin, page.apply_v_btn, page.measure_btn,
                page.ref_voltmeter_radio} < before
        # (an uncalibrated Ua is no reference, after a measurement either)
        assert (page.ref_device_radio in before) is calibrated


class TestAVoltageTheTesterDidNotTake:
    """"Error" stood on the page, and "Measure" and "Next" went on beside it:
    the voltage of the point before was measured for this one."""

    @pytest.fixture(params=CHANNELS)
    def refused(self, request: pytest.FixtureRequest,
                desk: Callable[..., _Desk]) -> _Desk:
        one = desk(request.param)
        one.go(1)
        one.take_the_point()
        one.tester.refuses = True
        one.press(NEXT)
        one.tester.refuses = False
        assert one.at == 2
        return one

    def test_two_readings_of_the_low_one_would_pass_for_a_fit(self) -> None:
        """50.0 and 50.3 V on the meter, a reading that flickers by one: the
        250 V of the tester would be shown as 230."""
        gain, offset = CalibrationData.compute_two_point(
            50.0, 50.3, 50.0, 50.0 + 1.0 / 3.0)
        assert fit_within_bounds("ua", gain, offset)
        assert abs(250.0 - (250.0 * gain + offset)) > 19.0

    def test_is_not_measured(self, refused: _Desk) -> None:
        page, live = refused.page, _live(refused.tester)
        assert not page.measure_btn.isEnabled()
        assert not refused.wizard.button(NEXT).isEnabled()
        # (the port took no reset either: the voltage before is still there)
        assert live and page.info_label.text().splitlines() == [
            t("cal.Wiz_error_setting", error="pulled cable",
              channel=_page_is_about(refused.wizard.channel)),
            t("cal.Wiz_reset_failed", channels=", ".join(live).upper()),
            _advice(refused)]
        assert refused.outcomes[-1].failed == live
        assert _warns(page.info_label)
        page.meter_spin.setValue(50.3)
        refused.wizard.next()
        assert refused.at == 2 and not page.dev_stats

    def test_is_set_by_going_back_and_on_again(self, refused: _Desk) -> None:
        """What the page advises."""
        refused.press(BACK)
        refused.press(NEXT)
        assert refused.at == 2 and refused.tester.holds == _wanted(refused)
        assert refused.page.info_label.styleSheet() == ""
        refused.go(3)

    def test_nor_is_a_current_with_the_grid_at_its_lock(
            self, desk: Callable[..., _Desk]) -> None:
        """The pump of the grid biases the readings by 0.1 to 0.4 mA, and the
        page said "Error" beside a button that measured."""
        one = desk(CHANNEL_IA_LOW)
        one.tester.loses = lambda name: name == "Ug1"
        one.press(NEXT)
        assert one.tester.told[0] == ("Ua", 42) and one.tester.holds == SAFE
        assert not one.page.isComplete()
        assert one.page.info_label.text().splitlines() == [
            t("cal.Wiz_error_setting", channel="UG1",
              error=t("cal.Wiz_not_taken")), one.wizard.at_rest(),
            _advice(one)]
        one.tester.loses = lambda _name: False
        one.page.apply_v_btn.click()
        assert one.page.isComplete() and one.tester.holds == _wanted(one)


class TestAVoltageThatIsTooMuch:
    """The rule keeps its points within the resistor and the tester; one's
    own went on the load with a word in gray: 14 W in a resistor for 5, and
    42.6 mA from a source that trips at 40."""

    @pytest.mark.parametrize("channel, ohm, w, least, i, p", (
        # 20.0 W is what the resistor is rated for
        (CHANNEL_IA_HIGH, 2_000.0, 20.0, 201, "100.5", "20.2 (> 20)"),
        # 40.0 mA is what the screen supply gives
        ("ig2", 7_000.0, 50.0, 281, "40.1 (> 40)", "11.3"),
        (CHANNEL_IA_HIGH, 1_000.0, 100.0, 201, "201.0 (> 200)", "40.4"),
    ))
    def test_is_marked_before_it_is_set(
            self, desk: Callable[..., _Desk], channel: str, ohm: float,
            w: float, least: int, i: str, p: str) -> None:
        one = desk(channel)
        one.tester.ohm = ohm
        one.page.resistor_spin.setValue(ohm)
        one.page.power_spin.setValue(w)
        one.go(1)
        page = one.page
        calm = page.source_preview.styleSheet()
        one.type(page.src_spin, str(least))
        assert page.source_preview.text() == warned(
            t("cal.Wiz_source_preview", i=i, p=p))
        assert _warns(page.source_preview)
        one.type(page.src_spin, str(least - 1))
        assert WARNING_MARK not in page.source_preview.text()
        assert ">" not in page.source_preview.text()
        assert page.source_preview.styleSheet() == calm

    @pytest.mark.parametrize("channel", CURRENTS)
    def test_the_points_of_the_rule_have_no_mark(
            self, desk: Callable[..., _Desk], channel: str) -> None:
        one = desk(channel)
        for page in (1, 2):
            one.go(page)
            assert not _warns(one.page.source_preview)


class TestAReadingBelongsToItsVoltage:

    @pytest.fixture
    def taken(self, desk: Callable[..., _Desk]) -> _Desk:
        one = desk(CHANNEL_IA_LOW)
        one.go(1)
        one.take_the_point()
        assert one.page.dev_stats["mean"] == pytest.approx(5.0)
        assert one.page.meter_spin.value() == 42.0
        return one

    @staticmethod
    def _is_kept(page: Any) -> bool:
        """The readings on a page go together or stay together."""
        left = (page.dev_stats, page.dev_label.text(), page.dev_reading,
                page.meter_spin.value())
        there = [bool(one) for one in left]
        assert there == [there[0]] * len(there), left
        return there[0]

    def test_a_stale_one_would_pass_for_a_good_fit(self) -> None:
        """5.00 mA read at 42 V against a meter that shows 45: nobody would
        have refused it."""
        gain, offset = CalibrationData.compute_two_point(
            45.0 / R_OHM * 1000.0, 13.0, 5.0, 13.0)
        assert fit_within_bounds(CHANNEL_IA_LOW, gain, offset)
        assert abs(5.0 - (5.0 * gain + offset)) > 0.3

    def test_another_voltage_drops_it(self, taken: _Desk) -> None:
        taken.type(taken.page.src_spin, "45")
        assert self._is_kept(taken.page)
        taken.key(taken.page.src_spin)
        assert not self._is_kept(taken.page)
        # ... and the point is taken anew, not passed on
        taken.press(NEXT)
        assert taken.at == 1
        taken.take_the_point()
        taken.press(NEXT)
        low = taken.wizard.page(taken.wizard.pageIds()[1])
        assert taken.at == 2 and low.meter_reading == 45.0
        assert low.dev_reading == pytest.approx(
            45.0 / R_OHM * 1000.0, abs=0.01)

    def test_the_same_voltage_set_again_keeps_it(self, taken: _Desk) -> None:
        taken.page.apply_v_btn.click()
        assert self._is_kept(taken.page)

    def test_a_meter_reading_corrected_on_the_way_back_needs_no_other(
            self, taken: _Desk) -> None:
        """The usual reason to go back: a slip in the figure typed."""
        taken.press(NEXT)
        taken.press(BACK)
        assert self._is_kept(taken.page)
        taken.page.meter_spin.setValue(41.8)
        taken.press(NEXT)
        low = taken.wizard.page(taken.wizard.pageIds()[1])
        assert taken.at == 2 and low.meter_reading == 41.8

    @pytest.mark.parametrize("ohm, w, kept", (
        (R_OHM, R_W, True), (R_OHM, R_W / 2, True), (12_000.0, R_W, False)))
    def test_another_resistor_drops_it(
            self, taken: _Desk, ohm: float, w: float, kept: bool) -> None:
        """(The low point does not depend on the rating.)"""
        taken.press(BACK)
        taken.page.resistor_spin.setValue(ohm)
        taken.page.power_spin.setValue(w)
        taken.press(NEXT)
        assert self._is_kept(taken.page) is kept
        assert taken.page.src_spin.value() == round(5.0 * ohm / 1000.0)

    def test_another_resistor_at_the_same_voltage_drops_it_too(
            self, desk: Callable[..., _Desk]) -> None:
        """Below 6 kOhm the low point stands at the least voltage of the
        source whatever the resistor is: the volts agree, the current does
        not."""
        one = desk(CHANNEL_IA_LOW)
        one.page.resistor_spin.setValue(5_000.0)
        one.go(1)
        one.take_the_point()
        one.press(BACK)
        one.page.resistor_spin.setValue(4_500.0)
        one.press(NEXT)
        assert one.page.src_spin.value() == 30
        assert not self._is_kept(one.page)

    def test_a_voltage_of_ones_own_outlives_the_way_back(
            self, taken: _Desk) -> None:
        """... for the load it was chosen for."""
        taken.set("45")
        taken.take_the_point()
        taken.press(BACK)
        taken.press(NEXT)
        assert taken.tester.holds["Ua"] == 45
        assert taken.page.src_spin.value() == 45
        assert self._is_kept(taken.page)
        taken.press(BACK)
        taken.page.resistor_spin.setValue(12_000.0)
        taken.press(NEXT)
        assert taken.tester.holds["Ua"] == 60

    def test_one_typed_and_never_set_is_not_set_by_coming_back(
            self, taken: _Desk) -> None:
        taken.type(taken.page.src_spin, "290")
        taken.press(BACK)
        taken.press(NEXT)
        assert taken.tester.holds["Ua"] == 42
        assert taken.page.src_spin.value() == 42


class TestAReadingIsTakenAtRest:
    """"Measure" was there half a second after the command: a grid was read
    12 V before its point, a heater at half of it, and once the scatter had
    become small nobody would have known."""

    @pytest.fixture
    def slow(self, desk: Callable[..., _Desk],
             monkeypatch: pytest.MonkeyPatch) -> Callable[..., _Desk]:
        def build(channel: str, **more: Any) -> _Desk:
            tester = _SlowTester()
            monkeypatch.setattr(calibration_pages.time, "sleep", tester.wait)
            return desk(channel, tester=tester, interval_ms=200, **more)

        return build

    @pytest.mark.parametrize("samples", (1, 3, 6, 10))
    @pytest.mark.parametrize("channel", CHANNELS)
    def test_whoever_does_not_wait_gets_the_same_calibration(
            self, slow: Callable[..., _Desk], channel: str,
            samples: int) -> None:
        """A perfect tester and a perfect meter, "Measure" pressed the moment
        a page opens: nothing is to be corrected."""
        calibration = CalibrationData()
        for source in ("ua", "ug2"):
            calibration.set_channel(source, CAL_READ, 1.0, 0.0)
        one = slow(channel, calibration=calibration)
        while one.at < one.last:
            if isinstance(one.page, MeasurePage):
                one.page.n_spin.setValue(samples)
            one.go(one.at + 1)
        page = one.page
        gain, offset = ((page.gain, page.offset) if channel in CURRENTS
                        else (page.read_gain, page.read_offset))
        top = {"ua": 300.0, "ug2": 300.0, "ug1": -24.0, "uh": 15.0,
               "ih": 2.5, CHANNEL_IA_LOW: 16.0, CHANNEL_IA_HIGH: 200.0,
               "ig2": 40.0}[channel]
        for value in (0.0, top):
            assert value * gain + offset == pytest.approx(
                value, abs=0.004 * abs(top))

    def test_the_page_shows_what_it_waits_for(
            self, slow: Callable[..., _Desk]) -> None:
        one = slow("ug1")
        one.go(1)
        page = one.page
        shown: List[Tuple[str, str]] = []
        one.tester.on_read = lambda: shown.append(
            (page.dev_label.text(), page.live_label.text()))
        page.measure_btn.click()
        one.tester.on_read = None
        assert {said for said, _live in shown} == {t("cal.Wiz_waits")}
        # (from the lock, by the discharge of the grid, to 2 V)
        figures = [float(live.split(":")[1].split()[0]) for _said, live
                   in shown[1:]]
        assert figures[0] < -20.0 and figures[-1] == -2.0
        assert len(figures) > 20 and figures == sorted(figures)
        assert page.dev_stats["mean"] == -2.0
        assert page.dev_stats["n"] == SAMPLES
        assert WARNING_MARK not in page.dev_label.text()

    @pytest.mark.parametrize("samples, taken", (
        (1, STILL_JUDGED_BY), (3, STILL_JUDGED_BY), (10, 10)))
    def test_one_at_rest_is_not_waited_for(
            self, desk: Callable[..., _Desk], samples: int,
            taken: int) -> None:
        one = desk("ua")
        one.go(1)
        count = [0]
        one.tester.on_read = lambda: count.__setitem__(0, count[0] + 1)
        one.page.n_spin.setValue(samples)
        one.page.measure_btn.click()
        assert count[0] == taken
        assert one.page.dev_stats["n"] == samples

    @pytest.mark.parametrize("channel", CHANNELS)
    def test_the_last_figure_of_a_reading_may_flicker(
            self, desk: Callable[..., _Desk], channel: str) -> None:
        """(An anode is read in whole volts, a heater in tenths.)"""
        one = desk(channel)
        one.go(1)
        count = [0]

        def flicker() -> None:
            count[0] += 1
            one.tester.off = int(count[0] > 5)

        one.tester.on_read = flicker
        one.page.n_spin.setValue(10)
        one.page.measure_btn.click()
        assert count[0] == 10 and one.page.dev_stats["sigma"] > 0.0

    @pytest.mark.parametrize("samples", (1, 3, 10, 11))
    @pytest.mark.parametrize("channel", CHANNELS)
    def test_one_wild_reading_is_left_out(
            self, desk: Callable[..., _Desk], channel: str,
            samples: int) -> None:
        """A digit lost made 50 of 250: the middle one of eleven went into
        the mean, and 10 V with it. Nor is it waited for a run without one;
        but for a reading that is none, when there is no other."""
        one = desk(channel)
        one.go(1)
        taken = max(samples, STILL_JUDGED_BY)
        for wild_at in range(1, taken + 1):
            count = [0]

            def misread(_name: str, value: int, at: int = wild_at,
                        count: List[int] = count) -> int:
                count[0] += 1
                return value if count[0] != at else value // 10

            one.tester.misread = misread
            one.page.n_spin.setValue(samples)
            one.page.measure_btn.click()
            stats, kept = one.page.dev_stats, wild_at <= taken - samples
            # (the last one of all may be the first of another level)
            assert count[0] == taken + (wild_at == taken)
            assert stats["n"] == max(samples - (not kept), 1)
            assert stats["min"] == stats["max"] and stats["still"]
            assert f"N={stats['n']}" in one.page.dev_label.text()
            assert not _warns(one.page.dev_label)

    @pytest.mark.parametrize("samples", (3, 10, 25))
    @pytest.mark.parametrize("channel", CHANNELS)
    def test_an_output_that_goes_to_another_level_is_taken_there(
            self, desk: Callable[..., _Desk], channel: str,
            samples: int) -> None:
        """In the last fifth of the run its readings passed for wild ones:
        "Device: 250.000" beside "Live: 238", and 238 on the meter made a
        correction of 5 per cent that nobody marked."""
        one = desk(channel)
        one.go(1)
        page, whole = one.page, max(samples, STILL_JUDGED_BY)
        page.n_spin.setValue(samples)
        for late in range(1, whole // 5 + 1):
            count = [0]

            def goes(count: List[int] = count, late: int = late) -> None:
                count[0] += 1
                one.tester.gives = 0.9 if count[0] > whole - late else 1.0

            one.tester.on_read = goes
            page.measure_btn.click()
            one.tester.on_read = None
            page._poll_live()
            stats, now = page.dev_stats, page._read_sample()[0]
            assert stats["min"] == stats["max"] == now
            # (it was read on until it had been there for long enough; the
            # last ones of the level before are left out)
            there = math.ceil((1.0 - STILL_WILD_SHARE) * whole)
            assert count[0] == whole - late + there, late
            assert stats["still"] and stats["n"] == min(samples, there)

    def test_a_line_that_spoils_every_third_is_told_of(
            self, desk: Callable[..., _Desk]) -> None:
        one, count = desk("ua"), [0]
        one.go(1)

        def misread(_name: str, value: int) -> int:
            count[0] += 1
            return value if count[0] % 3 else value // 10

        one.tester.misread = misread
        one.page.measure_btn.click()
        assert _warns(one.page.dev_label) and not one.page.dev_stats["still"]

    @pytest.mark.parametrize("interval_ms, readings", (
        (0, 150), (100, 300), (200, 150), (1_000, 30)))
    def test_one_that_never_comes_to_rest_is_marked(
            self, desk: Callable[..., _Desk], interval_ms: int,
            readings: int) -> None:
        """A loose contact, a load that burns: it is told, not hidden, and
        nobody waits for ever: half a minute, however often it is read."""
        one = desk("ua", interval_ms=interval_ms)
        one.go(1)
        page = one.page

        def drift() -> None:
            one.tester.holds["Uh"] += 1       # (a clock of readings)

        one.tester.on_read = drift
        stands = one.tester._stands
        one.tester._stands = lambda name: (
            stands(name) + 3 * one.tester.holds["Uh"] * (name == "Ua"))
        page.measure_btn.click()
        assert page.dev_stats and _warns(page.dev_label)
        assert page.dev_label.text().endswith(
            "\n" + warned(t("cal.Wiz_still_moving")))
        assert one.tester.holds["Uh"] == JUDGED + readings
        # ... and the mark goes with a measurement that is all right
        one.tester.on_read, one.tester._stands = None, stands
        page.measure_btn.click()
        assert not _warns(page.dev_label)

    def test_the_tester_s_own_reference_is_of_the_readings_kept(
            self, slow: Callable[..., _Desk]) -> None:
        calibration = CalibrationData()
        calibration.set_channel("ua", CAL_READ, 1.0, 0.0)
        one = slow(CHANNEL_IA_LOW, calibration=calibration)
        one.go(2)
        one.page.measure_btn.click()
        assert one.page.meter_spin.value() == 109.0
        assert len(one.page._ref_volts) == SAMPLES

    @pytest.mark.parametrize("whose", ("Ua", "Ia"))
    @pytest.mark.parametrize("wild_at", (1, 5, 10))
    def test_and_is_judged_as_they_are(
            self, on_its_own: _Desk, wild_at: int, whose: str) -> None:
        """The current stood still, and 4 V among the readings of 42 made a
        reference of 38. Either wild, both are left out: the two means are
        of the same moments."""
        page = on_its_own.page
        count = {"Ua": 0, "Ia": 0}

        def misread(name: str, value: int) -> int:
            count[name] += 1
            # (a step more at that moment, in both)
            here = value + (count[name] == 3)
            return value // 10 if (name, count[name]) == (whose, wild_at) else here

        on_its_own.tester.misread = misread
        page.n_spin.setValue(10)
        page.measure_btn.click()
        taken = 10 + (wild_at == 10)
        assert count == {"Ua": taken, "Ia": taken}
        assert page.dev_stats["n"] == len(page._ref_volts) == 9
        assert page._ref_volts.count(43.0) == 1
        assert page.dev_stats["max"] == pytest.approx(5.01)
        assert page.meter_spin.value() == pytest.approx(42.0 + 1 / 9, abs=0.01)
        assert not _warns(page.dev_label)

    def test_the_moments_are_those_of_the_last_readings(
            self, on_its_own: _Desk) -> None:
        """The current was still on its way at the beginning, so more were
        taken: the wild volt among the last ten is left out, and not the one
        that stands as far from the beginning of them all."""
        page = on_its_own.page
        count = {"Ua": 0, "Ia": 0}

        def misread(name: str, value: int) -> int:
            count[name] += 1
            if name == "Ia":
                return value // 2 if count[name] <= 3 else value
            return value // 10 if count[name] == 7 else value

        on_its_own.tester.misread = misread
        page.n_spin.setValue(10)
        page.measure_btn.click()
        assert count == {"Ua": 11, "Ia": 11}
        assert page._ref_volts == [42.0] * 7
        assert page.meter_spin.value() == 42.0 and page.dev_stats["n"] == 7

    def test_its_last_figure_may_flicker_too(self, on_its_own: _Desk) -> None:
        """(It is read in whole volts, and the current in hundredths.)"""
        page, count = on_its_own.page, [0]

        def misread(name: str, value: int) -> int:
            count[0] += name == "Ua"
            return value + (count[0] > 5) if name == "Ua" else value

        on_its_own.tester.misread = misread
        page.n_spin.setValue(10)
        page.measure_btn.click()
        assert count[0] == 10 and page.meter_spin.value() == 42.5

    @pytest.mark.parametrize("channel, page", (
        (CHANNEL_IA_LOW, 2), (CHANNEL_IA_HIGH, 3)))
    @pytest.mark.parametrize("others, taken", ((1, True), (7, True),
                                               (8, False)))
    def test_the_range_counts_of_the_readings_that_are_kept(
            self, desk: Callable[..., _Desk], channel: str, page: int,
            others: int, taken: bool) -> None:
        """The charge of the capacitor goes through the sensor on the way to
        the point, and may throw the range over for a moment."""
        one, count = desk(channel), [0]
        one.go(page)
        right = one.tester.ia_range_for

        def range_for(current: float) -> int:
            count[0] += 1
            return 1 - right(current) if count[0] <= others else right(current)

        # (from the readings on: the commands look at it too)
        one.tester.on_read = lambda: setattr(
            one.tester, "ia_range_for", range_for)
        (one.page.measure_btn if page == 2 else one.page.run_btn).click()
        one.tester.on_read = None
        assert bool(one.page.dev_stats if page == 2
                    else one.page.result()) is taken

    def test_a_reference_that_does_not_come_to_rest_marks_the_point(
            self, on_its_own: _Desk) -> None:
        page, count = on_its_own.page, [0]

        def misread(name: str, value: int) -> int:
            count[0] += name == "Ua"
            return value + 3 * count[0] if name == "Ua" else value

        on_its_own.tester.misread = misread
        page.measure_btn.click()
        assert _warns(page.dev_label) and page.dev_label.text().endswith(
            t("cal.Wiz_still_moving"))

    @pytest.mark.parametrize("wild_at", (1, 9, JUDGED + 1, 2 * JUDGED))
    def test_so_are_both_ranges_of_the_stitch(
            self, desk: Callable[..., _Desk], wild_at: int) -> None:
        """(One of the last readings, or one before them.)"""
        one = desk(CHANNEL_IA_HIGH)
        one.go(3)
        one.page.run_btn.click()
        exact, count = one.page.result(), [0]

        def misread(_name: str, value: int) -> int:
            count[0] += 1
            return value // 10 if count[0] == wild_at else value

        one.tester.misread = misread
        one.page.run_btn.click()
        left_out = int((wild_at - 1) % JUDGED >= JUDGED - SAMPLES)
        assert one.page.result() == {**exact, "n": SAMPLES - left_out}
        assert f"N = {SAMPLES - left_out} " in one.page.result_label.text()
        assert count[0] == 2 * JUDGED + (wild_at == 2 * JUDGED)

    @pytest.mark.parametrize("moves_from", (1, JUDGED + 1))
    def test_a_stitch_that_does_not_come_to_rest_is_none(
            self, desk: Callable[..., _Desk], moves_from: int) -> None:
        one = desk(CHANNEL_IA_HIGH)
        one.go(3)
        count = [0]

        def misread(_name: str, value: int) -> int:
            count[0] += 1
            return value + 5 * max(0, count[0] - moves_from + 1)

        one.tester.misread = misread
        one.page.run_btn.click()
        assert one.page.result() is None
        assert one.page.result_label.text().splitlines() == [
            t("cal.Wiz_still_moving"), one.wizard.at_rest(), _advice(one)]
        assert count[0] == moves_from - 1 + JUDGED + 150
        assert one.tester.holds == SAFE

    def test_the_bar_is_full_when_the_readings_are_there(
            self, desk: Callable[..., _Desk],
            monkeypatch: pytest.MonkeyPatch) -> None:
        """Ten of them at least, for both ranges of the stitch twice; while
        an output is waited for it stands."""
        one = desk(CHANNEL_IA_HIGH)
        for page, samples, wanted in (
                (1, 3, 10), (1, 25, 25), (3, 3, 20), (3, 25, 50)):
            one.go(page)
            bar, shown = one.page.progress, []
            monkeypatch.setattr(
                bar, "setValue", lambda value, bar=bar, shown=shown: (
                    shown.append(value), type(bar).setValue(bar, value)))
            one.page.n_spin.setValue(samples)
            (one.page.measure_btn if page == 1 else one.page.run_btn).click()
            assert shown == list(range(wanted + 1))
            assert bar.maximum() == wanted
        # (the first range jumps in its middle, and is waited for)
        shown.clear()
        count = [0]

        def misread(_name: str, value: int) -> int:
            count[0] += 1
            return value - 30 if count[0] <= 13 else value

        one.tester.misread = misread
        one.page.run_btn.click()
        assert shown == [*range(26), *[25] * 8, *range(26, 51)]


class TestClosedWhileItMeasures:

    def _measure_and_close(
            self, one: _Desk, way: str, at_reading: int,
            start: Callable[[], None]) -> List[Tuple[str, int]]:
        """What the tester is told from the closing on."""
        readings = [0]

        def read() -> None:
            readings[0] += 1
            if readings[0] == at_reading:
                one.tester.new()
                one.close(way)

        one.tester.on_read = read
        start()
        QApplication.processEvents()
        assert readings[0] == at_reading, "it went on reading"
        assert not one.wizard.isVisible()
        return one.tester.new()

    @pytest.mark.parametrize("way", WAYS)
    @pytest.mark.parametrize("channel, page", (
        ("ua", 1), (CHANNEL_IA_LOW, 2), ("ig2", 1)))
    def test_a_point(self, desk: Callable[..., _Desk], channel: str,
                     page: int, way: str) -> None:
        one = desk(channel)
        one.go(page)
        shown = one.page
        told = self._measure_and_close(one, way, 2, shown.measure_btn.click)
        assert one.tester.holds == SAFE
        assert all(value == SAFE[name] for name, value in told)
        assert not shown.dev_stats and not shown._poll_timer.isActive()

    @pytest.mark.parametrize("way", WAYS)
    @pytest.mark.parametrize("at_reading", (1, JUDGED, JUDGED + 1, 2 * JUDGED))
    def test_the_stitch(self, desk: Callable[..., _Desk], way: str,
                        at_reading: int) -> None:
        """On either range, at the first reading and at the last."""
        one = desk(CHANNEL_IA_HIGH)
        one.go(3)
        shown = one.page
        assert isinstance(shown, RangeStitchPage)
        told = self._measure_and_close(one, way, at_reading,
                                       shown.run_btn.click)
        assert one.tester.holds == SAFE
        assert told == [("Ug1", LOCKED), ("Ua", 0)]
        assert shown.result() is None

    @pytest.mark.parametrize("way", WAYS)
    @pytest.mark.parametrize("what", ("a point", "the stitch"))
    def test_is_heard_at_once(
            self, desk: Callable[..., _Desk], what: str, way: str,
            monkeypatch: pytest.MonkeyPatch) -> None:
        """No event was let through until the first reading of the stitch:
        "Cancel" waited 2.5 s, with one voltage after another put on."""
        one = desk(CHANNEL_IA_HIGH, interval_ms=1_000)
        one.go(1 if what == "a point" else 3)
        waits: List[float] = []

        def wait(seconds: float) -> None:
            waits.append(seconds)
            if len(waits) == 3:
                one.tester.new()
                QTimer.singleShot(0, lambda: one.close(way))

        monkeypatch.setattr(calibration_pages.time, "sleep", wait)
        (one.page.measure_btn if what == "a point"
         else one.page.run_btn).click()
        assert len(waits) == 3 and max(waits) <= 0.1
        assert one.tester.new() == [("Ug1", LOCKED), ("Ua", 0)]
        assert not one.wizard.isVisible()

    def test_a_page_comes_on_without_a_wait(
            self, desk: Callable[..., _Desk],
            monkeypatch: pytest.MonkeyPatch) -> None:
        """It was deaf for a second then."""
        one = desk(CHANNEL_IA_HIGH)
        waits: List[float] = []
        monkeypatch.setattr(calibration_pages.time, "sleep", waits.append)
        one.go(2)
        one.press(BACK)
        one.press(BACK)
        assert waits == []

    def test_one_that_next_has_begun(self, desk: Callable[..., _Desk]) -> None:
        one = desk("ua")
        one.go(1)
        shown = one.page
        shown.meter_spin.setValue(50.0)
        self._measure_and_close(one, "by Escape", 2,
                                one.wizard.button(NEXT).click)
        assert one.tester.holds == SAFE and one.at == -1
        assert not shown._poll_timer.isActive()


class TestTheEmergencyStop:
    """Its button stands over the wizard. What the page measured is over, and
    nothing goes on the leads after it: the stitch had put 168 V back on them
    a second later, and called the voltage that was gone changed at the
    tester."""

    @pytest.fixture
    def guarded(self, desk: Callable[..., _Desk]) -> Callable[..., _Desk]:
        def build(channel: str, **more: Any) -> _Desk:
            tester = _Tester()
            return desk(channel, tester=tester, write_guard=lambda: not tester.is_kept_at_rest, **more)
        return build

    @staticmethod
    def _press(one: _Desk) -> None:
        """What the window does then: the zeros, and no other value after
        them."""
        one.tester.holds.update(SAFE)
        one.tester.keep_at_rest(())
        one.tester.new()

    @pytest.mark.parametrize("at_wait", (1, len(WAY_OF_THE_STITCH) // 2, len(WAY_OF_THE_STITCH)))
    def test_between_two_voltages_of_the_stitch(
            self, guarded: Callable[..., _Desk], at_wait: int, monkeypatch: pytest.MonkeyPatch) -> None:
        one = guarded(CHANNEL_IA_HIGH)
        one.go(3)
        put: List[int] = []
        real = one.page._set_source

        def set_source(volts: int) -> None:
            put.append(volts)
            if len(put) == at_wait:
                QTimer.singleShot(0, lambda: self._press(one))
            real(volts)

        monkeypatch.setattr(one.page, "_set_source", set_source)
        one.page.run_btn.click()
        self._is_over(one)
        assert len(put) == at_wait

    def _is_over(self, one: _Desk) -> None:
        shown = one.page
        assert one.tester.new() == [] and one.tester.holds == SAFE
        assert shown.result_label.text() == t("msg.Emergency_write_block")
        assert shown.result() is None and shown.run_btn.isEnabled()
        shown.run_btn.click()                       # ... and it is refused with the same words
        assert one.tester.new() == [] and shown.status_label.text() == t("msg.Emergency_write_block")

    @pytest.mark.parametrize("at_reading", (1, JUDGED, JUDGED + 1))
    def test_at_a_reading_of_it(self, guarded: Callable[..., _Desk], at_reading: int) -> None:
        one = guarded(CHANNEL_IA_HIGH)
        one.go(3)
        self._pressed_at_reading(one, at_reading, one.page.run_btn.click)
        self._is_over(one)

    def _pressed_at_reading(self, one: _Desk, number: int, start: Callable[[], None]) -> None:
        readings = [0]

        def read() -> None:
            readings[0] += 1
            if readings[0] == number:
                self._press(one)

        one.tester.on_read = read
        start()
        assert readings[0] == number, "it went on reading"
        one.tester.on_read = None

    @pytest.mark.parametrize("channel, page", (("ua", 1), (CHANNEL_IA_LOW, 2), ("ig2", 1)))
    def test_at_a_point(self, guarded: Callable[..., _Desk], channel: str, page: int) -> None:
        one = guarded(channel)
        one.go(page)
        shown = one.page
        self._pressed_at_reading(one, 2, shown.measure_btn.click)
        assert one.tester.new() == [] and not shown.dev_stats
        assert shown.info_label.text() == t("msg.Emergency_write_block")
        assert not shown.isComplete() and not shown.measure_btn.isEnabled()

    def test_over_a_page_that_waits_for_the_meter(self, guarded: Callable[..., _Desk]) -> None:
        one = guarded("ug2")
        one.go(1)
        self._press(one)
        one.page._poll_live()
        assert one.page.info_label.text() == t("msg.Emergency_write_block")
        one.press(BACK)
        one.press(NEXT)                             # (nothing is put on again)
        assert one.tester.holds == SAFE
        assert one.page.info_label.text() == t("msg.Emergency_write_block")

    def test_another_run_is_told_of_as_one(self, desk: Callable[..., _Desk]) -> None:
        one = desk("ua", write_guard=lambda: False)
        one.go(1)
        assert one.page.info_label.text() == t("msg.Hw_busy")


class TestTheVoltagesOfTheStitch:
    """They stand on the load while it runs, and at no other time."""

    AT_REST = {**SAFE, "Ug1": 0}

    @pytest.fixture
    def stitch(self, desk: Callable[..., _Desk]) -> _Desk:
        one = desk(CHANNEL_IA_HIGH)
        one.go(3)
        assert one.tester.holds == self.AT_REST
        self.calm = one.page.status_label.styleSheet()
        assert self.calm != STYLE_WARNING_BOLD
        assert one.page.status_label.text() == self.OFF
        return one

    @property
    def OFF(self) -> str:
        """Before it runs, and after it: hands may go on the leads."""
        return t("cal.Wiz_outputs_were_reset", outputs="UA = 0 V")

    def test_go_off_at_its_end(self, stitch: _Desk) -> None:
        stitch.page.run_btn.click()
        assert stitch.page.result() and stitch.page.result_label.text()
        assert stitch.tester.holds == self.AT_REST
        assert stitch.page.status_label.text() == self.OFF

    def test_go_off_when_the_range_does_not_hold(self, stitch: _Desk) -> None:
        on_the_load: List[int] = []

        def go_wrong() -> None:
            on_the_load.append(stitch.tester.holds["Ua"])
            stitch.tester.ia_range_for = lambda _current: 1

        stitch.tester.on_read = go_wrong
        stitch.page.run_btn.click()
        assert stitch.page.result() is None and stitch.page.result_label.text()
        assert on_the_load[0] > 0
        assert stitch.tester.holds == self.AT_REST
        assert stitch.page.status_label.text() == self.OFF

    def test_the_grid_is_open_for_it_after_the_result_too(
            self, stitch: _Desk) -> None:
        """(The result has the outputs at rest, the grid at its lock.)"""
        stitch.go(4)
        stitch.press(BACK)
        assert stitch.tester.holds == SAFE
        grid: List[int] = []
        stitch.tester.on_read = lambda: grid.append(stitch.tester.holds["Ug1"])
        stitch.page.run_btn.click()
        assert stitch.page.result() and set(grid) == {0}

    def test_every_one_is_given_its_time(
            self, stitch: _Desk, monkeypatch: pytest.MonkeyPatch) -> None:
        """Half a second to a step, and one more before the readings: the
        ramp of the source goes through the sensor of the current."""
        now = [0.0]
        events: List[Tuple[float, str]] = []
        tell = stitch.tester.set_param

        def told(name: str, value: int) -> None:
            if name == "Ua":
                events.append((now[0], "voltage"))
            tell(name, value)

        monkeypatch.setattr(
            calibration_pages.time, "sleep",
            lambda seconds: now.__setitem__(0, now[0] + seconds))
        monkeypatch.setattr(stitch.tester, "set_param", told)
        stitch.tester.on_read = lambda: events.append((now[0], "reading"))
        stitch.page.run_btn.click()
        assert stitch.page.result()
        waited = [(one, other, round(later - at, 1))
                  for (at, one), (later, other) in zip(events, events[1:])
                  if one == "voltage"]
        assert set(waited) == {("voltage", "voltage", 0.5),
                               ("voltage", "reading", 1.5)}
        assert [other for _one, other, _s in waited].count("reading") == 2

    @pytest.mark.parametrize("trouble", ("refuses", "silent"))
    def test_one_that_may_stay_on_the_load_is_told_of(
            self, stitch: _Desk, trouble: str) -> None:
        """The port is gone half way through."""
        stitch.tester.on_read = lambda: setattr(stitch.tester, trouble, True)
        stitch.page.run_btn.click()
        stitch.tester.on_read = None
        assert stitch.page.result() is None
        said = stitch.page.result_label.text().splitlines()
        assert said[1:] == [t("cal.Wiz_reset_failed", channels="UG1, UA"),
                            _advice(stitch)]
        assert stitch.outcomes[-1].failed == ("Ug1", "Ua")
        # ... and no longer, once it is off
        setattr(stitch.tester, trouble, False)
        stitch.page.run_btn.click()
        assert stitch.page.result()
        status = stitch.page.status_label
        assert (status.text(), status.styleSheet()) == (self.OFF, self.calm)

    def test_one_that_does_not_go_off_at_its_end_is_told_of(
            self, stitch: _Desk) -> None:
        readings = [0]

        def lose_the_last() -> None:
            readings[0] += 1
            if readings[0] == 2 * JUDGED:
                stitch.tester.loses = lambda name: name == "Ua"

        stitch.tester.on_read = lose_the_last
        stitch.page.run_btn.click()
        stitch.tester.on_read = None
        status = stitch.page.status_label
        assert stitch.page.result() and stitch.tester.holds["Ua"] == 129
        assert status.text() == t("cal.Wiz_reset_failed", channels="UA")
        assert _warns(status)
        stitch.tester.loses = lambda _name: False

    def test_the_one_of_the_point_before_too(
            self, desk: Callable[..., _Desk]) -> None:
        one = desk(CHANNEL_IA_HIGH)
        one.go(2)
        one.take_the_point()
        one.tester.loses = lambda name: name == "Ua"
        one.press(NEXT)
        assert one.at == 3 and one.tester.holds["Ua"] == 290
        assert one.page.status_label.text() == t(
            "cal.Wiz_reset_failed", channels="UA")

    @pytest.mark.parametrize("at_reading, seen_at", (
        (2, 5), (3 + JUDGED, 5 + JUDGED), (83, 85)))
    def test_one_that_went_by_itself_spoils_it(
            self, stitch: _Desk, at_reading: int, seen_at: int) -> None:
        """Within a second, on either range."""
        stitch.page.n_spin.setValue(SAMPLES if at_reading < 80 else 100)
        count = [0]

        def read() -> None:
            count[0] += 1
            if count[0] == at_reading:
                stitch.tester.trip()

        stitch.tester.on_read = read
        stitch.page.run_btn.click()
        assert stitch.page.result() is None and count[0] == seen_at
        assert stitch.page.result_label.text().splitlines() == _tripped(
            stitch, t("cal.Wiz_voltage_tripped", channel="UA",
                      error=_over_ia()))
        assert stitch.tester.holds == SAFE

    def test_another_resistor_drops_it(self, stitch: _Desk) -> None:
        """(Its figures are of other voltages than the ones named above.)"""
        stitch.page.run_btn.click()
        stitch.press(BACK)
        stitch.press(NEXT)
        assert stitch.page.result() and stitch.page.result_label.text()
        for _ in range(3):
            stitch.press(BACK)
        stitch.page.resistor_spin.setValue(8_000.0)
        stitch.tester.ohm = 8_000.0
        stitch.go(3)
        assert stitch.page.result() is None
        assert stitch.page.result_label.text() == ""


class TestTheReadingOfTheMeter:

    @pytest.mark.parametrize("channel", CHANNELS)
    def test_a_point_without_one_is_not_left(
            self, desk: Callable[..., _Desk], channel: str) -> None:
        """It was taken for zero volts, and refused two pages later as a
        fit out of bounds. Nor is anything measured for nothing."""
        one = desk(channel)
        one.go(1)
        one.press(NEXT)
        assert one.at == 1 and not one.page.dev_stats
        assert one.page.meter_note.text() == t("cal.Wiz_no_meter_reading")
        assert one.page.meter_spin.hasFocus()
        assert one.page._poll_timer.isActive()
        QTest.keyClicks(one.page.meter_spin, "4")
        assert one.page.meter_note.text() != t("cal.Wiz_no_meter_reading")

    def test_the_tester_s_own_is_there_once_it_has_measured(
            self, on_its_own: _Desk) -> None:
        on_its_own.press(NEXT)
        assert on_its_own.at == 2

    @pytest.mark.parametrize("measured", (False, True))
    def test_unless_it_reads_nothing_on_the_load(
            self, on_its_own: _Desk, measured: bool) -> None:
        """(A source that holds its setpoint and is dead.)"""
        on_its_own.tester.gives = 0.0
        if measured:
            on_its_own.page.measure_btn.click()
        on_its_own.press(NEXT)
        page = on_its_own.page
        assert on_its_own.at == 1
        # (there is no reading to enter: the field is the tester's)
        assert page.meter_note.text() == t("cal.Wiz_nothing_on_the_load")
        assert page._poll_timer.isActive()

    def test_the_figure_is_of_the_reference_chosen(
            self, on_its_own: _Desk) -> None:
        """The record of the calibration names whose reading it is: the
        tester's own stood there under "external voltmeter", and one typed
        by the user under "calibrated Ua"."""
        page = on_its_own.page
        page.measure_btn.click()
        assert page.meter_spin.value() == 42.0
        page.ref_voltmeter_radio.setChecked(True)
        assert page.meter_spin.value() == 0.0 and page.dev_stats
        page.meter_spin.setValue(41.9)
        page.ref_device_radio.setChecked(True)
        assert page.meter_spin.value() == 42.0
        # measured without a look at the source: nothing to show for it
        page.ref_voltmeter_radio.setChecked(True)
        page.measure_btn.click()
        page.meter_spin.setValue(41.9)
        page.ref_device_radio.setChecked(True)
        assert not page.dev_stats and page.meter_spin.value() == 0.0

    def test_what_was_asked_for_goes_with_its_reference(
            self, on_its_own: _Desk) -> None:
        page = on_its_own.page
        page.ref_voltmeter_radio.setChecked(True)
        on_its_own.press(NEXT)
        assert page.meter_note.text() == t("cal.Wiz_no_meter_reading")
        page.ref_device_radio.setChecked(True)
        assert page.meter_note.text() == t(
            "cal.Wiz_ref_current", value="0.000", unit="mA")
        assert not _warns(page.meter_note)

    def test_one_that_failed_leaves_no_figure_of_the_tester(
            self, on_its_own: _Desk) -> None:
        page = on_its_own.page
        page.measure_btn.click()
        count = [0]

        def fall_silent() -> None:
            count[0] += 1
            on_its_own.tester.silent = count[0] > 4     # (half way through)

        on_its_own.tester.on_read = fall_silent
        page.measure_btn.click()
        on_its_own.tester.on_read, on_its_own.tester.silent = None, False
        page.ref_voltmeter_radio.setChecked(True)
        page.ref_device_radio.setChecked(True)
        assert not page.dev_stats and page._ref_volts == []

    def test_a_figure_typed_by_the_user_is_not_lost_on_the_way_back(
            self, on_its_own: _Desk) -> None:
        """To enter a page is no change of the reference."""
        on_its_own.page.measure_btn.click()
        on_its_own.page.ref_voltmeter_radio.setChecked(True)
        on_its_own.page.meter_spin.setValue(41.9)
        on_its_own.press(NEXT)
        on_its_own.press(BACK)
        assert on_its_own.page.meter_spin.value() == 41.9
        assert on_its_own.page.meter_spin.isEnabled()

    @pytest.mark.parametrize("channel", CURRENTS)
    def test_it_may_be_more_than_the_tester_was_told(
            self, desk: Callable[..., _Desk], channel: str) -> None:
        """290 V of a tester that gives 5 % more: the field ended at 300,
        and "304.90" became 30.90 in it."""
        one = desk(channel)
        one.go(2)
        one.type(one.page.meter_spin, "304.90")
        assert one.page.meter_spin.value() == 304.9


class TestTheResistorIsEntered:
    """10 000 stood in the field, and with 8.2 kOhm in the socket the tester
    came out 18 % off, with a good word. 10 W stood beside it, and one for
    2 W got 4."""

    @pytest.fixture(params=[(channel, calibrated) for channel in CURRENTS
                            for calibrated in (False, True)])
    def empty(self, request: pytest.FixtureRequest,
              desk: Callable[..., _Desk]) -> _Desk:
        """(With the tester for a reference the pages work its current out
        as soon as they are built.)"""
        channel, calibrated = request.param
        calibration = CalibrationData()
        if calibrated:
            for source in ("ua", "ug2"):
                calibration.set_channel(source, CAL_READ, 1.0, 0.0)
        return desk(channel, calibration=calibration,
                    resistor_ohm=calibration_load.NOT_ENTERED,
                    resistor_w=calibration_load.NOT_ENTERED)

    @staticmethod
    def _asks_for_it(one: _Desk) -> None:
        page = one.page
        assert page.resistor_spin.text() == NO_VALUE
        assert page.problem_label.text() == t("cal.Wiz_resistor_missing")
        assert page.preview_label.text() == ""
        one.press(NEXT)
        assert one.at == 0 and one.tester.told == []

    def test_nobody_goes_on_without_one(self, empty: _Desk) -> None:
        self._asks_for_it(empty)
        page, field = empty.page, empty.page.resistor_spin
        QTest.mouseClick(field.lineEdit(), Qt.MouseButton.LeftButton)
        QTest.keyClicks(field, "8400")
        QTest.keyClick(field, Qt.Key.Key_Return)
        assert field.value() == R_OHM
        # ... and what it is rated for (the points show what that has to be)
        assert page.power_spin.text() == NO_VALUE
        assert page.problem_label.text() == t("cal.Wiz_power_missing")
        assert page.preview_label.text()
        empty.press(NEXT)
        assert empty.at == 0 and empty.tester.told == []
        QTest.mouseClick(page.power_spin.lineEdit(), Qt.MouseButton.LeftButton)
        QTest.keyClicks(page.power_spin, "25")
        QTest.keyClick(page.power_spin, Qt.Key.Key_Return)
        assert page.problem_label.text() == ""
        empty.press(NEXT)
        assert empty.at == 1
        assert empty.tester.holds == _wanted(empty)
        assert empty.page.src_spin.value() == calibration_load.source_voltage_for(
            empty.wizard.channel, 0, R_OHM, R_W)

    def test_nor_with_the_field_emptied(self, empty: _Desk) -> None:
        empty.type(empty.page.resistor_spin, "8400")
        empty.type(empty.page.resistor_spin, "0")
        empty.key(empty.page.resistor_spin)
        self._asks_for_it(empty)


class TestWhatAFitIsMadeOf:

    #: what the two points of a voltage are read in, and where
    POINTS = {"ua": (50, 250, "V"), "ug2": (50, 250, "V"),
              "ug1": (-2, -20, "V"), "uh": (3, 12, "V"), "ih": (0.5, 2, "A")}

    @pytest.mark.parametrize("channel", VOLTAGES)
    @pytest.mark.parametrize("low, high", (
        (1.12, 1.12), (0.88, 0.88), (1.0, 0.88), (0.6, 1.0)))
    def test_a_large_correction_is_looked_at_twice(
            self, desk: Callable[..., _Desk], channel: str, low: float,
            high: float) -> None:
        """A tester that far off there may be; more often it is the meter,
        on another range, or the lead, or the figure typed: 1.2 for the 2 V
        of a grid moved the slope by 4 % only."""
        one = desk(channel)
        for page, share in ((1, low), (2, high)):
            one.go(page)
            one.take_the_point()
            one.page.meter_spin.setValue(one.page.meter_spin.value() * share)
            one.press(NEXT)
        result = one.page
        if not result._read_ok:         # (refused altogether is as good)
            assert _warns(result.read_label)
            return
        off, at = max((abs(1 - 1 / share), value) for share, value
                      in zip((low, high), self.POINTS[channel]))
        self._is_marked(result.read_label, f"{off * 100:.0f}", at,
                        self.POINTS[channel][2])
        assert result.apply_read_cb.isChecked()
        # ... and the mark goes with a fit that is none of that
        for _ in (1, 2):
            one.press(BACK)
        one.go(3)
        self._is_marked(result.read_label)

    @pytest.mark.parametrize("channel", VOLTAGES)
    @pytest.mark.parametrize("share", (1.04, 0.96))
    def test_a_usual_one_is_not(
            self, desk: Callable[..., _Desk], channel: str,
            share: float) -> None:
        one = desk(channel)
        for page in (1, 2):
            one.go(page)
            one.take_the_point()
            one.page.meter_spin.setValue(one.page.meter_spin.value() * share)
        one.press(NEXT)
        self._is_marked(one.page.read_label)
        self._is_marked(one.page.set_label)

    @pytest.mark.parametrize("gives, pct", ((0.86, "14"), (0.96, None)))
    def test_nor_is_that_of_the_commands_passed_over(
            self, desk: Callable[..., _Desk], gives: float,
            pct: Optional[str]) -> None:
        """The reading is right, and the output is not what it was told (43
        and 215 V for 50 and 250: as far off at either)."""
        one = desk("ua")
        one.tester.gives = gives
        one.go(3)
        self._is_marked(one.page.read_label)
        self._is_marked(one.page.set_label, pct, (50, 250), "V")

    @staticmethod
    def _is_marked(label: QLabel, pct: Optional[str] = None,
                   at: Any = (), unit: str = "") -> None:
        lines = [line for line in label.text().splitlines()
                 if WARNING_MARK in line]
        assert _warns(label) is bool(lines)
        words = [[warned(t("cal.Wiz_large_correction", value=as_set(value),
                           unit=unit, pct=pct))]
                 for value in (at if isinstance(at, tuple) else (at,))]
        assert lines == [] if pct is None else lines in words, (lines, words)

    @pytest.mark.parametrize("channel", (CHANNEL_IA_LOW, "ig2"))
    @pytest.mark.parametrize("share, marked", (
        (0.82, True), (0.91, True), (1.1, True), (0.96, False)))
    def test_so_is_one_of_another_resistor_than_was_entered(
            self, desk: Callable[..., _Desk], channel: str, share: float,
            marked: bool) -> None:
        """... the next one of the row among them: 9.1 for 10 kOhm."""
        one = desk(channel)
        one.page.resistor_spin.setValue(R_OHM / share)
        one.go(3)
        assert one.page.gain == pytest.approx(share, abs=0.005)
        assert (WARNING_MARK in one.page.result_label.text()) is marked
        assert _warns(one.page.result_label) is marked

    def test_a_point_that_still_moved_is_named_with_the_fit(
            self, desk: Callable[..., _Desk]) -> None:
        """It was said on its own page, and that is two pages back."""
        one, count = desk("ua"), [0]
        one.go(2)

        def misread(_name: str, value: int) -> int:
            count[0] += 1
            return value + count[0] % 40

        one.tester.misread = misread
        one.page.measure_btn.click()
        assert not one.page.dev_stats["still"]
        one.page.meter_spin.setValue(250.0)
        one.press(NEXT)
        warning = warned(t("cal.Wiz_point_moving",
                           point=t("cal.Wiz_high_point")))
        assert warning in one.page.read_label.text().splitlines()
        assert _warns(one.page.read_label)
        one.tester.misread = lambda _name, value: value
        one.press(BACK)
        one.take_the_point()
        one.press(NEXT)
        assert one.page.read_label.styleSheet() == ""

    @pytest.mark.parametrize("stitched", (False, True))
    @pytest.mark.parametrize("share, marked", (
        (0.88, True), (1.14, True), (0.96, False)))
    def test_so_is_one_of_the_higher_range(
            self, desk: Callable[..., _Desk], share: float,
            marked: bool, stitched: bool) -> None:
        one = desk(CHANNEL_IA_HIGH)
        one.tester.misread = lambda name, value: (
            round(value * share)
            if (name, one.tester._fake_range) == ("Ia", IA_RANGE_200MA)
            else value)
        one.go(3)
        one.page.run_btn.click()
        one.page.skip_cb.setChecked(not stitched)
        one.press(NEXT)
        assert ("stitch" in one.page._quality) is stitched
        assert (WARNING_MARK in one.page.result_label.text()) is marked
        assert _warns(one.page.result_label) is marked

    @pytest.mark.parametrize("typed", ("8.2", "8,2"))
    def test_kilohms_typed_for_ohms_are_refused_with_words(
            self, desk: Callable[..., _Desk], typed: str) -> None:
        """The advice is in kOhm and the field in Ohm. It did not take the
        figure, went back to 10 000, and the fit came out 18 % off, within
        the bounds."""
        one = desk(CHANNEL_IA_LOW)
        one.type(one.page.resistor_spin, typed)
        one.press(NEXT)
        assert one.at == 0 and one.page.resistor_spin.value() == 8.2
        assert one.page.problem_label.text() == t(
            "cal.Wiz_resistor_too_small", resistor="8.2", v="30", i="3659",
            r_min="6", r_max="22")
        assert one.page.preview_label.text() == ""

    @pytest.mark.parametrize("ohm, w, words", (
        (2_300.0, 25.0, "cal.Wiz_resistor_too_small"),
        (3_000.0, 25.0, "cal.Wiz_resistor_unusable"),
        (10_000_000.0, 25.0, "cal.Wiz_resistor_unusable"),
        # (the rating holds the point back)
        (8_400.0, 0.5, "cal.Wiz_resistor_unusable")))
    def test_what_is_wrong_with_a_resistor_is_said_of_it(
            self, desk: Callable[..., _Desk], ohm: float, w: float,
            words: str) -> None:
        """(Ten megohms were "too little".)"""
        one = desk(CHANNEL_IA_LOW)
        one.page.resistor_spin.setValue(ohm)
        one.page.power_spin.setValue(w)
        said = one.page.problem_label.text()
        head = t(words, resistor="|", i_low="", i_high="", span="", v="",
                 i="", r_min="", r_max="", power="").split("|")
        assert said.startswith(head[0] + f"{ohm:.0f}" + head[1][:8])
        assert bool(one.page.preview_label.text()) is (
            words != "cal.Wiz_resistor_too_small")
        one.press(NEXT)
        assert one.at == 0

    @pytest.mark.parametrize("low, high, accepted", (
        ("80", "84", False), ("84", "80", False), ("45", "100", True),
        ("100", "45", True),
        # 4 mA apart is as near as two points may come
        ("60", "94", True), ("60", "93", False)))
    def test_two_points_of_ones_own_have_to_stand_apart(
            self, desk: Callable[..., _Desk], low: str, high: str,
            accepted: bool) -> None:
        """80 and 84 V, half a milliampere between them: an error of a
        hundredth was one of two per cent in the slope."""
        one = desk(CHANNEL_IA_LOW)
        for page, volts in ((1, low), (2, high)):
            one.go(page)
            one.set(volts)
        one.go(3)
        result = one.page
        assert result._ok is accepted
        assert result.apply_cb.isEnabled() is accepted
        assert _warns(result.result_label) is not accepted
        if not accepted:
            got = abs(float(high) - float(low)) / R_OHM * 1000.0
            assert result.result_label.text() == t(
                "cal.Wiz_read_error", error=t(
                    "cal.Wiz_points_too_close", got=f"{got:.1f}", span="4"))

    @pytest.mark.parametrize("ohm", (6_800.0, 8_400.0, 10_000.0))
    @pytest.mark.parametrize("channel", CURRENTS)
    def test_the_points_of_the_rule_are_never_too_close(
            self, desk: Callable[..., _Desk], channel: str,
            ohm: float) -> None:
        """... for the resistors the page recommends for everything, and a
        source that gives a tenth less than it is told."""
        one = desk(channel)
        one.page.resistor_spin.setValue(ohm)
        one.tester.ohm, one.tester.gives = ohm, 0.9
        one.go(3)
        if isinstance(one.page, RangeStitchPage):
            one.page.skip_cb.setChecked(True)
            one.press(NEXT)
        assert one.at == one.last
        assert one.page._ok, one.page.result_label.text()


class TestTheReadingOfThisMoment:

    @pytest.mark.parametrize("channel", ("ua", CHANNEL_IA_LOW))
    def test_goes_on_after_a_measurement_and_ends_with_the_page(
            self, desk: Callable[..., _Desk], channel: str) -> None:
        one = desk(channel)
        one.go(1)
        page = one.page
        one.take_the_point()
        assert page._poll_timer.isActive()
        one.press(NEXT)
        assert not page._poll_timer.isActive()
        assert one.page._poll_timer.isActive()

    @pytest.mark.parametrize("channel", ("ua", CHANNEL_IA_LOW))
    def test_a_page_come_back_to_shows_no_old_one(
            self, desk: Callable[..., _Desk], channel: str) -> None:
        one = desk(channel)
        one.go(1)
        page = one.page
        one.take_the_point()
        assert page.live_label.text()
        one.press(NEXT)
        one.press(BACK)
        assert one.page is page and page.live_label.text() == ""

    #: what a port in trouble says, and what the page does: an answer lost
    #: or spoiled is told in its own words, the rest in those of the port
    TROUBLES = ((_spoiled, "cal.Wiz_bad_answer"), (TimeoutError, None),
                (RuntimeError, None), (SerialException, None))

    @pytest.mark.parametrize("trouble, words", TROUBLES)
    def test_a_measurement_the_port_spoils_says_so(
            self, desk: Callable[..., _Desk], trouble: Callable[[str], Exception],
            words: Optional[str], caplog: pytest.LogCaptureFixture) -> None:
        """("Invalid response: ''", it said in every language. What the port
        said goes into the log.)"""
        one = desk("ua")
        one.go(1)
        one.tester.silent, one.tester.trouble = True, trouble
        one.page.measure_btn.click()
        assert not one.page.dev_stats
        assert one.page.dev_label.text() == t(
            "cal.Wiz_no_good_answer", error=t(words) if words else "no answer")
        assert _warns(one.page.dev_label)
        assert "ua was not measured: no answer" in caplog.text

    @pytest.mark.parametrize("trouble, words", TROUBLES)
    def test_so_does_a_stitch(
            self, desk: Callable[..., _Desk], trouble: Callable[[str], Exception],
            words: Optional[str]) -> None:
        one = desk(CHANNEL_IA_HIGH)
        one.go(3)

        def spoiled(_name: str, _value: int) -> int:
            raise trouble("no answer")

        one.tester.misread = spoiled
        one.page.run_btn.click()
        assert one.page.result_label.text().splitlines()[0] == t(
            "cal.Wiz_not_stitched", error=t(words) if words else "no answer")
        assert one.tester.holds == SAFE

    @pytest.mark.parametrize("trouble", (
        TimeoutError, ValueError, RuntimeError, SerialException))
    @pytest.mark.parametrize("channel", ("ua", CHANNEL_IA_LOW))
    def test_a_silent_tester_leaves_no_old_figure(
            self, desk: Callable[..., _Desk], channel: str,
            trouble: type) -> None:
        one = desk(channel)
        one.go(1)
        one.tester.trouble = trouble
        one.page._poll_live()
        read = one.page.live_label.text()
        assert read and read != t("live.No_answer_tag")
        one.tester.silent = True
        one.page._poll_live()
        assert one.page.live_label.text() == t("live.No_answer_tag")
        one.tester.silent = False
        one.page._poll_live()
        assert one.page.live_label.text() == read


class TestTheTabOpensItFromZero:
    """The wizard drives one output; what Manual left on the others would
    stay beside it, over a page that asks to connect the leads."""

    @pytest.fixture
    def opened(self, qapp: QApplication, told: List[str],
               monkeypatch: pytest.MonkeyPatch) -> Iterator[SimpleNamespace]:
        tester = _Tester()
        tester.holds.update(Ua=250, Ug2=240, Ug1=730, Uh=63)
        outcomes: List[ResetOutcome] = []
        config = AppConfig()
        tab = CalibrationTab(
            get_client=lambda: tester, get_calibration=CalibrationData,
            app_config=config,
            on_reset_outcome=outcomes.append, get_write_locked=lambda: False, get_hw_busy=lambda: None)
        tab.coeff_table.setCurrentCell(
            _CHANNEL_ROWS.index(("ua", CAL_READ)), 0)
        seen: List[Tuple[Dict[str, int], str]] = []

        def look(wizard: CalibrationWizard) -> int:
            wizard.show()
            seen.append((dict(tester.holds),
                         wizard.currentPage().outputs_note.text()))
            wizard.hide()
            return 0

        monkeypatch.setattr(CalibrationWizard, "exec", look)
        yield SimpleNamespace(tester=tester, tab=tab, outcomes=outcomes,
                              seen=seen, config=config)
        tab.close()

    @pytest.mark.parametrize("channel", CHANNELS)
    def test_every_output_is_off(self, opened: SimpleNamespace, channel: str) -> None:
        """The heater among them, whatever is to be calibrated: the page asks
        for the tube to be taken out, and one forgotten there on 6.3 V stood at
        35 W of 9.6 in the place of a resistor."""
        opened.tab.coeff_table.setCurrentCell(
            _CHANNEL_ROWS.index((channel, CAL_READ)), 0)
        opened.tab._start_wizard()
        assert [holds for holds, _said in opened.seen] == [{**SAFE, "Uh": 0}]
        # the screen before the anode: a tube left in the socket would take
        # its whole current there
        assert opened.tester.told == [(name, SAFE[name]) for name in OUTPUTS]
        assert opened.outcomes == [ResetOutcome(zeroed=OUTPUTS)]

    def test_the_first_page_names_the_bias_the_tab_resets_to(
            self, opened: SimpleNamespace) -> None:
        opened.config.ug1_after_stop = -18.0
        opened.tab.coeff_table.setCurrentCell(
            _CHANNEL_ROWS.index((CHANNEL_IA_LOW, CAL_READ)), 0)
        opened.tab._start_wizard()
        (holds, said), = opened.seen
        assert holds["Ug1"] == encode_ug1(18.0)
        assert "UG1 = \u221218 V" in said

    @pytest.mark.parametrize("trouble, left", (
        ("refuses", (*HV_OUTPUTS, "Uh")),       # (Ih stands at nought as it is)
        ("silent", OUTPUTS), ("loses", ("Ua",))))
    def test_it_is_not_opened_over_outputs_that_may_be_live(
            self, opened: SimpleNamespace, told: List[str], trouble: str,
            left: Tuple[str, ...]) -> None:
        """It opened over a tester that was off the line, 250 V on it, and
        its first page said 0 V."""
        setattr(opened.tester, trouble,
                True if trouble != "loses" else lambda name: name == "Ua")
        opened.tab._start_wizard()
        assert opened.seen == []
        assert told == [t("cal.Wiz_reset_failed", channels=", ".join(left))]
        assert opened.outcomes[-1].failed == left


class TestWhatThePagesSay:

    @staticmethod
    def _squeezed(one: _Desk) -> List[str]:
        """The texts on the screen that have not the height they need, and
        the page whose rows stand on one another."""
        for _ in range(4):              # (a text asks, the window answers)
            QApplication.processEvents()
        page = one.page
        cut = [label.text() for label in page.findChildren(QLabel)
               if label.isVisibleTo(page) and label.text()
               and label.wordWrap()
               and label.height() < label.heightForWidth(label.width())]
        wide = [label.text() for label in page.findChildren(QLabel)
                if label.isVisibleTo(page) and not label.wordWrap()
                and label.width() < label.sizeHint().width()]
        if page.layout().totalMinimumSize().height() > page.height():
            cut.append("the page itself")
        return cut + wide

    @pytest.mark.parametrize("locale", available_locales())
    @pytest.mark.parametrize("channel", CHANNELS)
    def test_every_text_is_seen_whole(
            self, desk: Callable[..., _Desk], channel: str, locale: str,
            monkeypatch: pytest.MonkeyPatch) -> None:
        """The advice on the resistor ended in the middle of a word, and the
        part about one resistor for all was not there at all."""
        translated = translator_for(locale)
        _speak(monkeypatch, translated)
        one = desk(channel)
        for page in range(one.last + 1):
            one.go(page)
            assert self._squeezed(one) == [], page

    @pytest.mark.parametrize("locale", available_locales())
    def test_so_are_the_words_about_what_went_wrong(
            self, desk: Callable[..., _Desk], locale: str,
            monkeypatch: pytest.MonkeyPatch) -> None:
        """A voltage refused, gone, too much for the resistor; a reset that
        did not get through; a reading that does not come to rest; no
        resistor, a correction that is too large to be true."""
        translated = translator_for(locale)
        _speak(monkeypatch, translated)
        monkeypatch.setattr("app.trip_words.t", translated)
        one = desk("ug2")
        one.go(1)
        one.tester.refuses = True
        one.press(BACK)
        assert _warns(one.page.outputs_note) and self._squeezed(one) == []
        one.press(NEXT)
        assert _warns(one.page.info_label) and self._squeezed(one) == []
        one.tester.refuses = False
        one.tester.error = sum(mask for mask, _short, _key in ERR_FLAGS)
        one.press(BACK)
        one.press(NEXT)
        assert translated(ERR_FLAGS[-1][2]) in one.page.info_label.text()
        assert self._squeezed(one) == []
        one.tester.error = 0
        one.press(BACK)
        for page in (1, 2):
            one.go(page)
            one.take_the_point()
            one.page.meter_spin.setValue(one.page.meter_spin.value() * 1.12)
            one.press(NEXT)
        assert WARNING_MARK in one.page.read_label.text()
        assert self._squeezed(one) == []
        one = desk(CHANNEL_IA_HIGH, resistor_ohm=0.0)
        assert one.page.problem_label.text() and self._squeezed(one) == []
        one.tester.ohm = 2_000.0
        one.page.resistor_spin.setValue(2_000.0)
        one.page.power_spin.setValue(12.5)
        one.go(1)
        one.tester.on_read = lambda: one.tester.holds.update(
            Ua=one.tester.holds["Ua"] + 1)
        monkeypatch.setattr(calibration_pages, "lost", lambda *_asked: None)
        one.page.measure_btn.click()
        one.tester.on_read = None
        assert WARNING_MARK in one.page.dev_label.text()
        one.type(one.page.src_spin, "290")
        assert WARNING_MARK in one.page.source_preview.text()
        assert self._squeezed(one) == []
        one.tester.loses = lambda _name: True
        one.tester.error = sum(mask for mask, _short, _key in ERR_FLAGS)
        one.page._close_the_point(one.page._it_went("Ua"))
        assert len(one.page.info_label.text().splitlines()) == 4
        assert self._squeezed(one) == []
        one.tester.loses = lambda _name: False
        one.tester.error = 0
        one.tester.ohm = R_OHM
        one = desk(CHANNEL_IA_HIGH)
        one.go(3)
        one.tester.on_read = one.tester.trip
        monkeypatch.undo()
        _speak(monkeypatch, translated)
        monkeypatch.setattr(calibration_pages.time, "sleep", lambda _s: None)
        one.page.run_btn.click()
        assert translated("cal.Wiz_stitch_again") in (
            one.page.result_label.text())
        assert self._squeezed(one) == []

    def test_a_text_that_grows_on_the_page_gets_its_room(
            self, desk: Callable[..., _Desk]) -> None:
        one = desk(CHANNEL_IA_HIGH)
        assert self._squeezed(one) == []
        before = one.wizard.height()
        one.page.power_spin.setValue(5.0)       # the rating holds the point
        one.page.resistor_spin.setValue(20_000.0)           # and no fit
        assert one.page.problem_label.text()
        assert self._squeezed(one) == []
        assert one.wizard.height() > before
        # ... and one that is gone gives its room back
        one.page.resistor_spin.setValue(R_OHM)
        one.page.power_spin.setValue(R_W)
        assert one.page.problem_label.text() == ""
        assert one.page.problem_label.minimumHeight() == 0

    @pytest.mark.parametrize("channel", CHANNELS)
    def test_every_control_explains_itself(
            self, desk: Callable[..., _Desk], channel: str) -> None:
        one = desk(channel)
        for page in one.wizard.pageIds():
            assert tooltip_complaints(one.wizard.page(page)) == []
        one.press(NEXT)                 # (there is no way back before it)
        said = {one.wizard.button(which).toolTip()
                for which in (NEXT, BACK, CANCEL, FINISH)}
        assert said == {t("tip.Cal_wiz_next"), t("tip.Cal_wiz_back"),
                        t("tip.Cal_wiz_cancel"), t("tip.Cal_wiz_finish")}

    #: the high point of each voltage (``_VOLTAGE_HIGH``): twice the
    #: heater of most tubes
    HIGH = {"ua": "UA = 250 V", "ug2": "UG2 = 250 V",
            "ug1": "UG1 = \u221220 V", "uh": "UH = 12 V", "ih": "IH = 2 A"}

    @pytest.mark.parametrize("channel", CHANNELS)
    def test_the_preparation_asks_for_an_empty_socket(
            self, desk: Callable[..., _Desk], channel: str) -> None:
        one = desk(channel)
        labels = one.page.findChildren(QLabel)
        said = [label.text() for label in labels]
        if channel in CURRENTS:
            assert t("cal.Wiz_grid_note") in said
            return
        asked = t("cal.Wiz_no_tube", high=self.HIGH[channel])
        assert asked in said and _warns(labels[said.index(asked)])
        one.go(2)
        output = channel.capitalize()
        decode = {"ug1": decode_ug1, "uh": decode_uh, "ih": decode_ih}.get(
            channel, float)
        shown = self.HIGH[channel].split()[2].replace("\u2212", "-")
        assert decode(one.tester.holds[output]) == float(shown)

    #: what a reset leaves on the outputs of each wizard (``SAFE``)
    STANDS = {
        "ua": "UA = 0 V", "ug2": "UG2 = 0 V", "ug1": "UG1 = \u221224 V",
        "uh": "UH = 0 V, IH = 0 A", "ih": "IH = 0 A, UH = 0 V",
        CHANNEL_IA_LOW: "UA = 0 V, UG1 = \u221224 V",
        CHANNEL_IA_HIGH: "UA = 0 V, UG1 = \u221224 V",
        "ig2": "UG2 = 0 V, UG1 = \u221224 V",
    }

    @pytest.mark.parametrize("channel", CHANNELS)
    def test_the_preparation_says_what_stands_on_the_outputs(
            self, desk: Callable[..., _Desk], channel: str) -> None:
        """"Off" was said of a grid that stands at its lock."""
        labels = desk(channel).page.findChildren(QLabel)
        assert t("cal.Wiz_outputs_off", outputs=self.STANDS[channel]) in [
            label.text() for label in labels]

    @pytest.mark.parametrize("channel", CHANNELS)
    def test_so_does_every_page_that_tells_of_a_reset(
            self, desk: Callable[..., _Desk], channel: str) -> None:
        """What the tester has confirmed is named: each output and what
        stands on it."""
        reset = t("cal.Wiz_outputs_were_reset", outputs=self.STANDS[channel])
        one = desk(channel)
        one.go(1)
        one.tester.error = OVER_IA
        one.page._close_the_point(one.page._it_went("Ua"))
        assert reset in one.page.info_label.text().splitlines()
        one.tester.error = 0
        one.press(BACK)
        one.go(one.last)
        assert one.page.outputs_note.text() == reset
