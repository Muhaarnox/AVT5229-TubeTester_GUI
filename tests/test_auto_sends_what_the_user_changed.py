"""The "Auto" tick of a Manual field: what goes to the tester, and when.

A field with the tick commands the tester with no button and no question,
so it may send only what the user meant. Three things sent more:

* digits. Typed with a pause, "-12" put -1 V on the grid on its way — a
  tube with its anode fed, all but fully open;
* a figure left behind. A click on "Reset HV" ends the typing too: the
  outputs were zeroed, and 0.3 s later the typed voltage came back;
* a field filled by the program. "From Lamp" put the screen up before the
  anode — and, of a tube measured on the other anode, left it up with no
  anode at all, the whole cathode current in the screen.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple
from unittest.mock import MagicMock

import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QColor, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QDoubleSpinBox,
    QMenu,
    QPushButton,
    QTabWidget,
    QWidget,
)

from app import manual_chart, manual_tab as manual_tab_module
from app.main_window import MainWindow
from app.manual_tab import _AUTO_APPLY_DELAY_MS, ManualTab
from i18n_setup import available_locales, t, translator_for
from lm19.app_config import AppConfig
from lm19.calibration import CalibrationData
from lm19.config import LampConfig, load_lamps
from lm19.protocol import (
    Snapshot,
    decode_ih,
    decode_ug1,
    decode_uh,
    encode_ih,
    encode_ug1,
    encode_uh,
)
from tests._fake_device import remembers
from tests._main_window import main_window

# the channel of a field and what its raw figure means
CHANNELS: Dict[str, Tuple[str, Callable[[int], float]]] = {
    "ua": ("Ua", float), "ug1": ("Ug1", decode_ug1), "ug2": ("Ug2", float),
    "uh": ("Uh", decode_uh), "ih": ("Ih", decode_ih)}
# what is typed, key by key, and what it would be read as half way
TYPED = {"ua": ("180", 180.0), "ug1": ("-12", -12.0), "ug2": ("210", 210.0),
         "uh": ("12.6", 12.6), "ih": ("1.25", 1.25)}
# what the tester answers when it is read, until it is told another: nothing
# a field starts with
READ = {"Ua": 251, "Ug1": encode_ug1(-7.28), "Ug2": 249,
        "Uh": encode_uh(6.27), "Ih": encode_ih(0.74), "An": 1}


class _Manual:
    """The tab, a tester that remembers, and time that does not pass."""

    def __init__(self, lamp: LampConfig,
                 pages: Optional[QTabWidget] = None) -> None:
        self.sent: List[Tuple[str, int]] = []
        client = MagicMock()
        client.set_param.side_effect = (
            lambda name, value: self.sent.append((name, value)))
        remembers(client)
        client.get_param.side_effect = (
            lambda name, real=False: dict(self.sent).get(name, READ.get(name, 0)))
        client.get_snapshot.return_value = Snapshot(
            ua=250, ug1=encode_ug1(-7.3), ug2=250, uh=encode_uh(6.3),
            ih=encode_ih(0.76), ia=3800, ia_range=1, ig2=450, er=0)
        self.client = client
        self.tab = ManualTab(
            get_client=lambda: client, get_app_config=AppConfig,
            get_calibration=CalibrationData, get_write_locked=lambda: False,
            on_add_to_main_plot=lambda _points: None,
            get_current_lamp=lambda: lamp, get_hw_busy=lambda: None)
        # a field is in the user's hands while it has the focus, and only
        # a window that is the active one has it
        window = self.tab
        if pages is not None:
            window = pages
            pages.addTab(self.tab, "Manual")
            pages.addTab(QWidget(), "another")
        window.show()
        window.activateWindow()
        assert QTest.qWaitForWindowActive(window)
        self.fields = [name[:-len("_auto_cb")] for name in vars(self.tab)
                       if name.endswith("_auto_cb")]

    def spin(self, field: str) -> QDoubleSpinBox:
        return getattr(self.tab, f"{field}_spin")

    def in_use(self, field: str) -> None:
        """The field of a heater channel is off until its mode is on."""
        if field in ("uh", "ih"):
            (self.tab.heater_ih_radio if field == "ih"
             else self.tab.heater_uh_radio).setChecked(True)

    def auto(self, *fields: str) -> None:
        for field in fields:
            self.in_use(field)
            getattr(self.tab, f"{field}_auto_cb").setChecked(True)

    def waiting(self) -> List[str]:
        return [field for field, timer in self.tab._auto_debounce.items()
                if timer.isActive()]

    def time_passes(self) -> List[Tuple[str, int]]:
        """What the fields that wait send once their time is up."""
        self.sent.clear()
        for field in self.waiting():
            timer = self.tab._auto_debounce[field]
            timer.stop()
            timer.timeout.emit()
        return list(self.sent)

    def keys(self, field: str) -> str:
        """The figure as the keys of this system's language give it."""
        return TYPED[field][0].replace(
            ".", self.spin(field).locale().decimalPoint())

    def take(self, field: str) -> QDoubleSpinBox:
        """The field in the user's hands, its figure marked."""
        self.in_use(field)
        spin = self.spin(field)
        spin.setFocus()
        assert spin.hasFocus()
        spin.selectAll()
        return spin

    def type(self, field: str) -> None:
        QTest.keyClicks(self.take(field), self.keys(field))

    def enter(self, field: str) -> None:
        QTest.keyClick(self.spin(field), Qt.Key.Key_Return)


@pytest.fixture(scope="module")
def cards() -> Dict[str, LampConfig]:
    return {lamp.tube_type: lamp for lamp in load_lamps()}


@pytest.fixture
def manual(qapp: QApplication, cards: Dict[str, LampConfig],
           monkeypatch: pytest.MonkeyPatch) -> Iterator[_Manual]:
    monkeypatch.setattr(manual_tab_module, "QMessageBox", MagicMock())
    made = _Manual(cards["EL84"])
    yield made
    made.tab.close()


def test_every_field_with_the_tick_is_tried_here(manual: _Manual) -> None:
    assert set(manual.fields) == set(CHANNELS) == set(TYPED)
    assert set(manual.fields) == set(manual.tab._auto_debounce)


class TestWhatIsTyped:

    @pytest.mark.parametrize("field", CHANNELS)
    def test_digits_on_their_way_are_not_sent(
            self, manual: _Manual, field: str) -> None:
        """Whatever the pause between them: nothing waits to be sent until
        the figure is finished."""
        manual.auto(field)
        meant = TYPED[field][1]
        spin = manual.take(field)
        for key in manual.keys(field):
            QTest.keyClicks(spin, key)
            assert manual.waiting() == []
        manual.enter(field)
        assert manual.waiting() == [field]

        channel, decode = CHANNELS[field]
        sent = dict(manual.time_passes())
        assert decode(sent.pop(channel)) == pytest.approx(meant, abs=0.06)
        # of the heater, the other channel is taken off (one source in it);
        # a voltage for the tube goes to the anode of the switch
        assert sent == {"uh": {"Ih": 0}, "ih": {"Uh": 0}, "ug1": {},
                        "ua": {"An": 1}, "ug2": {"An": 1}}[field]

    def test_the_arrows_send_where_they_stopped(
            self, manual: _Manual) -> None:
        manual.auto("ug1")
        start = manual.take("ug1").value()
        for _ in range(3):
            QTest.keyClick(manual.spin("ug1"), Qt.Key.Key_Down)
        ((channel, raw),) = manual.time_passes()
        assert channel == "Ug1"
        assert decode_ug1(raw) == pytest.approx(start - 0.3, abs=0.03)

    @pytest.mark.parametrize("field", CHANNELS)
    def test_without_the_tick_nothing_is_sent(
            self, manual: _Manual, field: str) -> None:
        manual.auto(*(other for other in CHANNELS
                      if other != field and other not in ("uh", "ih")))
        manual.type(field)
        manual.enter(field)
        assert manual.waiting() == []
        assert manual.spin(field).value() == pytest.approx(TYPED[field][1])

    def test_the_wait_is_the_one_the_tooltip_names(
            self, manual: _Manual) -> None:
        assert {timer.interval() for timer in
                manual.tab._auto_debounce.values()} == {_AUTO_APPLY_DELAY_MS}
        assert all(timer.isSingleShot()
                   for timer in manual.tab._auto_debounce.values())

    def test_taking_a_point_sends_nothing(self, manual: _Manual) -> None:
        """The tooltip used to promise the opposite."""
        manual.auto("ua", "ug1", "ug2", "uh")
        manual.tab._take_point()
        assert len(manual.tab.manual_points) == 1
        assert manual.waiting() == [] and manual.sent == []


def _buttons(tab: ManualTab) -> List[str]:
    """Every button there is on the tab, by the name of its attribute."""
    return sorted(name for name, widget in vars(tab).items()
                  if isinstance(widget, QPushButton))


class TestAFigureLeftBehind:
    """180 typed over the voltage that stands, and no Enter."""

    @staticmethod
    def _click(button: QAbstractButton) -> None:
        assert not button.isHidden()
        # (a tick is hit at its box, not in the middle of the row)
        QTest.mouseClick(button, Qt.MouseButton.LeftButton,
                         pos=QPoint(8, button.height() // 2))

    def test_no_button_of_the_tab_sends_it_along(
            self, qapp: QApplication, cards: Dict[str, LampConfig],
            monkeypatch: pytest.MonkeyPatch) -> None:
        """A click on a button ends the typing. Nothing may follow what
        the button itself does: after a reset it was the voltage."""
        monkeypatch.setattr(manual_tab_module, "QMessageBox", MagicMock())
        no_colour = MagicMock()
        no_colour.getColor.return_value = QColor()
        monkeypatch.setattr(manual_chart, "QColorDialog", no_colour)
        names = _buttons(_Manual(cards["EL84"]).tab)
        assert {"reset_hv_btn", "reset_all_btn", "apply_all_btn", "ua_btn",
                "take_point_btn", "save_btn"} <= set(names)
        for name in names:
            made = _Manual(cards["EL84"])
            monkeypatch.setattr(made.tab, "_heater_ready_or_confirmed",
                                lambda _client: False)
            made.auto("ua", "ug2")
            made.type("ua")
            self._click(getattr(made.tab, name))
            assert made.waiting() == [], name
            if name == "ua_btn":
                # (to the anode of the switch beside it)
                assert made.sent == [("An", 1), ("Ua", 180)]
            else:
                assert ("Ua", 180) not in made.sent, name
            made.tab.close()

    def test_nor_the_tick_taken_off(self, manual: _Manual) -> None:
        manual.auto("ua")
        manual.type("ua")
        self._click(manual.tab.ua_auto_cb)
        assert not manual.tab.ua_auto_cb.isChecked()
        assert manual.waiting() == []

    def test_nor_the_next_field(self, manual: _Manual) -> None:
        manual.auto("ua", "ug1")
        manual.type("ua")
        QTest.keyClick(manual.spin("ua"), Qt.Key.Key_Tab)
        assert not manual.spin("ua").hasFocus()
        assert manual.spin("ua").value() == 180.0
        assert manual.waiting() == []

    def test_nor_another_window(self, manual: _Manual) -> None:
        """"-1" on the way to "-12", and a look at something else."""
        manual.auto("ug1")
        QTest.keyClicks(manual.take("ug1"), "-1")
        manual.tab.clearFocus()
        manual.spin("ug1").clearFocus()
        assert manual.spin("ug1").value() == -1.0
        assert manual.waiting() == []

    def test_nor_a_menu_over_the_field(self, manual: _Manual) -> None:
        """A menu leaves the focus where it was, and the field ends the
        typing all the same."""
        manual.auto("ug1")
        spin = manual.take("ug1")
        QTest.keyClicks(spin, "-1")
        menu = QMenu(manual.tab)
        menu.addAction("Paste")
        menu.popup(QPoint(0, 0))
        QApplication.processEvents()
        assert menu.isVisible() and spin.hasFocus()
        assert spin.value() == -1.0
        assert manual.waiting() == []
        menu.close()

    def test_nor_another_page_of_the_window(
            self, qapp: QApplication, cards: Dict[str, LampConfig]) -> None:
        """A click on a tab takes no focus: the field is hidden with the
        cursor in it, and speaks up as it goes."""
        pages = QTabWidget()
        manual = _Manual(cards["EL84"], pages)
        manual.auto("ug1")
        spin = manual.take("ug1")
        QTest.keyClicks(spin, "-1")
        bar = pages.tabBar()
        QTest.mouseClick(bar, Qt.MouseButton.LeftButton,
                         pos=bar.tabRect(1).center())
        assert pages.currentIndex() == 1 and not spin.isVisible()
        assert spin.value() == -1.0
        assert manual.waiting() == []
        pages.close()

    def test_enter_sends_it_once_the_user_is_back(
            self, manual: _Manual) -> None:
        """Its figure does not change by that, and it is sent all the
        same: Enter says it is the one."""
        manual.auto("ua", "ug1")
        manual.type("ua")
        manual.take("ug1")
        assert manual.waiting() == []
        manual.take("ua")
        manual.enter("ua")
        assert manual.time_passes() == [("An", 1), ("Ua", 180)]


class TestOneStepOfAnArrow:

    @pytest.mark.parametrize("field, figure", (
        ("uh_spin", "uh"), ("ih_spin", "ih")))
    def test_moves_no_heater_by_more_than_a_tenth(
            self, manual: _Manual, field: str, figure: str) -> None:
        """Qt steps by one: 1 A more for a heater of 0.3 A, sent at once."""
        step = getattr(manual.tab, field).singleStep()
        heaters = {getattr(lamp, figure) for lamp in load_lamps()} - {0.0}
        assert 0.0 < step <= 0.1 * min(heaters), (step, min(heaters))


class TestAnEmptyFieldAndAnUnfinishedOne:

    def test_enter_in_a_field_just_emptied_sends_nothing(
            self, manual: _Manual) -> None:
        """Qt puts the figure before back: after a reset that was 250 V on
        the anode for an empty field."""
        manual.auto("ua")
        spin = manual.take("ua")
        was = spin.value()
        QTest.keyClick(spin, Qt.Key.Key_Delete)
        manual.enter("ua")
        assert spin.value() == was
        assert manual.waiting() == []

    def test_a_notch_of_the_wheel_over_a_half_typed_figure(
            self, manual: _Manual) -> None:
        manual.auto("ug1")
        spin = manual.take("ug1")
        QTest.keyClicks(spin, "-1")
        middle = QPointF(spin.rect().center())
        QApplication.sendEvent(spin, QWheelEvent(
            middle, spin.mapToGlobal(middle), QPoint(0, 0), QPoint(0, 120),
            Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase, False))
        assert manual.waiting() == []
        assert spin.lineEdit().text() == "-1"


class TestAChangeThatStillWaits:
    """An arrow pressed a moment ago: its figure is on its way."""

    @pytest.fixture
    def waits(self, manual: _Manual) -> _Manual:
        manual.auto("ua")
        QTest.keyClick(manual.take("ua"), Qt.Key.Key_Up)
        assert manual.waiting() == ["ua"]
        return manual

    @pytest.mark.parametrize("button", ("reset_hv_btn", "reset_all_btn"))
    def test_a_reset_is_the_last_word(
            self, waits: _Manual, button: str) -> None:
        getattr(waits.tab, button).click()
        assert waits.sent and not dict(waits.sent)["Ua"]
        assert waits.waiting() == []

    @pytest.mark.parametrize("answer", (False, True))
    def test_apply_all_sends_everything_or_nothing(
            self, waits: _Manual, answer: bool,
            monkeypatch: pytest.MonkeyPatch) -> None:
        """Its question about the heater may stand for long: nothing goes
        meanwhile, and nothing after a "no"."""
        at_the_question: List[List[str]] = []
        monkeypatch.setattr(
            waits.tab, "_heater_ready_or_confirmed",
            lambda _client: at_the_question.append(waits.waiting()) or answer)
        waits.tab.apply_all_btn.click()
        assert at_the_question == [[]]
        assert waits.waiting() == [] and bool(waits.sent) is answer

    def test_the_tick_taken_off_stops_it(self, waits: _Manual) -> None:
        waits.tab.ua_auto_cb.setChecked(False)
        assert waits.waiting() == []

    def test_another_heater_mode_stops_that_of_the_first(
            self, manual: _Manual) -> None:
        manual.auto("uh")
        QTest.keyClick(manual.take("uh"), Qt.Key.Key_Up)
        assert manual.waiting() == ["uh"]
        manual.tab.heater_ih_radio.setChecked(True)
        assert manual.waiting() == []

    @pytest.mark.parametrize("does", (
        lambda window: window._on_connected("COM1"),
        lambda window: window._on_disconnected(),
        lambda window: window._set_write_controls_locked(True)))
    def test_a_port_opened_or_closed_and_the_emergency_stop(self,
                                                            does: Callable[[MainWindow], None],
                                                            window: MainWindow) -> None:
        """The figure typed for a tester that was not there must not go
        to the one just connected."""
        for timer in window.manual_tab._auto_debounce.values():
            timer.start()
        does(window)
        assert not any(timer.isActive() for timer in
                       window.manual_tab._auto_debounce.values())

    def test_the_emergency_stop_locks_the_writing(
            self, qapp: QApplication,
            monkeypatch: pytest.MonkeyPatch) -> None:
        """... and the emergency stop goes through it: pressed, it drops
        the figures still waiting to be sent."""
        monkeypatch.setattr("app.main_window_connection.QMessageBox.critical",
                            lambda *a, **k: None)
        with main_window() as window:
            client = MagicMock()
            client.is_open.return_value = True
            window.conn_mgr._client = client
            for timer in window.manual_tab._auto_debounce.values():
                timer.start()
            window._on_reset_all_clicked()
            assert window._emergency_lock is True
            assert not window.run_btn.isEnabled()
            assert not any(timer.isActive() for timer in
                           window.manual_tab._auto_debounce.values())
            window._emergency_lock = False


class TestWhatAButtonFills:

    @staticmethod
    def _from_the_card(manual: _Manual) -> None:
        manual.tab.load_lamp_btn.click()

    @staticmethod
    def _read_back(manual: _Manual) -> None:
        manual.tab.read_all_btn.click()

    @staticmethod
    def _a_record_of_health(manual: _Manual) -> None:
        manual.tab.load_from_conditions(
            {"ua": 200.0, "ug1": -3.0, "ug2": 190.0, "uh": 5.0, "an": 1})

    WAYS = (_from_the_card, _read_back, _a_record_of_health)

    @pytest.mark.parametrize("fill", WAYS)
    def test_it_waits_for_apply_all(
            self, manual: _Manual, fill: Any) -> None:
        manual.auto("ua", "ug1", "ug2", "ih", "uh")
        before = {field: manual.spin(field).value() for field in CHANNELS}
        fill.__func__(manual)
        assert {field: manual.spin(field).value()
                for field in CHANNELS} != before, "the fields were filled"
        assert manual.waiting() == []
        assert manual.sent == []

    @pytest.mark.parametrize("fill", WAYS)
    def test_a_change_still_waiting_does_not_send_the_figure_of_the_card(
            self, manual: _Manual, fill: Any) -> None:
        """The field the user changed a moment ago has another figure in
        it by the time its wait is over."""
        manual.auto("ua")
        QTest.keyClick(manual.take("ua"), Qt.Key.Key_Up)
        assert manual.waiting() == ["ua"]
        fill.__func__(manual)
        assert manual.waiting() == []

    @pytest.mark.parametrize("fill", WAYS)
    def test_nor_with_the_field_in_hand(
            self, manual: _Manual, fill: Any) -> None:
        """A button does not take the focus on every system."""
        manual.auto("ua")
        manual.take("ua")
        fill.__func__(manual)
        assert manual.spin("ua").hasFocus()
        assert manual.waiting() == []

    @pytest.mark.parametrize("fill", WAYS)
    def test_the_next_change_of_the_user_goes_as_before(
            self, manual: _Manual, fill: Any) -> None:
        manual.auto("ua")
        fill.__func__(manual)
        QTest.keyClick(manual.take("ua"), Qt.Key.Key_Up)
        assert manual.waiting() == ["ua"]

    def test_a_reading_that_fails_half_way_sends_nothing_either(
            self, manual: _Manual) -> None:
        """... and leaves the tick at work."""
        def _a_wire_that_breaks(name: str) -> int:
            if name == "Ug2":
                raise TimeoutError("no answer")
            return READ[name]

        manual.auto("ua", "ug1", "ug2")
        manual.client.ask_setpoint.side_effect = _a_wire_that_breaks
        manual.tab._read_all()
        assert manual.spin("ua").value() == READ["Ua"]
        assert manual.waiting() == []
        QTest.keyClick(manual.take("ua"), Qt.Key.Key_Up)
        assert manual.waiting() == ["ua"]

    def test_apply_all_sends_a_card_the_anode_under_no_voltage_and_the_screen_last(
            self, qapp: QApplication, cards: Dict[str, LampConfig],
            monkeypatch: pytest.MonkeyPatch) -> None:
        """The button the filled fields wait for, with a pentode measured
        on the second anode."""
        monkeypatch.setattr(manual_tab_module, "QMessageBox", MagicMock())
        lamp = next(card for card in cards.values()
                    if card.measuring_anode == 2 and not card.is_triode)
        made = _Manual(lamp)
        monkeypatch.setattr(made.tab, "_heater_ready_or_confirmed",
                            lambda _client: True)
        made.auto("ua", "ug1", "ug2", "uh")
        made.tab.load_lamp_btn.click()
        made.tab.apply_all_btn.click()
        assert made.sent[:3] == [("Ug2", 0), ("Ua", 0), ("An", 2)]
        assert [name for name, value in made.sent if value][-3:] == [
            "Ug1", "Ua", "Ug2"]
        made.tab.close()


class TestWhatTheTooltipsSay:

    PLACE = "%{"

    def test_the_tick_names_the_wait_and_the_buttons(
            self, manual: _Manual) -> None:
        said = {getattr(manual.tab, f"{field}_auto_cb").toolTip()
                for field in manual.fields}
        assert len(said) == 1
        (text,) = said
        assert f"{_AUTO_APPLY_DELAY_MS / 1000:g} s" in text
        for name in (manual.tab.load_lamp_btn.text(),
                     manual.tab.read_all_btn.text(),
                     manual.tab.apply_all_btn.text(), t("tab.Health")):
            assert name in text
        assert self.PLACE not in text

    @pytest.mark.parametrize("button", ("load_lamp_btn", "read_all_btn"))
    def test_a_button_that_fills_says_who_sends(
            self, manual: _Manual, button: str) -> None:
        text = getattr(manual.tab, button).toolTip()
        assert manual.tab.apply_all_btn.text() in text
        assert self.PLACE not in text

    def test_every_language_says_it_in_the_words_of_its_buttons(self) -> None:
        for code in available_locales():
            tr = translator_for(code)
            words = {"from_lamp": tr("manual.From_Lamp"),
                     "read_all": tr("manual.Read_All"),
                     "health": tr("tab.Health"),
                     "apply_all": tr("manual.Apply_All")}
            text = tr("tip.Manual_auto_apply", delay="0.3", **words)
            assert all(word in text for word in words.values()), code
            assert self.PLACE not in text
