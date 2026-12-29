"""A window opened over the main one does not shut the emergency stop.

With the options of a report open the tube stood under its voltages, and the
button behind them heard no click until they were closed.
"""
from __future__ import annotations

from typing import Callable, List, Optional
from unittest.mock import MagicMock

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QPoint, Qt, QTimer
from PySide6.QtGui import QKeyEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QPushButton, QVBoxLayout, QWidget

from app import main as main_module
from app.main_window import MainWindow
from app.stop_in_reach import StopInReach
from i18n_setup import t
from lm19.simulator.session import SimulatorSession
from tests import _dialog_guard
from tests._at_the_window import put_on, stands, start_a_scan
from tests._sim_rig import wait_for


NATIVE_OFF = Qt.ApplicationAttribute.AA_DontUseNativeDialogs


@pytest.fixture
def in_reach(window: MainWindow, qapp: QApplication) -> StopInReach:
    made = StopInReach(qapp, window.something_is_on, window._on_reset_all_clicked)
    yield made
    qapp.removeEventFilter(made)
    QCoreApplication.setAttribute(NATIVE_OFF, False)


def _button_over(dialog: QDialog) -> Optional[QPushButton]:
    return next((button for button in dialog.findChildren(QPushButton)
                 if button.window() is button and button.isVisible() and button.text() == t("conn.Reset_all")), None)


def _with_a_dialog(window: QWidget, does: Callable[[QDialog], None]) -> None:
    """*does* something while a window stands over the main one, and closes
    it."""
    dialog, failed = QDialog(window), []

    def within() -> None:
        try:
            does(dialog)
        except BaseException as exc:            # (an event loop swallows it)
            failed.append(exc)
        finally:
            dialog.reject()

    QTimer.singleShot(0, within)
    with _dialog_guard.driven():
        dialog.exec()
    if failed:
        raise failed[0]


class TestOverAWindow:

    def test_it_takes_the_voltages_off(self, window: MainWindow, tester: SimulatorSession,
                                       in_reach: StopInReach, told: List[tuple]) -> None:
        start_a_scan(window)
        assert stands(tester)["Ug2"] > 0

        def pressed(dialog: QDialog) -> None:
            wait_for(lambda: _button_over(dialog) is not None, 3.0)
            QTest.mouseClick(_button_over(dialog), Qt.MouseButton.LeftButton)
            assert (stands(tester)["Ua"], stands(tester)["Ug2"], stands(tester)["Uh"]) == (0, 0, 0)
            assert dialog.isVisible()
            # ... and is gone with what it was for
            wait_for(lambda: _button_over(dialog) is None, 3.0)

        _with_a_dialog(window, pressed)

    def test_it_is_there_for_a_voltage_nobody_drives(self, window: MainWindow, tester: SimulatorSession,
                                                     in_reach: StopInReach) -> None:
        def looked(dialog: QDialog) -> None:
            in_reach._look()
            assert _button_over(dialog) is None         # (nothing is on yet)
            put_on(tester, Ug1=1000, Ua=150)
            wait_for(lambda: _button_over(dialog) is not None, 5.0)

        _with_a_dialog(window, looked)
        assert stands(tester)["Ua"] == 150              # (whoever wants it off presses it)

    def test_a_window_opened_over_that_one_has_it_next(
            self, window: MainWindow, qapp: QApplication) -> None:
        """Beside the first, which the second one shuts as well, it heard
        nothing again."""
        in_reach = StopInReach(qapp, lambda: True, lambda: None)

        def another(dialog: QDialog) -> None:
            wait_for(lambda: _button_over(dialog) is not None, 3.0)

            def looked(over: QDialog) -> None:
                wait_for(lambda: _button_over(over) is not None, 3.0)
                stands_over.append(_button_over(dialog).parentWidget() is over)       # (there is one)

            _with_a_dialog(dialog, looked)
            wait_for(lambda: (_button_over(dialog) is not None
                              and _button_over(dialog).parentWidget() is dialog), 3.0)
            stands_over.append(True)

        stands_over: List[bool] = []
        try:
            _with_a_dialog(window, another)
        finally:
            qapp.removeEventFilter(in_reach)
            QCoreApplication.setAttribute(NATIVE_OFF, False)
        assert stands_over == [True, True]

    @pytest.mark.parametrize("has_a_default", [True, False])
    def test_enter_in_the_window_does_not_press_it(self, window: MainWindow, qapp: QApplication,
                                                   has_a_default: bool) -> None:
        """... nor does it where the window has no button of its own for Enter."""
        pressed: List[str] = []
        in_reach = StopInReach(qapp, lambda: True, lambda: pressed.append("stop"))

        def typed(dialog: QDialog) -> None:
            own = QPushButton("own", dialog)
            QVBoxLayout(dialog).addWidget(own)
            own.clicked.connect(lambda: pressed.append("own"))
            wait_for(lambda: _button_over(dialog) is not None, 3.0)
            assert _button_over(dialog).geometry().bottom() < dialog.frameGeometry().top() or (
                _button_over(dialog).geometry().top() > dialog.frameGeometry().bottom())
            own.setAutoDefault(has_a_default)
            own.setDefault(has_a_default)
            QTest.keyClick(dialog, Qt.Key.Key_Return)

        try:
            _with_a_dialog(window, typed)
        finally:
            qapp.removeEventFilter(in_reach)
            QCoreApplication.setAttribute(NATIVE_OFF, False)
        assert pressed == (["own"] if has_a_default else [])


class TestTheKey:
    """The button takes a hand to the mouse and an eye to find it."""

    @pytest.mark.parametrize("field", ["the window", "a field being typed into"])
    def test_does_what_the_button_does(self, window: MainWindow, tester: SimulatorSession, in_reach: StopInReach,
                                       told: List[tuple], field: str) -> None:
        start_a_scan(window)
        assert stands(tester)["Ug2"] > 0
        QTest.keyClick(window if field == "the window" else window.ua_stop, Qt.Key.Key_F12)
        assert (stands(tester)["Ua"], stands(tester)["Ug2"], stands(tester)["Uh"]) == (0, 0, 0)
        assert window.status_label.text() == t("conn.Emergency_stop")

    def test_over_another_window_as_well(self, window: MainWindow, tester: SimulatorSession,
                                         in_reach: StopInReach) -> None:
        put_on(tester, Ug1=1000, Ua=150)
        left: List[int] = []

        def pressed(dialog: QDialog) -> None:
            QTest.keyClick(dialog, Qt.Key.Key_F12)
            assert dialog.isVisible()
            left.append(stands(tester)["Ua"])

        _with_a_dialog(window, pressed)
        assert left == [0]

    @pytest.mark.parametrize("over", ["the window", "a label deep in it"])
    def test_held_down_is_pressed_once(self, window: MainWindow, qapp: QApplication, over: str) -> None:
        """... and no other key does it. (A key a label has no use for goes on to
        what it stands in, and to what that stands in.)"""
        pressed: List[str] = []
        widget = window if over == "the window" else window.srk_label
        in_reach = StopInReach(qapp, lambda: True, lambda: pressed.append("stop"))
        try:
            for held in (False, True, True):
                QApplication.sendEvent(widget, QKeyEvent(
                    QEvent.Type.KeyPress, Qt.Key.Key_F12, Qt.KeyboardModifier.NoModifier, "", held))
            QTest.keyClick(window, Qt.Key.Key_F11)
        finally:
            qapp.removeEventFilter(in_reach)
            QCoreApplication.setAttribute(NATIVE_OFF, False)
        assert pressed == ["stop"]

    def test_is_named_by_the_button(self, window: MainWindow) -> None:
        assert "F12" in window.reset_all_btn.toolTip()


@pytest.mark.parametrize("opens", [
    lambda label: QTest.mouseClick(label, Qt.MouseButton.LeftButton, pos=QPoint(1, 1)),
    lambda label: QTest.keyClick(label, Qt.Key.Key_Space)], ids=["a click", "a key"])
@pytest.mark.parametrize("on", [True, False])
def test_the_windows_of_the_files_are_the_programs_own_meanwhile(
        window: MainWindow, qapp: QApplication, on: bool, opens: Callable[[QWidget], None]) -> None:
    """Over one of the system nothing of the program can stand."""
    in_reach = StopInReach(qapp, lambda: on, lambda: None)
    try:
        opens(window.status_label)
        assert QCoreApplication.testAttribute(NATIVE_OFF) is on
    finally:
        qapp.removeEventFilter(in_reach)
        QCoreApplication.setAttribute(NATIVE_OFF, False)


def test_the_program_starts_with_it(window: MainWindow, monkeypatch: pytest.MonkeyPatch, qapp: QApplication) -> None:
    made: List[tuple] = []
    monkeypatch.setattr(main_module, "MainWindow", lambda: window)
    monkeypatch.setattr(main_module, "StopInReach", lambda *of: made.append(of))
    monkeypatch.setattr(main_module, "EndsFromOutside", MagicMock())
    monkeypatch.setattr(main_module, "QApplication", lambda _argv: qapp)
    monkeypatch.setattr(main_module, "UnexpectedErrors", MagicMock())
    monkeypatch.setattr(main_module, "_setup_logging", lambda: "")
    monkeypatch.setattr(main_module, "configure_application", lambda _app: None)
    monkeypatch.setattr(main_module, "translate_qt", lambda _app, _locale: None)
    monkeypatch.setattr(QApplication, "exec", lambda *_a: 0)
    assert main_module.main() == 0
    assert made == [(qapp, window.something_is_on, window._on_reset_all_clicked)]
