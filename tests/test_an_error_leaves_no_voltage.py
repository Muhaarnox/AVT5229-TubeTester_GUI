"""An error of the program itself leaves no voltage on the tube.

The tester holds what it was told last. A slot that raises in the middle of the
end of a run, or of the closing of the window, took with it whatever was to
come after it: the reset, the port, the points that were measured.
"""
from __future__ import annotations

import sys
import threading
from operator import attrgetter
from typing import Any, Callable, Dict, Iterator, List
from unittest.mock import MagicMock

import pytest
from PySide6.QtCore import QMetaObject, Qt
from PySide6.QtWidgets import QApplication
from serial import SerialException

from app import main as main_module
from app.main_window import MainWindow
from app.unexpected import UnexpectedErrors
from i18n_setup import t
from lm19.protocol import PARAM_UA, PARAM_UG2, PARAM_UH
from lm19.safe_reset import leave_the_tube_unfed
from lm19.simulator.session import SimulatorSession
from tests._at_the_window import AT_REST, Questions, put_on, stands, start_a_scan
from tests._fake_device import HoldsWhatItIsTold
from tests._sim_rig import wait_for

pytestmark = pytest.mark.usefixtures("qapp", "told")


SCREEN_V, ANODE_V = 200, 250


@pytest.fixture(autouse=True)
def heard(monkeypatch: pytest.MonkeyPatch) -> Iterator[List[str]]:
    """What the errors of the program said, in the place of their boxes."""
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    monkeypatch.setattr(threading, "excepthook", threading.excepthook)
    said: List[str] = []
    errors = UnexpectedErrors()
    monkeypatch.setattr(errors, "_tell", lambda _place, what, _at: said.append(what))
    errors._came.disconnect()
    errors._came.connect(lambda _place, what, _at: said.append(what))
    errors.install()
    yield said


def _fails(*_args: Any, **_more: Any) -> None:
    raise LookupError("no such series")


def _close(window: MainWindow) -> None:
    """As the cross of the window does: from the event loop, where an error of
    ``closeEvent`` goes to the hook and not to the caller."""
    QMetaObject.invokeMethod(window, "close", Qt.ConnectionType.QueuedConnection)
    wait_for(lambda: not window.isVisible(), 8.0)


def _off(tester: SimulatorSession) -> bool:
    return {name: stands(tester)[name] for name in AT_REST} == AT_REST


# What closing a window goes through, by the name of its owner.
OF_THE_CLOSING = (
    "calibration_tab.prompt_save_if_dirty", "_may_close", "_end_the_runs_for_good", "scan_ctrl.shutdown", "srk.shutdown", "health_tab.shutdown",
    "amplifier.optimizer.shutdown", "_heater_goes_with_the_window", "_note_reset_outcome",
    "_tell_what_stays_live", "amplifier.verifier.shutdown")


class TestTheWindowIsClosed:

    @pytest.mark.parametrize("step", OF_THE_CLOSING)
    def test_over_a_voltage(self, window: MainWindow, tester: SimulatorSession, questions: Questions,
                            heard: List[str], monkeypatch: pytest.MonkeyPatch, step: str) -> None:
        questions.answer = t("conn.Close_heater_on")
        window.show()
        put_on(tester, Ug1=700, Ua=ANODE_V, Ug2=SCREEN_V)
        owner, _, name = step.rpartition(".")
        monkeypatch.setattr(attrgetter(owner)(window) if owner else window, name, _fails)
        _close(window)
        assert _off(tester), stands(tester)
        assert not window.conn_mgr.is_connected
        assert any("no such series" in what for what in heard)

    @pytest.mark.parametrize("fails", ["scan_ctrl", "srk", "health_tab"])
    def test_a_run_that_fails_to_end_keeps_no_other_from_it(
            self, window: MainWindow, heard: List[str], monkeypatch: pytest.MonkeyPatch, fails: str) -> None:
        ended: List[str] = []

        def ending(name: str) -> Callable[[], None]:
            def shutdown() -> None:
                ended.append(name)
                if name == fails:
                    _fails()
            return shutdown

        runs = ["scan_ctrl", "srk", "health_tab"]
        for name in runs:
            monkeypatch.setattr(getattr(window, name), "shutdown", ending(name))
        window._end_the_runs_for_good()
        assert ended == runs and any("no such series" in what for what in heard)

    def test_over_a_scan_under_way(self, window: MainWindow, tester: SimulatorSession, questions: Questions,
                                   monkeypatch: pytest.MonkeyPatch) -> None:
        questions.answer = t("conn.Stop_and_close_heater_on")
        window.show()
        start_a_scan(window)
        monkeypatch.setattr(window.srk, "shutdown", _fails)
        _close(window)
        assert _off(tester), stands(tester)
        assert not window.conn_mgr.is_connected

    def test_a_heater_nobody_could_be_asked_about_goes_too(
            self, window: MainWindow, tester: SimulatorSession, questions: Questions,
            monkeypatch: pytest.MonkeyPatch) -> None:
        window.show()
        assert stands(tester)["Uh"] > 0
        monkeypatch.setattr(window, "_may_close", _fails)
        _close(window)
        assert stands(tester)["Uh"] == 0


class TestWhatIsSaidOfTheTesterBesideAnError:
    """What the user is to do depends on what stands on the tube."""

    def test_nothing_of_one_at_rest(self, window: MainWindow, tester: SimulatorSession) -> None:
        assert window.what_stands_on_the_tester() == ""

    def test_the_button_that_takes_a_voltage_off(self, window: MainWindow, tester: SimulatorSession) -> None:
        put_on(tester, Ua=ANODE_V)
        wait_for(lambda: window._volts_seen > 100.0, 5.0)
        assert window.what_stands_on_the_tester() == t("msg.Unexpected_may_be_live", button=t("conn.Reset_all"))

    def test_the_button_that_ends_the_run(self, window: MainWindow, tester: SimulatorSession) -> None:
        start_a_scan(window)
        assert window.what_stands_on_the_tester() == t(
            "msg.Unexpected_run_goes_on", owner=t("conn.Busy_scan"), button=t("action.Stop"))
        window._stop_scan()
        wait_for(lambda: window._hw_busy_reason() is None, 8.0)

    def test_nothing_over_a_closed_port(self, window: MainWindow) -> None:
        window._volts_seen = 250.0
        assert window.what_stands_on_the_tester() == ""

    def test_the_program_hands_it_to_the_message(
            self, window: MainWindow, qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> None:
        made = MagicMock()
        monkeypatch.setattr(main_module, "UnexpectedErrors", lambda _app: made)
        monkeypatch.setattr(main_module, "MainWindow", lambda: window)
        monkeypatch.setattr(main_module, "QApplication", lambda _argv: qapp)
        for name in ("StopInReach", "EndsFromOutside", "configure_application", "translate_qt"):
            monkeypatch.setattr(main_module, name, MagicMock())
        monkeypatch.setattr(main_module, "_setup_logging", lambda: "")
        monkeypatch.setattr(QApplication, "exec", lambda *_args: 0)
        assert main_module.main() == 0
        assert made.of_the_tester == window.what_stands_on_the_tester
        # it goes with the window, and stays with one that stays
        for may_close in (False, True):
            made.put_away.assert_not_called()
            monkeypatch.setattr(window, "_may_close", lambda _may=may_close: _may)
            window.close()
        made.put_away.assert_called_once()


def _scan_to_its_end(window: MainWindow) -> None:
    for name, value in (("ua_start", 50), ("ua_stop", 250), ("ua_step", 50), ("ug1_start", -14),
                        ("ug1_stop", -14), ("ug1_step", 2), ("ug2_start", 200), ("ug2_stop", 200)):
        getattr(window, name).setValue(value)
    window._run_scan()
    wait_for(lambda: not window.scan_in_progress, 9.0)


class TestTheEndOfARun:

    @pytest.fixture
    def saved(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> List[Dict]:
        """The records that go to the disk."""
        kept: List[Dict] = []
        monkeypatch.setattr("app.main_window_scan.save_measurement",
                            lambda _tube, _lamp_id, record: kept.append(record) or tmp_path / "kept.json")
        return kept

    @pytest.mark.parametrize("breaks", [
        lambda window: (window, "_widen_axes_to"),
        lambda window: (window.srk, "compute_from_scan"),
        lambda window: (window.srk, "_label")], ids=["the axes", "its S/R/K", "the line of its S/R/K"])
    def test_a_scan(self, window: MainWindow, tester: SimulatorSession, saved: List[Dict], heard: List[str],
                    monkeypatch: pytest.MonkeyPatch, breaks: Callable[[MainWindow], tuple]) -> None:
        window.srk_measure_separately.setChecked(False)
        monkeypatch.setattr(*breaks(window), _fails)
        _scan_to_its_end(window)
        wait_for(lambda: _off(tester) and bool(saved) and window._hw_busy_reason() is None, 5.0)
        # what was measured is kept, once, and the next scan can be started
        assert len(saved) == 1 and len(saved[0]["points"]) >= 5
        assert window.run_btn.isEnabled() and heard

    def test_an_srk_by_its_button(self, window: MainWindow, tester: SimulatorSession, heard: List[str],
                                  monkeypatch: pytest.MonkeyPatch) -> None:
        window.lamp_combo.setCurrentText("EL84")
        monkeypatch.setattr(window.srk, "_label", _fails)
        window._measure_srk()
        wait_for(lambda: stands(tester)["Ua"] > 0, 5.0)
        wait_for(lambda: _off(tester) and window.measure_srk_btn.isEnabled(), 20.0)
        assert heard

    @pytest.mark.timeout(40)
    def test_an_srk_after_a_scan_leaves_the_scan(
            self, window: MainWindow, tester: SimulatorSession, saved: List[Dict],
            monkeypatch: pytest.MonkeyPatch) -> None:
        """The points of the scan wait for the S/R/K they are to be kept with."""
        window.lamp_combo.setCurrentText("EL84")
        window.srk_measure_separately.setChecked(True)
        window.srk_sweep_cb.setChecked(False)
        window.srk_repeats.setValue(1)
        monkeypatch.setattr(window.srk, "_take_the_results", _fails)
        _scan_to_its_end(window)
        wait_for(lambda: bool(saved) and _off(tester), 25.0)
        assert len(saved) == 1 and len(saved[0]["points"]) >= 5


class TestTheEndOfARun:
    """The last thing a run does with the tester, and what is done before a
    question that waits."""

    def test_both_outputs_are_told_whatever_becomes_of_the_one_before(self) -> None:
        """A tester that takes commands and answers nothing: asked after each of
        them, the anode stood at 250 V because nobody had confirmed the screen."""
        class _Mute(HoldsWhatItIsTold):
            def ask_setpoint(self, name: str) -> int:
                raise SerialException("no answer")

        mute, sound = _Mute(), HoldsWhatItIsTold()
        for tester, confirmed in ((mute, False), (sound, True)):
            tester.sets.update({PARAM_UA: 250, PARAM_UG2: 250, PARAM_UH: 63})
            assert leave_the_tube_unfed(tester) is confirmed
            assert (tester.sets[PARAM_UA], tester.sets[PARAM_UG2], tester.sets[PARAM_UH]) == (0, 0, 63)

