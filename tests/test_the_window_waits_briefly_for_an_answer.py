"""A button that asks the tester something holds the window until the answer has
come, and the emergency stop is not heard meanwhile: from a tester that has
fallen silent it asks once, and briefly.

After "Read all" the voltages went off 1.2 s late, after "Take a point" up to
4.8, after the start of a scan 4.4. The threads that measure have the time to
ask again; the thread of the window has not.
"""
from __future__ import annotations

import threading
import time
from typing import Callable, Dict, Iterator, List, Tuple

import pytest
from PySide6.QtWidgets import QMessageBox

from app.main_window import MainWindow
from lm19.protocol import ANSWER_TO_THE_WINDOW_S, PARAM_UA, LM19Serial, WireTaken
from lm19.scan.events import CURVE_OUTCOMES_KEY, CURVE_STATUS_COMPLETED, CURVE_STATUS_PA_PARTIAL
from lm19.simulator.faults import COMM_FAULT_SILENCE, UNTIL_CLEARED, FaultInjection
from lm19.simulator.session import SimulatorSession
from tests._at_the_window import Questions, put_on, stands, start_a_short_scan
from tests._sim_rig import time_passes, wait_for


SILENCE = FaultInjection(comm_fault=COMM_FAULT_SILENCE, comm_remaining=UNTIL_CLEARED)
# (what the window does besides: a box answered, a table filled, the zeros sent)
AND_THE_REST_S = 0.6


def _quick_test(window: MainWindow) -> None:
    window.health_tab.tube_combo.setCurrentText("EL84")
    window.health_tab.run.auto_preheat_cb.setChecked(False)
    window.health_tab.run.quick_btn.click()


BUTTONS: Dict[str, Callable[[MainWindow], None]] = {
    "read all": lambda window: window.manual_tab.read_all_btn.click(),
    "take a point": lambda window: window.manual_tab.take_point_btn.click(),
    "apply all": lambda window: window.manual_tab.apply_all_btn.click(),
    "a voltage": lambda window: window.manual_tab.ua_btn.click(),
    "a scan": lambda window: window._run_scan(),
    "S/R/K": lambda window: window._measure_srk(),
    "the quick test": _quick_test,
}


@pytest.fixture
def silent(window: MainWindow, tester: SimulatorSession, told: List[tuple],
           monkeypatch: pytest.MonkeyPatch) -> Iterator[SimulatorSession]:
    """A tester with 250 V on its tube, put on by hand, that has stopped
    answering. Whatever is asked of the user, he does not go on."""
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *_said, **_more: QMessageBox.No))
    window.manual_tab._load_from_lamp()
    put_on(tester, Ug1=1500, Ua=250, Ug2=250)
    # (the poll would read it once more, with the time it has)
    window.conn_mgr.set_poller_active(False)
    tester.set_faults(SILENCE)
    yield tester
    tester.set_faults(FaultInjection())


@pytest.mark.parametrize("button", BUTTONS)
def test_the_stop_comes_right_after_any_button(window: MainWindow, silent: SimulatorSession, button: str) -> None:
    began = time.perf_counter()
    BUTTONS[button](window)
    window._emergency_zero_outputs(confirm=False)
    took = time.perf_counter() - began
    assert (stands(silent)["Ua"], stands(silent)["Ug2"], stands(silent)["Uh"]) == (0, 0, 0)
    assert took < ANSWER_TO_THE_WINDOW_S + AND_THE_REST_S, took


class TestHowLongAnExchangeWaits:

    @staticmethod
    def _link(session: SimulatorSession) -> LM19Serial:
        link = LM19Serial("SIM", read_param_timeout=1.0)
        link.ser = session.open_port()
        return link

    @staticmethod
    def _takes(link: LM19Serial) -> float:
        began = time.perf_counter()
        with pytest.raises(ValueError):
            link.get_param(PARAM_UA, real=True)
        return time.perf_counter() - began

    def test_a_reading_of_the_window_once_and_briefly(self) -> None:
        session = SimulatorSession()
        link = self._link(session)
        session.set_faults(SILENCE)
        with link.reads_first():
            assert self._takes(link) == pytest.approx(ANSWER_TO_THE_WINDOW_S, abs=0.2)

    def test_one_of_the_window_pushes_no_run_aside(self) -> None:
        """... which would take it for a link that has failed."""
        session = SimulatorSession()
        link = self._link(session)
        with link.reads_first():
            others: List[object] = []
            run = threading.Thread(target=lambda: others.append(link.get_param(PARAM_UA, real=True)))
            run.start()
            run.join(5.0)
        assert len(others) == 1

    def test_but_the_poll_gives_way_to_it(self) -> None:
        """A reading of the poll nobody answers held the window for a second."""
        session = SimulatorSession()
        link = self._link(session)
        session.set_faults(SILENCE)
        ended: List[Tuple[type, float]] = []

        def poll() -> None:
            with link.polls():
                try:
                    link.get_snapshot()
                except ValueError as exc:
                    ended.append((type(exc), time.perf_counter()))

        beside = threading.Thread(target=poll)
        beside.start()
        wait_for(lambda: link.tx_bytes > 0, 5.0)
        asked = time.perf_counter()
        with link.reads_first():
            beside.join(5.0)
        ((why, at),) = ended
        assert why is WireTaken and at - asked < 0.3

    def test_one_of_a_run_as_long_as_it_takes(self) -> None:
        """... asked again, too: a lost answer ends no measurement."""
        session = SimulatorSession()
        link = self._link(session)
        session.set_faults(SILENCE)
        assert self._takes(link) > 1.8
        # another thread in a hurry does not make this one brief
        hurry, over = threading.Event(), threading.Event()

        def window() -> None:
            with link.goes_before_readings():
                hurry.set()
                over.wait(5.0)

        beside = threading.Thread(target=window)
        beside.start()
        hurry.wait(5.0)
        assert link._answer_within_s() == link.read_param_timeout
        over.set()
        beside.join()

    @pytest.mark.timeout(60)
    @pytest.mark.parametrize("button", ["take a point", "read all"])
    def test_a_scan_goes_on_under_the_buttons_of_the_manual_tab(
            self, window: MainWindow, tester: SimulatorSession, told: List[tuple], questions: Questions, button: str) -> None:
        """Each of them pushed the scan off the wire, and it took that for a link
        that had gone: "No answer from the tester", a curve lost, or the whole
        run."""
        start_a_short_scan(window)
        presses = 0
        while window.scan_ctrl.scan_in_progress:
            BUTTONS[button](window)
            presses += 1
            time_passes(0.1)
        assert presses > 10
        assert questions.asked == [] and [text for kind, text in told if kind != "information"] == []
        wait_for(lambda: window.records.scan is not None, 5.0)
        assert set(window.records.scan[CURVE_OUTCOMES_KEY]) <= {CURVE_STATUS_COMPLETED, CURVE_STATUS_PA_PARTIAL}

    def test_a_tester_that_answers_is_not_hurried(self, window: MainWindow, tester: SimulatorSession,
                                                  told: List[tuple]) -> None:
        window.manual_tab.read_all_btn.click()
        assert told == [] and window.manual_tab.uh_spin.value() == pytest.approx(6.3, abs=0.15)
        wait_for(lambda: window.conn_mgr.is_connected)
