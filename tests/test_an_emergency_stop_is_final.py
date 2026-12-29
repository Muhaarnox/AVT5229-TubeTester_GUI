"""After an emergency stop nothing is left on, whatever a run was doing.

The stop zeroes the outputs on the thread of the window and tells the runs to
stop; a run asks whether to stop before each setpoint it sends. Two holes were
left. A scan sent its heater without asking: pressed within some 40 ms of "Run
scan", the stop was followed by the 6.3 V of the scan, under the word
"stopped". And a run that had just asked sends its setpoint after the zeros,
whatever it asks: once no run is left, the outputs are zeroed again.
"""
from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any, Iterator, List, Optional
from unittest.mock import MagicMock, patch

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from app.main_window import MainWindow
from app.workers import ScanWorker
from i18n_setup import t
from lm19.constants import SIMULATED_PORT
from lm19.protocol import PARAM_AN, LM19Serial, encode_ih, encode_ug1, encode_uh
from lm19.safe_reset import HV_OUTPUTS, ResetOutcome, outputs_to_reset, zero_outputs
from lm19.scan import ScanRange, run_scan
from lm19.scan.exceptions import HeaterNotHeldError, ProtectionError
from lm19.scan.io import command_heater
from lm19.scan.protection import _restore_heater_and_wait
from lm19.simulator.session import SimulatorSession
from tests._fake_device import FIRST_ANODE, HoldsWhatItIsTold
from tests.scan_test_helpers import (
    _get_param_default,
    _make_mock_client,
    _make_scan_settings,
)
from tests.test_heater_of_the_tube import _Heater

pytestmark = pytest.mark.usefixtures("qapp")


UH, IH = 6.3, 0.3
OFF = {"Uh": 0, "Ih": 0}


def _heater(client: Any) -> dict:
    return {name: client.sets[name] for name in OFF}


class TestTheHeaterIsNotSetAfterAStop:

    @pytest.mark.parametrize("uh, ih, own, code", [
        (UH, 0.0, "Uh", encode_uh(UH)), (0.0, IH, "Ih", encode_ih(IH))])
    def test_by_the_command(self, uh: float, ih: float, own: str, code: int) -> None:
        stopped, going_on = _Heater(), _Heater()
        command_heater(stopped, uh, ih, stop=lambda: True)
        command_heater(going_on, uh, ih, stop=lambda: False)
        assert _heater(stopped) == OFF
        assert going_on.sets[own] == code

    def test_asked_between_the_two_channels(self) -> None:
        """The stop comes while the other channel is being released."""
        client = _Heater()
        command_heater(client, UH, 0.0, stop=lambda: bool(client.writes))
        assert client.writes == [("Ih", 0)]

    @pytest.mark.parametrize("uh, ih", [(UH, 0.0), (0.0, IH)])
    def test_by_a_scan_that_is_stopped_at_its_start(self, uh: float, ih: float) -> None:
        """The emergency stop, between the first two commands of the scan."""
        client = _make_mock_client(_get_param_default())
        state = SimpleNamespace(stopped=False, sets=dict(OFF))

        def set_param(name: str, value: int, *_more: Any) -> None:
            state.sets[name] = value
            if name == "An":
                state.stopped = True
                zero_outputs(SimpleNamespace(set_param=state.sets.__setitem__), -24.0, confirm=False)

        client.set_param.side_effect = set_param
        with patch("time.sleep"):
            points = run_scan(client, _make_scan_settings(
                uh=uh, ih=ih, ua=ScanRange(100, 100, 0)), stop=lambda: state.stopped)
        assert points == [] and _heater(state) == OFF
        assert state.sets["Ua"] == state.sets["Ug2"] == 0

    def test_by_the_restore_after_a_trip(self) -> None:
        client = _Heater()
        _restore_heater_and_wait(client, _make_scan_settings(uh=UH, ih=0.0), None,
                                 stop=lambda: True)
        assert _heater(client) == OFF


@pytest.fixture
def window(window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> Iterator[MainWindow]:
    monkeypatch.setattr(QMessageBox, "critical", staticmethod(lambda *a, **k: None))
    window.conn_mgr._client = _Heater()
    yield window
    timer = getattr(window, "_second_pass_timer", None)
    if timer is not None:
        timer.stop()
    for owner in (window.srk, window.health_tab.run):
        owner.worker = None
    window.scan_ctrl._scan_worker = window.scan_ctrl._preheat_worker = None
    window.conn_mgr._client = None


def _run_by(window: Any, owner: str) -> MagicMock:
    """A run that has been told to stop and is still alive."""
    worker = MagicMock()
    worker.isRunning.return_value = True
    if owner in ("scan", "preheat"):
        setattr(window.scan_ctrl, f"_{owner}_worker", worker)
    else:
        (window.srk if owner == "srk" else window.health_tab.run).worker = worker
    return worker


def _waits(window: Any) -> bool:
    timer = getattr(window, "_second_pass_timer", None)
    return timer is not None and timer.isActive()


def _the_second_pass_ends(window: Any) -> None:
    """It is a reset in the background: to its end, and what it came to is
    heard."""
    worker = window.scan_ctrl.reset_worker
    assert worker is not None and worker.wait(5000)
    QApplication.processEvents()


@pytest.mark.smoke_ui
class TestTheSecondPass:

    @pytest.mark.parametrize("owner", ["scan", "preheat", "srk", "health"])
    def test_zeroes_what_a_run_sent_after_the_zeros(self, window: Any, owner: str) -> None:
        client = window.conn_mgr._client
        worker = _run_by(window, owner)
        window._on_reset_all_clicked()
        worker.stop.assert_called()
        assert _waits(window) and _heater(client) == OFF
        client.set_param("Uh", encode_uh(UH))               # it had asked just before
        client.set_param("Ua", 250)
        sent = len(client.writes)
        window._second_pass_of_the_stop()
        assert len(client.writes) == sent and _waits(window)        # it is still alive
        worker.isRunning.return_value = False
        window._second_pass_of_the_stop()
        _the_second_pass_ends(window)
        assert _heater(client) == OFF and client.sets["Ua"] == 0
        assert client.sets["Ug1"] == encode_ug1(window.app_config.ug1_after_stop)
        assert not _waits(window)

    def test_is_made_by_itself(self, window: Any) -> None:
        worker = _run_by(window, "scan")
        window._on_reset_all_clicked()
        window.conn_mgr._client.set_param("Uh", encode_uh(UH))
        worker.isRunning.return_value = False
        until = time.monotonic() + 3.0
        while _waits(window) and time.monotonic() < until:
            QApplication.processEvents()
            time.sleep(0.01)
        _the_second_pass_ends(window)
        assert _heater(window.conn_mgr._client) == OFF and not _waits(window)

    def test_does_not_wait_for_a_dialog_to_be_closed(
            self, window: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        """The first pass did not reach an output: the dialog that says so
        stands until somebody closes it, and the run goes on under it."""
        waited: List[bool] = []
        monkeypatch.setattr(QMessageBox, "critical", staticmethod(
            lambda *_a, **_k: waited.append(_waits(window))))
        _run_by(window, "scan")
        window.conn_mgr._client.set_param = MagicMock(side_effect=OSError("gone"))
        window._on_reset_all_clicked()
        assert waited == [True]

    def test_waits_for_nobody_when_nothing_runs(self, window: Any) -> None:
        window._on_reset_all_clicked()
        assert not _waits(window)
        _the_second_pass_ends(window)
        assert window.outputs_warning_label.isHidden()

    def test_waits_for_a_reset_it_pushed_aside(self, window: Any) -> None:
        """One that ran for the end of a scan gave the wire up half-way, and
        asked for while it was alive the second pass was none of its own."""
        reset = window.scan_ctrl._reset_worker = MagicMock()
        reset.isRunning.return_value = True
        window._on_reset_all_clicked()
        assert _waits(window) and window.scan_ctrl.reset_worker is reset
        reset.isRunning.return_value = False
        window._second_pass_of_the_stop()
        assert window.scan_ctrl.reset_worker is not reset
        _the_second_pass_ends(window)

    @pytest.mark.parametrize("lost", range(5))
    def test_sends_again_what_got_lost_on_the_way(self, window: Any, lost: int) -> None:
        """The tester drops a command with a spoiled byte without a word:
        "stopped" stood over 250 V."""
        client = window.conn_mgr._client
        client.sets.update(Ua=250, Ug2=250, Ug1=730, Uh=63, Ih=76)
        client.lose_one(after=lost)
        window._on_reset_all_clicked()
        _the_second_pass_ends(window)
        assert len(client.lost) == 1
        assert client.sets == {PARAM_AN: FIRST_ANODE, "Ua": 0, "Ug2": 0, "Uh": 0, "Ih": 0,
                               "Ug1": encode_ug1(window.app_config.ug1_after_stop)}
        assert window.outputs_warning_label.isHidden()

    def test_says_what_the_tester_does_not_confirm(
            self, window: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        """In a dialog, once, with the zeros long sent: nobody knows what
        stands on a tube whose tester is silent."""
        told: List[str] = []
        monkeypatch.setattr(QMessageBox, "critical", staticmethod(
            lambda _parent, _title, text: told.append(text)))
        window.conn_mgr._client.ask_setpoint = MagicMock(side_effect=ValueError("silent"))
        window._on_reset_all_clicked()
        assert told == []
        _the_second_pass_ends(window)
        assert told == [t("msg.Emergency_zero_failed", channels=", ".join(outputs_to_reset(True)))]
        assert window.status_label.text() == t("conn.Emergency_stop")
        window._on_reset_outcome(ResetOutcome(failed=("Ua",)))      # of another reset
        assert len(told) == 1

    def test_is_silent_after_a_first_one_that_said_it(
            self, window: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        told: List[str] = []
        monkeypatch.setattr(QMessageBox, "critical", staticmethod(
            lambda _parent, _title, text: told.append(text)))
        window.conn_mgr._client.set_param = MagicMock(side_effect=OSError("gone"))
        window._on_reset_all_clicked()
        _the_second_pass_ends(window)
        assert len(told) == 1

    @pytest.mark.parametrize("gone", ["unlocked", "closed"])
    def test_ends_with_the_connection(self, window: Any, gone: str) -> None:
        """Another connection is another matter: its heater is wanted. The
        run may hang on for a while."""
        client = window.conn_mgr._client
        _run_by(window, "scan")
        window._on_reset_all_clicked()
        sent = len(client.writes)
        if gone == "unlocked":
            window._emergency_lock = False                  # disconnected, connected
        else:
            client.is_open = lambda: False
        window._second_pass_of_the_stop()
        assert len(client.writes) == sent and not _waits(window)

    def test_outputs_it_could_not_reach_are_named(self, window: Any) -> None:
        """... and those alone: the tester says that the others are at rest."""
        worker = _run_by(window, "scan")
        window._on_reset_all_clicked()
        assert window.outputs_warning_label.isHidden()
        window.conn_mgr._client.set_param("Ua", 250)        # it had asked just before
        worker.isRunning.return_value = False
        window.conn_mgr._client.set_param = MagicMock(side_effect=OSError("gone"))
        window._second_pass_of_the_stop()
        _the_second_pass_ends(window)
        assert not window.outputs_warning_label.isHidden()
        assert window._unreset_outputs.names == ("Ua",)


POINTS = [{"ua": 100.0 + 50.0 * i, "ug1": -10.0, "ug2": 250.0, "ia": 20.0 + i,
           "ig2": 2.0, "uh": UH, "ih": 0.76} for i in range(3)]


@pytest.mark.smoke_ui
class TestAStoppedScanStartsNothing:
    """With S/R/K measured separately the end of a scan begins a measurement
    of its own. After a stop - the emergency one too - that put 240 V on the
    anode and 250 V on the screen again, for up to 23 s."""

    @staticmethod
    def _finish(window: Any, *, locked: bool = False, stopped: bool = False,
                separately: bool = True, ended_by: Optional[Exception] = None) -> Any:
        window.lamp_combo.setCurrentText("EL84")
        window.run_labels.freeze()
        window._scan_run_ctx = window._run_ctx_for_finish()
        window.srk_measure_separately.setChecked(separately)
        window.conn_mgr = MagicMock(is_connected=True, client=HoldsWhatItIsTold())
        window.srk.measure_after_scan = MagicMock()
        window.srk.compute_from_scan = MagicMock()
        window.scan_ctrl.reset_outputs = MagicMock(return_value=None)
        window._emergency_lock = locked
        window.scan_ctrl.scan_was_stopped = stopped
        window._scan_summary = {"curves": [], "ended_by": ended_by}
        window._on_scan_finished([dict(point) for point in POINTS])
        return window.srk

    @pytest.mark.parametrize("how", [
        dict(locked=True), dict(stopped=True), dict(locked=True, stopped=True),
        dict(ended_by=HeaterNotHeldError(6.3, 0.0, by_voltage=True)), dict(ended_by=ProtectionError("OC:Ia", 2)),
        dict(ended_by=TimeoutError("no answer"))])
    def test_its_s_r_k_is_read_off_its_points(self, window: Any, how: dict) -> None:
        srk = self._finish(window, **how)
        srk.measure_after_scan.assert_not_called()
        assert srk.compute_from_scan.call_args.kwargs["note"] == t("srk.Not_measured_after_a_stop")
        assert window.run_btn.isEnabled() is not how.get("locked", False)

    def test_one_that_ran_to_its_end_is_measured(self, window: Any) -> None:
        srk = self._finish(window)
        srk.measure_after_scan.assert_called_once()
        srk.compute_from_scan.assert_not_called()

    @pytest.mark.parametrize("stopped", [False, True])
    def test_one_not_to_be_measured_says_nothing_of_it(self, window: Any, stopped: bool) -> None:
        srk = self._finish(window, stopped=stopped, separately=False)
        srk.measure_after_scan.assert_not_called()
        assert srk.compute_from_scan.call_args.kwargs["note"] == ""

    def test_a_scan_that_fails_under_the_lock_gives_no_button_back(self, window: Any) -> None:
        window.scan_ctrl.reset_outputs = MagicMock(return_value=None)
        for locked in (True, False):
            window._emergency_lock = locked
            window._on_scan_failed("gone")
            assert window.run_btn.isEnabled() is not locked

    @pytest.mark.parametrize("answer", [QMessageBox.Yes, QMessageBox.No, None])
    def test_one_that_failed_is_off_before_anything_is_asked(
            self, window: Any, monkeypatch: pytest.MonkeyPatch, answer: Any) -> None:
        """Whatever the answer, and with no reading to ask about (None): the
        tube stood at 245 V and its screen at 250 V while the question waited."""
        done: List[Any] = []
        window.scan_ctrl.reset_outputs = lambda _client, heater, order=None: done.append(
            outputs_to_reset(heater, order))
        monkeypatch.setattr(window.conn_mgr, "set_poller_active",
                            lambda on: done.append(f"live {on}"))
        for name in ("question", "critical"):
            monkeypatch.setattr(QMessageBox, name, staticmethod(
                lambda *a, **k: (done.append("asked"), answer)[1]))
        window.srk = MagicMock()
        window.plot_mgr.points = [] if answer is None else [
            dict(ua=245.0, ug1=-13.0, ia=33.6, ug2=250.0, ig2=3.8, series_id=0)]
        window.scan_ctrl.points_of_the_run = window.plot_mgr.points
        window._on_scan_failed("the reading is garbled")
        assert done == [HV_OUTPUTS, "live True", "asked"]
        assert window.srk.compute_from_scan.called is (answer == QMessageBox.Yes)

    @pytest.mark.parametrize("end", [
        "to its end", "stopped", "failed, kept", "failed, not kept",
        "the s/r/k after it failed", "the s/r/k after it stopped"])
    def test_however_it_ends_one_reset_is_asked_for(
            self, window: Any, monkeypatch: pytest.MonkeyPatch, end: str) -> None:
        """Each request is a dialog of its own on a closed port."""
        window.lamp_combo.setCurrentText("EL84")
        window.run_labels.freeze()
        window._scan_run_ctx = window._run_ctx_for_finish()
        window.conn_mgr = MagicMock(is_connected=True, client=HoldsWhatItIsTold())
        window._save_and_display_measurement = MagicMock()
        asked: List[Any] = []
        window.scan_ctrl.reset_outputs = lambda _client, heater, order=None: asked.append(
            outputs_to_reset(heater, order))
        for name in ("question", "warning"):
            monkeypatch.setattr(QMessageBox, name, staticmethod(
                lambda *a, **k: QMessageBox.Yes if end == "failed, kept" else QMessageBox.No))
        points = [dict(point, series_id=0) for point in POINTS]
        if end.startswith("the s/r/k"):
            window.srk._pending_points = points
            window.srk._pending_meta = window.run_labels.record_for_the_file()
            (window.srk._on_after_scan_failed("gone") if end.endswith("failed")
             else window.srk._on_after_scan_stopped())
        elif end.startswith("failed"):
            window.plot_mgr.points = window.scan_ctrl.points_of_the_run = points
            window._on_scan_failed("gone")
        else:
            window.srk_measure_separately.setChecked(False)
            window.scan_ctrl.scan_was_stopped = end == "stopped"
            window._on_scan_finished(points)
        assert asked == [HV_OUTPUTS]
        assert window._save_and_display_measurement.called is (end != "failed, not kept")


@pytest.mark.smoke_ui
@pytest.mark.parametrize("after_s", [0.0, 0.02, 0.05])
def test_on_the_simulated_instrument(window: Any, after_s: float) -> None:
    """In real time, with the real threads: the heater is off at the end."""
    session = SimulatorSession()
    session.insert("EL84", "T")
    link = LM19Serial(SIMULATED_PORT)
    link.ser = session.open_port()
    window.conn_mgr._client = link
    worker = ScanWorker(link, _make_scan_settings(uh=UH, ih=0.0, ua=ScanRange(50, 250, 50)))
    ended: List[bool] = []
    worker.finished_result.connect(lambda *_points: ended.append(True))
    window.scan_ctrl._scan_worker = worker
    worker.start()
    time.sleep(after_s)
    window._on_reset_all_clicked()
    assert worker.wait(5000)
    until = time.monotonic() + 3.0
    while _waits(window) and time.monotonic() < until:
        QApplication.processEvents()
        time.sleep(0.01)
    setpoints = session.device.state().setpoint
    assert (setpoints["Uh"], setpoints["Ih"], setpoints["Ua"], setpoints["Ug2"]) == (0, 0, 0, 0)
    window.scan_ctrl._scan_worker = None
    assert worker.cleanup()
