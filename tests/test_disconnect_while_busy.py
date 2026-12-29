"""Disconnect while a subsystem drives the tester: the three-way dialog and
what each outcome does (keep running / the owner's own Stop then disconnect
once the tester is free / abandon the GUI side and disconnect now).
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from PySide6.QtWidgets import QMessageBox

from app.hw_ownership import (
    HW_BUSY_HEALTH, HW_BUSY_LABEL_KEYS, HW_BUSY_PREHEAT, HW_BUSY_RESET, HW_BUSY_SCAN,
    HW_BUSY_SRK, HW_BUSY_TOKENS,
)
from app.main_window_connection import (
    DISCONNECT_ABANDON, DISCONNECT_CHOICES, DISCONNECT_CONTINUE, DISCONNECT_HEATER_ON, DISCONNECT_STOP,
)
from i18n_setup import t, translator_for
from lm19.constants import TOPOLOGY_PENTODE
from lm19.safe_reset import HV_OUTPUTS
from tests._fake_device import HoldsWhatItIsTold


@pytest.fixture
def window(window):
    window.conn_mgr = MagicMock(is_connected=True, holds_a_port=True, client=HoldsWhatItIsTold())
    yield window
    timer = getattr(window, "_pending_disconnect_timer", None)
    if timer is not None:
        timer.stop()


def _running_worker():
    worker = MagicMock()
    worker.isRunning.return_value = True
    return worker


class TestVocabulary:
    def test_every_owner_of_the_tester_has_a_name(self):
        assert set(HW_BUSY_LABEL_KEYS) == set(HW_BUSY_TOKENS)

    def test_outcomes_registry(self):
        assert DISCONNECT_CHOICES == {DISCONNECT_CONTINUE, DISCONNECT_STOP, DISCONNECT_HEATER_ON,
                                      DISCONNECT_ABANDON}


class TestDialog:
    """The dialog itself: three buttons, the right one maps to each outcome,
    the HV warning only when the owner is not the preheat."""

    LABELS = {DISCONNECT_CONTINUE: "conn.Busy_continue", "stop": "conn.Busy_stop_disconnect",
              DISCONNECT_ABANDON: "conn.Disconnect_only"}

    def _run(self, window, monkeypatch, busy, pick):
        """*pick* names the button by its role label (Qt lays buttons out by
        role, so their order in ``buttons()`` is not the add order)."""
        seen = {}
        tr = translator_for("en")
        owner = tr(HW_BUSY_LABEL_KEYS[busy])
        wanted = tr(self.LABELS[pick], subsystem=owner) if pick else None

        def fake_exec(self):
            seen["buttons"] = {b.text() for b in self.buttons()}
            seen["text"] = self.text()
            seen["info"] = self.informativeText()
            seen["default"] = self.defaultButton().text()
            self._picked = next((b for b in self.buttons() if b.text() == wanted), None)
            return 0

        monkeypatch.setattr(QMessageBox, "exec", fake_exec)
        monkeypatch.setattr(QMessageBox, "clickedButton", lambda self: getattr(self, "_picked", None))
        return window._ask_disconnect_while_busy(busy), seen

    @pytest.mark.parametrize("pick,expected", [
        (DISCONNECT_CONTINUE, DISCONNECT_CONTINUE), ("stop", DISCONNECT_STOP),
        (DISCONNECT_ABANDON, DISCONNECT_ABANDON),
        (None, DISCONNECT_CONTINUE),      # Escape / closed
    ])
    def test_buttons_map_to_outcomes(self, window, monkeypatch, pick, expected):
        outcome, seen = self._run(window, monkeypatch, HW_BUSY_SCAN, pick)
        assert outcome == expected
        tr = translator_for("en")
        owner = tr(HW_BUSY_LABEL_KEYS[HW_BUSY_SCAN])
        assert seen["buttons"] == {tr(key, subsystem=owner) for key in self.LABELS.values()}
        assert seen["default"] == tr("conn.Busy_continue", subsystem=owner)

    def test_text_names_the_owner_and_warns_about_hv_or_heater(self, window, monkeypatch):
        tr = translator_for("en")
        _, seen = self._run(window, monkeypatch, HW_BUSY_SCAN, DISCONNECT_CONTINUE)
        assert tr(HW_BUSY_LABEL_KEYS[HW_BUSY_SCAN]) in seen["text"]
        assert seen["info"] == tr("msg.Disconnect_only_keeps_hv")
        _, seen = self._run(window, monkeypatch, HW_BUSY_PREHEAT, DISCONNECT_CONTINUE)
        assert tr(HW_BUSY_LABEL_KEYS[HW_BUSY_PREHEAT]) in seen["text"]
        assert seen["info"] == tr("msg.Disconnect_only_keeps_heater")


class TestStopThenDisconnect:
    def test_scan_stop_is_the_scan_stop_button_and_disconnect_waits_for_the_arbiter(
            self, window, monkeypatch):
        monkeypatch.setattr(window, "_ask_disconnect_while_busy", lambda busy: DISCONNECT_STOP)
        stopped = []
        monkeypatch.setattr(window, "_stop_scan", lambda: stopped.append("scan"))
        zeroed = []
        monkeypatch.setattr(window, "_emergency_zero_outputs",
                            lambda reset_heater, confirm: (zeroed.append(reset_heater), [])[1])
        window.scan_ctrl.scan_in_progress = True
        try:
            window._toggle_connection()
            assert stopped == ["scan"]
            window.conn_mgr.disconnect.assert_not_called()      # tester still busy
            assert window._pending_disconnect_active()
            window._poll_pending_disconnect()                   # still busy → keeps waiting
            window.conn_mgr.disconnect.assert_not_called()
        finally:
            window.scan_ctrl.scan_in_progress = False
        window._poll_pending_disconnect()                       # free now
        assert zeroed == [False], "scan: HV zeroed, heater kept"
        window.conn_mgr.disconnect.assert_called_once()
        assert not window._pending_disconnect_active()

    def test_its_timer_asks_whether_the_tester_is_free(self, window, monkeypatch):
        monkeypatch.setattr(window, "_emergency_zero_outputs", lambda reset_heater, confirm: [])
        window._begin_pending_disconnect(HW_BUSY_SCAN)
        window.conn_mgr.disconnect.assert_not_called()
        window._pending_disconnect_timer.timeout.emit()
        window.conn_mgr.disconnect.assert_called_once()

    @pytest.mark.parametrize("held", [True, False])
    def test_it_lets_go_of_a_port_that_is_held(self, window, monkeypatch, held):
        """With the adapter pulled out nothing is connected, and the port is held
        all the same: the disconnect the line has promised never came."""
        monkeypatch.setattr(window, "_emergency_zero_outputs", lambda reset_heater, confirm: [])
        window._begin_pending_disconnect(HW_BUSY_SCAN)
        window.conn_mgr.is_connected, window.conn_mgr.holds_a_port = False, held
        window._poll_pending_disconnect()
        assert window.conn_mgr.disconnect.called is held
        assert not window._pending_disconnect_active()

    def test_preheat_stop_turns_the_heater_off_too(self, window, monkeypatch):
        monkeypatch.setattr(window, "_ask_disconnect_while_busy", lambda busy: DISCONNECT_STOP)
        stopped = []
        monkeypatch.setattr(window, "_stop_preheat", lambda: stopped.append("preheat"))
        zeroed = []
        monkeypatch.setattr(window, "_emergency_zero_outputs",
                            lambda reset_heater, confirm: (zeroed.append(reset_heater), [])[1])
        window.scan_ctrl._preheat_worker = _running_worker()
        try:
            window._toggle_connection()
            assert stopped == ["preheat"]
        finally:
            window.scan_ctrl._preheat_worker = None
        window._poll_pending_disconnect()
        assert zeroed == [True], "preheat: heater off as the Stop button does"
        window.conn_mgr.disconnect.assert_called_once()

    @pytest.mark.parametrize("busy", [HW_BUSY_SRK, HW_BUSY_HEALTH, HW_BUSY_RESET])
    def test_other_owners_are_stopped_their_own_way(self, window, monkeypatch, busy):
        calls = []
        srk_worker = _running_worker()
        srk_worker.stop.side_effect = lambda: calls.append("srk.stop")
        monkeypatch.setattr(window.health_tab, "_stop_keep_heater",
                            lambda: calls.append("health.stop"))
        if busy == HW_BUSY_SRK:
            window.srk.worker = srk_worker
        window._stop_owner_for_disconnect(busy)
        expected = {HW_BUSY_SRK: ["srk.stop"], HW_BUSY_HEALTH: ["health.stop"], HW_BUSY_RESET: []}
        assert calls == expected[busy]
        window.srk.worker = None

    def test_zero_failure_keeps_the_port_open(self, window, monkeypatch):
        monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: None)
        monkeypatch.setattr(window, "_emergency_zero_outputs", lambda reset_heater, confirm: ["Ua"])
        window._on_connected("COM7")
        window._begin_pending_disconnect(HW_BUSY_SCAN)
        assert window.status_label.text() == t(
            "conn.Disconnect_pending", subsystem=t(HW_BUSY_LABEL_KEYS[HW_BUSY_SCAN]))
        window._poll_pending_disconnect()
        window.conn_mgr.disconnect.assert_not_called()
        assert window.status_label.text() == t("conn.Connected", port="COM7")

    def test_timeout_gives_up_visibly(self, window, monkeypatch):
        warned = []
        monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: warned.append(a))
        window.scan_ctrl.scan_in_progress = True
        try:
            window._begin_pending_disconnect(HW_BUSY_SCAN)
            window._pending_disconnect_started -= 10_000.0      # pretend the wait expired
            window._poll_pending_disconnect()
        finally:
            window.scan_ctrl.scan_in_progress = False
        assert warned
        assert not window._pending_disconnect_active()
        window.conn_mgr.disconnect.assert_not_called()

    def test_second_click_while_pending_does_nothing(self, window, monkeypatch):
        asked = []
        monkeypatch.setattr(window, "_ask_disconnect_while_busy",
                            lambda busy: (asked.append(busy), DISCONNECT_STOP)[1])
        monkeypatch.setattr(window, "_stop_scan", lambda: None)
        window.scan_ctrl.scan_in_progress = True
        try:
            window._toggle_connection()
            window._toggle_connection()
        finally:
            window.scan_ctrl.scan_in_progress = False
        assert asked == [HW_BUSY_SCAN]


class TestAbandonAndDisconnect:
    def test_abandon_stops_threads_without_commanding_outputs(self, window, monkeypatch):
        """(A scan of real threads: test_the_port_is_not_let_go_over_a_voltage.py)"""
        monkeypatch.setattr(window, "_ask_disconnect_while_busy", lambda busy: DISCONNECT_ABANDON)
        shut = []
        monkeypatch.setattr(window.health_tab, "shutdown", lambda: shut.append("health"))
        window.scan_ctrl.scan_in_progress = True
        # the arbiter sees the scan until shutdown() ran — emulate that
        monkeypatch.setattr(window.scan_ctrl, "shutdown",
                            lambda: (shut.append("scan_ctrl"),
                                     setattr(window.scan_ctrl, "scan_in_progress", False)))
        window._toggle_connection()
        assert shut == ["scan_ctrl", "health"]
        assert window.conn_mgr.client.writes == [], "abandon must not touch the tester's outputs"
        window.conn_mgr.disconnect.assert_called_once()
        assert window.run_btn.isEnabled()

    def test_abandon_keeps_the_port_when_a_thread_will_not_stop(self, window, monkeypatch):
        monkeypatch.setattr(window, "_ask_disconnect_while_busy", lambda busy: DISCONNECT_ABANDON)
        warned = []
        monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: warned.append(a))
        monkeypatch.setattr(window.scan_ctrl, "shutdown", lambda: None)   # worker survives
        window.scan_ctrl.scan_in_progress = True
        try:
            window._toggle_connection()
        finally:
            window.scan_ctrl.scan_in_progress = False
        assert warned
        window.conn_mgr.disconnect.assert_not_called()
        # nobody drives them any more, and nobody has taken them off
        assert set(HV_OUTPUTS) <= set(window._unreset_outputs.names)


class TestAfterScanSrkNeedsThePort:
    def test_after_scan_srk_is_skipped_when_disconnected(self, window, monkeypatch):
        """A scan abandoned by 'disconnect only' still delivers its points;
        the finish handler must not start the SRK measurement on a closed
        port."""
        window.conn_mgr.is_connected = False
        started = []
        monkeypatch.setattr(window.srk, "measure_after_scan",
                            lambda *a, **k: started.append("srk"))
        computed = []
        monkeypatch.setattr(window.srk, "compute_from_scan",
                            lambda *a, **k: computed.append("compute"))
        monkeypatch.setattr(window.run_labels, "record_for_the_file",
                            lambda: {"tube_type": window.lamp_combo.currentText(),
                                     "scan": {"ug2_mode": TOPOLOGY_PENTODE}})
        window.srk_measure_separately.setChecked(True)
        pts = [{"ua": 100.0, "ug1": -2.0, "ia": 5.0, "ug2": 0.0, "ig2": 0.0}]
        window._on_scan_finished(pts)
        assert started == []
        assert computed == ["compute"]
