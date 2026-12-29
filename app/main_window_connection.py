"""Connection / live-params mixin for MainWindow.

Owns connection lifecycle, COM check, IO stats, live-params handling
and the emergency-reset flow.

Method groups:
  - port lifecycle: ``_refresh_ports``, ``_toggle_connection``,
    ``_on_connected``, ``_on_disconnected``, ``_apply_trace_state``,
    ``_toggle_trace``
  - COM check: ``_check_com``, ``_on_check_com_ok``, ``_on_check_com_fail``
  - IO stats / live: ``_on_io_stats``, ``_update_live_params``,
    ``_on_live_params_error``, ``_update_live_from_point``
  - emergency stop: ``_on_reset_all_clicked``, ``_confirm_the_stop``
  - what is left on the tube: ``_may_leave_the_tester``,
    ``_end_the_runs_for_good``, ``_tell_what_stays_live``

Helpers _set_connection_led / _set_io_activity / _flash_io_activity /
_set_write_controls_locked stay in MainWindowBuilders mixin (created
during top-status-bar construction so they sit in the same module as
their widgets — splitting them into this mixin would be net negative).

Host class (MainWindow) provides via __init__:
  - self.conn_mgr (ConnectionManager), self.scan_ctrl (ScanController),
    self.live_panel (LivePanel), self.srk (SrkController),
    self.health_tab (HealthTab), self.manual_tab (ManualTab)
  - self.client (property → conn_mgr.client)
  - self.app_config, self.calibration
  - widget refs: port_combo, connect_btn, status_label, tx_count_label,
    rx_count_label, tx_activity_label, rx_activity_label, conn_led,
    run_btn, stop_btn,
    preheat_start_btn, preheat_stop_btn,
    pa_over_pct, pig2_over_pct, trace_checkbox
  - state: _emergency_lock, _lets_the_tester_be, _open_port, _prev_tx,
    _prev_rx
  - helpers (provided by other mixins or host):
    _set_connection_led, _set_io_activity, _flash_io_activity,
    _set_write_controls_locked, _reset_outputs_after_scan,
    _start_preheat, _stop_preheat
"""

from __future__ import annotations

import logging
import math
import time
from contextlib import nullcontext

from PySide6.QtCore import QSignalBlocker
from typing import ContextManager, Dict, List, Optional

from PySide6.QtWidgets import QMessageBox
from serial.tools import list_ports

from lm19.constants import MW_PER_W, SIMULATED_PORT
from lm19.config import LampConfig, find_lamp
from lm19.protocol import LM19Serial, WireTaken, decode_ig2, decode_ih, decode_uh

from app.main_window_builders import _IO_COUNT_ZERO
from app.hw_ownership import (
    HW_BUSY_HEALTH, HW_BUSY_LABEL_KEYS, HW_BUSY_PREHEAT, HW_BUSY_RESET, HW_BUSY_SCAN,
    HW_BUSY_SRK, HW_BUSY_STOP_KEYS, RUNS_AT_A_HEATER, port_is_open,
)
from app.live_panel import LivePanel
from app.status_line import (
    ABOUT_A_TRIP, ABOUT_A_WRITE, ABOUT_AN_ANSWER, ABOUT_THE_ANODE, ABOUT_THE_LINK, ABOUT_THE_LOG, ABOUT_THE_RESET,
    ABOUT_THE_SCREEN, ABOUT_THE_STOP,
)
from app.trip_words import names_of_the_error, why_nothing_is_read
from app.ui_theme import COLOR_GREEN, COLOR_ORANGE, COLOR_RED
from app.unexpected import whatever_fails
from lm19.safe_reset import (
    FEEDING_OUTPUTS, HEATER_OUTPUTS, OFF_READS_V, OUTPUT_ANODE, OUTPUT_GRID, OUTPUT_HEATER_CURRENT,
    OUTPUT_HEATER_VOLTAGE, OUTPUT_SCREEN, PORT_ERRORS, VOLTAGES_ON_THE_TUBE, NotConfirmed, ResetOutcome,
    at_rest, combined, heater_left, in_reset_order, left_live, nothing_reset, voltages_left, zero_outputs,
)
from i18n_setup import t
from lm19.calibration import CHANNEL_IG2, CHANNEL_IH, CHANNEL_UG2, CHANNEL_UH
from lm19.label_formats import warned
from app.connection_manager import READING_ON_ITS_WAY_S

log = logging.getLogger(__name__)


# ── module local constants ──
# Idle age (s) after which the RX counter tooltip reports how long ago the
# last byte arrived: a dead link and an idle one look identical on the bare
# counter, so the age is the only cue that traffic stopped coming back.
_RX_STALE_S = 5
# Outcomes of the questions before the tester is left to itself: over a run
# that drives it, over a voltage that stands on the tube with nobody driving,
# over a heater that is on
DISCONNECT_CONTINUE = "continue"      # nothing is left: the port stays open (and a run goes on)
DISCONNECT_STOP = "stop"              # the outputs to rest first: by the run's own Stop, or at once
DISCONNECT_HEATER_ON = "heater_on"    # ... all but the heater
DISCONNECT_ABANDON = "abandon"        # drop the GUI side only; the tester keeps its state
DISCONNECT_CHOICES = frozenset({DISCONNECT_CONTINUE, DISCONNECT_STOP, DISCONNECT_HEATER_ON,
                                DISCONNECT_ABANDON})
# The buttons of the question what to do with that which stands on the tube:
# with a voltage, with a heater alone, with both - and with a heater when the
# window closes (it takes the voltages off by itself). Enter is the first.
_OVER_A_VOLTAGE = {DISCONNECT_STOP: "conn.Take_off_and_disconnect",
                   DISCONNECT_ABANDON: "conn.Disconnect_leaving_it",
                   DISCONNECT_CONTINUE: "conn.Stay_connected"}
_OVER_A_HEATER = {DISCONNECT_STOP: "conn.Heater_off_and_disconnect",
                  DISCONNECT_HEATER_ON: "conn.Disconnect_heater_on",
                  DISCONNECT_CONTINUE: "conn.Stay_connected"}
_OVER_BOTH = {DISCONNECT_STOP: "conn.All_off_and_disconnect",
              DISCONNECT_HEATER_ON: "conn.Take_off_heater_on",
              DISCONNECT_ABANDON: "conn.Disconnect_leaving_all",
              DISCONNECT_CONTINUE: "conn.Stay_connected"}
_CLOSING_OVER_A_HEATER = {DISCONNECT_STOP: "conn.Heater_off_and_close",
                          DISCONNECT_HEATER_ON: "conn.Close_heater_on",
                          DISCONNECT_CONTINUE: "conn.Do_not_close"}
_ROLES = {DISCONNECT_CONTINUE: QMessageBox.ButtonRole.RejectRole,
          DISCONNECT_STOP: QMessageBox.ButtonRole.AcceptRole,
          DISCONNECT_HEATER_ON: QMessageBox.ButtonRole.DestructiveRole,
          DISCONNECT_ABANDON: QMessageBox.ButtonRole.DestructiveRole}
# A stopped scan finishes its point (settle + verify retries), then the
# deferred reset runs in a worker; a health test restores the heater first.
_PENDING_DISCONNECT_POLL_MS = 200
# After an emergency stop: how often it is asked whether the runs told to
# stop are over, so that their last setpoint is zeroed as well; and how long
# after a pass that the tester has not confirmed the next one follows.
_SECOND_PASS_POLL_MS = 100
_STOP_AGAIN_MS = 1000
# A thread of Windows that takes everything off is done in a third of a second:
# how long the stop of the window waits for it, and how often it looks.
_BEHIND_WINDOWS_S = 3.0
_LOOK_AGAIN_S = 0.01
# A current of the screen that is there, mA: above what the tester reads of an
# empty socket. At 250 V it is a tenth of a watt or so.
_A_SCREEN_DRAWS_MA = 0.5
_PENDING_DISCONNECT_TIMEOUT_S = 90.0
# What a button has answered is of that moment: so long it is shown, and so
# often it is looked at whether it still holds.
_ANSWER_SHOWN_S = 8.0
_ANSWER_POLL_MS = 500


class MainWindowConnection:
    """Mixin: COM/connection lifecycle + live-params updates."""

    def _refresh_ports(self) -> None:
        self.port_combo.clear()
        for port in list_ports.comports():
            self.port_combo.addItem(port.device)
        # The built-in simulated instrument, offered last so a real port is
        # still the default. There is one such entry because there is one
        # virtual tester: the tube in its socket is chosen in its own panel.
        self.port_combo.addItem(SIMULATED_PORT)
        if self.app_config.default_com_port:
            index = self.port_combo.findText(self.app_config.default_com_port)
            if index >= 0:
                self.port_combo.setCurrentIndex(index)

    def _toggle_connection(self) -> None:
        # (by what the button says: over a port that was lost under a stop it
        # opened another, which ended the stop with 250 V on the tube)
        if self.conn_mgr.holds_a_port:
            if self._pending_disconnect_active():
                # Already stopping an owner on the user's request — the
                # disconnect follows by itself once the tester is free.
                return
            if self._lets_the_port_go():
                self.conn_mgr.disconnect()
            return
        port = self.port_combo.currentText()
        if not port:
            QMessageBox.warning(self, t('msg.COM'), t('msg.Select_COM_port'))
            return
        try:
            self.conn_mgr.connect_port(port)
            self._apply_trace_state()
        except PORT_ERRORS as exc:
            log.exception("COM port connection failed")
            QMessageBox.critical(self, t('msg.COM'), t(
                'msg.Port_does_not_open', port=port, error=exc))

    def _lets_the_port_go(self) -> bool:
        """Whether the port is to be closed now, by the word of the user.

        Closing it under a live worker frees the client with the outputs
        energized and no way to zero them, so a run is ended first. Its
        question waits for as long as it likes, and the run may end under it
        and the next one begin: the answer goes for what drives the tester by
        then. "Just disconnect", said of a preheat that would leave a heater,
        left 250 V of the test that had been waiting for it."""
        while busy := self._hw_busy_reason():
            if busy == HW_BUSY_RESET:
                # nothing to choose: it ends by itself in a moment
                self._begin_pending_disconnect(busy)
                return False
            choice = self._ask_disconnect_while_busy(busy)
            if choice == DISCONNECT_CONTINUE:
                return False
            drives = self._hw_busy_reason()
            if choice == DISCONNECT_STOP and drives is not None:
                log.warning("Disconnect requested — stopping %s first", drives)
                self._stop_owner_for_disconnect(drives)
                self._begin_pending_disconnect(drives)
                return False
            if drives != busy:
                log.warning("%s has ended under the question whether to disconnect", busy)
                continue
            log.warning("Disconnect requested while %s runs — abandoning the "
                        "GUI side, the tester keeps its outputs", busy)
            ended = self._abandon_workers_for_disconnect()
            # (nobody has taken them off, whether the port closes or not)
            self._note_outputs_left_live(busy)
            if not ended:
                QMessageBox.warning(self, t('msg.COM'), t('msg.Workers_stop_timeout'))
            return ended
        return self._may_leave_the_tester()

    # ── disconnect with a voltage on the tube and nobody driving ─────

    def _may_leave_the_tester(self) -> bool:
        """What stands on the tube before the port of a tester nobody drives
        is closed. The tester holds its setpoints whether anybody is
        connected or not: 250 V put on by hand stayed there without a word,
        and so did the heater of a tube nobody measured any more. Whether to
        go on and close the port."""
        stop_goes_on = self._second_pass_timer.isActive()
        self._second_pass_timer.stop()      # (it would hold the port under the question)
        may = self._asked_what_to_leave()
        if stop_goes_on and not may:
            self._second_pass_timer.start(_STOP_AGAIN_MS)
        return may

    def _asked_what_to_leave(self) -> bool:
        heater = ""
        try:
            with self._the_wire_first():
                left: Optional[Dict[str, int]] = voltages_left(self.client)
                heater = self._heater_in_words()
        except PORT_ERRORS as exc:
            log.warning("What stands on the tube is not known: %s", exc)
            left = None
        if left == {} and not heater:
            return True
        choice = self._ask_what_to_leave(left, heater)
        if choice == DISCONNECT_CONTINUE:
            return False
        if choice == DISCONNECT_STOP:
            if left is None:
                # (one that answers again may have its heater on)
                return self._brought_to_rest(reset_heater=False) and self._may_leave_the_tester()
            return self._brought_to_rest(reset_heater=bool(heater))
        if choice == DISCONNECT_HEATER_ON:
            log.info("Disconnected with the heater on: %s", heater)
            return not left or self._brought_to_rest(reset_heater=False)
        log.warning("Disconnected with the voltage left on the tube: %s",
                    left or "the tester does not say")
        self._note_reset_outcome(
            left_live(by_preheat=False) if left is None
            else ResetOutcome(failed=in_reset_order(left)))
        return True

    def _heater_in_words(self, *, over_a_run: bool = False) -> str:
        """The heater the tester goes on feeding: "Uh 6.3 V"; "" - it is off.
        (Nothing it does not say is taken for off: one of ``PORT_ERRORS``.)"""
        named = {OUTPUT_HEATER_VOLTAGE: (t('common.Uh'), decode_uh, t('common.V')),
                 OUTPUT_HEATER_CURRENT: (t('common.Ih'), decode_ih, t('common.A'))}
        with self._the_wire_first(over_a_run=over_a_run):
            stands = heater_left(self.client)
        words = []
        for name, value in stands.items():
            what, decode, unit = named[name]
            words.append(f"{what} {decode(value):g} {unit}")
        return ", ".join(words)

    def _heater_left_by_closing(self, *, over_a_run: bool) -> str:
        """The heater a window that closes would leave on, in words; "" - it
        is off, goes off with the window as it is, or nobody can tell (the
        reset of the voltages will find that out, and the heater is named with
        what it did not reach)."""
        # (with its port gone a tester may go on feeding it, and cannot be asked)
        self._heater_is_not_known = (self.conn_mgr.holds_a_port and not self.client.is_open()
                                     and not self._heater_goes_with_the_window())
        if (self.client is None or not self.client.is_open() or self._heater_goes_with_the_window()
                or self.scan_ctrl.resets_any_of(HEATER_OUTPUTS)):
            return ""
        try:
            return self._heater_in_words(over_a_run=over_a_run)
        except PORT_ERRORS as exc:
            log.warning("Whether the heater is on is not known: %s", exc)
            self._heater_is_not_known = True
            return ""

    def _heater_goes_with_the_window(self) -> bool:
        """Whether somebody has asked the heater off already: with an
        emergency stop, with the run it was to go with, by the answer to the
        question about it, or by a reset that did not get there."""
        return (self._emergency_lock or self._heater_goes_with_the_run
                or not set(HEATER_OUTPUTS).isdisjoint(self._unreset_outputs.names))

    def _ask_what_to_leave(self, left: Optional[Dict[str, int]], heater: str = "",
                           *, closing: bool = False) -> str:
        """Take off what stands on the tube, leave it there, or do not go:
        the voltages *left* (None - the tester does not answer, and what
        stands there is anybody's guess), the *heater* in words. One of
        DISCONNECT_*."""
        said, stays = [], []
        if left is None:
            said.append(t('msg.Disconnect_voltage_unknown'))
            stays.append(t('msg.Disconnect_voltage_unknown_stays'))
        elif left:
            named = {OUTPUT_ANODE: t('common.Ua'), OUTPUT_SCREEN: t('common.Ug2')}
            said.append(t('msg.Disconnect_voltage_left', voltages=", ".join(
                f"{named[name]} {volts} {t('common.V')}" for name, volts in left.items())))
            stays.append(t('msg.Disconnect_voltage_left_stays'))
        if heater:
            said.append(t('msg.Heater_left_on', heater=heater))
            stays.append(t('msg.Heater_left_on_stays'))
        if closing:
            stays.append(t('msg.Closing_takes_the_voltages_off'))
        buttons = (_CLOSING_OVER_A_HEATER if closing
                   else _OVER_A_HEATER if left == {}
                   else _OVER_BOTH if heater else _OVER_A_VOLTAGE)
        return self._ask_which(
            t('msg.Closing_title') if closing else t('msg.Disconnecting_title'),
            "\n".join(said), "\n".join(stays),
            {outcome: t(key) for outcome, key in buttons.items()}, enter=DISCONNECT_STOP)

    def _ask_which(self, title: str, text: str, why: str,
                   buttons: Dict[str, str], *, enter: str) -> str:
        """A question with an outcome (DISCONNECT_*) behind each button.
        Escape and a box that is closed do nothing: DISCONNECT_CONTINUE."""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(title)
        box.setText(text)
        box.setInformativeText(why)
        made = {outcome: box.addButton(words, _ROLES[outcome])
                for outcome, words in buttons.items()}
        box.setDefaultButton(made[enter])
        box.setEscapeButton(made[DISCONNECT_CONTINUE])
        box.exec()
        clicked = box.clickedButton()
        return next((outcome for outcome, button in made.items() if button is clicked),
                    DISCONNECT_CONTINUE)

    def _brought_to_rest(self, *, reset_heater: bool) -> bool:
        """The outputs to rest before the port is closed, confirmed by the
        tester; what did not get there is told, and the port stays open for
        another try."""
        failed = self._emergency_zero_outputs(reset_heater, confirm=True)
        if failed:
            QMessageBox.critical(
                self, t('msg.COM'),
                t('msg.Emergency_zero_failed', channels=", ".join(failed)))
        return not failed

    # ── disconnect while a subsystem drives the tester ───────────────

    def _ask_disconnect_while_busy(self, busy: str) -> str:
        """Three-way choice: keep the owner running, stop it the way its own
        Stop button does and disconnect once the tester is free, or
        disconnect right away leaving the tester as it is (heater on for
        preheat; high voltage on at the last point for everything else —
        the text says so). Returns one of DISCONNECT_*."""
        owner = t(HW_BUSY_LABEL_KEYS[busy])
        return self._ask_which(
            t('msg.Disconnecting_title'), t('msg.Disconnect_while_busy', subsystem=owner),
            t('msg.Disconnect_only_keeps_heater' if busy == HW_BUSY_PREHEAT
              else 'msg.Disconnect_only_keeps_hv'),
            {DISCONNECT_CONTINUE: t('conn.Busy_continue', subsystem=owner),
             DISCONNECT_STOP: t('conn.Busy_stop_disconnect'),
             DISCONNECT_ABANDON: t('conn.Disconnect_only')}, enter=DISCONNECT_CONTINUE)

    def _stop_owner_for_disconnect(self, busy: str) -> None:
        """The owner's regular Stop — each keeps its own safe sequence (the
        scan's deferred reset after the worker really finished, the health
        test's heater restore, preheat's reset incl. heater)."""
        if busy == HW_BUSY_SCAN:
            self._stop_scan()
        elif busy == HW_BUSY_PREHEAT:
            self._stop_preheat()
        elif busy == HW_BUSY_SRK:
            if self.srk.worker and self.srk.worker.isRunning():
                self.srk.worker.stop()
        elif busy == HW_BUSY_HEALTH:
            self.health_tab._stop_keep_heater()
        # HW_BUSY_RESET: a reset is already on its way — just wait for it

    def _pending_disconnect_active(self) -> bool:
        return self._pending_disconnect_timer.isActive()

    def _begin_pending_disconnect(self, busy: str) -> None:
        """Poll the arbiter until the tester is free, then zero the HV
        outputs synchronously (heater too when preheat was the owner) and
        disconnect; after a reset only what it left is asked about. Polling
        instead of hooking five finish handlers: the owners already run
        their own stop/reset sequences and the arbiter sees all of them,
        including the deferred ResetWorker."""
        self._pending_disconnect_owner = busy
        self._pending_disconnect_started = time.monotonic()
        self._line.say(
            t('conn.Disconnect_after_reset') if busy == HW_BUSY_RESET
            else t('conn.Disconnect_pending', subsystem=t(HW_BUSY_LABEL_KEYS[busy])))
        self._pending_disconnect_timer.start(_PENDING_DISCONNECT_POLL_MS)

    def _poll_pending_disconnect(self) -> None:
        if self._hw_busy_reason() is not None:
            if time.monotonic() - self._pending_disconnect_started < _PENDING_DISCONNECT_TIMEOUT_S:
                return
            self._pending_disconnect_timer.stop()
            log.warning("Pending disconnect: %s still busy after %.0f s — port kept open",
                        self._pending_disconnect_owner, _PENDING_DISCONNECT_TIMEOUT_S)
            self._say_connected()
            QMessageBox.warning(self, t('msg.COM'), t('msg.Disconnect_pending_timeout'))
            return
        self._pending_disconnect_timer.stop()
        if not self.conn_mgr.holds_a_port:
            return
        # Belt and braces over the owner's own reset: idempotent writes,
        # and they run while the port is still open. What is left after it -
        # and a reset that was waited for has done all it could - is asked
        # about: of a run that has ended that is its heater.
        owner = self._pending_disconnect_owner
        if ((owner == HW_BUSY_RESET
             or self._brought_to_rest(reset_heater=owner == HW_BUSY_PREHEAT))
                and self._may_leave_the_tester()):
            self.conn_mgr.disconnect()
        else:
            # (the line has promised a disconnect)
            self._say_connected()

    def _note_outputs_left_live(self, busy: str) -> None:
        """The outputs "just disconnect" leaves as they stand are named in
        the top row like any a reset did not reach — after the port is
        opened again too, until a reset reaches them: connecting does not
        take the voltage off. A preheat leaves the heater; the others the
        high-voltage outputs."""
        self._note_reset_outcome(left_live(by_preheat=busy == HW_BUSY_PREHEAT))

    def _abandon_workers_for_disconnect(self) -> bool:
        """Stop the GUI's worker threads without commanding the tester, so
        the port can close; what the tester does afterwards is the
        operator's choice (the dialog spelled it out). Returns False when
        a worker thread is still running after the wait — then the port
        must stay open, a live worker on a closed port fails noisily."""
        warmed_up = self._heats_now() is not None
        self._lets_the_tester_be = True
        try:
            self._end_the_runs_for_good()
        finally:
            self._lets_the_tester_be = False
        # (its test is over for the tab: no worker answers any more)
        ended = self._hw_busy_reason() is None
        self.health_tab.on_abandoned(port_closes=ended)
        if not ended:
            return False
        self.scan_in_progress = False
        self.run_btn.setEnabled(True)
        self.preheat_start_btn.setEnabled(True)
        if warmed_up:
            # (the warm-up is over; the tester goes on heating)
            self.heater_row.ends(t('heat.On'))
        self.conn_mgr.set_poller_active(True)
        return True

    def _end_the_runs_for_good(self) -> None:
        """Stop the threads of every run for a window that closes or lets
        the port go, and hear what they said last: the points of a scan are
        kept. Nothing of theirs waits for an answer of the tester: a silent
        one held each reading for two seconds, longer than a thread is
        waited for. That goes for the reset after an emergency stop, too:
        whoever ends the runs asks the tester himself.

        A Health test is ended with the wire free: its end gives the heater
        back its full voltage, and refused over the wire of the window, it
        left the tube on 80 % of it - under 250 V, where the port was let go.

        One of them that fails to end keeps none of the others, nor what the
        caller does next, from being done."""
        self._stop_awaits_its_answer = False
        self._second_pass_timer.stop()
        with whatever_fails(), self._the_wire_first():
            for run in (self.scan_ctrl, self.srk):
                with whatever_fails():
                    run.shutdown()
        with whatever_fails():
            self.health_tab.shutdown()

    def _the_wire_first(self, *, over_a_run: bool = False) -> ContextManager[None]:
        """The wire for the thread of the window alone (an emergency stop,
        the end of the runs); nothing without a port. A question asked over a
        run that goes on pushes it nowhere, and waits as briefly."""
        client = self.client
        if client is None or not client.is_open():
            return nullcontext()
        return client.reads_first() if over_a_run else client.goes_first()

    def _may_close(self) -> bool:
        """A run in progress is not ended by a window closed by accident, and
        the heater does not stay on without a word: nobody would be there to
        switch it off."""
        busy = self._hw_busy_reason(exclude=HW_BUSY_RESET)
        heater = self._heater_left_by_closing(over_a_run=busy is not None)
        if busy is None and not heater:
            return True
        choice = (self._ask_what_to_leave({}, heater, closing=True) if busy is None
                  else self._ask_to_end_the_run(busy, heater))
        if choice == DISCONNECT_CONTINUE:
            return False
        # (one switched on under a question that knew nothing of it goes too)
        self._heater_goes_with_the_run = choice == DISCONNECT_STOP
        return True

    def _ask_to_end_the_run(self, busy: str, heater: str) -> str:
        """The run and its *heater* in one question: with the second asked
        after "stop and close", the scan went on under it, and for good after
        "do not close"."""
        owner = t(HW_BUSY_LABEL_KEYS[busy])
        said = [t('msg.Closing_over_a_run', subsystem=owner)]
        leaves = {HW_BUSY_PREHEAT: "", HW_BUSY_SCAN: t('msg.Closing_over_a_scan_leaves')}
        stays = [leaves.get(busy, t('msg.Closing_over_a_run_leaves'))]
        buttons = {DISCONNECT_STOP: t('conn.Stop_and_close')}
        if heater:
            said.insert(1, t('msg.Heater_left_on', heater=heater))
            stays.append(t('msg.Heater_left_on_stays'))
            buttons = {DISCONNECT_STOP: t('conn.Stop_heater_off_and_close'),
                       DISCONNECT_HEATER_ON: t('conn.Stop_and_close_heater_on')}
        return self._ask_which(
            t('msg.Closing_title'), "\n".join(said), "\n".join(filter(None, stays)),
            {**buttons, DISCONNECT_CONTINUE: t('conn.Busy_continue', subsystem=owner)},
            enter=DISCONNECT_CONTINUE)

    def _tell_what_stays_live(self) -> None:
        """The window closes over outputs that no reset has reached: now, on
        a port that fails, or when the port was let go before. The top row
        that names them goes with the window."""
        names = self._unreset_outputs.names
        if names:
            if self._heater_is_not_known:
                names = in_reset_order({*names, *HEATER_OUTPUTS})
            QMessageBox.critical(
                self, t('msg.Closing_title'),
                t('msg.Closing_leaves_outputs', channels=", ".join(names)))

    def _on_connected(self, port: str) -> None:
        """Handle successful connection."""
        self._end_the_emergency()
        self.warm_up.nobody_knows()
        self._open_port = port
        self._say_connected()
        self._set_connection_led(COLOR_GREEN)
        self.connect_btn.setText(t('conn.Disconnect'))
        self._set_write_controls_locked(False)

    def _say_connected(self) -> None:
        """The status line with nothing else to say: the port that is open
        (the list beside it may show another by now)."""
        self._line.say(t('conn.Connected', port=self._open_port))

    def _on_disconnected(self) -> None:
        """Handle disconnection."""
        self._line.say(t('conn.Disconnected'))
        self._line.forget_the_tester()
        self.tx_count_label.setText(_IO_COUNT_ZERO)
        self.rx_count_label.setText(_IO_COUNT_ZERO)
        self.rx_count_label.setToolTip(t('conn.Rx_bytes'))
        self._set_connection_led(COLOR_RED)
        self._set_io_activity(self.tx_activity_label, active=False)
        self._set_io_activity(self.rx_activity_label, active=False)
        self.connect_btn.setText(t('conn.Connect'))
        self._end_the_emergency()
        self._volts_seen = 0.0
        # (whatever run was to take the heater with it is over)
        self._heater_goes_with_the_run = False
        self._set_write_controls_locked(False)
        self._say_the_readings_are_old('live.Disconnected_tag')

    def _check_com(self) -> None:
        if port_is_open(self, self.client):
            self.conn_mgr.check_com()

    def _on_check_com_ok(self, value: int) -> None:
        self._the_tester_answers(ABOUT_THE_LINK)
        self._answer(t('conn.OK_Ua', value=value))
        if not self._emergency_lock:
            self._set_connection_led(COLOR_GREEN)

    def _answer(self, text: str) -> None:
        """What a button has answered: for a while, and for as long as the
        tester is in the hands it was in. "OK: Ua=0" stood over 250 V put on
        since, "nothing is running" over the scan that was started next."""
        self._line.say_for_now(ABOUT_AN_ANSWER, text)
        self._answer_holds = (self._hw_busy_reason(), time.monotonic() + _ANSWER_SHOWN_S)
        self._answer_timer.start(_ANSWER_POLL_MS)

    def _look_at_the_answer(self) -> None:
        driven_by, until = self._answer_holds
        if time.monotonic() < until and self._hw_busy_reason() == driven_by:
            return
        self._answer_timer.stop()
        self._line.no_longer(ABOUT_AN_ANSWER)

    def _on_check_com_fail(self, message: str) -> None:
        # (till the tester answers again)
        self._line.say_for_now(ABOUT_THE_LINK, t('conn.Invalid', message=message))
        if not self._emergency_lock:
            self._set_connection_led(COLOR_ORANGE)

    def _on_io_stats(self, tx: int, rx: int, last_rx: Optional[float]) -> None:
        """Handle IO stats from ConnectionManager."""
        self._flash_io_activity(
            self._prev_tx is not None and tx > self._prev_tx,
            self._prev_rx is not None and rx > self._prev_rx,
        )
        self._prev_tx = tx
        self._prev_rx = rx
        self.tx_count_label.setText(str(tx))
        self.rx_count_label.setText(str(rx))
        delta = int(time.monotonic() - last_rx) if last_rx is not None else 0
        if delta >= _RX_STALE_S:
            self.rx_count_label.setToolTip(
                t('conn.Rx_bytes_stale', delta=delta))
        else:
            self.rx_count_label.setToolTip(t('conn.Rx_bytes'))

    def _update_live_params(self, data: Dict) -> None:
        self._the_tester_answers(ABOUT_THE_LINK)
        error = int(data.get("er") or 0)
        if error:
            self._say_a_trip_stands(error)
        else:
            # (the knob has been turned)
            self._line.no_longer(ABOUT_A_TRIP)
        self._see_the_voltages(data["ua"], data["ug2"])
        self._see_what_the_screen_takes(data)
        self._judge_the_readings()
        self.heater_row.is_old(False)
        self.live_panel.update_values(data, self.calibration)
        self._watch_the_heater(
            self.calibration.apply_read(CHANNEL_UH, decode_uh(data["uh"])),
            self.calibration.apply_read(CHANNEL_IH, decode_ih(data["ih"])))
        for tab in (self.manual_tab, self.health_tab, self.calibration_tab):
            tab.update_live_params(data)

    def _on_live_params_error(self, message: str) -> None:
        """The poll gets no answer."""
        if not self._emergency_lock:
            self._set_connection_led(COLOR_ORANGE)
        self._line.say_for_now(ABOUT_THE_LINK, t('conn.COM_error', message=message))
        self._say_the_readings_are_old('live.No_answer_tag')

    def _the_tester_answers(self, about: str) -> None:
        """... where it did not before: neither the status line nor the lamp
        goes on saying so."""
        if self._line.no_longer(about) and not self._emergency_lock:
            self._set_connection_led(COLOR_GREEN)

    def _on_live_paused(self) -> None:
        """A run reads the tester and the poller does not: the panels it
        does not feed itself stay as they were to its end."""
        self._say_the_readings_are_old('live.Paused_tag')

    def _say_the_readings_are_old(
            self, tag_key: str, *, but: Optional[LivePanel] = None) -> None:
        """Every panel of live readings: the tester is one, and so is the
        wire. The next reading takes it back (``LivePanel.readings_are_old``).
        ``but`` - the panel that has just been given a reading."""
        for owner in (self, self.manual_tab, self.health_tab):
            if owner.live_panel is not but:
                owner.live_panel.readings_are_old(t(tag_key))
        self.calibration_tab.readings_are_old(t(tag_key))
        self.heater_row.is_old(True)

    def _emergency_zero_outputs(self, reset_heater: bool = True, *,
                                confirm: bool) -> List[str]:
        """Drive outputs to the safe state *immediately* and synchronously.

        Emergency stop must not wait for workers to wind down before zeroing,
        nor for a reading of theirs: its commands go first on the wire
        (``LM19Serial.goes_first``). Ug1 goes to the safe negative bias (cuts the tube off) — NOT
        0, which would open the tube fully. Workers are flagged to stop before
        this runs, so they issue no further setpoints (they check stop before
        each write); the scan finish handler re-confirms the reset.

        ``reset_heater=False`` keeps Uh/Ih at their last setpoints — used on
        window close, where killing the HV is the safety goal but cycling the
        heater would needlessly stress the tube (a warm heater is harmless).
        ``confirm`` — the tester is asked as well: where the port is closed
        next, nobody will ask after. The emergency stop does not wait for the
        answers; a reset that asks follows it (``_confirm_the_stop``).

        Returns the channels that FAILED to zero — the tube may still be
        under voltage on those. A caller with a live UI must show them to
        the operator.
        """
        client = self.client
        if not client:
            return []
        with self._the_wire_first():
            outcome = nothing_reset(reset_heater) if not client.is_open() else self._zeroed(
                client, reset_heater=reset_heater, confirm=confirm)
        self._note_reset_outcome(outcome)
        return list(outcome.failed)

    def _zeroed(self, client: LM19Serial, *, reset_heater: bool, confirm: bool) -> ResetOutcome:
        """... after a thread of Windows that takes everything off, if there is
        one: it has the wire first (``goes_before_the_window``), for a moment."""
        gives_up = time.monotonic() + _BEHIND_WINDOWS_S
        while True:
            try:
                return zero_outputs(client, self.app_config.ug1_after_stop,
                                    reset_heater=reset_heater, confirm=confirm)
            except WireTaken:
                if time.monotonic() > gives_up:
                    return nothing_reset(reset_heater)
                time.sleep(_LOOK_AGAIN_S)

    def _on_reset_outcome(self, outcome: ResetOutcome) -> None:
        """What a reset in the background came to. The one that follows an
        emergency stop is the answer of the tester to it: zeros that did not
        get through are told in a dialog, as a port that failed under the stop
        itself is."""
        self._note_reset_outcome(outcome)
        if not self._emergency_lock:
            return
        # (the outputs of the stop that wait behind the reset of the end of a
        # run belong to its answer: the heater of a scan went unnamed)
        self._stop_answer = combined(self._stop_answer, outcome)
        if self.scan_ctrl.reset_waits:
            return
        awaited, self._stop_awaits_its_answer = self._stop_awaits_its_answer, False
        failed = self._stop_answer.failed
        if not failed:
            return
        # It is not over: with the cable out it took nothing off, and with the
        # cable back in 250 V stood on under a stop - which had ended the scan
        # that was trying the same under its question.
        self._second_pass_timer.start(_STOP_AGAIN_MS)
        if awaited:
            self._stop_failure_is_told = True
            QMessageBox.critical(
                self, t('msg.Emergency_stop'),
                t('msg.Emergency_zero_failed', channels=", ".join(failed)))

    def _note_reset_outcome(self, outcome: ResetOutcome) -> None:
        """Keep the outputs a reset did not reach named in the top row
        until a later reset reaches them: the tester holds its last
        setpoints, and a line that the next status text overwrites is no
        warning."""
        named = self._unreset_outputs.names
        self._unreset_outputs.note(outcome)
        names = self._unreset_outputs.names
        if names and names != named:
            log.warning("Outputs not reset: %s — the tube may be under "
                        "voltage", ", ".join(names))
        self._name_the_outputs_not_reset()
        for name in outcome.zeroed:
            # (what was said of the output before: that nobody knows of it;
            # the lamp of the link with it)
            self._the_tester_answers(ABOUT_A_WRITE + name)
        if not names:
            self._line.no_longer(ABOUT_THE_RESET)
        if set(HEATER_OUTPUTS) <= set(outcome.zeroed):
            self.forget_the_heater_field()
            self._note_the_heater_off()
        # (a stop of the Health tab says what its reset came to)
        self.health_tab.on_reset_outcome(outcome)

    def _name_the_outputs_not_reset(self) -> None:
        names = self._unreset_outputs.names
        self.outputs_warning_label.setText(
            t('conn.Outputs_not_reset', channels=", ".join(names)) if names else "")
        self.outputs_warning_label.setVisible(bool(names))

    def _the_heater_is_driven_anew(self) -> None:
        """A run or a hand commands the heater, and it obeys: it is no output left
        by a reset that failed. (Named so after a preheat whose thread of a heater
        was broken, it stood in red through the next one and the whole of a sound
        scan, that had switched it on itself.)"""
        if not set(HEATER_OUTPUTS).isdisjoint(self._unreset_outputs.names):
            self._unreset_outputs.note(ResetOutcome(zeroed=HEATER_OUTPUTS))
            self._name_the_outputs_not_reset()

    def _on_write_failed(self, channel: str, failure: Exception) -> None:
        """A setpoint a control sent did not reach the tester, or nobody can
        say whether it did: the command went out and no answer came, and
        "not written" stood over 250 V."""
        if channel in HEATER_OUTPUTS and isinstance(failure, NotConfirmed):
            self._heater_in_doubt = channel
        if channel in VOLTAGES_ON_THE_TUBE and isinstance(failure, NotConfirmed):
            # (till a reading says what stands there: a tester that has fallen
            # silent gives none, and the button of the stop was not at hand)
            self._volts_seen = math.inf
        self._line.say_for_now(
            ABOUT_A_WRITE + channel,
            t('conn.Write_not_confirmed', channel=channel)
            if isinstance(failure, NotConfirmed)
            else t('conn.Write_failed', channel=channel, message=why_nothing_is_read(failure)))
        self._set_connection_led(COLOR_ORANGE)

    def _the_heater_is_read(self) -> None:
        """Its readings say what the tester did not: whether it has taken the
        heater it was told. ("It may stand on the tube" went through the whole
        of the next test, over the figures of that heater.)"""
        if self._heater_in_doubt:
            self._the_tester_answers(ABOUT_A_WRITE + self._heater_in_doubt)
            self._heater_in_doubt = ""

    def _on_written(self, channel: str, value: int) -> None:
        """... and one that did: what was said of that output is over."""
        self._the_tester_answers(ABOUT_A_WRITE + channel)
        if value and channel in HEATER_OUTPUTS:
            self._the_heater_is_driven_anew()
        if value and channel in VOLTAGES_ON_THE_TUBE:
            self._line.no_longer(ABOUT_THE_ANODE)
            # (a reading that shows it is still to come)
            self._volts_seen = max(self._volts_seen, float(value))

    def _say_a_trip_stands(self, error: int) -> None:
        """The protection has tripped - a reading says so, or a setpoint was
        refused over it: said until the tester reads without it."""
        self._line.say_for_now(ABOUT_A_TRIP, t(
            'cal.Trip_stands', error=names_of_the_error(error)))

    def _say_it_is_off_for_the_anode(self, anode: int) -> None:
        """The voltages a switch of the anode took off stay off: whoever put
        them on does it again, on the anode they are for now."""
        self._off_for_the_anode_s = time.monotonic()
        self._line.say_for_now(ABOUT_THE_ANODE, t('conn.Off_for_the_anode', anode=anode))

    def _see_the_voltages(self, *volts: float) -> None:
        """What a reading says stands on the anode and the screen: whoever
        put it on, they are not off any more. (A reading taken before the
        switch may come after it.)"""
        self._volts_seen = max(volts)
        if self._volts_seen > OFF_READS_V:
            self.health_tab.on_voltages_seen()
        if (self._line.tells_of(ABOUT_THE_ANODE) and max(volts) > OFF_READS_V
                and time.monotonic() - self._off_for_the_anode_s
                > READING_ON_ITS_WAY_S):
            self._line.no_longer(ABOUT_THE_ANODE)

    def _see_what_the_screen_takes(self, data: Dict) -> None:
        """A screen that stands without an anode takes the whole cathode
        current of the tube: an EL84 with its anode taken off by hand gave it
        7.75 W of 2, and the protection of the tester, 40 mA, does not see
        that. Nor does it see one over its rating beside an anode: 3.3 W with
        the grid at 0 V. On the Manual tab users do as they like: they are told,
        and nothing is done for them. It is the current that tells: a triode has
        none there and an empty socket has none, but the tube chosen, whose
        rating it is, may be the one for the next run. (Nothing is said of the
        two that go there on purpose: a run, which begins its curves at no anode
        voltage and watches the power itself, and the wizard of the calibration,
        with a resistor in the place of the tube.)"""
        cal = self.calibration
        volts = cal.apply_read(CHANNEL_UG2, float(data["ug2"]))
        current = cal.apply_read(CHANNEL_IG2, decode_ig2(data["ig2"]))
        watts = volts * current / MW_PER_W
        lamp = find_lamp(self.lamps, self.lamp_combo.currentText())
        limit = lamp.pig2_max if lamp is not None else None
        alone = data["ug2"] > OFF_READS_V >= data["ua"] and current >= _A_SCREEN_DRAWS_MA
        if (not (alone or (limit and watts > limit))
                or self._hw_busy_reason() in RUNS_AT_A_HEATER
                or self.calibration_tab.has_a_resistor_in_the_socket):
            self._line.no_longer(ABOUT_THE_SCREEN)
            return
        if not self._line.tells_of(ABOUT_THE_SCREEN):
            log.warning("The screen takes %.1f W at %.0f V%s", watts, volts, " without an anode voltage" if alone else "")
        told = dict(ug2=f"{volts:.0f}", pg2=f"{watts:.1f}")
        self._line.say_for_now(ABOUT_THE_SCREEN, warned(
            t('conn.Screen_without_anode', **told) if not limit
            else t('conn.Screen_without_anode_of', limit=f"{limit:g}", **told) if alone
            else t('conn.Screen_over_its_rating', tube=lamp.tube_type, limit=f"{limit:g}", **told)))

    def something_is_on(self) -> bool:
        """Whether there is something for the emergency stop to take off: a
        run, a voltage nobody drives, or what the stop before has not reached:
        with the link gone for a moment it took nothing off, and its button
        was gone over 200 V. (With the port itself gone as well.)"""
        if not self.conn_mgr.holds_a_port:
            return False
        drives = not self._emergency_lock and self._hw_busy_reason() is not None
        return drives or self._a_voltage_stands()

    def _a_voltage_stands(self) -> bool:
        """... on the tube, as far as anybody knows: by the last reading, or by
        a reset that did not get there."""
        return (self._volts_seen > OFF_READS_V
                or not set(VOLTAGES_ON_THE_TUBE).isdisjoint(self._unreset_outputs.names))

    def what_stands_on_the_tester(self) -> str:
        """What a message about an error of the program says of the tester: the
        run that goes on and how to end it, or that a voltage may stand on the
        tube and what takes it off. Nothing of a tester at rest, nor of a port
        that is closed; a window that closes says itself what it leaves, and
        its buttons go with it."""
        if self._lets_the_tester_be or not self.client or not self.client.is_open():
            return ""
        busy = self._hw_busy_reason()
        if busy in HW_BUSY_STOP_KEYS:
            return t('msg.Unexpected_run_goes_on', owner=t(HW_BUSY_LABEL_KEYS[busy]),
                     button=t(HW_BUSY_STOP_KEYS[busy]))
        # (a reset under way tells by itself what it did not reach)
        if busy is None and self._a_voltage_stands():
            return t('msg.Unexpected_may_be_live', button=t('conn.Reset_all'))
        return ""

    def _on_reset_all_clicked(self) -> None:
        # (over a port that was lost it goes on until the port is back)
        if not self.conn_mgr.holds_a_port:
            port_is_open(self, None)
            return
        failed = self._stop_everything(confirm=False)
        if failed:
            # The operator MUST know the stop did not complete: the tube may
            # still be under voltage on these channels (failure-visibility rule).
            QMessageBox.critical(
                self, t('msg.Emergency_stop'),
                t('msg.Emergency_zero_failed', channels=", ".join(failed)),
            )

    def everything_goes_off(self) -> None:
        """The emergency stop with nobody at the window: Windows ends the
        session, or the computer wakes from a sleep that took the voltages off.
        Nothing is asked and no box is opened: it would stand there until the
        program is killed - the summary of the scan cut short did, and Windows
        waited for it. The tester is asked, for nobody will ask after; and the
        points of a scan are saved before this returns, those that wait for
        their S/R/K too: nothing may be heard after it."""
        if not self.conn_mgr.holds_a_port:
            return
        # (a window that closes has said so before)
        closes, self._lets_the_tester_be = self._lets_the_tester_be, True
        try:
            self._stop_everything(confirm=True)
            with whatever_fails(), self._the_wire_first():
                self.scan_ctrl.hear_the_scan_out()
                self.srk.shutdown()
        finally:
            self._lets_the_tester_be = closes

    def everything_off_by_the_wire(self) -> None:
        """... for a thread of Windows: nothing of the window is touched, and
        whatever a run sends after it stays zero (``LM19Serial.keep_at_rest``).
        The tester is asked here too: behind a closed console there is no window
        left to stop it from."""
        client, cutoff_v = self.client, self.app_config.ug1_after_stop
        if client is not None and client.is_open():
            client.keep_at_rest(FEEDING_OUTPUTS, at_rest(OUTPUT_GRID, cutoff_v))
            with client.goes_before_the_window():
                zero_outputs(client, cutoff_v, confirm=True)

    def _stop_everything(self, *, confirm: bool) -> List[str]:
        """The emergency stop itself; the outputs it did not reach."""
        self._emergency_lock = True
        self.client.keep_at_rest(FEEDING_OUTPUTS, at_rest(OUTPUT_GRID, self.app_config.ug1_after_stop))
        self._set_write_controls_locked(True)
        self._line.say_for_now(ABOUT_THE_STOP, t('conn.Emergency_stop'))
        self._set_connection_led(COLOR_RED)

        # Flag every write/measurement worker to stop — NO blocking wait.
        # Emergency must act now; workers check their stop flag before each
        # setpoint and wind down on their own.
        self.scan_ctrl.stop_scan()
        self.scan_ctrl.stop_preheat()
        if self.srk.worker and self.srk.worker.isRunning():
            self.srk.worker.stop()
        if self.health_tab.worker and self.health_tab.worker.isRunning():
            self.health_tab.worker.stop(heater_goes_off=True)

        # Zero outputs immediately and synchronously — the definitive action.
        # (What stood there is read again: a stop that takes nothing off is
        # to be pressed once more.)
        self._volts_seen = 0.0
        failed = self._emergency_zero_outputs(confirm=confirm)
        # (the button may be pressed again, over the reset of the press before)
        self._stop_awaits_its_answer = False
        self._stop_failure_is_told = bool(failed)
        self._confirm_the_stop()

        self.scan_in_progress = False
        self.run_btn.setEnabled(False)
        self.preheat_start_btn.setEnabled(False)
        self.heater_row.ends(t('heat.Stopped'), readings=bool(failed))
        # (its worker was told to stop and will say nothing more)
        self.health_tab.on_emergency_stop()

        # Live must continue after emergency stop.
        self.conn_mgr.set_poller_active(True)
        return failed

    def _end_the_emergency(self) -> None:
        """The stop holds until the port is opened or closed."""
        self._emergency_lock = False
        self._line.no_longer(ABOUT_THE_STOP)

    def _a_run_still_writes(self) -> bool:
        """Whether the thread of a run that commands the tester is alive, or
        of a reset that was pushed aside half-way. Not the arbiter: for that
        a run told to stop is over already."""
        workers = (self.scan_ctrl.scan_worker, self.scan_ctrl.preheat_worker,
                   self.scan_ctrl.reset_worker, self.srk.worker, self.health_tab.worker)
        return any(worker is not None and worker.isRunning()
                   for worker in workers)

    def _confirm_the_stop(self) -> None:
        """The second pass of an emergency stop: a reset that asks the tester
        what it holds, in the background. The first one sends the zeros and
        waits for nothing, and a command with a byte spoiled on the way is
        dropped without a word: "stopped" stood over 250 V. With a run still
        alive it waits for its end: a run asks whether to stop before each
        setpoint it sends, and one that had just asked sends it after the
        zeros."""
        if self._a_run_still_writes():
            self._second_pass_timer.start(_SECOND_PASS_POLL_MS)
        else:
            self._second_pass_of_the_stop()

    def _second_pass_of_the_stop(self) -> None:
        """... and every one after it, until the tester confirms: a stop that
        has been told of as failed goes through a port opened anew."""
        here = (self._emergency_lock and self.client is not None
                and (self._stop_failure_is_told or self.client.is_open()))
        if here and self._a_run_still_writes():
            return
        self._second_pass_timer.stop()
        # (a reset the stop pushed aside may have its last word in the queue)
        self.scan_ctrl.hear_the_last_words()
        if not here:
            # disconnected: the next connection is another matter
            return
        self._stop_awaits_its_answer = not self._stop_failure_is_told
        self._stop_answer = ResetOutcome()
        self.scan_ctrl.reset_outputs(self.client, reset_heater=True, again=self._stop_failure_is_told)

    def _apply_trace_state(self) -> None:
        if not self.conn_mgr.is_connected:
            return
        from pathlib import Path

        trace_path = Path(__file__).resolve().parents[1] / "logs" / "com_trace.log"
        self.conn_mgr.apply_trace(self.trace_checkbox.isChecked(), trace_path)

    def _toggle_trace(self) -> None:
        self._line.no_longer(ABOUT_THE_LOG)
        self._apply_trace_state()

    def _on_trace_ended(self, why: str) -> None:
        """The log of the port cannot be written: the box says that it is
        off, and the status line why."""
        with QSignalBlocker(self.trace_checkbox):
            self.trace_checkbox.setChecked(False)
        self._line.say_for_now(ABOUT_THE_LOG, warned(t('conn.Trace_ended', error=why)))

    def _update_live_from_point(self, point: Dict) -> None:
        self._see_the_voltages(point.get("ua", 0.0), point.get("ug2", 0.0))
        self._judge_the_readings()
        self.live_panel.update_from_point(point)
        if self.conn_mgr.polling_is_paused:
            # (after a lost answer and a retry they said "no answer" on)
            self._say_the_readings_are_old('live.Paused_tag',
                                           but=self.live_panel)

    def _tube_of_the_run(self) -> Optional[LampConfig]:
        """The card of the tube the run that goes on is of: another one may have
        been chosen since, for the next. ``None`` - nothing runs."""
        driven_by = self._hw_busy_reason()
        if driven_by == HW_BUSY_HEALTH:
            return self.health_tab.run.lamp
        if driven_by == HW_BUSY_SRK:
            return self.srk.lamp_of_run
        if driven_by == HW_BUSY_SCAN and self.run_labels.record is not None:
            return find_lamp(self.lamps, self.run_labels.record["tube_type"])
        if driven_by == HW_BUSY_PREHEAT and self._heating is not None:
            return find_lamp(self.lamps, self._heating.tube_type)
        return None

    def _judge_the_readings(self) -> None:
        """Stand the live values beside the limits and the heater of the tube
        they are of. (With an ECC83 chosen while an EL84 was scanned its heater
        read "50 %", and its anode was in red.)"""
        lamp = self._tube_of_the_run() or find_lamp(self.lamps, self.lamp_combo.currentText())
        for panel in (self.live_panel, self.manual_tab.live_panel):
            panel.set_pa_limits(self._pa_max_of(lamp), self.pa_over_pct.value())
            panel.set_pg2_limits(getattr(lamp, "pig2_max", None) or 0.0, self.pig2_over_pct.value())
            panel.set_nominal_heater(getattr(lamp, "uh", 0.0), getattr(lamp, "ih", 0.0))
