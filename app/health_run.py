"""A Health test from its start to its end: the buttons that start and stop it,
the wait for its preheat, the worker that makes it, and what is said of it on
the way."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Dict, Optional, Tuple

from PySide6.QtCore import QCoreApplication, QEvent, QObject, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox, QGroupBox, QHBoxLayout, QLabel, QMessageBox, QProgressBar, QPushButton,
)

from app.health_heater import HeaterAnswer, answer_of_the_heater, read_the_heater
from app.health_protection_dialog import show_health_protection_dialog
from app.health_stop import StopLine
from app.hw_ownership import port_is_open
from app.trip_words import why_nothing_is_read
from app.ui_theme import (
    HEALTH_PREHEAT_POLL_MS,
    HEALTH_PREHEAT_TIMEOUT_FACTOR,
    HEALTH_PREHEAT_TIMEOUT_MARGIN_S,
    HEALTH_PROGRESS_END,
    HEALTH_PROGRESS_HOLD,
    HEALTH_PROGRESS_OP,
    HEALTH_PROGRESS_SRK,
    HEALTH_PROGRESS_UH80,
    MARGIN,
    SPACING_NORMAL,
)
from app.workers import HealthWorker
from i18n_setup import t
from lm19.constants import PERCENT
from lm19.health import WARM_UP_UNFINISHED_KEY
from lm19.health_events import (
    HEALTH_EVENT_ANODE_SYNC,
    HEALTH_EVENT_BIAS_SERVO,
    HEALTH_EVENT_BIAS_SERVO_ACCEPT,
    HEALTH_EVENT_EMISSION_SWEEP,
    HEALTH_EVENT_HEATER_NOT_BACK,
    HEALTH_EVENT_LIVE_POINT,
    HEALTH_EVENT_OP_HOLD,
    HEALTH_EVENT_OP_RAMP,
    HEALTH_EVENT_SRK_PROGRESS,
    HEALTH_EVENT_STEP,
    HEALTH_EVENT_UH80_STABILIZING,
    HEALTH_PHASE_OP,
    HEALTH_PHASE_SRK,
    HEALTH_PHASE_UH80,
)
from lm19.label_formats import change_text
from lm19.safe_reset import PORT_ERRORS, ResetOutcome, left_live, outputs_to_reset

if TYPE_CHECKING:
    from app.app_context import AppContext
    from app.health_steps import StepsBox
    from app.live_panel import LivePanel
    from lm19.config import LampConfig
    from lm19.protocol import LM19Serial
    from lm19.scan.exceptions import HealthProtectionPayload

log = logging.getLogger(__name__)

# ── module local constants ──
# What the phases of a test are called, and where on its bar each begins.
_PHASES: Dict[str, Tuple[str, int]] = {
    HEALTH_PHASE_OP: ("health.phase_op", HEALTH_PROGRESS_OP),
    HEALTH_PHASE_SRK: ("health.phase_srk", HEALTH_PROGRESS_SRK),
    HEALTH_PHASE_UH80: ("health.phase_uh80", HEALTH_PROGRESS_UH80),
}
# How long a stop waits for the worker to notice.
_STOP_WAIT_MS = 2000


@dataclass(frozen=True)
class AskedTest:
    """The test as the tab asks for it."""
    lamp: LampConfig
    lamp_id: str
    name: str
    mfg_date: str                       # (the panel may name the next lamp before this test ends)
    reference_mode: str
    reference: Dict
    emission_enabled: bool
    plan: Dict


class RunControls(QObject):
    """What starts, follows and stops a test - one at a time - or the preheat
    it waits for. However it ends - with a result, by a failure, by any of the
    stops - the tab is left ready for the next (:meth:`_leave`). Its box of
    buttons and its row of status the tab lays out."""

    # the preheat of the test that waited is over: it may begin
    warmed = Signal()
    # there is no test any more, however it ended
    over = Signal()
    # ... and it had a result: its record
    finished = Signal(object)

    def __init__(self, ctx: AppContext, live_panel: LivePanel, steps: StepsBox, *,
                 tests_emission: Callable[[], bool]) -> None:
        """*tests_emission* - whether the plan has the emission step."""
        super().__init__()
        self._ctx = ctx
        self._tests_emission = tests_emission
        self._live_panel = live_panel
        self._steps = steps
        self.worker: Optional[HealthWorker] = None
        # the tube of the test that runs, or of the last one
        self.lamp: Optional[LampConfig] = None
        self.goes_on = False
        # A test is to begin by itself once its preheat is over: it is one
        # that goes on, though the tester is driven by the preheat.
        self.waits_for_its_preheat = False
        # the tube a test waiting for its preheat is of
        self._preheating = ""
        self._preheat_began_s = 0.0
        self._warmup_s = 0
        self._mfg_date = ""
        # the user let it begin before the tube had warmed up
        self._begun_unwarmed = False
        self._reset_requested = False
        self._build()
        self._stop_line = StopLine(self.progress_label.setText)
        self._preheat_poll = QTimer(self)
        self._preheat_poll.setInterval(HEALTH_PREHEAT_POLL_MS)
        self._preheat_poll.timeout.connect(self._look_at_the_preheat)
        self.stop_btn.clicked.connect(self.stop_keep_heater)
        self.stop_all_btn.clicked.connect(self.stop_and_heater_off)

    def _build(self) -> None:
        # (stands in another box, among what a test is asked to do)
        self.auto_preheat_cb = QCheckBox(t("health.Auto_preheat_if_needed"))
        self.auto_preheat_cb.setChecked(True)
        self.auto_preheat_cb.setToolTip(t("tip.Health_auto_preheat"))
        self.quick_btn = QPushButton(t("health.Quick_test"))
        self.quick_btn.setToolTip(t("tip.Health_quick_test"))
        self.stop_btn = QPushButton(t("health.Stop"))
        self.stop_btn.setToolTip(t("tip.Health_stop_keep_heater"))
        self.stop_all_btn = QPushButton(t("health.Stop_heater_off"))
        self.stop_all_btn.setToolTip(t("tip.Health_stop_heater_off"))
        self.live_state = QLabel(t("health.State_idle"))
        self.progress = QProgressBar()
        self._empty_the_bar()
        self.progress.setToolTip(t("tip.Health_progress"))
        self.progress_label = QLabel(t("health.Progress_idle"))
        # (which outputs a failed reset has left live is a long sentence: on
        # one line it took half of the history)
        self.progress_label.setWordWrap(True)

        self.box = QGroupBox(t("health.Actions"))
        # (others stand in the same row)
        self.buttons = QHBoxLayout(self.box)
        self.buttons.setContentsMargins(MARGIN, MARGIN, MARGIN, MARGIN)
        self.buttons.setSpacing(SPACING_NORMAL)
        for button in (self.quick_btn, self.stop_btn, self.stop_all_btn):
            self.buttons.addWidget(button)
        # One status row instead of three stacked ones: state and phase
        # labels keep their natural width, the bar absorbs the leftover.
        self.status = QHBoxLayout()
        self.status.setSpacing(SPACING_NORMAL)
        self.status.addWidget(self.live_state)
        self.status.addWidget(self.progress, 1)
        self.status.addWidget(self.progress_label)

    def _empty_the_bar(self) -> None:
        self.progress.setRange(0, int(PERCENT))
        self.progress.setValue(0)

    @property
    def drives_the_tester(self) -> bool:
        """Whether a test has the tester to itself: while its thread lives, and
        until its end has been heard here. That is a moment later: a scan begun
        in it was switched off by the reset this end asks for."""
        return self.worker is not None and (self.goes_on or self.worker.isRunning())

    # ── whether one may start ──

    def offer(self, plan_is_good: bool = True) -> None:
        """The button of the test is alive while a press does something: not in
        a test, nor while one waits for its preheat - a press was passed over
        there without a word -, nor under an emergency stop, which holds the
        tester till it is connected anew."""
        busy = self.waits_for_its_preheat or self.drives_the_tester
        self.quick_btn.setEnabled(plan_is_good and not busy and not self._ctx.get_write_locked())

    def heater_is_ready(self, client: LM19Serial, lamp: LampConfig, preheated: bool = False) -> bool:
        """Confirm the heater is that of the tube and hot enough to start
        a test.

        Returns True when the test should proceed. Returns False when
        the user aborted, or when a preheat was launched (the test will
        be auto-resumed on preheat completion). *preheated* — one has just
        run for this test: another is not started without asking.
        """
        self._begun_unwarmed = False
        try:
            answer = answer_of_the_heater(
                self.box, self._ctx, client, lamp, read_the_heater(self._ctx, client, lamp),
                auto_preheat=self.auto_preheat_cb.isChecked(), preheated=preheated,
                emission=self._tests_emission())
        except PORT_ERRORS as exc:
            self._start_failed(why_nothing_is_read(exc))
            return False
        if answer is HeaterAnswer.HEAT:
            self.preheat(lamp)
        self._begun_unwarmed = answer is HeaterAnswer.MEASURE_UNWARMED
        return answer in (HeaterAnswer.MEASURE, HeaterAnswer.MEASURE_UNWARMED)

    def _start_failed(self, reason: str) -> None:
        """The tester did not answer while a test was starting: the tab is
        left ready for the next attempt, and the reason is told."""
        log.warning("Health test not started — the tester did not answer: "
                    "%s", reason)
        self._leave()
        self.live_state.setText(t("health.State_error"))
        self.progress_label.setText(t("health.Progress_failed"))
        QMessageBox.critical(self.box, t("msg.Error"),
                             t("health.Start_no_answer", error=reason))

    def is_free(self) -> bool:
        """Whether the worker of the test before is out of the way. (Normally
        it is: the button is off during a test. One that hung stays, and the
        refusal must be visible.)"""
        # cleanup() joins the thread and
        # disconnects signals — queued cross-thread emissions of the old
        # worker must not land in slots and contaminate the new run. Of a
        # thread that hung the reference is kept: a live QThread freed by
        # GC aborts the process.
        if self.worker and (self.worker.isRunning() or not self.worker.cleanup()):
            QMessageBox.warning(self.box, t("health.Quick_test"), t("health.Worker_stuck_msg"))
            return False
        self.worker = None
        return True

    # ── the preheat a test waits for ──

    def preheat(self, lamp: LampConfig) -> None:
        """Ask the window for a preheat and wait for it — only for one that
        runs: a preheat turned off on the Measure tab, or one the window
        refused to start, is not waited for (a preheat finished earlier in
        the session would otherwise read as this one, and the test asked
        for the same preheat over and over)."""
        self._stop_line.forget()
        if not self._ctx.get_preheat_enabled():
            self._not_waited_for(t("health.Preheat_disabled"))
            return
        self.waits_for_its_preheat = True
        self.offer()
        self._preheating = lamp.tube_type
        self._preheat_began_s = time.monotonic()
        self._warmup_s = max(1, int(self._ctx.get_preheat_seconds(lamp)))
        self._empty_the_bar()
        self.progress_label.setText(t("health.Preheat_auto_starting"))
        self.live_state.setText(t("health.State_wait_preheat"))
        # False: the window refused it and said why; a request that
        # says nothing is taken as started
        if self._ctx.request_start_preheat(lamp) is False:
            self._not_waited_for(t("health.Preheat_not_started"))
            return
        self._preheat_poll.start()

    def _not_waited_for(self, why: str) -> None:
        """The test is not started: there is no preheat to wait for."""
        self._leave()
        self.live_state.setText(t("health.State_idle"))
        self.progress_label.setText(why)

    def _look_at_the_preheat(self) -> None:
        if not self.waits_for_its_preheat:
            self._preheat_poll.stop()
            return
        if self._ctx.get_preheat_done():
            self.waits_for_its_preheat = False
            self.offer()
            self._preheat_poll.stop()
            self.progress.setValue(self.progress.maximum())
            self.progress_label.setText(t("health.Preheat_auto_ready"))
            # The wait is over whatever the start below comes to: a start
            # that is refused must not leave the tab "waiting preheat".
            self.live_state.setText(t("health.State_idle"))
            self.warmed.emit()
            return
        elapsed = time.monotonic() - self._preheat_began_s
        total = self._warmup_s
        # Without a deadline a dead preheat worker or a heater
        # fault left Quick test waiting forever with no signal.
        deadline = total * HEALTH_PREHEAT_TIMEOUT_FACTOR + HEALTH_PREHEAT_TIMEOUT_MARGIN_S
        if elapsed > deadline:
            log.warning("Preheat wait timed out after %.0f s "
                        "(warmup %d s, deadline %.0f s) — test aborted",
                        elapsed, total, deadline)
            self._clean_up()
            self.live_state.setText(t("health.State_error"))
            self.progress_label.setText(t("health.Preheat_timeout", elapsed=int(elapsed)))
            QMessageBox.warning(self.box, t("msg.Error"), t("health.Preheat_timeout_msg", elapsed=int(elapsed)))
            return
        left = self._ctx.get_preheat_left_s()
        if left is None:
            # (on its way up; the time of the card is counted from there)
            self.progress.setValue(0)
            self.progress_label.setText(t("health.Preheat_rising", total=total))
            return
        warmed = max(0.0, total - left)
        self.progress.setValue(int(min(99.0, warmed / total * PERCENT)))
        self.progress_label.setText(t("health.Preheat_progress", elapsed=int(warmed), remaining=max(0, round(left)),
                                      total=total))

    def on_preheat_failed(self) -> None:
        """The preheat this tab was waiting for did not happen (the window
        has told why): the wait ends now, not at its deadline."""
        if not self.waits_for_its_preheat:
            return
        self._leave()
        self.live_state.setText(t("health.State_error"))
        self.progress_label.setText(t("health.Preheat_failed"))

    def on_preheat_stopped(self) -> None:
        """The preheat this tab was waiting for was stopped on the Measure
        tab: the test is not started — not at once as if warmed up, and
        not at the deadline of the wait."""
        if self.waits_for_its_preheat:
            self._not_waited_for(t("health.Preheat_stopped"))

    def on_tube_changed(self, tube_type: str) -> None:
        """Another tube is chosen: the test that waits is of the tube before,
        and so is the heater. Started by itself it measured an EL84 at
        12.6 V."""
        if not self.waits_for_its_preheat or tube_type == self._preheating:
            return
        self.stop_and_heater_off()
        # why, in a word: what became of the heater is told beside it
        # once the reset has answered
        self.live_state.setText(t("health.State_tube_changed"))

    # ── the test ──

    def launch(self, client: LM19Serial, test: AskedTest) -> None:
        self._ctx.set_poller_active(False)
        self.quick_btn.setEnabled(False)
        self._stop_line.forget()
        self._empty_the_bar()
        self.progress_label.setText(t("health.Progress_starting"))
        self.live_state.setText(t("health.State_running"))
        self._mfg_date = test.mfg_date
        self.lamp = test.lamp
        self.goes_on = True
        self.worker = HealthWorker(
            client=client,
            lamp=test.lamp,
            app_config=self._ctx.get_app_config(),
            calibration=self._ctx.get_calibration(),
            lamp_id=test.lamp_id,
            name=test.name,
            reference_mode=test.reference_mode,
            reference=test.reference,
            emission_enabled=test.emission_enabled,
            measurement_plan=test.plan,
            warmup_s=int(test.lamp.warmup_s),
        )
        self.worker.progress.connect(self._on_progress)
        self.worker.finished_result.connect(self._on_finished)
        self.worker.failed.connect(self._on_failed)
        self.worker.protection_triggered.connect(self._on_protection_triggered)
        self.worker.finished.connect(self._on_its_thread_over)
        self.worker.start()

    def _on_its_thread_over(self) -> None:
        """A thread that did not end in the time a stop gave it is kept until it
        does (``BaseWorker``), and the button of the test with it: nothing but
        its own end says that it is over. The button stood grey for good, and
        the line went on saying that the thread had not stopped."""
        if self.goes_on or self.worker is None or self.worker.isRunning():
            return
        self.worker = None
        self._stop_line.tell()
        self.over.emit()

    def _on_progress(self, evt: Dict) -> None:
        event = evt.get("event")
        if event == HEALTH_EVENT_HEATER_NOT_BACK:
            # (of a test that was stopped as well: the tube keeps its heater)
            self._ctx.on_write_failed(evt["channel"], evt["failure"])
        elif not self.goes_on:
            # A worker told to stop keeps reporting until it notices; what
            # it says after the tab left the test is about a test that is
            # over.
            pass
        elif event == HEALTH_EVENT_ANODE_SYNC:
            self._say_the_anode(evt)
        elif event == HEALTH_EVENT_STEP:
            step = str(evt.get("step", ""))
            name_key, begins = _PHASES.get(step, ("", self.progress.value()))
            self.progress_label.setText(t("health.Progress_step", step=t(name_key) if name_key else step))
            self._bar_goes_on(begins, begins, 0.0)
        elif event == HEALTH_EVENT_SRK_PROGRESS:
            done, total = int(evt.get("done", 0)), int(evt.get("total", 1))
            self._bar_goes_on(HEALTH_PROGRESS_SRK, HEALTH_PROGRESS_UH80, done / max(1, total))
            self.progress_label.setText(t(
                "health.Progress_step", step=t("health.SRK_progress", done=done, total=total)))
        elif event == HEALTH_EVENT_LIVE_POINT:
            point = evt.get("point") or {}
            self._live_panel.update_from_point(point)
            self._steps.add(point)
        elif event == HEALTH_EVENT_OP_RAMP:
            self._say_the_ramp(evt)
        elif event == HEALTH_EVENT_OP_HOLD:
            self._say_the_hold(evt)
        elif event == HEALTH_EVENT_BIAS_SERVO:
            # Live readings arrive via the live_point the probe emits just
            # before this event; here only the phase label is updated.
            self.progress_label.setText(t("health.Progress_bias_servo", i=int(evt.get("iteration", 0)),
                                          max=int(evt.get("max_iterations", 0))))
        elif event == HEALTH_EVENT_BIAS_SERVO_ACCEPT:
            self._steps.accept_the_servo(evt.get("bias_shift_v"))
        elif event == HEALTH_EVENT_EMISSION_SWEEP:
            ratio = evt.get("ratio")
            self.progress_label.setText(t(
                "health.Progress_em_sweep", i=int(evt.get("step_idx", 0)), max=int(evt.get("total_steps", 0)),
                pct=int(round(float(ratio) * PERCENT)) if isinstance(ratio, (int, float)) else 0))
        elif event == HEALTH_EVENT_UH80_STABILIZING:
            self._say_the_heater_settles(evt)

    def _say_the_anode(self, evt: Dict) -> None:
        if not evt.get("confirmed", False):
            self.progress_label.setText(t("health.An_readback_failed"))
            return
        try:
            self._live_panel.set_an(int(evt.get("actual_an")), of_the_run=True)
        except (TypeError, ValueError):
            # int(None) → TypeError; int("foo") → ValueError.
            # Both mean firmware sent unexpected payload — skip
            # this update silently.
            pass

    def _say_the_ramp(self, evt: Dict) -> None:
        step, total = int(evt.get("step_idx", 0)), int(evt.get("total_steps", 1))
        ug1 = float(evt.get("ug1", 0.0))
        self._bar_goes_on(HEALTH_PROGRESS_OP, HEALTH_PROGRESS_HOLD, step / max(1, total))
        self.progress_label.setText(t("health.Progress_op_ramp", step=step, total=total, ug1=f"{ug1:.1f}",
                                      target=f"{float(evt.get('target_ug1', 0.0)):.1f}"))
        # Reuse live-point update so Ia/Pa/Ig2/etc. show the ramp value.
        self._live_panel.update_from_point({
            "ua": evt.get("ua"),
            "ug1": ug1,
            "ug2": evt.get("ug2"),
            "uh": evt.get("uh"),
            "ih": evt.get("ih"),
            "ia": evt.get("ia_ma"),
            "ig2": evt.get("ig2_ma") if evt.get("ig2_ma") is not None else 0.0,
        })

    def _say_the_hold(self, evt: Dict) -> None:
        since, lasts = float(evt["elapsed_s"]), max(float(evt["total_s"]), 1.0)
        self._bar_goes_on(HEALTH_PROGRESS_HOLD, HEALTH_PROGRESS_SRK, since / lasts)
        self.progress_label.setText(t("health.Progress_op_hold", left=max(0, round(lasts - since)),
                                      change=change_text(float(evt["changed_pct"]))))
        self._live_panel.update_from_point(evt["point"])

    def _say_the_heater_settles(self, evt: Dict) -> None:
        most_s = int(evt.get("t_max_s", 1))
        self._bar_goes_on(HEALTH_PROGRESS_UH80, HEALTH_PROGRESS_END, int(evt.get("elapsed_s", 0)) / max(1, most_s))
        self.progress_label.setText(t("health.Progress_uh80_eta", eta=int(evt.get("eta_s", 0)), max=most_s))
        self._live_panel.update_some({
            "ua": evt.get("ua"), "ia": evt.get("ia_ma"),
            "ig2": evt.get("ig2_ma"), "uh": evt.get("uh"),
            "ih": evt.get("ih")})

    def _bar_goes_on(self, begins: int, ends: int, share: float) -> None:
        """The bar *share* of the way through a phase. It never goes back: the
        wait for the lowered heater took it from 80 % to 0, and every level of
        a sweep waits anew."""
        there = begins + (ends - begins) * min(max(share, 0.0), 1.0)
        self.progress.setValue(max(self.progress.value(), int(there)))

    def say_done(self, done: bool) -> None:
        """A test was made to its end; or none has been, of the tube chosen."""
        self.live_state.setText(t("health.State_done" if done else "health.State_idle"))
        self.progress.setValue(HEALTH_PROGRESS_END if done else 0)
        self.progress_label.setText(t("health.Progress_completed" if done else "health.Progress_idle"))

    # ── its ends ──

    def _leave(self) -> None:
        """Whatever ended the test — a result, a failure, a stop, a start
        that did not happen — the tab is no longer in one: nothing is
        waited for, the live view of the steps has nothing to return to,
        and the next test can be started."""
        self.waits_for_its_preheat = False
        self.goes_on = False
        self._steps.leave()
        self._preheat_poll.stop()
        self.offer()
        self._empty_the_bar()           # (one that ended well fills it again)

    def _clean_up(self) -> None:
        self._leave()
        # cleanup() and not a bare wait(), whose word is easy to miss: a live
        # QThread dropped to GC aborts the process, and its signals would
        # stay connected.
        if self.worker and not self.worker.cleanup():
            # Zombie: keep the reference (BaseWorker contract) and make
            # the degradation visible in the tab; a late finish still
            # lands in _on_finished and retries this cleanup.
            self.live_state.setText(t("health.State_error"))
            self.progress_label.setText(t("health.Worker_stuck"))
        else:
            self.worker = None
        self._ctx.set_poller_active(True)
        self._reset_outputs(keep_heater=True)
        self.over.emit()

    def _on_finished(self, measurement: Dict) -> None:
        self._clean_up()
        self.say_done(True)
        if self._mfg_date:
            measurement["mfg_date"] = self._mfg_date
        if self._begun_unwarmed:
            measurement.setdefault("conditions", {})[WARM_UP_UNFINISHED_KEY] = True
        self.finished.emit(measurement)

    def _on_failed(self, message: str) -> None:
        self._clean_up()
        self.live_state.setText(t("health.State_error"))
        self.progress_label.setText(t("health.Progress_failed"))
        QMessageBox.critical(self.box, t("msg.Error"), message)

    def _on_protection_triggered(self, payload: HealthProtectionPayload) -> None:
        """Pa/Pg2 safety limit tripped during OP-approach ramp.

        Worker has already restored Ug1 to safe lock before emitting; we
        finish the same cleanup as a normal failure and show a dedicated
        diagnostic dialog instead of the generic error message.
        """
        self._clean_up()
        self.live_state.setText(t("health.State_error"))
        self.progress_label.setText(t("health.Progress_protection", kind=payload.kind.upper()))
        show_health_protection_dialog(self.box, payload)

    def stop_keep_heater(self) -> None:
        self._stop(keep_heater=True)

    def stop_and_heater_off(self) -> None:
        self._stop(keep_heater=False)

    def _stop(self, keep_heater: bool) -> None:
        runs = bool(self.worker and self.worker.isRunning())
        if not (runs or self.goes_on or self.waits_for_its_preheat) and self._ctx.get_client() is None:
            # (no port has been opened, or it was let go: "NOT reset" would be
            # said of a tester nobody has talked to)
            port_is_open(self.box, None)
            return
        if runs:
            # cleanup() stops + waits + disconnects signals. If it does NOT
            # drain within the timeout, keep the reference (a live QThread freed
            # by GC aborts the process) and warn — do not silently reset outputs
            # and re-enable controls while a live worker can still command
            # Ua/Ug1 under the reset.
            self.worker.stop(heater_goes_off=not keep_heater)
            if self.worker.cleanup(timeout_ms=_STOP_WAIT_MS):
                self.worker = None
            else:
                log.warning("Health worker did not stop within 2 s — keeping "
                            "reference; outputs reset is best-effort")
        self._leave()
        self.live_state.setText(t("health.State_idle"))
        self._stop_line.wait_for(outputs_to_reset(reset_heater=not keep_heater))
        self._reset_outputs(keep_heater=keep_heater)
        self._ctx.set_poller_active(True)
        self.over.emit()

    def _reset_outputs(self, keep_heater: bool) -> None:
        if self._reset_requested:
            return
        self._reset_requested = True
        try:
            if keep_heater:
                self._ctx.request_stop_keep_heater()
            else:
                self._ctx.request_stop_all()
        finally:
            self._reset_requested = False

    def on_emergency_stop(self) -> None:
        """The emergency stop of the window zeroed the outputs itself and
        told the worker to stop without waiting for it. A stopped worker
        sends nothing, so the tab is told here that its test is over."""
        if not (self.goes_on or self.waits_for_its_preheat):
            return
        self._leave()
        self.live_state.setText(t("health.State_emergency"))
        self.progress_label.setText(t("health.Stopped_emergency"))

    def on_abandoned(self, *, port_closes: bool = True) -> None:
        """The window disconnected leaving the tester as it stands ("just
        disconnect"): the test is over for the tab, and the line says the
        tester stays at its last point - or that its thread has not ended, and
        keeps the port open."""
        if not (self.goes_on or self.waits_for_its_preheat):
            return
        by_preheat = not self.goes_on
        self._leave()
        self.live_state.setText(t("health.State_idle"))
        self.progress_label.setText(t("health.Stopped_abandoned" if port_closes else "health.Worker_stuck"))
        self._stop_line.abandoned(left_live(by_preheat), is_told=port_closes)

    # what became of the outputs after a stop

    def on_reset_outcome(self, outcome: ResetOutcome) -> None:
        self._stop_line.on_reset_outcome(outcome)

    def on_heater_seen_off(self) -> None:
        self._stop_line.on_heater_seen_off()

    def on_heater_seen_on(self) -> None:
        self._stop_line.on_heater_seen_on()

    def on_voltages_seen(self) -> None:
        self._stop_line.on_voltages_seen()

    def shutdown(self) -> None:
        """End the test for a window that closes or lets the port go. What it
        said last has been heard by the time this returns: the result of one
        that had just come to its end is kept."""
        if self.worker is None:
            return
        self.worker.leaves_the_outputs = True
        ended = self.worker.cleanup()
        QCoreApplication.sendPostedEvents(self, QEvent.Type.MetaCall)
        if ended:
            self.worker = None
