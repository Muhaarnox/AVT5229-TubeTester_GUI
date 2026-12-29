import logging
from dataclasses import replace
import threading
from typing import Dict, List, Optional, Tuple
from PySide6.QtCore import QMetaMethod, QObject, QThread, Signal

from app.model_words import fit_error_text
from app.verify_words import verify_error_text
from i18n_setup import t
from lm19.app_config import AppConfig
from lm19.protocol import (
    PARAM_AN,
    PARAM_IH,
    PARAM_UA,
    PARAM_UH,
    LM19Serial,
    WireTaken,
    decode_ih,
    decode_uh,
    encode_ih,
    encode_uh,
)
from lm19.calibration import CHANNEL_IH, CHANNEL_UH, CalibrationData
from lm19.config import LampConfig
from lm19.scan import ScanSettings, run_scan
from lm19.scan.events import COMM_ABORT, ScanQuestion
from lm19.scan.exceptions import (
    GridNotHeldError,
    HealthProtectionError,
    HealthProtectionPayload,
    HeaterNotHeldError,
    OutputNotThereError,
    ProtectionError,
)
from lm19.scan.io import _interruptible_sleep, release_other_heater_channel
from lm19.scan.protection import heater_is_dead
from lm19.health import run_health_test
from lm19.ltspice_verify import LtspiceVerifyError, SecondTubeError, VerifyRequest
from lm19.safe_reset import (
    HEATER_OUTPUTS,
    PORT_ERRORS,
    ProtectionStands,
    ResetOutcome,
    leave_the_tube_unfed,
    nothing_reset,
    standing_error,
    take_off,
    take_the_voltage_off,
    zero_outputs,
    NotTaken,
    StaysOn,
)
from lm19.constants import MS_PER_S
from lm19.tube_model_base import ModelFitError
from app.trip_words import why_nothing_is_put_on, why_nothing_is_read

log = logging.getLogger(__name__)

# ── module local constants ──
# Heater ramp: a fraction of the tube's own warm-up time, clamped to a
# window. Long enough not to shock a cold cathode, short enough that the
# approach alone does not hold up a quick test.
_PREHEAT_RAMP_FRACTION = 0.2
_PREHEAT_RAMP_MIN_S = 3
_PREHEAT_RAMP_MAX_S = 12
# One step of that ramp. The number of steps is derived from it, so the
# step length and the step count cannot drift apart.
_PREHEAT_RAMP_STEP_S = 0.5
_PREHEAT_RAMP_MIN_STEPS = 6
# Tick of the warm-up countdown: the remaining whole seconds are shown
# to the user, so the tick is one second.
_PREHEAT_COUNTDOWN_S = 1.0
# How many readings one after another say that a heater draws nothing: an
# answer has no checksum.
_DEAD_BY_LOOKS = 2
# How long a check of the port or a reset waits that gave way to a command.
_WIRE_TAKEN_PAUSE_MS = 100
# How often a scan whose question waits for an answer tries to take the tube
# off again, while it is not known to be off.
_OFF_TRIED_EVERY_S = 2.0


def told_to_the_user(failure: Exception) -> str:
    """The words a run ends with: of its own where the failure has any."""
    if isinstance(failure, GridNotHeldError):
        return t("msg.Grid_not_held", told=f"{failure.told:.1f}", reads=f"{failure.reads:.1f}",
                 tab=t("tab.Manual"))
    if isinstance(failure, HeaterNotHeldError):
        unit = t("common.V") if failure.by_voltage else t("common.A")
        if failure.no_current:
            return t("msg.Heater_draws_nothing", reads=f"{failure.reads:.2f} {unit}")
        return t("msg.Heater_not_held", told=f"{failure.told:.2f} {unit}", reads=f"{failure.reads:.2f} {unit}")
    if isinstance(failure, ProtectionStands):
        return why_nothing_is_put_on(failure.error)
    if isinstance(failure, ProtectionError):
        return why_nothing_is_put_on(failure.er) if failure.er else t("msg.Taken_off_by_the_tester")
    if isinstance(failure, NotTaken):
        return t("msg.Tester_did_not_take", command=f"{failure.name}={failure.value}")
    if isinstance(failure, StaysOn):
        return t("msg.Voltage_stays_on")
    if isinstance(failure, SecondTubeError):
        return t("report.Verify_no_model_b", tube=failure.tube,
                 error=told_to_the_user(failure.failure))
    if isinstance(failure, OutputNotThereError):
        return t("msg.Output_not_there", output=t(f"common.{failure.name}"),
                 told=f"{failure.told:.1f} {t('common.V')}", reads=f"{failure.reads:.1f} {t('common.V')}")
    if isinstance(failure, LtspiceVerifyError):
        return verify_error_text(failure)
    if isinstance(failure, ModelFitError):
        return fit_error_text(failure)
    return why_nothing_is_read(failure) or type(failure).__name__


class BaseWorker(QThread):
    """Base class for worker threads with common stop/fail pattern.

    ``client`` is optional: most workers talk to the LM19 over serial,
    but some (e.g. ``OptimizeWorker``) operate purely on in-memory data
    and don't need a hardware connection — they pass ``client=None``.

    What a worker has come to is told by a signal of another name than
    ``finished``: QThread sends one of that name whenever the thread exits, on
    a stop and on a failure too.
    """

    failed = Signal(str)

    def __init__(self, client: Optional[LM19Serial] = None,
                 parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self.client = client
        self._stop_requested = False
        # Set by a window that closes or lets the port go: it sees to the
        # outputs itself, or has said that they stay as they are.
        self.leaves_the_outputs = False

    def stop(self) -> None:
        self._stop_requested = True

    @property
    def told_to_stop(self) -> bool:
        """Whether a stop was asked for: what still arrives is of a run that
        is over for the window."""
        return self._stop_requested

    def _stopped(self) -> bool:
        """The stop flag as a callable, for cancellable waits.

        ``_interruptible_sleep`` and the lm19 helpers take a ``stop``
        callback; handing them this bound method keeps one spelling of
        the flag instead of a lambda at each wait.
        """
        return self._stop_requested

    def run(self) -> None:
        try:
            self._execute()
        except Exception as exc:
            if self._stopped() and isinstance(exc, WireTaken):
                # an emergency stop: this worker was told to stop, and the
                # wire was taken from under its exchange
                log.info("Worker %s ended by an emergency stop",
                         type(self).__name__)
                return
            log.exception("Worker %s failed", type(self).__name__)
            self.failed.emit(told_to_the_user(exc))

    def _execute(self) -> None:
        raise NotImplementedError

    def _leave_the_tube_unfed(self) -> None:
        """The last thing a measurement does with the tester, however it has
        ended, and before it says so. The window resets the outputs when it hears
        of the end: busy with its plots, it left an EL84 at the last point of a
        scan for six seconds, at 13.6 W of 12."""
        if not self.leaves_the_outputs:
            leave_the_tube_unfed(self.client, told=logging.DEBUG if self._stop_requested else logging.WARNING)

    def cleanup(self, timeout_ms: int = 1500) -> bool:
        """Stop worker, wait for completion, disconnect signals.

        Returns ``True`` if the thread is stopped (or was never running) and
        its signals were disconnected. Returns ``False`` if it did not stop
        within ``timeout_ms`` — in that case signals are LEFT connected and
        the caller MUST keep its reference: a still-running ``QThread`` freed
        by GC aborts the process. Safe to call even if not running.
        """
        if self.isRunning():
            self.stop()
            if not self.wait(timeout_ms):
                log.warning(
                    "Worker %s did not stop within %d ms — keeping signals "
                    "connected; caller must retain the reference",
                    type(self).__name__, timeout_ms,
                )
                return False
        # Disconnect signals defined on this class hierarchy (not QThread builtins).
        # On PySide6 a no-receiver disconnect() does NOT raise — it
        # emits a RuntimeWarning, and a stream of those masks the real ones.
        # Check connectedness via QMetaMethod first; nothing to catch
        # afterwards.
        for cls in type(self).__mro__:
            if cls is QThread or cls is QThread.__base__:
                break
            for attr_name, attr in vars(cls).items():
                if isinstance(attr, Signal):
                    bound = getattr(self, attr_name)
                    meta = QMetaMethod.fromSignal(bound)
                    if self.isSignalConnected(meta):
                        bound.disconnect()
        return True


class ScanWorker(BaseWorker):
    progress = Signal(object)
    finished_result = Signal(object)    # the points of the run
    comm_error = Signal(object)     # a ``ScanQuestion``

    def __init__(self, client: LM19Serial, settings: ScanSettings) -> None:
        super().__init__(client)
        self.settings = replace(settings, calibration=settings.calibration.for_a_run())
        self._comm_event = threading.Event()
        self._comm_response: Optional[str] = None

    def stop(self) -> None:
        self._stop_requested = True
        self._comm_event.set()

    def respond_comm_error(self, decision: str) -> None:
        """Called from UI thread to unblock the worker after comm_error."""
        self._comm_response = decision
        self._comm_event.set()

    def _handle_comm_error(self, question: ScanQuestion) -> str:
        """Called from worker thread — blocks until UI responds. Until the
        tube is known to be off, it is told to rest again and again: the line
        may be back long before anybody has come to look."""
        self._comm_event.clear()
        self._comm_response = None
        # stop() sets _stop_requested BEFORE set(). If stop() landed
        # before the clear() above, its wakeup is erased and wait() would
        # block forever (zombie worker). Re-checking here closes every
        # interleaving: a stop() after this check finds the event cleared
        # and its set() wakes the wait below.
        if self._stop_requested:
            return COMM_ABORT
        if self.client.is_kept_at_rest:
            # (Windows took everything off, and the wire holds it there: there
            # is no cable to look at, and nothing to go on with)
            return COMM_ABORT
        self.comm_error.emit(question)
        off = question.outputs_off or question.take_off is None
        while not self._comm_event.wait(None if off else _OFF_TRIED_EVERY_S):
            off = question.take_off()
        if self._stop_requested:
            return COMM_ABORT
        return self._comm_response or COMM_ABORT

    def _execute(self) -> None:
        try:
            points = run_scan(
                self.client,
                self.settings,
                progress=self.progress.emit,
                stop=lambda: self._stop_requested,
                on_comm_error=self._handle_comm_error,
            )
        except WireTaken:
            if not self._stopped():
                raise
            # an emergency stop before the first reading: the run is over,
            # and the window waits to hear it
            points = []
        finally:
            self._leave_the_tube_unfed()
        self.finished_result.emit(points)


class PreheatWorker(BaseWorker):
    progress = Signal(float, float, int)
    # The warm-up ran to its end. (By the ``finished`` of its thread a preheat
    # stopped or failed read as warmed up.)
    warmed = Signal()

    def __init__(
        self,
        client: LM19Serial,
        target_uh: float,
        target_ih: float,
        warmup_s: int,
        calibration: Optional[CalibrationData] = None,
        voltages_off: bool = False,
    ) -> None:
        super().__init__(client)
        self._voltages_off = voltages_off
        self.target_uh = target_uh
        self.target_ih = target_ih
        self.warmup_s = warmup_s
        # Heater setpoints get SET feedforward, progress readings are
        # reported in the physical domain. None → identity.
        self.calibration = calibration.for_a_run() if calibration is not None else None
        # Whether a heater setpoint has gone out: from then on a preheat
        # that fails leaves the heater where it last set it.
        self.heater_commanded = False

    def _cal_set(self, channel: str, value: float) -> float:
        return (self.calibration.apply_set(channel, value)
                if self.calibration is not None else value)

    def _cal_read(self, channel: str, value: float) -> float:
        return (self.calibration.apply_read(channel, value)
                if self.calibration is not None else value)

    def _execute(self) -> None:
        use_uh = self.target_uh > 0.0
        target = self.target_uh if use_uh else self.target_ih
        if target <= 0.0:
            raise ValueError("Target heater value is zero")

        # Ramp starts from the current physical value so calibrated and
        # commanded domains agree on the step sizes.
        if use_uh:
            start_value = self._cal_read(
                CHANNEL_UH, decode_uh(self.client.get_param(PARAM_UH, real=True)))
        else:
            start_value = self._cal_read(
                CHANNEL_IH, decode_ih(self.client.get_param(PARAM_IH, real=True)))

        if self._stop_requested:
            return
        self._end_over_an_error()
        if self._voltages_off and take_the_voltage_off(self.client, stop=self._stopped):
            log.info("The anode and the screen were taken off for the tube to warm up")
        # (a write that fails may still have reached the tester)
        self.heater_commanded = True
        release_other_heater_channel(self.client, use_uh)

        if start_value > target:
            if not self._set_heater(use_uh, target):
                return
            self._emit_readings(0)
        else:
            ramp_s = max(_PREHEAT_RAMP_MIN_S,
                         min(_PREHEAT_RAMP_MAX_S,
                             int(self.warmup_s * _PREHEAT_RAMP_FRACTION)))
            steps = max(_PREHEAT_RAMP_MIN_STEPS,
                        int(ramp_s / _PREHEAT_RAMP_STEP_S))
            for step in range(steps):
                value = start_value + (step + 1) / steps * (target - start_value)
                if not self._set_heater(use_uh, value):
                    return
                self._emit_readings(0)
                if _interruptible_sleep(_PREHEAT_RAMP_STEP_S, self._stopped):
                    return

        remaining = self.warmup_s
        looks_dead = 0
        while True:
            self._end_over_an_error()
            uh, ih = self._emit_readings(remaining)
            looks_dead = looks_dead + 1 if heater_is_dead(uh, ih, use_uh) else 0
            if looks_dead == _DEAD_BY_LOOKS:
                # (counted to its end over a broken thread, the warm-up was
                # called complete at 0.000 A)
                self.failed.emit(t("msg.Preheat_draws_nothing", reads=(
                    f"{uh:.2f} {t('common.V')}" if use_uh else f"{ih:.3f} {t('common.A')}")))
                return
            if remaining <= 0 and not looks_dead:
                break
            if _interruptible_sleep(_PREHEAT_COUNTDOWN_S, self._stopped):
                return
            remaining = max(remaining - 1, 0)

        self.warmed.emit()

    def _end_over_an_error(self) -> None:
        """A heater that shorts trips the protection: the tester takes it off
        and obeys whatever it is sent next. The warm-up went on over that,
        nineteen commands up the ramp, and counted its time to the end."""
        error = standing_error(self.client)
        if not error:
            return
        try:
            for name in HEATER_OUTPUTS:     # a copy of the last command may
                take_off(self.client, name)     # have come after the trip
            self.heater_commanded = False
        except PORT_ERRORS as exc:
            log.warning("Whether the heater is off after the trip is not "
                        "known: %s", exc)
        raise ProtectionStands(error)

    def _set_heater(self, use_uh: bool, value: float) -> bool:
        """Send heater setpoint (Uh or Ih) — working point, SET feedforward.
        Whether it was sent: not once a stop was asked for. An emergency stop
        has just taken the heater off, and it would be back on."""
        self._end_over_an_error()
        if self._stop_requested:
            return False
        # before the write: one that fails may still have reached the tester
        self.heater_commanded = True
        if use_uh:
            self.client.set_param(PARAM_UH, encode_uh(self._cal_set(CHANNEL_UH, value)))
        else:
            self.client.set_param(PARAM_IH, encode_ih(self._cal_set(CHANNEL_IH, value)))
        return True

    def _emit_readings(self, remaining: int) -> Tuple[float, float]:
        """Emit physical (calibrated) Uh/Ih readings for the UI: both, by
        whichever of them the tube is heated ("Uh: 0.00 V" stood over the 13 V
        of one heated by its current); what was read."""
        uh = self._cal_read(
            CHANNEL_UH, decode_uh(self.client.get_param(PARAM_UH, real=True)))
        ih = self._cal_read(
            CHANNEL_IH, decode_ih(self.client.get_param(PARAM_IH, real=True)))
        self.progress.emit(uh, ih, remaining)
        return uh, ih


def live_reading(client: LM19Serial) -> Dict[str, int]:
    """What the window shows as live, as the tester sends it: every measured
    value of one frame, with the range of its anode current and the error
    that stands, in one CRC-checked snapshot; only the number of the anode is
    a separate query."""
    snap = client.get_snapshot()
    return {
        "ua": snap.ua,
        "ug1": snap.ug1,
        "ug2": snap.ug2,
        "uh": snap.uh,
        "ih": snap.ih,
        "ia": snap.ia,
        "ia_range": snap.ia_range,
        "ig2": snap.ig2,
        "an": client.get_param(PARAM_AN, real=False),
        "er": snap.er,
    }


class ParamPoller(BaseWorker):
    updated = Signal(object)

    def __init__(self, client: LM19Serial, interval_ms: int = 800) -> None:
        super().__init__(client)
        self.interval_ms = interval_ms
        self._active = True
        self._failing = False

    def set_active(self, active: bool) -> None:
        if active and not self._active:
            # whoever held the tester meanwhile showed readings of its own:
            # a wire that is silent still has to be told anew
            self._failing = False
        self._active = active

    def _execute(self) -> None:
        while not self._stop_requested:
            if not self._active or not self.client.is_open():
                self.msleep(self.interval_ms)
                continue
            try:
                with self.client.polls():
                    data = live_reading(self.client)
            except WireTaken:
                pass    # somebody went first: the next tick reads
            except PORT_ERRORS as exc:
                # Narrow except (programming errors propagate to
                # BaseWorker.run → log.exception + failed), log the comm
                # error, and emit failed once per failure STREAK: at every
                # poll it would flash the COM-error status/LED for the whole
                # outage.
                if not self._failing:
                    self._failing = True
                    log.warning("Live poll failed: %s", exc)
                    self.failed.emit(why_nothing_is_read(exc))
            else:
                if self._failing:
                    self._failing = False
                    log.info("Live poll recovered")
                self.updated.emit(data)
            self.msleep(self.interval_ms)


class CheckComWorker(BaseWorker):
    answered = Signal(int)              # the anode voltage the tester reads, V

    def __init__(self, client: LM19Serial) -> None:
        super().__init__(client)

    def _execute(self) -> None:
        while not self._stop_requested:
            try:
                with self.client.polls():
                    value = self.client.get_param(PARAM_UA, real=True)
            except WireTaken:
                # a command went first: that says nothing of the port
                self.msleep(_WIRE_TAKEN_PAUSE_MS)
                continue
            self.answered.emit(value)
            return


class ResetWorker(BaseWorker):
    # What the reset reached and what it did not (a ``ResetOutcome``);
    # emitted before ``failed`` and ``over``.
    outcome = Signal(object)
    # The last word of a reset, however it has ended.
    over = Signal()

    def __init__(
        self,
        client: LM19Serial,
        ug1_value: float,
        ug1_settle_s: float = 0.3,
        reset_heater: bool = True,
        order: Optional[List[str]] = None,
        again: bool = False,
    ) -> None:
        super().__init__(client)
        self.ug1_value = ug1_value
        self.ug1_settle_s = ug1_settle_s
        self.reset_heater = reset_heater
        # None: the one order of the reset (lm19.safe_reset); a part of the
        # outputs comes in that order too (a reset that waited for this one)
        self.order = order
        # Whether a reset before it did not get there: the port is opened anew
        # for it (an adapter plugged in again is not heard through the old
        # one), and the log has been told.
        self.again = again

    def run(self) -> None:
        try:
            super().run()
        finally:
            # (a reset asked for meanwhile waits for this word alone)
            self.over.emit()

    def _execute(self) -> None:
        outcome = self._reset()
        self.outcome.emit(outcome)
        if not outcome.complete:
            # A reset that did not zero every output must NOT report
            # success: HV may still sit on the tube while the UI shows a
            # completed reset.
            self.failed.emit(t('conn.Reset_left', channels=", ".join(outcome.failed)))

    def _reset(self) -> ResetOutcome:
        """Best-effort safety reset: a write that fails never stops the
        outputs after it from being zeroed. A command lost on the way raises
        nothing: only the tester knows what it holds. It does not queue with
        the poll: with the answers lost every reading of it held the wire for
        two seconds, and the voltage went off ten after the run.

        What the window has to send meanwhile goes first, and the reset begins
        anew after it. Left half-way for a question about the heater, it had
        taken the screen off, and 150 V stood on the anode."""
        while True:
            try:
                with self.client.goes_before_readings():
                    if self.again:
                        self.client.reopen()
                    return zero_outputs(
                        self.client, self.ug1_value, reset_heater=self.reset_heater,
                        order=self.order, after_grid=self._let_the_bias_establish,
                        confirm=True, told=logging.DEBUG if self.again else logging.WARNING)
            except WireTaken:
                if self._stop_requested:
                    # (whoever ends the runs for good resets the outputs)
                    return nothing_reset(self.reset_heater, self.order)
                self.msleep(_WIRE_TAKEN_PAUSE_MS)
            except PORT_ERRORS as exc:
                log.debug("The port does not open: %s", exc)
                return nothing_reset(self.reset_heater, self.order)

    def _let_the_bias_establish(self) -> None:
        """The grid supply is slow: wait for the cutoff bias before the
        remaining outputs are sequenced. A plain sleep — this is a safety
        path that must run to completion."""
        if self.ug1_settle_s > 0:
            self.msleep(int(self.ug1_settle_s * MS_PER_S))


class HealthWorker(BaseWorker):
    progress = Signal(object)
    finished_result = Signal(object)    # the measurement
    # Emitted instead of ``failed`` when Pa/Pg2 safety limit trips during
    # the OP-approach ramp. Payload is a ``HealthProtectionPayload``
    # dataclass with all diagnostics for the UI dialog.
    protection_triggered = Signal(object)

    def __init__(
        self,
        client: LM19Serial,
        lamp: LampConfig,
        app_config: AppConfig,
        calibration: CalibrationData,
        lamp_id: str,
        name: str,
        reference_mode: str,
        reference: Optional[Dict],
        emission_enabled: bool,
        measurement_plan: Optional[Dict],
        warmup_s: int,
    ) -> None:
        super().__init__(client)
        self.lamp = lamp
        self.app_config = app_config
        self.calibration = calibration.for_a_run()
        self.lamp_id = lamp_id
        self.name = name
        self.reference_mode = reference_mode
        self.reference = reference
        self.emission_enabled = emission_enabled
        self.measurement_plan = measurement_plan
        self.warmup_s = warmup_s
        self._heater_goes_off = False

    def stop(self, heater_goes_off: bool = False) -> None:
        """*heater_goes_off* - whoever stops the test takes the heater off as
        well. Else a test stopped with the heater lowered gives it back to
        the tube on its way out: it stays on."""
        # before the flag that ends the test, which asks for this one next
        self._heater_goes_off = self._heater_goes_off or heater_goes_off
        super().stop()

    def _execute(self) -> None:
        tripped: Optional[HealthProtectionPayload] = None
        try:
            measurement = run_health_test(
                client=self.client,
                lamp=self.lamp,
                cfg=self.app_config,
                calibration=self.calibration,
                lamp_id=self.lamp_id,
                name=self.name,
                reference_mode=self.reference_mode,
                reference=self.reference,
                emission_enabled=self.emission_enabled,
                measurement_plan=self.measurement_plan,
                warmup_s=self.warmup_s,
                progress=self.progress.emit,
                stop=lambda: self._stop_requested,
                heater_goes_off=lambda: self._heater_goes_off,
            )
        except HealthProtectionError as exc:
            log.warning("Health protection tripped: %s", exc)
            tripped = exc.payload
        finally:
            self._leave_the_tube_unfed()
        if tripped is not None:
            self.protection_triggered.emit(tripped)
            return
        if self._stop_requested:
            # A test that was told to stop has no result: the outputs may
            # have been zeroed under its last readings.
            log.info("Health test ran to its end after a stop request — "
                     "the result is dropped")
            return
        self.finished_result.emit(measurement)

    def run(self) -> None:
        """Suppress ``failed`` on a user stop. ``run_health_test`` raises
        ``RuntimeError('Health test stopped')`` when stopped mid-SRK (so no
        partial result is emitted as complete); that is not a user-visible
        error, so do not surface it as one."""
        try:
            self._execute()
        except Exception as exc:
            if self._stop_requested:
                log.info("The Health test told to stop has ended: %s: %s", type(exc).__name__, exc)
                return
            log.exception("HealthWorker failed")
            self.failed.emit(told_to_the_user(exc))


# How long a window that closes waits for a check to end, ms: an LTspice that is
# killed may be seconds in going, and a fit under way runs to its end.
AMP_VERIFY_ENDS_WITHIN_MS = 10_000


class AmpVerifyWorker(BaseWorker):
    """Run the LTspice amplifier verification off the UI thread.

    Pure-compute worker (``client=None``): fits the model, drives LTspice
    batch runs and emits the parsed ``VerifyResult``. ``stop()`` is polled
    between runs and while LTspice executes — a cancelled job still emits
    its partial result (with a ``VERIFY_WARN_CANCELLED`` warning) so
    completed runs stay visible.
    """

    progress = Signal(object)         # {"code": one of VERIFY_STEPS, figures}
    finished_result = Signal(object)  # VerifyResult

    def __init__(self, request: VerifyRequest, workdir: str,
                 ltspice_exe: Optional[str] = None, parent: Optional[QObject] = None) -> None:
        super().__init__(client=None, parent=parent)
        self._request = request
        self._workdir = workdir
        self._ltspice_exe = ltspice_exe

    def _execute(self) -> None:
        from lm19.ltspice_verify import run_verification

        result = run_verification(
            self._request,
            workdir=self._workdir,
            ltspice_exe=self._ltspice_exe,
            stop=lambda: self._stop_requested,
            progress=self.progress.emit,
        )
        self.finished_result.emit(result)
