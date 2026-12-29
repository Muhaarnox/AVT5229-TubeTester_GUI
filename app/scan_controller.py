"""Scan orchestration — owns scan, preheat, and reset workers."""

import logging
import time
from typing import Dict, Iterable, List, Optional, Tuple

from PySide6.QtCore import QCoreApplication, QEvent, QObject, Signal

from lm19.app_config import AppConfig
from lm19.calibration import CalibrationData
from lm19.protocol import LM19Serial
from lm19.safe_reset import (
    HEATER_OUTPUTS, ResetOutcome, in_reset_order, nothing_reset,
    outputs_to_reset,
)
from lm19.scan import ScanSettings, scan_point_count
from lm19.scan.events import SCAN_EVENT_REFINE_COUNT
from app.unexpected import whatever_fails
from app.workers import ScanWorker, PreheatWorker, ResetWorker

log = logging.getLogger(__name__)

# ── module local constants ──
# How long shutdown() waits for each worker to stop before giving up and
# keeping its reference (so a still-running QThread is not freed by GC).
_WORKER_SHUTDOWN_WAIT_MS = 1500
# A reset waiting for the one before it starts when that one has said its
# last word; its thread is then on its way out, and this is how long it
# is given to get there.
_RESET_HANDOVER_WAIT_MS = 1500

# Why ``reset_outputs`` took nothing on: the outputs keep their setpoints.
RESET_DROPPED_PORT_CLOSED = "port_closed"


class ScanController(QObject):
    """Manages scan, preheat, and reset worker lifecycle.

    Emits signals for all scan events — does NOT touch UI widgets.
    """

    # --- scan signals ---
    scan_started = Signal()
    scan_progress = Signal(object)          # point dict (data or event)
    scan_finished = Signal(list)            # list of points
    scan_failed = Signal(str)               # error message
    scan_comm_error = Signal(object)        # a ``ScanQuestion``

    # --- preheat signals ---
    preheat_started = Signal()
    preheat_progress = Signal(float, float, int)  # uh, ih, remaining
    preheat_finished = Signal()
    preheat_failed = Signal(str)

    # --- reset signals ---
    reset_finished = Signal()
    reset_failed = Signal(str)
    # What a reset reached and what it did not (a ``ResetOutcome``).
    reset_outcome = Signal(object)

    def __init__(self, app_config: AppConfig, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self._app_config = app_config
        self._scan_worker: Optional[ScanWorker] = None
        self._preheat_worker: Optional[PreheatWorker] = None
        self._reset_worker: Optional[ResetWorker] = None
        # Outputs asked to be reset while a reset was running and not
        # among its outputs: they get a reset of their own after it.
        self._queued_reset: Tuple[str, ...] = ()
        self._queued_reset_client: Optional[LM19Serial] = None

        self.scan_in_progress: bool = False
        # Whether the run that goes on, or the last one, was told to stop:
        # nothing starts by itself after it. (Its worker may be gone by the
        # time its end is heard of.)
        self.scan_was_stopped: bool = False
        self.preheat_done: bool = False
        self.scan_total_points: int = 0
        # Every point the run that goes on, or the last one, has given: what
        # is shown of them may be cleared away as it runs.
        self.points_of_the_run: List[Dict] = []
        self._scan_start_time: Optional[float] = None

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def scan_worker(self) -> Optional[ScanWorker]:
        return self._scan_worker

    @property
    def preheat_worker(self) -> Optional[PreheatWorker]:
        return self._preheat_worker

    @property
    def reset_worker(self) -> Optional[ResetWorker]:
        return self._reset_worker

    @property
    def is_scanning(self) -> bool:
        return self.scan_in_progress

    @property
    def is_resetting(self) -> bool:
        """A reset runs, or one waits for it: the tester is not free until
        the waiting one has run too."""
        running = self._reset_worker is not None and self._reset_worker.isRunning()
        return running or bool(self._queued_reset)

    def resets_any_of(self, names: Iterable[str]) -> bool:
        """Whether a reset that runs, or one that waits for it, goes through
        one of these outputs: it will not stand for long."""
        worker = self._reset_worker
        running = (outputs_to_reset(worker.reset_heater, worker.order)
                   if worker is not None and worker.isRunning() else ())
        return not set(names).isdisjoint((*running, *self._queued_reset))

    @property
    def reset_waits(self) -> bool:
        """Outputs wait for their reset behind the one that runs."""
        return bool(self._queued_reset)

    @property
    def scan_start_time(self) -> Optional[float]:
        return self._scan_start_time

    def count_from_now(self) -> None:
        """The clock of the scan starts with its curves: with the warm-up of the
        tube on it, "3 hours left" stood over the first points of half an hour."""
        self._scan_start_time = time.monotonic()

    # ------------------------------------------------------------------
    # Scan
    # ------------------------------------------------------------------

    def start_scan(self, client: LM19Serial, settings: ScanSettings) -> None:
        """Start a scan with the given settings."""
        if self._scan_worker and self._scan_worker.isRunning():
            return
        # Drop any stale signal connections from a previous worker. Without
        # this, queued signals (progress/finished/comm_error) from the prior
        # worker's run() can fire on the new worker's slots after re-assign.
        if self._scan_worker:
            self._scan_worker.cleanup()
            self._scan_worker = None
        self.scan_total_points = scan_point_count(settings)
        self.points_of_the_run = []
        self._scan_start_time = time.monotonic()
        self.scan_in_progress = True
        self.scan_was_stopped = False

        self._scan_worker = ScanWorker(client, settings)
        self._scan_worker.progress.connect(self._on_scan_progress)
        self._scan_worker.finished_result.connect(self._on_scan_finished)
        self._scan_worker.failed.connect(self._on_scan_failed)
        self._scan_worker.comm_error.connect(self.scan_comm_error.emit)
        self._scan_worker.start()
        self.scan_started.emit()

    def stop_scan(self) -> None:
        """Request scan stop."""
        if self._scan_worker:
            self._scan_worker.stop()
            self.scan_was_stopped = True

    def respond_comm_error(self, decision: str) -> None:
        """Forward UI decision to scan worker."""
        if self._scan_worker:
            self._scan_worker.respond_comm_error(decision)

    def _on_scan_progress(self, point: Dict) -> None:
        event = point.get("event")
        if event == SCAN_EVENT_REFINE_COUNT:
            self.scan_total_points += point.get("count", 0)
        elif not event:
            self.points_of_the_run.append(point)
        self.scan_progress.emit(point)

    def _on_scan_finished(self, points: List[Dict]) -> None:
        self.scan_in_progress = False
        self.scan_finished.emit(points)

    def _on_scan_failed(self, message: str) -> None:
        self.scan_in_progress = False
        self.scan_failed.emit(message)

    # ------------------------------------------------------------------
    # Preheat
    # ------------------------------------------------------------------

    def start_preheat(
        self,
        client: LM19Serial,
        target_uh: float,
        target_ih: float,
        warmup_s: int,
        calibration: Optional[CalibrationData] = None,
        voltages_off: bool = False,
    ) -> None:
        """Start the heater preheat sequence.

        *calibration* is threaded into ``PreheatWorker``: heater
        setpoints get SET feedforward, progress readings become physical.
        *voltages_off* - what stands on the anode and the screen is taken off
        first.
        """
        if self._preheat_worker and self._preheat_worker.isRunning():
            return
        if self._preheat_worker:
            self._preheat_worker.cleanup()
            self._preheat_worker = None
        self.preheat_done = False
        self._preheat_worker = PreheatWorker(
            client, target_uh, target_ih, warmup_s, calibration=calibration,
            voltages_off=voltages_off)
        self._preheat_worker.progress.connect(self.preheat_progress.emit)
        self._preheat_worker.warmed.connect(self._on_preheat_finished)
        self._preheat_worker.failed.connect(self.preheat_failed.emit)
        self._preheat_worker.start()
        self.preheat_started.emit()

    def stop_preheat(self) -> None:
        """Stop the preheat worker."""
        if self._preheat_worker:
            self._preheat_worker.stop()

    def _on_preheat_finished(self) -> None:
        self.preheat_done = True
        self.preheat_finished.emit()

    # ------------------------------------------------------------------
    # Reset outputs
    # ------------------------------------------------------------------

    def reset_outputs(
        self,
        client: LM19Serial,
        reset_heater: bool = True,
        reset_order: Optional[List[str]] = None,
        *,
        again: bool = False,
    ) -> Optional[str]:
        """Start a reset worker to safely zero device outputs; *again* - a
        reset before it did not reach them, and the port is opened anew.

        Returns ``None`` when the reset was taken, or
        ``RESET_DROPPED_PORT_CLOSED`` when the request was DROPPED (no way
        to zero the outputs). The
        caller must surface a dropped request to the operator:
        a silently ignored reset leaves the tube energized while the UI
        implies a safe state.

        A request that comes while a reset runs is not dropped: the outputs
        it asks for that the running reset does not go through get a reset
        of their own right after it (a stop that keeps the heater, then one
        that turns it off, turns it off). Whatever that later reset comes
        to is told by ``reset_outcome`` like any other — a "not reset" too,
        when it cannot be started.
        """
        if not client or not (again or client.is_open()):
            log.warning("reset_outputs dropped — port closed; outputs "
                        "keep their last setpoints")
            return RESET_DROPPED_PORT_CLOSED
        # When this reset zeroes the heater, drain a still-running preheat
        # worker first: PreheatWorker writes Uh/Ih setpoints between ramp steps
        # and would re-assert the heater after ResetWorker zeroes it (the
        # firmware serializes single commands, not the two logical sequences).
        # stop_preheat() only flags the worker; here we wait for it to actually
        # exit. Keep the reference if it does not drain — a live QThread freed
        # by GC aborts the process.
        if (reset_heater and self._preheat_worker
                and self._preheat_worker.isRunning()):
            if self._preheat_worker.cleanup():
                self._preheat_worker = None
            else:
                log.warning(
                    "preheat worker did not drain before heater reset — "
                    "Uh/Ih re-assert risk")
        if self._reset_worker and self._reset_worker.isRunning():
            running = outputs_to_reset(self._reset_worker.reset_heater,
                                       self._reset_worker.order)
            missing = tuple(name for name in
                            outputs_to_reset(reset_heater, reset_order)
                            if name not in running)
            if missing:
                self._queued_reset = in_reset_order(
                    self._queued_reset + missing)
                self._queued_reset_client = client
                log.info("Reset of %s waits for the running reset",
                         ", ".join(missing))
            return None
        if self._reset_worker:
            self._reset_worker.cleanup()
            self._reset_worker = None
        self._reset_worker = ResetWorker(
            client,
            self._app_config.ug1_after_stop,
            ug1_settle_s=self._app_config.ug1_settle_s,
            reset_heater=reset_heater,
            order=reset_order,
            again=again,
        )
        self._reset_worker.over.connect(self.reset_finished.emit)
        self._reset_worker.failed.connect(self.reset_failed.emit)
        self._reset_worker.outcome.connect(self._on_reset_outcome)
        self._reset_worker.over.connect(self._start_the_queued_reset)
        self._reset_worker.start()
        return None

    def _on_reset_outcome(self, outcome: ResetOutcome) -> None:
        # (a slot of this object: ``hear_the_last_words`` delivers to it)
        self.reset_outcome.emit(outcome)

    def hear_the_last_words(self) -> None:
        """Hear at once what the workers that have ended said: their signals
        cross threads and wait in the queue of this one."""
        QCoreApplication.sendPostedEvents(self, QEvent.Type.MetaCall)

    def hear_the_scan_out(self) -> None:
        """Wait for a scan that was told to stop, and hear its end: its points
        are kept by the time this returns."""
        worker = self._scan_worker
        if worker is not None and worker.isRunning() and not worker.wait(_WORKER_SHUTDOWN_WAIT_MS):
            log.warning("The scan told to stop still runs")
        self.hear_the_last_words()

    def _start_the_queued_reset(self) -> None:
        """The reset that ran has said its last word: the outputs asked for
        meanwhile get theirs."""
        queued, client = self._queued_reset, self._queued_reset_client
        if not queued:
            return
        self._queued_reset = ()
        self._queued_reset_client = None
        worker = self._reset_worker
        if (worker is not None and worker.isRunning()
                and not worker.wait(_RESET_HANDOVER_WAIT_MS)):
            log.warning("Reset of %s not started — the reset before it "
                        "does not end", ", ".join(queued))
            self.reset_outcome.emit(nothing_reset(True, queued))
            return
        reset_heater = any(name in HEATER_OUTPUTS for name in queued)
        if self.reset_outputs(client, reset_heater, list(queued)) is not None:
            log.warning("Reset of %s not started — the port is closed",
                        ", ".join(queued))
            self.reset_outcome.emit(nothing_reset(True, queued))

    def _drop_the_queued_reset(self) -> None:
        """A reset that waits is not going to run (the workers are shut
        down): what it was to reach is told as not reached."""
        queued = self._queued_reset
        if not queued:
            return
        self._queued_reset = ()
        self._queued_reset_client = None
        log.warning("Reset of %s dropped — the workers are shut down",
                    ", ".join(queued))
        self.reset_outcome.emit(nothing_reset(True, queued))

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    def shutdown(self) -> None:
        """Stop all workers, for a window that closes or lets the port go.

        A worker that does not stop within the timeout keeps its reference so
        a still-running QThread is not freed by GC (which aborts the process);
        it is logged and left to terminate with the process. What the ones
        that did stop said last has been heard by the time this returns: the
        end of a scan that came after the port was closed asked for a reset
        that could not be made, and alarmed of a voltage that was off. One
        that fails to end leaves the others to be ended all the same.
        """
        self._drop_the_queued_reset()
        if self.scan_in_progress:
            self.scan_was_stopped = True
        attrs = ["_scan_worker", "_preheat_worker", "_reset_worker"]
        for attr in attrs:
            with whatever_fails():
                w = getattr(self, attr)
                if w and w.isRunning():
                    w.stop()
        for attr in attrs:
            with whatever_fails():
                w = getattr(self, attr)
                if w and w.isRunning() and not w.wait(_WORKER_SHUTDOWN_WAIT_MS):
                    log.warning("%s still running at shutdown — keeping reference",
                                type(w).__name__)
                    if isinstance(w, ResetWorker):
                        # (nobody will hear what it comes to)
                        self.reset_outcome.emit(nothing_reset(w.reset_heater, w.order))
                    continue
                setattr(self, attr, None)
        self.hear_the_last_words()
