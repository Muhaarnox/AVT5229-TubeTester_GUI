"""Background worker for amplifier optimization.

Runs grid sweep + swing sweep + parallel Pareto refinement, emitting
progress signals for the UI. Inherits :class:`BaseWorker` for the
unified ``stop()`` / ``cleanup()`` / error-emit pattern shared with
``ScanWorker``, ``HealthWorker`` etc. (the worker doesn't need a
hardware ``client`` — it operates purely on in-memory data).
"""

from __future__ import annotations

import logging
import math
import time
from typing import TYPE_CHECKING, Dict, List, Optional

from PySide6.QtCore import QObject, Signal

from app.workers import BaseWorker
from lm19.amplifier.constants import CIRCUIT_PP
from lm19.optimizer_refine import PARETO_REFINE_MAX, PARETO_REFINE_WORKERS, REFINE_STAGES_PER_POINT

if TYPE_CHECKING:
    from lm19.optimizer import OptimizerConstraints, OptimizerResult
    from lm19.tube_model_base import TubeModelProtocol

log = logging.getLogger(__name__)


class OptimizeWorker(BaseWorker):
    """Run full optimization pipeline in background thread.

    Phases:
        1. Grid sweep (0–50%)
        2. Swing sweep (50–70%)   — handled inside optimize_*
        3. Pareto refinement (70–100%) — parallel scipy

    Signals:
        progress(current_pct, phase_text, left): 0–100 progress + label, and
            about how many seconds the run still takes (None - not known).
        finished_ok(OptimizerResult): successful result.
        finished_err(str, OptimizerResult or None): the error, and the run
            that ended with it (none where it broke off): what the run was
            hindered by is told with it. Not emitted on cancellation.
    """

    progress = Signal(int, str, object)  # (percent 0-100, phase label, seconds left or None)
    finished_ok = Signal(object)       # OptimizerResult
    finished_err = Signal(str, object)  # error text, OptimizerResult or None
    finished_cancelled = Signal()      # terminal signal on user cancel

    # What share of the run each phase ends at, percent
    _GRID_BEGINS_PCT = 5
    _GRID_PCT = 50
    _SWING_PCT = 70
    _REFINE_PCT = 100
    # A phase tells how long is left by its own pace, once it has gone on for so
    # long; and the bar of a grid is told of anew so often.
    _PACE_IS_KNOWN_AFTER_S = 2.0
    _TOLD_EVERY_S = 1.0

    def __init__(
        self,
        points: List[Dict],
        constraints: "OptimizerConstraints",
        ub: float,
        model: Optional["TubeModelProtocol"] = None,
        ug2_filter: Optional[float] = None,
        ug2_values: Optional[List[float]] = None,
        ug1_values: Optional[List[float]] = None,
        use_model_path: bool = False,
        points_b: Optional[List[Dict]] = None,
        parent: Optional[QObject] = None,
    ) -> None:
        # client=None — optimizer operates on already-collected points.
        super().__init__(client=None, parent=parent)
        self._points = points
        self._constraints = constraints
        self._ub = ub
        self._model = model
        self._ug2_filter = ug2_filter
        self._ug2_values = ug2_values
        self._ug1_values = ug1_values
        self._use_model_path = use_model_path
        self._points_b = points_b
        self._grid_told_pct = 0
        self._grid_told_at = 0.0
        # when the phase that goes on began, and what a stage of the grid takes
        self._phase_began = 0.0
        self._stage_takes_s: Optional[float] = None
        # The run has come to an end of its own, and said so.
        self._over = False

    # ── Aliases for UI binding + cancelled-callback shape ────────────
    # The UI binds ``opt_cancel_btn.clicked`` to ``worker.cancel`` and
    # the inner ``optimize_*`` calls receive ``cancelled=lambda: ...``,
    # so we expose ``cancel()`` and ``_cancelled`` as thin wrappers
    # over ``BaseWorker.stop()`` / ``_stop_requested``.

    def cancel(self) -> None:
        """Alias for :meth:`stop` — kept for UI button binding."""
        self.stop()

    @property
    def _cancelled(self) -> bool:
        """Alias for ``_stop_requested`` — read by inner cancellation lambdas."""
        return self._stop_requested

    def run(self) -> None:
        """Override BaseWorker.run() to suppress error emit on cancellation and
        emit a terminal ``finished_cancelled``.

        BaseWorker.run() always emits ``failed`` on exceptions; here a cancelled
        run can raise mid-sweep (e.g. scipy interrupted) and we don't want to
        surface that as an error. But ``_execute`` also *returns* silently at
        its ``if self._cancelled: return`` points — without a terminal signal
        the UI would stay stuck in the running state (neither finished_ok nor
        finished_err fires). ``finished_cancelled`` resolves that for both the
        return and the suppressed-error cancel paths. A run that has told its end
        is not cancelled: whoever hears it lets the worker go, which asks it to
        stop while its thread still runs.
        """
        try:
            self._execute()
        except Exception as exc:
            log.exception("OptimizeWorker failed")
            if not self._stop_requested:
                self.finished_err.emit(str(exc), None)
                return
        if self._stop_requested and not self._over:
            self.finished_cancelled.emit()

    def _execute(self) -> None:
        self._phase_began = time.monotonic()
        self._tell_the_grid_is_at(self._GRID_BEGINS_PCT)
        if self._cancelled:
            return
        result = self._sweep()
        if self._cancelled:
            return
        self.progress.emit(self._SWING_PCT, "opt_phase_swing", None)
        if result.error:
            self._over = True
            self.finished_err.emit(result.error, result)
            return
        if result.pareto_front:
            self._refine(result)
        self._see_how_sure_the_offer_is(result)
        if not self._cancelled:
            self.progress.emit(self._REFINE_PCT, "opt_phase_done", None)
            self._over = True
            self.finished_ok.emit(result)

    # ── the grid, with the swing sweep inside it ──

    def _sweep(self) -> "OptimizerResult":
        """The grid of the circuit: of a pair, of a model by itself, or of the
        measured points."""
        from lm19.optimizer import (
            fixed_screen_voltage, optimize_measurements, optimize_model, optimize_pp,
        )
        # (asked at every level of the loops of the grid, a cancel is heard
        # within a few evaluations even mid-row)
        how = dict(cancelled=self._stopped, on_progress=self._on_grid_progress)
        if self._constraints.circuit == CIRCUIT_PP:
            return optimize_pp(
                self._points, ub=self._ub,
                constraints=self._constraints,
                points_b=self._points_b,
                ug2_filter=self._ug2_filter,
                model=self._model, **how)
        if self._use_model_path and self._model is not None:
            return optimize_model(
                self._model, self._constraints,
                ug1_values=self._ug1_values,
                # a screen the run does not sweep stays where the
                # analysis has it
                ug2=fixed_screen_voltage(self._ug2_filter, self._points,
                                         self._model),
                points=self._points, **how)
        # Pass model so optimizer can use DFT in refine when hd_method
        # is auto/dft and model is available, even on measurements path.
        return optimize_measurements(
            self._points, ub=self._ub,
            constraints=self._constraints,
            ug2_filter=self._ug2_filter,
            ug2_values=self._ug2_values,
            model=self._model, **how)

    def _on_grid_progress(self, done: int, total: int) -> None:
        """How far the sweep of the grid is: without it the bar froze at its
        beginning for the entire phase."""
        if total <= 0:
            return
        took = time.monotonic() - self._phase_began
        left = None
        if took >= self._PACE_IS_KNOWN_AFTER_S:
            self._stage_takes_s = took / done
            left = self._stage_takes_s * (total - done + PARETO_REFINE_MAX * REFINE_STAGES_PER_POINT)
        span = self._GRID_PCT - self._GRID_BEGINS_PCT
        self._tell_the_grid_is_at(self._GRID_BEGINS_PCT + int(span * done / total), left)

    def _tell_the_grid_is_at(self, pct: int, left: Optional[float] = None) -> None:
        """Another per cent is told of, or that time has passed: not every row,
        to flood the queue of the window."""
        now = time.monotonic()
        if pct != self._grid_told_pct or now - self._grid_told_at >= self._TOLD_EVERY_S:
            self._grid_told_pct, self._grid_told_at = pct, now
            self.progress.emit(pct, "opt_phase_grid", left)

    # ── its front, point by point ──

    def _refine(self, result: "OptimizerResult") -> None:
        """Refine the front of the grid, and pick the best of what comes of it."""
        from lm19.optimizer import _score, refine_pareto_front
        self._phase_began = time.monotonic()
        count = min(len(result.pareto_front), PARETO_REFINE_MAX)
        self.progress.emit(self._SWING_PCT, "opt_phase_refine", None if self._stage_takes_s is None
                           else self._stage_takes_s * count * REFINE_STAGES_PER_POINT)
        warnings: List[str] = []
        refined = refine_pareto_front(
            result.pareto_front,
            points=self._points,
            model=self._model,
            constraints=self._constraints,
            ug2_filter=self._ug2_filter,
            ug1_values=self._ug1_values,
            cancelled=self._stopped,
            on_progress=self._on_refine_progress,
            points_b=self._points_b,
            warnings_out=warnings,
        )
        for warning in warnings:
            if warning != result.warning and warning not in result.warnings:
                result.warnings.append(warning)
        result.refined_pareto = refined
        if refined:
            result.refined = min(refined, key=lambda point: _score(point, self._constraints))

    def _see_how_sure_the_offer_is(self, result: "OptimizerResult") -> None:
        from lm19.optimizer_refine import thd_not_told
        if result.offered is not None:
            result.thd_may_be = thd_not_told(
                result.offered, self._points, self._constraints, self._ug2_filter, self._points_b,
                cancelled=self._stopped)

    def _on_refine_progress(self, current: int, total: int) -> None:
        if total <= 0:
            return
        took = time.monotonic() - self._phase_began
        # (so many of them go on side by side, and end together)
        rounds, in_all = (math.ceil(count / PARETO_REFINE_WORKERS) for count in (current, total))
        left = took / rounds * (in_all - rounds)
        span = self._REFINE_PCT - self._SWING_PCT
        self.progress.emit(int(self._SWING_PCT + span * current / total), f"opt_phase_refine_n|{current}|{total}",
                           left if took >= self._PACE_IS_KNOWN_AFTER_S and left > 0.0 else None)
