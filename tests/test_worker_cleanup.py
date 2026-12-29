"""Tests for BaseWorker.cleanup, subclass cleanup, and RunControls.shutdown."""

import threading
from unittest.mock import MagicMock, patch

import pytest
from PySide6.QtCore import QMetaMethod, QThread, Signal

from i18n_setup import t
from app.workers import (
    AmpVerifyWorker,
    BaseWorker,
    ScanWorker,
    PreheatWorker,
    ParamPoller,
    CheckComWorker,
    ResetWorker,
    HealthWorker,
)
from lm19.app_config import AppConfig
from lm19.calibration import CalibrationData
from lm19.config import find_lamp, load_lamps
from lm19.constants import TOPOLOGY_PENTODE, TOPOLOGY_TRIODE
from lm19.safe_reset import HEATER_OUTPUTS
from lm19.scan.settings import ScanRange, ScanSettings
from lm19.srk import SrkSettings
from tests._fake_device import HoldsWhatItIsTold
from tests._health_rig import make_health_tab
from tests._main_window import amplifier_of
from tests._sim_rig import wait_for

pytestmark = pytest.mark.usefixtures("qapp")


class _TestWorker(BaseWorker):
    """Concrete worker for testing."""

    def __init__(self):
        super().__init__(MagicMock())

    def _execute(self):
        pass


# ---------------------------------------------------------------------------
# BaseWorker.cleanup
# ---------------------------------------------------------------------------

class TestBaseWorkerCleanup:
    def test_cleanup_stops_and_waits(self):
        w = _TestWorker()
        w.isRunning = MagicMock(return_value=True)
        w.stop = MagicMock()
        w.wait = MagicMock()
        w.cleanup(timeout_ms=2000)
        w.stop.assert_called_once()
        w.wait.assert_called_once_with(2000)

    def test_cleanup_idempotent(self):
        """A second cleanup finds the worker as the first left it."""
        w = _TestWorker()
        assert w.cleanup() is True
        assert w.cleanup() is True

    def test_cleanup_returns_false_when_wait_times_out(self):
        """A worker that does not stop in time must report False so the caller
        keeps its reference — a live QThread freed by GC aborts the process."""
        w = _TestWorker()
        w.isRunning = MagicMock(return_value=True)
        w.stop = MagicMock()
        w.wait = MagicMock(return_value=False)
        assert w.cleanup() is False
        w.stop.assert_called_once()


# ---------------------------------------------------------------------------
class TestCleanupEmitsNoWarnings:
    """On PySide6 a no-receiver disconnect() emits RuntimeWarning
    instead of raising — the old except branch was dead and 22 warnings
    spammed stderr, masking real ones. cleanup() must stay warning-free
    both with and without connected receivers."""

    def test_cleanup_unconnected_no_runtime_warnings(self):
        import warnings
        w = _TestWorker()
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            assert w.cleanup() is True
        runtime = [x for x in rec if issubclass(x.category, RuntimeWarning)]
        assert not runtime, f"disconnect spam is back: {runtime[0].message}"

    def test_cleanup_connected_disconnects_without_warnings(self):
        import warnings
        w = _TestWorker()
        got = []
        w.failed.connect(got.append)
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            assert w.cleanup() is True
        assert not [x for x in rec
                    if issubclass(x.category, RuntimeWarning)]
        w.failed.emit("late")           # disconnected — nothing arrives
        assert got == []


# Subclass cleanup — each worker type must support cleanup without error
# ---------------------------------------------------------------------------

def _of_one_point() -> ScanSettings:
    level = ScanRange(0.0, 0.0, 1.0)
    return ScanSettings(ua=level, ug1=level, ug2=level, uh=6.3, ih=0.3, calibration=CalibrationData())


def _workers() -> dict:
    """One worker of every kind the program has, by its class."""
    from app.model_dialog import _CompareWorker, _FitWorker
    from app.optimize_worker import OptimizeWorker
    from app.srk_widget import SrkWorker
    client, anything = MagicMock(), MagicMock()
    srk = SrkSettings(240.0, 260.0, -8.0, -6.0, 250.0, calibration=CalibrationData())
    return {type(worker): worker for worker in (
        ScanWorker(client, _of_one_point()), PreheatWorker(client, 6.3, 0.0, 30),
        ParamPoller(client, interval_ms=500), CheckComWorker(client),
        ResetWorker(client, 8.0), AmpVerifyWorker(anything, "workdir"),
        HealthWorker(client, lamp=anything, app_config=anything,
                     calibration=anything, lamp_id="L1", name="test",
                     reference_mode="none", reference=None, emission_enabled=False,
                     measurement_plan=None, warmup_s=0),
        SrkWorker(client, srk, repeats=1),
        OptimizeWorker([], anything, 250.0), _CompareWorker([], TOPOLOGY_TRIODE),
        _FitWorker(anything, [], TOPOLOGY_TRIODE))}


def _kinds_of_worker() -> set:
    """Every worker class of the program."""
    _workers()
    found, look = set(), [BaseWorker]
    while look:
        for kind in look.pop().__subclasses__():
            if kind.__module__.startswith("app."):
                found.add(kind)
                look.append(kind)
    return found


def _signals_of(kind: type) -> list:
    return [name for owner in kind.__mro__ if owner not in (QThread, QThread.__base__)
            for name, value in vars(owner).items() if isinstance(value, Signal)]


class TestSubclassCleanup:
    """A worker put away says nothing more: a signal left on would reach the
    window in the middle of the next run."""

    def test_the_table_holds_every_kind(self):
        assert set(_workers()) == _kinds_of_worker()

    @pytest.mark.parametrize("name", sorted(kind.__name__ for kind in _kinds_of_worker()))
    def test_every_signal_is_cut_off(self, name):
        (worker,) = [w for kind, w in _workers().items() if kind.__name__ == name]
        signals = [getattr(worker, signal) for signal in _signals_of(type(worker))]
        for signal in signals:
            signal.connect(lambda *args: None)

        def connected():
            return [worker.isSignalConnected(QMetaMethod.fromSignal(s)) for s in signals]

        assert len(signals) > 1 and all(connected())
        assert worker.cleanup() is True
        assert not any(connected())

    def test_a_failure_is_said_by_the_one_signal_of_the_base(self):
        """A ``failed`` of its own would stand before that of the base."""
        assert [kind.__name__ for kind in _kinds_of_worker()
                if "failed" in vars(kind)] == []


# ---------------------------------------------------------------------------
# RunControls.shutdown
# ---------------------------------------------------------------------------

class TestHealthRunShutdown:
    """The end of a Health test for a window that closes or lets the port go."""

    def test_of_none(self, qapp):
        run = make_health_tab().run
        run.shutdown()
        assert run.worker is None and not run.drives_the_tester

    @pytest.mark.parametrize("ends", [True, False])
    @pytest.mark.parametrize("running", [True, False])
    def test_its_thread_is_let_go_of_once_it_has_ended(self, qapp, running, ends):
        run = make_health_tab().run
        worker = run.worker = MagicMock(**{"isRunning.return_value": running, "cleanup.return_value": ends})
        run.shutdown()
        worker.cleanup.assert_called_once()
        assert worker.leaves_the_outputs is True, "the window sees to them itself, or leaves them as they are"
        assert run.worker is (None if ends else worker)

    def test_what_it_said_last_is_heard(self, qapp, monkeypatch):
        """The result of a test that had come to its end a moment before."""
        class _Done(HealthWorker):
            def __init__(self, **_given):
                BaseWorker.__init__(self, None)

            def _execute(self):
                self.finished_result.emit({"tube_type": "EL84"})

        monkeypatch.setattr("app.health_run.HealthWorker", _Done)
        tab = make_health_tab(lamps=load_lamps(), tube_type="EL84", lamp_id="L1")
        kept = []
        tab.run.finished.disconnect()       # (what the tab makes of a record is not the matter here)
        tab.run.finished.connect(kept.append)
        tab._launch_health_worker(object(), find_lamp(load_lamps(), "EL84"), "L1", "", {})
        assert tab.run.worker.wait(5000)
        assert kept == [] and tab.run.drives_the_tester, "nobody has heard of its end yet"
        tab.run.shutdown()
        assert [record["tube_type"] for record in kept] == ["EL84"] and not tab.run.drives_the_tester


# ---------------------------------------------------------------------------
# ScanController.shutdown
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fails_to", ["stop", "wait"])
@pytest.mark.parametrize("which", [0, 1])
def test_a_run_that_fails_to_end_leaves_the_others_to_be_ended(qapp, monkeypatch, which, fails_to):
    """... and is told of: behind it a preheat was left with its heater on."""
    from app.scan_controller import ScanController
    told = []
    monkeypatch.setattr("app.unexpected.note_the_unexpected", lambda: told.append(fails_to))
    controller = ScanController(AppConfig())
    names = ["_scan_worker", "_preheat_worker", "_reset_worker"]
    workers = [MagicMock(**{"isRunning.return_value": True, "wait.return_value": True}) for _name in names]
    for name, worker in zip(names, workers):
        setattr(controller, name, worker)
    getattr(workers[which], fails_to).side_effect = RuntimeError("gone")
    controller.shutdown()
    assert told == [fails_to] and all(worker.stop.called for worker in workers)
    # (one that would not say whether it has ended is not let go)
    assert [getattr(controller, name) is None for name in names] == [
        fails_to == "stop" or i != which for i in range(3)]


# ---------------------------------------------------------------------------
# OptimizeWorker — must follow the BaseWorker pattern
# ---------------------------------------------------------------------------

class TestOptimizeWorkerInheritsBaseWorker:
    """``OptimizeWorker`` must inherit ``BaseWorker``.

    Pins the unified ``stop()`` / ``_stop_requested`` semantics, the
    ``cleanup()`` helper that disconnects signals on completion, and
    the standard error-emit pattern. Without ``cleanup``, signal
    connections accumulate across repeated optimization runs because
    dropping the Python reference (``self.worker = None``) does
    not sever Qt slot connections.
    """

    def _make_worker(self):
        from app.optimize_worker import OptimizeWorker
        from lm19.optimizer import OptimizerConstraints
        return OptimizeWorker(points=[], constraints=OptimizerConstraints(),
                              ub=250.0)

    def test_run_suppresses_error_when_cancelled(self, monkeypatch):
        """If _execute raises after cancel, finished_err must NOT fire
        (cancellation isn't a user-visible error)."""
        from app.optimize_worker import OptimizeWorker
        w = self._make_worker()
        # Replace _execute with one that raises after cancel
        def fake_execute(self_=w):
            self_.stop()
            raise RuntimeError("cancelled mid-sweep")
        monkeypatch.setattr(w, "_execute", fake_execute)
        receiver = MagicMock()
        w.finished_err.connect(receiver)
        w.run()
        receiver.assert_not_called()

    def test_run_emits_error_when_not_cancelled(self, monkeypatch):
        """A genuine exception (not from cancel) → finished_err fires."""
        w = self._make_worker()
        def fake_execute(self_=w):
            raise ValueError("real bug")
        monkeypatch.setattr(w, "_execute", fake_execute)
        receiver = MagicMock()
        w.finished_err.connect(receiver)
        w.run()
        receiver.assert_called_once()
        args, _ = receiver.call_args
        assert "real bug" in args[0]

    def test_run_emits_cancelled_when_stopped(self, monkeypatch):
        """On cancel, _execute returns silently at a cancel point — run() must
        emit the terminal ``finished_cancelled`` so the UI is not stuck in the
        running state (neither finished_ok nor finished_err fires)."""
        w = self._make_worker()

        def fake_execute(self_=w):
            return  # simulate the `if self._cancelled: return` path

        monkeypatch.setattr(w, "_execute", fake_execute)
        w.stop()
        cancelled = MagicMock()
        ok = MagicMock()
        w.finished_cancelled.connect(cancelled)
        w.finished_ok.connect(ok)
        w.run()
        cancelled.assert_called_once()
        ok.assert_not_called()

    def test_run_cancelled_on_suppressed_error(self, monkeypatch):
        """A mid-cancel exception is suppressed AND still terminates with
        finished_cancelled (not finished_err)."""
        w = self._make_worker()

        def fake_execute(self_=w):
            raise RuntimeError("scipy interrupted")

        monkeypatch.setattr(w, "_execute", fake_execute)
        w.stop()
        cancelled = MagicMock()
        err = MagicMock()
        w.finished_cancelled.connect(cancelled)
        w.finished_err.connect(err)
        w.run()
        cancelled.assert_called_once()
        err.assert_not_called()

    def test_run_no_cancelled_on_normal_completion(self, monkeypatch):
        """Normal (uncancelled) completion must NOT emit finished_cancelled."""
        w = self._make_worker()

        def fake_execute(self_=w):
            self_.finished_ok.emit({"dummy": True})

        monkeypatch.setattr(w, "_execute", fake_execute)
        cancelled = MagicMock()
        w.finished_cancelled.connect(cancelled)
        w.run()
        cancelled.assert_not_called()


# ---------------------------------------------------------------------------
# _CompareWorker and SrkWorker — same BaseWorker pattern
# ---------------------------------------------------------------------------

class TestCompareWorkerInheritsBaseWorker:
    """``_CompareWorker`` (model dialog "Compare all" feature) inherits
    ``BaseWorker`` for the same reason as ``OptimizeWorker``: unified
    stop/cleanup pattern."""

    def _make_worker(self):
        from app.model_dialog import _CompareWorker
        from lm19.tube_sim import quick_pentode
        _, pts = quick_pentode("EL84")
        return _CompareWorker(pts, TOPOLOGY_PENTODE)

    def test_run_suppresses_error_when_cancelled(self, monkeypatch):
        from app.model_dialog import _CompareWorker
        w = self._make_worker()
        def fake_execute(self_=w):
            self_.stop()
            raise RuntimeError("cancelled mid-fit")
        monkeypatch.setattr(w, "_execute", fake_execute)
        receiver = MagicMock()
        w.failed.connect(receiver)
        w.run()
        receiver.assert_not_called()


class TestHealthWorkerStopSuppression:
    """``HealthWorker.run`` suppresses the ``failed`` signal on a user stop:
    ``run_health_test`` raises 'Health test stopped' when stopped mid-SRK (so
    no partial result is emitted as complete), which must NOT surface as an
    error dialog."""

    def _make_worker(self):
        from app.workers import HealthWorker
        return HealthWorker(
            MagicMock(), lamp=MagicMock(), app_config=MagicMock(),
            calibration=MagicMock(), lamp_id="L1", name="t",
            reference_mode="none", reference=None, emission_enabled=False,
            measurement_plan=None, warmup_s=0)

    def test_run_suppresses_failed_when_stopped(self, monkeypatch, caplog):
        """Nor is a stop an error in the log, with the stack of the program."""
        w = self._make_worker()

        def boom(self_=w):
            raise RuntimeError("Health test stopped")

        monkeypatch.setattr(w, "_execute", boom)
        w._stop_requested = True
        spy = MagicMock()
        w.failed.connect(spy)
        w.run()
        spy.assert_not_called()
        assert not [record for record in caplog.records if record.levelname in ("ERROR", "CRITICAL")]

    def test_run_emits_failed_when_not_stopped(self, monkeypatch):
        w = self._make_worker()

        def boom(self_=w):
            raise ValueError("real bug")

        monkeypatch.setattr(w, "_execute", boom)
        spy = MagicMock()
        w.failed.connect(spy)
        w.run()
        spy.assert_called_once()


class TestHealthStopCommonDrain:
    """``RunControls._stop`` must drain the worker via ``cleanup()->bool``
    and keep the reference if it does not stop in time — a live QThread freed
    by GC aborts the process, and resetting outputs under a live worker races
    its Ua/Ug1 commands."""

    def _run(self):
        # Plain mock (not spec=RunControls): _stop touches what is assigned in
        # __init__, which a class-spec mock would not provide.
        return MagicMock()

    def test_keeps_hung_worker(self):
        from app.health_run import RunControls
        run = self._run()
        w = MagicMock()
        w.isRunning.return_value = True
        w.cleanup.return_value = False  # did not stop in time
        run.worker = w
        RunControls._stop(run, keep_heater=True)
        w.cleanup.assert_called_once_with(timeout_ms=2000)
        assert run.worker is w  # retained, not nulled

    def test_nulls_drained_worker(self):
        from app.health_run import RunControls
        run = self._run()
        w = MagicMock()
        w.isRunning.return_value = True
        w.cleanup.return_value = True
        run.worker = w
        RunControls._stop(run, keep_heater=True)
        assert run.worker is None


# ---------------------------------------------------------------------------
# Controllers must cleanup() stale workers before reassignment
# ---------------------------------------------------------------------------

class TestStaleWorkerCleanupOnRestart:
    """``ScanController.start_scan`` / ``start_preheat`` / ``reset_outputs``
    and ``ConnectionManager.check_com`` reassign their worker attribute on
    every invocation. Without an explicit ``cleanup()`` on the prior
    instance, queued cross-thread signals from the just-exited worker keep
    firing the controller's slots — contaminating the new worker's UI
    state. ``cleanup()`` disconnects all signals via the MRO walk in
    ``BaseWorker.cleanup``.

    Worst case (without cleanup): a stale ``comm_error`` from old scan
    pops a dialog, user responds, and ``respond_comm_error`` routes the
    answer to the *new* worker because ``self._scan_worker`` already
    points there.
    """

    def _make_scan_controller(self):
        from app.scan_controller import ScanController
        return ScanController(AppConfig())

    def _make_connection_manager(self):
        from app.connection_manager import ConnectionManager
        from lm19.app_config import AppConfig
        return ConnectionManager(AppConfig())

    def test_start_scan_cleans_up_stale_worker(self):
        ctrl = self._make_scan_controller()
        stale = MagicMock()
        stale.isRunning.return_value = False  # exited but reference still held
        ctrl._scan_worker = stale
        with patch("app.scan_controller.ScanWorker") as MockScan, \
             patch("app.scan_controller.scan_point_count", return_value=0):
            MockScan.return_value = MagicMock()
            ctrl.start_scan(MagicMock(), MagicMock())
        stale.cleanup.assert_called_once()

    def test_start_scan_returns_early_when_still_running(self):
        """Existing ``isRunning(): return`` guard is preserved — must
        NOT cleanup the still-running worker (would block UI on wait)."""
        ctrl = self._make_scan_controller()
        running = MagicMock()
        running.isRunning.return_value = True
        ctrl._scan_worker = running
        with patch("app.scan_controller.ScanWorker") as MockScan:
            ctrl.start_scan(MagicMock(), MagicMock())
            MockScan.assert_not_called()
        running.cleanup.assert_not_called()

    def test_start_preheat_cleans_up_stale_worker(self):
        ctrl = self._make_scan_controller()
        stale = MagicMock()
        stale.isRunning.return_value = False
        ctrl._preheat_worker = stale
        with patch("app.scan_controller.PreheatWorker") as MockPreheat:
            MockPreheat.return_value = MagicMock()
            ctrl.start_preheat(MagicMock(), 6.3, 0.0, 30)
        stale.cleanup.assert_called_once()

    def test_reset_outputs_cleans_up_stale_worker(self):
        ctrl = self._make_scan_controller()
        client = MagicMock()
        client.is_open.return_value = True
        stale = MagicMock()
        stale.isRunning.return_value = False
        ctrl._reset_worker = stale
        with patch("app.scan_controller.ResetWorker") as MockReset:
            MockReset.return_value = MagicMock()
            ctrl.reset_outputs(client)
        stale.cleanup.assert_called_once()

    def test_check_com_cleans_up_stale_worker(self):
        cm = self._make_connection_manager()
        # check_com gates on is_connected — fake a live client
        cm._client = MagicMock()
        cm._client.is_open.return_value = True
        stale = MagicMock()
        stale.isRunning.return_value = False
        cm._check_com_worker = stale
        with patch("app.connection_manager.CheckComWorker") as MockCheck:
            MockCheck.return_value = MagicMock()
            cm.check_com()
        stale.cleanup.assert_called_once()


class TestStaleSignalIsolation:
    """End-to-end behavioural check: a stale signal emit on the old
    worker (after restart) must NOT propagate through the controller's
    upstream signal. Uses real worker QObjects so the Qt-disconnect
    path is exercised, not just MagicMock ``cleanup`` calls.
    """

    def test_scan_progress_from_stale_worker_does_not_propagate(self):
        from app.scan_controller import ScanController
        from lm19.app_config import AppConfig

        # QApplication is required for Signal/slot machinery in tests that
        # actually emit. We use the existing instance if one exists.

        ctrl = ScanController(AppConfig())

        spy = MagicMock()
        ctrl.scan_progress.connect(spy)

        # Inject a real ScanWorker as "previous" without starting it.
        # Spoof isRunning() so start_scan thinks it has exited.
        first = ScanWorker(MagicMock(), _of_one_point())
        first.isRunning = MagicMock(return_value=False)
        ctrl._scan_worker = first

        # Manually wire the signal as start_scan would have, so we can
        # simulate "queued signal still hooked to controller slot".
        first.progress.connect(ctrl._on_scan_progress)

        # Sanity: emit BEFORE the restart — slot fires, spy called.
        first.progress.emit({"ua": 100})
        assert spy.call_count == 1, "baseline: emit before restart should propagate"
        spy.reset_mock()

        # Restart — controller must cleanup() first, breaking the slot link.
        with patch("app.scan_controller.ScanWorker") as MockScan, \
             patch("app.scan_controller.scan_point_count", return_value=0):
            MockScan.return_value = MagicMock()
            ctrl.start_scan(MagicMock(), MagicMock())

        # Now the supposedly-queued stale emit fires AFTER restart.
        # Without cleanup it would still call _on_scan_progress.
        first.progress.emit({"ua": 999})
        assert spy.call_count == 0, (
            "stale signal from old worker leaked through after restart "
            "— cleanup-before-reassign regressed"
        )


class TestAllWorkersUseBaseWorker:
    """Pin: every ``QThread`` subclass in ``app/`` should inherit BaseWorker.

    Catches a future regression where someone adds a new direct-QThread
    worker bypassing the unified cleanup/stop pattern.
    """

    def test_no_direct_qthread_workers(self):
        import re
        import glob
        from pathlib import Path
        from PySide6.QtCore import QThread
        # Walk all app/*.py and find class X(QThread): patterns
        # — should be empty (everything goes through BaseWorker now).
        # Exception: BaseWorker itself in workers.py.
        # Anchor from this file (not CWD) so the pin can't pass vacuously.
        app_root = Path(__file__).resolve().parents[1] / "app"
        files = sorted(glob.glob(str(app_root / "**" / "*.py"), recursive=True))
        assert files, f"No app/*.py found under {app_root} — pin would pass vacuously"
        offenders = []
        for f in files:
            with open(f, "r", encoding="utf-8") as fh:
                src = fh.read()
            # Match `class Foo(QThread)` but not `class BaseWorker(QThread)`
            for m in re.finditer(r"^class (\w+)\(QThread\)", src, re.MULTILINE):
                cls_name = m.group(1)
                if cls_name == "BaseWorker":
                    continue
                offenders.append((f, cls_name))
        assert not offenders, (
            f"Workers must inherit BaseWorker, not QThread directly. "
            f"Direct QThread subclasses found: {offenders}"
        )


# ---------------------------------------------------------------------------
# closeEvent / dialog-close must stop in-memory compute workers
# ---------------------------------------------------------------------------

class TestMainWindowCloseEventOptWorker:
    """``MainWindow.closeEvent`` must stop a running ``OptimizeWorker`` (via
    ``OptimizerOfTheStage.shutdown``). It is a ``QThread`` child of the window with no
    serial client; if an optimization is still running at close, a live
    ``QThread`` freed by GC calls ``qFatal`` and aborts the process. The other
    workers are drained via collaborators (scan_ctrl/health_tab/srk/conn_mgr)
    — only the opt worker was previously unhandled.
    """

    def test_shutdown_opt_worker_cleans_up_and_nulls(self):
        from app.optimize_controller import OptimizerOfTheStage
        win = MagicMock()
        opt = MagicMock()
        opt.cleanup.return_value = True
        win.worker = opt
        OptimizerOfTheStage.shutdown(win)
        opt.cleanup.assert_called_once()
        assert win.worker is None

    def test_shutdown_opt_worker_keeps_ref_when_not_drained(self):
        """cleanup()==False → keep the reference; a live QThread freed by GC
        aborts the process."""
        from app.optimize_controller import OptimizerOfTheStage
        win = MagicMock()
        opt = MagicMock()
        opt.cleanup.return_value = False
        win.worker = opt
        OptimizerOfTheStage.shutdown(win)
        opt.cleanup.assert_called_once()
        assert win.worker is opt

    def test_shutdown_opt_worker_noop_when_none(self):
        from app.optimize_controller import OptimizerOfTheStage
        win = MagicMock()
        win.worker = None
        OptimizerOfTheStage.shutdown(win)
        assert win.worker is None and win.mock_calls == []

    def test_shutdown_opt_worker_noop_before_any_run(self, qapp):
        """The worker is created on the first optimization — closeEvent
        before any optimization must not AttributeError."""
        optimizer = amplifier_of().optimizer
        optimizer.shutdown()
        assert optimizer.worker is None


class TestTheCheckInLtspiceOfAWindowThatCloses:

    @pytest.mark.parametrize("ended", [True, False])
    def test_it_is_waited_for_longer_and_kept_while_it_runs(self, ended: bool) -> None:
        """A second and a half is not enough for an LTspice that is killed."""
        from app.stage_verifier import StageVerifier
        from app.workers import AMP_VERIFY_ENDS_WITHIN_MS
        verifier, worker = MagicMock(), MagicMock()
        worker.cleanup.return_value = ended
        verifier.worker = worker
        StageVerifier.shutdown(verifier)
        worker.cleanup.assert_called_once_with(AMP_VERIFY_ENDS_WITHIN_MS)
        assert AMP_VERIFY_ENDS_WITHIN_MS > 5000
        assert verifier.worker is (None if ended else worker)


class TestModelDialogCompareWorkerClose:
    """``ModelDialog.done()`` must stop a running ``_CompareWorker`` (via
    ``_stop_the_workers``) so closing the dialog mid-compare (Esc / window
    ✕ / accepting button) does not leave a live ``QThread`` child that aborts
    the process when freed by GC.
    """

    def test_stop_compare_worker_cleans_up_and_nulls(self):
        from app.model_dialog import ModelDialog
        dlg = MagicMock()
        w = MagicMock()
        w.cleanup.return_value = True
        dlg._compare_worker = w
        ModelDialog._stop_the_workers(dlg)
        w.cleanup.assert_called_once()
        assert dlg._compare_worker is None

    def test_stop_compare_worker_keeps_ref_when_not_drained(self):
        from app.model_dialog import ModelDialog
        dlg = MagicMock()
        w = MagicMock()
        w.cleanup.return_value = False
        dlg._compare_worker = w
        ModelDialog._stop_the_workers(dlg)
        assert dlg._compare_worker is w

    def test_stop_compare_worker_noop_when_none(self):
        from app.model_dialog import ModelDialog
        dlg = MagicMock()
        dlg._compare_worker = dlg._fit_worker = None
        ModelDialog._stop_the_workers(dlg)
        assert dlg._compare_worker is None and dlg.mock_calls == []

    def test_done_stops_compare_worker_real_dialog(self):
        """Real-dialog wiring: ``done()`` (the QDialog hook for accept /
        reject / window-✕ / Esc) must invoke ``_stop_the_workers`` AND
        still close via ``super().done()``. Catches a wrong override
        signature (which would silently NOT override) and a missing super
        call (dialog would never close)."""
        from app.model_dialog import ModelDialog
        dlg = ModelDialog()
        finished_spy = MagicMock()
        dlg.finished.connect(finished_spy)  # QDialog.done(r) emits finished(r)
        w = MagicMock()
        w.cleanup.return_value = True
        dlg._compare_worker = w
        dlg.done(0)  # QDialog.DialogCode.Rejected
        w.cleanup.assert_called_once()
        assert dlg._compare_worker is None
        finished_spy.assert_called_once_with(0)  # super().done(0) actually ran


# ---------------------------------------------------------------------------
# reset_outputs must drain a running preheat worker (heater re-assert race)
# ---------------------------------------------------------------------------

class TestResetOutputsPreheatDrain:
    """``reset_outputs`` must drain a still-running preheat worker BEFORE
    zeroing the heater. ``PreheatWorker`` writes Uh/Ih setpoints between ramp
    steps; without draining it can re-assert the heater after ``ResetWorker``
    zeroes it (the firmware serializes single commands, not the two logical
    sequences). Only applies when ``reset_heater=True`` — keep-heater resets
    (post-scan) must leave a warming preheat alone.
    """

    def _make_scan_controller(self):
        from app.scan_controller import ScanController
        return ScanController(AppConfig())

    def _running_preheat(self):
        w = MagicMock()
        w.isRunning.return_value = True
        w.cleanup.return_value = True
        return w

    def _open_client(self):
        client = MagicMock()
        client.is_open.return_value = True
        return client

    def test_drains_running_preheat_when_reset_heater(self):
        ctrl = self._make_scan_controller()
        pre = self._running_preheat()
        ctrl._preheat_worker = pre
        with patch("app.scan_controller.ResetWorker") as MockReset:
            MockReset.return_value = MagicMock()
            ctrl.reset_outputs(self._open_client(), reset_heater=True)
        pre.cleanup.assert_called_once()
        assert ctrl._preheat_worker is None

    def test_does_not_drain_preheat_when_reset_heater_false(self):
        ctrl = self._make_scan_controller()
        pre = self._running_preheat()
        ctrl._preheat_worker = pre
        with patch("app.scan_controller.ResetWorker") as MockReset:
            MockReset.return_value = MagicMock()
            ctrl.reset_outputs(self._open_client(), reset_heater=False)
        pre.cleanup.assert_not_called()
        assert ctrl._preheat_worker is pre

    def test_ignores_stopped_preheat(self):
        ctrl = self._make_scan_controller()
        pre = MagicMock()
        pre.isRunning.return_value = False
        ctrl._preheat_worker = pre
        with patch("app.scan_controller.ResetWorker") as MockReset:
            MockReset.return_value = MagicMock()
            ctrl.reset_outputs(self._open_client(), reset_heater=True)
        pre.cleanup.assert_not_called()

    def test_keeps_preheat_ref_when_not_drained(self):
        """cleanup()==False → keep the live preheat QThread reference, but the
        reset MUST still proceed: zeroing outputs is the safety priority, the
        un-drained preheat is only logged (failure-visibility)."""
        ctrl = self._make_scan_controller()
        pre = MagicMock()
        pre.isRunning.return_value = True
        pre.cleanup.return_value = False
        ctrl._preheat_worker = pre
        with patch("app.scan_controller.ResetWorker") as MockReset:
            reset_inst = MagicMock()
            MockReset.return_value = reset_inst
            ctrl.reset_outputs(self._open_client(), reset_heater=True)
        assert ctrl._preheat_worker is pre  # live QThread retained, not GC'd
        MockReset.assert_called_once()       # reset still proceeds (safety)
        reset_inst.start.assert_called_once()


class _ToldToStop(HoldsWhatItIsTold):
    """A tester whose user asks for a stop at the *at*-th exchange (0: never),
    and what is put on its heater from then on."""

    def __init__(self, at: int, **stands: int) -> None:
        super().__init__()
        self.sets.update(stands)
        self.exchanges, self.put_on_after = 0, []
        self._at = at
        self.stop = lambda: None

    def _one_more(self) -> bool:
        """Whether the stop has been asked for before this one."""
        self.exchanges += 1
        if self.exchanges == self._at:
            self.stop()
        return 0 < self._at < self.exchanges

    def set_param(self, name: str, value: int) -> None:
        if self._one_more() and name in HEATER_OUTPUTS and value:
            self.put_on_after.append((name, value))
        super().set_param(name, value)

    def ask_setpoint(self, name: str) -> int:
        self._one_more()
        return super().ask_setpoint(name)

    def get_param(self, name: str, real: bool = False) -> int:
        self._one_more()
        return super().get_param(name, real)


@pytest.mark.usefixtures("no_waiting")
class TestPreheatWorkerStopGate:
    """A warm-up puts nothing on the heater once a stop is asked for: an
    emergency stop takes it off on another thread, and the step of the ramp
    under way would bring it back."""

    @staticmethod
    def _warm(at: int, by_voltage: bool, **stands: int) -> _ToldToStop:
        tester = _ToldToStop(at, **stands)
        worker = PreheatWorker(tester, target_uh=6.3 if by_voltage else 0.0,
                               target_ih=0.0 if by_voltage else 0.3, warmup_s=2)
        tester.stop = worker.stop
        worker._execute()
        return tester

    @pytest.mark.parametrize("by_voltage, stands, reaches", [
        (True, {}, {"Uh": 63}), (True, {"Uh": 126}, {"Uh": 63}),
        (False, {}, {"Ih": 30}), (False, {"Ih": 76}, {"Ih": 30})],
        ids=["up to its voltage", "down to it", "up to its current", "down to that"])
    def test_whichever_exchange_it_comes_at(self, by_voltage: bool, stands: dict, reaches: dict) -> None:
        whole = self._warm(0, by_voltage, **stands)
        assert {name: whole.sets[name] for name in reaches} == reaches
        assert whole.exchanges > 6
        put_on = {at: self._warm(at, by_voltage, **stands).put_on_after for at in range(1, whole.exchanges + 1)}
        assert {at: what for at, what in put_on.items() if what} == {}


class TestConnectionManagerZombieRetention:
    """A poller/worker that does not drain within its cleanup timeout must be
    RETAINED (live QThread freed by GC aborts the process). `_stop_poller`
    keeps it, but `_start_poller` then reassigns `_param_poller` and `shutdown`
    nulled it unconditionally — both dropped the only reference. The zombie now
    goes into `_zombies` instead.
    """

    def _cm(self):
        from app.connection_manager import ConnectionManager
        from lm19.app_config import AppConfig
        return ConnectionManager(AppConfig())

    def test_start_poller_stashes_undrained_poller(self):
        cm = self._cm()
        cm._client = MagicMock()
        hung = MagicMock()
        hung.cleanup.return_value = False  # _stop_poller retains it (non-None)
        cm._param_poller = hung
        with patch("app.connection_manager.ParamPoller") as MockP:
            MockP.return_value = MagicMock()
            cm._start_poller()
        assert hung in cm._zombies          # retained, not clobbered
        assert cm._param_poller is not hung  # fresh poller created

    def test_start_poller_drops_drained_poller(self):
        cm = self._cm()
        cm._client = MagicMock()
        ok = MagicMock()
        ok.cleanup.return_value = True
        cm._param_poller = ok
        with patch("app.connection_manager.ParamPoller") as MockP:
            MockP.return_value = MagicMock()
            cm._start_poller()
        assert ok not in cm._zombies  # cleanly drained → not a zombie

    def test_shutdown_stashes_undrained_worker(self):
        cm = self._cm()
        hung = MagicMock()
        hung.cleanup.return_value = False
        cm._param_poller = hung
        cm._check_com_worker = None
        cm._client = None
        cm.shutdown()
        assert hung in cm._zombies
        assert cm._param_poller is None

    def test_shutdown_drops_drained_worker(self):
        cm = self._cm()
        ok = MagicMock()
        ok.cleanup.return_value = True
        cm._param_poller = ok
        cm._check_com_worker = None
        cm._client = None
        cm.shutdown()
        assert ok not in cm._zombies
        assert cm._param_poller is None


class TestPreheatProgressStaleGuard:
    """``_on_preheat_progress`` must ignore stale progress events delivered
    after the preheat worker was drained on Stop (``scan_ctrl.preheat_worker``
    is None) — otherwise a queued event flips the status back to "Warmup
    remaining" after the UI already showed "Stopped".
    """

    def test_ignores_progress_when_worker_drained(self):
        from app.main_window import MainWindow
        win = MagicMock()
        win.scan_ctrl.preheat_worker = None
        MainWindow._on_preheat_progress(win, 6.3, 0.5, 10)
        win.heater_row.progress.setValue.assert_not_called()
        win._preheat_says.assert_not_called()
        win.heater_row.read.assert_not_called()

    def test_processes_progress_when_worker_active(self):
        from app.main_window import MainWindow
        win = MagicMock()
        win.scan_ctrl.preheat_worker = MagicMock()  # active
        win._heating.warmup_s = 40      # of the preheat that runs, ...
        win.preheat_seconds.value.return_value = 20     # ... not of the field
        MainWindow._on_preheat_progress(win, 6.3, 0.5, 10)
        win.heater_row.progress.setValue.assert_called_once_with(75)


class TestCompareFailedVisibility:
    """The _CompareWorker.failed signal was never connected — a
    compare error left the status stuck on "Fitting X" with no message."""

    def test_on_compare_all_connects_failed(self, monkeypatch):
        """Wiring pin: starting a compare must connect failed to the
        handler. Spy is installed BEFORE _on_compare_all so Qt binds the
        connection to it (start is stubbed so no thread runs)."""
        from app.model_dialog import ModelDialog, _CompareWorker
        from lm19.tube_sim import quick_pentode
        _, pts = quick_pentode("EL84")
        dlg = ModelDialog(points=pts, is_triode=False)
        monkeypatch.setattr(_CompareWorker, "start", lambda self: None)
        failed = []
        monkeypatch.setattr(dlg, "_on_compare_failed",
                            lambda msg: failed.append(msg))
        dlg._on_compare_all()
        try:
            worker = dlg._compare_worker
            assert worker is not None
            worker.failed.emit("boom")
            assert failed == ["boom"],                 "failed signal not wired to _on_compare_failed"
        finally:
            dlg._stop_the_workers()
            dlg.deleteLater()

    def test_on_compare_failed_sets_status(self):
        from app.model_dialog import ModelDialog
        from lm19.tube_sim import quick_pentode
        _, pts = quick_pentode("EL84")
        dlg = ModelDialog(points=pts, is_triode=False)
        try:
            dlg._on_compare_failed("boom")
            assert "boom" in dlg._compare_status.text()
        finally:
            dlg.deleteLater()

    def test_a_cancelled_comparison_says_that_it_was(self, monkeypatch):
        """From the button to the line beside it: the model being fitted is
        fitted to its end, and the line that named it is not what is left."""
        from app.model_dialog import ModelDialog
        from lm19.tube_sim import quick_pentode
        go_on = threading.Event()

        def fits_one_and_is_asked_again(points, topology, cancelled, on_progress):
            on_progress(0, 3, "Koren")
            assert go_on.wait(5.0)
            on_progress(1, 3, "Reefman")
            return []

        monkeypatch.setattr("lm19.model_compare.compare_all_models",
                            fits_one_and_is_asked_again)
        _, points = quick_pentode("EL84")
        dlg = ModelDialog(points=points, is_triode=False)
        try:
            dlg._compare_btn.click()
            wait_for(lambda: "Koren" in dlg._compare_status.text())
            assert dlg._cancel_btn.isEnabled()
            dlg._cancel_btn.click()
            assert dlg._compare_status.text() == t("model.Compare_cancelling")
            assert not dlg._cancel_btn.isEnabled()
            go_on.set()
            wait_for(lambda: dlg._compare_worker is None)
            assert dlg._compare_status.text() == t("model.Compare_cancelled")
            assert dlg._compare_btn.isEnabled() and dlg._compare_table.isHidden()
            # the next one can be cancelled as well
            dlg._compare_btn.click()
            assert dlg._cancel_btn.isEnabled()
            wait_for(lambda: dlg._compare_worker is None)
            assert dlg._compare_status.text() == t("model.Compare_done")
        finally:
            go_on.set()
            dlg._stop_the_workers()
            dlg.deleteLater()

    @pytest.mark.parametrize("dead", [0, 4])
    def test_the_points_left_out_of_the_comparison_are_told(self, monkeypatch, dead):
        """A fit asks about the points a protection has left without current;
        the comparison dropped them without a word."""
        from app.model_dialog import ModelDialog, _CompareWorker
        points = [{"ua": ua, "ug1": ug1, "ug2": ug2, "ig2": 3.0,
                   "ia": 0.02 if dead and ug2 == 250.0 else ug2 / 8.0 + ua / 30.0 + 3.0 * ug1}
                  for ug2 in (200.0, 250.0) for ug1 in (-6.0, -4.0) for ua in (150.0, 250.0)]
        given = []
        monkeypatch.setattr(_CompareWorker, "start", lambda self: given.append(self._points))
        dlg = ModelDialog(points=points, is_triode=False)
        try:
            dlg._on_compare_all()
            assert [len(taken) for taken in given] == [len(points) - dead]
            dlg._on_compare_done([])
            assert dlg._compare_status.text() == (
                t("model.Compare_done_without", dead=dead, total=len(points)) if dead
                else t("model.Compare_done"))
        finally:
            dlg._stop_the_workers()
            dlg.deleteLater()
