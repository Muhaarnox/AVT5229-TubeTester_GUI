"""Worker lifecycle pins.

- stop() vs _handle_comm_error() race — clear() erased the
  stop() wakeup and wait() blocked forever (zombie worker).
- HealthTab reassigned/dropped its worker without
  BaseWorker.cleanup() — stale queued signals + live-QThread GC abort.
- opt_cancel_btn.clicked was connected to each new worker
  per run without disconnect — stacking connections kept old workers
  reachable forever.
"""

import ast
import threading
import time
from typing import List, Tuple
from unittest.mock import MagicMock

import pytest

from PySide6.QtCore import QMetaMethod, Qt, QThread
from PySide6.QtWidgets import QApplication

from app.workers import BaseWorker, HealthWorker
from i18n_setup import t
from lm19.config import find_lamp, load_lamps
from lm19.protocol import KeptAtRest, WireTaken
from lm19.scan.events import ASKS_ABOUT_THE_LINK, COMM_ABORT, COMM_RETRY, ScanQuestion
from tests._health_rig import make_health_tab
from tests._source_cache import files, tree

pytestmark = pytest.mark.usefixtures("qapp")


# ── module local constants ──
# Generous vs the global 10 s pytest timeout, tiny vs a real deadlock.
_JOIN_TIMEOUT_S = 3.0


# ═══════════════════════════════════════════════════════════════════
#  ScanWorker stop() vs _handle_comm_error() race
# ═══════════════════════════════════════════════════════════════════

def _make_scan_worker():
    from app.workers import ScanWorker
    from lm19.calibration import CalibrationData
    from lm19.scan.settings import ScanRange, ScanSettings
    settings = ScanSettings(
        ua=ScanRange(0.0, 10.0, 5.0),
        ug1=ScanRange(-5.0, 0.0, 1.0),
        ug2=ScanRange(0.0, 0.0, 1.0),
        uh=6.3, ih=0.3,
        calibration=CalibrationData(),
    )
    return ScanWorker(client=MagicMock(is_kept_at_rest=False), settings=settings)


def _run_handler(worker, out):
    out["result"] = worker._handle_comm_error(ScanQuestion(ASKS_ABOUT_THE_LINK, TimeoutError("comm lost")))


def _asking(worker) -> threading.Event:
    """Set when the handler has put its question to the window: what the
    test does next happens while the handler waits for the answer."""
    asked = threading.Event()
    worker.comm_error.connect(lambda *_args: asked.set(),
                              Qt.ConnectionType.DirectConnection)
    return asked


class TestCommErrorStopRace:

    def test_stop_before_handler_returns_abort(self, qapp):
        """The window of the race: stop() lands BEFORE the handler's clear() —
        the wakeup is erased and, without the re-check, wait() blocks
        forever."""
        w = _make_scan_worker()
        w.stop()
        out = {}
        th = threading.Thread(target=_run_handler, args=(w, out), daemon=True)
        th.start()
        th.join(_JOIN_TIMEOUT_S)
        assert not th.is_alive(), \
            "_handle_comm_error deadlocked after stop()"
        assert out["result"] == COMM_ABORT

    def test_stop_during_wait_aborts(self, qapp):
        w = _make_scan_worker()
        asked = _asking(w)
        out = {}
        th = threading.Thread(target=_run_handler, args=(w, out), daemon=True)
        th.start()
        assert asked.wait(_JOIN_TIMEOUT_S), "the handler never asked"
        w.stop()
        th.join(_JOIN_TIMEOUT_S)
        assert not th.is_alive()
        assert out["result"] == COMM_ABORT

    def test_an_empty_answer_ends_the_run(self, qapp):
        """After a hardware trip whatever is not an end goes on waiting for
        the tester: no answer must not read as "go on"."""
        w = _make_scan_worker()
        asked = _asking(w)
        out = {}
        th = threading.Thread(target=_run_handler, args=(w, out), daemon=True)
        th.start()
        assert asked.wait(_JOIN_TIMEOUT_S), "the handler never asked"
        w.respond_comm_error("")
        th.join(_JOIN_TIMEOUT_S)
        assert not th.is_alive()
        assert out["result"] == COMM_ABORT

    def test_respond_passes_decision(self, qapp):
        """Normal path unaffected by the race fix."""
        w = _make_scan_worker()
        asked = _asking(w)
        out = {}
        th = threading.Thread(target=_run_handler, args=(w, out), daemon=True)
        th.start()
        assert asked.wait(_JOIN_TIMEOUT_S), "the handler never asked"
        w.respond_comm_error(COMM_RETRY)
        th.join(_JOIN_TIMEOUT_S)
        assert not th.is_alive()
        assert out["result"] == COMM_RETRY


@pytest.mark.parametrize("failure", [WireTaken(), KeptAtRest("Ua", 200), TimeoutError("no answer")],
                         ids=lambda failure: type(failure).__name__)
def test_nobody_is_asked_over_outputs_kept_at_rest(qapp, failure: Exception) -> None:
    """Windows took everything off, and has the wire while it looks whether it
    is off: "the link to the tester is lost" waited for whoever woke the
    computer."""
    worker = _make_scan_worker()
    worker.client.is_kept_at_rest = True
    asked = _asking(worker)
    assert worker._handle_comm_error(ScanQuestion(ASKS_ABOUT_THE_LINK, failure)) == COMM_ABORT
    assert not asked.is_set()


class TestTheTubeWhileTheQuestionWaits:
    """Nobody may come to answer for an hour; a tube that is not known to be
    off is told to rest again and again meanwhile, and left alone after."""

    @staticmethod
    def _waits(monkeypatch, answers: List[bool], **more) -> Tuple[List[bool], object]:
        """The handler asked a question and answered after a while: what the
        tube was told under it, and the decision."""
        monkeypatch.setattr("app.workers._OFF_TRIED_EVERY_S", 0.005)
        told: List[bool] = []
        settled = threading.Event()

        def take_off() -> bool:
            told.append(answers[len(told)])     # once too often: no answer
            if told[-1]:
                settled.set()
            return told[-1]

        worker, out = _make_scan_worker(), {}
        asked = _asking(worker)
        question = ScanQuestion(ASKS_ABOUT_THE_LINK, TimeoutError("comm lost"),
                                take_off=take_off, **more)
        thread = threading.Thread(
            target=lambda: out.update(result=worker._handle_comm_error(question)),
            daemon=True)
        thread.start()
        assert asked.wait(_JOIN_TIMEOUT_S), "the handler never asked"
        if answers:
            assert settled.wait(_JOIN_TIMEOUT_S), "it gave up taking it off"
        time.sleep(0.05)
        worker.respond_comm_error(COMM_RETRY)
        thread.join(_JOIN_TIMEOUT_S)
        return told, out.get("result")

    def test_until_the_tester_confirms_it(self, qapp, monkeypatch):
        told, decision = self._waits(monkeypatch, [False, False, True])
        assert told == [False, False, True]
        assert decision == COMM_RETRY

    def test_one_that_is_off_is_left_alone(self, qapp, monkeypatch):
        told, decision = self._waits(monkeypatch, [], outputs_off=True)
        assert told == []
        assert decision == COMM_RETRY


# ═══════════════════════════════════════════════════════════════════
#  HealthTab worker reattach canon
# ═══════════════════════════════════════════════════════════════════


def _fake_worker(*, running: bool = False, cleanup_ok: bool = True):
    w = MagicMock()
    w.isRunning.return_value = running
    w.cleanup.return_value = cleanup_ok
    return w


def _prime_start_path(tab, launched):
    """Stub everything _start_test needs up to the worker guard."""
    tab._validate_test_inputs = lambda: (
        MagicMock(warmup_s=1), "L1", "test", MagicMock())
    tab.run.heater_is_ready = lambda _client, _lamp, _preheated=False: True
    tab.references.resolve = lambda _l: None
    tab.references.tell_of = lambda _r: None
    tab._launch_health_worker = lambda *a, **k: launched.append(a)


class TestHealthWorkerReattach:

    def test_start_cleans_up_finished_worker(self, qapp):
        tab = make_health_tab()
        old = _fake_worker()
        tab.run.worker = old
        launched = []
        _prime_start_path(tab, launched)
        tab._start_test()
        old.cleanup.assert_called_once()
        assert tab.run.worker is None
        assert launched, "new test must start after successful cleanup"

    def test_start_zombie_blocks_restart_visibly(self, qapp, monkeypatch):
        """cleanup() False → keep the reference (live QThread freed by GC
        aborts the process), refuse the start, tell the user."""
        warnings = []
        monkeypatch.setattr(
            "app.health_tab.QMessageBox.warning",
            lambda *a, **k: warnings.append(a))
        tab = make_health_tab()
        old = _fake_worker(cleanup_ok=False)
        tab.run.worker = old
        launched = []
        _prime_start_path(tab, launched)
        tab._start_test()
        assert not launched, "zombie thread must block a new start"
        assert tab.run.worker is old, "zombie reference must be retained"
        assert warnings, "a refusal must reach the user"

    def test_a_thread_that_ends_late_gives_the_button_back(self, qapp, monkeypatch):
        """A stop gives it two seconds. Ended after them, it told nobody, and
        the button of the test stood grey until the plan was touched."""
        goes = threading.Event()

        class _Deaf(HealthWorker):
            def __init__(self, **_given):
                BaseWorker.__init__(self, None)
                self._heater_goes_off = False

            def _execute(self):
                goes.wait(5.0)

        monkeypatch.setattr("app.health_run.HealthWorker", _Deaf)
        monkeypatch.setattr("app.health_run._STOP_WAIT_MS", 20)
        tab = make_health_tab(lamps=load_lamps(), tube_type="EL84", lamp_id="L1")
        tab._launch_health_worker(object(), find_lamp(load_lamps(), "EL84"), "L1", "", {})
        thread = tab.run.worker
        tab.run.stop_keep_heater()
        assert tab.run.worker is thread and not tab.run.quick_btn.isEnabled()
        goes.set()
        assert thread.wait(5000)
        QApplication.processEvents()
        assert tab.run.worker is None and tab.run.quick_btn.isEnabled()

    def test_a_thread_over_in_a_test_that_goes_on_is_none_of_its_business(self, qapp):
        tab = make_health_tab()
        tab.run.worker, tab.run.goes_on = _fake_worker(), True
        tab.run._on_its_thread_over()
        assert tab.run.worker is not None

    def test_start_running_worker_shows_dialog(self, qapp, monkeypatch):
        warnings = []
        monkeypatch.setattr(
            "app.health_tab.QMessageBox.warning",
            lambda *a, **k: warnings.append(a))
        tab = make_health_tab()
        old = _fake_worker(running=True)
        tab.run.worker = old
        launched = []
        _prime_start_path(tab, launched)
        tab._start_test()
        assert not launched
        old.cleanup.assert_not_called()
        assert warnings

    def test_cleanup_after_test_drops_worker(self, qapp):
        tab = make_health_tab()
        old = _fake_worker()
        tab.run.worker = old
        tab.run._clean_up()
        old.cleanup.assert_called_once()
        assert tab.run.worker is None

    def test_cleanup_after_test_keeps_zombie_visible(self, qapp):
        tab = make_health_tab()
        old = _fake_worker(cleanup_ok=False)
        tab.run.worker = old
        tab.run._clean_up()
        assert tab.run.worker is old, "zombie reference must be retained"
        assert tab.run.progress_label.text() == t("health.Worker_stuck")
        assert tab.run.live_state.text() == t("health.State_error")

    def test_cleanup_after_test_without_worker(self, qapp):
        tab = make_health_tab()
        tab.run.worker = None
        tab.run._clean_up()   # no crash
        assert tab.run.worker is None


# ═══════════════════════════════════════════════════════════════════
#  Cancel button wired once to a stable slot
# ═══════════════════════════════════════════════════════════════════

@pytest.mark.smoke_ui
class TestOptCancelWiring:

    def test_cancel_routes_to_current_worker_only(self, window):
        """Another worker in the place of the last must take Cancel over
        without touching the old one — the per-run connect design fanned
        the click out to every worker ever started."""
        w1 = MagicMock()
        w2 = MagicMock()
        window.amplifier.optimizer.worker = w1
        window.amplifier.optimizer.worker = w2
        # clicked.emit() (not click()): the panel starts disabled without
        # scan data, and a disabled button swallows click(). The pin
        # targets the WIRING — the emit fires the real connection, and
        # without the builder-time connect it lands nowhere.
        window.amp_control_panel.optimizer.opt_cancel_btn.clicked.emit()
        w2.cancel.assert_called_once()
        w1.cancel.assert_not_called()

    def test_cancel_without_worker_is_noop(self, window):
        """With nothing running a click changes nothing: no worker, no
        word of a cancelled run."""
        window.amplifier.optimizer.worker = None
        status = window.amp_control_panel.optimizer.opt_status_label
        before = status.text()
        window.amp_control_panel.optimizer.opt_cancel_btn.clicked.emit()
        assert window.amplifier.optimizer.worker is None
        assert status.text() == before


# ═══════════════════════════════════════════════════════════════════
#  A signal of the thread and one of its worker under one name
# ═══════════════════════════════════════════════════════════════════

def _workers_of(module: ast.Module) -> List[ast.ClassDef]:
    return [node for node in module.body if isinstance(node, ast.ClassDef) and any(
        getattr(base, "id", getattr(base, "attr", "")) in ("BaseWorker", "QThread") for base in node.bases)]


def test_no_worker_hides_a_signal_of_its_thread() -> None:
    """A ``finished`` of its own came twice where it took nothing - the
    thread sends one of that name as it ends - and with an argument there was
    no way left to hear the thread."""
    meta = QThread.staticMetaObject
    of_the_thread = {bytes(meta.method(i).name()).decode() for i in range(meta.methodCount())
                     if meta.method(i).methodType() == QMetaMethod.MethodType.Signal}
    assert {"started", "finished"} <= of_the_thread
    workers = {rel: _workers_of(tree(rel)) for rel in files("app")}
    assert sum(map(len, workers.values())) >= 8
    hidden = [f"{rel}: {worker.name}.{target.id}" for rel, of_the_file in workers.items() for worker in of_the_file
              for node in worker.body if isinstance(node, ast.Assign)
              for target in node.targets if isinstance(target, ast.Name) and target.id in of_the_thread]
    assert hidden == []
