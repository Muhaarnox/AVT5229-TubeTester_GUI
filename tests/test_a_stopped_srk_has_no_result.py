"""A stopped S/R/K measurement has no result.

An emergency stop on the fourth corner of an S/R/K zone left the
measurement three corners: S/R/K came out of them, the line showed them as
any other result and the record kept them as measured. Stopped earlier,
the user was told "measurement failed: not enough data" — the outcome, not
the stop. Now a measurement told to stop gives no result (like the Health
test): the worker says it stopped, the line says so without a dialog, a
measurement after a scan leaves the scan with S/R/K computed from it and
says why; and no result of an earlier measurement stands for one that
ended without its own.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple
from unittest.mock import MagicMock

import pytest


import app.srk_widget as srk_widget
from app.srk_widget import SrkController, SrkWorker
from i18n_setup import t
from lm19 import srk
from lm19.app_config import AppConfig
from lm19.calibration import CalibrationData
from lm19.constants import SRK_METHOD_COMPUTED
from lm19.protocol import LM19Serial
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import FAST_SETTLE_SCALE
from lm19.simulator.tube import SPECIMEN_NOMINAL
from lm19.srk import SrkSettings
from tests._idle_workers import idle
from tests._sim_rig import quick_link, warm_up

pytestmark = [pytest.mark.timeout(120), pytest.mark.usefixtures("qapp")]

# ── module local constants ──
TUBE = "EL84"
UH_V, IH_A = 6.3, 0.76
SAMPLES = 2
# the corner a stop falls on: the last of four, as in the field
CORNER_STOPPED = 4
ZONE = {"ua_min": 200.0, "ua_max": 300.0, "ug1_min": -8.3,
        "ug1_max": -6.3, "ug2": 250.0}
STOPPED, FINISHED, FAILED = "stopped", "finished", "failed"


def _bench() -> LM19Serial:
    session = SimulatorSession()
    session.configure(virtual_clock=True, settle_scale=FAST_SETTLE_SCALE)
    session.set_noise(False)
    session.insert(TUBE, SPECIMEN_NOMINAL)
    link = quick_link(session)
    warm_up(session, UH_V)
    return link


def _settings() -> SrkSettings:
    return SrkSettings(
        ua_min=ZONE["ua_min"], ua_max=ZONE["ua_max"],
        ug1_min=ZONE["ug1_min"], ug1_max=ZONE["ug1_max"], ug2=ZONE["ug2"],
        samples=SAMPLES, settle_s=0.0, settle_per_volt_s=0.0,
        settle_base_s=0.0, calibration=CalibrationData(), is_triode=False,
        uh=UH_V, ih=IH_A)


def _run_worker(monkeypatch: pytest.MonkeyPatch,
                stop_on_reading: int = 0) -> Tuple[List[str], List[Any]]:
    """The worker run to its end in this thread; a stop is asked for as
    the ``stop_on_reading``-th corner is read (0: never)."""
    worker = SrkWorker(_bench(), _settings(), repeats=1)
    said: List[str] = []
    results: List[Any] = []
    worker.stopped.connect(lambda: said.append(STOPPED))
    worker.finished_result.connect(lambda r: (said.append(FINISHED),
                                       results.append(r)))
    worker.failed.connect(lambda message: said.append(FAILED))
    real_read = srk._read_measurement_point
    readings = {"n": 0}

    def read(*args: Any, **more: Any) -> Dict:
        readings["n"] += 1
        if readings["n"] == stop_on_reading:
            worker.stop()
        return real_read(*args, **more)

    monkeypatch.setattr(srk, "_read_measurement_point", read)
    worker.run()
    return said, results


class TestTheWorker:

    def test_a_measurement_run_through_has_its_result(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The control: the bench gives a result when nobody stops it."""
        said, results = _run_worker(monkeypatch)
        assert said == [FINISHED]
        assert results[0][0]["s"] is not None

    def test_one_stopped_on_its_last_corner_has_none(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Three corners of four gave S/R/K and stood for a measurement."""
        said, results = _run_worker(monkeypatch,
                                    stop_on_reading=CORNER_STOPPED)
        assert said == [STOPPED]
        assert results == []

    def test_one_stopped_early_is_stopped_not_short_of_data(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        said, _results = _run_worker(monkeypatch, stop_on_reading=2)
        assert said == [STOPPED]

    @pytest.mark.parametrize("stop_first, expected", [
        (True, STOPPED), (False, FAILED)])
    def test_a_failure_under_a_stop_is_the_stop(
            self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
            stop_first: bool, expected: str) -> None:
        """The outputs switched off under a setpoint fail it: that is the
        stop, not a fault to report, nor one of the log — and a failure
        without one is."""
        worker = SrkWorker(_bench(), _settings(), repeats=1)
        said: List[str] = []
        worker.stopped.connect(lambda: said.append(STOPPED))
        worker.failed.connect(lambda message: said.append(FAILED))

        def fails(*args: Any, **more: Any) -> None:
            if stop_first:
                worker.stop()
            raise RuntimeError("no answer")

        monkeypatch.setattr(srk_widget, "fit_zone_to_limits", fails)
        with caplog.at_level("INFO"):
            worker.run()
        assert said == [expected]
        assert [r.levelname for r in caplog.records if "no answer" in r.getMessage() or r.exc_info] == [
            "INFO" if stop_first else "ERROR"]


# A worker that never runs.
_Worker = idle(srk_widget.SrkWorker)


@pytest.fixture
def controller(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(srk_widget, "SrkWorker", _Worker)
    warnings: List[Any] = []
    monkeypatch.setattr(srk_widget.QMessageBox, "warning",
                        lambda *args, **more: warnings.append(args))
    ctrl = SrkController()
    ctrl.warnings = warnings
    ctrl.lines = []
    ctrl.ready = []
    ctrl.points_button = []
    ctrl.label_changed.connect(ctrl.lines.append)
    ctrl.measurement_ready.connect(
        lambda measurement, points: ctrl.ready.append(measurement))
    ctrl.show_points_btn_enabled.connect(ctrl.points_button.append)
    return ctrl


def _client() -> MagicMock:
    client = MagicMock()
    client.is_open.return_value = True
    return client


def _scan_points() -> List[Dict]:
    return [{"ua": ua, "ug1": ug1, "ug2": 250.0, "ia": 30.0 + ug1 + ua / 50}
            for ua in (200.0, 250.0, 300.0) for ug1 in (-8.3, -7.3, -6.3)]


def _by_hand(ctrl: SrkController) -> None:
    ctrl.measure(_client(), dict(ZONE), AppConfig(), CalibrationData(),
                 False, 0.0, 1, is_triode=False)


def _after_scan(ctrl: SrkController) -> None:
    zone = dict(ZONE, ug2_track_ua=False, is_triode=False)
    ctrl.measure_after_scan(
        _client(), zone, AppConfig(), CalibrationData(), False, 0.0, 1,
        pending_points=_scan_points(), pending_meta={"_zone": zone},
        is_triode=False)


class TestTheController:

    def test_a_stop_by_hand_says_stopped_without_a_dialog(
            self, controller: Any) -> None:
        _by_hand(controller)
        controller._on_stopped()
        assert t("srk.Stopped") in controller.lines[-1]
        assert controller.warnings == []

    def test_a_stop_after_a_scan_keeps_the_scan_with_its_own_s_r_k(
            self, controller: Any) -> None:
        _after_scan(controller)
        controller._on_after_scan_stopped()
        assert len(controller.ready) == 1
        assert controller.ready[0]["srk_method"] == SRK_METHOD_COMPUTED
        assert t("srk.Stopped_from_scan") in controller.lines[-1]
        assert controller.warnings == []

    def test_a_failure_after_a_scan_still_says_it(
            self, controller: Any) -> None:
        """The control: a measurement that failed is told by a dialog."""
        _after_scan(controller)
        controller._on_after_scan_failed("no answer")
        assert len(controller.warnings) == 1
        assert t("srk.Stopped_from_scan") not in controller.lines[-1]

    @pytest.mark.parametrize("start, handler", [
        (_by_hand, "_on_stopped"), (_after_scan, "_on_after_scan_stopped")])
    def test_the_stop_of_the_worker_reaches_its_handler(
            self, controller: Any, start: Any, handler: str) -> None:
        start(controller)
        connected = controller.worker.stopped.connect.call_args.args[0]
        assert connected == getattr(controller, handler)

    @pytest.mark.parametrize("start", [_by_hand, _after_scan])
    def test_an_earlier_result_does_not_stand_for_this_one(
            self, controller: Any, start: Any) -> None:
        controller.srk_results = [{"s": 9.0, "r": 2.0, "k": 18.0}]
        controller.srk_points = [{"ua": 200.0}]
        controller.results_zone = dict(ZONE)
        start(controller)
        assert controller.srk_results == []
        assert controller.srk_points == []
        assert controller.results_zone is None
        assert controller.points_button[-1] is False
