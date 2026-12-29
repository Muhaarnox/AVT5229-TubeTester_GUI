"""SrkController releases its worker by the cleanup() canon.

A worker dropped without looking whether its thread has stopped loses its
last reference — a live QThread freed by GC aborts the process — and its
still-connected signals contaminate the next measurement. ``_release_worker``
uses ``BaseWorker.cleanup() -> bool`` and RETAINS the reference when the
thread won't stop; ``measure_after_scan`` falls back to scan-data SRK
instead of double-commanding the hardware.
"""

from __future__ import annotations

from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import pytest
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QApplication, QPushButton, QTableWidget

import app.srk_widget as srk_widget
from app.srk_widget import SrkController, SrkResultsDialog
from i18n_setup import t
from lm19.app_config import AppConfig
from lm19.calibration import CalibrationData
from tests._health_rig import health_lamp

pytestmark = pytest.mark.usefixtures("qapp")


def _stub_worker(running: bool, cleanup_ok: bool) -> MagicMock:
    w = MagicMock()
    w.isRunning.return_value = running
    w.cleanup.return_value = cleanup_ok
    return w


class TestReleaseWorker:
    def test_no_worker_is_safe(self) -> None:
        c = SrkController()
        assert c._release_worker() is True

    def test_stopped_worker_cleaned_and_dropped(self) -> None:
        c = SrkController()
        w = _stub_worker(running=False, cleanup_ok=True)
        c.worker = w
        assert c._release_worker() is True
        w.cleanup.assert_called_once()
        assert c.worker is None

    def test_running_worker_refused_and_retained(self) -> None:
        c = SrkController()
        w = _stub_worker(running=True, cleanup_ok=True)
        c.worker = w
        assert c._release_worker() is False
        assert c.worker is w                 # reference kept

    def test_stuck_worker_reference_retained(self) -> None:
        """cleanup() timing out must NOT drop the reference (GC of a live
        QThread aborts the process)."""
        c = SrkController()
        w = _stub_worker(running=False, cleanup_ok=False)
        c.worker = w
        assert c._release_worker() is False
        assert c.worker is w                 # revert → dropped → fails


class TestMeasureAfterScanBusyFallback:
    def test_busy_worker_falls_back_to_scan_data(self) -> None:
        """A still-running previous SRK must not be raced: the scan flow
        completes via the scan-data fallback path instead."""
        c = SrkController()
        c.worker = _stub_worker(running=True, cleanup_ok=True)
        pts = [{"ua": 100.0, "ug1": -2.0, "ia": 5.0, "ug2": 0.0}]
        with patch.object(c, "_on_after_scan_failed") as fallback, \
                patch("app.srk_widget.SrkWorker") as worker_cls:
            c.measure_after_scan(
                MagicMock(), {"ua_min": 50, "ua_max": 150, "ug1_min": -3,
                              "ug1_max": -1, "ug2": 0},
                MagicMock(), MagicMock(), False, 0.0, 1,
                pending_points=pts, pending_meta={})
            fallback.assert_called_once()
            worker_cls.assert_not_called()   # no second worker started
        assert c._pending_points == pts      # payload staged for fallback

    def test_free_worker_starts_measurement(self) -> None:
        c = SrkController()
        with patch("app.srk_widget.SrkWorker") as worker_cls:
            c.measure_after_scan(
                MagicMock(), {"ua_min": 50, "ua_max": 150, "ug1_min": -3,
                              "ug1_max": -1, "ug2": 0},
                MagicMock(), MagicMock(), False, 0.0, 1,
                pending_points=[], pending_meta={})
            worker_cls.assert_called_once()
            worker_cls.return_value.start.assert_called_once()


class _Worker(QObject):
    """Says what a test has it say; how it was made is kept."""
    progress = Signal(int, int)
    finished_result = Signal(object)
    failed = Signal(str)
    stopped = Signal()

    def __init__(self, _client: Any, _settings: Any, repeats: int = 1, *, tester_heats: bool = False) -> None:
        super().__init__()
        self.repeats, self.tester_heats = repeats, tester_heats

    def start(self) -> None:
        pass

    def isRunning(self) -> bool:
        return False

    def cleanup(self) -> bool:
        return True


class TestWhatAMeasurementSaysIsHeard:
    """By itself and after a scan: the two are told apart in the words of a
    failure and of a stop, and only the second has a scan to keep."""

    ZONE = {"ua_min": 200.0, "ua_max": 300.0, "ug1_min": -8.3, "ug1_max": -6.3, "ug2": 250.0}
    SCAN = [{"ua": ua, "ug1": ug1, "ug2": 250.0, "ia": 30.0 + ug1 + ua / 50}
            for ua in (200.0, 250.0, 300.0) for ug1 in (-8.3, -7.3, -6.3)]
    RESULT = {"s": 11.3, "r": 38.0, "k": 429.4, "points": [], "uncertainty": {}}

    @pytest.fixture(autouse=True)
    def _bench(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.boxes: List[str] = []
        self.lines: List[str] = []
        self.kept: List[Dict] = []
        monkeypatch.setattr(srk_widget, "SrkWorker", _Worker)
        monkeypatch.setattr(srk_widget.QMessageBox, "warning", lambda _parent, _title, text: self.boxes.append(text))
        self.srk = SrkController()
        self.srk.label_changed.connect(self.lines.append)
        self.srk.measurement_ready.connect(lambda record, _points: self.kept.append(record))
        self.lamp = health_lamp()

    def _begin(self, after_a_scan: bool) -> _Worker:
        zone = {**self.ZONE, "ug2_track_ua": False, "is_triode": False}
        common = (MagicMock(is_open=lambda: True), zone, AppConfig(), CalibrationData(), False, 0.0, 3)
        if after_a_scan:
            self.srk.measure_after_scan(*common, pending_points=list(self.SCAN), pending_meta={"_zone": zone},
                                        lamp=self.lamp, tester_heats=True)
        else:
            assert self.srk.measure(*common, lamp=self.lamp)
        return self.srk.worker

    @pytest.mark.parametrize("after_a_scan", [False, True])
    def test_it_is_made_as_it_was_asked_for(self, after_a_scan: bool) -> None:
        worker = self._begin(after_a_scan)
        assert (worker.repeats, worker.tester_heats) == (3, after_a_scan)
        assert self.lines == [t("srk.Measuring_SRK" if after_a_scan else "srk.Measuring")]
        assert self.srk.lamp_of_run is self.lamp

    @pytest.mark.parametrize("after_a_scan", [False, True])
    def test_a_result(self, after_a_scan: bool) -> None:
        self._begin(after_a_scan).finished_result.emit([self.RESULT])
        assert self.srk.srk_results == [self.RESULT] and self.srk.results_zone.items() >= self.ZONE.items()
        assert [record["srk"]["s"] for record in self.kept] == ([11.3] if after_a_scan else [])
        assert "11.3" in self.lines[-1]

    @pytest.mark.parametrize("after_a_scan, said", [
        (False, "the tube is out"), (True, t("srk.SRK_failed", message="the tube is out"))])
    def test_a_failure(self, after_a_scan: bool, said: str) -> None:
        self._begin(after_a_scan).failed.emit("the tube is out")
        assert self.boxes == [said] and len(self.kept) == after_a_scan

    @pytest.mark.parametrize("after_a_scan, said", [
        (False, "srk.Stopped"), (True, "srk.Stopped_from_scan")])
    def test_a_stop(self, after_a_scan: bool, said: str) -> None:
        self._begin(after_a_scan).stopped.emit()
        assert self.lines[-1].endswith(t(said)) and self.boxes == [] and len(self.kept) == after_a_scan

    def test_no_other_begins_before_the_last_word_of_one(self) -> None:
        """Its thread is over, and what it says of its end is on the way: that
        end asks for a reset, and the next measurement would be under it."""
        over = self._begin(False)
        assert not self.srk._release_worker() and self.srk.worker is over
        over.stopped.emit()
        assert self.srk._release_worker() and self.srk.worker is None

    def test_how_far_it_is(self) -> None:
        self._begin(False).progress.emit(4, 12)
        assert self.lines[-1] == t("srk.Measuring_progress", done=4, total=12)


@pytest.mark.parametrize("is_triode", [False, True])
def test_the_readings_of_a_triode_have_no_screen(is_triode: bool) -> None:
    """In the window of the results, and in what it copies."""
    point = {"ua": 250.0, "ug1": -7.3, "ug2": 212.0, "ia": 48.123}
    dialog = SrkResultsDialog([{**TestWhatAMeasurementSaysIsHeard.RESULT, "points": [point]}], is_triode=is_triode)
    _results, readings = dialog.findChildren(QTableWidget)
    shown = [readings.item(0, column).text() for column in range(readings.columnCount())]
    next(button for button in dialog.findChildren(QPushButton) if button.text() == t("srk.Copy")).click()
    copied = QApplication.clipboard().text().splitlines()[-1].split("\t")
    assert shown == copied == (["250.0", "-7.30", "48.123"] if is_triode else ["250.0", "-7.30", "212.0", "48.123"])
    dialog.close()
