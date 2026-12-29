"""Tests for ScanController."""

import logging
from unittest.mock import MagicMock, patch

import pytest

from app.scan_controller import RESET_DROPPED_PORT_CLOSED, ScanController
from lm19.app_config import AppConfig


@pytest.fixture
def app_config():
    return AppConfig()


@pytest.fixture
def ctrl(app_config):
    return ScanController(app_config)


class TestScanControllerInit:
    def test_initial_state(self, ctrl):
        assert ctrl.is_scanning is False
        assert ctrl.scan_worker is None
        assert ctrl.preheat_worker is None
        assert ctrl.reset_worker is None
        assert ctrl.preheat_done is False
        assert ctrl.scan_start_time is None


class TestScanLifecycle:
    @patch("app.scan_controller.ScanWorker")
    @patch("app.scan_controller.scan_point_count", return_value=100)
    def test_start_scan(self, mock_count, MockWorker, ctrl):
        mock_worker = MockWorker.return_value
        mock_worker.isRunning.return_value = False
        client = MagicMock()
        settings = MagicMock()

        started = []
        ctrl.scan_started.connect(lambda: started.append(True))

        ctrl.start_scan(client, settings)

        assert ctrl.is_scanning is True
        assert ctrl.scan_total_points == 100
        assert ctrl.scan_start_time is not None
        MockWorker.assert_called_once_with(client, settings)
        mock_worker.start.assert_called_once()
        assert started == [True]

    @patch("app.scan_controller.ScanWorker")
    @patch("app.scan_controller.scan_point_count", return_value=10)
    def test_stop_scan(self, mock_count, MockWorker, ctrl):
        mock_worker = MockWorker.return_value
        mock_worker.isRunning.return_value = False
        ctrl.start_scan(MagicMock(), MagicMock())

        ctrl.stop_scan()
        mock_worker.stop.assert_called_once()
        assert ctrl.scan_was_stopped is True

    @patch("app.scan_controller.ScanWorker")
    @patch("app.scan_controller.scan_point_count", return_value=10)
    def test_the_next_scan_is_not_a_stopped_one(self, mock_count, MockWorker, ctrl):
        """Left on it, the mark kept the S/R/K of every later scan from being
        measured, and took its voltages off as after a stop."""
        MockWorker.return_value.isRunning.return_value = False
        ctrl.start_scan(MagicMock(), MagicMock())
        ctrl.stop_scan()
        ctrl.start_scan(MagicMock(), MagicMock())
        assert ctrl.scan_was_stopped is False

    @patch("app.scan_controller.ScanWorker")
    @patch("app.scan_controller.scan_point_count", return_value=10)
    def test_scan_finished_resets_state(self, mock_count, MockWorker, ctrl):
        mock_worker = MockWorker.return_value
        mock_worker.isRunning.return_value = False
        ctrl.start_scan(MagicMock(), MagicMock())

        finished = []
        ctrl.scan_finished.connect(lambda pts: finished.append(pts))

        # Simulate finished signal
        ctrl._on_scan_finished([{"ua": 100, "ia": 5}])
        assert ctrl.is_scanning is False
        assert len(finished) == 1

    @patch("app.scan_controller.ScanWorker")
    @patch("app.scan_controller.scan_point_count", return_value=10)
    def test_every_word_of_the_worker_is_heard(self, mock_count, MockWorker, ctrl):
        """Its points, its failure and its question, each by its signal."""
        worker, heard = MockWorker.return_value, []
        worker.isRunning.return_value = False
        for signal in (ctrl.scan_finished, ctrl.scan_failed, ctrl.scan_comm_error):
            signal.connect(heard.append)
        ctrl.start_scan(MagicMock(), MagicMock())
        for signal, word in ((worker.finished_result, [{"ua": 100.0}]), (worker.failed, "gone"),
                             (worker.comm_error, "a question")):
            signal.connect.call_args[0][0](word)
        assert heard == [[{"ua": 100.0}], "gone", "a question"]


class TestPreheat:
    @patch("app.scan_controller.PreheatWorker")
    def test_start_preheat(self, MockWorker, ctrl):
        mock_worker = MockWorker.return_value
        mock_worker.isRunning.return_value = False
        client = MagicMock()

        started = []
        ctrl.preheat_started.connect(lambda: started.append(True))

        ctrl.start_preheat(client, 6.3, 0.0, 30)
        assert ctrl.preheat_done is False
        MockWorker.assert_called_once_with(client, 6.3, 0.0, 30, calibration=None, voltages_off=False)
        mock_worker.start.assert_called_once()
        assert started == [True]

    @patch("app.scan_controller.PreheatWorker")
    def test_preheat_finished(self, MockWorker, ctrl):
        mock_worker = MockWorker.return_value
        mock_worker.isRunning.return_value = False
        ctrl.start_preheat(MagicMock(), 6.3, 0.0, 30)

        ctrl._on_preheat_finished()
        assert ctrl.preheat_done is True


class TestReset:
    @patch("app.scan_controller.ResetWorker")
    def test_reset_outputs(self, MockWorker, ctrl):
        """The grid goes to the bias the settings shut a tube with."""
        mock_worker = MockWorker.return_value
        mock_worker.isRunning.return_value = False
        client = MagicMock()
        client.is_open.return_value = True

        order = ["Ug2", "Ug1", "Ua", "Uh"]
        ctrl.reset_outputs(client, reset_heater=True, reset_order=order)
        MockWorker.assert_called_once_with(
            client, -24.0, ug1_settle_s=AppConfig().ug1_settle_s, reset_heater=True, order=order, again=False)
        mock_worker.start.assert_called_once()

    @patch("app.scan_controller.ResetWorker")
    def test_reset_no_client(self, MockReset, ctrl, caplog):
        """No port: the reset is dropped and says so; nothing is started."""
        with caplog.at_level(logging.WARNING):
            assert ctrl.reset_outputs(None) == RESET_DROPPED_PORT_CLOSED
        MockReset.assert_not_called()
        assert ctrl.reset_worker is None
        assert "reset_outputs dropped" in caplog.text


class TestShutdown:
    def test_shutdown_when_idle(self, ctrl):
        """Nothing runs, nothing is kept."""
        ctrl.shutdown()
        assert (ctrl.scan_worker, ctrl.preheat_worker, ctrl.reset_worker) == (None, None, None)
        assert ctrl.is_scanning is False

    def test_shutdown_keeps_running_worker_reference(self, ctrl):
        """A worker that won't stop keeps its ref so a live QThread is not
        freed by GC (which would abort the process)."""
        w = MagicMock()
        w.isRunning.return_value = True
        w.wait.return_value = False
        ctrl._scan_worker = w
        ctrl.shutdown()
        w.stop.assert_called()
        assert ctrl._scan_worker is w

    @pytest.mark.parametrize("ends", [True, False])
    def test_a_scan_told_to_stop_is_waited_for(self, ctrl, caplog, ends):
        """Its points are kept by its end, and nothing may be heard later."""
        said = []
        worker = MagicMock()
        worker.isRunning.return_value = True
        worker.wait.side_effect = lambda _ms: said.append("waited for") or ends
        ctrl._scan_worker = worker
        ctrl.hear_the_last_words = lambda: said.append("heard")
        ctrl.hear_the_scan_out()
        assert said == ["waited for", "heard"]
        assert ("still runs" in caplog.text) is not ends

    def test_shutdown_drops_stopped_worker_reference(self, ctrl):
        w = MagicMock()
        w.isRunning.side_effect = [True, False]  # running, then stopped
        ctrl._scan_worker = w
        ctrl.shutdown()
        assert ctrl._scan_worker is None
