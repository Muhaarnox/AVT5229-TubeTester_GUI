"""The coefficients of the calibration are edited while a run goes on, and are
those of the next one.

A scan read a part of its points by the old ones and a part by the new, and
every curve between them had a step in it.
"""
from __future__ import annotations

from typing import Any, Callable
from unittest.mock import MagicMock

import pytest

from app.main_window import MainWindow
from app.srk_widget import SrkWorker
from app.workers import HealthWorker, PreheatWorker, ScanWorker
from lm19.calibration import CAL_READ, CHANNEL_UA, CalibrationData
from lm19.config import find_lamp
from lm19.health_refs import REFERENCE_KIND_DATASHEET
from lm19.scan import ScanRange, ScanSettings
from lm19.srk import SrkSettings

pytestmark = pytest.mark.usefixtures("qapp")

OFF_BY = 40.0


def _edit(calibration: CalibrationData) -> None:
    """Somebody at the Calibration tab, while it goes on."""
    calibration.channels[f"{CHANNEL_UA}_{CAL_READ}"].offset += OFF_BY


def _scan(client: Any, calibration: CalibrationData, lamp: Any) -> ScanWorker:
    one = ScanRange(100.0, 100.0, 0.0)
    return ScanWorker(client, ScanSettings(ua=one, ug1=one, ug2=one, uh=0.0, ih=0.0, calibration=calibration))


def _srk(client: Any, calibration: CalibrationData, lamp: Any) -> SrkWorker:
    return SrkWorker(client, SrkSettings(ua_min=230.0, ua_max=250.0, ug1_min=-8.0, ug1_max=-7.0, ug2=250.0,
                                         calibration=calibration))


def _preheat(client: Any, calibration: CalibrationData, lamp: Any) -> PreheatWorker:
    return PreheatWorker(client, 6.3, 0.0, 10, calibration)


def _health(client: Any, calibration: CalibrationData, lamp: Any) -> HealthWorker:
    return HealthWorker(client, lamp, None, calibration, "L1", "", REFERENCE_KIND_DATASHEET, None, False, None, 10)


@pytest.mark.parametrize("run", [_scan, _srk, _preheat, _health], ids=["a scan", "s/r/k", "a preheat", "a health test"])
def test_the_calibration_of_a_run_is_that_of_its_start(run: Callable[..., Any]) -> None:
    calibration = CalibrationData()
    worker = run(MagicMock(), calibration, MagicMock())
    kept = worker.settings.calibration if hasattr(worker, "settings") else worker.calibration
    _edit(calibration)
    assert calibration.apply_read(CHANNEL_UA, 200.0) == 200.0 + OFF_BY
    assert kept.apply_read(CHANNEL_UA, 200.0) == 200.0


def test_s_r_k_after_a_scan_are_read_by_that_of_the_scan(window: MainWindow) -> None:
    """They stand in one record with its points."""
    window.lamp_combo.setCurrentText("EL84")
    lamp = find_lamp(window.lamps, "EL84")
    client = MagicMock()
    client.is_open.return_value = True
    window.conn_mgr._client = client
    window.scan_ctrl.start_scan = MagicMock()
    window.uh_input.setValue(lamp.uh)
    window._run_scan()
    window.scan_ctrl.start_scan.assert_called_once()
    _edit(window.calibration)
    window.srk_measure_separately.setChecked(True)
    window.conn_mgr = MagicMock(is_connected=True, client=client)
    window.srk.measure_after_scan = MagicMock()
    window._on_scan_finished([{"ua": 250.0, "ug1": -7.3, "ug2": 250.0, "ia": 48.0, "ig2": 5.5}])
    used = window.srk.measure_after_scan.call_args.args[3]
    assert used.apply_read(CHANNEL_UA, 200.0) == 200.0
