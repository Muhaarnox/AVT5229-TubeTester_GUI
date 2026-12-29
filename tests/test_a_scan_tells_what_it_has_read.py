"""What a scan says of itself is what it has read.

The points of the refinement a trip broke off were on the plot and in no
file. "Unstable at 42 points" was said of a scan of 15: the readings of its
walks were counted among them. And the log told a step the scan had refused to
take as a measurement, 138 % of the limit of the screen.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List

import pytest

from lm19.calibration import CalibrationData
from lm19.scan import runner
from lm19.scan.events import (
    COMM_ABORT,
    COUNT_READ_AGAIN,
    CURVE_STATUS_LINK_LOST,
    CURVE_STATUS_PG2_BREAK,
    SCAN_EVENT_REFINE_COUNT,
    SCAN_EVENT_SUMMARY,
)
from lm19.scan.settings import ScanRange, ScanSettings
from lm19.simulator.faults import FaultInjection
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import FAST_SETTLE_SCALE
from lm19.simulator.tube import SPECIMEN_NOMINAL
from tests._sim_rig import quick_link, warm_up

pytestmark = [pytest.mark.timeout(60)]

_FAST = dict(
    ua_settle_per_volt_s=0.0, ua_settle_base_s=0.0, ug1_settle_per_volt_s=0.0,
    ug1_settle_base_s=0.0, ug2_settle_per_volt_s=0.0, ug2_settle_base_s=0.0,
    comm_retries=0, calibration=CalibrationData())
_NONE = ScanRange(0.0, 0.0, 1.0)
PENTODE = dict(ua=ScanRange(25.0, 300.0, 25.0), ug1=ScanRange(-10.0, -2.0, 4.0),
               ug2=ScanRange(250.0, 250.0, 1.0), uh=6.3, ih=0.0, is_triode=False,
               pa_max_w=12.0, pig2_max_w=2.0, pa_over_pct=20.0, pig2_over_pct=20.0)
# (each sweep function ends its curve by itself)
MODES: Dict[str, Dict[str, Any]] = {
    "a true triode": dict(
        tube="6N6P", ua=ScanRange(25.0, 200.0, 25.0), ug1=ScanRange(-8.0, -4.0, 4.0), ug2=_NONE,
        uh=6.3, ih=0.0, is_triode=True, pa_max_w=4.8),
    "a screen on the anode": dict(
        tube="EL84", ua=ScanRange(25.0, 250.0, 25.0), ug1=ScanRange(-12.0, -8.0, 4.0), ug2=_NONE,
        uh=6.3, ih=0.0, is_triode=False, ug2_track_ua=True, pa_max_w=12.0, pig2_max_w=2.0),
    "a screen of its own": dict(tube="EL84", **PENTODE),
}


class _Scan:
    """One scan on the simulated tester, and what it has told on its way."""

    def __init__(self, tube: str = "EL84", faults: FaultInjection = FaultInjection(),
                 **settings: Any) -> None:
        session = SimulatorSession()
        session.configure(virtual_clock=True, settle_scale=FAST_SETTLE_SCALE)
        session.insert(tube, SPECIMEN_NOMINAL)
        link = quick_link(session)
        warm_up(session)
        session.set_faults(faults)
        self.shown: List[Dict] = []
        self.refining = False
        self.of_the_refinement = 0
        self.summary: Dict[str, Any] = {}
        self.points = runner.run_scan(
            link, ScanSettings(**{"ia_samples": 1, **_FAST, **settings}), progress=self._heard,
            on_comm_error=lambda _question: COMM_ABORT)

    def _heard(self, told: Dict) -> None:
        event = told.get("event")
        if event is None:
            self.shown.append(told)
            self.of_the_refinement += self.refining
        elif event == SCAN_EVENT_REFINE_COUNT:
            self.refining = True
        elif event == SCAN_EVENT_SUMMARY:
            self.summary = told


@pytest.mark.parametrize("mode", sorted(MODES))
def test_a_scan_broken_off_in_a_refinement_keeps_what_it_has_shown(
        mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Its points were on the plot, and went neither into the result nor into
    the file."""
    scan = _Scan.__new__(_Scan)
    read = runner._read_measurement_point

    def until_two_are_added(*args: Any, **more: Any) -> Dict:
        if getattr(scan, "of_the_refinement", 0) >= 2:
            raise ValueError("no answer")
        return read(*args, **more)

    monkeypatch.setattr(runner, "_read_measurement_point", until_two_are_added)
    scan.__init__(refine_enabled=True, **MODES[mode])

    assert scan.of_the_refinement == 2
    def places(points: List[Dict]) -> List[tuple]:
        return sorted((point["ug1"], point["ua"]) for point in points)
    assert places(scan.points) == places(scan.shown)
    # ... and its curve is told with them
    (broken,) = [curve for curve in scan.summary["curves"] if curve["status"] == CURVE_STATUS_LINK_LOST]
    assert broken["points"] == len(scan.points) == scan.summary["total_points"]


def test_the_unstable_points_are_those_of_the_scan(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every reading here has a wild sample in it, those of the walks between
    the curves as well: of the points of the scan as many are told as there
    are."""
    taken: List[int] = []
    read = runner._read_measurement_point

    def counted(*args: Any, **more: Any) -> Dict:
        taken.append(1)
        return read(*args, **more)

    monkeypatch.setattr(runner, "_read_measurement_point", counted)
    scan = _Scan(faults=FaultInjection(ia_outlier_period=3, ia_outlier_factor=1.3),
                 ia_samples=3, ia_outlier_ratio=1.1,
                 **{**PENTODE, "ua": ScanRange(100.0, 300.0, 50.0), "ug1": ScanRange(-10.0, -8.0, 2.0)})
    assert len(taken) > len(scan.points) >= 8
    assert scan.summary[COUNT_READ_AGAIN] == len(scan.points)


def test_a_step_that_was_not_taken_is_told_as_a_forecast(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="lm19.scan.sweepers"):
        scan = _Scan(**PENTODE)
    cut = [curve for curve in scan.summary["curves"] if curve["status"] == CURVE_STATUS_PG2_BREAK]
    assert cut and not scan.summary["over_limit"]       # (nothing was read over a limit)
    told = [record.getMessage() for record in caplog.records if "Pg2" in record.getMessage()]
    assert len(told) == len(cut)
    assert all("forecast over the limit" in line and "break" not in line for line in told), told
