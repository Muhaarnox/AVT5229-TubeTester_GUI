"""A scan keeps the tube under the anode current the instrument measures
up to, and says what it read above a limit.

On the simulated tester. A power tube with its grid opened far enough
draws more than the instrument's anode current range holds; at the top of
that range the instrument trips, drops the anode and the screen supply,
and the run is over with nothing saved. Held to a share of the range, the
same scan runs to its end: the curves the range cuts end under it, or are
not started, and are told by a status of their own — not as curves the
anode power stopped.

The second half is the summary of a run. A curve "stopped at the limit"
says nothing of a reading that went over it; with the forecast and the
walks switched off the scan does read over its anode limit, and the
summary counts those readings — the same count the readings themselves
give.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Dict, List, Optional

import pytest

from lm19.calibration import CalibrationData
from lm19.config import find_lamp, load_device_limits, load_lamps
from lm19.scan import runner, sweepers
from lm19.scan.events import (
    CURVE_STATUS_ABORTED,
    CURVE_STATUS_COMPLETED,
    CURVE_STATUS_IA_BREAK,
    CURVE_STATUS_IA_FIRST,
    CURVE_STATUS_PA_PARTIAL,
)
from lm19.scan.forecast import (
    CROSSES_IA,
    CROSSES_PA,
    CROSSES_PG2,
    Limits,
)
from lm19.scan.settings import ScanRange, ScanSettings
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import FAST_SETTLE_SCALE
from lm19.simulator.tube import SpecimenSpec
from tests._sim_rig import quick_link, warm_up

pytestmark = [pytest.mark.timeout(180)]

_MW_PER_W = 1000.0
_SUMMARY_EVENT = "scan_summary"
_TRIP_EVENT = "hw_protection"
OVER_PCT = 20.0
UH_V = 6.3

_FAST = dict(
    ua_settle_per_volt_s=0.0, ua_settle_base_s=0.0,
    ug1_settle_per_volt_s=0.0, ug1_settle_base_s=0.0,
    ug2_settle_per_volt_s=0.0, ug2_settle_base_s=0.0, ia_samples=1)

# The top of the instrument's anode current range, and the share of it a
# run is kept under.
RANGE_TOP_MA = float(load_device_limits()["ia_max"])
HELD_MA = 0.9 * RANGE_TOP_MA
NOT_HELD = 0.0

# A reading may sit this far over a limit and still count as at it: the
# instrument reports hundredths of a milliamp.
AT_THE_LIMIT = 1.005

OWN_SCREEN = "its screen on a supply of its own"
TIED = "its screen tied to the anode"
MODES: Dict[str, Dict[str, Any]] = {
    OWN_SCREEN: dict(ug2=ScanRange(250.0, 250.0, 1.0), is_triode=False),
    TIED: dict(ug2=ScanRange(0.0, 0.0, 1.0), is_triode=False,
               ug2_track_ua=True, ug2_offset=0.0),
}


@dataclass
class Run:
    readings: List[Dict] = field(default_factory=list)
    points: List[Dict] = field(default_factory=list)
    curves: List[Dict] = field(default_factory=list)
    over_limit: Optional[Dict[str, Dict]] = None
    trips: int = 0
    error: Optional[str] = None

    def statuses(self) -> Dict[float, str]:
        return {curve["ug1"]: curve["status"] for curve in self.curves}


def _scan(tube: str, settings_of: Dict[str, Any], gm: float = 1.0,
          pa_max_w: Optional[float] = None) -> Run:
    lamp = find_lamp(load_lamps(), tube)
    session = SimulatorSession()
    session.configure(virtual_clock=True, settle_scale=FAST_SETTLE_SCALE)
    session.set_noise(False)
    session.insert(tube, SpecimenSpec("specimen", gm_scale=gm))
    link = quick_link(session)
    warm_up(session, UH_V)
    run = Run()
    real_read = runner._read_measurement_point

    def read(*args: Any, **more: Any) -> Any:
        point = real_read(*args, **more)
        if point is not None:
            run.readings.append(dict(point))
        return point

    def note(event: Any) -> None:
        if not isinstance(event, dict):
            return
        if event.get("event") == _SUMMARY_EVENT:
            run.curves = list(event["curves"])
            run.over_limit = dict(event["over_limit"])
        elif event.get("event") == _TRIP_EVENT:
            run.trips += 1

    runner._read_measurement_point = read
    try:
        settings = ScanSettings(
            uh=UH_V, ih=lamp.ih or 0.0, calibration=CalibrationData(),
            pa_max_w=pa_max_w or lamp.pa_max, pa_over_pct=OVER_PCT,
            pig2_max_w=lamp.pig2_max or 0.0, pig2_over_pct=OVER_PCT,
            **_FAST, **settings_of)
        run.points = runner.run_scan(link, settings, progress=note)
    except RuntimeError as exc:
        # the instrument tripped and nobody was there to answer for it
        run.error = str(exc)
    finally:
        runner._read_measurement_point = real_read
    return run


@lru_cache(maxsize=None)
def power_tube(mode: str, ia_max_ma: float) -> Run:
    """A KT88 with its grid opened to -8 V: from -12 V on it draws more
    than the instrument measures. It is allowed the 42 W of its absolute
    rating: at the limit of its card the power would stop it first."""
    return _scan("KT88", dict(
        ua=ScanRange(50.0, 300.0, 50.0), ug1=ScanRange(-24.0, -8.0, 4.0),
        ia_max_ma=ia_max_ma, **MODES[mode]), pa_max_w=42.0)


@pytest.mark.parametrize("mode", sorted(MODES))
class TestARunHeldToTheRangeOfTheInstrument:

    def test_runs_to_its_end_without_a_trip(self, mode: str) -> None:
        run = power_tube(mode, HELD_MA)
        assert run.error is None and run.trips == 0
        assert len(run.points) >= 15

    def test_reads_nothing_over_what_it_is_held_to(self, mode: str) -> None:
        run = power_tube(mode, HELD_MA)
        worst = max(point["ia"] for point in run.readings)
        assert worst <= AT_THE_LIMIT * HELD_MA, worst
        # the range did cut the scan: the tube was taken close to it
        assert worst >= 0.9 * HELD_MA, worst
        assert run.over_limit == {}

    def test_tells_the_curves_the_range_cut_by_a_status_of_their_own(
            self, mode: str) -> None:
        statuses = power_tube(mode, HELD_MA).statuses()
        cut = {grid for grid, status in statuses.items()
               if status in (CURVE_STATUS_IA_BREAK, CURVE_STATUS_IA_FIRST)}
        assert cut, statuses
        # and the curves below them are whole or stopped by the anode
        # power as before
        assert statuses[-24.0] == CURVE_STATUS_COMPLETED
        assert set(statuses.values()) <= {
            CURVE_STATUS_COMPLETED, CURVE_STATUS_PA_PARTIAL,
            CURVE_STATUS_IA_BREAK, CURVE_STATUS_IA_FIRST,
            CURVE_STATUS_ABORTED}

    def test_not_held_the_same_scan_trips_the_instrument_and_is_lost(
            self, mode: str) -> None:
        run = power_tube(mode, NOT_HELD)
        assert run.error is not None
        assert run.points == [] and run.curves == []
        assert max(point["ia"] for point in run.readings) > HELD_MA


class TestWithItsOwnScreenTheCurveIsNotStarted:
    """At a screen of 250 V the tube draws 180 mA and more at -12 V
    whatever its anode voltage: there is no entry to find lower down."""

    def test_and_the_curves_after_it_are_not_tried(self) -> None:
        statuses = power_tube(OWN_SCREEN, HELD_MA).statuses()
        assert statuses[-16.0] == CURVE_STATUS_COMPLETED
        assert statuses[-12.0] == CURVE_STATUS_IA_FIRST
        assert statuses[-8.0] == CURVE_STATUS_ABORTED

    def test_nothing_was_read_at_its_bias(self) -> None:
        run = power_tube(OWN_SCREEN, HELD_MA)
        assert all(point["ug1"] < -12.05 for point in run.readings)


# ── what a run read over a limit ───────────────────────────────────────

@lru_cache(maxsize=None)
def unguarded() -> Run:
    """A triode that draws more than its type, in steps of fifty volts,
    with neither a forecast nor a walk to keep it under its anode limit:
    the measured check alone, which stops a curve after the reading."""
    real_forecast = sweepers._forecast_step
    real_limits = sweepers._has_limits
    sweepers._forecast_step = lambda *a, **k: (None, None)
    sweepers._has_limits = lambda ctx: False
    try:
        return _scan("6N6P", dict(
            ua=ScanRange(50.0, 300.0, 50.0), ug1=ScanRange(-16.0, -1.0, 3.0),
            ug2=ScanRange(0.0, 0.0, 1.0), is_triode=True), gm=1.4)
    finally:
        sweepers._forecast_step = real_forecast
        sweepers._has_limits = real_limits


def _anode_limit_w(tube: str) -> float:
    return find_lamp(load_lamps(), tube).pa_max * (1.0 + OVER_PCT / 100.0)


def _pa(point: Dict) -> float:
    return point["ua"] * point["ia"] / _MW_PER_W


class TestTheTallyOfWhatWasReadOverALimit:
    """The count itself, on readings made to differ: three of them over
    the anode limit and one of those saved, the highest in the middle,
    the screen over its own limit once and never saved."""

    LIMITS = Limits(pa_w=10.0, pg2_w=2.0)
    # 250 V on the anode and the screen: 12 W, 15 W, 7.5 W of anode
    # power; the screen under its 2 W but for the last reading
    OVER = {"ua": 250.0, "ug2": 250.0, "ia": 48.0, "ig2": 2.0}
    WORST = {"ua": 250.0, "ug2": 250.0, "ia": 60.0, "ig2": 2.0}
    UNDER = {"ua": 250.0, "ug2": 250.0, "ia": 30.0, "ig2": 2.0}
    SCREEN_OVER = {"ua": 250.0, "ug2": 250.0, "ia": 30.0, "ig2": 10.0}

    def _tally(self) -> Dict[str, Dict]:
        tally: Dict[str, Dict] = {}
        for reading in (self.OVER, self.WORST, self.UNDER, self.OVER,
                        self.SCREEN_OVER):
            runner._note_over_limit(tally, reading, self.LIMITS)
        for saved in (self.UNDER, self.OVER):
            runner._note_over_limit(tally, saved, self.LIMITS, saved=True)
        return tally

    def test_readings_and_saved_points_are_counted_apart(self) -> None:
        told = self._tally()[CROSSES_PA]
        assert (told["readings"], told["saved"]) == (3, 1)

    def test_the_worst_is_the_highest_reading_not_the_last(self) -> None:
        assert self._tally()[CROSSES_PA]["worst_share"] == pytest.approx(1.5)

    def test_each_limit_has_a_count_of_its_own(self) -> None:
        tally = self._tally()
        assert set(tally) == {CROSSES_PA, CROSSES_PG2}
        assert tally[CROSSES_PG2] == {
            "readings": 1, "saved": 0,
            "worst_share": pytest.approx(1.25)}

    def test_readings_under_every_limit_leave_no_trace(self) -> None:
        tally: Dict[str, Dict] = {}
        runner._note_over_limit(tally, self.UNDER, self.LIMITS)
        runner._note_over_limit(tally, self.UNDER, self.LIMITS, saved=True)
        assert tally == {}


class TestTheSummaryCountsWhatWasReadOverALimit:

    def test_the_unguarded_scan_does_read_over_its_anode_limit(self) -> None:
        run = unguarded()
        limit = _anode_limit_w("6N6P")
        over = [p for p in run.readings if _pa(p) > limit]
        assert len(over) >= 3
        assert max(_pa(p) for p in over) > 1.2 * limit

    def test_the_readings_over_it_are_counted_as_they_were_read(
            self) -> None:
        run = unguarded()
        limit = _anode_limit_w("6N6P")
        over = [p for p in run.readings if _pa(p) > limit]
        saved = [p for p in run.points if _pa(p) > limit]
        assert run.over_limit is not None
        told = run.over_limit[CROSSES_PA]
        assert told["readings"] == len(over)
        assert told["saved"] == len(saved)
        # some of the readings over the limit are points of the result,
        # so the two numbers are not one number told twice
        assert 0 < len(saved)
        assert told["worst_share"] == pytest.approx(
            max(_pa(p) for p in over) / limit)

    def test_a_limit_nothing_was_read_over_is_not_in_the_summary(
            self) -> None:
        run = unguarded()
        assert run.over_limit is not None
        assert set(run.over_limit) == {CROSSES_PA}
        assert CROSSES_IA not in run.over_limit
