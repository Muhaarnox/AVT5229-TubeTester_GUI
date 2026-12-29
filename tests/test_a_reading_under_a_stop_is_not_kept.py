"""A reading a stop falls on is not kept.

An emergency stop switches the outputs off on the window's thread while
the worker of a scan takes the samples of a point: the reading that comes
back mixes the tube at its point with the tube switched off (the anode at
zero, the grid at the cutoff bias). Kept, it was a point of its curve with
the current at zero, and its spread was told in the summary as an unstable
current — the user was sent to check the contact of a healthy tube.

On the simulated tester, in each of the three sweeps and in each kind of
reading a scan takes (a point of a curve, a reading of a walk, a point of
the refinement), such a reading is not saved, not shown and not counted;
and once a stop is asked for, the scan begins no reading and sends no
setpoint. S/R/K, which reads the corners of its zone the same way, keeps
no such corner either.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Callable, Dict, List, Optional, Tuple

import pytest

from lm19.app_config import AppConfig
from lm19.calibration import CalibrationData
from lm19.protocol import LM19Serial, decode_snapshot
from lm19.safe_reset import zero_outputs
from lm19.scan import runner
from lm19 import srk
from lm19.scan.events import (
    SCAN_EVENT_HEATER_LOST,
    SCAN_EVENT_SUMMARY,
    COUNT_READ_AGAIN,
    COUNT_UNSTABLE,
)
from lm19.scan.settings import ScanRange, ScanSettings
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import FAST_SETTLE_SCALE
from lm19.simulator.tube import SPECIMEN_NOMINAL
from lm19.srk import SrkSettings
from tests._sim_rig import quick_link, warm_up

pytestmark = [pytest.mark.timeout(120)]

CUTOFF_BIAS_V = AppConfig().ug1_after_stop
SAMPLES = 4          # samples of a reading: the stop falls between them
SAMPLES_BEFORE_THE_STOP = 1
OVER_PCT = 20.0
UH_V = 6.3
_COUNTERS = (COUNT_READ_AGAIN, COUNT_UNSTABLE)
# how many points the scan has kept before the stop falls on a reading:
# the stop ends a scan well under way
_POINTS_BEFORE = 5
# the stop falls on a reading of a tube that draws this much (mA): a
# reading of a tube cut off holds nothing the switch-off could pull apart
_CONDUCTING_MA = 5.0
# a stop on a setpoint comes after this many: past the setpoints the scan
# gives before its first curve
_SETPOINTS_BEFORE = 40

_FAST = dict(
    ua_settle_per_volt_s=0.0, ua_settle_base_s=0.0,
    ug1_settle_per_volt_s=0.0, ug1_settle_base_s=0.0,
    ug2_settle_per_volt_s=0.0, ug2_settle_base_s=0.0)

TRIODE = "a true triode"
PENTODE = "a pentode, its screen on its own supply"
TIED = "a pentode, its screen tied to the anode"

# tube, catalogue anode and screen power (W), the settings of the mode
SCANS: Dict[str, Tuple[str, float, float, Dict[str, Any]]] = {
    TRIODE: ("6N6P", 4.8, 0.0, dict(
        ug1=ScanRange(-16.0, 0.0, 2.0), ug2=ScanRange(0.0, 0.0, 1.0),
        ih=0.75, is_triode=True)),
    PENTODE: ("EL84", 12.0, 2.0, dict(
        ug1=ScanRange(-12.0, -2.0, 1.0), ug2=ScanRange(250.0, 250.0, 1.0),
        ih=0.76, is_triode=False)),
    TIED: ("EL84", 12.0, 2.0, dict(
        ug1=ScanRange(-14.0, -2.0, 2.0), ug2=ScanRange(0.0, 0.0, 1.0),
        ih=0.76, is_triode=False, ug2_track_ua=True, ug2_offset=0.0)),
}

# the kinds of reading, by the function that takes it
POINT = "a point of a curve"
WALK = "a reading of a walk"
REFINE = "a point of the refinement"
_KIND_OF_CALLER = {"walk": WALK, "_refine_curve_inline": REFINE}
KINDS = (POINT, WALK, REFINE)

# what the rig sends the tester: a setpoint, a parameter read, a snapshot
SET, GET, SNAPSHOT = "set", "get", "snapshot"
# where a snapshot is taken: within a reading of the scan, or outside one
_IN_A_READING, _OUTSIDE_A_READING = "within a reading", "outside a reading"


_SCAN_READ_WRAPPER = "_read_point"


def _kind_of_this_reading() -> str:
    """The kind of the reading being taken: the caller of the scan's
    reading wrapper."""
    frame = sys._getframe()
    while frame is not None and frame.f_code.co_name != _SCAN_READ_WRAPPER:
        frame = frame.f_back
    assert frame is not None and frame.f_back is not None
    return _KIND_OF_CALLER.get(frame.f_back.f_code.co_name, POINT)


@dataclass
class Reading:
    kind: str
    begun_after_stop: bool
    point: Optional[Dict] = None
    counts: Dict[str, int] = field(default_factory=dict)
    switched_off_under_it: bool = False


@dataclass
class Rig:
    """A scan on the simulated tester with every command and reading
    recorded; once the scan has shown ``_POINTS_BEFORE`` points, the stop
    falls on the first reading of ``kind`` whose first sample finds the
    tube drawing current, after that sample, and with ``emergency`` the
    outputs are switched off right then."""
    kind: str
    emergency: bool = True
    # a stop on a setpoint instead of a reading: the n-th setpoint
    stop_at_setpoint: Optional[int] = None
    stopped: bool = False
    readings: List[Reading] = field(default_factory=list)
    # (what, name) sent after the stop by anyone but the switch-off
    after_stop: List[Tuple[str, str]] = field(default_factory=list)
    shown: List[Dict] = field(default_factory=list)
    events: List[Dict] = field(default_factory=list)
    points: List[Dict] = field(default_factory=list)
    _armed: Optional[Reading] = None
    _samples: int = 0
    _setpoints: int = 0
    _in_switch_off: bool = False
    _in_a_reading: bool = False

    def stop(self) -> bool:
        return self.stopped

    def the_reading_stopped(self) -> Reading:
        hit = [r for r in self.readings if r.switched_off_under_it]
        assert len(hit) == 1, "the stop did not fall on a reading"
        return hit[0]

    def summary(self) -> Dict:
        found = [e for e in self.events if e.get("event") == SCAN_EVENT_SUMMARY]
        assert len(found) == 1
        return found[0]


def _wire(rig: Rig, link: LM19Serial) -> Callable[..., Dict]:
    """Record what the rig's link is sent; the reading of the scan,
    recorded, is returned for the caller to put in place."""
    real_set, real_get = link.set_param, link.get_param
    real_snapshot = link.get_snapshot
    real_read = runner._read_measurement_point

    def note(what: str, name: str) -> None:
        if rig.stopped and not rig._in_switch_off:
            rig.after_stop.append((what, name))

    def switch_off() -> None:
        rig.stopped = True
        if rig.emergency:
            rig._in_switch_off = True
            try:
                zero_outputs(link, CUTOFF_BIAS_V, confirm=False)
            finally:
                rig._in_switch_off = False

    def set_param(name: str, value: int, delay: Optional[float] = None
                  ) -> None:
        note(SET, name)
        real_set(name, value, delay)
        if not rig._in_switch_off and not rig.stopped:
            rig._setpoints += 1
            if rig._setpoints == rig.stop_at_setpoint:
                switch_off()

    def get_param(name: str, real: bool = False) -> int:
        note(GET, name)
        return real_get(name, real)

    def get_snapshot() -> Any:
        armed = rig._armed
        if (armed is not None and not rig.stopped
                and rig._samples == SAMPLES_BEFORE_THE_STOP):
            armed.switched_off_under_it = True
            switch_off()
        note(SNAPSHOT, _IN_A_READING if rig._in_a_reading else _OUTSIDE_A_READING)
        rig._samples += 1
        snapshot = real_snapshot()
        if (armed is not None and not rig.stopped and rig._samples == 1
                and decode_snapshot(snapshot)["ia"] < _CONDUCTING_MA):
            # a tube cut off: the stop waits for the next reading
            rig._armed = None
        return snapshot

    def read(*args: Any, **more: Any) -> Dict:
        reading = Reading(kind=_kind_of_this_reading(),
                          begun_after_stop=rig.stopped)
        rig.readings.append(reading)
        rig._samples = 0
        if (rig.stop_at_setpoint is None and rig._armed is None
                and reading.kind == rig.kind and not rig.stopped):
            if len(rig.shown) >= _POINTS_BEFORE:
                rig._armed = reading
        stats = more.get("stats")
        before = dict(stats) if stats is not None else {}
        rig._in_a_reading = True
        try:
            reading.point = real_read(*args, **more)
        finally:
            rig._in_a_reading = False
        after = dict(stats) if stats is not None else {}
        reading.counts = {name: after.get(name, 0) - before.get(name, 0)
                          for name in _COUNTERS}
        return reading.point

    link.set_param = set_param            # type: ignore[method-assign]
    link.get_param = get_param            # type: ignore[method-assign]
    link.get_snapshot = get_snapshot      # type: ignore[method-assign]
    return read


@lru_cache(maxsize=None)
def _scan(name: str, kind: str = POINT, emergency: bool = True,
          stop_at_setpoint: Optional[int] = None) -> Rig:
    rig = Rig(kind=kind, emergency=emergency,
              stop_at_setpoint=stop_at_setpoint)
    tube, pa_w, pg2_w, mode = SCANS[name]
    session = SimulatorSession()
    session.configure(virtual_clock=True, settle_scale=FAST_SETTLE_SCALE)
    session.set_noise(False)
    session.insert(tube, SPECIMEN_NOMINAL)
    link = quick_link(session)
    warm_up(session, UH_V)
    recorded_read = _wire(rig, link)

    def progress(event: Dict) -> None:
        if "event" in event:
            rig.events.append(event)
        else:
            rig.shown.append(event)

    settings = ScanSettings(
        ua=ScanRange(25.0, 300.0, 25.0), calibration=CalibrationData(),
        pa_max_w=pa_w, pa_over_pct=OVER_PCT, pig2_max_w=pg2_w,
        pig2_over_pct=OVER_PCT, refine_enabled=True, uh=UH_V,
        ia_samples=SAMPLES, **_FAST, **mode)
    real_read = runner._read_measurement_point
    runner._read_measurement_point = recorded_read
    try:
        rig.points = runner.run_scan(link, settings, progress=progress,
                                     stop=rig.stop)
    finally:
        runner._read_measurement_point = real_read
    return rig


_CASES = [(name, kind) for name in sorted(SCANS) for kind in KINDS]


@pytest.fixture(params=_CASES, ids=[f"{n} / {k}" for n, k in _CASES])
def stopped_scan(request: pytest.FixtureRequest) -> Rig:
    name, kind = request.param
    return _scan(name, kind)


class TestAnEmergencyStopUnderAReading:

    def test_the_stop_fell_on_a_reading_of_the_kind(
            self, stopped_scan: Rig) -> None:
        hit = stopped_scan.the_reading_stopped()
        assert hit.kind == stopped_scan.kind
        # the reading did come back, mixed: the samples after the switch-
        # off pull its current apart — what the summary was told about
        assert hit.point is not None
        assert sum(hit.counts.values()) > 0

    def test_it_is_not_saved(self, stopped_scan: Rig) -> None:
        hit = stopped_scan.the_reading_stopped()
        assert not any(point is hit.point for point in stopped_scan.points)
        assert stopped_scan.points, "the points before the stop are kept"

    def test_it_is_not_shown(self, stopped_scan: Rig) -> None:
        hit = stopped_scan.the_reading_stopped()
        assert not any(point is hit.point for point in stopped_scan.shown)

    def test_the_summary_counts_only_the_readings_kept(
            self, stopped_scan: Rig) -> None:
        summary = stopped_scan.summary()
        hit = stopped_scan.the_reading_stopped()
        kept = [r for r in stopped_scan.readings if r is not hit]
        for name in _COUNTERS:
            assert summary[name] == sum(r.counts[name] for r in kept), name
        assert summary["total_points"] == len(stopped_scan.points)

    def test_the_heater_is_not_said_to_be_lost(
            self, stopped_scan: Rig) -> None:
        """The switch-off takes the heater down with the anode: a reading
        of it is no heater that went."""
        assert stopped_scan.summary()["ended_by"] is None
        assert not any(e.get("event") == SCAN_EVENT_HEATER_LOST
                       for e in stopped_scan.events)

    def test_nothing_is_sent_after_it(self, stopped_scan: Rig) -> None:
        """No setpoint and no reading after the stop: what the tester gets
        is the switch-off and the samples of the reading under way."""
        assert not any(r.begun_after_stop for r in stopped_scan.readings)
        assert [what for what, _ in stopped_scan.after_stop
                if what != SNAPSHOT] == []
        # the samples after it are those of the reading under way (its
        # re-reads among them), none taken outside a reading
        assert {where for what, where in stopped_scan.after_stop
                if what == SNAPSHOT} == {_IN_A_READING}


@pytest.mark.parametrize("name", sorted(SCANS))
class TestAStopOnASetpoint:
    """The stop is asked for while a supply settles: the settle returns
    and the sweep goes on to its reading — which is not begun."""

    def test_no_reading_is_begun(self, name: str) -> None:
        rig = _scan(name, emergency=False,
                    stop_at_setpoint=_SETPOINTS_BEFORE)
        assert rig.stopped
        assert rig.readings, "the scan had begun"
        assert not any(r.begun_after_stop for r in rig.readings)
        assert rig.after_stop == []


# ── S/R/K: the corners of its zone are read the same way ──

SRK_TUBE = "EL84"
SRK_SCREEN_V = 250.0
SRK_IH_A = 0.76


def _srk_bench() -> LM19Serial:
    session = SimulatorSession()
    session.configure(virtual_clock=True, settle_scale=FAST_SETTLE_SCALE)
    session.set_noise(False)
    session.insert(SRK_TUBE, SPECIMEN_NOMINAL)
    link = quick_link(session)
    warm_up(session, UH_V)
    return link


def _srk_settings(**more: Any) -> SrkSettings:
    base: Dict[str, Any] = dict(
        ua_min=200.0, ua_max=300.0, ug1_min=-8.3, ug1_max=-6.3,
        ug2=SRK_SCREEN_V, samples=SAMPLES, settle_s=0.0,
        settle_per_volt_s=0.0, settle_base_s=0.0,
        calibration=CalibrationData(), is_triode=False, uh=UH_V,
        ih=SRK_IH_A)
    base.update(more)
    return SrkSettings(**base)


@dataclass
class SrkRun:
    readings: List[Tuple[bool, Optional[Dict]]] = field(default_factory=list)
    hit: Optional[Dict] = None
    # (what, name) sent after the stop by anyone but the switch-off
    after_stop: List[Tuple[str, str]] = field(default_factory=list)


def _srk_stopped_at(measure: Callable[..., Any],
                    monkeypatch: pytest.MonkeyPatch, *,
                    reading_no: Optional[int] = None,
                    samples_before: int = 0,
                    setpoint_no: Optional[int] = None) -> Tuple[SrkRun, Any]:
    """Run ``measure(link, stop)`` with the outputs switched off after
    ``samples_before`` samples of the ``reading_no``-th reading, or right
    after the ``setpoint_no``-th setpoint."""
    link = _srk_bench()
    out = SrkRun()
    state = {"stopped": False, "samples": 0, "reading": 0, "zeroing": False,
             "setpoints": 0}
    real_read = srk._read_measurement_point
    real_snapshot, real_set = link.get_snapshot, link.set_param
    real_get = link.get_param

    def switch_off() -> None:
        state["stopped"] = True
        state["zeroing"] = True
        try:
            zero_outputs(link, CUTOFF_BIAS_V, confirm=False)
        finally:
            state["zeroing"] = False

    def note(what: str, name: str) -> None:
        if state["stopped"] and not state["zeroing"]:
            out.after_stop.append((what, name))

    def get_snapshot() -> Any:
        if (state["reading"] == reading_no and not state["stopped"]
                and state["samples"] == samples_before):
            switch_off()
        state["samples"] += 1
        return real_snapshot()

    def set_param(name: str, value: int, delay: Optional[float] = None
                  ) -> None:
        note(SET, name)
        real_set(name, value, delay)
        if not state["zeroing"] and not state["stopped"]:
            state["setpoints"] += 1
            if state["setpoints"] == setpoint_no:
                switch_off()

    def get_param(name: str, real: bool = False) -> int:
        note(GET, name)
        return real_get(name, real)

    def read(*args: Any, **more: Any) -> Dict:
        state["reading"] += 1
        state["samples"] = 0
        begun_after = state["stopped"]
        point = real_read(*args, **more)
        out.readings.append((begun_after, point))
        if state["reading"] == reading_no:
            out.hit = point
        return point

    link.get_snapshot = get_snapshot      # type: ignore[method-assign]
    link.set_param = set_param            # type: ignore[method-assign]
    link.get_param = get_param            # type: ignore[method-assign]
    monkeypatch.setattr(srk, "_read_measurement_point", read)
    result = measure(link, lambda: state["stopped"])
    return out, result


def _measure(link: LM19Serial, stop: Callable[[], bool]) -> Any:
    return srk.measure_srk(link, _srk_settings(), stop=stop)


def _fit(link: LM19Serial, stop: Callable[[], bool]) -> Any:
    return srk.fit_zone_to_limits(link, _srk_settings(pa_limit_w=100.0),
                                  stop=stop)


# The S/R/K corners: the third of four is the one the stop falls on.
_CORNER_STOPPED = 3
# The setpoints of S/R/K: past the anode, screen and grid of its first
# corner.
_SRK_SETPOINTS_BEFORE = 5


class TestS_R_KUnderAnEmergencyStop:

    def test_a_corner_read_under_it_is_not_a_corner(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The third corner of four is read under the switch-off: the
        measurement ends with two corners, no heater lost, no error."""
        out, result = _srk_stopped_at(
            _measure, monkeypatch, reading_no=_CORNER_STOPPED,
            samples_before=SAMPLES_BEFORE_THE_STOP)
        assert out.hit is not None
        _, _, _, points, _ = result
        assert len(points) == _CORNER_STOPPED - 1
        assert not any(point is out.hit for point in points)
        assert not any(begun for begun, _ in out.readings)
        assert out.after_stop == []

    def test_a_reading_of_the_fitting_under_it_ends_the_fitting(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A reading of the walk is one sample: the switch-off comes just
        before it, and the tube it reads is the one switched off — the
        heater down with the rest."""
        out, fit = _srk_stopped_at(_fit, monkeypatch,
                                   reading_no=_CORNER_STOPPED)
        assert out.hit is not None
        assert fit.interrupted
        assert not any(begun for begun, _ in out.readings)
        assert out.after_stop == []

    def test_a_stop_on_a_setpoint_of_a_corner_reads_nothing(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The switch-off comes while a corner settles: its grid, read
        back now, is at the cutoff bias — no drift to tell of, and no
        reading to take."""
        out, result = _srk_stopped_at(_measure, monkeypatch,
                                      setpoint_no=_SRK_SETPOINTS_BEFORE)
        _, _, _, points, _ = result
        assert out.readings, "the measurement had begun"
        assert not any(begun for begun, _ in out.readings)
        assert out.after_stop == []
        assert all(point["ia"] > _CONDUCTING_MA for point in points)

    def test_a_stop_on_a_setpoint_of_the_fitting_reads_nothing(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        out, fit = _srk_stopped_at(_fit, monkeypatch,
                                   setpoint_no=_SRK_SETPOINTS_BEFORE)
        assert fit.interrupted
        assert out.readings, "the fitting had begun"
        assert not any(begun for begun, _ in out.readings)
        assert out.after_stop == []
