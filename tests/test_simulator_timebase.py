"""One timebase for the instrument and for the application's own waits.

The claim being pinned is specific: a scan with the application's *real*
settle times costs no wall time, collects the same points, and still runs
every settle and verify iteration. A simulator whose clock only applied to
the instrument would leave the minutes where they were.
"""
from __future__ import annotations

import time

import pytest

from lm19.calibration import CalibrationData
from lm19.constants import SIMULATED_PORT
from lm19.protocol import LM19Serial
from lm19.scan.runner import run_scan
from lm19.scan.settings import ScanRange, ScanSettings
from lm19.simulator.protocol_sim import VirtualClock
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import FAST_SETTLE_SCALE, MAX_SINGLE_WAIT_S, virtual_timebase
from lm19.simulator.tube import SPECIMEN_NOMINAL

PENTODE = "EL84"

# Settle times are left alone on purpose: that is the point of the pin.
REAL_SETTLE = dict(
    ua_settle_base_s=0.4, ua_settle_per_volt_s=0.0025,
    ug1_settle_base_s=0.7, ug2_settle_base_s=0.45,
    ia_samples=3,
)

# A scan this size takes half a minute of instrument time; anything near it
# on the wall clock would mean the waits were real.
WALL_BUDGET_S = 5.0
EXPECTED_SIMULATED_S = 10.0


def _settings(**kwargs):
    base = dict(
        ua=ScanRange(start=150.0, stop=250.0, step=50.0),
        ug1=ScanRange(start=-10.0, stop=-8.0, step=2.0),
        ug2=ScanRange(start=250.0, stop=250.0, step=1.0),
        uh=6.3, ih=0.76, calibration=CalibrationData(), is_triode=False,
    )
    base.update(REAL_SETTLE)
    base.update(kwargs)
    return ScanSettings(**base)


def _scan(session):
    link = LM19Serial(SIMULATED_PORT)
    link.ser = session.open_port()
    return run_scan(link, _settings())


class TestAScanWithRealSettleTimes:
    def test_it_costs_simulated_time_not_wall_time(self):
        own = SimulatorSession()
        own.insert(PENTODE, SPECIMEN_NOMINAL)
        with virtual_timebase(own) as clock:
            started = time.perf_counter()
            points = _scan(own)
            wall = time.perf_counter() - started

        assert points, "no points collected"
        assert clock.now > EXPECTED_SIMULATED_S, (
            f"the instrument should have spent real settle time: {clock.now}")
        assert wall < WALL_BUDGET_S, f"the waits were not virtual: {wall} s"

    def test_the_settle_logic_still_runs(self, caplog):
        """Nothing is skipped: a grid that does not come to its bias is sent
        there again, as often as the settings say, is waited for every time by
        the clock of the instrument, and is complained of."""
        from lm19.simulator.faults import FaultInjection

        own = SimulatorSession()
        own.insert(PENTODE, SPECIMEN_NOMINAL)
        own.set_faults(FaultInjection(grid_held_at_v=-9.0))
        settings = _settings(ug1_retries=3)
        sent = []
        with virtual_timebase(own) as clock:
            link = LM19Serial(SIMULATED_PORT)
            link.ser = own.open_port()
            tell = link.set_param

            def told(name, value, delay=None):
                if name == "Ug1":
                    sent.append((value, clock.now))
                tell(name, value, delay)

            link.set_param = told
            with caplog.at_level("WARNING"):
                run_scan(link, settings)

        # the level starts at the bias of its first curve, which is commanded
        # once more on the way into it; then the second one
        moves = [sent[first:first + 3] for first in range(0, len(sent), 3)]
        assert [{bias for bias, _at in move} for move in moves] == [{1000}, {1000}, {800}]
        waited = [again - before for move in moves
                  for (_, before), (_, again) in zip(move, move[1:])]
        assert min(waited) >= settings.ug1_settle_base_s
        assert caplog.text.count("Ug1 failed to settle after 3 retries") == len(moves)

    # it waits by the wall clock: that is what it compares with
    @pytest.mark.timeout(30)
    def test_the_points_are_the_same_as_on_the_wall_clock(self):
        """A faster clock must not be a different experiment."""
        settings = _settings(ua_settle_base_s=0.0, ua_settle_per_volt_s=0.0,
                             ug1_settle_base_s=0.0, ug2_settle_base_s=0.0,
                             ia_samples=1)

        def run(timebase: bool):
            own = SimulatorSession()
            own.insert(PENTODE, SPECIMEN_NOMINAL)
            own.set_noise(False)
            if timebase:
                with virtual_timebase(own, settle_scale=FAST_SETTLE_SCALE):
                    link = LM19Serial(SIMULATED_PORT)
                    link.ser = own.open_port()
                    return run_scan(link, settings)
            own.configure(settle_scale=FAST_SETTLE_SCALE)
            link = LM19Serial(SIMULATED_PORT)
            link.ser = own.open_port()
            return run_scan(link, settings)

        virtual = run(True)
        wall = run(False)
        assert len(virtual) == len(wall)
        for a, b in zip(virtual, wall):
            assert a["ua"] == pytest.approx(b["ua"], abs=1.0)
            assert a["ia"] == pytest.approx(b["ia"], rel=0.05)


class TestTheTimebaseItself:
    def test_a_wait_advances_the_clock_instead_of_spending_a_second(self):
        own = SimulatorSession()
        with virtual_timebase(own) as clock:
            started = time.perf_counter()
            time.sleep(30.0)
            assert clock.now >= 30.0
            assert time.perf_counter() - started < 1.0

    def test_the_deadline_clock_follows_the_same_timebase(self):
        """Without this a loop with a deadline and instant sleeps never ends."""
        own = SimulatorSession()
        with virtual_timebase(own) as clock:
            start = time.monotonic()
            time.sleep(5.0)
            assert time.monotonic() - start == pytest.approx(5.0, abs=1e-6)
            assert clock.now == pytest.approx(time.monotonic(), abs=1e-6)

    def test_reading_the_deadline_clock_does_not_move_it(self):
        clock = VirtualClock(step_s=0.0)
        first = clock.now
        for _ in range(100):
            clock.now
        assert clock.now == first

    def test_the_real_functions_come_back_afterwards(self):
        own = SimulatorSession()
        real_sleep, real_monotonic = time.sleep, time.monotonic
        with virtual_timebase(own):
            assert time.sleep is not real_sleep
        assert time.sleep is real_sleep
        assert time.monotonic is real_monotonic

    def test_they_come_back_even_after_a_failure(self):
        own = SimulatorSession()
        real_sleep = time.sleep
        with pytest.raises(RuntimeError):
            with virtual_timebase(own):
                raise RuntimeError("scenario blew up")
        assert time.sleep is real_sleep

    def test_the_wall_clock_date_stays_real(self):
        """A measurement saved during a run must not be stamped 1970."""
        own = SimulatorSession()
        with virtual_timebase(own):
            assert time.time() > 1_700_000_000.0

    def test_an_endless_wait_is_clamped_and_logged(self, caplog):
        own = SimulatorSession()
        with virtual_timebase(own) as clock:
            with caplog.at_level("WARNING"):
                time.sleep(MAX_SINGLE_WAIT_S * 10)
        assert clock.now <= MAX_SINGLE_WAIT_S
        assert any("clamped" in record.getMessage()
                   for record in caplog.records), caplog.text

    def test_a_silent_port_still_times_the_reader_out(self):
        """A fruitless poll costs simulated time, or the loop never expires."""
        from lm19.simulator.faults import (
            COMM_FAULT_SILENCE,
            UNTIL_CLEARED,
            FaultInjection,
        )

        own = SimulatorSession()
        own.insert(PENTODE, SPECIMEN_NOMINAL)
        own.set_faults(FaultInjection(comm_fault=COMM_FAULT_SILENCE,
                                      comm_remaining=UNTIL_CLEARED))
        with virtual_timebase(own) as clock:
            link = LM19Serial(SIMULATED_PORT)
            link.ser = own.open_port()
            started = time.perf_counter()
            with pytest.raises(ValueError):
                link.get_snapshot()
            wall = time.perf_counter() - started
        assert clock.now > 0.0, "simulated time did not move while polling"
        assert wall < WALL_BUDGET_S
