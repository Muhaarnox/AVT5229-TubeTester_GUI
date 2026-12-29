"""The heater warm-up waits on the same clock as everything else.

A Health test on a cold tube starts a preheat first, and the preheat
waits out the tube's warm-up -- two minutes for an output pentode. That
wait used to be ``QThread.msleep``, which is invisible to the simulated
timebase: an automated run of the application paid those two minutes in
real seconds, which is why the scripted run skipped the Health step
altogether.

The wait now goes through the project's cancellable primitive, so it is
both visible to the timebase and interruptible at the chunk rather than
at the second.
"""
from __future__ import annotations

import time
from typing import List

import pytest


from lm19.protocol import encode_ih
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import (
    FAST_SETTLE_SCALE,
    virtual_timebase,
)

pytest.importorskip("PySide6")

# Long enough that a wait on the wall clock could not be mistaken for a
# fast one: an output pentode asks for two minutes.
WARMUP_S = 120
TARGET_UH_V = 6.3
HEATER_A = 0.76
# The whole warm-up must cost less than this on the wall clock. Orders
# of magnitude below WARMUP_S, and far above what the arithmetic needs.
_WALL_BUDGET_S = 10.0
# The simulated clock, on the other hand, must show the full wait.
_MIN_SIMULATED_S = float(WARMUP_S)
# How many times the stop flag may answer "no" before it flips:
# enough for the ramp to get going, few enough that the warm-up
# is cut short rather than merely trimmed.
_STOP_AFTER_CALLS = 3
# Comfortably above the target, so the worker has nothing to ramp.
_HOT_FACTOR = 1.5


class _FakeClient:
    """Just enough instrument for the ramp: it answers and remembers."""

    def __init__(self) -> None:
        self.writes: List[tuple] = []

    def set_param(self, name: str, value: int) -> None:
        self.writes.append((name, value))

    def get_param(self, name: str, real: bool = False) -> int:
        told = dict(self.writes)
        # (a heater on the terminals draws its current)
        return encode_ih(HEATER_A) if name == "Ih" and told.get("Uh") else told.get(name, 0)

    def ask_setpoint(self, name: str) -> int:
        return dict(self.writes).get(name, 0)       # (no error among them)

    def is_open(self) -> bool:
        return True


class _HotClient(_FakeClient):
    """An instrument whose heater already sits above the target.

    The worker then has nothing to ramp and goes straight to the
    warm-up countdown.
    """

    def get_param(self, name: str, real: bool = False) -> int:
        from lm19.protocol import encode_uh

        return encode_uh(TARGET_UH_V * _HOT_FACTOR)


def _worker(client, warmup_s: int = WARMUP_S):
    from app.workers import PreheatWorker

    return PreheatWorker(client, target_uh=TARGET_UH_V, target_ih=0.0,
                         warmup_s=warmup_s, calibration=None)


class TestTheWarmUpRidesTheSimulatedClock:
    def test_it_costs_no_wall_time_and_still_waits(self, qapp):
        own = SimulatorSession()
        client = _FakeClient()
        worker = _worker(client)

        with virtual_timebase(own, settle_scale=FAST_SETTLE_SCALE) as clock:
            started = time.perf_counter()
            worker._execute()
            wall = time.perf_counter() - started
            simulated = clock.now

        assert wall < _WALL_BUDGET_S, wall
        assert simulated >= _MIN_SIMULATED_S, simulated

    def test_the_heater_was_actually_commanded(self, qapp):
        """Discriminates a wait that returns without doing the work."""
        own = SimulatorSession()
        client = _FakeClient()
        worker = _worker(client)
        with virtual_timebase(own, settle_scale=FAST_SETTLE_SCALE):
            worker._execute()
        assert client.writes, "the ramp commanded nothing"
        # the channel it is not heated by is taken off first, once
        assert client.writes[0] == ("Ih", 0), client.writes
        ramp = client.writes[1:]
        assert all(name == "Uh" for name, _ in ramp), client.writes
        assert ramp[-1][1] > ramp[0][1], client.writes


class TestItStopsWhenAsked:
    def test_the_stop_flag_is_readable_as_a_callback(self, qapp):
        """The waits take a callable; the flag must be one."""
        worker = _worker(_FakeClient())
        assert worker._stopped() is False
        worker.stop()
        assert worker._stopped() is True

    def test_a_stop_raised_mid_wait_is_noticed_inside_it(self, qapp):
        """Discriminates a wait handed no stop callback at all.

        The flag goes up while the warm-up is already waiting, not
        before it: a loop that only checks between waits would still
        sit out the whole second, and a wait given ``None`` would sit
        out every one of them.
        """
        own = SimulatorSession()
        # Already hot: the ramp is skipped, so the ONLY wait left is the
        # warm-up countdown and the only thing that can ask is that wait.
        # With the ramp in play its own wait would answer first and the
        # pin would pass even with the countdown asking nobody.
        worker = _worker(_HotClient())
        calls = {"n": 0}

        def flips_once() -> bool:
            calls["n"] += 1
            return calls["n"] > _STOP_AFTER_CALLS

        worker._stopped = flips_once
        with virtual_timebase(own, settle_scale=FAST_SETTLE_SCALE) as clock:
            worker._execute()
            simulated = clock.now

        assert calls["n"] > _STOP_AFTER_CALLS, "the wait never asked"
        assert simulated < _MIN_SIMULATED_S, simulated
