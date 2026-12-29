"""One timebase for the instrument and for the application's own waits.

The simulated instrument can be driven by a clock the caller advances, but
that alone does not make a run fast: the application waits real seconds of
its own — settle times, retry delays, stabilisation polls — and those are
where a scan spends its minutes. A run is only as fast as its slowest
clock.

This module puts both on the same timebase. Inside :func:`virtual_timebase`
every wait the application performs advances the simulated clock instead of
costing a second, and the instrument advances by exactly as much as the
application thinks it waited. Nothing is skipped: the settle loop still
loops, the verify still verifies, a retry still retries — a scan that would
take twenty minutes on the bench finishes in milliseconds and exercises the
same code.

Two things are deliberately not virtual:

* ``time.time`` keeps the wall clock, so a measurement saved during a run
  carries a real timestamp rather than 1970;
* a deadline loop that never sleeps and never reads the port would spin,
  so the simulated port charges a byte time for a fruitless poll and such
  loops still expire.

**For automated runs only.** It replaces functions in the ``time`` module
for the whole process, which is intolerable while a human is clicking
around a live window — the panel's own timing controls are the ones meant
for that.
"""
from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from typing import Iterator, Optional

from lm19.simulator.protocol_sim import VirtualClock
from lm19.simulator.session import SimulatorSession
from lm19.simulator.session import session as default_session

log = logging.getLogger(__name__)

# The port's clock must not run on its own here: simulated time comes from
# the waits the application performs, so the only thing that moves it is a
# sleep (and the byte time of a fruitless poll).
_NO_SELF_ADVANCE_S = 0.0

# A single wait longer than this is almost certainly a loop that will not
# end, rather than a setpoint settling; it is clamped and logged so a
# scenario fails visibly instead of hanging.
MAX_SINGLE_WAIT_S = 600.0

# The scale a scenario uses when it is NOT studying the settle arithmetic
# (see the note on ``settle_scale`` below): the instrument lives a hundred
# times faster, so a scenario about something else -- a fault, a plot, a
# report -- does not spend simulated minutes getting to its setpoints. One
# value, one name: the same quantity is also taken by ``VirtualDevice`` and
# ``SimulatorSession.configure``.
FAST_SETTLE_SCALE = 0.01


@contextmanager
def virtual_timebase(sim_session: Optional[SimulatorSession] = None, *,
                     settle_scale: float = 1.0
                     ) -> Iterator[VirtualClock]:
    """Run the block with the application's waits on simulated time.

    ``settle_scale`` is left at one on purpose: the instrument should take
    the time it really takes, so that the application's settle arithmetic is
    what gets tested. Shrink it only to study something else.
    """
    target = sim_session if sim_session is not None else default_session
    clock = VirtualClock(step_s=_NO_SELF_ADVANCE_S)
    target.configure(clock=clock, settle_scale=settle_scale)

    real_sleep = time.sleep
    real_monotonic = time.monotonic

    def virtual_sleep(seconds: float) -> None:
        if seconds is None or seconds <= 0.0:
            return
        if seconds > MAX_SINGLE_WAIT_S:
            log.warning("simulator timebase: a single wait of %.0f s was "
                        "clamped to %.0f s", seconds, MAX_SINGLE_WAIT_S)
            seconds = MAX_SINGLE_WAIT_S
        clock.advance(seconds)

    time.sleep = virtual_sleep                     # noqa: F811 - deliberate
    time.monotonic = lambda: clock.now             # noqa: E731 - deliberate
    try:
        yield clock
    finally:
        time.sleep = real_sleep
        time.monotonic = real_monotonic
