"""Device-protection / scan flow-control exception types.

Lives under ``lm19/scan/`` for historical reasons (scan was the first
consumer), but is shared with ``lm19/health.py``:

- ``_SkipPoint`` / ``_BreakSweep`` are private flow-control signals raised
  inside settle wrappers / read paths.  They are caught by the sweep
  functions and never propagate to ``run_scan`` callers.
- ``ProtectionError``, ``OutputNotThereError``, ``HeaterNotHeldError`` and
  ``GridNotHeldError`` are public; UI presents them to the user on scan abort.
- ``HealthProtectionError`` ends ``run_health_test`` when Pa/Pg2 exceed the
  safety limit on the way to one of its working points. Carries a
  structured ``HealthProtectionPayload`` for the UI dialog.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

# Whose limit a Health test tripped at: the dissipation of the anode or of
# the screen grid.
PROTECTION_OF_THE_ANODE = "pa"
PROTECTION_OF_THE_SCREEN = "pg2"
PROTECTION_KINDS = frozenset({PROTECTION_OF_THE_ANODE, PROTECTION_OF_THE_SCREEN})


class _SkipPoint(Exception):
    """Raised by the wrapper of a reading or of an output that has not come
    through, tried again, or was cut short by a stop.

    Internal flow-control: caught by the sweep loop, never propagates
    outside ``run_scan``. Effect: the point is left out, and the loop finds
    the stop.
    """


class _BreakSweep(Exception):
    """The curve under way is over: the protection of the instrument tripped,
    or the instrument stopped answering, and the outputs are off. Raised by a
    reading and by an output that settles alike; ``status`` — what the curve
    is called in the summary (a ``CURVE_STATUS_*``).

    Internal flow-control: caught by the sweep loop, never propagates
    outside ``run_scan``. Effect: the Ug1 iteration continues with the next
    value.
    """

    def __init__(self, status: str) -> None:
        super().__init__(status)
        self.status = status


class ProtectionError(RuntimeError):
    """Device protection triggered (overcurrent/overheat zeroed setpoints).

    ``er`` is the error register of the tester; 0 where no error stands with
    it (an overheat goes by itself, and somebody may have turned the knob
    already).

    Public — propagates to UI on scan abort.
    """

    def __init__(self, message: str, er: int = 0) -> None:
        super().__init__(message)
        self.er = er


class OutputNotThereError(RuntimeError):
    """An output did not come where it was told, or has left it: *name* (as
    the tester calls it) was told *told* volts and reads *reads*. For a run
    that is of no use without it: S/R/K, the working point of a Health test.

    Public - propagates to UI: the run ends with it.
    """

    def __init__(self, name: str, told: float, reads: float) -> None:
        super().__init__(f"{name} does not stand where it was told: target={told:.2f}, "
                         f"actual={reads:.2f}")
        self.name, self.told, self.reads = name, told, reads


class HeaterNotHeldError(RuntimeError):
    """The heater stands off where it was when the tube was measured on it
    last: told *told* V or A, it reads *reads*. What comes after is of a tube
    that cools down, and reads as one whose cathode is worn. *no_current*: its
    voltage stands on it, and it draws nothing.

    Public - propagates to UI: a Health test and S/R/K end with it and save
    nothing, a scan keeps the curves it had.
    """

    def __init__(self, told: float, reads: float, by_voltage: bool,
                 no_current: bool = False) -> None:
        unit = "V" if by_voltage else "A"
        super().__init__(f"the heater does not hold: told {told:.2f} {unit}, "
                         f"it reads {reads:.2f} {unit}"
                         f"{' and draws nothing' if no_current else ''}")
        self.told, self.reads, self.by_voltage = told, reads, by_voltage
        self.no_current = no_current


class LinkSilentError(TimeoutError):
    """The tester has not answered for a while as the tube warmed up:
    ``left_s`` of its warm-up were to come.

    A failure of the port like any other (``PORT_ERRORS``): a scan asks about
    it, and goes on with what is left.
    """

    def __init__(self, silent_s: float, left_s: float) -> None:
        super().__init__(f"no answer for {silent_s:.0f} s")
        self.left_s = left_s


class GridNotHeldError(Exception):
    """The grid stands open where it was told to close: *reads* volts of the
    *told* ones. Inside the tube it is shorted to the cathode, or its contact
    is wired wrong; the instrument raises no fault of its own.

    No ``RuntimeError``: those are taken for a failure of the link, tried
    again, and can be skipped - over an open grid nothing may go on.

    Public - propagates to UI: a scan, S/R/K and a Health test end with it.
    """

    def __init__(self, told: float, reads: float) -> None:
        super().__init__(f"the grid does not hold its bias: told {told:.1f} V, it reads {reads:.1f} V")
        self.told, self.reads = told, reads


@dataclass
class HealthProtectionPayload:
    """Structured diagnostics for ``HealthProtectionError``.

    Carries everything the UI dialog needs to explain to the user what
    tripped and why: the signal of the worker carries it there without the
    exception.
    """
    kind: str  # one of PROTECTION_KINDS
    ua: float
    ug1: float
    ug2: float
    ia_ma: float
    ig2_ma: float
    measured_w: float
    limit_w: float
    datasheet_max_w: Optional[float]
    safety_pct: float
    step_idx: int
    total_steps: int
    start_ug1: float
    target_ug1: float
    tube_type: str
    lamp_id: str
    topology: str
    ug2_mode: str
    # True when the post-trip Ug1 safe-lock restore FAILED — the tube may
    # not be cut off; the UI dialog must show this prominently.
    ug1_restore_failed: bool = False
    # how long the tube had been held at its operating point, s; None - it
    # was still on its way there
    held_s: Optional[float] = None


class HealthProtectionError(RuntimeError):
    """Pa/Pg2 safety limit exceeded on the way to a working point.

    Raised by a Health test after a step of its grid - the approach to the
    working point, the search of the servo for the reference current - when
    the measured anode or screen dissipation crosses the configured
    safety threshold. The UI catches this via a dedicated worker signal
    and opens the dialog of ``app/health_protection_dialog.py`` with the full
    diagnostics in ``payload``.
    """

    def __init__(self, message: str, payload: HealthProtectionPayload) -> None:
        super().__init__(message)
        self.payload = payload
