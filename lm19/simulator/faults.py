"""Faults the virtual tester can be told to produce.

The application has a whole machinery for things going wrong — a command
retried, a port reopened, the one snapshot retry after a bad checksum, a
heater that has gone, an error register only a power cycle clears, an
outlier re-read. With real hardware that machinery runs on a bad day; here
a bad day is a setting, so those paths can be walked on purpose.

A fault has a budget: ``remaining`` exchanges, or ``UNTIL_CLEARED`` for
"keep doing it". The budget is what tells a recoverable fault from a fatal
one — the application retries a snapshot exactly once, so a single spoiled
checksum must be recovered from and two must not.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

# ── communication faults ─────────────────────────────────────────────────
# What the wire does instead of answering properly. Contract vocabulary:
# the panel, the session and the port compare these strings.
COMM_FAULT_NONE = "none"
COMM_FAULT_SILENCE = "silence"        # no reply at all; the caller times out
COMM_FAULT_TRUNCATE = "truncate"      # the reply loses its terminator
COMM_FAULT_CRC = "crc"                # the snapshot carries a wrong checksum
COMM_FAULT_PORT_ERROR = "port_error"  # the port itself raises, as a pulled cable does
COMM_FAULT_LOST_COMMAND = "lost_command"   # a setpoint that does not arrive, one copy of its two
COMM_FAULTS = frozenset({
    COMM_FAULT_NONE,
    COMM_FAULT_SILENCE,
    COMM_FAULT_TRUNCATE,
    COMM_FAULT_CRC,
    COMM_FAULT_PORT_ERROR,
    COMM_FAULT_LOST_COMMAND,
})

# Where a fault acts, which decides where its budget is spent. A fault that
# spoils an answer is spent when the answer is composed; one that breaks the
# port is spent on the operation that touches it; one that loses a setpoint,
# on the setpoints that arrive.
REPLY_FAULTS = frozenset({
    COMM_FAULT_SILENCE,
    COMM_FAULT_TRUNCATE,
    COMM_FAULT_CRC,
})
PORT_FAULTS = frozenset({COMM_FAULT_PORT_ERROR})
COMMAND_FAULTS = frozenset({COMM_FAULT_LOST_COMMAND})

# A fault that does not run out until it is turned off.
UNTIL_CLEARED = 0

# ── heater ───────────────────────────────────────────────────────────────
# How much of the voltage it is asked for the supply holds. 1.0 is a healthy
# one; at 0.0 there is none, which is what the application calls a lost
# heater. A heater with a broken thread is another thing (``heater_open``):
# its voltage stands, and nothing flows.
HEATER_HEALTHY = 1.0

# ── anode-current outliers ───────────────────────────────────────────────
# A single wild reading every N-th sample, which is what the robust average
# and the outlier re-read exist for. Period 0 means no outliers at all.
OUTLIER_OFF = 0
DEFAULT_OUTLIER_FACTOR = 3.0


@dataclass
class FaultInjection:
    """What the instrument should get wrong, and for how long."""

    comm_fault: str = COMM_FAULT_NONE
    comm_remaining: int = UNTIL_CLEARED
    heater_sag: float = HEATER_HEALTHY
    # the thread of the heater is broken, or its pin does not touch
    heater_open: bool = False
    # a short circuit from the anode to the cathode, in the tube or the socket
    anode_shorted: bool = False
    # where the tube holds its grid whatever it is told: 0.0 is a grid that
    # touches the cathode; ``None`` is one that follows the tester
    grid_held_at_v: Optional[float] = None
    ia_outlier_period: int = OUTLIER_OFF
    ia_outlier_factor: float = DEFAULT_OUTLIER_FACTOR
    _outlier_count: int = field(default=0, repr=False)

    def __post_init__(self) -> None:
        if self.comm_fault not in COMM_FAULTS:
            raise ValueError(f"unknown communication fault: {self.comm_fault!r}")
        if self.comm_remaining < 0:
            raise ValueError(f"comm_remaining must not be negative: "
                             f"{self.comm_remaining}")
        if not 0.0 <= self.heater_sag <= 1.0:
            raise ValueError(f"heater_sag out of range: {self.heater_sag}")
        if self.grid_held_at_v is not None and self.grid_held_at_v > 0.0:
            raise ValueError(f"a bias is not positive: {self.grid_held_at_v}")
        if self.ia_outlier_period < 0:
            raise ValueError(f"ia_outlier_period must not be negative: "
                             f"{self.ia_outlier_period}")
        if self.ia_outlier_factor <= 0.0:
            raise ValueError(f"ia_outlier_factor must be positive: "
                             f"{self.ia_outlier_factor}")

    # ── communication ────────────────────────────────────────────────────

    @property
    def comm_active(self) -> bool:
        return self.comm_fault != COMM_FAULT_NONE

    def take_comm_fault(self) -> str:
        """The fault to apply to this exchange, spending one of its budget.

        Returns :data:`COMM_FAULT_NONE` once the budget is used up, so a
        fault with a budget of one spoils one exchange and lets the retry
        through — which is the difference between a recoverable failure and
        a fatal one.
        """
        if not self.comm_active:
            return COMM_FAULT_NONE
        fault = self.comm_fault
        if self.comm_remaining != UNTIL_CLEARED:
            self.comm_remaining -= 1
            if self.comm_remaining <= 0:
                self.comm_fault = COMM_FAULT_NONE
                self.comm_remaining = UNTIL_CLEARED
        return fault

    # ── readings ─────────────────────────────────────────────────────────

    def next_ia_factor(self) -> float:
        """Multiplier for the next anode-current reading.

        Counted per reading rather than chosen at random so a scenario is
        reproducible: the same sequence of samples gets the same outliers.
        """
        if self.ia_outlier_period == OUTLIER_OFF:
            return 1.0
        self._outlier_count += 1
        if self._outlier_count % self.ia_outlier_period == 0:
            return self.ia_outlier_factor
        return 1.0

    @property
    def heater_is_sagging(self) -> bool:
        return self.heater_sag != HEATER_HEALTHY
