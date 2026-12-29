"""The order in which the electrode supplies are moved between two points.

On its way from one operating point to another the tube passes through
states that nothing reads, so nothing can stop it there. The order below
keeps every one of them no harder on the tube than the point it left or
the point it is going to: whatever lowers the currents is done first,
whatever raises them last.

* The control grid is closed first and opened last.
* The screen comes down before the anode moves and goes up after it: a
  screen standing above its anode collects the cathode current the anode
  is not taking, and it is the electrode with the least power to spare.

Why this is enough: the cathode current rises with the grid and with the
screen, and a higher anode takes a larger share of it from the screen.
With the grid and the screen at the lower of their two values, the state
before the anode moves is below the starting point in both dissipations,
and the state after it is below the destination.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional


@dataclass(frozen=True)
class Outputs:
    """Where the three supplies stand, in volts (the grid is negative)."""
    ua: float
    ug1: float
    ug2: float


def screen_behind(ua: float, offset: float) -> float:
    """The voltage of a screen that follows the anode with an offset. Its
    supply goes no lower than zero."""
    return max(0.0, ua + offset)


def move_outputs(
    now: Outputs,
    *,
    settle_ua: Callable[[float], float],
    settle_ug1: Callable[[float], float],
    settle_ug2: Callable[[float], float],
    ua: Optional[float] = None,
    ug1: Optional[float] = None,
    ug2: Optional[float] = None,
) -> None:
    """Take the supplies from ``now`` to the given targets in the safe order.

    A target left as ``None`` is not commanded at all. Every target that
    is given is commanded exactly once, also when the supply already
    stands there — the settle is what verifies it.
    """
    grid_closes = ug1 is not None and ug1 < now.ug1
    screen_falls = ug2 is not None and ug2 < now.ug2
    if grid_closes:
        settle_ug1(ug1)
    if screen_falls:
        settle_ug2(ug2)
    if ua is not None:
        settle_ua(ua)
    if ug2 is not None and not screen_falls:
        settle_ug2(ug2)
    if ug1 is not None and not grid_closes:
        settle_ug1(ug1)
