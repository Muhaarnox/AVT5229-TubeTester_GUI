"""The warm-up of the tube on the heater, by what has been read of the heater.

A tube that is still cold reads as a worn one, and nobody takes that for an
error. The level of the heater does not tell: an EL84 stopped at 5.2 V of 6.3,
or 3 s into its two minutes, was measured as a tired tube. So every look at the
heater is kept, and what is asked of them is for how long a tube has yet to
stand on it.
"""
from __future__ import annotations

import math
import time
from collections import deque
from typing import Deque, NamedTuple, Optional, Tuple

from lm19.constants import HEATER_NEAR_ZERO_A

# ── module local constants ──
# A heater read at this share of the voltage (or current) meant for it
# stands there: the rest is the step of the reading and of the regulator.
_AT_ITS_LEVEL = 0.9
# A heater that reads less than its level for no longer than this has not let
# its tube cool: a cathode follows in ten seconds and more.
_DIP_S = 5.0
# ... and one that a Health test gives back at its end, without waiting for it,
# is so long on its way at the most: the supply goes up by 0.65 V a second.
_COMES_BACK_S = 30.0
# A heater that stands on its voltage and draws nothing has no tube on it, when
# so many looks on end say so: one may be an answer that has lost a digit.
_LOOKS_WITHOUT_A_TUBE = 2


class HeaterLevel(NamedTuple):
    """What a heater is meant to stand at: a voltage, V, or a current, A."""

    by_voltage: bool
    value: float


class _Look(NamedTuple):
    """What the heater read (V, A), when, and whether a Health test drove it."""

    at: float                       # ``time.monotonic``
    uh: float
    ih: float
    of_health: bool


class WarmUp:
    """Counts the warm-up of whatever tube stands on the heater."""

    def __init__(self, longest_s: float) -> None:
        """``longest_s`` — the longest warm-up there is: what was read before
        that is of no use to anybody."""
        self._longest_s = longest_s
        # ``time.monotonic`` to which a preheat counts, for whoever shows that;
        # ``inf`` — it has not begun to, or the heater is off
        self.warm_from_s = 0.0
        # Of a heater found on when the tester was connected nobody knows for
        # how long it has stood, nor whether the same tube is still on it: when
        # it was first looked at; ``inf`` - not yet, ``None`` - it is known
        self._found_on_s: Optional[float] = math.inf
        # what every look at it has read since it was last off, that look first.
        # No level and no time stand here: they are those of the tube asked
        # about. (There are two places to choose one in, the next one is chosen
        # while this one warms up, and the right type after a wrong one: by a
        # time reckoned at the look, that of the tube before.) Nothing known of
        # it: warm
        self._looks: Deque[_Look] = deque()
        self._drew_nothing = 0          # so many looks on end
        # what a preheat has read at its last look, V and A
        self._told: Tuple[float, float] = (0.0, 0.0)

    def nobody_knows(self) -> None:
        """A tester has been connected: whether it is still the same tube on its
        heater, and since when that is on, nobody has seen. (What was known
        before of a tube that is not warm yet is known still.)"""
        self._found_on_s = math.inf
        self._told = (0.0, 0.0)

    def starts_from_cold(self) -> None:
        """The heater is off, or a preheat brings it up (and counts itself)."""
        self.warm_from_s, self._found_on_s = math.inf, None
        self._told = (0.0, 0.0)
        self._looks.clear()
        self._looks.append(_Look(time.monotonic(), uh=0.0, ih=0.0, of_health=False))

    def has_stood(self, uh: float, ih: float, seconds: float, *, left_s: float = 0.0) -> None:
        """What a preheat says, which looks at the heater itself: by its count
        the tube has stood for so long at what that reads now, and it has
        ``left_s`` to go. Kept as looks like any other: a heater left on when it
        is stopped goes on warming the tube, and one whose type is put right
        after it, or whose time is set longer, has the rest of that before it."""
        now = time.monotonic()
        self.warm_from_s, self._found_on_s = now + left_s, None
        # (the higher of two looks on end: one may be an answer that has lost a digit)
        came_up = _Look(now - seconds, max(uh, self._told[0]), max(ih, self._told[1]), of_health=False)
        self._told = (uh, ih)
        self._looks.clear()
        self._looks.extend((came_up._replace(uh=0.0, ih=0.0), came_up))

    @property
    def was_found_on(self) -> bool:
        """Whether the heater was on already as the tester was connected, and
        nobody has said since what the tube on it is worth."""
        return self._found_on_s is not None and math.isfinite(self._found_on_s)

    @property
    def is_not_looked_at(self) -> bool:
        """... whether it is, nobody has looked yet."""
        return self._found_on_s == math.inf

    def is_said_to_have_stood(self, seconds: float) -> None:
        """The user knows of a tube on a heater found on: for how long it has
        stood at what that read last."""
        reads = self._looks[-1]
        self.has_stood(reads.uh, reads.ih, seconds)

    def left_s(self) -> Optional[float]:
        """How long that count has yet to go; None - it has not begun, the
        heater is off or on its way up."""
        left = self.warm_from_s - time.monotonic()
        return left if math.isfinite(left) else None

    def look(self, uh: float, ih: float, *, of_health: bool) -> None:
        """A reading of a heater that is on. A tube put into the place of
        another under it has its whole warm-up before it, as after a heater that
        was off: that stood at its 6.3 V all the while, and the new tube was
        measured cold."""
        self._drew_nothing = self._drew_nothing + 1 if ih < HEATER_NEAR_ZERO_A else 0
        if self._drew_nothing:
            if self._drew_nothing >= _LOOKS_WITHOUT_A_TUBE:
                self.starts_from_cold()
            return
        now = time.monotonic()
        if self._found_on_s == math.inf:
            self._found_on_s = now
        self._looks.append(_Look(now, uh, ih, of_health))
        # (by the second of them: that the heater was off holds until then)
        while now - self._looks[1 if len(self._looks) > 1 else 0].at > self._longest_s:
            self._looks.popleft()

    def yet_to_stand_s(self, level: HeaterLevel, whole_s: float) -> float:
        """For how long a tube that is to stand at ``level`` has yet to stand
        there, or above it, until it is warm: after a warm-up broken off by a
        stop that keeps the heater, on a heater brought up by a scan or by hand,
        or given back. For as long as it stood lower, and no longer than
        ``whole_s``, its warm-up from cold: an EL84 left at 1 V for a while, its
        field back at 6.3, was measured without a question. One found low has
        stood so for nobody knows how long. What a Health test lowers itself, in
        its emission step, it gives back, and that is none of it."""
        if not self._looks:
            return 0.0
        by_voltage, enough = level.by_voltage, _AT_ITS_LEVEL * level.value
        yet, there_at = 0.0, -math.inf              # (when it stood there last)
        is_low = lowered_by_health = False

        def cooled(now: float) -> float:
            low_s = now - there_at
            of_a_moment = _COMES_BACK_S if lowered_by_health else _DIP_S
            return yet if low_s <= of_a_moment else min(whole_s, yet + low_s)

        # (since the last look it stands where that one found it)
        now = time.monotonic()
        for look in (*self._looks, self._looks[-1]._replace(at=now)):
            is_there = (look.uh if by_voltage else look.ih) >= enough > 0.0
            if not is_there and (is_low or there_at == -math.inf or not look.of_health):
                is_low = True
                continue
            if is_low:
                yet = cooled(look.at)
            elif there_at > -math.inf:
                yet = max(0.0, yet - (look.at - there_at))
            there_at, is_low, lowered_by_health = look.at, False, not is_there
        return cooled(now) if is_low else yet

    def yet_to_be_sure_s(self, level: HeaterLevel, whole_s: float) -> float:
        """... for a run that waits by itself and asks nobody: a tube on a
        heater found on has the whole warm-up before it, from the first look
        on. (It may have been put in while the tester was not connected.)"""
        known = self.yet_to_stand_s(level, whole_s)
        if self._found_on_s is None:
            return known
        return max(known, min(whole_s, self._found_on_s + whole_s - time.monotonic()))
