"""The tube held at its operating point before a Health test reads it, and by
how much its current goes on changing within the test.

A tube that has just been brought to its point is warm by its heater alone. Its
own power warms it on, and for some minutes its current goes with that. Of eight
tubes held on the tester (seven EL84 and an ECC82, bench records
``tube_warmup_*``) the current read at once stood up to 5 % off the one it came
to; after three minutes none was off by more than 1 %. The small tube went as
far as the power ones, so all are held alike.

A tube that stands well over its rating is read there, as before there was a
hold, but it is not kept: what it bears for the seconds of a reading it does not
bear for minutes, its screen least of all.

A current that has changed much from the first reading of the point to the last
says that the figures of the test are of no settled tube: it had not warmed up,
its cathode was waking after years on a shelf, a contact was going. It says
nothing of wear.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, NamedTuple, Optional, Tuple

from .calibration import CHANNEL_IH, CHANNEL_UH
from .constants import EPS, EPS_COARSE, MW_PER_W, PERCENT
from .health_events import (
    HEALTH_EVENT_OP_HOLD,
    STEP_BIAS_SERVO_OP,
    STEP_EMISSION_100,
    STEP_OP,
    STEP_OP_END,
)
from .protocol import PARAM_UA, PARAM_UG2, WIRE_STEP
from .scan.exceptions import PROTECTION_OF_THE_ANODE, HealthProtectionError
from .scan.io import _interruptible_sleep
from .scan.protection import heater_reads_off

if TYPE_CHECKING:
    from .config import LampConfig
    from .health_tester import HealthRun

log = logging.getLogger(__name__)

# The key of a record under which the hold of its test stands, the one of its
# conditions and of its plan that says how long it was to be, s, and the one of
# its plan that says up to what share of its anode rating the tube is kept so, %.
HOLD_KEY = "op_hold"
HOLD_S_KEY = "hold_s"
HOLD_PA_PCT_KEY = "hold_pa_pct"

# ── module local constants ──
# The tube is read so often while it stands, and its current kept in the record
# as the mean of so many seconds.
_READ_EVERY_S = 1.0
_KEPT_EVERY_S = 10.0
# Two tests were held alike where their seconds are no farther apart than this
# share of the longer: a tube goes the fastest at first, by three per cent and
# more in half a minute, and after two minutes by less than one in as long.
_HELD_ALIKE_SHARE = 0.2
# The grid of a tester comes back to a bias within so much, V - after the walk of
# the servo always from below. For the rest of the way the S of the tube allows.
_BACK_WITHIN_V = 0.1


def hold_at_the_point(run: HealthRun, seconds: float, pa_pct: float) -> Dict[str, Any]:
    """Keep the tube for so many seconds at the point it was brought to, its
    powers, its grid and its heater looked at with every reading - and no longer
    than its anode stays under *pa_pct* per cent of its rating, and its screen
    under what the configuration lets it. Returned is what the record keeps: how
    long it stood, how its current went, and what cut the hold short."""
    began, went, limits_w = time.monotonic(), [], run.held_under_w(pa_pct)
    while True:
        run.end_if_stopped()
        point = run.read_on_the_way()
        since = time.monotonic() - began
        try:
            run.end_over_a_power(point, step_idx=1, total_steps=1, start_ug1=run.stands.told_ug1,
                                 target_ug1=run.stands.told_ug1, held_s=since)
        except HealthProtectionError as trip:
            run.lock_the_grid_after(trip)
            raise
        went.append((since, float(point["ia"])))
        run.tell({"event": HEALTH_EVENT_OP_HOLD, "elapsed_s": since, "total_s": seconds, "point": point,
                  "changed_pct": _changed_pct(went[0][1], went[-1][1])})
        over = run.over_its_power(point, limits_w)
        if over is not None:            # (one wild reading is none)
            point = run.read(1)
            over = run.over_its_power(point, limits_w)
        if over is not None or since >= seconds - EPS_COARSE:
            return {"asked_s": float(seconds), "held_s": round(since, 1), "ia_ma": _by_the_seconds(went),
                    "cut": None if over is None else _what_cut_it(over, point, limits_w[over], run.lamp)}
        _interruptible_sleep(min(_READ_EVERY_S, seconds - since), run.stop)


def _what_cut_it(whose: str, point: Mapping, limit_w: float, lamp: LampConfig) -> Dict[str, Any]:
    """The power a tube was not kept at, the one it would have been kept under,
    and its rating, W."""
    of_the_anode = whose == PROTECTION_OF_THE_ANODE
    volts, current = ("ua", "ia") if of_the_anode else ("ug2", "ig2")
    power_w, rating_w = float(point[volts]) * float(point[current]) / MW_PER_W, lamp.pa_max if of_the_anode else lamp.pig2_max
    log.warning("Health: the hold is cut short - %s stands at %.2f W, over the %.2f W a tube is held under (rated at %.2f W)",
                whose, power_w, limit_w, rating_w)
    return {"kind": whose, "power_w": round(power_w, 3), "limit_w": round(limit_w, 3), "rating_w": rating_w}


def stood_for(asked_s: float, held: Optional[Mapping]) -> float:
    """How long a tube that was to be held for so long, s, did stand there, by
    what its hold came to: as long, unless that was cut short."""
    return float(held["held_s"]) if held and held.get("cut") else asked_s


def _changed_pct(was: float, now: float) -> float:
    return PERCENT * (now / was - 1.0) if was > EPS else 0.0


def _by_the_seconds(went: List[Tuple[float, float]]) -> List[List[float]]:
    """The current of a hold, [from which second, mA]: a mean for every
    ``_KEPT_EVERY_S`` of it."""
    of_a_part: Dict[int, List[float]] = {}
    for since, ia in went:
        of_a_part.setdefault(int(since // _KEPT_EVERY_S), []).append(ia)
    return [[part * _KEPT_EVERY_S, round(sum(read) / len(read), 4)] for part, read in sorted(of_a_part.items())]


# ── What a record says of it ─────────────────────────────────────────

def held_for(conditions: Optional[Mapping]) -> Optional[float]:
    """How long, s, the tube of a test was held before it was read, by the
    conditions of the test: 0 - it was not, as in a test of before there was a
    hold. ``None`` - there are no conditions to say (a median of several
    references, the values of a data sheet)."""
    if not isinstance(conditions, Mapping) or not conditions:
        return None
    told = conditions.get(HOLD_S_KEY)
    return float(told) if isinstance(told, (int, float)) else 0.0


def held_alike(one: Optional[float], other: Optional[float]) -> bool:
    """Whether the currents of two tests are of tubes as warm as each other;
    where one of the two does not say, nothing is claimed."""
    return one is None or other is None or abs(one - other) <= _HELD_ALIKE_SHARE * max(one, other)


class Drift(NamedTuple):
    """The current of a tube at one point of it: as it was read first, and as it
    was read last."""
    was_ma: float
    now_ma: float           # at the bias the first was read at

    @property
    def pct(self) -> float:
        """By how much it has changed; below zero, it has fallen."""
        return _changed_pct(self.was_ma, self.now_ma)


def drift_of(record: Mapping) -> Optional[Drift]:
    """How the current of the tube has gone within a test. Of any record that has
    read the point twice, and so of the tests of before as well. ``None`` - it was
    read once, or at another point, or on another heater (the user let the test
    begin on a low one, and its emission step gave it the whole), or on another
    range of the tester, which stands some tenths of a milliampere off."""
    first: Optional[Mapping] = None
    last: Optional[Mapping] = None
    for point in record.get("measurement_points") or []:
        step = point.get("step")
        if step == STEP_BIAS_SERVO_OP or (step == STEP_OP and first is None):
            first = point
        elif step in (STEP_EMISSION_100, STEP_OP_END) and last is None:
            last = point
    if first is None or last is None or first.get("ia_range") != last.get("ia_range"):
        return None
    if _on_another_heater(first, last, record.get("conditions") or {}):
        return None
    return _between(first, last, (record.get("srk") or {}).get("s"))


def gone_while_held(record: Mapping) -> Optional[Drift]:
    """... and how it had gone before that, while the tube was held at its point:
    from the first seconds of the hold to its last. ``None`` - it was not held."""
    course = ((record.get("health") or {}).get(HOLD_KEY) or {}).get("ia_ma")
    return Drift(course[0][1], course[-1][1]) if course else None


def _on_another_heater(first: Mapping, last: Mapping, conditions: Mapping) -> bool:
    by_voltage = bool(conditions.get(CHANNEL_UH))
    stood, stands = (point.get(CHANNEL_UH if by_voltage else CHANNEL_IH) for point in (first, last))
    return (isinstance(stood, (int, float)) and isinstance(stands, (int, float))
            and heater_reads_off(stood, stands, by_voltage))


def _between(first: Mapping, last: Mapping, s: Optional[float]) -> Optional[Drift]:
    try:
        was, now, slope = float(first["ia"]), float(last["ia"]), float(s or 0.0)
        ua, ug1 = (float(last[name]) - float(first[name]) for name in ("ua", "ug1"))
        ug2 = float(last.get("ug2") or 0.0) - float(first.get("ug2") or 0.0)
    except (KeyError, TypeError, ValueError):
        return None
    if was <= EPS or any(abs(off_v) > within_v + EPS_COARSE for off_v, within_v in (
            (ua, WIRE_STEP[PARAM_UA]), (ug2, WIRE_STEP[PARAM_UG2]), (ug1, _BACK_WITHIN_V))):
        return None
    return Drift(was, now - slope * ug1)
