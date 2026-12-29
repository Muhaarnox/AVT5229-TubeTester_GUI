"""Typed schema for ``run_scan`` progress events.

Background
----------
``ScanWorker.progress`` is declared as ``Signal(object)`` because Qt cannot
introspect Python ``TypedDict`` at the signal level — declaring
``Signal(SomeTypedDict)`` works syntactically but provides **no** runtime
validation (``emit('not a dict')`` is silently accepted).

The discipline therefore lives one layer down: the ``progress`` callback
in ``run_scan`` (and helpers in ``sweepers.py`` / ``refine.py`` /
``protection.py``) is annotated with the ``ScanProgress`` Union below.
Static type-checkers see the shape; receiver code dispatches on
``payload.get("event")`` against the constants of this module.

The CI pin test in ``tests/test_code_quality.py`` reads the code at both
ends: ``lm19/scan/`` sends exactly the events of ``KNOWN_SCAN_EVENTS``, by
their constants, and the window handles each of them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import (
    TYPE_CHECKING, Callable, Dict, Iterable, List, Optional, Tuple, TypedDict, Union,
)

if TYPE_CHECKING:
    from lm19.scan.exceptions import HeaterNotHeldError

# ── event names ──────────────────────────────────────────────────────
# Written by the engine, compared by the receivers of ``progress``: a name
# mistyped on either side is an event nobody shows - a trip among them.
SCAN_EVENT_REFINE_COUNT = "refine_count"                 # points a refinement adds
SCAN_EVENT_CURVE_DONE = "curve_done"                     # a curve is over
SCAN_EVENT_PA_SWEEP_ABORT = "pa_sweep_abort"             # the curves left are given up at a limit
SCAN_EVENT_HW_PROTECTION = "hw_protection"               # the instrument tripped
SCAN_EVENT_HW_PROTECTION_CLEARED = "hw_protection_cleared" # ... and runs again
SCAN_EVENT_PROTECTION = "protection"                     # a step stopped on its way by a trip
SCAN_EVENT_HEATER_RESTORING = "heater_restoring"         # the heater comes up, and the tube warms up on it
SCAN_EVENT_HEATER_LOST = "heater_lost"                   # the heater is gone: the run ends
SCAN_EVENT_SUMMARY = "scan_summary"                      # how the run went, its last word


# ── Bare measurement point (no "event" key) ──────────────────────────
# Most-common payload shape: a single Ia(Ua, Ug1[, Ug2]) reading.

class ScanPoint(TypedDict, total=False):
    """One IV measurement point. Optional fields depend on topology."""
    ua: float
    ug1: float
    ia: float
    ug2: float       # pentode only
    ig2: float       # pentode only
    uh: float
    ih: float
    series_id: int   # 0 = main scan, >0 = overlay/import


# ── Tagged event variants (each carries "event": <Literal>) ──────────

class _RefineCount(TypedDict):
    event: str        # Literal["refine_count"]  — see KNOWN_SCAN_EVENTS
    count: int


class _CurveDone(TypedDict):
    event: str        # Literal["curve_done"]
    ug1: float
    ug2: float


class _PaSweepAbort(TypedDict, total=False):
    event: str        # Literal["pa_sweep_abort"]
    consecutive: int
    ug1: float
    ug2: float        # absent in triode / ug2-track sweep


class _HwProtection(TypedDict):
    event: str        # Literal["hw_protection"]
    er: int
    errors: List[Tuple[str, str]]   # [(abbreviation, key), ...]


class _HwProtectionCleared(TypedDict):
    event: str        # Literal["hw_protection_cleared"]


class _Protection(TypedDict):
    """Emitted when a settle wrapper detects protection mid-sweep."""
    event: str        # Literal["protection"]
    param: str
    ua: float
    ug1: float
    ug2: float
    ia: float
    ig2: float
    uh: float
    ih: float
    ia_range: int
    er: int


class _HeaterRestoring(TypedDict, total=False):
    """At the start of a run and after a trip. While the tube warms up
    everything is read, and not the heater alone; nothing but the time - an
    answer was lost."""
    event: str        # Literal["heater_restoring"]
    uh: float
    ih: float
    remaining_s: float   # at its level: the tube warms up for this long; 0 - it is warm
    ua: float
    ug1: float
    ug2: float
    ia: float
    ig2: float
    ia_range: int
    er: int


class _HeaterLost(TypedDict):
    event: str        # Literal["heater_lost"]
    failure: HeaterNotHeldError


class OverLimit(TypedDict):
    """What a run read above one of its limits."""
    readings: int        # readings of the tube above the limit
    saved: int           # points of the result above the limit
    worst_share: float   # the highest reading, as a share of the limit


class CurveOutcome(TypedDict):
    """How one curve of a run ended."""
    ug1: float
    ug2: float           # 0 for a triode; of a screen behind the anode, the last it came to
    points: int          # those of the curve in the result
    status: str          # one of SCAN_CURVE_STATUSES


class _ScanSummary(TypedDict):
    event: str        # Literal["scan_summary"]
    duration_s: float
    total_points: int
    curves: List[CurveOutcome]
    # what has ended the run before its last curve: the heater of the tube, a
    # trip or a silent tester the user has not gone on from
    ended_by: Optional[Exception]
    # degradation counters (0 = clean scan)
    # (the three of COUNTS_OF_A_RUN)
    settle_out_of_tolerance: int
    ia_outlier_rereads: int
    ia_unstable_points: int
    # limit (a ``forecast.CROSSES_*`` name) → what was read above it;
    # empty when no reading of the run was above a limit
    over_limit: Dict[str, OverLimit]
    # the heater the points were taken on, V or A: the one of the run, or the
    # one it found on the tube; both 0 - the tube was cold
    uh: float
    ih: float


# ── what a run counts of its own readings ────────────────────────────
# An output that stood off its setpoint, a current read again for its spread,
# one that spread on after that: ``lm19/scan/io.py`` counts, the summary tells
# under the same names.
COUNT_OFF_SETPOINT = "settle_out_of_tolerance"
COUNT_READ_AGAIN = "ia_outlier_rereads"
COUNT_UNSTABLE = "ia_unstable_points"
COUNTS_OF_A_RUN = frozenset({COUNT_OFF_SETPOINT, COUNT_READ_AGAIN, COUNT_UNSTABLE})


# ── Public unions and whitelist ──────────────────────────────────────

ScanEvent = Union[
    _RefineCount, _CurveDone, _PaSweepAbort,
    _HwProtection, _HwProtectionCleared, _Protection,
    _HeaterRestoring, _HeaterLost, _ScanSummary,
]
"""Discriminated by ``["event"]`` literal name."""

ScanProgress = Union[ScanPoint, ScanEvent]
"""Either a bare measurement point (no "event" key) or a tagged event."""


# -- Scan curve statuses (contract vocabulary) -----------------------
# Emitted by the sweepers (curve_done/scan_summary); UI maps to
# msg.Scan_status_<code>; registry <-> locales tied by a bijection
# pin in
# tests/test_conventions_guards.py.
CURVE_STATUS_COMPLETED = "completed"
CURVE_STATUS_PA_FIRST = "pa_first"
CURVE_STATUS_PA_PARTIAL = "pa_partial"
CURVE_STATUS_PG2_BREAK = "pg2_break"
CURVE_STATUS_PG2_FIRST = "pg2_first"
CURVE_STATUS_IG2_BREAK = "ig2_break"
CURVE_STATUS_IG2_FIRST = "ig2_first"
CURVE_STATUS_IG2_PREDICT = "ig2_predict"
# the anode current the instrument measures up to
CURVE_STATUS_IA_BREAK = "ia_break"
CURVE_STATUS_IA_FIRST = "ia_first"
CURVE_STATUS_ABORTED = "aborted"
CURVE_STATUS_USER_STOP = "user_stop"
# broken off under the run: the protection of the instrument tripped, the
# instrument stopped answering
CURVE_STATUS_TRIPPED = "tripped"
CURVE_STATUS_LINK_LOST = "link_lost"
# cut short, or not begun: the heater of the tube went or sagged
CURVE_STATUS_HEATER_LOST = "heater_lost"
SCAN_CURVE_STATUSES = frozenset({
    CURVE_STATUS_COMPLETED, CURVE_STATUS_PA_FIRST, CURVE_STATUS_PA_PARTIAL,
    CURVE_STATUS_PG2_BREAK, CURVE_STATUS_PG2_FIRST, CURVE_STATUS_IG2_BREAK,
    CURVE_STATUS_IG2_FIRST, CURVE_STATUS_IG2_PREDICT, CURVE_STATUS_IA_BREAK,
    CURVE_STATUS_IA_FIRST, CURVE_STATUS_ABORTED, CURVE_STATUS_USER_STOP,
    CURVE_STATUS_TRIPPED, CURVE_STATUS_LINK_LOST, CURVE_STATUS_HEATER_LOST,
})
# A curve that ended at a protection limit: its status → the quantity
# whose limit stopped it.
CURVE_STOPS_AT_LIMIT = {
    CURVE_STATUS_PA_FIRST: "Pa",
    CURVE_STATUS_PA_PARTIAL: "Pa",
    CURVE_STATUS_PG2_BREAK: "Pg2",
    CURVE_STATUS_PG2_FIRST: "Pg2",
    CURVE_STATUS_IG2_BREAK: "Ig2",
    CURVE_STATUS_IG2_FIRST: "Ig2",
    CURVE_STATUS_IG2_PREDICT: "Ig2",
    CURVE_STATUS_IA_BREAK: "Ia",
    CURVE_STATUS_IA_FIRST: "Ia",
}
# Key of a measurement record under which the outcome of its run is
# kept: status → number of curves that ended so.
CURVE_OUTCOMES_KEY = "curve_outcomes"


def curve_outcomes(curves: Iterable[CurveOutcome]) -> Dict[str, int]:
    """How the curves of a run ended: status → number of curves (the
    ``curves`` of a ``scan_summary`` event). A curve without a status
    counts as stopped by the user — the way the summary reads it."""
    counts: Dict[str, int] = {}
    for curve in curves:
        status = str(curve.get("status") or CURVE_STATUS_USER_STOP)
        counts[status] = counts.get(status, 0) + 1
    return counts

# ── what a run asks when it cannot go on by itself ──
ASKS_ABOUT_A_TRIP = "asks_about_a_trip"        # the protection of the tester has tripped
ASKS_ABOUT_THE_LINK = "asks_about_the_link"    # the tester does not answer
SCAN_QUESTIONS: frozenset = frozenset({ASKS_ABOUT_A_TRIP, ASKS_ABOUT_THE_LINK})


@dataclass(frozen=True)
class ScanQuestion:
    """A question of a run. The anode and the screen have been told to rest
    before it is asked: it waits for its answer for as long as somebody
    needs to find a cable or a short."""
    about: str                  # one of SCAN_QUESTIONS
    failure: Exception          # what the run cannot get over by itself
    outputs_off: bool = False   # the tester has confirmed that they are off
    # Tells them to rest once more, on the thread of the run, and whether the
    # tester has confirmed it now: for whoever waits for the answer while
    # they are not known to be off. A line that broke may be back long before
    # anybody has come to look.
    take_off: Optional[Callable[[], bool]] = None


# The answer of the user, or of a stop; anything else ends the run.
COMM_RETRY = "retry"        # the run goes on, with the next curve
COMM_ABORT = "abort"        # the run ends with what it has
COMM_DECISIONS: frozenset = frozenset({COMM_RETRY, COMM_ABORT})

KNOWN_SCAN_EVENTS: frozenset = frozenset({
    SCAN_EVENT_REFINE_COUNT,
    SCAN_EVENT_CURVE_DONE,
    SCAN_EVENT_PA_SWEEP_ABORT,
    SCAN_EVENT_HW_PROTECTION,
    SCAN_EVENT_HW_PROTECTION_CLEARED,
    SCAN_EVENT_PROTECTION,
    SCAN_EVENT_HEATER_RESTORING,
    SCAN_EVENT_HEATER_LOST,
    SCAN_EVENT_SUMMARY,
})
"""Whitelist of every event emitted from ``lm19/scan/``.

Mirrored by ``tests/test_code_quality.py::TestProgressEventSchema``.
Add to BOTH this set and the matching ``TypedDict`` variant when
introducing a new event.
"""
