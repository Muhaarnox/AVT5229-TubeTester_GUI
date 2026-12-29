"""A tube of a match of Health measurements: what is read of its records, what
is compared when two tubes are, and how far apart they stand.

The distance goes by absolute measured values (Ia mA, S mA/V, R kOhm), each as
a share of the mean of the two tubes, with weights of the connection. A tube
with two systems in one envelope is compared section by section or by the mean
of the two, as the circuit it goes into asks (``SECTION_MODES``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from statistics import median
from typing import Dict, FrozenSet, Iterable, List, NamedTuple, Optional, Sequence, Tuple

from .constants import (
    PERCENT,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
)
from .health_hold import held_alike, held_for
from .health_refs import compared_with, point_of_the_plan
from .io_utils import lamp_key

# ── What two tubes are compared by ───────────────────────────────────

METRIC_KEYS = ("ia", "s", "r")
DEFAULT_WEIGHTS_PENTODE: Dict[str, float] = {"ia": 0.5, "s": 0.5, "r": 0.0}
DEFAULT_WEIGHTS_TRIODE: Dict[str, float] = {"ia": 0.4, "s": 0.3, "r": 0.3}

MEAN_FLOOR = 1e-9        # avoid division by zero in normalisation
DISTANCE_SCALE = 100.0   # scale factor to express distance in %-like units

# ── Sections of a tube with two systems in one envelope ──────────────
# What stands for such a tube in a match depends on the circuit the
# tubes go into:
#   both   — both sections are used, each in its own place: a section is
#            compared with the SAME section of the other tube, and the
#            distance of two tubes is the larger of the two;
#   first  — only the first sections are used and compared;
#   second — only the second ones;
#   mean   — the two sections work in parallel: the tube is the mean of
#            them.
# A section is never compared with the other section of another tube,
# and tubes measured on different sections are no pair in any mode. A
# tube with one system is its first section: every mode but ``second``
# matches such tubes as they are.
SECTIONS_BOTH = "both"
SECTIONS_FIRST = "first"
SECTIONS_SECOND = "second"
SECTIONS_MEAN = "mean"
SECTION_MODES = (SECTIONS_BOTH, SECTIONS_FIRST, SECTIONS_SECOND,
                 SECTIONS_MEAN)
DEFAULT_SECTION_MODE = SECTIONS_BOTH
# the one section a mode takes, for the modes that take one
SECTION_OF_MODE: Dict[str, int] = {SECTIONS_FIRST: 1, SECTIONS_SECOND: 2}
# What the setting was called while a section could be paired with any
# section of any tube.
LEGACY_SECTION_MODES: Dict[str, str] = {
    "each": SECTIONS_BOTH, "combined": SECTIONS_MEAN}
# the section number of a record that stands for a whole tube
WHOLE_TUBE = 0
# what joins the numbers of the sections a mean was taken of ("1+2")
SECTIONS_JOINED = "+"

# ── How well a test repeats ──────────────────────────────────────────
# Two tests of one tube do not come out the same. The standard deviation of a
# test, as a share of the figure: the middle one of the tubes tested more than
# once on the reference tester. The internal resistance of a pentode with a
# screen of its own is read off a slope next to nothing.
_USUAL_SPREAD: Dict[str, float] = {"ia": 0.012, "s": 0.012, "r": 0.010}
_USUAL_SPREAD_OF_A_PENTODE: Dict[str, float] = {**_USUAL_SPREAD, "r": 0.09}
# What the tests of the tube itself say of it is weighed with the usual one, which
# counts for so many of them: two tests may come out alike by chance.
_USUAL_COUNTS_FOR = 2
# The standard deviation of one test out of the middle one of the differences
# between two (of a normal spread). A middle one, for among the tests of a tube
# there may be one of another saved under its name, or one taken cold.
_OF_A_MIDDLE_DIFFERENCE = 1.4826 / math.sqrt(2.0)
# A figure is told with so many standard deviations: 95 tests of a hundred stand
# within them.
_TOLD_WITHIN = 2.0
# A tube is told not to repeat when its tests stand so many times further apart
# than usual.
_RESTLESS_FROM = 2.0

# ── Which measurement stands for a tube ──────────────────────────────
# (health.json: matching_use)
MATCH_USE_LATEST = "latest"
MATCH_USE_BEST = "best"            # the one of the highest index
MATCH_USES = frozenset({MATCH_USE_LATEST, MATCH_USE_BEST})

# The place of the bias-servo flag in ``Conditions``; the operating point is
# everything before it.
SERVO_OF_THE_KEY = 4


class Conditions(NamedTuple):
    """What a measurement was taken under, as far as two of them have to agree
    to be compared (``_conditions_key``). It equals a bare tuple of the same
    values: whoever asks for a match hands one in."""

    ua: float
    ug1: float              # the bias of the PLAN, wherever the servo went
    ug2: float
    ug2_mode: str           # the connection of the screen
    bias_servo: bool


@dataclass
class TubeRecord:
    """One tube measurement selected for matching. A figure the test did
    not give — none, or one no tube can have — is None."""
    lamp_id: str
    timestamp: str
    an: int               # anode number
    ia: Optional[float]   # mA  (absolute, from srk or health raw)
    s: Optional[float]    # mS  (transconductance)
    r: Optional[float]    # kOhm (plate resistance)
    index: Optional[float] = None  # health index
    # Protocol-aware fields: current at the PLAN bias (equals ``ia`` for
    # a fixed-bias run; ``raw.ia_plan_ma`` for a servo run, None when a
    # legacy servo entry predates that field) and the servo bias shift
    # (0.0 for fixed-bias runs — they sit at the plan bias by definition).
    ia_plan: Optional[float] = None
    bias_shift: Optional[float] = None
    servo: bool = False
    entry: Optional[Dict] = field(default=None, repr=False)
    # A record that stands for a whole tube of two sections carries the
    # records of its sections — in one of the two, never both:
    # ``sections`` — the tube is compared section by section (its own
    # figures are the mean of them, for showing); ``mean_of`` — the tube
    # IS the mean of them. Empty both — the record is one measurement.
    sections: Tuple["TubeRecord", ...] = ()
    mean_of: Tuple["TubeRecord", ...] = ()
    # The current (mA) the bias servo sought, S and R being those of the
    # tube at it; None for a fixed-bias run, and where it was not kept.
    servo_target: Optional[float] = None
    # S and R were measured at another current than ``ia`` and are brought
    # to it (``match_protocol._at_the_plan_bias``).
    brought: bool = False
    # The latest measurement of the tube, which lacks a figure the match
    # weighs: this older one stands for the tube in its place.
    instead_of: Optional["TubeRecord"] = None
    # How well a test of the tube repeats, by the figures the match weighs: the
    # standard deviation of each as a share of it (``spread_of_tests``).
    spread: Dict[str, float] = field(default_factory=dict)

    @property
    def key(self) -> str:
        """What the records of one tube have in common (``lamp_key``)."""
        return lamp_key(self.lamp_id)

    @property
    def held_s(self) -> Optional[float]:
        """How long the tube was held at its point before it was read
        (``health_hold.held_for``)."""
        return held_for((self.entry or {}).get("conditions"))


# ── A record out of a measurement ────────────────────────────────────

def _figure(value: object) -> Optional[float]:
    """A figure of a test as the matching takes it. A measurement that
    failed leaves none, or one no tube can have — an anode resistance of
    -45 kOhm off a curve that fell: that is none either."""
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value) if value >= 0 else None


def _extract_record(entry: Dict) -> Optional[TubeRecord]:
    """Extract TubeRecord from a health measurement dict.

    Returns None for a measurement that names no lamp. One that lacks a
    figure is a record without it: whether the match can do without, its
    weights say, and a lamp it cannot take is named, not dropped.
    """
    lamp_id = entry.get("lamp_id")
    if not lamp_id:
        return None

    conditions = entry.get("conditions") or {}
    an = int(conditions.get("an", 1))
    timestamp = str(entry.get("timestamp", ""))

    # Absolute values: prefer health.raw.ia_op, then srk values
    health = entry.get("health") or {}
    raw = health.get("raw") or {}
    srk = entry.get("srk") or {}

    ia = _figure(raw.get("ia_op") if raw.get("ia_op") is not None
                 else srk.get("ia_op"))
    index_val = health.get("index")

    # Protocol-aware fields. A fixed-bias run IS the plan point, so its
    # plan current is the op current and its shift is exactly 0; a servo
    # run carries both in the health blocks (None for legacy entries).
    servo = bool(conditions.get("bias_servo", False))
    if servo:
        metrics = health.get("metrics") or {}
        ia_plan = raw.get("ia_plan_ma")
        bias_shift = metrics.get("bias_shift_v")
    else:
        ia_plan = ia
        bias_shift = 0.0

    return TubeRecord(
        lamp_id=str(lamp_id),
        timestamp=timestamp,
        an=an,
        ia=ia,
        s=_figure(srk.get("s")),
        r=_figure(srk.get("r")),
        index=float(index_val) if index_val is not None else None,
        ia_plan=float(ia_plan) if ia_plan is not None else None,
        bias_shift=float(bias_shift) if bias_shift is not None else None,
        servo=servo,
        servo_target=_servo_target(entry) if servo else None,
        entry=entry,
    )


def _servo_target(entry: Dict) -> Optional[float]:
    """The current (mA) the bias servo brought the tube of a record to: the
    one of its reference. The servo watches the anode alone; with the screen
    on the anode it is given the anode's share of the reference, a share of
    its own for every tube, and the two currents together are the figure two
    tubes have in common. None where the record does not keep it."""
    health = entry.get("health") or {}
    sought = _figure((health.get("bias_servo") or {}).get("ref_ia"))
    if not sought:
        return None
    if not health.get("cathode_current"):
        return sought
    planned = point_of_the_plan(entry)
    ia, ig2 = _figure(planned.get("ia")), _figure(planned.get("ig2"))
    return sought * (ia + ig2) / ia if ia and ig2 is not None else sought


def _conditions_key(entry: Dict) -> Conditions:
    """Return a hashable key for matching conditions.

    Includes ug2_mode because S and R are computed differently in pentode
    vs triode-connected mode (different regression models), so measurements
    in different modes are not comparable.

    Includes the bias-servo flag because a servo run sits at the reference
    current (Ug1 adjusted per tube) while a fixed-bias run sits at the plan
    bias — under the default strict protocol the two are not comparable.
    Whether the flag actually separates pools is decided per matching
    protocol by ``match_protocol._conditions_compatible`` (shared_bias
    ignores it, individual_bias requires it).
    ``conditions.ug1`` always stores the PLAN bias, so servo runs of
    different tubes share a key despite different actual biases. Entries
    saved before the flag existed read as False (fixed-bias), which is
    exactly what they were.
    """
    c = entry.get("conditions") or {}
    return Conditions(
        ua=round(float(c.get("ua", 0)), 1),
        ug1=round(float(c.get("ug1", 0)), 1),
        ug2=round(float(c.get("ug2", 0)), 1),
        ug2_mode=c.get("ug2_mode", TOPOLOGY_PENTODE),
        bias_servo=bool(c.get("bias_servo", False)),
    )


# ── The figures a match goes by ──────────────────────────────────────

def default_weights_for_mode(ug2_mode: str) -> Dict[str, float]:
    """Return default matching weights appropriate for the tube mode."""
    if ug2_mode in (TOPOLOGY_TRIODE, TOPOLOGY_TRIODE_CONNECTED):
        return dict(DEFAULT_WEIGHTS_TRIODE)
    return dict(DEFAULT_WEIGHTS_PENTODE)


def _weighed(weights: Dict[str, float]) -> Tuple[str, ...]:
    """The figures a match cannot do without: those it weighs."""
    return tuple(key for key in METRIC_KEYS if weights.get(key, 0.0) > 0)


def figures_lacking(record: TubeRecord,
                    needed: Iterable[str] = METRIC_KEYS) -> Tuple[str, ...]:
    """The figures of ``needed`` a record has none of — of a tube compared
    section by section, those any of its sections has none of."""
    parts = record.sections or (record,)
    return tuple(key for key in needed
                 if any(getattr(part, key) is None for part in parts))


def _standing_for(records: Sequence[TubeRecord], use: str) -> TubeRecord:
    """Which of the measurements of one tube (and section) stands for it:
    the latest, or the one of the highest index. An index is a share of a
    reference: of those taken against different references no one is the
    higher, so the ones compared with what the latest was compared with are
    looked at."""
    latest = max(records, key=lambda rec: rec.timestamp)
    with_index = [rec for rec in records if rec.index is not None]
    if use != MATCH_USE_BEST or not with_index:
        return latest
    against = compared_with(
        max(with_index, key=lambda rec: rec.timestamp).entry or {})
    return max((rec for rec in with_index
                if compared_with(rec.entry or {}) == against),
               key=lambda rec: rec.index)


# ── How well a test repeats ──────────────────────────────────────────

def _usual_spread(ug2_mode: str) -> Dict[str, float]:
    return _USUAL_SPREAD_OF_A_PENTODE if ug2_mode == TOPOLOGY_PENTODE else _USUAL_SPREAD


def all_tests_by_tube(entries: Iterable[Dict]) -> Dict[Tuple[str, int, Conditions], List[TubeRecord]]:
    """The tests of each tube and section under one set of conditions, in the
    order they were made."""
    tests: Dict[Tuple[str, int, Conditions], List[TubeRecord]] = {}
    for entry in entries:
        record = _extract_record(entry)
        if record is not None:
            tests.setdefault((record.key, record.an, _conditions_key(entry)), []).append(record)
    for of_one in tests.values():
        of_one.sort(key=lambda record: record.timestamp)
    return tests


def spread_of_tests(tests: Sequence[TubeRecord], ug2_mode: str,
                    figures: Iterable[str] = METRIC_KEYS) -> Dict[str, float]:
    """How well a test of a tube repeats: the standard deviation of each of the
    ``figures``, as a share of it. It is read off the differences of its
    ``tests``, each from the one before it - a tube that has aged since the first
    of them is no worse a repeater - and, of a tube tested once or twice, is the usual
    one of a sound tube. (Read at once and after a hold, a tube has two currents,
    however well it repeats.)"""
    usual, spread = _usual_spread(ug2_mode), {}
    for key in figures:
        read = [(getattr(test, key), test.held_s) for test in tests if getattr(test, key)]
        apart = [abs(after - before) / ((after + before) / 2.0)
                 for (before, was_held), (after, held) in zip(read, read[1:]) if held_alike(was_held, held)]
        own = _OF_A_MIDDLE_DIFFERENCE * median(apart) if apart else 0.0
        spread[key] = math.sqrt((_USUAL_COUNTS_FOR * usual[key] ** 2 + len(apart) * own ** 2)
                                / (_USUAL_COUNTS_FOR + len(apart)))
    return spread


def goes_apart(record: TubeRecord) -> Dict[str, float]:
    """The figures of a tube whose tests do not repeat as those of a sound one
    do, each with how far a test of it may stand from the figure given (per
    cent); empty for any other tube."""
    usual = _usual_spread(_conditions_key(record.entry or {}).ug2_mode)
    return {key: PERCENT * _TOLD_WITHIN * share for key, share in record.spread.items()
            if share > _RESTLESS_FROM * usual[key]}


# ── The sections of a tube ───────────────────────────────────────────

def the_one_section(sections: str) -> Optional[int]:
    """The section a mode takes; None — it takes them all. ``ValueError`` for
    no mode of ``SECTION_MODES``."""
    if sections not in SECTION_MODES:
        raise ValueError(
            f"Unknown section mode {sections!r}; "
            f"expected one of {SECTION_MODES}")
    return SECTION_OF_MODE.get(sections)


def _sections_taken(records: List[TubeRecord],
                    sections: str) -> List[TubeRecord]:
    """The measurements a mode takes: those of its one section, or all
    of them."""
    wanted = the_one_section(sections)
    if wanted is None:
        return list(records)
    return [rec for rec in records if rec.an == wanted]


def _whole_tubes(records: List[TubeRecord],
                 sections: str) -> List[TubeRecord]:
    """One record per tube out of the measurements a mode takes."""
    by_lamp: Dict[str, List[TubeRecord]] = {}
    for rec in records:
        by_lamp.setdefault(rec.key, []).append(rec)
    return [recs[0] if len(recs) == 1 else _whole_tube(recs, sections)
            for recs in by_lamp.values()]


def _mean(values: Iterable[Optional[float]]) -> Optional[float]:
    """The mean of the sections of a tube; None where one of them has none:
    the mean of the others is not the tube's."""
    known = list(values)
    if not known or any(value is None for value in known):
        return None
    return sum(known) / len(known)


def _whole_tube(recs: List[TubeRecord], sections: str) -> TubeRecord:
    """The record of a tube measured on several sections. Its own
    figures are the mean of the sections; how the tube is compared with
    another one, its ``sections`` / ``mean_of`` say."""
    parts = tuple(sorted(recs, key=lambda r: r.an))
    indices = [r.index for r in parts if r.index is not None]
    if len({compared_with(r.entry or {}) for r in parts}) > 1:
        indices = []        # shares of two references have no mean
    # Protocol fields: the plan current averages like the current; the
    # bias shift keeps the worst (largest-|·|) section — the adjustment
    # range gate must hold for BOTH systems of the tube.
    shifts = [r.bias_shift for r in parts]
    latest = max(parts, key=lambda r: r.timestamp)
    return TubeRecord(
        lamp_id=latest.lamp_id,
        timestamp=latest.timestamp,
        an=WHOLE_TUBE,
        ia=_mean(r.ia for r in parts),
        s=_mean(r.s for r in parts),
        r=_mean(r.r for r in parts),
        index=sum(indices) / len(indices) if indices else None,
        ia_plan=_mean(r.ia_plan for r in parts),
        bias_shift=(max(shifts, key=abs)
                    if all(sh is not None for sh in shifts) else None),
        servo=all(r.servo for r in parts),
        servo_target=_mean(r.servo_target for r in parts),
        brought=any(r.brought for r in parts),
        instead_of=next((r.instead_of for r in parts
                         if r.instead_of is not None), None),
        # (that of their mean)
        spread={key: math.hypot(*(r.spread[key] for r in parts)) / len(parts) for key in latest.spread},
        entry=latest.entry,
        sections=parts if sections == SECTIONS_BOTH else (),
        mean_of=parts if sections == SECTIONS_MEAN else (),
    )


def measurements_of(record: TubeRecord) -> Tuple[TubeRecord, ...]:
    """The measurements a record stands for: the sections of a whole
    tube, or the record itself."""
    return record.sections or record.mean_of or (record,)


def _sections_measured(record: TubeRecord) -> FrozenSet[int]:
    return frozenset(part.an for part in measurements_of(record))


def sections_named(record: TubeRecord) -> str:
    """The section(s) the figures of a record are of: "1", "2", or
    "1+2" for the mean of two."""
    return SECTIONS_JOINED.join(
        str(part.an) for part in measurements_of(record))


def _compared(a: TubeRecord,
              b: TubeRecord) -> List[Tuple[int, TubeRecord, TubeRecord]]:
    """What is compared when two tubes are: ``(section, of a, of b)``
    for every section of tubes compared section by section, else the two
    records themselves. Empty — the two are measured on different
    sections, and nothing of them can be compared."""
    if _sections_measured(a) != _sections_measured(b):
        return []
    if not (a.sections or b.sections):
        return [(a.an, a, b)]
    one = {part.an: part for part in measurements_of(a)}
    other = {part.an: part for part in measurements_of(b)}
    return [(an, one[an], other[an]) for an in sorted(one)]


# ── How far two tubes are apart ──────────────────────────────────────

def compute_distance(
    a: TubeRecord,
    b: TubeRecord,
    weights: Dict[str, float],
) -> float:
    """Normalised weighted Euclidean distance between two tubes.

    Each metric is taken as a share of its mean over the two, as the curves
    of Compare are: how far apart two tubes are is theirs alone. As a share
    of the mean of a whole pool one pair was a good one beside strong tubes
    and out of tolerance beside weak ones. Result is in percent-like units,
    and the weights are shares of their sum: only what they are to one
    another counts (by 1 and 1 a pair of 4.2 was one of 5.9, and of another
    class, than by a half and a half).
    Tubes of which a weighed metric is not known cannot be compared (inf).
    """
    total = weighed = 0.0
    for key in METRIC_KEYS:
        w = weights.get(key, 0.0)
        if w <= 0:
            continue
        weighed += w
        va = getattr(a, key)
        vb = getattr(b, key)
        if va is None or vb is None:
            return math.inf
        mean = (va + vb) / 2.0
        if mean > MEAN_FLOOR:       # (two noughts are alike)
            diff = (va - vb) / mean
            total += w * diff * diff
    return DISTANCE_SCALE * math.sqrt(total / weighed) if weighed > 0.0 else 0.0


def section_distances(
    a: TubeRecord,
    b: TubeRecord,
    weights: Dict[str, float],
) -> Dict[int, float]:
    """The distance of two tubes on each section they are compared by:
    section → distance. Tubes compared as one figure each give one entry;
    tubes measured on different sections give none."""
    return {an: compute_distance(one, other, weights)
            for an, one, other in _compared(a, b)}


def tube_distance(
    a: TubeRecord,
    b: TubeRecord,
    weights: Dict[str, float],
) -> float:
    """The distance of two tubes of a pool — the one every grouping,
    ranking and document goes by. Tubes compared section by section are
    as far apart as their worse section; tubes measured on different
    sections cannot be compared (inf): a section is never matched to
    the other section of another tube."""
    distances = section_distances(a, b, weights)
    return max(distances.values()) if distances else math.inf


def distance_doubt(
    a: TubeRecord,
    b: TubeRecord,
    weights: Dict[str, float],
) -> float:
    """By how much the distance of two tubes may be off for the tests it goes by:
    as far apart as two tests of one tube may stand, those of these tubes
    (``TubeRecord.spread``), counted as the distance is. Of tubes compared
    section by section, the most of any section."""
    weighed = sum(weights.values())
    if weighed <= 0.0:
        return 0.0
    return DISTANCE_SCALE * _TOLD_WITHIN * max((math.sqrt(sum(
        weight * (one.spread.get(key, 0.0) ** 2 + other.spread.get(key, 0.0) ** 2)
        for key, weight in weights.items()) / weighed) for _an, one, other in _compared(a, b)), default=0.0)


def section_spreads(entries: List[Dict]) -> Dict[int, float]:
    """How far apart the sections of each tube of a history are: ``id``
    of a measurement → its distance (``compute_distance``, the default
    weights of its connection) from the latest measurement of the OTHER
    section of the same tube under the same conditions, held at its point
    for as long. A measurement
    whose tube has no other section measured so — a tube with one
    system among them — has no entry, nor one without a figure those
    weights ask for."""
    by_tube: Dict[Tuple[str, Conditions], List[TubeRecord]] = {}
    measured: List[Tuple[Dict, TubeRecord, Conditions]] = []
    for entry in entries:
        record = _extract_record(entry)
        conditions = _conditions_key(entry)
        if record is None or figures_lacking(record, _weighed(
                default_weights_for_mode(conditions.ug2_mode))):
            continue
        measured.append((entry, record, conditions))
        by_tube.setdefault((record.key, conditions), []).append(record)
    spreads: Dict[int, float] = {}
    for entry, record, conditions in measured:
        others = [other for other in by_tube[(record.key, conditions)]
                  if other.an != record.an and held_alike(record.held_s, other.held_s)]
        if others:
            spreads[id(entry)] = compute_distance(
                record, max(others, key=lambda other: other.timestamp),
                default_weights_for_mode(conditions.ug2_mode))
    return spreads
