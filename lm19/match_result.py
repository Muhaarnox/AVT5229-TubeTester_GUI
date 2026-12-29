"""What a match comes to: its groups, the tubes in none of them and why, and
how good a distance is.

The codes are a contract: the window and the documents say them in the words
of the user. A match outlives the history it was made of, so what is left of
it once some of its measurements were taken away is told here as well.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import zip_longest
from typing import (
    TYPE_CHECKING,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    TypeVar,
    Union,
)

from .constants import (
    QUALITY_EXCELLENT,
    QUALITY_FAIR,
    QUALITY_GOOD,
    QUALITY_POOR,
)
from .match_records import TubeRecord, measurements_of
from .quality import AMP_CLASS_A, AMP_CLASS_AB, AMP_CLASS_B

if TYPE_CHECKING:
    from .curve_matching import CurveMatchResult

# What a matching makes: groups of tubes alike, or the tubes nearest to
# one of them, in their order.
MATCH_MODE_GROUPS = "groups"
MATCH_MODE_SIMILAR = "similar"
MATCH_MODES = frozenset({MATCH_MODE_GROUPS, MATCH_MODE_SIMILAR})

# ── Anchor errors (similar mode) ─────────────────────────────────────
# Contract codes crossing the module boundary (the Health tab maps them
# to user-facing messages): a requested "Find similar" anchor that
# cannot rank must say WHY instead of silently ranking around another
# lamp.
ANCHOR_ERR_NOT_CHOSEN = "anchor_not_chosen"      # nobody said around which
ANCHOR_ERR_NOT_FOUND = "anchor_not_found"        # lamp has no usable record
ANCHOR_ERR_INCOMPATIBLE = "anchor_incompatible"  # fails the protocol pool rule
# the tube is measured, but not on the section the match is set to
ANCHOR_ERR_OTHER_SECTION = "anchor_other_section"
MATCH_ANCHOR_ERRORS = frozenset({
    ANCHOR_ERR_NOT_CHOSEN, ANCHOR_ERR_NOT_FOUND, ANCHOR_ERR_INCOMPATIBLE,
    ANCHOR_ERR_OTHER_SECTION,
})

# ── Why a match gave no group ────────────────────────────────────────
# Contract codes (the Health tab says them in words): a match that pairs
# nothing names what kept the tubes apart, instead of a bare dash.
# the pool holds no measurement at the operating point at all
EMPTY_NO_MEASUREMENTS = "no_measurements"
# individual bias takes servo runs only, and the pool has none
EMPTY_NEEDS_SERVO = "needs_servo"
# measurements there are, but none (of another tube) of the one section
# the match is set to
EMPTY_NO_SECTION = "no_section"
# fewer tubes than a group takes; in similar mode no tube but the anchor
EMPTY_TOO_FEW = "too_few"
# a figure the match weighs was not measured of a tube
EMPTY_NO_FIGURE = "no_figure"
# the protocol gate refused: a figure beyond its limit
EMPTY_GATE_LIMIT = "gate_limit"
# the protocol gate refused: the figure it judges by is unknown
EMPTY_GATE_UNKNOWN = "gate_unknown"
# the bias servo brought the tubes to different currents
EMPTY_OTHER_TARGET = "other_target"
# measured on different sections: never compared
EMPTY_OTHER_SECTIONS = "other_sections"
# farther apart than Max Δ
EMPTY_MAX_DELTA = "max_delta"
# in the order they are told
MATCH_EMPTY_REASONS = (
    EMPTY_NO_MEASUREMENTS, EMPTY_NEEDS_SERVO, EMPTY_NO_SECTION,
    EMPTY_TOO_FEW, EMPTY_NO_FIGURE, EMPTY_GATE_LIMIT, EMPTY_GATE_UNKNOWN,
    EMPTY_OTHER_TARGET, EMPTY_OTHER_SECTIONS, EMPTY_MAX_DELTA,
)

# ── Why a tube is in no group ────────────────────────────────────────
# Of one tube a match left over: a reason of the lists around this one that
# keeps it from every other tube, or one of these.
# every tube it could go with stands in a group
LEFT_NO_PARTNER = "no_partner"
# best first: what is left of the pool is too far apart to make a group
LEFT_TOO_FAR = "too_far"
# a tube of its group, or the one it came the nearest to, was taken away
# after the match: what the match says of it holds no more
LEFT_ONE_GONE = "one_gone"
LEFT_REASONS = (LEFT_NO_PARTNER, LEFT_TOO_FAR, LEFT_ONE_GONE)

# ── How good a delta is ──────────────────────────────────────────────
# The tiers a delta falls into, best first (texts: report.Cert_q_<tier>).
DELTA_QUALITIES = (QUALITY_EXCELLENT, QUALITY_GOOD, QUALITY_FAIR,
                   QUALITY_POOR)
# A group in one of these is a matched group; one below is tubes that
# happen to be listed together.
QUALITIES_IN_TOLERANCE = frozenset({QUALITY_EXCELLENT, QUALITY_GOOD})

# Delta quality thresholds (%) — for Health tab single-point matching
DELTA_EXCELLENT = 2.0    # ≤2% — hi-fi grade
DELTA_GOOD = 5.0         # ≤5% — industry standard matched pair
DELTA_FAIR = 10.0        # ≤10% — acceptable for guitar amps
# Curve delta thresholds by amp class — for Compare tab curve matching
# (excellent, good, fair); above fair → poor
CURVE_DELTA_THRESHOLDS: Dict[str, Tuple[float, float, float]] = {
    AMP_CLASS_A:  (2.0, 5.0, 10.0),   # tight: knee not reached
    AMP_CLASS_AB: (5.0, 10.0, 20.0),  # balanced: knee contributes
    AMP_CLASS_B:  (8.0, 15.0, 30.0),  # relaxed: full curve matters
}


def delta_quality(delta: float, amp_class: Optional[str] = None) -> str:
    """Classify delta into quality tier: excellent/good/fair/poor.

    If amp_class is provided, uses curve thresholds (Compare tab).
    Otherwise uses fixed thresholds (Health tab single-point).
    """
    excellent, good, fair = delta_thresholds(amp_class)
    if delta <= excellent:
        return QUALITY_EXCELLENT
    if delta <= good:
        return QUALITY_GOOD
    if delta <= fair:
        return QUALITY_FAIR
    return QUALITY_POOR


def delta_thresholds(
    amp_class: Optional[str] = None,
) -> Tuple[float, float, float]:
    """The largest delta of the excellent, the good and the fair tier:
    the curve thresholds of ``amp_class`` (Compare), the single-point
    ones without it (Health)."""
    if amp_class and amp_class in CURVE_DELTA_THRESHOLDS:
        return CURVE_DELTA_THRESHOLDS[amp_class]
    return DELTA_EXCELLENT, DELTA_GOOD, DELTA_FAIR


# ── The result ───────────────────────────────────────────────────────

@dataclass(frozen=True)
class WhyLeft:
    """Why a tube of a match is in no group (``code``: one of
    ``LEFT_REASONS``, ``MATCH_EMPTY_REASONS`` or, in a match of curves,
    ``curve_matching.APART_REASONS``), with the tube it came the nearest to,
    how far that one is, and the number of its group — or the figures it
    lacks. Of a tube a removal left over (``LEFT_ONE_GONE``) ``nearest``
    names those that went."""
    code: str
    nearest: str = ""
    distance: Optional[float] = None
    group: Optional[int] = None
    figures: Tuple[str, ...] = ()


@dataclass
class MatchGroup:
    """A group of matched tubes."""
    number: int
    records: List[TubeRecord]
    delta: float          # max pairwise distance within group
    # shared_bias protocol only: predicted quiescent-current imbalance of
    # the group in a common-bias amplifier (max pairwise |Δ ia_plan|, mA).
    iq_imbalance_ma: Optional[float] = None
    # Tubes compared section by section: section → the largest distance
    # between the tubes of the group on that section (``delta`` is the
    # larger of them). None — the tubes were compared as one figure each.
    section_deltas: Optional[Dict[int, float]] = None
    # By how much ``delta`` may be off for the tests it was read off, per cent
    # (``match_records.distance_doubt``); 0 in a match of curves, which tells
    # its own of every pair (``CurveDistanceInfo.doubt``).
    doubt: float = 0.0


@dataclass
class MatchResult:
    """Result of matching operation."""
    mode: str             # one of MATCH_MODES
    groups: List[MatchGroup]
    unmatched: List[TubeRecord]
    anchor: Optional[TubeRecord] = None  # for "similar" mode
    # Conditions tuple the pool was ACTUALLY filtered by — in similar
    # mode the anchor's own operating point wins over the caller's bulk
    # tuple, and the UI conditions label must show the truth.
    conditions_used: Optional[Tuple] = None
    # similar mode: MATCH_ANCHOR_ERRORS code when the requested anchor
    # cannot rank (no usable record / fails the protocol pool rule).
    anchor_error: Optional[str] = None
    # What the distances of a groups-mode result were computed with: the
    # weights as the protocol left them, the protocol. A document quoting a
    # delta has to be able to say what it is a delta of.
    weights: Optional[Dict[str, float]] = None
    protocol: Optional[str] = None
    # ... and what the gates of the protocol let through (per cent, 0 — off)
    max_iq_imbalance_pct: float = 0.0
    bias_adjust_range_pct: float = 0.0
    # A result without a group: what kept the tubes apart
    # (``MATCH_EMPTY_REASONS``, in that order); empty when there are
    # groups.
    empty_reasons: Tuple[str, ...] = ()
    # Of each tube of ``unmatched``, in their order: why it is in no group
    # (``left_with_reasons``).
    why_left: List[Optional[WhyLeft]] = field(default_factory=list)


# A tube of a match: its record, or in a match of curves the place of its
# entry in the list.
_Tube = TypeVar("_Tube", TubeRecord, int)


def widest_by_section(
    members: Sequence[_Tube],
    apart: Callable[[_Tube, _Tube], Mapping[int, float]],
) -> Optional[Dict[int, float]]:
    """The largest distance between the tubes of a group on each section they
    were compared by; None where they were not compared so. ``apart`` tells
    it of two: section → distance."""
    worst: Dict[int, float] = {}
    for position, one in enumerate(members):
        for other in members[position + 1:]:
            for section, distance in apart(one, other).items():
                worst[section] = max(worst.get(section, 0.0), distance)
    return worst or None


def why_beside(distance: float, max_delta: float, group_size: int, company: int) -> str:
    """Why a tube is in no group that could be compared with others, the
    nearest of them at ``distance``: that one is further than Max Δ allows, or
    ``company`` of the others were left over beside it — enough for one more
    group, and too far apart for it, or too few."""
    if max_delta > 0 and distance > max_delta:
        return EMPTY_MAX_DELTA
    return (LEFT_TOO_FAR if group_size > 2 and company + 1 >= group_size
            else LEFT_NO_PARTNER)


# ── A match after some of its measurements were taken away ──────────

def left_with_reasons(
    result: Union[MatchResult, "CurveMatchResult"],
) -> List[Tuple[Union[TubeRecord, int], Optional[WhyLeft]]]:
    """The tubes without a group, each with why; None for one the match said
    nothing of."""
    whys = [why[0] if isinstance(why, tuple) else why
            for why in result.why_left]
    return list(zip_longest(result.unmatched, whys[:len(result.unmatched)]))


def _after_the_removal(
    groups: Sequence[MatchGroup],
    left: Sequence[Tuple[_Tube, Optional[WhyLeft]]],
    members: Callable[[MatchGroup], Sequence[_Tube]],
    gone: Callable[[_Tube], bool],
    name: Callable[[_Tube], str],
) -> Tuple[List[MatchGroup], List[Tuple[_Tube, Optional[WhyLeft]]]]:
    """The groups of a match, and the tubes without one, once some of its
    measurements were taken away. A group that lost a tube is none any more —
    its delta was of them all — and what is left of it joins the tubes
    without one; so does what was said of a tube by those that went."""
    kept: List[MatchGroup] = []
    left_now: List[Tuple[_Tube, Optional[WhyLeft]]] = []
    lost_of: Dict[int, str] = {}
    everyone_gone: Set[str] = {name(tube) for tube, _why in left if gone(tube)}
    for group in groups:
        lost = [name(tube) for tube in members(group) if gone(tube)]
        if not lost:
            kept.append(group)
            continue
        everyone_gone.update(lost)
        lost_of[group.number] = ", ".join(lost)
        left_now.extend(
            (tube, WhyLeft(LEFT_ONE_GONE, lost_of[group.number]))
            for tube in members(group) if not gone(tube))
    for tube, why in left:
        if gone(tube):
            continue
        if why is not None and why.group in lost_of:
            why = WhyLeft(LEFT_ONE_GONE, lost_of[why.group])
        elif why is not None and why.nearest in everyone_gone:
            why = WhyLeft(LEFT_ONE_GONE, why.nearest)
        left_now.append((tube, why))
    return kept, left_now


def without_the_gone(
    result: MatchResult, there: Callable[[TubeRecord], bool],
) -> Optional[MatchResult]:
    """A match after some of the measurements it was made of were taken away
    (``there`` — whether one still is): what ``_after_the_removal`` leaves of
    it, and the match itself where none went. None where nothing of it is
    left to show; a ranking without the tube it was ranked against says
    nothing either."""
    def gone(record: TubeRecord) -> bool:
        return not all(map(there, measurements_of(record)))

    if result.anchor is not None and gone(result.anchor):
        return None
    everybody = [record for group in result.groups for record in group.records]
    if not any(map(gone, everybody + result.unmatched)):
        return result
    groups, left = _after_the_removal(
        result.groups, left_with_reasons(result),
        lambda group: group.records, gone, lambda record: record.lamp_id)
    if not groups and not left:
        return None
    return replace(result, groups=groups,
                   unmatched=[record for record, _why in left],
                   why_left=[why for _record, why in left])
