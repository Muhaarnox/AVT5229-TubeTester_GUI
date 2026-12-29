"""Tube matching: find similar tubes and group into matched pairs/quads.

``match_tubes`` makes a match of the Health measurements of a history. One
measurement stands for each tube and section; the protocol says which of them
make a pool and which two may stand together (``match_protocol``); by the
distances between the tubes (``match_records``) they are put into groups
(``match_groups``) or in order around one of them; and of every tube left over
it is told why (``match_result``). The curves of Compare are matched in
``curve_matching``.

The names the rest of the program takes of these modules are offered here.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace
from itertools import combinations
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .constants import QUALITY_EXCELLENT, QUALITY_FAIR, QUALITY_GOOD, QUALITY_POOR
from .curve_matching import (
    APART_FEW_POINTS,
    APART_OTHER_CONNECTION,
    APART_OTHER_OFFSET,
    APART_OTHER_TYPE,
    APART_REASONS,
    APART_SAME_LAMP,
    DOUBT_TOLD_PCT,
    FAR_SHORTER_TIMES,
    MEAN_OF_KEY,
    MIN_OVERLAP_POINTS,
    SECTION_ENTRIES_KEY,
    WARN_OVERLAP_POINTS,
    CurveDistanceInfo,
    CurveMatchResult,
    MatchCancelled,
    build_curve_distance_matrix,
    build_curve_distance_row,
    can_be_matched,
    curve_points,
    curve_section_spreads,
    curves_without_the_gone,
    entries_of_group,
    entry_section,
    has_curves,
    match_curves,
    measurements_of_entry,
    one_per_lamp,
    tubes_by_sections,
    why_nothing_shared,
)
from .io_utils import lamp_key
from .match_groups import (
    DEFAULT_GROUP_RULE,
    DEFAULT_PAIR_ALGORITHM,
    GROUP_RULE_BEST_FIRST,
    GROUP_RULE_LEAST_SPREAD,
    GROUP_RULES,
    PAIR_ALGORITHM_GREEDY,
    PAIR_ALGORITHM_OPTIMAL,
    PAIR_ALGORITHMS,
    _group_n_from_matrix,
    _group_pairs_from_matrix,
    best_split_into_pairs,
    group_by_distance_matrix,
)
from .match_protocol import (
    DEFAULT_MATCHING_PROTOCOL,
    MATCHING_PROTOCOL_INDIVIDUAL,
    MATCHING_PROTOCOL_SHARED,
    MATCHING_PROTOCOL_STRICT,
    MATCHING_PROTOCOLS,
    SERVO_AND_FIXED,
    Gate,
    _at_the_plan_bias,
    _conditions_compatible,
    _weights_for_protocol,
    predicted_iq_imbalance_ma,
    servo_of_pool,
    tube_iq_imbalance_ma,
)
from .match_records import (
    DEFAULT_SECTION_MODE,
    DEFAULT_WEIGHTS_PENTODE,
    DEFAULT_WEIGHTS_TRIODE,
    LEGACY_SECTION_MODES,
    MATCH_USE_BEST,
    MATCH_USE_LATEST,
    MATCH_USES,
    METRIC_KEYS,
    SECTION_MODES,
    SECTION_OF_MODE,
    SECTIONS_BOTH,
    SECTIONS_FIRST,
    SECTIONS_MEAN,
    SECTIONS_SECOND,
    SERVO_OF_THE_KEY,
    WHOLE_TUBE,
    Conditions,
    TubeRecord,
    _conditions_key,
    _extract_record,
    _sections_taken,
    _standing_for,
    _weighed,
    _whole_tubes,
    all_tests_by_tube,
    compute_distance,
    default_weights_for_mode,
    distance_doubt,
    figures_lacking,
    goes_apart,
    measurements_of,
    section_distances,
    section_spreads,
    sections_named,
    spread_of_tests,
    the_one_section,
    tube_distance,
)
from .match_result import (
    ANCHOR_ERR_INCOMPATIBLE,
    ANCHOR_ERR_NOT_CHOSEN,
    ANCHOR_ERR_NOT_FOUND,
    ANCHOR_ERR_OTHER_SECTION,
    CURVE_DELTA_THRESHOLDS,
    DELTA_EXCELLENT,
    DELTA_FAIR,
    DELTA_GOOD,
    DELTA_QUALITIES,
    EMPTY_GATE_LIMIT,
    EMPTY_GATE_UNKNOWN,
    EMPTY_MAX_DELTA,
    EMPTY_NEEDS_SERVO,
    EMPTY_NO_FIGURE,
    EMPTY_NO_MEASUREMENTS,
    EMPTY_NO_SECTION,
    EMPTY_OTHER_SECTIONS,
    EMPTY_OTHER_TARGET,
    EMPTY_TOO_FEW,
    LEFT_NO_PARTNER,
    LEFT_ONE_GONE,
    LEFT_REASONS,
    LEFT_TOO_FAR,
    MATCH_ANCHOR_ERRORS,
    MATCH_EMPTY_REASONS,
    MATCH_MODE_GROUPS,
    MATCH_MODE_SIMILAR,
    MATCH_MODES,
    QUALITIES_IN_TOLERANCE,
    MatchGroup,
    MatchResult,
    WhyLeft,
    delta_quality,
    delta_thresholds,
    left_with_reasons,
    why_beside,
    widest_by_section,
    without_the_gone,
)

log = logging.getLogger(__name__)

# Whether two tubes may stand together: the gate of a protocol.
_Allowed = Callable[[TubeRecord, TubeRecord], bool]


# ── One measurement for each tube and section ────────────────────────

def _one_per_section(
    entries: List[Dict],
    use: str = MATCH_USE_LATEST,
    conditions: Optional[Tuple] = None,
    protocol: str = DEFAULT_MATCHING_PROTOCOL,
    named: Optional[Dict] = None,
    needed: Sequence[str] = (),
) -> List[TubeRecord]:
    """One measurement per (tube, section): the latest one taken under
    ``conditions``, or the one with the best index. ``named`` — a
    measurement that stands for its tube and section whichever the
    others are. ``needed`` — the figures the match weighs: a measurement
    that lacks one gives way to one that has them all, and is kept beside
    it (``instead_of``); of a tube without any such one it stands itself."""
    if conditions is not None:
        entries = [e for e in entries
                   if _conditions_compatible(_conditions_key(e), conditions,
                                             protocol)]
    taken: Dict[Tuple[str, int], List[TubeRecord]] = {}
    for e in entries:
        rec = _extract_record(e)
        if rec is not None:
            taken.setdefault((rec.key, rec.an), []).append(rec)

    selected: List[TubeRecord] = []
    for recs in taken.values():
        the_named = [r for r in recs if named is not None and r.entry is named]
        if the_named:
            selected.append(the_named[0])
            continue
        wanted = _standing_for(recs, use)
        able = [r for r in recs if not figures_lacking(r, needed)]
        if able and figures_lacking(wanted, needed):
            selected.append(replace(_standing_for(able, use),
                                    instead_of=wanted))
        else:
            selected.append(wanted)
    return selected


def _warn_shared_legacy(records: List[TubeRecord], protocol: str) -> None:
    """Failure visibility: shared_bias records without a plan-point
    current fail every pairwise gate and can only surface as unmatched —
    say WHY in the log."""
    if protocol != MATCHING_PROTOCOL_SHARED:
        return
    legacy = sorted(r.lamp_id for r in records if r.ia_plan is None)
    if legacy:
        log.warning(
            "shared_bias matching: %d record(s) lack the plan-point "
            "current (servo runs saved before raw.ia_plan_ma "
            "existed) and can only end up unmatched: %s",
            len(legacy), ", ".join(legacy))


# ── Find similar ─────────────────────────────────────────────────────

def find_similar(
    anchor: TubeRecord,
    records: List[TubeRecord],
    weights: Optional[Dict[str, float]] = None,
    max_delta: float = 0.0,
    allowed: Optional[_Allowed] = None,
) -> MatchResult:
    """Rank all records by distance from anchor.

    Args:
        anchor: reference tube
        records: all candidates (anchor is excluded automatically)
        weights: metric weights (default: DEFAULT_WEIGHTS_PENTODE)
        max_delta: exclude tubes with delta > this (0 = no limit)
        allowed: optional pairwise protocol gate — candidates failing it
            against the anchor are excluded from the ranking (same
            semantics as inf in the groups-mode distance matrix)

    Returns:
        MatchResult with mode="similar", groups as single-element groups
        sorted by delta ascending. Candidates cut by the protocol gate or
        by ``max_delta`` land in ``unmatched`` (visible, never silently
        dropped — groups mode surfaces the same records the same way).
    """
    weights = weights or dict(DEFAULT_WEIGHTS_PENTODE)

    # No record of the anchor's own tube is a candidate — the other
    # section of its envelope included: a tube is not "similar" to
    # itself, and its two sections go into a circuit together anyway.
    others = [r for r in records if r.key != anchor.key]

    ranked: List[Tuple[TubeRecord, float]] = []
    excluded: List[TubeRecord] = []
    for rec in others:
        d = tube_distance(anchor, rec, weights)
        if math.isinf(d) or (allowed is not None
                             and not allowed(anchor, rec)):
            # measured on other sections, or cut by the protocol gate
            excluded.append(rec)
            continue
        ranked.append((rec, d))
    ranked.sort(key=lambda x: x[1])

    if max_delta > 0:
        excluded.extend(r for r, d in ranked if d > max_delta)
        ranked = [(r, d) for r, d in ranked if d <= max_delta]

    result = MatchResult(
        mode=MATCH_MODE_SIMILAR,
        groups=[MatchGroup(number=number, records=[rec], delta=d)
                for number, (rec, d) in enumerate(ranked, start=1)],
        unmatched=excluded,
        anchor=anchor,
    )
    _fill_section_deltas(result, weights)
    return result


# ── Group into pairs/quads ──────────────────────────────────────────

def _build_distance_matrix(
    records: List[TubeRecord],
    weights: Dict[str, float],
    allowed: Optional[_Allowed] = None,
) -> List[List[float]]:
    """Build NxN distance matrix.

    Pairs rejected by the ``allowed`` protocol gate become inf
    ("incomparable") BEFORE any grouping runs — the
    selection algorithms then walk on to the next-best candidates.
    """
    n = len(records)
    matrix = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if allowed is not None and not allowed(records[i], records[j]):
                d = math.inf
            else:
                d = tube_distance(records[i], records[j], weights)
            matrix[i][j] = d
            matrix[j][i] = d
    return matrix


def _strengths(records: List[TubeRecord],
               weights: Dict[str, float]) -> Optional[List[float]]:
    """How strong each tube is, as the match sees it: by its current or,
    where that says nothing (every tube has a bias of its own), by the first
    figure that does. None where a tube has no such figure."""
    counted = _weighed(weights)
    figures = [getattr(record, counted[0]) for record in records
               ] if counted else [None]
    return None if None in figures else figures


def _grouped(
    records: List[TubeRecord],
    group_size: int,
    weights: Optional[Dict[str, float]],
    max_delta: float,
    allowed: Optional[_Allowed],
    algorithm: str = DEFAULT_PAIR_ALGORITHM,
    rule: str = DEFAULT_GROUP_RULE,
) -> MatchResult:
    """The records in groups by the distances between them."""
    weights = weights or dict(DEFAULT_WEIGHTS_PENTODE)
    groups, left = group_by_distance_matrix(
        _build_distance_matrix(records, weights, allowed=allowed),
        group_size=group_size, max_delta=max_delta, algorithm=algorithm, rule=rule,
        strength=_strengths(records, weights))
    return MatchResult(
        mode=MATCH_MODE_GROUPS,
        groups=[MatchGroup(number=number, records=[records[at] for at in places], delta=delta)
                for number, (places, delta) in enumerate(groups, start=1)],
        unmatched=[records[at] for at in left])


def group_pairs(
    records: List[TubeRecord],
    weights: Optional[Dict[str, float]] = None,
    max_delta: float = 0.0,
    algorithm: str = DEFAULT_PAIR_ALGORITHM,
    allowed: Optional[_Allowed] = None,
) -> MatchResult:
    """Partition records into pairs.

    Args:
        records: tube records to pair.
        weights: per-metric weights for the distance function.
        max_delta: drop pairs above this distance (0 disables the filter).
        algorithm: ``"greedy"`` (default, tightest-first) or
            ``"optimal"`` (fewest left over, then min-sum), see
            ``match_groups.PAIR_ALGORITHMS`` for the tradeoff.
        allowed: optional pairwise protocol gate → inf in the matrix.
    """
    return _grouped(records, 2, weights, max_delta, allowed, algorithm=algorithm)


def group_n(
    records: List[TubeRecord],
    group_size: int = 4,
    weights: Optional[Dict[str, float]] = None,
    max_delta: float = 0.0,
    allowed: Optional[_Allowed] = None,
    rule: str = DEFAULT_GROUP_RULE,
) -> MatchResult:
    """Partition records into groups of group_size by one of
    ``GROUP_RULES``."""
    return _grouped(records, group_size, weights, max_delta, allowed, rule=rule)


# ── What is told of a group beside its delta ─────────────────────────

def _judged_by(result: MatchResult, group: MatchGroup) -> List[TubeRecord]:
    """The tubes the delta of a group is of: in similar mode the one ranked
    and the anchor."""
    if result.mode == MATCH_MODE_SIMILAR and result.anchor is not None:
        return [result.anchor, *group.records]
    return group.records


def _fill_section_deltas(result: MatchResult, weights: Dict[str, float]) -> None:
    """Tubes compared section by section: say the distance on each
    section next to the distance of the group, which is the larger one."""
    for group in result.groups:
        members = _judged_by(result, group)
        if any(rec.sections for rec in members):
            group.section_deltas = widest_by_section(
                members, lambda one, other: section_distances(one, other, weights))


def _fill_doubts(result: MatchResult, weights: Dict[str, float]) -> None:
    """By how much the delta of each group may be off: the most of any two
    tubes of it."""
    for group in result.groups:
        group.doubt = max((distance_doubt(one, other, weights)
                           for one, other in combinations(_judged_by(result, group), 2)), default=0.0)


def _fill_iq_imbalance(result: MatchResult, protocol: str) -> None:
    """shared_bias only: annotate each group with its predicted δIq, the
    largest between two tubes of it."""
    if protocol != MATCHING_PROTOCOL_SHARED:
        return
    for group in result.groups:
        figures = [tube_iq_imbalance_ma(one, other)
                   for one, other in combinations(_judged_by(result, group), 2)]
        group.iq_imbalance_ma = max((diq for diq in figures if diq is not None), default=None)


# ── A match ──────────────────────────────────────────────────────────

class _NoAnchor(Exception):
    """Nothing can be ranked around the tube asked for: one of
    ``MATCH_ANCHOR_ERRORS``."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class _AnchorAsked:
    """The tube a ranking is asked around."""

    lamp_id: Optional[str]
    # the section of the row it was asked of
    an: Optional[int] = None
    # that very measurement of it, where not its latest or best
    timestamp: Optional[str] = None


def _told_in_order(found: Set[str]) -> Tuple[str, ...]:
    """The reasons of ``MATCH_EMPTY_REASONS`` as they are told."""
    return tuple(code for code in MATCH_EMPTY_REASONS if code in found)


class _Match:
    """One match of the measurements of a history: what of them it takes,
    what it compares, and why whoever is left over is."""

    def __init__(self, entries: List[Dict], *, history: List[Dict], use: str, sections: str,
                 weights: Optional[Dict[str, float]], max_delta: float, protocol: str,
                 max_iq_imbalance_pct: float, bias_adjust_range_pct: float) -> None:
        if protocol not in MATCHING_PROTOCOLS:
            raise ValueError(
                f"Unknown matching protocol {protocol!r}; "
                f"expected one of {MATCHING_PROTOCOLS}"
            )
        self._entries = entries
        self._tests = all_tests_by_tube(history)
        self._use = use
        self._sections = sections
        self._one_section = the_one_section(sections)
        self._protocol = protocol
        self._weights = _weights_for_protocol(
            weights or dict(DEFAULT_WEIGHTS_PENTODE), protocol)
        self._needed = _weighed(self._weights)
        self._max_delta = max_delta
        self._max_iq_imbalance_pct = max_iq_imbalance_pct
        self._bias_adjust_range_pct = bias_adjust_range_pct

    # ── the pool ─────────────────────────────────────────────────────

    def _measured_at(self, conditions: Optional[Conditions], protocol: str,
                     named: Optional[Dict] = None) -> List[TubeRecord]:
        """One measurement per tube and section, of those the pool rule of a
        protocol takes at these conditions."""
        return _one_per_section(self._entries, use=self._use, conditions=conditions,
                                protocol=protocol, named=named, needed=self._needed)

    def _tubes_at(self, conditions: Optional[Conditions], named: Optional[Dict] = None,
                  ) -> Tuple[List[TubeRecord], List[TubeRecord]]:
        """The tubes of the pool: those that can be compared, and those
        that lack a figure the match weighs. The figures of each are already
        the ones the protocol compares."""
        picked = [replace(rec, spread=self._spread_of(rec)) for rec in _sections_taken(
            self._measured_at(conditions, self._protocol, named), self._sections)]
        _warn_shared_legacy(picked, self._protocol)
        tubes = _whole_tubes(_at_the_plan_bias(picked, self._protocol), self._sections)
        return ([t for t in tubes if not figures_lacking(t, self._needed)],
                [t for t in tubes if figures_lacking(t, self._needed)])

    def _spread_of(self, record: TubeRecord) -> Dict[str, float]:
        """How well a test of the tube repeats, by all there are of it under the
        conditions of this one."""
        conditions = _conditions_key(record.entry or {})
        return spread_of_tests(self._tests.get((record.key, record.an, conditions), ()),
                               conditions.ug2_mode, self._needed)

    def _gate_at(self, conditions: Optional[Conditions]) -> Gate:
        return Gate.of_the_pool(self._protocol, self._max_iq_imbalance_pct,
                                self._bias_adjust_range_pct, conditions)

    def _says_what_it_went_by(self, result: MatchResult, conditions: Optional[Conditions]) -> None:
        result.conditions_used = conditions
        result.protocol = self._protocol
        result.max_iq_imbalance_pct = self._max_iq_imbalance_pct
        result.bias_adjust_range_pct = self._bias_adjust_range_pct
        _fill_iq_imbalance(result, self._protocol)
        _fill_doubts(result, self._weights)

    # ── groups ───────────────────────────────────────────────────────

    def in_groups(self, conditions: Optional[Conditions], group_size: int,
                  algorithm: str, rule: str) -> MatchResult:
        """The tubes of the pool in groups of tubes alike."""
        able, unable = self._tubes_at(conditions)
        gate = self._gate_at(conditions)
        if group_size == 2:
            result = group_pairs(able, self._weights, self._max_delta,
                                 algorithm=algorithm, allowed=gate.lets_through)
        else:
            result = group_n(able, group_size, self._weights, self._max_delta,
                             allowed=gate.lets_through, rule=rule)
        result.weights = dict(self._weights)
        _fill_section_deltas(result, self._weights)
        self._says_what_it_went_by(result, conditions)
        if not result.groups:
            result.empty_reasons = self._why_no_group(able, unable, conditions, gate, group_size)
        group_of = {id(rec): group.number for group in result.groups
                    for rec in group.records}
        result.unmatched = result.unmatched + unable
        result.why_left = [
            self._why_left(rec, [r for r in able if r is not rec], group_of, gate, group_size)
            for rec in result.unmatched]
        return result

    def _why_no_group(self, able: List[TubeRecord], unable: List[TubeRecord],
                      conditions: Optional[Conditions], gate: Gate, group_size: int) -> Tuple[str, ...]:
        if not able and not unable:
            return (self._why_the_pool_is_empty(conditions),)
        apart = ({EMPTY_TOO_FEW} if len(able) < group_size
                 else self._what_keeps_apart(combinations(able, 2), gate))
        return _told_in_order(apart | ({EMPTY_NO_FIGURE} if unable else set()))

    def _why_the_pool_is_empty(self, conditions: Optional[Conditions]) -> str:
        """Why the pool holds no tube of the section mode: nothing at the
        operating point, no servo run for individual bias, or measurements
        of the other section only."""
        # (shared bias takes every measurement at the operating point)
        if not self._measured_at(conditions, MATCHING_PROTOCOL_SHARED):
            return EMPTY_NO_MEASUREMENTS
        if self._measured_at(conditions, self._protocol):
            return EMPTY_NO_SECTION
        return (EMPTY_NEEDS_SERVO if self._protocol == MATCHING_PROTOCOL_INDIVIDUAL
                else EMPTY_NO_MEASUREMENTS)

    # ── the tubes nearest to one ─────────────────────────────────────

    def around(self, asked: _AnchorAsked, conditions: Optional[Conditions]) -> MatchResult:
        """The tubes nearest to one of them, in their order. The pool and the
        gate are those of the anchor: ranked at the auto-detected bulk
        conditions, an anchor measured at an operating point of its own is
        distance-skewed against candidates measured at a different one."""
        try:
            entry, this_very_one = self._entry_of_the_anchor(asked, conditions)
            conditions = _conditions_key(entry)
            anchor, able, unable = self._anchor_in_its_pool(
                lamp_key(asked.lamp_id), entry, this_very_one, conditions)
        except _NoAnchor as failed:
            log.warning("similar-mode anchor %r unusable: %s", asked.lamp_id, failed.code)
            return MatchResult(mode=MATCH_MODE_SIMILAR, groups=[], unmatched=[],
                               conditions_used=conditions, anchor_error=failed.code)
        if self._protocol == MATCHING_PROTOCOL_SHARED and anchor.ia_plan is None:
            log.warning(
                "shared_bias matching: anchor %s lacks the plan-point "
                "current — every candidate fails the pairwise gate",
                anchor.lamp_id)
        gate = self._gate_at(conditions)
        result = find_similar(anchor, able, self._weights, self._max_delta, allowed=gate.lets_through)
        self._says_what_it_went_by(result, conditions)
        result.unmatched = result.unmatched + unable
        result.why_left = [self._why_left(rec, [anchor], {}, gate, group_size=2)
                           for rec in result.unmatched]
        if not result.groups:
            result.empty_reasons = self._why_nobody_is_ranked(anchor, able, unable, conditions, gate)
        return result

    def _entry_of_the_anchor(self, asked: _AnchorAsked,
                             conditions: Optional[Conditions]) -> Tuple[Dict, bool]:
        """The measurement the pool is built around, and whether it is the
        very one that was asked for."""
        if asked.lamp_id is None:
            # Ranked around whichever lamp stands first, the list reads as
            # an answer about the one the user has in mind.
            raise _NoAnchor(ANCHOR_ERR_NOT_CHOSEN)
        if asked.timestamp is not None:
            for e in self._entries:
                if (str(e.get("lamp_id", "")) == asked.lamp_id
                        and str(e.get("timestamp", "")) == asked.timestamp):
                    return e, True
        # (one that is not there any more falls through to the latest/best)
        entry = self._latest_or_best_of(
            asked.lamp_id,
            # A match set to one section asks about that section of the
            # tube, whichever row of it was clicked.
            self._one_section if self._one_section is not None else asked.an,
            ug2_mode=conditions.ug2_mode if conditions else None)
        if entry is None:
            raise _NoAnchor(ANCHOR_ERR_NOT_FOUND)
        return entry, False

    def _latest_or_best_of(self, lamp_id: str, an: Optional[int],
                           ug2_mode: Optional[str]) -> Optional[Dict]:
        """The anchor lamp's own latest/best entry for default "Find similar".

        The pool must be defined by the ANCHOR lamp's operating point — the
        newest entry of another lamp deciding the pool silently anchored the
        ranking on a different lamp whenever the clicked lamp was absent
        from that pool (likely with the bias-servo flag in the key: a mixed
        servo/fixed history at one OP splits into two pools).

        Filters: same lamp; same anode when *an* is given (falls back to any
        anode when the lamp has none recorded for it); same ug2_mode when
        given; protocol-eligible (the entry's conditions key passes the pool
        rule against itself — individual_bias admits only servo runs, so the
        lamp's latest SERVO run anchors even when a fixed run is newer); has the
        figures the match weighs.
        Returns None when nothing survives — the caller reports
        ANCHOR_ERR_NOT_FOUND instead of anchoring elsewhere.
        """
        cand = [e for e in self._entries if lamp_key(e.get("lamp_id", "")) == lamp_key(lamp_id)]
        if an is not None:
            with_an = [e for e in cand
                       if int((e.get("conditions") or {}).get("an", 1)) == an]
            cand = with_an or cand
        if ug2_mode is not None:
            cand = [e for e in cand if _conditions_key(e).ug2_mode == ug2_mode]
        cand = [e for e in cand if self._takes(_conditions_key(e))]
        able = [rec for rec in map(_extract_record, cand)
                if rec is not None and not figures_lacking(rec, self._needed)]
        return _standing_for(able, self._use).entry if able else None

    def _takes(self, conditions: Conditions) -> bool:
        """Whether a measurement can be in a pool of its own conditions
        (individual_bias: only servo runs carry an S comparable at the
        reference current)."""
        return _conditions_compatible(conditions, conditions, self._protocol)

    def _anchor_in_its_pool(self, tube: str, entry: Dict, this_very_one: bool, conditions: Conditions,
                            ) -> Tuple[TubeRecord, List[TubeRecord], List[TubeRecord]]:
        """The anchor and the tubes of its pool (``_tubes_at``). The anchor is
        the pool's own record of its tube — there is one per tube in every
        section mode. A clicked measurement stands for its section of that
        tube, whichever the others of that section are."""
        # The anchor must satisfy the pool rule it imposes on the candidates
        if not self._takes(conditions):
            raise _NoAnchor(ANCHOR_ERR_INCOMPATIBLE)
        if this_very_one:
            named = _extract_record(entry)
            if named is None or figures_lacking(named, self._needed):
                raise _NoAnchor(ANCHOR_ERR_NOT_FOUND)
            if self._one_section is not None and named.an != self._one_section:
                # a measurement of the other section was named: the
                # tube's measurement of the section asked about is
                # another one, and is not answered about instead
                raise _NoAnchor(ANCHOR_ERR_OTHER_SECTION)
        able, unable = self._tubes_at(conditions, entry if this_very_one else None)
        anchor = next((r for r in able if r.key == tube), None)
        if anchor is None:
            # Measured, but not on the section the match is set to?
            # (A match of whole tubes has a record of every tube
            # that has a measurement: there the tube has none.)
            elsewhere = any(rec.key == tube and not figures_lacking(rec, self._needed)
                            for rec in self._measured_at(conditions, self._protocol))
            raise _NoAnchor(ANCHOR_ERR_OTHER_SECTION if elsewhere else ANCHOR_ERR_NOT_FOUND)
        return anchor, able, unable

    def _why_nobody_is_ranked(self, anchor: TubeRecord, able: List[TubeRecord], unable: List[TubeRecord],
                              conditions: Conditions, gate: Gate) -> Tuple[str, ...]:
        others = [r for r in able if r.key != anchor.key]
        if not others and not unable:
            return (self._why_alone(anchor, conditions),)
        apart = self._what_keeps_apart([(anchor, r) for r in others], gate)
        return _told_in_order(apart | ({EMPTY_NO_FIGURE} if unable else set()))

    def _why_alone(self, anchor: TubeRecord, conditions: Conditions) -> str:
        """Why the anchor of a similar match has no tube to rank: other tubes
        of the pool measured on the other section only, other tubes at the
        point without a servo run for individual bias, or none at all."""
        def others(of_protocol: str) -> bool:
            return any(rec.key != anchor.key for rec in self._measured_at(conditions, of_protocol))

        if others(self._protocol):
            return EMPTY_NO_SECTION
        if self._protocol == MATCHING_PROTOCOL_INDIVIDUAL and others(MATCHING_PROTOCOL_SHARED):
            return EMPTY_NEEDS_SERVO
        return EMPTY_TOO_FEW

    # ── why who is left over is ──────────────────────────────────────

    def _what_keeps_apart(self, pairs: Iterable[Tuple[TubeRecord, TubeRecord]],
                          gate: Gate) -> Set[str]:
        """What kept the pairs of a match that formed no group apart: the
        protocol gate, sections never compared, Max Δ."""
        found: Set[str] = set()
        for one, other in pairs:
            refused = gate.refusal(one, other)
            if refused is not None:
                found.add(refused)
                continue
            distance = tube_distance(one, other, self._weights)
            if math.isinf(distance):
                found.add(EMPTY_OTHER_SECTIONS)
            elif self._max_delta > 0 and distance > self._max_delta:
                found.add(EMPTY_MAX_DELTA)
        return found

    def _why_left(self, record: TubeRecord, others: Sequence[TubeRecord],
                  group_of: Dict[int, int], gate: Gate, group_size: int) -> WhyLeft:
        """Why one tube of a match stands in no group: a figure it lacks, else
        what keeps it from the nearest of the ``others`` — or that all it could
        go with are in groups (``group_of``: ``id`` of a record → the number of
        its group), or that those left over with it make no group of
        ``group_size``."""
        lacking = figures_lacking(record, self._needed)
        if lacking:
            return WhyLeft(EMPTY_NO_FIGURE, figures=lacking)
        distances = [(tube_distance(record, other, self._weights), at, other)
                     for at, other in enumerate(others)
                     if gate.refusal(record, other) is None]
        compared = [item for item in distances if math.isfinite(item[0])]
        if not compared:
            codes = _told_in_order(self._what_keeps_apart([(record, other) for other in others], gate))
            return WhyLeft(codes[0] if codes else EMPTY_TOO_FEW)
        distance, _at, nearest = min(compared, key=lambda item: item[:2])
        company = sum(1 for _distance, _at, other in compared if id(other) not in group_of)
        return WhyLeft(why_beside(distance, self._max_delta, group_size, company),
                       nearest.lamp_id, distance, group_of.get(id(nearest)))


def match_tubes(
    entries: List[Dict],
    mode: str = MATCH_MODE_GROUPS,
    group_size: int = 2,
    use: str = MATCH_USE_LATEST,
    sections: str = DEFAULT_SECTION_MODE,
    weights: Optional[Dict[str, float]] = None,
    max_delta: float = 0.0,
    conditions: Optional[Tuple] = None,
    anchor_lamp_id: Optional[str] = None,
    anchor_an: Optional[int] = None,
    anchor_timestamp: Optional[str] = None,
    algorithm: str = DEFAULT_PAIR_ALGORITHM,
    protocol: str = DEFAULT_MATCHING_PROTOCOL,
    max_iq_imbalance_pct: float = 0.0,
    bias_adjust_range_pct: float = 0.0,
    rule: str = DEFAULT_GROUP_RULE,
    history: Optional[List[Dict]] = None,
) -> MatchResult:
    """Main entry point for tube matching.

    Args:
        entries: raw health measurement dicts
        mode: "groups" or "similar"
        group_size: 2 (pairs), 4 (quads), etc.
        use: "latest" or "best"
        sections: what stands for a tube of two sections
            (``SECTION_MODES``, see the registry comment)
        weights: metric weights
        max_delta: max allowed distance (0 = no limit)
        conditions: the ``Conditions`` to take the entries of,
            None = those of the latest
        anchor_lamp_id: for "similar" mode — reference lamp. The pool and
            the gate are built from the ANCHOR's own conditions key (its
            latest/best eligible entry, or the anchor_timestamp one); no
            anchor, or one that cannot rank, yields an empty result with
            ``anchor_error`` set (MATCH_ANCHOR_ERRORS) — never a silent
            ranking around another lamp
        anchor_an: for "similar" mode — the section of the clicked row:
            its measurement decides the conditions of the pool (a match
            set to one section takes that section instead)
        anchor_timestamp: for "similar" mode — anchor on this SPECIFIC
            measurement of the lamp (by timestamp) instead of its latest/best;
            None = use the lamp's latest/best (the default "Find similar")
        algorithm: pair-matching algorithm — ``"greedy"`` (default,
            tightest-first) or ``"optimal"`` (fewest left over, min-sum).
            Only affects ``mode="groups"`` with ``group_size=2``.
        protocol: matching protocol (``MATCHING_PROTOCOLS``) — how the
            buyer's amplifier biases its tubes decides the pool, the
            metric and the pairwise gates; see the registry comment.
        max_iq_imbalance_pct: shared_bias gate — max predicted δIq as a
            percent of the pair's mean plan current (0 = off).
        bias_adjust_range_pct: individual_bias gate — the amplifier's
            bias-adjustment authority as a percent of the PLAN bias
            voltage (0 = off). Percent, not volts: a fixed volt span
            would be huge for a −2 V high-mu triode and negligible for
            a −60 V transmitting tube.
        rule: how groups of three and more are made (``GROUP_RULES``)
        history: every test there is of these tubes, those not to be matched
            too: how well a test of a tube repeats is read off them; None =
            the entries
    """
    match = _Match(entries, history=entries if history is None else history,
                   use=use, sections=sections, weights=weights, max_delta=max_delta,
                   protocol=protocol, max_iq_imbalance_pct=max_iq_imbalance_pct,
                   bias_adjust_range_pct=bias_adjust_range_pct)
    if conditions is not None:
        at: Optional[Conditions] = Conditions(*conditions)
    else:
        # (the entries come the latest first: list_health_entries)
        at = _conditions_key(entries[0]) if entries else None
    if mode == MATCH_MODE_SIMILAR:
        return match.around(_AnchorAsked(anchor_lamp_id, anchor_an, anchor_timestamp), at)
    return match.in_groups(at, group_size, algorithm, rule)
