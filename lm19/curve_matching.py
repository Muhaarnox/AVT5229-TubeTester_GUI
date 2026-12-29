"""Matching by curves: the tubes of Compare put into groups, or in order around
one of them, by how alike their measured curves are.

What is matched are the entries of the compare list. One measurement stands
for each lamp (``one_per_lamp``), of a double tube one entry for the whole
of it (``tubes_by_sections``); two entries are compared by
``quality.compute_matching``, or it is told why they cannot be; the groups are
those of ``match_groups``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from .constants import (
    PERCENT,
    SCREEN_ON_ANODE_TOLERANCE_V,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE_CONNECTED,
)
from .curve_family import (
    APART_ANODES,
    APART_GRIDS,
    APART_NO_CURVES,
    APART_SCREENS,
    Apart,
    CurveSet,
    nothing_shared,
    stand_on_curves,
)
from .io_utils import lamp_key
from .match_groups import (
    DEFAULT_GROUP_RULE,
    PAIR_ALGORITHM_OPTIMAL,
    group_by_distance_matrix,
)
from .match_records import (
    DEFAULT_SECTION_MODE,
    SECTIONS_MEAN,
    WHOLE_TUBE,
    TubeRecord,
    the_one_section,
)
from .match_result import (
    EMPTY_OTHER_SECTIONS,
    EMPTY_TOO_FEW,
    MATCH_MODE_GROUPS,
    MATCH_MODE_SIMILAR,
    MatchGroup,
    WhyLeft,
    _after_the_removal,
    left_with_reasons,
    why_beside,
    widest_by_section,
)
from .measurements import get_section, get_ug2_mode
from .plotting.grids import tracking_offset
from .quality import AMP_CLASS_AB, compute_matching, mean_curves

# Curve overlap thresholds for Compare tab matching
MIN_OVERLAP_POINTS = 10   # below this → incomparable (distance = inf)
WARN_OVERLAP_POINTS = 30  # below this → result valid but flagged ⚠
# From here on (per cent) a distance is told with how much it may be off for
# being read between curves: less than that moves no tube to another tier.
DOUBT_TOLD_PCT = 1.0

# Why two compare entries are no pair, from the farthest from a comparison
# to the one that all but was one (texts: ``compare.match_Apart_*``).
APART_SAME_LAMP = "same_lamp"               # one tube measured twice
APART_OTHER_TYPE = "other_type"
APART_OTHER_CONNECTION = "other_connection"
# the screens followed the anode at different distances
APART_OTHER_OFFSET = "other_offset"
# compared, but over fewer points than asked for
APART_FEW_POINTS = "few_points"
APART_REASONS = (
    APART_SAME_LAMP, APART_OTHER_TYPE, APART_NO_CURVES,
    APART_OTHER_CONNECTION, APART_OTHER_OFFSET, EMPTY_OTHER_SECTIONS,
    APART_SCREENS, APART_GRIDS, APART_ANODES, APART_FEW_POINTS,
)

# A scan with so many times fewer points than the fullest one of its lamp does
# not stand for it: a few curves at one screen voltage tell how two tubes compare
# there, and nowhere else.
FAR_SHORTER_TIMES = 4

# ── Tubes of a curve match ───────────────────────────────────────────
# A compare entry that stands for a whole tube of two sections carries
# the measurements it was put together from under one of these keys:
# its sections, where the tube is compared section by section, or the
# two measurements whose mean curves its points are.
SECTION_ENTRIES_KEY = "_sections"
MEAN_OF_KEY = "_mean_of"

# ── module local constants ──
# The screen reading of a measurement point.
_SCREEN_READING = "ug2"
# A tube with this many sections named by its measurements is a double
# one, and each of its sections stands for itself.
_SECTIONS_OF_A_DOUBLE_TUBE = 2
_FIRST_SECTION = 1
# Where the record of a tube in a group keeps the place of its entry.
_PLACE_KEY = "_index"
# Short of points is what a pair may be that has something in common, or
# would have with a longer scan.
_SHORT_OF_POINTS = frozenset({
    APART_NO_CURVES, APART_SCREENS, APART_GRIDS, APART_ANODES,
    APART_FEW_POINTS})


class MatchCancelled(Exception):
    """Raised when a user cancels a long-running match operation via the
    ``progress`` callback. The caller (UI) is expected to swallow this
    and leave the previous match result intact."""


@dataclass
class CurveDistanceInfo:
    """Distance and metadata for one pair in curve-based matching."""
    distance: float       # 100 - match_pct (0 = identical, 100 = different)
    n_points: int         # number of interpolation points compared
    low_overlap: bool     # True if n_points < WARN_OVERLAP_POINTS
    # Tubes compared section by section: section → the distance on it
    # (``distance`` is the larger, ``n_points`` the fewer, of the two).
    sections: Optional[Dict[int, float]] = None
    # What makes them no pair at all, one of ``APART_REASONS``; None for two
    # tubes that were compared.
    apart: Optional[str] = None
    # The voltages that keep them apart (``APART_SCREENS``, ``APART_GRIDS``,
    # ``APART_ANODES``): where the entry of the smaller index was measured,
    # and where the other one was (``curve_family.Apart``).
    apart_at: Tuple[Tuple[float, ...], Tuple[float, ...]] = ((), ())
    # By how much the entry of the smaller index draws more than the other
    # one (per cent of the mean of the two; less than nothing — it draws less).
    lead: float = 0.0
    # How much the distance may be off (per cent) for the currents that were
    # read between two curves: the tubes were scanned at other grid voltages.
    doubt: float = 0.0


# Two entries by their places, either way round, → how they compare.
PairInfo = Dict[Tuple[int, int], CurveDistanceInfo]


@dataclass
class CurveMatchResult:
    """Result of curve-based matching on Compare tab. It says what it was
    made with: whatever tells it — the table, the summary, a document — goes
    by that and not by what the fields of the window say by then."""
    mode: str                        # one of MATCH_MODES
    groups: List[MatchGroup]
    unmatched: List[int]             # indices into the entries list
    pair_info: PairInfo
    anchor_idx: Optional[int] = None  # for "similar" mode
    amp_class: str = AMP_CLASS_AB    # the class the points were weighed for
    group_size: int = 2
    max_delta: float = 0.0
    min_overlap: int = MIN_OVERLAP_POINTS
    # Of each entry of ``unmatched``, in their order: why it is in no group,
    # and the index of the entry it came the nearest to.
    why_left: List[Tuple[Optional[WhyLeft], Optional[int]]] = field(
        default_factory=list)


# ── A measurement and its curves ─────────────────────────────────────

def curve_points(entry: Dict) -> List[Dict]:
    """The points of a compare entry as its curves are matched.

    A screen with a supply of its own makes a curve of every pair of
    grid and screen voltage. A screen that follows the anode reads
    another voltage at every point, and a tube without a screen reads
    the offset of an unused channel: left in, each point would pass for
    a curve of its own, and no two measurements would share one. Those
    readings are left out — such a curve is told by its grid bias alone.
    """
    points = entry.get("points", [])
    if get_ug2_mode(entry) == TOPOLOGY_PENTODE:
        return points
    return [{key: value for key, value in point.items()
             if key != _SCREEN_READING} for point in points]


def has_curves(entry: Dict) -> bool:
    """Whether a measurement can be matched by its curves at all: S, R and
    K saved by the button are a measurement without a curve."""
    return stand_on_curves(curve_points(entry))


def can_be_matched(entry: Dict, min_overlap: int) -> bool:
    """... and whether it has the ``min_overlap`` points two of a pair have to
    share."""
    return stand_on_curves(curve_points(entry), min_overlap)


@dataclass(frozen=True)
class _Screen:
    """How the screen of a compare entry was fed while it was measured."""
    mode: str
    # the volts the screen stood above the anode, where it followed it
    offset: Optional[float] = None


def _screen_of(entry: Dict) -> _Screen:
    mode = get_ug2_mode(entry)
    if mode != TOPOLOGY_TRIODE_CONNECTED:
        return _Screen(mode)
    return _Screen(mode, tracking_offset(entry.get("points", [])))


def _fed_differently(one: _Screen, other: _Screen) -> Optional[str]:
    """What makes the curves of two measurements not one family: taken in
    different connections of the tube, or with the screen following the
    anode at different distances. None for one family."""
    if one.mode != other.mode:
        return APART_OTHER_CONNECTION
    if (one.offset is not None and other.offset is not None
            and abs(one.offset - other.offset) > SCREEN_ON_ANODE_TOLERANCE_V):
        return APART_OTHER_OFFSET
    return None


def why_nothing_shared(one: Dict, other: Dict) -> Apart:
    """Why the curves of two measurements cannot be laid over each other,
    asked of two that have nothing in common: they were taken in different
    connections of the tube, or at voltages that do not meet."""
    fed = _fed_differently(_screen_of(one), _screen_of(other))
    if fed is not None:
        return Apart(fed)
    return nothing_shared(CurveSet(curve_points(one)),
                          CurveSet(curve_points(other)))


# ── Which measurement stands for a lamp ──────────────────────────────

def _lamp_of(entry: Dict) -> Optional[Tuple[str, str, str]]:
    """The lamp a measurement is of, and the connection it was taken in.
    None for an entry that names no lamp — it stands for itself."""
    lamp_id = lamp_key(entry.get("lamp_id") or "")
    if not lamp_id:
        return None
    return str(entry.get("lamp_type", "")), lamp_id, get_ug2_mode(entry)


def _distances_of_the_screens(entries: Sequence[Dict]) -> Dict[Tuple, Callable[[Dict], int]]:
    """For every lamp in its connection, which of the distances its screen
    followed the anode at an entry was taken at: a number, the same for two that
    ``_fed_differently`` calls one family."""
    offsets: Dict[Tuple, Set[float]] = {}
    for entry in entries:
        lamp = _lamp_of(entry)
        if lamp is not None:
            offset = _screen_of(entry).offset
            offsets.setdefault(lamp, set()).update(() if offset is None else (offset,))

    def turn_in(known: List[float]) -> Callable[[Dict], int]:
        starts = [here for before, here in zip(known, known[1:]) if here - before > SCREEN_ON_ANODE_TOLERANCE_V]

        def turn(entry: Dict) -> int:
            # (one that does not say is taken for the screen on the anode)
            offset = _screen_of(entry).offset or 0.0
            return sum(offset >= start for start in starts)
        return turn

    return {lamp: turn_in(sorted(known)) for lamp, known in offsets.items()}


def _taken_at(entry: Dict) -> str:
    return str(entry.get("timestamp", ""))


def _standing_for(of_one: Sequence[Dict], min_overlap: int) -> Dict:
    """Which of the measurements of one lamp, or of one section of it, stands
    for it.

    What is matched are curves: it is the latest that can be matched
    (``can_be_matched``). S, R and K or two points taken by hand, saved after a
    scan, would put the lamp out of the match, and with it the pairs of the
    others. Nor does a scan far shorter than the fullest of them
    (``FAR_SHORTER_TIMES``): by the 46 points of its last one a tube was given
    another partner than by the 1891 of the one before. A lamp none of whose
    measurements can be matched stands by its latest with a curve, else by its
    latest all the same — to be named among those left over."""
    able = ([entry for entry in of_one if can_be_matched(entry, min_overlap)]
            or list(filter(has_curves, of_one)) or of_one)

    def points_in(entry: Dict) -> int:
        return len(entry.get("points", ()))

    fullest = max(map(points_in, able))
    return max((entry for entry in able if points_in(entry) * FAR_SHORTER_TIMES >= fullest),
               key=_taken_at)


def one_per_lamp(
    entries: Sequence[Dict], keep: Optional[Dict] = None, min_overlap: int = MIN_OVERLAP_POINTS,
) -> Tuple[List[Dict], List[Dict], List[Tuple[Dict, List[Dict]]]]:
    """One measurement to stand for each lamp (``_standing_for``): its latest,
    as a rule, in each connection — with the screen following the anode at each
    distance it did — and, of a tube with two sections, that of each.

    A lamp measured ten times is still one lamp. Left in, its
    measurements are matched with other lamps one by one, and the lamp
    turns up in several pairs at once.

    Whether a tube has two sections is told by its measurements: a lamp
    whose measurements name one section, or none, is one lamp — a file
    that names no section is as good as one that names the only one. Of
    a lamp measured on two sections each stands for itself, and a
    measurement that names neither cannot be given to one of them: it is
    left out.

    Curves with the screen 25 V below the anode are laid over none of those
    with it on the anode: standing by the last of the two alone, a lamp was
    left without a pair it had.

    ``keep`` is the one of the entries that stands for its lamp whatever its
    date: the measurement a search for similar ones was asked of.

    Returns the entries that stand for their lamps, in the order given, the
    measurements left out, and with each entry that does not stand by being the
    latest the later ones that could have been matched and are too short to
    stand: ``(the one that stands, those after it)``.
    """
    distances = _distances_of_the_screens(entries)

    def lamp_of(entry: Dict) -> Optional[Tuple]:
        lamp = _lamp_of(entry)
        return None if lamp is None else lamp + (distances[lamp](entry),)

    named: Dict[Tuple, Set[int]] = {}
    for entry in entries:
        lamp = lamp_of(entry)
        section = get_section(entry)
        if lamp is not None and section is not None:
            named.setdefault(lamp, set()).add(section)

    def key_of(entry: Dict) -> Optional[Tuple]:
        """What the entry may stand for: its lamp, or one section of its
        lamp. None for an entry that names no lamp."""
        lamp = lamp_of(entry)
        if lamp is None:
            return None
        if len(named.get(lamp, ())) < _SECTIONS_OF_A_DOUBLE_TUBE:
            return lamp + (None,)
        return lamp + (get_section(entry),)

    def is_of_no_section(key: Tuple) -> bool:
        """A measurement of a double tube that names no section."""
        return key[-1] is None and (
            len(named.get(key[:-1], ())) >= _SECTIONS_OF_A_DOUBLE_TUBE)

    measured: Dict[Tuple, List[Dict]] = {}
    for entry in entries:
        key = key_of(entry)
        if key is not None and not is_of_no_section(key):
            measured.setdefault(key, []).append(entry)
    stands = {key: _standing_for(of_one, min_overlap) for key, of_one in measured.items()}
    if keep is not None:
        key = key_of(keep)
        if key is not None:
            stands[key] = keep
    too_short: List[Tuple[Dict, List[Dict]]] = []
    for key, of_one in measured.items():
        taken = stands[key]
        later = [entry for entry in of_one if taken is not keep and _taken_at(entry) > _taken_at(taken)
                 and can_be_matched(entry, min_overlap)]
        if later:
            too_short.append((taken, sorted(later, key=_taken_at)))
    kept: List[Dict] = []
    left_out: List[Dict] = []
    for entry in entries:
        key = key_of(entry)
        if key is None or stands.get(key) is entry:
            kept.append(entry)
        else:
            left_out.append(entry)
    return kept, left_out, too_short


# ── The entry of a whole tube ────────────────────────────────────────

def entry_section(entry: Dict) -> int:
    """The section a compare entry was measured on; a measurement that
    names none is of the first one — a tube with one system."""
    return get_section(entry) or _FIRST_SECTION


def measurements_of_entry(entry: Dict) -> List[Dict]:
    """The measurements a compare entry of a match stands for: the
    sections of a whole tube, or the entry itself."""
    by_section = entry.get(SECTION_ENTRIES_KEY)
    if by_section:
        return [by_section[an] for an in sorted(by_section)]
    return list(entry.get(MEAN_OF_KEY) or (entry,))


def tubes_by_sections(
    entries: Sequence[Dict], sections: str = DEFAULT_SECTION_MODE,
) -> Tuple[List[Dict], List[Dict]]:
    """The entries a curve match of a section mode runs on, out of one
    measurement per lamp and section (what ``one_per_lamp`` leaves).

    A mode of one section keeps the measurements of that section. A mode
    of the whole tube puts the two measurements of a lamp into one entry
    (``_whole_tube_entry``); a lamp measured on one section stands as
    that measurement, an entry that names no lamp stands for itself.

    Returns the entries of the match, in the order the lamps came in,
    and the measurements of the section the mode does not take.
    """
    wanted = the_one_section(sections)
    if wanted is not None:
        return ([e for e in entries if entry_section(e) == wanted],
                [e for e in entries if entry_section(e) != wanted])
    members: Dict[int, List[Dict]] = {}
    first_of: Dict[Tuple, int] = {}
    for entry in entries:
        lamp = _lamp_of(entry)
        if lamp is None:
            members[id(entry)] = [entry]
        else:
            members.setdefault(first_of.setdefault(lamp, id(entry)),
                               []).append(entry)
    tubes: List[Dict] = []
    for of_lamp in members.values():
        named = {entry_section(entry) for entry in of_lamp}
        if len(of_lamp) > 1 and len(named) == len(of_lamp):
            tubes.append(_whole_tube_entry(of_lamp, sections))
        else:
            # one measurement — or several of one section, which nobody
            # reduced to one: each stands for itself, none is dropped
            tubes.extend(of_lamp)
    return tubes, []


def _whole_tube_entry(measurements: List[Dict], sections: str) -> Dict:
    """The compare entry of a tube measured on two sections: what the
    latest of its measurements says of the tube, with the measurements
    themselves under the key of the mode."""
    parts = sorted(measurements, key=entry_section)
    tube = dict(max(parts, key=_taken_at))
    if sections == SECTIONS_MEAN:
        tube["points"] = mean_curves(*(curve_points(part) for part in parts))
        tube[MEAN_OF_KEY] = tuple(parts)
    else:
        tube[SECTION_ENTRIES_KEY] = {entry_section(part): part
                                     for part in parts}
    return tube


def _compared_entries(entry: Dict) -> Dict[int, Dict]:
    """What a compare entry is compared by: section → the entry whose
    curves stand for it. The mean of two sections is no section."""
    by_section = entry.get(SECTION_ENTRIES_KEY)
    if by_section:
        return by_section
    if entry.get(MEAN_OF_KEY):
        return {WHOLE_TUBE: entry}
    return {entry_section(entry): entry}


# ── Two entries compared ─────────────────────────────────────────────

class _CurvesOf:
    """The curves and the screen feed of the entries of one matching
    run, read once each."""

    def __init__(self) -> None:
        self._read: Dict[int, Tuple[CurveSet, _Screen]] = {}

    def __call__(self, entry: Dict) -> Tuple[CurveSet, _Screen]:
        key = id(entry)
        if key not in self._read:
            # the mean of two sections has their curves without a screen
            # reading: how the screen was fed, its measurements say
            self._read[key] = (
                CurveSet(curve_points(entry)),
                _screen_of(measurements_of_entry(entry)[0]))
        return self._read[key]


def _known_tube_type(entry: Dict) -> str:
    """The tube type a compare entry is known to be of; empty for an
    external file that names none (its label is then a placeholder)."""
    if entry.get("type_unknown"):
        return ""
    return str(entry.get("lamp_type", ""))


def _never_a_pair(one: Dict, other: Dict) -> Optional[str]:
    """Why two compare entries are not matched whatever their curves:
    measurements of one tube (a tube is not matched with itself), or tubes
    known to be of different types — alike as their curves may be over the
    range they share. None for two that may be."""
    type_one, type_other = _known_tube_type(one), _known_tube_type(other)
    if type_one and type_other and type_one != type_other:
        return APART_OTHER_TYPE
    id_one, id_other = (lamp_key(entry.get("lamp_id") or "") for entry in (one, other))
    if id_one and id_one == id_other:
        return APART_SAME_LAMP
    return None


def _no_pair(reason: str, n_points: int = 0,
             at: Tuple[Tuple[float, ...], Tuple[float, ...]] = ((), ()),
             ) -> CurveDistanceInfo:
    """Two entries that are no pair."""
    return CurveDistanceInfo(
        distance=math.inf, n_points=n_points, apart=reason, apart_at=at,
        low_overlap=reason in _SHORT_OF_POINTS)


def _curve_pair(one: Dict, other: Dict, curves_of: _CurvesOf,
                min_overlap: int, amp_class: str) -> CurveDistanceInfo:
    """Two families of curves compared."""
    curves_one, screen_one = curves_of(one)
    curves_other, screen_other = curves_of(other)
    fed = _fed_differently(screen_one, screen_other)
    if fed is not None:
        return _no_pair(fed)
    result = compute_matching(curves_one, curves_other, amp_class=amp_class)
    if result is None:
        apart = nothing_shared(curves_one, curves_other)
        return _no_pair(apart.reason, at=(apart.one, apart.other))
    if result.n_points < min_overlap:
        return _no_pair(APART_FEW_POINTS, result.n_points)
    return CurveDistanceInfo(
        distance=max(0.0, PERCENT - result.match_pct),
        n_points=result.n_points,
        low_overlap=result.n_points < WARN_OVERLAP_POINTS,
        lead=result.lead_pct, doubt=result.doubt_pct)


def _tube_pair(one: Dict, other: Dict, curves_of: _CurvesOf,
               min_overlap: int, amp_class: str) -> CurveDistanceInfo:
    """Two tubes of a curve match compared — on each section they are
    compared by, the worse one deciding. (A measurement without points
    shares none with any other: the pair is told as one short of
    points.)"""
    of_one, of_other = _compared_entries(one), _compared_entries(other)
    never = _never_a_pair(one, other)
    if never is None and set(of_one) != set(of_other):
        # a section is never matched to the other section of another tube
        never = EMPTY_OTHER_SECTIONS
    if never is not None:
        return _no_pair(never)
    on_section = {an: _curve_pair(of_one[an], of_other[an], curves_of,
                                  min_overlap, amp_class)
                  for an in sorted(of_one)}
    if len(on_section) == 1:
        return next(iter(on_section.values()))
    refused = next((info for info in on_section.values()
                    if info.apart is not None), None)
    return CurveDistanceInfo(
        distance=max(info.distance for info in on_section.values()),
        n_points=min(info.n_points for info in on_section.values()),
        low_overlap=any(info.low_overlap for info in on_section.values()),
        sections={an: info.distance for an, info in on_section.items()},
        apart=refused.apart if refused is not None else None,
        apart_at=refused.apart_at if refused is not None else ((), ()),
        lead=sum(info.lead for info in on_section.values()) / len(on_section),
        doubt=max(info.doubt for info in on_section.values()))


def curve_section_spreads(
    entries: Sequence[Dict],
    amp_class: str = AMP_CLASS_AB,
    min_overlap: int = MIN_OVERLAP_POINTS,
) -> Dict[int, float]:
    """How far apart the curves of the two sections of each double tube
    are: ``id`` of a compare entry → the distance a curve match gives
    this measurement and the one that stands for the OTHER section of
    the same lamp in the same connection (``_standing_for``). No
    entry: a measurement that names no section, a lamp measured on one
    section, two measurements that cannot be compared (no points, too few
    shared ones)."""
    measured: Dict[Tuple, List[Dict]] = {}
    for entry in entries:
        lamp, section = _lamp_of(entry), get_section(entry)
        if lamp is not None and section is not None and can_be_matched(entry, min_overlap):
            measured.setdefault(lamp + (section,), []).append(entry)
    stands = {key: _standing_for(of_one, min_overlap) for key, of_one in measured.items()}
    curves_of = _CurvesOf()
    spreads: Dict[int, float] = {}
    for entry in entries:
        lamp, section = _lamp_of(entry), get_section(entry)
        if lamp is None or section is None:
            continue
        others = [other for key, other in stands.items()
                  if key[:-1] == lamp and key[-1] != section]
        if not others:
            continue
        info = _curve_pair(entry, others[0], curves_of, min_overlap,
                           amp_class)
        if not math.isinf(info.distance):
            spreads[id(entry)] = info.distance
    return spreads


# ── All of them compared ─────────────────────────────────────────────

def build_curve_distance_matrix(
    entries: List[Dict],
    min_overlap: int = MIN_OVERLAP_POINTS,
    amp_class: str = AMP_CLASS_AB,
    progress: Optional[Callable[[int, int], bool]] = None,
) -> Tuple[List[List[float]], PairInfo]:
    """Build NxN distance matrix from curve matching (Compare tab).

    Uses compute_matching() from quality.py for each pair.
    Distance = 100 - match_pct.

    Args:
        entries: list of compare entries, each must have "points" key
        min_overlap: minimum common points to consider a pair comparable
        amp_class: weighting mode, one of ``quality.AMP_CLASSES``
        progress: optional callback ``(done, total) -> keep_going``. Called
            once per outer iteration (``done`` rows of the matrix
            processed out of ``total = n``). Return ``False`` to abort —
            the function then raises :class:`MatchCancelled`.

    Returns:
        (dist_matrix, pair_info) where:
        - dist_matrix: NxN, inf = incomparable
        - pair_info: (i,j) → CurveDistanceInfo for each computed pair
    """
    n = len(entries)
    dist = [[0.0 if i == j else math.inf for j in range(n)] for i in range(n)]
    pair_info: PairInfo = {}
    curves_of = _CurvesOf()

    for i in range(n):
        if progress is not None and not progress(i, n):
            raise MatchCancelled()
        for j in range(i + 1, n):
            info = _tube_pair(entries[i], entries[j], curves_of,
                              min_overlap, amp_class)
            dist[i][j] = dist[j][i] = info.distance
            pair_info[(i, j)] = pair_info[(j, i)] = info

    return dist, pair_info


def build_curve_distance_row(
    entries: List[Dict],
    anchor_idx: int,
    min_overlap: int = MIN_OVERLAP_POINTS,
    amp_class: str = AMP_CLASS_AB,
    progress: Optional[Callable[[int, int], bool]] = None,
) -> Tuple[List[float], PairInfo]:
    """Distances from one anchor to every other entry — O(N).

    "Find similar" needs only the anchor's row of the O(N²)
    :func:`build_curve_distance_matrix`. Same per-pair math as the matrix;
    the returned ``row`` is self-distance 0 at the anchor and ``inf`` for
    incomparable pairs.

    Args:
        entries: compare entries with a "points" key.
        anchor_idx: index whose row is computed.
        min_overlap: minimum common points for a comparable pair.
        amp_class: weighting mode.
        progress: ``(done, total) -> keep_going``; aborts with
            :class:`MatchCancelled` on ``False``.

    Returns:
        (row, pair_info) — ``row[j]`` distance anchor→j (inf if
        incomparable), ``pair_info`` only for the anchor's pairs.
    """
    n = len(entries)
    row = [math.inf] * n
    pair_info: PairInfo = {}
    if not (0 <= anchor_idx < n):
        return row, pair_info
    row[anchor_idx] = 0.0

    curves_of = _CurvesOf()
    for j in range(n):
        if progress is not None and not progress(j, n):
            raise MatchCancelled()
        if j == anchor_idx:
            continue
        info = _tube_pair(entries[min(anchor_idx, j)],
                          entries[max(anchor_idx, j)], curves_of,
                          min_overlap, amp_class)
        row[j] = info.distance
        pair_info[(anchor_idx, j)] = pair_info[(j, anchor_idx)] = info

    return row, pair_info


# ── The match ────────────────────────────────────────────────────────

@dataclass(frozen=True)
class _Named:
    """The entries of a curve match by their labels, and those of them that
    have no curve (``curveless``)."""
    labels: Sequence[str]
    curveless: FrozenSet[int]

    def __getitem__(self, index: int) -> str:
        return (self.labels[index] if index < len(self.labels)
                else str(index))


def match_curves(
    entries: List[Dict],
    labels: List[str],
    mode: str = MATCH_MODE_GROUPS,
    group_size: int = 2,
    max_delta: float = 0.0,
    min_overlap: int = MIN_OVERLAP_POINTS,
    anchor_idx: Optional[int] = None,
    amp_class: str = AMP_CLASS_AB,
    algorithm: str = PAIR_ALGORITHM_OPTIMAL,
    progress: Optional[Callable[[int, int], bool]] = None,
    rule: str = DEFAULT_GROUP_RULE,
) -> CurveMatchResult:
    """Main entry point for curve-based matching (Compare tab).

    Args:
        entries: compare entries with "points" key
        labels: display labels (lamp_id or name) per entry
        mode: "groups" or "similar"
        group_size: for groups mode
        max_delta: max allowed distance (0 = no limit)
        min_overlap: min common points for valid comparison
        anchor_idx: index of anchor entry for "similar" mode
        algorithm: pair-matching strategy for ``group_size=2``, one of
            ``match_groups.PAIR_ALGORITHMS``
        progress: optional ``(done, total) -> keep_going`` callback,
            forwarded to :func:`build_curve_distance_matrix` (the
            O(N²) loop that does the heavy lifting). Returning
            ``False`` aborts with :class:`MatchCancelled`.
        rule: how groups of three and more are made (``GROUP_RULES``)
    """
    n = len(entries)
    result = CurveMatchResult(
        mode=mode, groups=[], unmatched=list(range(n)), pair_info={}, anchor_idx=anchor_idx,
        amp_class=amp_class, group_size=group_size, max_delta=max_delta, min_overlap=min_overlap)
    if n < 2:
        return result
    # of those left over: what the others are called, and which of them all
    # have no curve to be compared by
    named = _Named(labels, frozenset(
        i for i, entry in enumerate(entries)
        if not all(map(has_curves, _compared_entries(entry).values()))))
    if mode == MATCH_MODE_SIMILAR:
        around = 0 if anchor_idx is None or anchor_idx >= n else anchor_idx
        return _ranked_around(replace(result, anchor_idx=around), entries, around, named, progress)
    return _in_groups(result, entries, named, algorithm, rule, progress)


def _ranked_around(result: CurveMatchResult, entries: List[Dict], anchor: int, named: _Named,
                   progress: Optional[Callable[[int, int], bool]]) -> CurveMatchResult:
    """The entries nearest to one of them, in their order: each a group of
    its own."""
    row, pair_info = build_curve_distance_row(
        entries, anchor, result.min_overlap, amp_class=result.amp_class, progress=progress)
    ranked = sorted((j for j in range(len(entries)) if j != anchor and not math.isinf(row[j])),
                    key=lambda j: row[j])
    if result.max_delta > 0:
        ranked = [j for j in ranked if row[j] <= result.max_delta]
    groups = [_group_of(number, [j], row[j], named) for number, j in enumerate(ranked, start=1)]
    _say_section_deltas(groups, pair_info, anchor)
    in_the_list = {anchor, *ranked}
    left = [i for i in range(len(entries)) if i not in in_the_list]
    return replace(
        result, groups=groups, unmatched=left, pair_info=pair_info,
        why_left=[_why_left(i, [anchor], pair_info, named, {}, result.max_delta, group_size=2)
                  for i in left])


def _in_groups(result: CurveMatchResult, entries: List[Dict], named: _Named, algorithm: str, rule: str,
               progress: Optional[Callable[[int, int], bool]]) -> CurveMatchResult:
    """The entries in groups of curves alike."""
    n = len(entries)
    dist, pair_info = build_curve_distance_matrix(
        entries, result.min_overlap, amp_class=result.amp_class, progress=progress)
    found, left = group_by_distance_matrix(
        dist, group_size=result.group_size, max_delta=result.max_delta,
        algorithm=algorithm, rule=rule, strength=_curve_strengths(n, pair_info))
    groups = [_group_of(number, places, delta, named)
              for number, (places, delta) in enumerate(found, start=1)]
    _say_section_deltas(groups, pair_info)
    group_of = {place: number for number, (places, _delta) in enumerate(found, start=1) for place in places}
    return replace(
        result, groups=groups, unmatched=left, pair_info=pair_info,
        why_left=[_why_left(i, [j for j in range(n) if j != i], pair_info, named, group_of,
                            result.max_delta, result.group_size) for i in left])


def _group_of(number: int, places: Sequence[int], delta: float, named: _Named) -> MatchGroup:
    """A group of entries by their places. A tube of it has a record with
    nothing but its name: what it is of, its place says."""
    return MatchGroup(
        number=number, delta=delta,
        records=[TubeRecord(lamp_id=named[place], timestamp="", an=0, ia=0, s=0, r=0,
                            entry={_PLACE_KEY: place}) for place in places])


def entries_of_group(group: MatchGroup) -> List[int]:
    """The entries a group of a curve match is made of, by their index."""
    return [index for record in group.records
            for index in ((record.entry or {}).get(_PLACE_KEY),)
            if index is not None]


def _curve_strengths(n: int, pair_info: PairInfo) -> List[float]:
    """How strong each entry of a curve match is: by how much it draws more
    than the others on the average, each compared where both were measured."""
    strengths = []
    for i in range(n):
        leads = [pair_info[(i, j)].lead * (1.0 if i < j else -1.0)
                 for j in range(n)
                 if j != i and pair_info[(i, j)].apart is None]
        strengths.append(sum(leads) / len(leads) if leads else 0.0)
    return strengths


def _say_section_deltas(groups: List[MatchGroup], pair_info: PairInfo,
                        anchor: Optional[int] = None) -> None:
    """Tubes compared section by section: the largest distance of the
    tubes of each group on each section (``MatchGroup.section_deltas``).
    With an anchor — each ranked tube against the anchor."""
    for group in groups:
        members = entries_of_group(group)
        if anchor is not None:
            members = [anchor, *members]
        group.section_deltas = widest_by_section(
            members, lambda one, other: pair_info[(one, other)].sections or {})


def _why_left(
    index: int,
    others: Sequence[int],
    pair_info: PairInfo,
    named: _Named,
    group_of: Dict[int, int],
    max_delta: float,
    group_size: int,
) -> Tuple[WhyLeft, Optional[int]]:
    """Why an entry of a curve match stands in no group, and the entry it
    came the nearest to: of those it was compared with, the closest; of
    those it could not be, the one that lacked the least. An entry without a
    curve of its own has no nearest."""
    compared = [(pair_info[(index, j)].distance, j) for j in others
                if pair_info[(index, j)].apart is None]
    if compared:
        distance, j = min(compared)
        company = sum(1 for _distance, other in compared if other not in group_of)
        return WhyLeft(why_beside(distance, max_delta, group_size, company),
                       named[j], distance, group_of.get(j)), j
    if index in named.curveless:
        return WhyLeft(APART_NO_CURVES), None
    if not others:
        return WhyLeft(EMPTY_TOO_FEW), None

    def lacked(j: int) -> Tuple[int, int]:
        return APART_REASONS.index(pair_info[(index, j)].apart or ""), -j

    j = max(others, key=lacked)
    return WhyLeft(pair_info[(index, j)].apart or "", named[j]), j


# ── A match after some of its entries were taken away ────────────────

def curves_without_the_gone(
    result: CurveMatchResult,
    there: Callable[[int], bool],
    name: Callable[[int], str],
) -> Optional[CurveMatchResult]:
    """A curve match after some of the entries it was made of were taken
    away: ``match_result.without_the_gone`` for the indices it goes by.
    ``name`` — what the match called an entry."""
    def gone(index: int) -> bool:
        return not there(index)

    if result.anchor_idx is not None and gone(result.anchor_idx):
        return None
    everybody = [index for group in result.groups
                 for index in entries_of_group(group)]
    if not any(map(gone, everybody + result.unmatched)):
        return result
    groups, left = _after_the_removal(
        result.groups, left_with_reasons(result), entries_of_group, gone, name)
    if not groups and not left:
        return None
    # the one an entry came the nearest to goes with what was said of it
    before = dict(zip(result.unmatched, result.why_left))
    return replace(
        result, groups=groups, unmatched=[index for index, _why in left],
        why_left=[(why, before[index][1] if index in before
                   and before[index][0] is why else None)
                  for index, why in left])
