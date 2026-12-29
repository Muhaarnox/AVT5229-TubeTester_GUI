"""Groups out of a matrix of distances: pairs, and groups of three and more.

It is told how far apart the items are, and nothing of what they are: 0 — the
same, infinity — two that cannot be compared. The tubes of Health
(``tube_matching``) and the curves of Compare (``curve_matching``) are both
grouped here.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

# ── Pair-matching algorithm choices ──────────────────────────────────
# ``greedy`` is the default: pick the globally tightest unused pair
# first, repeat. Ideal for "pick K best pairs from a box of tubes,
# return the rest" — guarantees that no closer pair is left
# unpaired. ``optimal`` leaves the fewest tubes unpaired and, among
# such pairings, minimises the sum of distances — best when every tube
# must end up in some pair within ``max_delta``.
PAIR_ALGORITHM_GREEDY = "greedy"
PAIR_ALGORITHM_OPTIMAL = "optimal"
PAIR_ALGORITHMS = (PAIR_ALGORITHM_GREEDY, PAIR_ALGORITHM_OPTIMAL)
DEFAULT_PAIR_ALGORITHM = PAIR_ALGORITHM_GREEDY

# ── How groups of three and more are made ────────────────────────────
#   least_spread — the whole pool is shared out at once: as many groups as
#                  can be made, and of such divisions the one whose groups
#                  are the closest together. No group is paid for by the
#                  others.
#   best_first   — the closest group there is, then the closest of the
#                  tubes left, and so on. What is left in the end are the
#                  ends of the pool, its weakest and its strongest tubes:
#                  they make a group only while it is no worse than the
#                  worst one of the other rule, and are left over else.
# By neither do the weakest tube of a pool and the strongest stand in one
# group while there is another one to be made.
GROUP_RULE_LEAST_SPREAD = "least_spread"
GROUP_RULE_BEST_FIRST = "best_first"
GROUP_RULES = (GROUP_RULE_LEAST_SPREAD, GROUP_RULE_BEST_FIRST)
DEFAULT_GROUP_RULE = GROUP_RULE_LEAST_SPREAD

PAIRS_OF_A_QUAD = 2      # a group of four goes into a stage as two pairs

# ── module local constants ──
# The package the optimal pairing is computed with. It is imported
# where the pairing runs (the import takes half a second); that it is
# installed is checked here, with every other requirement of the
# program, and not at the click that asks for a pairing.
_PAIRING_PACKAGE = "networkx"
if importlib.util.find_spec(_PAIRING_PACKAGE) is None:
    raise ImportError(
        f"{_PAIRING_PACKAGE} is not installed — it is a requirement of "
        "the program (pip install -r requirements.txt)")
# Distances are counted in whole steps of this size for the optimal
# pairing: the algorithm is exact in integers, and on floating-point
# weights it may settle for a pairing that is slightly worse.
_PAIRING_QUANTUM = 1e-6
# Two sums of distances this close are one: taken in another order, the same
# distances add up to another last digit, and a search that took it for a
# gain would go round in circles.
_SAME_SPREAD = 1e-9
# From how many ends of a pool a division is started: the furthest two items,
# the furthest two of the rest, and so on.
_STARTS = 3

# The groups made, each with the distance of the furthest two of it, and the
# items in none of them; an item is its place in the matrix.
Grouping = Tuple[List[Tuple[List[int], float]], List[int]]


def group_by_distance_matrix(
    dist: List[List[float]],
    group_size: int = 2,
    max_delta: float = 0.0,
    algorithm: str = DEFAULT_PAIR_ALGORITHM,
    rule: str = DEFAULT_GROUP_RULE,
    strength: Optional[Sequence[float]] = None,
) -> Grouping:
    """Group items by pre-computed distance matrix.

    This is the shared core for both Health (Ia/S/R metric) and
    Compare (curve match_pct metric) tab matching.

    Args:
        dist: NxN distance matrix (0 = identical, inf = incomparable)
        group_size: 2 (pairs), 4 (quads), etc.
        max_delta: max allowed distance (0 = no limit)
        algorithm: pair selection strategy for ``group_size == 2`` —
            ``"greedy"`` (default, tightest-first) or ``"optimal"``
            (fewest tubes left over, then minimum sum of distances).
        rule: how groups of three and more are made, one of
            ``GROUP_RULES``. Each of the two is of its sizes alone.
        strength: how strong each item is, on any scale: the weakest and
            the strongest of those that can be compared are kept out of one
            group of three and more. Without it no two are told apart so.
    """
    n = len(dist)
    if n < group_size:
        return [], list(range(n))
    if group_size == 2:
        return _group_pairs_from_matrix(dist, n, max_delta, algorithm)
    return _group_n_from_matrix(dist, n, group_size, max_delta, rule, strength)


def best_split_into_pairs(
    members: Sequence[object],
    distance: Callable[[object, object], Optional[float]],
) -> Optional[List[Tuple[object, object]]]:
    """A group of FOUR as the two pairs to put into the two arms of a
    stage: of the three ways to split it, the one whose worse pair is
    the best, the sum of the two deltas breaking a tie. ``distance``
    gives the delta of two members, None when the two cannot be
    compared. None for a group of another size or with no split whose
    pairs can both be compared."""
    if len(members) != PAIRS_OF_A_QUAD * 2:
        return None
    first = members[0]
    best: Optional[Tuple[Tuple[float, float], List[Tuple]]] = None
    for partner in members[1:]:
        rest = [m for m in members[1:] if m is not partner]
        deltas = [distance(first, partner), distance(rest[0], rest[1])]
        if any(delta is None for delta in deltas):
            continue
        key = (max(deltas), sum(deltas))
        if best is None or key < best[0]:
            best = (key, [(first, partner), (rest[0], rest[1])])
    return None if best is None else best[1]


# ── Pairs ────────────────────────────────────────────────────────────

def _group_pairs_from_matrix(
    dist: List[List[float]],
    n: int,
    max_delta: float,
    algorithm: str = DEFAULT_PAIR_ALGORITHM,
) -> Grouping:
    """Pair grouping on distance matrix by one of ``PAIR_ALGORITHMS``."""
    if algorithm == PAIR_ALGORITHM_GREEDY:
        return _group_pairs_greedy(dist, n, max_delta)
    if algorithm == PAIR_ALGORITHM_OPTIMAL:
        return _group_pairs_optimal(dist, n, max_delta)
    raise ValueError(
        f"Unknown pair algorithm {algorithm!r}; "
        f"expected one of {PAIR_ALGORITHMS}"
    )


def _group_pairs_greedy(dist: List[List[float]], n: int, max_delta: float) -> Grouping:
    """Tightest-first greedy matching.

    Enumerates all C(n, 2) pairs, sorts by distance ascending, and
    forms pairs in order while both endpoints are unused and the
    distance is within ``max_delta``. Once a pair exceeds the limit
    every subsequent pair would too (already sorted), so we stop
    early. Unmatched tubes return to the unmatched list.

    Compared to the optimal pairing: this never sacrifices a tight
    pair for a smaller sum, so the picked pairs are individually as close as
    possible. Total sum may be worse and more tubes may end up
    unmatched.
    """
    edges = sorted((d, i, j) for i in range(n) for j, d in enumerate(dist[i][i + 1:], start=i + 1)
                   if not math.isinf(d))
    groups: List[Tuple[List[int], float]] = []
    matched: Set[int] = set()
    for d, i, j in edges:
        if max_delta > 0 and d > max_delta:
            break  # remaining edges are all worse
        if i in matched or j in matched:
            continue
        groups.append(([i, j], d))
        matched.update((i, j))
    return groups, [i for i in range(n) if i not in matched]


def _group_pairs_optimal(dist: List[List[float]], n: int, max_delta: float) -> Grouping:
    """Sum-optimal pairing: of all pairings that leave the fewest
    tubes unpaired, the one with the smallest sum of distances. A pair
    is two tubes that can be compared (a finite distance) and stand
    within ``max_delta``; a tube is in one pair at most.

    This is a matching in a general graph (Edmonds' blossom algorithm,
    ``networkx.max_weight_matching``). The assignment problem it is
    easily mistaken for answers with a permutation, not with pairs:
    three tubes close to each other come back as a cycle — three
    "pairs" that share their tubes.
    """
    # half a second of import, paid by the first pairing asked for
    from networkx import Graph, max_weight_matching

    allowed = [
        (i, j, round(dist[i][j] / _PAIRING_QUANTUM))
        for i in range(n) for j in range(i + 1, n)
        if math.isfinite(dist[i][j])
        and not (max_delta > 0 and dist[i][j] > max_delta)]
    if not allowed:
        return [], list(range(n))
    # the largest weight goes to the smallest distance, and every
    # weight is positive: no pair is worth leaving out
    ceiling = max(steps for _, _, steps in allowed) + 1
    graph = Graph()
    graph.add_weighted_edges_from(
        (i, j, ceiling - steps) for i, j, steps in allowed)
    pairs = sorted(
        (tuple(sorted(pair)) for pair in max_weight_matching(
            graph, maxcardinality=True)),
        key=lambda pair: (dist[pair[0]][pair[1]], pair))

    groups = [([i, j], dist[i][j]) for i, j in pairs]
    matched = {index for pair in pairs for index in pair}
    return groups, [i for i in range(n) if i not in matched]


# ── Groups of three and more ─────────────────────────────────────────

def _group_n_from_matrix(
    dist: List[List[float]],
    n: int,
    group_size: int,
    max_delta: float,
    rule: str = DEFAULT_GROUP_RULE,
    strength: Optional[Sequence[float]] = None,
) -> Grouping:
    """Groups of ``group_size`` out of N items by one of ``GROUP_RULES``.

    The items are first told apart into sets that can be compared at
    all: a finite distance joins two items, and tubes of another type,
    or measured in another connection, make a set of their own. A group
    is formed inside one set — never across two.

    Every two items of a group are within ``max_delta`` of each other;
    one that is out of reach of its neighbours costs them no group, the
    next one takes its place. Infinity means "cannot be compared" and
    never groups, also with the ``max_delta`` filter off.
    """
    if rule not in GROUP_RULES:
        raise ValueError(f"Unknown rule of groups {rule!r}; "
                         f"expected one of {GROUP_RULES}")
    # (every finite distance is within the largest number, infinity is not)
    reach = max_delta if max_delta > 0 else sys.float_info.max
    groups: List[Tuple[List[int], float]] = []
    unmatched: List[int] = []
    for members in _comparable_sets(dist, n):
        pool = _Pool(dist, members, group_size, reach, strength)
        found, left = pool.shared_out()
        if found and rule == GROUP_RULE_BEST_FIRST:
            found, left = pool.closest_first(
                max(pool.width(group) for group in found),
                ends_together=any(map(pool.holds_both_ends, found)))
        groups.extend((sorted(group), pool.width(group)) for group in found)
        unmatched.extend(left)
    groups.sort(key=lambda group: (group[1], group[0]))
    return groups, sorted(unmatched)


def _comparable_sets(dist: List[List[float]], n: int) -> List[List[int]]:
    """The items of a distance matrix as sets joined by finite
    distances, each in rising order of its items, the sets in the order
    of their first item."""
    seen: Set[int] = set()
    sets: List[List[int]] = []
    for start in range(n):
        if start in seen:
            continue
        members, frontier = [start], [start]
        seen.add(start)
        while frontier:
            here = frontier.pop()
            for other in range(n):
                if other not in seen and not math.isinf(dist[here][other]):
                    seen.add(other)
                    members.append(other)
                    frontier.append(other)
        sets.append(sorted(members))
    return sets


# How far apart the items of a group are: whether it holds both ends of its
# pool, the furthest two of it, all of its pairs together. In that order two
# divisions of a pool are compared.
_Spread = Tuple[int, float, float]
_NO_SPREAD: _Spread = (0, 0.0, 0.0)


def _together(spreads: Iterable[_Spread]) -> _Spread:
    with_the_ends, widest, total = _NO_SPREAD
    for spread in spreads:
        with_the_ends += spread[0]
        widest += spread[1]
        total += spread[2]
    return with_the_ends, widest, total


def _closer(new: _Spread, old: _Spread) -> bool:
    for one, other in zip(new, old):
        if abs(one - other) > _SAME_SPREAD:
            return one < other
    return False


class _Pool:
    """Items that can be compared, to be made groups of ``size`` of, no two
    of a group further apart than ``reach``. Its ends are the weakest item of
    it and the strongest, where no two others are further apart: of five tubes
    at 48 mA, one with a worn slope, the ends were two of the four that belong
    together, and the worn one stood in the place of the second."""

    def __init__(self, dist: List[List[float]], members: List[int],
                 size: int, reach: float,
                 strength: Optional[Sequence[float]] = None) -> None:
        self._dist = dist
        self._members = members
        self._size = size
        self._reach = reach
        furthest = max((dist[i][j] for i in members for j in members
                        if math.isfinite(dist[i][j])), default=0.0)
        # two that cannot be compared are further apart than any that can
        self._beyond = 2.0 * furthest
        self._by_strength: List[int] = [] if strength is None else sorted(
            members, key=lambda item: (strength[item], item))
        self._ends: Set[int] = set()
        if self._by_strength:
            weakest, strongest = self._by_strength[0], self._by_strength[-1]
            if strength[weakest] < strength[strongest] and dist[weakest][strongest] >= furthest - _SAME_SPREAD:
                self._ends = {weakest, strongest}

    def holds_both_ends(self, group: Sequence[int]) -> bool:
        return bool(self._ends) and self._ends.issubset(group)

    def width(self, group: Sequence[int]) -> float:
        """The distance of the furthest two of a group."""
        return max(self._dist[one][other] for at, one in enumerate(group)
                   for other in group[at + 1:])

    def spread(self, group: Sequence[int]) -> Optional[_Spread]:
        """None for a group with two items out of reach of each other."""
        widest = total = 0.0
        for at, one in enumerate(group):
            row = self._dist[one]
            for other in group[at + 1:]:
                if not row[other] <= self._reach:
                    return None
                total += row[other]
                widest = max(widest, row[other])
        return int(self.holds_both_ends(group)), widest, total

    def shared_out(self) -> Tuple[List[List[int]], List[int]]:
        """The division into the most groups, and of such divisions the one
        with the least sum of their widths that keeps the ends of the pool
        apart. The least sum alone need not: a distance is a share of the mean
        of the two compared, and a wide pool may have it with the weakest item
        and the strongest in one group.

        Looked for, not proved: all the divisions are far too many to try.
        The items are put in the order of their strength, and in that from
        one end of the pool to the other by the distances, and cut into groups
        there the best way they can be: the answer is never worse than the
        items sorted by strength and counted off. Then two items of different
        groups, or one of a group and one left over, change places for as long
        as that brings the sum down, and what is left over makes another group
        if it can. The closest groups there are, one after another, are one
        more start, and the best of the divisions is kept. Beside the exact
        answer, on pools small enough to have one, it is seldom another.
        """
        orders = self._orders_across()
        if self._by_strength:
            orders.append(self._by_strength)
        starts = [self._cut_the_best_way(order) for order in orders]
        starts.append(self.closest_first(self._reach, ends_together=True))
        best: Optional[_Division] = None
        for groups, left in starts:
            division = _Division(self, groups, left)
            division.let_items_change_places()
            while (more := self._closest(division.left, self._reach)) is not None:
                division.take(more)
                division.let_items_change_places()
            if best is None or division.is_better_than(best):
                best = division
        assert best is not None      # there is always an order to cut
        return best.in_order(), best.left

    def closest_first(self, reach: float, ends_together: bool,
                      ) -> Tuple[List[List[int]], List[int]]:
        """The closest group of the pool, the closest of those left, and so
        on, while there is one within ``reach`` — and, unless
        ``ends_together``, one without both ends of the pool."""
        groups: List[List[int]] = []
        left = list(self._members)
        while True:
            group = self._closest(left, reach, ends_together)
            if group is None:
                return groups, left
            groups.append(group)
            left = [item for item in left if item not in group]

    def _closest(self, items: Sequence[int], reach: float,
                 ends_together: bool = True) -> Optional[List[int]]:
        """The group whose two furthest are the closest there is, of equals
        the one whose pairs are the closest together. None without one within
        ``reach``.

        The items are joined pair by pair, the closest pair first: the first
        of them joined every one to every other are that group."""
        dist = self._dist
        pairs = sorted((dist[i][j], i, j) for at, i in enumerate(items)
                       for j in items[at + 1:] if dist[i][j] <= reach
                       and (ends_together or {i, j} != self._ends))
        if not pairs:
            return None
        search = _JoinedPairByPair(dist, self._size, items, closest=pairs[0][0])
        closed_at = math.inf
        for distance, one, other in pairs:
            if distance > closed_at:
                break
            search.join(one, other)
            if search.group is not None:
                closed_at = min(closed_at, distance)
        return search.group

    def _orders_across(self) -> List[List[int]]:
        """The items in their order from one end of the pool to the other:
        where each stands on the line between the two follows from its
        distances to them. An order for each pair of ends (``_STARTS``)."""
        def apart(i: int, j: int) -> float:
            distance = self._dist[i][j]
            return distance if math.isfinite(distance) else self._beyond

        ends = list(self._members)
        orders: List[List[int]] = []
        while len(ends) > 1 and len(orders) < _STARTS:
            length, one, other = max(
                ((apart(i, j), i, j) for at, i in enumerate(ends)
                 for j in ends[at + 1:]),
                key=lambda pair: (pair[0], -pair[1], -pair[2]))
            if length <= 0:
                break
            orders.append(sorted(
                self._members, key=lambda i, a=one, b=other: (
                    (apart(i, a) ** 2 - apart(i, b) ** 2) / length, i)))
            ends = [item for item in ends if item not in (one, other)]
        return orders or [list(self._members)]

    def _cut_the_best_way(
            self, order: List[int]) -> Tuple[List[List[int]], List[int]]:
        """Neighbours in an order taken together: the most groups, then the
        least spread; the items that hurt the most are left out. From the
        last item back, each place knows the best that can be made from it
        on."""
        size = self._size
        ahead: List[Tuple[int, _Spread, bool]] = [
            (0, _NO_SPREAD, False)] * (len(order) + 1)
        for at in range(len(order) - 1, -1, -1):
            choice = (ahead[at + 1][0], ahead[at + 1][1], False)
            spread = (self.spread(order[at:at + size])
                      if at + size <= len(order) else None)
            if spread is not None:
                groups, rest, _taken = ahead[at + size]
                taken = (groups - 1, _together((spread, rest)), True)
                if taken[:2] < choice[:2]:
                    choice = taken
            ahead[at] = choice
        found: List[List[int]] = []
        left: List[int] = []
        at = 0
        while at < len(order):
            if ahead[at][2]:
                found.append(order[at:at + size])
                at += size
            else:
                left.append(order[at])
                at += 1
        return found, left


class _JoinedPairByPair:
    """The closest group among items joined two at a time. A group is found
    once every one of it is joined to every other; what cannot come closer
    together than the one found already is not followed up — of tubes that
    read the same every handful is as good."""

    def __init__(self, dist: List[List[float]], size: int, items: Sequence[int],
                 closest: float) -> None:
        self._dist = dist
        self._size = size
        self._closest = closest         # no two items are closer than this
        self._joined: Dict[int, Set[int]] = {item: set() for item in items}
        self._total = math.inf          # all the pairs of the group found
        self.group: Optional[List[int]] = None

    def join(self, one: int, other: int) -> None:
        self._joined[one].add(other)
        self._joined[other].add(one)
        self._fill([one, other], self._dist[one][other],
                   self._joined[one] & self._joined[other])

    def _fill(self, group: List[int], total: float, common: Set[int]) -> None:
        """The groups that hold this one, its pairs *total* apart together,
        and the rest of *common*: the items joined to every one of it."""
        size, dist = self._size, self._dist
        missing = (size * (size - 1) - len(group) * (len(group) - 1)) // 2
        if total + missing * self._closest > self._total - _SAME_SPREAD:
            return
        if len(group) == size:
            self._total, self.group = total, sorted(group)
            return
        for item in sorted(common):
            self._fill(group + [item],
                       total + sum(dist[item][other] for other in group),
                       {other for other in common
                        if other > item and other in self._joined[item]})


class _Division:
    """A pool shared out: its groups, the items in none, and how far apart
    the items of each group are."""

    def __init__(self, pool: _Pool, groups: List[List[int]], left: List[int]) -> None:
        self._pool = pool
        self.groups = groups
        self.left = left
        self._spreads = [pool.spread(group) or _NO_SPREAD for group in groups]

    def take(self, group: List[int]) -> None:
        """One more group, of items left over."""
        self.groups.append(group)
        self._spreads.append(self._pool.spread(group) or _NO_SPREAD)
        self.left = [item for item in self.left if item not in group]

    def in_order(self) -> List[List[int]]:
        return sorted(sorted(group) for group in self.groups)

    def is_better_than(self, other: "_Division") -> bool:
        """More groups; of as many the closer ones; of as close ones those
        that stand higher in the list, so that the answer does not hang on
        which start found it."""
        if len(self.groups) != len(other.groups):
            return len(self.groups) > len(other.groups)
        one, another = _together(self._spreads), _together(other._spreads)
        if _closer(one, another) or _closer(another, one):
            return _closer(one, another)
        return self.in_order() < other.in_order()

    def let_items_change_places(self) -> None:
        """One of a group with one left over, two of two groups — for as long
        as the groups come closer together by it."""
        changed = True
        while changed:
            changed = False
            for a, group in enumerate(self.groups):
                for i in range(len(group)):
                    changed |= self._with_one_left_over(a, i)
                    changed |= self._with_one_of_another_group(a, i)

    def _with_one_left_over(self, a: int, i: int) -> bool:
        changed, group = False, self.groups[a]
        for k, item in enumerate(self.left):
            spread = self._with_another(group, i, item)
            if spread is not None and _closer(spread, self._spreads[a]):
                self.left[k], group[i] = group[i], item
                self._spreads[a], changed = spread, True
        return changed

    def _with_one_of_another_group(self, a: int, i: int) -> bool:
        changed, group, spreads = False, self.groups[a], self._spreads
        for b in range(a + 1, len(self.groups)):
            twin = self.groups[b]
            for j in range(len(twin)):
                one = self._with_another(group, i, twin[j])
                other = self._with_another(twin, j, group[i]) if one is not None else None
                if one is None or other is None:
                    continue
                if _closer(_together((one, other)), _together((spreads[a], spreads[b]))):
                    group[i], twin[j] = twin[j], group[i]
                    spreads[a], spreads[b] = one, other
                    changed = True
        return changed

    def _with_another(self, group: List[int], at: int, item: int) -> Optional[_Spread]:
        """The spread of a group with *item* in the place *at*."""
        return self._pool.spread(group[:at] + [item] + group[at + 1:])
