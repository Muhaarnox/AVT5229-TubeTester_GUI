"""The "optimal" pairing puts every tube into one pair at most.

It was solved as an assignment: each tube is given a partner, and the
answer is a permutation. On a symmetric matrix a permutation need not
be made of pairs — three tubes close to each other came back as a cycle,
"paired" A with B, B with C and C with A, and the table showed one tube
in two pairs. Pairing is a matching in a general graph: of all pairings
that leave the fewest tubes unpaired, the one with the smallest sum of
distances. Here it is checked against the answer found by trying every
pairing.
"""

from __future__ import annotations

import importlib.util
import math
import random
import runpy
from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import pytest

import lm19.match_groups as match_groups
from lm19.tube_matching import (
    PAIR_ALGORITHM_GREEDY,
    PAIR_ALGORITHM_OPTIMAL,
    TubeRecord,
    group_by_distance_matrix,
    group_pairs,
)

INF = float("inf")
# sizes small enough to try every pairing, large enough for the cycles
# the old solution fell for (and for cycles inside cycles)
SIZES = (2, 3, 4, 5, 6, 7, 8, 9, 10)
CASES_PER_SIZE = 40
# the random cases a property is checked on are not fewer than this
_FEWEST_RANDOM_CASES = 360
# how many failing cases a failed property names
_FAILURES_SHOWN = 5
# the time a test over all the random cases may take, in seconds
_RANDOM_CASES_TIMEOUT_S = 120
Matrix = List[List[float]]


def _matrix(n: int, rng: random.Random, *, hole_share: float = 0.0,
            whole: bool = False) -> Matrix:
    """A symmetric matrix of distances; ``hole_share`` of the pairs
    cannot be compared; ``whole`` — small whole numbers, full of ties."""
    dist = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < hole_share:
                value = INF
            elif whole:
                value = float(rng.randint(1, 4))
            else:
                value = round(rng.uniform(0.1, 30.0), 3)
            dist[i][j] = dist[j][i] = value
    return dist


def _best_by_trying_everything(dist: Matrix, max_delta: float,
                               ) -> Tuple[int, float]:
    """(most pairs possible, smallest sum of distances with that many)."""
    n = len(dist)

    def allowed(i: int, j: int) -> bool:
        return math.isfinite(dist[i][j]) and not (
            max_delta > 0 and dist[i][j] > max_delta)

    @lru_cache(maxsize=None)
    def best(left: Tuple[int, ...]) -> Tuple[int, float]:
        if len(left) < 2:
            return 0, 0.0
        first, rest = left[0], left[1:]
        # the first tube is left alone, or paired with one of the rest
        found = best(rest)
        for k, other in enumerate(rest):
            if not allowed(first, other):
                continue
            pairs, total = best(rest[:k] + rest[k + 1:])
            candidate = (pairs + 1, total + dist[first][other])
            if (candidate[0], -candidate[1]) > (found[0], -found[1]):
                found = candidate
        return found

    return best(tuple(range(n)))


def _pair(dist: Matrix, max_delta: float = 0.0,
          algorithm: str = PAIR_ALGORITHM_OPTIMAL,
          ) -> Tuple[List[Tuple[List[int], float]], List[int]]:
    return group_by_distance_matrix(
        dist, group_size=2,
        max_delta=max_delta, algorithm=algorithm)


def _check_is_a_pairing(dist: Matrix, max_delta: float,
                        groups: Sequence, unmatched: Sequence[int]) -> None:
    used = [index for indices, _ in groups for index in indices]
    assert len(used) == len(set(used)), "a tube stands in two pairs"
    assert sorted(used + list(unmatched)) == list(range(len(dist)))
    assert list(unmatched) == sorted(unmatched)
    for (i, j), delta in groups:
        assert i < j
        assert delta == dist[i][j] and math.isfinite(delta)
        if max_delta > 0:
            assert delta <= max_delta
    assert [delta for _, delta in groups] == sorted(
        delta for _, delta in groups)


def _cases(**kind: object) -> List[Tuple[int, int]]:
    return [(n, seed) for n in SIZES for seed in range(CASES_PER_SIZE)]


def _every_case(check: Callable[[int, int], None]) -> None:
    """Run ``check(size, seed)`` on every random case and name the cases
    it fails on — the size and the seed give the matrix back.

    The cases are one test, not an item each: a thousand items of one
    property tell nothing more than its failing cases do."""
    cases = _cases()
    failed = []
    for n, seed in cases:
        try:
            check(n, seed)
        except AssertionError as error:
            failed.append(f"n={n} seed={seed}: {error}")
    assert not failed, (
        f"{len(failed)} of {len(cases)} cases fail; the first of them:\n"
        + "\n".join(failed[:_FAILURES_SHOWN]))


class TestThreeTubesMakeOnePair:
    """The case the pairing was found wrong on."""

    DIST = [[0.0, 1.0, 1.2], [1.0, 0.0, 1.1], [1.2, 1.1, 0.0]]

    def test_one_pair_and_one_tube_left(self) -> None:
        groups, unmatched = _pair(self.DIST)
        assert groups == [([0, 1], 1.0)]
        assert unmatched == [2]

    def test_through_the_records_of_the_health_tab(self) -> None:
        records = [TubeRecord(lamp_id=name, timestamp="2026-11-28T10:00:00",
                              an=1, ia=ia, s=s, r=10.0)
                   for name, ia, s in (("L9", 40.0, 10.0), ("T1", 40.5, 10.1),
                                       ("T2", 41.2, 10.3))]
        result = group_pairs(records, algorithm=PAIR_ALGORITHM_OPTIMAL)
        paired = [r.lamp_id for g in result.groups for r in g.records]
        assert len(result.groups) == 1 and len(paired) == len(set(paired))
        assert len(result.unmatched) == 1
        assert {r.lamp_id for r in result.unmatched} | set(paired) == {
            "L9", "T1", "T2"}

    def test_two_triangles_are_two_pairs_and_two_tubes(self) -> None:
        # two clusters of three, far from each other: an assignment
        # answers with two cycles of three
        near, far = 1.0, 50.0
        dist = [[0.0 if i == j else (near + 0.01 * (i + j)
                                     if i // 3 == j // 3 else far + i + j)
                 for j in range(6)] for i in range(6)]
        groups, unmatched = _pair(dist, max_delta=5.0)
        _check_is_a_pairing(dist, 5.0, groups, unmatched)
        assert len(groups) == 2 and len(unmatched) == 2


# Three hundred and sixty matrices a test, each compared with the
# pairing found by trying every pairing: seconds together, and more
# beside the other workers of a parallel run.
@pytest.mark.timeout(_RANDOM_CASES_TIMEOUT_S)
class TestItIsThePairingFoundByTryingEveryPairing:

    def test_the_random_cases_are_all_there(self) -> None:
        """The tests below walk them: a walk over nothing passes."""
        cases = _cases()
        assert len(cases) == len(set(cases)) == len(SIZES) * CASES_PER_SIZE
        assert len(cases) >= _FEWEST_RANDOM_CASES
        assert min(SIZES) == 2 and max(SIZES) >= 10

    def test_a_case_that_fails_is_named(self) -> None:
        def check(n: int, seed: int) -> None:
            assert (n, seed) != (3, 7), "the one that fails"

        with pytest.raises(AssertionError) as caught:
            _every_case(check)
        told = str(caught.value)
        assert told.startswith(f"1 of {len(_cases())} cases fail")
        assert "n=3 seed=7: the one that fails" in told

    def test_every_pair_allowed(self) -> None:
        def check(n: int, seed: int) -> None:
            dist = _matrix(n, random.Random(1000 * n + seed))
            groups, unmatched = _pair(dist)
            _check_is_a_pairing(dist, 0.0, groups, unmatched)
            pairs, total = _best_by_trying_everything(dist, 0.0)
            assert len(groups) == pairs == n // 2
            assert sum(delta for _, delta in groups) == pytest.approx(
                total, abs=1e-6)

        _every_case(check)

    def test_pairs_that_cannot_be_compared_and_a_limit(self) -> None:
        def check(n: int, seed: int) -> None:
            rng = random.Random(7000 * n + seed)
            dist = _matrix(n, rng, hole_share=0.3)
            max_delta = rng.choice([0.0, 8.0, 15.0, 22.0])
            groups, unmatched = _pair(dist, max_delta)
            _check_is_a_pairing(dist, max_delta, groups, unmatched)
            pairs, total = _best_by_trying_everything(dist, max_delta)
            assert len(groups) == pairs
            assert sum(delta for _, delta in groups) == pytest.approx(
                total, abs=1e-6)

        _every_case(check)

    def test_distances_full_of_ties(self) -> None:
        def check(n: int, seed: int) -> None:
            rng = random.Random(3000 * n + seed)
            dist = _matrix(n, rng, hole_share=0.2, whole=True)
            max_delta = rng.choice([0.0, 2.0, 3.0])
            groups, unmatched = _pair(dist, max_delta)
            _check_is_a_pairing(dist, max_delta, groups, unmatched)
            pairs, total = _best_by_trying_everything(dist, max_delta)
            assert (len(groups), sum(delta for _, delta in groups)) == (
                pairs, pytest.approx(total, abs=1e-6))

        _every_case(check)


class TestTheLimitActsBeforeThePairsAreChosen:

    def test_a_pairing_within_the_limit_is_found_not_filtered(self) -> None:
        # the smallest sum pairs 0-1 (1) and 2-3 (9): over a limit of 8
        # the second pair goes. Within the limit everyone can be paired:
        # 0-2 (5) and 1-3 (6).
        dist = [[0.0, 1.0, 5.0, 7.5],
                [1.0, 0.0, 7.0, 6.0],
                [5.0, 7.0, 0.0, 9.0],
                [7.5, 6.0, 9.0, 0.0]]
        assert [indices for indices, _ in _pair(dist)[0]] == [[0, 1], [2, 3]]
        groups, unmatched = _pair(dist, max_delta=8.0)
        assert [indices for indices, _ in groups] == [[0, 2], [1, 3]]
        assert unmatched == []

    def test_more_pairs_come_before_a_smaller_sum(self) -> None:
        # 1-2 is by far the closest pair, but taking it leaves 0 and 3
        # with nobody: two pairs are worth more than one tight one
        dist = [[0.0, 6.0, INF, INF],
                [6.0, 0.0, 0.5, INF],
                [INF, 0.5, 0.0, 7.0],
                [INF, INF, 7.0, 0.0]]
        groups, unmatched = _pair(dist)
        assert [indices for indices, _ in groups] == [[0, 1], [2, 3]]
        assert unmatched == []
        # the tightest-first pairing answers the other question
        greedy, left = _pair(dist, algorithm=PAIR_ALGORITHM_GREEDY)
        assert [indices for indices, _ in greedy] == [[1, 2]]
        assert left == [0, 3]

    def test_a_pair_exactly_at_the_limit_is_within_it(self) -> None:
        dist = [[0.0, 8.0], [8.0, 0.0]]
        assert _pair(dist, max_delta=8.0)[0] == [([0, 1], 8.0)]
        assert _pair(dist, max_delta=7.999)[0] == []


class TestNothingToPair:

    def test_tubes_that_cannot_be_compared_stay_alone(self) -> None:
        dist = [[0.0, INF, INF], [INF, 0.0, INF], [INF, INF, 0.0]]
        assert _pair(dist) == ([], [0, 1, 2])

    def test_everything_over_the_limit(self) -> None:
        dist = [[0.0, 9.0], [9.0, 0.0]]
        assert _pair(dist, max_delta=1.0) == ([], [0, 1])

    def test_a_distance_that_is_no_number_is_no_pair(self) -> None:
        nan = float("nan")
        dist = [[0.0, nan, 2.0], [nan, 0.0, 3.0], [2.0, 3.0, 0.0]]
        groups, unmatched = _pair(dist)
        assert groups == [([0, 2], 2.0)] and unmatched == [1]


class TestALargeBox:
    """Too many tubes to try every pairing: the properties that can
    still be checked."""

    N = 61

    @pytest.fixture(scope="class")
    def box(self) -> Matrix:
        return _matrix(self.N, random.Random(2026), hole_share=0.1)

    def test_every_tube_once_and_one_left_over(self, box: Matrix) -> None:
        groups, unmatched = _pair(box)
        _check_is_a_pairing(box, 0.0, groups, unmatched)
        assert len(groups) == self.N // 2 and len(unmatched) == 1

    def test_the_sum_is_not_above_that_of_the_greedy_pairing(
        self, box: Matrix,
    ) -> None:
        optimal, _ = _pair(box)
        greedy, _ = _pair(box, algorithm=PAIR_ALGORITHM_GREEDY)
        assert len(optimal) >= len(greedy)
        if len(optimal) == len(greedy):
            assert sum(d for _, d in optimal) <= sum(
                d for _, d in greedy) + 1e-6

    def test_no_exchange_of_two_pairs_makes_it_better(
        self, box: Matrix,
    ) -> None:
        groups, _ = _pair(box)
        for a in range(len(groups)):
            for b in range(a + 1, len(groups)):
                (i, j), (k, m) = groups[a][0], groups[b][0]
                now = box[i][j] + box[k][m]
                for other in (box[i][k] + box[j][m], box[i][m] + box[j][k]):
                    assert not other < now - 1e-6


class TestThePackageItIsComputedWith:

    def test_the_package_checked_is_the_one_the_pairing_imports(
        self,
    ) -> None:
        import ast
        import inspect

        tree = ast.parse(inspect.getsource(
            match_groups._group_pairs_optimal))
        imported = {node.module.split(".")[0] for node in ast.walk(tree)
                    if isinstance(node, ast.ImportFrom)}
        assert imported == {match_groups._PAIRING_PACKAGE}

    def test_it_is_a_requirement_of_the_program(self) -> None:
        requirements = (Path(match_groups.__file__).resolve().parents[1]
                        / "requirements.txt").read_text(encoding="utf-8")
        assert match_groups._PAIRING_PACKAGE in requirements.split()

    def test_a_program_without_it_does_not_start(self, monkeypatch) -> None:
        real = importlib.util.find_spec
        monkeypatch.setattr(
            importlib.util, "find_spec",
            lambda name, *args: None
            if name == match_groups._PAIRING_PACKAGE else real(name, *args))
        with pytest.raises(ImportError) as raised:
            runpy.run_path(match_groups.__file__)
        assert match_groups._PAIRING_PACKAGE in str(raised.value)

    def test_with_it_the_module_loads(self) -> None:
        namespace: Dict[str, object] = runpy.run_path(match_groups.__file__)
        assert "group_by_distance_matrix" in namespace
