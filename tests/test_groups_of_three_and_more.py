"""How groups of three and more are made, by either of the two rules.

A greedy search took the closest four, the closest four of the rest and so on,
until the weakest and the strongest tubes of the pool were all there was left
to put together: its fours were worse than those of the pool sorted by the
current. The pool is now shared out at once, or the best four are taken first
and the ends of the pool left over; which of the two, the user says.
"""
from __future__ import annotations

import itertools
import random
from statistics import mean
from typing import Dict, List, Sequence, Set, Tuple

import pytest
from PySide6.QtWidgets import QComboBox

from app.match_controls import GROUP_RULE_ITEMS
from i18n_setup import available_locales, translator_for
from lm19.app_config import load_app_config
from lm19.tube_matching import (
    DEFAULT_WEIGHTS_PENTODE,
    GROUP_RULE_BEST_FIRST,
    GROUP_RULE_LEAST_SPREAD,
    GROUP_RULES,
    PAIR_ALGORITHMS,
    TubeRecord,
    group_by_distance_matrix,
    group_n,
    match_curves,
)
from tests._main_window import main_window
from tests._tubes_to_match import (
    IA_MA,
    R_KOHM,
    S_MA_V,
    compare_tab,
    groups,
    health_record,
    health_tab,
    match_all,
    measurement,
    scan,
)

pytestmark = pytest.mark.usefixtures("qapp")

LEAST_SPREAD, BEST_FIRST = RULES = (GROUP_RULE_LEAST_SPREAD, GROUP_RULE_BEST_FIRST)

Tubes = List[Tuple[float, float]]           # (Ia mA, S mA/V)
Matrix = List[List[float]]


def _box_of_tubes(count: int, seed: int) -> Tubes:
    """Tubes of one type as a box of them comes: the current spread by a
    tenth, the slope with it and by a few per cent of its own."""
    draw = random.Random(1000 * count + seed)
    strengths = [draw.gauss(1.0, 0.10) for _ in range(count)]
    return [(IA_MA * k, S_MA_V * k * draw.gauss(1.0, 0.04)) for k in strengths]


def _distances(tubes: Tubes) -> Matrix:
    """As a match of pentodes takes them: Ia and S by half, as shares of
    their means over the two compared, per cent."""
    return [[100.0 * sum(0.5 * (2.0 * (a - b) / (a + b)) ** 2 for a, b in zip(one, other)) ** 0.5
             for other in tubes] for one in tubes]


def _on_a_line(places: Sequence[float]) -> Matrix:
    return [[abs(one - other) for other in places] for one in places]


def _width(dist: Matrix, group: Sequence[int]) -> float:
    return max(dist[a][b] for a, b in itertools.combinations(group, 2))


def _made(dist: Matrix, size: int = 4, rule: str = "", limit: float = 0.0,
          ) -> Tuple[List[List[int]], List[int]]:
    """The groups, and what is left over; without a rule, by the default."""
    found, left = group_by_distance_matrix(
        dist, size, limit, **({"rule": rule} if rule else {}))
    for members, delta in found:
        assert delta == pytest.approx(_width(dist, members))
        assert not limit or delta <= limit
    placed = sorted(itertools.chain(left, *(members for members, _delta in found)))
    assert placed == list(range(len(dist))), "a tube is lost, or stands twice"
    return [members for members, _delta in found], left


def _matched(tubes: Tubes, rule: str = "") -> Tuple[List[List[int]], List[int]]:
    """The fours a match makes of a box of tubes, by their places in it."""
    records = [TubeRecord(str(at), "", 1, ia, s, R_KOHM) for at, (ia, s) in enumerate(tubes)]
    result = group_n(records, 4, dict(DEFAULT_WEIGHTS_PENTODE), **({"rule": rule} if rule else {}))
    return ([[int(record.lamp_id) for record in group.records] for group in result.groups],
            [int(record.lamp_id) for record in result.unmatched])


def _ends(strengths: Sequence[float]) -> Set[int]:
    """The places of the weakest and of the strongest."""
    return {min(range(len(strengths)), key=lambda at: strengths[at]),
            max(range(len(strengths)), key=lambda at: strengths[at])}


def _sorted_by_current(tubes: Tubes, size: int = 4) -> List[List[int]]:
    order = sorted(range(len(tubes)), key=lambda at: tubes[at][0])
    return [order[at:at + size] for at in range(0, len(tubes) - size + 1, size)]


def _every_division(items: Tuple[int, ...], size: int):
    if len(items) < size:
        yield []
        return
    first, rest = items[0], items[1:]
    for others in itertools.combinations(rest, size - 1):
        left = tuple(item for item in rest if item not in others)
        for division in _every_division(left, size):
            yield [(first,) + others] + division


class TestLeastSpreadOverall:

    @pytest.mark.parametrize("count", [8, 12, 16, 20, 24])
    def test_the_fours_are_no_worse_than_the_box_sorted_by_current(self, count: int) -> None:
        """In no box of them all, and on the average better; and the weakest
        tube and the strongest are never in one."""
        ours, sorted_ones = [], []
        for seed in range(40):
            tubes = _box_of_tubes(count, seed)
            dist = _distances(tubes)
            made, left = _matched(tubes)
            assert left == [] and len(made) == count // 4
            ours.append(mean(_width(dist, group) for group in made))
            sorted_ones.append(mean(_width(dist, group) for group in _sorted_by_current(tubes)))
            assert not any(_ends([ia for ia, _s in tubes]) <= set(group) for group in made)
        assert mean(ours) < mean(sorted_ones)
        assert all(one <= other + 1e-6 for one, other in zip(ours, sorted_ones))

    @pytest.mark.parametrize("rule", RULES)
    def test_the_odd_tube_of_five_is_left_over(self, rule: str) -> None:
        """Four of one current and one slope, a fifth of the same current with a
        worn one. The weakest and the strongest of them, 0.4 mA apart, were not
        to be together: the worn one stood in the place of the second, and the
        four were 16.6 apart instead of 1.3."""
        alike = [(47.9, 11.3), (48.0, 11.2), (48.2, 11.4), (48.3, 11.3)]
        made, left = _matched([*alike, (48.1, 9.0)], rule)
        assert ([sorted(group) for group in made], left) == ([[0, 1, 2, 3]], [4])

    def test_nor_in_a_box_the_search_itself_goes_astray_in(self) -> None:
        """Started from the ends of the box alone it settles for fours a
        little worse than those of the sorted box: that one is a start too."""
        tubes = _box_of_tubes(20, 752)
        dist = _distances(tubes)
        made, _left = _matched(tubes)
        assert sum(_width(dist, group) for group in made) <= 1e-6 + sum(
            _width(dist, group) for group in _sorted_by_current(tubes))

    @pytest.mark.parametrize("seed", range(12))
    def test_no_division_of_a_small_box_is_closer(self, seed: int) -> None:
        dist = _distances(_box_of_tubes(12, seed))
        best = min(sum(_width(dist, group) for group in division)
                   for division in _every_division(tuple(range(12)), 4))
        made, _left = _made(dist)
        assert sum(_width(dist, group) for group in made) == pytest.approx(best, rel=0.03)

    @pytest.mark.parametrize("size", [3, 4, 5, 8])
    def test_the_two_ends_of_a_line_are_never_together(self, size: int) -> None:
        """Tubes that differ in one thing: a group with both ends in it is as
        wide as the whole box."""
        for seed in range(12):
            draw = random.Random(seed)
            places = sorted(draw.gauss(0.0, 10.0) for _ in range(3 * size))
            made, _left = _made(_on_a_line(places), size)
            assert not any({0, 3 * size - 1} <= set(group) for group in made)

    @pytest.mark.parametrize("rule", RULES)
    @pytest.mark.parametrize("seed", range(4))
    @pytest.mark.parametrize("weak, strong", [((0.42, 0.45), (1.55, 1.63)), ((0.20, 0.22), (3.0, 3.1))])
    def test_nor_are_they_by_their_curves(
            self, weak: Tuple[float, float], strong: Tuple[float, float], seed: int, rule: str) -> None:
        """Compare takes a difference as a share of the mean of the two
        tubes, a hundred at the most: in a box of new and worn-out tubes two
        weak ones with two strong ones cost no more than a hundred, and a
        close four beside them paid for it."""
        draw = random.Random(seed)
        strengths = [*weak, *(draw.gauss(1.0, 0.015) for _ in range(4)), *strong]
        draw.shuffle(strengths)
        entries = [measurement(str(at), scan((-9, -7, -5), (100, 200, 300), strength=k))
                   for at, k in enumerate(strengths)]
        result = match_curves(entries, [entry["lamp_id"] for entry in entries], group_size=4,
                              min_overlap=3, rule=rule)
        made = [{int(record.lamp_id) for record in group.records} for group in result.groups]
        assert made and not any(_ends(strengths) <= group for group in made)
        assert len(made) == (2 if rule == LEAST_SPREAD else 1)

    def test_a_limit_leaves_over_only_what_makes_no_group(self) -> None:
        """Two heaps of five and a tube between them: a four of each, and the
        three that are left are too far apart for another."""
        places = [0.0, 1.0, 2.0, 3.0, 4.0, 25.0, 50.0, 51.0, 52.0, 53.0, 54.0]
        made, left = _made(_on_a_line(places), limit=5.0)
        assert len(made) == 2 and 5 in left and len(left) == 3
        assert all(_width(_on_a_line(places), group) == 3.0 for group in made)

    def test_a_group_of_what_was_left_over_settles_among_the_others(self) -> None:
        """Three tubes left over make one more group, and only then is there
        somebody for the others to change places with."""
        places = [(9, 6), (7, 4), (7, 4), (9, 1), (5, 4), (2, 3), (8, 6), (5, 2)]
        dist = [[float(max(abs(a - c), abs(b - d))) for c, d in places] for a, b in places]
        threes = [three for three in itertools.combinations(range(8), 3) if _width(dist, three) <= 4.0]
        best = min(_width(dist, one) + _width(dist, other)
                   for one, other in itertools.combinations(threes, 2) if not set(one) & set(other))
        made, left = _made(dist, 3, limit=4.0)
        assert len(made) == 2 and len(left) == 2
        assert sum(_width(dist, group) for group in made) == best == 4.0

    def test_it_is_what_a_match_does_unless_told_otherwise(self) -> None:
        dist = _distances(_box_of_tubes(16, 3))
        assert _made(dist) == _made(dist, rule=LEAST_SPREAD)


class TestTheBestGroupFirst:

    @pytest.mark.parametrize("seed", range(15))
    def test_the_first_is_the_closest_there_is(self, seed: int) -> None:
        dist = _distances(_box_of_tubes(16, seed))
        made, _left = _matched(_box_of_tubes(16, seed), BEST_FIRST)
        closest = min(_width(dist, four) for four in itertools.combinations(range(16), 4))
        assert _width(dist, made[0]) == pytest.approx(closest)

    @pytest.mark.parametrize("seed", range(15))
    def test_none_is_worse_than_the_worst_of_the_other_rule(self, seed: int) -> None:
        tubes = _box_of_tubes(16, seed)
        dist = _distances(tubes)
        shared_out, _none = _matched(tubes, LEAST_SPREAD)
        best_first, left = _matched(tubes, BEST_FIRST)
        worst = max(_width(dist, group) for group in shared_out)
        assert best_first and all(_width(dist, group) <= worst + 1e-9 for group in best_first)
        assert len(left) == 16 - 4 * len(best_first)
        assert not any(_ends([ia for ia, _s in tubes]) <= set(group) for group in best_first)

    def test_the_ends_of_the_box_are_what_is_left(self) -> None:
        """Two fours in the middle, and two weak and two strong tubes: the
        greedy search made its last four of those."""
        places = [0.0, 1.0, 40.0, 41.0, 42.0, 43.0, 60.0, 61.0, 62.0, 63.0, 99.0, 100.0]
        made, left = _made(_on_a_line(places), rule=BEST_FIRST)
        assert sorted(made) == [[2, 3, 4, 5], [6, 7, 8, 9]]
        assert left == [0, 1, 10, 11]


class TestTubesThatReadTheSame:

    @pytest.mark.parametrize("rule", RULES)
    @pytest.mark.parametrize("size", [4, 8])
    def test_a_box_of_them_is_shared_out_at_once(self, size: int, rule: str) -> None:
        """Every handful of them is as good as another: forty of them have
        seventy-six million groups of eight, and the search is not to go
        through those."""
        made, left = _made(_on_a_line([0.0] * 40), size, rule)
        assert len(made) == 40 // size and left == []


# ── the choice of the user ──

# Eight tubes, the weakest and the strongest two far from the rest.
BOX = {"L1": 0.60, "L2": 0.98, "L3": 0.99, "L4": 1.00, "L5": 1.01, "L6": 1.02,
       "L7": 1.40, "L8": 1.42}
MIDDLE: Set[str] = {"L2", "L3", "L4", "L5", "L6"}


def _records() -> List[Dict]:
    return [health_record(lamp, IA_MA * k, S_MA_V * k, R_KOHM, day=day)
            for day, (lamp, k) in enumerate(BOX.items(), start=1)]


def _scans() -> List[Dict]:
    return [measurement(lamp, scan(range(-9, -4), strength=k), day=day)
            for day, (lamp, k) in enumerate(BOX.items(), start=1)]


def _lists_in_sight(tab: object) -> List[QComboBox]:
    """The lists beside «Algorithm:» that the user can see."""
    box = tab.match_panel.grouping if hasattr(tab, "match_panel") else tab.matching.grouping
    return [combo for combo in box.findChildren(QComboBox) if not combo.isHidden()]


@pytest.fixture(params=["health", "compare"])
def tab(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch):
    built = (health_tab(_records(), monkeypatch) if request.param == "health"
             else compare_tab(_scans()))
    if request.param == "compare":
        built.matching.max_delta_spin.setValue(0.0)
    yield built
    built.close()


def _size_box(tab: object) -> QComboBox:
    return (tab.match_panel.group_size_combo if hasattr(tab, "match_panel")
            else tab.matching.group_size_combo)


class TestTheUserChoosesTheRule:

    def test_the_list_offers_what_the_size_leaves_to_choose(self, tab: object) -> None:
        """All the pair algorithms for pairs, all the rules for more; what
        was chosen of the one is there again after the other."""
        def offered() -> List[str]:
            shown, = _lists_in_sight(tab)
            assert shown.toolTip()
            return [shown.itemData(at) for at in range(shown.count())]

        assert offered() == list(PAIR_ALGORITHMS)
        _size_box(tab).setCurrentText("3")
        assert offered() == list(GROUP_RULES)
        shown, = _lists_in_sight(tab)
        assert shown.currentData() == LEAST_SPREAD
        shown.setCurrentIndex(shown.findData(BEST_FIRST))
        _size_box(tab).setCurrentText("2")
        _size_box(tab).setCurrentText("4")
        assert _lists_in_sight(tab)[0].currentData() == BEST_FIRST

    def test_the_match_is_made_by_the_rule_chosen(self, tab: object) -> None:
        _size_box(tab).setCurrentText("4")
        match_all(tab)
        assert sorted(groups(tab)) == [["L1", "L2", "L3", "L4"], ["L5", "L6", "L7", "L8"]]
        rules, = _lists_in_sight(tab)
        rules.setCurrentIndex(rules.findData(BEST_FIRST))
        match_all(tab)
        first = groups(tab)[0]
        assert set(first) <= MIDDLE
        assert not any({"L1", "L8"} <= set(group) for group in groups(tab))

    @pytest.mark.parametrize("code", available_locales())
    def test_every_rule_is_named_and_explained(self, code: str) -> None:
        """The tip names both rules by the words of the list, and says it in
        the language of the window."""
        tr = translator_for(code)
        assert [rule for rule, _key in GROUP_RULE_ITEMS] == list(GROUP_RULES) == list(RULES)
        for _rule, key in GROUP_RULE_ITEMS:
            assert tr(key) != key and tr(key) in tr("tip.Match_group_rule")


class TestTheRuleIsRememberedWithTheOtherSettings:

    def test_of_health(self, monkeypatch: pytest.MonkeyPatch) -> None:
        tab = health_tab(_records(), monkeypatch, health_matching_group_size=4,
                         health_matching_group_rule=BEST_FIRST)
        assert tab.match_panel.get_config().rule == BEST_FIRST
        match_all(tab)
        assert len(groups(tab)) == 1 and set(groups(tab)[0]) <= MIDDLE
        tab.close()

    def test_of_compare_by_the_window(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """From the file of settings to the list of the tab."""
        settings = load_app_config()
        assert settings.compare_matching_group_rule == LEAST_SPREAD
        settings.compare_matching_group_rule = BEST_FIRST
        monkeypatch.setattr("app.main_window.load_app_config", lambda: settings)
        with main_window() as window:
            assert window.compare_tab.matching.grouping.rule() == BEST_FIRST

    def test_a_word_that_is_no_rule_is_told_and_the_rule_stays(
            self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
        tab = health_tab(_records(), monkeypatch, health_matching_group_rule="tightest")
        assert tab.match_panel.get_config().rule == LEAST_SPREAD
        assert "tightest" in caplog.text
        tab.close()
        caplog.clear()
        other = compare_tab([], match_group_rule="tightest")
        assert other.matching.grouping.rule() == LEAST_SPREAD and "tightest" in caplog.text
        other.close()

    def test_a_rule_that_does_not_exist_is_an_error_of_the_program(self) -> None:
        with pytest.raises(ValueError, match="tightest"):
            group_by_distance_matrix(_on_a_line([0.0, 1.0, 2.0, 3.0]), 4, rule="tightest")
