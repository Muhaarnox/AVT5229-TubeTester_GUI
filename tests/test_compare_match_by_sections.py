"""Double tubes in the curve match of Compare are matched by the
sections the circuit uses.

A section of a double tube stood for itself: section 1 of one envelope
was paired with section 2 of another. The Match row now says what stands
for such a tube — both sections (each against the same section of the
other tube, the pair as far apart as its worse section), the first ones,
the second ones, or the mean of the curves of the two — and a section is
never matched to the other section of another tube.

The distance of two plain measurements is taken from the matching itself
(it has pins of its own); what is pinned here is what is made of such
distances.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import pytest

from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QMessageBox,
)

from app.compare_tab import CompareTab
from app.compare_table import _COL_AN, _COL_GRP, _COL_MODE, _COL_SEL, _COL_SPREAD
from app.match_certificate import build_compare_cert_fragments
from app.match_panel import SECTION_ITEMS, section_deltas_text
from app.stage_text import LIST_SEPARATOR_KEY
from i18n_setup import t, translator_for
from lm19.constants import (
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
)
from lm19.label_formats import NO_VALUE
from lm19.quality import (
    AMP_CLASS_A,
    AMP_CLASS_AB,
    AMP_CLASS_B,
    compute_matching,
    mean_curves,
)
from lm19.tube_matching import (
    DEFAULT_SECTION_MODE,
    MEAN_OF_KEY,
    SECTION_ENTRIES_KEY,
    SECTION_MODES,
    SECTIONS_BOTH,
    SECTIONS_FIRST,
    SECTIONS_MEAN,
    SECTIONS_SECOND,
    CurveMatchResult,
    build_curve_distance_matrix,
    build_curve_distance_row,
    curve_points,
    curve_section_spreads,
    entry_section,
    match_curves,
    measurements_of_entry,
    one_per_lamp,
    tubes_by_sections,
    MATCH_MODE_SIMILAR,
)

pytestmark = [pytest.mark.smoke_ui]

EN = translator_for("en")
TUBE = "6N1P"
GRIDS_V = (-6.0, -5.0, -4.0, -3.0, -2.0)
ANODES_V = tuple(25.0 * k for k in range(1, 11))
MU = 35.0
PERVEANCE = 1.1
EARLY, LATER = "2026-01-05T09:00:00", "2026-02-11T18:30:00"
# How much more current each section of four double triodes draws than
# the tube of the book. A and B mirror each other: their mean curves are
# one tube, their sections two different ones. C stands next to A on the
# first section and next to B on the second; D the other way round.
SHELF: Dict[str, Tuple[float, float]] = {
    "A": (1.00, 1.30),
    "B": (1.30, 1.00),
    "C": (1.03, 1.04),
    "D": (1.34, 1.31),
}


def _ia(ua: float, ug1: float, scale: float) -> float:
    drive = ua / MU + ug1
    return scale * PERVEANCE * drive ** 1.5 if drive > 0 else 0.0


def _points(scale: float, anodes: Sequence[float] = ANODES_V,
            grids: Sequence[float] = GRIDS_V) -> List[Dict]:
    """A triode: no screen reading at all."""
    return [{"ua": ua, "ug1": ug1, "ia": _ia(ua, ug1, scale)}
            for ug1 in grids for ua in anodes]


def _tied_points(scale: float, offset: float = 0.0) -> List[Dict]:
    """A screen that follows the anode at a distance."""
    return [dict(point, ug2=point["ua"] + offset, ig2=0.1)
            for point in _points(scale)]


def _entry(lamp: str, section: Optional[int], points: List[Dict], *,
           mode: str = TOPOLOGY_TRIODE, when: str = LATER,
           name: str = "") -> Dict:
    scan: Dict[str, Any] = {"ug2_mode": mode}
    if section is not None:
        scan["an"] = section
    return {"lamp_id": lamp, "lamp_type": TUBE,
            "name": name or f"{lamp}-{section}", "timestamp": when,
            "points": points, "data": {"scan": scan}}


def _shelf() -> List[Dict]:
    return [_entry(lamp, an, _points(SHELF[lamp][an - 1]))
            for lamp in SHELF for an in (1, 2)]


def _of(entries: Sequence[Dict], lamp: str, an: int) -> Dict:
    (found,) = [e for e in entries if e["lamp_id"] == lamp
                and e["data"]["scan"].get("an") == an]
    return found


def _base(one: Dict, other: Dict, amp_class: str = AMP_CLASS_AB) -> float:
    """The distance the matching gives two plain measurements."""
    result = compute_matching(curve_points(one), curve_points(other),
                              amp_class=amp_class)
    return max(0.0, 100.0 - result.match_pct)


def _match(entries: List[Dict], sections: str, **more: Any,
           ) -> Tuple[List[Dict], CurveMatchResult]:
    kept, _older, _short = one_per_lamp(entries)
    tubes, _left = tubes_by_sections(kept, sections)
    more.setdefault("max_delta", 0.0)
    return tubes, match_curves(
        tubes, [tube["lamp_id"] for tube in tubes], **more)


def _pairs(tubes: List[Dict], result: CurveMatchResult) -> Set[frozenset]:
    return {frozenset(tubes[record.entry["_index"]]["lamp_id"]
                      for record in group.records)
            for group in result.groups}


def _group_of(tubes: List[Dict], result: CurveMatchResult, *lamps: str):
    (group,) = [g for g in result.groups
                if {tubes[r.entry["_index"]]["lamp_id"]
                    for r in g.records} == set(lamps)]
    return group


class TestTheMeanOfTwoFamiliesOfCurves:

    def test_on_one_grid_it_is_the_mean_of_the_currents(self) -> None:
        one, other = _points(1.00), _points(1.30)
        mean = mean_curves(one, other)
        assert len(mean) == len(one)
        by_node = {(p["ua"], p["ug1"]): p["ia"] for p in mean}
        for a, b in zip(one, other):
            assert by_node[(a["ua"], a["ug1"])] == pytest.approx(
                (a["ia"] + b["ia"]) / 2.0)
        assert by_node[(ANODES_V[-1], GRIDS_V[-1])] > 0.0

    def test_the_second_is_read_between_its_points(self) -> None:
        """Other anode voltages on the second: its current at the
        voltages of the first is read between its own points."""
        one = [{"ua": 100.0, "ug1": -2.0, "ia": 10.0},
               {"ua": 150.0, "ug1": -2.0, "ia": 20.0}]
        other = [{"ua": 50.0, "ug1": -2.0, "ia": 0.0},
                 {"ua": 250.0, "ug1": -2.0, "ia": 40.0}]
        mean = mean_curves(one, other)
        assert [(p["ua"], p["ia"]) for p in mean] == [
            (100.0, pytest.approx((10.0 + 10.0) / 2.0)),
            (150.0, pytest.approx((20.0 + 20.0) / 2.0))]
        # the order of the two matters only for the anode voltages
        assert [p["ua"] for p in mean_curves(other, one)] == []

    def test_a_curve_only_one_has_is_left_out(self) -> None:
        one = _points(1.0)
        other = _points(1.2, grids=GRIDS_V[:3])
        mean = mean_curves(one, other)
        assert {p["ug1"] for p in mean} == set(GRIDS_V[:3])

    def test_what_lies_beyond_the_ends_of_the_other_is_left_out(
        self,
    ) -> None:
        one = _points(1.0)
        other = _points(1.2, anodes=ANODES_V[2:7])
        mean = mean_curves(one, other)
        assert {p["ua"] for p in mean} == set(ANODES_V[2:7])

    def test_a_screen_level_stays_with_the_curve(self) -> None:
        one = [dict(p, ug2=200.0) for p in _points(1.0)]
        other = [dict(p, ug2=200.4) for p in _points(1.2)]
        mean = mean_curves(one, other)
        assert mean and {round(p["ug2"]) for p in mean} == {200}
        assert all("ug2" not in p
                   for p in mean_curves(_points(1.0), _points(1.2)))

    def test_nothing_gives_nothing(self) -> None:
        assert mean_curves([], _points(1.0)) == []
        assert mean_curves(_points(1.0), []) == []


class TestTheEntriesOfAMatch:
    """``tubes_by_sections``."""

    @pytest.mark.parametrize("mode, an", [(SECTIONS_FIRST, 1),
                                          (SECTIONS_SECOND, 2)])
    def test_one_section_keeps_the_measurements_of_it(
        self, mode: str, an: int,
    ) -> None:
        shelf = _shelf()
        tubes, left = tubes_by_sections(shelf, mode)
        assert [id(e) for e in tubes] == [
            id(e) for e in shelf if e["data"]["scan"]["an"] == an]
        assert [id(e) for e in left] == [
            id(e) for e in shelf if e["data"]["scan"]["an"] != an]

    def test_a_measurement_that_names_no_section_is_of_the_first(
        self,
    ) -> None:
        single = _entry("S", None, _points(1.0))
        assert entry_section(single) == 1
        assert tubes_by_sections([single], SECTIONS_FIRST) == ([single], [])
        assert tubes_by_sections([single], SECTIONS_SECOND) == ([], [single])

    def test_both_sections_make_one_entry_of_a_lamp(self) -> None:
        shelf = _shelf()
        tubes, left = tubes_by_sections(shelf, SECTIONS_BOTH)
        assert left == []
        assert [tube["lamp_id"] for tube in tubes] == list(SHELF)
        for tube in tubes:
            by_section = tube[SECTION_ENTRIES_KEY]
            assert sorted(by_section) == [1, 2]
            for an in (1, 2):
                assert by_section[an] is _of(shelf, tube["lamp_id"], an)
            assert [id(m) for m in measurements_of_entry(tube)] == [
                id(by_section[1]), id(by_section[2])]
            assert MEAN_OF_KEY not in tube
            assert tube is not by_section[1] and tube is not by_section[2]

    def test_the_mean_carries_its_measurements_and_their_mean_curves(
        self,
    ) -> None:
        shelf = _shelf()
        # whichever of its two measurements comes first
        tubes, left = tubes_by_sections(shelf[::-1], SECTIONS_MEAN)
        assert left == []
        assert [tube["lamp_id"] for tube in tubes] == list(SHELF)[::-1]
        for tube in tubes:
            lamp = tube["lamp_id"]
            members = tube[MEAN_OF_KEY]
            assert [id(m) for m in members] == [
                id(_of(shelf, lamp, 1)), id(_of(shelf, lamp, 2))]
            assert SECTION_ENTRIES_KEY not in tube
            scale = sum(SHELF[lamp]) / 2.0
            assert [p["ia"] for p in tube["points"]] == pytest.approx(
                [p["ia"] for p in _points(scale)])
            # the measurements keep their own curves
            assert _of(shelf, lamp, 1)["points"] == _points(SHELF[lamp][0])

    @pytest.mark.parametrize("mode", [SECTIONS_BOTH, SECTIONS_MEAN])
    def test_a_lamp_of_one_measurement_stands_as_it_is(
        self, mode: str,
    ) -> None:
        single = _entry("S", None, _points(1.0))
        half = _entry("H", 2, _points(1.0))
        # measurements that name no lamp: each stands for itself, though
        # the two name different sections
        nameless = [_entry("", 1, _points(1.0)), _entry("", 2, _points(1.0))]
        tubes, _left = tubes_by_sections([single, half, *nameless], mode)
        assert [id(e) for e in tubes] == [
            id(single), id(half), id(nameless[0]), id(nameless[1])]

    @pytest.mark.parametrize("mode", [SECTIONS_BOTH, SECTIONS_MEAN])
    def test_measurements_of_one_section_nobody_reduced_are_not_merged(
        self, mode: str,
    ) -> None:
        """Two measurements of the same section of a lamp are not a
        whole tube: each stands for itself, none is dropped."""
        twice = [_entry("A", 1, _points(1.0), when=EARLY),
                 _entry("A", 1, _points(1.1), when=LATER)]
        tubes, _left = tubes_by_sections(twice, mode)
        assert [id(e) for e in tubes] == [id(e) for e in twice]

    def test_the_order_of_the_lamps_is_kept(self) -> None:
        shelf = _shelf()
        shuffled = [shelf[5], shelf[0], shelf[2], shelf[4], shelf[1],
                    shelf[7], shelf[3], shelf[6]]
        tubes, _left = tubes_by_sections(shuffled, SECTIONS_BOTH)
        assert [tube["lamp_id"] for tube in tubes] == ["C", "A", "B", "D"]

    def test_an_unknown_mode_is_an_error(self) -> None:
        with pytest.raises(ValueError):
            tubes_by_sections(_shelf(), "each")


class TestTheShelfTellsTheModesApart:

    def test_every_mode_reads_the_shelf_differently(self) -> None:
        read = {}
        for mode in SECTION_MODES:
            tubes, result = _match(_shelf(), mode)
            read[mode] = sorted(
                (sorted(tubes[r.entry["_index"]]["lamp_id"]
                        for r in group.records), round(group.delta, 3))
                for group in result.groups)
        assert len({str(value) for value in read.values()}) == len(
            SECTION_MODES), read


class TestOneSectionOfEveryTube:

    def test_the_first_sections(self) -> None:
        shelf = _shelf()
        tubes, result = _match(shelf, SECTIONS_FIRST)
        assert _pairs(tubes, result) == {frozenset("AC"), frozenset("BD")}
        assert _group_of(tubes, result, "A", "C").delta == pytest.approx(
            _base(_of(shelf, "A", 1), _of(shelf, "C", 1)))
        assert all(g.section_deltas is None for g in result.groups)

    def test_the_second_sections(self) -> None:
        shelf = _shelf()
        tubes, result = _match(shelf, SECTIONS_SECOND)
        assert _pairs(tubes, result) == {frozenset("AD"), frozenset("BC")}
        assert _group_of(tubes, result, "A", "D").delta == pytest.approx(
            _base(_of(shelf, "A", 2), _of(shelf, "D", 2)))


class TestBothSections:

    def _on_sections(self, shelf: List[Dict], one: str,
                     other: str) -> Dict[int, float]:
        return {an: _base(_of(shelf, one, an), _of(shelf, other, an))
                for an in (1, 2)}

    def test_a_pair_is_as_far_apart_as_its_worse_section(self) -> None:
        shelf = _shelf()
        tubes, result = _match(shelf, SECTIONS_BOTH)
        assert _pairs(tubes, result) == {frozenset("AC"), frozenset("BD")}
        for one, other in ("AC", "BD"):
            expected = self._on_sections(shelf, one, other)
            assert max(expected.values()) > 3.0 * min(expected.values())
            group = _group_of(tubes, result, one, other)
            assert group.delta == pytest.approx(max(expected.values()))
            assert group.section_deltas == pytest.approx(expected)

    def test_the_matrix_and_its_row_say_the_same_of_a_pair(self) -> None:
        shelf = _shelf()
        tubes, _left = tubes_by_sections(shelf, SECTIONS_BOTH)
        matrix, of_matrix = build_curve_distance_matrix(tubes)
        row, of_row = build_curve_distance_row(tubes, anchor_idx=0)
        expected = self._on_sections(shelf, "A", "C")
        at = [tube["lamp_id"] for tube in tubes].index("C")
        for distance, info in ((matrix[0][at], of_matrix[(0, at)]),
                               (row[at], of_row[(0, at)])):
            assert distance == pytest.approx(max(expected.values()))
            assert info.sections == pytest.approx(expected)
            assert info.low_overlap is False

    def test_the_points_of_a_pair_are_those_of_its_shorter_section(
        self,
    ) -> None:
        """The second section of one tube was scanned over fewer anode
        voltages: the pair is compared over fewer points there."""
        short = _points(1.04, anodes=ANODES_V[:6])
        entries = [_entry("A", 1, _points(1.00)), _entry("A", 2, _points(1.30)),
                   _entry("C", 1, _points(1.03)), _entry("C", 2, short)]
        tubes, _left = tubes_by_sections(entries, SECTIONS_BOTH)
        _matrix, info = build_curve_distance_matrix(tubes)
        whole = compute_matching(entries[0]["points"], entries[2]["points"])
        fewer = compute_matching(entries[1]["points"], short)
        assert fewer.n_points < whole.n_points
        assert info[(0, 1)].n_points == fewer.n_points

    def test_a_section_never_meets_the_other_section_of_another_tube(
        self,
    ) -> None:
        """The same curves on different sections of two lamps: no pair,
        and not for want of shared points."""
        same = _points(1.0)
        entries = [_entry("E", 1, same), _entry("F", 2, list(same))]
        tubes, _left = tubes_by_sections(entries, SECTIONS_BOTH)
        matrix, info = build_curve_distance_matrix(tubes)
        assert math.isinf(matrix[0][1])
        assert info[(0, 1)].low_overlap is False
        assert info[(0, 1)].n_points == 0
        row, _info = build_curve_distance_row(tubes, anchor_idx=0)
        assert math.isinf(row[1])

    def test_a_lamp_measured_on_one_section_is_no_pair_for_a_whole_one(
        self,
    ) -> None:
        entries = [_entry("A", 1, _points(1.0)), _entry("A", 2, _points(1.3)),
                   _entry("E", 1, _points(1.0))]
        tubes, result = _match(entries, SECTIONS_BOTH)
        assert result.groups == []
        assert sorted(result.unmatched) == [0, 1]

    def test_one_section_that_cannot_be_compared_undoes_the_pair(
        self,
    ) -> None:
        """The second sections share no curve: the tubes are no pair,
        alike as their first sections are."""
        elsewhere = _points(1.3, grids=(-9.0, -8.0, -7.0))
        entries = [_entry("A", 1, _points(1.00)), _entry("A", 2, _points(1.30)),
                   _entry("C", 1, _points(1.00)), _entry("C", 2, elsewhere)]
        tubes, _left = tubes_by_sections(entries, SECTIONS_BOTH)
        matrix, info = build_curve_distance_matrix(tubes)
        assert math.isinf(matrix[0][1])
        assert info[(0, 1)].low_overlap is True
        assert info[(0, 1)].sections[1] == pytest.approx(0.0, abs=1e-6)
        assert math.isinf(info[(0, 1)].sections[2])

    def test_lamps_of_one_measurement_are_matched_as_ever(self) -> None:
        entries = [_entry(lamp, None, _points(SHELF[lamp][0]))
                   for lamp in SHELF]
        both_tubes, both = _match(entries, SECTIONS_BOTH)
        first_tubes, first = _match(entries, SECTIONS_FIRST)
        assert _pairs(both_tubes, both) == _pairs(first_tubes, first) == {
            frozenset("AC"), frozenset("BD")}
        assert _group_of(both_tubes, both, "A", "C").delta == pytest.approx(
            _group_of(first_tubes, first, "A", "C").delta)
        assert all(g.section_deltas is None for g in both.groups)

    def test_a_group_of_four_says_its_worst_two_on_each_section(
        self,
    ) -> None:
        shelf = _shelf()
        tubes, result = _match(shelf, SECTIONS_BOTH, group_size=4)
        (group,) = result.groups
        lamps = sorted(SHELF)
        worst = {an: max(_base(_of(shelf, one, an), _of(shelf, other, an))
                         for i, one in enumerate(lamps)
                         for other in lamps[i + 1:]) for an in (1, 2)}
        assert group.section_deltas == pytest.approx(worst)

    def test_find_similar_ranks_by_the_worse_section(self) -> None:
        shelf = _shelf()
        tubes, result = _match(shelf, SECTIONS_BOTH, mode=MATCH_MODE_SIMILAR,
                               anchor_idx=0)
        assert tubes[0]["lamp_id"] == "A"
        expected = {lamp: self._on_sections(shelf, "A", lamp)
                    for lamp in "BCD"}
        ranked = [tubes[g.records[0].entry["_index"]]["lamp_id"]
                  for g in result.groups]
        assert ranked == sorted(
            expected, key=lambda lamp: max(expected[lamp].values()))
        for group, lamp in zip(result.groups, ranked):
            assert group.delta == pytest.approx(max(expected[lamp].values()))
            assert group.section_deltas == pytest.approx(expected[lamp])


class TestTheMeanOfTheSections:

    def test_the_tubes_are_matched_by_their_mean_curves(self) -> None:
        tubes, result = _match(_shelf(), SECTIONS_MEAN)
        assert _pairs(tubes, result) == {frozenset("AB"), frozenset("CD")}
        # A and B mirror each other: as means they are one tube
        assert _group_of(tubes, result, "A", "B").delta == pytest.approx(
            0.0, abs=1e-6)
        mean_c = _entry("c", None, _points(sum(SHELF["C"]) / 2.0))
        mean_d = _entry("d", None, _points(sum(SHELF["D"]) / 2.0))
        assert _group_of(tubes, result, "C", "D").delta == pytest.approx(
            _base(mean_c, mean_d))
        assert all(g.section_deltas is None for g in result.groups)

    def test_a_lamp_of_one_measurement_is_no_mean(self) -> None:
        mean_scale = sum(SHELF["A"]) / 2.0
        entries = [_entry("A", 1, _points(1.00)), _entry("A", 2, _points(1.30)),
                   _entry("E", 1, _points(mean_scale))]
        tubes, result = _match(entries, SECTIONS_MEAN)
        assert result.groups == []
        assert sorted(result.unmatched) == [0, 1]

    def test_how_the_screen_was_fed_is_read_from_the_measurements(
        self,
    ) -> None:
        """The mean curves carry no screen reading. Two tubes whose
        screens followed the anode at different distances are no pair
        all the same — not for want of shared points."""
        def tube(lamp: str, offset: float) -> List[Dict]:
            return [_entry(lamp, an, _tied_points(1.0, offset),
                           mode=TOPOLOGY_TRIODE_CONNECTED) for an in (1, 2)]

        apart, _left = tubes_by_sections(tube("A", 0.0) + tube("B", 20.0),
                                         SECTIONS_MEAN)
        matrix, info = build_curve_distance_matrix(apart)
        assert math.isinf(matrix[0][1])
        assert info[(0, 1)].low_overlap is False
        alike, _left = tubes_by_sections(tube("A", 0.0) + tube("B", 0.0),
                                         SECTIONS_MEAN)
        matrix, _info = build_curve_distance_matrix(alike)
        assert matrix[0][1] == pytest.approx(0.0, abs=1e-6)


class TestTheSpreadOfTheSections:
    """``curve_section_spreads``."""

    def test_both_measurements_of_a_lamp_carry_it(self) -> None:
        shelf = _shelf()
        spreads = curve_section_spreads(shelf)
        assert set(spreads) == {id(entry) for entry in shelf}
        for lamp in SHELF:
            expected = _base(_of(shelf, lamp, 1), _of(shelf, lamp, 2))
            for an in (1, 2):
                assert spreads[id(_of(shelf, lamp, an))] == pytest.approx(
                    expected)
        by_lamp = {lamp: spreads[id(_of(shelf, lamp, 1))] for lamp in SHELF}
        assert by_lamp["A"] == pytest.approx(by_lamp["B"])
        assert by_lamp["C"] < 0.1 * by_lamp["A"]

    def test_an_older_measurement_is_compared_with_the_latest_of_the_other(
        self,
    ) -> None:
        first = _entry("A", 1, _points(1.00))
        older = _entry("A", 2, _points(1.10), when=EARLY)
        newest = _entry("A", 2, _points(1.30), when=LATER)
        spreads = curve_section_spreads([older, first, newest])
        assert spreads[id(first)] == pytest.approx(_base(first, newest))
        assert spreads[id(older)] == pytest.approx(_base(older, first))
        assert spreads[id(older)] < 0.5 * spreads[id(first)]

    def test_a_lamp_measured_on_one_section_has_none(self) -> None:
        entries = [_entry("S", None, _points(1.0)),
                   _entry("H", 2, _points(1.0)),
                   _entry("", 1, _points(1.0)), _entry("", 2, _points(1.2))]
        assert curve_section_spreads(entries) == {}

    def test_a_measurement_that_names_no_section_is_not_the_other_one(
        self,
    ) -> None:
        """A lamp with one measurement of its first section and one
        that names none: nothing says the second is another section."""
        entries = [_entry("A", 1, _points(1.0)),
                   _entry("A", None, _points(1.3))]
        assert curve_section_spreads(entries) == {}

    def test_another_connection_is_another_lamp(self) -> None:
        entries = [_entry("A", 1, _points(1.0)),
                   _entry("A", 2, _tied_points(1.3),
                          mode=TOPOLOGY_TRIODE_CONNECTED)]
        assert curve_section_spreads(entries) == {}

    def test_too_few_shared_points_give_none(self) -> None:
        entries = [_entry("A", 1, _points(1.0)),
                   _entry("A", 2, _points(1.3, anodes=ANODES_V[:2],
                                          grids=GRIDS_V[:2]))]
        assert curve_section_spreads(entries, min_overlap=3) != {}
        assert curve_section_spreads(entries, min_overlap=10) == {}
        assert curve_section_spreads(
            [entries[0], _entry("A", 2, [])]) == {}

    def test_the_class_of_the_amplifier_weighs_it(self) -> None:
        """Sections that differ at low currents only: the spread counts
        for less where the working point dominates."""
        first = _points(1.0)
        second = [dict(p, ia=p["ia"] * (1.5 if p["ia"] < 5.0 else 1.0))
                  for p in first]
        entries = [_entry("A", 1, first), _entry("A", 2, second)]
        by_class = {cls: curve_section_spreads(entries, amp_class=cls)[
            id(entries[0])] for cls in (AMP_CLASS_A, AMP_CLASS_AB, AMP_CLASS_B)}
        assert by_class[AMP_CLASS_A] < by_class[AMP_CLASS_AB] < (
            by_class[AMP_CLASS_B])
        for cls, value in by_class.items():
            assert value == pytest.approx(_base(*entries, amp_class=cls))


@pytest.fixture
def tab(qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> CompareTab:
    said: List[str] = []
    monkeypatch.setattr(
        QMessageBox, "information",
        staticmethod(lambda _parent, _title, text, *_a, **_k: said.append(text)))
    monkeypatch.setattr(QMessageBox, "warning",
                        staticmethod(lambda *_a, **_k: None))
    built = CompareTab()
    built.said = said
    built.matching.max_delta_spin.setValue(0.0)
    yield built
    built.close()


def _show(tab: CompareTab, entries: List[Dict]) -> None:
    for entry in entries:
        tab.add_entry(entry)
    tab.rows.render()


def _set_sections(tab: CompareTab, mode: str) -> None:
    combo = tab.matching.sections_combo
    combo.setCurrentIndex(combo.findData(mode))


def _row_of(tab: CompareTab, lamp: str, an: Optional[int]) -> int:
    for row, entry in enumerate(tab.rows._rendered):
        if (entry["lamp_id"] == lamp
                and entry["data"]["scan"].get("an") == an):
            return row
    raise AssertionError(f"no row of {lamp} section {an}")


def _matched_pairs(tab: CompareTab) -> Set[frozenset]:
    return _pairs(tab.matching.entries, tab.matching.result)


class TestTheListOfTheMatchRow:

    def test_it_offers_every_mode_in_the_order_of_the_registry(
        self, tab: CompareTab,
    ) -> None:
        combo = tab.matching.sections_combo
        assert [combo.itemData(i) for i in range(combo.count())] == list(
            SECTION_MODES)
        assert [combo.itemText(i) for i in range(combo.count())] == [
            t(key) for _mode, key in SECTION_ITEMS]

    def test_it_starts_on_both_sections_and_explains_itself(
        self, tab: CompareTab,
    ) -> None:
        assert tab.matching.sections_combo.currentData() == DEFAULT_SECTION_MODE
        assert tab.matching.sections_combo.toolTip() == t("tip.Match_sections")

    @pytest.mark.parametrize("mode, pairs", [
        (SECTIONS_BOTH, {frozenset("AC"), frozenset("BD")}),
        (SECTIONS_FIRST, {frozenset("AC"), frozenset("BD")}),
        (SECTIONS_SECOND, {frozenset("AD"), frozenset("BC")}),
        (SECTIONS_MEAN, {frozenset("AB"), frozenset("CD")}),
    ])
    def test_a_match_runs_in_the_mode_chosen(
        self, tab: CompareTab, mode: str, pairs: Set[frozenset],
    ) -> None:
        _show(tab, _shelf())
        _set_sections(tab, mode)
        tab.matching.run(source="all")
        assert _matched_pairs(tab) == pairs

    def test_the_first_and_both_sections_differ_in_the_distance(
        self, tab: CompareTab,
    ) -> None:
        shelf = _shelf()
        _show(tab, shelf)
        deltas = {}
        for mode in (SECTIONS_FIRST, SECTIONS_BOTH):
            _set_sections(tab, mode)
            tab.matching.run(source="all")
            deltas[mode] = _group_of(tab.matching.entries, tab.matching.result,
                                     "A", "C").delta
        assert deltas[SECTIONS_BOTH] == pytest.approx(
            _base(_of(shelf, "A", 2), _of(shelf, "C", 2)))
        assert deltas[SECTIONS_BOTH] > 3.0 * deltas[SECTIONS_FIRST]


class TestTheRowsAMatchMarks:

    @pytest.mark.parametrize("mode", [SECTIONS_BOTH, SECTIONS_MEAN])
    def test_a_whole_tube_is_both_its_rows(
        self, tab: CompareTab, mode: str,
    ) -> None:
        _show(tab, _shelf())
        _set_sections(tab, mode)
        tab.matching.run(source="all")
        for pair in _matched_pairs(tab):
            cells = set()
            for lamp in pair:
                for an in (1, 2):
                    row = _row_of(tab, lamp, an)
                    assert tab.table.item(row, _COL_SEL).text() == "●"
                    cells.add(tab.table.item(row, _COL_GRP).text())
            assert len(cells) == 1 and cells.pop()[0].isdigit()

    def test_one_section_leaves_the_rows_of_the_other_unmarked(
        self, tab: CompareTab,
    ) -> None:
        _show(tab, _shelf())
        _set_sections(tab, SECTIONS_SECOND)
        tab.matching.run(source="all")
        for lamp in SHELF:
            assert tab.table.item(_row_of(tab, lamp, 2),
                                  _COL_SEL).text() == "●"
            assert tab.table.item(_row_of(tab, lamp, 1),
                                  _COL_SEL).text() == ""

    def test_a_tube_left_over_is_marked_whole(self, tab: CompareTab) -> None:
        _show(tab, _shelf() + [_entry("E", 1, _points(2.5)),
                               _entry("E", 2, _points(0.4))])
        tab.matching.max_delta_spin.setValue(40.0)
        tab.matching.run(source="all")
        assert frozenset("E") not in {
            pair & {"E"} for pair in _matched_pairs(tab)}
        for an in (1, 2):
            row = _row_of(tab, "E", an)
            assert tab.table.item(row, _COL_SEL).text() == "●"
            assert tab.table.item(row, _COL_GRP).text() == "—"


class TestFindSimilar:

    def test_the_anchor_is_the_whole_tube(self, tab: CompareTab) -> None:
        _show(tab, _shelf())
        tab.matching.find_similar(_row_of(tab, "A", 2))
        assert tab.matching.result.mode == MATCH_MODE_SIMILAR
        anchor = tab.matching.entries[tab.matching.result.anchor_idx]
        assert anchor["lamp_id"] == "A" and SECTION_ENTRIES_KEY in anchor
        for an in (1, 2):
            assert tab.table.item(_row_of(tab, "A", an),
                                  _COL_GRP).text() == "★"
        ranked = [tab.matching.entries[g.records[0].entry["_index"]]["lamp_id"]
                  for g in tab.matching.result.groups]
        assert ranked[0] == "C" and "A" not in ranked

    def test_a_row_of_the_section_not_taken_is_refused_with_the_reason(
        self, tab: CompareTab,
    ) -> None:
        _show(tab, _shelf())
        _set_sections(tab, SECTIONS_FIRST)
        tab.matching.find_similar(_row_of(tab, "A", 2))
        assert tab.matching.result is None
        assert tab.said == [t("health.match_Anchor_other_section")]

    def test_a_row_of_the_section_taken_is_the_anchor(
        self, tab: CompareTab,
    ) -> None:
        _show(tab, _shelf())
        _set_sections(tab, SECTIONS_SECOND)
        tab.matching.find_similar(_row_of(tab, "A", 2))
        assert tab.said == []
        anchor = tab.matching.entries[tab.matching.result.anchor_idx]
        assert anchor is tab.rows._rendered[_row_of(tab, "A", 2)]
        ranked = [tab.matching.entries[g.records[0].entry["_index"]]["lamp_id"]
                  for g in tab.matching.result.groups]
        assert ranked[0] == "D"


class TestTheSummaryTheTextAndTheCsv:

    def test_the_summary_says_the_distance_of_each_section(
        self, tab: CompareTab,
    ) -> None:
        _show(tab, _shelf())
        tab.matching.run(source="all")
        text = tab.matching.summary_text.toPlainText()
        for group in tab.matching.result.groups:
            said = section_deltas_text(group.section_deltas)
            assert said and said in text

    def test_the_summary_of_one_section_says_none(
        self, tab: CompareTab,
    ) -> None:
        _show(tab, _shelf())
        _set_sections(tab, SECTIONS_FIRST)
        tab.matching.run(source="all")
        word = t("common.match_Section_delta", an=1, delta="")[:5]
        assert word not in tab.matching.summary_text.toPlainText()

    def test_the_copied_text_says_it_too(
        self, tab: CompareTab, qapp: QApplication,
    ) -> None:
        _show(tab, _shelf())
        tab.matching.run(source="all")
        tab.matching._copy()
        copied = qapp.clipboard().text()
        for group in tab.matching.result.groups:
            assert f"({section_deltas_text(group.section_deltas)})" in copied

    def test_the_csv_has_a_row_for_every_measurement(
        self, tab: CompareTab, tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        target = tmp_path / "groups.csv"
        monkeypatch.setattr(QFileDialog, "getSaveFileName",
                            staticmethod(lambda *_a, **_k: (str(target), "")))
        monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *_a, **_k: None))
        _show(tab, _shelf() + [_entry("E", 1, _points(2.5)),
                               _entry("E", 2, _points(0.4))])
        tab.matching.max_delta_spin.setValue(40.0)
        tab.matching.run(source="all")
        tab.matching._export_csv()
        with open(target, newline="", encoding="utf-8-sig") as handle:
            header, *rows = list(csv.reader(handle, delimiter=";"))
        assert header[-2:] == ["An", "Note"]
        assert all(len(row) == len(header) for row in rows)
        assert sorted((row[2], row[-2]) for row in rows) == sorted(
            (lamp, str(an)) for lamp in [*SHELF, "E"] for an in (1, 2))
        by_tube = {(row[2], row[-2]): row for row in rows}
        # both rows of a tube carry its group; the tube left over, none
        for lamp in SHELF:
            assert by_tube[(lamp, "1")][0] == by_tube[(lamp, "2")][0] != ""
            assert by_tube[(lamp, "1")][3] == f"{lamp}-1"
        assert {by_tube[("E", an)][0] for an in "12"} == {""}


class TestTheSectionSpreadColumn:

    def test_it_stands_after_the_section_of_the_measurement(
        self, tab: CompareTab,
    ) -> None:
        assert _COL_SPREAD == _COL_AN + 1 == _COL_MODE - 1
        header = tab.table.horizontalHeaderItem(_COL_SPREAD)
        assert header.text() == t("common.col_Section_spread")
        assert header.toolTip() == t("tip.Compare_col_section_spread")
        assert tab.table.horizontalHeaderItem(_COL_AN).text() == t(
            "health.col_An")

    def test_both_rows_of_a_lamp_show_its_spread(
        self, tab: CompareTab,
    ) -> None:
        shelf = _shelf()
        _show(tab, shelf + [_entry("S", None, _points(1.0))])
        for lamp in SHELF:
            expected = _base(_of(shelf, lamp, 1), _of(shelf, lamp, 2))
            for an in (1, 2):
                assert tab.table.item(_row_of(tab, lamp, an),
                                      _COL_SPREAD).text() == f"{expected:.1f}"
        assert tab.table.item(_row_of(tab, "S", None),
                              _COL_SPREAD).text() == NO_VALUE

    def test_a_click_on_the_header_sorts_the_lamps_by_it(
        self, tab: CompareTab,
    ) -> None:
        shelf = _shelf()
        _show(tab, shelf + [_entry("S", None, _points(1.0))])
        spreads = {lamp: _base(_of(shelf, lamp, 1), _of(shelf, lamp, 2))
                   for lamp in SHELF}
        tab.rows.sort_by(_COL_SPREAD)
        upwards = [entry["lamp_id"] for entry in tab.rows._rendered]
        assert upwards[-1] == "S"
        assert [spreads[lamp] for lamp in upwards[:-1]] == sorted(
            spreads[lamp] for lamp in upwards[:-1])
        assert set(upwards[:2]) == {min(spreads, key=spreads.get)}
        tab.rows.sort_by(_COL_SPREAD)
        downwards = [entry["lamp_id"] for entry in tab.rows._rendered]
        assert spreads[downwards[1]] == max(spreads.values())
        assert tab.table.item(0, _COL_SPREAD).text() in (
            NO_VALUE, f"{max(spreads.values()):.1f}")

    def test_it_follows_the_class_of_the_match_row(
        self, tab: CompareTab,
    ) -> None:
        first = _points(1.0)
        second = [dict(p, ia=p["ia"] * (1.5 if p["ia"] < 5.0 else 1.0))
                  for p in first]
        entries = [_entry("A", 1, first), _entry("A", 2, second)]
        _show(tab, entries)
        shown = {}
        for cls in (AMP_CLASS_A, AMP_CLASS_B):
            combo = tab.matching.amp_class_combo
            combo.setCurrentIndex(combo.findData(cls))
            shown[cls] = tab.table.item(0, _COL_SPREAD).text()
            assert shown[cls] == f"{_base(*entries, amp_class=cls):.1f}"
        assert shown[AMP_CLASS_A] != shown[AMP_CLASS_B]

    def test_it_follows_the_number_of_shared_points_asked_for(
        self, tab: CompareTab,
    ) -> None:
        entries = [_entry("A", 1, _points(1.0)),
                   _entry("A", 2, _points(1.3, anodes=ANODES_V[:3],
                                          grids=GRIDS_V[:3]))]
        shared = compute_matching(entries[0]["points"],
                                  entries[1]["points"]).n_points
        tab.matching.min_overlap_spin.setValue(shared)
        _show(tab, entries)
        assert tab.table.item(0, _COL_SPREAD).text() != NO_VALUE
        tab.matching.min_overlap_spin.setValue(shared + 1)
        assert tab.table.item(0, _COL_SPREAD).text() == NO_VALUE


class TestTheCertificate:

    @staticmethod
    def _text(sections: str, lamps: str) -> Tuple[str, Any]:
        tubes, result = _match(_shelf(), sections)
        group = _group_of(tubes, result, *lamps)
        return "\n".join(build_compare_cert_fragments(
            group, tube_type=TUBE, entries=tubes,
            pair_info=result.pair_info, amp_class=AMP_CLASS_AB,
            mode_of=lambda entry: TOPOLOGY_TRIODE)), group

    def test_both_sections_says_how_the_tubes_were_compared(self) -> None:
        text, group = self._text(SECTIONS_BOTH, "AC")
        deltas = EN(LIST_SEPARATOR_KEY).join(
            EN("common.match_Section_delta", an=an,
               delta=f"{group.section_deltas[an]:.2f}") for an in (1, 2))
        assert EN("report.Cert_sections_both", deltas=deltas) in text
        assert EN("report.Cert_sections_mean_curves") not in text

    @pytest.mark.parametrize("sections, lamps", [(SECTIONS_BOTH, "AC"),
                                                 (SECTIONS_MEAN, "AB")])
    def test_a_whole_tube_has_a_row_for_each_measurement(
        self, sections: str, lamps: str,
    ) -> None:
        text, _group = self._text(sections, lamps)
        assert f"<th>{EN('report.Cert_th_an')}</th>" in text
        for lamp in lamps:
            for an in (1, 2):
                assert (f"<td>{lamp}</td><td>{an}</td>"
                        f"<td>{lamp}-{an}</td>") in text

    def test_a_mean_says_so(self) -> None:
        text, _group = self._text(SECTIONS_MEAN, "AB")
        assert EN("report.Cert_sections_mean_curves") in text
        assert EN("report.Cert_sections_both", deltas="")[:12] not in text

    def test_one_section_says_neither_and_names_its_section_where_it_is_two(
        self,
    ) -> None:
        first, _group = self._text(SECTIONS_FIRST, "AC")
        assert f"<th>{EN('report.Cert_th_an')}</th>" not in first
        assert EN("report.Cert_sections_mean_curves") not in first
        assert EN("report.Cert_sections_both", deltas="")[:12] not in first
        assert "<td>A</td><td>A-1</td>" in first
        second, _group = self._text(SECTIONS_SECOND, "AD")
        assert f"<th>{EN('report.Cert_th_an')}</th>" in second
        assert "<td>A</td><td>2</td><td>A-2</td>" in second


class TestTheCertificateOfTheTab:
    """The call site: what the tab hands the plot and the document."""

    @staticmethod
    def _exported(tab: CompareTab, tmp_path: Path,
                  monkeypatch: pytest.MonkeyPatch, sections: str,
                  lamps: str) -> Dict[str, Any]:
        import app.export_manager as export_manager
        import app.match_certificate as match_certificate
        import app.report_options_dialog as report_options_dialog
        from PySide6.QtGui import QPixmap

        _show(tab, _shelf())
        _set_sections(tab, sections)
        tab.matching.run(source="all")
        result = tab.matching.result
        result.groups = [_group_of(tab.matching.entries, result, *lamps)]
        monkeypatch.setattr(
            report_options_dialog, "ask_report_options",
            lambda *_a, **_k: report_options_dialog.ReportOptions(
                sections={"cert_metrics", "cert_plot"}, language="en"))
        monkeypatch.setattr(
            QFileDialog, "getSaveFileName",
            staticmethod(lambda *_a, **_k: (str(tmp_path / "c.pdf"), "")))
        monkeypatch.setattr(
            QMessageBox, "critical",
            staticmethod(lambda _parent, _title, text, *_a, **_k:
                         pytest.fail(f"the export failed: {text}")))
        seen: Dict[str, Any] = {}

        def pictured(members: Any, title: str = "", view: Any = None) -> Any:
            seen["members"] = members
            picture = QPixmap(8, 8)
            picture.fill()
            return picture

        monkeypatch.setattr(export_manager, "render_group_overlay_pixmap",
                            pictured)
        monkeypatch.setattr(match_certificate, "generate_certificate_pdf",
                            lambda *_a, **named: seen.update(named))
        tab.matching._export_certificate()
        return seen

    def test_a_whole_tube_is_drawn_by_the_curves_of_each_section(
        self, tab: CompareTab, tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        seen = self._exported(tab, tmp_path, monkeypatch, SECTIONS_BOTH, "AC")
        shelf = tab.rows.entries
        assert [one.label for one in seen["members"]] == [
            "A · 1", "A · 2", "C · 1", "C · 2"]
        assert [one.points for one in seen["members"]] == [
            _of(shelf, lamp, an)["points"] for lamp in "AC" for an in (1, 2)]
        text = "\n".join(seen["fragments"])
        assert "<td>A</td><td>2</td><td>A-2</td>" in text

    def test_the_mean_is_drawn_by_its_measurements_too(
        self, tab: CompareTab, tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        seen = self._exported(tab, tmp_path, monkeypatch, SECTIONS_MEAN, "AB")
        assert [one.label for one in seen["members"]] == [
            "A · 1", "A · 2", "B · 1", "B · 2"]
        assert EN("report.Cert_sections_mean_curves") in "\n".join(
            seen["fragments"])

    def test_one_section_is_drawn_under_the_lamp_alone(
        self, tab: CompareTab, tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        seen = self._exported(tab, tmp_path, monkeypatch, SECTIONS_SECOND,
                              "AD")
        shelf = tab.rows.entries
        assert seen["members"] == [("A", _of(shelf, "A", 2)["points"], None),
                                   ("D", _of(shelf, "D", 2)["points"], None)]
