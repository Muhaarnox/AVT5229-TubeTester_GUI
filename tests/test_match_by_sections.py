"""Tubes with two systems in one envelope are matched by the sections
the circuit uses.

A match used to treat every section as a tube of its own: section 1 of
one envelope was paired with section 2 of another, and two sections of
ONE envelope made "a pair". What stands for such a tube is now chosen:
both sections (each against the same section of the other tube, the
distance of two tubes being that of their worse section), the first
ones only, the second ones only, or the mean of the two (sections in
parallel). A section is never matched to the other section of another
tube.

The distances expected here are computed by the formula of
tests/_match_shelf.py, not by the functions under test.
"""
from __future__ import annotations

import math
from typing import Dict, List, Set, Tuple

import pytest

from lm19.constants import TOPOLOGY_PENTODE, TOPOLOGY_TRIODE
from lm19.tube_matching import (
    ANCHOR_ERR_NOT_FOUND,
    ANCHOR_ERR_OTHER_SECTION,
    DEFAULT_SECTION_MODE,
    DEFAULT_WEIGHTS_PENTODE,
    DEFAULT_WEIGHTS_TRIODE,
    EMPTY_GATE_LIMIT,
    LEGACY_SECTION_MODES,
    MATCH_ANCHOR_ERRORS,
    MATCHING_PROTOCOL_INDIVIDUAL,
    MATCHING_PROTOCOL_SHARED,
    SECTION_MODES,
    SECTION_OF_MODE,
    SECTIONS_BOTH,
    SECTIONS_FIRST,
    SECTIONS_MEAN,
    SECTIONS_SECOND,
    WHOLE_TUBE,
    MatchResult,
    TubeRecord,
    match_tubes,
    measurements_of,
    compute_distance,
    section_spreads,
    sections_named,
    tube_distance,
    MATCH_MODE_SIMILAR,
    MATCH_USE_BEST,
)
from tests._match_shelf import (
    SHELF,
    UA_V,
    UG1_V,
    WEIGHTS,
    distance,
    mean_of,
    shelf,
    shelf_entry,
    select_measurements,
)

# ── module local constants ──


def _pairs(result: MatchResult) -> Set[frozenset]:
    return {frozenset(rec.lamp_id for rec in group.records)
            for group in result.groups}


def _delta(result: MatchResult, *lamps: str) -> float:
    (group,) = [g for g in result.groups
                if {rec.lamp_id for rec in g.records} == set(lamps)]
    return group.delta


def _match(entries: List[Dict], sections: str, **more: object) -> MatchResult:
    return match_tubes(entries, sections=sections, weights=dict(WEIGHTS),
                       **more)


class TestTheShelfTellsTheModesApart:
    """The data of this file: every mode gives pairs or distances of its
    own, or a mode done as another one would pass."""

    def test_every_mode_reads_the_shelf_differently(self) -> None:
        read = {}
        for mode in SECTION_MODES:
            result = _match(shelf(), mode)
            read[mode] = sorted(
                (sorted(rec.lamp_id for rec in group.records),
                 round(group.delta, 6)) for group in result.groups)
        assert len({str(value) for value in read.values()}) == len(
            SECTION_MODES), read


class TestOneSectionOfEveryTube:

    def test_the_first_sections(self) -> None:
        result = _match(shelf(), SECTIONS_FIRST)
        assert _pairs(result) == {frozenset("AC"), frozenset("BD")}
        assert _delta(result, "A", "C") == pytest.approx(
            distance(SHELF["A"][0], SHELF["C"][0]))
        assert _delta(result, "B", "D") == pytest.approx(
            distance(SHELF["B"][0], SHELF["D"][0]))

    def test_the_second_sections(self) -> None:
        result = _match(shelf(), SECTIONS_SECOND)
        assert _pairs(result) == {frozenset("AD"), frozenset("BC")}
        assert _delta(result, "A", "D") == pytest.approx(
            distance(SHELF["A"][1], SHELF["D"][1]))
        assert _delta(result, "B", "C") == pytest.approx(
            distance(SHELF["B"][1], SHELF["C"][1]))

    @pytest.mark.parametrize("mode", sorted(SECTION_OF_MODE))
    def test_every_record_is_a_measurement_of_that_section(
        self, mode: str,
    ) -> None:
        result = _match(shelf(), mode)
        records = [rec for group in result.groups for rec in group.records]
        assert len(records) == len(SHELF)
        assert {rec.an for rec in records} == {SECTION_OF_MODE[mode]}
        assert all(not rec.sections and not rec.mean_of for rec in records)
        assert all(group.section_deltas is None for group in result.groups)

    def test_a_tube_measured_on_the_other_section_is_not_in_the_pool(
        self,
    ) -> None:
        """Not in a pair and not among the unmatched: it was not asked
        about."""
        entries = shelf() + [shelf_entry("E", 2, SHELF["A"][0])]
        result = _match(entries, SECTIONS_FIRST)
        named = [rec.lamp_id for group in result.groups
                 for rec in group.records] + [
                     rec.lamp_id for rec in result.unmatched]
        assert "E" not in named
        assert sorted(named) == sorted(SHELF)

    def test_a_tube_with_one_system_is_its_first_section(self) -> None:
        """A measurement that names no section is of the first one."""
        entries = [shelf_entry(lamp, None, SHELF[lamp][0]) for lamp in SHELF]
        first = _match(entries, SECTIONS_FIRST)
        assert _pairs(first) == {frozenset("AC"), frozenset("BD")}
        second = _match(entries, SECTIONS_SECOND)
        assert second.groups == [] and second.unmatched == []


class TestBothSections:

    def _expected(self, one: str, other: str) -> Dict[int, float]:
        return {an: distance(SHELF[one][an - 1], SHELF[other][an - 1])
                for an in (1, 2)}

    def test_a_section_meets_the_same_section_of_the_other_tube(
        self,
    ) -> None:
        result = _match(shelf(), SECTIONS_BOTH)
        assert _pairs(result) == {frozenset("AC"), frozenset("BD")}

    def test_two_tubes_are_as_far_apart_as_their_worse_section(
        self,
    ) -> None:
        result = _match(shelf(), SECTIONS_BOTH)
        for one, other in ("AC", "BD"):
            expected = self._expected(one, other)
            # the two sections differ: the larger is not the smaller,
            # the mean or the sum of them
            assert max(expected.values()) > 2.0 * min(expected.values())
            assert _delta(result, one, other) == pytest.approx(
                max(expected.values()))

    def test_the_distance_of_each_section_is_said(self) -> None:
        result = _match(shelf(), SECTIONS_BOTH)
        for group in result.groups:
            one, other = sorted(rec.lamp_id for rec in group.records)
            expected = self._expected(one, other)
            assert group.section_deltas == pytest.approx(expected)
            assert group.delta == pytest.approx(
                max(group.section_deltas.values()))

    @pytest.mark.parametrize("far", [(14.0, 8.4, 4.4), (2.0, 1.2, 19.0)], ids=["strong", "weak"])
    def test_the_others_of_the_pool_change_nothing_between_two(self, far: Tuple[float, float, float]) -> None:
        entries = shelf() + [shelf_entry("E", 1, far), shelf_entry("F", 1, far)]
        result = _match(entries, SECTIONS_BOTH)
        assert _delta(result, "A", "C") == pytest.approx(
            max(distance(SHELF["A"][an], SHELF["C"][an]) for an in (0, 1)))
        # the two tubes of one system are a pair of their own
        assert frozenset("EF") in _pairs(result)

    def test_the_record_of_a_tube_carries_its_sections(self) -> None:
        records = select_measurements(shelf(), sections=SECTIONS_BOTH)
        assert sorted(rec.lamp_id for rec in records) == sorted(SHELF)
        for rec in records:
            assert rec.an == WHOLE_TUBE
            assert [part.an for part in rec.sections] == [1, 2]
            assert rec.mean_of == ()
            assert (rec.ia, rec.s, rec.r) == pytest.approx(
                mean_of(rec.lamp_id))
            assert [(part.ia, part.s, part.r) for part in rec.sections] == [
                pytest.approx(SHELF[rec.lamp_id][0]),
                pytest.approx(SHELF[rec.lamp_id][1])]
            assert measurements_of(rec) == rec.sections
            assert sections_named(rec) == "1+2"

    def test_a_section_never_meets_the_other_section_of_another_tube(
        self,
    ) -> None:
        """Two tubes measured on different sections, with the very same
        figures: no pair, and both are shown as left over."""
        same = SHELF["A"][0]
        result = _match([shelf_entry("E", 1, same), shelf_entry("F", 2, same)],
                        SECTIONS_BOTH)
        assert result.groups == []
        assert sorted(rec.lamp_id for rec in result.unmatched) == ["E", "F"]

    def test_a_tube_measured_on_one_section_is_no_pair_for_a_whole_one(
        self,
    ) -> None:
        entries = [shelf_entry("A", 1, SHELF["A"][0]), shelf_entry("A", 2, SHELF["A"][1]),
                   shelf_entry("E", 1, SHELF["A"][0])]
        result = _match(entries, SECTIONS_BOTH)
        assert result.groups == []
        assert sorted(rec.lamp_id for rec in result.unmatched) == ["A", "E"]
        records = select_measurements(entries, sections=SECTIONS_BOTH)
        whole, half = sorted(records, key=lambda rec: rec.lamp_id)
        assert math.isinf(tube_distance(whole, half, WEIGHTS))
        assert math.isinf(tube_distance(half, whole, WEIGHTS))

    def test_tubes_with_one_system_are_matched_as_ever(self) -> None:
        """The default mode on tubes that have no second section is the
        match by their one section."""
        entries = [shelf_entry(lamp, None, SHELF[lamp][0]) for lamp in SHELF]
        both = _match(entries, SECTIONS_BOTH)
        first = _match(entries, SECTIONS_FIRST)
        assert _pairs(both) == _pairs(first) == {
            frozenset("AC"), frozenset("BD")}
        assert _delta(both, "A", "C") == pytest.approx(
            _delta(first, "A", "C"))
        assert all(group.section_deltas is None for group in both.groups)

    def test_it_is_the_mode_a_match_starts_in(self) -> None:
        assert DEFAULT_SECTION_MODE == SECTIONS_BOTH
        default = match_tubes(shelf(), weights=dict(WEIGHTS))
        assert _pairs(default) == _pairs(_match(shelf(), SECTIONS_BOTH))
        assert _delta(default, "A", "C") == pytest.approx(
            _delta(_match(shelf(), SECTIONS_BOTH), "A", "C"))

    def test_a_group_of_four_is_as_far_apart_as_its_worst_two(self) -> None:
        result = _match(shelf(), SECTIONS_BOTH, group_size=4)
        (group,) = result.groups
        lamps = sorted(SHELF)
        worst = {an: max(distance(SHELF[one][an - 1], SHELF[other][an - 1])
                         for i, one in enumerate(lamps)
                         for other in lamps[i + 1:])
                 for an in (1, 2)}
        assert group.section_deltas == pytest.approx(worst)
        assert group.delta == pytest.approx(max(worst.values()))


class TestTheMeanOfTheSections:

    def test_the_tubes_are_matched_by_their_means(self) -> None:
        result = _match(shelf(), SECTIONS_MEAN)
        assert _pairs(result) == {frozenset("AB"), frozenset("CD")}
        # A and B mirror each other: as means they are one tube
        assert _delta(result, "A", "B") == pytest.approx(0.0, abs=1e-9)
        assert _delta(result, "C", "D") == pytest.approx(
            distance(mean_of("C"), mean_of("D")))

    def test_the_record_says_what_it_is_the_mean_of(self) -> None:
        for rec in select_measurements(shelf(), sections=SECTIONS_MEAN):
            assert rec.an == WHOLE_TUBE
            assert rec.sections == ()
            assert [part.an for part in rec.mean_of] == [1, 2]
            assert measurements_of(rec) == rec.mean_of
            assert (rec.ia, rec.s, rec.r) == pytest.approx(
                mean_of(rec.lamp_id))
            assert sections_named(rec) == "1+2"

    def test_no_distance_of_a_section_is_said(self) -> None:
        result = _match(shelf(), SECTIONS_MEAN)
        assert all(group.section_deltas is None for group in result.groups)

    def test_a_tube_measured_on_one_section_is_no_mean(self) -> None:
        """Its one section is not what the mean of another tube is
        compared with."""
        entries = [shelf_entry("A", 1, SHELF["A"][0]), shelf_entry("A", 2, SHELF["A"][1]),
                   shelf_entry("E", 1, mean_of("A"))]
        result = _match(entries, SECTIONS_MEAN)
        assert result.groups == []
        assert sorted(rec.lamp_id for rec in result.unmatched) == ["A", "E"]


class TestTheGateOfTheProtocol:
    """Both systems of a tube sit in the same amplifier: the gate of the
    protocol has to hold for each of them."""

    def _servo(self, lamp: str, an: int, plan_ma: float,
               shift_v: float) -> Dict:
        return shelf_entry(
            lamp, an, (8.0, 4.8, 7.8),
            conditions={"bias_servo": True},
            health={"raw": {"ia_op": 8.0, "ia_plan_ma": plan_ma},
                    "metrics": {"bias_shift_v": shift_v}})

    def test_shared_bias_one_section_out_of_balance_is_no_pair(self) -> None:
        entries = [self._servo("A", 1, 8.0, 0.1), self._servo("A", 2, 8.0, 0.1),
                   self._servo("B", 1, 8.1, 0.1), self._servo("B", 2, 10.0, 0.1)]
        result = _match(entries, SECTIONS_BOTH,
                        protocol=MATCHING_PROTOCOL_SHARED,
                        max_iq_imbalance_pct=10.0)
        assert result.groups == []
        # as means the two would pass: 8.0 against 9.05 is over the gate
        # too, so the pin below takes a gate both sections pass
        passed = _match(entries, SECTIONS_BOTH,
                        protocol=MATCHING_PROTOCOL_SHARED,
                        max_iq_imbalance_pct=30.0)
        (group,) = passed.groups
        # the imbalance of the group is that of its worse section
        assert group.iq_imbalance_ma == pytest.approx(2.0)

    def test_shared_bias_two_sections_that_make_up_for_each_other_are_no_pair(self) -> None:
        """Strong in its first section and weak in its second beside a tube
        that is the other way round: the two are alike on the average alone."""
        entries = [self._servo("A", 1, 9.0, 0.1), self._servo("A", 2, 7.0, 0.1),
                   self._servo("B", 1, 7.0, 0.1), self._servo("B", 2, 9.0, 0.1)]
        result = _match(entries, SECTIONS_BOTH, protocol=MATCHING_PROTOCOL_SHARED, max_iq_imbalance_pct=10.0)
        assert result.groups == [] and result.empty_reasons == (EMPTY_GATE_LIMIT,)

    def test_shared_bias_the_first_sections_alone_pass(self) -> None:
        entries = [self._servo("A", 1, 8.0, 0.1), self._servo("A", 2, 8.0, 0.1),
                   self._servo("B", 1, 8.1, 0.1), self._servo("B", 2, 10.0, 0.1)]
        result = _match(entries, SECTIONS_FIRST,
                        protocol=MATCHING_PROTOCOL_SHARED,
                        max_iq_imbalance_pct=10.0)
        (group,) = result.groups
        assert group.iq_imbalance_ma == pytest.approx(0.1)

    def test_individual_bias_one_section_out_of_range_is_no_pair(
        self,
    ) -> None:
        limit_pct = 10.0                      # 0.8 V of the plan bias
        entries = [self._servo("A", 1, 8.0, 0.2), self._servo("A", 2, 8.0, 0.2),
                   self._servo("B", 1, 8.0, 0.2), self._servo("B", 2, 8.0, 1.5)]
        both = _match(entries, SECTIONS_BOTH,
                      protocol=MATCHING_PROTOCOL_INDIVIDUAL,
                      bias_adjust_range_pct=limit_pct)
        assert both.groups == []
        first = _match(entries, SECTIONS_FIRST,
                       protocol=MATCHING_PROTOCOL_INDIVIDUAL,
                       bias_adjust_range_pct=limit_pct)
        assert _pairs(first) == {frozenset("AB")}


class TestFindSimilar:

    def _ranking(self, result: MatchResult) -> List[str]:
        return [group.records[0].lamp_id for group in result.groups]

    def test_the_tubes_are_ranked_by_their_worse_section(self) -> None:
        result = _match(shelf(), SECTIONS_BOTH, mode=MATCH_MODE_SIMILAR,
                        anchor_lamp_id="A", anchor_an=1)
        expected = {lamp: max(distance(SHELF["A"][an], SHELF[lamp][an])
                              for an in (0, 1)) for lamp in "BCD"}
        assert self._ranking(result) == sorted(expected, key=expected.get)
        for group in result.groups:
            lamp = group.records[0].lamp_id
            assert group.delta == pytest.approx(expected[lamp])
            assert group.section_deltas == pytest.approx({
                an: distance(SHELF["A"][an - 1], SHELF[lamp][an - 1])
                for an in (1, 2)})

    def test_the_anchor_is_the_whole_tube_and_no_candidate(self) -> None:
        result = _match(shelf(), SECTIONS_BOTH, mode=MATCH_MODE_SIMILAR,
                        anchor_lamp_id="A", anchor_an=2)
        assert result.anchor.lamp_id == "A"
        assert [part.an for part in result.anchor.sections] == [1, 2]
        assert "A" not in self._ranking(result)

    @pytest.mark.parametrize("clicked", [1, 2])
    def test_a_match_of_one_section_asks_about_that_section(
        self, clicked: int,
    ) -> None:
        """Whichever row of the tube was clicked."""
        result = _match(shelf(), SECTIONS_FIRST, mode=MATCH_MODE_SIMILAR,
                        anchor_lamp_id="A", anchor_an=clicked)
        assert result.anchor_error is None
        assert result.anchor.an == 1
        expected = {lamp: distance(SHELF["A"][0], SHELF[lamp][0])
                    for lamp in "BCD"}
        assert self._ranking(result) == sorted(expected, key=expected.get)

    def test_the_pool_is_that_of_the_section_asked_about(self) -> None:
        """The clicked row is of the second section, measured at another
        anode voltage than the first ones: the first sections are ranked
        where THEY were measured."""
        elsewhere = 200.0
        entries = [e for e in shelf() if not (
            e["lamp_id"] == "A" and e["conditions"]["an"] == 2)]
        entries.append(shelf_entry("A", 2, SHELF["A"][1], ua=elsewhere))
        result = _match(entries, SECTIONS_FIRST, mode=MATCH_MODE_SIMILAR,
                        anchor_lamp_id="A", anchor_an=2)
        assert result.anchor_error is None
        assert result.anchor.an == 1
        assert result.conditions_used[0] == UA_V != elsewhere
        assert sorted(self._ranking(result)) == ["B", "C", "D"]

    def test_a_tube_without_figures_is_a_tube_not_found(self) -> None:
        """Whatever section is asked about: the reason is not its
        section."""
        bare = {"lamp_id": "X", "timestamp": "2026-03-05T10:00:00",
                "conditions": {"ua": UA_V, "ug1": UG1_V, "ug2": 0.0,
                               "an": 1, "ug2_mode": TOPOLOGY_TRIODE},
                "srk": {}, "health": {}}
        for mode in (SECTIONS_FIRST, SECTIONS_SECOND, SECTIONS_BOTH):
            result = _match(shelf() + [bare], mode, mode=MATCH_MODE_SIMILAR,
                            anchor_lamp_id="X", anchor_an=1)
            assert result.anchor_error == ANCHOR_ERR_NOT_FOUND, mode

    def test_a_named_measurement_of_the_other_section_is_refused(
        self,
    ) -> None:
        """"Find similar (this measurement)" on a row of the second
        section, the match set to the first ones: said, not answered
        about another measurement."""
        second = next(e for e in shelf() if e["lamp_id"] == "A"
                      and e["conditions"]["an"] == 2)
        result = _match(shelf(), SECTIONS_FIRST, mode=MATCH_MODE_SIMILAR,
                        anchor_lamp_id="A", anchor_an=2,
                        anchor_timestamp=second["timestamp"])
        assert result.anchor_error == ANCHOR_ERR_OTHER_SECTION
        assert result.anchor_error in MATCH_ANCHOR_ERRORS
        assert result.groups == [] and result.anchor is None

    @pytest.mark.parametrize("mode, an", [(SECTIONS_FIRST, 1),
                                          (SECTIONS_SECOND, 2)])
    def test_a_named_measurement_of_the_section_asked_about_is_the_anchor(
        self, mode: str, an: int,
    ) -> None:
        """An older measurement of that section, named: it is the
        anchor, not the latest one and not a refusal."""
        older = shelf_entry("A", an, (7.7, 4.6, 8.1), when="2026-01-15T10:00:00")
        result = _match(shelf() + [older], mode, mode=MATCH_MODE_SIMILAR,
                        anchor_lamp_id="A", anchor_an=an,
                        anchor_timestamp=older["timestamp"])
        assert result.anchor_error is None
        assert result.anchor.timestamp == older["timestamp"]
        assert (result.anchor.an, result.anchor.ia) == (an, pytest.approx(7.7))
        assert sorted(self._ranking(result)) == ["B", "C", "D"]

    def test_a_tube_measured_on_the_other_section_alone_is_refused_too(
        self,
    ) -> None:
        """The tube is in the history, its first section is not: the
        reason is its section, not a tube that cannot be found."""
        entries = shelf() + [shelf_entry("E", 2, SHELF["A"][1])]
        result = _match(entries, SECTIONS_FIRST, mode=MATCH_MODE_SIMILAR,
                        anchor_lamp_id="E", anchor_an=2)
        assert result.anchor_error == ANCHOR_ERR_OTHER_SECTION
        assert result.groups == [] and result.anchor is None
        # with both sections asked about, the tube stands as it is
        whole = _match(entries, SECTIONS_BOTH, mode=MATCH_MODE_SIMILAR,
                       anchor_lamp_id="E", anchor_an=2)
        assert whole.anchor_error is None and whole.anchor.lamp_id == "E"

    def test_a_named_measurement_stands_for_its_section_of_the_tube(
        self,
    ) -> None:
        """An older measurement of the first section, named: the tube of
        the anchor is that measurement and the latest one of the other
        section."""
        older = shelf_entry("A", 1, (7.6, 4.6, 8.0), when="2026-01-15T10:00:00")
        result = _match(shelf() + [older], SECTIONS_BOTH, mode=MATCH_MODE_SIMILAR,
                        anchor_lamp_id="A", anchor_an=1,
                        anchor_timestamp=older["timestamp"])
        first, second = result.anchor.sections
        assert first.timestamp == older["timestamp"]
        assert (first.ia, first.s, first.r) == pytest.approx((7.6, 4.6, 8.0))
        assert (second.ia, second.s, second.r) == pytest.approx(SHELF["A"][1])
        # without the name the latest measurement of the section stands
        latest = _match(shelf() + [older], SECTIONS_BOTH, mode=MATCH_MODE_SIMILAR,
                        anchor_lamp_id="A", anchor_an=1)
        assert latest.anchor.sections[0].timestamp != older["timestamp"]

    def test_tubes_measured_on_other_sections_are_shown_as_left_out(
        self,
    ) -> None:
        entries = shelf() + [shelf_entry("E", 1, SHELF["A"][0])]
        result = _match(entries, SECTIONS_BOTH, mode=MATCH_MODE_SIMILAR,
                        anchor_lamp_id="A", anchor_an=1)
        assert "E" not in self._ranking(result)
        assert [rec.lamp_id for rec in result.unmatched] == ["E"]

    def test_the_mean_is_ranked_by_the_mean(self) -> None:
        result = _match(shelf(), SECTIONS_MEAN, mode=MATCH_MODE_SIMILAR,
                        anchor_lamp_id="A", anchor_an=1)
        assert self._ranking(result)[0] == "B"
        assert result.groups[0].delta == pytest.approx(0.0, abs=1e-9)
        assert result.anchor.mean_of and not result.anchor.sections


class TestTheModes:

    def test_what_the_modes_were_called_before(self) -> None:
        assert set(LEGACY_SECTION_MODES.values()) <= set(SECTION_MODES)
        assert not set(LEGACY_SECTION_MODES) & set(SECTION_MODES)
        assert LEGACY_SECTION_MODES["combined"] == SECTIONS_MEAN

    def test_an_unknown_mode_is_an_error(self) -> None:
        with pytest.raises(ValueError):
            match_tubes(shelf(), sections="each")
        # also where a match would have answered before reading a tube
        with pytest.raises(ValueError):
            match_tubes(shelf(), sections="each", mode=MATCH_MODE_SIMILAR,
                        anchor_lamp_id="nobody")

    def test_the_pool_keeps_one_measurement_of_a_section(self) -> None:
        """The latest one — or the one with the best index, where asked."""
        older = shelf_entry("A", 1, (7.9, 4.7, 8.0), when="2026-01-15T10:00:00",
                            health={"raw": {"ia_op": 7.9}, "index": 99.0})
        entries = shelf() + [older]
        latest = {rec.lamp_id: rec for rec in select_measurements(
            entries, sections=SECTIONS_FIRST)}
        assert latest["A"].ia == pytest.approx(SHELF["A"][0][0])
        best = {rec.lamp_id: rec for rec in select_measurements(
            entries, use=MATCH_USE_BEST, sections=SECTIONS_BOTH)}
        assert best["A"].sections[0].ia == pytest.approx(7.9)
        assert best["A"].sections[1].ia == pytest.approx(SHELF["A"][1][0])


class TestTheSpreadOfTheSections:
    """How far apart the two sections of one tube are — a figure of the
    tube, whatever else is in the history."""

    def _records(self, lamp: str) -> List[TubeRecord]:
        return sorted(select_measurements(
            [e for e in shelf() if e["lamp_id"] == lamp],
            sections=SECTIONS_BOTH)[0].sections, key=lambda rec: rec.an)

    def test_the_figures_are_shares_of_the_mean_of_the_two(self) -> None:
        for lamp in SHELF:
            one, other = self._records(lamp)
            assert compute_distance(one, other, WEIGHTS) == pytest.approx(
                distance(SHELF[lamp][0], SHELF[lamp][1]))

    def test_both_measurements_of_a_tube_carry_it(self) -> None:
        entries = shelf()
        spreads = section_spreads(entries)
        assert set(spreads) == {id(entry) for entry in entries}
        for entry in entries:
            lamp = entry["lamp_id"]
            assert spreads[id(entry)] == pytest.approx(
                distance(SHELF[lamp][0], SHELF[lamp][1]))
        # the mirrored tubes are as far apart inside, the even ones are not
        by_lamp = {e["lamp_id"]: spreads[id(e)] for e in entries}
        assert by_lamp["A"] == pytest.approx(by_lamp["B"])
        assert by_lamp["C"] < 0.2 * by_lamp["A"]

    def test_an_older_measurement_is_compared_with_the_latest_of_the_other(
        self,
    ) -> None:
        older = shelf_entry("A", 2, (8.0, 4.8, 7.8), when="2026-01-15T10:00:00")
        newest = shelf_entry("A", 2, (7.1, 4.25, 8.5), when="2026-04-01T10:00:00")
        first = next(e for e in shelf() if e["lamp_id"] == "A"
                     and e["conditions"]["an"] == 1)
        spreads = section_spreads([older, first, newest])
        one = SHELF["A"][0]
        assert spreads[id(first)] == pytest.approx(distance(one, (7.1, 4.25, 8.5)))
        # the older one of the second section: against the first section
        assert spreads[id(older)] == pytest.approx(distance(one, (8.0, 4.8, 7.8)))
        assert spreads[id(older)] != pytest.approx(spreads[id(newest)])

    def test_a_tube_measured_on_one_section_has_none(self) -> None:
        single = shelf_entry("E", None, SHELF["A"][0])
        half = shelf_entry("F", 2, SHELF["A"][1])
        assert section_spreads([single, half]) == {}

    def test_measurements_under_other_conditions_are_other_tubes(
        self,
    ) -> None:
        first = shelf_entry("A", 1, SHELF["A"][0])
        elsewhere = shelf_entry("A", 2, SHELF["A"][1], ua=200.0)
        assert section_spreads([first, elsewhere]) == {}

    def test_a_measurement_without_its_figures_is_left_out(self) -> None:
        bare = {"lamp_id": "A", "timestamp": "2026-03-02T10:00:00",
                "conditions": {"ua": UA_V, "ug1": UG1_V, "ug2": 0.0,
                               "an": 2, "ug2_mode": TOPOLOGY_TRIODE},
                "srk": {}, "health": {}}
        first = shelf_entry("A", 1, SHELF["A"][0])
        assert section_spreads([first, bare]) == {}

    def test_the_weights_are_those_of_the_connection(self) -> None:
        """Two sections that differ in resistance alone: apart for a
        triode, the same for a tube whose resistance is not weighed."""
        assert DEFAULT_WEIGHTS_PENTODE["r"] == 0.0 < DEFAULT_WEIGHTS_TRIODE["r"]
        figures = ((8.0, 4.8, 7.0), (8.0, 4.8, 9.0))
        for mode, apart in ((TOPOLOGY_TRIODE, True), (TOPOLOGY_PENTODE, False)):
            entries = [shelf_entry("A", an, figures[an - 1], mode=mode)
                       for an in (1, 2)]
            spreads = section_spreads(entries)
            assert (spreads[id(entries[0])] > 1.0) is apart
            assert spreads[id(entries[0])] == pytest.approx(
                spreads[id(entries[1])])
