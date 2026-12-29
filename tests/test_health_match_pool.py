"""The pool tubes are matched in is chosen — not left to the order of the
history table.

Tubes are matched among measurements taken under one set of conditions.
Which set was decided by the first row of the table: with the history
sorted by lamp or by anode voltage the same shelf gave another pool —
down to one lamp, and no pair where four could be made. The Match panel
now offers the sets the lamps were measured under, starts with the one
most lamps share, and the match runs in the one chosen.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, List, Optional, Tuple

import pytest

from app import health_matching
from app.health_history import (
    build_matching_conditions,
    matching_condition_sets,
)
from i18n_setup import t
from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE_CONNECTED,
)
from lm19.tube_matching import (
    MATCHING_PROTOCOL_INDIVIDUAL,
    MATCHING_PROTOCOL_SHARED,
    MATCHING_PROTOCOL_STRICT,
    MATCHING_PROTOCOLS,
    SERVO_AND_FIXED,
    SERVO_OF_THE_KEY,
    MatchResult,
    _conditions_compatible,
    _conditions_key,
    servo_of_pool,
    MATCH_MODE_GROUPS,
)
from tests._health_rig import make_health_tab


# the conditions most lamps of the shelf were measured under, and two
# others: a lone test at a lower anode voltage, and the servo runs
MAIN = (250.0, -7.3, 250.0, TOPOLOGY_PENTODE, False)
LOW = (200.0, -7.3, 250.0, TOPOLOGY_PENTODE, False)
SERVO = (250.0, -7.3, 250.0, TOPOLOGY_PENTODE, True)
TIED = (250.0, -9.2, 250.0, TOPOLOGY_TRIODE_CONNECTED, False)
# the point of MAIN and SERVO as shared bias pools it: both kinds of run
BOTH = MAIN[:SERVO_OF_THE_KEY] + (SERVO_AND_FIXED,)


def _entry(lamp_id: str, key: Tuple, when: str, ia: float = 46.0) -> Dict:
    ua, ug1, ug2, mode, servo = key
    return {"lamp_id": lamp_id, "timestamp": when, "tube_type": "EL84",
            "conditions": {"ua": ua, "ug1": ug1, "ug2": ug2, "an": 1,
                           "ug2_mode": mode, "bias_servo": servo},
            "srk": {"s": 11.0, "r": 30.0},
            "health": {"raw": {"ia_op": ia}, "index": 90.0}}


def _shelf() -> List[Dict]:
    """Newest first, as the history hands its entries over: one lamp
    tested at a lower anode voltage last of all, four lamps under the
    usual conditions before it (one of them five times), two servo runs
    and a triode-connected test."""
    return [
        _entry("L9", LOW, "2026-05-09T10:00:00"),
        _entry("L1", MAIN, "2026-05-01T10:00:00"),
        _entry("L1", MAIN, "2026-04-30T10:00:00"),
        _entry("L1", MAIN, "2026-04-29T10:00:00"),
        _entry("L1", MAIN, "2026-04-28T10:00:00"),
        _entry("L1", MAIN, "2026-04-27T10:00:00"),
        _entry("L2", MAIN, "2026-04-20T10:00:00", ia=45.0),
        _entry("L3", MAIN, "2026-04-19T10:00:00", ia=47.0),
        _entry("L4", MAIN, "2026-04-18T10:00:00", ia=44.0),
        _entry("L5", SERVO, "2026-05-05T10:00:00"),
        _entry("L6", SERVO, "2026-05-04T10:00:00"),
        _entry("L7", TIED, "2026-05-02T10:00:00"),
    ]


class TestTheSetsOfConditions:

    def test_they_are_counted_in_lamps_not_in_measurements(self) -> None:
        sets = dict(matching_condition_sets(_shelf(), TOPOLOGY_PENTODE))
        # five measurements of one lamp are one lamp
        assert sets == {MAIN: 4, SERVO: 2, LOW: 1}

    def test_the_most_numerous_comes_first(self) -> None:
        sets = matching_condition_sets(_shelf(), TOPOLOGY_PENTODE)
        assert [key for key, _lamps in sets] == [MAIN, SERVO, LOW]

    def test_the_order_of_the_entries_does_not_change_it(self) -> None:
        by_time = matching_condition_sets(_shelf(), TOPOLOGY_PENTODE)
        by_anode = matching_condition_sets(
            sorted(_shelf(), key=lambda e: e["conditions"]["ua"]),
            TOPOLOGY_PENTODE)
        by_lamp = matching_condition_sets(
            sorted(_shelf(), key=lambda e: e["lamp_id"], reverse=True),
            TOPOLOGY_PENTODE)
        assert by_time == by_anode == by_lamp

    def test_of_two_as_numerous_the_one_measured_last_comes_first(
            self) -> None:
        entries = [_entry("A", LOW, "2026-01-01T00:00:00"),
                   _entry("B", MAIN, "2026-03-01T00:00:00"),
                   _entry("C", SERVO, "2026-02-01T00:00:00")]
        for shuffled in (entries, entries[::-1], entries[1:] + entries[:1]):
            assert [key for key, _lamps in matching_condition_sets(
                shuffled, TOPOLOGY_PENTODE)] == [MAIN, SERVO, LOW]

    def test_measured_last_is_its_latest_measurement_wherever_it_stands(
            self) -> None:
        """One lamp measured under LOW long ago and again yesterday,
        another under MAIN in between: LOW was measured last, whichever
        of its two measurements comes first in the list."""
        old = _entry("A", LOW, "2026-01-01T00:00:00")
        new = _entry("A", LOW, "2026-05-01T00:00:00")
        between = _entry("B", MAIN, "2026-03-01T00:00:00")
        for entries in ([old, between, new], [new, between, old],
                        [between, old, new]):
            assert [key for key, _lamps in matching_condition_sets(
                entries, TOPOLOGY_PENTODE)] == [LOW, MAIN]

    def test_a_connection_has_its_own_sets(self) -> None:
        assert matching_condition_sets(
            _shelf(), TOPOLOGY_TRIODE_CONNECTED) == [(TIED, 1)]

    def test_no_measurement_of_a_connection_gives_no_set(self) -> None:
        assert matching_condition_sets([], TOPOLOGY_PENTODE) == []
        assert matching_condition_sets(
            [_entry("L7", TIED, "2026-05-02T10:00:00")],
            TOPOLOGY_PENTODE) == []


class TestTheConditionsOfAMatch:

    def test_they_are_those_most_lamps_were_measured_under(self) -> None:
        """Not those of the first row: the lone test at the lower anode
        voltage stands first here."""
        assert _shelf()[0]["conditions"]["ua"] == LOW[0]
        assert build_matching_conditions(_shelf(), TOPOLOGY_PENTODE) == MAIN

    def test_a_set_that_is_chosen_is_taken(self) -> None:
        for chosen in (LOW, SERVO, MAIN):
            assert build_matching_conditions(
                _shelf(), TOPOLOGY_PENTODE, chosen=chosen) == chosen
        # a list that holds the same values is the same choice
        assert build_matching_conditions(
            _shelf(), TOPOLOGY_PENTODE, chosen=list(LOW)) == LOW

    def test_a_set_none_of_the_entries_is_of_gives_way(self) -> None:
        """The panel offers the sets of the whole history; a match of
        selected rows may hold none of the set chosen."""
        only_servo = [e for e in _shelf() if e["conditions"]["bias_servo"]]
        assert build_matching_conditions(
            only_servo, TOPOLOGY_PENTODE, chosen=MAIN) == SERVO

    def test_a_set_of_another_connection_gives_way(self) -> None:
        assert build_matching_conditions(
            _shelf(), TOPOLOGY_PENTODE, chosen=TIED) == MAIN

    def test_without_measurements_there_are_none(self) -> None:
        assert build_matching_conditions([], TOPOLOGY_PENTODE) is None
        assert build_matching_conditions(
            [], TOPOLOGY_PENTODE, chosen=MAIN) is None


class TestThePanelOffersTheSets:

    @pytest.fixture
    def panel(self) -> Any:
        tab = make_health_tab()
        yield tab.match_panel
        tab.close()

    SETS = [(MAIN, 4), (SERVO, 2), (LOW, 1)]

    def test_in_the_order_given_and_starts_with_the_first(
            self, panel: Any) -> None:
        panel.set_condition_sets(self.SETS)
        assert panel.pool_combo.count() == 3
        assert panel.pool_combo.currentIndex() == 0
        assert panel.chosen_conditions() == MAIN
        assert panel.get_config().conditions == MAIN

    def test_each_item_says_the_point_and_the_number_of_lamps(
            self, panel: Any) -> None:
        panel.set_condition_sets(self.SETS)
        texts = [panel.pool_combo.itemText(i) for i in range(3)]
        assert texts[0] == t("health.match_Pool_item",
                             point="Ua=250  Ug1=-7.3  Ug2=250", lamps=4)
        assert texts[2] == t("health.match_Pool_item",
                             point="Ua=200  Ug1=-7.3  Ug2=250", lamps=1)
        # the servo set reads apart from the fixed-bias one at its point
        assert t("health.match_Cond_servo") in texts[1]
        assert t("health.match_Cond_servo") not in texts[0]
        assert len(set(texts)) == 3

    def test_the_choice_reaches_the_configuration_of_a_match(
            self, panel: Any) -> None:
        panel.set_condition_sets(self.SETS)
        panel.pool_combo.setCurrentIndex(2)
        assert panel.get_config().conditions == LOW

    def test_a_choice_stays_while_its_set_is_on_offer(
            self, panel: Any) -> None:
        panel.set_condition_sets(self.SETS)
        panel.pool_combo.setCurrentIndex(1)
        # the history was reloaded: another order, other counts
        panel.set_condition_sets([(LOW, 5), (MAIN, 4), (SERVO, 2)])
        assert panel.chosen_conditions() == SERVO
        assert panel.pool_combo.currentIndex() == 2

    def test_a_choice_that_is_gone_gives_way_to_the_first(
            self, panel: Any) -> None:
        panel.set_condition_sets(self.SETS)
        panel.pool_combo.setCurrentIndex(2)
        panel.set_condition_sets([(SERVO, 2), (MAIN, 1)])
        assert panel.chosen_conditions() == SERVO

    def test_with_nothing_on_offer_nothing_is_chosen(
            self, panel: Any) -> None:
        panel.set_condition_sets(self.SETS)
        panel.set_condition_sets([])
        assert panel.pool_combo.count() == 0
        assert panel.chosen_conditions() is None
        assert panel.get_config().conditions is None

    def test_the_list_explains_itself(self, panel: Any) -> None:
        assert panel.pool_combo.toolTip() == t(
            "tip.Health_match_pool",
            both=t("health.match_Cond_servo_and_fixed"))
        assert "%{" not in panel.pool_combo.toolTip()


class TestTheTabMatchesInThePoolChosen:

    @pytest.fixture
    def tab(self) -> Any:
        built = make_health_tab()
        built.history.shown = _shelf()
        built.matching._offer_the_connections()
        yield built
        built.close()

    @staticmethod
    def _matched(tab: Any, monkeypatch: pytest.MonkeyPatch,
                 **config: Any) -> Optional[Tuple]:
        """The conditions a match of the tab hands to the matching."""
        seen: Dict[str, Any] = {}

        def spy(entries: List[Dict], **named: Any) -> MatchResult:
            seen.update(named)
            return MatchResult(mode=MATCH_MODE_GROUPS, groups=[], unmatched=[])

        monkeypatch.setattr(health_matching, "match_tubes", spy)
        tab.matching.run(replace(tab.match_panel.get_config(), source="all", **config))
        return seen["conditions"]

    def test_the_panel_is_given_the_sets_of_the_history(
            self, tab: Any) -> None:
        assert tab.match_panel.tube_mode_combo.currentData() == (
            TOPOLOGY_PENTODE)
        assert tab.match_panel._pool_sets == [MAIN, SERVO, LOW]
        assert tab.match_panel.chosen_conditions() == MAIN

    def test_a_match_runs_in_the_pool_most_lamps_share(
            self, tab: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        """The newest test of the history — its first row — was taken at
        another anode voltage."""
        assert self._matched(tab, monkeypatch) == MAIN

    def test_a_match_runs_in_the_pool_chosen_in_the_panel(
            self, tab: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        tab.match_panel.pool_combo.setCurrentIndex(2)
        assert self._matched(tab, monkeypatch) == LOW
        tab.match_panel.pool_combo.setCurrentIndex(1)
        assert self._matched(tab, monkeypatch) == SERVO

    def test_another_connection_brings_its_own_sets(
            self, tab: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        combo = tab.match_panel.tube_mode_combo
        combo.setCurrentIndex(combo.findData(TOPOLOGY_TRIODE_CONNECTED))
        assert tab.match_panel._pool_sets == [TIED]
        assert self._matched(tab, monkeypatch) == TIED

    def test_a_reloaded_history_keeps_the_choice(self, tab: Any) -> None:
        tab.match_panel.pool_combo.setCurrentIndex(2)
        tab.history.shown = _shelf() + [
            _entry("L8", LOW, "2026-05-10T10:00:00")]
        tab.matching._offer_the_connections()
        assert tab.match_panel.chosen_conditions() == LOW


class TestTheSetsAreThoseTheProtocolMatchesIn:
    """Shared bias pools runs with and without the servo at one point,
    individual bias servo runs only; a list of the sets of strict under
    either said "servo pool (lamps: 2)" of a pool of six lamps, or of
    none."""

    @staticmethod
    def _sets(entries: List[Dict], protocol: str) -> List[Tuple]:
        return matching_condition_sets(entries, TOPOLOGY_PENTODE,
                                       protocol=protocol)

    def test_strict_keeps_runs_with_and_without_the_servo_apart(
            self) -> None:
        assert self._sets(_shelf(), MATCHING_PROTOCOL_STRICT) == [
            (MAIN, 4), (SERVO, 2), (LOW, 1)]

    def test_shared_bias_offers_a_point_measured_both_ways_once(
            self) -> None:
        assert self._sets(_shelf(), MATCHING_PROTOCOL_SHARED) == [
            (BOTH, 6), (LOW, 1)]

    def test_shared_bias_keeps_the_kind_of_a_point_measured_one_way(
            self) -> None:
        servo = [e for e in _shelf() if e["conditions"]["bias_servo"]]
        fixed = [e for e in _shelf() if not e["conditions"]["bias_servo"]]
        assert self._sets(servo, MATCHING_PROTOCOL_SHARED) == [(SERVO, 2)]
        assert self._sets(fixed, MATCHING_PROTOCOL_SHARED) == [
            (MAIN, 4), (LOW, 1)]

    def test_a_point_measured_both_ways_is_as_new_as_its_newest_run(
            self) -> None:
        """Of sets as numerous, the one measured last comes first: a set
        of both kinds was measured last when its newest run was."""
        entries = [_entry("A", MAIN, "2026-01-01T00:00:00"),
                   _entry("B", SERVO, "2026-05-01T00:00:00"),
                   _entry("C", LOW, "2026-03-01T00:00:00"),
                   _entry("D", LOW, "2026-03-02T00:00:00")]
        for shuffled in (entries, entries[::-1], entries[1:] + entries[:1]):
            assert self._sets(shuffled, MATCHING_PROTOCOL_SHARED) == [
                (BOTH, 2), (LOW, 2)]

    def test_individual_bias_offers_servo_runs_only(self) -> None:
        assert self._sets(_shelf(), MATCHING_PROTOCOL_INDIVIDUAL) == [
            (SERVO, 2)]
        fixed = [e for e in _shelf() if not e["conditions"]["bias_servo"]]
        assert self._sets(fixed, MATCHING_PROTOCOL_INDIVIDUAL) == []

    @pytest.mark.parametrize("protocol", MATCHING_PROTOCOLS)
    def test_a_set_holds_the_lamps_its_protocol_matches(
            self, protocol: str) -> None:
        """Read off the test the matching applies, not off the sets:
        each set counts the lamps whose measurements the protocol pools
        with it, its flag is that of those runs, and every measurement
        the protocol can pool at all lies in exactly one set."""
        measured = [e for e in _shelf()
                    if e["conditions"]["ug2_mode"] == TOPOLOGY_PENTODE]
        sets = self._sets(_shelf(), protocol)
        for key, lamps in sets:
            pooled = [e for e in measured if _conditions_compatible(
                _conditions_key(e), key, protocol)]
            assert lamps == len({e["lamp_id"] for e in pooled}), key
            assert key[SERVO_OF_THE_KEY] is servo_of_pool(
                _conditions_key(e) for e in pooled), key
        for entry in measured:
            own = _conditions_key(entry)
            poolable = any(_conditions_compatible(own, _conditions_key(e),
                                                  protocol)
                           for e in measured)
            holders = [key for key, _lamps in sets
                       if _conditions_compatible(own, key, protocol)]
            assert len(holders) == (1 if poolable else 0), entry["lamp_id"]

    def test_the_flag_of_a_pool_is_that_of_its_runs(self) -> None:
        assert servo_of_pool([MAIN, LOW]) is False
        assert servo_of_pool([SERVO]) is True
        assert servo_of_pool([MAIN, SERVO]) is SERVO_AND_FIXED
        assert servo_of_pool([SERVO, MAIN, SERVO]) is SERVO_AND_FIXED


class TestTheConditionsOfAMatchFollowTheProtocol:

    def test_shared_bias_matches_at_the_point_chosen_whatever_runs_hold_it(
            self) -> None:
        """The panel offers the point measured both ways; selected rows
        may hold only a fixed-bias run of it, and more lamps elsewhere —
        the match runs at the point chosen, and says the one way."""
        rows = [_entry("L2", MAIN, "2026-04-20T10:00:00"),
                _entry("L9", LOW, "2026-05-09T10:00:00"),
                _entry("L8", LOW, "2026-05-10T10:00:00")]
        assert build_matching_conditions(
            rows, TOPOLOGY_PENTODE, chosen=BOTH,
            protocol=MATCHING_PROTOCOL_SHARED) == MAIN
        # strict knows no such set: it gives way to the most numerous
        assert build_matching_conditions(
            rows, TOPOLOGY_PENTODE, chosen=BOTH,
            protocol=MATCHING_PROTOCOL_STRICT) == LOW

    def test_shared_bias_takes_a_set_of_strict_by_its_point(self) -> None:
        for chosen in (MAIN, SERVO):
            assert build_matching_conditions(
                _shelf(), TOPOLOGY_PENTODE, chosen=chosen,
                protocol=MATCHING_PROTOCOL_SHARED) == BOTH

    def test_individual_bias_takes_the_servo_runs_of_the_point(
            self) -> None:
        assert build_matching_conditions(
            _shelf(), TOPOLOGY_PENTODE, chosen=MAIN,
            protocol=MATCHING_PROTOCOL_INDIVIDUAL) == SERVO
        # a point without a servo run is no set of individual bias
        assert build_matching_conditions(
            _shelf(), TOPOLOGY_PENTODE, chosen=LOW,
            protocol=MATCHING_PROTOCOL_INDIVIDUAL) == SERVO

    def test_strict_takes_the_set_chosen_as_it_is(self) -> None:
        for chosen in (MAIN, SERVO, LOW):
            assert build_matching_conditions(
                _shelf(), TOPOLOGY_PENTODE, chosen=chosen,
                protocol=MATCHING_PROTOCOL_STRICT) == chosen


class TestThePanelSaysWhatASetHolds:

    @pytest.fixture
    def panel(self) -> Any:
        tab = make_health_tab()
        yield tab.match_panel
        tab.close()

    def test_a_point_measured_both_ways_says_so(self, panel: Any) -> None:
        panel.set_condition_sets([(BOTH, 6), (LOW, 1)])
        assert panel.pool_combo.itemText(0) == t(
            "health.match_Pool_item",
            point="Ua=250  Ug1=-7.3  Ug2=250  "
                  + t("health.match_Cond_servo_and_fixed"),
            lamps=6)
        assert t("health.match_Cond_servo") not in panel.pool_combo.itemText(0)
        assert panel.chosen_conditions() == BOTH

    @pytest.mark.parametrize("protocol", MATCHING_PROTOCOLS)
    def test_the_label_of_a_match_in_such_a_pool_says_so(
            self, panel: Any, protocol: str) -> None:
        combo = panel.protocol_combo
        combo.setCurrentIndex(combo.findData(protocol))
        panel.set_conditions(*BOTH[:3], BOTH[3], servo=SERVO_AND_FIXED)
        label = panel.conditions_label.text()
        assert t("health.match_Cond_servo_and_fixed") in label
        assert t("health.match_Cond_servo") not in label
        assert t("report.Cert_servo_strict") not in label

    def test_a_point_chosen_stays_chosen_when_the_protocol_changes(
            self, panel: Any) -> None:
        panel.set_condition_sets([(MAIN, 4), (SERVO, 2), (LOW, 1)])
        panel.pool_combo.setCurrentIndex(1)
        # shared bias: the point of the servo set is offered as one set
        # of both kinds — second in the list, not first
        panel.set_condition_sets([(LOW, 7), (BOTH, 6)])
        assert panel.chosen_conditions() == BOTH
        assert panel.pool_combo.currentIndex() == 1
        # and back: a set at that point, the first of them
        panel.set_condition_sets([(LOW, 7), (MAIN, 4), (SERVO, 2)])
        assert panel.chosen_conditions() == MAIN

    def test_a_set_of_another_point_still_gives_way_to_the_first(
            self, panel: Any) -> None:
        panel.set_condition_sets([(MAIN, 4), (LOW, 1)])
        panel.pool_combo.setCurrentIndex(1)
        panel.set_condition_sets([(SERVO, 2)])
        assert panel.chosen_conditions() == SERVO


class TestTheTabOffersTheSetsOfTheProtocol:

    @pytest.fixture
    def tab(self) -> Any:
        built = make_health_tab()
        built.history.shown = _shelf()
        built.matching._offer_the_connections()
        yield built
        built.close()

    @staticmethod
    def _protocol(tab: Any, protocol: str) -> None:
        combo = tab.match_panel.protocol_combo
        combo.setCurrentIndex(combo.findData(protocol))
        assert tab.match_panel.protocol() == protocol

    def test_a_change_of_protocol_offers_its_sets(self, tab: Any) -> None:
        self._protocol(tab, MATCHING_PROTOCOL_SHARED)
        assert tab.match_panel._pool_sets == [BOTH, LOW]
        self._protocol(tab, MATCHING_PROTOCOL_INDIVIDUAL)
        assert tab.match_panel._pool_sets == [SERVO]
        self._protocol(tab, MATCHING_PROTOCOL_STRICT)
        assert tab.match_panel._pool_sets == [MAIN, SERVO, LOW]

    def test_a_reloaded_history_offers_the_sets_of_the_protocol(
            self, tab: Any) -> None:
        self._protocol(tab, MATCHING_PROTOCOL_SHARED)
        tab.history.shown = _shelf() + [
            _entry("L8", LOW, "2026-05-10T10:00:00")]
        tab.matching._offer_the_connections()
        assert tab.match_panel._pool_sets == [BOTH, LOW]

    @staticmethod
    def _run(tab: Any, monkeypatch: pytest.MonkeyPatch,
             conditions_used: Optional[Tuple] = None) -> Dict[str, Any]:
        """What a match of the tab hands to the matching."""
        seen: Dict[str, Any] = {}

        def spy(entries: List[Dict], **named: Any) -> MatchResult:
            seen.update(named)
            return MatchResult(mode=MATCH_MODE_GROUPS, groups=[], unmatched=[],
                               conditions_used=conditions_used)

        monkeypatch.setattr(health_matching, "match_tubes", spy)
        tab.matching.run(replace(tab.match_panel.get_config(), source="all"))
        return seen

    def test_a_match_under_shared_bias_runs_in_the_point_of_both_kinds(
            self, tab: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        self._protocol(tab, MATCHING_PROTOCOL_SHARED)
        seen = self._run(tab, monkeypatch)
        assert seen["protocol"] == MATCHING_PROTOCOL_SHARED
        assert seen["conditions"] == BOTH
        label = tab.match_panel.conditions_label.text()
        assert t("health.match_Cond_servo_and_fixed") in label

    def test_the_label_says_what_the_pool_of_the_match_held(
            self, tab: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        """Find similar runs in the pool of its anchor: under shared bias
        the pool of a servo run of a point measured both ways holds the
        fixed-bias runs of the point too; under strict it does not."""
        self._protocol(tab, MATCHING_PROTOCOL_SHARED)
        self._run(tab, monkeypatch, conditions_used=SERVO)
        label = tab.match_panel.conditions_label.text()
        assert t("health.match_Cond_servo_and_fixed") in label
        assert t("health.match_Cond_servo") not in label
        self._protocol(tab, MATCHING_PROTOCOL_STRICT)
        self._run(tab, monkeypatch, conditions_used=SERVO)
        label = tab.match_panel.conditions_label.text()
        assert t("health.match_Cond_servo") in label
        assert t("health.match_Cond_servo_and_fixed") not in label
