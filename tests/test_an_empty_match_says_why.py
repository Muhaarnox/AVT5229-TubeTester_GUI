"""A Health match that gives no group says what kept the tubes apart.

Before, a match without a group showed a bare dash: the tubes left
without a pair were not listed, the gate of the protocol that refused
them was not named, and an individual-bias match on a pool without servo
runs said nothing of what it needs. A "find similar" of one section in a
pool of one lamp said there was no measurement of the section — while
the anchor is one.

Each reason is pinned in the core (``match_tubes`` →
``MatchResult.empty_reasons``) in both of its forms — a match of groups
and a "find similar" — and on the tab: the lamps without a pair are
listed and the reason is said with the figures the match ran with.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, List, Optional, Tuple

import pytest

from i18n_setup import t
from lm19.constants import TOPOLOGY_TRIODE
from lm19.tube_matching import (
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
    MATCH_EMPTY_REASONS,
    MATCHING_PROTOCOL_INDIVIDUAL,
    MATCHING_PROTOCOL_SHARED,
    MATCHING_PROTOCOL_STRICT,
    MATCHING_PROTOCOLS,
    SECTIONS_BOTH,
    SECTIONS_FIRST,
    SECTIONS_SECOND,
    MatchResult,
    match_tubes,
    MATCH_MODE_GROUPS,
    MATCH_MODE_SIMILAR,
)
from tests._health_rig import make_health_tab
from tests._match_shelf import SHELF, WEIGHTS, shelf_entry


# the δIq gate and the bias range of the shipped configuration (%)
IQ_LIMIT_PCT = 10.0
BIAS_LIMIT_PCT = 30.0
PLAN_BIAS_V = -8.0
# plan-point currents (mA) a common bias leaves 22 % apart: over the gate
IA_PLAN_LOW, IA_PLAN_HIGH = 30.0, 37.5
# bias shifts (V): one within 30 % of the plan bias, one beyond it
SHIFT_WITHIN_V, SHIFT_BEYOND_V = -1.0, -3.2
FAR_APART = 0.5    # a Max Δ every pair of the shelf is farther apart than
# the current (mA) the bias servo brings every tube of a pool to, and the one
# another reference brings it to
SERVO_TARGET, OTHER_TARGET = 8.0, 6.0


def _servo(lamp: str, an: int, *, ia_plan: Optional[float] = None,
           shift: Optional[float] = None, target: float = SERVO_TARGET,
           **more: Any) -> Dict:
    """A servo test of one section of a lamp of the shelf: at the bias that
    brought it to ``target`` its current is that one."""
    raw: Dict[str, Any] = {"ia_op": target}
    if ia_plan is not None:
        raw["ia_plan_ma"] = ia_plan
    metrics = {} if shift is None else {"bias_shift_v": shift}
    return shelf_entry(lamp, an, (target,) + SHELF[lamp][an - 1][1:],
                       conditions={"bias_servo": True},
                       health={"raw": raw, "metrics": metrics, "index": 90.0,
                               "bias_servo": {"ref_ia": target}},
                       **more)


def _without_r(lamp: str) -> Dict:
    """A test whose anode resistance came out negative: none was measured."""
    ia, s, r = SHELF[lamp][0]
    return shelf_entry(lamp, 1, (ia, s, -r))


def _fixed(lamp: str, an: int, ia: Optional[float] = None) -> Dict:
    figures = SHELF[lamp][an - 1]
    if ia is not None:
        figures = (ia,) + figures[1:]
    return shelf_entry(lamp, an, figures)


def _match(entries: List[Dict], **more: Any) -> MatchResult:
    more.setdefault("weights", dict(WEIGHTS))
    more.setdefault("max_iq_imbalance_pct", IQ_LIMIT_PCT)
    more.setdefault("bias_adjust_range_pct", BIAS_LIMIT_PCT)
    return match_tubes(entries, **more)


def _similar(entries: List[Dict], anchor: str, **more: Any) -> MatchResult:
    return _match(entries, mode=MATCH_MODE_SIMILAR, anchor_lamp_id=anchor, **more)


# Each case: entries, the settings of the match, the reasons the core
# gives — once as groups, once as "find similar" around lamp A. The data
# of a case are chosen so that the other reasons do not hold.
_SHARED_APART = [_fixed("A", 1, IA_PLAN_LOW), _fixed("B", 1, IA_PLAN_HIGH)]
_CASES: Dict[str, Tuple[List[Dict], Dict[str, Any], Tuple[str, ...],
                        Tuple[str, ...]]] = {
    "no section": (
        [_fixed(lamp, 1) for lamp in SHELF] + [_fixed("A", 2)],
        dict(sections=SECTIONS_SECOND),
        (EMPTY_TOO_FEW,), (EMPTY_NO_SECTION,)),
    "one lamp": (
        [_fixed("A", 1), _fixed("A", 2)],
        dict(sections=SECTIONS_FIRST),
        (EMPTY_TOO_FEW,), (EMPTY_TOO_FEW,)),
    "no servo for individual bias": (
        [_servo("A", 1, shift=SHIFT_WITHIN_V)]
        + [_fixed(lamp, 1) for lamp in "BCD"],
        dict(sections=SECTIONS_FIRST, protocol=MATCHING_PROTOCOL_INDIVIDUAL,
             conditions=(250.0, PLAN_BIAS_V, 0.0, TOPOLOGY_TRIODE, True)),
        (EMPTY_TOO_FEW,), (EMPTY_NEEDS_SERVO,)),
    "the shared-bias gate": (
        _SHARED_APART,
        dict(sections=SECTIONS_FIRST, protocol=MATCHING_PROTOCOL_SHARED),
        (EMPTY_GATE_LIMIT,), (EMPTY_GATE_LIMIT,)),
    "an unknown plan current": (
        [_servo("A", 1, shift=SHIFT_WITHIN_V), _fixed("B", 1)],
        dict(sections=SECTIONS_FIRST, protocol=MATCHING_PROTOCOL_SHARED),
        (EMPTY_GATE_UNKNOWN,), (EMPTY_GATE_UNKNOWN,)),
    "the individual-bias gate": (
        [_servo("A", 1, shift=SHIFT_BEYOND_V),
         _servo("B", 1, shift=SHIFT_WITHIN_V)],
        dict(sections=SECTIONS_FIRST, protocol=MATCHING_PROTOCOL_INDIVIDUAL),
        (EMPTY_GATE_LIMIT,), (EMPTY_GATE_LIMIT,)),
    "an unknown bias shift": (
        [_servo("A", 1), _servo("B", 1, shift=SHIFT_WITHIN_V)],
        dict(sections=SECTIONS_FIRST, protocol=MATCHING_PROTOCOL_INDIVIDUAL),
        (EMPTY_GATE_UNKNOWN,), (EMPTY_GATE_UNKNOWN,)),
    "other currents of the servo": (
        [_servo("A", 1, shift=SHIFT_WITHIN_V),
         _servo("B", 1, shift=SHIFT_WITHIN_V, target=OTHER_TARGET)],
        dict(sections=SECTIONS_FIRST,
             conditions=(250.0, PLAN_BIAS_V, 0.0, TOPOLOGY_TRIODE, True)),
        (EMPTY_OTHER_TARGET,), (EMPTY_OTHER_TARGET,)),
    "a figure that was not measured": (
        [_fixed("A", 1), _without_r("B")],
        dict(sections=SECTIONS_FIRST),
        (EMPTY_TOO_FEW, EMPTY_NO_FIGURE), (EMPTY_NO_FIGURE,)),
    "other sections": (
        [_fixed("A", 1), _fixed("B", 2)],
        dict(sections=SECTIONS_BOTH),
        (EMPTY_OTHER_SECTIONS,), (EMPTY_OTHER_SECTIONS,)),
    "max delta": (
        [_fixed("A", 1), _fixed("B", 1)],
        dict(sections=SECTIONS_FIRST, max_delta=FAR_APART),
        (EMPTY_MAX_DELTA,), (EMPTY_MAX_DELTA,)),
    "nothing at the point": (
        [_fixed("A", 1), _fixed("B", 1)],
        dict(sections=SECTIONS_FIRST,
             conditions=(300.0, PLAN_BIAS_V, 0.0, TOPOLOGY_TRIODE, False)),
        (EMPTY_NO_MEASUREMENTS,), ()),
}


class TestTheReasonsOfTheCore:

    @pytest.mark.parametrize("case", sorted(_CASES))
    def test_a_match_of_groups_names_its_reason(self, case: str) -> None:
        entries, settings, groups_reasons, _similar_reasons = _CASES[case]
        result = _match(entries, **settings)
        assert result.groups == []
        assert result.empty_reasons == groups_reasons

    @pytest.mark.parametrize("case", sorted(
        name for name, case in _CASES.items() if case[3]))
    def test_find_similar_names_its_reason(self, case: str) -> None:
        entries, settings, _groups, similar_reasons = _CASES[case]
        result = _similar(entries, "A", **settings)
        assert result.anchor_error is None
        assert result.groups == []
        assert result.empty_reasons == similar_reasons

    def test_the_tubes_kept_apart_are_listed(self) -> None:
        result = _match(_SHARED_APART, sections=SECTIONS_FIRST,
                        protocol=MATCHING_PROTOCOL_SHARED)
        assert {rec.lamp_id for rec in result.unmatched} == {"A", "B"}

    def test_the_gate_off_lets_the_same_pair_through(self) -> None:
        """The control: the shared pair is refused by the δIq limit, not
        by anything else."""
        result = _match(_SHARED_APART, sections=SECTIONS_FIRST,
                        protocol=MATCHING_PROTOCOL_SHARED,
                        max_iq_imbalance_pct=0.0)
        assert len(result.groups) == 1 and result.empty_reasons == ()

    def test_a_pool_without_servo_runs_needs_them(self) -> None:
        """individual bias on a pool of fixed-bias tests only: the pool is
        empty, and it says what it takes."""
        result = _match([_fixed(lamp, 1) for lamp in "ABC"],
                        sections=SECTIONS_FIRST,
                        protocol=MATCHING_PROTOCOL_INDIVIDUAL,
                        conditions=(250.0, PLAN_BIAS_V, 0.0, TOPOLOGY_TRIODE,
                                    True))
        assert result.unmatched == []
        assert result.empty_reasons == (EMPTY_NEEDS_SERVO,)

    def test_a_section_nobody_measured(self) -> None:
        result = _match([_fixed(lamp, 1) for lamp in "ABC"],
                        sections=SECTIONS_SECOND)
        assert result.empty_reasons == (EMPTY_NO_SECTION,)

    def test_too_few_for_a_quad(self) -> None:
        result = _match([_fixed(lamp, 1) for lamp in "ABC"],
                        sections=SECTIONS_FIRST, group_size=4)
        assert result.empty_reasons == (EMPTY_TOO_FEW,)
        assert len(result.unmatched) == 3

    def test_two_reasons_are_told_in_their_order(self) -> None:
        """A–D and B–D refused by the gate, A–B farther apart than Max Δ:
        both reasons, the gate first."""
        entries = _SHARED_APART + [_fixed("D", 1, 0.5 * IA_PLAN_LOW)]
        result = _match(entries, sections=SECTIONS_FIRST,
                        protocol=MATCHING_PROTOCOL_SHARED,
                        max_iq_imbalance_pct=50.0, max_delta=FAR_APART)
        assert result.groups == []
        assert result.empty_reasons == (EMPTY_GATE_LIMIT, EMPTY_MAX_DELTA)

    def test_nothing_at_the_point_of_an_individual_pool(self) -> None:
        """No measurement at the point at all: that, not the servo runs."""
        result = _match([_fixed(lamp, 1) for lamp in "AB"],
                        sections=SECTIONS_FIRST,
                        protocol=MATCHING_PROTOCOL_INDIVIDUAL,
                        conditions=(300.0, PLAN_BIAS_V, 0.0, TOPOLOGY_TRIODE,
                                    True))
        assert result.empty_reasons == (EMPTY_NO_MEASUREMENTS,)

    @pytest.mark.parametrize("mode", [MATCH_MODE_GROUPS, MATCH_MODE_SIMILAR])
    def test_a_pair_the_gate_refuses_is_not_judged_by_max_delta(
            self, mode: str) -> None:
        """Refused by the gate and farther apart than Max Δ: the gate is
        what kept it apart."""
        settings = dict(sections=SECTIONS_FIRST,
                        protocol=MATCHING_PROTOCOL_SHARED,
                        max_delta=FAR_APART)
        result = (_match(_SHARED_APART, **settings) if mode == MATCH_MODE_GROUPS
                  else _similar(_SHARED_APART, "A", **settings))
        assert result.empty_reasons == (EMPTY_GATE_LIMIT,)

    def test_a_quad_kept_apart_by_the_gate_alone(self) -> None:
        """Four lamps, every pair close but one refused by the gate: no
        quad, and Max Δ — not set — is no reason."""
        entries = [_fixed(lamp, 1, ia) for lamp, ia in zip(
            "ABCD", (IA_PLAN_LOW, IA_PLAN_LOW + 0.5, IA_PLAN_LOW + 1.0,
                     IA_PLAN_HIGH))]
        result = _match(entries, sections=SECTIONS_FIRST, group_size=4,
                        protocol=MATCHING_PROTOCOL_SHARED)
        assert result.groups == []
        assert result.empty_reasons == (EMPTY_GATE_LIMIT,)

    @pytest.mark.parametrize("mode", [MATCH_MODE_GROUPS, MATCH_MODE_SIMILAR])
    def test_a_match_with_groups_has_no_reason(self, mode: str) -> None:
        entries = [_fixed(lamp, 1) for lamp in SHELF]
        result = (_match(entries, sections=SECTIONS_FIRST) if mode == MATCH_MODE_GROUPS
                  else _similar(entries, "A", sections=SECTIONS_FIRST))
        assert result.groups and result.empty_reasons == ()

    def test_every_reason_is_known(self) -> None:
        """The cases above give every reason there is."""
        reasons = {code for case in _CASES.values()
                   for code in case[2] + case[3]}
        assert reasons == set(MATCH_EMPTY_REASONS)


# ── on the tab ──

def _tab(entries: List[Dict]) -> Any:
    built = make_health_tab()
    built.history.entries = entries
    built.history.fill()
    return built


def _run(tab: Any, **settings: Any) -> MatchResult:
    panel = tab.match_panel
    tab.matching.run(replace(
        panel.get_config(), source="all", weights=dict(WEIGHTS), tube_mode=TOPOLOGY_TRIODE, **settings))
    return tab.matching.result


def _lines(tab: Any) -> List[str]:
    return tab.match_panel.group_lines()


@pytest.fixture
def made() -> Any:
    tabs: List[Any] = []

    def make(entries: List[Dict]) -> Any:
        tabs.append(_tab(entries))
        return tabs[-1]
    yield make
    for tab in tabs:
        tab.close()


class TestTheTabSaysWhy:

    def test_the_gate_and_its_limit_are_said_and_the_lamps_listed(
            self, made: Any) -> None:
        """The limit said is the one of the configuration — set to a
        figure the shipped one is not."""
        tab = made(_SHARED_APART)
        tab.ctx.get_app_config().health_matching_max_iq_imbalance_pct = 7.0
        _run(tab, sections=SECTIONS_FIRST, protocol=MATCHING_PROTOCOL_SHARED)
        lines = _lines(tab)
        assert t("health.match_Why_gate_limit_shared", pct="7") in lines
        assert any("A" in line and "B" in line for line in lines)
        assert t("health.match_Unmatched_label") in " ".join(lines)

    def test_an_individual_match_without_servo_says_it_needs_them(
            self, made: Any) -> None:
        tab = made([_fixed(lamp, 1) for lamp in "ABC"])
        _run(tab, sections=SECTIONS_FIRST,
             protocol=MATCHING_PROTOCOL_INDIVIDUAL,
             conditions=(250.0, PLAN_BIAS_V, 0.0, TOPOLOGY_TRIODE, True))
        assert t("health.match_Why_needs_servo",
                 servo=t("health.Plan_bias_servo")) in _lines(tab)

    def test_the_group_size_and_max_delta_said_are_the_ones_run_with(
            self, made: Any) -> None:
        tab = made([_fixed(lamp, 1) for lamp in "ABC"])
        _run(tab, sections=SECTIONS_FIRST, group_size=4)
        assert t("health.match_Why_too_few_of_section",
                 count=3, size=4) in _lines(tab)
        tab2 = made([_fixed("A", 1), _fixed("B", 1)])
        _run(tab2, sections=SECTIONS_FIRST, max_delta=FAR_APART)
        assert t("health.match_Why_max_delta",
                 max=f"{FAR_APART:g}") in _lines(tab2)

    @pytest.mark.parametrize("sections, key, other", [
        (SECTIONS_FIRST, "health.match_Why_too_few_of_section",
         "health.match_Why_too_few"),
        (SECTIONS_SECOND, "health.match_Why_too_few_of_section",
         "health.match_Why_too_few"),
        (SECTIONS_BOTH, "health.match_Why_too_few",
         "health.match_Why_too_few_of_section"),
    ])
    def test_too_few_counts_the_lamps_of_the_section_taken(
            self, made: Any, sections: str, key: str, other: str) -> None:
        """A match of one section counts the lamps measured on
        it, and says so — the list of pools counts every lamp of the
        pool, and «1 lamp» under «lamps: 2» read as a miscount."""
        tab = made([_fixed("A", 1), _fixed("A", 2), _fixed("B", 1),
                    _fixed("B", 2), _fixed("C", 1), _fixed("C", 2)])
        _run(tab, sections=sections, group_size=4)
        lines = _lines(tab)
        assert t(key, count=3, size=4) in lines
        assert t(other, count=3, size=4) not in lines

    def test_find_similar_in_a_pool_of_one_lamp_names_no_section(
            self, made: Any) -> None:
        """The anchor is a measurement of the section; the pool
        simply has no other lamp."""
        tab = made([_fixed("A", 1), _fixed("A", 2)])
        panel = tab.match_panel
        panel.sections_combo.setCurrentIndex(
            panel.sections_combo.findData(SECTIONS_FIRST))
        anchor = next(e for e in tab.history.entries
                      if e["conditions"]["an"] == 1)
        tab.matching.find_similar(anchor, this_measurement=True)
        lines = _lines(tab)
        assert t("health.match_Why_no_other") in lines
        assert t("health.match_No_measurements_of_section") not in lines
        assert t("health.match_No_other_of_section") not in lines

    def test_find_similar_where_others_have_the_other_section(
            self, made: Any) -> None:
        tab = made([_fixed("A", 1), _fixed("A", 2), _fixed("B", 1)])
        panel = tab.match_panel
        panel.sections_combo.setCurrentIndex(
            panel.sections_combo.findData(SECTIONS_SECOND))
        anchor = next(e for e in tab.history.entries
                      if e["lamp_id"] == "A" and e["conditions"]["an"] == 2)
        tab.matching.find_similar(anchor, this_measurement=True)
        assert t("health.match_No_other_of_section") in _lines(tab)

    def test_a_match_with_groups_says_no_reason(self, made: Any) -> None:
        tab = made([_fixed(lamp, 1) for lamp in SHELF])
        _run(tab, sections=SECTIONS_FIRST)
        lines = _lines(tab)
        assert tab.matching.result.groups
        assert not any(t(key) in lines for key in _every_key())


def _every_key() -> List[str]:
    from app.match_words import (EMPTY_REASON_KEYS, GATE_REASON_KEYS,
                                 SIMILAR_EMPTY_REASON_KEYS)
    return sorted(set(EMPTY_REASON_KEYS.values())
                  | set(SIMILAR_EMPTY_REASON_KEYS.values())
                  | set(GATE_REASON_KEYS.values()))


class TestEveryReasonHasWords:

    def test_every_code_has_words_in_both_modes(self) -> None:
        from app.match_words import (EMPTY_REASON_KEYS, GATE_REASON_KEYS)
        gates = {EMPTY_GATE_LIMIT, EMPTY_GATE_UNKNOWN}
        assert set(EMPTY_REASON_KEYS) == set(MATCH_EMPTY_REASONS) - gates
        refusing = [p for p in MATCHING_PROTOCOLS
                    if p != MATCHING_PROTOCOL_STRICT]
        assert set(GATE_REASON_KEYS) == {(code, protocol) for code in gates
                                         for protocol in refusing}
