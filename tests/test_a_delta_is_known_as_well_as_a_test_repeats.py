"""How far apart two tubes are is known no better than a test of one repeats.

A pair was "excellent" at a delta of 1.8 per cent, and two tests of one and the
same tube stood three per cent apart. The tier says nothing of that by itself:
beside the delta stands how much it may be off - by the tests of these very
tubes, where they were tested more than once, and by what is usual where they
were not - and a tube whose tests do not repeat is named.
"""
from __future__ import annotations

import math
import random
from dataclasses import replace
from typing import Dict, List, Optional, Sequence, Tuple

import pytest
from PySide6.QtWidgets import QApplication

import app.health_matching as health_matching
from app.match_panel import MATCH_SOURCE_SELECTED
from i18n_setup import available_locales, t, translator_for
from lm19.constants import TOPOLOGY_PENTODE, TOPOLOGY_TRIODE, TOPOLOGY_TRIODE_CONNECTED
from lm19.tube_matching import (
    DEFAULT_WEIGHTS_PENTODE,
    DEFAULT_WEIGHTS_TRIODE,
    MATCH_MODE_SIMILAR,
    SECTIONS_BOTH,
    SECTIONS_MEAN,
    MatchResult,
    TubeRecord,
    all_tests_by_tube,
    compute_distance,
    distance_doubt,
    goes_apart,
    match_tubes,
    spread_of_tests,
)
from tests._match_shelf import shelf_entry
from tests._tubes_to_match import (
    IA_MA, R_KOHM, S_MA_V, certificate, groups, health_record, health_tab, match_all, saved_rows, summary)

pytestmark = pytest.mark.usefixtures("qapp")

MODES = (TOPOLOGY_PENTODE, TOPOLOGY_TRIODE_CONNECTED, TOPOLOGY_TRIODE)
# Six tests of a sound EL84; at the fifth another tube stood in the socket.
OF_ONE_TUBE = (51.6, 51.8, 51.94, 51.5, 39.33, 51.8)
# ... and of one that wakes up, a few per cent more at every test.
WAKING = (36.0, 39.0, 42.5, 40.0, 44.0, 47.5)


def _tests(ias: Sequence[Optional[float]], lamp: str = "A") -> List[TubeRecord]:
    return [TubeRecord(lamp, f"2026-05-{day:02d}T10:00:00", 1, ia, S_MA_V, R_KOHM)
            for day, ia in enumerate(ias, start=1)]


def _records(lamp: str, ias: Sequence[float], first_day: int = 1, **more: object) -> List[Dict]:
    return [health_record(lamp, ia, day=first_day + place, **more) for place, ia in enumerate(ias)]


class TestHowWellATestRepeats:

    @pytest.mark.parametrize("mode", MODES)
    def test_of_a_tube_tested_once_it_is_the_usual_one(self, mode: str) -> None:
        """A per cent or so - and next to nothing is known of the internal
        resistance of a pentode, read off a curve that hardly rises."""
        spread = spread_of_tests(_tests([50.0]), mode)
        assert spread == spread_of_tests([], mode)
        assert all(0.008 <= spread[key] <= 0.015 for key in ("ia", "s"))
        assert (5.0 < spread["r"] / spread["s"] < 10.0) == (mode == TOPOLOGY_PENTODE)

    @pytest.mark.parametrize("sigma", [0.004, 0.03, 0.12])
    def test_of_one_tested_many_times_it_is_its_own(self, sigma: float) -> None:
        drawn = random.Random(7)
        tests = _tests([50.0 * drawn.gauss(1.0, sigma) for _ in range(900)])
        assert spread_of_tests(tests, TOPOLOGY_PENTODE)["ia"] == pytest.approx(sigma, rel=0.12)

    def test_two_that_came_out_alike_promise_little(self) -> None:
        usual, twice, often = (spread_of_tests(_tests([50.0] * count), TOPOLOGY_PENTODE)["ia"]
                               for count in (1, 2, 40))
        assert 0.75 * usual < twice < usual and often < 0.3 * usual

    def test_one_test_of_another_tube_among_them_says_nothing(self) -> None:
        """By the mean of the squares this tube would repeat to 11 per cent."""
        assert spread_of_tests(_tests(OF_ONE_TUBE), TOPOLOGY_PENTODE)["ia"] < 0.013

    def test_a_tube_that_ages_repeats_as_before(self) -> None:
        aged = _tests([50.0 * 0.99 ** month for month in range(24)])
        assert aged[-1].ia < 40.0
        assert spread_of_tests(aged, TOPOLOGY_PENTODE)["ia"] < 0.013

    def test_one_that_does_not_repeat_is_told_by_its_figures(self) -> None:
        tests = [TubeRecord("A", f"2026-05-{day:02d}T10:00:00", 1, ia, S_MA_V, R_KOHM, entry=health_record("A"))
                 for day, ia in enumerate(WAKING, start=1)]
        for record, told in ((tests[-1], ["ia"]), (_tests([50.0])[0], [])):
            record.spread = spread_of_tests(tests if told else [record], TOPOLOGY_PENTODE)
            assert list(goes_apart(record)) == told
        # (so many per cent of a test up or down; the steps above are of 6 to 9)
        assert 10.0 < goes_apart(tests[-1])["ia"] < 16.0

    @pytest.mark.parametrize("times, named", [(1.0, False), (1.6, False), (2.6, True)])
    def test_one_a_little_less_steady_than_usual_is_not(self, times: float, named: bool) -> None:
        usual = spread_of_tests([], TOPOLOGY_PENTODE)
        tube = TubeRecord("A", "", 1, IA_MA, S_MA_V, R_KOHM, entry=health_record("A"),
                          spread={**usual, "s": times * usual["s"]})
        assert list(goes_apart(tube)) == (["s"] if named else [])

    def test_a_test_without_the_figure_is_passed_over(self) -> None:
        with_gaps = spread_of_tests(_tests([50.0, None, 51.0, None, 50.0]), TOPOLOGY_PENTODE)
        assert with_gaps["ia"] == spread_of_tests(_tests([50.0, 51.0, 50.0]), TOPOLOGY_PENTODE)["ia"]

    def test_the_tests_are_those_of_the_tube_at_one_point_in_their_order(self) -> None:
        mine = _records("P1_L2", (50.0, 54.0, 50.0)) + _records("p1_l2 ", (54.0,), first_day=4)
        others = (_records("P1_L3", (50.0,)) + _records("P1_L2", (50.0,), mode=TOPOLOGY_TRIODE_CONNECTED)
                  + _records("P1_L2", (50.0,), servo=48.0, ia_plan=50.0))
        mixed = mine + others
        random.Random(3).shuffle(mixed)
        by_tube = all_tests_by_tube(mixed)
        assert len(by_tube) == 4
        (tests,) = [tests for tests in by_tube.values() if len(tests) > 1]
        assert [test.ia for test in tests] == [50.0, 54.0, 50.0, 54.0]


class TestHowSurelyADeltaIsKnown:

    @pytest.mark.parametrize("weights, mode", [
        (DEFAULT_WEIGHTS_PENTODE, TOPOLOGY_PENTODE), (DEFAULT_WEIGHTS_TRIODE, TOPOLOGY_TRIODE)])
    def test_two_tests_of_one_tube_stand_within_it(self, weights: Dict[str, float], mode: str) -> None:
        """Nineteen times of twenty at least - and it is no figure so large that
        nothing could fall outside."""
        spread = spread_of_tests([], mode)
        drawn = random.Random(11)

        def test() -> TubeRecord:
            ia, s, r = (figure * drawn.gauss(1.0, spread[key]) for key, figure in (
                ("ia", 48.0), ("s", 11.3), ("r", 38.0)))
            return TubeRecord("A", "", 1, ia, s, r, spread=spread)

        pairs = [(test(), test()) for _ in range(4000)]
        doubt = distance_doubt(*pairs[0], weights)
        assert 2.0 < doubt < 4.5
        within = sum(compute_distance(one, other, weights) <= doubt for one, other in pairs) / len(pairs)
        assert 0.95 <= within <= 0.995

    def test_a_figure_that_is_not_weighed_adds_nothing(self) -> None:
        one, other = (TubeRecord(lamp, "", 1, IA_MA, S_MA_V, R_KOHM, spread={"ia": 0.01, "s": 0.01, "r": 0.5})
                      for lamp in "AB")
        assert distance_doubt(one, other, {"ia": 0.5, "s": 0.5, "r": 0.0}) == pytest.approx(
            200.0 * math.sqrt(2.0) * 0.01)
        assert distance_doubt(one, other, {"ia": 0.0, "s": 0.0, "r": 1.0}) == pytest.approx(
            200.0 * math.sqrt(2.0) * 0.5)
        assert distance_doubt(one, other, {}) == 0.0

    @staticmethod
    def _pair_of_doubles(sections: str) -> MatchResult:
        """Two double triodes; the second section of B does not repeat."""
        entries = [shelf_entry(lamp, an, (7.0, 4.2, 8.6), when=f"2026-03-{day:02d}T10:00:00")
                   for day, (lamp, an) in enumerate((("A", 1), ("A", 2), ("B", 1)), start=1)]
        entries += [shelf_entry("B", 2, (ia, 4.2, 8.6), when=f"2026-03-{day:02d}T10:00:00")
                    for day, ia in enumerate((6.0, 7.0, 6.0, 7.0, 6.0, 7.0), start=4)]
        return match_tubes(entries, sections=sections, weights=dict(DEFAULT_WEIGHTS_TRIODE))

    def test_of_tubes_compared_by_sections_it_is_the_most_of_any(self) -> None:
        (by_both,) = self._pair_of_doubles(SECTIONS_BOTH).groups
        (by_mean,) = self._pair_of_doubles(SECTIONS_MEAN).groups
        assert by_both.delta == by_mean.delta == 0.0
        # The jumps of 15 per cent of a section are half of that in the mean
        # of the two.
        assert 12.0 < by_both.doubt < 25.0
        assert by_mean.doubt == pytest.approx(by_both.doubt / 2.0, rel=0.12)

    def test_of_a_group_it_is_that_of_the_two_least_sure(self) -> None:
        sound = [record for place, lamp in enumerate("ABCD") for record in _records(lamp, (IA_MA,), 10 + place)]
        three, four = (match_tubes(sound[:count] + _records("W", WAKING), group_size=count + 1).groups[0]
                       for count in (2, 3))
        alone = match_tubes(sound[:2]).groups[0]
        assert alone.doubt < 5.0 < 8.0 < three.doubt == pytest.approx(four.doubt)

    @pytest.mark.parametrize("anchor, sure", [("A", [True, False]), ("W", [False, False])])
    def test_of_a_ranking_it_is_of_the_two_compared(self, anchor: str, sure: List[bool]) -> None:
        entries = _records("A", (47.5,), 10) + _records("B", (47.6,), 11) + _records("W", WAKING)
        ranked = match_tubes(entries, mode=MATCH_MODE_SIMILAR, anchor_lamp_id=anchor).groups
        assert [group.doubt < 5.0 for group in sorted(ranked, key=lambda group: group.records[0].lamp_id)] == sure

    def test_the_tests_left_out_of_the_match_tell_of_it_too(self) -> None:
        """The latest alone, or with every one there is of the tubes."""
        entries = _records("A", (IA_MA,), 10) + _records("W", WAKING)
        latest = [entries[0], entries[-1]]
        by_these, by_all = (match_tubes(latest, history=history).groups[0] for history in (None, entries))
        assert by_these.delta == by_all.delta
        assert by_these.doubt < 5.0 < by_all.doubt == match_tubes(entries).groups[0].doubt


class TestItIsTold:

    # two sound tubes, and one that wakes up beside one tested once
    HISTORY = (_records("A", (48.0,)) + _records("B", (48.6,), 2)
               + _records("W", WAKING, 3) + _records("X", (47.9,), 20))

    def _doubts(self, tab: object) -> Dict[Tuple[str, ...], float]:
        result = tab.matching.result
        return {tuple(sorted(record.lamp_id for record in group.records)): group.doubt for group in result.groups}

    def test_in_the_summary_the_copied_text_and_the_file(self, monkeypatch, tmp_path) -> None:
        tab = health_tab(self.HISTORY, monkeypatch)
        match_all(tab)
        doubts = self._doubts(tab)
        assert set(map(len, doubts)) == {2} and len(doubts) == 2
        assert min(doubts.values()) < 5.0 < 8.0 < max(doubts.values())
        said = summary(tab)
        tab.matching._copy()
        copied = QApplication.clipboard().text()
        rows = saved_rows(tab, tmp_path, monkeypatch)
        for group in tab.matching.result.groups:
            told = f"Δ={group.delta:.1f}% ±{group.doubt:.1f}"
            assert told in said and told in copied
            assert {row["± (%)"] for row in rows if row["Lamp ID"] in {r.lamp_id for r in group.records}} == {
                f"{group.doubt:.1f}".replace(".", ",")}
        assert t("health.match_Known_to") in said
        tab.close()

    def test_the_tube_whose_tests_do_not_repeat_is_named_with_why(self, monkeypatch, tmp_path) -> None:
        tab = health_tab(self.HISTORY, monkeypatch)
        match_all(tab)
        (waking,) = [record for group in tab.matching.result.groups for record in group.records
                     if record.lamp_id == "W"]
        note = t("health.match_Goes_apart", figures=f"Ia ±{goes_apart(waking)['ia']:.0f} %")
        lines = [line for line in summary(tab).splitlines() if note in line]
        assert len(lines) == 1 and lines[0].split()[0] == "W"
        assert [row["Lamp ID"] for row in saved_rows(tab, tmp_path, monkeypatch) if note in row["Note"]] == ["W"]
        tab.close()

    def test_a_figure_the_match_does_not_weigh_names_nobody(self, monkeypatch) -> None:
        """The internal resistance of a pentode jumps from test to test, and
        its weight is nought."""
        tab = health_tab([health_record("A", r=r, day=day) for day, r in enumerate((20.0, 70.0) * 3, start=1)]
                         + _records("B", (48.6,), 10), monkeypatch)
        match_all(tab)
        ((pair, doubt),) = self._doubts(tab).items()
        assert pair == ("A", "B") and doubt < 5.0
        assert t("health.match_Goes_apart", figures="") [:-1] not in summary(tab)
        tab.close()

    def test_without_a_group_there_is_nothing_to_be_sure_of(self, monkeypatch) -> None:
        tab = health_tab(self.HISTORY[:1], monkeypatch)
        match_all(tab)
        assert groups(tab) == [] and t("health.match_Known_to") not in summary(tab)
        tab.close()

    def test_the_tab_hands_over_every_test_there_is(self, monkeypatch) -> None:
        """Two rows are matched; the other tests of the tubes, out of sight or
        put aside by a pick, still tell how well they repeat."""
        tab = health_tab(self.HISTORY, monkeypatch)
        seen: List[Tuple[int, int]] = []
        real = health_matching.match_tubes
        monkeypatch.setattr(health_matching, "match_tubes", lambda entries, **how: (
            seen.append((len(entries), len(how["history"]))), real(entries, **how))[1])
        chosen = [self.HISTORY[0], self.HISTORY[-2]]
        assert [record["lamp_id"] for record in chosen] == ["A", "W"]
        monkeypatch.setattr(tab.history, "entries_selected", lambda: chosen)
        tab.matching.run(replace(tab.match_panel.get_config(), source=MATCH_SOURCE_SELECTED))
        assert seen == [(2, len(self.HISTORY))]
        assert self._doubts(tab)[("A", "W")] > 8.0
        tab.close()

    def test_in_the_certificate(self, monkeypatch) -> None:
        tab = health_tab(self.HISTORY, monkeypatch)
        match_all(tab)
        tr = translator_for("en")
        for number, group in enumerate(tab.matching.result.groups):
            said = certificate(tab, monkeypatch, number=number)
            known = tr("report.Cert_known_to", pct=f"{group.doubt:.1f}")
            assert known in said and said.index(known) < said.index(tr("report.Cert_basis_health"))
            waking = [record for record in group.records if record.lamp_id == "W"]
            assert ("come out apart" in said.replace(known, "")) == bool(waking)
            if waking:
                assert tr("report.Cert_goes_apart", lamp="W",
                          figures=f"Ia ±{goes_apart(waking[0])['ia']:.0f} %") in said
        tab.close()

    @pytest.mark.parametrize("locale", available_locales())
    def test_in_every_language(self, locale: str) -> None:
        tr = translator_for(locale)
        for key, figures in (("report.Cert_known_to", {"pct": "3.4"}), ("health.match_Known_to", {}),
                             ("health.match_Goes_apart", {"figures": "Ia ±7 %"}),
                             ("report.Cert_goes_apart", {"lamp": "W", "figures": "Ia ±7 %"})):
            said = tr(key, **figures)
            assert key not in said and "%{" not in said
            assert all(value in said for value in figures.values())
