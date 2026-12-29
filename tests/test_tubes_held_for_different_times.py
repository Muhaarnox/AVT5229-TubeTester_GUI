"""A match says of tubes that were not equally warm when they were read.

A tube read as it comes to its point draws up to 5 % less, or more, than after
three minutes there: as much as sets two tubes of a pair apart. Such tubes are
matched all the same, and everything a match is told by says so. Nor are such
two tests of one tube repeats of each other.
"""
from __future__ import annotations

from html import unescape
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest
from PySide6.QtWidgets import QApplication

from app.match_certificate import build_health_cert_fragments
from app.match_words import held_differently, hold_doubt
from i18n_setup import t, translator_for
from lm19.constants import TOPOLOGY_PENTODE
from lm19.health_hold import HOLD_S_KEY
from lm19.label_formats import WARNING_MARK, warned
from lm19.tube_matching import MATCH_MODE_SIMILAR, goes_apart, match_tubes, section_spreads, spread_of_tests
from tests._tubes_to_match import groups, health_record, health_tab, match_all, saved_rows, summary

pytestmark = pytest.mark.usefixtures("qapp")

HELD, AT_ONCE = 180.0, None         # (a test of before the hold says nothing of it)


def _test(lamp: str, ia: float, held: Optional[float], **more: Any) -> Dict:
    record = health_record(lamp, ia, **more)
    if held is not None:
        record["conditions"][HOLD_S_KEY] = held
    return record


def _said(*held: Optional[float], tr: Any = t) -> str:
    words = [tr("health.Held_for", seconds=f"{seconds:g}") if seconds else tr("health.Held_not") for seconds in held]
    return tr("health.match_Held_differently", held=tr("report.List_sep").join(words))


def _a_pair(one: Optional[float], other: Optional[float]) -> List[Dict]:
    """Two alike, and another two of the same strength held alike."""
    return [_test("A", 48.0, one), _test("B", 48.2, other), _test("C", 40.0, HELD), _test("D", 40.2, HELD)]


class TestTwoTubesOfAGroup:

    @pytest.mark.parametrize("one, other, words", [
        (AT_ONCE, HELD, (0.0, HELD)), (HELD, AT_ONCE, (0.0, HELD)), (60.0, HELD, (60.0, HELD)),
        (HELD, HELD, None), (AT_ONCE, AT_ONCE, None), (0.0, AT_ONCE, None), (170.0, HELD, None)])
    def test_the_summary_says_when_they_were_held_differently(
            self, monkeypatch: pytest.MonkeyPatch, one: Optional[float], other: Optional[float],
            words: Optional[tuple]) -> None:
        tab = health_tab(_a_pair(one, other), monkeypatch)
        match_all(tab)
        assert ["A", "B"] in groups(tab) and ["C", "D"] in groups(tab)
        lines = [line for line in summary(tab).splitlines() if t("health.match_Held_differently", held="|").split("|")[-1] in line]
        assert bool(lines) is (words is not None)
        assert summary(tab).count(WARNING_MARK) == len(lines)
        if words is not None:
            (line,) = lines
            number = next(g.number for g in tab.matching.result.groups if "A" in [r.lamp_id for r in g.records])
            # ... which of the groups it is, and the other is not named
            assert line.strip() == warned(f"{t('health.match_Group_prefix')} {number}: {_said(*words)}")

    def test_so_do_the_text_and_the_file(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        tab = health_tab(_a_pair(AT_ONCE, HELD), monkeypatch)
        match_all(tab)
        tab.match_panel.copy_btn.click()
        assert _said(0.0, HELD) in QApplication.clipboard().text()
        rows = saved_rows(tab, tmp_path, monkeypatch)
        assert [row["Lamp ID"] for row in rows if _said(0.0, HELD) in row["Note"]] == ["A", "B"]

    @pytest.mark.parametrize("locale", ["en", "ru"])
    def test_and_the_certificate_in_its_language(self, monkeypatch: pytest.MonkeyPatch, locale: str) -> None:
        tab = health_tab(_a_pair(AT_ONCE, HELD), monkeypatch)
        match_all(tab)
        tr, result = translator_for(locale), tab.matching.result
        of_the_pair, of_the_other = (
            unescape("".join(build_health_cert_fragments(
                next(g for g in result.groups if lamp in [r.lamp_id for r in g.records]),
                tube_type="EL84", tr=tr, result=result)))
            for lamp in ("A", "C"))
        said = _said(0.0, HELD, tr=tr)
        assert said in of_the_pair and said not in of_the_other

    def test_in_a_ranking_a_tube_is_set_beside_the_one_it_is_ranked_against(self) -> None:
        shelf = [_test("A", 48.0, HELD), _test("B", 48.4, HELD), _test("C", 47.0, AT_ONCE)]
        result = match_tubes(shelf, mode=MATCH_MODE_SIMILAR, anchor_lamp_id="A")
        assert {group.records[0].lamp_id: hold_doubt(result, group) for group in result.groups} == {
            "B": "", "C": _said(0.0, HELD)}

    def test_nothing_is_said_of_tests_that_say_nothing(self) -> None:
        assert held_differently([]) == ""


def test_nor_is_a_section_held_like_the_other_compared_with_one_that_was_not() -> None:
    """Two halves of a tube alike, one of them tested anew after a hold: they
    were 4 per cent apart."""
    def half(an: int, ia: float, held: Optional[float], day: int) -> Dict:
        record = _test("A", ia, held, day=day)
        record["conditions"]["an"] = an
        return record

    first, second, anew = half(1, 46.0, AT_ONCE, 1), half(2, 46.1, AT_ONCE, 2), half(1, 48.0, HELD, 3)
    spreads = section_spreads([first, second, anew])
    assert id(anew) not in spreads
    assert spreads[id(first)] == spreads[id(second)] == pytest.approx(0.15, abs=0.02)
    both = section_spreads([first, second, anew, half(2, 48.2, HELD, 4)])
    assert both[id(anew)] == pytest.approx(0.29, abs=0.03) and both[id(first)] == spreads[id(first)]


class TestTheRepeatsOfATube:

    def _tests(self, *read: tuple) -> List[Any]:
        from lm19.tube_matching import all_tests_by_tube
        entries = [_test("A", ia, held, day=day) for day, (ia, held) in enumerate(read, start=1)]
        (tests,) = all_tests_by_tube(entries).values()
        return tests

    def test_a_test_with_a_hold_and_one_without_are_no_repeats(self) -> None:
        """Four per cent apart for that alone, the tube repeats as well as any."""
        cold, usual = self._tests((46.0, AT_ONCE), (48.0, HELD)), spread_of_tests([], TOPOLOGY_PENTODE)
        assert spread_of_tests(cold, TOPOLOGY_PENTODE) == usual
        assert spread_of_tests(self._tests((46.0, HELD), (48.0, HELD)), TOPOLOGY_PENTODE)["ia"] > 1.5 * usual["ia"]

    def test_those_alike_still_tell(self) -> None:
        mixed = self._tests((46.0, AT_ONCE), (48.0, HELD), (52.0, HELD))
        alone = self._tests((48.0, HELD), (52.0, HELD))
        assert spread_of_tests(mixed, TOPOLOGY_PENTODE) == spread_of_tests(alone, TOPOLOGY_PENTODE)

    def test_so_a_tube_tested_anew_with_a_hold_is_not_called_restless(self) -> None:
        shelf = [_test("A", 45.6, AT_ONCE, day=1), _test("A", 48.0, HELD, day=2), _test("B", 48.1, HELD, day=3)]
        result = match_tubes(shelf)
        (group,) = result.groups
        assert all(goes_apart(record) == {} for record in group.records)
