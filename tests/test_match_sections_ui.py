"""The sections of a double tube in the Health match, as the window
shows them: the list of the Match panel, the rows of the history a match
marks, the summary, the copied text, the CSV, the certificate and the
"section spread" column of the history.

The modes themselves are pinned in ``test_match_by_sections.py``.
"""
from __future__ import annotations

import csv
from dataclasses import replace
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import pytest

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel

from app import health_matching
from app.health_columns import HISTORY_COLUMNS
from app.health_history import (
    COL_GRP,
    COL_SECTION_SPREAD,
    COL_SEL,
    build_match_active,
    build_match_entry_info,
    format_match_csv_rows,
    format_match_groups_text,
)
from app.health_matching import ANCHOR_ERROR_KEYS, HealthMatching
from app.match_certificate import build_health_cert_fragments
from app.match_panel import (
    SECTION_ITEMS,
    member_lines,
    section_deltas_text,
)
from app.stage_text import LIST_SEPARATOR_KEY
from i18n_setup import available_locales, t, translator_for
from lm19.app_config import AppConfig
from lm19.label_formats import NO_VALUE
from lm19.tube_matching import (
    ANCHOR_ERR_OTHER_SECTION,
    DEFAULT_SECTION_MODE,
    MATCH_ANCHOR_ERRORS,
    SECTION_MODES,
    SECTIONS_BOTH,
    SECTIONS_FIRST,
    SECTIONS_MEAN,
    SECTIONS_SECOND,
    MatchResult,
    match_tubes,
    MATCH_MODE_GROUPS,
    MATCH_MODE_SIMILAR,
)
from tests._health_rig import make_health_tab
from tests._match_shelf import SHELF, WEIGHTS, distance, mean_of, shelf, shelf_entry

LOCALES_DIR = Path(__file__).resolve().parents[1] / "locales"
EN = translator_for("en")


def _result(sections: str, **more: Any) -> MatchResult:
    return match_tubes(shelf(), sections=sections, weights=dict(WEIGHTS),
                       **more)


def _both_deltas(one: str, other: str) -> Dict[int, float]:
    return {an: distance(SHELF[one][an - 1], SHELF[other][an - 1])
            for an in (1, 2)}


@pytest.fixture
def tab() -> Any:
    built = make_health_tab()
    built.history.entries = shelf()
    built.history.fill()
    yield built
    built.close()


def _run(tab: Any, sections: str, **config: Any) -> MatchResult:
    panel = tab.match_panel
    panel.sections_combo.setCurrentIndex(
        panel.sections_combo.findData(sections))
    tab.matching.run(replace(panel.get_config(), source="all", weights=dict(WEIGHTS), **config))
    return tab.matching.result


def _row_of(tab: Any, lamp: str, an: int) -> int:
    for row in range(tab.table.rowCount()):
        entry = tab.table.item(row, 0).data(Qt.ItemDataRole.UserRole)
        if (entry["lamp_id"] == lamp
                and entry["conditions"].get("an") == an):
            return row
    raise AssertionError(f"no row of {lamp} section {an}")


def _summary(tab: Any) -> List[str]:
    layout = tab.match_panel._groups_layout
    labels = [layout.itemAt(i).widget() for i in range(layout.count())]
    return [label.text() for label in labels if isinstance(label, QLabel)]


class TestTheListOfThePanel:

    def test_it_offers_every_mode_in_the_order_of_the_registry(
        self, tab: Any,
    ) -> None:
        combo = tab.match_panel.sections_combo
        assert [combo.itemData(i) for i in range(combo.count())] == list(
            SECTION_MODES)
        assert [code for code, _key in SECTION_ITEMS] == list(SECTION_MODES)

    def test_every_mode_has_words_of_its_own(self, tab: Any) -> None:
        combo = tab.match_panel.sections_combo
        texts = [combo.itemText(i) for i in range(combo.count())]
        assert texts == [t(key) for _code, key in SECTION_ITEMS]
        assert len(set(texts)) == len(SECTION_MODES)

    def test_the_configuration_shipped_names_a_mode(self) -> None:
        """By its present name: the file is where a user looks the
        modes up."""
        shipped = json.loads((LOCALES_DIR.parent / "config"
                              / "health.json").read_text(encoding="utf-8"))
        assert shipped["matching_anode"] in SECTION_MODES
        assert shipped["matching_anode"] == AppConfig().health_matching_anode

    def test_it_starts_on_the_mode_of_the_configuration(
        self, tab: Any,
    ) -> None:
        assert AppConfig().health_matching_anode == DEFAULT_SECTION_MODE
        assert tab.match_panel.sections_combo.currentData() == (
            DEFAULT_SECTION_MODE)
        tab.match_panel.load_from_config(
            AppConfig(health_matching_anode=SECTIONS_SECOND))
        assert tab.match_panel.sections_combo.currentData() == SECTIONS_SECOND

    @pytest.mark.parametrize("written, meant", [
        ("each", SECTIONS_BOTH), ("combined", SECTIONS_MEAN)])
    def test_a_configuration_written_before_still_says_what_it_meant(
        self, tab: Any, written: str, meant: str,
    ) -> None:
        tab.match_panel.sections_combo.setCurrentIndex(
            tab.match_panel.sections_combo.findData(SECTIONS_FIRST))
        tab.match_panel.load_from_config(AppConfig(health_matching_anode=written))
        assert tab.match_panel.sections_combo.currentData() == meant

    def test_a_mode_nobody_knows_is_said_and_leaves_the_list_alone(
        self, tab: Any, caplog: pytest.LogCaptureFixture,
    ) -> None:
        tab.match_panel.sections_combo.setCurrentIndex(
            tab.match_panel.sections_combo.findData(SECTIONS_FIRST))
        with caplog.at_level(logging.WARNING):
            tab.match_panel.load_from_config(
                AppConfig(health_matching_anode="every other"))
        assert tab.match_panel.sections_combo.currentData() == SECTIONS_FIRST
        assert "every other" in caplog.text

    def test_it_explains_itself(self, tab: Any) -> None:
        assert tab.match_panel.sections_combo.toolTip() == t(
            "tip.Match_sections")

    @pytest.mark.parametrize("mode", SECTION_MODES)
    def test_the_choice_reaches_the_configuration_of_a_match(
        self, tab: Any, mode: str,
    ) -> None:
        combo = tab.match_panel.sections_combo
        combo.setCurrentIndex(combo.findData(mode))
        assert tab.match_panel.get_config().sections == mode

    @pytest.mark.parametrize("mode", SECTION_MODES)
    def test_the_tab_hands_it_to_the_matching(
        self, tab: Any, mode: str, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        seen: Dict[str, Any] = {}

        def spy(entries: List[Dict], **named: Any) -> MatchResult:
            seen.update(named)
            return MatchResult(mode=MATCH_MODE_GROUPS, groups=[], unmatched=[])

        monkeypatch.setattr(health_matching, "match_tubes", spy)
        _run(tab, mode)
        assert seen["sections"] == mode


class TestTheRowsAMatchMarks:

    @pytest.mark.parametrize("mode", [SECTIONS_BOTH, SECTIONS_MEAN])
    def test_a_whole_tube_is_both_its_rows(self, mode: str) -> None:
        result = _result(mode)
        active = build_match_active(result)
        assert active == {(e["lamp_id"], e["timestamp"]) for e in shelf()}
        info = build_match_entry_info(result)
        assert set(info) == active
        for group in result.groups:
            for rec in group.records:
                rows = [(part.lamp_id, part.timestamp)
                        for part in (rec.sections or rec.mean_of)]
                assert len(rows) == 2
                assert {info[row] for row in rows} == {
                    (group.number, group.delta)}

    @pytest.mark.parametrize("mode, an", [(SECTIONS_FIRST, 1),
                                          (SECTIONS_SECOND, 2)])
    def test_one_section_is_the_rows_of_that_section(
        self, mode: str, an: int,
    ) -> None:
        active = build_match_active(_result(mode))
        assert active == {(e["lamp_id"], e["timestamp"]) for e in shelf()
                          if e["conditions"]["an"] == an}

    def test_tubes_left_over_are_marked_whole_too(self) -> None:
        entries = shelf() + [shelf_entry("E", 1, SHELF["A"][0]),
                             shelf_entry("E", 2, SHELF["B"][0])]
        result = match_tubes(entries, sections=SECTIONS_BOTH,
                             weights=dict(WEIGHTS))
        (left,) = result.unmatched
        info = build_match_entry_info(result)
        rows = [(part.lamp_id, part.timestamp) for part in left.sections]
        assert len(set(rows)) == 2
        assert [info[row] for row in rows] == [(0, 0.0), (0, 0.0)]
        # both rows took part in the match: neither is dimmed
        assert set(rows) <= build_match_active(result)

    def test_the_anchor_is_marked_whole(self) -> None:
        result = _result(SECTIONS_BOTH, mode=MATCH_MODE_SIMILAR, anchor_lamp_id="A",
                         anchor_an=1)
        active = build_match_active(result)
        assert {row for row in active if row[0] == "A"} == {
            (e["lamp_id"], e["timestamp"]) for e in shelf()
            if e["lamp_id"] == "A"}

    def test_the_table_shows_the_same_group_on_both_rows(
        self, tab: Any,
    ) -> None:
        result = _run(tab, SECTIONS_BOTH)
        for group in result.groups:
            cells = set()
            for rec in group.records:
                for an in (1, 2):
                    row = _row_of(tab, rec.lamp_id, an)
                    assert tab.table.item(row, COL_SEL).text() == "●"
                    cells.add(tab.table.item(row, COL_GRP).text())
            assert len(cells) == 1
            assert cells.pop().startswith(f"{group.number} (")

    def test_one_section_leaves_the_rows_of_the_other_unmarked(
        self, tab: Any,
    ) -> None:
        _run(tab, SECTIONS_FIRST)
        for lamp in SHELF:
            assert tab.table.item(_row_of(tab, lamp, 1), COL_SEL).text() == (
                "●")
            assert tab.table.item(_row_of(tab, lamp, 2), COL_SEL).text() == ""

    @pytest.mark.parametrize("mode", [SECTIONS_BOTH, SECTIONS_MEAN])
    @pytest.mark.parametrize("clicked", [1, 2])
    def test_the_reference_of_find_similar_is_marked_on_both_rows(
        self, tab: Any, mode: str, clicked: int,
    ) -> None:
        """A mode that takes the tube whole compares by both sections:
        both rows of the anchor are the reference, whichever was
        clicked."""
        tab.match_panel.sections_combo.setCurrentIndex(
            tab.match_panel.sections_combo.findData(mode))
        entry = tab.table.item(_row_of(tab, "A", clicked), 0).data(
            Qt.ItemDataRole.UserRole)
        tab.matching.find_similar(entry, this_measurement=True)
        marks = {an: tab.table.item(_row_of(tab, "A", an), COL_GRP).text()
                 for an in (1, 2)}
        assert marks == {1: "★", 2: "★"}
        # the candidates keep their own marks
        assert not any(tab.table.item(_row_of(tab, lamp, an), COL_GRP).text()
                       == "★" for lamp in "BCD" for an in (1, 2))

    @pytest.mark.parametrize("mode, an", [(SECTIONS_FIRST, 1),
                                          (SECTIONS_SECOND, 2)])
    def test_the_reference_of_one_section_is_its_row(
        self, tab: Any, mode: str, an: int,
    ) -> None:
        tab.match_panel.sections_combo.setCurrentIndex(
            tab.match_panel.sections_combo.findData(mode))
        entry = tab.table.item(_row_of(tab, "A", an), 0).data(
            Qt.ItemDataRole.UserRole)
        tab.matching.find_similar(entry, this_measurement=True)
        assert tab.table.item(_row_of(tab, "A", an), COL_GRP).text() == (
            "★")
        assert tab.table.item(_row_of(tab, "A", 3 - an), COL_GRP).text() == ""


class TestTheSummary:

    def test_a_group_matched_by_both_sections_says_both_distances(
        self, tab: Any,
    ) -> None:
        result = _run(tab, SECTIONS_BOTH)
        lines = _summary(tab)
        for group in result.groups:
            said = section_deltas_text(group.section_deltas)
            assert said
            (header,) = [line for line in lines
                         if f" {group.number}  " in line and "<b>" in line]
            assert f"({said})" in header
            assert f"Δ={group.delta:.1f}%" in header

    def test_the_distances_are_named_by_their_sections(self) -> None:
        deltas = _both_deltas("A", "C")
        said = section_deltas_text(deltas)
        assert said == t(LIST_SEPARATOR_KEY).join([
            t("common.match_Section_delta", an=1, delta=f"{deltas[1]:.1f}"),
            t("common.match_Section_delta", an=2, delta=f"{deltas[2]:.1f}")])
        # the two figures differ, each under its own section
        assert f"{deltas[1]:.1f}" != f"{deltas[2]:.1f}"
        assert said.index(f"{deltas[1]:.1f}") < said.index(f"{deltas[2]:.1f}")
        assert section_deltas_text(None) == "" == section_deltas_text({})

    def test_every_section_of_a_tube_has_its_line(self, tab: Any) -> None:
        result = _run(tab, SECTIONS_BOTH)
        lines = _summary(tab)
        for group in result.groups:
            for rec in group.records:
                for part in rec.sections:
                    ia, s, _r = SHELF[rec.lamp_id][part.an - 1]
                    assert any(
                        f"{rec.lamp_id} · {part.an}  Ia:{ia:.1f}  "
                        f"S:{s:.2f}" in line for line in lines)

    def test_a_mean_is_called_a_mean(self) -> None:
        (record,) = [rec for group in _result(SECTIONS_MEAN).groups
                     for rec in group.records if rec.lamp_id == "A"]
        ia, s, _r = mean_of("A")
        assert member_lines(record) == [
            f"A  Ia:{ia:.1f}  S:{s:.2f}  "
            + t("health.match_Mean_of_sections")]

    def test_one_section_reads_as_ever(self) -> None:
        (record,) = [rec for group in _result(SECTIONS_SECOND).groups
                     for rec in group.records if rec.lamp_id == "A"]
        ia, s, _r = SHELF["A"][1]
        assert member_lines(record) == [f"A  Ia:{ia:.1f}  S:{s:.2f}"]

    def test_the_summary_of_one_section_says_no_distance_of_a_section(
        self, tab: Any,
    ) -> None:
        _run(tab, SECTIONS_FIRST)
        word = t("common.match_Section_delta", an=1, delta="")[:5]
        assert not any(word in line for line in _summary(tab))

    def test_a_section_nobody_measured_is_the_reason_of_an_empty_match(
        self,
    ) -> None:
        built = make_health_tab()
        try:
            built.history.entries = [
                shelf_entry(lamp, None, SHELF[lamp][0]) for lamp in SHELF]
            built.history.fill()
            result = _run(built, SECTIONS_SECOND)
            assert result.groups == [] and result.unmatched == []
            assert t("health.match_No_measurements_of_section") in _summary(
                built)
            # the first sections are there: a match of them says no such thing
            _run(built, SECTIONS_FIRST)
            assert t("health.match_No_measurements_of_section") not in (
                _summary(built))
        finally:
            built.close()

    def test_the_refused_anchor_is_said_in_words(self, tab: Any) -> None:
        assert set(ANCHOR_ERROR_KEYS) == set(MATCH_ANCHOR_ERRORS)
        second = next(e for e in shelf() if e["lamp_id"] == "A"
                      and e["conditions"]["an"] == 2)
        tab.match_panel.sections_combo.setCurrentIndex(
            tab.match_panel.sections_combo.findData(SECTIONS_FIRST))
        tab.matching.find_similar(second, this_measurement=True)
        assert tab.matching.result.anchor_error == ANCHOR_ERR_OTHER_SECTION
        assert tab.match_panel.summary_info.text() == t(
            ANCHOR_ERROR_KEYS[ANCHOR_ERR_OTHER_SECTION])


# where a row of the file of groups names the section
AN = 9


class TestTheCopiedTextAndTheCsv:

    def test_the_text_says_the_distance_of_each_section(self) -> None:
        result = _result(SECTIONS_BOTH)
        lines = format_match_groups_text(result)
        for group, line in zip(result.groups, lines):
            assert f"; {section_deltas_text(group.section_deltas)})" in line
            assert f"Δ={group.delta:.1f}%" in line

    def test_the_text_of_one_section_says_none(self) -> None:
        for line in format_match_groups_text(_result(SECTIONS_FIRST)):
            assert ";" not in line

    def test_a_tube_matched_by_both_sections_is_a_row_per_section(
        self,
    ) -> None:
        result = _result(SECTIONS_BOTH)
        rows = format_match_csv_rows(result)
        assert len(rows) == 2 * len(SHELF)
        by_tube = {(row[1], row[AN]): row for row in rows}
        assert set(by_tube) == {(lamp, str(an)) for lamp in SHELF
                                for an in (1, 2)}
        for (lamp, an), row in by_tube.items():
            ia, s, r = SHELF[lamp][int(an) - 1]
            assert row[3:6] == [f"{ia:.2f}", f"{s:.3f}", f"{r:.1f}"]
        for group in result.groups:
            for rec in group.records:
                assert {by_tube[(rec.lamp_id, an)][0] for an in "12"} == {
                    str(group.number)}
                assert {by_tube[(rec.lamp_id, an)][6] for an in "12"} == {
                    f"{group.delta:.1f}"}

    def test_a_mean_is_one_row_that_names_both_sections(self) -> None:
        rows = format_match_csv_rows(_result(SECTIONS_MEAN))
        assert len(rows) == len(SHELF)
        for row in rows:
            ia, s, r = mean_of(row[1])
            assert row[3:6] == [f"{ia:.2f}", f"{s:.3f}", f"{r:.1f}"]
            assert row[AN] == "1+2"

    @pytest.mark.parametrize("mode, an", [(SECTIONS_FIRST, "1"),
                                          (SECTIONS_SECOND, "2")])
    def test_one_section_names_it(self, mode: str, an: str) -> None:
        rows = format_match_csv_rows(_result(mode))
        assert {row[AN] for row in rows} == {an}

    def test_the_file_has_a_heading_for_every_column(self, tmp_path, monkeypatch) -> None:
        path = tmp_path / "match.csv"
        monkeypatch.setattr("app.exports.tables.QFileDialog.getSaveFileName",
                            lambda *args, **kwargs: (str(path), ""))
        monkeypatch.setattr("app.exports.tables.QMessageBox.information", lambda *args, **kwargs: None)
        result = _result(SECTIONS_BOTH)
        HealthMatching._export_csv(SimpleNamespace(result=result, panel=None))
        with open(path, newline="", encoding="utf-8-sig") as file:
            header, *rows = csv.reader(file, delimiter=";")
        assert len(rows) == len(format_match_csv_rows(result)) > 0
        assert {len(row) for row in rows} == {len(header)}
        assert header[AN:] == ["An", "Note"]


class TestTheCertificate:

    @staticmethod
    def _text(sections: str) -> Tuple[str, Any]:
        result = _result(sections)
        (group,) = [g for g in result.groups
                    if {rec.lamp_id for rec in g.records} == (
                        {"A", "C"} if sections == SECTIONS_BOTH
                        else {"A", "B"})]
        return "\n".join(build_health_cert_fragments(
            group, tube_type="6N1P", result=result)), group

    def test_both_sections_says_how_the_tubes_were_compared(self) -> None:
        text, group = self._text(SECTIONS_BOTH)
        deltas = EN(LIST_SEPARATOR_KEY).join(
            EN("common.match_Section_delta", an=an,
               delta=f"{group.section_deltas[an]:.2f}") for an in (1, 2))
        assert EN("report.Cert_sections_both", deltas=deltas) in text
        assert EN("report.Cert_sections_mean") not in text

    def test_both_sections_gives_a_row_to_every_section(self) -> None:
        text, _group = self._text(SECTIONS_BOTH)
        assert f"<th>{EN('report.Cert_th_an')}</th>" in text
        for lamp in "AC":
            for an in (1, 2):
                ia, s, r = SHELF[lamp][an - 1]
                assert (f"<td>{lamp}</td><td>{an}</td>" in text)
                assert (f"<td>{ia:.1f}</td><td>{s:.2f}</td>"
                        f"<td>{r:.2f}</td>") in text

    def test_a_section_is_read_against_the_mean_of_that_section(
        self,
    ) -> None:
        """Not of all four measurements: the two sections of these tubes
        stand far apart."""
        text, _group = self._text(SECTIONS_BOTH)
        for an in (0, 1):
            mean = (SHELF["A"][an][0] + SHELF["C"][an][0]) / 2.0
            for lamp in "AC":
                ia, s, r = SHELF[lamp][an]
                deviation = (ia - mean) / mean * 100.0
                assert (f"<td>{ia:.1f}</td><td>{s:.2f}</td><td>{r:.2f}</td>"
                        f"<td>{deviation:+.1f}</td>") in text

    def test_the_spread_is_said_of_each_section(self) -> None:
        text, _group = self._text(SECTIONS_BOTH)
        for an in (1, 2):
            values = [SHELF[lamp][an - 1] for lamp in "AC"]
            spread = {
                name: f"{(max(v) - min(v)) / (max(v) + min(v)) * 100.0:.1f}"
                for name, v in zip(("ia", "s", "r"), zip(*values))}
            assert EN("report.Cert_of_section", an=str(an),
                      text=EN("report.Cert_spread", **spread)) in text

    def test_a_mean_says_so_and_names_both_sections(self) -> None:
        text, _group = self._text(SECTIONS_MEAN)
        assert EN("report.Cert_sections_mean") in text
        assert "<td>A</td><td>1+2</td>" in text
        ia, s, r = mean_of("A")
        assert f"<td>{ia:.1f}</td><td>{s:.2f}</td><td>{r:.2f}</td>" in text
        assert EN("report.Cert_of_section", an="1", text="")[:6] not in text

    def test_one_section_says_neither(self) -> None:
        result = _result(SECTIONS_FIRST)
        text = "\n".join(build_health_cert_fragments(
            result.groups[0], tube_type="6N1P", result=result))
        assert EN("report.Cert_sections_mean") not in text
        assert EN("report.Cert_sections_both", deltas="")[:12] not in text
        assert f"<th>{EN('report.Cert_th_an')}</th>" not in text
        # one spread, of the group: no section to name it by
        assert EN("report.Cert_of_section", an="1", text="")[:6] not in text
        assert f"<p>{EN('report.Cert_spread', ia='', s='', r='')[:20]}" in text


class TestTheSectionSpreadColumn:

    def test_it_stands_after_the_data_and_before_the_match_columns(
        self,
    ) -> None:
        keys = [column.label_key for column in HISTORY_COLUMNS]
        assert keys[COL_SECTION_SPREAD] == "common.col_Section_spread"
        assert COL_SECTION_SPREAD + 1 == COL_SEL
        assert HISTORY_COLUMNS[COL_SECTION_SPREAD].tip_key == (
            "tip.Health_col_section_spread")

    def test_both_rows_of_a_tube_show_its_spread(self, tab: Any) -> None:
        for lamp in SHELF:
            expected = distance(SHELF[lamp][0], SHELF[lamp][1])
            for an in (1, 2):
                cell = tab.table.item(_row_of(tab, lamp, an),
                                      COL_SECTION_SPREAD)
                assert cell.text() == f"{expected:.1f}"

    def test_a_tube_of_one_section_shows_a_dash(self) -> None:
        built = make_health_tab()
        try:
            built.history.entries = shelf() + [
                shelf_entry("E", None, SHELF["A"][0])]
            built.history.fill()
            (row,) = [r for r in range(built.table.rowCount())
                      if built.table.item(r, 1).text() == "E"]
            assert built.table.item(row, COL_SECTION_SPREAD).text() == NO_VALUE
        finally:
            built.close()

    @pytest.mark.parametrize("order", [Qt.SortOrder.AscendingOrder,
                                       Qt.SortOrder.DescendingOrder])
    def test_the_column_sorts_the_tubes_by_their_spread(
        self, order: Qt.SortOrder,
    ) -> None:
        """The even tubes first in one direction and last in the other;
        a tube without a spread never among them."""
        built = make_health_tab()
        try:
            built.history.entries = shelf() + [
                shelf_entry("E", None, SHELF["A"][0])]
            built.history.fill()
            built.table.sortByColumn(COL_SECTION_SPREAD, order)
            lamps = [built.table.item(r, 1).text()
                     for r in range(built.table.rowCount())]
            spreads = {lamp: distance(SHELF[lamp][0], SHELF[lamp][1]) for lamp in SHELF}
            downwards = order == Qt.SortOrder.DescendingOrder
            valued = [lamp for lamp in lamps if lamp != "E"]
            in_the_table = [round(spreads[lamp], 6) for lamp in valued]
            assert in_the_table == sorted(in_the_table, reverse=downwards)
            # the spreads differ from tube to tube: the order is an order
            assert len(set(in_the_table)) >= 3
            # the most even tube leads upwards, the least even downwards
            assert spreads[valued[0]] == (max if downwards else min)(
                spreads.values())
            # the tube without a spread stands after every value either way
            assert lamps.index("E") == len(lamps) - 1
        finally:
            built.close()

    def test_the_header_explains_the_column(self, tab: Any) -> None:
        header = tab.table.horizontalHeaderItem(COL_SECTION_SPREAD)
        assert header.text() == t("common.col_Section_spread")
        assert header.toolTip() == t("tip.Health_col_section_spread")
        assert NO_VALUE in header.toolTip()


class TestTheTextsInEveryLanguage:

    @pytest.mark.parametrize("locale", sorted(available_locales()))
    def test_the_modes_read_apart(self, locale: str) -> None:
        tr = translator_for(locale)
        words = [tr(key) for _mode, key in SECTION_ITEMS]
        assert len(set(words)) == len(SECTION_MODES)
        assert all("." not in word.split(" ")[0] for word in words)
