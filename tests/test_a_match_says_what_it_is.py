"""What a match of tubes says is of the tubes it names, everywhere the same.

One pair was "good" beside strong tubes and out of tolerance beside weak ones.
A lamp typed in two ways was paired with itself; the best of its tests was the
one counted from a card since put right. The rows of one connection were
matched by the weights of another. A lamp in a pair stood among those left
over, an old match under the words of a new one. And the certificate, read by
somebody who was not at the bench, kept quiet about a tube that had been tested
over its rating.
"""
from __future__ import annotations

from dataclasses import replace
import re
from typing import Any, Dict, List

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QDialog, QInputDialog, QLabel

from app.compare_table import _COL_GRP, _COL_MFG, _COL_SHOW, _COL_SPREAD, _COL_SRK
from app.health_columns import MODE_SHORT_KEYS, short_mode_word
from app.health_history import COL_GRP, FILTER_ALL, format_match_csv_rows
from app.match_panel import MATCH_SOURCE_VISIBLE, MatchSettings
from app.match_words import figure_names
from i18n_setup import available_locales, locale_override, t, translator_for
from lm19.config import find_lamp, load_lamps
from lm19.constants import TOPOLOGY_PENTODE, TOPOLOGY_TRIODE_CONNECTED
from lm19.label_formats import NO_VALUE
from lm19.quality import AMP_CLASS_A, AMP_CLASS_AB, AMP_CLASS_B
from lm19.tube_matching import (
    DEFAULT_WEIGHTS_TRIODE, MATCH_MODE_SIMILAR, MATCH_USE_BEST, MATCH_USE_LATEST)
from tests._tubes_to_match import (
    IA_MA, R_KOHM, S_MA_V, UA_V, certificate, compare_tab, groups, health_record, health_tab, match_all, measurement,
    said_of, saved_rows, scan, summary, told)

pytestmark = pytest.mark.usefixtures("qapp")
__all__ = ["told"]                  # (a fixture)

TIED = TOPOLOGY_TRIODE_CONNECTED


def _choose(combo: Any, data: object) -> None:
    index = combo.findData(data)
    assert index >= 0, f"{data} is not offered"
    combo.setCurrentIndex(index)


def _with_the_card(tab: Any) -> Any:
    """The tab knows the card of the tube, as in the window."""
    tab.ctx.get_lamps = lambda: load_lamps()
    tab.history.reload()
    return tab


class TestADeltaIsOfItsTwoTubes:

    PAIR = [health_record("A", 48.0, 11.3, day=1), health_record("B", 45.8, 10.9, day=2)]
    WEAK = [health_record(f"W{n}", 18.0 + 0.7 * n, 6.0 + 0.1 * n, day=3 + n) for n in range(6)]
    STRONG = [health_record(f"S{n}", 90.0 + n, 17.0 + 0.1 * n, day=3 + n) for n in range(6)]

    @pytest.mark.parametrize("others", [[], WEAK, STRONG], ids=["alone", "among weak", "among strong"])
    def test_whatever_else_is_in_the_list(self, others: List[Dict], monkeypatch, tmp_path) -> None:
        """In the table, the summary, the file and the certificate."""
        tab = health_tab(self.PAIR + others, monkeypatch)
        match_all(tab)
        assert ["A", "B"] in groups(tab)
        row = next(r for r in range(tab.table.rowCount()) if tab.table.item(r, 1).text() == "A")
        assert "(4.2)" in tab.table.item(row, COL_GRP).text()
        assert "Δ=4.2%" in summary(tab)
        assert next(line["Δ (%)"] for line in saved_rows(tab, tmp_path, monkeypatch) if line["Lamp ID"] == "A") == "4,2"
        number = groups(tab).index(["A", "B"])
        said = certificate(tab, monkeypatch, number=number)
        assert "δ=4.18" in said and translator_for("en")("report.Cert_q_good") in said
        tab.close()


class TestOneLampTypedInTwoWays:

    def test_is_not_paired_with_itself(self, monkeypatch) -> None:
        tab = health_tab([health_record("P1_L2", day=1), health_record("p1_l2 ", day=2),
                          health_record("P1_L3", 46.0, 10.8, day=3)], monkeypatch)
        match_all(tab)
        assert groups(tab) == [["P1_L3", "p1_l2 "]]
        assert t("health.match_Lamps_found", count=2, total=3) in tab.match_panel.info_label.text()

    def test_nor_by_its_curves(self) -> None:
        tab = compare_tab([measurement("P1_L2", scan(), day=1), measurement("P1_l2", scan(), day=2),
                           measurement("P1_L3", scan(strength=0.97), day=3)])
        match_all(tab)
        assert groups(tab) == [["P1_L3", "P1_l2"]]

    def test_is_one_lamp_of_the_list_that_narrows_the_history(self, monkeypatch) -> None:
        tab = health_tab([health_record("P1_L2", day=1), health_record("P1_l2", day=2),
                          health_record("P1_L3", day=3)], monkeypatch)
        offered = [tab.history.filter_lamp_combo.itemData(i) for i in range(tab.history.filter_lamp_combo.count())]
        assert offered == [FILTER_ALL, "P1_L2", "P1_L3"]
        _choose(tab.history.filter_lamp_combo, "P1_L2")
        assert tab.table.rowCount() == 2


class TestTheBestTestIsOfOneScale:

    @staticmethod
    def _records() -> List[Dict]:
        """A test counted from a card that gave 40 mA where it gives 48 by now,
        and one made since: the same tube, 113 and 92."""
        card = find_lamp(load_lamps(), "EL84")

        def run(lamp: str, ia: float, day: int, index: float, of: float = card.ia) -> Dict:
            return health_record(lamp, ia, card.s, day=day, index=index,
                                 metrics={"ia_pct": 100.0 * ia / of, "s_pct": 100.0})

        return [run("L1", 44.0, 1, 113.0, of=40.0), run("L1", 44.0, 2, 98.0), run("L1", 43.0, 3, 92.0),
                run("L2", 44.5, 4, 93.0)]

    @pytest.mark.parametrize("use, day", [(MATCH_USE_BEST, 2), (MATCH_USE_LATEST, 3)])
    def test_the_index_of_a_former_card_is_not_the_best(self, monkeypatch, use: str, day: int) -> None:
        tab = _with_the_card(health_tab(self._records(), monkeypatch))
        _choose(tab.match_panel.use_combo, use)
        match_all(tab)
        taken = {record.lamp_id: record.timestamp[8:10] for record in tab.matching.result.groups[0].records}
        assert taken["L1"] == f"{day:02d}"

    def test_of_a_lamp_with_no_other_it_is_taken_all_the_same(self, monkeypatch) -> None:
        old, *_newer, other = self._records()
        tab = _with_the_card(health_tab([old, other], monkeypatch))
        _choose(tab.match_panel.use_combo, MATCH_USE_BEST)
        match_all(tab)
        assert groups(tab) == [["L1", "L2"]]


class TestTheRowsAskedForAreOfAnotherConnection:

    def test_the_panel_goes_over_to_theirs_with_its_weights(self, monkeypatch) -> None:
        """The history narrowed to the triode connection, the panel at the
        pentode: one lamp of all the rows was matched, by the weights of the
        other."""
        records = [health_record(f"L{n}", IA_MA + n, day=n) for n in range(1, 4)]
        records += [health_record(f"L{n}", 50.0 + n, 12.0, 2.0, day=10 + n, mode=TIED) for n in range(1, 5)]
        tab = health_tab(records, monkeypatch)
        panel = tab.match_panel
        _choose(panel.tube_mode_combo, TOPOLOGY_PENTODE)
        _choose(tab.history.filter_mode_combo, TIED)
        panel.calc_filtered_btn.click()
        assert len(groups(tab)) == 2
        assert panel.tube_mode_combo.currentData() == TIED
        assert tab.matching.result.weights == pytest.approx(DEFAULT_WEIGHTS_TRIODE)
        assert panel.weight_r_spin.value() == pytest.approx(DEFAULT_WEIGHTS_TRIODE["r"])
        assert short_mode_word(TIED) in panel.conditions_label.text()

    def test_what_is_among_the_rows_is_not_left(self, monkeypatch) -> None:
        tab = health_tab([health_record("L1", day=1), health_record("L2", 47.0, day=2),
                          *(health_record(f"L{n}", mode=TIED, day=n) for n in range(3, 9))], monkeypatch)
        _choose(tab.match_panel.tube_mode_combo, TOPOLOGY_PENTODE)
        tab.matching.run(replace(tab.match_panel.get_config(), source=MATCH_SOURCE_VISIBLE))
        assert groups(tab) == [["L1", "L2"]]

    def test_the_lamp_asked_about_brings_its_weights(self, monkeypatch) -> None:
        tied = [health_record(f"L{n}", 50.0 + n, 12.0, 2.0, day=10 + n, mode=TIED) for n in range(1, 4)]
        tab = health_tab([health_record("L1", day=1), health_record("L2", day=2), *tied], monkeypatch)
        _choose(tab.match_panel.tube_mode_combo, TOPOLOGY_PENTODE)
        seen: List[MatchSettings] = []
        run = tab.matching.run
        monkeypatch.setattr(tab.matching, "run", lambda config: (seen.append(config), run(config)))
        tab.matching.find_similar(tied[0])
        assert seen[0].weights == pytest.approx(DEFAULT_WEIGHTS_TRIODE)


class TestTheWordsOfAMatch:

    def test_a_lamp_left_over_is_not_its_twin_of_another_connection(self) -> None:
        tab = compare_tab([measurement("E1", scan(), day=1), measurement("E2", scan(strength=0.98), day=2),
                           measurement("E1", scan(ug2=None), day=3, mode=TIED)])
        match_all(tab)
        tied, pentode = short_mode_word(TIED), short_mode_word(TOPOLOGY_PENTODE)
        assert f"E1 ({pentode}) + E2" in summary(tab)
        assert said_of(f"E1 ({tied})", summary(tab))
        names = [tab.rows.filter_group_combo.itemText(i) for i in range(tab.rows.filter_group_combo.count())]
        assert any(f"(E1 ({pentode}), E2)" in name for name in names)
        tab.matching.copy_btn.click()
        assert f"EL84 E1 ({pentode}) + EL84 E2" in QApplication.clipboard().text()

    def test_the_certificate_asks_of_a_pair_by_its_connection(self, monkeypatch) -> None:
        """Measured as pentodes and as triodes the same two lamps make two
        groups, and the question named both alike."""
        offered: List[str] = []
        monkeypatch.setattr(QInputDialog, "getItem", staticmethod(
            lambda _parent, _title, _text, labels, *_more: offered.extend(labels) or ("", False)))
        tab = compare_tab([measurement(lamp, scan(ug2=ug2, strength=strength), day=day, mode=mode)
                           for day, (lamp, ug2, strength, mode) in enumerate((
                               ("E1", 250.0, 1.0, TOPOLOGY_PENTODE), ("E2", 250.0, 0.98, TOPOLOGY_PENTODE),
                               ("E1", None, 1.0, TIED), ("E2", None, 0.97, TIED)), start=1)])
        match_all(tab)
        tab.matching._export_certificate()
        assert len(offered) == 2
        for mode in (TOPOLOGY_PENTODE, TIED):
            word = short_mode_word(mode)
            assert sum(f"EL84 E1 ({word}) + EL84 E2 ({word})" in label for label in offered) == 1

    def test_a_measurement_taken_for_a_later_one_names_both(self, monkeypatch) -> None:
        """... by their moments, written as everywhere."""
        tab = health_tab([health_record("L1", day=1), health_record("L1", s=None, day=2), health_record("L2", day=1)],
                         monkeypatch)
        match_all(tab)
        told = " ".join(cell for row in format_match_csv_rows(tab.matching.result) for cell in row)
        assert t("health.match_Instead", when="2026-05-01 10:00", latest="2026-05-02 10:00",
                 figures=figure_names(("s",))) in told

    def test_nor_its_namesake_of_another_type(self) -> None:
        tab = compare_tab([measurement("L1", scan(), day=1), measurement("L2", scan(strength=0.98), day=2),
                           measurement("L1", scan(strength=0.5), day=3, tube="6P14P")])
        match_all(tab)
        assert "L1 (EL84) + L2" in summary(tab) and "L1 (6P14P)" in summary(tab)

    def test_in_a_ranking_a_tube_has_a_place_and_no_group(self, monkeypatch, tmp_path) -> None:
        records = [health_record(f"L{n}", IA_MA - n, day=n) for n in range(1, 5)]
        tab = health_tab(records, monkeypatch)
        tab.matching.find_similar(records[0])
        word = t("health.match_Group_prefix")
        tab.match_panel.copy_btn.click()
        copied = QApplication.clipboard().text()
        names = [tab.history.filter_group_combo.itemText(i) for i in range(1, tab.history.filter_group_combo.count())]
        assert names[:2] == ["#1 (L2)", "#2 (L3)"]
        assert "#1 (" in copied and word not in copied
        compared = compare_tab([measurement(f"L{n}", scan(strength=1.0 - 0.01 * n), day=n) for n in range(1, 4)])
        compared.matching.find_similar(0)
        assert compared.matching.result.mode == MATCH_MODE_SIMILAR
        assert word not in summary(compared) and "#1" in summary(compared)

    def test_the_lines_of_a_match_do_not_lie_over_those_of_the_last(self, monkeypatch) -> None:
        tab = health_tab([health_record(f"L{n}", 40.0 + n, 11.0, day=1 + n) for n in range(4)], monkeypatch)
        match_all(tab)
        match_all(tab)
        lines = tab.match_panel.group_lines()
        held = tab.match_panel._groups_layout.parentWidget()
        assert lines and sorted(lines) == sorted(
            label.text() for label in held.findChildren(QLabel) if label.isVisibleTo(held))
        tab.close()

    def test_what_is_said_of_a_servo_pool_does_not_widen_the_panel(self, monkeypatch) -> None:
        """The sentence stood in one line, and the history gave way to it."""
        tab = health_tab([health_record(f"L{n}", 48.0, 11.0 + 0.1 * n, day=1 + n, servo=48.0, ia_plan=44.0 + n)
                          for n in range(2)], monkeypatch)
        width = tab.match_panel.minimumSizeHint().width()
        match_all(tab)
        hint = tab.match_panel.conditions_label
        assert t("report.Cert_servo_strict") in hint.text() and hint.minimumSizeHint().width() <= width
        tab.close()

    def test_a_match_that_cannot_be_made_leaves_no_former_one(self, told) -> None:
        tab = compare_tab([measurement("E1", scan(), day=1), measurement("E2", scan(strength=0.98), day=2)])
        match_all(tab)
        assert tab.table.item(0, _COL_GRP).text() and not tab.matching.summary.isHidden()
        _choose(tab.matching.mode_combo, TIED)
        match_all(tab)
        assert told == [t("compare.match_No_data", count=0, lamps=0)]
        assert tab.matching.result is None and tab.matching.summary.isHidden()
        assert tab.table.item(0, _COL_GRP).text() == ""

    @pytest.mark.parametrize("code", available_locales())
    def test_a_connection_has_one_short_word(self, code: str) -> None:
        """In the lists, the tables and the tooltips of both tabs: the lists
        read "Pent / TriC / Tri" in every language."""
        from i18n_setup import locale_override

        with locale_override(code):
            words = [short_mode_word(mode) for mode in MODE_SHORT_KEYS]
            assert len(set(words)) == len(words) == 3
            tab = compare_tab([])
            offered = [tab.matching.mode_combo.itemText(i) for i in range(1, tab.matching.mode_combo.count())]
            assert offered == words
            tab.close()


class TestTheCertificate:

    CARD = find_lamp(load_lamps(), "EL84")
    OVER = {"pa_op_w": 15.5, "pa_max_w": 12.0, "over_pa_max": True}

    def _issued(self, records: List[Dict], monkeypatch) -> str:
        tab = _with_the_card(health_tab(records, monkeypatch))
        match_all(tab)
        return certificate(tab, monkeypatch)

    def test_a_voltage_the_record_does_not_name_is_a_dash(self, monkeypatch) -> None:
        records = [health_record("L1", day=1), health_record("L2", 47.0, day=2)]
        for record in records:
            del record["conditions"]["ug1"]
        said = self._issued(records, monkeypatch)
        assert f"Ua {UA_V:.0f} V" in said and f"Ug1 {NO_VALUE}," in said and "Ug1 0" not in said

    def test_a_tube_tested_over_its_rating_is_named(self, monkeypatch) -> None:
        en = translator_for("en")
        said = self._issued([health_record("L1", day=1, **self.OVER), health_record("L2", 47.0, day=2)], monkeypatch)
        assert "L1: " + en("health.Result_over_pa_max", pct="129", pa="15.50", pa_max="12.00") in said
        assert "L2: ⚠" not in said

    def test_so_is_one_whose_record_is_of_before_that_was_kept(self, monkeypatch) -> None:
        """By its voltage, its current and the card."""
        said = self._issued([health_record("L1", 60.0, 14.0, day=1), health_record("L2", 59.0, 13.8, day=2)], monkeypatch)
        assert said.count("% of Pa max") == 2 and "15.00 W" in said

    def test_a_tube_that_was_not_heated_through_is_named(self, monkeypatch) -> None:
        cold = health_record("L1", 24.0, 6.0, day=1)
        cold["measurement_plan"] = {"op": {"uh": 6.3, "ih": 0.0}}
        cold["measurement_points"] = [{"step": "op", "ua": 250.0, "ug1": -7.3, "ug2": 250.0, "uh": 3.2, "ih": 0.5, "ia": 24.0}]
        said = self._issued([cold, health_record("L2", 24.5, 6.1, day=2)], monkeypatch)
        assert "L1: ⚠ Measured on a heater of 3.20 V" in said

    def test_an_index_of_another_scale_does_not_stand_beside_the_others(self, monkeypatch) -> None:
        old, *_newer, other = TestTheBestTestIsOfOneScale._records()
        said = self._issued([old, other], monkeypatch)
        assert "113" not in said and "93" in said

    def test_there_is_one_only_for_a_group(self, monkeypatch) -> None:
        """Of tubes left over, or of a ranking, the button answered "no groups"."""
        records = [health_record("L1", day=1), health_record("L2", 20.0, 6.0, day=2), health_record("L3", 47.5, day=3)]
        tab = health_tab(records, monkeypatch)
        button = tab.match_panel.certificate_btn
        match_all(tab)
        assert button.isEnabled()
        tab.match_panel.max_delta_spin.setValue(0.1)
        match_all(tab)
        assert groups(tab) == [] and tab.match_panel.export_btn.isEnabled() and not button.isEnabled()
        tab.match_panel.max_delta_spin.setValue(0.0)
        tab.matching.find_similar(records[0])
        assert groups(tab) and not button.isEnabled()

    def test_nor_by_the_curves(self) -> None:
        tab = compare_tab([measurement(f"L{n}", scan(strength=1.0 - 0.01 * n), day=n) for n in range(1, 4)])
        match_all(tab)
        assert tab.matching.certificate_btn.isEnabled()
        tab.matching.find_similar(0)
        assert groups(tab) and not tab.matching.certificate_btn.isEnabled()


class TestAFileThatCannotBeWritten:

    @pytest.fixture(params=["history", "groups of Health", "groups of Compare"])
    def button(self, request, monkeypatch, tmp_path) -> Any:
        records = [health_record("L1", day=1), health_record("L2", 47.0, day=2)]
        if request.param == "groups of Compare":
            tab = compare_tab([measurement("L1", scan(), day=1), measurement("L2", scan(strength=0.98), day=2)])
        else:
            tab = health_tab(records, monkeypatch)
        match_all(tab)
        monkeypatch.setattr("PySide6.QtWidgets.QFileDialog.getSaveFileName", staticmethod(
            lambda *_a, **_k: (str(tmp_path / "no such folder" / "groups.csv"), "")))
        yield (tab.history.export_btn if request.param == "history" else tab.match_panel.export_btn
               if request.param == "groups of Health" else tab.matching.export_btn)
        tab.close()

    def test_says_why(self, button: Any, told, tmp_path) -> None:
        """Open in a table processor, or in a folder that is gone: nothing was
        written, and nothing was said."""
        button.click()
        assert len(told) == 1 and "no such folder" in told[0]
        assert told[0] != t("csv.CSV_rows_saved", count=2, path="")
        assert not list(tmp_path.iterdir())


class TestThePairWindow:

    @pytest.mark.parametrize("amp_class", [AMP_CLASS_A, AMP_CLASS_AB, AMP_CLASS_B])
    def test_it_says_what_the_match_beside_it_says(self, amp_class: str, monkeypatch) -> None:
        """Of the class chosen: it went by AB whatever the list said."""
        entries = [measurement("L1", scan(), day=1),
                   measurement("L2", [dict(p, ia=p["ia"] * (1.0 - 0.0012 * p["ia"])) for p in scan()], day=2)]
        tab = compare_tab(entries)
        _choose(tab.matching.amp_class_combo, amp_class)
        match_all(tab)
        delta = tab.matching.result.groups[0].delta
        for row in range(2):
            tab.table.item(row, _COL_SHOW).setCheckState(Qt.CheckState.Checked)
        shown: List[str] = []
        monkeypatch.setattr(QDialog, "exec", lambda dialog: shown.extend(
            label.text() for label in dialog.findChildren(QLabel)))
        tab._show_matching()
        said = next(text for text in shown if "Δ=" in text)
        assert f"Δ={delta:.1f}%" in said and tab.matching.amp_class_combo.currentText() in said
        assert "Weighted RMS" in said
        tab.close()


class TestTheTableOfCompare:

    def test_what_was_not_measured_is_a_dash(self) -> None:
        """The button of S, R and K saves S of a pentode alone; its R and K read
        "0.00"."""
        tab = compare_tab([measurement("L1", scan(), srk={"s": 12.42, "r": None, "k": None}),
                           measurement("L2", scan(), day=2, srk={"s": 11.0, "r": 38.0, "k": 418.0}),
                           measurement("L3", scan(), day=3)])
        texts = [tab.table.item(row, _COL_SRK).text() for row in range(3)]
        assert texts == [t("compare.SRK_compact", s="12.42", r=NO_VALUE, k=NO_VALUE),
                         t("compare.SRK_compact", s="11.00", r="38.00", k="418.00"), NO_VALUE]
        tab.table.selectRow(0)
        assert tab.details.srk.text() == t("compare.SRK_line", s="12.42", r=NO_VALUE, k=NO_VALUE)
        tab.table.selectRow(2)
        assert tab.details.srk.text() == NO_VALUE

    @pytest.mark.parametrize("column", [_COL_SRK, _COL_MFG, _COL_GRP, _COL_SPREAD])
    def test_a_row_without_a_value_stands_last_either_way(self, column: int) -> None:
        entries = [measurement("none", scan(ug2=None), day=9, mode=TIED)]
        for n, srk in enumerate((9.0, 11.0, 10.0, 12.0), start=1):
            for an in (1, 2):
                entries.append(measurement(f"L{n}", scan(strength=1.0 - 0.004 * n * an), day=n, an=an,
                                           srk={"s": srk, "r": R_KOHM, "k": S_MA_V * R_KOHM}))
                entries[-1]["mfg_date"] = f"196{n}-01"
        tab = compare_tab(entries)
        match_all(tab)
        orders: List[List[Any]] = []
        for _click in range(2):
            tab.rows.sort_by(column)
            assert tab.rows.entries[-1]["lamp_id"] == "none"
            # (S, R and K by S: as a text "11 / ..." stands before "9 / ...")
            orders.append([entry["data"]["srk"]["s"] for entry in tab.rows.entries[:-1]] if column == _COL_SRK
                          else [tab.table.item(row, column).text() for row in range(len(entries) - 1)])
        assert len(set(orders[0])) > 1 and orders[0] == orders[1][::-1]
        assert sorted(orders[0]) in orders

    @pytest.mark.parametrize("code", available_locales())
    def test_the_buttons_under_the_summary_have_their_words_whole(self, code: str) -> None:
        """The summary was as wide in every language, and the words are not."""
        with locale_override(code):
            tab = compare_tab([measurement(f"L{n}", scan(strength=1.0 - 0.01 * n), day=1 + n) for n in range(2)])
            match_all(tab)
        tab.matching.summary.grab()                   # (its layout is done)
        for button in (tab.matching.copy_btn, tab.matching.export_btn, tab.matching.certificate_btn):
            assert button.width() >= button.sizeHint().width(), button.text()
        tab.close()

    def test_the_ticks_are_saved_and_the_rows_chosen_are_taken_out(self, told, monkeypatch, tmp_path) -> None:
        """One button went by the ticks and the one beside it by the selection,
        under one word."""
        tab = compare_tab([measurement("L1", scan(), day=1), measurement("L2", scan(), day=2)])
        asked: List[str] = []
        monkeypatch.setattr("PySide6.QtWidgets.QFileDialog.getExistingDirectory", staticmethod(
            lambda _parent, title, _where: asked.append(title) or str(tmp_path)))
        tab.table.selectRow(0)
        tab.files.save_the_ticked()
        assert told == [t("compare.Nothing_checked")] and not asked and not list(tmp_path.iterdir())
        tab.table.item(1, _COL_SHOW).setCheckState(Qt.CheckState.Checked)
        tab.files.save_the_ticked()
        assert len(list(tmp_path.iterdir())) == 1
        tab.table.clearSelection()
        told.clear()
        tab.rows.remove_selected()
        assert told == [t("compare.Nothing_selected")] and tab.table.rowCount() == 2
        tab.table.selectRow(0)
        tab.rows.remove_selected()
        assert [entry["lamp_id"] for entry in tab.rows.entries] == ["L2"]

    @pytest.mark.parametrize("code", available_locales())
    def test_the_two_buttons_say_which_rows_they_take(self, code: str) -> None:
        tr = translator_for(code)
        save, remove = tr("compare.Save_selected"), tr("compare.Remove_selected")
        assert tr("compare.col_Show") in tr("tip.Compare_save")
        words = [set(re.split(r"\W+", text.lower())) for text in (save, remove)]
        assert not words[0] & words[1], (save, remove)
