"""The history of Health tests answers what it is asked.

A click on a test showed its steps and left the result of another beside them.
"Delta" was a dash whatever stood before it. After a test the row of another
lamp stood chosen, for a row was remembered by its number. A search with a
bracket in it found everything. Two lamps of one batch read "LUNA…" both. A
record that could not be read was gone without a word.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication

from app import health_references, health_tab as health_tab_module
from app.health_columns import (
    CONDITION_COLUMNS, HISTORY_COLUMNS, HistoryColumn, emission_verdict_text, health_verdict_text)
from app.health_history import (
    COL_EMISSION, COL_IA, COL_INDEX, COL_RESERVE, EARLIER_CARD_MARK, index_may_be_compared, off_reference_text,
    over_pa_max_text, verdict_color)
from app.health_history_table import record_of
from app.health_tab import HealthTab
from app.main_window_scan import QUALITY_COLORS
from app.ui_theme import HEALTH_HISTORY_LAMP_ID_MAX_WIDTH, STYLE_INPUT_WARN
from app.widget_factory import SearchField
from i18n_setup import available_locales, t, translator_for
from lm19.app_config import AppConfig
from lm19.config import find_lamp, load_lamps
from lm19.constants import (
    TOPOLOGY_TRIODE_CONNECTED, VERDICT_GOOD, VERDICT_NA, VERDICT_REPLACE, VERDICT_STRONG, VERDICT_WEAK)
from lm19.health import (
    EMISSION_VERDICT_EXHAUSTED, EMISSION_VERDICT_NORMAL, EMISSION_VERDICT_WEAKENED, HEALTH_VERDICTS,
    WARM_UP_UNFINISHED_KEY)
from lm19.health_knee import KNEE_CONF_OK
from lm19.health_measurements import save_health_measurement
from lm19.label_formats import NO_VALUE, WARNING_MARK
from tests._card_tube import CardTube, every_card, health_test_of
from tests._health_rig import make_health_tab
from tests._tubes_to_match import compare_tab, health_record, health_tab, match_all, measurement, scan, told

pytestmark = pytest.mark.usefixtures("qapp")
__all__ = ["told"]                  # (a fixture)


def _row_of(tab: HealthTab, lamp: str, day: Optional[int] = None) -> int:
    found = [row for row in range(tab.table.rowCount())
             for entry in (tab.table.item(row, 0).data(Qt.ItemDataRole.UserRole),)
             if entry["lamp_id"] == lamp and (day is None or entry["timestamp"][8:10] == f"{day:02d}")]
    assert len(found) == 1, (lamp, day, found)
    return found[0]


def _chosen(tab: HealthTab) -> List[str]:
    return sorted(tab.table.item(index.row(), 0).data(Qt.ItemDataRole.UserRole)["lamp_id"]
                  for index in tab.table.selectionModel().selectedRows())


class TestAClickOnATestShowsItsResult:

    @pytest.fixture
    def tab(self, monkeypatch: pytest.MonkeyPatch):
        built = health_tab([health_record("L1", 48.0, day=1, index=99.0), health_record("L2", 30.0, 8.0, day=2, index=64.0)],
                           monkeypatch)
        yield built
        built.close()

    def test_and_says_of_which(self, tab: HealthTab) -> None:
        assert tab.result.index.text() == t("health.Index_none")
        for lamp, index, ia, day in (("L2", 64, "30.00", 2), ("L1", 99, "48.00", 1)):
            tab.table.selectRow(_row_of(tab, lamp))
            assert tab.result.index.text() == t("health.Index_line", index=index)
            assert ia in tab.result.ia_abs.text()
            assert tab.result.title() == t("health.Result_of", lamp=lamp, when=f"2026-05-{day:02d} 10:00")
        tab.result._copy()
        assert QApplication.clipboard().text().startswith(tab.result.title())

    def test_the_reference_of_the_type_is_made_of_what_is_shown(self, tab: HealthTab, monkeypatch) -> None:
        saved: List[Dict] = []
        monkeypatch.setattr(health_references, "save_type_ref", lambda _tube, _ref, payload: saved.append(payload))
        monkeypatch.setattr(health_tab_module.QMessageBox, "information", staticmethod(lambda *_a, **_k: None))
        tab.table.selectRow(_row_of(tab, "L2"))
        tab.references.save_btn.click()
        assert saved[0]["reference"]["ia"] == 30.0
        assert saved[0]["timestamp"] == "2026-05-02T10:00:00"      # (the day it was measured on)

    def test_a_filter_and_a_reload_leave_it(self, tab: HealthTab) -> None:
        tab.table.selectRow(_row_of(tab, "L2"))
        tab.history.filter_search.setText("L1")
        tab.history.reload()
        assert tab.result.title().startswith(t("health.Result_of", lamp="L2", when="")[:10])

    def test_back_at_the_test_that_goes_on_there_is_none_yet(self, tab: HealthTab) -> None:
        tab.run.goes_on = True
        tab.table.selectRow(_row_of(tab, "L2"))
        assert not tab.steps.live_btn.isHidden()
        tab.steps.live_btn.click()
        assert tab.result.measurement is None
        assert tab.result.index.text() == t("health.Index_none") and tab.result.title() == t("health.Result")
        # ... and a click on the same row shows its test again: left chosen, it
        # told nobody
        tab.table.selectRow(_row_of(tab, "L2"))
        assert tab.result.measurement is not None and "30.00" in tab.result.ia_abs.text()

    def test_goes_with_the_test_when_that_is_deleted(self, tab: HealthTab) -> None:
        """It stood there still, and a reference of the type could be made of
        a test the user had thrown out."""
        tab.table.selectRow(_row_of(tab, "L2"))
        shown, other = tab.result.measurement, tab.history.entries[1]
        assert shown is not None and record_of(other) != record_of(shown)
        tab.history.deleted.emit([other], [])
        tab.history.deleted.emit([shown, other], [shown])       # (its file could not be deleted)
        assert tab.result.measurement is shown
        tab.history.deleted.emit([shown], [])
        assert tab.result.measurement is None and tab.result.index.text() == t("health.Index_none")
        assert tab.run.progress.value() == 0

    def test_what_the_marks_of_its_row_say_stands_beside_it(self, tab: HealthTab) -> None:
        """An index counted from a card since put right."""
        tab.ctx.get_lamps = lambda: load_lamps()
        tab.history.entries[0]["health"]["metrics"] = {"ia_pct": 100.0 * 30.0 / 40.0, "s_pct": 71.0}
        tab.history.fill()
        row = _row_of(tab, "L2")
        assert tab.table.item(row, COL_INDEX).text() == f"64{EARLIER_CARD_MARK}"
        tab.table.selectRow(row)
        assert tab.result.index.text().endswith(EARLIER_CARD_MARK)
        assert tab.table.item(row, COL_INDEX).toolTip() in tab.result.index.toolTip()


    def test_of_a_record_that_kept_no_word_of_its_power_and_its_point_too(self, monkeypatch) -> None:
        """Ninety tests of the user had run over the rating of their tube, and
        sixteen off the point of the sheet, with nothing said beside them."""
        run = health_record("L1", 58.0, day=1)              # (14.5 W of an EL84, at 6 V of bias)
        run["conditions"]["ug1"] = -6.0
        tab = health_tab([run], monkeypatch)
        tab.ctx.get_lamps = lambda: load_lamps()
        tab.history.reload()
        card = find_lamp(load_lamps(), "EL84")
        over, off = over_pa_max_text(run, card), off_reference_text(run, card)
        assert over and off
        assert over in tab.table.item(0, COL_IA).toolTip() and off in tab.table.item(0, HistoryColumn.REF).toolTip()
        tab.table.selectRow(0)
        assert tab.result.off_point.text().split("\n") == [over, off]


class TestDeltaIsTheChangeSinceTheLastTestOfTheLamp:

    @staticmethod
    def _shown(before: Dict, monkeypatch: pytest.MonkeyPatch, **now: Any) -> HealthTab:
        latest = health_record("L1", 46.0, day=20, index=91.0, **now)
        tab = health_tab([before, latest], monkeypatch)
        tab.table.selectRow(_row_of(tab, "L1", 20))
        return tab

    def test_with_its_sign_and_the_test_it_is_since(self, monkeypatch) -> None:
        tab = self._shown(health_record("L1", 48.0, day=3, index=97.0), monkeypatch)
        assert tab.result.delta.text() == t("health.Delta_line", delta="-6")
        assert t("health.Delta_since", index="97", when="2026-05-03 10:00") in tab.result.delta.toolTip()
        tab.table.selectRow(_row_of(tab, "L1", 3))
        assert tab.result.delta.text() == t("health.Delta_none")

    @pytest.mark.parametrize("why, change", [
        ("another lamp", lambda run: run.update(lamp_id="L2")),
        ("another section", lambda run: run["conditions"].update(an=2)),
        ("another point", lambda run: run["conditions"].update(ug1=-8.0)),
        ("another connection", lambda run: run["conditions"].update(ug2_mode=TOPOLOGY_TRIODE_CONNECTED)),
        ("led by the servo", lambda run: run["conditions"].update(bias_servo=True)),
        ("another reference", lambda run: run["health"].update(reference_kind="type", reference_label="best of the box")),
        ("a baseline replaced since", lambda run: run["health"].update(reference_timestamp="2026-04-01T10:00:00")),
        ("no index", lambda run: run["health"].update(index=None)),
        ("a cold cathode", lambda run: run.update(
            measurement_plan={"op": {"uh": 6.3, "ih": 0.0}}, measurement_points=[{"step": "op", "uh": 4.0, "ih": 0.6}]))])
    def test_what_is_no_scale_with_it_gives_none(self, why: str, change: Any, monkeypatch) -> None:
        before = health_record("L1", 48.0, day=3, index=97.0)
        change(before)
        if before["lamp_id"] != "L1":
            before["lamp_id"] = "L1b"
        tab = self._shown(before, monkeypatch)
        assert tab.result.delta.text() == t("health.Delta_none"), why
        assert t("health.Delta_no_previous") in tab.result.delta.toolTip()

    def test_is_that_of_the_two_as_they_are_shown(self, monkeypatch) -> None:
        """An index of 91 after one of 90 was "+0"."""
        tab = self._shown(health_record("L1", 48.0, day=3, index=90.4), monkeypatch)
        tab.result.measurement["health"]["index"] = 90.6
        tab.result.show_test(tab.result.measurement)
        assert t("health.Index_line", index="91") in tab.result.index.text()
        assert tab.result.delta.text() == t("health.Delta_line", delta="+1")

    def test_of_several_it_is_the_last(self, monkeypatch) -> None:
        records = [health_record("L1", day=day, index=index) for day, index in ((1, 99.0), (5, 95.0), (9, 93.0))]
        tab = health_tab([records[2], records[0], records[1]], monkeypatch)
        tab.table.selectRow(_row_of(tab, "L1", 9))
        assert tab.result.delta.text() == t("health.Delta_line", delta="-2")


class TestTheRowsChosenStayTheOnes:

    def _records(self) -> List[Dict]:
        return [health_record(f"L{n}", IA, day=n, index=90.0 + n) for n, IA in ((1, 48.0), (2, 40.0), (3, 44.0))]

    def test_when_the_table_is_read_again_with_one_more(self, monkeypatch) -> None:
        disk = self._records()
        tab = health_tab(disk, monkeypatch)
        tab.table.selectRow(_row_of(tab, "L2"))
        disk.append(health_record("L4", day=9))
        tab.history.reload()
        assert _chosen(tab) == ["L2"] and tab.table.currentRow() == _row_of(tab, "L2")

    def test_several_of_them(self, monkeypatch) -> None:
        disk = self._records()
        tab = health_tab(disk, monkeypatch)
        tab.history.choose([("L3", disk[2]["timestamp"]), ("L1", disk[0]["timestamp"])])
        disk.append(health_record("L4", day=9))
        tab.history.reload()
        assert _chosen(tab) == ["L1", "L3"] and tab.table.currentRow() == _row_of(tab, "L3")

    def test_and_so_does_the_order(self, monkeypatch) -> None:
        """Sorted by the current; a test that ended put the table back by the
        date."""
        disk = self._records()
        tab = health_tab(disk, monkeypatch)
        tab.table.sortByColumn(COL_IA, Qt.SortOrder.AscendingOrder)
        disk.append(health_record("L4", 42.0, day=9))
        tab.history.reload()
        order = [tab.table.item(row, 1).text() for row in range(4)]
        assert order == ["L2", "L4", "L3", "L1"]

    def test_the_order_of_the_user_outlives_a_match(self, monkeypatch) -> None:
        """The groups stand first when they are made; every filling of the
        table after that took the order back to them."""
        disk = self._records() + [health_record("L4", 41.0, day=5)]
        tab = health_tab(disk, monkeypatch)
        match_all(tab)
        tab.table.sortByColumn(COL_IA, Qt.SortOrder.DescendingOrder)
        tab.history.reload()
        assert [tab.table.item(row, 1).text() for row in range(4)] == ["L1", "L3", "L4", "L2"]

    def test_the_test_just_made_is_the_one_chosen(self, monkeypatch) -> None:
        """... whose result and steps are shown."""
        disk = self._records()
        tab = health_tab(disk, monkeypatch)
        tab.table.selectRow(_row_of(tab, "L2"))
        made = health_record("L4", 45.0, day=9, index=88.0)
        monkeypatch.setattr(health_tab_module, "save_health_measurement", lambda *_a: disk.append(made) or Path("made.json"))
        tab.run._on_finished(made)
        assert _chosen(tab) == ["L4"]
        assert tab.result.index.text() == t("health.Index_line", index=88)


class TestTheSearch:

    @staticmethod
    def _in_sight(tab: Any) -> List[str]:
        return [tab.table.item(row, 1 if isinstance(tab, HealthTab) else 2).text()
                for row in range(tab.table.rowCount()) if not tab.table.isRowHidden(row)]

    @staticmethod
    def _field(tab: Any) -> SearchField:
        return (tab.history if isinstance(tab, HealthTab) else tab.rows).filter_search

    @pytest.fixture(params=["health", "compare"])
    def tab(self, request, monkeypatch):
        names = ("L1 (old", "L1", "KT66*")
        built = (health_tab([health_record(name, day=n) for n, name in enumerate(names, 1)], monkeypatch)
                 if request.param == "health" else
                 compare_tab([measurement(name, scan((-7,), (100, 200)), day=n) for n, name in enumerate(names, 1)]))
        yield built
        built.close()

    @pytest.mark.parametrize("typed, found", [
        ("L1 (", ["L1 (old"]), ("*", ["KT66*"]), ("^L1$", ["L1"]), ("KT|old", ["KT66*", "L1 (old"]), ("", None), ("none", [])])
    def test_what_is_no_finished_expression_is_looked_for_as_it_stands(
            self, tab: Any, typed: str, found: Optional[List[str]]) -> None:
        self._field(tab).setText(typed)
        assert sorted(self._in_sight(tab)) == sorted(found if found is not None else ["L1 (old", "L1", "KT66*"])

    def test_the_field_says_when_it_does_so(self, tab: Any) -> None:
        field = self._field(tab)
        plain = field.toolTip()
        assert isinstance(field, SearchField) and plain
        field.setText("L1 (")
        assert field.styleSheet() == STYLE_INPUT_WARN and field.toolTip() == t("common.Search_as_text") + "\n\n" + plain
        field.setText("L1")
        assert field.styleSheet() == "" and field.toolTip() == plain


class TestTheNamesOfTheLampsCanBeTold:

    def test_the_column_is_as_wide_as_they_are(self, monkeypatch) -> None:
        tab = health_tab([health_record(name, day=n) for n, name in enumerate(("LUNA_L1", "LUNA_L2"), 1)], monkeypatch)
        table = tab.table
        needed = max(table.fontMetrics().horizontalAdvance(table.item(row, 1).text()) for row in range(2))
        assert table.columnWidth(1) > needed
        assert [table.item(row, 1).toolTip() for row in range(2)] == ["LUNA_L2", "LUNA_L1"]
        assert not table.horizontalHeader().highlightSections()

    def test_within_bounds_and_not_against_the_user(self, monkeypatch) -> None:
        disk = [health_record("a name that would push every figure out of sight, " * 3, day=1)]
        tab = health_tab(disk, monkeypatch)
        assert tab.table.columnWidth(1) == HEALTH_HISTORY_LAMP_ID_MAX_WIDTH
        tab.table.setColumnWidth(1, 77)
        disk.append(health_record("L2", day=2))
        tab.history.reload()
        assert tab.table.columnWidth(1) == 77


class TestARecordWithANullInIt:

    @pytest.mark.parametrize("part", ["health", "srk", "conditions", "measurement_plan", "measurement_points",
                                      "metrics", "raw", "bias_servo", "emission_sweep"])
    def test_is_shown_as_one_without_that_part(self, stores: Path, part: str) -> None:
        """A click on it raised an error, and the figures of the row before
        stood on under its name."""
        for lamp, day, ia in (("L1", 1, 48.0), ("L2", 2, 30.0)):
            record = health_record(lamp, ia, day=day, metrics={"ia_pct": 100.0}, bias_servo={}, emission_sweep={})
            if lamp == "L2":
                (record if part in ("health", "srk", "conditions", "measurement_plan", "measurement_points")
                 else record["health"])[part] = None
            save_health_measurement("EL84", lamp, record)
        tab = make_health_tab(lamps=[], tube_type="EL84")
        tab.tube_combo.addItem("EL84")
        tab.tube_combo.setCurrentText("EL84")
        tab.history.reload()
        tab.table.selectRow(_row_of(tab, "L1"))
        assert "48.00" in tab.result.ia_abs.text()
        tab.table.selectRow(_row_of(tab, "L2"))
        assert tab.result.title() == t("health.Result_of", lamp="L2", when="2026-05-02 10:00")
        assert "48.00" not in tab.result.ia_abs.text()
        tab.close()

    def test_whichever_part_it_is(self, stores: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """... of a record the program has written: those that hold others."""
        of = next(card for card in every_card() if card.card.tube_type == "EL84")
        whole = json.loads(json.dumps(health_test_of(of, CardTube(of.card), servo=True)))
        parts = [(name,) for name, held in whole.items() if isinstance(held, (dict, list))]
        parts += [(name, inner) for (name,) in parts if isinstance(whole[name], dict)
                  for inner, held in whole[name].items() if isinstance(held, (dict, list))]
        assert len(parts) > 12 and ("health", "metrics") in parts
        for number, (*holders, part) in enumerate(parts):
            record = json.loads(json.dumps(whole))
            holder = record[holders[0]] if holders else record
            holder[part] = None
            save_health_measurement("EL84", f"N{number}", {
                **record, "lamp_id": f"N{number}", "timestamp": f"2026-06-01T10:{number:02d}:00"})
        raised: List[str] = []
        monkeypatch.setattr(sys, "excepthook", lambda _kind, exc, _trace: raised.append(repr(exc)))
        tab = make_health_tab(lamps=[], tube_type="EL84")
        tab.tube_combo.addItem("EL84")
        tab.tube_combo.setCurrentText("EL84")
        tab.history.reload()
        for number, part in enumerate(parts):
            tab.table.selectRow(_row_of(tab, f"N{number}"))
            assert tab.result.title() == t(
                "health.Result_of", lamp=f"N{number}", when=f"2026-06-01 10:{number:02d}"), part
            assert raised == [], part
        tab.close()


class TestARecordThatCannotBeRead:

    @pytest.fixture
    def tab(self, stores: Path):
        for n in (1, 2):
            save_health_measurement("EL84", f"L{n}", health_record(f"L{n}", day=n))
        built = make_health_tab(lamps=[], tube_type="EL84")
        built.tube_combo.addItem("EL84")
        built.tube_combo.setCurrentText("EL84")
        built.history.reload()
        yield built
        built.close()

    def test_is_named_at_the_button_that_reads_them(self, tab: HealthTab, stores: Path, told) -> None:
        button = tab.history.reload_btn
        assert button.text() == t("health.Reload") and button.toolTip() == t("tip.Health_reload")
        broken = next(path for path in stores.rglob("*.json") if "L2" in path.name)
        whole = broken.read_bytes()
        broken.write_bytes(whole[:40])
        tab.history.reload()
        assert tab.table.rowCount() == 1 and told == []
        assert WARNING_MARK in button.text() and broken.name in button.toolTip()
        button.click()
        assert len(told) == 1 and broken.name in told[0]
        broken.write_bytes(whole)
        told.clear()
        button.click()
        assert tab.table.rowCount() == 2 and told == [] and button.text() == t("health.Reload")

    def test_so_is_a_measurement_of_compare(self, stores: Path, told) -> None:
        from lm19.measurements import save_measurement

        points = scan((-7,), (100, 200))
        for n in (1, 2):
            save_measurement("EL84", f"L{n}", {"tube_type": "EL84", "lamp_id": f"L{n}", "name": "x", "points": points,
                                               "timestamp": f"2026-05-0{n}T10:00:00"})
        broken = next(path for path in stores.rglob("*.json") if "L2" in path.name)
        broken.write_text("{", encoding="utf-8")
        tab = compare_tab([])
        tab.files.reload_btn.click()
        assert [entry["lamp_id"] for entry in tab.rows.entries] == ["L1"]
        assert len(told) == 1 and broken.name in told[0]
        assert WARNING_MARK in tab.files.reload_btn.text() and broken.name in tab.files.reload_btn.toolTip()
        tab.close()


class TestTheFileOfTheHistory:

    def _saved(self, tab: HealthTab, folder: Path, monkeypatch) -> List[Dict[str, str]]:
        monkeypatch.setattr("PySide6.QtWidgets.QFileDialog.getSaveFileName",
                            staticmethod(lambda *_a, **_k: (str(folder / "history.csv"), "")))
        monkeypatch.setattr("PySide6.QtWidgets.QMessageBox.information", staticmethod(lambda *_a, **_k: None))
        tab.history.export_btn.click()
        with open(folder / "history.csv", newline="", encoding="utf-8-sig") as file:
            head, *rows = csv.reader(file, delimiter=";")
        assert len(set(head)) == len(head)
        return [dict(zip(head, row)) for row in rows]

    def test_a_figure_is_a_number_and_its_mark_a_note(self, monkeypatch, tmp_path) -> None:
        """"52.40 ⚠" was a text to every table processor."""
        over = health_record("L1", 60.0, day=1, pa_op_w=15.0, pa_max_w=12.0, over_pa_max=True)
        tab = health_tab([over, health_record("L2", day=2)], monkeypatch)
        assert WARNING_MARK in tab.table.item(_row_of(tab, "L1"), COL_IA).text()
        rows = {row[t("health.col_Lamp_ID")]: row for row in self._saved(tab, tmp_path, monkeypatch)}
        # (with the comma that goes with the semicolons: a point made a date of it)
        assert float(rows["L1"][t("common.Ia")].replace(",", ".")) == 60.0 and "." not in rows["L1"][t("common.Ia")]
        assert "125 %" in rows["L1"][t("health.col_Note")] and rows["L2"][t("health.col_Note")] == ""
        assert rows["L1"][t("health.col_Timestamp")] == over["timestamp"]
        assert NO_VALUE not in {cell for row in rows.values() for cell in row.values()}
        # the operating point is in the file though the table hides it
        assert float(rows["L1"][t(HISTORY_COLUMNS[CONDITION_COLUMNS[0]].label_key)]) == 250.0

    def test_an_id_that_looks_like_a_figure_stays_as_it_is(self, monkeypatch, tmp_path) -> None:
        tab = health_tab([health_record("1.2", 60.0, day=1)], monkeypatch)
        (row,) = self._saved(tab, tmp_path, monkeypatch)
        assert row[t("health.col_Lamp_ID")] == "1.2"

    def test_the_columns_of_a_match_are_there_with_a_match(self, monkeypatch, tmp_path) -> None:
        tab = health_tab([health_record("L1", day=1), health_record("L2", 47.0, day=2)], monkeypatch)
        word = t("health.match_col_Grp")
        assert word not in self._saved(tab, tmp_path, monkeypatch)[0]
        tab.match_panel.calc_all_btn.click()
        assert word in self._saved(tab, tmp_path, monkeypatch)[0]


class TestTheMarksOfTheEmission:

    @staticmethod
    def _run(**health: Any) -> Dict:
        return health_record("L1", 10.0, 2.2, 7.7, day=1, **health)

    def _told(self, record: Dict, column: int, monkeypatch) -> str:
        tab = health_tab([record], monkeypatch)
        cell = tab.table.item(0, column)
        tab.table.selectRow(0)
        return cell.text() + "\n" + cell.toolTip() + "\n" + tab.result.emission.text()

    def test_a_current_read_before_it_had_settled(self, monkeypatch) -> None:
        """The file said so and nobody read it."""
        said = self._told(self._run(
            metrics={"emission_ratio": 0.9, "emission_verdict": EMISSION_VERDICT_NORMAL},
            raw={"ia_op": 10.0, "uh80_stabilization": {"stable": False, "elapsed_s": 120}}), COL_EMISSION, monkeypatch)
        assert said.count(t("health.Emission_not_settled", seconds=120)) == 2 and WARNING_MARK in said.split("\n")[0]

    def test_a_step_of_the_sweep_that_had_not_and_a_sweep_cut_short(self, monkeypatch) -> None:
        said = self._told(self._run(
            metrics={"emission_ratio": 0.9, "emission_verdict": EMISSION_VERDICT_NORMAL},
            emission_sweep={"truncated": True, "curve": [{"uh": 12.6, "ia": 10.0}, {"uh": 10.0, "ia": 9.0, "stable": False}]}),
            COL_EMISSION, monkeypatch)
        assert said.count(t("health.Emission_sweep_not_settled")) == 2 and said.count(t("health.Emission_sweep_cut")) == 2

    @pytest.mark.parametrize("ratio, cathode, most", [
        (0.4, EMISSION_VERDICT_EXHAUSTED, VERDICT_WEAK), (0.6, EMISSION_VERDICT_WEAKENED, VERDICT_GOOD),
        (0.9, EMISSION_VERDICT_NORMAL, None)])
    def test_a_spent_cathode_is_seen_in_the_row(self, ratio: float, cathode: str, most: Optional[str], monkeypatch) -> None:
        """The index has a seventh of its weight in it: "strong, 104" stood
        over a cathode with nothing left. (A record of before has no word for
        it.)"""
        tab = health_tab([self._run(index=104.0, metrics={"emission_ratio": ratio})], monkeypatch)
        cell = tab.table.item(0, COL_EMISSION)
        assert (WARNING_MARK in cell.text()) == (most is not None)
        if most is not None:
            assert t("health.Emission_cell_verdict", verdict=emission_verdict_text(cathode),
                     most=health_verdict_text(most)) in cell.toolTip()
        # ... and a filter by the verdicts, the colour of the row and the result say the same
        shown = most or VERDICT_STRONG
        for verdict in HEALTH_VERDICTS - {VERDICT_NA}:
            tab.history.filter_verdict_combo.setCurrentIndex(tab.history.filter_verdict_combo.findData(verdict))
            assert tab.table.isRowHidden(0) is (verdict != shown), verdict
        assert tab.table.item(0, COL_EMISSION).background().color() == verdict_color(
            {"health": {"index": {VERDICT_STRONG: 104.0, VERDICT_GOOD: 80.0, VERDICT_WEAK: 60.0}[shown]}}, AppConfig())
        tab.table.selectRow(0)
        assert tab.result.verdict.text() == t("health.Result_verdict_line", verdict=health_verdict_text(shown))

    def test_a_ratio_told_at_another_heater_is_not_judged(self, monkeypatch) -> None:
        """Half its heater leaves a new tube half its current."""
        record = self._run(index=91.0, metrics={
            "ia_pct": 100.0, "s_pct": 100.0, "emission_ratio": 0.5, "emission_score": 55.6,
            "emission_verdict": EMISSION_VERDICT_WEAKENED})
        record["measurement_plan"] = {"emission": {"uh_ratio": 0.5}}
        said = self._told(record, COL_EMISSION, monkeypatch)
        assert said.count(t("health.Emission_told_elsewhere", heater="50", scale="80")) == 2
        assert emission_verdict_text(EMISSION_VERDICT_WEAKENED) not in said
        now = self._told(record, COL_INDEX, monkeypatch)
        assert t("health.Index_of_the_emission", heater="50", scale="80", index="100",
                 verdict=health_verdict_text(VERDICT_STRONG)) in now

    def test_a_test_on_a_cold_heater(self, monkeypatch) -> None:
        cold = self._run(index=23.0)
        cold.update(measurement_plan={"op": {"uh": 12.6, "ih": 0.0}},
                    measurement_points=[{"step": "op", "ua": 250.0, "ug1": -8.5, "uh": 6.3, "ih": 0.1, "ia": 1.7}])
        tab = health_tab([cold], monkeypatch)
        cell = tab.table.item(0, COL_INDEX)
        assert WARNING_MARK in cell.text()
        tab.table.selectRow(0)
        said = tab.result.off_point.text()
        assert "6.30 V" in said and "50 %" in said and said in cell.toolTip()
        assert not index_may_be_compared(cold, tab.ctx.get_lamps(), tab.ctx.get_app_config())

    def test_a_test_begun_before_the_tube_was_warm(self, monkeypatch) -> None:
        """By its readings the heater is right, and nothing told whoever read
        the record what the user had been asked and had said yes to."""
        early = self._run(index=88.0)
        early["conditions"] = {**early["conditions"], WARM_UP_UNFINISHED_KEY: True}
        early.update(measurement_plan={"op": {"uh": 12.6, "ih": 0.0}},
                     measurement_points=[{"step": "op", "ua": 250.0, "ug1": -8.5, "uh": 12.6, "ih": 0.15, "ia": 9.1}])
        tab = health_tab([early], monkeypatch)
        cell = tab.table.item(0, COL_INDEX)
        assert WARNING_MARK in cell.text() and t("health.Result_not_warmed") in cell.toolTip()
        tab.table.selectRow(0)
        assert t("health.Result_not_warmed") in tab.result.off_point.text()
        assert not index_may_be_compared(early, tab.ctx.get_lamps(), tab.ctx.get_app_config())

    def test_the_reserve_beside_the_row_is_that_of_the_row(self, monkeypatch) -> None:
        """A spent tube: "0 %" in its row, and in the panel what the test of its
        day had taken for a plateau: "over 50 %, a sound cathode"."""
        curve = [{"uh": uh, "ia": ia} for uh, ia in ((12.6, 8.23), (11.8, 7.4), (11.0, 6.4), (10.1, 5.05))]
        record = self._run(metrics={"emission_ratio": 0.61, "emission_verdict": EMISSION_VERDICT_NORMAL,
                                    "emission_reserve_pct": 50.0, "emission_knee_confidence": KNEE_CONF_OK},
                           emission_sweep={"knee_below_range": True, "curve": curve})
        tab = health_tab([record], monkeypatch)
        assert tab.table.item(0, COL_RESERVE).data(Qt.ItemDataRole.EditRole) == 0.0
        tab.table.selectRow(0)
        said = tab.result.emission.text()
        assert t("health.Result_em_reserve", pct="0", verdict=t("health.Reserve_low")) in said
        # (nor is it sure of a knee by four points, as that test was)
        assert t("health.Result_em_knee_lowconf") in said
        # (longer than its place, it is whole in the tooltip)
        assert tab.result.emission.toolTip().startswith(said)

    def test_a_sweep_kept_with_the_heater_on_its_way_is_read_by_the_current(self, monkeypatch) -> None:
        """The curve kept what was read when the level had been told; the
        points, what was read beside the current."""
        levels = (12.6, 11.3, 10.1, 9.1, 8.2)
        ia = (10.0, 9.9, 9.8, 9.7, 7.2)
        record = self._run(metrics={"emission_reserve_pct": 28.0, "emission_ratio": 0.98}, emission_sweep={
            "mode": "sweep", "drop_pct": 10.0, "curve": [{"uh": uh, "ia": i, "stable": True} for uh, i in zip(levels, ia)]})
        record["measurement_plan"] = {"op": {"uh": 12.6, "ih": 0.0}}
        steps = ["emission_100"] + ["emission_80"] * 4
        kept = [{"step": step, "uh": uh, "ih": 0.1, "ia": i} for step, uh, i in zip(steps, levels, ia)]
        as_read = [{**point, "uh": point["uh"] - (0.8 if n else 0.0)} for n, point in enumerate(kept)]
        figures = []
        for points in (kept, as_read):
            record["measurement_points"] = [{"step": "op", "uh": 12.6}, *points]
            tab = health_tab([record], monkeypatch)
            figures.append(tab.table.item(0, COL_RESERVE).data(Qt.ItemDataRole.EditRole))
        assert figures[1] - figures[0] == pytest.approx(100.0 * 0.8 / 12.6, abs=1.5)


class TestTheColoursOfAVerdict:

    def test_are_those_of_the_measure_tab(self) -> None:
        """Strong was green in one tab and blue in the other."""
        cfg = AppConfig()

        def strongest(color: QColor) -> int:
            parts = (color.red(), color.green(), color.blue())
            return parts.index(max(parts))

        of_the_history = {
            VERDICT_STRONG: cfg.health_verdict_strong_min + 1, VERDICT_GOOD: cfg.health_verdict_good_min + 1,
            VERDICT_WEAK: cfg.health_verdict_weak_min + 1, VERDICT_REPLACE: cfg.health_verdict_weak_min - 1}
        for verdict, index in of_the_history.items():
            shade = verdict_color({"health": {"index": index}}, cfg)
            assert strongest(shade) == strongest(QColor(QUALITY_COLORS[verdict])), verdict

    @pytest.mark.parametrize("code", available_locales())
    def test_and_so_are_its_words_in_the_window_and_on_paper(self, code: str) -> None:
        tr = translator_for(code)
        for verdict in (VERDICT_STRONG, VERDICT_GOOD, VERDICT_WEAK, VERDICT_REPLACE):
            assert tr(f"quality.{verdict}") == tr(f"report.Verdict_{verdict}") != f"quality.{verdict}"


class TestTheHeaderOfTheIndex:

    def test_it_leaves_out_what_no_card_gives(self) -> None:
        """The resistance of the heater counts only with a card that names both
        its voltage and its current: none of those shipped does."""
        lamps = load_lamps()
        assert not any(lamp.uh and lamp.ih for lamp in lamps)
        tab = make_health_tab(lamps=lamps)
        tip = tab.table.horizontalHeaderItem(HistoryColumn.INDEX).toolTip()
        lines = [line for line in tip.split("\n") if "Rh = Uh/Ih" in line]
        assert lines == [t("tip.Health_index_part_rh_none", w=lines[0].split("× ")[1].split(" ")[0])]
