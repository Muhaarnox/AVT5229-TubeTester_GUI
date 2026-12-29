"""A Health percentage on the ceiling it is limited to says so.

The percentages of the reference are limited to a ceiling (a wild reading
must not outvote the rest of the index): an R of 149 % of the reference
read "130", the same as a tube at 130. Where such a percentage is shown —
the history (and so its copy and CSV), the result panel, the plan-current
figure of the servo — it now reads "≥130"; the column still sorts by the
number. The ceiling itself is not touched.
"""
from __future__ import annotations

from typing import Dict, List

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QTableWidget


from app.health_columns import HISTORY_COLUMNS
from app.health_history import (
    AT_THE_CEILING_MARK,
    COL_DBIAS,
    COL_PERCENTS,
    populate_history_table,
    table_to_tsv,
)
from i18n_setup import t
from lm19.health import BIAS_SERVO_OK, SCORE_CLAMP_MAX_PCT
from lm19.health_refs import REFERENCE_SOURCE_DATASHEET
from tests._health_rig import make_health_tab

CEILING = SCORE_CLAMP_MAX_PCT
BELOW = 90.0
# the percentages a run carries, by the key of its metrics
PERCENT_KEYS = ("ia_pct", "s_pct", "r_pct", "k_pct")


def _entry(timestamp: str, **metrics: float) -> Dict:
    values = {key: BELOW for key in PERCENT_KEYS}
    values.update(metrics)
    return {"timestamp": timestamp, "lamp_id": "L1", "tube_type": "EL84",
            "conditions": {"ua": 250.0, "ug1": -7.3, "ug2": 250.0},
            "srk": {"s": 11.0, "r": 40.0, "k": 19.0},
            "health": {"index": 95.0, "reference_mode": REFERENCE_SOURCE_DATASHEET,
                       "raw": {"ia_op": 48.0}, "metrics": values}}


def _table(entries: List[Dict]) -> QTableWidget:
    table = QTableWidget(0, len(HISTORY_COLUMNS))
    populate_history_table(table, entries, reserve_tooltip="")
    return table


def _texts(table: QTableWidget, row: int = 0) -> List[str]:
    return [table.item(row, col).text() if table.item(row, col) else ""
            for col in range(table.columnCount())]


class TestTheHistory:

    @pytest.mark.parametrize("key", PERCENT_KEYS)
    def test_a_percentage_on_the_ceiling_is_marked(
            self, qapp: QApplication, key: str) -> None:
        """One percentage on the ceiling at a time: its cell — and only
        its cell — reads "≥", whichever of the percentages it is."""
        table = _table([_entry("2026-11-30T10:00:00", **{key: CEILING})])
        marked = [col for col, text in enumerate(_texts(table))
                  if text.startswith(AT_THE_CEILING_MARK)]
        assert marked and set(marked) <= set(COL_PERCENTS)
        assert len(marked) == 1
        assert table.item(0, marked[0]).text() == (
            f"{AT_THE_CEILING_MARK}{CEILING:.0f}")

    def test_below_the_ceiling_nothing_is_marked(
            self, qapp: QApplication) -> None:
        table = _table([_entry("2026-11-30T10:00:00",
                               s_pct=CEILING - 0.6)])
        assert not any(text.startswith(AT_THE_CEILING_MARK)
                       for text in _texts(table))

    def test_the_column_sorts_by_the_number(self, qapp: QApplication) -> None:
        stamps = ["2026-11-30T10:00:00", "2026-11-30T11:00:00",
                  "2026-11-30T12:00:00"]
        values = [CEILING, BELOW, CEILING - 5.0]
        table = _table([_entry(stamp, r_pct=value)
                        for stamp, value in zip(stamps, values)])
        column = next(col for col in COL_PERCENTS
                      if HISTORY_COLUMNS[col].label_key == "health.Pct_R")
        for order, expected in ((Qt.SortOrder.AscendingOrder, sorted(values)),
                                (Qt.SortOrder.DescendingOrder,
                                 sorted(values, reverse=True))):
            table.sortItems(column, order)
            shown = [float(table.item(row, column).text().lstrip(
                AT_THE_CEILING_MARK)) for row in range(table.rowCount())]
            assert shown == [round(value) for value in expected]

    def test_the_copy_and_the_csv_carry_the_mark(
            self, qapp: QApplication) -> None:
        table = _table([_entry("2026-11-30T10:00:00", k_pct=CEILING)])
        lines, count = table_to_tsv(table)
        assert count == 1
        assert f"{AT_THE_CEILING_MARK}{CEILING:.0f}" in lines[1].split("\t")

    def test_the_tooltip_of_the_bias_shift_marks_the_plan_current(
            self, qapp: QApplication) -> None:
        entry = _entry("2026-11-30T10:00:00", ia_plan_pct=CEILING,
                       bias_shift_v=0.4)
        entry["health"]["bias_servo"] = {"ug1": -6.9}
        entry["health"]["raw"]["ia_plan_ma"] = 63.0
        table = _table([entry])
        tip = table.item(0, COL_DBIAS).toolTip()
        assert t("health.Dbias_tooltip_plan", ia="63.0",
                 pct=f"{AT_THE_CEILING_MARK}{CEILING:.0f}") in tip

    def test_the_percent_columns_are_those_of_the_percentages(self) -> None:
        keys = [HISTORY_COLUMNS[col].label_key for col in COL_PERCENTS]
        assert keys == ["health.Pct_Ia", "health.Pct_S", "health.Pct_R",
                        "health.Pct_K"]


class TestTheResultPanel:

    def test_the_percentages_on_the_ceiling_are_marked(
            self, qapp: QApplication) -> None:
        tab = make_health_tab(tube_type="EL84")
        try:
            tab.result.show_test(_entry("2026-11-30T10:00:00",
                                      s_pct=CEILING))
            text = tab.result.pct.text()
            assert (f"{t('health.Pct_S')}: {AT_THE_CEILING_MARK}"
                    f"{CEILING:.0f}%") in text
            assert f"{t('health.Pct_Ia')}: {BELOW:.0f}%" in text
        finally:
            tab.close()

    def test_the_current_at_the_plan_bias_too(
            self, qapp: QApplication) -> None:
        entry = _entry("2026-11-30T10:00:00", ia_plan_pct=CEILING,
                       bias_shift_v=0.4)
        entry["health"]["bias_servo"] = {"status": BIAS_SERVO_OK,
                                         "ug1": -6.9}
        tab = make_health_tab(tube_type="EL84")
        try:
            tab.result.show_test(entry)
            assert t("health.Result_bias_plan",
                     pct=f"{AT_THE_CEILING_MARK}{CEILING:.0f}") in (
                tab.result.bias.text())
        finally:
            tab.close()
