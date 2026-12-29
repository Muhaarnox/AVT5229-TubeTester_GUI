"""By how much the current of a tube went within a test, and who says so.

The operating point of a test is read first and last. The two readings far
apart say that the figures between them are of no settled tube; they say
nothing of its wear. The numbers are those of the tubes of the bench: an EL84
that fell by 4.7 %, one that did not change.
"""
from __future__ import annotations

import dataclasses
from html import unescape
from typing import Any, Dict, List, Optional

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QTableWidget

from app.health_columns import HISTORY_COLUMNS, HistoryColumn, history_header_tooltips
from app.health_history import (
    cell_notes, drift_text, extract_row_values, hold_cut_text, hold_drift_text, how_the_current_went,
    index_may_be_compared, over_pa_max_text, populate_history_table, rows_for_a_file,
)
from app.match_certificate import build_health_cert_fragments
from i18n_setup import t, translator_for
from lm19.app_config import AppConfig
from lm19.constants import TOPOLOGY_PENTODE
from lm19.health import HEALTH_VERDICT_STRONG
from lm19.health_events import (
    STEP_BIAS_SERVO, STEP_BIAS_SERVO_OP, STEP_EMISSION_100, STEP_EMISSION_80, STEP_OP, STEP_OP_END,
)
from lm19.health_hold import HOLD_KEY, HOLD_S_KEY, Drift, drift_of, gone_while_held
from lm19.health_refs import REFERENCE_KIND_DATASHEET, load_personal_baseline
from lm19.label_formats import NO_VALUE, WARNING_MARK, warned
from lm19.scan.exceptions import PROTECTION_OF_THE_ANODE, PROTECTION_OF_THE_SCREEN
from lm19.tube_matching import match_tubes
from tests._health_rig import health_lamp, make_health_tab

CFG = AppConfig()
S_MA_V = 11.0
FELL = (46.56, 44.37)               # mA: -4.7 %
STOOD = (47.40, 47.35)


def _point(step: str, ia: Optional[float], **other: Any) -> Dict:
    return {"step": step, "ua": 250.0, "ug1": -7.32, "ug2": 250.0, "ia": ia, "ig2": 5.0, "ia_range": 1, **other}


def _record(*points: Dict, held: Optional[Dict] = None, **conditions: Any) -> Dict:
    first = points[0]["ia"] if points else None
    return {
        "timestamp": "2026-12-27T17:10:07", "lamp_id": "L1", "name": "run", "tube_type": "EL84",
        "health": {"index": 96.0, "verdict": HEALTH_VERDICT_STRONG, "reference_kind": REFERENCE_KIND_DATASHEET,
                   "off_reference_point": [], "compared_current": None, "carried": None, "metrics": {"ia_pct": 97.0, "s_pct": 98.0},
                   "raw": {"ia_op": first}, HOLD_KEY: held},
        "conditions": {"an": 1, "ua": 250.0, "ug1": -7.3, "ug2": 250.0, "ug2_mode": TOPOLOGY_PENTODE,
                       "bias_servo": False, HOLD_S_KEY: held["asked_s"] if held else 0.0, **conditions},
        "srk": {"s": S_MA_V, "r": 38.0, "k": 418.0},
        "measurement_points": list(points),
    }


def _held(*course: float) -> Dict:
    """What a record keeps of a whole hold: its current, a figure for every ten
    seconds."""
    return {"asked_s": 180.0, "held_s": 180.4, "cut": None,
            "ia_ma": [[10.0 * part, ma] for part, ma in enumerate(course)]}


def _gone(readings: tuple, last_step: str = STEP_EMISSION_100, **more: Any) -> Dict:
    return _record(_point(STEP_OP, readings[0]), _point("srk_s1", 41.0, ug1=-7.8), _point(last_step, readings[1]), **more)


class TestTheDriftOfARecord:

    @pytest.mark.parametrize("last_step", [STEP_EMISSION_100, STEP_OP_END])
    @pytest.mark.parametrize("readings, pct", [(FELL, -4.704), (STOOD, -0.105), ((40.0, 41.2), 3.0)])
    def test_from_the_first_reading_of_the_point_to_the_last(self, last_step: str, readings: tuple, pct: float) -> None:
        assert drift_of(_gone(readings, last_step)).pct == pytest.approx(pct, abs=0.01)

    def test_the_lowered_heater_is_no_reading_of_it(self) -> None:
        record = _gone(STOOD)
        record["measurement_points"].append(_point(STEP_EMISSION_80, 30.0))
        assert drift_of(record).pct == pytest.approx(-0.105, abs=0.01)

    def test_a_tube_led_by_the_servo_is_judged_where_it_was_led_to(self) -> None:
        """From the reading of the plan to that of another bias is no drift."""
        record = _record(_point(STEP_OP, 40.0), _point(STEP_BIAS_SERVO, 45.0, ug1=-6.9),
                         _point(STEP_BIAS_SERVO_OP, 48.0, ug1=-6.6), _point(STEP_EMISSION_100, 47.0, ug1=-6.6),
                         bias_servo=True)
        assert drift_of(record) == Drift(48.0, 47.0)

    def test_a_grid_that_came_back_a_hundredth_off_is_no_drift(self) -> None:
        record = _record(_point(STEP_OP, 47.40), _point(STEP_EMISSION_100, 47.29, ug1=-7.33))
        assert drift_of(record).pct == pytest.approx(0.0, abs=0.02)

    @pytest.mark.parametrize("stood, stands, readings, s, pct", [
        # an EL84 and an ECC82 of the bench: after the servo the grid comes back a few hundredths lower
        (-6.48, -6.55, (47.5, 47.4), 11.76, 1.5), (-6.338, -6.408, (10.46, 12.08), 2.08, 16.9)])
    def test_after_the_servo_the_grid_comes_back_lower_and_s_allows_for_it(
            self, stood: float, stands: float, readings: tuple, s: float, pct: float) -> None:
        record = _record(_point(STEP_OP, 40.0), _point(STEP_BIAS_SERVO_OP, readings[0], ug1=stood),
                         _point(STEP_EMISSION_100, readings[1], ug1=stands), bias_servo=True)
        record["srk"]["s"] = s
        assert drift_of(record).pct == pytest.approx(pct, abs=0.1)

    @pytest.mark.parametrize("heater, whole, by_voltage", [
        ({"uh": 5.4, "ih": 0.70}, {"uh": 6.3, "ih": 0.76}, True), ({"uh": 6.1, "ih": 0.27}, {"uh": 7.0, "ih": 0.30}, False)])
    def test_a_test_begun_on_a_low_heater_has_none(self, heater: Dict, whole: Dict, by_voltage: bool) -> None:
        """Its emission step gives the tube its whole heater: 7 % more, and
        "the tube had not settled" of one that had."""
        told = {"uh": 6.3, "ih": 0.0} if by_voltage else {"uh": 0.0, "ih": 0.3}
        cold = _record(_point(STEP_OP, 40.0, **heater), _point(STEP_EMISSION_100, 42.8, **whole), **told)
        assert drift_of(cold) is None
        warm = _record(_point(STEP_OP, 40.0, **whole), _point(STEP_EMISSION_100, 42.8, **whole), **told)
        assert drift_of(warm).pct == pytest.approx(7.0)

    @pytest.mark.parametrize("record", [
        {}, _record(), _record(_point(STEP_OP, 47.4)), _record(_point(STEP_EMISSION_100, 47.4)),
        # ... at another bias, another anode, on another range of the tester
        _record(_point(STEP_OP, 47.4), _point(STEP_EMISSION_100, 40.0, ug1=-7.9)),
        _record(_point(STEP_OP, 47.4), _point(STEP_EMISSION_100, 47.0, ua=240.0)),
        _record(_point(STEP_OP, 47.4), _point(STEP_EMISSION_100, 45.0, ug2=247.0)),
        _record(_point(STEP_OP, 16.2), _point(STEP_EMISSION_100, 15.6, ia_range=0)),
        # ... with nothing read, or a file somebody has written in
        _record(_point(STEP_OP, 0.0), _point(STEP_EMISSION_100, 47.0)),
        _record(_point(STEP_OP, 47.4), _point(STEP_EMISSION_100, None)),
        _record(_point(STEP_OP, 47.4), {"step": STEP_EMISSION_100, "ia": 47.0}),
        {"measurement_points": None},
    ])
    def test_there_is_none(self, record: Dict) -> None:
        assert drift_of(record) is None and how_the_current_went(record) == ""

    def test_a_test_without_a_slope_has_one_all_the_same(self) -> None:
        record = _gone(FELL)
        record["srk"] = {"s": None}
        assert drift_of(record).pct == pytest.approx(-4.704, abs=0.01)


@pytest.fixture
def table(qapp: QApplication) -> QTableWidget:
    made = QTableWidget(0, len(HISTORY_COLUMNS))
    yield made
    made.deleteLater()


def _fill(table: QTableWidget, records: List[Dict], cfg: AppConfig = CFG) -> None:
    populate_history_table(table, records, None, reserve_tooltip="", lamps=(), cfg=cfg)


class TestTheColumn:

    @pytest.mark.parametrize("readings, shown", [
        (FELL, f"-4.7 {WARNING_MARK}"), ((40.0, 41.4), f"+3.5 {WARNING_MARK}"), (STOOD, "-0.1"), ((40.0, 40.4), "+1.0"),
        ((40.0, 40.01), "0.0"), ((40.0, 39.99), "0.0")])
    def test_it_shows_the_way_the_current_went(self, table: QTableWidget, readings: tuple, shown: str) -> None:
        _fill(table, [_gone(readings)])
        assert table.item(0, HistoryColumn.DRIFT).text() == shown

    def test_it_is_empty_where_the_point_was_read_once(self, table: QTableWidget) -> None:
        _fill(table, [_record(_point(STEP_OP, 47.4))])
        assert table.item(0, HistoryColumn.DRIFT).text() == NO_VALUE

    def test_it_sorts_by_the_figure(self, table: QTableWidget) -> None:
        _fill(table, [_gone(STOOD), _gone(FELL), _gone((40.0, 44.0))])
        table.sortByColumn(HistoryColumn.DRIFT, Qt.SortOrder.AscendingOrder)
        assert [table.item(row, HistoryColumn.DRIFT).text()[:4] for row in range(3)] == ["-4.7", "-0.1", "+10."]

    @pytest.mark.parametrize("mark, marked", [(4.0, True), (5.0, False)])
    def test_the_mark_goes_by_the_configuration(self, mark: float, marked: bool) -> None:
        cfg = dataclasses.replace(CFG, health_drift_mark_pct=mark)
        assert (HistoryColumn.DRIFT in cell_notes(_gone(FELL), None, cfg)) is marked
        assert bool(drift_text(_gone(FELL), cfg)) is marked

    def test_just_at_the_threshold_it_is_not_marked(self) -> None:
        record = _gone((50.0, 48.5))
        cfg = dataclasses.replace(CFG, health_drift_mark_pct=abs(drift_of(record).pct))
        assert drift_text(record, cfg) == ""

    def test_it_says_nothing_of_the_index(self) -> None:
        """The index of a tube that had not settled is of the same scale."""
        assert index_may_be_compared(_gone(FELL), (), CFG)
        assert HistoryColumn.INDEX not in cell_notes(_gone(FELL), None, CFG)

    def test_a_hold_that_was_cut_short_is_marked_with_its_power(self, table: QTableWidget) -> None:
        """Whatever the drift: how long the tube stood, nobody chose."""
        record = _gone(STOOD, held={
            "asked_s": 180.0, "held_s": 12.4, "ia_ma": [[0.0, 47.4]],
            "cut": {"kind": PROTECTION_OF_THE_SCREEN, "power_w": 2.35, "limit_w": 2.2, "rating_w": 2.0}})
        said = t("health.Hold_cut", seconds="12", what=t("common.Pg2"), power="2.35", limit="2.20", rating="2.00")
        _fill(table, [record])
        cell = table.item(0, HistoryColumn.DRIFT)
        assert cell.text() == f"-0.1 {WARNING_MARK}" and cell.toolTip().startswith(said)
        assert hold_cut_text(_gone(STOOD)) == "" and hold_cut_text({}) == ""

    def test_the_cell_tells_from_what_to_what(self, table: QTableWidget) -> None:
        held = {"asked_s": 180.0, "held_s": 180.4, "ia_ma": [[0.0, 49.1], [10.0, 48.2], [170.0, 46.6]]}
        _fill(table, [_gone(FELL, held=held), _gone(STOOD)])
        after_a_hold, at_once = (table.item(row, HistoryColumn.DRIFT).toolTip() for row in range(2))
        assert after_a_hold.split("\n") == [
            t("health.Drift_large", pct="-4.7"), t("health.Drift_held", seconds="180", was="49.1", now="46.6"),
            t("health.Drift_told", was="46.6", now="44.4")]
        assert at_once.split("\n") == [t("health.Drift_not_held"), t("health.Drift_told", was="47.4", now="47.4")]

    @pytest.mark.parametrize("course, pct, marked", [
        ((38.0, 44.0, 47.9), 26.1, True), ((54.0, 49.0, 48.1), -10.9, True),    # a tube waking up; a contact
        ((45.6, 47.0, 47.5), 4.2, False), ((43.6, 47.0, 47.9), 9.9, False),     # one that warms up
        ((47.5, 38.0, 47.4), -0.2, False), ((40.0,), 0.0, False)])              # come back; cut at once
    def test_a_current_that_went_far_during_the_hold_is_marked_too(
            self, table: QTableWidget, course: tuple, pct: float, marked: bool) -> None:
        """The readings of the test stand together: the figure of the cell says
        nothing of it."""
        record = _gone(STOOD, held=_held(*course))
        assert gone_while_held(record) == Drift(course[0], course[-1])
        assert gone_while_held(record).pct == pytest.approx(pct, abs=0.1)
        _fill(table, [record])
        cell, said = table.item(0, HistoryColumn.DRIFT), t("health.Hold_drift_large", pct=f"{pct:+.1f}")
        assert cell.text() == (f"-0.1 {WARNING_MARK}" if marked else "-0.1")
        assert (said in cell.toolTip().split("\n")) is marked
        assert cell.toolTip().endswith(how_the_current_went(record))

    def test_that_mark_goes_by_a_setting_of_its_own(self) -> None:
        record = _gone(STOOD, held=_held(45.6, 47.5))
        for pct, marked in ((4.0, True), (4.5, False)):
            cfg = dataclasses.replace(CFG, health_op_hold_drift_mark_pct=pct)
            assert bool(hold_drift_text(record, cfg)) is marked and drift_text(record, cfg) == ""
        # a test that was not held has nothing to be marked for
        assert gone_while_held(_gone(FELL)) is None and hold_drift_text(_gone(FELL), CFG) == ""
        assert gone_while_held({}) is None

    def test_a_file_gets_the_figure_and_what_the_mark_says(self, table: QTableWidget) -> None:
        _fill(table, [_gone(FELL)])
        _header, row = rows_for_a_file(table)
        assert row[HistoryColumn.DRIFT] == "-4.7"
        assert t("health.Drift_large", pct="-4.7") in row[-1]

    def test_the_header_quotes_the_thresholds_in_force(self) -> None:
        told = history_header_tooltips(dataclasses.replace(
            CFG, health_drift_mark_pct=4.5, health_op_hold_drift_mark_pct=12.5))[HistoryColumn.DRIFT]
        assert told == t("tip.Health_col_drift", mark="4.5", held="12.5") and "4.5" in told and "12.5" in told

    def test_it_stands_beside_the_current(self) -> None:
        assert HistoryColumn.DRIFT == HistoryColumn.IA + 1
        assert extract_row_values(_gone(FELL))[HistoryColumn.DRIFT] == pytest.approx(-4.704, abs=0.01)


class TestThePanelOfTheResult:

    @pytest.fixture
    def tab(self, qapp: QApplication) -> Any:
        built = make_health_tab(lamps=[health_lamp()], tube_type="EL84", lamp_id="L1")
        built.refresh_lamps()
        yield built
        built.close()

    def test_a_tube_that_had_not_settled_is_told_of(self, tab: Any) -> None:
        tab.result.show_test(_gone(FELL))
        line = f"{WARNING_MARK} {t('health.Drift_large', pct='-4.7')}"
        assert line in tab.result.off_point.text() and line in tab.result.off_point.toolTip()
        assert not tab.result.off_point.isHidden()
        tab.result._copy()
        assert line in QApplication.clipboard().text()

    def test_one_that_had_is_not(self, tab: Any) -> None:
        tab.result.show_test(_gone(STOOD))
        assert tab.result.off_point.text() == ""

    @pytest.mark.parametrize("over_the_anode", [True, False])
    def test_a_hold_cut_short_stands_next_to_the_power(self, tab: Any, over_the_anode: bool) -> None:
        """There is room for two lines: the power the tube ran at, and this one
        before all that is told of the comparison."""
        record = _gone((54.4, 51.9) if over_the_anode else FELL, held={
            "asked_s": 180.0, "held_s": 0.4, "ia_ma": [[0.0, 47.4]],
            "cut": {"kind": PROTECTION_OF_THE_ANODE, "power_w": 14.61, "limit_w": 14.4, "rating_w": 12.0}})
        tab.result.show_test(record)
        power = [over_pa_max_text(record, health_lamp())] if over_the_anode else []
        assert all(power) and tab.result.off_point.text().split("\n")[:len(power) + 1] == [*power, warned(
            t("health.Hold_cut", seconds="0", what=t("common.Pa"), power="14.61", limit="14.40", rating="12.00"))]

    @pytest.mark.parametrize("readings, becomes", [(STOOD, True), (FELL, False)])
    def test_a_test_to_be_repeated_is_no_baseline_by_itself(self, tab: Any, readings: tuple, becomes: bool) -> None:
        """Every later test of the lamp would be a share of it."""
        tab.references.take_the_test("EL84", "L1", _gone(readings), CFG)
        assert (load_personal_baseline("EL84", "L1", 1) is not None) is becomes

    def test_a_tube_that_woke_up_in_the_hold_is_told_of_and_may_stand_for_its_lamp(self, tab: Any) -> None:
        """Its figures are of a current that had settled."""
        woke = _gone(STOOD, held=_held(38.0, 47.9))
        tab.result.show_test(woke)
        line = f"{WARNING_MARK} {t('health.Hold_drift_large', pct='+26.1')}"
        assert line in tab.result.off_point.text().split("\n") and line in tab.result.off_point.toolTip()
        tab.references.take_the_test("EL84", "L1", woke, CFG)
        assert load_personal_baseline("EL84", "L1", 1) is not None

    def test_so_says_the_certificate_of_one_that_is_sold(self) -> None:
        shelf = [dict(_gone(readings, held=_held(*course)), lamp_id=lamp) for lamp, readings, course in (
            ("A", STOOD, (38.0, 47.4)), ("B", (46.6, 46.5), (45.0, 46.6)))]
        result = match_tubes(shelf)
        for locale in ("en", "ru"):
            tr = translator_for(locale)
            told = unescape("".join(build_health_cert_fragments(
                result.groups[0], tube_type="EL84", tr=tr, result=result, cfg=CFG)))
            assert told.count(tr("health.Hold_drift_large", pct="+24.7")) == 1
            assert told.count(tr("health.Hold_drift_large", pct="+3.6")) == 0

    def test_the_certificate_says_it_of_a_tube_that_is_sold(self) -> None:
        shelf = [dict(_gone(readings), lamp_id=lamp) for lamp, readings in (("A", FELL), ("B", (46.6, 46.5)))]
        result = match_tubes(shelf)
        for locale in ("en", "ru"):
            tr = translator_for(locale)
            told = unescape("".join(build_health_cert_fragments(
                result.groups[0], tube_type="EL84", tr=tr, result=result, cfg=CFG)))
            assert told.count(tr("health.Drift_large", pct="-4.7")) == 1

    def test_the_current_tells_its_way(self, tab: Any) -> None:
        tab.result.show_test(_gone(STOOD))
        assert t("health.Drift_told", was="47.4", now="47.4") in tab.result.ia_abs.toolTip()

    @pytest.mark.parametrize("of_the_reference, own, said", [
        (0.0, 180.0, True), (180.0, 0.0, True), (180.0, 180.0, False), (None, 180.0, False)])
    def test_a_reference_held_for_another_time_is_told_of(
            self, tab: Any, of_the_reference: Optional[float], own: float, said: bool) -> None:
        record = _gone(STOOD)
        record["health"]["reference_hold_s"] = of_the_reference
        record["conditions"][HOLD_S_KEY] = own
        tab.result.show_test(record)
        assert bool(tab.result.off_point.text()) is said
        if said:
            words = [t("health.Held_for", seconds="180") if held else t("health.Held_not")
                     for held in (of_the_reference, own)]
            assert t("health.Off_hold", ref=words[0], own=words[1]) in tab.result.off_point.text()

    @pytest.mark.parametrize("then, said", [(0.0, True), (180.0, False)])
    def test_so_is_a_test_before_it_that_was(self, qapp: QApplication, then: float, said: bool) -> None:
        now, before = _gone(STOOD), _gone(STOOD)
        now["conditions"][HOLD_S_KEY], before["conditions"][HOLD_S_KEY] = 180.0, then
        before["timestamp"] = "2026-12-20T10:00:00"
        # (without a card, which would find its own fault with these figures)
        built = make_health_tab()
        built.history.entries = [before, now]
        built.result.show_test(now)
        assert "+0" in built.result.delta.text()
        about_it = t("health.Delta_since_held", held="|").split("|")[0]
        assert (about_it in built.result.delta.toolTip()) is said
        assert (t("health.Delta_since_held", held=t("health.Held_not")) in built.result.delta.toolTip()) is said
        built.close()
