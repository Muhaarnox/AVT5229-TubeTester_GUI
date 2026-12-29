"""Two reports that said more than was true.

The summary of a scan listed every curve that ran up to the dissipation
limit as one that "did not complete" — for a triode that is every curve
of a scan whose range is meant to reach the limit, each with a screen
voltage of zero it does not have. Such a curve is a regular outcome and
is counted in one line; the curves named one by one are those that came
out short for another reason.

Compare paired tubes of different types whenever their curves agreed
over the range they shared, and a file loaded a second time added a
second row for the same measurement.
"""

from __future__ import annotations

import math
from dataclasses import fields
from pathlib import Path
from typing import Dict, List
from unittest.mock import MagicMock

import pytest

from PySide6.QtWidgets import QApplication, QMainWindow, QMessageBox

import app.compare_tab as compare_tab
from app import compare_files
import lm19.scan.events as events
from app.compare_tab import CompareTab
from app.main_window import MainWindow
from app.main_window_scan import MainWindowScan, _ScanRunContext
from app.scan_words import over_limit_order
from app.srk_widget import limit_name
from i18n_setup import t
from lm19.calibration import CalibrationData
from lm19.io_utils import write_json
from lm19.scan.approach import ceilings
from lm19.scan.events import (
    CURVE_STATUS_ABORTED,
    CURVE_STATUS_COMPLETED,
    CURVE_STATUS_PA_FIRST,
    CURVE_STATUS_PA_PARTIAL,
    COUNT_READ_AGAIN,
)
from lm19.scan.forecast import (
    CROSSES_IA,
    CROSSES_IG2,
    CROSSES_PA,
    CROSSES_PG2,
    Limits,
)
from lm19.tube_matching import (
    build_curve_distance_matrix,
    build_curve_distance_row,
    match_curves,
)
from lm19.plot_look import LABEL_DETAIL_NAMED

pytestmark = [pytest.mark.smoke_ui]

POINTS_TOTAL = 120
DURATION_S = 75.0
DURATION_TEXT = "1:15"
ONE_TYPE, OTHER_TYPE = "EL84", "6P14P"
UG1_LEVELS_V = (-9.0, -7.0, -5.0, -3.0)
UA_STEPS_V = tuple(25.0 * k for k in range(1, 13))


@pytest.fixture
def said(qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> List[str]:
    """The texts of the information boxes shown."""
    texts: List[str] = []
    monkeypatch.setattr(
        QMessageBox, "information",
        staticmethod(lambda _parent, _title, text: texts.append(text)))
    return texts


class _Host(MainWindowScan, QMainWindow):
    """The scan part of the main window on its own."""


def _curve(status: str, ug1: float, points: int = 10,
           ug2: float = 250.0) -> Dict:
    return {"ug1": ug1, "ug2": ug2, "points": points, "status": status}


def _summary(*curves: Dict) -> Dict:
    return {"curves": list(curves), "total_points": POINTS_TOTAL,
            "duration_s": DURATION_S}


def _short() -> str:
    return t("msg.Scan_summary_short", count=POINTS_TOTAL,
             duration=DURATION_TEXT)


def _all_statuses() -> List[str]:
    return sorted(value for name, value in vars(events).items()
                  if name.startswith("CURVE_STATUS_"))


# A regular outcome: the curve was taken, to its end or up to the
# dissipation limit.
REGULAR = (CURVE_STATUS_COMPLETED, CURVE_STATUS_PA_PARTIAL)


class TestTheSummaryOfAScan:

    def test_there_are_other_outcomes_than_the_regular_two(self) -> None:
        assert set(REGULAR) < set(_all_statuses())
        assert len(_all_statuses()) >= 8

    def test_a_scan_stopped_by_the_pa_limit_alone_has_no_issues(
            self, said: List[str]) -> None:
        _Host()._show_scan_summary_dialog(_summary(
            _curve(CURVE_STATUS_COMPLETED, -9.0),
            _curve(CURVE_STATUS_PA_PARTIAL, -7.0),
            _curve(CURVE_STATUS_PA_PARTIAL, -5.0),
            _curve(CURVE_STATUS_PA_PARTIAL, -3.0)))
        assert said == [_short() + "\n\n" + t("msg.Scan_summary_pa_limit",
                                               count=3)]

    def test_a_scan_that_never_reached_the_limit_says_nothing_of_it(
            self, said: List[str]) -> None:
        _Host()._show_scan_summary_dialog(_summary(
            _curve(CURVE_STATUS_COMPLETED, -9.0),
            _curve(CURVE_STATUS_COMPLETED, -7.0)))
        assert said == [_short()]

    @pytest.mark.parametrize(
        "status", [s for s in _all_statuses() if s not in REGULAR])
    def test_any_other_outcome_is_named_curve_by_curve(
            self, said: List[str], status: str) -> None:
        _Host()._show_scan_summary_dialog(_summary(
            _curve(CURVE_STATUS_PA_PARTIAL, -9.0),
            _curve(status, -7.0, points=4),
            _curve(CURVE_STATUS_PA_PARTIAL, -5.0)))
        header = t("msg.Scan_summary_issues", count=POINTS_TOTAL,
                   duration=DURATION_TEXT)
        line = t("msg.Scan_curve_line", ug1="-7.0", ug2="250", points=4,
                 reason=t(f"msg.Scan_status_{status}"))
        assert said == ["\n".join([header, line]) + "\n\n"
                        + t("msg.Scan_summary_pa_limit", count=2)]

    def test_a_run_without_screen_levels_names_curves_by_ug1_alone(
            self, said: List[str]) -> None:
        summary = _summary(_curve(CURVE_STATUS_PA_FIRST, -3.0, points=1,
                                  ug2=0.0),
                           _curve(CURVE_STATUS_ABORTED, -1.0, points=0,
                                  ug2=0.0))
        _Host()._show_scan_summary_dialog(summary, screen_levels=False)
        (text,) = said
        assert "Ug2" not in text
        for ug1, points, status in (("-3.0", 1, CURVE_STATUS_PA_FIRST),
                                    ("-1.0", 0, CURVE_STATUS_ABORTED)):
            assert t("msg.Scan_curve_line_no_screen", ug1=ug1, points=points,
                     reason=t(f"msg.Scan_status_{status}")) in text

    def test_a_run_with_screen_levels_names_them(
            self, said: List[str]) -> None:
        _Host()._show_scan_summary_dialog(
            _summary(_curve(CURVE_STATUS_PA_FIRST, -3.0, ug2=200.0)),
            screen_levels=True)
        assert "Ug2=200" in said[0]

    def test_the_warnings_of_the_run_follow_the_pa_line(
            self, said: List[str]) -> None:
        summary = _summary(_curve(CURVE_STATUS_PA_PARTIAL, -3.0))
        summary[COUNT_READ_AGAIN] = 5
        _Host()._show_scan_summary_dialog(summary)
        pa_line = t("msg.Scan_summary_pa_limit", count=1)
        warning = t("msg.Scan_summary_outlier_rereads", count=5)
        assert said == [_short() + "\n\n" + pa_line + "\n\n" + warning]


def _over(readings: int, saved: int, worst_share: float) -> Dict:
    return {"readings": readings, "saved": saved, "worst_share": worst_share}


def _over_line(limit: str, readings: int, saved: int, pct: str) -> str:
    return t("msg.Scan_summary_over_limit", limit=limit, count=readings,
             saved=saved, pct=pct)


class TestTheSummarySaysWhatWasReadOverALimit:
    """A curve "stopped at the limit" says nothing of a reading that went
    over it. Each limit that was read over has a line of its own: how
    many readings, how many of them among the saved points, how far."""

    def test_a_run_that_read_nothing_over_a_limit_says_nothing_of_it(
            self, said: List[str]) -> None:
        summary = _summary(_curve(CURVE_STATUS_COMPLETED, -9.0))
        summary["over_limit"] = {}
        _Host()._show_scan_summary_dialog(summary)
        assert said == [_short()]

    def test_each_limit_read_over_has_its_line_with_its_own_numbers(
            self, said: List[str]) -> None:
        summary = _summary(_curve(CURVE_STATUS_PA_PARTIAL, -3.0))
        summary["over_limit"] = {CROSSES_PA: _over(3, 2, 1.468),
                                 CROSSES_PG2: _over(5, 1, 1.052)}
        _Host()._show_scan_summary_dialog(summary)
        pa_line = t("msg.Scan_summary_pa_limit", count=1)
        assert said == [
            _short() + "\n\n" + pa_line + "\n\n"
            + _over_line("Pg2", 5, 1, "105") + "\n"
            + _over_line("Pa", 3, 2, "147")]

    def test_the_screen_is_named_before_the_anode_and_the_instrument_last(
            self, said: List[str]) -> None:
        """Every limit a run can be held to, as the walk itself lists
        them: each gets its line, in the order of what has the least to
        spare."""
        every = Limits(**{f.name: 1.0 for f in fields(Limits)})
        limits = sorted(ceilings(every))
        assert len(limits) == len(fields(Limits))
        summary = _summary(_curve(CURVE_STATUS_COMPLETED, -9.0))
        summary["over_limit"] = {
            limit: _over(1 + n, n, 1.01 + n / 100.0)
            for n, limit in enumerate(limits)}
        _Host()._show_scan_summary_dialog(summary)
        order = [CROSSES_PG2, CROSSES_IG2, CROSSES_PA, CROSSES_IA]
        assert sorted(order) == limits
        expected = []
        for limit in order:
            n = limits.index(limit)
            expected.append(_over_line(limit_name(limit), 1 + n, n,
                                       str(101 + n)))
        assert said[0].split("\n\n")[1].split("\n") == expected
        assert len(set(expected)) == len(limits)

    def test_a_limit_the_order_does_not_know_is_still_told(
            self, said: List[str]) -> None:
        told = {"zz_unknown": _over(1, 0, 1.2),
                CROSSES_PA: _over(1, 1, 1.1)}
        assert over_limit_order(told) == [
            CROSSES_PA, "zz_unknown"]

class TestWhoSaysWhetherTheRunHadScreenLevels:

    @pytest.fixture
    def window(self, window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> MainWindow:
        monkeypatch.setattr("app.main_window_scan.save_with_recovery",
                            lambda *_a, **_k: Path("there.json"))
        return window

    @pytest.mark.parametrize("is_triode, ug2_track, expected", [
        (True, False, False),      # a triode: no screen
        (False, True, False),      # the screen follows the anode
        (False, False, True),      # a screen swept in levels
    ])
    def test_the_run_does_not_the_controls(
            self, window: MainWindow, is_triode: bool, ug2_track: bool,
            expected: bool) -> None:
        window._scan_run_ctx = _ScanRunContext(
            is_triode=is_triode, ug2_track=ug2_track, ug2_offset=0.0, calibration=CalibrationData())
        # the controls, armed for another kind of run meanwhile
        window.ug2_track_radio.setChecked(not ug2_track)
        summary = _summary(_curve(CURVE_STATUS_PA_PARTIAL, -3.0))
        window._scan_summary = summary
        window._show_scan_summary_dialog = MagicMock()
        tube = window.lamp_combo.currentText()
        window._save_and_display_measurement(
            {"tube_type": tube, "lamp_id": "x", "timestamp": "t",
             "points": []}, [])
        window._show_scan_summary_dialog.assert_called_once_with(
            summary, screen_levels=expected, saved=True)
        assert window._scan_summary is None


def _points(scale: float = 1.0) -> List[Dict]:
    return [{"ua": ua, "ug1": ug1, "ug2": 250.0,
             "ia": scale * (0.08 * ua + 2.5 * (ug1 + 10.0))}
            for ug1 in UG1_LEVELS_V for ua in UA_STEPS_V]


def _entry(lamp_id: str, tube: str, scale: float = 1.0,
           **extra: object) -> Dict:
    entry: Dict = {"lamp_id": lamp_id, "lamp_type": tube,
                   "name": lamp_id, "timestamp": "", "data": {},
                   "points": _points(scale)}
    entry.update(extra)
    return entry


class TestTubesOfDifferentTypesAreNotAPair:

    def _both(self, entries: List[Dict]) -> List[float]:
        """Distance of the first two entries by the matrix and by its
        row twin."""
        matrix, _info = build_curve_distance_matrix(entries)
        row, _info = build_curve_distance_row(entries, anchor_idx=0)
        return [matrix[0][1], matrix[1][0], row[1]]

    def test_alike_curves_of_one_type_are_a_pair(self) -> None:
        distances = self._both([_entry("a", ONE_TYPE), _entry("b", ONE_TYPE)])
        assert distances == pytest.approx([0.0, 0.0, 0.0])

    def test_the_same_curves_of_another_type_are_not(self) -> None:
        distances = self._both([_entry("a", ONE_TYPE),
                                _entry("b", OTHER_TYPE)])
        assert all(math.isinf(d) for d in distances)

    def test_such_a_pair_is_recorded_as_never_compared(self) -> None:
        entries = [_entry("a", ONE_TYPE), _entry("b", OTHER_TYPE)]
        for info in (build_curve_distance_matrix(entries)[1],
                     build_curve_distance_row(entries, anchor_idx=0)[1]):
            assert info[(0, 1)].n_points == 0
            assert info[(0, 1)].low_overlap is False

    def test_a_tube_of_unknown_type_may_pair_with_any(self) -> None:
        unknown = _entry("b", "placeholder label", type_unknown=True)
        for known in (ONE_TYPE, OTHER_TYPE):
            distances = self._both([_entry("a", known), unknown])
            assert distances == pytest.approx([0.0, 0.0, 0.0])

    def test_an_entry_that_names_no_type_may_pair_with_any(self) -> None:
        bare = _entry("b", ONE_TYPE)
        del bare["lamp_type"]
        distances = self._both([_entry("a", OTHER_TYPE), bare])
        assert distances == pytest.approx([0.0, 0.0, 0.0])

    def test_groups_are_formed_inside_a_type(self) -> None:
        """Across the types the curves are identical, inside a type a
        few per cent apart: by the curves alone the pairs would cross."""
        entries = [_entry("a1", ONE_TYPE, 1.00), _entry("b1", OTHER_TYPE, 1.00),
                   _entry("a2", ONE_TYPE, 1.04), _entry("b2", OTHER_TYPE, 1.04)]
        result = match_curves(entries, [e["lamp_id"] for e in entries])
        pairs = sorted(sorted(r.lamp_id for r in group.records)
                       for group in result.groups)
        assert pairs == [["a1", "a2"], ["b1", "b2"]]
        assert result.unmatched == []

    def test_a_lone_tube_of_its_type_stays_unmatched(self) -> None:
        entries = [_entry("a1", ONE_TYPE), _entry("a2", ONE_TYPE, 1.02),
                   _entry("b1", OTHER_TYPE)]
        result = match_curves(entries, [e["lamp_id"] for e in entries])
        assert [entries[i]["lamp_id"] for i in result.unmatched] == ["b1"]


class TestCompareSaysThatTypesAreKeptApart:

    @pytest.fixture
    def tab(self, qapp: QApplication) -> CompareTab:
        tab = CompareTab()
        yield tab
        tab.close()

    def _matched(self, tab: CompareTab, entries: List[Dict]) -> str:
        for entry in entries:
            tab.add_entry(entry)
        tab.rows.render()
        tab.matching.run(source="all")
        assert tab.matching.result is not None
        return tab.matching.summary_text.toPlainText()

    def test_two_types_among_the_compared_are_named(
            self, tab: CompareTab) -> None:
        text = self._matched(tab, [
            _entry("a1", ONE_TYPE), _entry("a2", ONE_TYPE, 1.02),
            _entry("b1", OTHER_TYPE), _entry("b2", OTHER_TYPE, 1.02)])
        assert t("compare.match_Types_apart", count=2) in text

    def test_one_type_needs_no_note(self, tab: CompareTab) -> None:
        text = self._matched(tab, [
            _entry("a1", ONE_TYPE), _entry("a2", ONE_TYPE, 1.02)])
        assert t("compare.match_Types_apart", count=1) not in text
        assert t("compare.match_Types_apart", count=2) not in text

    def test_an_unknown_type_is_not_counted_as_one(
            self, tab: CompareTab) -> None:
        text = self._matched(tab, [
            _entry("a1", ONE_TYPE),
            _entry("x", "placeholder label", 1.02, type_unknown=True)])
        assert t("compare.match_Types_apart", count=2) not in text


class TestAFileLoadedAgainReplacesItsRows:

    @pytest.fixture
    def tab(self, qapp: QApplication,
            monkeypatch: pytest.MonkeyPatch) -> CompareTab:
        monkeypatch.setattr(compare_tab.QMessageBox, "warning",
                            lambda *_a, **_k: None)
        tab = CompareTab()
        yield tab
        tab.close()

    def _measurement(self, lamp_id: str, scale: float = 1.0,
                     tube: str = ONE_TYPE) -> Dict:
        return {"tube_type": tube, "lamp_id": lamp_id, "name": lamp_id,
                "timestamp": "2026-01-01T00:00:00", "points": _points(scale)}

    def _load(self, tab: CompareTab, monkeypatch: pytest.MonkeyPatch,
              path: Path) -> None:
        monkeypatch.setattr(compare_files.QFileDialog, "getOpenFileName",
                            lambda *_a, **_k: (str(path), ""))
        tab.files.load_a_file()

    def _ids(self, tab: CompareTab) -> List[str]:
        return [entry["lamp_id"] for entry in tab.rows.entries]

    def test_the_second_load_adds_no_row(
            self, tab: CompareTab, tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch) -> None:
        write_json(tmp_path / "a.json", self._measurement("a"))
        self._load(tab, monkeypatch, tmp_path / "a.json")
        self._load(tab, monkeypatch, tmp_path / "a.json")
        assert self._ids(tab) == ["a"]
        assert tab.table.rowCount() == 1

    def test_the_row_keeps_its_place_and_takes_the_new_content(
            self, tab: CompareTab, tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch) -> None:
        for name in ("a", "b", "c"):
            write_json(tmp_path / f"{name}.json", self._measurement(name))
            self._load(tab, monkeypatch, tmp_path / f"{name}.json")
        write_json(tmp_path / "b.json", self._measurement("b again", 2.0))
        self._load(tab, monkeypatch, tmp_path / "b.json")
        assert self._ids(tab) == ["a", "b again", "c"]
        assert tab.rows.entries[1]["points"] == _points(2.0)

    def test_two_files_are_two_rows(
            self, tab: CompareTab, tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch) -> None:
        write_json(tmp_path / "a.json", self._measurement("same id"))
        write_json(tmp_path / "b.json", self._measurement("same id"))
        self._load(tab, monkeypatch, tmp_path / "a.json")
        self._load(tab, monkeypatch, tmp_path / "b.json")
        assert self._ids(tab) == ["same id", "same id"]

    def test_a_measurement_the_file_no_longer_holds_leaves(
            self, tab: CompareTab, tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch) -> None:
        write_json(tmp_path / "set.json", [
            self._measurement("first"), self._measurement("second")])
        write_json(tmp_path / "other.json", self._measurement("other"))
        self._load(tab, monkeypatch, tmp_path / "set.json")
        self._load(tab, monkeypatch, tmp_path / "other.json")
        write_json(tmp_path / "set.json", [self._measurement("only")])
        self._load(tab, monkeypatch, tmp_path / "set.json")
        assert self._ids(tab) == ["only", "other"]

    def test_a_folder_loaded_again_adds_no_rows(
            self, tab: CompareTab, tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch) -> None:
        write_json(tmp_path / "a.json", self._measurement("a"))
        write_json(tmp_path / "b.json", self._measurement("b"))
        monkeypatch.setattr(compare_files.QFileDialog, "getExistingDirectory",
                            lambda *_a, **_k: str(tmp_path))
        tab.files.load_a_folder()
        tab.files.load_a_folder()
        assert sorted(self._ids(tab)) == ["a", "b"]

    def test_entries_that_came_from_no_file_are_left_alone(
            self, tab: CompareTab, tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch) -> None:
        tab.add_entry(_entry("from a scan", ONE_TYPE))
        write_json(tmp_path / "a.json", self._measurement("a"))
        self._load(tab, monkeypatch, tmp_path / "a.json")
        self._load(tab, monkeypatch, tmp_path / "a.json")
        assert self._ids(tab) == ["from a scan", "a"]

    def test_a_file_says_whether_it_names_its_tube_type(
            self, tab: CompareTab, tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch) -> None:
        write_json(tmp_path / "named.json", self._measurement(LABEL_DETAIL_NAMED))
        nameless = self._measurement("nameless")
        del nameless["tube_type"]
        write_json(tmp_path / "nameless.json", nameless)
        self._load(tab, monkeypatch, tmp_path / "named.json")
        self._load(tab, monkeypatch, tmp_path / "nameless.json")
        assert [entry["type_unknown"] for entry in tab.rows.entries] == [
            False, True]
