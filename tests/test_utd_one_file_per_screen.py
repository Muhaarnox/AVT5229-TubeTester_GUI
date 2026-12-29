"""A .utd file holds one tube at one screen voltage.

The format carries a single matrix and no screen voltage but the one in
the file name. A scan taken at several screen voltages was written into
one matrix — the levels overwrote each other cell by cell — and several
tubes "combined" in Compare did the same. The matrix was built on
rounded readings: the noise of one setpoint made a row or a column of
its own, and every missing cell was written as zero current, which the
import then took for a measurement.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pytest
from PySide6.QtWidgets import QDialog, QFileDialog, QMessageBox

import app.export_manager as export_manager
from app.compare_tab import CompareTab
from app.import_controller import ImportController
from app.plots_export import ExportOfThePlots
from i18n_setup import t
from lm19.constants import (
    MODEL_TYPE_KOREN,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
)
from lm19.label_formats import tracked_screen_text
from lm19.plotting.grids import RUN_MODE_KEY
from lm19.utracer_export import (
    format_utd,
    STAT_POINTS_LEFT_OUT,
    utd_filename,
    utd_files,
    utd_matrix_shape,
    UTD_OUTPUT,
)
from lm19.utracer_import import parse_utd, utd_to_lm19_points
from unittest.mock import MagicMock
from tests._plots import plot_manager
from tests._main_window import exports_of

FMT_OUTPUT, FMT_TRANSFER = UTD_OUTPUT, "transfer"
SCREENS = (150.0, 200.0, 250.0)
ANODES = (50.0, 100.0, 150.0, 200.0)
GRIDS = (-9.0, -6.0, -3.0)
# what the file resolves a current to
FILE_STEP_MA = 0.001


def _current(ua: float, ug1: float, ug2: float) -> float:
    """A current no two cells of the scan share."""
    return round(0.01 * ug2 + 0.02 * ua + 1.5 * (ug1 + 10.0), 3)


def _point(ua: float, ug1: float, ug2: float, **more: object) -> Dict:
    point = {"ua": ua, "ug1": ug1, "ug2": ug2, "ia": _current(ua, ug1, ug2),
             "ig2": round(0.1 * _current(ua, ug1, ug2), 3), "uh": 6.3,
             "ih": 0.76}
    point.update(more)
    return point


def _pentode_scan(screens: Tuple[float, ...] = SCREENS) -> List[Dict]:
    """Screen levels in the order a scan takes them, read with noise."""
    points = []
    for n, ug2 in enumerate(screens):
        for ug1 in GRIDS:
            for ua in ANODES:
                points.append(_point(ua, ug1, ug2 + 0.3 * (n % 2)))
    return points


def _triode_scan() -> List[Dict]:
    return [_point(ua, ug1, 0.0, ig2=0.0) for ug1 in GRIDS for ua in ANODES]


def _tracking_scan(offset: float = 0.0) -> List[Dict]:
    return [_point(ua, ug1, ua + offset) for ug1 in GRIDS for ua in ANODES]


def _read_back(text: str, tmp_path: Path, vs: float = 0.0,
               stats: Optional[Dict] = None) -> List[Dict]:
    path = tmp_path / "back.utd"
    path.write_text(text, encoding="utf-8")
    return utd_to_lm19_points(parse_utd(str(path)), vs=vs, stats=stats)


class TestTheFilesOfAnExport:

    def test_a_scan_of_several_screens_is_a_file_per_screen(self) -> None:
        files = utd_files(_pentode_scan())
        assert [round(item.screen_v) for item in files] == [150, 200, 250]
        assert [len(item.points) for item in files] == [12, 12, 12]
        for item in files:
            assert {round(p["ug2"]) for p in item.points} == {
                round(item.screen_v)}

    def test_readings_of_one_screen_level_are_one_file(self) -> None:
        points = [_point(ua, -3.0, 250.0 + noise)
                  for ua, noise in zip(ANODES, (0.0, 0.4, -0.3, 0.9))]
        assert len(utd_files(points)) == 1

    def test_a_triode_is_one_file_without_a_screen(self) -> None:
        files = utd_files(_triode_scan())
        assert [item.screen_v for item in files] == [None]
        assert len(files[0].points) == len(_triode_scan())

    def test_nor_has_it_a_column_of_a_screen_current(self) -> None:
        """The tester reads that channel all the same: some hundredths of a
        milliamp stood in every file of a triode, and it came back a pentode."""
        read = [dict(p, ug2=0.4, ig2=0.03) for p in _triode_scan()]
        (written,) = utd_files(read, TOPOLOGY_TRIODE)
        assert "Is (mA)" not in format_utd(written.points).split("\n")[0]
        assert read[0]["ig2"] == 0.03           # (what was read is left as it is)

    @pytest.mark.parametrize("offset", [0.0, -20.0])
    def test_a_screen_that_follows_the_anode_is_one_file(
        self, offset: float,
    ) -> None:
        files = utd_files(_tracking_scan(offset))
        assert [item.screen_v for item in files] == [None]

    def test_one_anode_voltage_does_not_make_the_screen_follow_it(
        self,
    ) -> None:
        points = [_point(250.0, ug1, 200.0) for ug1 in GRIDS]
        assert [item.screen_v for item in utd_files(points)] == [200.0]

    def test_what_the_run_recorded_comes_before_what_the_points_show(
        self,
    ) -> None:
        # a pentode scanned with the screen at the anode voltage of
        # every point reads like a screen tied to the anode
        as_pentode = [dict(p, **{RUN_MODE_KEY: TOPOLOGY_PENTODE})
                      for p in _tracking_scan()]
        assert len(utd_files(as_pentode)) == len(ANODES)
        tied = [dict(p, **{RUN_MODE_KEY: TOPOLOGY_TRIODE_CONNECTED})
                for p in _pentode_scan()]
        assert [item.screen_v for item in utd_files(tied)] == [None]

    def test_the_mode_kept_beside_the_points_comes_first_of_all(
        self,
    ) -> None:
        tied = [dict(p, **{RUN_MODE_KEY: TOPOLOGY_TRIODE_CONNECTED})
                for p in _pentode_scan()]
        assert len(utd_files(tied, TOPOLOGY_PENTODE)) == len(SCREENS)
        assert [item.screen_v for item in utd_files(
            _pentode_scan(), TOPOLOGY_TRIODE_CONNECTED)] == [None]
        # a series scanned as a triode has no screen, whatever the
        # channel of the absent screen reads
        assert [item.screen_v for item in utd_files(
            _pentode_scan(), TOPOLOGY_TRIODE)] == [None]

    def test_no_points_are_no_files(self) -> None:
        assert utd_files([]) == []

    def test_the_name_carries_the_screen_voltage(self) -> None:
        assert utd_filename("EL84", 249.6) == "EL84_250.utd"
        assert utd_filename("EL84", 150.4) == "EL84_150.utd"
        assert utd_filename("ECC81", None) == "ECC81.utd"

    def test_every_level_comes_back_as_it_was_measured(
        self, tmp_path,
    ) -> None:
        scan = _pentode_scan()
        back: List[Dict] = []
        for item in utd_files(scan):
            back += _read_back(format_utd(item.points, fmt=FMT_OUTPUT),
                               tmp_path, vs=round(item.screen_v))
        assert len(back) == len(scan)
        read = {(p["ua"], p["ug1"], p["ug2"]): p for p in back}
        for point in scan:
            twin = read[(point["ua"], point["ug1"], round(point["ug2"]))]
            assert twin["ia"] == pytest.approx(point["ia"], abs=FILE_STEP_MA)
            assert twin["ig2"] == pytest.approx(
                point["ig2"], abs=FILE_STEP_MA)


class TestTheMatrixStandsOnTheLevelsOfTheScan:

    @staticmethod
    def _noisy_scan() -> List[Dict]:
        """Every setpoint read with its own noise, as a scan reads it."""
        points = []
        for row, ug1 in enumerate(GRIDS):
            for col, ua in enumerate(ANODES):
                points.append(_point(
                    ua + 0.1 * ((row + col) % 4),
                    ug1 + 0.004 * ((row * 3 + col) % 5),
                    0.0, ig2=0.0))
        return points

    def test_the_noise_of_a_reading_makes_no_rows_or_columns(self) -> None:
        assert utd_matrix_shape(self._noisy_scan()) == (
            len(ANODES), len(GRIDS))

    @pytest.mark.parametrize("fmt", [FMT_OUTPUT, FMT_TRANSFER])
    def test_a_full_scan_has_no_empty_cells(self, fmt: str) -> None:
        stats: Dict[str, int] = {}
        format_utd(self._noisy_scan(), fmt=fmt, stats=stats)
        assert stats["utd_matrix_holes"] == 0
        assert stats["utd_matrix_cells"] == len(ANODES) * len(GRIDS)

    @pytest.mark.parametrize("low", [(0.0, 0.0, 1.0), (0.0, 0.7, 1.4)], ids=["a volt", "by a volt and more"])
    def test_a_setting_read_low_is_one_row(self, tmp_path, low: Tuple[float, ...]) -> None:
        """A tester reads the same 240 V as 239 on one curve and as 240 on the
        next. Told apart, neither was a voltage the curves had in common: whole
        settings of the scan were not in the file, and zeros stood in the middle
        of the curves."""
        scan = [_point(ua - low[(row + col) % 3], ug1, 0.0, ia=_current(ua, ug1, 0.0), ig2=0.0)
                for row, ug1 in enumerate(GRIDS) for col, ua in enumerate(range(10, 310, 10))]
        stats: Dict[str, int] = {}
        back = _read_back(format_utd(scan, fmt=FMT_OUTPUT, stats=stats), tmp_path)
        assert stats == {"utd_matrix_holes": 0, "utd_matrix_cells": len(scan), STAT_POINTS_LEFT_OUT: 0}
        assert sorted(p["ia"] for p in back) == pytest.approx(sorted(p["ia"] for p in scan), abs=FILE_STEP_MA)

    def test_two_setpoints_a_volt_apart_stay_two(self) -> None:
        points = [_point(ua, -3.0, 0.0, ig2=0.0)
                  for ua in (100.0, 101.0, 102.0)]
        assert utd_matrix_shape(points) == (3, 1)

    def test_two_readings_of_one_cell_are_written_as_their_mean(
        self, tmp_path,
    ) -> None:
        points = [_point(100.0, -3.0, 0.0, ia=4.0, ig2=0.0),
                  _point(100.2, -3.0, 0.0, ia=6.0, ig2=0.0)]
        back = _read_back(format_utd(points, fmt=FMT_OUTPUT), tmp_path)
        assert [p["ia"] for p in back] == [5.0]

    def test_a_curve_cut_short_leaves_counted_cells(self) -> None:
        scan = [p for p in _triode_scan()
                if not (p["ug1"] == GRIDS[-1] and p["ua"] > ANODES[1])]
        stats: Dict[str, int] = {}
        format_utd(scan, fmt=FMT_OUTPUT, stats=stats)
        assert stats["utd_matrix_holes"] == 2
        assert stats["utd_matrix_cells"] == 12


class TestACellWithoutAReadingIsNotImported:

    @staticmethod
    def _cut_scan() -> List[Dict]:
        """The hottest curve stops after its second point."""
        return [p for p in _triode_scan()
                if not (p["ug1"] == GRIDS[-1] and p["ua"] > ANODES[1])]

    @pytest.mark.parametrize("fmt", [FMT_OUTPUT, FMT_TRANSFER])
    def test_the_cut_curve_comes_back_as_it_was_measured(
        self, tmp_path, fmt: str,
    ) -> None:
        scan = self._cut_scan()
        stats: Dict[str, int] = {}
        back = _read_back(format_utd(scan, fmt=fmt), tmp_path, stats=stats)
        assert stats["cells_without_reading"] == 2
        assert sorted((p["ua"], p["ug1"]) for p in back) == sorted(
            (p["ua"], p["ug1"]) for p in scan)

    def test_a_zero_below_the_readings_is_a_reading(self, tmp_path) -> None:
        points = [_point(ua, -9.0, 0.0, ia=ia, ig2=0.0)
                  for ua, ia in zip(ANODES, (0.0, 0.0, 0.4, 1.1))]
        stats: Dict[str, int] = {}
        back = _read_back(format_utd(points, fmt=FMT_OUTPUT), tmp_path,
                          stats=stats)
        assert stats["cells_without_reading"] == 0
        assert [p["ia"] for p in back] == [0.0, 0.0, 0.4, 1.1]

    def test_a_tube_cut_off_is_a_curve_of_zeros(self, tmp_path) -> None:
        points = ([_point(ua, -30.0, 0.0, ia=0.0, ig2=0.0) for ua in ANODES]
                  + [_point(ua, -3.0, 0.0, ig2=0.0) for ua in ANODES])
        stats: Dict[str, int] = {}
        back = _read_back(format_utd(points, fmt=FMT_OUTPUT), tmp_path,
                          stats=stats)
        assert stats["cells_without_reading"] == 0
        assert len(back) == 2 * len(ANODES)

    def test_a_zero_after_a_current_at_the_resolution_is_a_reading(
        self, tmp_path,
    ) -> None:
        # the last digits of the file flicker around zero near cut-off
        points = [_point(ua, -20.0, 0.0, ia=ia, ig2=0.0)
                  for ua, ia in zip(ANODES, (0.002, 0.0, 0.009, 0.0))]
        stats: Dict[str, int] = {}
        back = _read_back(format_utd(points, fmt=FMT_OUTPUT), tmp_path,
                          stats=stats)
        assert stats["cells_without_reading"] == 0
        assert len(back) == len(ANODES)

    def test_a_small_current_is_a_reading_too(self, tmp_path) -> None:
        # a curve near cut-off, cut short after its second point
        points = [_point(ua, -15.0, 0.0, ia=ia, ig2=0.0)
                  for ua, ia in zip(ANODES[:2], (0.05, 0.08))]
        points += [_point(ua, -3.0, 0.0, ig2=0.0) for ua in ANODES]
        stats: Dict[str, int] = {}
        back = _read_back(format_utd(points, fmt=FMT_OUTPUT), tmp_path,
                          stats=stats)
        assert stats["cells_without_reading"] == 2
        assert len(back) == len(points)

    def test_every_zero_above_the_last_reading_goes(self, tmp_path) -> None:
        # two curves: the hot one stops after the first anode voltage
        points = ([_point(ua, -9.0, 0.0, ig2=0.0) for ua in ANODES]
                  + [_point(ANODES[0], -3.0, 0.0, ig2=0.0)])
        stats: Dict[str, int] = {}
        back = _read_back(format_utd(points, fmt=FMT_OUTPUT), tmp_path,
                          stats=stats)
        assert stats["cells_without_reading"] == len(ANODES) - 1
        assert len(back) == len(points)

    @staticmethod
    def _entered_from_above() -> List[Dict]:
        """The hottest curve is taken from the top down and stops before
        its two lowest anode voltages — the way a scan takes a pentode."""
        return [p for p in _triode_scan()
                if not (p["ug1"] == GRIDS[-1] and p["ua"] < ANODES[2])]

    @pytest.mark.parametrize("fmt", [FMT_OUTPUT, FMT_TRANSFER])
    def test_a_curve_stopped_before_its_low_end_comes_back_as_measured(
        self, tmp_path, fmt: str,
    ) -> None:
        """Its cells below the readings hold zeros where the cooler
        curves read a current: a tube whose grid is higher does not draw
        less."""
        scan = self._entered_from_above()
        stats: Dict[str, int] = {}
        back = _read_back(format_utd(scan, fmt=fmt), tmp_path, stats=stats)
        assert stats["cells_without_reading"] == 2
        assert sorted((p["ua"], p["ug1"]) for p in back) == sorted(
            (p["ua"], p["ug1"]) for p in scan)
        assert 0.0 not in [p["ia"] for p in back]

    def test_the_foot_of_the_coolest_curve_stays_a_reading(
        self, tmp_path,
    ) -> None:
        """Zeros of the most negative grid level beside a hotter curve:
        nothing reads a current under them either way."""
        points = [_point(ua, -9.0, 0.0, ia=ia, ig2=0.0)
                  for ua, ia in zip(ANODES, (0.0, 0.0, 0.4, 1.1))]
        points += [_point(ua, -3.0, 0.0, ig2=0.0) for ua in ANODES]
        stats: Dict[str, int] = {}
        back = _read_back(format_utd(points, fmt=FMT_OUTPUT), tmp_path,
                          stats=stats)
        assert stats["cells_without_reading"] == 0
        assert len(back) == len(points)

    @pytest.mark.parametrize("cooler_ma, left_out", [
        (0.009, 0),      # at the resolution of the file: flicker
        (0.01, 0),       # the floor itself is not yet a current
        (0.02, 1),       # a current: the zero above it is no reading
    ])
    def test_only_a_current_of_a_cooler_curve_makes_a_zero_empty(
        self, tmp_path, cooler_ma: float, left_out: int,
    ) -> None:
        cooler = [_point(ua, -9.0, 0.0, ia=ia, ig2=0.0)
                  for ua, ia in zip(ANODES, (cooler_ma, 0.5, 0.9, 1.4))]
        hotter = [_point(ua, -3.0, 0.0, ia=ia, ig2=0.0)
                  for ua, ia in zip(ANODES, (0.0, 4.0, 7.0, 9.0))]
        stats: Dict[str, int] = {}
        back = _read_back(format_utd(cooler + hotter, fmt=FMT_OUTPUT),
                          tmp_path, stats=stats)
        assert stats["cells_without_reading"] == left_out
        assert len(back) == 2 * len(ANODES) - left_out

    @pytest.mark.parametrize("first_ma, left_out", [
        (0.01, 0),       # the floor itself is not yet a current
        (0.02, 3),       # a current: every zero above it is no reading
    ])
    def test_only_a_current_of_a_lower_voltage_makes_a_zero_empty(
        self, tmp_path, first_ma: float, left_out: int,
    ) -> None:
        points = [_point(ua, -20.0, 0.0, ia=ia, ig2=0.0)
                  for ua, ia in zip(ANODES, (first_ma, 0.0, 0.0, 0.0))]
        stats: Dict[str, int] = {}
        back = _read_back(format_utd(points, fmt=FMT_OUTPUT), tmp_path,
                          stats=stats)
        assert stats["cells_without_reading"] == left_out
        assert len(back) == len(ANODES) - left_out

    def test_two_curves_stopped_before_their_low_end_both_come_back(
        self, tmp_path,
    ) -> None:
        """The zero of the hottest curve stands over the zero of the
        next one: the current under both is that of the coolest."""
        scan = [p for p in _triode_scan()
                if not (p["ug1"] > GRIDS[0] and p["ua"] < ANODES[1])]
        stats: Dict[str, int] = {}
        back = _read_back(format_utd(scan, fmt=FMT_OUTPUT), tmp_path,
                          stats=stats)
        assert stats["cells_without_reading"] == len(GRIDS) - 1
        assert sorted((p["ua"], p["ug1"]) for p in back) == sorted(
            (p["ua"], p["ug1"]) for p in scan)


# ── the window ──

class _Dialogs:
    """The dialogs of an export, answered without a user."""

    def __init__(self, monkeypatch, folder: Path,
                 save_as: Optional[Path] = None) -> None:
        self.shown: List[Tuple[str, str]] = []
        self.asked_folder = 0
        self.asked_file: List[str] = []
        self.notes: List[bool] = []
        monkeypatch.setattr(
            export_manager.UtdExportDialog, "exec",
            lambda dialog: self._options(dialog))
        monkeypatch.setattr(
            QFileDialog, "getExistingDirectory", self._folder(folder))
        monkeypatch.setattr(
            QFileDialog, "getSaveFileName", self._file(save_as))
        for kind in ("information", "warning", "critical"):
            monkeypatch.setattr(QMessageBox, kind, self._box(kind))

    def _options(self, dialog) -> QDialog.DialogCode:
        self.notes.append(not dialog.files_note.isHidden())
        return QDialog.DialogCode.Accepted

    def _folder(self, folder: Path):
        def ask(*args, **kwargs) -> str:
            self.asked_folder += 1
            return str(folder)
        return ask

    def _file(self, target: Optional[Path]):
        def ask(parent, title, name, *args, **kwargs) -> Tuple[str, str]:
            self.asked_file.append(name)
            return (str(target) if target else "", "")
        return ask

    def _box(self, kind: str):
        def show(parent, title, text, *args, **kwargs) -> None:
            self.shown.append((kind, text))
        return show


def _export(points: List[Dict], tube: str, mode: Optional[str] = None) -> None:
    export_manager.export_utd_measurements(None, [export_manager.UtdSource(tube, points, mode)])


class TestTheExportOfTheWindow:

    def test_several_screens_go_into_a_folder_a_file_each(
        self, qapp, tmp_path, monkeypatch,
    ) -> None:
        dialogs = _Dialogs(monkeypatch, tmp_path)
        _export(_pentode_scan(), "EL84")
        assert sorted(p.name for p in tmp_path.iterdir()) == [
            "EL84_150.utd", "EL84_200.utd", "EL84_250.utd"]
        assert dialogs.asked_folder == 1 and not dialogs.asked_file
        assert dialogs.notes == [True]
        kind, text = dialogs.shown[-1]
        assert kind == "information"
        assert t("utd.Export_multi_saved", count=3,
                 path=str(tmp_path)) in text
        for name in ("EL84_150.utd", "EL84_200.utd", "EL84_250.utd"):
            assert name in text

    def test_each_file_holds_its_own_screen(
        self, qapp, tmp_path, monkeypatch,
    ) -> None:
        _Dialogs(monkeypatch, tmp_path)
        _export(_pentode_scan(), "EL84")
        for screen in SCREENS:
            parsed = parse_utd(str(tmp_path / f"EL84_{screen:.0f}.utd"))
            for point in utd_to_lm19_points(parsed):
                assert point["ia"] == pytest.approx(
                    _current(point["ua"], point["ug1"],
                             screen + 0.3 * (SCREENS.index(screen) % 2)),
                    abs=FILE_STEP_MA)

    def test_a_file_already_there_is_not_overwritten(
        self, qapp, tmp_path, monkeypatch,
    ) -> None:
        (tmp_path / "EL84_200.utd").write_text("kept", encoding="utf-8")
        _Dialogs(monkeypatch, tmp_path)
        _export(_pentode_scan(), "EL84")
        assert (tmp_path / "EL84_200.utd").read_text(
            encoding="utf-8") == "kept"
        assert len(list(tmp_path.iterdir())) == 4

    def test_one_screen_is_one_file_the_user_names(
        self, qapp, tmp_path, monkeypatch,
    ) -> None:
        target = tmp_path / "mine"
        dialogs = _Dialogs(monkeypatch, tmp_path, save_as=target)
        _export(_pentode_scan((250.0,)), "EL84")
        assert dialogs.asked_file == ["EL84_250.utd"]
        assert dialogs.asked_folder == 0 and dialogs.notes == [False]
        assert [p.name for p in tmp_path.iterdir()] == ["mine.utd"]
        assert dialogs.shown[-1] == (
            "information", t("utd.Export_saved", path=str(target) + ".utd"))

    def test_a_triode_is_named_without_a_screen(
        self, qapp, tmp_path, monkeypatch,
    ) -> None:
        dialogs = _Dialogs(monkeypatch, tmp_path, save_as=tmp_path / "x.utd")
        _export(_triode_scan(), "ECC81")
        assert dialogs.asked_file == ["ECC81.utd"]

    def test_cells_without_a_reading_are_named_with_their_share(
        self, qapp, tmp_path, monkeypatch,
    ) -> None:
        scan = [p for p in _triode_scan()
                if not (p["ug1"] == GRIDS[-1] and p["ua"] > ANODES[1])]
        dialogs = _Dialogs(monkeypatch, tmp_path, save_as=tmp_path / "x.utd")
        _export(scan, "ECC81")
        assert t("utd.Export_holes", count="2",
                 total="12") in dialogs.shown[-1][1]

    def test_a_full_scan_says_nothing_about_cells(
        self, qapp, tmp_path, monkeypatch,
    ) -> None:
        dialogs = _Dialogs(monkeypatch, tmp_path, save_as=tmp_path / "x.utd")
        _export(_triode_scan(), "ECC81")
        assert "⚠" not in dialogs.shown[-1][1]

    @pytest.mark.parametrize("offset, told", [(-50.0, True), (25.0, True), (0.0, False), (2.0, False)])
    def test_a_screen_that_went_by_the_anode_is_told_of(
        self, qapp, tmp_path, monkeypatch, offset: float, told: bool,
    ) -> None:
        """The format has no place for it, and what the file holds reads as a
        scan with the screen on the anode."""
        dialogs = _Dialogs(monkeypatch, tmp_path, save_as=tmp_path / "x.utd")
        _export(_tracking_scan(offset), "EL84", TOPOLOGY_TRIODE_CONNECTED)
        line = t("utd.Export_screen_by_the_anode", screen=tracked_screen_text(offset))
        assert (line in dialogs.shown[-1][1]) is told

    def test_the_folder_dismissed_writes_nothing(
        self, qapp, tmp_path, monkeypatch,
    ) -> None:
        dialogs = _Dialogs(monkeypatch, tmp_path)
        monkeypatch.setattr(
            QFileDialog, "getExistingDirectory", lambda *a, **k: "")
        _export(_pentode_scan(), "EL84")
        assert not list(tmp_path.iterdir()) and not dialogs.shown

    @pytest.mark.parametrize("screens", [SCREENS, (250.0,)])
    def test_a_file_that_cannot_be_written_is_told(
        self, qapp, tmp_path, monkeypatch, screens,
    ) -> None:
        missing = tmp_path / "no" / "such" / "folder"
        dialogs = _Dialogs(monkeypatch, missing, save_as=missing / "x.utd")
        _export(_pentode_scan(screens), "EL84")
        assert [kind for kind, _ in dialogs.shown] == ["critical"]
        assert dialogs.shown[0][1].startswith(
            t("utd.Export_error", error="").strip())

    def test_the_mode_of_the_run_reaches_the_files(
        self, qapp, tmp_path, monkeypatch,
    ) -> None:
        dialogs = _Dialogs(monkeypatch, tmp_path, save_as=tmp_path / "x.utd")
        _export(_pentode_scan(), "EL84", TOPOLOGY_TRIODE_CONNECTED)
        assert dialogs.asked_file == ["EL84.utd"]

    def test_the_dialog_names_the_screens(self, qapp) -> None:
        dialog = export_manager.utd_dialog_for(
            None, [utd_files(_pentode_scan())])
        try:
            assert not dialog.files_note.isHidden()
            assert dialog.files_note.text() == t(
                "utd.Per_screen_files", count=3, levels="150, 200, 250")
            assert (dialog._n_ua, dialog._n_ug1) == (
                len(ANODES), len(GRIDS))
        finally:
            dialog.close()

    def test_the_dialog_of_several_measurements_says_so(self, qapp) -> None:
        dialog = export_manager.utd_dialog_for(
            None, [utd_files(_pentode_scan((150.0, 250.0))),
                   utd_files(_triode_scan())])
        try:
            assert dialog.files_note.text() == t(
                "utd.Per_measurement_files", count=3)
        finally:
            dialog.close()

    def test_the_dialog_of_one_file_has_no_note(self, qapp) -> None:
        dialog = export_manager.utd_dialog_for(
            None, [utd_files(_triode_scan())])
        try:
            assert dialog.files_note.isHidden()
            assert dialog.files_note.text() == ""
        finally:
            dialog.close()

    def test_measurements_without_points_are_told(
        self, qapp, tmp_path, monkeypatch,
    ) -> None:
        dialogs = _Dialogs(monkeypatch, tmp_path)
        _export([], "EL84")
        assert dialogs.shown == [("warning", t("msg.Op_no_data"))]
        assert not dialogs.notes

    def test_a_stem_is_safe_for_a_file_name(self) -> None:
        assert export_manager.safe_stem("EL84", "L 1/2") == "EL84_L_1_2"
        assert export_manager.safe_stem("EL84", "") == "EL84"
        assert export_manager.safe_stem("EL84", 0, None, 12) == "EL84_0_12"
        assert export_manager.safe_stem("", "") == "export"


def _entry(points: List[Dict], lamp_type: str, lamp_id: str) -> Dict:
    return {"points": points, "lamp_type": lamp_type, "lamp_id": lamp_id}


@pytest.fixture
def compare(qapp):
    tab = CompareTab()
    yield tab
    tab.close()


class TestCompareWritesEachMeasurementOnItsOwn:

    @staticmethod
    def _checked(monkeypatch, tab: CompareTab, entries: List[Dict]) -> None:
        monkeypatch.setattr(tab.rows, "ticked", lambda: entries)

    def test_several_measurements_are_never_merged(
        self, compare, tmp_path, monkeypatch,
    ) -> None:
        dialogs = _Dialogs(monkeypatch, tmp_path)
        asked: List[str] = []
        monkeypatch.setattr(
            compare.exports, "_ask_multi_mode",
            lambda *args: asked.append("mode") or "combined")
        self._checked(monkeypatch, compare, [
            _entry(_pentode_scan((150.0, 250.0)), "EL84", "L1"),
            _entry(_triode_scan(), "ECC81", "T7")])
        compare.exports.utd()
        assert not asked
        assert sorted(p.name for p in tmp_path.iterdir()) == [
            "ECC81_T7.utd", "EL84_L1_150.utd", "EL84_L1_250.utd"]
        assert dialogs.notes == [True]
        assert t("utd.Export_multi_saved", count=3,
                 path=str(tmp_path)) in dialogs.shown[-1][1]

    def test_two_measurements_of_one_tube_keep_both_files(
        self, compare, tmp_path, monkeypatch,
    ) -> None:
        _Dialogs(monkeypatch, tmp_path)
        self._checked(monkeypatch, compare, [
            _entry(_triode_scan(), "ECC81", "T7"),
            _entry(_triode_scan(), "ECC81", "T7")])
        compare.exports.utd()
        assert len(list(tmp_path.iterdir())) == 2

    def test_one_measurement_keeps_the_plain_name_of_the_format(
        self, compare, tmp_path, monkeypatch,
    ) -> None:
        dialogs = _Dialogs(monkeypatch, tmp_path, save_as=tmp_path / "x.utd")
        self._checked(monkeypatch, compare, [
            _entry(_pentode_scan((250.0,)), "EL84", "L1")])
        compare.exports.utd()
        assert dialogs.asked_file == ["EL84_250.utd"]

    def test_the_mode_of_an_entry_is_that_of_its_record(
        self, compare, tmp_path, monkeypatch,
    ) -> None:
        dialogs = _Dialogs(monkeypatch, tmp_path, save_as=tmp_path / "x.utd")
        entry = _entry(_pentode_scan(), "EL84", "L1")
        entry["data"] = {"scan": {"ug2_mode": TOPOLOGY_TRIODE_CONNECTED}}
        self._checked(monkeypatch, compare, [entry])
        compare.exports.utd()
        assert dialogs.asked_file == ["EL84.utd"]

    def test_nothing_checked_is_told(self, compare, monkeypatch) -> None:
        dialogs = _Dialogs(monkeypatch, Path("."))
        self._checked(monkeypatch, compare, [])
        compare.exports.utd()
        # said in the words of Compare: there is nothing to scan here
        assert dialogs.shown == [("warning", t("compare.Nothing_checked"))]

    def test_a_measurement_that_cannot_be_written_is_named(
        self, compare, tmp_path, monkeypatch,
    ) -> None:
        dialogs = _Dialogs(monkeypatch, tmp_path)

        def write(folder, stem, files, fmt, written) -> None:
            if stem == "EL84_L1":
                raise OSError("disk full")
            written.paths.append(str(folder / f"{stem}.utd"))

        monkeypatch.setattr("app.exports.utd.write_utd_files", write)
        self._checked(monkeypatch, compare, [
            _entry(_pentode_scan(), "EL84", "L1"),
            _entry(_triode_scan(), "ECC81", "T7")])
        compare.exports.utd()
        kind, text = dialogs.shown[-1]
        assert kind == "information"
        assert t("utd.Export_error", error="EL84_L1: disk full") in text
        assert t("utd.Export_multi_saved", count=1,
                 path=str(tmp_path)) in text


class TestSpiceModelsOfSeveralMeasurements:
    """Compare → Export → SPICE → "separately": a model type is asked
    once, then every measurement is fitted and written on its own."""

    @staticmethod
    def _entries() -> List[Dict]:
        from lm19.tube_sim import quick_triode
        points = quick_triode("12AU7")[1]
        entries = [_entry(points, "12AU7", "A"), _entry(points, "12AU7", "B")]
        for entry in entries:
            entry["data"] = {"topology": TOPOLOGY_TRIODE}
        return entries

    def test_the_model_type_asked_is_the_one_fitted(
        self, compare, tmp_path, monkeypatch,
    ) -> None:
        import lm19.spice_export as spice_export
        dialogs = _Dialogs(monkeypatch, tmp_path)
        monkeypatch.setattr(export_manager.SpiceModelDialog, "exec",
                            lambda dialog: QDialog.DialogCode.Accepted)
        fitted: List[Tuple[str, str]] = []
        monkeypatch.setattr(
            spice_export, "fit_and_export_spice",
            lambda path, tube, points, **kwargs: (fitted.append(
                (Path(path).name, kwargs["model_type"])), MagicMock(warnings=(), load_per_anode=1.0))[1])
        compare.exports._spice_of_each(self._entries())
        assert fitted == [("12AU7_A.sub", MODEL_TYPE_KOREN),
                          ("12AU7_B.sub", MODEL_TYPE_KOREN)]
        assert dialogs.shown[-1][0] == "information"

    def test_one_that_cannot_be_written_is_named_and_the_others_are(
        self, compare, tmp_path, monkeypatch,
    ) -> None:
        import lm19.spice_export as spice_export
        dialogs = _Dialogs(monkeypatch, tmp_path)
        monkeypatch.setattr(export_manager.SpiceModelDialog, "exec",
                            lambda dialog: QDialog.DialogCode.Accepted)

        def fit(path, *_args, **_kwargs):
            if "_A" in Path(path).name:
                raise OSError("the disk is full")
            return MagicMock(warnings=(), load_per_anode=1.0)

        monkeypatch.setattr(spice_export, "fit_and_export_spice", fit)
        compare.exports._spice_of_each(self._entries())
        said = str(dialogs.shown[-1])
        assert t("compare.Export_batch_done", count=1, path=str(tmp_path)).split("\n")[0] in said.replace("\\\\", "\\")
        assert "12AU7_A.sub: the disk is full" in said

    def test_the_dialog_dismissed_fits_nothing(
        self, compare, tmp_path, monkeypatch,
    ) -> None:
        import lm19.spice_export as spice_export
        dialogs = _Dialogs(monkeypatch, tmp_path)
        monkeypatch.setattr(export_manager.SpiceModelDialog, "exec",
                            lambda dialog: QDialog.DialogCode.Rejected)
        monkeypatch.setattr(
            spice_export, "fit_and_export_spice",
            lambda *args, **kwargs: pytest.fail("fitted without a type"))
        compare.exports._spice_of_each(self._entries())
        assert dialogs.asked_folder == 0 and not dialogs.shown

    def test_the_dialog_offers_every_model_type(self, qapp) -> None:
        dialog = export_manager.SpiceModelDialog(None)
        try:
            keys = [radio._model_key for radio in dialog._model_radios]
            assert keys == [key for key, _ in
                            export_manager.SPICE_MODEL_CHOICES]
            assert dialog.model_type == keys[0]
            dialog._model_radios[-1].setChecked(True)
            assert dialog.model_type == keys[-1]
            assert all(radio.toolTip() == t("model.Model_type_tip")
                       for radio in dialog._model_radios)
        finally:
            dialog.close()

    def test_the_files_are_really_written(
        self, compare, tmp_path, monkeypatch,
    ) -> None:
        _Dialogs(monkeypatch, tmp_path)
        monkeypatch.setattr(export_manager.SpiceModelDialog, "exec",
                            lambda dialog: QDialog.DialogCode.Accepted)
        compare.exports._spice_of_each(self._entries())
        assert sorted(p.name for p in tmp_path.iterdir()
                      if p.suffix == ".sub") == ["12AU7_A.sub", "12AU7_B.sub"]


def _window(points: List[Dict], scan_tube: str = "",
            scan_mode: str = "",
            models: Tuple[int, ...] = ()) -> ExportOfThePlots:
    """The export of a main window that has only what its .utd reads;
    ``models`` — the series of ``points`` that are fitted models."""
    return exports_of(
        plot_manager(points=points, series_models={sid: object() for sid in models},
                     scan_mode=scan_mode, scan_tube_type=scan_tube),
        chosen_tube=lambda: "6N6P")


def _series(points: List[Dict], sid: int, **carried: object) -> List[Dict]:
    return [dict(p, series_id=sid, **carried) for p in points]


class TestTheMainWindowExportsEachSeriesOnItsOwn:

    def test_the_scan_goes_with_the_tube_it_was_taken_on(self) -> None:
        # the lamp selector already shows the tube of the next run
        scan = _series(_pentode_scan(), 0)
        overlay = _series(_triode_scan(), 1, lamp_type="ECC81", lamp_id="T7")
        host = _window(scan + overlay, scan_tube="EL84",
                       scan_mode=TOPOLOGY_PENTODE)
        sources = host.utd_sources()
        assert [(s.stem, s.recorded_mode) for s in sources] == [
            ("EL84", TOPOLOGY_PENTODE)]
        assert sources[0].points == scan

    def test_a_scan_of_an_unknown_tube_takes_the_selector(self) -> None:
        host = _window(_series(_triode_scan(), 0))
        assert [s.stem for s in host.utd_sources()] == ["6N6P"]

    def test_without_a_scan_every_series_is_a_measurement(self) -> None:
        first = _series(_pentode_scan(), 1, lamp_type="EL84", lamp_id="L1")
        second = _series(_triode_scan(), 2, lamp_type="ECC81", lamp_id="T 7")
        host = _window(first + second)
        sources = host.utd_sources()
        assert [(s.stem, s.recorded_mode) for s in sources] == [
            ("EL84_L1", TOPOLOGY_PENTODE), ("ECC81_T_7", TOPOLOGY_TRIODE)]
        assert [s.points for s in sources] == [first, second]

    def test_a_model_on_the_plot_is_no_measurement(self) -> None:
        measured = _series(_pentode_scan(), 1, lamp_type="EL84",
                           lamp_id="L1")
        model = _series(_pentode_scan(), 4)
        sources = _window(measured + model, models=(4,)).utd_sources()
        assert [s.points for s in sources] == [measured]
        assert [s.stem for s in sources] == ["EL84"]

    def test_one_series_keeps_the_plain_name(self) -> None:
        only = _series(_triode_scan(), 3, lamp_type="ECC81", lamp_id="T7")
        assert [s.stem for s in _window(only).utd_sources()] == ["ECC81"]

    def test_the_export_is_given_the_sources(self, monkeypatch) -> None:
        import app.plots_export as plots_export

        first = _series(_pentode_scan((150.0, 250.0)), 1,
                        lamp_type="EL84", lamp_id="L1")
        second = _series(_triode_scan(), 2, lamp_type="ECC81", lamp_id="T7")
        host = _window(first + second)
        host._window = object()
        seen: List[Tuple[object, List]] = []
        monkeypatch.setattr(
            plots_export, "export_utd_measurements",
            lambda parent, sources: seen.append((parent, sources)))
        host.utd()
        assert len(seen) == 1 and seen[0][0] is host._window
        assert seen[0][1] == host.utd_sources()
        assert [s.stem for s in seen[0][1]] == ["EL84_L1", "ECC81_T7"]

    def test_the_sources_are_written_each_on_its_own(
        self, qapp, tmp_path, monkeypatch,
    ) -> None:
        dialogs = _Dialogs(monkeypatch, tmp_path)
        first = _series(_pentode_scan((150.0, 250.0)), 1,
                        lamp_type="EL84", lamp_id="L1")
        second = _series(_triode_scan(), 2, lamp_type="ECC81", lamp_id="T7")
        export_manager.export_utd_measurements(
            None, _window(first + second).utd_sources())
        assert sorted(p.name for p in tmp_path.iterdir()) == [
            "ECC81_T7.utd", "EL84_L1_150.utd", "EL84_L1_250.utd"]
        assert dialogs.asked_folder == 1


class TestTheImportSaysWhatItLeftOut:

    @staticmethod
    def _controller() -> ImportController:
        return ImportController(None, None, None, lambda: [])

    def test_cells_left_out_are_told(self, qapp, monkeypatch) -> None:
        shown: List[str] = []
        monkeypatch.setattr(
            QMessageBox, "warning",
            lambda parent, title, text, *a, **k: shown.append(text))
        self._controller()._warn_cells_without_reading(3)
        assert shown == [t("msg.Import_cells_no_reading", count=3)]

    def test_a_clean_file_says_nothing(self, qapp, monkeypatch) -> None:
        monkeypatch.setattr(
            QMessageBox, "warning",
            lambda *a, **k: pytest.fail("a clean import warned"))
        self._controller()._warn_cells_without_reading(0)

    def test_the_import_counts_the_cells_of_its_file(
        self, qapp, tmp_path, monkeypatch,
    ) -> None:
        scan = [p for p in _triode_scan()
                if not (p["ug1"] == GRIDS[-1] and p["ua"] > ANODES[1])]
        path = tmp_path / "ECC81.utd"
        path.write_text(format_utd(scan, fmt=FMT_OUTPUT), encoding="utf-8")
        controller = self._controller()
        told: List[int] = []
        monkeypatch.setattr(controller, "_warn_cells_without_reading",
                            told.append)
        monkeypatch.setattr(QFileDialog, "getOpenFileName",
                            lambda *a, **k: (str(path), ""))
        import app.import_controller as module
        monkeypatch.setattr(
            module.ImportMetaDialog, "exec",
            lambda dialog: module.ImportMetaDialog.DialogCode.Rejected)
        controller.import_utracer()
        assert told == [2]
