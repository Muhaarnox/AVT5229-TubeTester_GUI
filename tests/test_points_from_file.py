"""The points of a measurement file reach the program as points.

A point carries a key only where it carries a reading — every reader
relies on it with ``p.get("ig2", 0.0)``. Files of third-party data write
"no reading" as a null (the screen current of a tube measured without
one), and that null went straight into the arithmetic and into the
plots: a ``TypeError`` in the screen-dissipation zone, an array of
``None`` handed to the plot library. ``points_from_file`` is the one
place a file's points pass on their way in; a null leaves there with
its key, and a point without a reading it cannot do without makes the
file unreadable instead of half-read.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List

import pytest

import pyqtgraph as pg
from PySide6.QtWidgets import QApplication

import app.compare_tab as compare_tab
from app import compare_files
import lm19.measurements as measurements
from app.compare_files import external_entries
from app.compare_tab import CompareTab
from app.plotting.overlays import ScreenLimit, TubeLimits
from app.plotting.renderer import PlotRenderer
from i18n_setup import t
from lm19.curve_data import _CURVES_X_META, _CURVES_Y_META
from lm19.io_utils import write_json
from lm19.measurements import (
    POINT_REQUIRED_KEYS,
    MeasurementFileError,
    list_measurement_entries,
    points_from_file,
)

FIXTURES = Path(__file__).resolve().parent / "spice_test_data" / "converted"

# ── module local constants ──
TUBE_TYPE = "6L6GC"
LAMP_ID = "sample-1"
SCREEN_V = 250.0
PG2_LIMIT_W = 0.5


def _point(ua: float, ug1: float, **readings: object) -> Dict:
    """A pentode point at a fixed screen; ``readings`` replace or add."""
    point: Dict = {"ua": ua, "ug1": ug1, "ug2": SCREEN_V,
                   "ia": 0.2 * ua + 4.0 * (ug1 + 20.0)}
    point.update(readings)
    return point


def _screenless_points() -> List[Dict]:
    """A pentode written by a converter of third-party data: the screen
    current was never measured and stands as a null in every point."""
    return [_point(ua, ug1, ig2=None)
            for ug1 in (-20.0, -15.0, -10.0)
            for ua in (50.0, 100.0, 150.0, 200.0, 250.0)]


def _measurement(points: List[Dict], lamp_id: str = LAMP_ID) -> Dict:
    return {"tube_type": TUBE_TYPE, "lamp_id": lamp_id, "name": "run",
            "timestamp": "2026-01-01T00:00:00", "points": points}


def _has_null(points: List[Dict]) -> bool:
    return any(value is None for p in points for value in p.values())


def _files_with_nulls() -> List[Path]:
    """The fixture files that write a missing reading as a null — picked
    by what they hold, not by their names."""
    picked = []
    for path in sorted(FIXTURES.glob("*.json")):
        points = json.loads(path.read_text(encoding="utf-8")).get("points")
        if isinstance(points, list) and _has_null(
                [p for p in points if isinstance(p, dict)]):
            picked.append(path)
    return picked


class TestPointsFromFile:

    def test_a_null_leaves_with_its_key(self) -> None:
        read = points_from_file([_point(100.0, -10.0, ig2=None)])
        assert read == [_point(100.0, -10.0)]
        assert "ig2" not in read[0]

    def test_any_reading_a_point_can_do_without_may_be_a_null(self) -> None:
        point = _point(100.0, -10.0, ig2=1.5, uh=6.3, ih=0.9, series_id=0)
        optional = [key for key in point if key not in POINT_REQUIRED_KEYS]
        assert len(optional) >= 4
        for key in optional:
            read = points_from_file([{**point, key: None}])
            assert key not in read[0]
            assert read[0] == {k: v for k, v in point.items() if k != key}

    def test_a_zero_reading_is_a_reading(self) -> None:
        point = _point(0.0, 0.0, ia=0.0, ig2=0.0, ug2=0.0)
        assert points_from_file([point]) == [point]

    def test_a_point_that_needs_no_change_is_handed_back_itself(self) -> None:
        sound = _point(100.0, -10.0, ig2=1.5)
        with_null = _point(150.0, -10.0, ig2=None)
        read = points_from_file([sound, with_null])
        assert read[0] is sound
        assert read[1] is not with_null

    def test_what_was_handed_in_is_not_changed(self) -> None:
        with_null = _point(150.0, -10.0, ig2=None)
        handed = [with_null]
        points_from_file(handed)
        assert handed == [with_null]
        assert with_null["ig2"] is None

    @pytest.mark.parametrize("key", POINT_REQUIRED_KEYS)
    def test_a_null_where_a_point_needs_a_reading_fails_the_file(
            self, key: str) -> None:
        points = [_point(100.0, -10.0), {**_point(150.0, -10.0), key: None}]
        with pytest.raises(MeasurementFileError) as failure:
            points_from_file(points)
        assert "point 1" in str(failure.value)
        assert key in str(failure.value)

    @pytest.mark.parametrize("key", POINT_REQUIRED_KEYS)
    def test_a_point_lacking_a_reading_it_needs_fails_the_file(
            self, key: str) -> None:
        lacking = _point(150.0, -10.0)
        del lacking[key]
        with pytest.raises(MeasurementFileError) as failure:
            points_from_file([lacking])
        assert key in str(failure.value)

    def test_the_readings_a_point_needs(self) -> None:
        assert set(POINT_REQUIRED_KEYS) == {"ua", "ug1", "ia"}

    @pytest.mark.parametrize("not_points", [None, {"ua": 1.0}, "points", 3])
    def test_what_is_not_a_list_of_points_fails_the_file(
            self, not_points: object) -> None:
        with pytest.raises(MeasurementFileError):
            points_from_file(not_points)

    def test_what_is_not_a_point_fails_the_file(self) -> None:
        with pytest.raises(MeasurementFileError) as failure:
            points_from_file([_point(100.0, -10.0), [100.0, -10.0, 5.0]])
        assert "point 1" in str(failure.value)

    def test_no_points_are_no_points(self) -> None:
        assert points_from_file([]) == []

    def test_the_failure_is_a_value_error(self) -> None:
        assert issubclass(MeasurementFileError, ValueError)


class TestTheStoreReadsThePoints:

    @pytest.fixture
    def store(self) -> Path:
        return measurements._lamp_dir(TUBE_TYPE)

    def test_the_listing(self, store: Path) -> None:
        write_json(store / "a.json", _measurement(_screenless_points()))
        (entry,) = list_measurement_entries()
        assert len(entry["points"]) == len(_screenless_points())
        assert not _has_null(entry["points"])
        assert entry["data"]["points"] is entry["points"]

    def test_a_file_that_cannot_be_read_is_left_out_and_named(
            self, store: Path, caplog: pytest.LogCaptureFixture) -> None:
        broken = _screenless_points()
        del broken[3]["ua"]
        write_json(store / "broken.json", _measurement(broken, "sample-2"))
        write_json(store / "sound.json", _measurement(_screenless_points()))
        with caplog.at_level(logging.WARNING, logger=measurements.__name__):
            entries = list_measurement_entries()
        assert [e["lamp_id"] for e in entries] == [LAMP_ID]
        named = [r.getMessage() for r in caplog.records
                 if "broken.json" in r.getMessage()]
        assert len(named) == 1
        assert all("point 3" in message and "ua" in message
                   for message in named)


class TestCompareReadsThePoints:

    @pytest.fixture
    def tab(self, qapp: QApplication,
            monkeypatch: pytest.MonkeyPatch) -> CompareTab:
        self.warned: List[str] = []
        monkeypatch.setattr(
            compare_tab.QMessageBox, "warning",
            lambda _parent, _title, text, *_rest: self.warned.append(text))
        tab = CompareTab()
        yield tab
        tab.close()

    def _choose_file(self, monkeypatch: pytest.MonkeyPatch,
                     path: Path) -> None:
        monkeypatch.setattr(compare_files.QFileDialog, "getOpenFileName",
                            lambda *_a, **_k: (str(path), ""))

    def _choose_folder(self, monkeypatch: pytest.MonkeyPatch,
                       path: Path) -> None:
        monkeypatch.setattr(compare_files.QFileDialog, "getExistingDirectory",
                            lambda *_a, **_k: str(path))

    def test_one_file(self, tab: CompareTab, tmp_path: Path,
                      monkeypatch: pytest.MonkeyPatch) -> None:
        write_json(tmp_path / "a.json", _measurement(_screenless_points()))
        self._choose_file(monkeypatch, tmp_path / "a.json")
        tab.files.load_a_file()
        (entry,) = tab.rows.entries
        assert len(entry["points"]) == len(_screenless_points())
        assert not _has_null(entry["points"])
        assert entry["data"]["points"] is entry["points"]
        assert self.warned == []

    def test_a_file_of_several_measurements(
            self, tab: CompareTab, tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch) -> None:
        write_json(tmp_path / "a.json", [
            _measurement(_screenless_points(), "sample-1"),
            _measurement(_screenless_points(), "sample-2")])
        self._choose_file(monkeypatch, tmp_path / "a.json")
        tab.files.load_a_file()
        assert [e["lamp_id"] for e in tab.rows.entries] == [
            "sample-1", "sample-2"]
        assert not any(_has_null(e["points"]) for e in tab.rows.entries)

    def test_a_folder(self, tab: CompareTab, tmp_path: Path,
                      monkeypatch: pytest.MonkeyPatch) -> None:
        write_json(tmp_path / "a.json", _measurement(_screenless_points()))
        write_json(tmp_path / "b.json", [
            _measurement(_screenless_points(), "sample-2")])
        self._choose_folder(monkeypatch, tmp_path)
        tab.files.load_a_folder()
        assert sorted(e["lamp_id"] for e in tab.rows.entries) == [
            LAMP_ID, "sample-2"]
        assert not any(_has_null(e["points"]) for e in tab.rows.entries)

    def test_one_file_that_cannot_be_read_is_refused_and_said(
            self, tab: CompareTab, tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch) -> None:
        broken = _screenless_points()
        broken[3]["ia"] = None
        write_json(tmp_path / "broken.json", _measurement(broken))
        self._choose_file(monkeypatch, tmp_path / "broken.json")
        tab.files.load_a_file()
        assert tab.rows.entries == []
        (said,) = self.warned
        assert "point 3" in said and "ia" in said
        assert said == t("msg.Failed_to_load",
                         error="point 3: no reading of ia")

    def test_a_folder_leaves_out_the_file_that_cannot_be_read(
            self, tab: CompareTab, tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch,
            caplog: pytest.LogCaptureFixture) -> None:
        broken = _screenless_points()
        del broken[0]["ug1"]
        write_json(tmp_path / "broken.json", _measurement(broken, "sample-2"))
        write_json(tmp_path / "sound.json", _measurement(_screenless_points()))
        self._choose_folder(monkeypatch, tmp_path)
        with caplog.at_level(logging.WARNING, logger=compare_tab.__name__):
            tab.files.load_a_folder()
        assert [e["lamp_id"] for e in tab.rows.entries] == [LAMP_ID]
        assert any("broken.json" in r.getMessage() for r in caplog.records)
        assert self.warned == [t("compare.Files_not_read", names="broken.json")]

    def test_a_folder_of_nothing_else_is_no_empty_one(
            self, tab: CompareTab, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        (tmp_path / "cut_short.json").write_text('{"points": [', encoding="utf-8")
        self._choose_folder(monkeypatch, tmp_path)
        tab.files.load_a_folder()
        assert self.warned == [t("compare.Files_not_read", names="cut_short.json")]

    def test_of_a_folder_of_them_the_first_are_named(
            self, tab: CompareTab, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Sixty names made a box wider than the screen; the log has them all."""
        for number in range(12):
            (tmp_path / f"cut_{number:02}.json").write_text("{", encoding="utf-8")
        self._choose_folder(monkeypatch, tmp_path)
        tab.files.load_a_folder()
        names = ", ".join(f"cut_{number:02}.json" for number in range(10))
        assert self.warned == [t("compare.Files_not_read", names=names) + "\n" + t("msg.More_in_the_log", count=2)]

    @pytest.mark.parametrize("labels", [
        {},
        {"lamp_id": "", "name": "", "tube_type": ""},
        {"lamp_id": None, "name": None, "tube_type": None, "timestamp": None},
    ], ids=["absent", "empty", "null"])
    def test_a_file_without_labels_is_named_after_itself(
            self, tab: CompareTab, tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch, labels: Dict) -> None:
        write_json(tmp_path / "from_a_friend.json",
                   {**labels, "points": _screenless_points()})
        self._choose_file(monkeypatch, tmp_path / "from_a_friend.json")
        tab.files.load_a_file()
        (entry,) = tab.rows.entries
        assert entry["lamp_id"] == "from_a_friend"
        assert entry["name"] == "from_a_friend"
        assert entry["lamp_type"] == t("import.Default_tube_type")
        assert entry["timestamp"] == ""         # (a null of it was a day called "None")

    def test_the_labels_a_file_carries_are_kept(
            self, tab: CompareTab, tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch) -> None:
        write_json(tmp_path / "a.json", _measurement(_screenless_points()))
        self._choose_file(monkeypatch, tmp_path / "a.json")
        tab.files.load_a_file()
        (entry,) = tab.rows.entries
        assert (entry["lamp_type"], entry["lamp_id"], entry["name"]) == (
            TUBE_TYPE, LAMP_ID, "run")

    def test_what_is_not_a_measurement_is_said(
            self, tab: CompareTab, tmp_path: Path,
            monkeypatch: pytest.MonkeyPatch) -> None:
        write_json(tmp_path / "a.json", 3)
        self._choose_file(monkeypatch, tmp_path / "a.json")
        tab.files.load_a_file()
        assert tab.rows.entries == []
        assert self.warned == [t("msg.Failed_to_load", error=t("msg.File_not_a_record"))]


class TestTheFilesThatWriteNulls:
    """The files the plots fell on, read the way the program reads
    them and drawn on every pair of axes the Curves plot offers."""

    def test_there_are_such_files(self) -> None:
        assert len(_files_with_nulls()) >= 5

    @pytest.mark.parametrize(
        "path", _files_with_nulls(), ids=lambda path: path.stem)
    def test_they_are_read_and_drawn(self, qapp: QApplication,
                                     path: Path) -> None:
        data = json.loads(path.read_text(encoding="utf-8"))
        in_the_file = len(data["points"])
        (entry,) = external_entries(data, str(path))
        points = entry["points"]
        assert len(points) == in_the_file > 0
        assert not _has_null(points)

        renderer = PlotRenderer(
            pg.PlotWidget(), pg.PlotWidget(), pg.ImageItem(),
            transfer_plot=pg.PlotWidget(), curves_plot=pg.PlotWidget())
        for y_param in _CURVES_Y_META:
            for x_param in _CURVES_X_META:
                renderer.render_curves(points, y_param=y_param,
                                       x_param=x_param)
        renderer.render_plot_2d([dict(p, series_id=0) for p in points],
                                limits=TubeLimits(screens={0: ScreenLimit(PG2_LIMIT_W)}))
