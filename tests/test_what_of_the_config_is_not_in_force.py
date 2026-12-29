"""What of the config files is not in force is said in the window.

A comma lost in ``app.json`` left the program with the settings it comes with:
another language, another port, and another folder of the measurements - and
only the log said so. A list in the place of the object, or one word where a
number belongs, kept it from starting. The folder of the measurements on a
drive that is not there was an empty table; the folder of the Health records,
or of its references, was a window that is never built.
"""
from __future__ import annotations

import json
import logging
import shutil
import subprocess
import sys
from dataclasses import fields
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Tuple
from unittest import mock

import pytest
from PySide6.QtWidgets import QPushButton

import app.main as main_module
from app import config_text
from app.compare_tab import CompareTab
from app.config_text import config_lines, first_lines, folder_lines
from app.main_window import MainWindow
from i18n_setup import available_locales, t
from lm19 import app_config, config, data_paths, measurements
from lm19.app_config import AppConfig, config_file_and_key, config_problems, load_app_config
from lm19.config import ConfigProblem
from lm19.data_paths import (
    DATA_DIRS, HEALTH_MEASUREMENTS_KEY, HEALTH_REFS_KEY, MEASUREMENTS_KEY,
)
from lm19.health_measurements import list_health_entries
from lm19.health_refs import list_type_refs, load_personal_baseline, load_type_ref
from lm19.measurements import list_measurement_entries, unreachable_folders
from tests._health_rig import make_health_tab
from lm19.tube_matching import LEGACY_SECTION_MODES
from tests._operator_files import REAL_CALIBRATION_PATH, REAL_VIEW_CONFIG_PATH
from tests.test_words_have_one_home import DEFAULTS_AND_THEIR_REGISTRIES

PROGRAM = Path(app_config.__file__).resolve().parents[1]
FILES = ("app", "scan", "srk", "health", "view")
BROKEN = {"cut in the middle": b'{"locale": "ru", "default_com_port": "CO', "a list": b"[]",
          "another encoding": '{"locale": "ru"}'.encode("utf-16"), "nothing": b""}
# what no field of the kind can hold
WRONG: Dict[str, Tuple[object, ...]] = {
    "float": ("fast", [1.0], {"v": 1}, True, float("nan"), float("inf")),
    "int": ("fast", [], {}, False, float("nan")),
    "bool": ("false", "no", [], 2),
    "str": ([1], {"a": 1}),
}


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The config folder of the test, with the files the program comes with."""
    monkeypatch.setattr(app_config, "__file__", str(tmp_path / "lm19" / "app_config.py"))
    monkeypatch.setattr(app_config, "view_config_path", REAL_VIEW_CONFIG_PATH)
    monkeypatch.setattr(app_config, "calibration_path", REAL_CALIBRATION_PATH)
    monkeypatch.setattr(config, "_resolve_paths", lambda: tmp_path)
    (tmp_path / "config").mkdir()
    for name in ("app.json", "scan.json", "srk.json", "health.json", "device.json", "lamps.json", "tube_params.json"):
        shutil.copy(PROGRAM / "config" / name, tmp_path / "config" / name)
    return tmp_path / "config"


def _write(folder: Path, name: str, **values: object) -> None:
    """A config file with these keys changed."""
    path = folder / name
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    path.write_text(json.dumps({**data, **values}), encoding="utf-8")


def _problems() -> List[ConfigProblem]:
    return config_problems(available_locales())


class TestTheFiles:

    def test_the_files_the_program_comes_with_are_in_force(self, folder: Path) -> None:
        assert _problems() == []

    @pytest.mark.parametrize("name", [
        "app.json", "scan.json", "srk.json", "health.json", "view.json", "device.json", "calibration.json"])
    @pytest.mark.parametrize("content", list(BROKEN.values()), ids=list(BROKEN))
    def test_one_that_cannot_be_read_is_named_with_the_reason(
            self, folder: Path, name: str, content: bytes) -> None:
        (folder / name).write_bytes(content)
        config_, (problem,) = load_app_config(), _problems()
        assert problem.path.name == name and problem.key == "" and problem.why
        assert config_ == load_app_config()         # what is wrong is wrong twice

    def test_the_settings_of_a_file_that_is_not_read_are_the_shipped_ones(self, folder: Path) -> None:
        _write(folder, "scan.json", ia_samples=7)
        (folder / "app.json").write_bytes(BROKEN["cut in the middle"])
        read = load_app_config()
        assert read.default_com_port == AppConfig().default_com_port
        assert read.scan_ia_samples == 7            # ... and the other files are

    @pytest.mark.parametrize("name", ["app", "scan", "srk", "health"])
    def test_one_that_is_not_there_is_named(self, folder: Path, name: str) -> None:
        (folder / f"{name}.json").rename(folder / "elsewhere.json")
        (problem,) = _problems()
        assert (problem.path.name, problem.why, problem.key) == (f"{name}.json", "", "")

    def test_the_mark_of_an_editor_is_no_part_of_a_file(self, folder: Path) -> None:
        """Notepad puts three bytes before the text: not one setting was read."""
        _write(folder, "app.json", default_com_port="COM11", measurements_dir="elsewhere")
        path = folder / "app.json"
        path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())
        assert load_app_config().default_com_port == "COM11" and _problems() == []
        assert data_paths.measurements_root(folder.parent).name == "elsewhere"


class TestTheValues:

    @pytest.mark.parametrize("name", FILES)
    def test_one_of_another_kind_gives_its_place_to_the_default(self, folder: Path, name: str) -> None:
        """Every field of the file, with everything a hand can put there."""
        here = {config_file_and_key(field.name)[1]: field for field in fields(AppConfig)
                if config_file_and_key(field.name)[0] == name}
        assert len(here) > 5
        for turn in range(max(map(len, WRONG.values()))):
            wrong = {key: WRONG[field.type][turn % len(WRONG[field.type])] for key, field in here.items()}
            (folder / f"{name}.json").write_text(json.dumps(wrong), encoding="utf-8")
            read, named = load_app_config(), {one.key: one for one in _problems() if one.key}
            assert set(named) == set(here)
            for key, field in here.items():
                got = getattr(read, field.name)
                assert got == field.default and type(got) is type(field.default), (key, wrong[key])
                assert named[key].stands == field.default, key
                assert repr(named[key].asked) == repr(wrong[key]), key

    @pytest.mark.parametrize("key, written, stands", [
        ("live_poll_ms", "500", 500), ("plot_ia_max", 80, 80.0), ("live_poll_during_test", 0, False),
        ("log_level", "debug", "DEBUG"), ("marker_lock_px", 12.0, 12), ("ug1_after_stop", -20.0, -20.0)])
    def test_one_that_can_be_read_is_taken(self, folder: Path, key: str, written: object,
                                           stands: object) -> None:
        _write(folder, "app.json", **{key: written})
        assert getattr(load_app_config(), key) == stands and _problems() == []

    @pytest.mark.parametrize("key, written, stands", [
        ("ig2_hw_margin_pct", 95, 90), ("ia_hw_margin_pct", 100, 95), ("marker_lock_px", 12.7, 12),
        # what every stop goes by: a bias the tester has not is none it reaches,
        # and with no bias at all the grid of a tube at rest stands open
        ("ug1_after_stop", -30.0, -24.0), ("ug1_after_stop", 0.0, -24.0), ("ug1_after_stop", 30.0, -24.0),
        # ... and how long a reading keeps it waiting
        ("serial_timeout_s", 5.0, 1.0), ("serial_timeout_s", 0.0, 0.02), ("live_poll_ms", 0, 50)])
    def test_one_that_is_cut_is_named(self, folder: Path, key: str, written: object,
                                      stands: object) -> None:
        _write(folder, "app.json", **{key: written})
        assert getattr(load_app_config(), key) == stands
        assert [(one.key, one.asked, one.stands) for one in _problems()] == [(key, written, stands)]

    def test_no_value_is_no_request(self, folder: Path) -> None:
        """``null``: the port was called None."""
        _write(folder, "app.json", default_com_port=None, live_poll_during_test=None)
        assert load_app_config().default_com_port == "" and load_app_config().live_poll_during_test
        assert _problems() == []

    def test_a_language_there_is_not(self, folder: Path) -> None:
        _write(folder, "app.json", locale="xx")
        assert [(one.key, one.asked, one.stands) for one in _problems()] == [("locale", "xx", "en")]
        _write(folder, "app.json", locale="RU")
        assert _problems() == []

    @pytest.mark.parametrize("key", DATA_DIRS)
    def test_a_folder_that_is_no_name(self, folder: Path, key: str) -> None:
        _write(folder, "app.json", **{key: ["x"]})
        assert [(one.key, one.asked, one.stands) for one in _problems()] == [(key, ["x"], DATA_DIRS[key])]
        assert data_paths.resolve_data_dir(folder.parent, key, DATA_DIRS[key]) == (
            folder.parent / DATA_DIRS[key]).resolve()

    def test_the_limits_of_the_tester(self, folder: Path) -> None:
        """One wrong word took none of the others with it."""
        _write(folder, "device.json", ua_max="300V", ug2_max=250.0, _note="bench")
        limits = config.load_device_limits()
        assert (limits["ua_max"], limits["ug2_max"]) == (config.DEFAULT_LIMITS["ua_max"], 250.0)
        assert [(one.path.name, one.key, one.asked) for one in _problems()] == [
            ("device.json", "ua_max", "300V")]

    def test_the_log_says_it_too(self, folder: Path, caplog: pytest.LogCaptureFixture) -> None:
        _write(folder, "app.json", live_poll_ms="fast")
        with caplog.at_level(logging.WARNING):
            load_app_config()
        assert any("live_poll_ms" in one.getMessage() and "fast" in one.getMessage()
                   for one in caplog.records)


class TestTheLevelOfTheLog:
    """"INF0" passed without a word, and the log was silent up to warnings."""

    @pytest.mark.parametrize("key, stands", [("log_level", "INFO"), ("log_file_level", "DEBUG")])
    @pytest.mark.parametrize("slip", ["INF0", "verbose", 10])
    def test_a_word_that_is_none_is_named(self, folder: Path, key: str, stands: str, slip: object) -> None:
        _write(folder, "app.json", **{key: slip})
        assert getattr(load_app_config(), key) == stands
        assert [(one.key, one.asked, one.stands) for one in _problems()] == [(key, slip, stands)]

    def test_the_file_may_have_that_of_the_console(self, folder: Path) -> None:
        _write(folder, "app.json", log_file_level="")
        assert load_app_config().log_file_level == "" and _problems() == []

    @pytest.mark.parametrize("console, file_, levels", [
        ("info", "Debug", (logging.INFO, logging.DEBUG)), ("ERROR", "", (logging.ERROR, logging.ERROR)),
        ("INF0", "DEBU", (logging.INFO, logging.DEBUG)), (None, None, (logging.INFO, logging.DEBUG))])
    def test_the_log_starts_at_what_the_settings_say(
            self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, console: object, file_: object,
            levels: Tuple[int, int]) -> None:
        (tmp_path / "app.json").write_text(json.dumps({
            "log_file": str(tmp_path / "lm19.log"), "log_level": console, "log_file_level": file_}), encoding="utf-8")
        monkeypatch.setattr(main_module, "_cfg_path", tmp_path / "app.json")
        root = logging.getLogger()
        before, level = list(root.handlers), root.level
        try:
            assert main_module._setup_logging() == ""
            added = [one for one in root.handlers if one not in before]
            assert tuple(one.level for one in added) == levels and root.level == min(levels)
        finally:
            for handler in set(root.handlers) - set(before):
                root.removeHandler(handler)
                handler.close()
            root.setLevel(level)


class TestTheWords:
    """A slip in a word of a list ("latests") passed without a word: the window
    stood on its own choice."""

    @pytest.mark.parametrize("setting", sorted(DEFAULTS_AND_THEIR_REGISTRIES))
    def test_another_one_gives_its_place_to_the_default(self, folder: Path, setting: str) -> None:
        name, key = config_file_and_key(setting)
        for slip in ("latests", ""):
            _write(folder, f"{name}.json", **{key: slip})
            assert getattr(load_app_config(), setting) == getattr(AppConfig(), setting)
            assert [(one.path.name, one.key, one.asked, one.stands) for one in _problems()] == [
                (f"{name}.json", key, slip, getattr(AppConfig(), setting))]
        for word in DEFAULTS_AND_THEIR_REGISTRIES[setting]:
            _write(folder, f"{name}.json", **{key: word})
            assert getattr(load_app_config(), setting) == word and _problems() == []

    @pytest.mark.parametrize("word", sorted(LEGACY_SECTION_MODES))
    def test_one_of_a_file_written_before_is_understood(self, folder: Path, word: str) -> None:
        _write(folder, "health.json", matching_anode=word)
        assert load_app_config().health_matching_anode == word and _problems() == []


class TestTheCalibration:
    """What is written in its file and is not in force: every reading goes
    uncorrected, and the window said so in English behind a sign."""

    @staticmethod
    def _said(folder: Path, monkeypatch: pytest.MonkeyPatch, told: List[tuple],
              start: Callable[[], MainWindow]) -> str:
        monkeypatch.setattr(app_config, "calibration_path", lambda: folder / "calibration.json")
        monkeypatch.setattr(config_text, "calibration_path", lambda: folder / "calibration.json")
        start()
        (kind, text), = told
        assert kind == "warning"
        return text

    def test_a_file_that_is_not_read(self, folder: Path, stores: Path, told: List[tuple],
                                     start: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch) -> None:
        (folder / "calibration.json").write_bytes(b"{ cut")
        text = self._said(folder, monkeypatch, told, start)
        assert str(folder / "calibration.json") in text and t("msg.Config_not_calibrated") in text

    @pytest.mark.parametrize("there", [True, False], ids=["cut", "gone"])
    def test_the_models_of_the_reference(self, folder: Path, stores: Path, told: List[tuple],
                                         start: Callable[[], MainWindow], monkeypatch: pytest.MonkeyPatch,
                                         there: bool) -> None:
        """The reference said of all its tubes that there is no model of them."""
        if there:
            (folder / "tube_params.json").write_bytes(b"{ cut")
        else:
            (folder / "tube_params.json").rename(folder / "elsewhere.json")
        (problem,) = _problems()
        text = self._said(folder, monkeypatch, told, start)
        assert text == t("msg.Config_no_reference_models", file=str(folder / "tube_params.json"),
                         error=problem.why or t("msg.File_no_such_place"))

    def test_a_channel_that_is_no_correction(self, folder: Path, stores: Path, told: List[tuple],
                                             start: Callable[[], MainWindow],
                                             monkeypatch: pytest.MonkeyPatch) -> None:
        good = {"gain": 1.01, "offset": 0.5, "calibrated_at": "2026-06-01"}
        (folder / "calibration.json").write_text(json.dumps({"channels": {
            "ua_read": {**good, "gain": "1,0"}, "ua_set": {**good, "gain": 3.0}, "ug2_read": good}}), encoding="utf-8")
        text = self._said(folder, monkeypatch, told, start)
        assert text == t("msg.Config_channels_not_calibrated", file="calibration.json",
                         channels="UA READ, UA SET")


class TestWhatTheWindowSays:

    def test_of_the_file_of_the_program_where_the_measurements_are_read_from(self, folder: Path) -> None:
        app_json, scan = folder / "app.json", folder / "scan.json"
        (app, other) = config_lines([ConfigProblem(app_json, why="line 7"), ConfigProblem(scan)],
                                    Path("D:/here"))
        assert app == "\n".join([t("msg.Config_file_not_read", file=str(app_json), error="line 7"),
                                 t("msg.Config_folders_of_the_defaults", folder=str(Path("D:/here")))])
        assert other == t("msg.Config_file_missing", file=str(scan))

    def test_the_values_are_one_paragraph(self) -> None:
        problems = [ConfigProblem(Path("a/app.json"), key=key, asked="x", stands=5) for key in "abc"]
        (text,) = config_lines(problems, Path("."))
        assert text.split("\n") == [t("msg.Config_value_not_in_force", file="app.json", name=key,
                                      asked="x", stands=5) for key in "abc"]

    def test_a_long_list_is_cut(self) -> None:
        assert first_lines(["x"] * 12) == ["x"] * 12
        assert first_lines(["x"] * 13) == ["x"] * 12 + ["\u2026"]

    @pytest.mark.parametrize("key", DATA_DIRS)
    def test_each_folder_has_a_name_of_its_own(self, key: str) -> None:
        (text,) = folder_lines([(key, Path("D:/gone"))])
        assert key in text and str(Path("D:/gone")) in text
        assert t(f"msg.folder_{key}") in text and t(f"msg.folder_{key}") != f"msg.folder_{key}"


# ── the start of the program ──

def _start(monkeypatch: pytest.MonkeyPatch) -> MainWindow:
    """The program started by its own ``main``; its window."""
    built: List[MainWindow] = []

    class Window(MainWindow):
        def __init__(self) -> None:
            super().__init__()
            built.append(self)

    monkeypatch.setattr(main_module, "MainWindow", Window)
    monkeypatch.setattr(main_module, "_setup_logging", lambda: "")
    monkeypatch.setattr(main_module, "QApplication", lambda _argv: mock.Mock(exec=lambda: 0))
    for step in ("configure_application", "translate_qt", "UnexpectedErrors", "StopInReach", "EndsFromOutside"):
        monkeypatch.setattr(main_module, step, mock.Mock())
    assert main_module.main() == 0
    return built[0]


@pytest.fixture
def start(monkeypatch: pytest.MonkeyPatch, qapp: Any) -> Iterator[Callable[[], MainWindow]]:
    """Starts the program; its window is closed after the test."""
    windows: List[MainWindow] = []

    def start() -> MainWindow:
        windows.append(_start(monkeypatch))
        return windows[-1]
    yield start
    for window in windows:
        window.close()


class TestTheProgramStarts:

    @pytest.mark.parametrize("content", list(BROKEN.values()), ids=list(BROKEN))
    def test_with_a_broken_file_and_says_so(
            self, folder: Path, stores: Path, told: List[tuple],
            start: Callable[[], MainWindow], content: bytes) -> None:
        (folder / "app.json").write_bytes(content)
        window = start()
        (kind, text), = told
        assert kind == "warning" and str(folder / "app.json") in text
        assert str(stores / "measurements") in text
        assert window.isVisible() and window.lamp_combo.count() > 50

    def test_with_a_word_for_a_number_and_names_it(
            self, folder: Path, told: List[tuple], start: Callable[[], MainWindow]) -> None:
        _write(folder, "app.json", live_poll_ms="fast")
        assert start().app_config.live_poll_ms == 500
        assert told == [("warning", t("msg.Config_value_not_in_force", file="app.json",
                                      name="live_poll_ms", asked="fast", stands=500))]

    def test_and_says_nothing_when_all_is_in_force(
            self, folder: Path, told: List[tuple], start: Callable[[], MainWindow]) -> None:
        start()
        assert told == []

    def test_in_the_language_of_the_file_or_in_english(self, tmp_path: Path) -> None:
        """The language is read as the program is imported, before anything
        could catch an error of it. (Notepad offers "Unicode": the bytes are no
        UTF-8, and the error of that is not the one of a text that is no JSON.)"""
        languages = {b"{": "en", b"[]": "en", b'{"locale": null}': "en", b'{"locale": 5}': "5",
                     b'\xef\xbb\xbf{"locale": "pl"}': "pl", '{"locale": "pl"}'.encode("utf-16"): "en"}
        for number, content in enumerate(languages):
            (tmp_path / f"{number}.json").write_bytes(content)
        said = subprocess.run([sys.executable, "-c", (
            "import importlib, pathlib, sys\n"
            "real, files = pathlib.Path.read_text, sorted(pathlib.Path(sys.argv[1]).glob('*.json'))\n"
            "def read(path, *a, **k):\n"
            "    own = path.parts[-2:] == ('config', 'app.json')\n"
            "    return real(files[0] if own else path, *a, **k)\n"
            "pathlib.Path.read_text = read\n"
            "import app.main as m\n"
            "while files:\n"
            "    m._setup_logging(); print('started in', m._locale); files.pop(0)\n"
            "    if files: importlib.reload(m)\n"), str(tmp_path)],
            cwd=PROGRAM, capture_output=True, text=True, timeout=60)
        started = [line.split()[-1] for line in said.stdout.splitlines() if line.startswith("started in")]
        assert started == list(languages.values()), said.stderr[-500:]

    def test_where_the_log_cannot_be_written(
            self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        (tmp_path / "a file").write_text("", encoding="utf-8")
        (tmp_path / "app.json").write_text(json.dumps(
            {"log_file": str(tmp_path / "a file" / "lm19.log")}), encoding="utf-8")
        monkeypatch.setattr(main_module, "_cfg_path", tmp_path / "app.json")
        root = logging.getLogger()
        before, level = list(root.handlers), root.level
        try:
            assert "a file" in main_module._setup_logging()
        finally:
            for handler in set(root.handlers) - set(before):
                root.removeHandler(handler)
            root.setLevel(level)

    def test_and_the_sign_of_the_warnings_has_it(
            self, folder: Path, told: List[tuple], start: Callable[[], MainWindow],
            monkeypatch: pytest.MonkeyPatch) -> None:
        real = main_module.main

        def main() -> int:
            monkeypatch.setattr(main_module, "_setup_logging", lambda: "the log is not written")
            return real()
        monkeypatch.setattr(main_module, "main", main)
        assert start().warning_indicator.told["startup"][0] == "the log is not written"


# ── a folder that cannot be reached ──

@pytest.fixture
def gone(stores: Path) -> Callable[..., Dict[str, Path]]:
    """Puts these folders of the data where nothing can be made: what a drive
    that is not there is to the program (below a file no folder is made)."""
    (stores / "a file").write_text("", encoding="utf-8")
    (stores / "config").mkdir(exist_ok=True)
    data_paths._reset_warning_cache()

    def put(*keys: str) -> Dict[str, Path]:
        there = {key: (stores / "a file" / key).resolve() for key in keys}
        (stores / "config" / "app.json").write_text(
            json.dumps({key: str(path) for key, path in there.items()}), encoding="utf-8")
        return there
    return put


class TestAFolderThatCannotBeReached:

    def test_the_stores_are_empty_and_nothing_falls(self, gone: Callable) -> None:
        there = gone(*DATA_DIRS)
        assert dict(unreachable_folders()) == there
        assert list_measurement_entries() == [] and list_health_entries("EL84") == []
        assert list_type_refs("EL84") == [] and load_type_ref("EL84", "x") is None
        assert load_personal_baseline("EL84", "L1") is None

    def test_a_folder_that_can_is_not_named(self, gone: Callable, stores: Path) -> None:
        gone(HEALTH_REFS_KEY)
        assert [key for key, _path in unreachable_folders()] == [HEALTH_REFS_KEY]
        gone()
        assert unreachable_folders() == []
        # (what was not there has been made, as ever)
        assert all((stores / default).is_dir() for default in DATA_DIRS.values())

    def test_the_log_names_it_once(self, gone: Callable, caplog: pytest.LogCaptureFixture) -> None:
        there = gone(MEASUREMENTS_KEY)
        with caplog.at_level(logging.WARNING, logger="lm19.data_paths"):
            for _ in range(3):
                list_measurement_entries()
        assert [str(there[MEASUREMENTS_KEY]) in one.getMessage() for one in caplog.records] == [True]

    @pytest.mark.parametrize("key", DATA_DIRS)
    def test_the_program_starts_and_names_it(
            self, folder: Path, gone: Callable, told: List[tuple],
            start: Callable[[], MainWindow], key: str) -> None:
        """Two of the three kept the window from being built."""
        there = gone(key)
        start()
        assert told == [("warning", folder_lines([(key, there[key])])[0])]

    def test_the_button_that_reads_the_measurements_answers(
            self, gone: Callable, told: List[tuple], stores: Path) -> None:
        """An empty table is no answer. And it reads them, once they are back."""
        there = gone(MEASUREMENTS_KEY, HEALTH_MEASUREMENTS_KEY)
        tab = CompareTab()
        (button,) = [button for button in tab.findChildren(QPushButton)
                     if button.text() == t("compare.Reload_measurements")]
        button.click()
        assert told == [("warning", folder_lines([(MEASUREMENTS_KEY, there[MEASUREMENTS_KEY])])[0])]
        gone()
        measurements.save_measurement("EL84", "L1", {
            "timestamp": "2026-12-01T10:00:00", "tube_type": "EL84", "lamp_id": "L1", "name": "x",
            "points": [{"ua": ua, "ug1": -7.3, "ia": 40.0} for ua in (150.0, 250.0)]})
        button.click()
        assert len(told) == 1 and tab.table.rowCount() == 1

    def test_the_button_that_reads_the_history_answers(
            self, gone: Callable, told: List[tuple]) -> None:
        tab = make_health_tab()
        there = gone(HEALTH_MEASUREMENTS_KEY, MEASUREMENTS_KEY)
        tab.history.reload_btn.click()
        assert told == [("warning", folder_lines(
            [(HEALTH_MEASUREMENTS_KEY, there[HEALTH_MEASUREMENTS_KEY])])[0])]

    def test_the_reference_says_why_it_counts_no_records(self, gone: Callable) -> None:
        from app.tube_browser import TubeBrowser, load_reference_data
        there = gone(MEASUREMENTS_KEY)
        browser = TubeBrowser(load_reference_data())
        assert browser.problems_label.text() == folder_lines(list(there.items()))[0]
        assert not browser.problems_label.isHidden()
        gone()
        browser.set_data(load_reference_data())
        assert browser.problems_label.isHidden()
