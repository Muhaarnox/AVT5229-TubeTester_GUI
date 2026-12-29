"""Nothing automated may save into the operator's measurement stores.

The application saves every scan and every Health result by itself, so
anything that drives it writes measurements as a side effect. Those
stores hold real measurements of real tubes; simulated runs mixed into
them are not distinguishable at a glance, and once mixed they stay.

Two guards:

* the test session fingerprints both stores and reports any change at
  the end of the run (``conftest``), which catches a test that forgets
  to redirect its store;
* this file pins the scripted application run, which cannot be caught
  that way because it is not a test -- it redirects both stores before
  the window exists, and the pin fails if either redirect, or the order,
  is lost.
"""
from __future__ import annotations

import ast
import logging
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Dict, List, Optional

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Imported when the file is collected, before any test runs: the tab takes
# the calibration path function by name.
import app.calibration_tab as calibration_tab
from lm19 import app_config
from lm19.calibration import CalibrationData
from tests import _operator_files
from tests._operator_files import REAL_CALIBRATION_PATH, REAL_VIEW_CONFIG_PATH

DRIVER = PROJECT_ROOT / "tools" / "sim_gui_check.py"
CONFTEST = Path(__file__).resolve().parent / "conftest.py"
# The stores, by the module whose ``_root`` resolves them.
REDIRECTED = ("measurements", "health_measurements", "health_refs")
# ... and the folders they write into
GUARDED = ("measurements", "health_measurements", "config/health_refs")
REFERENCES = GUARDED[-1]
# The files the program starts from, which no test writes either.
STARTED_FROM = ("config", "locales")
WINDOW_CLASS = "MainWindow"
# A path that cannot exist in a store: the guard must report it as
# missing, which is how the wiring is proved without writing one.
_PHANTOM = "measurements/__never_written__/phantom.json"


@pytest.fixture
def conftest(pytestconfig: pytest.Config) -> ModuleType:
    """The conftest pytest itself loaded. Importing it by name would load
    a second copy with a fingerprint of its own, and the tests below would
    prove the copy instead of the guard of the run."""
    for plugin in pytestconfig.pluginmanager.get_plugins():
        path = getattr(plugin, "__file__", None)
        if path and Path(path).resolve() == CONFTEST:
            return plugin
    pytest.fail("pytest did not load tests/conftest.py")


class _Starts:
    """Stands for ``threading.Thread``: counts the threads started."""

    started: List[object] = []

    def __init__(self, target: object = None, daemon: bool = False) -> None:
        self.target = target

    def start(self) -> None:
        _Starts.started.append(self.target)


def _hook_reaps(conftest: ModuleType, session: object,
                monkeypatch: pytest.MonkeyPatch) -> int:
    """How many reaper threads the end-of-session hook starts."""
    _Starts.started = []
    monkeypatch.setattr(conftest, "threading", SimpleNamespace(Thread=_Starts))
    monkeypatch.setattr(conftest, "_user_data_fingerprint", {})
    conftest.pytest_sessionfinish(session, 0)
    return len(_Starts.started)


def _driver_main() -> ast.FunctionDef:
    tree = ast.parse(DRIVER.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "main":
            return node
    pytest.fail("the driver has no main()")


def _redirect_lines(main: ast.FunctionDef) -> dict:
    """Line of each ``<module>._root = ...`` assignment in main()."""
    found: dict = {}
    for node in ast.walk(main):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if (isinstance(target, ast.Attribute)
                    and target.attr == "_root"
                    and isinstance(target.value, ast.Name)):
                found[target.value.id] = node.lineno
    return found


def _window_line(main: ast.FunctionDef) -> Optional[int]:
    for node in ast.walk(main):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == WINDOW_CLASS):
            return node.lineno
    return None


class TestTheScriptedRunKeepsOutOfTheStores:
    def test_the_stores_are_redirected(self):
        found = _redirect_lines(_driver_main())
        missing = [name for name in REDIRECTED if name not in found]
        assert not missing, f"not redirected: {missing}"

    def test_the_redirect_happens_before_the_window_exists(self):
        """A window built first would resolve the real directories."""
        main = _driver_main()
        found = _redirect_lines(main)
        window_line = _window_line(main)
        assert window_line is not None, "the driver builds no window"
        for name in REDIRECTED:
            assert found[name] < window_line, (
                f"{name} is redirected after the window is built")

    def test_the_target_is_under_the_output_directory(self):
        """Redirected somewhere of the run, not to another real store."""
        source = DRIVER.read_text(encoding="utf-8")
        assert "args.out / DATA_SUBDIR" in source, (
            "the store of the run is not taken from --out")


class TestTheSessionGuardIsArmed:
    """The fingerprint guard must be present and must see the stores."""

    def test_the_guard_covers_the_stores_and_the_references(self, conftest):
        assert set(conftest._USER_DATA_DIRS) == set(GUARDED)
        # ... and the names are those the modules write into
        assert [Path(name).name for name in GUARDED] == list(REDIRECTED)
        assert (PROJECT_ROOT / REFERENCES).parent.is_dir()

    def test_the_guard_covers_the_files_the_program_starts_from(
            self, conftest):
        assert set(conftest._OPERATOR_FILE_DIRS) == set(STARTED_FROM)
        for name in STARTED_FROM:
            assert (PROJECT_ROOT / name).is_dir(), name

    def test_it_notices_a_rewritten_setting(self, conftest, tmp_path,
                                            monkeypatch):
        """The calibration of the tester, rewritten, is a change too."""
        settings = tmp_path / "config"
        settings.mkdir()
        target = settings / "calibration.json"
        target.write_text("{}", encoding="utf-8")
        monkeypatch.setattr(conftest, "_USER_DATA_DIRS", ())

        before = conftest._fingerprint_user_data(tmp_path)
        target.write_text('{"ua": {}}', encoding="utf-8")
        after = conftest._fingerprint_user_data(tmp_path)
        name = str(target.relative_to(tmp_path))
        assert before.get(name) != after.get(name), "a rewrite went unnoticed"

    def test_it_notices_a_new_file(self, conftest, tmp_path, monkeypatch):
        """Discriminates a fingerprint that never changes."""
        store = tmp_path / "measurements"
        (store / "EL84").mkdir(parents=True)
        monkeypatch.setattr(conftest, "_USER_DATA_DIRS", ("measurements",))

        before = conftest._fingerprint_user_data(tmp_path)
        (store / "EL84" / "new.json").write_text("{}", encoding="utf-8")
        after = conftest._fingerprint_user_data(tmp_path)
        assert set(after) - set(before), "a new file went unnoticed"

    def test_it_notices_an_empty_folder(self, conftest, tmp_path):
        (tmp_path / REFERENCES).mkdir(parents=True)
        before = conftest._fingerprint_user_data(tmp_path)
        (tmp_path / REFERENCES / "type" / "EL90").mkdir(parents=True)
        after = conftest._fingerprint_user_data(tmp_path)
        assert {Path(name).name for name in set(after) - set(before)} == {"type", "EL90"}

    def test_it_notices_a_rewrite(self, conftest, tmp_path, monkeypatch):
        store = tmp_path / "measurements" / "EL84"
        store.mkdir(parents=True)
        target = store / "one.json"
        target.write_text("{}", encoding="utf-8")
        monkeypatch.setattr(conftest, "_USER_DATA_DIRS", ("measurements",))

        before = conftest._fingerprint_user_data(tmp_path)
        target.write_text('{"points": []}', encoding="utf-8")
        after = conftest._fingerprint_user_data(tmp_path)
        name = str(target.relative_to(tmp_path))
        assert before.get(name) != after.get(name), "a rewrite went unnoticed"


class TestTheGuardReportsAndFailsTheRun:
    """The wiring, proved without writing anything into the stores.

    A seeded fingerprint standing for "before" is compared against the
    real stores as they are now; the difference is whatever the seed
    claims and the disk does not have.
    """

    def test_a_difference_is_described(self, conftest, monkeypatch):
        """The seed names a file the disk does not have: exactly that one
        is reported, as removed."""
        monkeypatch.setattr(conftest, "_user_data_fingerprint",
                            conftest._fingerprint_user_data())
        monkeypatch.setitem(conftest._user_data_fingerprint,
                            _PHANTOM, (1, 1))
        described = conftest._describe_user_data_changes()
        assert described == [f"removed:   {_PHANTOM}"], described

    def test_an_untouched_store_describes_nothing(self, conftest,
                                                  monkeypatch):
        """Negative space: the guard must not cry on a clean run."""
        monkeypatch.setattr(conftest, "_user_data_fingerprint",
                            conftest._fingerprint_user_data())
        assert conftest._describe_user_data_changes() == []

    def test_the_run_is_failed(self, conftest, monkeypatch, capsys):
        """A report that does not fail the run would be a footnote."""

        class _Session:
            exitstatus = 0

            class config:
                pass

        monkeypatch.setattr(conftest, "threading",
                            SimpleNamespace(Thread=_Starts))
        monkeypatch.setattr(conftest, "_user_data_fingerprint",
                            conftest._fingerprint_user_data())
        monkeypatch.setitem(conftest._user_data_fingerprint,
                            _PHANTOM, (1, 1))
        session = _Session()
        conftest.pytest_sessionfinish(session, 0)
        assert session.exitstatus == 1
        assert _PHANTOM in capsys.readouterr().out


@pytest.mark.skipif(sys.platform != "win32",
                    reason="the reaper runs on Windows only")
class TestTheReaperStaysInTheSessionOfTheRun:
    """After a successful run the end-of-session hook stops the workers
    that would not exit. Called from inside a test -- as the report above
    is proved -- it must not: there its own process is a worker, and the
    children it would stop are the subprocesses of other tests."""

    def test_a_test_calling_the_hook_reaps_nothing(self, conftest,
                                                   monkeypatch):
        class _Stand:
            exitstatus = 0

            class config:
                pass

        assert _hook_reaps(conftest, _Stand(), monkeypatch) == 0

    def test_the_session_of_the_run_still_reaps(self, conftest,
                                                monkeypatch):
        """Positive twin: the reaper is kept, only kept in its place."""
        session = object.__new__(pytest.Session)
        session.config = SimpleNamespace()
        assert _hook_reaps(conftest, session, monkeypatch) == 1


def _places() -> Dict[str, Path]:
    """Where the program would look for the files of the operator."""
    return {
        "the calibration": app_config.calibration_path(),
        "the calibration, by a name taken": calibration_tab.calibration_path(),
        "the look": app_config.view_config_path(),
        **{store.__name__: store._root() for store in _operator_files.STORES},
    }


class TestTheFilesOfTheOperatorAreOutOfReach:
    """Every test is pointed away from the calibration of the tester on the
    bench, from the look saved as the default and from the stores: reading
    them would make the suite depend on the bench, writing would change how
    the tester sets its voltages or mix made-up tubes with the real ones."""

    @pytest.fixture(scope="class")
    def seen_by_a_wider_fixture(self) -> Dict[str, Path]:
        return _places()

    def test_the_places_are_those_of_the_test(
            self, tmp_path_factory: pytest.TempPathFactory) -> None:
        base = tmp_path_factory.getbasetemp()
        assert {name: place.is_relative_to(base) for name, place in _places().items()} == {
            name: True for name in _places()}
        assert not REAL_CALIBRATION_PATH().is_relative_to(base)
        assert not REAL_VIEW_CONFIG_PATH().is_relative_to(base)

    def test_a_fixture_of_a_wider_scope_is_kept_away_too(
            self, seen_by_a_wider_fixture: Dict[str, Path],
            tmp_path_factory: pytest.TempPathFactory) -> None:
        """It is made before the folder of the test: a window built for a
        class would read the calibration of the bench."""
        base = tmp_path_factory.getbasetemp()
        for name, place in seen_by_a_wider_fixture.items():
            assert place.is_relative_to(base), name
            assert place != _places()[name], name

    def test_the_folder_is_of_this_test_alone(self, request: pytest.FixtureRequest) -> None:
        assert _operator_files.folder().name == str(abs(hash(request.node.nodeid)))

    def test_the_first_look_finds_a_calibration_of_defaults(
            self, caplog: pytest.LogCaptureFixture) -> None:
        """Defaults, and without the warning of a missing file: the tests
        that build the window would otherwise all carry it."""
        with caplog.at_level(logging.WARNING):
            loaded = CalibrationData.load(app_config.calibration_path())
        assert [r.getMessage() for r in caplog.records
                if r.levelno >= logging.WARNING] == []
        defaults = CalibrationData()
        assert loaded.channels == defaults.channels
        assert loaded.meter_accuracy_pct == defaults.meter_accuracy_pct

    def test_before_any_test_runs_nothing_is_there_and_nothing_is_made(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(_operator_files, "_folder", _operator_files.NO_TEST_YET)
        assert not any(place.exists() for place in _places().values())
        assert not _operator_files.NO_TEST_YET.exists()
