"""Pytest session hooks.

xdist + Qt on Windows: worker processes hang on shutdown because Qt
C-code holds the GIL while waiting on thread/event-loop cleanup, so a
daemon thread inside the worker can't force-exit it. This is a known
issue (pytest-xdist#620, pytest-qt#225 and pytest-qt#382, execnet gateway shutdown).

The community-accepted fallback is to kill zombie workers externally
from the master process after pytest_sessionfinish — by then all results
are already collected, so it's safe.

Guards:
- Only on Windows (other platforms don't have this hang).
- Only on successful exit (non-zero means something real crashed; we
  don't want the reaper to mask that).
- Only in master process (workers skip).
"""
from __future__ import annotations

import codecs
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Dict, Iterator, List, Optional, Tuple

import pytest

# Tests that start LTspice: the mark, the refusal of an unmarked start,
# the parallel run that leaves them out, their time limit -- see
# tests/_ltspice_guard.py. The hooks are picked up here by their names.
from tests._ltspice_guard import (  # noqa: F401
    install as _install_ltspice_guard,
    pytest_collection_modifyitems,  # noqa: F401
    pytest_runtest_makereport,  # noqa: F401
    pytest_runtest_protocol,  # noqa: F401
    pytest_terminal_summary,  # noqa: F401
    pytest_testnodedown,  # noqa: F401
)
# The garbage collector runs in a test process only after a test, in the
# way Qt survives, and a widget a test left is deleted -- see
# tests/_closed_windows.py (the import switches the automatic collector
# off). The hooks are picked up here by their names.
from tests._closed_windows import (  # noqa: F401
    pytest_collection_finish,  # noqa: F401
    pytest_fixture_post_finalizer,  # noqa: F401
    pytest_fixture_setup,  # noqa: F401
    pytest_runtest_teardown,  # noqa: F401
)
from tests._at_the_window import questions, tester, told  # noqa: F401
from tests._main_window import main_window
from tests._plots import line_renderer
from tests._workers import physical_cores, worker_count
# The measurements, the calibration and the look of the operator are out of
# the reach of the tests from here on -- see tests/_operator_files.py.
from tests import _operator_files
# A test may not open a real serial port, nor a box nobody answers -- see
# tests/_serial_guard.py and tests/_dialog_guard.py.
from tests import _dialog_guard, _serial_guard

if TYPE_CHECKING:
    from PySide6.QtWidgets import QApplication

    from app.main_window import MainWindow
    from app.plotting import PlotRenderer
    from lm19.tube_model_base import TubeModelProtocol

_install_ltspice_guard()
_serial_guard.install()
_dialog_guard.install()
_operator_files.install()

# xdist's own meanings, kept: "-n logical" and the environment override.
_XDIST_LOGICAL = "logical"
_XDIST_AUTO_ENV = "PYTEST_XDIST_AUTO_NUM_WORKERS"


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_auto_num_workers(config: pytest.Config) -> Optional[int]:
    """``-n auto``: one worker per physical core, less one kept for the
    person at the machine (tests/_workers.py)."""
    if (config.option.numprocesses == _XDIST_LOGICAL
            or os.environ.get(_XDIST_AUTO_ENV)):
        return None
    return worker_count(physical_cores(), os.cpu_count())

# Headless Qt for the whole session. conftest is imported by pytest before any
# test module, so this runs before Qt is first imported — covering every UI
# test centrally (offscreen Qt is the project test convention): a test
# module sets nothing.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

# A headless Qt has to be told where the fonts are. The offscreen platform
# builds its font database with FreeType, which scans no system directory of
# its own, so without this the database is EMPTY: every string is laid out
# with fallback metrics (uniform, about twice too wide) and painted as empty
# boxes. Nothing fails loudly -- a pixmap or a PDF produced in the session
# simply carries no readable text, and layout pins measure the wrong widths.
# Guarded by tests/test_headless_fonts.py.
_SYSTEM_FONT_DIRS = (
    Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts",
    Path("/usr/share/fonts"),
    Path("/System/Library/Fonts"),
)
if not os.environ.get("QT_QPA_FONTDIR"):
    for _font_dir in _SYSTEM_FONT_DIRS:
        if _font_dir.is_dir():
            os.environ["QT_QPA_FONTDIR"] = str(_font_dir)
            break


_WORKER_REAP_DELAY_SEC = 2.0

# The operator's own measurements and the references made of them. Nothing
# in a test run may touch them: they are real measurements of real tubes,
# not fixtures, and a test that writes there mixes synthetic data into them
# silently -- which is exactly how 38 simulated files once ended up in the
# store. Fingerprinted at the start of the session and compared at the end,
# so the leak is reported by the run that caused it instead of being
# discovered months later.
_USER_DATA_DIRS = ("measurements", "health_measurements", "config/health_refs")
# ... and the files the program starts from: the settings, the calibration
# of the tester on the bench, the look, the texts. No test writes them
# either; one that did would change how the tester sets its voltages.
_OPERATOR_FILE_DIRS = ("config", "locales")
_user_data_fingerprint: dict = {}


def _fingerprint_user_data(root: Optional[Path] = None) -> dict:
    """Name, size and modification time of every file in the stores and
    in the files the program starts from, and the folders by name: an
    empty one is a trace too."""
    root = root or Path(__file__).resolve().parents[1]
    out: dict = {}
    for name in _USER_DATA_DIRS + _OPERATOR_FILE_DIRS:
        directory = root / name
        if not directory.is_dir():
            continue
        for path in directory.rglob("*"):
            stat = path.stat()
            out[str(path.relative_to(root))] = (
                (stat.st_size, stat.st_mtime_ns) if path.is_file() else None)
    return out


def pytest_sessionstart(session):
    if hasattr(session.config, "workerinput"):
        return
    _user_data_fingerprint.update(_fingerprint_user_data())


@pytest.fixture()
def window(qapp: "QApplication") -> Iterator["MainWindow"]:
    """The main window of the program, closed after the test."""
    with main_window() as built:
        yield built


@pytest.fixture(scope="session", autouse=True)
def _an_application(qapp: "QApplication") -> None:
    """A widget built with none ends the whole process, and says nothing of
    why. A file that forgot to ask for one passed behind another that had, and
    fell when it was run by itself."""


@pytest.fixture()
def no_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    """The waits of the program take no time of ours, and go by on the clock
    it looks at: what waits until a time has come, comes to it."""
    now, waited = time.monotonic, [0.0]

    def sleep(seconds: float) -> None:
        waited[0] += max(seconds, 0.0)

    monkeypatch.setattr("time.sleep", sleep)
    monkeypatch.setattr("time.monotonic", lambda: now() + waited[0])


@pytest.fixture()
def renderer(qapp: "QApplication") -> "PlotRenderer":
    """A renderer on real plots of lines."""
    return line_renderer()


@pytest.fixture()
def written(tmp_path: Path) -> Callable[..., str]:
    """Writes a text into a new file of the test's own folder; its name."""
    def write(content: str, suffix: str = ".txt", *, with_bom: bool = False) -> str:
        path = tmp_path / f"written_{len(list(tmp_path.iterdir()))}{suffix}"
        path.write_bytes((codecs.BOM_UTF8 if with_bom else b"") + content.encode("utf-8"))
        return str(path)
    return write


@pytest.fixture(scope="module")
def el84() -> "Tuple[TubeModelProtocol, List[Dict]]":
    """The model of an EL84 and the curves generated by it. (A file that needs
    another grid, another model of one, has its own.)"""
    from lm19.tube_sim import quick_pentode
    return quick_pentode("EL84")


@pytest.fixture(scope="session", autouse=True)
def _the_files_of_wider_fixtures(tmp_path_factory: pytest.TempPathFactory) -> None:
    """What a fixture of a class, a module or the run finds in the place of
    the files of the operator: it is made before the folder of the test."""
    _operator_files.move_to(tmp_path_factory.getbasetemp() / "operator" / "wider")


@pytest.fixture(autouse=True)
def _the_files_of_the_test_not_of_the_operator(
        _the_files_of_wider_fixtures: None,
        tmp_path_factory: pytest.TempPathFactory,
        request: pytest.FixtureRequest) -> Iterator[Path]:
    """The test has a folder of its own for them, made when something is
    saved."""
    wider = _operator_files.folder()
    own = (tmp_path_factory.getbasetemp() / "operator"
           / str(abs(hash(request.node.nodeid))))
    _operator_files.move_to(own)
    yield own
    _operator_files.move_to(wider)


@pytest.fixture()
def stores(_the_files_of_the_test_not_of_the_operator: Path) -> Path:
    """The folder the program keeps the measurements, the Health records and
    the references of the test in."""
    _the_files_of_the_test_not_of_the_operator.mkdir(parents=True, exist_ok=True)
    return _the_files_of_the_test_not_of_the_operator


@pytest.fixture(autouse=True)
def _no_real_serial_port() -> Iterator[None]:
    """A refused open fails the test even when the program swallowed the
    refusal into a dialog (tests/_serial_guard.py)."""
    _serial_guard.attempts.clear()
    yield
    _serial_guard.raise_if_asked()


@pytest.fixture(autouse=True)
def _no_box_without_an_answer() -> Iterator[None]:
    """A box nobody answers fails the test even when the slot that opened it
    was called by Qt (tests/_dialog_guard.py)."""
    _dialog_guard.shown.clear()
    yield
    _dialog_guard.raise_if_shown()


def _describe_user_data_changes() -> list:
    """What the run added, removed or rewrote in the stores."""
    if not _user_data_fingerprint:
        return []
    after = _fingerprint_user_data()
    before = _user_data_fingerprint
    added = sorted(set(after) - set(before))
    removed = sorted(set(before) - set(after))
    rewritten = sorted(name for name in set(before) & set(after)
                       if before[name] != after[name])
    return ([f"added:     {name}" for name in added]
            + [f"removed:   {name}" for name in removed]
            + [f"rewritten: {name}" for name in rewritten])


def pytest_sessionfinish(session, exitstatus):
    if hasattr(session.config, "workerinput"):
        return

    changed = _describe_user_data_changes()
    if changed:
        print("\nTHE RUN TOUCHED THE OPERATOR'S MEASUREMENTS:", flush=True)
        for line in changed:
            print(f"  {line}", flush=True)
        print("  A test must point the store at a temporary directory "
              "(monkeypatch _root) before saving.", flush=True)
        session.exitstatus = 1

    if sys.platform != "win32":
        return
    if int(exitstatus) != 0:
        return
    # Only the session pytest runs reaps. A test that calls this hook to
    # prove the report above runs inside a worker, whose own children are
    # other tests' subprocesses: reaping there kills them mid-test.
    if not isinstance(session, pytest.Session):
        return

    master_pid = os.getpid()

    def _reap_children():
        time.sleep(_WORKER_REAP_DELAY_SEC)
        children = f"ParentProcessId={master_pid} and Name='python.exe'"
        # (the first is gone from the later versions of Windows)
        subprocess.run(
            ["wmic", "process", "where", children, "call", "terminate"] if shutil.which("wmic") else
            ["powershell", "-NoProfile", "-Command",
             f'Get-CimInstance Win32_Process -Filter "{children}" | Invoke-CimMethod -MethodName Terminate'],
            check=False,
            capture_output=True,
            timeout=10,
        )

    threading.Thread(target=_reap_children, daemon=True).start()
