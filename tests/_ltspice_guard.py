"""Tests that start LTspice run one at a time, after everything else.

LTspice solves on as many threads as the machine has logical processors,
and the threads wait for one another actively: beside any other busy
process of the same priority -- another LTspice, a test worker -- a run
that takes seconds alone stalls for minutes. Neither an environment
variable nor a processor mask changes the number of its threads. So:

* a test that starts LTspice carries the ``ltspice`` mark, and starting
  LTspice from a test without it fails that test -- what the mark claims
  is checked against what the test does;
* a run with more than one worker leaves the marked tests out and says
  so at its end; ``tools/run_suite.py`` runs them afterwards, one by one;
* a marked test is given a time limit above LTspice's own deadline, so a
  stalled run is ended by the code that started it, not by the worker
  being shot with LTspice still running.

The hooks are found by name in ``tests/conftest.py``.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import PureWindowsPath
from typing import Any, Dict, List, Optional

import pytest

LTSPICE_MARK = "ltspice"
# Program names LTspice has shipped under: 24 and later, XVII, IV, and
# the bare name a wrapper script would carry.
LTSPICE_PROGRAMS = frozenset({"ltspice.exe", "ltspice", "xviix64.exe",
                              "xviix86.exe", "scad3.exe"})
# Room for the test itself above LTspice's deadline and above the wait
# for a stopped run to exit.
LTSPICE_TEST_MARGIN_S = 30.0

_POPEN_EVENT = "subprocess.Popen"
# The attribute pytest puts on the report of an expected failure.
_EXPECTED_FAILURE = "wasxfail"
_TIMEOUT_MARK = "timeout"
_TIMEOUT_INI = "timeout"
# What a worker of a parallel run reports back to the controller.
_LEFT_OUT_KEY = "ltspice_left_out"
_WORKER_COUNT_KEY = "workercount"
_SINGLE_WORKER = 1

_current: Dict[str, Any] = {"nodeid": None, "marked": False, "refused": []}
_left_out: List[int] = [0]
_installed: List[bool] = [False]


def ltspice_test_timeout_s() -> float:
    """The least time limit of a test that starts LTspice."""
    from lm19.ltspice_verify import LTSPICE_EXIT_WAIT_S, LTSPICE_RUN_TIMEOUT_S

    return LTSPICE_RUN_TIMEOUT_S + LTSPICE_EXIT_WAIT_S + LTSPICE_TEST_MARGIN_S


def _program_of(executable: Any, command: Any) -> str:
    """The program a ``subprocess.Popen`` audit event starts. On Windows
    the event carries the command line already joined into one string."""
    if executable:
        return os.fsdecode(executable)
    if isinstance(command, (str, bytes)):
        line = os.fsdecode(command).lstrip()
        if line.startswith('"'):
            return line[1:].split('"', 1)[0]
        return line.split(None, 1)[0] if line else ""
    items = list(command or ())
    return os.fsdecode(items[0]) if items else ""


def is_ltspice_launch(executable: Any, command: Any) -> bool:
    """Whether a ``subprocess.Popen`` audit event starts LTspice."""
    name = PureWindowsPath(_program_of(executable, command)).name
    return name.lower() in LTSPICE_PROGRAMS


def _refusal(nodeid: str) -> str:
    return (f"{nodeid} starts LTspice without @pytest.mark.{LTSPICE_MARK}: "
            "beside other tests LTspice stalls, so a test that starts it "
            "carries the mark and runs after the rest, one at a time "
            "(tools/run_suite.py)")


def _audit(event: str, args: tuple) -> None:
    if event != _POPEN_EVENT:
        return
    nodeid = _current["nodeid"]
    if nodeid is None or _current["marked"]:
        return
    if not is_ltspice_launch(args[0], args[1]):
        return
    message = _refusal(nodeid)
    _current["refused"].append(message)
    raise RuntimeError(message)


def install() -> None:
    """Watch every process the session starts (once per process: an
    audit hook cannot be removed)."""
    if not _installed[0]:
        sys.addaudithook(_audit)
        _installed[0] = True


def _timeout_of(item: pytest.Item, config: pytest.Config) -> float:
    """The time limit pytest-timeout will give ``item``; infinite when
    it gives none."""
    marker = item.get_closest_marker(_TIMEOUT_MARK)
    value: Optional[Any] = None
    if marker is not None:
        value = marker.kwargs.get(_TIMEOUT_MARK,
                                  marker.args[0] if marker.args else None)
    if value is None:
        try:
            value = config.getini(_TIMEOUT_INI)
        except ValueError:
            return math.inf
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return math.inf
    return seconds if seconds > 0 else math.inf


def _runs_in_parallel(config: pytest.Config) -> bool:
    workerinput = getattr(config, "workerinput", None)
    return (workerinput is not None
            and workerinput.get(_WORKER_COUNT_KEY, _SINGLE_WORKER)
            > _SINGLE_WORKER)


def pytest_collection_modifyitems(config: pytest.Config,
                                  items: List[pytest.Item]) -> None:
    if _runs_in_parallel(config):
        left = [item for item in items
                if item.get_closest_marker(LTSPICE_MARK)]
        if left:
            config.hook.pytest_deselected(items=left)
            items[:] = [item for item in items
                        if not item.get_closest_marker(LTSPICE_MARK)]
        config.workeroutput[_LEFT_OUT_KEY] = len(left)
    floor = ltspice_test_timeout_s()
    for item in items:
        if (item.get_closest_marker(LTSPICE_MARK)
                and _timeout_of(item, config) < floor):
            item.add_marker(pytest.mark.timeout(floor), append=False)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item: pytest.Item, nextitem: Any):
    _current.update(nodeid=item.nodeid,
                    marked=item.get_closest_marker(LTSPICE_MARK) is not None,
                    refused=[])
    yield
    _current.update(nodeid=None, marked=False, refused=[])


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: Any):
    outcome = yield
    report = outcome.get_result()
    # The refusal reaches the test as an exception from Popen; code that
    # swallows it must not turn the refused start into a pass or a skip.
    # A failure, expected or not, is left as it is.
    expected_failure = report.skipped and hasattr(report, _EXPECTED_FAILURE)
    if (report.when != "teardown" and _current["refused"]
            and not report.failed and not expected_failure):
        report.outcome = "failed"
        report.longrepr = _current["refused"][0]
        # pytest does not count a failure that carries this mark (a
        # passing expected failure does): it would show and not fail.
        if hasattr(report, _EXPECTED_FAILURE):
            delattr(report, _EXPECTED_FAILURE)


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node: Any, error: Any) -> None:
    left = getattr(node, "workeroutput", {}).get(_LEFT_OUT_KEY)
    if left:
        _left_out[0] = max(_left_out[0], int(left))


def pytest_terminal_summary(terminalreporter: Any) -> None:
    if _left_out[0]:
        terminalreporter.write_line(
            f"{_left_out[0]} tests that start LTspice were left out of this "
            f"parallel run: tools/run_suite.py runs them afterwards one by "
            f"one (by hand: -m {LTSPICE_MARK} -n 0)", yellow=True, bold=True)
