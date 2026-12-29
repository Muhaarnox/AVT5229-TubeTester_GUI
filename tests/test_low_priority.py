"""tools/low_priority.py: the command it starts, and what that command
starts in turn, run below normal priority; the exit code comes back.

The tool is started at an explicit normal class: the suite itself may
run under the tool, and a child of a below-normal test would be below
normal whatever the tool did.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import List

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "low_priority.py"

# GetPriorityClass() values, see "GetPriorityClass function" of the
# Windows API reference.
BELOW_NORMAL_CLASS = 0x00004000
NORMAL_CLASS = 0x00000020
EXIT_CODE = 3
# A few interpreters start one after another.
_TIMEOUT_S = 60

_REPORT = (
    "import ctypes; from ctypes import wintypes; "
    "k = ctypes.windll.kernel32; "
    "k.GetCurrentProcess.restype = wintypes.HANDLE; "
    "k.GetPriorityClass.argtypes = [wintypes.HANDLE]; "
    "print(k.GetPriorityClass(k.GetCurrentProcess()), flush=True)")
_REPORT_AND_SPAWN = _REPORT + (
    "; import subprocess, sys; "
    "subprocess.call([sys.executable, '-c', sys.argv[1]])")

windows_only = pytest.mark.skipif(
    os.name != "nt", reason="priority classes are a Windows notion")


def _classes(command: List[str]) -> List[int]:
    """Priority classes the processes of ``command`` report, in order."""
    done = subprocess.run(
        command, capture_output=True, text=True, timeout=_TIMEOUT_S,
        check=True, creationflags=subprocess.NORMAL_PRIORITY_CLASS)
    return [int(line) for line in done.stdout.split()]


@windows_only
@pytest.mark.timeout(_TIMEOUT_S)
class TestTheClassOfTheRun:
    def test_the_command_and_what_it_starts_run_below_normal(self) -> None:
        classes = _classes([sys.executable, str(TOOL), sys.executable, "-c",
                            _REPORT_AND_SPAWN, _REPORT])
        assert classes == [BELOW_NORMAL_CLASS, BELOW_NORMAL_CLASS], classes

    def test_without_the_tool_the_same_command_runs_at_normal(self) -> None:
        """The control: the scenario can tell the two classes apart."""
        classes = _classes([sys.executable, "-c", _REPORT_AND_SPAWN,
                            _REPORT])
        assert classes == [NORMAL_CLASS, NORMAL_CLASS], classes


@pytest.mark.timeout(_TIMEOUT_S)
class TestTheCommandItself:
    def test_its_exit_code_comes_back(self) -> None:
        done = subprocess.run(
            [sys.executable, str(TOOL), sys.executable, "-c",
             f"import sys; sys.exit({EXIT_CODE})"],
            capture_output=True, timeout=_TIMEOUT_S)
        assert done.returncode == EXIT_CODE

    def test_without_a_command_it_explains_itself(self) -> None:
        done = subprocess.run([sys.executable, str(TOOL)],
                              capture_output=True, text=True,
                              timeout=_TIMEOUT_S)
        assert done.returncode != 0
        assert "low_priority.py" in done.stderr
