"""tools/run_suite.py: everything in parallel first, then the tests that
start LTspice on one process; both below normal; the first non-zero exit
code comes back."""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import pytest

from tests._ltspice_guard import LTSPICE_MARK

ROOT = Path(__file__).resolve().parents[1]
OPTIONS = ["-q", "-p", "no:cacheprovider"]
FAILED_CODE = 1


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


runner = _load("run_suite", ROOT / "tools" / "run_suite.py")
low_priority = sys.modules["low_priority"]


def _spy(codes: Sequence[int]) -> Tuple[List[Dict[str, Any]], Any]:
    calls: List[Dict[str, Any]] = []
    answers = iter(codes)

    def call(command: List[str], **kwargs: Any) -> int:
        calls.append({"command": list(command), **kwargs})
        return next(answers)

    return calls, call


class TestTheSteps:
    def test_everything_first_then_the_ltspice_tests_on_one_process(
            self) -> None:
        (first_title, first), (second_title, second) = runner.steps(OPTIONS)
        base = [sys.executable, "-m", "pytest", runner.TESTS, *OPTIONS]
        assert first_title == runner.PARALLEL_STEP
        assert first == base
        assert second_title == runner.LTSPICE_STEP
        assert second == base + ["-m", LTSPICE_MARK, "-n", "0"]

    def test_the_second_step_keeps_its_own_selection(self) -> None:
        """pytest takes the last of a repeated option: the step's own
        selection and process count come after the caller's."""
        _, (_, second) = runner.steps(["-n", "4", "-m", "smoke"])
        assert second[-4:] == ["-m", LTSPICE_MARK, "-n", "0"]


class TestTheRun:
    def test_both_steps_run_below_normal_from_the_project(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls, call = _spy([0, 0])
        monkeypatch.setattr(runner.subprocess, "call", call)
        assert runner.main(OPTIONS) == 0
        assert [c["command"] for c in calls] == [
            command for _, command in runner.steps(OPTIONS)]
        for recorded in calls:
            assert recorded["cwd"] == runner.ROOT
            for key, value in low_priority.below_normal().items():
                assert recorded[key] == value
        if os.name == "nt":
            assert all(c["creationflags"]
                       == subprocess.BELOW_NORMAL_PRIORITY_CLASS
                       for c in calls)

    @pytest.mark.parametrize("codes, expected", [
        ((FAILED_CODE, 0), FAILED_CODE),
        ((0, FAILED_CODE), FAILED_CODE),
        ((5, FAILED_CODE), 5),
    ])
    def test_the_first_failure_is_the_answer_and_both_steps_run(
            self, monkeypatch: pytest.MonkeyPatch, codes: Tuple[int, int],
            expected: int) -> None:
        calls, call = _spy(codes)
        monkeypatch.setattr(runner.subprocess, "call", call)
        assert runner.main(OPTIONS) == expected
        assert len(calls) == 2
