"""``-n auto``: one test worker per physical core of the machine, less one
kept for the person at it (tests/_workers.py, hook in tests/conftest.py).
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Optional

import pytest

import tests.conftest as conftest
from tests._workers import (
    CORES_KEPT_FOR_THE_USER, MIN_WORKERS, physical_cores, worker_count)

ROOT = Path(__file__).resolve().parents[1]
_RUN_TIMEOUT_S = 120
_XDIST_ENV_PREFIX = "PYTEST_XDIST"
_AUTO = "auto"
_LOGICAL = "logical"
_ENV_OVERRIDE = "PYTEST_XDIST_AUTO_NUM_WORKERS"
_WMI_CORES = ("(Get-CimInstance Win32_Processor | Measure-Object "
              "-Property NumberOfCores -Sum).Sum")


class TestTheCount:
    @pytest.mark.parametrize("physical, logical, expected", [
        (4, 8, 3),          # this kind of machine: one core kept
        (16, 32, 15),
        (2, 4, 1),
        (1, 2, MIN_WORKERS),
        (None, 8, 7),       # cores unknown: logical processors stand in
        (None, None, MIN_WORKERS),
    ])
    def test_one_per_physical_core_less_one(
            self, physical: Optional[int], logical: Optional[int],
            expected: int) -> None:
        assert worker_count(physical, logical) == expected
        if physical:
            assert expected == max(MIN_WORKERS,
                                   physical - CORES_KEPT_FOR_THE_USER)


@pytest.mark.skipif(os.name != "nt", reason="counted through the Windows API")
@pytest.mark.timeout(_RUN_TIMEOUT_S)
class TestThePhysicalCores:
    def test_they_are_what_the_machine_reports(self) -> None:
        done = subprocess.run(
            ["powershell", "-NoProfile", "-Command", _WMI_CORES],
            capture_output=True, text=True, timeout=_RUN_TIMEOUT_S,
            check=True)
        cores = physical_cores()
        assert cores == int(done.stdout.strip())
        assert 1 <= cores <= os.cpu_count()


class TestTheHook:
    @staticmethod
    def _config(numprocesses: str) -> SimpleNamespace:
        return SimpleNamespace(option=SimpleNamespace(
            numprocesses=numprocesses))

    def test_auto_is_the_count_of_this_machine(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(_ENV_OVERRIDE, raising=False)
        assert (conftest.pytest_xdist_auto_num_workers(self._config(_AUTO))
                == worker_count(physical_cores(), os.cpu_count()))

    def test_logical_and_the_override_keep_their_meaning(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv(_ENV_OVERRIDE, raising=False)
        assert conftest.pytest_xdist_auto_num_workers(
            self._config(_LOGICAL)) is None
        monkeypatch.setenv(_ENV_OVERRIDE, "2")
        assert conftest.pytest_xdist_auto_num_workers(
            self._config(_AUTO)) is None


def _inner_env() -> Dict[str, str]:
    return {key: value for key, value in os.environ.items()
            if not key.startswith(_XDIST_ENV_PREFIX)
            and key != _ENV_OVERRIDE}


@pytest.mark.timeout(_RUN_TIMEOUT_S)
def test_a_run_with_auto_starts_that_many_workers() -> None:
    expected = worker_count(physical_cores(), os.cpu_count())
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider",
         "tests/test_low_priority.py", "-n", _AUTO],
        cwd=ROOT, env=_inner_env(), capture_output=True, text=True,
        timeout=_RUN_TIMEOUT_S)
    assert f"created: {expected}/{expected} workers" in done.stdout, \
        done.stdout
