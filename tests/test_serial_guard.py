"""A test cannot open a real serial port (tests/_serial_guard.py).

A tester under high voltage, or another instrument of the bench, may stand
behind any port of the machine the suite runs on. The pins below prove the
guard is installed in every test process, that the program's own way to a
real port is refused, that the simulated port still opens, and that a
refusal the program swallowed still fails the test that caused it.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Iterator

import pytest
import serial

from lm19.constants import SIMULATED_PORT
from lm19.protocol import LM19Serial
from tests import _serial_guard

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# A name a real port could have but no machine of the bench has: were the
# guard lost, pyserial would answer "no such port" instead of driving an
# instrument that stands behind a low port number.
A_REAL_PORT = "COM255"
# A nested pytest run with the test configuration of the project: its
# start-up imports Qt and the program, seconds on an idle machine.
_NESTED_RUN_LIMIT_S = 120

_SWALLOWING_TEST = '''
import serial


def test_swallows_the_refusal():
    try:
        serial.Serial("COM255")
    except Exception:
        pass
'''


@pytest.fixture
def forget_the_attempts() -> Iterator[None]:
    """The pins below ask for a port on purpose: the check after the test
    must not count it against them."""
    yield
    _serial_guard.attempts.clear()


class TestARealPortIsRefused:
    def test_the_guard_is_installed_in_this_process(self) -> None:
        assert _serial_guard.installed()

    def test_pyserial_refuses_it(self, forget_the_attempts: None) -> None:
        with pytest.raises(_serial_guard.RealPortRefused, match=A_REAL_PORT):
            serial.Serial(A_REAL_PORT)
        assert _serial_guard.attempts == [A_REAL_PORT]

    def test_the_program_cannot_open_one(
            self, forget_the_attempts: None) -> None:
        client = LM19Serial(A_REAL_PORT)
        with pytest.raises(_serial_guard.RealPortRefused):
            client.open()
        assert not client.is_open()
        assert _serial_guard.attempts == [A_REAL_PORT]

    def test_a_port_built_without_a_name_is_not_an_attempt(self) -> None:
        """pyserial builds a port object without opening it when no name
        is given: nothing is asked for, nothing is refused."""
        port = serial.Serial()
        assert not port.is_open
        assert _serial_guard.attempts == []

    def test_the_simulated_port_still_opens(self) -> None:
        client = LM19Serial(SIMULATED_PORT)
        client.open()
        try:
            assert client.is_open()
        finally:
            client.close()
        assert _serial_guard.attempts == []


class TestASwallowedRefusalStillFails:
    def test_the_check_fails_after_an_attempt(
            self, forget_the_attempts: None) -> None:
        _serial_guard.attempts.append(A_REAL_PORT)
        with pytest.raises(AssertionError, match=A_REAL_PORT):
            _serial_guard.raise_if_asked()
        assert _serial_guard.attempts == []

    def test_the_check_is_quiet_without_one(self) -> None:
        # vacuity-ok: without a refusal the check is silent (its other
        # side is pinned beside it)
        _serial_guard.raise_if_asked()

    @pytest.mark.timeout(_NESTED_RUN_LIMIT_S)
    def test_the_test_configuration_fails_a_test_that_swallowed_it(
            self, tmp_path: Path) -> None:
        """End to end: a test that catches the refusal and goes on, run
        with the test configuration of the project, errors at teardown."""
        test_file = tmp_path / "test_swallowing.py"
        test_file.write_text(_SWALLOWING_TEST, encoding="utf-8")
        env = {k: v for k, v in os.environ.items()
               if not k.startswith("PYTEST_XDIST")}
        done = subprocess.run(
            [sys.executable, "-m", "pytest", "-p", "tests.conftest",
             "-n", "0", "-q", "-p", "no:cacheprovider",
             "--rootdir", str(tmp_path), str(test_file)],
            cwd=PROJECT_ROOT, env=env, capture_output=True, text=True,
            timeout=_NESTED_RUN_LIMIT_S)
        out = done.stdout + done.stderr
        assert done.returncode != 0, out
        assert "1 passed, 1 error" in out, out
        assert "tried to open a real serial port" in out, out
