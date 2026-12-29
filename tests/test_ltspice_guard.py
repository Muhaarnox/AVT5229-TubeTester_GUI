"""The ``ltspice`` mark: what it claims is checked against what a test
does, a parallel run leaves marked tests out and says so, a marked test
gets a time limit above LTspice's own deadline (tests/_ltspice_guard.py).
"""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Dict, List

import pytest

import tests._ltspice_guard as guard
from lm19.ltspice_verify import LTSPICE_EXIT_WAIT_S, LTSPICE_RUN_TIMEOUT_S

ROOT = Path(__file__).resolve().parents[1]
# A path no machine has: the start fails after the audit event, so no
# program ever runs.
FAKE_LTSPICE = r"C:\nowhere\at\all\LTspice.exe"
# An inner pytest run with workers starts a few interpreters.
_RUN_TIMEOUT_S = 120
_XDIST_ENV_PREFIX = "PYTEST_XDIST"
_WORKERS = "2"


class TestWhatCountsAsStartingLtspice:
    @pytest.mark.parametrize("command", [
        r'"C:\Program Files\ADI\LTspice\LTspice.exe" -b "D:\x y\a.cir"',
        r"C:\LTspice\LTspice.exe -b a.cir",
        r'"C:\Program Files\LTC\LTspiceXVII\XVIIx64.exe" -b a.cir',
        r"scad3.exe -b a.cir",
        r"C:\TOOLS\LTSPICE.EXE -b a.cir",
    ])
    def test_a_command_line_naming_ltspice(self, command: str) -> None:
        assert guard.is_ltspice_launch(None, command)

    @pytest.mark.parametrize("command", [
        r'"C:\Program Files\ADI\LTspice\python.exe" -c pass',
        r'"C:\Python312\python.exe" -m pytest tests\test_ltspice_verify.py',
        r"wmic process where ParentProcessId=1 call terminate",
        "",
    ])
    def test_a_command_line_naming_something_else(self, command: str) -> None:
        assert not guard.is_ltspice_launch(None, command)

    def test_an_argument_list_and_an_explicit_program(self) -> None:
        assert guard.is_ltspice_launch(None, [Path(FAKE_LTSPICE), "-b"])
        assert guard.is_ltspice_launch(FAKE_LTSPICE, "anything")
        assert not guard.is_ltspice_launch(sys.executable, [FAKE_LTSPICE])

    def test_the_time_limit_of_a_marked_test_covers_a_stalled_run(
            self) -> None:
        limit = guard.ltspice_test_timeout_s()
        assert limit == (LTSPICE_RUN_TIMEOUT_S + LTSPICE_EXIT_WAIT_S
                         + guard.LTSPICE_TEST_MARGIN_S)
        assert limit > LTSPICE_RUN_TIMEOUT_S + LTSPICE_EXIT_WAIT_S


def _inner_env() -> Dict[str, str]:
    """The environment of a pytest run started from inside a test: the
    project importable, nothing of the outer run's workers."""
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(_XDIST_ENV_PREFIX)}
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(ROOT), env.get("PYTHONPATH", "")]))
    return env


def _inner_project(tmp_path: Path) -> Path:
    floor = guard.ltspice_test_timeout_s()
    (tmp_path / "pytest.ini").write_text(textwrap.dedent(f"""\
        [pytest]
        timeout = 10
        markers =
            {guard.LTSPICE_MARK}: starts LTspice
        """), encoding="utf-8")
    (tmp_path / "conftest.py").write_text(textwrap.dedent("""\
        from tests._ltspice_guard import (  # noqa: F401
            install,
            pytest_collection_modifyitems,
            pytest_runtest_makereport,
            pytest_runtest_protocol,
            pytest_terminal_summary,
            pytest_testnodedown,
        )

        install()
        """), encoding="utf-8")
    (tmp_path / "test_inner.py").write_text(textwrap.dedent(f"""\
        import subprocess
        import sys

        import pytest

        FAKE = {FAKE_LTSPICE!r}
        FLOOR = {floor!r}


        def _start():
            with pytest.raises(FileNotFoundError):
                subprocess.Popen([FAKE, "-b", "a.cir"])


        def test_unmarked_start():
            _start()


        def test_unmarked_swallowed_start():
            try:
                subprocess.Popen([FAKE, "-b", "a.cir"])
            except Exception:
                pass


        def test_unmarked_swallowed_then_skipped_start():
            try:
                subprocess.Popen([FAKE, "-b", "a.cir"])
            except Exception:
                pytest.skip("it went another way")


        @pytest.mark.xfail(strict=True, raises=RuntimeError)
        def test_unmarked_expected_failure():
            subprocess.Popen([FAKE, "-b", "a.cir"])


        @pytest.mark.xfail(strict=False)
        def test_unmarked_swallowed_expected_pass():
            try:
                subprocess.Popen([FAKE, "-b", "a.cir"])
            except Exception:
                pass


        def test_unmarked_other_program():
            subprocess.run([sys.executable, "-c", "pass"], check=True)


        @pytest.mark.{guard.LTSPICE_MARK}
        def test_marked_start():
            _start()


        @pytest.mark.{guard.LTSPICE_MARK}
        def test_marked_limit(request):
            assert request.node.get_closest_marker("timeout").args[0] == FLOOR


        @pytest.mark.{guard.LTSPICE_MARK}
        @pytest.mark.timeout(FLOOR * 2)
        def test_marked_own_larger_limit(request):
            assert (request.node.get_closest_marker("timeout").args[0]
                    == FLOOR * 2)


        @pytest.mark.{guard.LTSPICE_MARK}
        @pytest.mark.timeout(FLOOR / 10)
        def test_marked_own_smaller_limit(request):
            assert request.node.get_closest_marker("timeout").args[0] == FLOOR


        @pytest.mark.{guard.LTSPICE_MARK}
        @pytest.mark.timeout(0)
        def test_marked_without_limit(request):
            assert request.node.get_closest_marker("timeout").args[0] == 0
        """), encoding="utf-8")
    return tmp_path


def _run_inner(project: Path, *options: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-rA",
         *options],
        cwd=project, env=_inner_env(), capture_output=True, text=True,
        timeout=_RUN_TIMEOUT_S)


_OUTCOME_WORDS = ("PASSED", "FAILED", "XFAIL", "XPASS", "SKIPPED")
FAILED = "FAILED"
# pytest's exit code when tests failed.
_TESTS_FAILED = 1


def _outcomes(output: str) -> Dict[str, str]:
    """``-rA`` short summary: test name -> its outcome word."""
    found: Dict[str, str] = {}
    for line in output.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] in _OUTCOME_WORDS:
            found[parts[1].split("::")[-1]] = parts[0]
    return found


def _assert_failures_count(done: subprocess.CompletedProcess) -> None:
    """Every failure the summary shows is one pytest counts: in its
    closing line and in its exit code."""
    shown = sum(1 for outcome in _outcomes(done.stdout).values()
                if outcome == FAILED)
    closing = done.stdout.strip().splitlines()[-1]
    assert f"{shown} failed" in closing, done.stdout
    assert done.returncode == _TESTS_FAILED, done.stdout


UNMARKED_OUTCOMES = {
    "test_unmarked_start": FAILED,
    "test_unmarked_swallowed_start": FAILED,
    "test_unmarked_swallowed_then_skipped_start": FAILED,
    "test_unmarked_expected_failure": "XFAIL",
    "test_unmarked_swallowed_expected_pass": FAILED,
    "test_unmarked_other_program": "PASSED",
}
MARKED_OUTCOMES = {
    "test_marked_start": "PASSED",
    "test_marked_limit": "PASSED",
    "test_marked_own_larger_limit": "PASSED",
    "test_marked_own_smaller_limit": "PASSED",
    "test_marked_without_limit": "PASSED",
}


@pytest.mark.timeout(_RUN_TIMEOUT_S)
class TestTheGuardOnASmallProject:
    @pytest.mark.parametrize("workers", ["0", "1"])
    def test_one_process_runs_everything_and_refuses_unmarked_starts(
            self, tmp_path: Path, workers: str) -> None:
        done = _run_inner(_inner_project(tmp_path), "-n", workers)
        assert _outcomes(done.stdout) == {
            **UNMARKED_OUTCOMES, **MARKED_OUTCOMES}, done.stdout
        assert done.stdout.count("starts LTspice without") >= 2, done.stdout
        assert "left out" not in done.stdout
        _assert_failures_count(done)

    def test_a_turned_expected_pass_fails_the_run(
            self, tmp_path: Path) -> None:
        """Alone in its run, so the exit code answers for it alone."""
        done = _run_inner(_inner_project(tmp_path), "-n", "0", "-k",
                          "test_unmarked_swallowed_expected_pass")
        assert _outcomes(done.stdout) == {
            "test_unmarked_swallowed_expected_pass": FAILED}, done.stdout
        assert done.returncode == _TESTS_FAILED, done.stdout

    def test_a_parallel_run_leaves_marked_tests_out_and_says_so(
            self, tmp_path: Path) -> None:
        done = _run_inner(_inner_project(tmp_path), "-n", _WORKERS)
        assert _outcomes(done.stdout) == UNMARKED_OUTCOMES, done.stdout
        _assert_failures_count(done)
        assert (f"{len(MARKED_OUTCOMES)} tests that start LTspice were left "
                "out of this parallel run") in done.stdout, done.stdout


class TestTheGuardOfThisSuite:
    """The real conftest wires the guard."""

    def test_the_hooks_are_found_by_name(self) -> None:
        """Every hook the guard defines, not a list of them: a hook added
        to the guard and not taken by the conftest would do nothing."""
        import tests.conftest as conftest

        names: List[str] = [name for name, value in vars(guard).items()
                            if name.startswith("pytest_") and callable(value)]
        assert len(names) >= 5, names
        for name in names:
            assert getattr(conftest, name, None) is getattr(guard, name), name
        assert guard._installed[0]

    @pytest.mark.xfail(strict=True, raises=RuntimeError,
                       reason="an unmarked start of LTspice is refused")
    def test_an_unmarked_start_is_refused_here(self) -> None:
        subprocess.Popen([FAKE_LTSPICE, "-b", "a.cir"])

    @pytest.mark.timeout(_RUN_TIMEOUT_S)
    def test_a_parallel_run_of_marked_tests_leaves_them_out(self) -> None:
        done = subprocess.run(
            [sys.executable, "-m", "pytest", "-p", "no:cacheprovider",
             "tests/test_screen_settled.py::TestSettledStateAgainstLTspice",
             "-n", _WORKERS],
            cwd=ROOT, env=_inner_env(), capture_output=True, text=True,
            timeout=_RUN_TIMEOUT_S)
        assert "tests that start LTspice were left out" in done.stdout, \
            done.stdout
        assert " passed" not in done.stdout and " failed" not in done.stdout
