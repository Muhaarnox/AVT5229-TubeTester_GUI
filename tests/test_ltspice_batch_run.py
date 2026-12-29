"""An abandoned LTspice batch run is ended, and a run that outlives being
stopped is said: in the error of a timeout, beside the cancel of a
stopped verification (lm19/ltspice_verify.py)."""
from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, List, Optional

import pytest

import lm19.ltspice_verify as ltspice_verify
from lm19.amplifier.constants import CIRCUIT_SE
from lm19.constants import TOPOLOGY_TRIODE
from lm19.ltspice_verify import (
    LTSPICE_EXIT_WAIT_S,
    LtspiceVerifyError,
    VERIFY_ERR_EXITED,
    VERIFY_ERR_STILL_RUNS,
    VERIFY_ERR_TIMED_OUT,
    VERIFY_WARN_CANCELLED,
    VERIFY_WARN_OUTLIVED,
    VerifyRequest,
    run_verification,
)

PID = 4242
EXE = "LTspice.exe"
FAILED_EXIT = 1
CLEAN_EXIT = 0
OUTLIVED = "may still be running"


class _FakeRun:
    """A batch run that does not end by itself (unless it already has)."""

    pid = PID

    def __init__(self, dies_when_killed: bool,
                 returncode: Optional[int] = None) -> None:
        self.dies_when_killed = dies_when_killed
        self.returncode = returncode
        self.kills = 0
        self.waits: List[Optional[float]] = []

    def poll(self) -> Optional[int]:
        return self.returncode

    def kill(self) -> None:
        self.kills += 1
        if self.dies_when_killed:
            self.returncode = FAILED_EXIT

    def wait(self, timeout: Optional[float] = None) -> int:
        self.waits.append(timeout)
        if self.returncode is None:
            raise subprocess.TimeoutExpired(EXE, timeout)
        return self.returncode


Starter = Callable[[_FakeRun], _FakeRun]


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> Starter:
    """Make the next batch start ``run``, polling without a pause."""
    def start(run: _FakeRun) -> _FakeRun:
        monkeypatch.setattr(ltspice_verify, "subprocess", SimpleNamespace(
            Popen=lambda *args, **kwargs: run, DEVNULL=subprocess.DEVNULL,
            TimeoutExpired=subprocess.TimeoutExpired))
        monkeypatch.setattr(ltspice_verify, "_POLL_INTERVAL_S", 0.0)
        return run
    return start


def _batch(stop: Optional[Callable[[], bool]] = None,
           timeout_s: float = ltspice_verify.LTSPICE_RUN_TIMEOUT_S) -> None:
    ltspice_verify._run_ltspice_batch(Path("verify_run0.cir"), exe=EXE,
                                      stop=stop, timeout_s=timeout_s)


class TestARunPastItsDeadline:
    def test_it_is_killed_and_waited_for(self, started: Starter) -> None:
        run = started(_FakeRun(dies_when_killed=True))
        with pytest.raises(LtspiceVerifyError) as raised:
            _batch(timeout_s=0.0)
        assert "timed out" in str(raised.value)
        assert OUTLIVED not in str(raised.value)
        assert raised.value.code == VERIFY_ERR_TIMED_OUT
        assert run.kills == 1
        assert run.waits == [LTSPICE_EXIT_WAIT_S]

    def test_one_that_outlives_the_kill_is_said_once(
            self, started: Starter,
            caplog: pytest.LogCaptureFixture) -> None:
        run = started(_FakeRun(dies_when_killed=False))
        with caplog.at_level(logging.WARNING, logger=ltspice_verify.log.name):
            with pytest.raises(LtspiceVerifyError) as raised:
                _batch(timeout_s=0.0)
        message = str(raised.value)
        assert "timed out" in message
        assert f"pid {PID}" in message and OUTLIVED in message
        assert raised.value.code == VERIFY_ERR_STILL_RUNS
        assert raised.value.figures["pid"] == PID
        assert run.kills == 1
        assert run.waits == [LTSPICE_EXIT_WAIT_S]
        assert any("still running" in record.getMessage()
                   for record in caplog.records)


class TestAStoppedRun:
    def test_a_run_that_goes_is_not_told_of(self, started: Starter) -> None:
        run = started(_FakeRun(dies_when_killed=True))
        with pytest.raises(ltspice_verify._Cancelled) as raised:
            _batch(stop=lambda: True)
        assert raised.value.outlived is None
        assert run.kills == 1

    def test_a_run_that_stays_is_named(self, started: Starter) -> None:
        run = started(_FakeRun(dies_when_killed=False))
        with pytest.raises(ltspice_verify._Cancelled) as raised:
            _batch(stop=lambda: True)
        assert raised.value.outlived == PID
        assert run.kills == 1

    def test_a_broken_stop_check_still_ends_the_run(self, started: Starter) -> None:
        run = started(_FakeRun(dies_when_killed=True))

        def broken() -> bool:
            raise RuntimeError("the stop check broke")

        with pytest.raises(RuntimeError, match="the stop check broke"):
            _batch(stop=broken)
        assert run.kills == 1


class TestARunThatEnds:
    def test_nothing_is_killed(self, started: Starter) -> None:
        run = started(_FakeRun(dies_when_killed=True, returncode=CLEAN_EXIT))
        _batch()
        assert run.kills == 0

    def test_a_failed_run_is_an_error(self, started: Starter) -> None:
        run = started(_FakeRun(dies_when_killed=True,
                               returncode=FAILED_EXIT))
        with pytest.raises(LtspiceVerifyError, match="exited with code") as raised:
            _batch()
        assert raised.value.code == VERIFY_ERR_EXITED
        assert raised.value.figures == {"exit_code": FAILED_EXIT}
        assert run.kills == 0


class TestTheVerification:
    """A run that stayed is told of in the result the panel shows."""

    @pytest.fixture(autouse=True)
    def _no_model_export(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import lm19.spice_export as spice_export

        def export(path: str, model: object, **kwargs: object) -> object:
            Path(path).write_text(".SUBCKT FAKE A G K\n.ENDS FAKE\n",
                                  encoding="utf-8")
            return SimpleNamespace(warnings=[])

        monkeypatch.setattr(spice_export, "export_spice_from_model", export)

    @staticmethod
    def _verify(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                outlived: Optional[int]) -> object:
        def stopped(cir_path: Path, **kwargs: object) -> None:
            raise ltspice_verify._Cancelled(outlived)

        monkeypatch.setattr(ltspice_verify, "_run_ltspice_batch", stopped)
        request = VerifyRequest(circuit=CIRCUIT_SE, tube_type="6N1P",
                                topology=TOPOLOGY_TRIODE, points=[],
                                model=object())
        return run_verification(request, workdir=str(tmp_path / "verify"),
                                ltspice_exe=sys.executable)

    def test_a_run_that_stayed_is_said_after_the_cancel(
            self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        result = self._verify(tmp_path, monkeypatch, PID)
        assert result.warnings == [{"code": VERIFY_WARN_CANCELLED},
                                   {"code": VERIFY_WARN_OUTLIVED, "pid": PID}]

    def test_a_plain_cancel_says_only_that(
            self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        result = self._verify(tmp_path, monkeypatch, None)
        assert result.warnings == [{"code": VERIFY_WARN_CANCELLED}]
