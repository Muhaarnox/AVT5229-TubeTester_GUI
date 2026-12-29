"""Firmware-side behaviour shared by the fake serial clients of the tests.

The application reads the anode current with ``LM19Serial.get_ia_real()``
(``?:Ia;`` + ``?Rg;``, the range flag of that very reading) and every
measured value at once with ``get_snapshot()`` (``?:Ms;``); what the tester
holds, its errors among it, it asks for with ``ask_setpoint()``. Fakes that
model the tester through ``get_param`` alone get the companion reads from
here: the range chosen the way the firmware chooses it — by the current
itself — and the rest put together from the same scripted replies.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any, ContextManager, Dict, Iterable, List, Optional, Tuple
from unittest.mock import MagicMock

import pytest

from lm19.calibration import CAL_READ, CAL_SET, CalibrationData
from lm19.constants import IA_HW_SCALE, IA_RANGE_20MA, IA_RANGE_200MA
from lm19.protocol import PARAM_AN, PARAM_UA, PARAM_UG2, Snapshot

# Firmware 1.16.Y.11 switches up when the frame mean passes 850 ADC codes of
# the 20 mA range (≈ 16.5 mA as reported) and down below ≈ 14.7 mA. A
# memoryless fake cannot reproduce the hysteresis; the switch-up threshold
# serves both ways. ``IaRangeHysteresis`` keeps the range between reads for
# the flows that depend on it (the range stitch).
FAKE_IA_RANGE_UP_MA = 16.5
FAKE_IA_RANGE_DOWN_MA = 14.7

# The anode a tester stands on until it is told another, and after a trip.
FIRST_ANODE = 1


class FreeWire:
    """The wire of a fake, which nobody else reads: whoever cannot wait for
    his turn has it at once. Its log, which nobody writes, does not fail."""

    trace_failed = ""
    is_kept_at_rest = False

    def keep_at_rest(self, _names: Iterable[str], _grid: int = 0) -> None:
        self.is_kept_at_rest = True

    def reopen(self) -> None:
        pass

    def goes_first(self) -> ContextManager[None]:
        return nullcontext()

    def goes_before_readings(self) -> ContextManager[None]:
        return nullcontext()

    def reads_first(self) -> ContextManager[None]:
        return nullcontext()

    def polls(self) -> ContextManager[None]:
        return nullcontext()


class IaRangeHysteresis(FreeWire):
    """Range flag with the firmware's memory: up above the switch-up, down
    below the switch-down, otherwise whatever it was. ``ia_range_for(ma)``
    takes the current as the firmware would report it on the active range
    and returns the flag for this reading; state starts on the 20 mA range."""

    _fake_range: int = IA_RANGE_20MA

    def ia_range_for(self, reported_ma: float) -> int:
        if self._fake_range == IA_RANGE_20MA and reported_ma >= FAKE_IA_RANGE_UP_MA:
            self._fake_range = IA_RANGE_200MA
        elif self._fake_range == IA_RANGE_200MA and reported_ma <= FAKE_IA_RANGE_DOWN_MA:
            self._fake_range = IA_RANGE_20MA
        return self._fake_range

    def get_snapshot(self) -> Snapshot:
        """Assembled from the fake's own ``get_param`` and ``get_ia_real``, so
        the range memory applies to the snapshot as well."""
        return snapshot_from_params(self)


class HoldsWhatItIsTold(FreeWire):
    """The outputs of a tester that takes every command: what it was told
    last is what it says when it is asked."""

    def __init__(self) -> None:
        self.sets: Dict[str, int] = {PARAM_AN: FIRST_ANODE}
        self.writes: List[Tuple[str, int]] = []
        self.lost: List[str] = []
        self._loses: Optional[Tuple[Optional[str], int]] = None

    def lose_one(self, name: Optional[str] = None, after: int = 0) -> None:
        """Drop one command without a word, as the tester does with a spoiled
        byte: the first that comes to *name* (to anything, when not given)
        with *after* commands let through before it."""
        self._loses = (name, after)

    def _drops(self, name: str) -> bool:
        if self._loses is None:
            return False
        wanted, after = self._loses
        if after or wanted not in (None, name):
            self._loses = (wanted, max(after - 1, 0))
            return False
        self._loses = None
        self.lost.append(name)
        return True

    def is_open(self) -> bool:
        return True

    def close(self) -> None:
        pass

    def stats(self) -> Tuple[int, int, None]:
        """Bytes sent and received and the time of the last answer, as the
        window asks after a reset."""
        return 0, 0, None

    def set_param(self, name: str, value: int) -> None:
        self.writes.append((name, value))
        if not self._drops(name):
            self.sets[name] = value

    def ask_setpoint(self, name: str) -> int:
        return self.sets.get(name, 0)

    def get_param(self, name: str, real: bool = False) -> int:
        """Its supplies stand at once where they were told to."""
        return self.sets.get(name, 0)


def fake_ia_range(raw_ia: int) -> int:
    """Range flag the firmware would report for a wire-domain Ia value."""
    return (IA_RANGE_200MA if raw_ia * IA_HW_SCALE >= FAKE_IA_RANGE_UP_MA
            else IA_RANGE_20MA)


def snapshot_from_params(client: Any) -> Snapshot:
    """The ``?:Ms;`` reply a fake would send, assembled from its scripted
    ``get_param`` replies and its ``get_ia_real`` (so the range flag follows
    the same rule as the single read)."""
    ia_raw, ia_range = client.get_ia_real()
    real = {name: client.get_param(name, real=True)
            for name in ("Ua", "Ug2", "Uh", "Ih", "Ug1", "Ig2")}
    return Snapshot(ua=real["Ua"], ug2=real["Ug2"], uh=real["Uh"], ih=real["Ih"],
                    ug1=real["Ug1"], ia=ia_raw, ig2=real["Ig2"], ia_range=ia_range,
                    er=client.get_param("Er", real=False))


class IaRangeByValue(FreeWire):
    """Mixin for fake clients that implement ``get_param``: adds the
    ``get_ia_real`` companion read (same Ia value, firmware-style range) and
    the ``get_snapshot`` read assembled from the same replies."""

    def get_ia_real(self) -> Tuple[int, int]:
        raw = self.get_param("Ia", real=True)  # type: ignore[attr-defined]
        return raw, fake_ia_range(raw)

    def get_snapshot(self) -> Snapshot:
        return snapshot_from_params(self)

    def ask_setpoint(self, name: str) -> int:
        return self.get_param(name, real=False)  # type: ignore[attr-defined]


def obey_every_command(monkeypatch: pytest.MonkeyPatch) -> None:
    """For the tests of what the calibration wizard does with the readings.

    Their clients are scripted by the measured values alone and cannot say
    which setpoint they hold or whether an error stands, nor are a few
    scripted readings at rest: every command is taken here, and the first
    readings stand still. What the wizard does when they are not is tested
    on a tester that answers
    (``test_the_wizard_holds_the_voltage_of_its_page.py``).
    """
    for asked in ("holds", "rests"):
        monkeypatch.setattr(f"lm19.safe_reset.{asked}", lambda *_asked: True)
    monkeypatch.setattr("lm19.safe_reset.standing_error", lambda *_asked: 0)
    for pages in ("calibration_measure_pages", "calibration_stitch_page"):
        monkeypatch.setattr(f"app.{pages}.resting", lambda readings, _step: list(range(len(readings))))
        monkeypatch.setattr(f"app.{pages}.STILL_JUDGED_BY", 1)
    monkeypatch.setattr("app.calibration_pages.STILL_JUDGED_BY", 1)


def wire_get_ia_real(client: MagicMock) -> MagicMock:
    """Give a ``MagicMock`` client whose ``get_param`` is already scripted the
    matching ``get_ia_real`` and, built on it, ``get_snapshot``; returns the
    client for chaining."""

    def _read() -> Tuple[Any, int]:
        raw = client.get_param("Ia", real=True)
        return raw, fake_ia_range(raw)

    client.get_ia_real = MagicMock(side_effect=_read)
    return wire_get_snapshot(client)


def wire_get_snapshot(client: MagicMock) -> MagicMock:
    """Give a ``MagicMock`` client with scripted ``get_param`` and
    ``get_ia_real`` the matching ``get_snapshot`` and ``ask_setpoint``;
    returns the client."""
    client.get_snapshot = MagicMock(side_effect=lambda: snapshot_from_params(client))

    def holds(name: str) -> int:
        if name in (PARAM_AN, PARAM_UA, PARAM_UG2):
            # (a script of readings says nothing of what it was told: nothing
            # stands on the tube, on its first anode, until a run says so)
            told = [call.args[1] for call in client.set_param.call_args_list
                    if call.args[0] == name]
            return told[-1] if told else (FIRST_ANODE if name == PARAM_AN else 0)
        return client.get_param(name, real=False)

    client.ask_setpoint = MagicMock(side_effect=holds)
    return client


def remembers(client: Any, **stands: int) -> Any:
    """Give a ``MagicMock`` client the memory of a tester: asked for a
    setpoint it answers with what it was told last - before that with what it
    *stands* at: nothing on, its first anode, no error - whatever else its
    ``set_param`` was made to do. Unless its readings are scripted, they are
    the same: its supplies stand at once where they were told to. Returns the
    client."""
    holds: Dict[str, int] = {PARAM_AN: FIRST_ANODE, **stands}
    does = client.set_param.side_effect

    def told(name: str, value: int, *args: Any, **more: Any) -> None:
        if does is not None:
            does(name, value, *args, **more)
        holds[name] = value

    client.set_param.side_effect = told
    client.ask_setpoint.side_effect = lambda name: holds.get(name, 0)
    reads = client.get_param
    if reads.side_effect is None and isinstance(reads.return_value, MagicMock):
        reads.side_effect = lambda name, real=False: holds.get(name, 0)
    return client


# A gain for each entry of the calibration, no two alike: a value corrected as
# another one is seen.
READ_GAINS = {"ua": 1.1, "ug1": 1.2, "ug2": 1.3, "uh": 1.4, "ih": 1.5, "ig2": 1.6, "ia_low": 2.0, "ia_high": 3.0}
SET_GAINS = {"ua": 0.5, "ug1": 0.6, "ug2": 0.7, "uh": 0.8, "ih": 0.9}


def a_correction_of_its_own_for_each() -> CalibrationData:
    """A calibration that tells every channel from every other."""
    calibration = CalibrationData()
    for gains, direction in ((READ_GAINS, CAL_READ), (SET_GAINS, CAL_SET)):
        for channel, gain in gains.items():
            calibration.set_channel(channel, direction, gain, 0.0)
    return calibration
