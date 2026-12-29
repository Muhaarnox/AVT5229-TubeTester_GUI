"""The tester is called by the names it knows, and a wrong one is heard.

A command with a name the tester does not know is dropped without a word --
by its firmware, and by the simulator as well. A channel the calibration does
not know left the value as it was: 250 V asked, 250 V sent, and the
correction of the bench not in it. Either would look like a tester that is a
little off.
"""
from __future__ import annotations

import inspect
import re
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import pytest

from lm19 import calibration, protocol
from lm19.calibration import (
    ALL_READ_CHANNELS,
    ALL_SET_CHANNELS,
    CAL_READ,
    CAL_SET,
    CHANNEL_IA,
    CHANNEL_IG2,
    CHANNEL_OF_PARAM,
    IA_RANGE_CHANNELS,
    CalibrationData,
)
from lm19.constants import SIMULATED_PORT
from lm19.protocol import PARAM_AN, READ_PARAMS, SET_PARAMS, LM19Serial
from lm19.safe_reset import PORT_ERRORS
from lm19.simulator import device

FIRMWARE = Path(__file__).resolve().parents[2] / "LM19 firmware" / "TTesterLCD.c"
# the snapshot is a question of its own (``SNAPSHOT_QUERY``)
SNAPSHOT = "Ms"
# a channel for a name, a name for a channel, a misprint, nothing
NO_NAMES = ("ua", "UA", "Ug", "Uq", "")
NO_CHANNELS = ("Ua", "ug", "uq", "")


class _Wire:
    """A port that keeps what was written to it and answers nothing."""

    is_open = True

    def __init__(self) -> None:
        self.written: List[bytes] = []

    def write(self, data: bytes) -> int:
        self.written.append(data)
        return len(data)

    def flush(self) -> None:
        pass


@pytest.fixture
def link() -> LM19Serial:
    made = LM19Serial(SIMULATED_PORT, set_param_delay_s=0.0)
    made.ser = _Wire()
    return made


class TestTheNamesAreThoseOfTheInstrument:

    @pytest.mark.skipif(not FIRMWARE.exists(), reason="the source of the firmware is not here")
    def test_of_its_firmware(self) -> None:
        """The table the parser of the firmware takes a name from."""
        source = FIRMWARE.read_text(encoding="latin-1")
        table = re.search(r"pname\[NPARAM\]\[3\]\s*=\s*\{(.*?)\};", source, re.S)[1]
        names = {"".join(re.findall(r"'(\w)'", row)) for row in re.findall(r"\{([^{}]*)\}", table)}
        assert names == READ_PARAMS | {SNAPSHOT}

    def test_of_the_simulator_which_keeps_a_table_of_its_own(self) -> None:
        """It stands for the instrument: a slip in the names of the program is
        seen against it."""
        assert SET_PARAMS == set(device.SETPOINT_CHANNELS)
        assert READ_PARAMS == {*device.MEASURED_CHANNELS, device.FIELD_RANGE, device.FIELD_ERR}

    def test_every_voltage_and_current_told_has_its_channel(self) -> None:
        assert set(CHANNEL_OF_PARAM) == SET_PARAMS - {PARAM_AN}
        assert list(CHANNEL_OF_PARAM.values()) == list(ALL_SET_CHANNELS)
        assert all(name.lower() == channel for name, channel in CHANNEL_OF_PARAM.items())


class TestAnUnknownNameIsHeard:

    @pytest.mark.parametrize("name", NO_NAMES)
    def test_no_command_goes_out(self, link: LM19Serial, name: str) -> None:
        with pytest.raises(KeyError):
            link.set_param(name, 250)
        assert link.ser.written == []

    @pytest.mark.parametrize("name", sorted(READ_PARAMS - SET_PARAMS))
    def test_what_is_only_measured_is_not_told(self, link: LM19Serial, name: str) -> None:
        with pytest.raises(KeyError):
            link.set_param(name, 1)
        assert link.ser.written == []

    @pytest.mark.parametrize("ask", [
        lambda link, name: link.get_param(name),
        lambda link, name: link.get_param(name, real=True),
        lambda link, name: link.ask_setpoint(name)],
        ids=["a setpoint", "a measured value", "an answer of its own"])
    @pytest.mark.parametrize("name", NO_NAMES)
    def test_nor_is_it_asked_for(self, link: LM19Serial, monkeypatch: pytest.MonkeyPatch,
                                 ask: Callable, name: str) -> None:
        monkeypatch.setattr(link, "flush_input", lambda: None)
        with pytest.raises(KeyError):
            ask(link, name)
        assert link.ser.written == []

    def test_the_error_is_not_taken_for_one_of_the_port(self) -> None:
        """Those are caught and tried again."""
        assert not issubclass(KeyError, PORT_ERRORS)

    @pytest.mark.parametrize("name", sorted(SET_PARAMS))
    def test_a_known_one_goes_out_twice_as_the_tester_wants_it(
            self, link: LM19Serial, name: str) -> None:
        link.set_param(name, 1)
        assert link.ser.written == [f"!{name}=1;".encode()] * 2


def _of_a_channel() -> Dict[str, Callable]:
    """Every method of the calibration that is handed a channel, called with one."""
    rest = {"decoded_value": 1.0, "value": 1.0, "desired_value": 1.0, "gain": 1.1, "offset": 0.0}
    found = {}
    for name, method in inspect.getmembers(CalibrationData, inspect.isfunction):
        params = [p for p in inspect.signature(method).parameters.values() if p.name != "self"]
        if name.startswith("_") or not params or params[0].name != "channel":
            continue
        asked = [p for p in params[1:] if p.default is p.empty]
        found[name] = (lambda channel, method=method, asked=asked: method(
            CalibrationData(), channel,
            **{p.name: CAL_READ if p.name == "direction" else rest.get(p.name, 2.0 + at)
               for at, p in enumerate(asked)}))
    return found


class TestAnUnknownChannelIsHeard:

    def test_the_methods_are_found(self) -> None:
        assert {"apply_read", "apply_set", "read_inverse", "get_channel", "set_channel",
                "reset_channel", "derive_set_two_point"} <= set(_of_a_channel())

    @pytest.mark.parametrize("channel", NO_CHANNELS)
    @pytest.mark.parametrize("method", sorted(_of_a_channel()))
    def test_by_every_method_that_is_handed_one(self, method: str, channel: str) -> None:
        ask = _of_a_channel()[method]
        ask(calibration.CHANNEL_UA)                 # a known one is taken
        with pytest.raises(KeyError):
            ask(channel)

    def test_every_entry_of_the_file_can_be_named(self) -> None:
        """... and nothing but the entries of the file."""
        pairs: List[Tuple[str, str]] = [
            (channel, direction) for direction in (CAL_READ, CAL_SET)
            for channel in (*ALL_READ_CHANNELS, *IA_RANGE_CHANNELS)]
        taken = set()
        for channel, direction in pairs:
            try:
                taken.add(calibration._channel_key(channel, direction))
            except KeyError:
                pass
        assert taken == set(CalibrationData().channels)
        assert calibration._channel_key(IA_RANGE_CHANNELS[0], CAL_READ) in taken
        with pytest.raises(KeyError):
            calibration._channel_key(CHANNEL_IA, CAL_READ)       # one for each range


class TestATableOfChannelsIsWhole:
    """One that has lost a channel gives it what is nobody's: a figure without
    its unit, the accuracy of another meter."""

    KINDS = [set(ALL_SET_CHANNELS), set(ALL_READ_CHANNELS),
             {*ALL_READ_CHANNELS, *IA_RANGE_CHANNELS},
             {*ALL_READ_CHANNELS, *IA_RANGE_CHANNELS} - {CHANNEL_IA},
             {*IA_RANGE_CHANNELS, CHANNEL_IG2}]        # calibrated on a resistor

    def test_whatever_is_kept_by_the_channel(self) -> None:
        tables = {name: set(table) for name, table in vars(calibration).items()
                  if isinstance(table, dict) and table and set(table) <= set().union(*self.KINDS)}
        assert {"CHANNEL_UNITS", "SET_LIMITS", "OFFSET_BOUNDS", "DEFAULT_METER_ACCURACY_PCT",
                "CAL_POINT_BOUNDS_MA"} <= set(tables)
        assert {name: kept for name, kept in tables.items() if kept not in self.KINDS} == {}

    def test_a_unit_is_that_of_the_quantity(self) -> None:
        assert all(unit == ("V" if channel.startswith("u") else "A" if channel == "ih" else "mA")
                   for channel, unit in calibration.CHANNEL_UNITS.items())


def test_the_names_are_upper_case_constants_of_their_values() -> None:
    """PARAM_UA is "Ua" and no other: read by the name of the constant."""
    named = {name: value for name, value in vars(protocol).items()
             if name.startswith("PARAM_") and isinstance(value, str)}
    assert set(named.values()) == READ_PARAMS
    short = {name: value for name, value in named.items() if value not in ("Rg", "Er")}
    assert all(name == f"PARAM_{value.upper()}" for name, value in short.items())
