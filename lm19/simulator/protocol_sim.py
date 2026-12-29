"""Wire-level front end of the virtual tester.

The application talks to a serial port, so the simulator answers like one.
Only the five members ``lm19.protocol.LM19Serial`` touches are provided —
``write``, ``read``, ``is_open``, ``close`` and ``reset_input_buffer``.

The other end of the wire is the command parser of the firmware, and what it
does is reproduced to the letter, because the application's logic is built on
it: a setpoint is applied only when the same ``!Name=Value;`` arrives twice in
a row, so a single corrupted command cannot move the hardware; ``!`` and ``?``
start a new command in any state, so one cut short by a lost byte is not
completed by the next; what it does not know it drops without a word; and a
question that comes while it is still answering is never answered.

The line takes its time: 9600 baud, a millisecond a byte, both ways. An answer
with the anode current also waits, for up to a third of a second, for the
first frame on a range just taken.

Simulated time follows the wall clock by default: the application waits
real seconds for a setpoint to settle, and the device has to arrive within
them. Everything that crosses the wire is kept in a short log, because a
protocol problem is unreadable without one.
"""
from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, List, NamedTuple, Optional, Tuple, Union

from serial import SerialException

from lm19.protocol import crc8
from lm19.simulator import firmware as fw
from lm19.simulator.device import (
    FIELD_ERR,
    FIELD_RANGE,
    MEASURED_IA,
    SETPOINT_CHANNELS,
    VirtualDevice,
)
from lm19.simulator.faults import (
    COMM_FAULT_CRC,
    COMM_FAULT_LOST_COMMAND,
    COMM_FAULT_NONE,
    COMM_FAULT_PORT_ERROR,
    COMM_FAULT_SILENCE,
    COMM_FAULT_TRUNCATE,
    COMMAND_FAULTS,
    PORT_FAULTS,
    REPLY_FAULTS,
)

log = logging.getLogger(__name__)

ESC = 0x1B
SNAPSHOT_NAME = fw.SNAPSHOT_NAME

# Order the firmware uses in a snapshot reply. The application matches by
# name and tolerates any order, but following the firmware keeps the wire
# text comparable with real captures.
SNAPSHOT_ORDER = ("Ua", "Ug2", "Uh", "Ih", "Ug1", "Ia", "Ig2",
                  FIELD_RANGE, FIELD_ERR)

# A byte at 9600 baud, eight bits with a start and a stop, and the pass of the
# firmware's main loop between a question and the first byte of its answer.
BYTE_S = 10 / 9600
ANSWER_AFTER_S = 0.002

# One port operation of simulated time when a virtual clock is used. Large
# enough that a setpoint settles within the few operations a measurement
# takes, so a test does not have to wait for anything.
DEFAULT_VIRTUAL_STEP_S = 0.25

# What one poll of a port with nothing to say costs in simulated time.
IDLE_POLL_S = BYTE_S
# ... and how long it sleeps on the wall clock: a caller in its timeout loop
# would keep a core busy.
_NAP_S = 0.001
# (the one of the module, not of whoever replaces ``time.sleep``: a port on the
# wall clock has to let real time pass)
_sleep = time.sleep

# A copy of the display: number and name of the tube in the memory of the
# firmware - the one that is worked from here is never another - then the
# readings, and S, R and K, which are measured from its own panel only. Two
# spaces stand for the end of each.
_ON_THE_DISPLAY = "00  PwrSupply"
_NO_RESULTS = "   0.0   0.0   0.0"

# How much of the wire is kept. Long enough to hold a whole measurement
# point with its retries, short enough to read.
WIRE_LOG_LIMIT = 400

_DIRECTION_OUT = ">"      # from the application to the instrument
_DIRECTION_IN = "<"       # the instrument's answer
_DIRECTION_NOTE = "!"     # something the simulator did on purpose


class VirtualClock:
    """A clock the caller advances, instead of one that follows the wall.

    Automated runs must not pay real seconds for simulated settle: the
    application sleeps whatever its configuration says, and the instrument
    has to arrive anyway. Advancing a fixed step per port operation also
    makes a run reproducible on a slow machine and on a fast one.
    """

    def __init__(self, step_s: float = DEFAULT_VIRTUAL_STEP_S) -> None:
        self.step_s = step_s
        self._now = 0.0

    def __call__(self) -> float:
        """Reading the clock moves it, which is what paces a bare scenario."""
        self._now += self.step_s
        return self._now

    @property
    def now(self) -> float:
        """Present reading, without moving it.

        A timebase that stands in for ``time.monotonic`` has to be readable
        without side effects: a deadline loop reads the clock far more often
        than it waits, and a clock that advanced on every read would expire
        every deadline immediately.
        """
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += seconds


# ── the parser ───────────────────────────────────────────────────────────

# Every name it knows; a name is matched by its first two or three letters,
# and what follows them is not looked at.
_NAMES = SETPOINT_CHANNELS + ("Ia", "Ig2", FIELD_ERR, FIELD_RANGE, SNAPSHOT_NAME)
_LONGEST_NAME = 3
_SETS, _ASKS, _MEASURED, _IS, _ENDS = "!", "?", ":", "=", ";"


class _Sets(NamedTuple):
    """A setpoint that has arrived, one copy of it."""

    name: str
    value: int


class _Asks(NamedTuple):
    """A question: for what is measured, or for what is set."""

    name: str
    measured: bool


@dataclass
class _Parser:
    """``usart_cmd_rx`` of the firmware, a byte a call."""

    text: str = ""                    # of the command under way, for the log
    _name: str = ""
    _known: Optional[str] = None
    _value: int = 0
    _measured: bool = False

    def feed(self, char: str) -> Union[_Sets, _Asks, None]:
        """A command when this byte ends one it knows."""
        if char in (_SETS, _ASKS):
            self.text, self._name, self._known = char, "", None
            self._value, self._measured = 0, False
            return None
        if not self.text:
            return None
        self.text += char
        if self._known is not None:
            if char.isdigit():
                self._value = self._value * 10 + int(char)
            elif char == _ENDS:
                self.text = ""
                return _Sets(self._known, self._value)
            return None
        asks = self.text[0] == _ASKS
        if char == _ENDS or (char == _IS and not asks):
            known = self._match()
            if char == _ENDS:
                self.text = ""
                return _Asks(known, self._measured) if asks and known else None
            if known is None:
                self.text = ""            # a setpoint of nothing is dropped
            self._known = known
        elif asks and not self._name and char == _MEASURED:
            self._measured = True
        elif len(self._name) < _LONGEST_NAME:
            self._name += char
        return None

    def _match(self) -> Optional[str]:
        return next((name for name in _NAMES if self._name.startswith(name)), None)


class VirtualTesterPort:
    """A serial-looking front end over :class:`VirtualDevice`."""

    def __init__(self, device: VirtualDevice, *, time_scale: float = 1.0,
                 clock: Optional[Callable[[], float]] = None,
                 line_scale: float = 1.0) -> None:
        self._device = device
        self.set_pace(time_scale, line_scale)
        self._clock = clock or time.monotonic
        self._last_tick = self._clock()
        self._parser = _Parser()
        # the last setpoint that arrived, for its second copy: neither a
        # question nor an unknown name makes the firmware forget it
        self._last_set: Optional[_Sets] = None
        # what is on its way to the application: a byte, and when it is there
        self._coming: Deque[Tuple[float, int]] = deque()
        self._line_is_free_at = self._last_tick
        # until then the copy of the display goes out: a question that comes
        # meanwhile waits for its end
        self._display_until = self._last_tick
        self._waiting: Optional[Tuple[_Asks, str, float]] = None
        self._range_sent = device.ia_range
        self._open = True
        # (question, its answer) -> what comes of the answer: for whoever
        # wants an answer spoiled in a way no fault of the list does it
        self.spoils: Optional[Callable[[str, str], str]] = None
        self._log: Deque[str] = deque(maxlen=WIRE_LOG_LIMIT)
        self._exchanges = 0

    def set_pace(self, time_scale: float, line_scale: float) -> None:
        """How fast the time of the instrument runs, and what a byte takes
        over what it takes at 9600 baud."""
        self._time_scale = time_scale
        self._byte_s = BYTE_S * line_scale / time_scale
        self._answer_after_s = ANSWER_AFTER_S * line_scale / time_scale
        self._fresh_within_s = fw.FRESH_FRAME_WITHIN_S * line_scale / time_scale

    # ── the five members the application uses ────────────────────────────

    @property
    def is_open(self) -> bool:
        return self._open

    def close(self) -> None:
        self._open = False

    def reset_input_buffer(self) -> None:
        """Drop what has come: what is still on its way comes all the same."""
        now = self._clock.now if isinstance(self._clock, VirtualClock) else self._clock()
        self._live_until(now)
        while self._coming and self._coming[0][0] <= now:
            self._coming.popleft()

    def write(self, data: bytes) -> int:
        self._require_open()
        self._fail_if_port_fault("write")
        self.catch_up()
        # when the last byte of a command gets to the instrument
        arrives = self._last_tick
        for byte in data:
            arrives += self._byte_s
            self._exchanges += self._hear(byte, arrives)
        return len(data)

    def read(self, size: int = 1) -> bytes:
        self._require_open()
        if not (self._coming or self._waiting or self._device.is_switching_off):
            # Nothing to hand over. The caller is in its own timeout loop,
            # polling byte by byte. Simulated time itself does move on, by
            # about the byte time of the link — otherwise a caller whose
            # deadline is measured on a virtual clock would poll a silent
            # port for ever.
            self._idle_tick()
            return b""
        self._fail_if_port_fault("read")
        self.catch_up()
        chunk = bytearray()
        while self._coming and len(chunk) < size and self._coming[0][0] <= self._last_tick:
            chunk.append(self._coming.popleft()[1])
        if not chunk:
            self._idle_tick()
        return bytes(chunk)

    # ── what the panel shows ─────────────────────────────────────────────

    def wire_log(self) -> List[str]:
        """Everything that crossed the wire lately, oldest first."""
        return list(self._log)

    def clear_wire_log(self) -> None:
        self._log.clear()

    @property
    def exchanges(self) -> int:
        """Commands received since this port was built."""
        return self._exchanges

    # ── internals ────────────────────────────────────────────────────────

    def _require_open(self) -> None:
        if not self._open:
            raise OSError("virtual tester port is closed")

    def _note(self, direction: str, text: str) -> None:
        self._log.append(f"{direction} {text}")

    def _idle_tick(self) -> None:
        """Cost of one fruitless poll. On simulated time an answer that is on
        its way is waited for to its last byte at once: poll by poll there
        were a hundred steps of the instrument to every question."""
        if not isinstance(self._clock, VirtualClock):
            _sleep(_NAP_S)
            return
        ends_at = self._coming[-1][0] if self._coming else 0.0
        self._clock.advance(max(ends_at - self._clock.now, IDLE_POLL_S))

    def _fail_if_port_fault(self, operation: str) -> None:
        """Let the port itself fail, the way a disturbed cable does."""
        faults = self._device.faults
        if faults.comm_fault not in PORT_FAULTS:
            return
        faults.take_comm_fault()
        self._note(_DIRECTION_NOTE, f"fault {COMM_FAULT_PORT_ERROR} on {operation}")
        raise SerialException(
            f"simulated port failure on {operation}")

    def _fault_among(self, kinds: frozenset) -> str:
        """The fault to apply to this message, spending one of its budget."""
        faults = self._device.faults
        if faults.comm_fault not in kinds:
            return COMM_FAULT_NONE
        fault = faults.take_comm_fault()
        if fault != COMM_FAULT_NONE:
            self._note(_DIRECTION_NOTE, f"fault {fault}")
        return fault

    def catch_up(self) -> None:
        """Move the instrument by the time elapsed since the last call, and
        let it answer what waited for a frame."""
        self._live_until(self._clock())

    def _live_until(self, now: float) -> None:
        elapsed = max(now - self._last_tick, 0.0)
        self._last_tick = now
        self._device.advance(elapsed * self._time_scale)
        ago_s = self._device.display_sent_ago()
        if ago_s is not None:
            self._send_the_display(now - ago_s / self._time_scale)
        if self._waiting is not None:
            asked, text, until = self._waiting
            if not self._device.awaits_a_frame or now >= until:
                self._waiting = None
                self._answer(asked, text, now)

    def _hear(self, byte: int, at_s: float) -> int:
        """A byte gets to the instrument; returns the commands it ended."""
        if byte == ESC:
            self._note(_DIRECTION_OUT, chr(ESC))
            self._send_the_display(at_s)
            return 1
        text = self._parser.text + chr(byte)
        command = self._parser.feed(chr(byte))
        ended = bool(text) and text[0] in (_SETS, _ASKS) and not self._parser.text
        if ended:
            self._note(_DIRECTION_OUT, text)
        if isinstance(command, _Sets):
            self._set(command)
        elif isinstance(command, _Asks):
            self._ask(command, text, at_s)
        return int(ended)

    def _set(self, command: _Sets) -> None:
        if self._fault_among(COMMAND_FAULTS) == COMM_FAULT_LOST_COMMAND:
            return
        if command == self._last_set and command.name in SETPOINT_CHANNELS:
            # (what it remembers is what it took, not what it was sent)
            command = _Sets(command.name, self._device.set_raw(command.name, command.value))
        self._last_set = command

    def _ask(self, command: _Asks, text: str, at_s: float) -> None:
        at_s = max(at_s, self._display_until)
        if at_s < self._line_is_free_at:
            self._note(_DIRECTION_NOTE, f"{text} came over an answer: not heard")
            return
        with_the_current = (command.name == MEASURED_IA
                            or command.name == SNAPSHOT_NAME and command.measured)
        if with_the_current and self._device.awaits_a_frame:
            self._waiting = (command, text, at_s + self._fresh_within_s)
            return
        self._waiting = None
        self._answer(command, text, at_s)

    def _answer(self, command: _Asks, asked: str, at_s: float) -> None:
        text = self._text_of(command)
        if text is None:
            return
        fault = self._fault_among(REPLY_FAULTS)
        if fault == COMM_FAULT_SILENCE:
            return
        if fault == COMM_FAULT_TRUNCATE:
            # The terminator is what the application reads until, so a reply
            # without it is a timeout rather than a bad value.
            text = text[:-1]
        elif fault == COMM_FAULT_CRC and command.name == SNAPSHOT_NAME:
            text = f"{text[:-3]}{int(text[-3:-1], 16) ^ 0xFF:02X};"
        if self.spoils is not None:
            text = self.spoils(asked, text)
        self._send(text, at_s)

    def _send(self, text: str, at_s: float) -> None:
        self._note(_DIRECTION_IN, text)
        at_s = max(at_s + self._answer_after_s, self._line_is_free_at)
        for byte in text.encode("latin-1"):
            at_s += self._byte_s
            self._coming.append((at_s, byte))
        self._line_is_free_at = at_s

    def _text_of(self, command: _Asks) -> Optional[str]:
        """The answer, or ``None`` to a question the firmware leaves open."""
        name, device = command.name, self._device
        if name == SNAPSHOT_NAME:
            if not command.measured:
                return None
            self._range_sent = device.ia_range
            values = device.snapshot_raw()
            payload = f"{SNAPSHOT_NAME}=" + ",".join(
                f"{key}={values[key]}" for key in SNAPSHOT_ORDER)
            return f"{payload}*{crc8(payload.encode('ascii')):02X};"
        if name == FIELD_RANGE:
            value = self._range_sent
        elif name == FIELD_ERR:
            value = device.err
        elif command.measured or name not in SETPOINT_CHANNELS:
            if name == MEASURED_IA:
                self._range_sent = device.ia_range
            value = device.measured_raw(name)
        else:
            value = device.setpoint_raw(name)
        return f"{name}={value};"

    def _send_the_display(self, at_s: float) -> None:
        shown = self._device.state().reported
        self._send(f"\r\n{_ON_THE_DISPLAY}  {shown['Uh']:4.1f}  {1000 * shown['Ih']:4.0f}"
                   f"  {abs(shown['Ug1']):4.1f}  {shown['Ua']:3.0f}  {shown['Ia']:5.2f}"
                   f"  {shown['Ug2']:3.0f}  {shown['Ig2']:5.2f}{_NO_RESULTS}", at_s)
        self._display_until = self._line_is_free_at
