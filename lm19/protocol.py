"""The wire of the tester: what it is told and asked over its serial port, and
what comes back.

A setpoint is ``!Name=Value;``. It is sent twice, for the firmware takes one
only when it has come twice the same, and nothing acknowledges it. A question
is ``?Name;`` for what is set and ``?:Name;`` for what is measured; ``?:Ms;``
brings every measured value of one frame, with a checksum. Values travel as
whole numbers: how fine each of them is, is said by ``WIRE_STEP``, and the
``encode_*`` / ``decode_*`` functions turn them into volts and amperes. No
calibration is applied here.
"""
from __future__ import annotations

import logging
import re
import time
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass
from typing import Callable, Dict, FrozenSet, Iterable, Iterator, List, Optional, Tuple, TypeVar
import serial
from lm19.constants import EPS, IA_HW_SCALE, IA_RANGES, SIMULATED_PORT

log = logging.getLogger(__name__)


PARAM_RE = re.compile(r"([A-Za-z0-9]+)=([0-9]+);")

DEFAULT_BAUDRATE = 9600
DEFAULT_SERIAL_TIMEOUT_S = 0.3
DEFAULT_SERIAL_WRITE_TIMEOUT_S = 0.3
DEFAULT_READ_PARAM_TIMEOUT_S = 1.0
# What the tester holds it answers at once: 36 ms at worst from the question to
# the last byte, where a reading may be held back for a fresh frame. An answer
# that is not there by then is lost, and somebody waits for it with a voltage
# on the tube. (Less than one wait of the port for a byte, so it is one.)
SETPOINT_ANSWER_WITHIN_S = 0.25
# How long the thread of the window waits for one: it hears no button
# meanwhile, and the one that takes the voltage off is among them. The tester
# holds a reading of the anode current back for a fresh frame, 0.3 s at most,
# and a snapshot is 80 ms on its way.
ANSWER_TO_THE_WINDOW_S = 0.5
# The answer to a question nobody waits for any more ends this long after it
# was asked: a snapshot takes 96 ms, one held back for a fresh frame 400.
_ANSWER_ENDS_WITHIN_S = 0.4
DEFAULT_READ_LCD_TIMEOUT_S = 2.0
DEFAULT_SET_PARAM_DELAY_S = 0.05
# The line is quiet when no byte has come for this long: an answer comes one
# byte after another, and between two of them the firmware may draw its
# display (16 ms).
_QUIET_S = 0.03
# LCD dump (ESC): CRLF, then the 62-position display buffer in which the
# firmware sends each of its 11 NUL separators as two spaces — 73 characters
# on the wire. The dump ends when the device stops sending: at 9600 baud the
# bytes are ~1 ms apart, so a 50 ms gap means the line is complete.
LCD_DUMP_LEN = 73
LCD_DUMP_IDLE_S = 0.05

# ── Hardware precision constants (from PROTOCOL_COM.md) ──────────────
# Ua / Ug2: 8-bit PWM, 300 V / 310 steps ≈ 0.97 V/step → round to 1 V
UA_RESOLUTION_V = 1.0
UG2_RESOLUTION_V = 1.0
# Ug1: charge-pump + 10-bit ADC, Vref ≈ 3.6 V → 0.036 V/LSB
UG1_RESOLUTION_V = 0.04     # min reliable step (≥1 ADC LSB)
# Ia: 10-bit ADC, two ranges
IA_NOISE_200MA = 0.05        # mA, noise after 64×N averaging (200 mA range)
IA_NOISE_SHARE = 0.0016      # ... that of a tube itself: a share of its current
# Ia hardware scaling: firmware raw integer → mA
# IA_HW_SCALE imported from lm19.constants

# Absolute min/max bounds for δ (clamp after percentage calculation)
DELTA_UA_MIN_V = 10.0       # min δUa — below this SNR is poor for Rp
DELTA_UA_MAX_V = 50.0       # max δUa — above this non-linearity grows
DELTA_UG1_MIN_V = 0.5       # min δUg1 — RCA standard ≈ 1V; 0.5V is safe floor
DELTA_UG1_MAX_V = 2.0       # max δUg1 — keeps S measurement local
DELTA_UG2_MIN_V = 5.0       # min δUg2
DELTA_UG2_MAX_V = 50.0      # max δUg2

# ── The names the tester knows its values by ─────────────────────────
# A command with a name it does not know is dropped without a word: the
# names are written here and nowhere else in the program. (The simulator
# has a table of its own: it stands for the instrument.)
PARAM_UA = "Ua"
PARAM_UG1 = "Ug1"
PARAM_UG2 = "Ug2"
PARAM_UH = "Uh"
PARAM_IH = "Ih"
PARAM_AN = "An"
# ... measured and never told,
PARAM_IA = "Ia"
PARAM_IG2 = "Ig2"
# the range of the last anode current sent, the error that stands
PARAM_IA_RANGE = "Rg"
PARAM_ERRORS = "Er"
SET_PARAMS = frozenset({
    PARAM_UA, PARAM_UG1, PARAM_UG2, PARAM_UH, PARAM_IH, PARAM_AN})
READ_PARAMS = SET_PARAMS | {
    PARAM_IA, PARAM_IG2, PARAM_IA_RANGE, PARAM_ERRORS}

# One step of each output on the wire: what it is told goes out rounded to one,
# and what is read of it comes back in whole ones.
WIRE_STEP: Dict[str, float] = {
    PARAM_UA: UA_RESOLUTION_V, PARAM_UG2: UG2_RESOLUTION_V, PARAM_UG1: 0.01,
    PARAM_UH: 0.1, PARAM_IH: 0.01}


# What becomes of a value on the wire, in its steps. On the way out it is
# rounded, by half a step either way; on the way back the tester drops the
# fraction, up to a whole one.
_WIRE_ADDS, _WIRE_TAKES = 0.5, 1.5


def wire_room(name: str) -> float:
    """How far from what it was told an output may read with nothing wrong
    but the wire."""
    return _WIRE_TAKES * WIRE_STEP[name]


# How far from where it was sent a heater may stand and be there: it is
# regulated by its own reading. (Those of the anode, the screen and the grid
# are settings of the program.)
COMES_WITHIN: Dict[str, float] = {PARAM_UH: 0.1, PARAM_IH: 0.01}


def same_setpoint(name: str, one: float, other: float) -> bool:
    """Whether the two go out on the wire as one: an output that stands on
    the first need not be sent to the second."""
    return abs(one - other) <= WIRE_STEP[name] / 2


def reads_as_told(name: str, told: float, reads: float, tolerance: float) -> bool:
    """Whether what is read of an output is what it was told, as finely as
    the wire carries the two (physical values; a bias is carried without its
    sign, and what it loses is depth).

    *tolerance* is how far off the output may stand, and what the wire loses
    comes on top of it. Without that an anode asked for 163.6 V, told 164 and
    read as 163 passed for one that did not come up."""
    step = WIRE_STEP[name]
    more = (told - reads) if told < 0.0 else (reads - told)
    return -tolerance - _WIRE_TAKES * step - EPS <= more <= tolerance + _WIRE_ADDS * step + EPS


# Global debug logger for params
_debug_params_enabled = False
_debug_params_file: Optional[Path] = None


def setup_param_debug(enabled: bool, file_path: Optional[str] = None) -> None:
    """Enable/disable parameter debug logging."""
    global _debug_params_enabled, _debug_params_file
    _debug_params_enabled = enabled
    if file_path:
        _debug_params_file = Path(file_path)
        _debug_params_file.parent.mkdir(parents=True, exist_ok=True)


def _debug_param_log(message: str) -> None:
    """Log parameter debug message to console and file."""
    if not _debug_params_enabled:
        return
    ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    line = f"[{ts}] {message}"
    # Console output
    print(line)
    # File output
    if _debug_params_file:
        try:
            with _debug_params_file.open("a", encoding="utf-8") as f:
                f.write(f"{datetime.now().strftime('%Y-%m-%d')} {line}\n")
        except OSError:
            log.debug("Failed to write debug params file", exc_info=True)


def _decode_param_value(name: str, raw: int) -> str:
    """Decode raw parameter value to human-readable format — by the
    decoders of the protocol itself, so the debug log cannot read a value
    at another scale than the program does."""
    decoders = {
        PARAM_UA: lambda v: f"{v} V",
        PARAM_UG1: lambda v: f"{decode_ug1(v):.2f} V",
        PARAM_UG2: lambda v: f"{v} V",
        PARAM_UH: lambda v: f"{decode_uh(v):.2f} V",
        PARAM_IH: lambda v: f"{decode_ih(v):.3f} A",
        PARAM_IA: lambda v: f"{decode_ia(v):.2f} mA",
        PARAM_IG2: lambda v: f"{decode_ig2(v):.2f} mA",
        PARAM_AN: lambda v: f"{v}",
    }
    decoder = decoders.get(name)
    if decoder:
        return f"{raw} -> {decoder(raw)}"
    return str(raw)


@dataclass
class ParamValue:
    name: str
    value: int


# ── Measured-value snapshot (firmware 1.16.Y.12 and newer) ───────────
# ``?:Ms;`` answers with every measured value of one firmware frame in one
# reply, closed by a CRC-8 over the text before '*':
#   Ms=Ua=250,Ug2=250,Uh=63,Ih=76,Ug1=1200,Ia=1234,Ig2=12,Rg=0,Er=0*5A;
# The query exists only with the ':' marker, so a lost ':' is a timeout, not
# a setpoint read-back taken for a measurement.
SNAPSHOT_QUERY = "?:Ms;"
SNAPSHOT_FIELDS = (PARAM_UA, PARAM_UG2, PARAM_UH, PARAM_IH, PARAM_UG1, PARAM_IA, PARAM_IG2,
                   PARAM_IA_RANGE, PARAM_ERRORS)
# ... those of a figure and a unit
_OF_THE_SNAPSHOT = tuple(name for name in SNAPSHOT_FIELDS if name not in (PARAM_IA_RANGE, PARAM_ERRORS))
SNAPSHOT_RE = re.compile(r"Ms=([A-Za-z0-9=,]*)\*([0-9A-Fa-f]{2});")
CRC8_POLY = 0x07


def crc8(data: bytes) -> int:
    """CRC-8 as the firmware computes it: polynomial 0x07, init 0, MSB first
    (check value: ``b"123456789"`` -> ``0xF4``)."""
    crc = 0
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = ((crc << 1) ^ CRC8_POLY) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return crc


@dataclass(frozen=True)
class Snapshot:
    """Raw wire values of one ``?:Ms;`` reply, in the units of the single
    ``?:X;`` replies; ``ia_range`` is decoded like ``?Rg;``."""
    ua: int
    ug2: int
    uh: int
    ih: int
    ug1: int
    ia: int
    ig2: int
    ia_range: int
    er: int


def parse_snapshot(raw: str) -> Snapshot:
    """Parse and verify a snapshot reply; ``BadReply`` says what is wrong."""
    m = SNAPSHOT_RE.search(raw)
    if not m:
        raise BadReply("Invalid snapshot", raw)
    body = raw[m.start():m.start(2) - 1]              # 'M' .. the last byte before '*'
    expected = int(m.group(2), 16)
    actual = crc8(body.encode("ascii"))
    if actual != expected:
        raise BadReply(f"Snapshot CRC mismatch: computed {actual:02X}, received {expected:02X}", raw)
    pairs = [p.split("=") for p in m.group(1).split(",")]
    if any(len(p) != 2 for p in pairs):
        raise BadReply("Snapshot field without a value", raw)
    names = [p[0] for p in pairs]
    # Fields are taken by name: the order is the firmware's choice, and a
    # field a newer firmware adds is ignored rather than refused — only a
    # missing or repeated one makes the reply unusable.
    missing = [f for f in SNAPSHOT_FIELDS if f not in names]
    repeated = sorted({f for f in names if names.count(f) > 1})
    if missing or repeated:
        raise BadReply(f"Snapshot fields missing {missing}, repeated {repeated}", raw)
    v = {name: int(value) for name, value in pairs}
    return Snapshot(ua=v[PARAM_UA], ug2=v[PARAM_UG2], uh=v[PARAM_UH], ih=v[PARAM_IH],
                    ug1=v[PARAM_UG1], ia=v[PARAM_IA], ig2=v[PARAM_IG2],
                    ia_range=decode_ia_range(v[PARAM_IA_RANGE]), er=v[PARAM_ERRORS])


# How urgent a thread is on the wire: the poll, whose readings can wait; a
# question of the window, which hears no button until it is answered - it goes
# before the poll, and waits its turn beside a run; a voltage taken off in
# the background, before all the readings that go on beside it; the commands
# of the window; everything off, from a thread of Windows that ends the program
# in a second, whatever the window is at.
_THE_POLL = 0
_BEFORE_THE_POLL = 1
_BEFORE_READINGS = 2
_BEFORE_ALL = 3
_BEFORE_THE_WINDOW = 4


class BadReply(ValueError):
    """An answer that makes no sense, or that did not come (``silent``). Every
    one of them is of this class: a bare ``ValueError`` is a mistake of the
    program, and is not told as one of the tester."""

    def __init__(self, what: str, raw: str) -> None:
        super().__init__(f"{what}: {raw!r}")
        self.silent = not raw.strip()


class PortClosed(RuntimeError):
    """An exchange over a port that is not open."""

    def __init__(self) -> None:
        super().__init__("Serial port is not open")


class WireTaken(ValueError):
    """An exchange given up because commands that cannot wait have the wire
    (``LM19Serial.goes_first``). A ``ValueError`` like every answer that did
    not come: whoever reads treats it as one."""

    def __init__(self) -> None:
        super().__init__("the wire was taken by commands that cannot wait")


class KeptAtRest(RuntimeError):
    """A setpoint that does not go out: an emergency stop keeps its output at
    rest, or the grid shut (``LM19Serial.keep_at_rest``)."""

    def __init__(self, name: str, value: int) -> None:
        super().__init__(f"{name}={value} is not sent: an emergency stop keeps the outputs at rest")


_Answer = TypeVar("_Answer")


class LM19Serial:
    """The port of the tester, for every thread of the program: one exchange
    at a time, those that cannot wait first (``goes_first`` and the ones after
    it).

    An answer that is lost, or comes spoiled, is asked for once more. What
    does not come then is raised: ``BadReply``, ``PortClosed``, or what the
    driver of the port says; an exchange that gave way to a more urgent one,
    as ``WireTaken``.
    """

    def __init__(
        self,
        port: str,
        baudrate: int = DEFAULT_BAUDRATE,
        timeout: float = DEFAULT_SERIAL_TIMEOUT_S,
        write_timeout: float = DEFAULT_SERIAL_WRITE_TIMEOUT_S,
        read_param_timeout: float = DEFAULT_READ_PARAM_TIMEOUT_S,
        read_lcd_timeout: float = DEFAULT_READ_LCD_TIMEOUT_S,
        set_param_delay_s: float = DEFAULT_SET_PARAM_DELAY_S,
    ) -> None:
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.write_timeout = write_timeout
        self.read_param_timeout = read_param_timeout
        self.read_lcd_timeout = read_lcd_timeout
        self.set_param_delay_s = set_param_delay_s
        self.ser: Optional[serial.Serial] = None
        self.tx_bytes = 0
        self.rx_bytes = 0
        self.last_rx_time: Optional[float] = None      # by the monotonic clock
        self.lock = threading.Lock()
        # the threads that have said how urgent they are, and which they are
        self._ahead: List[Tuple[int, int]] = []
        # until when the answer to a question given up may still be coming
        self._answer_owed_until: Optional[float] = None
        # nothing has come since a question was asked twice in vain
        self._line_is_silent = False
        # the outputs that take nothing but zero any more, and the bias no
        # shallower one than which the grid takes
        self._kept_at_rest: FrozenSet[str] = frozenset()
        self._grid_kept_at = 0
        self.trace_enabled = False
        self.trace_path: Optional[Path] = None
        # why it is not written any more, for whoever tells the user
        self.trace_failed = ""

    def open(self) -> None:
        if self.ser and self.ser.is_open:
            return
        if self.port == SIMULATED_PORT:
            # The built-in simulated instrument: same five members this class
            # uses from a serial port, no hardware and no driver involved.
            from lm19.simulator.session import session

            self.ser = session.open_port()
            return
        self.ser = serial.Serial(
            port=self.port,
            baudrate=self.baudrate,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            timeout=self.timeout,
            write_timeout=self.write_timeout,
        )

    def close(self) -> None:
        if self.ser and self.ser.is_open:
            self.ser.close()

    def _pushed_aside(self) -> bool:
        """Whether another thread has commands more urgent than this one's. A
        question of the window is that to the poll alone: to a run an exchange
        pushed aside is a link that failed, and "Take a point" ended a scan."""
        me, claims = threading.get_ident(), tuple(self._ahead)      # (they come and go meanwhile)
        gives_way_to = _BEFORE_THE_POLL if (_THE_POLL, me) in claims else _BEFORE_READINGS
        urgency, thread = max(claims, key=lambda claim: claim[0], default=(_THE_POLL, me))
        return urgency >= gives_way_to and thread != me

    @contextmanager
    def _turn(self) -> Iterator[None]:
        """The wire for one exchange. Nobody waits for it while another
        thread goes first: the exchange is given up (``WireTaken``)."""
        if self._pushed_aside():
            raise WireTaken()
        with self.lock:
            # (it may have come first while this one waited for the lock)
            if self._pushed_aside():
                raise WireTaken()
            yield

    @contextmanager
    def goes_first(self) -> Iterator[None]:
        """For commands that cannot wait: an emergency stop, and everything
        the thread of the window sends (it hears no button meanwhile). With
        the answers of the tester lost a reading held the wire for two seconds
        and the next one after it, while the commands would have got through.
        Inside, a reading of another thread lets go of the wire at its next
        byte or ``timeout``, and no other thread starts an exchange."""
        with self._claim(_BEFORE_ALL):
            yield

    @contextmanager
    def goes_before_the_window(self) -> Iterator[None]:
        """... for what a thread of Windows takes off before the program is
        gone: the window itself lets go of the wire. (Two that go first are one
        after another: closed over "Apply all", the console had the wire
        refused, and 250 V stayed on the tube.)"""
        with self._claim(_BEFORE_THE_WINDOW):
            yield

    @contextmanager
    def goes_before_readings(self) -> Iterator[None]:
        """... for a voltage taken off in the background: it lets nobody
        read in between, and gives way to ``goes_first``."""
        with self._claim(_BEFORE_READINGS):
            yield

    @contextmanager
    def reads_first(self) -> Iterator[None]:
        """... for a question of the window, or its command over a run that goes
        on: before the poll, and briefly. It pushes no run aside, and a voltage
        taken off in the background goes before it: a reading taken with a
        button meanwhile broke its reset off."""
        with self._claim(_BEFORE_THE_POLL):
            yield

    @contextmanager
    def polls(self) -> Iterator[None]:
        """... for readings taken over and over, which give way to everybody."""
        with self._claim(_THE_POLL):
            yield

    def _cannot_wait(self) -> bool:
        """Whether this is the thread of the window at its exchanges: it asks
        once, and briefly."""
        me = threading.get_ident()
        return any((urgency, me) in self._ahead
                   for urgency in (_BEFORE_THE_POLL, _BEFORE_ALL, _BEFORE_THE_WINDOW))

    def _answer_within_s(self) -> float:
        return (min(self.read_param_timeout, ANSWER_TO_THE_WINDOW_S) if self._cannot_wait()
                else self.read_param_timeout)

    @contextmanager
    def _claim(self, urgency: int) -> Iterator[None]:
        claim = (urgency, threading.get_ident())
        self._ahead.append(claim)
        try:
            yield
        finally:
            self._ahead.remove(claim)

    def reopen(self) -> None:
        """Close and reopen the serial port (e.g. after USB-Serial reconnect).

        The old ``serial.Serial`` object is dead after adapter disconnect;
        we must create a fresh one on the same port.
        """
        with self._turn():
            try:
                if self.ser:
                    self.ser.close()
            except OSError:
                # Port already gone or OS-level close failure — we're
                # about to reopen anyway. Programming errors propagate.
                pass
            self.ser = None
            self.open()

    def is_open(self) -> bool:
        return bool(self.ser and self.ser.is_open)

    def keep_at_rest(self, names: Iterable[str], grid: int = 0) -> None:
        """After an emergency stop: from now on these outputs take nothing but
        zero, whoever sends it, for as long as this connection lasts, and the
        grid no bias shallower than *grid* (as the wire carries it): opened, it
        would stand so under the next voltage, of another connection. A run
        asks whether to stop before it sends a setpoint; a question asked
        before the stop is answered after it, and what it was asked for is
        begun; a window open over the main one goes on with its own work. None
        of them puts a voltage back on the tube."""
        self._kept_at_rest = frozenset(names)
        self._grid_kept_at = grid

    @property
    def is_kept_at_rest(self) -> bool:
        return bool(self._kept_at_rest)

    def flush_input(self) -> None:
        """Discard all pending bytes in the serial input buffer."""
        if self.ser and self.ser.is_open:
            self.ser.reset_input_buffer()

    def _write(self, text: str) -> None:
        if not self.ser or not self.ser.is_open:
            raise PortClosed()
        payload = text.encode("ascii")
        self.ser.write(payload)
        self.tx_bytes += len(payload)
        self._trace_log(f"TX {text}")

    def _read_until_semicolon(self, timeout: float = DEFAULT_READ_PARAM_TIMEOUT_S) -> str:
        if not self.ser or not self.ser.is_open:
            raise PortClosed()
        buf = bytearray()
        start = time.monotonic()
        while time.monotonic() - start < timeout:
            if self._pushed_aside():
                self._answer_owed_until = start + _ANSWER_ENDS_WITHIN_S
                raise WireTaken()
            ch = self.ser.read(1)
            if not ch:
                continue
            buf += ch
            self._line_is_silent = False
            self.rx_bytes += 1
            self.last_rx_time = time.monotonic()
            if ch == b";":
                break
        return buf.decode("ascii", errors="ignore")

    def _hear_out_the_answer_given_up(self) -> None:
        """Before a question: the answer to one that was given up half-way,
        or rejected, may still be on the wire, and its tail would be read as
        the answer to this one. It is over with its ``;``, or when it can
        come no more. Then nothing in the input is the answer to the
        question about to be asked, and it goes: an answer read by nobody,
        or one that came after it was waited for, left every next answer
        the one to the question before."""
        until, self._answer_owed_until = self._answer_owed_until, None
        while (until is not None and self.ser and self.ser.is_open
               and time.monotonic() < until):
            if self._pushed_aside():
                self._answer_owed_until = until
                raise WireTaken()
            if self.ser.read(1) == b";":
                break
        self.flush_input()

    def _owe_an_answer(self, heard_before: int) -> None:
        """A question that ends without its answer: where something came
        (more bytes than *heard_before*) and was not it, the answer may be
        on its way still, and the next question hears it out first. One
        that heard nothing owes nothing: on a dead line every question
        would wait for it once more."""
        if self.rx_bytes != heard_before:
            self._answer_owed_until = time.monotonic() + _ANSWER_ENDS_WITHIN_S

    def _drain(self) -> None:
        """Let the tester finish what it is sending, and drop it: a reply
        that was rejected may have been the tail of an earlier one, with its
        own still on the way. Over when the line is quiet (``_QUIET_S``), or
        when an answer can come no more."""
        if not self.ser or not self.ser.is_open:
            return
        began = last = time.monotonic()
        while (time.monotonic() - last < _QUIET_S
               and time.monotonic() - began < _ANSWER_ENDS_WITHIN_S):
            if self._pushed_aside():
                self._answer_owed_until = began + _ANSWER_ENDS_WITHIN_S
                raise WireTaken()
            if self.ser.read(1):
                last = time.monotonic()
        self.flush_input()

    def _read_param_response(self, within_s: float) -> ParamValue:
        raw = self._read_until_semicolon(timeout=within_s)
        self._trace_log(f"RX {raw}")
        raw = raw.strip()
        raw = raw.lstrip("\r\n")
        match = PARAM_RE.search(raw)
        if not match:
            raise BadReply("Invalid response", raw)
        return ParamValue(name=match.group(1), value=int(match.group(2)))

    def set_param(self, name: str, value: int, delay: Optional[float] = None) -> None:
        """Send a setpoint, as the wire carries it. Nothing tells whether the
        tester has taken it: whoever has to know asks (``safe_reset.bring``).
        ``KeptAtRest`` - after an emergency stop."""
        if name not in SET_PARAMS:
            # a mistake of the program, not one of the errors of a port
            raise KeyError(f"the tester takes no command {name!r}")
        cmd = f"!{name}={value};"
        _debug_param_log(f"SET {name} = {_decode_param_value(name, value)}")
        set_delay = self.set_param_delay_s if delay is None else delay
        with self._turn():
            if (value and name in self._kept_at_rest) or (
                    name == PARAM_UG1 and value < self._grid_kept_at):
                raise KeptAtRest(name, value)
            self._write(cmd)
            time.sleep(set_delay)
            self._write(cmd)

    def _asked_twice_locked(self, ask: Callable[[], _Answer], what: str,
                            after_silence: bool = True) -> _Answer:
        """What the question *ask* brings; the caller holds ``self.lock``.

        Asked once more when its answer is lost on the way, comes spoiled or is
        another's: a single one ended a test of ten minutes. Where nothing was
        heard at all it may be the line that is gone, and every question more
        is a second for whoever waits: a line twice silent is asked once until
        something is heard of it, and not even that where a voltage on the tube
        waits for the answer (*after_silence*).
        """
        asked_at, heard = time.monotonic(), self.rx_bytes
        try:
            return ask()
        except WireTaken:
            raise
        except ValueError as exc:
            if self.rx_bytes != heard:
                log.warning("%s rejected: %s — draining and retrying", what, exc)
                self._drain()
            elif after_silence and not self._line_is_silent:
                log.warning("%s: no answer — retrying", what)
                # (it may only be late)
                self._answer_owed_until = asked_at + _ANSWER_ENDS_WITHIN_S
            else:
                raise
        heard = self.rx_bytes
        try:
            return ask()
        except WireTaken:
            raise
        except ValueError:
            self._owe_an_answer(heard)
            self._line_is_silent = self.rx_bytes == heard
            raise

    def _get_param_locked(self, name: str, real: bool, within_s: float) -> int:
        """Ask for one value, once; the caller holds ``self.lock``."""
        self._hear_out_the_answer_given_up()
        self._write(f"?{':' if real else ''}{name};")
        pv = self._read_param_response(within_s)
        if pv.name != name:
            raise BadReply(f"Unexpected param {pv.name}, expected {name}", pv.name)
        _debug_param_log(f"GET {name}{'(real)' if real else ''} = {_decode_param_value(name, pv.value)}")
        return pv.value

    def _value_locked(self, name: str, real: bool, within_s: Optional[float] = None,
                      after_silence: bool = True) -> int:
        """... and once more, should its answer not come as one."""
        if name not in READ_PARAMS:
            raise KeyError(f"the tester has no value {name!r}")
        wait_s = self._answer_within_s() if within_s is None else within_s
        return self._asked_twice_locked(lambda: self._get_param_locked(name, real, wait_s),
                                        f"The answer about {name}", after_silence and not self._cannot_wait())

    def get_param(self, name: str, real: bool = False) -> int:
        with self._turn():
            return self._value_locked(name, real)

    def ask_setpoint(self, name: str) -> int:
        """What the tester holds for a parameter, by an answer of its own.

        An answer that came late, or twice, stays in the input and leaves
        every next question of that name with the answer to the one before:
        what is there when this one is asked is dropped.
        """
        with self._turn():
            return self._value_locked(
                name, real=False,
                within_s=min(SETPOINT_ANSWER_WITHIN_S, self.read_param_timeout),
                after_silence=False)

    def get_ia_real(self) -> Tuple[int, int]:
        """Read the actual anode current with the range it was measured on.

        Returns ``(raw Ia, range)`` with the range decoded to ``IA_RANGE_20MA``
        / ``IA_RANGE_200MA``. ``?Rg;`` describes the *last Ia value the
        firmware sent*, so both queries run under one lock: another thread's
        ``?:Ia;`` slipping in between would make the range describe the
        wrong reading.
        """
        with self._turn():
            raw = self._value_locked(PARAM_IA, real=True)
            rg = self._value_locked(PARAM_IA_RANGE, real=False)
        return raw, decode_ia_range(rg)

    def get_snapshot(self) -> Snapshot:
        """Every measured value of one firmware frame in one reply (``?:Ms;``).

        A rejected reply (CRC mismatch, wrong fields, a foreign reply left in
        the buffer, silence) is logged, the input drained and the query sent
        once more; the second rejection raises ``ValueError``.
        """
        with self._turn():
            return self._asked_twice_locked(self._get_snapshot_locked, "Snapshot", not self._cannot_wait())

    def _get_snapshot_locked(self) -> Snapshot:
        self._hear_out_the_answer_given_up()
        self._write(SNAPSHOT_QUERY)
        raw = self._read_until_semicolon(timeout=self._answer_within_s())
        self._trace_log(f"RX {raw}")
        snap = parse_snapshot(raw)
        _debug_param_log("SNAPSHOT " + ", ".join(
            f"{name}={_decode_param_value(name, getattr(snap, name.lower()))}" for name in _OF_THE_SNAPSHOT)
            + f", {PARAM_IA_RANGE}={snap.ia_range}, {PARAM_ERRORS}={snap.er}")
        return snap

    def request_lcd_copy(self) -> None:
        with self._turn():
            self._write("\x1b")

    def read_lcd_copy(self, timeout: Optional[float] = None) -> str:
        """Read the LCD dump that follows ``request_lcd_copy``.

        Returns the display line without its leading CRLF — ``LCD_DUMP_LEN``
        characters from a healthy device. The line is read until the device
        goes quiet (``LCD_DUMP_IDLE_S`` without a byte) or *timeout* expires;
        a fixed length would leave the tail of the dump in the input buffer,
        to be mistaken for the next parameter reply.
        """
        timeout = timeout if timeout is not None else self.read_lcd_timeout
        if not self.ser or not self.ser.is_open:
            raise PortClosed()
        with self._turn():
            start = time.monotonic()
            buf = bytearray()
            last_byte = start
            while not self._pushed_aside():
                now = time.monotonic()
                if now - start >= timeout:
                    break
                if buf and now - last_byte >= LCD_DUMP_IDLE_S:
                    break
                ch = self.ser.read(1)
                if not ch:
                    continue
                buf += ch
                self.rx_bytes += 1
                self.last_rx_time = time.monotonic()
                last_byte = time.monotonic()
            text = buf.decode("ascii", errors="ignore")
            if text.startswith("\r\n"):
                text = text[2:]
            self._trace_log(f"RX LCD {text}")
            return text

    def stats(self) -> Tuple[int, int, Optional[float]]:
        return self.tx_bytes, self.rx_bytes, self.last_rx_time

    def set_trace(self, enabled: bool, path: Optional[Path] = None) -> None:
        self.trace_enabled = enabled
        self.trace_failed = ""
        if enabled and path:
            self.trace_path = path

    def _trace_log(self, message: str) -> None:
        """A line of the log of the port. One that cannot be written - a disk
        that is full, a file somebody holds - ends the log and nothing else:
        raised between the two copies of a command, the error left the outputs
        of a sound port under voltage."""
        if not self.trace_enabled or not self.trace_path:
            return
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        try:
            self.trace_path.parent.mkdir(parents=True, exist_ok=True)
            with self.trace_path.open("a", encoding="utf-8") as f:
                f.write(f"{ts} {message}\n")
        except OSError as exc:
            self.trace_enabled = False
            self.trace_failed = str(exc)
            log.warning("The log of the port is not written any more: %s", exc)


def encode_uh(volts: float) -> int:
    return int(round(volts * 10.0))


def decode_uh(raw: int) -> float:
    return raw / 10.0


def encode_ih(amps: float) -> int:
    return int(round(amps * 100.0))


def decode_ih(raw: int) -> float:
    return raw / 100.0


def encode_ug1(volts: float) -> int:
    """Encode Ug1 voltage to raw protocol value (hundredths of V).

    Example: -2.06 V → 206.  Range 0-2400 (0-24.00 V).
    """
    return int(round(abs(volts) * 100.0))


def decode_ug1(raw: int) -> float:
    """Decode raw Ug1 protocol value (hundredths of V) to physical voltage.

    Example: 206 → -2.06 V.
    """
    return -(raw / 100.0)


def decode_ig2(raw: int) -> float:
    return raw / 100.0


def decode_ia(raw: int) -> float:
    """Decode raw Ia protocol value to physical mA."""
    return float(raw) * IA_HW_SCALE


def decode_ia_range(raw: int) -> int:
    """Validate an ``Rg=`` reply: ``IA_RANGE_20MA`` or ``IA_RANGE_200MA``.

    Anything else is a corrupt reply (data error) — the range selects the
    calibration slot, so it must not be guessed.
    """
    if raw not in IA_RANGES:
        raise BadReply("Invalid Ia range reply", str(raw))
    return raw


# --- Hardware error flags (Er bitmask from firmware) ---
ERR_OVERIH = 0x01   # Ih overcurrent
ERR_OVERIA = 0x02   # Ia overcurrent
ERR_OVERIG = 0x04   # Ig2 overcurrent
ERR_OVERTE = 0x08   # Overheat

# Abbreviation → i18n tooltip key
ERR_FLAGS = [
    (ERR_OVERIH, "OC:Ih", "live.err_overih"),
    (ERR_OVERIA, "OC:Ia", "live.err_overia"),
    (ERR_OVERIG, "OC:Ig2", "live.err_overig"),
    (ERR_OVERTE, "OT",     "live.err_overte"),
]


def decode_snapshot(snap: Snapshot) -> dict[str, float | int]:
    """Physical (uncalibrated) values of a snapshot, keyed like a measurement
    point: the decode each single ``?:X;`` reply gets, so a call site swaps
    its nine queries for one ``get_snapshot()`` without changing anything
    downstream. ``ia_range`` and ``er`` pass through as integers."""
    return {
        "ua": float(snap.ua),
        "ug1": decode_ug1(snap.ug1),
        "ug2": float(snap.ug2),
        "ia": decode_ia(snap.ia),
        "ig2": decode_ig2(snap.ig2),
        "uh": decode_uh(snap.uh),
        "ih": decode_ih(snap.ih),
        "ia_range": snap.ia_range,
        "er": snap.er,
    }


def decode_err(raw: int) -> list[tuple[str, str]]:
    """Decode Er bitmask into list of (abbreviation, i18n_key) tuples."""
    return [(abbr, key) for mask, abbr, key in ERR_FLAGS if raw & mask]
