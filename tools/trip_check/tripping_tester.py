"""The simulated tester with somebody at it who can spoil its day, and a
record of what became of that.

What a protection does after it trips -- the outputs taken off one after
another, the error that stands until the knob is turned -- the simulated
instrument does itself (``lm19/simulator/device.py``). :class:`TrippingTester`
takes the place of its port: it passes on what the application says and hears,
keeps all of it with the time and the thread it came from, and lets the drivers
of this folder trip a protection at a time of their choosing, cut the line, or
spoil an answer.
"""
from __future__ import annotations

import math
import threading
import time
from collections import Counter
from dataclasses import dataclass, replace
from typing import Callable, List, NamedTuple, Optional

from lm19.protocol import ERR_OVERIA
from lm19.simulator.device import Moment, VirtualDevice
from lm19.simulator.protocol_sim import VirtualTesterPort
from lm19.simulator.session import SimulatorSession

# A port with nothing to say is asked again and again: a dead one is waited
# for this long each time.
_EMPTY_POLL_S = 0.002
_SETS, _ASKS = "!", "?"


class Command(NamedTuple):
    """A setpoint as the tester was given it, with the error that stood."""

    at_s: float
    text: str
    err: int
    by_the_window: bool        # sent from the main thread, not by a worker

    def switches_on(self, *channels: str) -> bool:
        """Whether it asks one of *channels* for anything but zero."""
        name, _, value = self.text.strip(_SETS + ";").partition("=")
        return name in channels and value.strip("0") != ""


@dataclass
class Trigger:
    """Something to happen at a message to the tester: at the *nth* from now
    on that begins with *prefix*, right before it or right after."""

    prefix: str
    nth: int
    before: bool
    act: Callable[[], None]


class TrippingTester:
    """A port that trips. It outlives the ports it is wrapped around, as the
    tester outlives a disconnection.

    Times are those of ``time.monotonic``, which the application reads too:
    the clock of the instrument began with its port. ``line_time`` leaves the
    line at its 9600 baud when the instrument is made quicker than it is.
    """

    def __init__(self, session: SimulatorSession, *,
                 line_time: bool = False) -> None:
        self._session = session
        self._line_time = line_time
        # the window looks at the tester from its own thread
        self._lock = threading.RLock()
        self._port: Optional[VirtualTesterPort] = None
        self._began_at = time.monotonic()
        # the line is dead: nothing arrives, nothing is answered
        self.silent = False
        self.trigger: Optional[Trigger] = None
        # (question, its answer) -> what arrives of the answer
        self.spoil: Optional[Callable[[str, bytes], bytes]] = None
        self.commands: List[Command] = []
        self.questions: Counter[str] = Counter()

    def clear(self, shows_results: bool = False) -> None:
        """Nothing has happened to it yet, and nothing is wrong with it.
        *shows_results*: its display holds those of a measurement made from
        its own panel, and a trip begins no shut-down."""
        with self._lock:
            self.silent = False
            self.trigger = self.spoil = None
            self.commands = []
            self.questions = Counter()
            self.shorted = False
            if self._session.device is not None:
                self._device.forget_the_trip()
                self._device.forget_the_journal()
                if shows_results:
                    self._device.show_results()

    @property
    def _device(self) -> VirtualDevice:
        device = self._session.device
        assert device is not None, "the port has not been opened yet"
        return device

    # ── in the place of the port ─────────────────────────────────────────

    def wrap(self, port: VirtualTesterPort) -> TrippingTester:
        """Take the place of a port that has just been opened."""
        with self._lock:
            self._port = port
            port.spoils = self._spoiled
            if self._line_time:
                port.set_pace(self._session.time_scale, 1.0)
            port.catch_up()
            self._began_at = time.monotonic() - self._device.time_s
        return self

    @property
    def _line(self) -> VirtualTesterPort:
        assert self._port is not None, "wrap() has not been called"
        return self._port

    @property
    def is_open(self) -> bool:
        return self._line.is_open

    def close(self) -> None:
        self._line.close()

    def reset_input_buffer(self) -> None:
        self._line.reset_input_buffer()

    def write(self, data: bytes) -> int:
        text = data.decode("ascii", "ignore")
        self._pull(text, before=True)
        with self._lock:
            self.catch_up()
            if self.silent:
                return len(data)
            if text.startswith(_SETS):
                self.commands.append(Command(
                    time.monotonic(), text, self._device.err,
                    threading.current_thread() is threading.main_thread()))
            if text.startswith(_ASKS):
                self.questions[text] += 1
            self._line.write(data)
        self._pull(text, before=False)
        return len(data)

    def _spoiled(self, question: str, answer: str) -> str:
        if self.spoil is None:
            return answer
        return self.spoil(question, answer.encode("latin-1")).decode("latin-1")

    def read(self, size: int = 1) -> bytes:
        if self.silent:
            time.sleep(_EMPTY_POLL_S)
            return b""
        with self._lock:
            return self._line.read(size)

    def _pull(self, text: str, before: bool) -> None:
        trigger = self.trigger
        if (trigger is None or trigger.before != before
                or not text.startswith(trigger.prefix)):
            return
        trigger.nth -= 1
        if trigger.nth == 0:
            self.trigger = None
            trigger.act()

    # ── what happens at the tester ───────────────────────────────────────

    def catch_up(self) -> None:
        """Let the tester do what it did by itself since it was last asked."""
        with self._lock:
            self._line.catch_up()

    def trip(self, flag: int = ERR_OVERIA) -> None:
        """One of its protections trips, now."""
        with self._lock:
            self.catch_up()
            self._device.raise_error(flag)

    def trip_from(self, at_s: float, flag: int = ERR_OVERIA) -> None:
        """One of its protections trips at a time, or as soon after it as
        what it watches is on."""
        self._device.trip_from(at_s - self._began_at, flag)

    @property
    def shorted(self) -> bool:
        """A short circuit in the socket: the anode trips whenever it is on."""
        return self._session.faults.anode_shorted

    @shorted.setter
    def shorted(self, shorted: bool) -> None:
        self._session.set_faults(replace(self._session.faults, anode_shorted=shorted))

    def turn_the_knob(self) -> bool:
        """Somebody turns the knob. Whether the tester heeds it: only when
        the shut-down is over."""
        with self._lock:
            self.catch_up()
            return self._device.turn_the_knob()

    def switch_off(self) -> None:
        """At the mains: it forgets everything, its error as well."""
        with self._lock:
            self.catch_up()
            self.silent = True
            self._device.restart()

    def switch_on(self) -> None:
        self.silent = False

    # ── what became of it ────────────────────────────────────────────────

    @property
    def history(self) -> List[Moment]:
        """What it was set to and from when on, up to now."""
        with self._lock:
            self.catch_up()
            return [moment._replace(at_s=moment.at_s + self._began_at)
                    for moment in self._device.journal]

    @property
    def trips(self) -> List[float]:
        """When an error appeared that had not stood before."""
        moments = self.history
        before = [0] + [moment.err for moment in moments]
        return [moment.at_s for moment, stood in zip(moments, before)
                if moment.err & ~stood]

    def seconds(self, what: Callable[[Moment], bool],
                since: float = -math.inf, until: float = math.inf) -> float:
        """For how long *what* (of :class:`Moment`) was so, between two
        times."""
        moments = self.history
        ends = [moment.at_s for moment in moments[1:]] + [time.monotonic()]
        return sum(max(0.0, min(end, until) - max(moment.at_s, since))
                   for moment, end in zip(moments, ends) if what(moment))
