"""The commands of an emergency stop wait for nobody on the wire.

With the answers of the tester lost and its commands still getting through, a
reading held the wire for two attempts of a second each, the next one took it
after, and the stop stood in the same queue: the anode went off 2.2 s after
the button, 5.3 s in the middle of a scan. With the "Calibration" tab open it
was 5.9 s: the tab read the tester itself, on the thread of the window, and
the click was not even heard.
"""
from __future__ import annotations

import ast
import inspect
import threading
import time
from contextlib import contextmanager
from typing import Any, Callable, Dict, FrozenSet, Iterator, List, Optional, Tuple
from unittest.mock import MagicMock

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox
from serial import SerialException

from app import manual_tab, workers
from app.main_window import MainWindow
from app.manual_tab import ManualTab
from app.trip_words import why_nothing_is_read
from app.workers import (
    CheckComWorker,
    ParamPoller,
    PreheatWorker,
    ResetWorker,
    ScanWorker,
)
from i18n_setup import t
from lm19 import protocol, safe_reset
from lm19.app_config import AppConfig
from lm19.calibration import CalibrationData
from lm19.constants import IA_RANGE_200MA, SIMULATED_PORT
from lm19.protocol import (
    SETPOINT_ANSWER_WITHIN_S,
    SNAPSHOT_FIELDS,
    SNAPSHOT_QUERY,
    BadReply,
    KeptAtRest,
    LM19Serial,
    PortClosed,
    WireTaken,
    crc8,
    parse_snapshot,
)
from lm19.safe_reset import ALL_OUTPUTS, HV_OUTPUTS, NoAnswer, NotTaken, ResetOutcome, standing_error
from lm19.scan import io as scan_io
from lm19.scan.settings import ScanRange, ScanSettings
from lm19.simulator.faults import (
    COMM_FAULT_PORT_ERROR,
    COMM_FAULT_SILENCE,
    UNTIL_CLEARED,
    FaultInjection,
)
from lm19.simulator.session import SimulatorSession
from tests._fake_device import HoldsWhatItIsTold
from tests._sim_rig import wait_for, window_on_a_tester
from tests._source_cache import files, source, tree

NO_ANSWERS = FaultInjection(comm_fault=COMM_FAULT_SILENCE, comm_remaining=UNTIL_CLEARED)
# How long a byte is waited for (``timeout`` of the port), and the longest the
# stop may take to have its first command out: one such wait and some.
BYTE_WAIT_S = 0.1
SOON_S = 0.5


class _SilentPort:
    """Takes every command and never answers; a byte is waited for as long as
    a port waits."""

    def __init__(self) -> None:
        self.is_open = True
        self.sent: List[tuple] = []

    def write(self, data: bytes) -> None:
        self.sent.append((time.perf_counter(), threading.get_ident(), data.decode("ascii")))

    def read(self, _size: int) -> bytes:
        time.sleep(BYTE_WAIT_S)
        return b""

    def reset_input_buffer(self) -> None:
        pass

    def close(self) -> None:
        self.is_open = False


@pytest.fixture
def link() -> LM19Serial:
    made = LM19Serial("NOBODY", set_param_delay_s=0.0)
    made.ser = _SilentPort()        # type: ignore[assignment]
    return made


# Every exchange that waits for an answer, and one that does not.
READS = {
    "a snapshot": lambda link: link.get_snapshot(),
    "a value": lambda link: link.get_param("Ua", real=True),
    "a setpoint": lambda link: link.ask_setpoint("Ua"),
    "the anode current": lambda link: link.get_ia_real(),
    "the display": lambda link: link.read_lcd_copy(),
}
WRITES = {"a command": lambda link: link.set_param("Ua", 250)}


class _Meanwhile(threading.Thread):
    """Does something on the wire over and over, on a thread of its own."""

    def __init__(self, what: Callable[[], Any], times: int = 10 ** 6) -> None:
        super().__init__(daemon=True)
        self.what, self.times = what, times
        self.ended: List[BaseException] = []
        self.over = threading.Event()

    def run(self) -> None:
        for _ in range(self.times):
            if self.over.is_set():
                return
            try:
                self.what()
            except ValueError as exc:
                self.ended.append(exc)


class TestTheWire:

    @pytest.mark.parametrize("reading", READS)
    def test_a_reading_gives_it_up(self, link: LM19Serial, reading: str) -> None:
        """One after another, and each would wait for two seconds."""
        others = _Meanwhile(lambda: READS[reading](link))
        others.start()
        time.sleep(0.15)
        pressed = time.perf_counter()
        with link.goes_first():
            for name in ("Ug2", "Ug1", "Ua"):
                link.set_param(name, 0)
        done = time.perf_counter() - pressed
        others.over.set()
        others.join(5.0)
        assert done < SOON_S
        mine = [text for at, who, text in link.ser.sent if who == threading.get_ident()]
        assert mine == ["!Ug2=0;"] * 2 + ["!Ug1=0;"] * 2 + ["!Ua=0;"] * 2
        # ... and nobody else's between them
        order = [who for at, who, _text in link.ser.sent if at >= pressed]
        first, last = order.index(threading.get_ident()), len(order) - order[::-1].index(threading.get_ident())
        assert set(order[first:last]) == {threading.get_ident()}

    @pytest.mark.parametrize("exchange", [*READS, *WRITES])
    def test_nobody_else_starts_an_exchange(self, link: LM19Serial, exchange: str) -> None:
        """... nor waits for its turn: a run that had just asked whether to
        stop would send its voltage right after the zeros."""
        heard: List[BaseException] = []

        def another() -> None:
            with pytest.raises(WireTaken) as caught:
                {**READS, **WRITES}[exchange](link)
            heard.append(caught.value)

        with link.goes_first():
            other = threading.Thread(target=another)
            other.start()
            other.join(2.0)
            assert not other.is_alive()
        assert len(heard) == 1 and link.ser.sent == []

    def test_one_that_was_waiting_for_its_turn_gives_up_too(self, link: LM19Serial) -> None:
        """It came before the stop, with another exchange under way, and would
        have its turn after it: its voltage right behind the zeros."""
        heard: List[BaseException] = []

        def another() -> None:
            with pytest.raises(WireTaken) as caught:
                link.set_param("Ua", 250)
            heard.append(caught.value)

        link.lock.acquire()             # the exchange under way
        waiting = threading.Thread(target=another)
        waiting.start()
        time.sleep(0.05)
        with link.goes_first():
            link.lock.release()
            waiting.join(2.0)
        assert len(heard) == 1 and link.ser.sent == []

    def test_a_snapshot_is_not_asked_for_again(self, link: LM19Serial) -> None:
        """One that came back spoiled is; one that was given up is not: the
        wire is wanted."""
        other = _Meanwhile(lambda: link.get_snapshot(), times=1)
        other.start()
        time.sleep(0.05)
        with link.goes_first():
            link.set_param("Ua", 0)
        other.join(5.0)
        assert [type(exc) for exc in other.ended] == [WireTaken]
        asked = [who for _at, who, _text in link.ser.sent if who != threading.get_ident()]
        assert len(asked) == 1

    def test_afterwards_it_is_free_for_everybody(self, link: LM19Serial) -> None:
        with pytest.raises(OSError):
            with link.goes_first():
                raise OSError("the port failed under the stop")
        other = threading.Thread(target=lambda: link.set_param("Ua", 1))
        other.start()
        other.join(2.0)
        assert [text for _at, _who, text in link.ser.sent] == ["!Ua=1;"] * 2
        assert not link.lock.locked()

    def test_no_exchange_takes_the_lock_past_the_turn(self) -> None:
        """Every method that writes or reads goes through ``_turn``; the lock
        itself is taken there alone."""
        link, = (node for node in tree("lm19/protocol.py").body
                 if isinstance(node, ast.ClassDef) and node.name == "LM19Serial")
        turns, locks, exchanges = [], [], []
        for method in link.body:
            if not isinstance(method, ast.FunctionDef):
                continue
            written = ast.unparse(method)
            if "with self.lock" in written:
                locks.append(method.name)
            if "with self._turn()" in written:
                turns.append(method.name)
            if any(call in written for call in ("self._write(", "self.ser.read(", "_locked(")):
                exchanges.append(method.name)
        assert locks == ["_turn"]
        # (the two that do the work, and the ones their callers hold the turn for)
        inner = {"_write", "_read_until_semicolon", "_hear_out_the_answer_given_up", "_drain",
                 "_asked_twice_locked", "_get_param_locked", "_get_snapshot_locked", "_value_locked"}
        assert set(exchanges) - inner <= set(turns)


@contextmanager
def _elsewhere_goes_first(link: LM19Serial) -> Iterator[None]:
    """A reset in the background has the wire meanwhile."""
    has_it, over = threading.Event(), threading.Event()

    def reset() -> None:
        with link.goes_before_readings():
            has_it.set()
            over.wait(5.0)

    other = threading.Thread(target=reset, daemon=True)
    other.start()
    assert has_it.wait(2.0)
    try:
        yield
    finally:
        over.set()
        other.join(2.0)


class TestWhoIsMoreUrgent:
    """A reset in the background goes before the readings beside it, and gives
    way to the thread of the window."""

    @staticmethod
    def _elsewhere(link: LM19Serial) -> Any:
        """What another thread hears that sends a command now."""
        heard: List[Any] = []

        def send() -> None:
            try:
                link.set_param("Ua", 1)
                heard.append("sent")
            except WireTaken:
                heard.append("given up")
        other = threading.Thread(target=send)
        other.start()
        other.join(2.0)
        return heard[0]

    def test_a_reset_lets_no_reading_in_between(self, link: LM19Serial) -> None:
        with link.goes_before_readings():
            assert self._elsewhere(link) == "given up"
            link.set_param("Ua", 0)
        assert self._elsewhere(link) == "sent"

    @pytest.mark.parametrize("reset_first", [True, False])
    def test_and_gives_way_to_the_stop(self, link: LM19Serial, reset_first: bool) -> None:
        """... whichever of the two came first."""
        inside, leave, heard = threading.Event(), threading.Event(), []

        def reset() -> None:
            with link.goes_before_readings():
                inside.set()
                leave.wait(2.0)
                try:
                    link.set_param("Ug2", 0)
                except WireTaken:
                    heard.append("given up")

        other = threading.Thread(target=reset)
        if reset_first:
            other.start()
            assert inside.wait(2.0)
        with link.goes_first():
            if not reset_first:
                other.start()
                assert inside.wait(2.0)
            link.set_param("Ua", 0)
            leave.set()
            other.join(2.0)
        assert heard == ["given up"]
        assert [text for _at, _who, text in link.ser.sent] == ["!Ua=0;"] * 2

    def test_inside_another_it_lasts_to_the_end_of_the_outer_one(self, link: LM19Serial) -> None:
        """The end of the runs goes first as a whole, and the outputs taken off
        within it go first by themselves."""
        with link.goes_first():
            with link.goes_first():
                pass
            assert self._elsewhere(link) == "given up"
        assert self._elsewhere(link) == "sent"


class _Line:
    """A tester on a line of 9600 baud: an answer comes a byte at a time, and
    what is cleared out of the input is what has come by then."""

    BYTE_S = 0.001
    SNAPSHOT = "Ms=Ua=250,Ug2=250,Uh=63,Ih=76,Ug1=730,Ia=4800,Ig2=550,Rg=1,Er=0"

    def __init__(self, silent: bool = False, late_s: float = 0.0,
                 broken_at: Optional[int] = None, before: str = "",
                 byte_s: float = BYTE_S) -> None:
        self.is_open, self.silent = True, silent
        self.holds = {"Ua": 250, "Er": 0, "An": 1}
        self.coming: List[tuple] = []
        self.asked: List[str] = []
        # the first answer comes so late; a ';' stands in it at this place;
        # a reply of another question comes before it
        self.late_s, self.broken_at, self.before = late_s, broken_at, before
        self.byte_s = byte_s

    def write(self, data: bytes) -> None:
        text = data.decode("ascii")
        self.asked.append(text)
        if text[0] != "?" or self.silent:
            return
        body = self.SNAPSHOT
        answer = (f"{body}*{crc8(body.encode('ascii')):02X};" if text == SNAPSHOT_QUERY
                  else f"{text[1:-1].lstrip(':')}={self.holds[text[1:-1].lstrip(':')]};")
        if self.broken_at is not None:
            answer = answer[:self.broken_at] + ";" + answer[self.broken_at + 1:]
            self.broken_at = None
        answer, self.before = self.before + answer, ""
        start = max([time.perf_counter() + 0.004 + self.late_s,
                     *(at for at, _ in self.coming)])
        self.late_s = 0.0
        self.coming += [(start + (i + 1) * self.byte_s, ord(char)) for i, char in enumerate(answer)]

    def read(self, _size: int) -> bytes:
        ends = time.perf_counter() + BYTE_WAIT_S
        while time.perf_counter() < ends:
            if self.coming and self.coming[0][0] <= time.perf_counter():
                return bytes([self.coming.pop(0)[1]])
            time.sleep(0.0005)
        return b""

    def reset_input_buffer(self) -> None:
        now = time.perf_counter()
        self.coming = [item for item in self.coming if item[0] > now]

    def close(self) -> None:
        self.is_open = False


class TestAnAnswerNobodyWaitsForAnyMore:
    """The question was given up and the answer goes on coming: its tail was
    read as the answer to the next question, and "COM: invalid snapshot" stood
    over the words of the stop."""

    @staticmethod
    def _given_up_half_way(line: _Line) -> LM19Serial:
        link = LM19Serial("NOBODY", set_param_delay_s=0.0)
        link.ser = line             # type: ignore[assignment]
        link.read_param_timeout = 0.5
        other = _Meanwhile(link.get_snapshot, times=1)
        other.start()
        time.sleep(0.02)
        with link.goes_first():
            link.set_param("Ua", 0)
            other.join(2.0)
        assert [type(exc) for exc in other.ended] == [WireTaken]
        return link

    @pytest.mark.parametrize("question", [
        lambda link: link.ask_setpoint("Ua"), lambda link: link.get_param("Ua"),
        lambda link: link.get_snapshot().ua], ids=["a setpoint", "a value", "a snapshot"])
    def test_is_heard_out_before_the_next_question(
            self, question: Callable[[LM19Serial], int]) -> None:
        line = _Line()
        link = self._given_up_half_way(line)
        asked = len(line.asked)
        assert question(link) == 250
        assert len(line.asked) == asked + 1         # (answered at the first time of asking)

    @pytest.mark.parametrize("question", [
        lambda link: link.get_param("Ua"), lambda link: link.get_snapshot().ua],
        ids=["a value", "a snapshot"])
    def test_one_given_up_long_before_is_not_read_as_the_answer(
            self, question: Callable[[LM19Serial], int]) -> None:
        """The poll asks again half a second later, when the time of the one
        it gave up is over: its tail lay in the input, read by nobody, and
        every answer after it was the one to the question before."""
        line = _Line()
        link = self._given_up_half_way(line)
        time.sleep(protocol._ANSWER_ENDS_WITHIN_S + 0.05)
        for _ in range(3):
            asked = len(line.asked)
            assert question(link) == 250
            assert len(line.asked) == asked + 1     # (no answer was rejected)

    def test_nor_does_a_second_stop_take_it_for_its_own(self) -> None:
        """Given up again while the rest of it was heard out: still owed."""
        line = _Line()
        link = self._given_up_half_way(line)
        with pytest.raises(WireTaken):
            claim = (protocol._BEFORE_ALL, -1)      # another thread's
            link._ahead.append(claim)
            link._answer_owed_until = time.monotonic() + 1.0
            try:
                link._hear_out_the_answer_given_up()
            finally:
                link._ahead.remove(claim)
        assert link._answer_owed_until is not None
        assert link.ask_setpoint("Ua") == 250

    def test_a_command_waits_for_nothing(self) -> None:
        line = _Line(silent=True)
        link = self._given_up_half_way(line)
        began = time.perf_counter()
        link.set_param("Ug2", 0)
        assert time.perf_counter() - began < 0.05

    def test_one_that_never_comes_is_waited_for_once_and_not_long(self) -> None:
        line = _Line(silent=True)
        link = self._given_up_half_way(line)
        began = time.perf_counter()
        with pytest.raises(ValueError):
            link.ask_setpoint("Ua")
        first = time.perf_counter() - began
        began = time.perf_counter()
        with pytest.raises(ValueError):
            link.ask_setpoint("Ua")
        then = time.perf_counter() - began
        slack = 2 * BYTE_WAIT_S
        assert first < protocol._ANSWER_ENDS_WITHIN_S + SETPOINT_ANSWER_WITHIN_S + slack
        assert then < SETPOINT_ANSWER_WITHIN_S + slack

    def test_a_rejected_snapshot_waits_for_its_own_answer_before_asking_again(self) -> None:
        """A ';' in the middle of a reply ends it there: the rest of it is
        still coming when the question is asked again, and was read as the
        answer to the second question."""
        line = _Line(broken_at=20)
        link = LM19Serial("NOBODY", set_param_delay_s=0.0)
        link.ser = line             # type: ignore[assignment]
        assert link.get_snapshot().ua == 250
        assert line.asked == [SNAPSHOT_QUERY] * 2
        assert link.get_snapshot().ua == 250 and line.asked == [SNAPSHOT_QUERY] * 3

    @pytest.mark.parametrize("question", [
        lambda link: link.get_param("Ua"), lambda link: link.ask_setpoint("Ua")],
        ids=["a value", "a setpoint"])
    def test_a_broken_answer_is_heard_out_before_the_question_is_asked_again(
            self, question: Callable[[LM19Serial], int]) -> None:
        """A ';' early in an answer ends it there; the rest of it is still
        coming, a byte in ten milliseconds, and was read as the answer to the
        next question."""
        line = _Line(broken_at=1, byte_s=0.01)
        link = LM19Serial("NOBODY", set_param_delay_s=0.0)
        link.ser = line             # type: ignore[assignment]
        assert question(link) == 250
        assert line.asked == ["?Ua;"] * 2

    def test_the_rest_of_the_second_one_is_heard_out_by_the_next_question(self) -> None:
        """... where both were broken and the question failed."""
        line = _Line(broken_at=1, byte_s=0.01)
        link = LM19Serial("NOBODY", set_param_delay_s=0.0)
        link.ser = line             # type: ignore[assignment]
        write = line.write
        def broken_both_times(data: bytes) -> None:
            line.broken_at = 1 if len(line.asked) < 2 else None
            write(data)
        line.write = broken_both_times      # type: ignore[method-assign]
        with pytest.raises(ValueError):
            link.get_param("Ua")
        assert link.get_param("Ua") == 250
        assert line.asked == ["?Ua;"] * 3

    def test_a_reply_of_another_name_waits_for_its_own_answer(self) -> None:
        """... which comes behind it, after another one of a third name:
        asked again at once, the question read that one as its answer."""
        line = _Line(before="Ug2=180;Ug1=730;", byte_s=0.005)
        link = LM19Serial("NOBODY", set_param_delay_s=0.0)
        link.ser = line             # type: ignore[assignment]
        assert link.get_param("Ua") == 250
        assert line.asked == ["?Ua;"] * 2

    def test_an_answer_that_came_too_late_is_not_the_next_one(self) -> None:
        """It came after the question was given up for lost, and the next
        question took it for its own: 250 V that are off."""
        line = _Line(late_s=0.3)
        link = LM19Serial("NOBODY", set_param_delay_s=0.0)
        link.ser = line             # type: ignore[assignment]
        link.read_param_timeout = 0.2
        with pytest.raises(ValueError):
            link.ask_setpoint("Ua")
        time.sleep(0.3)             # (it comes now)
        line.holds["Ua"] = 0
        assert link.ask_setpoint("Ua") == 0

    def test_nor_the_one_to_the_question_asked_again(self) -> None:
        """A value is asked for once more when nothing comes: the answer to
        the first time of asking may still be on its way."""
        line = _Line(late_s=0.3)
        link = LM19Serial("NOBODY", set_param_delay_s=0.0)
        link.ser = line             # type: ignore[assignment]
        link.read_param_timeout = 0.2
        write = line.write
        def held_down(data: bytes) -> None:
            write(data)
            line.holds["Ua"] = 0
        line.write = held_down      # type: ignore[method-assign]
        assert link.get_param("Ua") == 0
        assert line.asked == ["?Ua;"] * 2

    def test_a_port_closed_meanwhile_is_not_read(self) -> None:
        line = _Line(silent=True)
        link = self._given_up_half_way(line)
        link.ser = None
        with pytest.raises(RuntimeError):
            link.ask_setpoint("Ua")


class TestOneLostAnswerEndsNothing:
    """A single one ended a test of ten minutes; a snapshot was asked for
    twice from the start."""

    @staticmethod
    def _to(line: _Line, waits_s: float = 0.05) -> LM19Serial:
        link = LM19Serial("NOBODY", set_param_delay_s=0.0)
        link.ser = line             # type: ignore[assignment]
        link.read_param_timeout = waits_s
        return link

    @staticmethod
    def _lose(line: _Line, *lost: int) -> None:
        """The answers to these questions, counted from one, do not come."""
        write = line.write
        def leaky(data: bytes) -> None:
            line.silent = len(line.asked) + 1 in lost
            write(data)
        line.write = leaky          # type: ignore[method-assign]

    @pytest.mark.parametrize("question, asked", [
        (lambda link: link.get_param("Ua"), ["?Ua;"] * 2),
        (lambda link: link.get_param("Ua", real=True), ["?:Ua;"] * 2),
        (lambda link: link.get_snapshot().ua, [SNAPSHOT_QUERY] * 2)], ids=["a setpoint", "a value", "a snapshot"])
    def test_it_is_asked_for_again(self, caplog: pytest.LogCaptureFixture,
                                   question: Callable[[LM19Serial], int], asked: List[str]) -> None:
        line = _Line()
        self._lose(line, 1)
        assert question(self._to(line, waits_s=0.3)) == 250
        assert line.asked == asked
        assert "retrying" in caplog.text            # (nothing is lost without a word)

    def test_either_half_of_a_reading_of_the_anode_current(self) -> None:
        for lost in (1, 2):
            line = _Line()
            line.holds.update(Ia=1234, Rg=1)
            self._lose(line, lost)
            assert self._to(line).get_ia_real() == (1234, IA_RANGE_200MA)
            assert len(line.asked) == 3

    def test_twice_lost_it_is_an_error(self) -> None:
        line = _Line()
        self._lose(line, 1, 2)
        link = self._to(line)
        with pytest.raises(ValueError):
            link.get_param("Ua")
        assert line.asked == ["?Ua;"] * 2

    def test_a_line_that_is_gone_is_asked_once(self) -> None:
        """Every question more is a second for whoever waits; heard again, the
        line is given its second chance back."""
        line = _Line(silent=True)
        link = self._to(line)
        for asked in (2, 3, 4):
            with pytest.raises(ValueError):
                link.get_param("Ua")
            assert len(line.asked) == asked
        with pytest.raises(ValueError):
            link.get_snapshot()
        assert len(line.asked) == 5
        line.silent = False
        link.read_param_timeout = 0.5       # (an answer of a busy machine takes its time)
        assert link.get_param("Ua") == 250 and len(line.asked) == 6
        self._lose(line, 7)
        assert link.get_param("Ua") == 250 and len(line.asked) == 8

    def test_one_that_spoils_what_it_brings_is_not_gone(self) -> None:
        """Both answers of a question came broken: the next one has its second
        chance."""
        line = _Line()
        link = self._to(line, waits_s=0.3)
        write = line.write

        def broken_twice_and_then_lost(data: bytes) -> None:
            line.broken_at = 1 if len(line.asked) < 2 else None
            line.silent = len(line.asked) == 2
            write(data)
        line.write = broken_twice_and_then_lost     # type: ignore[method-assign]
        with pytest.raises(ValueError):
            link.get_param("Ua")
        assert link.get_param("Ua") == 250
        assert len(line.asked) == 4

    def test_a_setpoint_is_not_waited_for_twice(self) -> None:
        """Somebody waits for that with a voltage on the tube."""
        line = _Line()
        self._lose(line, 1)
        link = self._to(line)
        with pytest.raises(ValueError):
            link.ask_setpoint("Ua")
        assert line.asked == ["?Ua;"]

    def test_a_question_given_up_for_a_stop_is_not_asked_again(self, caplog: pytest.LogCaptureFixture) -> None:
        line = _Line(silent=True)
        link = self._to(line)
        link.read_param_timeout = 0.5
        other = _Meanwhile(lambda: link.get_param("Ua"), times=1)
        other.start()
        time.sleep(0.02)
        with link.goes_first():
            other.join(2.0)
        assert [type(exc) for exc in other.ended] == [WireTaken]
        assert line.asked == ["?Ua;"] and "no answer" not in caplog.text


class TestHowLongASetpointIsWaitedFor:
    """The tester answers what it holds at once, and somebody waits for it with
    a voltage on the tube; a reading may be held back for a fresh frame."""

    @pytest.mark.parametrize("configured, waits", [
        (1.0, SETPOINT_ANSWER_WITHIN_S), (0.1, 0.1)])
    def test_less_than_for_a_reading(self, link: LM19Serial, monkeypatch: pytest.MonkeyPatch,
                                     configured: float, waits: float) -> None:
        link.read_param_timeout = configured
        waited: List[float] = []
        monkeypatch.setattr(link, "_read_until_semicolon",
                            lambda timeout: (waited.append(timeout), "Ua=5;")[1])
        link.ask_setpoint("Ua")
        link.get_param("Ua", real=True)
        assert waited == [waits, configured]


class TestAReadingAskedForWhileTheOutputsGoOff:
    """The reset after a stop goes before every reading: a button that reads
    the tester said "the wire was taken by commands that cannot wait"."""

    @pytest.mark.parametrize("press, says", [
        (ManualTab._take_point, "msg.Failed_to_take_point"),
        (ManualTab._read_all, "msg.Failed_to_read_params")], ids=["Take point", "Read all"])
    def test_says_what_the_tester_is_busy_with(
            self, qapp: QApplication, link: LM19Serial, monkeypatch: pytest.MonkeyPatch,
            press: Callable[[ManualTab], None], says: str) -> None:
        shown = MagicMock()
        monkeypatch.setattr(manual_tab, "QMessageBox", shown)
        tab = ManualTab(
            get_client=lambda: link, get_app_config=AppConfig, get_calibration=CalibrationData,
            get_write_locked=lambda: False, on_add_to_main_plot=lambda points: None,
            get_current_lamp=lambda: None, get_hw_busy=lambda: None)
        before = tab.ua_spin.value()
        with _elsewhere_goes_first(link):
            press(tab)
        (_parent, _title, text), _ = shown.warning.call_args
        assert text == t(says, error=t("msg.Tester_switches_off"))
        assert tab.manual_points == [] and tab.ua_spin.value() == before

    @pytest.mark.parametrize("error, says", [
        (WireTaken(), "msg.Tester_switches_off"), (KeptAtRest("Ua", 250), "conn.Emergency_stop"),
        (BadReply("Invalid snapshot", ""), "cal.Wiz_no_answer"),
        (NoAnswer("Invalid response: ''"), "cal.Wiz_no_answer"), (BadReply("Invalid snapshot", "Ms=Ua"), "cal.Wiz_bad_answer"),
        (NotTaken("Ua", 250), "cal.Wiz_not_taken"), (PortClosed(), "conn.Port_is_closed"),
        (SerialException("ClearCommError failed"), None), (ValueError("the sweep reaches zero"), None)])
    def test_what_the_program_knows_is_said_in_words(self, error: Exception, says: Optional[str]) -> None:
        """("Invalid snapshot: ''", in every language.) What the port itself
        says is told as it is, and so is a mistake of the program: the
        optimizer, which has no tester, "got a spoiled answer" of it."""
        assert why_nothing_is_read(error) == (t(says) if says else str(error))

    @pytest.mark.parametrize("body, silent", [
        (None, True), ("Ms=Ua", False), ("Ms=Ua=1", False), ("Ms=Ua=1,Ua", False),
        ("Ms=" + ",".join(f"{name}=7" for name in SNAPSHOT_FIELDS), False)])
    def test_every_answer_that_makes_no_sense_is_known_for_one(
            self, body: Optional[str], silent: bool) -> None:
        """Nothing at all; a sum that is not of the text; a field too few, one
        without a value; a range of the current there is none of."""
        raw = "" if body is None else f"{body}*{crc8(body.encode('ascii')):02X};"
        for answer in {raw, raw.replace("*", "1*")}:
            with pytest.raises(BadReply) as said:
                parse_snapshot(answer)
            assert said.value.silent is silent


class _TakenAt:
    """A tester whose wire is taken at one of the exchanges of a reset."""

    def __init__(self, at: Optional[int] = None) -> None:
        self.at, self.exchanges, self.holds = at, 0, {}

    def _exchange(self) -> None:
        self.exchanges += 1
        if self.exchanges == self.at:
            raise WireTaken

    def set_param(self, name: str, value: int) -> None:
        self._exchange()
        self.holds[name] = value

    def ask_setpoint(self, name: str) -> int:
        self._exchange()
        return self.holds[name]


class TestWhoIsPushedAside:

    def test_a_reset_is_not_one_that_failed(self) -> None:
        """At a command, or at the question whether it was taken: nothing is
        known of the output then, and the reset has to begin anew."""
        whole = _TakenAt()
        assert safe_reset.zero_outputs(whole, -24.0, confirm=True).complete
        assert whole.exchanges > 2 * len(ALL_OUTPUTS)
        for at in range(1, whole.exchanges + 1):
            with pytest.raises(WireTaken):
                safe_reset.zero_outputs(_TakenAt(at), -24.0, confirm=True)

    def test_whoever_asks_does_not_take_it_for_silence(self) -> None:
        """Asked a second time and told "no answer", the preheat failed with
        "the wire was taken by commands that cannot wait" in a dialog."""
        tester = MagicMock()
        tester.ask_setpoint.side_effect = WireTaken()
        with pytest.raises(WireTaken):
            standing_error(tester)
        tester.ask_setpoint.assert_called_once()

    def test_the_poll_of_the_window_is_no_lost_tester(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Its reading was given up, not lost: "COM: ..." stood over the words
        of the stop."""
        client = MagicMock(is_open=lambda: True)
        client.get_snapshot.side_effect = WireTaken()
        poller = ParamPoller(client)
        told: List[str] = []
        poller.failed.connect(told.append)
        monkeypatch.setattr(poller, "msleep", lambda _ms: poller.stop())
        poller._execute()
        assert told == [] and not poller._failing

    @pytest.mark.parametrize("told_to_stop", [True, False])
    @pytest.mark.parametrize("at", ["get_param", "ask_setpoint"])
    def test_a_preheat_ends_without_a_failure(self, told_to_stop: bool, at: str) -> None:
        """... where it was told to stop. Nobody else takes its wire."""
        client = MagicMock()
        client.get_param.return_value = 0
        getattr(client, at).side_effect = WireTaken()
        worker = PreheatWorker(client, 6.3, 0.0, 1)
        told: List[str] = []
        worker.failed.connect(told.append)
        worker._stop_requested = told_to_stop
        worker.run()
        assert len(told) == (0 if told_to_stop else 1)

    def test_a_check_of_the_port_asks_again(self) -> None:
        """A voltage set by hand in its middle says nothing of the port: it was
        told invalid, "the wire was taken by commands that cannot wait"."""
        client = MagicMock()
        client.get_param.side_effect = [WireTaken(), WireTaken(), 12]
        worker = CheckComWorker(client)
        said: List[int] = []
        worker.answered.connect(said.append)
        worker.run()
        assert said == [12] and client.get_param.call_count == 3
        client.get_param.side_effect = WireTaken()
        stopped = CheckComWorker(client)
        stopped.stop()
        stopped.run()                       # (and does not ask for ever)
        assert said == [12]

    @pytest.mark.parametrize("told_to_stop", [True, False])
    def test_a_scan_before_its_first_reading_is_over(
            self, monkeypatch: pytest.MonkeyPatch, told_to_stop: bool) -> None:
        """The window waits to hear it: without a word of the run the scan
        went on for ever."""
        def taken(*_args: Any, **_more: Any) -> None:
            raise WireTaken()
        monkeypatch.setattr(workers, "run_scan", taken)
        level = ScanRange(0.0, 0.0, 1.0)
        worker = ScanWorker(HoldsWhatItIsTold(), ScanSettings(ua=level, ug1=level, ug2=level, uh=6.3, ih=0.0,
                                                              calibration=CalibrationData()))
        ended, failed = [], []
        worker.finished_result.connect(ended.append)
        worker.failed.connect(failed.append)
        worker._stop_requested = told_to_stop
        worker.run()
        assert (ended, len(failed)) == (([[]], 0) if told_to_stop else ([], 1))


@pytest.fixture
def tester(window: MainWindow, qapp: Any) -> Iterator[SimulatorSession]:
    with window_on_a_tester(window) as session:
        yield session


@pytest.mark.smoke_ui
class TestTheButton:

    @pytest.mark.parametrize("tab", ["manual_tab", "calibration_tab"])
    def test_with_the_answers_lost(self, window: MainWindow, tester: SimulatorSession, tab: str,
                                   monkeypatch: pytest.MonkeyPatch) -> None:
        """The poll is in the middle of a reading nobody answers. That what
        was sent is not confirmed is said after it."""
        told: List[str] = []
        monkeypatch.setattr(QMessageBox, "critical", staticmethod(
            lambda _parent, _title, text: told.append(text)))
        for name, value in (("Ug1", 730), ("Ua", 250), ("Ug2", 200)):
            tester.device.set_raw(name, value)
        window.tabs.setCurrentWidget(getattr(window, tab))
        tester.set_faults(NO_ANSWERS)
        wait_for(lambda: window.conn_mgr.client.lock.locked())
        pressed = time.perf_counter()
        window.reset_all_btn.click()
        assert time.perf_counter() - pressed < SOON_S
        assert [tester.device._setpoint[name] for name in ("Ua", "Ug2", "Uh")] == [0, 0, 0]
        assert told == []
        window.conn_mgr.client.read_param_timeout = 0.05    # (that it waits long is shown)
        wait_for(lambda: bool(told), 8.0)
        assert told == [t("msg.Emergency_zero_failed", channels=", ".join(ALL_OUTPUTS))]

    @staticmethod
    def _under_voltage(tester: SimulatorSession) -> None:
        for name, value in (("Ug1", 730), ("Ua", 250), ("Ug2", 200)):
            tester.device.set_raw(name, value)

    @pytest.fixture
    def alarms(self, monkeypatch: pytest.MonkeyPatch) -> List[str]:
        told: List[str] = []
        monkeypatch.setattr(QMessageBox, "critical", staticmethod(
            lambda _parent, _title, text: told.append(text)))
        return told

    def _quiet(self, window: MainWindow) -> bool:
        """The stop has had its answer, and nobody drives the tester."""
        second_pass = getattr(window, "_second_pass_timer", None)
        return not (second_pass is not None and second_pass.isActive()
                    or window._stop_awaits_its_answer or window.scan_ctrl.is_resetting)

    @pytest.mark.parametrize("before", ["a reset", "a stop"])
    def test_over_a_reset_on_its_way_it_raises_no_alarm(
            self, window: MainWindow, tester: SimulatorSession, alarms: List[str],
            before: str) -> None:
        """"Stop", and the emergency stop half a second later; or the button
        pressed twice. The reset pushed aside said of every output that it had
        not got there: "failed to zero... power the tester off". It begins
        anew instead."""
        self._under_voltage(tester)
        if before == "a reset":
            window._reset_outputs_after_scan(reset_heater=True)
        else:
            window.reset_all_btn.click()
            wait_for(lambda: window.scan_ctrl.is_resetting)
        assert window.scan_ctrl.is_resetting
        time.sleep(0.03)
        window._on_reset_all_clicked()
        shown: List[str] = []
        wait_for(lambda: (shown.append(window.outputs_warning_label.text()),
                          self._quiet(window))[1])
        assert alarms == [] and set(shown) == {""}
        assert [tester.device._setpoint[name] for name in ("Ua", "Ug2", "Uh")] == [0, 0, 0]

    def test_and_one_that_does_not_get_through_is_told_all_the_same(
            self, window: MainWindow, tester: SimulatorSession, alarms: List[str]) -> None:
        """... after a reset pushed aside: the answer is that of the stop."""
        self._under_voltage(tester)
        window._reset_outputs_after_scan(reset_heater=True)
        tester.set_faults(NO_ANSWERS)
        window._on_reset_all_clicked()
        wait_for(lambda: self._quiet(window), 8.0)
        assert alarms == [t("msg.Emergency_zero_failed", channels=", ".join(ALL_OUTPUTS))]
        assert not window.outputs_warning_label.isHidden()

    def test_its_answer_is_that_of_every_reset_it_asked_for(
            self, window: MainWindow, alarms: List[str], monkeypatch: pytest.MonkeyPatch) -> None:
        """The heater of a scan waited behind the reset of its end: the dialog
        named the high voltage alone, on a line that answered nothing."""
        waits = [True]
        monkeypatch.setattr(type(window.scan_ctrl), "reset_waits", property(lambda _c: waits[0]))
        window._emergency_lock = True
        window._stop_awaits_its_answer, window._stop_answer = True, ResetOutcome()
        window._on_reset_outcome(ResetOutcome(failed=("Ug2", "Ug1", "Ua")))
        assert alarms == [] and window._stop_awaits_its_answer
        waits[0] = False
        window._on_reset_outcome(ResetOutcome(failed=("Uh", "Ih")))
        assert alarms == [t("msg.Emergency_zero_failed", channels=", ".join(ALL_OUTPUTS))]
        assert not window._stop_awaits_its_answer

    def test_a_port_that_failed_at_once_is_told_once(
            self, window: MainWindow, tester: SimulatorSession, alarms: List[str]) -> None:
        self._under_voltage(tester)
        tester.set_faults(FaultInjection(comm_fault=COMM_FAULT_PORT_ERROR,
                                         comm_remaining=UNTIL_CLEARED))
        window._on_reset_all_clicked()
        wait_for(lambda: self._quiet(window), 8.0)
        assert len(alarms) == 1

    def test_the_words_of_the_stop_stay(self, window: MainWindow, tester: SimulatorSession,
                                        alarms: List[str]) -> None:
        """... over whatever the poll has to say: the buttons are locked, and
        the line says why."""
        self._under_voltage(tester)
        window._on_reset_all_clicked()
        window._on_live_params_error("Invalid snapshot: 'Er=0*5A;'")
        assert window.status_label.text() == t("conn.Emergency_stop")
        assert t("live.No_answer_tag") in window.live_panel.title()
        window._update_live_params({"ua": 0, "ug1": 2400, "ug2": 0, "uh": 0, "ih": 0, "ia": 0,
                                    "ia_range": 0, "ig2": 0, "an": 1, "er": 0})
        assert window.status_label.text() == t("conn.Emergency_stop")
        wait_for(lambda: self._quiet(window))

    @pytest.mark.parametrize("runs", ["scan_ctrl", "health_tab", "srk"])
    def test_the_runs_of_a_window_that_closes_wait_for_no_answer(
            self, window: MainWindow, tester: SimulatorSession, runs: str,
            monkeypatch: pytest.MonkeyPatch) -> None:
        """A silent tester held each reading of theirs for two seconds, longer
        than a thread is waited for: its last words were not heard."""
        link, me = window.conn_mgr.client, threading.get_ident()

        def holds_the_wire() -> bool:       # (the poll may stand in the queue as well)
            return me in [thread for _urgency, thread in link._ahead]

        held: List[bool] = []
        monkeypatch.setattr(getattr(window, runs), "shutdown", lambda: held.append(holds_the_wire()))
        window._end_the_runs_for_good()
        # ... but a Health test: its end gives the heater back (a command,
        # which the wire held for the window refused)
        assert held == [runs != "health_tab"]
        assert not holds_the_wire()         # ... and the wire is free again

    def test_nothing_of_the_calibration_tab_reads_on_the_thread_of_the_window(self) -> None:
        """The button is not heard while the window waits for an answer. What
        the tab shows it is handed (``update_live_params``)."""
        written = source("app/calibration_tab.py")
        for reading in ("get_snapshot(", "get_param(", "get_ia_real(", "QTimer"):
            assert reading not in written


# ── everything the window sends itself ─────────────────────────────────

def _exchanges() -> FrozenSet[str]:
    """What sends a command or asks the tester anything, by name: the functions
    of the two modules that do it for the program, and the calls of the link."""
    return frozenset({"set_param", "ask_setpoint", "get_param", "get_snapshot", "get_ia_real"} | {
        name for home in (safe_reset, scan_io)
        for name, made in vars(home).items()
        if inspect.isfunction(made) and made.__module__ == home.__name__
        and next(iter(inspect.signature(made).parameters), "") == "client"})


def _out_of_turn(module: ast.Module) -> List[str]:
    """The exchanges a module of the window has outside ``goes_first`` and
    ``reads_first``: brief,
    both of them. A thread of its own may wait for its turn; so may a
    function whose every caller in the module goes first, or is a thread."""
    sent: Dict[str, List[str]] = {}
    called: Dict[str, List[bool]] = {}
    exchanges = _exchanges()

    def walk(node: ast.AST, function: str, first: bool) -> None:
        if isinstance(node, ast.ClassDef) and any(
                getattr(base, "id", getattr(base, "attr", "")) in ("BaseWorker", "QThread")
                for base in node.bases):
            for call in (inner for inner in ast.walk(node) if isinstance(inner, ast.Call)):
                called.setdefault(getattr(call.func, "attr", getattr(call.func, "id", "")), []).append(True)
            return
        if isinstance(node, (ast.FunctionDef, ast.Lambda)):
            # (what stands inside is run later, whatever stands around it)
            function, first = getattr(node, "name", function), False
        if isinstance(node, ast.With):
            first = first or any(
                isinstance(item.context_expr, ast.Call)
                and getattr(item.context_expr.func, "attr", "") in (
                    "goes_first", "goes_before_the_window", "reads_first", "_the_wire_first")
                for item in node.items)
        if isinstance(node, ast.Call):
            name = getattr(node.func, "attr", getattr(node.func, "id", ""))
            called.setdefault(name, []).append(first)
            if name in exchanges and not first:
                sent.setdefault(function, []).append(f"{function}:{node.lineno} {name}")
        for inner in ast.iter_child_nodes(node):
            walk(inner, function, first)

    walk(module, "", False)
    return [place for function, places in sent.items()
            if not (called.get(function) and all(called[function]))
            for place in places]


class TestEverythingTheWindowSends:
    """No button is heard until the window has had its answer, the emergency
    stop among them: "Apply All" on a bad line kept it for fourteen seconds,
    behind the readings of the poll."""

    def test_goes_first(self) -> None:
        assert {rel: places for rel in files("app")
                if (places := _out_of_turn(tree(rel)))} == {}

    def test_what_is_looked_for(self) -> None:
        assert {"bring", "take_off", "put_on_anode", "zero_outputs", "voltages_left",
                "standing_error", "lost", "holds", "rests", "command_heater",
                "release_other_heater_channel", "set_param", "ask_setpoint"} <= _exchanges()

    @pytest.mark.parametrize("sends", [
        "bring(self.client, 'Ua', 5)",
        "client.set_param('Ua', 0)",
        "left = voltages_left(self.client)",
        "volts = self.client.get_param('Ua', real=True)",
        "point = self.client.get_snapshot()",
    ])
    def test_one_out_of_turn_is_seen(self, sends: str) -> None:
        alone = f"class Tab:\n    def send(self, client):\n        {sends}\n"
        assert len(_out_of_turn(ast.parse(alone))) == 1
        kept = (f"class Tab:\n    def send(self, client):\n"
                f"        with client.goes_first():\n            {sends}\n")
        assert _out_of_turn(ast.parse(kept)) == []
        after = kept + f"        {sends}\n"
        assert len(_out_of_turn(ast.parse(after))) == 1

    def test_one_handed_on_is_judged_by_its_callers(self) -> None:
        helper = "class Tab:\n    def _move(self, client):\n        put_on_anode(client, 1)\n"
        in_turn = "    def a(self, client):\n        with client.goes_first():\n            self._move(client)\n"
        out_of_it = "    def b(self, client):\n        self._move(client)\n"
        assert len(_out_of_turn(ast.parse(helper))) == 1            # (nobody calls it)
        assert _out_of_turn(ast.parse(helper + in_turn)) == []
        assert len(_out_of_turn(ast.parse(helper + in_turn + out_of_it))) == 1

    def test_what_is_run_later_is_not_in_the_turn_around_it(self) -> None:
        later = ("def a(client):\n    with client.goes_first():\n"
                 "        QTimer.singleShot(9, lambda: client.set_param('Ua', 0))\n")
        assert len(_out_of_turn(ast.parse(later))) == 1

    @pytest.mark.parametrize("base, seen", [("BaseWorker", 0), ("QThread", 0), ("QWidget", 1)])
    def test_a_thread_of_its_own_waits_for_its_turn(self, base: str, seen: int) -> None:
        made = f"class W({base}):\n    def run(self):\n        bring(self.client, 'Ua', 5)\n"
        assert len(_out_of_turn(ast.parse(made))) == seen


class TestAResetInTheBackground:
    """The voltage of a run that has ended. With the answers lost every reading
    of the poll held the wire for two seconds, and it went off ten after."""

    def test_goes_before_the_readings_of_the_poll(self, link: LM19Serial) -> None:
        poll = _Meanwhile(link.get_snapshot)
        poll.start()
        time.sleep(0.1)
        said: List[ResetOutcome] = []
        worker = ResetWorker(link, -24.0, ug1_settle_s=0.0)
        worker.outcome.connect(said.append)
        began = time.perf_counter()
        worker._execute()
        zeros = [at for at, _who, text in link.ser.sent if text == "!Ua=0;"]
        poll.over.set()
        poll.join(5.0)
        assert zeros[0] - began < SOON_S
        assert said[0].failed == ALL_OUTPUTS        # (nobody answered)

    @pytest.fixture
    def under_voltage(self) -> Iterator[Tuple[SimulatorSession, LM19Serial]]:
        session = SimulatorSession()
        session.insert("EL84", "T")
        one = LM19Serial(SIMULATED_PORT)
        one.ser = session.open_port()
        for name, value in (("Ug1", 700), ("Ua", 250), ("Ug2", 250)):
            session.device.set_raw(name, value)
        yield session, one
        session.reset()

    @staticmethod
    def _pushed_aside(session: SimulatorSession, link: LM19Serial, worker: ResetWorker,
                      does: Callable[[], None] = lambda: None) -> List[ResetOutcome]:
        """The window takes the wire once the screen is off: the reset lets
        the bias establish then, and the anode is still to come."""
        said: List[ResetOutcome] = []
        worker.outcome.connect(said.append)
        running = threading.Thread(target=worker._execute)
        running.start()
        ends = time.perf_counter() + 5.0
        while session.device._setpoint["Ug2"] and time.perf_counter() < ends:
            time.sleep(0.005)
        with link.goes_first():
            does()
            time.sleep(1.3)
            assert session.device._setpoint["Ua"] == 250
        running.join(10.0)
        QApplication.processEvents()
        assert not running.is_alive()
        return said

    def test_pushed_aside_it_begins_anew(
            self, qapp: Any, under_voltage: Tuple[SimulatorSession, LM19Serial]) -> None:
        """Left half-way for the question about the heater of a window that
        closes, it had taken the screen off: 150 V stood on the anode under
        that question, and "not reset" over a line that was all right."""
        session, link = under_voltage
        worker = ResetWorker(link, -24.0, ug1_settle_s=1.0, reset_heater=False)
        said = self._pushed_aside(session, link, worker)
        assert [outcome.complete for outcome in said] == [True]
        assert session.device._setpoint["Ua"] == 0 == session.device._setpoint["Ug2"]

    def test_not_for_whoever_ends_the_runs(
            self, qapp: Any, under_voltage: Tuple[SimulatorSession, LM19Serial]) -> None:
        """That one holds the wire to the end, and resets the outputs itself."""
        session, link = under_voltage
        worker = ResetWorker(link, -24.0, ug1_settle_s=1.0, reset_heater=False)
        said = self._pushed_aside(session, link, worker, worker.stop)
        assert [outcome.failed for outcome in said] == [HV_OUTPUTS]


class TestOneThreadAtATime:

    def test_a_second_one_that_goes_first_leaves_the_wire_free(self, link: LM19Serial) -> None:
        """The first to leave does not leave its mark behind: nobody could
        take the wire any more."""
        inside, leave = threading.Event(), threading.Event()

        def other() -> None:
            with link.goes_first():
                inside.set()
                leave.wait(2.0)

        with link.goes_first():
            thread = threading.Thread(target=other)
            thread.start()
            assert inside.wait(2.0)
        leave.set()
        thread.join(2.0)
        assert link._ahead == []
