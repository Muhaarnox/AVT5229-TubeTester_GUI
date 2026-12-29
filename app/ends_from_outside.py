"""The program ends, or the computer falls asleep, and nobody has closed the window.

The tester holds its last setpoints for as long as it has its mains, whoever
set them. Windows shut down, restarted or signed off, the console the program
was started from closed, the computer put to sleep: the program was gone or
stood still, and 250 V stayed on the tube with a dark screen beside it.

What Windows tells of is heard here, and everything goes off, the heater too.
There is a second or two for it and nobody to answer a question. The console
and the sleep are told on a thread of Windows: nothing of the window is touched
there, only the wire. That the computer falls asleep by itself is kept from
happening while there is a voltage on the tube or a run.
"""
from __future__ import annotations

import ctypes
import logging
import sys
from typing import Callable, List, Optional

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import QApplication

from app.unexpected import whatever_fails

log = logging.getLogger(__name__)

# ── module local constants ──
# What Windows says to the handler of a console. The rest of it - the window
# closed, the break key - ends the program.
_CTRL_C = 0
# What it says of its power, and how it is told whom to call.
_GOES_TO_SLEEP = 0x0004
_CALLS_A_FUNCTION = 2
# "Do not fall asleep by yourself", and that it holds until it is taken back.
_SYSTEM_REQUIRED = 0x00000001
_UNTIL_TAKEN_BACK = 0x80000000
# A computer is set to fall asleep after minutes of nobody at it.
_LOOK_MS = 10_000


class EndsFromOutside(QObject):
    """*is_on* - whether a voltage stands on the tube or a run goes on; *stop* -
    takes everything off and tells the window; *by_the_wire* - takes it off and
    touches nothing else: any thread may call it."""

    # The computer went to sleep over a voltage: told by the thread of Windows,
    # heard by that of the window once it is awake again.
    _slept = Signal()

    def __init__(self, app: QApplication, *, is_on: Callable[[], bool], stop: Callable[[], None],
                 by_the_wire: Callable[[], None]) -> None:
        super().__init__(app)
        self._is_on, self._stop, self._by_the_wire = is_on, stop, by_the_wire
        self._kept_awake = False
        # how Windows is told not to call any more, and what it calls: that has
        # to live until then
        self._take_back: List[Callable[[], object]] = []
        self._called: List[object] = []
        # Windows asks every program before it ends the session, and ends it
        # without another word to this one: its window is not closed.
        app.commitDataRequest.connect(self._the_session_ends, Qt.ConnectionType.DirectConnection)
        self._slept.connect(self._awake_again, Qt.ConnectionType.QueuedConnection)
        self._looks = QTimer(self)
        self._looks.setInterval(_LOOK_MS)
        self._looks.timeout.connect(self._look)
        app.aboutToQuit.connect(self.let_go)
        if sys.platform == "win32":
            self._be_told_by_windows()
            self._looks.start()

    def let_go(self) -> None:
        """The program ends by itself: Windows has nobody to tell."""
        self._looks.stop()
        while self._take_back:
            self._take_back.pop()()
        if self._kept_awake:
            self._kept_awake = False
            _keep_awake(False)

    def _be_told_by_windows(self) -> None:
        console = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_uint)(self._the_console_says)
        power = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ulong,
                                   ctypes.c_void_p)(self._the_power_says)

        class Recipient(ctypes.Structure):
            _fields_ = [("function", type(power)), ("context", ctypes.c_void_p)]

        recipient, handle = Recipient(power, None), ctypes.c_void_p()
        self._called = [console, power, recipient]
        of_consoles, of_power = ctypes.WinDLL("kernel32"), ctypes.WinDLL("powrprof")
        if of_consoles.SetConsoleCtrlHandler(console, True):
            self._take_back.append(lambda: of_consoles.SetConsoleCtrlHandler(console, False))
        else:
            log.warning("Windows will not tell of a console that is closed")
        if of_power.PowerRegisterSuspendResumeNotification(
                _CALLS_A_FUNCTION, ctypes.byref(recipient), ctypes.byref(handle)):
            log.warning("Windows will not tell of the computer going to sleep")
        else:
            self._take_back.append(lambda: of_power.PowerUnregisterSuspendResumeNotification(handle))

    # ── what Windows says ──

    def _the_session_ends(self, _manager: Optional[object] = None) -> None:
        log.warning("Windows ends the session: everything goes off")
        self._stop()

    def _the_console_says(self, what: int) -> int:
        """Zero is answered: what comes after ends the program."""
        if what != _CTRL_C:
            log.warning("The console is closed: everything goes off")
            with whatever_fails():
                self._by_the_wire()
        return 0

    def _the_power_says(self, _context: Optional[int], what: int, _setting: Optional[int]) -> int:
        if what == _GOES_TO_SLEEP:
            on = True
            with whatever_fails():
                on = self._is_on()
            if on:
                log.warning("The computer goes to sleep over a voltage: everything goes off")
                with whatever_fails():
                    self._by_the_wire()
                self._slept.emit()
        return 0

    def _awake_again(self) -> None:
        self._stop()

    # ── no sleep over a voltage ──

    def _look(self) -> None:
        needed = self._is_on()
        if needed != self._kept_awake:
            self._kept_awake = needed
            _keep_awake(needed)


def _keep_awake(needed: bool) -> None:
    """Ask Windows not to fall asleep by itself, or take that back."""
    ctypes.WinDLL("kernel32").SetThreadExecutionState(
        ctypes.c_uint(_UNTIL_TAKEN_BACK | (_SYSTEM_REQUIRED if needed else 0)))
