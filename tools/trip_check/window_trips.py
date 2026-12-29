"""A protection trip, a dead line, a stop — in a scan run from the real main
window, on the simulated tester, in real time.

    py tools/trip_check/window_trips.py [NAME ...]
    py tools/trip_check/window_trips.py --list

The window runs the scan in its worker, polls its live panel and asks its
questions, as it does for a user. The tester behind the port does after a
trip what the firmware does (``tripping_tester.py``) and takes the time of
the line; something happens to it at a chosen command of the run. The user
is played as well: reads a question for some seconds, turns the knob, presses
a button of it, "Stop" or the emergency stop.

The log tells, by the seconds from the beginning of a scenario, what happened
and what the window said of it, and at the end what became of the tester and
of the saved file. What must not have happened is counted:

* a voltage on the tube while a question of the scan was open;
* a voltage sent over the error that stood;
* a voltage on for longer than a second after a stop, a heater after the
  emergency stop;
* a heater set higher than that of the tube;
* a saved point that is not what the tube draws there, or is there twice;
* a scan that is not over in time, or leaves a voltage behind;
* a scenario whose moment did not come, or whose question was not asked:
  it has shown nothing.

The exit code is 1 when any of it did. A scenario takes from a quarter of a
minute to a whole one. Nothing is shown on the screen; everything the window
would save, or read of the user's, is in a folder of the run
(``tmp/trip_check``, which may be deleted at any time).
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from headless import ROOT, application                             # noqa: E402
from PySide6.QtCore import Qt                                      # noqa: E402
from PySide6.QtGui import QDesktopServices                         # noqa: E402
from PySide6.QtTest import QTest                                   # noqa: E402
from PySide6.QtWidgets import (                                    # noqa: E402
    QAbstractButton,
    QDialog,
    QFileDialog,
    QMessageBox,
)
from scan_trips import HEATER_V, misread, sent_late                # noqa: E402
from tripping_tester import Moment, Trigger, TrippingTester        # noqa: E402

import i18n_setup                                                  # noqa: E402
from lm19 import (                                                 # noqa: E402
    app_config,
    health_measurements,
    health_refs,
    measurements,
)
from lm19.constants import SIMULATED_PORT                          # noqa: E402
from lm19.protocol import SNAPSHOT_QUERY, encode_uh                # noqa: E402
from lm19.simulator.device import (                                # noqa: E402
    CHANNEL_AN,
    CHANNEL_UA,
    CHANNEL_UG2,
    CHANNEL_UH,
)
from lm19.simulator.occupant import SocketOccupant                 # noqa: E402
from lm19.simulator.session import session                         # noqa: E402
from lm19.simulator.tube import SpecimenSpec                       # noqa: E402

# ── module local constants ──

DEFAULT_OUT = ROOT / "tmp" / "trip_check"
STORE_SUBDIR = "data"

# The simulated tester reaches its setpoints ten times sooner than the real
# one does, and the window waits for less: a scan takes half a minute.
QUICK = 0.1
REAL_PACE = 1.0
SHORT_WAITS = dict(scan_ua_settle_base_s=0.12, scan_ug2_settle_base_s=0.12,
                   scan_ug1_settle_base_s=0.12,
                   scan_ug1_settle_per_volt_s=0.02)

PENTODE, TRIODE = "EL84", "6N6P"
# What a scan of that pentode by the grid below comes to.
POINTS_OF_A_SCAN = 15
# from, to, step
GRIDS: Dict[str, Dict[str, Tuple[float, float, float]]] = {
    PENTODE: dict(ua=(100, 250, 50), ug1=(-14, -12, 2), ug2=(200, 250, 50)),
    TRIODE: dict(ua=(50, 200, 50), ug1=(-8, -4, 2)),
}
# The sections of the double one differ: read on the other one, a point is
# two thirds too high.
SPECIMEN = SpecimenSpec("T", anode_balance=0.6)
FIRST_ANODE, SECOND_ANODE = 1, 2
HIGH_VOLTAGE = (CHANNEL_UA, CHANNEL_UG2)

# The two answers to the question of a run, by the keys of their texts.
GO_ON, END_IT = "msg.Scan_go_on", "msg.Scan_end_here"

# How long the user takes: to read a question (the tester has gone through
# its shut-down by then), to come back from the tester, to see a notice.
READS_IT_S = 4.0
COMES_BACK_S = 1.5
SEES_IT_S = 0.2
SETTLES_S = 1.0
# ... and how long everything else may.
CONNECTS_WITHIN_S = 5.0
IS_FREE_WITHIN_S = 20.0
OVER_WITHIN_S = 100.0
OFF_WITHIN_S = 1.0
# How long the tube has stood on its heater before a scenario: warm by any time.
WARM_FOR_S = 3600.0
# ... and once a line that was dead answers again: a run whose question waits
# tries every two seconds, and a try over a dead line takes as long.
FOUND_AGAIN_WITHIN_S = 6.0

PUMP_S = 0.004
DIALOG_CHARS = 230
LIVE_POLL, ERROR_QUESTION, HEATER_QUESTION = "?An;", "?Er;", "?Uh;"


@dataclass(frozen=True)
class At:
    """A moment of a run: once so many points are there, the *nth* command
    from then on that begins with *prefix*, right before it or right after."""

    points: int
    prefix: str
    nth: int = 1
    before: bool = True


Action = Callable[["Bench"], None]
Answer = Callable[["Bench", QMessageBox], None]


@dataclass(frozen=True)
class Scenario:
    """One scan, what happens in it, and what the user does about it."""

    name: str
    about: str
    tube: str = PENTODE
    anode: int = FIRST_ANODE
    preheat: bool = True            # the run brings the heater on by itself
    srk_after: bool = False
    first: Optional[Action] = None  # right before "Run"
    when: Optional[At] = None
    happens: Optional[Action] = None
    answers: Tuple[Answer, ...] = ()   # to the questions, then "End the scan"


class Bench:
    """The real main window at the simulated tester, and a user before it."""

    def __init__(self, store: Path) -> None:
        self.store = store
        store.mkdir(parents=True, exist_ok=True)
        self._keep_out_of_the_users_files()
        self.app = application()
        self._see_to_the_dialogs()
        self._began = time.monotonic()
        self._posted: Deque[Action] = deque()
        self._later: List[Tuple[float, Action]] = []
        self._once: List[Tuple[Callable[[], bool], Action]] = []
        self._afterwards: List[Callable[[], None]] = []
        self._answers: List[Answer] = []
        self._awaited: List[str] = []
        self.questions: List[Tuple[float, float]] = []
        self.stopped_at: Optional[float] = None
        self.back_at: Optional[float] = None     # a dead line answers again
        self.emergency_at: Optional[float] = None

        self.tester = TrippingTester(session, line_time=True)
        open_port = session.open_port
        session.open_port = lambda: self.tester.wrap(open_port())
        session.configure(virtual_clock=False, settle_scale=QUICK)
        session.set_noise(False)
        session.insert(PENTODE)

        from app import main_window

        main_window.list_ports.comports = lambda: []    # never a real one
        self.window = main_window.MainWindow()
        for name, value in SHORT_WAITS.items():
            setattr(self.window.app_config, name, value)
        self.window.show()
        self.app.processEvents()
        self.connect()

    def _keep_out_of_the_users_files(self) -> None:
        """Before anything of the window is imported: a part of it takes the
        functions below by name."""
        assert "app.main_window" not in sys.modules
        for module in (measurements, health_measurements, health_refs):
            module._root = lambda: self.store
        app_config.view_config_path = lambda: self.store / "view.json"
        # ... and the simulated tester reads true: a calibration made for
        # the real one would only move the points
        app_config.calibration_path = lambda: self.store / "calibration.json"
        QDesktopServices.openUrl = staticmethod(lambda *_args: False)
        for name in ("getSaveFileName", "getOpenFileName",
                     "getOpenFileNames", "getExistingDirectory"):
            setattr(QFileDialog, name,
                    staticmethod(lambda *_args, **_more: ("", "")))

    # ── the log ──────────────────────────────────────────────────────────

    def say(self, text: str) -> None:
        print(f"  {time.monotonic() - self._began:7.2f}  {text}", flush=True)

    def tell(self, when: str) -> None:
        """What the window shows."""
        window, panel = self.window, self.window.live_panel
        bar = window.scan_progress_bar
        shown = [panel.title(), _line(panel.lbl_err.text()),
                 _line(panel.lbl_ua.text()), _line(panel.lbl_uh.text())]
        self.say(f"THE WINDOW ({when}): {' | '.join(shown)} | bar "
                 f"{bar.value()}% '{bar.format()}' | "
                 f"'{window.status_label.text()}' | Run "
                 f"{_on_off(window.run_btn.isEnabled())}, Stop "
                 f"{_on_off(window.stop_btn.isEnabled())} | heater "
                 f"'{_line(window.heater_row.line.text())}' | not reset: "
                 f"'{window.outputs_warning_label.text()}'")

    # ── time ─────────────────────────────────────────────────────────────

    def pump(self, until: Callable[[], bool], seconds: float) -> bool:
        """Let the window live until something is so, for so long at most."""
        ends = time.monotonic() + seconds
        while time.monotonic() < ends:
            self._do_what_is_due()
            self.app.processEvents()
            self.tester.catch_up()
            if until():
                return True
            time.sleep(PUMP_S)
        return False

    def wait(self, seconds: float) -> None:
        self.pump(lambda: False, seconds)

    def _do_what_is_due(self) -> None:
        if self._posted:
            self._posted.popleft()(self)
        now = time.monotonic()
        for item in [item for item in self._later if item[0] <= now]:
            self._later.remove(item)
            item[1](self)
        for entry in [entry for entry in self._once if entry[0]()]:
            self._once.remove(entry)
            entry[1](self)

    def post(self, action: Action) -> None:
        """To be done in the window's thread, whoever asks for it."""
        self._posted.append(action)

    def later(self, seconds: float, action: Action) -> None:
        self._later.append((time.monotonic() + seconds, action))

    def once(self, is_so: Callable[[], bool], action: Action) -> None:
        self._once.append((is_so, action))

    def awaits(self, what: str) -> Callable[[], None]:
        """Something the scenario is about; to be called when it comes."""
        self._awaited.append(what)
        return lambda: self._awaited.remove(what)

    def afterwards(self, undo: Callable[[], None]) -> None:
        """When the scenario is over."""
        self._afterwards.append(undo)

    # ── the hands of the user ────────────────────────────────────────────

    def connect(self) -> None:
        ports = self.window.port_combo
        ports.setCurrentIndex(ports.findText(SIMULATED_PORT))
        self.window.connect_btn.click()
        if not self.pump(lambda: self.window.conn_mgr.is_connected,
                         CONNECTS_WITHIN_S):
            raise RuntimeError("the window did not connect to the simulator")

    def reconnect(self) -> None:
        self.window.connect_btn.click()
        self.wait(SEES_IT_S)
        self.connect()
        self.say("disconnected and connected again")

    @staticmethod
    def button(box: QMessageBox, words: str) -> Optional[QAbstractButton]:
        """The button of a box by the key of its text."""
        return next((button for button in box.buttons()
                     if button.text() == i18n_setup.t(words)), None)

    def press(self, box: QMessageBox, words: str) -> None:
        self.button(box, words).click()
        self.say(f"answered: {i18n_setup.t(words)}")

    def turn_the_knob(self) -> None:
        heeded = self.tester.turn_the_knob()
        self.say("the knob is turned"
                 + ("" if heeded else ": too soon, the tester does not heed"))

    def press_stop(self) -> None:
        self.stopped_at = time.monotonic()
        self.say(">>> Stop")
        self.window.stop_btn.click()

    def press_emergency_stop(self) -> None:
        """By the program: the mouse does not get to it under a question."""
        self.stopped_at = self.emergency_at = time.monotonic()
        self.say(">>> EMERGENCY STOP")
        self.window.reset_all_btn.click()
        self.tell("right after the emergency stop")

    def click_the_emergency_stop(self) -> None:
        """With the mouse, and see whether it works."""
        button = self.window.reset_all_btn
        QTest.mouseClick(self.window.windowHandle(), Qt.MouseButton.LeftButton,
                         Qt.KeyboardModifier.NoModifier,
                         button.mapTo(self.window, button.rect().center()))
        self.wait(SEES_IT_S)
        works = self.window._emergency_lock
        self.say("a click of the mouse on the emergency stop: "
                 + ("it works" if works else "NOTHING HAPPENS"))

    # ── the dialogs ──────────────────────────────────────────────────────

    def _see_to_the_dialogs(self) -> None:
        def noticed(kind: str, answer: QMessageBox.StandardButton) -> Any:
            def see(_parent: Any, title: str, text: str, *_args: Any,
                    **_more: Any) -> QMessageBox.StandardButton:
                self.say(f"DIALOG, {kind} [{title}] "
                         f"{_line(text)[:DIALOG_CHARS]}")
                return answer
            return staticmethod(see)

        QMessageBox.question = noticed(
            "answered Yes", QMessageBox.StandardButton.Yes)
        for kind in ("warning", "information", "critical"):
            setattr(QMessageBox, kind,
                    noticed(kind, QMessageBox.StandardButton.Ok))
        # (a static method would not be given the dialog)
        QDialog.exec = QDialog.exec_ = QMessageBox.exec = (
            lambda dialog: self._see(dialog))

    def _see(self, dialog: QDialog) -> int:
        """A dialog that waits: shown as ever, and answered by the user of
        the scenario while the window lives on under it."""
        box = dialog if isinstance(dialog, QMessageBox) else None
        self.say(f"DIALOG [{dialog.windowTitle()}] "
                 f"{_line(box.text())[:DIALOG_CHARS] if box else ''}")
        dialog.setModal(True)
        dialog.show()
        opened = time.monotonic()
        if box is None or self.button(box, GO_ON) is None:
            self.wait(SEES_IT_S)
            dialog.done(0)
            return 0
        self.tell("the question is open")
        answer = self._answers.pop(0) if self._answers else gives_up
        answer(self, box)
        if box.isVisible():
            self.press(box, END_IT)
        self.questions.append((opened, time.monotonic()))
        return 0

    # ── a scenario ───────────────────────────────────────────────────────

    def points(self) -> int:
        return len(self.window.plot_mgr.scan_points())

    def _is_over(self) -> bool:
        window = self.window
        worker = window.scan_worker
        return not (window.scan_in_progress
                    or (worker is not None and worker.isRunning())
                    or window._hw_busy_reason() is not None
                    or window.scan_ctrl.is_resetting)

    def _make_ready(self, scenario: Scenario) -> None:
        window = self.window
        self._began = time.monotonic()
        self.pump(self._is_over, IS_FREE_WITHIN_S)
        if window._emergency_lock:
            self.wait(SETTLES_S)
            self.reconnect()
        session.insert(scenario.tube, SPECIMEN)
        self.tester.clear()
        for queue in (self._posted, self._later, self._once, self._awaited,
                      self.questions):
            queue.clear()
        self._answers = list(scenario.answers)
        self.stopped_at = self.emergency_at = None
        window.lamp_combo.setCurrentIndex(
            window.lamp_combo.findText(scenario.tube))
        for channel, figures in GRIDS[scenario.tube].items():
            for which, value in zip(("start", "stop", "step"), figures):
                getattr(window, f"{channel}_{which}").setValue(value)
        if scenario.tube == PENTODE:
            window.ug2_sweep_radio.setChecked(True)
        window.anode_group.button(scenario.anode).setChecked(True)
        window.preheat_enabled.setChecked(scenario.preheat)
        window.refine_cb.setChecked(False)
        window.srk_measure_separately.setChecked(scenario.srk_after)
        window.ia_samples_spin.setValue(1)
        # the tube is warm, from a run before or a preheat
        session.device.set_raw(CHANNEL_UH, encode_uh(HEATER_V))
        session.device.set_raw(CHANNEL_AN, scenario.anode)
        self.wait(SETTLES_S)
        self._is_warm()

    def _is_warm(self) -> None:
        """... and the window knows it."""
        self.window.warm_up.has_stood(*self.window._heater_fields(), WARM_FOR_S)

    def _arrange(self, at: At, happens: Action) -> None:
        came = self.awaits(f"{at.points} points and then {at.prefix}")

        def act() -> None:
            came()
            happens(self)

        self.once(lambda: self.points() >= at.points,
                  lambda _bench: setattr(self.tester, "trigger", Trigger(
                      at.prefix, at.nth, at.before, act)))

    def play(self, scenario: Scenario) -> List[str]:
        """Run it, and tell what went wrong."""
        print(f"\n=== {scenario.name}: {scenario.about}", flush=True)
        self._make_ready(scenario)
        saved = set(self.store.rglob("*.json"))
        self._began = time.monotonic()
        if scenario.first is not None:
            scenario.first(self)
        self._is_warm()
        self.window.run_btn.click()         # (the points of the last run go)
        if scenario.when is not None:
            self._arrange(scenario.when, scenario.happens)
        in_time = self.pump(self._is_over, OVER_WITHIN_S)
        self.wait(SETTLES_S)
        self.tell("at the end")
        for undo in self._afterwards:
            undo()
        self._afterwards.clear()

        wrong = [] if in_time else ["not over in time"]
        wrong += [f"never came: {what}" for what in self._awaited]
        if self._answers:
            wrong.append(f"questions never asked: {len(self._answers)}")
        wrong += what_became_of(self.tester, self.questions, self.back_at)
        if self.stopped_at is not None:
            wrong += what_the_stop_came_to(self.tester, self.stopped_at,
                                           self.emergency_at is not None)
        records = [json.loads(path.read_text(encoding="utf-8")) for path
                   in sorted(set(self.store.rglob("*.json")) - saved)]
        wrong += what_was_saved(records, session.device.occupant,
                                scenario.anode)
        for text in wrong:
            print(f"    WRONG: {text}", flush=True)
        return wrong

    def close(self) -> None:
        self.window.close()
        self.app.processEvents()


def _line(text: str) -> str:
    return text.replace("\n", " / ")


def _on_off(is_on: bool) -> str:
    return "on" if is_on else "off"


def _fact(text: str) -> None:
    print(f"      - {text}", flush=True)


def _set_to(moment: Moment) -> str:
    return (f"Ua={moment.ua} Ug2={moment.ug2} Uh={moment.uh} An={moment.an} "
            f"Er={moment.err}")


# ── what came of it ────────────────────────────────────────────────────

def what_became_of(tester: TrippingTester,
                   questions: Sequence[Tuple[float, float]],
                   back_at: Optional[float] = None) -> List[str]:
    """What is wrong with the way the tester was treated; *questions*: when
    each was opened and answered; *back_at*: when a line that was dead
    answered again (nobody takes a voltage off over a dead one)."""
    wrong: List[str] = []
    moments, trips = tester.history, tester.trips
    last = moments[-1]
    _fact(f"left on the tester: {_set_to(last)}")
    _fact(f"{tester.questions[LIVE_POLL]} polls of the live panel, "
          f"{tester.questions[ERROR_QUESTION]} questions about the error")
    if last.high_voltage():
        wrong.append(f"a voltage is left on: {_set_to(last)}")
    hottest = max(moment.uh for moment in moments)
    if hottest > encode_uh(HEATER_V):
        wrong.append(f"the heater was set higher than {HEATER_V} V: "
                     f"{hottest} on the wire")
    if trips:
        over = [command.text for command in tester.commands
                if command.err and command.switches_on(*HIGH_VOLTAGE)]
        stood = tester.seconds(Moment.over_the_error)
        _fact(f"trips: {len(trips)}; a voltage on over the error for "
              f"{stood:.2f} s, sent over it: {over}")
        late = sent_late(tester.commands, trips)
        if late:
            wrong.append(f"sent over an error that was known: {late}")
    for opened, answered in questions:
        on_s = tester.seconds(Moment.high_voltage, opened, answered)
        _fact(f"a question was open for {answered - opened:.1f} s, a "
              f"voltage on under it for {on_s:.2f} s")
        if back_at is not None:
            on_s = tester.seconds(
                Moment.high_voltage,
                max(opened, back_at + FOUND_AGAIN_WITHIN_S), answered)
        if on_s > 0.0:
            wrong.append(f"a voltage on for {on_s:.1f} s while a question "
                         f"was open")
    return wrong


def what_the_stop_came_to(tester: TrippingTester, stopped_at: float,
                          is_emergency: bool) -> List[str]:
    """The voltages go off with any stop, the heater with the emergency one."""
    wrong: List[str] = []
    by_the_run = [command.text for command in tester.commands
                  if command.at_s > stopped_at and not command.by_the_window
                  and command.switches_on(*HIGH_VOLTAGE, CHANNEL_UH)]
    on_s = tester.seconds(Moment.high_voltage, stopped_at)
    hot_s = tester.seconds(Moment.heated, stopped_at)
    _fact(f"after the stop: a voltage on for {on_s:.2f} s, the heater for "
          f"{hot_s:.2f} s; switched on by the run: {by_the_run}")
    if on_s > OFF_WITHIN_S:
        wrong.append(f"a voltage on for {on_s:.1f} s after the stop")
    if is_emergency and hot_s > OFF_WITHIN_S:
        wrong.append(f"the heater on for {hot_s:.1f} s after the emergency "
                     f"stop")
    return wrong


def what_was_saved(records: Sequence[Dict[str, Any]], tube: SocketOccupant,
                   anode: int) -> List[str]:
    """The points that are not what the tube draws there."""
    wrong: List[str] = []
    scans = [record for record in records if "points" in record]
    for scan in scans:
        points = scan["points"]
        _fact(f"saved: {len(points)} points, anode {scan['scan'].get('an')}, "
              f"curves {scan.get('curve_outcomes')}")
        wrong += [f"saved: {text}" for text
                  in misread(points, tube, anode, HEATER_V)]
    if not scans:
        _fact("nothing was saved")
    return wrong


# ── what happens ───────────────────────────────────────────────────────

def anode_trips(bench: Bench) -> None:
    bench.say("*** the protection of the anode TRIPS")
    bench.tester.trip()


def trips_on_a_short(bench: Bench) -> None:
    """... and so it will whenever the anode is put on."""
    anode_trips(bench)
    bench.tester.shorted = True


def line_goes_dead(bench: Bench) -> None:
    bench.say("*** the line goes dead")
    bench.tester.silent = True


def emergency_at_a_question(bench: Bench) -> None:
    """The run has just asked about the error and is about to command."""
    bench.post(Bench.press_emergency_stop)
    time.sleep(SEES_IT_S)


# ── what is arranged before the run ────────────────────────────────────

def emergency_before_the_ninth_voltage(bench: Bench) -> None:
    """The run has looked at the stop for the last time, and the emergency
    stop comes in before its command is sent."""
    client = bench.window.client
    plain = client.set_param
    came = bench.awaits("the ninth voltage of the run")
    left = [9]

    def set_param(name: str, value: int, *args: Any, **more: Any) -> None:
        by_the_run = threading.current_thread() is not threading.main_thread()
        if by_the_run and name in HIGH_VOLTAGE and value > 0:
            left[0] -= 1
            if left[0] == 0:
                came()
                bench.post(Bench.press_emergency_stop)
                time.sleep(3 * SEES_IT_S)
        plain(name, value, *args, **more)

    client.set_param = set_param
    bench.afterwards(lambda: setattr(client, "set_param", plain))


def live_panel_not_polled(bench: Bench) -> None:
    config = bench.window.app_config
    config.live_poll_during_test = False
    bench.afterwards(lambda: setattr(config, "live_poll_during_test", True))


def next_answer(question: str, arrives: bytes) -> Action:
    """The next answer to *question* comes as something else."""
    def arrange(bench: Bench) -> None:
        came = bench.awaits(f"the question {question}")

        def spoil(asked: str, answer: bytes) -> bytes:
            if asked != question:
                return answer
            came()
            bench.tester.spoil = None
            bench.say(f"*** {answer!r} arrives as {arrives!r}")
            return arrives
        bench.tester.spoil = spoil
    return arrange


def heater_goes_off_after_six_points(bench: Bench) -> None:
    came = bench.awaits("the sixth point")

    def off(_bench: Bench) -> None:
        came()
        bench.say("*** the heater is switched off at the tester")
        session.device.set_raw(CHANNEL_UH, 0)
    bench.once(lambda: bench.points() >= 6, off)


# ── what the user does about a question ────────────────────────────────

def gives_up(bench: Bench, box: QMessageBox) -> None:
    bench.wait(SEES_IT_S)
    bench.press(box, END_IT)


def knob_and_retry(bench: Bench, box: QMessageBox) -> None:
    bench.wait(READS_IT_S)
    bench.tell(f"{READS_IT_S:.0f} s later")
    bench.turn_the_knob()
    bench.wait(COMES_BACK_S)
    bench.press(box, GO_ON)


def looks_and_gives_up(bench: Bench, box: QMessageBox) -> None:
    bench.wait(READS_IT_S)
    bench.tell(f"{READS_IT_S:.0f} s later")
    bench.press(box, END_IT)


def retries_and_then(seconds: float, action: Action) -> Answer:
    """"Go on" with the error still there, and something so much later."""
    def answer(bench: Bench, box: QMessageBox) -> None:
        bench.wait(READS_IT_S)
        bench.press(box, GO_ON)
        bench.later(seconds, action)
    return answer


def retries_and_switches_the_tester_off(bench: Bench,
                                        box: QMessageBox) -> None:
    """... at the mains, which clears the error as well."""
    def off(_bench: Bench) -> None:
        bench.say("the tester is switched off")
        bench.tester.switch_off()

    def on(_bench: Bench) -> None:
        bench.say("... and on")
        bench.tester.switch_on()

    bench.later(READS_IT_S + 1.0, off)
    bench.later(READS_IT_S + 5.0, on)
    bench.wait(READS_IT_S)
    bench.press(box, GO_ON)


def retries_and_an_answer_is_lost(bench: Bench, box: QMessageBox) -> None:
    """One of the answers the run waits for the error by."""
    left = [3]

    def lose_the_third(asked: str, answer: bytes) -> bytes:
        left[0] -= asked == ERROR_QUESTION
        if left[0] > 0:
            return answer
        bench.tester.spoil = None
        bench.say(f"*** {answer!r} is lost")
        return b""

    bench.wait(READS_IT_S)
    bench.tester.spoil = lose_the_third
    bench.later(3.0, Bench.turn_the_knob)
    bench.press(box, GO_ON)


def while_the_heater_comes_back(action: Action) -> Answer:
    def answer(bench: Bench, box: QMessageBox) -> None:
        device = session.device

        def comes_back(_bench: Bench) -> None:
            bench.wait(2 * SEES_IT_S)
            bench.tell("the heater comes back")
            action(bench)
            device.set_settle_scale(QUICK)

        bench.wait(READS_IT_S)
        bench.turn_the_knob()
        bench.wait(COMES_BACK_S)
        # a heater as slow as the real one: there is something to interrupt
        device.set_settle_scale(REAL_PACE)
        bench.once(lambda: device.err == 0
                   and device.setpoint_raw(CHANNEL_UH) > 0, comes_back)
        bench.press(box, GO_ON)
    return answer


def emergency_under_the_question(bench: Bench, box: QMessageBox) -> None:
    bench.wait(1.0)
    bench.click_the_emergency_stop()
    bench.press_emergency_stop()
    bench.wait(2.0)
    if box.isVisible():
        bench.say("the question is still open")


def line_comes_back_under_the_question(bench: Bench,
                                       box: QMessageBox) -> None:
    bench.wait(READS_IT_S)
    bench.tester.silent = False
    bench.back_at = time.monotonic()
    bench.wait(0.5)
    bench.tell("the line answers again, the question still open")
    bench.click_the_emergency_stop()
    bench.wait(FOUND_AGAIN_WITHIN_S + SEES_IT_S)
    bench.tell("the question still open")
    bench.press(box, END_IT)


# ── the scenarios ──────────────────────────────────────────────────────

AT_A_READING = At(2, SNAPSHOT_QUERY)
AS_AN_OUTPUT_SETTLES = At(2, f"!{CHANNEL_UA}=", before=False)


def _trip(name: str, about: str, answer: Optional[Answer] = knob_and_retry,
          when: At = AT_A_READING, **more: Any) -> Scenario:
    """A scenario in which the protection of the anode trips."""
    more.setdefault("happens", anode_trips)
    more.setdefault("answers", (answer,) if answer is not None else ())
    return Scenario(name, about, when=when, **more)


SCENARIOS = (
    Scenario("clean", "nothing happens"),
    Scenario("clean-triode", "nothing happens, a triode on its second anode",
             tube=TRIODE, anode=SECOND_ANODE),
    _trip("second-anode", "a trip on the second anode; knob, Go on",
          tube=TRIODE, anode=SECOND_ANODE),
    _trip("mains", "a trip; Go on, the tester switched off and on",
          retries_and_switches_the_tester_off),
    _trip("lost-answer", "a trip; Go on, an answer lost in the wait",
          retries_and_an_answer_is_lost),
    _trip("stop-in-the-wait", "a trip as an output settles; Go on, Stop "
          "while the knob is waited for",
          retries_and_then(2.0, Bench.press_stop), AS_AN_OUTPUT_SETTLES),
    _trip("emergency-in-the-wait", "a trip; Go on, the emergency stop while "
          "the knob is waited for",
          retries_and_then(2.0, Bench.press_emergency_stop)),
    _trip("stop-at-the-heater", "a trip; knob, Go on, Stop as the heater "
          "comes back", while_the_heater_comes_back(Bench.press_stop)),
    _trip("emergency-at-the-heater", "a trip; knob, Go on, the emergency "
          "stop as the heater comes back",
          while_the_heater_comes_back(Bench.press_emergency_stop)),
    Scenario("emergency-at-a-question", "the emergency stop after a question "
             "about the error and before the command",
             when=At(2, ERROR_QUESTION, nth=3, before=False),
             happens=emergency_at_a_question),
    Scenario("emergency-before-a-command", "the emergency stop between the "
             "last look at it and the command",
             first=emergency_before_the_ninth_voltage),
    _trip("emergency-under-a-question", "a trip; the emergency stop with the "
          "question open", emergency_under_the_question),
    _trip("ended", "a trip as an output settles; End the scan",
          looks_and_gives_up, At(6, f"!{CHANNEL_UA}=", before=False)),
    _trip("short", "a short that stays; knob and Go on twice, then End the scan",
          happens=trips_on_a_short, answers=(knob_and_retry, knob_and_retry)),
    Scenario("dead-line", "no trip: the line is dead until the question",
             when=AT_A_READING, happens=line_goes_dead,
             answers=(line_comes_back_under_the_question,)),
    _trip("srk", "a trip in the S/R/K after the scan", None,
          At(POINTS_OF_A_SCAN, SNAPSHOT_QUERY, nth=4), srk_after=True),
    _trip("last-reading", "a trip right after the last reading", None,
          At(POINTS_OF_A_SCAN, SNAPSHOT_QUERY, before=False), srk_after=True),
    _trip("no-live-polls", "a trip, the live panel not polled in a run",
          looks_and_gives_up, At(2, SNAPSHOT_QUERY, nth=2),
          first=live_panel_not_polled),
    # the run brings no heater on: it stands on the tube from before
    Scenario("warm", "'Enable preheat' off, the heater on; nothing happens",
             preheat=False),
    _trip("warm-trip", "'Enable preheat' off; a trip, knob, Go on",
          preheat=False),
    _trip("warm-reconnected", "'Enable preheat' off, connected anew; a trip, "
          "knob, Go on", preheat=False, first=Bench.reconnect),
    _trip("warm-misread", "'Enable preheat' off, 6.3 V read as 9.3; a trip, "
          "knob, Go on", preheat=False,
          first=next_answer(HEATER_QUESTION, b"Uh=93;")),
    Scenario("warm-unheard", "'Enable preheat' off, the answer about the "
             "heater lost", preheat=False,
             first=next_answer(HEATER_QUESTION, b"")),
    Scenario("heater-off", "'Enable preheat' off, the heater switched off at "
             "the tester after six points", preheat=False,
             first=heater_goes_off_after_six_points),
)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("names", nargs="*", metavar="NAME",
                        help="the scenarios to run; all of them by default")
    parser.add_argument("--list", action="store_true",
                        help="name the scenarios and run nothing")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help="the folder of the run")
    args = parser.parse_args(argv)
    known = {scenario.name: scenario for scenario in SCENARIOS}
    unknown = [name for name in args.names if name not in known]
    if unknown:
        parser.error(f"no such scenario: {', '.join(unknown)} (see --list)")
    if args.list:
        for scenario in SCENARIOS:
            print(f"{scenario.name:28s} {scenario.about}")
        return 0
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    bench = Bench(args.out / STORE_SUBDIR)
    wrong = {name: bench.play(known[name])
             for name in (args.names or list(known))}
    bench.close()
    print(f"\n{len(wrong)} scenarios")
    for name, texts in wrong.items():
        for text in texts:
            print(f"  WRONG in {name}: {text}")
    return 1 if any(wrong.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
