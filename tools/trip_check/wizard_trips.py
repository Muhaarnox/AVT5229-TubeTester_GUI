"""A protection trip at every moment of the calibration wizard — the real
wizard, on the simulated tester, without a screen.

    py tools/trip_check/wizard_trips.py [--step-ms MS] [--way NAME ...]

An output is live on the page that measures it. The trips are spread, every
few milliseconds, over what a user does there: they open the page and it
puts its voltage on; they press "Measure"; they go back to a page measured
before; they go back to the one where the outputs are to be off; they let
the two current ranges be stitched. All of it once with the tester idle and
once with the results of a measurement from its own panel on the display:
then a trip is followed by no shut-down, and what the tripped protection has
not taken off itself stays on.

What must not come out of it:

* a voltage on the leads: none is left three seconds after the trip, and
  none is on for longer than the command takes that was on the line;
* a page that says nothing of the trip, unless it has a measurement to show
  that was over before;
* a measurement that differs from the one of the undisturbed walk.

The exit code is 1 when any of that did.
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

from headless import application                                   # noqa: E402
from PySide6.QtTest import QTest                                   # noqa: E402
from PySide6.QtWidgets import (                                    # noqa: E402
    QApplication,
    QMessageBox,
    QWizard,
)
from scan_trips import ON_THE_LINE_S                               # noqa: E402
from tripping_tester import Moment, TrippingTester                 # noqa: E402

from app.calibration_wizard import CalibrationWizard               # noqa: E402
from i18n_setup import t                                           # noqa: E402
from lm19.calibration import (                                     # noqa: E402
    CAL_READ,
    CHANNEL_IA_HIGH,
    CHANNEL_IA_LOW,
    CalibrationData,
)
from lm19.constants import SIMULATED_PORT                          # noqa: E402
from lm19.protocol import (                                        # noqa: E402
    ERR_OVERIA,
    ERR_OVERIG,
    ERR_OVERIH,
    LM19Serial,
    decode_err,
)
from lm19.simulator.device import (                                # noqa: E402
    CHANNEL_UA,
    CHANNEL_UG2,
    CHANNEL_UH,
)
from lm19.simulator.session import SimulatorSession                # noqa: E402
from lm19.simulator.timebase import virtual_timebase               # noqa: E402

# ── module local constants ──

NEXT = QWizard.WizardButton.NextButton
BACK = QWizard.WizardButton.BackButton

# channel of the wizard -> the output it drives, and the protection of that
OUTPUT_OF: Dict[str, Tuple[str, int]] = {
    "ua": (CHANNEL_UA, ERR_OVERIA),
    CHANNEL_IA_LOW: (CHANNEL_UA, ERR_OVERIA),
    CHANNEL_IA_HIGH: (CHANNEL_UA, ERR_OVERIA),
    "ig2": (CHANNEL_UG2, ERR_OVERIG),
    "uh": (CHANNEL_UH, ERR_OVERIH),
}
# ... and those that are calibrated on a load
ON_A_LOAD = (CHANNEL_IA_LOW, CHANNEL_IA_HIGH, "ig2")
LOAD_OHM, LOAD_W = 8_400.0, 25.0
# done before the wizard of a current is opened
CALIBRATED_BEFORE = ("ua", "ug2", CHANNEL_IA_LOW)

SAMPLES, INTERVAL_MS = 10, 200
COMES_TO_THE_BUTTON_S = 1.0
WATCHED_S = 3                        # after the last thing the user does
POLL_S = 1.0                         # the page looks at its output so often

DEFAULT_STEP_MS = 13.0
# The stitch lasts much longer than anything else here.
STITCH_STEPS = 2.25

# Two measurements of one point differ by the noise of the tester.
RESULT_TOLERANCE_SHARE = 0.01
RESULT_TOLERANCE = 0.02

_MEASURED = "mean"                   # of the statistics a page keeps
_STITCHED = ("dev_low_ma", "dev_high_ma")
_LABELS = ("info_label", "result_label", "status_label", "outputs_note")


class Desk:
    """The wizard of one channel, the tester it works on, and whoever sits
    in front of both."""

    def __init__(self, session: SimulatorSession, channel: str,
                 shows_results: bool) -> None:
        self.output, self._flag = OUTPUT_OF[channel]
        self._session = session
        link = LM19Serial(SIMULATED_PORT)
        link.ser = session.open_port()
        session.restart_device()
        self.tester = TrippingTester(session)
        link.ser = self.tester.wrap(session.open_port())
        self.tester.clear(shows_results)
        calibration = CalibrationData()
        for name in CALIBRATED_BEFORE:
            calibration.set_channel(name, CAL_READ, 1.0, 0.0)
        load: Dict[str, float] = {}
        if channel in ON_A_LOAD:
            session.insert_resistor(LOAD_OHM, LOAD_W)
            load = dict(resistor_ohm=LOAD_OHM, resistor_w=LOAD_W)
        else:
            session.empty_socket()
        self.wizard = CalibrationWizard(
            link, calibration, channel, cal_samples=SAMPLES,
            cal_interval_ms=INTERVAL_MS, write_guard=lambda: True, **load)
        self.wizard.show()
        QTest.qWaitForWindowActive(self.wizard)
        self._breathe()

    def _breathe(self) -> None:
        QApplication.processEvents()

    @property
    def page(self) -> object:
        return self.wizard.currentPage()

    def press(self, button: QWizard.WizardButton) -> None:
        self.wizard.button(button).click()
        self._breathe()

    def trip_in(self, seconds: float) -> None:
        self.tester.trip_from(time.monotonic() + seconds, self._flag)

    def measure(self) -> None:
        """"Measure", and what the meter shows typed in."""
        if not self.page.isComplete():
            return
        self.page.measure_btn.click()
        self._breathe()
        self.tester.catch_up()
        if self.page.meter_spin.isEnabled():
            state = self._session.state()
            # a meter on a dead output: something has to be typed
            self.page.meter_spin.setValue(abs(state.true[self.output]) or 1.0)

    def stitch(self) -> None:
        self.page.run_btn.click()
        self._breathe()

    def wait(self, seconds: int) -> None:
        """The page looks at its output by a timer of Qt, which simulated
        time does not move: it is called here."""
        for _ in range(int(seconds / POLL_S)):
            time.sleep(POLL_S)
            look = getattr(self.page, "_poll_live", None)
            if look is not None:
                look()
            self._breathe()

    def says(self) -> str:
        return " ".join(getattr(self.page, name).text() for name in _LABELS
                        if hasattr(self.page, name))

    def result(self) -> Optional[Tuple[float, ...]]:
        """What the page has measured; ``None`` when it has nothing."""
        page = self.page
        if hasattr(page, "run_btn"):
            taken = page.result()
            return taken and tuple(taken[name] for name in _STITCHED)
        taken = getattr(page, "dev_stats", None)
        return (taken[_MEASURED],) if taken else None

    def close(self) -> None:
        self.wizard.done(0)
        self.wizard.deleteLater()
        self._breathe()


# ── what the user is at when it trips ──────────────────────────────────

def opens(desk: Desk, trip: Callable[[], None]) -> None:
    trip()
    desk.press(NEXT)


def measures(desk: Desk, trip: Callable[[], None]) -> None:
    desk.press(NEXT)
    time.sleep(COMES_TO_THE_BUTTON_S)
    trip()
    desk.measure()


def goes_back(desk: Desk, trip: Callable[[], None]) -> None:
    for _ in range(2):
        desk.press(NEXT)
        desk.measure()
    trip()
    desk.press(BACK)


def goes_to_rest(desk: Desk, trip: Callable[[], None]) -> None:
    desk.press(NEXT)
    time.sleep(COMES_TO_THE_BUTTON_S)
    trip()
    desk.press(BACK)


def stitches(desk: Desk, trip: Callable[[], None]) -> None:
    for _ in range(2):
        desk.press(NEXT)
        desk.measure()
    desk.press(NEXT)
    trip()
    desk.stitch()


@dataclass(frozen=True)
class Way:
    """Something a user does, and for how long the trips go on after it."""

    name: str
    channel: str
    does: Callable[[Desk, Callable[[], None]], None]
    lasts_s: float
    steps: float = 1.0              # between two trips


WAYS = (
    Way("opens-ua", "ua", opens, 1.6),
    Way("opens-ia", CHANNEL_IA_LOW, opens, 1.6),
    Way("opens-ig2", "ig2", opens, 1.6),
    Way("opens-uh", "uh", opens, 1.6),
    Way("measures-ia", CHANNEL_IA_LOW, measures, 2.6),
    Way("measures-ua", "ua", measures, 2.6),
    Way("goes-back-ua", "ua", goes_back, 1.2),
    Way("goes-back-ia", CHANNEL_IA_LOW, goes_back, 1.2),
    Way("goes-to-rest", CHANNEL_IA_LOW, goes_to_rest, 0.5),
    Way("stitches", CHANNEL_IA_HIGH, stitches, 9.5, STITCH_STEPS),
)


@dataclass
class Walk:
    """One walk and what came of it."""

    tripped: bool
    on_s: float = 0.0               # the output, after the trip
    put_back: int = 0               # times it was put on again after it
    still_on: bool = False
    named: bool = False
    result: Optional[Tuple[float, ...]] = None
    says: str = ""


def walk(session: SimulatorSession, way: Way, shows_results: bool,
         trip_after_s: Optional[float]) -> Walk:
    """Do *way* once; the trip comes so long after the user has begun, or
    not at all."""
    desk = Desk(session, way.channel, shows_results)

    def trip() -> None:
        if trip_after_s is not None:
            desk.trip_in(trip_after_s)

    def on(moment: Moment) -> bool:
        return getattr(moment, desk.output.lower()) > 0

    try:
        way.does(desk, trip)
        desk.wait(WATCHED_S)
        trips = desk.tester.trips
        done = Walk(bool(trips), result=desk.result(), says=desk.says())
        if trips:
            after = [moment for moment in desk.tester.history
                     if moment.at_s >= trips[0]]
            done.on_s = desk.tester.seconds(on, trips[0])
            done.put_back = sum(on(now) and not on(before)
                                for before, now in zip(after, after[1:]))
            done.still_on = on(after[-1])
            done.named = all(t(key) in done.says for _short, key
                             in decode_err(OUTPUT_OF[way.channel][1]))
        return done
    finally:
        desk.close()


def differs(result: Tuple[float, ...], clean: Tuple[float, ...]) -> bool:
    return any(abs(a - b) > RESULT_TOLERANCE_SHARE * abs(b) + RESULT_TOLERANCE
               for a, b in zip(result, clean))


@dataclass
class Tally:
    """All the moments of one way."""

    name: str
    trips: int = 0
    quiet: int = 0                  # walks with nothing on to trip on
    put_back: int = 0
    measured: int = 0               # walks with a measurement to show
    longest_on_s: float = 0.0
    faults: Counter = field(default_factory=Counter)
    examples: List[str] = field(default_factory=list)

    def take(self, way: Way, done: Walk, clean: Walk, after_s: float) -> None:
        if not done.tripped:
            self.quiet += 1
            return
        self.trips += 1
        self.put_back += bool(done.put_back)
        self.measured += done.result is not None
        self.longest_on_s = max(self.longest_on_s, done.on_s)
        told = []
        if done.still_on:
            told.append("still on")
        elif done.on_s > ON_THE_LINE_S:
            told.append("on for long")
        # (the page the outputs are off on has nothing to say of it)
        if (not done.named and done.result is None
                and way.does is not goes_to_rest):
            told.append("not named")
        if done.result is not None and differs(done.result, clean.result):
            told.append("another result")
        for fault in told:
            self.faults[fault] += 1
        if told:
            self.examples.append(
                f"trip {after_s:.3f} s after: {', '.join(told)}; on "
                f"{done.on_s:.2f} s, result {done.result}, the page says "
                f"{done.says!r}")


HEADER = ("what the user does", "trips", "no trip", "put back by a command",
          "measured before it", "longest on, s", "faults")
SHOWN_EXAMPLES = 3


def row(tally: Tally) -> List[str]:
    faults = ", ".join(f"{name} {count}"
                       for name, count in tally.faults.items())
    return [tally.name, str(tally.trips), str(tally.quiet),
            str(tally.put_back), str(tally.measured),
            f"{tally.longest_on_s:.2f}", faults or "-"]


def go_through(session: SimulatorSession, way: Way, shows_results: bool,
               step_s: float) -> Tally:
    name = way.name + (", results on the display" if shows_results else "")
    clean = walk(session, way, shows_results, None)
    tally = Tally(name)
    step = step_s * way.steps
    for number in range(math.ceil(way.lasts_s / step)):
        after_s = number * step
        tally.take(way, walk(session, way, shows_results, after_s), clean, after_s)
    print("\t".join(row(tally)), flush=True)
    for example in tally.examples[:SHOWN_EXAMPLES]:
        print(f"    {example}", flush=True)
    return tally


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--step-ms", type=float, default=DEFAULT_STEP_MS,
                        help="the time between two trips")
    parser.add_argument("--way", action="append", metavar="NAME",
                        choices=[way.name for way in WAYS],
                        help="this one only (may be given several times): "
                             + ", ".join(way.name for way in WAYS))
    args = parser.parse_args(argv)
    app = application()
    said: List[str] = []
    QMessageBox.warning = staticmethod(
        lambda _parent, title, text, *_more: said.append(f"{title}: {text}"))
    tallies = []
    print("\t".join(HEADER), flush=True)
    session = SimulatorSession()
    with virtual_timebase(session):
        for shows_results in (False, True):
            for way in WAYS:
                if not args.way or way.name in args.way:
                    tallies.append(go_through(session, way, shows_results,
                                              args.step_ms / 1000.0))
    app.processEvents()
    trips = sum(tally.trips for tally in tallies)
    faults = sum(sum(tally.faults.values()) for tally in tallies)
    print(f"{trips} walks with a trip; faults: {faults}; warnings of the "
          f"wizard: {Counter(said).most_common(SHOWN_EXAMPLES)}")
    return 1 if faults or not trips else 0


if __name__ == "__main__":
    sys.exit(main())
