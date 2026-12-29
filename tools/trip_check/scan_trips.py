"""A protection trip at many moments of a scan, and what becomes of the run
— on the simulated tester, without a window.

    py tools/trip_check/scan_trips.py [--moments N] [--case NAME ...]

Each scan below is run once with nothing happening to it, and then once for
every moment and every way of answering the question a run asks after a trip.
The tester behind it does what the firmware does (``tripping_tester.py``);
simulated time runs as fast as the code does.

What must not come out of it, whatever the moment and the answer:

* a voltage on the tube while the question waits;
* a voltage sent over the error that stands, other than the command that was
  on the line when it tripped;
* a point that is not what the tube draws there: read on the anode the
  tester has gone back to, with the heater cold, with the grid elsewhere.

The exit code is 1 when any of that did. The points a trip costs are told as
well: they are its price, not a fault.
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tripping_tester import (                                      # noqa: E402
    Command,
    Moment,
    TrippingTester,
)

from lm19.calibration import CalibrationData                       # noqa: E402
from lm19.constants import SIMULATED_PORT, TOPOLOGY_TRIODE                          # noqa: E402
from lm19.protocol import ERR_OVERIA, ERR_OVERIG, LM19Serial       # noqa: E402
from lm19.scan.events import (                                     # noqa: E402
    COMM_ABORT,
    COMM_RETRY,
    ScanQuestion,
)
from lm19.scan.runner import run_scan                              # noqa: E402
from lm19.scan.settings import ScanRange, ScanSettings             # noqa: E402
from lm19.simulator.device import CHANNEL_UA, CHANNEL_UG2          # noqa: E402
from lm19.simulator.occupant import SocketOccupant                 # noqa: E402
from lm19.simulator.session import SimulatorSession                # noqa: E402
from lm19.simulator.timebase import virtual_timebase               # noqa: E402
from lm19.simulator.tube import SpecimenSpec                       # noqa: E402

# ── module local constants ──

# What the user does about the question.
RETRY = "Go on"                     # and again, with the error still there
GIVE_UP = "End the scan"
KNOB_AND_RETRY = "knob, Go on"
WAYS = (RETRY, GIVE_UP, KNOB_AND_RETRY)

# They read it, and the tester goes through its shut-down meanwhile; then
# they come back from the tester and press the button.
READS_IT_S = 5.0
COMES_BACK_S = 2.0
GIVES_UP_AFTER = 4                  # questions

# A command is sent twice, and was on its way if it was given no later than
# this after the trip.
ON_THE_LINE_S = 0.3

# The stretch of a run the trips are spread over: not its first commands,
# with nothing on yet, and not its last.
FIRST_SHARE, STRETCH_SHARE = 0.04, 0.92
DEFAULT_MOMENTS = 12

# A reading is another one's when it is off by more than this. (There is no
# noise here: what is allowed for is the step of the outputs.)
IA_TOLERANCE_SHARE = 0.05
IA_TOLERANCE_MA = 0.05

TO_THE_END = "to the end"

# The anodes of the double triode differ, and it is measured on the second
# one: the first, where the tester goes back to, reads 1 / 0.6 of it.
SECOND_ANODE = 2
UNEQUAL = SpecimenSpec("unequal anodes", anode_balance=0.6)
NOMINAL = SpecimenSpec("nominal")

NONE = ScanRange(0.0, 0.0, 1.0)
HEATER_V = 6.3
IA_MAX_MA = 180.0
IG2_MAX_MA = 36.0


@dataclass(frozen=True)
class Case:
    """A scan, and the protection that trips in it."""

    name: str
    tube: str
    specimen: SpecimenSpec
    flag: int
    settings: Dict[str, Any]


_TRIODE = dict(ua=ScanRange(50, 250, 50), ug1=ScanRange(-8, -2, 2), ug2=NONE,
               an=SECOND_ANODE, is_triode=True)
_TIED = dict(ua=ScanRange(50, 250, 50), ug1=ScanRange(-16, -10, 2), ug2=NONE,
             an=1, is_triode=False, ug2_track_ua=True, ug2_offset=0.0)
_OWN_SCREEN = dict(ua=ScanRange(50, 250, 50), ug1=ScanRange(-12, -8, 2),
                   ug2=ScanRange(150, 200, 50), an=1, is_triode=False,
                   ig2_max_ma=IG2_MAX_MA)
CASES = (
    Case(TOPOLOGY_TRIODE, "6N6P", UNEQUAL, ERR_OVERIA, _TRIODE),
    Case("screen-on-anode", "EL84", NOMINAL, ERR_OVERIA, _TIED),
    Case("own-screen", "EL84", NOMINAL, ERR_OVERIA, _OWN_SCREEN),
    Case("own-screen-ig2", "EL84", NOMINAL, ERR_OVERIG, _OWN_SCREEN),
)


@dataclass
class Run:
    """One scan and what became of it."""

    points: List[Dict[str, float]] = field(default_factory=list)
    ended: str = TO_THE_END
    lasted_s: float = 0.0
    tripped: int = 0                # the error it left, 0 for none
    questions: int = 0
    under_voltage_s: float = 0.0    # while a question waited
    over_the_error_s: float = 0.0   # a voltage on, the error standing
    sent_over_it: List[str] = field(default_factory=list)
    misread: List[str] = field(default_factory=list)


class User:
    """Reads the question, sees to the tester or does not, and answers."""

    def __init__(self, tester: TrippingTester, way: str, run: Run) -> None:
        self._tester, self._way, self._run = tester, way, run

    def __call__(self, _question: ScanQuestion) -> str:
        opened = time.monotonic()
        time.sleep(READS_IT_S)
        self._run.questions += 1
        self._run.under_voltage_s += self._tester.seconds(
            Moment.high_voltage, opened)
        if self._way == GIVE_UP or self._run.questions >= GIVES_UP_AFTER:
            return COMM_ABORT
        if self._way == KNOB_AND_RETRY:
            self._tester.turn_the_knob()
            time.sleep(COMES_BACK_S)
        return COMM_RETRY


def sent_late(commands: Sequence[Command],
              trips: Sequence[float]) -> List[str]:
    """The commands that put a voltage on over an error the sender had the
    time to learn of."""
    return [command.text for command in commands
            if command.err and command.switches_on(CHANNEL_UA, CHANNEL_UG2)
            and not any(0.0 <= command.at_s - trip <= ON_THE_LINE_S
                        for trip in trips)]


def scan(case: Case, way: str = GIVE_UP,
         trip_at_s: Optional[float] = None) -> Run:
    """The scan of *case*, tripped at a time of it or not at all."""
    done = Run()
    session = SimulatorSession()
    with virtual_timebase(session):
        session.set_noise(False)
        session.insert(case.tube, case.specimen)
        link = LM19Serial(SIMULATED_PORT)
        tester = TrippingTester(session)
        link.ser = tester.wrap(session.open_port())
        began = time.monotonic()
        if trip_at_s is not None:
            tester.trip_from(began + trip_at_s, case.flag)
        settings = ScanSettings(
            uh=HEATER_V, ih=0.0, calibration=CalibrationData(),
            ia_max_ma=IA_MAX_MA, **case.settings)

        def progress(said: Dict[str, Any]) -> None:
            if "event" not in said:
                done.points.append(said)

        try:
            run_scan(link, settings, progress=progress,
                     on_comm_error=User(tester, way, done))
        except (RuntimeError, ValueError) as exc:
            done.ended = type(exc).__name__
        done.lasted_s = time.monotonic() - began
        done.tripped = next((moment.err for moment in tester.history
                             if moment.err), 0)
        done.over_the_error_s = tester.seconds(Moment.over_the_error)
        done.sent_over_it = sent_late(tester.commands, tester.trips)
        done.misread = misread(done.points, session.device.occupant,
                               settings.an, HEATER_V)
    return done


def place(point: Dict[str, float]) -> Tuple[int, float, int]:
    """Where a point was read: the anode, the grid and the screen."""
    return (round(point["ua"]), round(point["ug1"], 1),
            round(point.get("ug2", 0.0)))


def misread(points: Sequence[Dict[str, float]], tube: SocketOccupant,
            anode: int, heater_v: float) -> List[str]:
    """The points that are not what the tube draws there, and the places
    that were read twice."""
    found = []
    read = set()
    for point in points:
        at, ia = place(point), point["ia"]
        drawn, _screen = tube.currents(
            ua=point["ua"], ug1=point["ug1"], ug2=point.get("ug2", 0.0),
            uh=heater_v, anode=anode)
        if abs(ia - drawn) > IA_TOLERANCE_SHARE * drawn + IA_TOLERANCE_MA:
            found.append(f"{at} {ia:.2f} mA, the tube draws {drawn:.2f} mA")
        if at in read:
            found.append(f"{at} read twice")
        read.add(at)
    return found


@dataclass
class Tally:
    """All the moments of one scan and one way of answering."""

    case: str
    way: str
    trips: int = 0
    quiet: int = 0                  # runs with nothing on to trip on
    questions: int = 0
    under_voltage: int = 0          # runs, and so on down to the points
    sent_over_it: int = 0
    misread: int = 0                # points
    lost: int = 0
    longest_over_the_error_s: float = 0.0
    ends: Counter = field(default_factory=Counter)
    examples: List[str] = field(default_factory=list)

    @property
    def faults(self) -> int:
        return self.under_voltage + self.sent_over_it + self.misread

    def take(self, run: Run, at_s: float, clean: Run) -> None:
        """Count a run that was to be tripped at a time of it."""
        if not run.tripped:
            self.quiet += 1
            return
        self.trips += 1
        self.questions += run.questions
        self.under_voltage += run.under_voltage_s > 0.0
        self.sent_over_it += bool(run.sent_over_it)
        self.misread += len(run.misread)
        self.lost += len(clean.points) - len(run.points)
        self.ends[run.ended] += 1
        self.longest_over_the_error_s = max(self.longest_over_the_error_s,
                                            run.over_the_error_s)
        told = []
        if run.under_voltage_s > 0.0:
            told.append(f"on for {run.under_voltage_s:.1f} s under a question")
        if run.sent_over_it:
            told.append(f"sent over the error {run.sent_over_it}")
        if run.misread:
            told.append(f"misread {run.misread[:2]}")
        if told:
            self.examples.append(f"tripped at {at_s:.1f} s: "
                                 + "; ".join(told))


HEADER = ("scan", "answer", "trips", "no trip", "questions",
          "on under a question", "sent over the error", "misread", "lost",
          "over the error, s", "ended")


def row(tally: Tally) -> List[str]:
    ends = ", ".join(f"{end} {count}" for end, count in tally.ends.items())
    return [tally.case, tally.way, str(tally.trips), str(tally.quiet),
            str(tally.questions), str(tally.under_voltage),
            str(tally.sent_over_it), str(tally.misread), str(tally.lost),
            f"{tally.longest_over_the_error_s:.2f}", ends or "-"]


def walk(case: Case, moments: int) -> List[Tally]:
    """Trip the scan at *moments* moments of it, for every answer."""
    clean = scan(case)
    print(f"{case.name}: {case.tube}, undisturbed {len(clean.points)} points "
          f"in {clean.lasted_s:.0f} s of the tester's time, misread "
          f"{clean.misread}", flush=True)
    found = []
    for way in WAYS:
        tally = Tally(case.name, way)
        for number in range(moments):
            at_s = clean.lasted_s * (FIRST_SHARE
                                     + STRETCH_SHARE * number / moments)
            tally.take(scan(case, way, at_s), at_s, clean)
        print("\t".join(row(tally)), flush=True)
        for example in tally.examples:
            print(f"    {example}", flush=True)
        found.append(tally)
    return found


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--moments", type=int, default=DEFAULT_MOMENTS,
                        help="how many moments of each scan to trip it at")
    parser.add_argument("--case", action="append", metavar="NAME",
                        choices=[case.name for case in CASES],
                        help="this scan only (may be given several times): "
                             + ", ".join(case.name for case in CASES))
    args = parser.parse_args(argv)
    print("\t".join(HEADER), flush=True)
    tallies = [tally for case in CASES
               if not args.case or case.name in args.case
               for tally in walk(case, args.moments)]
    trips = sum(tally.trips for tally in tallies)
    faults = sum(tally.faults for tally in tallies)
    print(f"{trips} scans with a trip; faults: {faults}")
    return 1 if faults or not trips else 0


if __name__ == "__main__":
    sys.exit(main())
