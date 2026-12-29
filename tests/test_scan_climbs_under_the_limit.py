"""A curve is climbed to its limit without being taken over it — also
with coarse anode steps, and when the anode range starts high.

On the simulated tester: a true triode and a pentode with its screen tied
to the anode, the two modes that climb a curve from its foot. Along such
a curve the current is a power law of the anode voltage, which a line
through two points a whole step apart reads low — and a curve of one
point has nothing to be estimated from at all. Both used to put the tube
far over its anode limit on the next step of the grid.

The cases are the ones that tell: steps of fifty volts, a range that
starts at 150 V, a specimen that draws more than its type. The whole
matrix of modes, steps and specimens is a run of its own.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Dict, List, Tuple

import pytest

from lm19.calibration import CalibrationData
from lm19.scan import runner
from lm19.scan.events import CURVE_STATUS_PA_PARTIAL
from lm19.scan.settings import ScanRange, ScanSettings
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import FAST_SETTLE_SCALE
from lm19.simulator.tube import SpecimenSpec
from tests._sim_rig import GRID_OFF_V, quick_link, warm_up

pytestmark = [pytest.mark.timeout(180)]

_MW_PER_W = 1000.0
_SUMMARY_EVENT = "scan_summary"
OVER_PCT = 20.0
UH_V = 6.3
UA_TOP = 300.0

_FAST = dict(
    ua_settle_per_volt_s=0.0, ua_settle_base_s=0.0,
    ug1_settle_per_volt_s=0.0, ug1_settle_base_s=0.0,
    ug2_settle_per_volt_s=0.0, ug2_settle_base_s=0.0, ia_samples=1)

TRIODE = "a true triode"
TIED = "a pentode, its screen tied to the anode"

# tube, catalogue anode and screen power (W), heater current, the mode
MODES: Dict[str, Tuple[str, float, float, float, Dict[str, Any]]] = {
    TRIODE: ("6N6P", 4.8, 0.0, 0.75, dict(
        ug1=ScanRange(-16.0, -1.0, 1.0), ug2=ScanRange(0.0, 0.0, 1.0),
        is_triode=True)),
    TIED: ("EL84", 12.0, 2.0, 0.76, dict(
        ug1=ScanRange(-14.0, -2.0, 2.0), ug2=ScanRange(0.0, 0.0, 1.0),
        is_triode=False, ug2_track_ua=True, ug2_offset=0.0)),
}

NOMINAL, HOT = 1.0, 1.4
# (first anode voltage, anode step)
COARSE = (50.0, 50.0)
STARTS_HIGH = (150.0, 25.0)

# (mode, specimen, anode range): steps of fifty volts on the specimen
# that draws the most, and a range that starts high on a nominal one
CASES = [(TRIODE, HOT, COARSE), (TRIODE, NOMINAL, STARTS_HIGH),
         (TIED, HOT, COARSE), (TIED, NOMINAL, STARTS_HIGH)]

# A reading may sit this far over a limit and still count as at it: the
# instrument reports whole volts and hundredths of a milliamp.
AT_THE_LIMIT = 1.005


def _pa(point: Dict) -> float:
    return point["ua"] * point["ia"] / _MW_PER_W


def _pg2(point: Dict) -> float:
    return point.get("ug2", 0.0) * point.get("ig2", 0.0) / _MW_PER_W


@dataclass
class Run:
    pa_limit: float
    pg2_limit: float
    readings: List[Dict] = field(default_factory=list)
    points: List[Dict] = field(default_factory=list)
    curves: List[Dict] = field(default_factory=list)


@lru_cache(maxsize=None)
def scan(mode: str, gm: float, anodes: Tuple[float, float]) -> Run:
    tube, pa_w, pg2_w, ih, how = MODES[mode]
    session = SimulatorSession()
    session.configure(virtual_clock=True, settle_scale=FAST_SETTLE_SCALE)
    session.set_noise(False)
    session.insert(tube, SpecimenSpec("specimen", gm_scale=gm))
    link = quick_link(session)
    warm_up(session, UH_V)
    run = Run(pa_limit=pa_w * (1.0 + OVER_PCT / 100.0),
              pg2_limit=pg2_w * (1.0 + OVER_PCT / 100.0))
    real_read = runner._read_measurement_point

    def read(*args: Any, **more: Any) -> Any:
        point = real_read(*args, **more)
        if point is not None:
            run.readings.append(dict(point))
        return point

    def note(event: Any) -> None:
        if isinstance(event, dict) and event.get("event") == _SUMMARY_EVENT:
            run.curves = list(event["curves"])

    runner._read_measurement_point = read
    try:
        settings = ScanSettings(
            ua=ScanRange(anodes[0], UA_TOP, anodes[1]), uh=UH_V, ih=ih,
            calibration=CalibrationData(), pa_max_w=pa_w,
            pa_over_pct=OVER_PCT, pig2_max_w=pg2_w, pig2_over_pct=OVER_PCT,
            **_FAST, **how)
        run.points = runner.run_scan(link, settings, progress=note)
    finally:
        runner._read_measurement_point = real_read
    return run


@pytest.mark.parametrize("mode, gm, anodes", CASES)
class TestNoReadingIsOverALimit:

    def test_the_anode(self, mode: str, gm: float,
                       anodes: Tuple[float, float]) -> None:
        """A steep triode that stands just under its limit at the foot of a
        curve (6N6P at 150 V: 10 mA/V, 1.9 kOhm) too: the first sub-step of
        its walk, taken before any rise is known, carried it over."""
        run = scan(mode, gm, anodes)
        worst = max(_pa(p) for p in run.readings)
        assert worst <= AT_THE_LIMIT * run.pa_limit, worst / run.pa_limit
        # none of them stays among the points of the scan
        assert max(_pa(p) for p in run.points) <= AT_THE_LIMIT * run.pa_limit
        # the limit did cut the scan: it is not simply below it
        assert worst >= 0.85 * run.pa_limit

    def test_the_screen(self, mode: str, gm: float,
                        anodes: Tuple[float, float]) -> None:
        run = scan(mode, gm, anodes)
        worst = max(_pg2(p) for p in run.readings)
        assert run.pg2_limit <= 0 or worst <= AT_THE_LIMIT * run.pg2_limit

    def test_the_curves_the_limit_cuts_end_close_under_it(
            self, mode: str, gm: float,
            anodes: Tuple[float, float]) -> None:
        """Not cut early for safety's sake: a curve stopped by the anode
        limit is brought up to it."""
        run = scan(mode, gm, anodes)
        cut = [c["ug1"] for c in run.curves
               if c["status"] == CURVE_STATUS_PA_PARTIAL]
        assert len(cut) >= 3, [c["status"] for c in run.curves]
        for grid in cut:
            top = max(_pa(p) for p in run.points
                      if abs(p["ug1"] - grid) < GRID_OFF_V)
            assert 0.8 * run.pa_limit <= top <= AT_THE_LIMIT * run.pa_limit, (
                grid, top / run.pa_limit)


class TestTheScanIsStillAScan:

    @pytest.mark.parametrize("mode, gm, anodes", CASES)
    def test_it_measures_the_tube(self, mode: str, gm: float,
                                  anodes: Tuple[float, float]) -> None:
        run = scan(mode, gm, anodes)
        assert len(run.points) >= 25
        # Not many times more readings than points kept. The most go
        # into the stretches where a curve is still cut off: there the
        # anode goes ten volts at a time whatever the step of the grid.
        assert len(run.readings) <= 3.0 * len(run.points)
