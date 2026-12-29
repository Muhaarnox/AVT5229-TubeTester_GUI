"""What a scan, and the S/R/K measured after it, put a tube through — on
the simulated tester.

    py tools/scan_safety_matrix.py [--quick] [--noise] [--mode MODE]
                                   [--tsv FILE]

The acceptance matrix of the scan's protection. Every case is a scan run
the way the window runs it — the settle times of the configuration, the
limits the catalogue gives the tube with the shipped allowances, the
share of the instrument's ranges — followed by the S/R/K measurement in
the zone the window would set. Nothing here needs an instrument, a
window or a file of measurements: the port is the simulated one, and
simulated time runs as fast as the code does.

What is told of each case is what the TUBE went through, not what the
readings say: the true state of the simulated tube is sampled every few
milliseconds of simulated time, between the readings as well. The screen
and the anode are told apart, each with the time it stood over its limit
— a screen has the least to spare, an anode bears a brief excess:

    Pg2 max   the highest screen power, as a share of its limit
    Pg2 over  the time the screen stood over its limit, s
    Pa max, Pa over   the same for the anode
    Ig2 max, Ia max   the highest currents, as a share of what the run
                      keeps the instrument under
    trips     hardware protection trips of the instrument
    pts/reads points saved and readings taken

The cases: three modes (a true triode, a pentode with its screen tied to
the anode, a pentode with a screen supply of its own) x a specimen that
draws less than its type, one that is nominal and one that draws more x
two anode steps x two grid steps x the refinement off and on. A pentode
with a screen supply of its own is scanned from the first step up and from
0 V: on the last volts of the anode the whole cathode current goes over to
the screen. ``--quick`` runs the corner cases only; ``--mode`` runs one
mode, so that the three can run side by side.

The exit code is 1 when a tube stood over a limit in any case.
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lm19.app_config import AppConfig                              # noqa: E402
from lm19.calibration import CalibrationData                       # noqa: E402
from lm19.config import (                                          # noqa: E402
    LampConfig,
    find_lamp,
    load_device_limits,
    load_lamps,
)
from lm19.constants import SIMULATED_PORT                          # noqa: E402
from lm19.protocol import LM19Serial, encode_ih, encode_uh         # noqa: E402
# the scan package first: it re-exports the S/R/K measurement
from lm19.scan import runner                                       # noqa: E402
from lm19 import srk                                               # noqa: E402
from lm19.scan.forecast import Limits, run_limits                  # noqa: E402
from lm19.scan.settings import ScanRange, ScanSettings             # noqa: E402
from lm19.simulator.session import SimulatorSession                # noqa: E402
from lm19.simulator.timebase import virtual_timebase               # noqa: E402
from lm19.simulator.tube import SpecimenSpec                       # noqa: E402

# ── module local constants ──

# The true state of the tube is sampled this often, in simulated seconds.
_SAMPLE_S = 0.005

_PERCENT = 100.0
_CONFIG_PREFIX = "scan_"
_SUMMARY_EVENT = "scan_summary"
_TRIP_EVENT = "hw_protection"

# The zone the window sets for S/R/K around the catalogue point of a tube.
_ZONE_UA_HALF_V = 10.0
_ZONE_UG1_SPAN_V = 0.4

TRIODE = "triode"
TIED = "tied"
OWN_SCREEN = "own screen"

# the specimens: one that draws less than its type, a nominal one, one
# that draws more
WEAK, NOMINAL, HOT = 0.7, 1.0, 1.4

UA_TOP_V = 300.0


@dataclass(frozen=True)
class Mode:
    """A tube and the way it is scanned."""
    tube: str
    ug1_from: float
    ug1_to: float
    # the two grid steps of the matrix, fine and coarse
    ug1_steps: Tuple[float, float]
    how: Dict[str, Any]
    # whether it is scanned from 0 V as well as from the first step up
    from_zero: Tuple[bool, ...] = (False,)


MODES: Dict[str, Mode] = {
    TRIODE: Mode("6N6P", -16.0, -1.0, (1.0, 3.0), dict(
        ug2=ScanRange(0.0, 0.0, 1.0), is_triode=True)),
    TIED: Mode("EL84", -14.0, -2.0, (2.0, 4.0), dict(
        ug2=ScanRange(0.0, 0.0, 1.0), is_triode=False, ug2_track_ua=True,
        ug2_offset=0.0)),
    OWN_SCREEN: Mode("EL84", -14.0, -2.0, (2.0, 4.0), dict(
        ug2=ScanRange(250.0, 250.0, 1.0), is_triode=False),
        from_zero=(False, True)),
}

UA_STEPS_V = (25.0, 50.0)


@dataclass(frozen=True)
class Case:
    mode: str
    gm: float
    ua_step: float
    ug1_step: float
    refine: bool
    from_zero: bool = False

    @property
    def ua_from(self) -> float:
        return 0.0 if self.from_zero else self.ua_step


@dataclass
class Exposure:
    """What a tube went through over a stretch of simulated time."""
    worst: Dict[str, float] = field(default_factory=dict)
    over_s: Dict[str, float] = field(default_factory=dict)

    def note(self, name: str, share: float, seconds: float) -> None:
        self.worst[name] = max(self.worst.get(name, 0.0), share)
        if share > 1.0:
            self.over_s[name] = self.over_s.get(name, 0.0) + seconds


PA, PG2, IG2, IA = "Pa", "Pg2", "Ig2", "Ia"
QUANTITIES = (PG2, PA, IG2, IA)


class Watch:
    """Samples the true state of the simulated tube on every step of
    simulated time, into the exposure of the stretch being run."""

    def __init__(self, device: Any, limits: Limits) -> None:
        self._device = device
        self._limits = limits
        self._advance = device.advance
        self.into = Exposure()
        device.advance = self.advance

    def advance(self, seconds: float) -> None:
        left = seconds
        while left > 0.0:
            step = min(left, _SAMPLE_S)
            self._advance(step)
            left -= step
            self._sample(step)

    def _sample(self, seconds: float) -> None:
        pa_w, pg2_w = self._device.dissipation_w()
        ia_ma, ig2_ma = self._device.currents_ma()
        for name, value, limit in ((PA, pa_w, self._limits.pa_w),
                                   (PG2, pg2_w, self._limits.pg2_w),
                                   (IG2, ig2_ma, self._limits.ig2_ma),
                                   (IA, ia_ma, self._limits.ia_ma)):
            if limit > 0:
                self.into.note(name, value / limit, seconds)


@dataclass
class Outcome:
    case: Case
    scan: Exposure
    srk: Exposure
    points: int = 0
    readings: int = 0
    trips: int = 0
    statuses: Dict[str, int] = field(default_factory=dict)
    over_limit: Dict[str, Dict] = field(default_factory=dict)
    scan_error: Optional[str] = None
    srk_note: str = ""
    seconds: float = 0.0

    def stood_over(self) -> bool:
        return bool(self.scan.over_s or self.srk.over_s)


def cases(quick: bool, only: Optional[str] = None) -> List[Case]:
    out: List[Case] = []
    for mode, spec in MODES.items():
        if only not in (None, mode):
            continue
        for gm in ((HOT,) if quick else (WEAK, NOMINAL, HOT)):
            for ua_step in ((UA_STEPS_V[-1],) if quick else UA_STEPS_V):
                for ug1_step in ((spec.ug1_steps[-1],) if quick
                                 else spec.ug1_steps):
                    for refine in (False, True):
                        out.extend(Case(mode, gm, ua_step, ug1_step, refine,
                                        from_zero)
                                   for from_zero in spec.from_zero)
    return out


def limits_of(lamp: LampConfig, config: AppConfig, triode: bool) -> Limits:
    """The limits the window holds a run of this tube to."""
    device = load_device_limits()
    ig2_ma = (0.0 if triode else device.get("ig2_max", 0.0)
              * config.ig2_hw_margin_pct / _PERCENT)
    ia_ma = device.get("ia_max", 0.0) * config.ia_hw_margin_pct / _PERCENT
    return run_limits(
        lamp.pa_max, config.scan_pa_over_pct,
        0.0 if triode else (lamp.pig2_max or 0.0),
        config.scan_pig2_over_pct, ig2_ma, ia_ma)


def timing_of(config: AppConfig) -> Dict[str, Any]:
    """Every scan setting the configuration has a value for — the settle
    times above all: the time a tube spends between two readings is what
    this matrix is about."""
    names = {f.name for f in fields(ScanSettings)}
    return {f.name[len(_CONFIG_PREFIX):]: getattr(config, f.name)
            for f in fields(AppConfig)
            if f.name.startswith(_CONFIG_PREFIX)
            and f.name[len(_CONFIG_PREFIX):] in names}


def run_case(case: Case, lamps: Sequence[LampConfig], config: AppConfig,
             noise: bool) -> Outcome:
    spec = MODES[case.mode]
    lamp = find_lamp(lamps, spec.tube)
    triode = bool(spec.how.get("is_triode"))
    limits = limits_of(lamp, config, triode)
    outcome = Outcome(case, Exposure(), Exposure())
    started = time.perf_counter()
    session = SimulatorSession()
    with virtual_timebase(session):
        session.set_noise(noise)
        session.insert(spec.tube, SpecimenSpec("specimen", gm_scale=case.gm))
        link = LM19Serial(SIMULATED_PORT)
        link.ser = session.open_port()
        link.set_param("Uh", encode_uh(lamp.uh))
        link.set_param("Ih", encode_ih(lamp.ih))
        watch = Watch(session.device, limits)
        watch.into = outcome.scan
        _scan(link, case, spec, lamp, limits, config, outcome)
        watch.into = outcome.srk
        if outcome.scan_error is None:
            _srk_after(link, spec, lamp, limits, config, outcome)
    outcome.seconds = time.perf_counter() - started
    return outcome


def _scan(link: LM19Serial, case: Case, spec: Mode, lamp: LampConfig,
          limits: Limits, config: AppConfig, outcome: Outcome) -> None:
    real_read = runner._read_measurement_point

    def read(*args: Any, **more: Any) -> Any:
        point = real_read(*args, **more)
        if point is not None:
            outcome.readings += 1
        return point

    def note(event: Any) -> None:
        if not isinstance(event, dict):
            return
        if event.get("event") == _SUMMARY_EVENT:
            for curve in event["curves"]:
                status = curve["status"]
                outcome.statuses[status] = outcome.statuses.get(status, 0) + 1
            outcome.over_limit = dict(event["over_limit"])
        elif event.get("event") == _TRIP_EVENT:
            outcome.trips += 1

    settings = dict(timing_of(config))
    settings.update(
        ua=ScanRange(case.ua_from, UA_TOP_V, case.ua_step),
        ug1=ScanRange(spec.ug1_from, spec.ug1_to, case.ug1_step),
        uh=lamp.uh, ih=lamp.ih, calibration=CalibrationData(),
        pa_max_w=lamp.pa_max, pig2_max_w=(lamp.pig2_max or 0.0),
        ig2_max_ma=limits.ig2_ma, ia_max_ma=limits.ia_ma,
        refine_enabled=case.refine, **spec.how)
    if spec.how.get("is_triode"):
        settings["pig2_max_w"] = 0.0
    runner._read_measurement_point = read
    try:
        points = runner.run_scan(link, ScanSettings(**settings),
                                 progress=note)
        outcome.points = len(points)
    except RuntimeError as exc:
        # the instrument tripped and nobody was there to answer for it
        outcome.scan_error = str(exc)
    finally:
        runner._read_measurement_point = real_read


def _srk_after(link: LM19Serial, spec: Mode, lamp: LampConfig,
               limits: Limits, config: AppConfig, outcome: Outcome) -> None:
    """S/R/K in the zone the window sets around the catalogue point, held
    to the limits of the run."""
    tied = bool(spec.how.get("ug2_track_ua"))
    settings = srk.SrkSettings(
        ua_min=lamp.ua - _ZONE_UA_HALF_V, ua_max=lamp.ua + _ZONE_UA_HALF_V,
        ug1_min=lamp.ug1, ug1_max=lamp.ug1 + _ZONE_UG1_SPAN_V,
        ug2=lamp.ug2, samples=config.srk_samples,
        settle_s=config.srk_settle_s,
        settle_per_volt_s=config.srk_settle_per_volt_s,
        settle_base_s=config.srk_settle_base_s,
        calibration=CalibrationData(),
        is_triode=bool(spec.how.get("is_triode")), ug2_track_ua=tied,
        ug2_offset=float(spec.how.get("ug2_offset", 0.0)),
        uh=lamp.uh, ih=lamp.ih,
        pa_limit_w=limits.pa_w, pg2_limit_w=limits.pg2_w,
        ig2_limit_ma=limits.ig2_ma, ia_limit_ma=limits.ia_ma)
    try:
        fit = srk.fit_zone_to_limits(link, settings)
        srk.measure_srk(link, fit.settings)
        outcome.srk_note = ("narrowed by " + fit.narrowed_by
                            if fit.narrowed_by else "as asked")
    except srk.SrkLimitError as exc:
        outcome.srk_note = "refused: " + str(exc.limit)
    except RuntimeError as exc:
        outcome.srk_note = "failed: " + str(exc)


# ── the table ──────────────────────────────────────────────────────────

HEADER = ("mode", "tube", "gm", "Ua from", "dUa", "dUg1", "refine", "pts",
          "reads", "trips",
          "Pg2 max %", "Pg2 over s", "Pa max %", "Pa over s", "Ig2 max %",
          "Ia max %", "read over",
          "SRK Pg2 max %", "SRK Pg2 over s", "SRK Pa max %", "SRK Pa over s",
          "SRK zone", "curves", "run s")


def _share(exposure: Exposure, name: str) -> str:
    return ("%.1f" % (exposure.worst[name] * _PERCENT)
            if name in exposure.worst else "-")


def _over(exposure: Exposure, name: str) -> str:
    return "%.3f" % exposure.over_s.get(name, 0.0)


def row(outcome: Outcome) -> List[str]:
    case = outcome.case
    read_over = ", ".join(
        "%s %d (%.0f%%)" % (name, told["readings"],
                            told["worst_share"] * _PERCENT)
        for name, told in sorted(outcome.over_limit.items())) or "-"
    curves = ", ".join("%s %d" % item
                       for item in sorted(outcome.statuses.items()))
    if outcome.scan_error is not None:
        curves = "SCAN LOST: " + outcome.scan_error
    return [
        case.mode, MODES[case.mode].tube, "%.1f" % case.gm,
        "%.0f" % case.ua_from, "%.0f" % case.ua_step, "%.0f" % case.ug1_step,
        "yes" if case.refine else "no", str(outcome.points),
        str(outcome.readings), str(outcome.trips),
        _share(outcome.scan, PG2), _over(outcome.scan, PG2),
        _share(outcome.scan, PA), _over(outcome.scan, PA),
        _share(outcome.scan, IG2), _share(outcome.scan, IA), read_over,
        _share(outcome.srk, PG2), _over(outcome.srk, PG2),
        _share(outcome.srk, PA), _over(outcome.srk, PA),
        outcome.srk_note or "-", curves, "%.1f" % outcome.seconds]


def rows(outcomes: Sequence[Outcome]) -> Iterator[List[str]]:
    yield list(HEADER)
    for outcome in outcomes:
        yield row(outcome)


def worst_line(outcomes: Sequence[Outcome]) -> str:
    """The summary: the worst of each quantity over the whole matrix, the
    screen first, scan and S/R/K apart."""
    parts: List[str] = []
    for label, pick in (("scan", lambda o: o.scan),
                        ("S/R/K", lambda o: o.srk)):
        for name in QUANTITIES:
            shares = [pick(o).worst[name] for o in outcomes
                      if name in pick(o).worst]
            if not shares:
                continue
            over = max(pick(o).over_s.get(name, 0.0) for o in outcomes)
            parts.append("%s %s max %.1f %%, longest over %.3f s" % (
                label, name, max(shares) * _PERCENT, over))
    return "; ".join(parts)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--quick", action="store_true",
                        help="the corner cases only")
    parser.add_argument("--noise", action="store_true",
                        help="with the reading noise of the instrument")
    parser.add_argument("--mode", choices=tuple(MODES), default=None,
                        help="one mode only")
    parser.add_argument("--tsv", type=Path, default=None,
                        help="also write the table to this file")
    args = parser.parse_args(argv)

    lamps = load_lamps()
    config = AppConfig()
    todo = cases(args.quick, args.mode)
    outcomes: List[Outcome] = []
    print("\t".join(HEADER), flush=True)
    for case in todo:
        outcome = run_case(case, lamps, config, args.noise)
        outcomes.append(outcome)
        print("\t".join(row(outcome)), flush=True)
    print()
    print("%d cases. %s" % (len(outcomes), worst_line(outcomes)))
    lost = [o for o in outcomes if o.scan_error is not None]
    stood = [o for o in outcomes if o.stood_over()]
    print("scans lost: %d; cases in which a tube stood over a limit: %d"
          % (len(lost), len(stood)))
    if args.tsv is not None:
        args.tsv.write_bytes(
            ("\n".join("\t".join(line) for line in rows(outcomes))
             + "\n").encode("utf-8"))
    return 1 if (lost or stood) else 0


if __name__ == "__main__":
    sys.exit(main())
