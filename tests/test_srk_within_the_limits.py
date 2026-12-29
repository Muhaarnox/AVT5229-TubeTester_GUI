"""S/R/K is measured under the limits of the run, in as much of its zone
as they leave.

The corners of a zone are operating points nothing has read: a catalogue
point with a margin around it. On the simulated tester the zone is walked
first and narrowed to what the limits allow — its upper anode voltage
first, its upper grid bias when that is not enough — and the tube is never
put over a limit, in a reading or between two. The limits here are set
from what the simulated tube itself dissipates at the corners, so that
each case lands the limit where it means to.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from itertools import count
from typing import Any, Callable, Dict, List, Optional, Tuple

import pytest

from lm19.calibration import CalibrationData
from lm19.config import load_lamps
from lm19.protocol import LM19Serial, decode_snapshot, encode_ug1
# the scan package first: it re-exports the S/R/K measurement
from lm19 import srk
from lm19.scan.forecast import (
    CROSSES_IA,
    CROSSES_PA,
    CROSSES_PG2,
)
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import FAST_SETTLE_SCALE
from lm19.simulator.tube import SpecimenSpec, VirtualTube
from lm19.srk import (
    SRK_MIN_UA_SPAN_V,
    SrkLimitError,
    SrkSettings,
    ZoneFit,
    fit_zone_to_limits,
    measure_srk,
)
from tests._sim_rig import quick_link, warm_up
from tests.scan_test_helpers import _tester_with

pytestmark = [pytest.mark.timeout(120)]

_MW_PER_W = 1000.0
UH_V = 6.3
IH_A = 0.76
TUBE = "EL84"
SCREEN_V = 250.0

# the zone: tall enough in anode voltage for a limit to cut it part-way
UA_MIN, UA_MAX = 200.0, 300.0
UG1_MIN, UG1_MAX = -8.3, -6.3

PENTODE = dict(is_triode=False, ug2_track_ua=False)
TIED = dict(is_triode=False, ug2_track_ua=True, ug2_offset=0.0)

# A reading may sit this far over a limit and still count as at it; the
# true state between two readings this far over the readings.
AT_THE_LIMIT = 1.005
READING_SLACK = 1.03

# the grid at its rest bias, as the tester takes it
SHUT = encode_ug1(-24.0)


@lru_cache(maxsize=None)
def _tube(gm: float, name: str = TUBE) -> VirtualTube:
    return VirtualTube(name, SpecimenSpec("specimen", gm_scale=gm),
                       lamps=load_lamps())


def power_at(ug1: float, ua: float, tied: bool = False,
             gm: float = 1.0) -> Tuple[float, float]:
    """(Pa, Pg2) in W the simulated tube dissipates at a point."""
    ug2 = ua if tied else SCREEN_V
    ia, ig2 = _tube(gm).currents(ua=ua, ug1=ug1, ug2=ug2, uh=UH_V)
    return ua * ia / _MW_PER_W, ug2 * ig2 / _MW_PER_W


@dataclass
class Bench:
    link: LM19Serial
    # true (Pa, Pg2) of the tube after every step of simulated time
    true: List[Tuple[float, float]] = field(default_factory=list)
    # every setpoint commanded, in order, as the tester takes it
    commands: List[Tuple[str, int]] = field(default_factory=list)

    def worst(self) -> Tuple[float, float]:
        return (max(pa for pa, _ in self.true),
                max(pg2 for _, pg2 in self.true))


def bench(gm: float = 1.0, name: str = TUBE) -> Bench:
    session = SimulatorSession()
    session.configure(virtual_clock=True, settle_scale=FAST_SETTLE_SCALE)
    session.set_noise(False)
    session.insert(name, SpecimenSpec("specimen", gm_scale=gm))
    link = quick_link(session)
    warm_up(session, UH_V)
    out = Bench(link)
    device = session.device
    assert device is not None
    advance = device.advance

    def advance_and_note(seconds: float) -> None:
        advance(seconds)
        out.true.append(device.dissipation_w())

    device.advance = advance_and_note      # type: ignore[method-assign]
    send = link.set_param

    def send_and_note(name: str, value: int, **more: Any) -> None:
        out.commands.append((name, value))
        send(name, value, **more)

    link.set_param = send_and_note         # type: ignore[method-assign]
    return out


def _note_the_readings(rig: Bench, what: Callable[[], Any]) -> List[Any]:
    """*what* is so at every reading of the tube, as they are taken."""
    noted: List[Any] = []
    read = rig.link.get_snapshot

    def read_and_note() -> Any:
        noted.append(what())
        return read()

    rig.link.get_snapshot = read_and_note       # type: ignore[method-assign]
    return noted


def settings(**more: Any) -> SrkSettings:
    base: Dict[str, Any] = dict(
        ua_min=UA_MIN, ua_max=UA_MAX, ug1_min=UG1_MIN, ug1_max=UG1_MAX,
        ug2=SCREEN_V, samples=1, settle_s=0.0, settle_per_volt_s=0.0,
        settle_base_s=0.0, calibration=CalibrationData(), **PENTODE)
    base.update(more)
    return SrkSettings(**base)


@dataclass
class Run:
    fit: Optional[ZoneFit]
    points: List[Dict]
    srk: Tuple[Optional[float], Optional[float], Optional[float]]
    worst_pa: float
    worst_pg2: float
    error: Optional[SrkLimitError] = None


@lru_cache(maxsize=None)
def run(gm: float = 1.0, pa_w: float = 0.0, pg2_w: float = 0.0,
        tied: bool = False, fitted: bool = True) -> Run:
    """Fit the zone and measure S/R/K in it, on a tube fresh in the
    socket; with ``fitted`` off the corners are measured as asked."""
    rig = bench(gm)
    asked = settings(pa_limit_w=pa_w, pg2_limit_w=pg2_w,
                     **(TIED if tied else PENTODE))
    fit: Optional[ZoneFit] = None
    points: List[Dict] = []
    values: Tuple[Optional[float], ...] = (None, None, None)
    error: Optional[SrkLimitError] = None
    try:
        if fitted:
            fit = fit_zone_to_limits(rig.link, asked)
        s, r, k, points, _ = measure_srk(
            rig.link, fit.settings if fit is not None else asked)
        values = (s, r, k)
    except SrkLimitError as exc:
        error = exc
    pa, pg2 = rig.worst()
    return Run(fit, points, values, pa, pg2, error)   # type: ignore[arg-type]


# the anode power of the nominal tube at the four corners of the zone
FOOT_COOL = power_at(UG1_MIN, UA_MIN)[0]
FOOT_HOT = power_at(UG1_MAX, UA_MIN)[0]
TOP_HOT = power_at(UG1_MAX, UA_MAX)[0]
# the screen power where a screen on its own supply takes the most
SCREEN_HOT = power_at(UG1_MAX, UA_MIN)[1]
SCREEN_COOL = power_at(UG1_MIN, UA_MIN)[1]


class TestTheCornersOfTheZone:
    """What the cases below rest on: the corners differ enough for a
    limit to be put between them."""

    def test_they_differ_as_the_cases_need(self) -> None:
        assert FOOT_COOL < 0.8 * FOOT_HOT
        assert FOOT_HOT < 0.8 * TOP_HOT
        assert SCREEN_COOL < 0.9 * SCREEN_HOT


class TestAZoneThatFits:

    LIMIT = 1.25 * TOP_HOT

    def test_is_measured_as_asked(self) -> None:
        out = run(pa_w=self.LIMIT)
        assert out.error is None and out.fit is not None
        assert out.fit.narrowed_by is None
        assert out.fit.zone() == {"ua_min": UA_MIN, "ua_max": UA_MAX,
                                  "ug1_min": UG1_MIN, "ug1_max": UG1_MAX}
        assert len(out.points) == 4 and None not in out.srk

    def test_one_wild_reading_does_not_cut_it(self) -> None:
        """Three times the current, over the limit: at 15 of the 35 readings of
        the way it left a sound tube a part of its zone, or none."""
        def walked(wild_at: int) -> Tuple[ZoneFit, int]:
            rig, turn = bench(), count(1)
            rig.link.ser._device.faults.next_ia_factor = lambda: 3.0 if next(turn) == wild_at else 1.0
            return fit_zone_to_limits(rig.link, settings(pa_limit_w=self.LIMIT)), next(turn) - 1

        _fit, readings = walked(0)
        assert readings > 10
        assert {at: fit.zone() for at in range(1, readings + 1, 3)
                if (fit := walked(at)[0]).narrowed_by is not None} == {}

    def test_with_no_limit_set_nothing_is_walked(self) -> None:
        rig = bench()
        before = len(rig.true)
        fit = fit_zone_to_limits(rig.link, settings())
        assert fit.narrowed_by is None and not fit.interrupted
        # not one exchange with the instrument
        assert len(rig.true) == before

    @pytest.mark.parametrize("tied", [False, True])
    def test_no_place_on_the_way_is_read_twice(self, tied: bool) -> None:
        """Every walk goes on from the last reading of the one before it."""
        rig = bench()
        read_after = _note_the_readings(rig, lambda: len(rig.commands))
        fit = fit_zone_to_limits(rig.link, settings(
            pa_limit_w=100.0, pg2_limit_w=100.0, **(TIED if tied else PENTODE)))
        assert fit.narrowed_by is None and len(read_after) > 4
        assert len(set(read_after)) == len(read_after), read_after


class TestAZoneCutByTheAnodeLimitPartWayUp:
    """The limit lies between the foot and the top of the hot side: the
    upper grid bias can be had, the upper anode voltage cannot."""

    LIMIT = (FOOT_HOT + TOP_HOT) / 2.0

    def test_its_upper_anode_voltage_comes_down_and_nothing_else(
            self) -> None:
        out = run(pa_w=self.LIMIT)
        assert out.error is None and out.fit is not None
        zone = out.fit.zone()
        assert out.fit.narrowed_by == CROSSES_PA
        assert UA_MIN + SRK_MIN_UA_SPAN_V <= zone["ua_max"] < UA_MAX
        assert zone["ug1_max"] == UG1_MAX
        assert zone["ua_min"] == UA_MIN and zone["ug1_min"] == UG1_MIN

    def test_it_comes_down_to_just_under_the_limit(self) -> None:
        out = run(pa_w=self.LIMIT)
        top = power_at(UG1_MAX, out.fit.zone()["ua_max"])[0]
        assert 0.85 * self.LIMIT <= top <= self.LIMIT

    def test_the_tube_is_never_put_over_the_limit(self) -> None:
        out = run(pa_w=self.LIMIT)
        assert out.worst_pa <= AT_THE_LIMIT * READING_SLACK * self.LIMIT
        assert max(p["ua"] * p["ia"] / _MW_PER_W
                   for p in out.points) <= AT_THE_LIMIT * self.LIMIT

    def test_s_r_k_are_measured_in_what_is_left(self) -> None:
        out = run(pa_w=self.LIMIT)
        assert len(out.points) == 4 and None not in out.srk
        assert max(p["ua"] for p in out.points) == pytest.approx(
            out.fit.zone()["ua_max"], abs=2.0)

    def test_measured_as_asked_the_same_zone_goes_over_the_limit(
            self) -> None:
        """The control: without the fitting the far corner is read over
        the limit — and that reading ends the measurement."""
        out = run(pa_w=self.LIMIT, fitted=False)
        assert out.error is not None and out.error.limit == CROSSES_PA
        assert out.worst_pa > 1.1 * self.LIMIT
        assert out.error.ua == pytest.approx(UA_MAX, abs=2.0)


class TestAZoneWhoseUpperGridBiasCannotBeHad:
    """The limit lies below the foot of the hot side: the grid cannot be
    opened to the upper bias even at the lowest anode voltage."""

    LIMIT = (FOOT_COOL + FOOT_HOT) / 2.0

    def test_its_upper_grid_bias_comes_down(self) -> None:
        out = run(pa_w=self.LIMIT)
        assert out.error is None and out.fit is not None
        zone = out.fit.zone()
        assert out.fit.narrowed_by == CROSSES_PA
        assert UG1_MIN < zone["ug1_max"] < UG1_MAX
        assert zone["ua_min"] == UA_MIN and zone["ug1_min"] == UG1_MIN

    def test_and_room_is_left_above_the_lowest_anode_voltage(self) -> None:
        out = run(pa_w=self.LIMIT)
        zone = out.fit.zone()
        assert zone["ua_max"] - UA_MIN >= SRK_MIN_UA_SPAN_V
        hottest = power_at(zone["ug1_max"], zone["ua_max"])[0]
        assert hottest <= self.LIMIT

    def test_the_tube_is_never_put_over_the_limit(self) -> None:
        out = run(pa_w=self.LIMIT)
        assert out.worst_pa <= AT_THE_LIMIT * READING_SLACK * self.LIMIT
        assert len(out.points) == 4 and None not in out.srk


class TestAZoneWithNoRoomAboveItsFoot:
    """A screen tied to the anode: the anode power climbs steeply with
    the anode voltage, so the grid bias the limit allows at the foot of
    the zone leaves only a volt or two above it — too little to read R
    from. The upper grid bias is brought down until there is room."""

    FOOT_COOL_TIED = power_at(UG1_MIN, UA_MIN, tied=True)[0]
    FOOT_HOT_TIED = power_at(UG1_MAX, UA_MIN, tied=True)[0]
    LIMIT = (FOOT_COOL_TIED + FOOT_HOT_TIED) / 2.0

    def test_the_grid_bias_the_limit_allows_at_the_foot_leaves_no_room(
            self) -> None:
        """What the case rests on: at the grid bias where the foot of the
        zone stands at the aim of a walk, the limit is reached less than
        the least span above it."""
        low, high = UG1_MIN, UG1_MAX
        for _ in range(40):
            middle = (low + high) / 2.0
            if power_at(middle, UA_MIN, tied=True)[0] < 0.95 * self.LIMIT:
                low = middle
            else:
                high = middle
        over = power_at(low, UA_MIN + SRK_MIN_UA_SPAN_V, tied=True)[0]
        assert over > self.LIMIT

    def test_the_upper_grid_bias_comes_down_until_there_is(self) -> None:
        out = run(pa_w=self.LIMIT, tied=True)
        assert out.error is None and out.fit is not None
        zone = out.fit.zone()
        assert zone["ua_max"] - UA_MIN >= SRK_MIN_UA_SPAN_V
        assert UG1_MIN < zone["ug1_max"] < UG1_MAX
        # further down than the limit alone would have brought it
        at_the_aim = power_at(zone["ug1_max"], UA_MIN, tied=True)[0]
        assert at_the_aim < 0.9 * self.LIMIT

    def test_and_s_r_k_are_measured_under_the_limit(self) -> None:
        out = run(pa_w=self.LIMIT, tied=True)
        assert len(out.points) == 4 and None not in out.srk
        assert out.worst_pa <= AT_THE_LIMIT * READING_SLACK * self.LIMIT

    def test_the_screen_stands_at_its_anode_in_every_reading(self) -> None:
        """... at the foot of the zone too, where the two come back to with the
        grid half-way down."""
        rig = bench()

        def told() -> Tuple[int, int]:
            last = dict(rig.commands)           # (the last command of each)
            return last["Ua"], last["Ug2"]

        stood = _note_the_readings(rig, told)
        fit_zone_to_limits(rig.link, settings(pa_limit_w=self.LIMIT, **TIED))
        came_back = [ua for (before, _), (ua, _) in zip(stood, stood[1:])
                     if ua == UA_MIN < before]
        assert came_back and [pair for pair in stood if pair[0] != pair[1]] == []


class TestAZoneThatCannotBeEntered:

    LIMIT = 0.8 * FOOT_COOL

    def test_is_refused_with_the_limit_in_its_way(self) -> None:
        out = run(pa_w=self.LIMIT)
        assert out.error is not None and out.fit is None
        assert out.error.limit == CROSSES_PA
        assert out.error.read_over is None      # (it was not taken there to find out)
        assert out.points == []

    def test_and_the_tube_was_not_put_over_the_limit_to_find_out(
            self) -> None:
        out = run(pa_w=self.LIMIT)
        assert out.worst_pa <= AT_THE_LIMIT * READING_SLACK * self.LIMIT
        assert out.worst_pa > 0.6 * self.LIMIT


class TestAZoneWithNoRoomForItsGrid:
    """The limit is met a tenth of a volt above the lower grid bias: no S can
    be read, whatever the anode does. It was found out at the top of the zone,
    with 250 V put on the anode on the way, and the refusal named that place."""

    LIMIT = power_at(UG1_MIN + 0.1, UA_MIN)[0]

    def test_is_refused_at_its_foot(self) -> None:
        rig = bench()
        with pytest.raises(SrkLimitError) as refused:
            fit_zone_to_limits(rig.link, settings(pa_limit_w=self.LIMIT))
        assert refused.value.limit == CROSSES_PA
        assert refused.value.ua == pytest.approx(UA_MIN, abs=2.0)
        assert max(value for name, value in rig.commands if name == "Ua") == UA_MIN


class TestATubeReadOverALimitOnItsWay:
    """One whose current leaps between two readings: the walk comes back from
    it, and the refusal does not say that the tube was not taken over."""

    LEAPS_AT_V, LOW_MA, HIGH_MA = -8.0, 5.0, 90.0

    @pytest.mark.parametrize("leaps", [True, False])
    def test_the_refusal_knows_by_how_much(self, leaps: bool) -> None:
        def currents(ua: float, ug1: float, ug2: float) -> Tuple[float, float]:
            return (self.HIGH_MA if leaps and ug1 > self.LEAPS_AT_V else self.LOW_MA), 0.0

        limit_w = 10.0 if leaps else 0.5 * UA_MIN * self.LOW_MA / _MW_PER_W
        with pytest.raises(SrkLimitError) as refused:
            fit_zone_to_limits(_tester_with(currents), settings(
                pa_limit_w=limit_w, is_triode=True, ug1_min=self.LEAPS_AT_V - 0.05))
        # (one that draws the same all the way is seen coming: not a word of it)
        assert refused.value.read_over == (
            pytest.approx(UA_MIN * self.HIGH_MA / _MW_PER_W / limit_w, rel=0.02) if leaps else None)


class TestATubeTheRestBiasDoesNotShut:
    """The voltages of the zone were put on it in one command, on the strength
    of a grid at -24 V. An ECL82 with 300 V on its screen draws there one and a
    half of its power, a power triode with 200 V on its anode three times."""

    @staticmethod
    def _zone(name: str, **zone: float) -> Tuple[Bench, Optional[SrkLimitError], Dict[str, float]]:
        card = next(lamp for lamp in load_lamps() if lamp.tube_type == name)
        mode = (dict(is_triode=True, ug2_track_ua=False) if card.is_triode
                else dict(is_triode=False, ug2_track_ua=bool(zone.pop("tied", 0.0)), ug2_offset=0.0))
        limits = {"pa_limit_w": 1.2 * card.pa_max, "pg2_limit_w": 1.2 * (card.pig2_max or 0.0)}
        rig = bench(1.0, name)
        rig.link.set_param("An", card.measuring_anode)
        stopped = None
        try:
            fit_zone_to_limits(rig.link, settings(**{"ug2": 0.0, **zone, **mode, **limits}))
        except SrkLimitError as exc:
            stopped = exc
        return rig, stopped, limits

    @pytest.mark.parametrize("name, zone, over", [
        ("ECL82P", dict(ua_min=280.0, ua_max=300.0, ug1_min=-18.0, ug1_max=-16.0, ug2=300.0), CROSSES_PA),
        ("ECL82P", dict(ua_min=280.0, ua_max=300.0, ug1_min=-18.0, ug1_max=-16.0, tied=1.0), CROSSES_PA),
        ("6S19P", dict(ua_min=200.0, ua_max=220.0, ug1_min=-8.0, ug1_max=-6.0), CROSSES_PA)],
        ids=["the screen", "a screen tied to the anode", "the anode of a triode"])
    def test_is_not_taken_over_its_power_to_find_out(
            self, name: str, zone: Dict[str, float], over: str) -> None:
        # ... which it would be, there:
        tied = bool(zone.get("tied"))
        ug2 = zone["ua_min"] if tied else zone.get("ug2", 0.0)
        anode = next(lamp.measuring_anode for lamp in load_lamps() if lamp.tube_type == name)
        ia, ig2 = _tube(1.0, name).currents(ua=zone["ua_min"], ug1=-24.0, ug2=ug2, uh=UH_V, anode=anode)
        rig, stopped, limits = self._zone(name, **dict(zone))
        assert zone["ua_min"] * ia / _MW_PER_W > 1.1 * limits["pa_limit_w"]
        assert stopped is not None and stopped.limit == over
        pa, pg2 = rig.worst()
        assert 0.6 * limits["pa_limit_w"] < pa <= AT_THE_LIMIT * limits["pa_limit_w"]
        assert pg2 <= AT_THE_LIMIT * limits["pg2_limit_w"]
        # (the limit stands in the way already: the grid is not opened)
        assert {value for name, value in rig.commands if name == "Ug1"} == {SHUT}

    def test_a_screen_left_low_under_a_high_anode_goes_up_with_it(self) -> None:
        """The anode of the session before stands at the foot of the zone
        already, its screen at nothing: the grid was opened over a screen of
        0 V, and the zone found there is that of no tube."""
        rig = bench()
        rig.link.set_param("Ua", 250)
        rig.commands.clear()
        fit_zone_to_limits(rig.link, settings(pa_limit_w=100.0, pg2_limit_w=100.0, **TIED))
        opened = next(at for at, (name, value) in enumerate(rig.commands)
                      if name == "Ug1" and value < SHUT)
        stood = dict(rig.commands[:opened])         # (the last command of each)
        assert stood["Ua"] == stood["Ug2"] == UA_MIN
        # the two went up together, the screen no higher than the anode
        assert max(value for name, value in rig.commands[:opened] if name == "Ug2") == UA_MIN

    def test_one_it_does_shut_comes_to_its_zone(self) -> None:
        rig, stopped, _limits = self._zone("EL84", ua_min=240.0, ua_max=250.0, ug1_min=-9.0,
                                           ug1_max=-8.5, ug2=250.0)
        assert stopped is None


class TestTheScreenLimit:
    """A screen on its own supply takes the most at the lowest anode
    voltage and the most open grid: there the screen limit cuts the
    zone, and it is the upper grid bias that comes down."""

    LIMIT = (SCREEN_COOL + SCREEN_HOT) / 2.0

    def test_it_narrows_the_zone_and_is_named(self) -> None:
        out = run(pg2_w=self.LIMIT)
        assert out.error is None and out.fit is not None
        assert out.fit.narrowed_by == CROSSES_PG2
        assert out.fit.zone()["ug1_max"] < UG1_MAX

    def test_the_screen_is_never_put_over_it(self) -> None:
        out = run(pg2_w=self.LIMIT)
        assert out.worst_pg2 <= AT_THE_LIMIT * READING_SLACK * self.LIMIT
        assert out.worst_pg2 > 0.8 * self.LIMIT


class TestTheAnodeCurrentOfTheInstrument:
    """The run keeps the tube under a share of the anode current the
    instrument measures up to. A zone whose open-grid side draws more is
    narrowed like one a power limit cuts — and since a pentode's current
    hardly falls with its anode voltage, it is the upper grid bias that
    comes down."""

    @staticmethod
    def _ia(ug1: float, ua: float) -> float:
        ia, _ = _tube(1.0).currents(ua=ua, ug1=ug1, ug2=SCREEN_V, uh=UH_V)
        return ia

    def _fit(self) -> Tuple[ZoneFit, float, float]:
        """The fit, the limit it was held to, and the highest anode
        current the instrument reported on the way."""
        cool, hot = self._ia(UG1_MIN, UA_MIN), self._ia(UG1_MAX, UA_MIN)
        assert cool < 0.8 * hot
        limit = (cool + hot) / 2.0
        rig = bench()
        readings: List[float] = []
        real = rig.link.get_snapshot

        def noted() -> Any:
            snapshot = real()
            readings.append(float(decode_snapshot(snapshot)["ia"]))
            return snapshot

        rig.link.get_snapshot = noted       # type: ignore[method-assign]
        fit = fit_zone_to_limits(rig.link, settings(ia_limit_ma=limit))
        return fit, limit, max(readings)

    def test_it_narrows_the_zone_and_is_named(self) -> None:
        fit, _limit, _worst = self._fit()
        assert fit.narrowed_by == CROSSES_IA
        assert fit.zone()["ug1_max"] < UG1_MAX
        assert fit.zone()["ug1_min"] == UG1_MIN

    def test_the_tube_is_never_read_over_it(self) -> None:
        _fit, limit, worst = self._fit()
        assert 0.8 * limit < worst <= AT_THE_LIMIT * limit


class TestAHotSpecimen:
    """The case the limits are for: a tube that draws more than its type,
    with the limits of the scan as the catalogue has them."""

    PA_W, PG2_W, GM = 14.4, 2.4, 1.4

    @pytest.mark.parametrize("tied", [False, True])
    def test_neither_electrode_is_put_over_its_limit(
            self, tied: bool) -> None:
        out = run(gm=self.GM, pa_w=self.PA_W, pg2_w=self.PG2_W, tied=tied)
        assert out.worst_pa <= AT_THE_LIMIT * READING_SLACK * self.PA_W
        assert out.worst_pg2 <= AT_THE_LIMIT * READING_SLACK * self.PG2_W

    @pytest.mark.parametrize("tied", [False, True])
    def test_measured_as_asked_it_was_put_far_over(self, tied: bool) -> None:
        asked_pa, asked_pg2 = power_at(UG1_MAX, UA_MAX, tied, self.GM)
        over = max(asked_pa / self.PA_W, asked_pg2 / self.PG2_W)
        assert over > 1.3, over
        out = run(gm=self.GM, pa_w=self.PA_W, pg2_w=self.PG2_W, tied=tied,
                  fitted=False)
        assert out.error is not None

    @pytest.mark.parametrize("tied", [False, True])
    def test_what_can_be_measured_is(self, tied: bool) -> None:
        out = run(gm=self.GM, pa_w=self.PA_W, pg2_w=self.PG2_W, tied=tied)
        assert out.error is None and out.fit is not None and out.fit.narrowed_by is not None
        assert len(out.points) == 4 and None not in out.srk


class TestAZoneWithoutWidth:
    """Walked into, it ended as if the anode limit had closed it, and the
    user was told to raise that limit."""

    @pytest.mark.parametrize("ua, ug1, narrow", [
        ((90.0, 110.0), (0.0, 0.0), True),
        ((90.0, 110.0), (-0.4, 0.0), False),
        ((90.0, 110.0), (-0.2, 0.0), False),
        ((90.0, 110.0), (-24.0, -23.8), False),     # 0.2 V, and less as numbers
        ((90.0, 110.0), (-0.3, -0.11), True),
        ((90.0, 95.0), (-0.4, 0.0), False),
        ((90.0, 94.0), (-0.4, 0.0), True),
        ((110.0, 90.0), (-0.4, 0.0), True)])
    def test_what_is_too_narrow(self, ua, ug1, narrow) -> None:
        asked = settings(ua_min=ua[0], ua_max=ua[1], ug1_min=ug1[0], ug1_max=ug1[1])
        assert srk.zone_too_narrow(asked) is narrow

    def test_it_is_refused_before_a_command_is_sent(self, qapp) -> None:
        from app.srk_widget import SrkWorker
        from i18n_setup import t

        class _Silent:
            """An instrument that may not be spoken to."""
            def __getattr__(self, name: str) -> object:
                raise AssertionError(f"{name} asked of the instrument")

        worker = SrkWorker(_Silent(), settings(ug1_min=0.0, ug1_max=0.0, an=2), repeats=1)
        told: List[str] = []
        worker.failed.connect(told.append)
        worker._execute()
        assert told == [t("srk.Zone_too_narrow", ua="5", ug1="0.2")]
        assert "%{" not in told[0] and "Pa" not in told[0]


def test_a_triode_has_no_screen_on_its_way_to_the_zone() -> None:
    """One left on by hand stood there through the whole of the fitting."""
    client = _tester_with(lambda ua, ug1, _ug2: (max(0.0, 10.0 + ua / 20.0 + ug1 * 2.0), 0.0))
    fit_zone_to_limits(client, settings(pa_limit_w=50.0, is_triode=True, ug2=0.0))
    told = [call.args for call in client.set_param.call_args_list]
    assert told[0] == ("Ug2", 0) and any(name == "Ua" and value for name, value in told)


class TestAFittingThatIsStopped:

    @pytest.mark.parametrize("tied", [False, True], ids=["a screen of its own", "tied"])
    def test_hears_it_whenever_it_comes(self, tied: bool) -> None:
        """At any of the times it asks: each of its walks hands a stop on, and
        one that did not went on to the next with the tube switched off."""
        zone = settings(pa_limit_w=100.0, **(TIED if tied else PENTODE))
        asked = count(1)
        assert not fit_zone_to_limits(bench().link, zone, stop=lambda: next(asked) < 0).interrupted
        times = next(asked)
        deaf = []
        for at in range(1, times, times // 12):
            asked = count(1)
            if not fit_zone_to_limits(bench().link, zone, stop=lambda: next(asked) >= at).interrupted:
                deaf.append(at)
        assert times > 60 and deaf == []
