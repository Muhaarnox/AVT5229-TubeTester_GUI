"""The supplies are moved between two points in an order the tube survives.

Between two readings the tube passes through states nothing reads. The
grid is closed first and opened last, and the screen comes down before
the anode and goes up after it — so none of those states is harder on
the tube than the reading before it or the reading after it.

Pinned at three depths: the rule itself against a tube model, the starts
of the curves of each sweep mode and of the S/R/K measurement, and whole
runs on the simulated tester, where the true state of the tube is noted
after every step of simulated time and not only when it is read.
"""
from __future__ import annotations

import ast
import itertools
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]

from lm19.calibration import CalibrationData
from lm19.config import load_lamps
from lm19.protocol import LM19Serial, encode_ug1
# the scan package first: it re-exports the S/R/K measurement, which in
# turn is built on the package's own helpers
from lm19.scan import runner, sweepers
from lm19 import srk
from lm19.scan.events import CURVE_STATUS_TRIPPED
from lm19.scan.exceptions import _BreakSweep
from lm19.scan.settings import ScanRange, ScanSettings
from lm19.scan.sweepers import (
    _SweepCtx,
    _sweep_triode,
    _sweep_ug2_independent,
    _sweep_ug2_track,
)
from lm19.scan.transition import Outputs, move_outputs
from lm19.simulator.device import REST_UG1_V
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import FAST_SETTLE_SCALE
from lm19.simulator.tube import SPECIMEN_NOMINAL, SpecimenSpec, VirtualTube
from tests._sim_rig import GRID_OFF_V, quick_link, warm_up

pytestmark = [pytest.mark.timeout(120)]

_MW_PER_W = 1000.0
UH_V = 6.3
IH_A = 0.76

UA = "ua"
UG1 = "ug1"
UG2 = "ug2"

# How far a state between two readings may stand above the readings
# themselves: the readings are quantised, the true state is not.
READING_SLACK = 1.03


def _recorded() -> Tuple[List[Tuple[str, float]], Dict[str, Callable]]:
    """Three settle functions that note what they were asked for."""
    ops: List[Tuple[str, float]] = []

    def settle(name: str) -> Callable[[float], float]:
        def go(value: float) -> float:
            ops.append((name, float(value)))
            return float(value)
        return go

    return ops, dict(settle_ua=settle(UA), settle_ug1=settle(UG1),
                     settle_ug2=settle(UG2))


# ── the rule itself ────────────────────────────────────────────────────

class TestTheOrderOfAMove:

    def test_from_rest_the_grid_is_opened_last(self) -> None:
        ops, settles = _recorded()
        move_outputs(Outputs(ua=0.0, ug1=-24.0, ug2=0.0),
                     ua=240.0, ug1=-7.3, ug2=240.0, **settles)
        assert ops == [(UA, 240.0), (UG2, 240.0), (UG1, -7.3)]

    def test_a_grid_left_open_is_closed_first(self) -> None:
        ops, settles = _recorded()
        move_outputs(Outputs(ua=0.0, ug1=-2.0, ug2=0.0),
                     ua=150.0, ug1=-20.0, ug2=150.0, **settles)
        assert ops == [(UG1, -20.0), (UA, 150.0), (UG2, 150.0)]

    def test_from_the_top_of_a_curve_the_screen_comes_down_first(self) -> None:
        ops, settles = _recorded()
        move_outputs(Outputs(ua=300.0, ug1=-8.0, ug2=300.0),
                     ua=25.0, ug1=-6.0, ug2=25.0, **settles)
        assert ops == [(UG2, 25.0), (UA, 25.0), (UG1, -6.0)]

    def test_a_closing_grid_and_a_falling_screen_both_go_before_the_anode(
            self) -> None:
        ops, settles = _recorded()
        move_outputs(Outputs(ua=50.0, ug1=-2.0, ug2=250.0),
                     ua=200.0, ug1=-12.0, ug2=200.0, **settles)
        assert ops == [(UG1, -12.0), (UG2, 200.0), (UA, 200.0)]

    def test_what_is_not_asked_for_is_not_commanded(self) -> None:
        ops, settles = _recorded()
        move_outputs(Outputs(ua=100.0, ug1=-8.0, ug2=250.0),
                     ua=150.0, **settles)
        assert ops == [(UA, 150.0)]
        ops.clear()
        move_outputs(Outputs(ua=100.0, ug1=-8.0, ug2=250.0),
                     ug1=-6.0, **settles)
        assert ops == [(UG1, -6.0)]

    def test_a_supply_already_there_is_still_commanded_once(self) -> None:
        """The settle is what verifies the supply, so a target equal to
        where it stands is not skipped — and not sent twice either."""
        ops, settles = _recorded()
        move_outputs(Outputs(ua=150.0, ug1=-8.0, ug2=250.0),
                     ua=150.0, ug1=-8.0, ug2=250.0, **settles)
        assert sorted(ops) == sorted([(UA, 150.0), (UG1, -8.0), (UG2, 250.0)])


# Operating points a move may start from or end at: rest, the foot and
# the top of a curve, a grid left open — mixed so that every supply both
# rises and falls somewhere in the set.
_GRIDS = (REST_UG1_V, -12.0, -7.0, -2.0)
_ANODES = (0.0, 25.0, 150.0, 300.0)
_SCREENS = (0.0, 150.0, 250.0, 300.0)


@lru_cache(maxsize=None)
def _dissipation(ug1: float, ua: float, ug2: float) -> Tuple[float, float]:
    """Anode and screen power of the catalogue pentode at a point, W."""
    tube = _pentode()
    ia, ig2 = tube.currents(ua=ua, ug1=ug1, ug2=ug2, uh=UH_V)
    return ua * ia / _MW_PER_W, ug2 * ig2 / _MW_PER_W


@lru_cache(maxsize=None)
def _pentode() -> VirtualTube:
    # with the catalogue, as the simulated tester builds it: without it
    # the cathode is given a fallback ceiling far below this type's
    return VirtualTube("EL84", SpecimenSpec(SPECIMEN_NOMINAL),
                       lamps=load_lamps())


def _states_of_a_move(start: Tuple[float, float, float],
                      end: Tuple[float, float, float],
                      move: Callable[..., None]) -> List[Tuple[float, ...]]:
    """Every state (Ug1, Ua, Ug2) the tube stands in during a move."""
    now = {UG1: start[0], UA: start[1], UG2: start[2]}
    seen: List[Tuple[float, ...]] = []

    def settle(name: str) -> Callable[[float], float]:
        def go(value: float) -> float:
            now[name] = value
            seen.append((now[UG1], now[UA], now[UG2]))
            return value
        return go

    move(Outputs(ua=start[1], ug1=start[0], ug2=start[2]),
         ua=end[1], ug1=end[0], ug2=end[2],
         settle_ua=settle(UA), settle_ug1=settle(UG1), settle_ug2=settle(UG2))
    return seen


def _worst_excess(move: Callable[..., None]) -> Tuple[float, float]:
    """How far, over all moves between the points above, a state on the
    way stands above the worse of the two ends — anode and screen power,
    as a ratio (1.0 = never above)."""
    points = list(itertools.product(_GRIDS, _ANODES, _SCREENS))
    worst_pa = worst_pg2 = 1.0
    floor_w = 0.05      # powers this small are not compared as ratios
    for start, end in itertools.product(points, points):
        pa_ends = max(_dissipation(*start)[0], _dissipation(*end)[0])
        pg2_ends = max(_dissipation(*start)[1], _dissipation(*end)[1])
        for state in _states_of_a_move(start, end, move):
            pa, pg2 = _dissipation(*state)
            worst_pa = max(worst_pa, pa / max(pa_ends, floor_w))
            worst_pg2 = max(worst_pg2, pg2 / max(pg2_ends, floor_w))
    return worst_pa, worst_pg2


def _fixed_order(*names: str) -> Callable[..., None]:
    """A move that always commands the supplies in the same order."""
    def move(now: Outputs, *, settle_ua: Callable, settle_ug1: Callable,
             settle_ug2: Callable, ua: Optional[float] = None,
             ug1: Optional[float] = None, ug2: Optional[float] = None) -> None:
        todo = {UA: (settle_ua, ua), UG1: (settle_ug1, ug1),
                UG2: (settle_ug2, ug2)}
        for name in names:
            settle, target = todo[name]
            if target is not None:
                settle(target)
    return move


class TestNoStateOnTheWayIsHarderThanTheEnds:

    def test_on_a_pentode_between_any_two_points(self) -> None:
        worst_pa, worst_pg2 = _worst_excess(move_outputs)
        assert worst_pa <= 1.001, worst_pa
        assert worst_pg2 <= 1.001, worst_pg2

    @pytest.mark.parametrize("names", [
        (UA, UG1, UG2), (UA, UG2, UG1), (UG1, UA, UG2),
        (UG1, UG2, UA), (UG2, UA, UG1), (UG2, UG1, UA)])
    def test_no_fixed_order_does(self, names: Tuple[str, ...]) -> None:
        """The control: the points are mixed enough that every fixed
        order of the three commands overloads the tube somewhere."""
        worst_pa, worst_pg2 = _worst_excess(_fixed_order(*names))
        assert max(worst_pa, worst_pg2) > 2.0, (names, worst_pa, worst_pg2)


# ── the starts of the curves ───────────────────────────────────────────

def _sweep_settings(**mode: Any) -> ScanSettings:
    base: Dict[str, Any] = dict(
        ua=ScanRange(150, 200, 50), ug1=ScanRange(-8, -6, 2),
        ug2=ScanRange(0, 0, 0), uh=UH_V, ih=0.0, is_triode=False,
        ua_settle_per_volt_s=0.0, ua_settle_base_s=0.0,
        ug1_settle_per_volt_s=0.0, ug1_settle_base_s=0.0,
        ug2_settle_per_volt_s=0.0, ug2_settle_base_s=0.0,
        ia_samples=1, calibration=CalibrationData(), refine_enabled=False)
    base.update(mode)
    return ScanSettings(**base)


def _sweep_rig(settings: ScanSettings, ua_values: List[float],
               ug1_values: List[float], stand: Dict[str, float],
               trip_at_read: Optional[int] = None,
               ) -> Tuple[_SweepCtx, List[Tuple[str, float]]]:
    """A sweep context whose supplies stand where ``stand`` says and note
    every command; a reading is noted too, as the end of a move. At the
    reading numbered ``trip_at_read`` the protection of the instrument
    trips: the anode and the screen drop to zero, as the firmware does."""
    ops: List[Tuple[str, float]] = []
    now = dict(stand)
    taken = [0]

    def settle(name: str) -> Callable[[float], float]:
        def go(value: float) -> float:
            ops.append((name, float(value)))
            now[name] = float(value)
            return float(value)
        return go

    def read_point() -> Dict:
        ops.append(("read", now[UA]))
        taken[0] += 1
        if taken[0] == trip_at_read:
            now[UA] = now[UG2] = 0.0
            raise _BreakSweep(CURVE_STATUS_TRIPPED)
        return {"ua": now[UA], "ug1": now[UG1], "ug2": now[UG2],
                "ia": 5.0, "ig2": 0.5, "uh": UH_V, "ih": 0.3}

    ctx = _SweepCtx(
        settle_ua=settle(UA), settle_ug1=settle(UG1), settle_ug2=settle(UG2),
        read_point=read_point, stopped=lambda: False, progress=None,
        stop=None, settings=settings, pa_limit=0.0, pg2_limit=0.0,
        ig2_limit=0.0, ua_values=list(ua_values), ug1_values=list(ug1_values),
        outputs_now=lambda: Outputs(ua=now[UA], ug1=now[UG1], ug2=now[UG2]))
    return ctx, ops


def _before_the_first_reading(ops: List[Tuple[str, float]],
                              ) -> List[Tuple[str, float]]:
    return list(itertools.takewhile(lambda op: op[0] != "read", ops))


def _moves_between_readings(ops: List[Tuple[str, float]],
                            ) -> List[List[Tuple[str, float]]]:
    """The commands of each move: what lies between two readings."""
    moves: List[List[Tuple[str, float]]] = [[]]
    for op in ops:
        if op[0] == "read":
            moves.append([])
        else:
            moves[-1].append(op)
    return [move for move in moves if move]


# a grid left open by a manual session, everything else at zero
_LEFT_OPEN = {UA: 0.0, UG1: -2.0, UG2: 0.0}
_AT_REST = {UA: 0.0, UG1: REST_UG1_V, UG2: 0.0}


class TestTheStartOfACurveInEachSweep:

    def test_a_triode_curve_closes_a_grid_left_open_before_the_anode(
            self) -> None:
        ctx, ops = _sweep_rig(_sweep_settings(is_triode=True),
                              [150.0, 200.0], [-8.0, -6.0], _LEFT_OPEN)
        _sweep_triode(ctx)
        assert _before_the_first_reading(ops)[:2] == [(UG1, -8.0), (UA, 150.0)]

    def test_a_triode_curve_from_rest_opens_the_grid_after_the_anode(
            self) -> None:
        ctx, ops = _sweep_rig(_sweep_settings(is_triode=True),
                              [150.0, 200.0], [-8.0, -6.0], _AT_REST)
        _sweep_triode(ctx)
        assert _before_the_first_reading(ops)[:2] == [(UA, 150.0), (UG1, -8.0)]

    def test_the_next_triode_curve_opens_the_grid_at_the_foot(self) -> None:
        ctx, ops = _sweep_rig(_sweep_settings(is_triode=True),
                              [150.0, 200.0], [-8.0, -6.0], _AT_REST)
        _sweep_triode(ctx)
        entry = [move for move in _moves_between_readings(ops)
                 if (UG1, -6.0) in move]
        assert len(entry) == 1
        assert entry[0][:2] == [(UA, 150.0), (UG1, -6.0)]

    def test_a_tied_screen_waits_for_the_anode_and_a_closed_grid(self) -> None:
        settings = _sweep_settings(ug2_track_ua=True, ug2_offset=10.0)
        ctx, ops = _sweep_rig(settings, [150.0, 200.0], [-8.0, -6.0],
                              _LEFT_OPEN)
        _sweep_ug2_track(ctx)
        assert _before_the_first_reading(ops)[:3] == [
            (UG1, -8.0), (UA, 150.0), (UG2, 160.0)]

    def test_a_tied_screen_from_rest_goes_up_before_the_grid_opens(
            self) -> None:
        settings = _sweep_settings(ug2_track_ua=True, ug2_offset=10.0)
        ctx, ops = _sweep_rig(settings, [150.0, 200.0], [-8.0, -6.0],
                              _AT_REST)
        _sweep_ug2_track(ctx)
        assert _before_the_first_reading(ops)[:3] == [
            (UA, 150.0), (UG2, 160.0), (UG1, -8.0)]

    def test_the_next_tied_curve_brings_the_screen_down_first(self) -> None:
        settings = _sweep_settings(ug2_track_ua=True, ug2_offset=10.0)
        ctx, ops = _sweep_rig(settings, [150.0, 200.0], [-8.0, -6.0],
                              _AT_REST)
        _sweep_ug2_track(ctx)
        entry = [move for move in _moves_between_readings(ops)
                 if (UG1, -6.0) in move]
        assert len(entry) == 1
        assert entry[0][:3] == [(UG2, 160.0), (UA, 150.0), (UG1, -6.0)]

    def test_a_screen_level_closes_the_grid_then_raises_anode_then_screen(
            self) -> None:
        settings = _sweep_settings(ua=ScanRange(50, 200, 50),
                                   ug2=ScanRange(100, 200, 100))
        ctx, ops = _sweep_rig(settings, [50.0, 100.0, 150.0, 200.0],
                              [-8.0, -6.0], _LEFT_OPEN)
        _sweep_ug2_independent(ctx)
        assert _before_the_first_reading(ops)[:3] == [
            (UG1, -8.0), (UA, 100.0), (UG2, 100.0)]
        # the second level is entered from the foot of the last curve of
        # the first, its grid at the most open bias
        second = [move for move in _moves_between_readings(ops)
                  if (UG2, 200.0) in move]
        assert len(second) == 1
        assert second[0][:3] == [(UG1, -8.0), (UA, 200.0), (UG2, 200.0)]

    def test_a_screen_level_from_rest_opens_the_grid_last(self) -> None:
        settings = _sweep_settings(ua=ScanRange(50, 200, 50),
                                   ug2=ScanRange(100, 100, 100))
        ctx, ops = _sweep_rig(settings, [50.0, 100.0, 150.0, 200.0],
                              [-8.0, -6.0], _AT_REST)
        _sweep_ug2_independent(ctx)
        assert _before_the_first_reading(ops)[:3] == [
            (UA, 100.0), (UG2, 100.0), (UG1, -8.0)]

    def test_within_a_level_the_grid_opens_after_the_anode_is_placed(
            self) -> None:
        settings = _sweep_settings(ua=ScanRange(50, 200, 50),
                                   ug2=ScanRange(100, 100, 100))
        ctx, ops = _sweep_rig(settings, [50.0, 100.0, 150.0, 200.0],
                              [-8.0, -6.0], _AT_REST)
        _sweep_ug2_independent(ctx)
        entry = [move for move in _moves_between_readings(ops)
                 if (UG1, -6.0) in move]
        assert len(entry) == 1
        opened = entry[0].index((UG1, -6.0))
        assert opened >= 1 and entry[0][opened - 1][0] == UA
        # the screen stands at its level and is left alone
        assert all(name != UG2 for name, _ in entry[0])

    def test_a_screen_zeroed_by_a_trip_is_restored_once_on_the_way(
            self) -> None:
        """A protection trip zeroes the anode and the screen. The next
        curve of the level brings the screen back — after its anode,
        before its grid is opened — and the curves after it leave the
        screen alone again."""
        settings = _sweep_settings(ua=ScanRange(50, 200, 50),
                                   ug2=ScanRange(100, 100, 100))
        ctx, ops = _sweep_rig(settings, [50.0, 100.0, 150.0, 200.0],
                              [-8.0, -6.0, -4.0], _AT_REST, trip_at_read=1)
        _sweep_ug2_independent(ctx)
        moves = _moves_between_readings(ops)
        after_trip = [move for move in moves if (UG1, -6.0) in move]
        assert len(after_trip) == 1
        assert [name for name, _ in after_trip[0][:3]] == [UA, UG2, UG1]
        assert after_trip[0][1] == (UG2, 100.0)
        later = [move for move in moves if (UG1, -4.0) in move]
        assert len(later) == 1
        assert all(name != UG2 for name, _ in later[0])
        # the level itself, and the one restoring
        assert ops.count((UG2, 100.0)) == 2


def _direct_grid_settles(source: str) -> List[int]:
    """The lines of a module that command the grid supply themselves."""
    lines: List[int] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        called = node.func
        name = (called.attr if isinstance(called, ast.Attribute)
                else getattr(called, "id", ""))
        if name in ("settle_ug1", "_settle_ug1"):
            lines.append(node.lineno)
    return lines


class TestNothingElseMovesTheGrid:
    """The sweeps and S/R/K hand their grid settle to the common move
    and never call it themselves: a grid opened by a line of its own is
    opened without asking where the anode and the screen stand."""

    @pytest.mark.parametrize("module", ["lm19/scan/sweepers.py",
                                        "lm19/srk.py"])
    def test_the_module_has_no_grid_settle_of_its_own(
            self, module: str) -> None:
        source = (PROJECT_ROOT / module).read_text(encoding="utf-8")
        assert "move_outputs(" in source
        assert _direct_grid_settles(source) == []

    def test_a_grid_settle_of_its_own_is_found(self) -> None:
        assert _direct_grid_settles(
            "def start(ctx, ug1):\n    ctx.settle_ug1(ug1)\n") == [2]
        assert _direct_grid_settles(
            "def start(ug1):\n    x = 1\n    _settle_ug1(ug1)\n") == [3]

    def test_a_grid_settle_handed_over_is_not(self) -> None:
        assert _direct_grid_settles(
            "move_outputs(now, ug1=ug1, settle_ug1=ctx.settle_ug1,\n"
            "             settle_ua=ctx.settle_ua)\n"
            "def _settle_ug1(target):\n    return target\n") == []


# ── whole runs on the simulated tester ─────────────────────────────────

@dataclass
class Watched:
    """A run on the simulated tester: what it read, and the true state of
    the tube after every step of simulated time."""
    readings: List[Dict] = field(default_factory=list)
    # (Pa, Pg2) in W, and how many readings had been taken by then
    true: List[Tuple[float, float, int]] = field(default_factory=list)
    # (Pa, Pg2) in W of the state the supplies were left in before the run
    left: Tuple[float, float] = (0.0, 0.0)
    # where the three supplies truly stand right now: (Ua, Ug1, Ug2) in V
    where: Callable[[], Tuple[float, float, float]] = lambda: (0.0, 0.0, 0.0)

    def read_pa(self) -> float:
        return max(p["ua"] * p["ia"] / _MW_PER_W for p in self.readings)

    def read_pg2(self) -> float:
        return max(p.get("ug2", 0.0) * p.get("ig2", 0.0) / _MW_PER_W
                   for p in self.readings)

    def ends_pa(self) -> float:
        """The worse of where the run began and what it read."""
        return max(self.left[0], self.read_pa())

    def ends_pg2(self) -> float:
        return max(self.left[1], self.read_pg2())

    def true_pa(self, before_reading: Optional[int] = None) -> float:
        return max(pa for pa, _, taken in self.true
                   if before_reading is None or taken < before_reading)

    def true_pg2(self, before_reading: Optional[int] = None) -> float:
        return max(pg2 for _, pg2, taken in self.true
                   if before_reading is None or taken < before_reading)


def _tester(tube: str, left: Dict[str, float],
            ) -> Tuple[LM19Serial, Watched]:
    """A simulated tester with the tube hot and the supplies left where
    ``left`` says, its true state noted after every step of its time."""
    session = SimulatorSession()
    session.configure(virtual_clock=True, settle_scale=FAST_SETTLE_SCALE)
    session.set_noise(False)
    session.insert(tube, SPECIMEN_NOMINAL)
    link = quick_link(session)
    warm_up(session, UH_V)
    link.set_param("Ug1", encode_ug1(left[UG1]))
    link.set_param("Ua", int(left[UA]))
    link.set_param("Ug2", int(left[UG2]))

    watched = Watched()
    device = session.device
    assert device is not None
    advance = device.advance

    dissipation = device.dissipation_w

    def where() -> Tuple[float, float, float]:
        true = device.state().true
        return true["Ua"], true["Ug1"], true["Ug2"]

    advance(1.0)        # the supplies arrive where they were left
    watched.left = dissipation()
    watched.where = where

    def advance_and_note(seconds: float) -> None:
        advance(seconds)
        watched.true.append(dissipation() + (len(watched.readings),))

    device.advance = advance_and_note      # type: ignore[method-assign]
    return link, watched


_FAST = dict(
    ua_settle_per_volt_s=0.0, ua_settle_base_s=0.0,
    ug1_settle_per_volt_s=0.0, ug1_settle_base_s=0.0,
    ug2_settle_per_volt_s=0.0, ug2_settle_base_s=0.0, ia_samples=1)

TRIODE = "a true triode"
PENTODE = "a pentode, its screen on its own supply"
TIED = "a pentode, its screen tied to the anode"

# tube, catalogue anode and screen power (W), the settings of the mode
SCANS: Dict[str, Tuple[str, float, float, Dict[str, Any]]] = {
    TRIODE: ("6N6P", 4.8, 0.0, dict(
        ug1=ScanRange(-16.0, 0.0, 2.0), ug2=ScanRange(0.0, 0.0, 1.0),
        uh=UH_V, ih=0.75, is_triode=True)),
    PENTODE: ("EL84", 12.0, 2.0, dict(
        ug1=ScanRange(-12.0, -2.0, 1.0), ug2=ScanRange(250.0, 250.0, 1.0),
        uh=UH_V, ih=IH_A, is_triode=False)),
    TIED: ("EL84", 12.0, 2.0, dict(
        ug1=ScanRange(-14.0, -2.0, 2.0), ug2=ScanRange(0.0, 0.0, 1.0),
        uh=UH_V, ih=IH_A, is_triode=False, ug2_track_ua=True,
        ug2_offset=0.0)),
}
OVER_PCT = 20.0


@lru_cache(maxsize=None)
def scan(name: str, ua_from: float = 25.0, grid_left: float = REST_UG1_V,
         until_ua: Optional[float] = None) -> Watched:
    """One scan on the simulated tester. ``grid_left`` is where the grid
    stood when it began; *until_ua* ends it with its first reading there."""
    tube, pa_w, pg2_w, mode = SCANS[name]
    link, watched = _tester(tube, {UA: 0.0, UG1: grid_left, UG2: 0.0})
    real_read = runner._read_measurement_point

    def read(*args: Any, **more: Any) -> Any:
        point = real_read(*args, **more)
        if point is not None:
            watched.readings.append(dict(point))
        return point

    def enough() -> bool:
        return (until_ua is not None and bool(watched.readings)
                and watched.readings[-1]["ua"] > until_ua - 2.0)

    runner._read_measurement_point = read
    try:
        settings = ScanSettings(
            ua=ScanRange(ua_from, 300.0, 25.0),
            calibration=CalibrationData(), pa_max_w=pa_w,
            pa_over_pct=OVER_PCT, pig2_max_w=pg2_w, pig2_over_pct=OVER_PCT,
            **_FAST, **mode)
        runner.run_scan(link, settings, stop=enough)
    finally:
        runner._read_measurement_point = real_read
    return watched


@pytest.mark.parametrize("name", sorted(SCANS))
class TestAScanNeverStandsAboveWhatItReads:

    def test_the_anode_between_readings(self, name: str) -> None:
        run = scan(name)
        assert len(run.readings) > 30
        assert run.true_pa() <= READING_SLACK * run.read_pa()

    def test_the_screen_between_readings(self, name: str) -> None:
        run = scan(name)
        if SCANS[name][2] <= 0:
            assert run.true_pg2() == 0.0
            return
        assert run.read_pg2() > 0.5
        assert run.true_pg2() <= READING_SLACK * run.read_pg2()


@pytest.mark.parametrize("name", (TRIODE, TIED))
class TestAGridLeftOpenWhenTheScanStarts:
    """A manual session leaves the grid where it was. The first curve
    then starts from an open grid, and the anode and the screen must not
    be raised against it."""

    FIRST_UA = 150.0

    def _way_up(self, name: str) -> Watched:
        """Up to the first reading at the anode voltage the scan begins at."""
        return scan.__wrapped__(name, ua_from=self.FIRST_UA, grid_left=-2.0,
                                until_ua=self.FIRST_UA)

    def test_nothing_on_the_way_up_is_above_what_is_read_there(
            self, name: str) -> None:
        run = self._way_up(name)
        there = run.readings[-1]
        assert there["ua"] == pytest.approx(self.FIRST_UA, abs=2.0)
        assert len(run.readings) >= 5
        assert run.true_pa() <= READING_SLACK * (
            there["ua"] * there["ia"] / _MW_PER_W) + 0.01
        assert run.true_pg2() <= READING_SLACK * (
            there.get("ug2", 0.0) * there.get("ig2", 0.0) / _MW_PER_W) + 0.01

    def test_with_the_grid_left_where_it_was_it_would_be(
            self, name: str, monkeypatch: pytest.MonkeyPatch) -> None:
        """The control: the same way up over the grid the manual session
        left open."""
        real = sweepers.move_outputs
        monkeypatch.setattr(sweepers, "move_outputs", lambda now, **more: real(
            now, **{**more, "ug1": None}))
        _, pa_w, pg2_w, _ = SCANS[name]
        run = self._way_up(name)
        # the electrode with the most to bear: the screen where there is one
        share = run.true_pg2() / pg2_w if pg2_w > 0 else run.true_pa() / pa_w
        assert share > 0.3, share


class TestTheRunnerSaysWhereTheSuppliesStand:
    """The order of a move is only as good as its starting point: what
    the runner hands the sweeps is checked against the instrument."""

    def test_every_move_starts_from_the_true_state_of_the_tester(
            self) -> None:
        tube, pa_w, pg2_w, mode = SCANS[PENTODE]
        link, watched = _tester(tube, dict(_AT_REST))
        seen: List[Tuple[Outputs, Tuple[float, float, float]]] = []
        real_move = sweepers.move_outputs

        def spy(now: Outputs, **more: Any) -> None:
            seen.append((now, watched.where()))
            real_move(now, **more)

        sweepers.move_outputs = spy
        try:
            settings = ScanSettings(
                ua=ScanRange(25.0, 300.0, 25.0),
                calibration=CalibrationData(), pa_max_w=pa_w,
                pa_over_pct=OVER_PCT, pig2_max_w=pg2_w,
                pig2_over_pct=OVER_PCT, **_FAST, **mode)
            runner.run_scan(link, settings)
        finally:
            sweepers.move_outputs = real_move

        assert len(seen) >= 6
        for now, (ua, ug1, ug2) in seen:
            assert now.ua == pytest.approx(ua, abs=1.5), (now, ua)
            assert now.ug1 == pytest.approx(ug1, abs=0.15), (now, ug1)
            assert now.ug2 == pytest.approx(ug2, abs=1.5), (now, ug2)
        # the three stand apart, so that one taken for another is seen
        first = seen[0][0]
        assert (first.ua, first.ug2) == (0.0, 0.0)
        assert first.ug1 == pytest.approx(REST_UG1_V, abs=GRID_OFF_V)
        assert sum(1 for now, _ in seen if now.ug2 - now.ua > 50.0) >= 3
        assert len({round(now.ug1) for now, _ in seen}) >= 4


def _srk_settings(**mode: Any) -> srk.SrkSettings:
    base: Dict[str, Any] = dict(
        ua_min=240.0, ua_max=260.0, ug1_min=-8.3, ug1_max=-6.3, ug2=250.0,
        samples=1, settle_s=0.0, settle_per_volt_s=0.0, settle_base_s=0.0,
        calibration=CalibrationData())
    base.update(mode)
    return srk.SrkSettings(**base)


SRK_TIED = dict(is_triode=False, ug2_track_ua=True, ug2_offset=0.0)
SRK_PENTODE = dict(is_triode=False, ug2_track_ua=False)

# where the supplies stand when S/R/K begins
FROM_REST = (0.0, REST_UG1_V, 0.0)
AFTER_A_SCAN = (196.0, -2.0, 196.0)
GRID_LEFT_OPEN = (0.0, -2.0, 0.0)


@lru_cache(maxsize=None)
def srk_run(tied: bool, stand: Tuple[float, float, float],
            order: Optional[Tuple[str, ...]] = None) -> Watched:
    """S/R/K of an EL84 on the simulated tester, from where the supplies
    stand (Ua, Ug1, Ug2)."""
    link, watched = _tester(
        "EL84", {UA: stand[0], UG1: stand[1], UG2: stand[2]})
    real_move = srk.move_outputs
    if order is not None:
        srk.move_outputs = _fixed_order(*order)
    try:
        settings = _srk_settings(**(SRK_TIED if tied else SRK_PENTODE))
        _, _, _, points, _ = srk.measure_srk(link, settings)
    finally:
        srk.move_outputs = real_move
    watched.readings.extend(points)
    return watched


@pytest.mark.parametrize("tied", [True, False])
@pytest.mark.parametrize("stand", [FROM_REST, AFTER_A_SCAN, GRID_LEFT_OPEN])
class TestSrkNeverStandsAboveItsCornersOrItsStart:

    def test_the_anode(self, tied: bool,
                       stand: Tuple[float, float, float]) -> None:
        run = srk_run(tied, stand)
        assert len(run.readings) == 4
        assert run.true_pa() <= READING_SLACK * run.ends_pa()

    def test_the_screen(self, tied: bool,
                        stand: Tuple[float, float, float]) -> None:
        run = srk_run(tied, stand)
        assert run.read_pg2() > 0.3
        assert run.true_pg2() <= READING_SLACK * run.ends_pg2()


class TestSrkInTheOrderItUsedToGo:
    """The control: the screen first, then the grid, then the anode."""

    def test_from_rest_the_tied_screen_took_the_cathode_current(self) -> None:
        run = srk_run(True, FROM_REST, order=(UG2, UG1, UA))
        assert run.left == (0.0, 0.0)
        assert run.true_pg2() > 3.0 * run.ends_pg2()

    def test_after_a_scan_the_open_grid_met_the_raised_supplies(self) -> None:
        run = srk_run(True, AFTER_A_SCAN, order=(UG2, UG1, UA))
        assert run.true_pa() > 1.2 * run.ends_pa()
        assert run.true_pg2() > 1.2 * run.ends_pg2()
