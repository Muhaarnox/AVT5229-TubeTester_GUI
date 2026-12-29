"""An output against what it was told: one rule for every place that asks.

A value goes out rounded to a step of the wire, and comes back with its
fraction dropped by the tester: an anode asked for 163.6 V is told 164 and
read as 163, one asked for 163.4 V is read as 162. Compared with a bare
tolerance, such an output "failed to settle" on a tester with nothing wrong -
and passed on one that reads evenly.
"""
from __future__ import annotations

import ast
from typing import Callable, Dict, Iterator, List, Tuple

import pytest

from lm19.calibration import CalibrationData
from lm19.constants import TOPOLOGY_TRIODE
from lm19.protocol import (
    PARAM_AN,
    PARAM_IH,
    PARAM_UA,
    PARAM_UG1,
    PARAM_UG2,
    PARAM_UH,
    SET_PARAMS,
    WIRE_STEP,
    decode_ih,
    decode_ug1,
    decode_uh,
    encode_ih,
    encode_ug1,
    encode_uh,
    reads_as_told,
    wire_room,
    same_setpoint,
)
from lm19.scan.events import COUNT_OFF_SETPOINT
from lm19.scan.exceptions import OutputNotThereError
from lm19.scan.runner import run_scan
from lm19.scan.settings import ScanRange, ScanSettings
from lm19.srk import SrkSettings, measure_srk
from tests import _source_cache
from tests._health_rig import FakeClient, health_lamp, health_plan, run_the_plan

pytestmark = pytest.mark.usefixtures("no_waiting")

OUTPUTS = sorted(WIRE_STEP)
# a value of each in the middle of its range
AT_WORK = {PARAM_UA: 163.0, PARAM_UG2: 212.0, PARAM_UG1: -7.3, PARAM_UH: 6.3, PARAM_IH: 0.3}

# Where a run asks whether its outputs came where they were told.
MODULES_OF_A_RUN = (*(rel for rel in _source_cache.files("lm19") if rel.startswith("lm19/health")),
                    "lm19/srk.py", *_source_cache.files("lm19/scan"))


def _more(name: str, by: float) -> float:
    """This much more of an output: of a bias, this much deeper."""
    return AT_WORK[name] + (-by if name == PARAM_UG1 else by)


class TestTheRoomOfAnOutput:
    """Its tolerance and what the wire loses: a step and a half less than it
    was told, half a step more."""

    @pytest.mark.parametrize("name", OUTPUTS)
    @pytest.mark.parametrize("steps", [0, 1, 3])
    def test_ends_where_it_is_said_to(self, name: str, steps: int) -> None:
        step, told = WIRE_STEP[name], AT_WORK[name]
        tolerance = steps * step
        least, most = -tolerance - 1.5 * step, tolerance + 0.5 * step
        assert reads_as_told(name, told, _more(name, least), tolerance)
        assert reads_as_told(name, told, _more(name, most), tolerance)
        assert not reads_as_told(name, told, _more(name, least - step / 10.0), tolerance)
        assert not reads_as_told(name, told, _more(name, most + step / 10.0), tolerance)

    @pytest.mark.parametrize("name", OUTPUTS)
    @pytest.mark.parametrize("fraction", [0.0, 0.1, 0.4, 0.49, 0.51, 0.6, 0.75, 0.99])
    def test_holds_whatever_fraction_is_asked_for(self, name: str, fraction: float) -> None:
        """Rounded on its way out, and read at that step or at the one below:
        with no tolerance at all nothing between two steps is refused."""
        step, sign = WIRE_STEP[name], -1.0 if name == PARAM_UG1 else 1.0
        goes_out = 100 + round(fraction)
        for reads in (goes_out, goes_out - 1):
            assert reads_as_told(name, sign * (100 + fraction) * step, sign * reads * step, 0.0), reads

    @pytest.mark.parametrize("name", OUTPUTS)
    def test_is_the_room_a_zone_is_given(self, name: str) -> None:
        """... at its bounds, where its corners are read."""
        assert reads_as_told(name, AT_WORK[name], _more(name, -wire_room(name)), 0.0)
        assert not reads_as_told(name, AT_WORK[name], _more(name, -1.1 * wire_room(name)), 0.0)

    def test_every_output_with_a_value_has_a_step(self) -> None:
        assert set(WIRE_STEP) == SET_PARAMS - {PARAM_AN}

    @pytest.mark.parametrize("name, there, back", [
        (PARAM_UG1, encode_ug1, decode_ug1), (PARAM_UH, encode_uh, decode_uh), (PARAM_IH, encode_ih, decode_ih),
        (PARAM_UA, round, float), (PARAM_UG2, round, float)])
    def test_the_step_is_the_one_of_the_wire(self, name: str, there, back) -> None:
        """Two values a step apart go out as neighbours."""
        value, step = AT_WORK[name], WIRE_STEP[name]
        assert abs(there(value + step) - there(value)) == 1
        assert back(there(value)) == pytest.approx(value, abs=step / 2.0)


class _GetsHalfWay(FakeClient):
    """One of its outputs stops short of where it is told."""

    def __init__(self, name: str, stops: Callable[[int], int]) -> None:
        super().__init__()
        self._name, self._stops = name, stops

    def get_param(self, name: str, real: bool = False) -> int:
        raw = super().get_param(name, real)
        return self._stops(raw) if real and name == self._name else raw


class TestATubeIsNotMeasuredBesideItsPoint:
    """An EL84 at 250 V, 250 V and -7.3 V."""

    STOPS = pytest.mark.parametrize("name, stops", [
        (PARAM_UA, lambda raw: min(raw, 240)), (PARAM_UG2, lambda raw: min(raw, 240)),
        (PARAM_UG1, lambda raw: max(raw, 780))])

    @STOPS
    def test_by_health(self, name: str, stops: Callable[[int], int]) -> None:
        with pytest.raises(OutputNotThereError) as ended:
            run_the_plan(health_lamp(), health_plan(ug1=-7.3, tied=False), client=_GetsHalfWay(name, stops))
        assert ended.value.name == name

    def test_a_triode_by_health(self) -> None:
        """Its anode comes up in steps of its own: it is what tells on its
        current."""
        with pytest.raises(OutputNotThereError) as ended:
            run_the_plan(health_lamp(TOPOLOGY_TRIODE), health_plan(ug1=-7.3, tied=False),
                         client=_GetsHalfWay(PARAM_UA, lambda raw: min(raw, 240)))
        assert ended.value.name == PARAM_UA

    @STOPS
    def test_by_the_measurement_of_s_r_and_k(self, name: str, stops: Callable[[int], int]) -> None:
        settings = SrkSettings(ua_min=230.0, ua_max=250.0, ug1_min=-7.7, ug1_max=-7.3, ug2=250.0,
                               calibration=CalibrationData(), settle_s=0.0, settle_base_s=0.0, settle_per_volt_s=0.0)
        with pytest.raises(OutputNotThereError) as ended:
            measure_srk(_GetsHalfWay(name, stops), settings)
        assert ended.value.name == name

    @STOPS
    def test_a_scan_goes_on_and_its_summary_counts_it(
            self, name: str, stops: Callable[[int], int]) -> None:
        """A curve is still of use with one of its points off its place, as long
        as the user is told; S, R and K are not."""
        told: List[Dict] = []
        settings = ScanSettings(
            ua=ScanRange(250.0, 250.0, 0.0), ug1=ScanRange(-7.3, -7.3, 0.0), ug2=ScanRange(250.0, 250.0, 0.0),
            uh=0.0, ih=0.0, calibration=CalibrationData())
        for tester, counted in ((_GetsHalfWay(name, stops), True), (FakeClient(), False)):
            assert len(run_scan(tester, settings, progress=told.append)) == 1
            assert (told[-1][COUNT_OFF_SETPOINT] > 0) is counted


def _bare_comparisons(tree: ast.Module) -> Iterator[Tuple[int, str]]:
    """``abs(a - b)`` held against a tolerance of the settings."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Compare):
            continue
        sides = [node.left, *node.comparators]
        off_by = [side for side in sides if isinstance(side, ast.Call)
                  and isinstance(side.func, ast.Name) and side.func.id == "abs"
                  and side.args and isinstance(side.args[0], ast.BinOp)
                  and isinstance(side.args[0].op, ast.Sub)]
        names = {getattr(part, "attr", getattr(part, "id", "")) for side in sides if side not in off_by
                 for part in ast.walk(side)}
        if off_by and any("tolerance" in name.lower() for name in names):
            yield node.lineno, ast.unparse(node)


class TestNobodyHasARuleOfTheirOwn:
    @pytest.mark.parametrize("path", MODULES_OF_A_RUN)
    def test_a_run_asks_by_the_one_rule(self, path: str) -> None:
        assert list(_bare_comparisons(_source_cache.tree(path))) == []

    @pytest.mark.parametrize("written", [
        "abs(self.ua - target) > settings.ua_tolerance", "abs(uh - told) <= _HEATER_TOLERANCE_V"])
    def test_a_rule_of_ones_own_would_be_seen(self, written: str) -> None:
        assert [text for _line, text in _bare_comparisons(ast.parse(written))] == [written]


@pytest.mark.parametrize("name, one, same, other", [
    (PARAM_UA, 250.0, 250.4, 250.6), (PARAM_UG2, 198.0, 197.6, 197.4), (PARAM_UG1, -8.0, -8.004, -8.006),
    (PARAM_UH, 6.3, 6.34, 6.36), (PARAM_IH, 0.30, 0.304, 0.306)])
def test_two_values_within_half_a_step_are_one_setpoint(name: str, one: float, same: float, other: float) -> None:
    """A screen that stands on the first is not sent to the second, and does
    not take its settling time anew."""
    assert same_setpoint(name, one, same) and same_setpoint(name, same, one)
    assert not same_setpoint(name, one, other)
