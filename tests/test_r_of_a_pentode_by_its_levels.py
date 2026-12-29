"""R of a pentode out of S/R/K measured by a sweep of the grid.

The anode moves the current of a pentode a hundred times less than the grid
does. The points of one grid bias were found by their readings, and a sweep
goes by steps no larger than the readings wander by: of some levels one of the
two points was taken, and the grid had its say in the slope along the anode -
in a zone wider than 0.6 V R was off by a third, and by any amount at worst.
The measurement knows what it has asked for.
"""
from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence, Tuple

import pytest

from lm19.analysis import Zone, compute_sr_zone
from lm19.calibration import CalibrationData
from lm19.protocol import PARAM_UG1
from lm19.scan.io import command_heater
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import virtual_timebase
from lm19.simulator.tube import SpecimenSpec
from lm19.srk import SrkSettings, measure_srk
from tests._sim_rig import quick_link

UA_V = (240.0, 260.0)
CENTRE_V = -7.1
WANDERS_V = 0.04            # a step of the converter the grid is read by


def _ia(ua: float, ug1: float) -> float:
    """A pentode near an EL84: S about 11 mA/V, the anode 280 times less."""
    return 1.9 * (ug1 + 16.0) ** 1.5 * (1.0 + ua / 1600.0)


def _r_at(ug1: float) -> float:
    return (UA_V[1] - UA_V[0]) / (_ia(UA_V[1], ug1) - _ia(UA_V[0], ug1))


def _sweep(width: float, step: float, rng: random.Random) -> Tuple[List[Dict], List[float]]:
    """The points of a sweep, each read a little off, and what was asked."""
    asked = [round(CENTRE_V - width / 2 + at * step, 3) for at in range(round(width / step) + 1)]
    points = [{"ua": ua, "ug1": round(bias + rng.choice((-WANDERS_V, 0.0, WANDERS_V)), 2), "ug2": 250.0,
               "ia": _ia(ua, bias)} for bias in asked for ua in UA_V]
    return points, [bias for bias in asked for _ua in UA_V]


@pytest.mark.parametrize("width, step", [(0.4, 0.04), (0.6, 0.04), (1.0, 0.04), (2.0, 0.04), (2.0, 0.1), (2.0, 0.5)])
def test_it_is_the_slope_at_the_centre_of_the_zone(width: float, step: float) -> None:
    rng = random.Random(5)
    zone = Zone(ua_min=UA_V[0], ua_max=UA_V[1], ug2=250.0,
                ug1_min=CENTRE_V - width / 2 - 0.1, ug1_max=CENTRE_V + width / 2 + 0.1)
    for _time in range(40):
        points, asked = _sweep(width, step, rng)
        _s, r = compute_sr_zone(points, zone, asked)
        assert r == pytest.approx(_r_at(CENTRE_V), rel=0.01)


def _levels(*slopes: Sequence[float]) -> Tuple[List[Dict], List[float]]:
    """Two levels of the grid, 20 V apart along the anode, the current up by
    each of *slopes* times as much."""
    points, asked = [], []
    for at, rises in enumerate(slopes):
        bias = -8.0 + at
        for ua, ia in zip(UA_V, (10.0 * (at + 1), *(10.0 * (at + 1) + 20.0 * rise for rise in rises))):
            points.append({"ua": ua, "ug1": bias, "ug2": 250.0, "ia": ia})
            asked.append(bias)
    return points, asked


ZONE = Zone(ua_min=240.0, ua_max=260.0, ug1_min=-8.0, ug1_max=-6.0, ug2=250.0)


@pytest.mark.parametrize("slopes, r", [
    (([0.010], [0.030]), 50.0),             # the mean slope, not the mean resistance (66.7)
    (([0.030], [-0.010]), 100.0),           # a level lost in the noise takes its part
    (([0.020], []), 50.0),                  # one point is no slope
    (([-0.030], [0.010]), None),            # no resistance at all
    (([], []), None)])
def test_the_slopes_are_averaged(slopes: Tuple[Sequence[float], ...], r: Optional[float]) -> None:
    points, asked = _levels(*slopes)
    _s, found = compute_sr_zone(points, ZONE, asked)
    assert found == (None if r is None else pytest.approx(r))


def test_a_point_without_its_bias_is_an_error() -> None:
    points, asked = _levels([0.01], [0.01])
    with pytest.raises(ValueError):
        compute_sr_zone(points, ZONE, asked[:-1])


@pytest.mark.parametrize("step", [0.0, 0.04, 0.1], ids=["by the corners", "by the shipped step", "by a larger one"])
def test_a_measurement_hands_over_what_it_has_asked(step: float) -> None:
    """On the simulated tester, its grid read steady and then wandering: the
    tube is the same, and so is its R."""
    found: List[float] = []
    for wanders in (0, 2):
        session = SimulatorSession()
        session.set_noise(False)
        session.insert("EL84", SpecimenSpec("the tube"))
        with virtual_timebase(session):
            link, rng = quick_link(session), random.Random(3)
            read = link.get_param

            def wandering(name: str, real: bool = False) -> int:
                raw = read(name, real=real)
                return raw + rng.choice((-wanders, 0, wanders)) if name == PARAM_UG1 and real else raw

            link.get_param = wandering
            command_heater(link, 6.3, 0.0)
            session.device.advance(60.0)
            _s, r, _k, _points, _uncertainty = measure_srk(link, SrkSettings(
                ua_min=240.0, ua_max=260.0, ug1_min=-9.0, ug1_max=-7.0, ug2=230.0, samples=1, ug1_step=step,
                calibration=CalibrationData(), uh=6.3))
            found.append(r)
    assert found[1] == pytest.approx(found[0], rel=1e-6)
