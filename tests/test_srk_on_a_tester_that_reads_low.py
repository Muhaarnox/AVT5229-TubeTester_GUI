"""S/R/K on a tester that reads its outputs a little lower than they were
told: the grid by hundredths of a volt at every point, the anode by a volt at
some. Every real one does.

The corners are verified where they are asked for, within a tolerance. Held to
the bounds of the zone to the letter, the lower ones fell out of it: no S, no
K, and R of half the corners.
"""
from __future__ import annotations

import time
from dataclasses import replace
from typing import Any, Dict, List, Tuple

import pytest

from lm19.analysis import _in_zone
from lm19.calibration import CAL_READ, CHANNEL_UA, CHANNEL_UG2, CalibrationData
from lm19.simulator.device import ReadError
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import virtual_timebase
from lm19.simulator.tube import SpecimenSpec
from lm19.srk import SrkSettings, _zone_as_verified, fit_zone_to_limits, measure_srk
from tests._sim_rig import GRID_OFF_V, quick_link, warm_up

UH_V = 6.3

PENTODE = dict(ua_min=210.0, ua_max=250.0, ug1_min=-9.0, ug1_max=-7.0, ug2=230.0)
ZONES: Dict[str, Tuple[str, Dict[str, Any]]] = {
    "a triode": ("6N6P", dict(ua_min=150.0, ua_max=200.0, ug1_min=-10.0, ug1_max=-8.0, ug2=0.0,
                              is_triode=True)),
    "a pentode": ("EL84", PENTODE),
    "a pentode, the screen tied": ("EL84", dict(PENTODE, ug1_min=-11.0, ug1_max=-9.0, ug2_track_ua=True)),
}


def _measured(tube: str, settings: SrkSettings, reads_true: bool) -> Tuple[List[float], List[Dict]]:
    """S, R and K, and the points they are of."""
    session = SimulatorSession()
    session.set_noise(False)
    session.set_ideal(reads_true)
    session.insert(tube, SpecimenSpec("the tube"))
    with virtual_timebase(session):
        link = quick_link(session)
        warm_up(session, UH_V)
        *found, points, _uncertainty = measure_srk(link, settings)
    return found, points


def _between_the_corners(points: List[Dict]) -> Tuple[float, float]:
    """S and R by their definition: the current over the grid at one anode
    voltage, the anode voltage over the current at one bias. The two slopes
    are averaged."""
    (a, b), (c, d) = (sorted((p for p in points if near(p)), key=lambda p: p["ua"]) for near in (
        lambda p: p["ug1"] == min(q["ug1"] for q in points), lambda p: p["ug1"] == max(q["ug1"] for q in points)))
    s = ((c["ia"] - a["ia"]) + (d["ia"] - b["ia"])) / 2.0 / (c["ug1"] - a["ug1"])
    slopes = [(high["ia"] - low["ia"]) / (high["ua"] - low["ua"]) for low, high in ((a, b), (c, d))]
    return s, 2.0 / sum(slopes)


@pytest.mark.parametrize("step", [0.0, 0.5], ids=["by the corners", "by a sweep of the grid"])
@pytest.mark.parametrize("name", ZONES)
def test_it_is_that_of_a_tester_that_reads_true(name: str, step: float) -> None:
    tube, zone = ZONES[name]
    settings = SrkSettings(samples=3, calibration=CalibrationData(), uh=UH_V, ug1_step=step, **zone)
    (s, r, k), points = _measured(tube, settings, reads_true=True)
    if not step:
        assert (s, r) == pytest.approx(_between_the_corners(points))
    found, points = _measured(tube, settings, reads_true=False)
    # the points do lie under the zone
    assert zone["ug1_min"] - GRID_OFF_V < min(p["ug1"] for p in points) < zone["ug1_min"]
    assert min(p["ua"] for p in points) == zone["ua_min"] - 1.0
    # (it is measured a little deeper in the bias, and one of the two anode
    # voltages is read a volt low: a fiftieth of what lies between them)
    assert found == [pytest.approx(s, rel=0.03), pytest.approx(r, rel=0.05), pytest.approx(k, rel=0.03)]


@pytest.mark.parametrize("off_by", [-3.0, 1.5, 3.0])
def test_a_correction_of_volts_does_not_keep_a_tied_screen_from_going_down(off_by: float) -> None:
    """The way into the zone of a triode connection begins with both supplies
    off: read through the correction, they stood at three volts then, and the
    measurement ended with "Ua failed to settle: target=0.0"."""
    tube, zone = ZONES["a pentode, the screen tied"]
    calibration = CalibrationData()
    session = SimulatorSession()
    session.set_noise(False)
    for channel in (CHANNEL_UA, CHANNEL_UG2):
        calibration.set_channel(channel, CAL_READ, 1.0, off_by)
    session.set_read_error(ReadError(offset={CHANNEL_UA: off_by, CHANNEL_UG2: off_by}))
    session.insert(tube, SpecimenSpec("the tube"))
    settings = SrkSettings(samples=3, calibration=calibration, uh=UH_V, pa_limit_w=12.0, pg2_limit_w=2.0,
                           ua_tolerance=1.0, ug2_tolerance=1.0, **zone)
    with virtual_timebase(session):
        link = quick_link(session)
        warm_up(session, UH_V)
        # what a run before it has left: the anode on, the screen off already
        link.set_param("Ua", 120)
        time.sleep(1.0)
        fitted = fit_zone_to_limits(link, settings)
        s, r, k, points, _uncertainty = measure_srk(link, fitted.settings)
    assert len(points) == 4 and None not in (s, r, k)
    assert max(p["ua"] for p in points) == pytest.approx(zone["ua_max"], abs=1.0)


class TestTheZoneIsThatOfTheVerifiedCorners:

    SETTINGS = SrkSettings(**PENTODE, ua_tolerance=2.0, ug1_verify_tolerance=0.1, ug2_tolerance=1.5)
    CORNER = {"ua": 250.0, "ug1": -7.0, "ug2": 230.0}

    # (what the wire loses on top of each, a step and a half; and the screen is
    # read with the anode)
    @pytest.mark.parametrize("key, bound, tolerance", [
        ("ua", 210.0, -3.5), ("ua", 250.0, 3.5), ("ug1", -9.0, -0.115), ("ug1", -7.0, 0.115),
        ("ug2", 230.0, -6.5), ("ug2", 230.0, 6.5)])
    def test_one_at_the_edge_of_its_tolerance_is_in_it(
            self, key: str, bound: float, tolerance: float) -> None:
        zone = _zone_as_verified(self.SETTINGS)
        assert _in_zone({**self.CORNER, key: bound + tolerance}, zone)
        assert not _in_zone({**self.CORNER, key: bound + 1.1 * tolerance}, zone)

    def test_a_screen_behind_the_anode_is_read_with_it(self) -> None:
        """Both a tolerance off, and apart."""
        zone = _zone_as_verified(replace(self.SETTINGS, ug2_track_ua=True, ug2_offset=-10.0))
        assert _in_zone({"ua": 247.0, "ug1": -7.0, "ug2": 243.5}, zone)
        assert not _in_zone({"ua": 247.0, "ug1": -7.0, "ug2": 244.0}, zone)
