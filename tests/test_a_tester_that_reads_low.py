"""What a scan gives does not hang on the last volt of a reading.

The tester of the bench is told 250 V and reads 249, is told -2.00 V and
stands at -2.07. A pentode scanned up to the voltage of its screen lost half of
its points to that: every curve began a point of the grid below the one before,
for 249 is not 250. And the current of the catalogue point was "not measured"
on a dozen of double triodes and on a 6AC7, whose curve had been taken at the
very voltage of the card.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Dict, List, Tuple

import pytest

from lm19.amplifier import slopes_at_zone_centre
from lm19.analysis import Zone
from lm19.calibration import CalibrationData
from lm19.config import LampConfig, find_lamp, load_lamps
from lm19.constants import TOPOLOGY_PENTODE, TOPOLOGY_TRIODE
from lm19.quality import compute_quality
from lm19.scan import sweepers
from lm19.scan.runner import run_scan
from lm19.scan.settings import ScanRange, ScanSettings
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import virtual_timebase
from lm19.simulator.tube import SpecimenSpec, VirtualTube
from tests._sim_rig import NO_UG2, quick_link, warm_up

# A scan of a pentode that ends at the voltage of its screen: anode, grid.
UP_TO_THE_SCREEN: Dict[str, Tuple[ScanRange, ScanRange]] = {
    "6P1P": (ScanRange(200.0, 250.0, 10.0), ScanRange(-17.5, -7.5, 1.0)),
    "EL95": (ScanRange(200.0, 250.0, 10.0), ScanRange(-14.0, -4.0, 1.0)),
    "EL84": (ScanRange(0.0, 250.0, 25.0), ScanRange(-11.0, -1.0, 1.0)),
}
# Tubes whose curve next to the one of the card is ended by the power of the
# anode short of the voltage of the card.
OF_A_SMALL_BIAS = ("ECC88", "6N1P", "E180CC", "PCL86T", "6AC7")
# ... whose anode steers the current as much, and how near to its own law the
# slope of a scan is expected; the tube is of so many times the current of its
# card.
STEEP_TRIODES = [("6N3P", 1.0, 0.08), ("ECC88", 1.0, 0.08), ("ECC88", 1.4, 0.10), ("6S19P", 1.2, 0.10),
                 ("6N30P", 1.0, 0.15), ("6N30P", 1.4, 0.15), ("ECC82", 1.4, 0.16)]


def _card(tube: str) -> LampConfig:
    return find_lamp(load_lamps(), tube)


@lru_cache(maxsize=None)
def _scan(tube: str, ideal: bool, strength: float = 1.0) -> List[Dict]:
    """The points of a tube - of so many times the current of its card -
    under the limits of the card, with the fields the window offers for it or
    those of ``UP_TO_THE_SCREEN``."""
    card = _card(tube)
    if tube in UP_TO_THE_SCREEN:
        ua, ug1 = UP_TO_THE_SCREEN[tube]
    else:
        anode, grid = card.ranges["ua"], card.ranges["ug1"]
        ua, ug1 = ScanRange(anode.min, anode.max, 10.0), ScanRange(-grid.max, -grid.min, 1.0)
    session = SimulatorSession()
    session.insert(tube, SpecimenSpec("T", gm_scale=strength))
    session.set_ideal(ideal)
    with virtual_timebase(session):
        link = quick_link(session)
        warm_up(session, card.uh, 0.0 if card.uh else card.ih)
        points = run_scan(link, ScanSettings(
            ua=ua, ug1=ug1, ug2=NO_UG2 if card.is_triode else ScanRange(card.ug2, card.ug2, 10.0),
            uh=card.uh, ih=0.0 if card.uh else card.ih, an=card.measuring_anode,
            is_triode=card.is_triode, calibration=CalibrationData(), ia_max_ma=180.0,
            pa_max_w=card.pa_max, pa_over_pct=20.0, pig2_max_w=card.pig2_max or 0.0, pig2_over_pct=20.0))
    for point in points:
        point["series_id"] = 0
    return points


def _law(tube: str, ug1: float, below: float = 0.0, strength: float = 1.0) -> float:
    """The anode current of the same tube at the voltages of its card - the
    anode so many volts ``below`` it - but for the grid: by its own law, with
    nothing read."""
    card = _card(tube)
    occupant = VirtualTube(tube, SpecimenSpec("T", gm_scale=strength), load_lamps())
    return occupant.currents(ua=card.ua - below, ug1=ug1, ug2=0.0 if card.is_triode else card.ug2, uh=card.uh,
                             ih=0.0 if card.uh else card.ih, anode=card.measuring_anode)[0]


def _slope_of_the_scan(tube: str, strength: float = 1.0) -> float:
    """The slope a scan gives at the point of the card, as a share of that of
    the tube there. The point is the end of the scan of its curve: the zone it
    is read in lies below it."""
    card, deep = _card(tube), 10.0
    read = slopes_at_zone_centre(_scan(tube, False, strength), Zone(
        ua_min=card.ua - deep, ua_max=card.ua, ug1_min=card.ug1 - 0.2, ug1_max=card.ug1 + 0.2,
        ug2=0.0 if card.is_triode else card.ug2))
    above, under = (_law(tube, card.ug1 + step, deep / 2.0, strength) for step in (0.05, -0.05))
    return read.s * 0.1 / (above - under)


@pytest.mark.parametrize("tube", UP_TO_THE_SCREEN)
class TestAScanThatEndsAtTheScreen:

    def test_it_has_the_points_an_ideal_tester_gives(self, tube: str) -> None:
        ideal, read_low = (len(_scan(tube, ideal=ideal)) for ideal in (True, False))
        assert read_low >= ideal - 2 > 30

    def test_the_slope_at_the_point_of_the_card_comes_out(self, tube: str) -> None:
        assert _slope_of_the_scan(tube) == pytest.approx(1.0, abs=0.12)


@pytest.mark.parametrize("tube, strength, within", STEEP_TRIODES)
def test_the_slope_of_a_triode_comes_out(tube: str, strength: float, within: float) -> None:
    """The power of its anode ends its curves one short of the other, those of
    a strong tube before the point of the card. Read as if the shorter of two
    went on flat, the slope came out at half of itself."""
    assert _slope_of_the_scan(tube, strength) == pytest.approx(1.0, abs=within)


@pytest.mark.parametrize("ua, ug1, forecast", [
    pytest.param(ScanRange(0.0, 250.0, 25.0), ScanRange(-11.0, -1.0, 1.0), True, id="the way down alone"),
    pytest.param(ScanRange(0.0, 300.0, 10.0), ScanRange(-9.0, -5.0, 1.0), False, id="a reading over the limit")])
def test_the_next_curve_begins_by_what_the_anode_was_told(
        ua: ScanRange, ug1: ScanRange, forecast: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """... on the one before, however that one ended. By what it read there it
    began a point of the grid lower, and each after it lower again."""
    begun, index = [], sweepers._grid_idx_at_or_below
    monkeypatch.setattr(sweepers, "_grid_idx_at_or_below", lambda told, grid: begun.append(told) or index(told, grid))
    if not forecast:
        # (it sees no limit coming: the curve ends on the reading past it)
        monkeypatch.setattr(sweepers, "crossing", lambda *_a, **_k: None)
    monkeypatch.setitem(UP_TO_THE_SCREEN, "EL84", (ua, ug1))
    _scan.__wrapped__("EL84", ideal=False)
    assert len(begun) >= 4 and all(told % ua.step == 0.0 for told in begun), begun


@pytest.mark.parametrize("tube", OF_A_SMALL_BIAS)
def test_the_current_at_the_point_of_the_card_is_known(tube: str) -> None:
    card = _card(tube)
    told = compute_quality(_scan(tube, ideal=False), card, {"s": None, "r": None, "k": None},
                           mode=TOPOLOGY_TRIODE if card.is_triode else TOPOLOGY_PENTODE)
    assert told.current_ma == pytest.approx(_law(tube, card.ug1), rel=0.05)
