"""The connection a record was taken in, read from the record or from its
points (``lm19.measurements``): what Compare sorts measurements by.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import pytest

from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
    SCREEN_ON_ANODE_TOLERANCE_V,
)
from lm19.measurements import (
    connection_shown_by,
    get_ug2_mode,
    is_entry_triode,
    is_ug2_track_mode,
)
from lm19.plotting.grids import RUN_MODE_KEY, tracking_offset


def _points(pairs: Sequence[Tuple[float, float]]) -> List[Dict]:
    return [{"ua": ua, "ug2": ug2} for ua, ug2 in pairs]


# (anode, screen) as they were read
ON_THE_ANODE = [(50, 50), (100, 100), (150, 150), (200, 200)]
TEN_VOLTS_OVER = [(100, 110), (150, 160), (200, 210)]
WITH_NOISE = [(10, 9.3), (10, 9.7), (10, 10.0), (20, 20.0), (20, 19.5),
              (50, 50.0), (50, 51.2), (100, 99.0), (100, 100.5), (250, 252.0)]
TWO_LEVELS = [(50, 200), (100, 200), (150, 200), (50, 250), (100, 250)]
# fifty volts under the anode: at nothing where the anode is lower, as a
# scan from 0 V sets it; and so for the most of a scan
FIFTY_UNDER = [(0, 0.0), (10, 0.4), (20, 0.0), (40, 0.0), (50, 0.3), (60, 9.6),
               (100, 49.2), (150, 100.0), (200, 151.0), (250, 199.4), (300, 250.0)]
MOSTLY_AT_NOTHING = [(ua, max(0.0, ua - 150.0)) for ua in (0, 25, 50, 75, 100, 125,
                                                           150, 200, 250)]
ONE_STRAY = [(100, 110), (150, 200), (200, 210)]
# (twenty volts over an anode taken to the 300 V the screen has as well)
AT_THE_END_OF_ITS_SUPPLY = [(ua, min(ua + 20.0, 300.0)) for ua in range(0, 301, 10)]
# (a screen of its own, read four times over with the anode at one voltage)
ONE_ANODE_VOLTAGE = [(250, 250), (250, 251), (250, 249), (250, 250), (200, 250)]


class TestTheModeOfARecord:

    @pytest.mark.parametrize("data, mode", [
        ({"scan": {"ug2_mode": TOPOLOGY_TRIODE}}, TOPOLOGY_TRIODE),
        ({"scan": {"ug2_mode": TOPOLOGY_PENTODE}}, TOPOLOGY_PENTODE),
        ({"scan": {"ug2_mode": TOPOLOGY_TRIODE_CONNECTED}}, TOPOLOGY_TRIODE_CONNECTED),
        ({"topology": TOPOLOGY_TRIODE}, TOPOLOGY_TRIODE),
        ({"topology": TOPOLOGY_TRIODE, "scan": {}}, TOPOLOGY_TRIODE),
        ({"scan": {"ug2_track_ua": True}}, TOPOLOGY_TRIODE_CONNECTED),
        ({"scan": {"ug2_track_ua": False}}, TOPOLOGY_PENTODE),
        ({"topology": TOPOLOGY_TRIODE, "scan": {"ug2_mode": TOPOLOGY_PENTODE}},
         TOPOLOGY_PENTODE),
        ({"scan": {"ug2_mode": TOPOLOGY_PENTODE, "ug2_track_ua": True}},
         TOPOLOGY_PENTODE),
        ({"scan": {}}, TOPOLOGY_PENTODE),
        ({}, TOPOLOGY_PENTODE),
        (None, TOPOLOGY_PENTODE),
    ], ids=["a triode", "a pentode", "in triode connection",
            "a triode by its kind alone", "a triode by its kind, no mode",
            "the old flag of the screen, up", "the old flag, down",
            "the mode before the kind", "the mode before the old flag",
            "a scan that says nothing", "an empty record", "no record"])
    def test_what_the_record_says(self, data: Optional[Dict], mode: str) -> None:
        entry = {} if data is None else {"data": data}
        assert get_ug2_mode(entry) == mode

    @pytest.mark.parametrize("pairs, mode", [
        (ON_THE_ANODE, TOPOLOGY_TRIODE_CONNECTED),
        (TEN_VOLTS_OVER, TOPOLOGY_TRIODE_CONNECTED),
        (WITH_NOISE, TOPOLOGY_TRIODE_CONNECTED),
        (TWO_LEVELS, TOPOLOGY_PENTODE),
        (FIFTY_UNDER, TOPOLOGY_TRIODE_CONNECTED),
    ], ids=["the screen on the anode", "ten volts over it",
            "on it, read with noise", "two levels of its own",
            "fifty volts under it, at nothing below"])
    def test_a_record_that_says_nothing_is_read_by_its_points(
            self, pairs: Sequence[Tuple[float, float]], mode: str) -> None:
        assert get_ug2_mode({"data": {"scan": {}}, "points": _points(pairs)}) == mode


@pytest.mark.parametrize("data, triode", [
    ({"topology": TOPOLOGY_TRIODE}, True),
    ({"scan": {"ug2_mode": TOPOLOGY_PENTODE}}, False),
    ({"scan": {"ug2_mode": TOPOLOGY_TRIODE_CONNECTED}}, False),
], ids=["a triode", "a pentode", "a pentode in triode connection"])
def test_only_a_tube_without_a_screen_is_a_triode(data: Dict, triode: bool) -> None:
    assert is_entry_triode({"data": data}) is triode


class TestWhetherTheScreenFollowedTheAnode:

    @pytest.mark.parametrize("pairs, follows", [
        (ON_THE_ANODE, True), (TEN_VOLTS_OVER, True), (WITH_NOISE, True),
        ([(100, 110), (100, 110), (200, 210), (200, 210)], True),
        ([(100, 110.0), (150, 160.9), (200, 210.5)], True),
        (TWO_LEVELS, False), (ONE_STRAY, True), (AT_THE_END_OF_ITS_SUPPLY, True),
        (ONE_ANODE_VOLTAGE, False),
        ([(100, 100)], False), ([], False),
        (FIFTY_UNDER, True), (MOSTLY_AT_NOTHING, True),
        ([(100, 50), (150, 100), (200, 0), (250, 200)], True),
        ([(100, 50), (150, 0), (200, 0), (250, 200)], False),
        ([(ua, 0.0) for ua in (50, 100, 150, 200)], False),
        ([(50, 0.0), (100, 0.0), (150, 0.0), (190, 6.0)], False),
    ], ids=["on the anode", "ten volts over it", "read with noise",
            "an anode voltage read twice", "within a volt",
            "two levels of its own", "one point far off", "at the end of its supply",
            "the anode where it stood", "one point",
            "no points", "under it, at nothing below",
            "under it, at nothing for the most of the scan",
            "one at nothing where the offset puts it above", "half of them so", "no screen at all",
            "no screen, one stray reading"])
    def test_by_the_points(self, pairs: Sequence[Tuple[float, float]],
                           follows: bool) -> None:
        assert is_ug2_track_mode({"data": {"scan": {}}}, _points(pairs)) is follows

    @pytest.mark.parametrize("off, follows", [(SCREEN_ON_ANODE_TOLERANCE_V, True),
                                              (SCREEN_ON_ANODE_TOLERANCE_V + 0.5, False)],
                             ids=["at the tolerance", "past it"])
    def test_how_far_from_the_offset_a_point_may_stand(self, off: float, follows: bool) -> None:
        """A screen 10 V over the anode, two points of the four read off."""
        points = _points([(ua, ua + 10.0) for ua in (100.0, 150.0, 200.0, 250.0)])
        points[2]["ug2"] += off
        points[3]["ug2"] -= off
        assert is_ug2_track_mode({"data": {"scan": {}}}, points) is follows

    @pytest.mark.parametrize("flag, pairs", [(True, TWO_LEVELS), (False, ON_THE_ANODE)],
                             ids=["it did", "it did not"])
    def test_the_record_before_the_points(
            self, flag: bool, pairs: Sequence[Tuple[float, float]]) -> None:
        entry = {"data": {"scan": {"ug2_track_ua": flag}}}
        assert is_ug2_track_mode(entry, _points(pairs)) is flag

    def test_points_without_a_record(self) -> None:
        assert is_ug2_track_mode({}, _points(ON_THE_ANODE)) is True


class TestTheConnectionOfReadings:

    @pytest.mark.parametrize("recorded, shown", [
        (TOPOLOGY_TRIODE, None), (TOPOLOGY_PENTODE, TOPOLOGY_PENTODE),
        (TOPOLOGY_TRIODE_CONNECTED, TOPOLOGY_TRIODE_CONNECTED)])
    @pytest.mark.parametrize("pairs", [ON_THE_ANODE, TWO_LEVELS], ids=["on the anode", "two levels"])
    def test_what_their_run_recorded_comes_first(
            self, pairs: Sequence[Tuple[float, float]], recorded: str, shown: Optional[str]) -> None:
        points = [{**point, RUN_MODE_KEY: recorded} for point in _points(pairs)]
        assert connection_shown_by(points) == shown

    @pytest.mark.parametrize("pairs, shown", [
        (ON_THE_ANODE, TOPOLOGY_TRIODE_CONNECTED), (AT_THE_END_OF_ITS_SUPPLY, TOPOLOGY_TRIODE_CONNECTED),
        (TWO_LEVELS, TOPOLOGY_PENTODE), (ONE_ANODE_VOLTAGE, TOPOLOGY_PENTODE),
        ([(250, 250), (251, 250)], None), ([], None)],
        ids=["on the anode", "at the end of its supply", "two levels", "the anode moved once",
             "the anode not moved", "none"])
    def test_else_they_show_it_themselves(
            self, pairs: Sequence[Tuple[float, float]], shown: Optional[str]) -> None:
        assert connection_shown_by(_points(pairs)) == shown


class TestTheOffsetOfTheScreen:

    @pytest.mark.parametrize("pairs, offset", [
        (ON_THE_ANODE, 0.0), (TEN_VOLTS_OVER, 10.0), (FIFTY_UNDER, -50.0),
        (MOSTLY_AT_NOTHING, -150.0), ([], None)],
        ids=["on the anode", "ten volts over it", "fifty under it",
             "at nothing for the most of the scan", "no points"])
    def test_is_read_where_the_screen_had_a_voltage(
            self, pairs: Sequence[Tuple[float, float]], offset: Optional[float]) -> None:
        """A screen at nothing below an anode the offset takes under zero
        says nothing of the offset: the most of a scan from 0 V read it
        as the anode turned around."""
        found = tracking_offset(_points(pairs))
        assert found == (None if offset is None else pytest.approx(offset, abs=1.0))
