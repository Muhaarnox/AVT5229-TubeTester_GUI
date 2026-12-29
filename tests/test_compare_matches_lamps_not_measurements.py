"""Compare matches lamps by their curves — in every connection, and a
lamp only once.

Three things the matching of curves got wrong on a shelf of real
measurements:

* A pentode measured with its screen tied to the anode reads another
  screen voltage at every point. With a curve told by its pair of grid
  and screen voltage, each point was a curve of its own: no two
  measurements shared one, and nothing was ever matched.
* A lamp measured several times was matched measurement by measurement,
  and turned up in several pairs at once.
* A group of four was dropped whole as soon as one of its four could
  not be compared with another.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pytest

from PySide6.QtWidgets import QApplication, QMessageBox

import app.compare_dialogs as compare_dialogs
import app.compare_matching as compare_matching
from app.compare_tab import CompareTab
from i18n_setup import t
from lm19 import tube_matching
from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
)
from lm19.label_formats import WARNING_MARK
from lm19.quality import AMP_CLASS_AB, AMP_CLASSES
from lm19.tube_matching import (
    build_curve_distance_matrix,
    build_curve_distance_row,
    curve_points,
    curve_section_spreads,
    match_curves,
    one_per_lamp,
)
from tests._match_shelf import distance_of_curves

pytestmark = [pytest.mark.smoke_ui]

TUBE = "EL84"
GRIDS_V = (-12.0, -10.0, -8.0, -6.0, -4.0)
ANODES_V = tuple(25.0 * k for k in range(1, 13))
MU = 19.0
PERVEANCE = 1.6
# what a screen channel reads beside the voltage it was set to
SCREEN_JITTER_V = (0.3, -0.2, 0.0, 0.1, -0.3)
INF = float("inf")


def _ia(ua: float, ug1: float, scale: float) -> float:
    drive = ua / MU + ug1
    return scale * PERVEANCE * drive ** 1.5 if drive > 0 else 0.0


def _tied_points(scale: float = 1.0, offset: float = 0.0) -> List[Dict]:
    """A pentode with its screen on the anode: the screen reads the
    anode voltage, give or take, at every point."""
    points = []
    for row, ug1 in enumerate(GRIDS_V):
        for column, ua in enumerate(ANODES_V):
            jitter = SCREEN_JITTER_V[(row + column) % len(SCREEN_JITTER_V)]
            points.append({"ua": ua, "ug1": ug1, "ug2": ua + offset + jitter,
                           "ia": _ia(ua, ug1, scale), "ig2": 0.1})
    return points


def _own_screen_points(scale: float = 1.0, level: float = 250.0,
                       ) -> List[Dict]:
    return [{"ua": ua, "ug1": ug1, "ug2": level,
             "ia": _ia(level, ug1, scale) * ua / (ua + 40.0), "ig2": 0.5}
            for ug1 in GRIDS_V for ua in ANODES_V]


def _by_the_grid(points: List[Dict]) -> List[Dict]:
    """What tells such a curve from another: the screen reads the anode."""
    return [{name: value for name, value in point.items() if name != "ug2"} for point in points]


# two tubes whose currents differ by four per cent at every point
APART_PCT = distance_of_curves(_by_the_grid(_tied_points()), _by_the_grid(_tied_points(1.04)), AMP_CLASS_AB)


def _entry(lamp_id: str, points: List[Dict], *, mode: Optional[str] = None,
           when: str = "2026-03-01T10:00:00", tube: str = TUBE,
           section: Optional[int] = None) -> Dict:
    scan: Dict[str, Any] = {}
    if mode is not None:
        scan["ug2_mode"] = mode
    if section is not None:
        scan["an"] = section
    return {"lamp_id": lamp_id, "lamp_type": tube, "name": lamp_id,
            "timestamp": when, "points": points, "data": {"scan": scan}}


def _tied(lamp_id: str, scale: float = 1.0, offset: float = 0.0,
          **more: Any) -> Dict:
    return _entry(lamp_id, _tied_points(scale, offset),
                  mode=TOPOLOGY_TRIODE_CONNECTED, **more)


def _distances(entries: Sequence[Dict]) -> Tuple[float, float, Any, Any]:
    """The distance of the first two entries by the matrix and by its
    row twin, with what each recorded of the pair."""
    matrix, of_matrix = build_curve_distance_matrix(list(entries))
    row, of_row = build_curve_distance_row(list(entries), anchor_idx=0)
    return matrix[0][1], row[1], of_matrix[(0, 1)], of_row[(0, 1)]


def _scan(scale: float, knee_v: float, step_v: float, pa_max: float,
          grids: Sequence[float] = GRIDS_V) -> List[Dict]:
    """A pentode on two levels of its screen, every curve up to the limit of
    its anode: the more it draws the shorter it is."""
    return [{"ua": ua, "ug1": ug1, "ug2": level, "ia": ia, "ig2": 0.5}
            for level in (200.0, 250.0) for ug1 in grids
            for ua in (step_v * k for k in range(1, int(300.0 / step_v) + 1))
            for ia in [_ia(level, ug1, scale) * ua / (ua + knee_v)] if ua * ia <= pa_max * 1000.0]


class TestTheDistanceItself:

    @pytest.mark.parametrize("amp_class", AMP_CLASSES)
    def test_is_the_difference_of_the_currents_along_the_curves(self, amp_class: str) -> None:
        """... of two tubes that differ in their knee and in their strength,
        measured in other steps, one of them on a grid more. (The program
        reads a short curve closer than a long one: a per cent or two.)"""
        one = _entry("a", _scan(1.0, 30.0, 10.0, 12.0), mode=TOPOLOGY_PENTODE)
        other = _entry("b", _scan(1.1, 45.0, 12.0, 12.0, GRIDS_V[1:]), mode=TOPOLOGY_PENTODE)
        [[_same, by_matrix], _row], _info = build_curve_distance_matrix([one, other], amp_class=amp_class)
        assert by_matrix == pytest.approx(
            distance_of_curves(one["points"], other["points"], amp_class), rel=0.03)

    def test_depends_on_the_class(self) -> None:
        """The control: the three are told apart by such a pair."""
        one, other = _scan(1.0, 30.0, 10.0, 12.0), _scan(1.1, 45.0, 12.0, 12.0)
        found = sorted(distance_of_curves(one, other, amp_class) for amp_class in AMP_CLASSES)
        assert found[1] > 1.05 * found[0] and found[2] > 1.05 * found[1]


class TestCurvesOfAScreenThatFollowsTheAnode:

    def test_two_tubes_are_compared_on_all_the_points_they_share(
            self) -> None:
        by_matrix, by_row, info, info_row = _distances(
            [_tied("a"), _tied("b", 1.04)])
        # four per cent apart at every point
        assert by_matrix == pytest.approx(APART_PCT, rel=0.02)
        assert by_row == pytest.approx(by_matrix)
        assert info.n_points >= 45 and info_row.n_points == info.n_points
        assert info.low_overlap is False

    def test_read_as_curves_of_grid_and_screen_they_share_none(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The control: the same two measurements with the screen
        readings left in."""
        monkeypatch.setattr("lm19.curve_matching.curve_points",
                            lambda entry: entry["points"])
        by_matrix, by_row, info, _info_row = _distances(
            [_tied("a"), _tied("b", 1.04)])
        assert math.isinf(by_matrix) and math.isinf(by_row)
        assert info.n_points < 10

    def test_a_scan_that_does_not_record_its_mode_is_told_by_its_points(
            self) -> None:
        bare = [_entry("a", _tied_points()),
                _entry("b", _tied_points(1.04))]
        by_matrix, by_row, info, _info_row = _distances(bare)
        assert by_matrix == pytest.approx(APART_PCT, rel=0.02)
        assert by_row == pytest.approx(by_matrix)
        assert info.n_points >= 45

    def test_the_screen_readings_are_left_out_of_such_a_curve_only(
            self) -> None:
        tied = _tied("a")
        seen = curve_points(tied)
        assert len(seen) == len(tied["points"])
        assert all("ug2" not in point for point in seen)
        assert all(set(point) == {"ua", "ug1", "ia", "ig2"}
                   for point in seen)
        # the measurement itself keeps what it read
        assert all("ug2" in point for point in tied["points"])
        # a screen with a supply of its own is part of what a curve is
        own = _entry("b", _own_screen_points(), mode=TOPOLOGY_PENTODE)
        assert curve_points(own) is own["points"]
        # a tube without a screen reads an unused channel there
        none = _entry("c", _tied_points(), mode=TOPOLOGY_TRIODE)
        assert all("ug2" not in point for point in curve_points(none))

    def test_two_levels_of_a_screen_of_its_own_stay_two_families(
            self) -> None:
        """Left out there, the levels would fold into one curve per
        grid bias."""
        low = _entry("a", _own_screen_points(level=200.0),
                     mode=TOPOLOGY_PENTODE)
        high = _entry("b", _own_screen_points(level=250.0),
                      mode=TOPOLOGY_PENTODE)
        by_matrix, by_row, _info, _info_row = _distances([low, high])
        assert math.isinf(by_matrix) and math.isinf(by_row)


class TestMeasurementsThatAreNotOfOneFamily:

    def test_screens_at_different_distances_from_the_anode(self) -> None:
        by_matrix, by_row, info, info_row = _distances(
            [_tied("a"), _tied("b", offset=-50.0)])
        assert math.isinf(by_matrix) and math.isinf(by_row)
        # never compared — not "too few points in common"
        for told in (info, info_row):
            assert told.n_points == 0 and told.low_overlap is False

    def test_a_few_volts_between_the_distances_are_the_same_distance(
            self) -> None:
        by_matrix, by_row, info, _info_row = _distances(
            [_tied("a"), _tied("b", 1.04, offset=-4.0)])
        assert by_matrix == pytest.approx(APART_PCT, rel=0.02)
        assert by_row == pytest.approx(by_matrix)
        assert info.n_points >= 45

    def test_the_two_ends_of_the_tolerance(self) -> None:
        """The distance is the median over the points, so the jitter of
        the readings does not move it: 5 V apart is still one distance,
        6 V is another."""
        within, _row, _info, _info_row = _distances(
            [_tied("a"), _tied("b", offset=5.0)])
        beyond, _row, _info, _info_row = _distances(
            [_tied("a"), _tied("b", offset=6.0)])
        assert not math.isinf(within) and math.isinf(beyond)

    def test_a_true_triode_and_a_pentode_wired_as_one(self) -> None:
        """Both are told by their grid bias alone, and their curves here
        are the same curves: only the connection keeps them apart."""
        triode = _entry("a", _tied_points(), mode=TOPOLOGY_TRIODE)
        by_matrix, by_row, info, info_row = _distances([triode, _tied("b")])
        assert math.isinf(by_matrix) and math.isinf(by_row)
        for told in (info, info_row):
            assert told.n_points == 0 and told.low_overlap is False

    def test_two_true_triodes_are_compared(self) -> None:
        one = _entry("a", _tied_points(), mode=TOPOLOGY_TRIODE)
        other = _entry("b", _tied_points(1.04), mode=TOPOLOGY_TRIODE)
        by_matrix, by_row, _info, _info_row = _distances([one, other])
        assert by_matrix == pytest.approx(APART_PCT, rel=0.02)
        assert by_row == pytest.approx(by_matrix)


# ── a lamp is matched once ─────────────────────────────────────────────

EARLY, LATER, LATEST = ("2026-01-05T09:00:00", "2026-02-11T18:30:00",
                        "2026-03-20T08:15:00")


class TestALampStandsByItsLatestMeasurement:

    def test_of_several_measurements_the_latest_is_kept(self) -> None:
        middle = _tied("a", when=LATER)
        newest = _tied("a", when=LATEST)
        oldest = _tied("a", when=EARLY)
        other = _tied("b", when=EARLY)
        kept, left_out, _short = one_per_lamp([middle, newest, other, oldest])
        assert [id(e) for e in kept] == [id(newest), id(other)]
        assert [id(e) for e in left_out] == [id(middle), id(oldest)]

    @pytest.mark.parametrize("taken, stands", [
        ([(ua, -7.3) for ua in range(50, 300, 50)] * 2, False),     # by hand, twice down one curve
        ([(ua, ug1) for ug1 in (-7.3, -6.3) for ua in range(50, 300, 50)], True)])
    def test_points_too_few_to_be_matched_stand_for_nobody(
            self, taken: List[Tuple[float, float]], stands: bool) -> None:
        """Two points of the Manual tab saved after a scan of 2027 stood for
        the lamp: it was left without a pair, and others got one another."""
        scan = _entry("a", _own_screen_points()[:36], mode=TOPOLOGY_PENTODE, when=EARLY)
        by_hand = _entry("a", [{"ua": float(ua), "ug1": ug1, "ug2": 250.0, "ia": 0.1 * ua, "ig2": 5.0}
                               for ua, ug1 in taken], mode=TOPOLOGY_PENTODE, when=LATEST)
        kept, left_out, _short = one_per_lamp([scan, by_hand])
        assert (kept, left_out) == (([by_hand], [scan]) if stands else ([scan], [by_hand]))
        # (asked for fewer shared points, the later one can be matched as well)
        assert one_per_lamp([scan, by_hand], min_overlap=2) == ([by_hand], [scan], [])
        # alone it stands for its lamp, to be named among those left over
        assert one_per_lamp([by_hand]) == ([by_hand], [], [])

    def test_the_order_of_the_entries_is_kept(self) -> None:
        entries = [_tied(name, when=LATER) for name in ("c", "a", "b")]
        kept, left_out, _short = one_per_lamp(entries)
        assert [e["lamp_id"] for e in kept] == ["c", "a", "b"]
        assert left_out == []

    def test_each_section_of_a_double_tube_stands_for_itself(self) -> None:
        first_old = _tied("d", when=EARLY, section=1)
        first_new = _tied("d", when=LATEST, section=1)
        second = _tied("d", when=LATER, section=2)
        kept, left_out, _short = one_per_lamp([first_old, second, first_new])
        assert [id(e) for e in kept] == [id(second), id(first_new)]
        assert [id(e) for e in left_out] == [id(first_old)]

    def test_a_file_that_names_no_section_is_of_the_same_single_tube(
            self) -> None:
        """Older files name no section; newer ones of a tube with one
        section name the first. It is one lamp all the same."""
        unnamed_old = _tied("a", when=EARLY)
        named_new = _tied("a", when=LATEST, section=1)
        named_older = _tied("a", when=LATER, section=1)
        kept, left_out, _short = one_per_lamp(
            [unnamed_old, named_new, named_older])
        assert [id(e) for e in kept] == [id(named_new)]
        assert len(left_out) == 2
        # and the other way round: the file without a section is newer
        unnamed_new = _tied("b", when=LATEST)
        named_old = _tied("b", when=EARLY, section=1)
        kept, left_out, _short = one_per_lamp([named_old, unnamed_new])
        assert [id(e) for e in kept] == [id(unnamed_new)]
        assert [id(e) for e in left_out] == [id(named_old)]

    def test_of_a_double_tube_a_file_that_names_no_section_is_left_out(
            self) -> None:
        """It cannot be given to either section — and it is not a third
        one."""
        first = _tied("d", when=EARLY, section=1)
        second = _tied("d", when=EARLY, section=2)
        unnamed = _tied("d", when=LATEST)
        kept, left_out, _short = one_per_lamp([unnamed, first, second])
        assert [id(e) for e in kept] == [id(first), id(second)]
        assert [id(e) for e in left_out] == [id(unnamed)]

    def test_asked_about_such_a_file_stands_for_itself_all_the_same(
            self) -> None:
        first = _tied("d", when=EARLY, section=1)
        second = _tied("d", when=EARLY, section=2)
        unnamed = _tied("d", when=LATEST)
        kept, left_out, _short = one_per_lamp([unnamed, first, second],
                                         keep=unnamed)
        assert [id(e) for e in kept] == [id(unnamed), id(first), id(second)]
        assert left_out == []

    def test_a_double_tube_in_one_connection_is_not_one_in_another(
            self) -> None:
        """Two sections were measured as a pentode; the one measurement
        with the screen on the anode names none and is still a lamp."""
        as_pentode = [
            _entry("d", _own_screen_points(), mode=TOPOLOGY_PENTODE,
                   when=EARLY, section=section) for section in (1, 2)]
        tied = _tied("d", when=LATER)
        kept, left_out, _short = one_per_lamp(as_pentode + [tied])
        assert len(kept) == 3 and left_out == []

    def test_the_section_is_read_where_the_measurement_keeps_it(
            self) -> None:
        """A scan keeps the section it was taken on with its settings, a
        Health measurement with its conditions."""
        def of_health(section: int, when: str) -> Dict:
            entry = _tied("d", when=when)
            entry["data"] = {"conditions": {"an": section}}
            return entry

        first_old, first_new = of_health(1, EARLY), of_health(1, LATEST)
        second = of_health(2, LATER)
        kept, left_out, _short = one_per_lamp([first_old, second, first_new])
        assert [id(e) for e in kept] == [id(second), id(first_new)]
        assert [id(e) for e in left_out] == [id(first_old)]

    def test_each_connection_of_a_tube_stands_for_itself(self) -> None:
        as_pentode = _entry("e", _own_screen_points(),
                            mode=TOPOLOGY_PENTODE, when=EARLY)
        as_triode = _tied("e", when=LATEST)
        kept, left_out, _short = one_per_lamp([as_pentode, as_triode])
        assert len(kept) == 2 and left_out == []

    def test_so_does_each_distance_its_screen_followed_the_anode_at(self) -> None:
        """By the last scan alone, with its screen 25 V below the anode, a lamp
        was left without the pair its scan with the screen on the anode had."""
        on_the_anode, below = _tied("a", when=EARLY), _tied("a", offset=-25.0, when=LATEST)
        kept, left_out, _short = one_per_lamp([on_the_anode, below])
        assert len(kept) == 2 and left_out == []
        # (a volt or two is the tester, not another distance)
        again = _tied("a", offset=-2.0, when=LATER)
        kept, left_out, _short = one_per_lamp([on_the_anode, again, below])
        assert [id(e) for e in kept] == [id(again), id(below)] and left_out == [on_the_anode]

    def test_the_same_number_on_a_tube_of_another_type_is_another_lamp(
            self) -> None:
        kept, left_out, _short = one_per_lamp([
            _tied("L1", when=EARLY), _tied("L1", when=LATEST, tube="6P14P")])
        assert len(kept) == 2 and left_out == []

    def test_an_entry_that_names_no_lamp_stands_for_itself(self) -> None:
        nameless = [_tied("", when=EARLY), _tied("", when=LATEST)]
        kept, left_out, _short = one_per_lamp(nameless)
        assert len(kept) == 2 and left_out == []

    def test_of_two_taken_at_one_moment_the_first_given_is_kept(
            self) -> None:
        one, other = _tied("a", when=LATER), _tied("a", when=LATER)
        kept, left_out, _short = one_per_lamp([one, other])
        assert kept[0] is one and left_out[0] is other

    def test_the_measurement_asked_about_stands_whatever_its_date(
            self) -> None:
        asked = _tied("a", when=EARLY)
        newest = _tied("a", when=LATEST)
        other_old = _tied("b", when=EARLY)
        other_new = _tied("b", when=LATEST)
        kept, left_out, _short = one_per_lamp(
            [newest, asked, other_old, other_new], keep=asked)
        assert [id(e) for e in kept] == [id(asked), id(other_new)]
        assert [id(e) for e in left_out] == [id(newest), id(other_old)]


class TestAShortScanDoesNotReplaceAFullOne:
    """Three curves at one screen voltage, taken to look at the tube once more,
    stood for a lamp with a scan of 1891 points: it was given another partner."""

    FULL = len(_tied_points())

    @staticmethod
    def _of_points(count: int, when: str, **more: Any) -> Dict:
        return _entry("a", _tied_points()[:count], mode=TOPOLOGY_TRIODE_CONNECTED, when=when, **more)

    @pytest.mark.parametrize("points, stands", [(15, True), (14, False)])
    def test_a_quarter_of_the_fullest_is_the_least(self, points: int, stands: bool) -> None:
        assert self.FULL == 60 and tube_matching.FAR_SHORTER_TIMES == 4
        full, short = self._of_points(self.FULL, EARLY), self._of_points(points, LATEST)
        for given in ([full, short], [short, full]):
            kept, left_out, too_short = one_per_lamp(given)
            assert kept == ([short] if stands else [full])
            assert left_out == ([full] if stands else [short])
            assert too_short == ([] if stands else [(full, [short])])

    def test_of_the_full_ones_the_latest_stands_not_the_fullest(self) -> None:
        fullest, good, short, shorter = (
            self._of_points(count, when) for count, when in
            ((self.FULL, EARLY), (40, LATER), (14, "2026-03-01T09:00:00"), (11, LATEST)))
        kept, _left_out, too_short = one_per_lamp([shorter, good, fullest, short])
        assert kept == [good]
        assert too_short == [(good, [short, shorter])]

    def test_a_record_that_cannot_be_matched_does_not_say_how_long_a_scan_is(self) -> None:
        """A few voltages read over and over are no curves, however many the points."""
        over_and_over = _entry("a", [{"ua": ua, "ug1": -8.0, "ug2": ua, "ia": 0.1 * ua} for ua in (50.0, 100.0)] * 60,
                               mode=TOPOLOGY_TRIODE_CONNECTED, when=EARLY)
        scan = self._of_points(24, LATER)
        shorter = self._of_points(12, LATEST)
        assert one_per_lamp([over_and_over, scan]) == ([scan], [over_and_over], [])
        assert one_per_lamp([over_and_over, scan, shorter])[0] == [shorter]

    def test_each_section_goes_by_its_own_scans(self) -> None:
        first, first_short = self._of_points(self.FULL, EARLY, section=1), self._of_points(14, LATEST, section=1)
        second_short = self._of_points(14, LATEST, section=2)
        kept, left_out, too_short = one_per_lamp([first, first_short, second_short])
        assert (kept, left_out, too_short) == ([first, second_short], [first_short], [(first, [first_short])])

    def test_the_one_asked_about_stands_however_short_and_nothing_is_said_of_it(self) -> None:
        full, short = self._of_points(self.FULL, EARLY), self._of_points(14, LATEST)
        assert one_per_lamp([full, short], keep=short) == ([short], [full], [])
        assert one_per_lamp([full, short], keep=full) == ([full], [short], [])

    def test_nor_does_it_stand_for_its_section_in_the_column_of_the_spreads(self) -> None:
        """... which are those of the match: 4 per cent here, and none by the
        short scan, a piece of the other section's own curves."""
        one = self._of_points(self.FULL, EARLY, section=1)
        other = _tied("a", 1.04, when=EARLY, section=2)
        short = self._of_points(14, LATEST, section=2)
        assert curve_section_spreads([one, other, short])[id(one)] == pytest.approx(APART_PCT, rel=0.02)


class TestCompareMatchesEachLampOnce:

    @pytest.fixture
    def tab(self, qapp: QApplication,
            monkeypatch: pytest.MonkeyPatch) -> CompareTab:
        monkeypatch.setattr(QMessageBox, "information",
                            staticmethod(lambda *_a, **_k: None))
        monkeypatch.setattr(QMessageBox, "warning",
                            staticmethod(lambda *_a, **_k: None))
        tab = CompareTab()
        yield tab
        tab.close()

    @staticmethod
    def _shelf() -> List[Dict]:
        """Three lamps; the first measured three times, its latest
        measurement the one nearest to the second lamp."""
        return [_tied("a", 1.30, when=EARLY), _tied("b", 1.00, when=LATER),
                _tied("a", 1.20, when=LATER), _tied("c", 1.25, when=LATER),
                _tied("a", 1.02, when=LATEST)]

    def _show(self, tab: CompareTab, entries: List[Dict]) -> None:
        for entry in entries:
            tab.add_entry(entry)
        tab.rows.render()

    def test_the_groups_are_made_of_one_measurement_per_lamp(
            self, tab: CompareTab) -> None:
        shelf = self._shelf()
        self._show(tab, shelf)
        tab.matching.run(source="all")
        matched = tab.matching.entries
        assert [id(e) for e in matched] == [id(shelf[1]), id(shelf[3]),
                                            id(shelf[4])]
        result = tab.matching.result
        assert result is not None
        in_groups = [matched[r.entry["_index"]]["lamp_id"]
                     for group in result.groups for r in group.records]
        assert sorted(in_groups) == ["a", "b"]
        assert len(in_groups) == len(set(in_groups))

    def test_a_few_points_by_hand_do_not_put_a_lamp_out(self, tab: CompareTab) -> None:
        """... however few shared points were asked for; and they are no older
        measurement of it."""
        by_hand = _entry("a", _tied_points()[:3], mode=TOPOLOGY_TRIODE_CONNECTED, when=LATEST)
        self._show(tab, [_tied("a", when=EARLY), _tied("b", 1.02, when=EARLY), by_hand])
        shelf = tab.rows.entries
        tab.matching.run(source="all")
        assert [id(e) for e in tab.matching.entries] == [id(shelf[0]), id(shelf[1])]
        assert len(tab.matching.result.groups) == 1
        assert (tab.matching.without_curves, tab.matching.left_out) == (1, 0)
        # (they can be matched then, but they are no more of a scan)
        tab.matching.min_overlap_spin.setValue(3)
        tab.matching.run(source="all")
        assert [id(e) for e in tab.matching.entries] == [id(shelf[0]), id(shelf[1])]
        assert (tab.matching.without_curves, tab.matching.left_out) == (0, 0)
        assert tab.matching.too_short == [(shelf[0], [shelf[2]])]

    def test_nor_do_they_stand_for_the_section_they_were_taken_on(self) -> None:
        one, other = (_tied("d", scale, when=EARLY, section=section) for section, scale in ((1, 1.0), (2, 1.04)))
        by_hand = _entry("d", _tied_points()[:2], mode=TOPOLOGY_TRIODE_CONNECTED, when=LATEST, section=2)
        spreads = curve_section_spreads([one, other, by_hand])
        assert spreads[id(one)] == spreads[id(other)] == pytest.approx(APART_PCT, rel=0.02)
        assert id(by_hand) not in spreads

    def test_matched_measurement_by_measurement_the_lamp_is_in_two_pairs(
            self, tab: CompareTab,
            monkeypatch: pytest.MonkeyPatch) -> None:
        """The control: with every measurement left in, lamp "a" pairs
        with "b" by one measurement and with "c" by another."""
        monkeypatch.setattr(compare_matching, "one_per_lamp",
                            lambda entries, **_how: (list(entries), [], []))
        self._show(tab, self._shelf())
        tab.matching.run(source="all")
        matched = tab.matching.entries
        result = tab.matching.result
        assert result is not None
        in_groups = [matched[r.entry["_index"]]["lamp_id"]
                     for group in result.groups for r in group.records]
        assert in_groups.count("a") == 2

    def test_the_summary_says_how_many_measurements_were_left_out(
            self, tab: CompareTab) -> None:
        self._show(tab, self._shelf())
        tab.matching.run(source="all")
        assert t("compare.match_Older_left_out", count=2) in (
            tab.matching.summary_text.toPlainText())

    def test_it_names_the_lamps_that_stand_by_a_fuller_scan(self, tab: CompareTab) -> None:
        """... a line each, and counts the short ones among no older ones."""
        shorter, short = (_entry("a", _tied_points(1.30)[:count], mode=TOPOLOGY_TRIODE_CONNECTED, when=when)
                          for count, when in ((11, "2026-03-01T10:00:00"), (14, LATEST)))
        self._show(tab, [_tied("a", when=EARLY), _tied("a", when=LATER), _tied("b", 1.02, when=EARLY), short, shorter])
        shelf = tab.rows.entries
        tab.matching.run(source="all")
        assert [id(e) for e in tab.matching.entries] == [id(shelf[1]), id(shelf[2])]
        said = tab.matching.summary_text.toPlainText()
        assert t("compare.match_Fuller_taken", lamp="a", when="2026-02-11 18:30", points=60,
                 count=2, latest="2026-03-20 08:15", short=14, times=4) in said
        assert t("compare.match_Older_left_out", count=1) in said
        assert (tab.matching.left_out, tab.matching.without_curves) == (1, 0)
        tab.matching.clear()
        assert tab.matching.too_short == []

    @pytest.mark.parametrize("sections, named", [
        (tube_matching.SECTIONS_BOTH, "d · 2"), (tube_matching.SECTIONS_MEAN, "d · 2"),
        (tube_matching.SECTIONS_SECOND, "d"), (tube_matching.SECTIONS_FIRST, None)])
    def test_of_a_double_tube_it_names_the_section(
            self, tab: CompareTab, sections: str, named: Optional[str]) -> None:
        """... unless one alone is matched; and says nothing of the one that
        is not."""
        short = _entry("d", _tied_points()[:14], mode=TOPOLOGY_TRIODE_CONNECTED, when=LATEST, section=2)
        self._show(tab, [_tied("d", when=EARLY, section=1), _tied("d", when=EARLY, section=2), short,
                         _tied("e", 1.02, when=EARLY, section=1), _tied("e", 1.02, when=EARLY, section=2)])
        tab.matching.sections_combo.setCurrentIndex(tab.matching.sections_combo.findData(sections))
        tab.matching.run(source="all")
        said = [line for line in tab.matching.summary_text.toPlainText().splitlines()
                if "2026-03-20 08:15" in line]
        assert said == ([] if named is None else [WARNING_MARK + " " + t(
            "compare.match_Fuller_taken", lamp=named, when="2026-01-05 09:00", points=60,
            count=1, latest="2026-03-20 08:15", short=14, times=4)])

    def test_with_one_measurement_a_lamp_it_says_nothing_of_it(
            self, tab: CompareTab) -> None:
        self._show(tab, [_tied("a"), _tied("b", 1.02), _tied("c", 1.05)])
        tab.matching.run(source="all")
        text = tab.matching.summary_text.toPlainText()
        assert text and "%{count}" not in text
        assert t("compare.match_Older_left_out", count=0) not in text
        assert tab.matching.left_out == 0

    def test_clearing_the_match_forgets_the_count(
            self, tab: CompareTab) -> None:
        self._show(tab, self._shelf())
        tab.matching.run(source="all")
        assert tab.matching.left_out == 2
        tab.matching.clear()
        assert tab.matching.left_out == 0

    def test_two_lamps_left_after_the_older_measurements_can_be_matched(
            self, tab: CompareTab) -> None:
        """Four measurements of two lamps are still two lamps."""
        self._show(tab, [_tied("a", when=EARLY), _tied("a", when=LATEST),
                         _tied("b", 1.02, when=EARLY),
                         _tied("b", 1.03, when=LATEST)])
        tab.matching.run(source="all")
        assert tab.matching.result is not None
        assert len(tab.matching.result.groups) == 1
        assert tab.matching.left_out == 2

    def test_similar_lamps_are_looked_for_from_the_measurement_clicked(
            self, tab: CompareTab) -> None:
        """The oldest measurement of "a" is asked about: it stands for
        its lamp, and the other lamps come by their latest."""
        shelf = self._shelf() + [_tied("b", 1.50, when=EARLY)]
        self._show(tab, shelf)
        tab.matching.find_similar(0)
        matched = tab.matching.entries
        result = tab.matching.result
        assert result is not None
        assert matched[result.anchor_idx] is shelf[0]
        assert [e["lamp_id"] for e in matched].count("a") == 1
        assert shelf[1] in matched and shelf[5] not in matched
        assert tab.matching.left_out == 3


class TestTheDeltaOfTwoMeasurementsShown:

    @pytest.fixture
    def tab(self, qapp: QApplication) -> CompareTab:
        tab = CompareTab()
        yield tab
        tab.close()

    def test_it_reads_the_curves_as_the_matching_does(
            self, tab: CompareTab,
            monkeypatch: pytest.MonkeyPatch) -> None:
        asked: List[Tuple[List[Dict], List[Dict]]] = []

        def noted(pts_a: List[Dict], pts_b: List[Dict], **_more: Any) -> None:
            asked.append((pts_a, pts_b))
            return None

        monkeypatch.setattr(compare_dialogs, "compute_matching", noted)
        monkeypatch.setattr(QMessageBox, "warning",
                            staticmethod(lambda *_a, **_k: None))
        one, other = _tied("a"), _tied("b", 1.04)
        monkeypatch.setattr(tab.rows, "ticked",
                            lambda: [one, other])
        tab._show_matching()
        (pts_a, pts_b), = asked
        assert len(pts_a) == len(one["points"])
        assert all("ug2" not in point for point in pts_a + pts_b)
        assert pts_b[0]["ia"] == pytest.approx(other["points"][0]["ia"])


# ── groups of four ─────────────────────────────────────────────────────

def _matrix(n: int, pairs: Dict[Tuple[int, int], float],
            default: float = INF) -> List[List[float]]:
    dist = [[0.0 if i == j else default for j in range(n)] for i in range(n)]
    for (a, b), value in pairs.items():
        dist[a][b] = dist[b][a] = value
    return dist


def _all_within(members: Sequence[int], value: float,
                ) -> Dict[Tuple[int, int], float]:
    return {(a, b): value for a in members for b in members if a < b}


class TestGroupsOfFour:

    def test_two_types_mixed_on_the_shelf_give_a_four_of_each(self) -> None:
        """Even and odd items are two types: every distance inside a
        type is finite, none across. Two of the evens are close and the
        rest of them far, so by their average distance the items of the
        two types come mixed — and a four taken in that order mixes
        them."""
        evens, odds = [0, 2, 4, 6], [1, 3, 5, 7]
        pairs = _all_within(evens, 9.0)
        pairs[(0, 2)] = 1.0
        pairs.update(_all_within(odds, 7.0))
        groups, unmatched = tube_matching._group_n_from_matrix(
            _matrix(8, pairs), 8, 4, 0.0)
        assert [(sorted(members), delta) for members, delta in groups] == [
            (odds, 7.0), (evens, 9.0)]
        assert unmatched == []

    def test_one_that_cannot_be_compared_does_not_cost_the_others_a_group(
            self) -> None:
        """Five of a type; the second cannot be compared with the first
        (too few points in common) and stands among the first four."""
        pairs = _all_within(range(5), 4.0)
        pairs[(0, 1)] = INF
        pairs.update({(1, other): 2.0 for other in (2, 3, 4)})
        groups, unmatched = tube_matching._group_n_from_matrix(
            _matrix(5, pairs), 5, 4, 0.0)
        assert len(groups) == 1
        members, delta = groups[0]
        assert len(members) == 4 and not {0, 1} <= set(members)
        assert not math.isinf(delta)
        assert len(unmatched) == 1 and unmatched[0] in (0, 1)

    def test_the_one_set_aside_is_the_one_in_the_way_of_the_most(
            self) -> None:
        """Three close ones, and a fourth that can be compared with none
        of them — only with the fifth, which takes its place. By its
        average distance the fourth stands among the first four."""
        pairs = _all_within([0, 1, 2], 1.0)
        pairs.update({(other, 4): 2.0 for other in (0, 1, 2)})
        pairs[(3, 4)] = 1.5
        groups, unmatched = tube_matching._group_n_from_matrix(
            _matrix(5, pairs), 5, 4, 0.0)
        assert [(sorted(members), delta) for members, delta in groups] == [
            ([0, 1, 2, 4], 2.0)]
        assert unmatched == [3]

    def test_of_two_in_each_others_way_the_one_further_from_the_rest_goes(
            self) -> None:
        """Items 0 and 3 cannot be compared with each other. Item 0 is
        far from the two between them, item 3 close to both: it is 0
        that is set aside, and the four is made of the rest."""
        pairs = {(0, 1): 5.0, (0, 2): 5.0, (1, 2): 1.0, (1, 3): 1.0,
                 (2, 3): 1.0, (4, 5): 1.0}
        pairs.update({(near, far): 50.0 for near in (1, 2, 3)
                      for far in (4, 5)})
        groups, unmatched = tube_matching._group_n_from_matrix(
            _matrix(6, pairs), 6, 4, 0.0)
        assert [sorted(members) for members, _delta in groups] == [
            [1, 2, 3, 4]]
        assert unmatched == [0, 5]

    def test_what_cannot_be_compared_is_never_grouped(self) -> None:
        """Also with the filter by distance off."""
        pairs = _all_within(range(4), 2.0)
        pairs[(0, 3)] = INF
        groups, unmatched = tube_matching._group_n_from_matrix(
            _matrix(4, pairs), 4, 4, 0.0)
        assert groups == [] and unmatched == [0, 1, 2, 3]

    def test_a_four_further_apart_than_allowed_is_not_formed(self) -> None:
        """Two close pairs, twenty per cent from each other."""
        pairs = _all_within(range(4), 20.0)
        pairs[(0, 1)] = pairs[(2, 3)] = 1.0
        matrix = _matrix(4, pairs)
        groups, unmatched = tube_matching._group_n_from_matrix(
            matrix, 4, 4, 10.0)
        assert groups == [] and unmatched == [0, 1, 2, 3]
        # at the bound itself the four is still allowed
        groups, _unmatched = tube_matching._group_n_from_matrix(
            matrix, 4, 4, 20.0)
        assert [delta for _members, delta in groups] == [20.0]
        # and with the filter off the distance is no bar at all
        groups, _unmatched = tube_matching._group_n_from_matrix(
            matrix, 4, 4, 0.0)
        assert [delta for _members, delta in groups] == [20.0]

    def test_a_group_is_as_far_apart_as_its_two_furthest(self) -> None:
        pairs = _all_within(range(4), 2.0)
        pairs[(1, 2)] = 7.5
        groups, _unmatched = tube_matching._group_n_from_matrix(
            _matrix(4, pairs), 4, 4, 0.0)
        assert groups[0][1] == 7.5

    def test_the_closest_group_comes_first(self) -> None:
        loose, tight = [0, 1, 2, 3], [4, 5, 6, 7]
        pairs = _all_within(loose, 9.0)
        pairs.update(_all_within(tight, 1.5))
        groups, _unmatched = tube_matching._group_n_from_matrix(
            _matrix(8, pairs), 8, 4, 0.0)
        assert [delta for _members, delta in groups] == [1.5, 9.0]

    def test_fours_of_lamps_come_out_of_the_matching_of_curves(self) -> None:
        """Four lamps of one type and four of another, each lamp with an
        older measurement that is left out first."""
        shelf: List[Dict] = []
        for number, scale in enumerate((1.00, 1.01, 1.02, 1.03)):
            for tube in (TUBE, "6P14P"):
                shelf.append(_tied(f"{tube}-{number}", scale * 1.4,
                                   when=EARLY, tube=tube))
                shelf.append(_tied(f"{tube}-{number}", scale, when=LATEST,
                                   tube=tube))
        kept, left_out, _short = one_per_lamp(shelf)
        assert len(kept) == 8 and len(left_out) == 8
        result = match_curves(kept, [e["lamp_id"] for e in kept],
                              group_size=4)
        fours = [sorted(kept[r.entry["_index"]]["lamp_type"]
                        for r in group.records) for group in result.groups]
        assert sorted(fours) == [["6P14P"] * 4, [TUBE] * 4]
        assert result.unmatched == []
