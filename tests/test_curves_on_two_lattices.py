"""Two scans of tubes seldom stand on one lattice of grid voltages.

A scan of -11, -10 ... -1 V and one of -12.3, -11.3 ... -2.3 V are compared at
what a tube draws between two of its curves -- not curve against the nearest
curve, which made a part of a volt of the grid a difference of the tubes: the
same tube beside itself stood seven per cent apart, or was no pair at all. Past
the curves that were measured nothing is read, and tubes that share no voltages
are named with the voltages.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional

import pytest

from app.compare_tab import CompareTab
from app.compare_table import _COL_GRP
from i18n_setup import t
from lm19.constants import TOPOLOGY_TRIODE_CONNECTED
from lm19.quality import (
    AMP_CLASS_AB, compute_matching, compute_matching_curves, mean_curves)
from lm19.tube_matching import match_curves
from tests._match_shelf import distance_of_curves
from tests._tubes_to_match import (
    ANODES,
    UG2_V,
    WHOLE_VOLTS,
    anode_current,
    certificate,
    compare_tab,
    groups,
    measurement,
    said_of,
    saved_rows,
    scan,
    shifted,
    summary,
    told,  # noqa: F401 - a fixture
)

pytestmark = pytest.mark.usefixtures("qapp")

SHIFTS = [round(0.1 * step, 1) for step in range(1, 10)]
# (per cent) two scans of one tube are no further apart than this, and the
# distance of two tubes is told to within it whatever the lattices
SAME_TUBE, TOLD_WITHIN = 0.5, 0.6
STRONGER = 1.10


def _apart(one: List[Dict], other: List[Dict]) -> float:
    result = compute_matching(one, other)
    assert result is not None, "no pair"
    return 100.0 - result.match_pct


class TestTheDistanceOfTwoTubes:

    def test_a_measurement_beside_itself_differs_by_nothing(self) -> None:
        assert _apart(scan(), scan()) == pytest.approx(0.0, abs=1e-9)

    @pytest.mark.parametrize("by", SHIFTS)
    def test_one_tube_scanned_twice_is_one_tube(self, by: float) -> None:
        assert _apart(scan(), scan(shifted(by))) < SAME_TUBE

    @pytest.mark.parametrize("by", SHIFTS)
    def test_a_stronger_tube_stands_as_far_as_on_one_lattice(self, by: float) -> None:
        by_definition = distance_of_curves(scan(), scan(strength=STRONGER), AMP_CLASS_AB)
        assert _apart(scan(), scan(shifted(by), strength=STRONGER)) == pytest.approx(
            by_definition, abs=TOLD_WITHIN)

    def test_a_scan_off_by_more_than_a_volt_is_compared_where_the_two_meet(self) -> None:
        assert _apart(scan(), scan(shifted(1.3))) < SAME_TUBE

    @pytest.mark.parametrize("by", [0.3, 0.5])
    def test_the_screen_on_the_anode_is_no_other_matter(self, by: float) -> None:
        entries = [measurement(lamp, scan(ug1s, ug2=None), mode=TOPOLOGY_TRIODE_CONNECTED)
                   for lamp, ug1s in (("L1", WHOLE_VOLTS), ("L2", shifted(by)))]
        result = match_curves(entries, ["L1", "L2"])
        assert len(result.groups) == 1 and result.groups[0].delta < SAME_TUBE

    def test_a_screen_voltage_is_compared_with_the_same_one(self) -> None:
        """The tubes were taken at 200 and 250 V, and at 250 and 300: at 250
        they are one tube, and the other two levels are of one of them alone."""
        one = scan(ug2=200.0) + scan(ug2=250.0)
        other = scan(shifted(0.4), ug2=250.0) + scan(shifted(0.4), ug2=300.0)
        assert _apart(one, other) < SAME_TUBE
        assert {place["ug2"] for place in compute_matching_curves(one, other)} == {250.0}


class TestTwoStepsOfTheAnode:
    """A curve bends between two of its points, and a line drawn between
    points 25 V apart cuts the bend: of one tube scanned by 25 V and by 10 the
    difference was a saw, a milliampere high, read as that of two tubes."""

    BY_25, BY_10 = tuple(range(50, 301, 25)), tuple(range(50, 301, 10))

    @pytest.mark.parametrize("by", [0.0, 0.4], ids=["one row of grid voltages", "two"])
    @pytest.mark.parametrize("screen", [UG2_V, None], ids=["a pentode", "its screen on the anode"])
    def test_one_tube_is_one_tube(self, screen: Optional[float], by: float) -> None:
        coarse = scan(uas=self.BY_25, ug2=screen)
        fine = scan(shifted(by), self.BY_10, ug2=screen)
        if screen is None:
            # (a screen on the anode reads another voltage at every point)
            coarse, fine = ([{k: v for k, v in p.items() if k != "ug2"} for p in points]
                            for points in (coarse, fine))
        assert _apart(coarse, fine) < (0.01 if by == 0.0 else SAME_TUBE)
        for curve in compute_matching_curves(coarse, fine):
            assert max(map(abs, curve["delta_ia"])) < (0.01 if by == 0.0 else 0.25)

    def test_readings_a_volt_apart_are_of_one_setting(self) -> None:
        """The tester drops the fraction of a volt: 99 on one curve, 100 on
        the next."""
        coarse, fine = scan(uas=self.BY_25), scan(uas=self.BY_10)
        for p in fine:
            p["ua"] -= 1.0 if p["ua"] % 20 else 0.0
        voltages = compute_matching_curves(coarse, fine)[0]["ua_values"]
        assert voltages[0] < 52.0 and voltages[-1] == 300.0
        assert _apart(coarse, fine) < SAME_TUBE

    def test_on_one_step_every_voltage_counts(self) -> None:
        """... those of a short last step among them, which one tube alone has."""
        one = scan(uas=self.BY_10)
        other = [p for p in scan(uas=(*self.BY_10[:-1], 294)) if p["ua"] <= 294]
        result = compute_matching(one, other)
        both = [ua for ua in (*self.BY_10, 294) if ua <= 294]
        assert result.n_points == len(both) * len(WHOLE_VOLTS)


class TestNothingIsReadPastTheCurves:

    def test_what_only_one_covers_does_not_count(self) -> None:
        """The other tube goes wrong below -6 V, where the first was not
        measured, and above 200 V on the anode: neither is a difference."""
        good, wrong = scan(range(-6, 0), range(50, 201, 25)), scan()
        for point in wrong:
            if point["ug1"] < -6 or point["ua"] > 200:
                point["ia"] *= 2.0
        assert _apart(good, wrong) == pytest.approx(0.0, abs=1e-9)

    @pytest.mark.parametrize("ug1s, uas", [
        ((-4, -3, -2), ANODES),
        (WHOLE_VOLTS, (320, 340, 360)),
    ], ids=["the grid", "the anode"])
    def test_tubes_that_share_no_voltages_are_no_pair(self, ug1s: tuple, uas: tuple) -> None:
        assert compute_matching(scan((-11, -10, -9, -8)), scan(ug1s, uas)) is None

    def test_the_curves_of_the_difference_stand_where_both_were_measured(self) -> None:
        drawn = compute_matching_curves(scan(range(-9, -4)), scan(shifted(0.4)))
        levels = [curve["ug1"] for curve in drawn]
        assert min(levels) >= -9.0 and max(levels) <= -5.0
        assert {-9.0, -5.0, -7.4} <= {round(level, 3) for level in levels}

    def test_the_mean_of_two_sections_is_read_the_same_way(self) -> None:
        """Every current of it is the mean of what the two sections draw
        there, by the formula."""
        mean = mean_curves(scan(), scan(shifted(0.5), strength=STRONGER))
        assert mean
        for point in mean:
            expected = anode_current(point["ua"], point["ug1"]) * (1.0 + STRONGER) / 2.0
            assert point["ia"] == pytest.approx(expected, rel=0.03, abs=0.05)


@pytest.fixture
def tab() -> CompareTab:
    """L1 and L2 alike and L3 and L4 alike, L2 and L4 on a lattice of their
    own; L5 taken where none of them was."""
    built = compare_tab([
        measurement("L1", scan()), measurement("L2", scan(shifted(0.3))),
        measurement("L3", scan(strength=1.3)),
        measurement("L4", scan(shifted(0.7), strength=1.3)),
        measurement("L5", scan((-15.0, -14.0, -13.0, -12.0), (200, 225, 250, 275, 300)))])
    yield built
    built.close()


class TestFromTheButtonToTheDocument:

    def test_the_tubes_are_paired_by_what_they_are(self, tab: CompareTab) -> None:
        tab.matching.run()
        assert sorted(groups(tab)) == [["L1", "L2"], ["L3", "L4"]]
        assert all(group.delta < SAME_TUBE for group in tab.matching.result.groups)

    def test_the_one_with_nothing_in_common_is_named_with_the_voltages(
            self, tab: CompareTab, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        tab.matching.run()
        why = said_of("L5", summary(tab))
        assert "grid" in why and "-15…-12" in why
        row = next(row for row, entry in enumerate(tab.rows.entries)
                   if entry["lamp_id"] == "L5")
        assert tab.table.item(row, _COL_GRP).toolTip() == why
        rows = saved_rows(tab, tmp_path, monkeypatch)
        assert [row["Note"] for row in rows if row["Lamp ID"] == "L5"] == [why]

    def test_the_certificate_speaks_of_the_same_distance(
            self, tab: CompareTab, monkeypatch: pytest.MonkeyPatch) -> None:
        tab.matching.run()
        delta = tab.matching.result.groups[0].delta
        assert f"δ={delta:.2f}" in certificate(tab, monkeypatch)

    def test_find_similar_finds_the_same_tube(self, tab: CompareTab) -> None:
        tab.matching.find_similar(0)
        assert groups(tab)[0] == ["L2"]
        assert tab.matching.result.groups[0].delta < SAME_TUBE


def _window_says(tab: CompareTab, monkeypatch: pytest.MonkeyPatch) -> Optional[str]:
    """Open the window of the difference of the two rows ticked: what its
    score line says, None where a message came instead."""
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QDialog, QLabel

    shown: List[str] = []
    monkeypatch.setattr(QDialog, "exec", lambda dialog: shown.append(
        dialog.findChildren(QLabel)[0].text()))
    for row in range(tab.table.rowCount()):
        tab.table.item(row, 0).setCheckState(Qt.CheckState.Checked)
    tab._show_matching()
    return shown[0] if shown else None


class TestTheWindowOfTheDifference:

    @pytest.mark.parametrize("threshold", [0.1, 0.3, 2.0])
    def test_it_agrees_with_the_match_whatever_is_drawn_as_one_curve(
            self, threshold: float, monkeypatch: pytest.MonkeyPatch,
            told: List[str]) -> None:
        """How close two curves of a plot are drawn as one is a setting of
        the plot: the distance of two tubes does not follow it."""
        tab = compare_tab([measurement("L1", scan()),
                           measurement("L2", scan(shifted(0.2), strength=1.05))],
                          ug1_cluster_thr=threshold)
        tab.matching.run()
        delta = tab.matching.result.groups[0].delta
        assert delta == pytest.approx(distance_of_curves(
            scan(), scan(strength=1.05), AMP_CLASS_AB), abs=TOLD_WITHIN)
        said = _window_says(tab, monkeypatch)
        tab.close()
        assert said is not None, told
        assert f"{delta:.1f}" in said

    @pytest.mark.parametrize("other, words", [
        (measurement("L2", scan((-4.0, -3.0))), ("L1", "grid", "-11…-6", "-4…-3")),
        (measurement("L2", scan(uas=(320, 340))), ("anode", "50…300", "320…340")),
        (measurement("L2", scan(ug2=300.0)), ("screen", "250", "300")),
        (measurement("L2", scan(ug2=None), mode=TOPOLOGY_TRIODE_CONNECTED), ("connection",)),
        (measurement("L2", []), ("L2", "no curves")),
    ], ids=["the grid", "the anode", "the screen", "the connection", "no curves"])
    def test_two_that_cannot_be_compared_are_told_why(
            self, other: Dict, words: tuple, monkeypatch: pytest.MonkeyPatch,
            told: List[str]) -> None:
        tab = compare_tab([measurement("L1", scan(range(-11, -5))), other])
        assert _window_says(tab, monkeypatch) is None
        tab.close()
        assert len(told) == 1
        for word in words:
            assert word in told[0], told[0]


class TestAReadingThatHangsOnTheShapeIsMarked:
    """Between two curves a wide step apart, one of them all but cut off, the
    current is not known to a per cent: the distance is given with that."""

    FEW = [measurement("L1", scan((-9.0, -5.0, -1.0), strength=0.4)),
           measurement("L2", scan((-7.0, -3.0), strength=0.4))]

    def test_in_the_table_the_summary_and_the_files(
            self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        tab = compare_tab(self.FEW)
        tab.matching.max_delta_spin.setValue(100.0)
        tab.matching.run()
        assert groups(tab) == [["L1", "L2"]]
        doubt = tab.matching.result.pair_info[(0, 1)].doubt
        assert doubt >= 1.0
        mark = f"±{doubt:.1f}"
        words = t("compare.match_Doubt", pct=f"{doubt:.1f}")
        cell = tab.table.item(0, _COL_GRP)
        assert mark in cell.text() and cell.toolTip() == words
        assert mark in summary(tab) and words in summary(tab)
        assert {row["Note"] for row in saved_rows(tab, tmp_path, monkeypatch)} == {words}
        assert t("report.Cert_doubt", pct=f"{doubt:.1f}") in certificate(tab, monkeypatch)
        tab.close()

    def test_a_volt_apart_there_is_nothing_to_mark(self, tab: CompareTab) -> None:
        tab.matching.run()
        assert "±" not in summary(tab)
        assert all(info.doubt < 1.0 for info in tab.matching.result.pair_info.values()
                   if math.isfinite(info.distance))
