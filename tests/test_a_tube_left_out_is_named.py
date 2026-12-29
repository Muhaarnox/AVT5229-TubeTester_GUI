"""No tube goes missing from a match without a word.

A pentode whose anode resistance could not be measured was dropped from the
match, and named nowhere; S, R and K saved after a scan put the lamp of the
scan among those without a pair, and gave no reason. A tube now takes part when
it has what the match weighs, by the measurement that has it, and whatever is
missing or stands in for something is said; one left over is named with why.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pytest

from PySide6.QtWidgets import QApplication

from i18n_setup import available_locales, t, translator_for
from lm19.constants import TOPOLOGY_PENTODE, TOPOLOGY_TRIODE_CONNECTED
from lm19.curve_family import APART_GRIDS, APART_NO_CURVES
from lm19.health_refs import REFERENCE_KIND_PERSONAL
from lm19.label_formats import NO_VALUE
from lm19.tube_matching import (
    APART_REASONS,
    APART_SAME_LAMP,
    EMPTY_GATE_LIMIT,
    EMPTY_GATE_UNKNOWN,
    GROUP_RULE_BEST_FIRST,
    LEFT_REASONS,
    LEFT_TOO_FAR,
    MATCH_EMPTY_REASONS,
    MATCH_MODE_GROUPS,
    MATCH_MODE_SIMILAR,
    MATCH_USE_BEST,
    MATCH_USES,
    MATCHING_PROTOCOL_SHARED,
    MATCHING_PROTOCOL_STRICT,
    MATCHING_PROTOCOLS,
    CurveDistanceInfo,
    CurveMatchResult,
    MatchResult,
    WhyLeft,
    match_curves,
    match_tubes,
)
from tests._tubes_to_match import (
    IA_MA,
    R_KOHM,
    S_MA_V,
    UA_V,
    UG1_V,
    UG2_V,
    certificate,
    compare_tab,
    groups,
    health_record,
    health_tab,
    match_all,
    measurement,
    said_of,
    saved_rows,
    scan,
    shifted,
    srk_alone,
    summary,
    told,  # noqa: F401 - a fixture
)

pytestmark = pytest.mark.usefixtures("qapp")

NOT_MEASURED = -45.0        # an anode resistance no tube can have


def _tube(lamp: str, k: float, day: int, **more: object) -> Dict:
    """A tube ``k`` times as strong as the one of the sheet."""
    more = {"r": R_KOHM, **more}
    return health_record(lamp, IA_MA * k, more.pop("s", S_MA_V * k), more.pop("r"),
                         day=day, **more)


def _line_of(lamp: str, tab: object) -> str:
    """What the summary says of a tube of a group."""
    line, = [line for line in summary(tab).splitlines()
             if line.strip().startswith(f"{lamp}  Ia:")]
    return line


class TestATubeWithoutTheAnodeResistance:
    """L3 is the twin of L1; its R came out negative, off a curve that
    fell."""

    def _records(self) -> List[Dict]:
        return [_tube("L1", 1.00, 1), _tube("L2", 1.20, 2),
                _tube("L3", 1.01, 3, r=NOT_MEASURED), _tube("L4", 1.21, 4)]

    def test_a_pentode_is_matched_without_it(self, monkeypatch: pytest.MonkeyPatch) -> None:
        tab = health_tab(self._records(), monkeypatch)
        match_all(tab)
        assert sorted(groups(tab)) == [["L1", "L3"], ["L2", "L4"]]
        assert "R: not measured" in _line_of("L3", tab)
        assert "not measured" not in _line_of("L1", tab)
        tab.close()

    def test_the_file_and_the_certificate_have_a_dash(
            self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        tab = health_tab(self._records(), monkeypatch)
        match_all(tab)
        rows = {row["Lamp ID"]: row for row in saved_rows(tab, tmp_path, monkeypatch)}
        assert rows["L3"]["R (kΩ)"] == "" and "R" in rows["L3"]["Note"]
        assert rows["L1"]["R (kΩ)"] == f"{R_KOHM:.1f}".replace(".", ",") and rows["L1"]["Note"] == ""
        number = next(at for at, group in enumerate(groups(tab)) if "L3" in group)
        text = certificate(tab, monkeypatch, number=number)
        assert t("report.Cert_not_measured") in text
        assert f"R ±{NO_VALUE} %" in text
        tab.close()

    def test_a_match_that_weighs_it_names_the_tube_and_the_figure(
            self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        tab = health_tab(self._records(), monkeypatch)
        tab.match_panel.weight_r_spin.setValue(0.3)
        match_all(tab)
        assert all("L3" not in group for group in groups(tab))
        why = said_of("L3", summary(tab))
        assert why == t("health.match_Left_no_figure", figures="R")
        rows = {row["Lamp ID"]: row for row in saved_rows(tab, tmp_path, monkeypatch)}
        assert rows["L3"]["Note"].startswith(why)
        # and it counts among the lamps of the match
        assert "4" in tab.match_panel.info_label.text().split("(")[0]
        tab.close()

    def test_with_nothing_but_such_tubes_the_match_says_what_it_lacks(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        tab = health_tab([_tube("L1", 1.0, 1), _tube("L2", 1.1, 2, s=None),
                          _tube("L3", 1.1, 3, s=None)], monkeypatch)
        match_all(tab)
        said = summary(tab)
        assert t("health.match_Why_no_figure", lacking=2) in said
        assert t("health.match_Why_too_few", count=1, size=2) in said
        tab.close()

    def test_the_two_sections_of_a_tube_say_it_each_of_its_own(self) -> None:
        pair = []
        for lamp, r_of_the_second in (("L1", NOT_MEASURED), ("L2", R_KOHM)):
            for an, r in ((1, R_KOHM), (2, r_of_the_second)):
                record = _tube(lamp, 1.0, an, r=r)
                record["conditions"]["an"] = an
                pair.append(record)
        result = match_tubes(pair)
        from app.match_panel import member_lines
        first, = result.groups
        lines = [line for record in first.records for line in member_lines(record)]
        assert [("not measured" in line) for line in lines] == [
            line.startswith("L1 · 2") for line in lines]


class TestTheMeasurementThatHasTheFigures:

    def _records(self) -> List[Dict]:
        """The latest test of L1 lost its slope; the one before has it."""
        return [_tube("L1", 1.00, 1, index=80.0), _tube("L1", 1.05, 5, s=None, index=99.0),
                _tube("L2", 1.01, 2)]

    @pytest.mark.parametrize("use", sorted(MATCH_USES))
    def test_it_stands_for_the_tube_and_that_is_said(
            self, use: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        tab = health_tab(self._records(), monkeypatch, health_matching_use=use)
        match_all(tab)
        assert groups(tab) == [["L1", "L2"]]
        line = _line_of("L1", tab)
        assert f"Ia:{IA_MA:.1f}" in line
        for word in ("2026-05-01 10:00", "2026-05-05 10:00", "lacks S"):
            assert word in line
        note = next(row["Note"] for row in saved_rows(tab, tmp_path, monkeypatch)
                    if row["Lamp ID"] == "L1")
        assert "2026-05-05 10:00" in note
        text = certificate(tab, monkeypatch)
        assert t("report.Cert_instead", lamp="L1", when="2026-05-01 10:00",
                 latest="2026-05-05 10:00", figures="S") in text
        tab.close()

    def test_a_figure_the_match_does_not_weigh_makes_no_measurement_worse(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        tab = health_tab([_tube("L1", 1.0, 1), _tube("L1", 1.1, 5, r=NOT_MEASURED),
                          _tube("L2", 1.1, 2)], monkeypatch)
        match_all(tab)
        assert f"Ia:{IA_MA * 1.1:.1f}" in _line_of("L1", tab)
        tab.close()

    def test_the_best_index_is_looked_for_among_those_of_one_reference(self) -> None:
        """100 against a baseline of its own says nothing beside 80 against
        the data sheet, by which the latest test was taken."""
        own = dict(reference_kind=REFERENCE_KIND_PERSONAL, reference_label="L1")
        entries = [_tube("L1", 1.00, 9, index=80.0), _tube("L1", 1.10, 5, index=85.0),
                   _tube("L1", 0.50, 1, index=100.0, **own), _tube("L2", 1.0, 2)]
        result = match_tubes(entries, use=MATCH_USE_BEST,
                             conditions=(UA_V, UG1_V, UG2_V, TOPOLOGY_PENTODE, False))
        taken = next(record for record in result.groups[0].records if record.lamp_id == "L1")
        assert taken.index == 85.0


class TestCompareTakesTheScanOfALamp:

    # two pairs; the lamp of the first scan was given to S/R/K afterwards
    SCANS = [measurement("L1", scan(), day=1), measurement("L2", scan(shifted(0.2)), day=2),
             measurement("L3", scan(strength=1.3), day=3),
             measurement("L4", scan(shifted(0.4), strength=1.3), day=4)]

    def test_s_r_k_saved_later_do_not_cost_it_its_pair(self) -> None:
        tab = compare_tab(self.SCANS + [srk_alone("L1", day=20), srk_alone("L4", day=21)])
        match_all(tab)
        assert sorted(groups(tab)) == [["L1", "L2"], ["L3", "L4"]]
        assert t("compare.match_Without_curves", count=2) in summary(tab)
        assert t("compare.match_Older_left_out", count=2) not in summary(tab)
        tab.close()

    def test_an_older_scan_is_still_an_older_one(self) -> None:
        tab = compare_tab(self.SCANS + [measurement("L1", scan(strength=0.5), day=30)])
        match_all(tab)
        assert ["L1", "L2"] not in groups(tab)
        assert t("compare.match_Older_left_out", count=1) in summary(tab)
        assert t("compare.match_Without_curves", count=1) not in summary(tab)
        tab.close()

    def test_a_lamp_without_any_curve_is_named_with_that(self) -> None:
        tab = compare_tab(self.SCANS + [srk_alone("L5", day=20)])
        match_all(tab)
        assert len(groups(tab)) == 2
        assert said_of("L5", summary(tab)) == t("compare.match_Apart_no_curves")
        tab.close()

    def test_similar_to_a_measurement_without_curves_is_refused_in_words(
            self, told: List[str]) -> None:
        tab = compare_tab(self.SCANS + [srk_alone("L1", day=20)])
        tab.matching.find_similar(4)
        assert told == [t("compare.match_Anchor_no_curves")]
        assert tab.matching.result is None
        tab.close()

    def test_too_few_lamps_are_counted_out(self, told: List[str]) -> None:
        """Three measurements of one lamp are one lamp."""
        tab = compare_tab([measurement("L1", scan(), day=day) for day in (1, 2, 3)])
        match_all(tab)
        assert told == [t("compare.match_No_data", count=3, lamps=1)]
        tab.close()

    def test_the_two_sections_are_told_apart_by_their_scans(self) -> None:
        """The spread of the sections of L1: its second section has a later
        record without a curve, and its scan counts."""
        def of(an: int, strength: float, day: int, points: bool = True) -> Dict:
            return measurement("L1", scan(strength=strength) if points else [], day=day, an=an)

        first, second = of(1, 1.0, 1), of(2, 1.2, 2)
        tab = compare_tab([first, second, of(2, 1.2, 9, points=False)])
        spreads = tab.rows._section_spreads()
        assert spreads[id(first)] == spreads[id(second)] > 10.0
        tab.close()


# ── every reason, one tube at a time ──

def _why_apart(*others: Dict, lamp: Dict, **settings: object) -> str:
    """Why ``lamp`` is no pair of any of the others, as the summary says."""
    tab = compare_tab([lamp, *others])
    tab.matching.max_delta_spin.setValue(float(settings.get("max_delta", 0.0)))
    tab.matching.min_overlap_spin.setValue(int(settings.get("min_points", 10)))
    if "size" in settings:
        tab.matching.group_size_combo.setCurrentText(str(settings["size"]))
    match_all(tab)
    text = said_of(lamp["lamp_id"], summary(tab))
    tab.close()
    return text


class TestEachReasonIsToldAsItIs:

    PAIR = (measurement("A", scan()), measurement("B", scan(strength=1.02)))

    @pytest.mark.parametrize("lamp, settings, words", [
        (measurement("X", scan(strength=1.10)), {}, ("B", "group 1")),
        (measurement("X", scan(strength=1.30)), {"max_delta": 10.0}, ("Max Δ", "B")),
        (measurement("X", scan((-20.0, -18.0))), {}, ("grid", "-20…-18", "-11…-1")),
        (measurement("X", scan(uas=(310, 330))), {}, ("anode", "310…330", "50…300")),
        (measurement("X", scan(ug2=200.0)), {}, ("screen", "200", "250")),
        (measurement("X", scan((-6.0, -5.0), (100, 125))), {}, ("Min pts", ": 4,", "10")),
        (measurement("X", scan(), tube="EL34"), {}, ("its type",)),
        (measurement("X", scan(ug2=None), mode=TOPOLOGY_TRIODE_CONNECTED), {}, ("connection",)),
        (srk_alone("X", day=3), {}, ("no curves",)),
    ], ids=["its nearest is taken", "farther than allowed", "the grid", "the anode",
            "the screen", "few points", "the type", "the connection", "no curves"])
    def test_on_compare(self, lamp: Dict, settings: Dict, words: tuple) -> None:
        why = _why_apart(*self.PAIR, lamp=lamp, **settings)
        for word in words:
            assert word in why, why

    def test_fewer_than_a_group_takes(self) -> None:
        """Seven lamps by four: the three left over have each other."""
        lamps = [measurement(f"L{at}", scan(strength=k)) for at, k in enumerate(
            (1.0, 1.01, 1.02, 1.03, 1.60, 1.62))]
        why = _why_apart(*lamps, lamp=measurement("X", scan(strength=1.64)), size=4)
        assert "too few tubes are left" in why and "L5" in why

    def test_those_it_cannot_be_compared_with_do_not_make_up_the_number(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Four are left over, and three of them are no company for X: on
        Compare for their type and their curves, on Health for a figure the
        match weighs."""
        box = {"L0": 1.00, "L1": 1.01, "L2": 1.02, "L3": 1.03, "X": 1.30}
        tab = compare_tab([measurement(lamp, scan(strength=k)) for lamp, k in box.items()]
                          + [measurement("Y", scan(), tube="EL34"), srk_alone("Z", day=2),
                             measurement("W", scan((-20.0, -18.0)))])
        tab.matching.group_size_combo.setCurrentText("4")
        match_all(tab)
        assert groups(tab) == [["L0", "L1", "L2", "L3"]]
        assert "group 1" in said_of("X", summary(tab))
        assert "too far from one another" not in summary(tab)
        tab.close()
        health = health_tab([_tube(lamp, k, day) for day, (lamp, k) in enumerate(box.items(), start=1)]
                            + [_tube(lamp, 1.3, day, s=None) for day, lamp in enumerate("YZW", start=8)],
                            monkeypatch, health_matching_group_size=4)
        match_all(health)
        assert groups(health) == [["L0", "L1", "L2", "L3"]]
        assert "too far from one another" not in summary(health)
        health.close()

    def test_enough_for_a_group_but_too_far_apart(self) -> None:
        """Best first: the ends of the box make no group of their own."""
        tab = compare_tab([measurement(f"L{at}", scan(strength=k)) for at, k in enumerate(
            (0.7, 0.72, 0.98, 0.99, 1.0, 1.01, 1.35, 1.37))])
        tab.matching.max_delta_spin.setValue(0.0)
        tab.matching.group_size_combo.setCurrentText("4")
        tab.matching.grouping.set_rule(GROUP_RULE_BEST_FIRST)
        match_all(tab)
        assert groups(tab) == [["L2", "L3", "L4", "L5"]]
        assert "too far from one another" in said_of("L0", summary(tab))
        tab.close()

    def test_three_in_a_row_each_near_to_its_neighbour_alone(self) -> None:
        """Enough of them for a group of three, whose ends are too far apart."""
        lamps = [measurement(name, scan(strength=k)) for name, k in (("A", 1.00), ("B", 1.06), ("C", 1.12))]
        result = match_curves(lamps, ["A", "B", "C"], group_size=3, max_delta=8.0)
        assert result.groups == [] and len(result.unmatched) == 3
        assert [why.code for why, _near in result.why_left] == [LEFT_TOO_FAR] * 3

    def test_a_reason_of_them_all_is_told_once(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Two tubes the gate of the protocol keeps apart: the sentence, and
        under it who they are."""
        tab = health_tab([_tube("A", 1.0, 1), _tube("B", 1.4, 2)], monkeypatch,
                         health_matching_protocol=MATCHING_PROTOCOL_SHARED)
        match_all(tab)
        why = t("health.match_Why_gate_limit_shared", pct="10")
        assert summary(tab).count(why) == 1
        assert summary(tab).splitlines()[-1].strip() in ("A, B", "B, A")
        tab.close()

    @pytest.mark.parametrize("of", ["health", "compare"])
    def test_the_copied_text_says_it_too(self, of: str, monkeypatch: pytest.MonkeyPatch) -> None:
        strengths = {"A": 1.00, "B": 1.02, "X": 1.10}
        if of == "health":
            tab = health_tab([_tube(lamp, k, day) for day, (lamp, k) in enumerate(
                strengths.items(), start=1)], monkeypatch)
            match_all(tab)
            tab.match_panel.copy_btn.click()
        else:
            tab = compare_tab([measurement(lamp, scan(strength=k)) for lamp, k in strengths.items()])
            match_all(tab)
            tab.matching.copy_btn.click()
        copied = QApplication.clipboard().text()
        why = said_of("X", summary(tab))
        assert "group 1" in why and why in copied
        tab.close()

    def test_two_measurements_of_one_lamp(self) -> None:
        """A lamp measured in both its connections, and nothing else."""
        result = match_curves([measurement("X", scan()),
                               measurement("X", scan(ug2=None), mode=TOPOLOGY_TRIODE_CONNECTED)],
                              ["X", "X"])
        assert [why.code for why, _near in result.why_left] == [APART_SAME_LAMP] * 2

    def test_on_health(self, monkeypatch: pytest.MonkeyPatch) -> None:
        tab = health_tab([_tube("A", 1.00, 1), _tube("B", 1.02, 2), _tube("X", 1.10, 3)],
                         monkeypatch)
        match_all(tab)
        why = said_of("X", summary(tab))
        assert "B" in why and "group 1" in why
        tab.match_panel.max_delta_spin.setValue(5.0)
        match_all(tab)
        assert "Max Δ" in said_of("X", summary(tab))
        tab.close()

    @pytest.mark.parametrize("code", available_locales())
    def test_every_code_has_words_with_every_figure_in_them(
            self, code: str, monkeypatch: pytest.MonkeyPatch) -> None:
        """The codes are those of the registries; a text that asks for a
        figure nobody gives would show its placeholder."""
        import app.match_words as words

        tr = translator_for(code)
        monkeypatch.setattr(words, "t", tr)
        # the gates of the strict protocol are none; a pool that is empty
        # leaves no tube over
        told = [words.left_reason(
            MatchResult(mode=MATCH_MODE_GROUPS, groups=[], unmatched=[], protocol=protocol),
            WhyLeft(reason, "A", 3.0, group, ("s",)))
            for reason in (*LEFT_REASONS, *MATCH_EMPTY_REASONS)
            for protocol in MATCHING_PROTOCOLS for group in (None, 1)
            if not (reason in (EMPTY_GATE_LIMIT, EMPTY_GATE_UNKNOWN)
                    and protocol == MATCHING_PROTOCOL_STRICT)]
        result = CurveMatchResult(
            mode=MATCH_MODE_GROUPS, groups=[], unmatched=[],
            pair_info={(0, 1): CurveDistanceInfo(float("inf"), 4, True, apart_at=((1.0, 2.0), (3.0,)))})
        told += [words.curve_left_reason(result, 0, WhyLeft(reason, "A", 3.0, 1), 1, "A")
                 for reason in (*LEFT_REASONS, *APART_REASONS)]
        told.append(words.apart_text(APART_NO_CURVES, ""))
        for text in told:
            assert text and "%{" not in text and "match_" not in text, text

    def test_the_voltages_are_told_each_with_its_own_lamp(self) -> None:
        """Whichever of the two stands first in the list."""
        low, high = measurement("A", scan((-20.0, -18.0))), measurement("B", scan((-3.0, -2.0)))
        for entries in ([low, high], [high, low]):
            tab = compare_tab(entries)
            match_all(tab)
            assert "(-20…-18 and -3…-2 V)" in said_of("A", summary(tab))
            assert "(-3…-2 and -20…-18 V)" in said_of("B", summary(tab))
            tab.close()

    def test_a_ranking_says_it_of_its_tubes_too(self) -> None:
        labels = ["A", "B", "X"]
        result = match_curves([*self.PAIR, measurement("X", scan((-20.0, -18.0)))], labels,
                              mode=MATCH_MODE_SIMILAR, anchor_idx=0)
        (why, near), = result.why_left
        assert (why.code, near) == (APART_GRIDS, 0)

    @pytest.mark.parametrize("sections", [(None, None), (1, 2)], ids=["one", "two"])
    def test_a_search_with_no_other_lamp_says_so(self, sections: tuple, told: List[str]) -> None:
        """Two measurements of a lamp, or one of each of its sections."""
        tab = compare_tab([measurement("A", scan(), day=day, an=an)
                           for day, an in enumerate(sections, start=1)])
        tab.matching.find_similar(0)
        assert told == [t("compare.match_No_data", count=2, lamps=1)]
        assert tab.matching.result is None
        tab.close()
