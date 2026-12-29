"""What a match tells of itself stands when the fields beside it change.

The certificate took the amplifier class from the list of the window at the
moment of printing: a pair matched for class A was graded for class B. The
index of a tube stood beside the index of another without a word of what each
was taken against -- two tubes compared with baselines of their own, 100 and
100 -- and the current at the catalogue point was a dash for a scan begun at
that very point.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional

import pytest

from app.compare_tab import CompareTab
from app.compare_table import _COL_GRP
from app.ui_theme import DELTA_QUALITY_COLOR_MAP
from i18n_setup import t
from lm19.constants import QUALITY_FAIR
from lm19.health_refs import (
    REFERENCE_KIND_DATASHEET, REFERENCE_KIND_PERSONAL, REFERENCE_KIND_TYPE)
from lm19.quality import AMP_CLASS_A, AMP_CLASS_AB, AMP_CLASS_B, AMP_CLASSES
from lm19.tube_matching import SECTIONS_MEAN, delta_quality, match_tubes
from tests._health_rig import health_lamp
from tests._tubes_to_match import (
    ANODES,
    IA_MA,
    UA_V,
    UG1_V,
    WHOLE_VOLTS,
    anode_current,
    certificate,
    compare_tab,
    groups,
    health_record,
    health_tab,
    match_all,
    measurement,
    scan,
    shifted,
    summary,
)

pytestmark = pytest.mark.usefixtures("qapp")

CLASS_WORDS = {AMP_CLASS_A: "compare.match_Class_A", AMP_CLASS_AB: "compare.match_Class_AB",
               AMP_CLASS_B: "compare.match_Class_B"}


def _choose_class(tab: CompareTab, amp_class: str) -> None:
    combo = tab.matching.amp_class_combo
    combo.setCurrentIndex(combo.findData(amp_class))


class TestTheClassOfAMatch:

    @pytest.fixture
    def matched(self) -> CompareTab:
        """A pair eight per cent apart: fair in class A, good in class B."""
        tab = compare_tab([measurement("L1", scan()), measurement("L2", scan(strength=1.085))])
        _choose_class(tab, AMP_CLASS_A)
        match_all(tab)
        delta = tab.matching.result.groups[0].delta
        assert delta_quality(delta, AMP_CLASS_A) == QUALITY_FAIR != delta_quality(delta, AMP_CLASS_B)
        yield tab
        tab.close()

    def _grade(self, tab: CompareTab) -> str:
        colour = tab.table.item(0, _COL_GRP).foreground().color()
        grade, = [grade for grade, of_it in DELTA_QUALITY_COLOR_MAP.items() if of_it == colour]
        return grade

    @pytest.mark.parametrize("chosen_later", AMP_CLASSES)
    def test_the_certificate_and_the_colours_stay_with_it(
            self, chosen_later: str, matched: CompareTab, monkeypatch: pytest.MonkeyPatch) -> None:
        printed, coloured, said = certificate(matched, monkeypatch), self._grade(matched), summary(matched)
        _choose_class(matched, chosen_later)
        # drawn anew by the sort of a column, by a new count of the sections
        matched.rows.sort_by(2)
        matched.matching.update_the_summary()
        assert certificate(matched, monkeypatch) == printed
        assert t("report.Cert_q_fair") in printed
        assert t("report.Cert_delta_compare", cls=t(CLASS_WORDS[AMP_CLASS_A])) in printed
        assert self._grade(matched) == coloured == QUALITY_FAIR
        assert summary(matched) == said

    @pytest.mark.parametrize("amp_class", AMP_CLASSES)
    def test_the_summary_names_it(self, amp_class: str, matched: CompareTab) -> None:
        _choose_class(matched, amp_class)
        match_all(matched)
        head = summary(matched).splitlines()[0]
        assert f"{t('compare.match_Amp_class')} {t(CLASS_WORDS[amp_class])}" in head


@pytest.mark.parametrize("far", [1.02, 1.60])
def test_the_summary_keeps_the_size_the_groups_were_asked_for(far: float) -> None:
    """Also of a match that made none: four tubes, the last of them farther
    from the rest than Max Δ."""
    tab = compare_tab([measurement(f"L{at}", scan(strength=k), day=at) for at, k in enumerate(
        (1.0, 1.01, 1.03, far), start=1)])
    tab.matching.max_delta_spin.setValue(10.0)
    tab.matching.group_size_combo.setCurrentText("4")
    match_all(tab)
    made = len(groups(tab))
    assert made == (1 if far < 1.1 else 0)
    tab.matching.group_size_combo.setCurrentText("2")
    tab.matching.update_the_summary()
    assert f"{t('compare.match_Summary')}: {made} × 4" in summary(tab)
    tab.close()


def _current_printed(line: str) -> float:
    """The current at the catalogue point of a line of a certificate: it
    stands behind the time the tube was measured at."""
    return float(re.search(r"\d\d:\d\d\s+(\d+\.\d)", line).group(1))


class TestTheCurrentAtTheCataloguePoint:

    def _printed(self, ug1s: List[float], monkeypatch: pytest.MonkeyPatch, *,
                 uas: tuple = ANODES) -> str:
        """The line of L1 in the certificate of it and its twin."""
        tab = compare_tab([measurement("L1", scan(ug1s, uas)),
                           measurement("L2", scan(ug1s, uas, strength=1.02))],
                          get_lamps=lambda: [health_lamp()])
        match_all(tab)
        text = certificate(tab, monkeypatch)
        tab.close()
        return text[text.index("L1 of 1"):text.index("L2 of 1")]

    @pytest.mark.parametrize("read_as", [-7.32, -7.30, -7.28, -7.26])
    def test_a_scan_begun_at_it_has_it(self, read_as: float, monkeypatch: pytest.MonkeyPatch) -> None:
        """-7.3 V set, and hundredths of a volt off read: the tube was
        measured there - and the current printed is that at the grid of the
        point, not at the one read beside it."""
        printed = self._printed([read_as, -6.0, -5.0], monkeypatch)
        assert _current_printed(printed) == pytest.approx(anode_current(UA_V, UG1_V), abs=0.15)

    @pytest.mark.parametrize("anode_read_as", [249.2, 250.6])
    def test_nor_does_the_reading_of_the_anode_take_it_away(
            self, anode_read_as: float, monkeypatch: pytest.MonkeyPatch) -> None:
        printed = self._printed([UG1_V, -6.0], monkeypatch,
                                uas=(100, 125, 150, 175, 200, 225, anode_read_as))
        assert f"{anode_current(anode_read_as, UG1_V):.1f}" in printed

    def test_between_two_curves_it_is_read(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """... as the current of a tube goes between them: a straight line
        from curve to curve passes above it."""
        printed = self._printed(list(WHOLE_VOLTS), monkeypatch)
        assert _current_printed(printed) == pytest.approx(anode_current(UA_V, UG1_V), abs=0.06)
        straight = 0.3 * anode_current(UA_V, -8.0) + 0.7 * anode_current(UA_V, -7.0)
        assert round(straight, 1) - anode_current(UA_V, UG1_V) > 0.06

    @pytest.mark.parametrize("ug1s, uas", [
        ([-6.8, -6.0, -5.0], ANODES), ([-9.0, -8.0, -7.8], ANODES),
        ([-8.0, -7.0], (100, 125, 150, 175, 200, 225))], ids=["the grid above", "the grid below", "the anode"])
    def test_a_scan_that_does_not_reach_around_it_has_a_dash(
            self, ug1s: List[float], uas: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
        printed = self._printed(ug1s, monkeypatch, uas=uas)
        # the date of make, the current and the slope of the record
        assert printed.count("—") == 3


def _pair_with(references: List[Optional[Dict]]) -> List[Dict]:
    """Two twins, each with what its index was taken against."""
    return [health_record(lamp, IA_MA * k, day=day, index=index, **(reference or {}))
            for (lamp, k, day, index), reference in zip(
                (("L1", 1.0, 1, 97.0), ("L2", 1.01, 2, 88.0)), references)]


SHEET = {"reference_kind": REFERENCE_KIND_DATASHEET, "reference_label": "Datasheet"}
OF_THE_TYPE = {"reference_kind": REFERENCE_KIND_TYPE, "reference_label": "EL84 JJ 2024"}
ANOTHER_OF_THE_TYPE = {"reference_kind": REFERENCE_KIND_TYPE, "reference_label": "EL84 Tesla"}


def _own(lamp: str) -> Dict:
    return {"reference_kind": REFERENCE_KIND_PERSONAL, "reference_label": lamp}


class TestWhatAnIndexIsTakenAgainst:

    def _printed(self, references: List[Optional[Dict]], monkeypatch: pytest.MonkeyPatch) -> str:
        tab = health_tab(_pair_with(references), monkeypatch)
        match_all(tab)
        assert groups(tab) == [["L1", "L2"]]
        text = certificate(tab, monkeypatch)
        tab.close()
        return text

    @pytest.mark.parametrize("reference, words", [
        (SHEET, t("report.Cert_ref_datasheet")),
        (OF_THE_TYPE, "EL84 JJ 2024"),
    ], ids=["the data sheet", "a reference of the type"])
    def test_one_reference_is_named_and_the_indices_stand_in_a_column(
            self, reference: Dict, words: str, monkeypatch: pytest.MonkeyPatch) -> None:
        text = self._printed([reference, reference], monkeypatch)
        assert f" {t('report.Cert_th_index')} " in text
        assert " 97 " in text and " 88 " in text
        assert words in text[text.index(t("report.Cert_index_against", reference="")[:12]):]

    @pytest.mark.parametrize("references, words", [
        ((_own("L1"), _own("L2")), ("L1 — 97 against the own baseline of L1",
                                    "L2 — 88 against the own baseline of L2")),
        ((SHEET, _own("L2")), ("L1 — 97 against the data sheet",
                               "L2 — 88 against the own baseline of L2")),
        ((OF_THE_TYPE, ANOTHER_OF_THE_TYPE), ("«EL84 JJ 2024»", "«EL84 Tesla»")),
    ], ids=["a baseline each", "the sheet and a baseline", "two references of the type"])
    def test_of_two_references_they_are_no_column(
            self, references: tuple, words: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
        """Side by side they read as one scale."""
        text = self._printed(list(references), monkeypatch)
        assert f" {t('report.Cert_th_index')} " not in text
        assert "cannot be compared" in text
        for word in words:
            assert word in text

    def test_two_baselines_without_a_name_are_two(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """An older record says it was compared with a baseline of its lamp,
        and not whose: that is another one for every lamp."""
        own = {"reference_kind": None, "reference_mode": REFERENCE_KIND_PERSONAL,
               "reference_label": None}
        text = self._printed([own, own], monkeypatch)
        assert "cannot be compared" in text
        assert "the own baseline of L1" in text and "the own baseline of L2" in text

    def test_two_sections_tested_against_two_references_have_no_mean_index(self) -> None:
        """L1 is taken as the mean of its sections, one of them compared with
        a baseline of its own; L2 has both by the data sheet."""
        entries = []
        for lamp, second in (("L1", _own("L1")), ("L2", SHEET)):
            for an, reference in ((1, SHEET), (2, second)):
                entry = health_record(lamp, day=an, index=90.0 + 4 * an, **reference)
                entry["conditions"]["an"] = an
                entries.append(entry)
        result = match_tubes(entries, sections=SECTIONS_MEAN)
        assert {record.lamp_id: record.index for record in result.groups[0].records} == {
            "L1": None, "L2": 96.0}

    def test_a_record_that_does_not_say_is_told_of_as_such(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        nothing = {"reference_kind": None, "reference_mode": None, "reference_label": None}
        assert t("report.Cert_ref_unknown") in self._printed([nothing, nothing], monkeypatch)

    def test_without_an_index_nothing_is_said_of_one(self, monkeypatch: pytest.MonkeyPatch) -> None:
        entries = _pair_with([SHEET, SHEET])
        for entry in entries:
            entry["health"]["index"] = None
        tab = health_tab(entries, monkeypatch)
        match_all(tab)
        text = certificate(tab, monkeypatch)
        tab.close()
        assert "ndex" not in text


def test_a_shifted_twin_is_in_the_same_certificate(monkeypatch: pytest.MonkeyPatch) -> None:
    """The tubes of a certificate may stand on two lattices: the current at
    the catalogue point is read off each on its own."""
    tab = compare_tab([measurement("L1", scan()), measurement("L2", scan(shifted(0.5)))],
                      get_lamps=lambda: [health_lamp()])
    match_all(tab)
    text = certificate(tab, monkeypatch)
    tab.close()
    for lamp in ("L1 of 1", "L2 of 1"):
        assert _current_printed(text[text.index(lamp):]) == pytest.approx(anode_current(UA_V, UG1_V), abs=0.1)
