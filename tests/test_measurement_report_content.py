"""What the measurement report says.

The report is the record a tube is judged, sold and archived by, so
every figure of it has to say where it was read and what it is compared
with. The pins below hold that: a table of measured value | nominal |
per cent of nominal with a footnote for the point, the zone and the
method; the verdict with what gave it and the scale it is read against;
the conditions of the run with what its protection stopped; the mode of
the measurement choosing the catalogue values (a pentode measured
triode-connected is not read against its pentode values); the stage of
the working line named in full next to its distortion figures.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import pytest

from app.plotting.legend import LEGEND_MODE_KEYS
from app.report import (
    _NOTE_MARKS,
    ReportStage,
    SrkBasis,
    build_report_lines,
    mode_word,
    srk_basis_of,
    verdict_word,
)
from app.report_sections import BRIEF_SECTION_IDS, SECTION_IDS
from app.stage_text import METHOD_AND_SOURCE_KEYS, stage_lines, stage_load, untrusted_reason
from i18n_setup import available_locales, translator_for
from lm19 import config as lamp_config_module
from lm19.amp_engine import AmpParams
from lm19.amplifier import SCREEN_RESISTOR_CIRCUITS, TRANSFORMER_CIRCUITS
from lm19.amplifier.constants import (
    BEYOND_SCAN_SHARE_MAX,
    KEY_GUESSED_SHARE,
    CIRCUIT_CF,
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    CIRCUITS,
    DIST_ERR_FEW_INTERSECTIONS,
    HD_METHOD_5POINT,
    HD_METHOD_AUTO,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_DFT,
    HD_METHODS,
    THD_NOT_A_STAGE_PCT,
    UNTRUSTED_BEYOND_SCAN,
    UNTRUSTED_NOT_A_STAGE,
    UNTRUSTED_NOT_SOLVED,
    UNTRUSTED_REASONS,
)
from lm19.config import (
    NOMINAL_KEYS,
    LampConfig,
    LampNominal,
    load_lamps,
)
from lm19.constants import (
    SRK_METHOD_COMPUTED,
    SRK_METHOD_MEASURED,
    SRK_METHOD_NONE,
    SRK_METHODS,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
    UG2_MODES,
    VERDICT_GOOD,
    VERDICT_NA,
    VERDICT_REPLACE,
    VERDICT_STRONG,
    VERDICT_WEAK,
    VERDICTS,
)
from lm19.label_formats import (
    MINUS_SIGN,
    NO_VALUE,
    as_set,
    power_text,
    significant,
)
from lm19.quality import (
    VERDICT_GOOD_MIN_PCT,
    VERDICT_STRONG_MIN_PCT,
    VERDICT_WEAK_MIN_PCT,
    QualityReport,
    compute_quality,
    nominal_of,
)
from lm19.scan.events import (
    CURVE_OUTCOMES_KEY,
    CURVE_STATUS_COMPLETED,
    CURVE_STATUS_PA_PARTIAL,
    CURVE_STATUS_PG2_BREAK,
    CURVE_STATUS_USER_STOP,
    CURVE_STOPS_AT_LIMIT,
    SCAN_CURVE_STATUSES,
    curve_outcomes,
)

EN = translator_for("en")
SEP = EN("report.List_sep")
TAB = "\t"


# ── the tubes ──────────────────────────────────────────────────────────

# The values of a pentode with its screen tied to the anode: another
# point and other figures than the pentode ones, none of them equal.
TIED = LampNominal(ua=250.0, ug1=-8.5, ug2=250.0, ia=36.0, ig2=0.0,
                   s=10.0, r=2.0, k=19.5)


def _pentode(**changed: object) -> LampConfig:
    card: Dict = dict(
        tube_type="PEN", socket="B", anodes=1, warmup_s=60,
        topology=TOPOLOGY_PENTODE, uh=6.3, ih=0.76, ug1=-7.3, ua=250.0,
        ia=48.0, ug2=250.0, ig2=5.5, s=11.0, r=40.0, k=19.0,
        ranges={}, limits={}, pa_max=12.0, pig2_max=2.0,
        ua_max_limit=300.0, ia_max_limit=65.0)
    card.update(changed)
    return LampConfig(**card)


def _triode() -> LampConfig:
    return LampConfig(
        tube_type="TRI", socket="A", anodes=2, warmup_s=60,
        topology=TOPOLOGY_TRIODE, uh=12.6, ih=0.15, ug1=-2.0, ua=250.0,
        ia=1.2, ug2=0.0, ig2=0.0, s=1.6, r=62.5, k=100.0,
        ranges={}, limits={}, pa_max=1.0)


# Nearest to the pentode point (250 V, -7.3 V, 250 V) is the second
# one; nearest to the tied point (250 V, -8.5 V) is the third.
POINTS: List[Dict] = [
    {"ua": 200.0, "ug1": -7.0, "ug2": 250.0, "ia": 40.0, "ig2": 6.0},
    # measured at the catalogue points of the tube: of its pentode
    # values, and of its values with the screen tied to the anode
    {"ua": 250.0, "ug1": -7.3, "ug2": 250.0, "ia": 44.7, "ig2": 2.31},
    {"ua": 250.0, "ug1": -8.5, "ug2": 250.0, "ia": 30.0, "ig2": 1.9},
    {"ua": 300.0, "ug1": -7.5, "ug2": 200.0, "ia": 46.0, "ig2": 1.5},
]
SRK = {"s": 8.02, "r": 45.1, "k": 362.0, "uncertainty": {"s_rel": 0.03}}
SRK_TIED = {"s": 9.1, "r": 2.2, "k": 20.0}
TRIODE_POINTS: List[Dict] = [
    {"ua": 200.0, "ug1": -1.5, "ia": 1.4},
    {"ua": 250.0, "ug1": -2.0, "ia": 0.952},
]
SRK_TRIODE = {"s": 1.52, "r": 60.0, "k": 91.2}

META: Dict = {
    "name": "E1 pentode",
    "timestamp": "2026-11-25T06:16:43",
    "topology": TOPOLOGY_PENTODE,
    "srk_method": SRK_METHOD_COMPUTED,
    # the bounds the S/R/K were read in ...
    "zone": {"ua_min": 240.0, "ua_max": 260.0,
             "ug1_min": -8.0, "ug1_max": -6.0},
    # ... and the zone as it was set: other bounds, and the screen
    "_zone": {"ua_min": 1.0, "ua_max": 2.0, "ug1_min": -3.0,
              "ug1_max": -4.0, "ug2": 250.0},
    "scan": {
        "ua": {"start": 0.0, "stop": 300.0, "step": 10.0},
        "ug1": {"start": -12.04333, "stop": 0.0, "step": 1.0},
        "ug2": {"start": 150.0, "stop": 250.0, "step": 50.0},
        "uh": 6.3, "ih": 0.76,
        "ug2_mode": TOPOLOGY_PENTODE,
        "pa_max_w": 12.0, "pa_over_pct": 10.0,
        "pig2_max_w": 2.0, "pig2_over_pct": 0.0,
    },
    CURVE_OUTCOMES_KEY: {
        CURVE_STATUS_COMPLETED: 8, CURVE_STATUS_PA_PARTIAL: 10,
        CURVE_STATUS_PG2_BREAK: 4, CURVE_STATUS_USER_STOP: 1},
}


def _meta(**scan: object) -> Dict:
    """The record with some of its scan settings changed."""
    meta = json.loads(json.dumps(META))
    meta["scan"].update(scan)
    return meta


STAGE = ReportStage(
    params=AmpParams(circuit=CIRCUIT_SE_XFMR, ub=260.0, ra=5.2, ra_dc=0.2,
                     ug1_bias=-7.3, ug2_filter=250.0),
    figures={"thd": 4.9, "hd2": 4.5, "hd3": 1.85, "pout_mw": 4200.0,
             "ua_0": 245.3, "ia_0": 48.04, "half_swing": 6.8,
             "method": HD_METHOD_CHEBYSHEV})


def _lines(lamp: Optional[LampConfig] = None, *,
           mode: Optional[str] = TOPOLOGY_PENTODE,
           points: Optional[List[Dict]] = None,
           srk: Optional[Dict] = None,
           meta: Optional[Dict] = None,
           stage: Optional[ReportStage] = STAGE,
           sections: Optional[set] = None,
           tr=None, **more: object) -> List:
    """The report of the pentode, unless told otherwise."""
    lamp = lamp if lamp is not None else _pentode()
    points = POINTS if points is None else points
    srk = SRK if srk is None else srk
    return build_report_lines(
        "PEN", "E1", lamp, points, srk,
        compute_quality(points, lamp, srk, mode=mode), stage, "1968-04",
        sections=sections, scan_meta=META if meta is None else meta,
        tr=tr, mode=mode, **more)


def _text(lines: List) -> str:
    return "\n".join(text for _, text in lines)


def _of(lines: List, role: str) -> List[str]:
    return [text for line_role, text in lines if line_role == role]


def _row(lines: List, name: str) -> List[str]:
    """The cells of the table row whose name starts with ``name``."""
    found = [text.split(TAB) for text in _of(lines, "row")
             if text.split(TAB)[0].rstrip("".join(_NOTE_MARKS)) == name]
    assert len(found) == 1, (name, _of(lines, "row"))
    return found[0]


def _note_of(lines: List, cell: str) -> List[str]:
    """The footnotes the marks of a row name point at, in order."""
    notes = {text[0]: text[2:] for text in _of(lines, "note")
             if text[0] in _NOTE_MARKS}
    return [notes[mark] for mark in cell if mark in _NOTE_MARKS]


# ── numbers of a document ──────────────────────────────────────────────


class TestTheNumbersOfADocument:

    @pytest.mark.parametrize("value, text", [
        (48.04, "48.0"), (8.0, "8.00"), (250.4, "250"), (0.0456, "0.0456"),
        (99.96, "100"), (1234.5, "1230"), (0.952, "0.952"),
        (-7.345, MINUS_SIGN + "7.34"), (0.0, "0"),
    ])
    def test_a_measured_value_has_three_significant_digits(
        self, value: float, text: str,
    ) -> None:
        assert significant(value) == text

    @pytest.mark.parametrize("value", [None, float("nan"), float("inf")])
    def test_no_value_is_a_dash(self, value: Optional[float]) -> None:
        assert significant(value) == NO_VALUE
        assert as_set(value) == NO_VALUE
        assert power_text(value) == NO_VALUE

    @pytest.mark.parametrize("value, text", [
        (250.0, "250"), (-7.3, MINUS_SIGN + "7.3"),
        (-1.04333, MINUS_SIGN + "1.04"), (0.04, "0.04"), (1250.0, "1250"),
        (0.0, "0"), (-0.0, "0"), (6.3, "6.3"),
        (-12.25, MINUS_SIGN + "12.25"), (287.5, "287.5"), (208.58, "208.58"),
        (-12.04333, MINUS_SIGN + "12"), (0.4561, "0.456"),
    ])
    def test_a_set_value_is_printed_as_entered(
        self, value: float, text: str,
    ) -> None:
        """Three digits of it all made 288 V of the 287.5 on the panel. (A
        setting as the device holds it, -12.04333 V, is the -12 it was.)"""
        assert as_set(value) == text

    @pytest.mark.parametrize("milliwatts, text", [
        (40.0, "40.0 mW"), (999.4, "999 mW"), (999.6, "1.00 W"),
        (1000.0, "1.00 W"), (4200.0, "4.20 W"),
    ])
    def test_a_power_has_one_unit_rule(
        self, milliwatts: float, text: str,
    ) -> None:
        assert power_text(milliwatts) == text


# ── the catalogue values depend on the mode ────────────────────────────


class TestTheNominalOfAMode:

    def test_a_pentode_is_compared_with_its_own_values(self) -> None:
        lamp = _pentode(triode_connected=TIED)
        nominal = lamp.nominal_for(TOPOLOGY_PENTODE)
        assert {key: getattr(nominal, key) for key in NOMINAL_KEYS} == {
            key: getattr(lamp, key) for key in NOMINAL_KEYS}

    def test_a_tied_pentode_is_compared_with_the_tied_values(self) -> None:
        assert _pentode(triode_connected=TIED).nominal_for(
            TOPOLOGY_TRIODE_CONNECTED) is TIED

    def test_a_tied_pentode_without_such_values_has_no_nominal(self) -> None:
        assert _pentode().nominal_for(TOPOLOGY_TRIODE_CONNECTED) is None

    @pytest.mark.parametrize("mode", sorted(UG2_MODES) + [None])
    def test_a_triode_has_one_set_of_values(
        self, mode: Optional[str],
    ) -> None:
        lamp = _triode()
        assert lamp.nominal_for(mode).k == lamp.k

    def test_a_pentode_of_an_unknown_mode_keeps_its_values(self) -> None:
        assert _pentode(triode_connected=TIED).nominal_for(None).r == 40.0

    def test_the_names_of_a_nominal_are_its_fields(self) -> None:
        assert set(NOMINAL_KEYS) == set(LampNominal.__dataclass_fields__)

    def test_a_configuration_that_knows_no_modes_is_its_own_nominal(
        self,
    ) -> None:
        class Plain:
            ua = 100.0

        plain = Plain()
        assert nominal_of(plain, TOPOLOGY_TRIODE_CONNECTED) is plain
        assert nominal_of(None, TOPOLOGY_PENTODE) is None


class TestTheCardOfATube:
    """The loader reads the tied values off the card of the tube."""

    @pytest.fixture
    def cards(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        def write(lamps: List[Dict]) -> List[LampConfig]:
            folder = tmp_path / "config"
            folder.mkdir(exist_ok=True)
            (folder / "lamps.json").write_text(
                json.dumps({"lamps": lamps}), encoding="utf-8")
            monkeypatch.setattr(lamp_config_module, "_resolve_paths",
                                lambda: tmp_path)
            return load_lamps()
        return write

    def test_each_value_lands_in_its_own_field(self, cards) -> None:
        tied = {key: float(n + 3) for n, key in enumerate(NOMINAL_KEYS)}
        tied["ug1"] *= -1       # (without its minus the card is refused)
        lamp = cards([{"type": "PEN", "ua": 250, "ug1": -7.3, "ug2": 250,
                       TOPOLOGY_TRIODE_CONNECTED: tied}])[0]
        assert {key: getattr(lamp.triode_connected, key)
                for key in NOMINAL_KEYS} == tied

    def test_a_card_without_them_has_none(self, cards) -> None:
        lamp = cards([{"type": "PEN", "ua": 250, "ug1": -7.3,
                       "ug2": 250}])[0]
        assert lamp.triode_connected is None

    def test_a_value_the_card_leaves_out_is_zero(self, cards) -> None:
        lamp = cards([{"type": "PEN", "ua": 250, "ug1": -7.3, "ug2": 250,
                       TOPOLOGY_TRIODE_CONNECTED: {"ua": 250, "ia": 36}}])[0]
        assert lamp.triode_connected.ia == 36.0
        assert lamp.triode_connected.s == 0.0

    def test_the_shipped_cards_give_them_to_pentodes_only(self) -> None:
        tied_cards = [lamp for lamp in load_lamps()
                      if lamp.triode_connected is not None]
        assert tied_cards, "no card carries a triode connection"
        for lamp in tied_cards:
            tied = lamp.triode_connected
            assert not lamp.is_triode, lamp.tube_type
            assert tied.ua > 0 and tied.ia > 0, lamp.tube_type
            # with its screen on the anode a pentode has the internal
            # resistance of a triode: far below its pentode one
            assert not (tied.r and lamp.r) or tied.r < lamp.r, \
                lamp.tube_type


class TestTheQualityOfAMode:

    def test_a_true_triode_said_to_be_tied_is_still_a_triode(self) -> None:
        """A triode has no screen to strap: whatever mode its record
        names, its slope and its resistance are compared — only a
        PENTODE strapped as a triode is read by its cathode current."""
        quality = compute_quality(TRIODE_POINTS, _triode(), SRK_TRIODE,
                                  mode=TOPOLOGY_TRIODE_CONNECTED)
        assert not quality.cathode_current
        assert quality.s_pct == pytest.approx(1.52 / 1.6 * 100.0)
        assert quality.r_pct == pytest.approx(60.0 / 62.5 * 100.0)
        assert quality.k_pct == pytest.approx(91.2 / 100.0 * 100.0)

    @pytest.mark.parametrize("lamp,points,mode", [
        (_pentode(triode_connected=LampNominal(
            ua=250.0, ug1=-8.5, ug2=250.0, ia=36.0, ig2=5.0,
            s=10.0, r=2.0, k=19.5)), POINTS, TOPOLOGY_TRIODE_CONNECTED),
        (LampConfig(
            tube_type="TRI", socket="A", anodes=2, warmup_s=60,
            topology=TOPOLOGY_TRIODE, uh=12.6, ih=0.15, ug1=-2.0, ua=250.0,
            ia=1.2, ug2=0.0, ig2=0.4, s=1.6, r=62.5, k=100.0,
            ranges={}, limits={}, pa_max=1.0),
         [dict(point, ig2=0.3) for point in TRIODE_POINTS],
         TOPOLOGY_TRIODE),
    ])
    def test_a_tube_without_a_screen_of_its_own_has_no_screen_score(
        self, lamp, points, mode,
    ) -> None:
        """Even where its card names a screen current and its points
        read one: strapped to the anode, the screen current is part of
        the cathode current already."""
        quality = compute_quality(points, lamp, None, mode=mode)
        assert quality.ia_pct is not None
        assert quality.ig2_pct is None

    @pytest.mark.parametrize("name,verdict", [
        ("VERDICT_STRONG_MIN_PCT", VERDICT_STRONG),
        ("VERDICT_GOOD_MIN_PCT", VERDICT_GOOD),
        ("VERDICT_WEAK_MIN_PCT", VERDICT_WEAK),
    ])
    def test_a_score_on_a_threshold_takes_the_better_verdict(
        self, monkeypatch: pytest.MonkeyPatch, name: str, verdict: str,
    ) -> None:
        """"Strong from 110 %": the threshold itself belongs to the
        class it opens. The threshold is set to the very score of the
        tube — a product of two floats does not land on a round number."""
        from lm19 import quality as quality_module

        score = compute_quality(POINTS, _pentode(), SRK,
                                mode=TOPOLOGY_PENTODE).score
        thresholds = {"VERDICT_STRONG_MIN_PCT": score + 20.0,
                      "VERDICT_GOOD_MIN_PCT": score + 10.0,
                      "VERDICT_WEAK_MIN_PCT": score + 5.0}
        # the classes above the one under test stay out of reach, the
        # ones below it fall in line under it
        order = list(thresholds)
        for other in order[order.index(name):]:
            thresholds[other] = score - 10.0 * (
                order.index(other) - order.index(name))
        for key, value in thresholds.items():
            monkeypatch.setattr(quality_module, key, value)
        assert getattr(quality_module, name) == score
        assert compute_quality(POINTS, _pentode(), SRK,
                               mode=TOPOLOGY_PENTODE).verdict == verdict

    def test_a_pentode_is_read_at_its_own_point(self) -> None:
        quality = compute_quality(POINTS, _pentode(triode_connected=TIED),
                                  SRK, mode=TOPOLOGY_PENTODE)
        assert quality.point is POINTS[1]
        assert quality.current_ma == 44.7 and not quality.cathode_current
        assert quality.ia_pct == pytest.approx(44.7 / 48.0 * 100.0)
        assert quality.ig2_pct == pytest.approx(2.31 / 5.5 * 100.0)
        assert quality.s_pct == pytest.approx(8.02 / 11.0 * 100.0)
        assert quality.r_pct == pytest.approx(45.1 / 40.0 * 100.0)
        # the catalogue factor of a pentode is another quantity
        assert quality.k_pct is None
        assert quality.score == pytest.approx(
            (quality.ia_pct + quality.s_pct) / 2.0)

    def test_a_tied_pentode_is_read_by_its_cathode_current(self) -> None:
        quality = compute_quality(POINTS, _pentode(triode_connected=TIED),
                                  SRK_TIED, mode=TOPOLOGY_TRIODE_CONNECTED)
        assert quality.point is POINTS[2]
        assert quality.cathode_current
        assert quality.current_ma == pytest.approx(30.0 + 1.9)
        assert quality.ia_pct == pytest.approx(31.9 / 36.0 * 100.0)
        assert quality.k_pct == pytest.approx(20.0 / 19.5 * 100.0)
        # the slope and the resistance are of the anode current alone
        assert quality.s_pct is None and quality.r_pct is None
        assert quality.ig2_pct is None
        assert quality.score == pytest.approx(quality.ia_pct)
        assert not quality.no_nominal

    def test_a_tied_point_has_no_screen_coordinate(self) -> None:
        """The only point at the catalogue voltages reads a screen
        voltage far from the catalogue one: with the screen tied to the
        anode that is no coordinate of the point."""
        far_screen = dict(POINTS[2], ug2=20.0, ia=33.0)
        quality = compute_quality(
            POINTS[:2] + [far_screen], _pentode(triode_connected=TIED),
            None, mode=TOPOLOGY_TRIODE_CONNECTED)
        assert quality.point is far_screen

    def test_a_tied_pentode_without_values_is_not_compared(self) -> None:
        quality = compute_quality(POINTS, _pentode(), SRK,
                                  mode=TOPOLOGY_TRIODE_CONNECTED)
        assert quality.no_nominal and quality.verdict == "N/A"
        assert (quality.ia_pct, quality.s_pct, quality.r_pct,
                quality.k_pct, quality.point) == (None,) * 5

    def test_a_tied_pentode_without_a_screen_reading_keeps_its_anode(
        self,
    ) -> None:
        strapped = [{"ua": 250.0, "ug1": -8.5, "ia": 34.0}]
        quality = compute_quality(strapped, _pentode(triode_connected=TIED),
                                  None, mode=TOPOLOGY_TRIODE_CONNECTED)
        assert quality.current_ma == 34.0

    def test_a_triode_is_read_by_its_anode_current(self) -> None:
        stray = [dict(point, ig2=0.3) for point in TRIODE_POINTS]
        quality = compute_quality(stray, _triode(), SRK_TRIODE,
                                  mode=TOPOLOGY_TRIODE)
        assert quality.current_ma == 0.952 and not quality.cathode_current
        assert quality.ig2_pct is None
        assert quality.k_pct == pytest.approx(91.2)
        assert quality.s_pct == pytest.approx(95.0)

    @pytest.mark.parametrize("threshold, at, below", [
        (VERDICT_STRONG_MIN_PCT, VERDICT_STRONG, VERDICT_GOOD),
        (VERDICT_GOOD_MIN_PCT, VERDICT_GOOD, VERDICT_WEAK),
        (VERDICT_WEAK_MIN_PCT, VERDICT_WEAK, VERDICT_REPLACE),
    ])
    def test_a_threshold_belongs_to_the_better_verdict(
        self, threshold: float, at: str, below: str,
    ) -> None:
        lamp = _triode()

        def verdict(pct: float) -> str:
            point = {"ua": lamp.ua, "ug1": lamp.ug1,
                     "ia": lamp.ia * pct / 100.0}
            return compute_quality([point], lamp, None,
                                   mode=TOPOLOGY_TRIODE).verdict

        assert verdict(threshold) == at
        assert verdict(threshold - 0.5) == below


# ── the heading ────────────────────────────────────────────────────────


class TestTheHeading:

    def test_the_title_names_the_tube_the_lamp_and_the_mode(self) -> None:
        assert _lines()[0] == (
            "title", "Tube Test Report: PEN · E1 · pentode")

    @pytest.mark.parametrize("mode", sorted(UG2_MODES))
    def test_every_mode_is_said_in_words(self, mode: str) -> None:
        word = EN(LEGEND_MODE_KEYS[mode])
        title = _lines(mode=mode)[0][1]
        assert title.endswith(" · " + word)
        assert mode_word(mode, EN) == word

    def test_every_mode_has_a_word(self) -> None:
        assert set(LEGEND_MODE_KEYS) == set(UG2_MODES)

    def test_a_mode_without_a_word_stays_visible(self) -> None:
        assert mode_word("something new", EN) == "something new"

    def test_a_title_without_a_lamp_or_a_mode_has_no_loose_ends(
        self,
    ) -> None:
        assert build_report_lines("PEN", "")[0] == (
            "title", "Tube Test Report: PEN")

    def test_the_measurement_is_named_with_the_minute_it_was_taken(
        self,
    ) -> None:
        assert ("body", "Measurement: E1 pentode, taken 2026-11-25 06:16"
                ) in _lines()

    def test_the_measurement_is_named_in_the_brief_report_too(self) -> None:
        assert "2026-11-25 06:16" in _text(
            _lines(sections=set(BRIEF_SECTION_IDS)))

    def test_a_time_that_is_no_date_stays_as_written(self) -> None:
        meta = dict(META, timestamp="yesterday evening")
        assert "taken yesterday evening" in _text(_lines(meta=meta))

    def test_a_report_without_a_record_names_no_measurement(self) -> None:
        assert "Measurement:" not in _text(_lines(meta={}))

    def test_the_date_of_the_document_is_not_in_the_body(self) -> None:
        assert "Date:" not in _text(_lines())

    def test_the_date_of_manufacture_is_printed_when_known(self) -> None:
        assert ("body", "Manufactured: 1968-04") in _lines()
        assert "Manufactured" not in _text(
            build_report_lines("PEN", "E1", mfg_date=""))


# ── the conditions of the run ──────────────────────────────────────────


class TestTheConditionsOfTheRun:

    def test_the_heater_is_named_by_what_was_set(self) -> None:
        assert ("body", "Heater setting: Uh 6.3 V, Ih 0.76 A") in _lines()

    def test_a_heater_current_not_set_is_not_a_current_of_zero(
        self,
    ) -> None:
        lines = _lines(meta=_meta(ih=0))
        assert ("body", "Heater setting: Uh 6.3 V") in lines
        assert "Ih" not in _text(lines)

    def test_a_heater_not_set_at_all_has_no_line(self) -> None:
        assert "Heater" not in _text(_lines(meta=_meta(uh=0, ih=0)))

    def test_the_ranges_of_a_pentode(self) -> None:
        assert ("body",
                "Scan: Ua 0…300 V, step 10 V; "
                f"Ug1 {MINUS_SIGN}12…0 V, step 1 V; "
                "Ug2 150…250 V, step 50 V") in _lines()

    def test_a_screen_held_at_one_voltage_is_one_voltage(self) -> None:
        meta = _meta(ug2={"start": 250.0, "stop": 250.0, "step": 0.0})
        assert "; Ug2 250 V" in _text(_lines(meta=meta))

    @pytest.mark.parametrize("offset, text", [
        (0.0, "Ug2 = Ua + 0 V"), (-5.0, f"Ug2 = Ua {MINUS_SIGN} 5 V"),
        (12.5, "Ug2 = Ua + 12.5 V"),
    ])
    def test_a_screen_tied_to_the_anode_is_said_so(
        self, offset: float, text: str,
    ) -> None:
        meta = _meta(ug2_mode=TOPOLOGY_TRIODE_CONNECTED, ug2_offset=offset)
        scan = [line for line in _of(
            _lines(mode=TOPOLOGY_TRIODE_CONNECTED, meta=meta), "body")
            if line.startswith("Scan:")]
        assert scan == [
            f"Scan: Ua 0…300 V, step 10 V; "
            f"Ug1 {MINUS_SIGN}12…0 V, step 1 V; {text}"]

    def test_a_triode_has_no_screen_among_its_ranges(self) -> None:
        meta = _meta(ug2_mode=TOPOLOGY_TRIODE)
        lines = _lines(_triode(), mode=TOPOLOGY_TRIODE, meta=meta,
                       points=TRIODE_POINTS, srk=SRK_TRIODE, stage=None)
        assert "Ug2" not in _text(lines)

    def test_the_mode_of_the_series_outranks_the_record(self) -> None:
        """A record that calls a tied scan a pentode scan does not make
        the report print screen levels the scan never had."""
        lines = _lines(mode=TOPOLOGY_TRIODE_CONNECTED)
        assert "Ug2 = Ua + 0 V" in _text(lines)
        assert "Ug2 150" not in _text(lines)

    def test_a_range_that_was_not_stepped_through_has_no_step(self) -> None:
        meta = _meta(ua={"start": 100.0, "stop": 250.0, "step": 0})
        assert "Ua 100…250 V;" in _text(_lines(meta=meta))

    def test_the_limits_the_run_was_made_with(self) -> None:
        assert ("body", "Protection limits of the run: "
                        "Pa 12 W + 10 %, Pg2 2 W") in _lines()

    def test_a_run_without_a_screen_limit_names_none(self) -> None:
        lines = _lines(meta=_meta(pig2_max_w=0.0, pa_over_pct=0.0))
        assert ("body", "Protection limits of the run: Pa 12 W") in lines

    def test_a_record_that_keeps_no_limits_prints_none(self) -> None:
        meta = _meta()
        for key in ("pa_max_w", "pig2_max_w"):
            del meta["scan"][key]
        assert "Protection limits" not in _text(_lines(meta=meta))

    def test_what_the_protection_stopped(self) -> None:
        lines = _lines()
        assert ("body", "Curves stopped at a protection limit: "
                        "14 of 23 (Pa 10, Pg2 4)") in lines
        assert ("body", EN("report.Scan_unfinished", n=1)) in lines

    @pytest.mark.parametrize("status, limit",
                             sorted(CURVE_STOPS_AT_LIMIT.items()))
    def test_each_stop_is_counted_under_its_limit(
        self, status: str, limit: str,
    ) -> None:
        meta = dict(META)
        meta[CURVE_OUTCOMES_KEY] = {status: 3, CURVE_STATUS_COMPLETED: 2}
        assert f"3 of 5 ({limit} 3)" in _text(_lines(meta=meta))

    def test_every_stop_at_a_limit_names_the_limit_of_its_status(
        self,
    ) -> None:
        """The statuses are named after what stopped the curve; the map
        of the report follows the names, all of them."""
        names = {"pa": "Pa", "pg2": "Pg2", "ig2": "Ig2", "ia": "Ia"}
        expected = {status: names[status.split("_")[0]]
                    for status in SCAN_CURVE_STATUSES
                    if status.split("_")[0] in names}
        assert CURVE_STOPS_AT_LIMIT == expected

    def test_a_run_nothing_stopped_says_so(self) -> None:
        meta = dict(META)
        meta[CURVE_OUTCOMES_KEY] = {CURVE_STATUS_COMPLETED: 7}
        lines = _lines(meta=meta)
        assert ("body", EN("report.Scan_stops_none", total=7)) in lines
        assert EN("report.Scan_unfinished", n=0).split(":")[0] \
            not in _text(lines)

    def test_a_record_that_does_not_say_prints_nothing_about_stops(
        self,
    ) -> None:
        meta = {key: value for key, value in META.items()
                if key != CURVE_OUTCOMES_KEY}
        assert "protection limit:" not in _text(_lines(meta=meta))

    def test_the_conditions_are_a_section(self) -> None:
        text = _text(_lines(sections=set(SECTION_IDS) - {"scan_settings"}))
        for gone in ("Heater setting", "Scan:", "Protection limits",
                     "protection limit:"):
            assert gone not in text

    @pytest.mark.parametrize("points, count", [(POINTS, 4), ([], 0)])
    def test_the_points_are_counted(self, points: List, count: int) -> None:
        lines = build_report_lines("PEN", "E1", points=points)
        assert ("body", f"Points measured: {count}") in lines

    def test_the_outcome_of_a_run_is_counted_by_status(self) -> None:
        curves = [{"status": CURVE_STATUS_PA_PARTIAL}] * 3 + [
            {"status": CURVE_STATUS_COMPLETED}, {"ug1": -1.0},
            {"status": CURVE_STATUS_PG2_BREAK}] * 2
        assert curve_outcomes(curves) == {
            CURVE_STATUS_PA_PARTIAL: 3, CURVE_STATUS_COMPLETED: 2,
            CURVE_STATUS_USER_STOP: 2, CURVE_STATUS_PG2_BREAK: 2}
        assert curve_outcomes([]) == {}


# ── the catalogue and the table ────────────────────────────────────────


class TestTheCatalogueLines:

    def test_the_point_of_a_pentode(self) -> None:
        assert ("body", f"Catalogue point: Ua 250 V, Ug1 {MINUS_SIGN}7.3 V,"
                        " Ug2 250 V; heater 6.3 V") in _lines()

    def test_the_point_of_a_triode_has_no_screen(self) -> None:
        lines = _lines(_triode(), mode=TOPOLOGY_TRIODE,
                       points=TRIODE_POINTS, srk=SRK_TRIODE, meta={})
        assert ("body", f"Catalogue point: Ua 250 V, Ug1 {MINUS_SIGN}2 V;"
                        " heater 12.6 V") in lines

    def test_the_limits_the_catalogue_gives(self) -> None:
        assert ("body", "Catalogue limits: Pa max 12 W, Pg2 max 2 W, "
                        "Ik max 65 mA, Ua max 300 V") in _lines()

    def test_only_the_limits_the_catalogue_gives(self) -> None:
        lines = _lines(_triode(), mode=TOPOLOGY_TRIODE,
                       points=TRIODE_POINTS, srk=SRK_TRIODE, meta={})
        assert ("body", "Catalogue limits: Pa max 1 W") in lines

    def test_the_catalogue_is_a_section(self) -> None:
        text = _text(_lines(sections=set(SECTION_IDS) - {"nominal"}))
        assert "Catalogue" not in text


class TestTheTable:

    def test_the_heading_of_the_table(self) -> None:
        assert _of(_lines(), "head") == [TAB.join((
            "Parameter", "Measured", "Nominal", "% of nominal"))]

    def test_the_rows_of_a_pentode(self) -> None:
        lines = _lines()
        one, two, three = _NOTE_MARKS[:3]
        assert _of(lines, "row") == [
            TAB.join(("Ia, mA" + one, "44.7", "48", "93 %")),
            TAB.join(("Ig2, mA" + one, "2.31", "5.5", "42 %")),
            TAB.join(("S, mA/V" + two, "8.02 ±3 %", "11", "73 %")),
            TAB.join(("Ri, kΩ" + two, "45.1", "40", "113 %")),
            TAB.join(("µ = S·Ri" + two + three, "362", NO_VALUE, NO_VALUE)),
        ]

    def test_the_current_says_where_it_was_read(self) -> None:
        lines = _lines()
        assert _note_of(lines, _row(lines, "Ia, mA")[0]) == [EN(
            "report.Note_point",
            point=f"Ua 250 V, Ug1 {MINUS_SIGN}7.30 V, Ug2 250 V")]

    def test_the_slope_says_where_and_how_it_was_obtained(self) -> None:
        lines = _lines()
        zone = (f"Ua 240…260 V, Ug1 {MINUS_SIGN}8…{MINUS_SIGN}6 V, "
                "Ug2 250 V")
        expected = [EN("report.Note_zone", zone=zone) + "; "
                    + EN("report.Srk_computed")]
        assert _note_of(lines, _row(lines, "S, mA/V")[0]) == expected
        assert _note_of(lines, _row(lines, "Ri, kΩ")[0]) == expected

    def test_the_factor_of_a_pentode_is_not_compared(self) -> None:
        lines = _lines()
        cells = _row(lines, "µ = S·Ri")
        assert cells[2:] == [NO_VALUE, NO_VALUE]
        assert _note_of(lines, cells[0])[-1] == EN(
            "report.Note_mu_pentode", k="19")

    def test_a_pentode_whose_card_gives_no_factor_needs_no_note(
        self,
    ) -> None:
        lines = _lines(_pentode(k=0.0))
        assert _row(lines, "µ = S·Ri")[1:] == ["362", NO_VALUE, NO_VALUE]
        assert EN("report.Note_mu_pentode", k="0").split(";")[0] \
            not in _text(lines)

    def test_the_rows_of_a_triode(self) -> None:
        lines = _lines(_triode(), mode=TOPOLOGY_TRIODE,
                       points=TRIODE_POINTS, srk=SRK_TRIODE, meta={})
        assert _of(lines, "row") == [
            TAB.join(("Ia, mA" + _NOTE_MARKS[0], "0.952", "1.2", "79 %")),
            TAB.join(("S, mA/V", "1.52", "1.6", "95 %")),
            TAB.join(("Ri, kΩ", "60.0", "62.5", "96 %")),
            TAB.join(("µ = S·Ri", "91.2", "100", "91 %")),
        ]
        assert _of(lines, "note")[0] == _NOTE_MARKS[0] + " " + EN(
            "report.Note_point", point=f"Ua 250 V, Ug1 {MINUS_SIGN}2.00 V")

    def test_an_uncertainty_follows_its_own_value(self) -> None:
        srk = {"s": 11.0, "r": 38.0, "k": 418.0,
               "uncertainty": {"s_rel": 0.02, "r_rel": 0.031,
                               "k_rel": 0.04}}
        lines = _lines(srk=srk)
        assert _row(lines, "S, mA/V")[1] == "11.0 ±2 %"
        assert _row(lines, "Ri, kΩ")[1] == "38.0 ±3 %"
        assert _row(lines, "µ = S·Ri")[1] == "418 ±4 %"

    def test_a_value_not_obtained_is_a_dash(self) -> None:
        srk = {"s": 11.0, "r": None, "k": None,
               "uncertainty": {"r_rel": 0.05}}
        lines = _lines(srk=srk)
        assert _row(lines, "Ri, kΩ")[1] == NO_VALUE
        assert _row(lines, "µ = S·Ri")[1] == NO_VALUE

    def test_no_srk_no_rows_of_it(self) -> None:
        names = [row.split(TAB)[0] for row in _of(
            build_report_lines(
                "PEN", "E1", _pentode(), POINTS, None,
                compute_quality(POINTS, _pentode(), None,
                                mode=TOPOLOGY_PENTODE),
                mode=TOPOLOGY_PENTODE), "row")]
        assert [name.rstrip("".join(_NOTE_MARKS)) for name in names] == [
            "Ia, mA", "Ig2, mA"]

    def test_a_tube_the_program_does_not_know_has_measured_values_only(
        self,
    ) -> None:
        lines = build_report_lines("???", "E1", None, POINTS, SRK, None,
                                   scan_meta=META, mode=TOPOLOGY_PENTODE)
        rows = [row.split(TAB) for row in _of(lines, "row")]
        assert [row[1] for row in rows] == ["8.02 ±3 %", "45.1", "362"]
        assert all(row[2:] == [NO_VALUE, NO_VALUE] for row in rows)
        assert "Verdict" not in _text(lines)

    def test_without_the_quality_section_nothing_is_scored(self) -> None:
        lines = _lines(sections=set(SECTION_IDS) - {"quality"})
        rows = [row.split(TAB) for row in _of(lines, "row")]
        assert [row[0][:2] for row in rows] == ["S,", "Ri", "µ "]
        assert all(row[3] == NO_VALUE for row in rows)
        assert rows[0][2] == "11"           # the nominal stays
        assert "Verdict" not in _text(lines)

    def test_without_the_catalogue_section_no_nominal_is_printed(
        self,
    ) -> None:
        lines = _lines(sections=set(SECTION_IDS) - {"nominal"})
        rows = [row.split(TAB) for row in _of(lines, "row")]
        assert all(row[2] == NO_VALUE for row in rows)
        assert _row(lines, "Ia, mA")[3] == "93 %"    # the score stays

    def test_without_the_srk_section_the_current_rows_stay(self) -> None:
        lines = _lines(sections=set(SECTION_IDS) - {"srk"})
        assert [row.split(TAB)[1] for row in _of(lines, "row")] == [
            "44.7", "2.31"]

    def test_no_rows_no_table(self) -> None:
        lines = build_report_lines("PEN", "E1")
        assert not _of(lines, "head") and not _of(lines, "note")


class TestTheFootnotes:

    def test_a_text_named_by_two_rows_is_one_footnote(self) -> None:
        from app.report import _NOTE_MARKS, _Notes

        notes = _Notes()
        marks = [notes.mark("where"), notes.mark("how"),
                 notes.mark("where"), notes.mark("")]
        assert marks == [_NOTE_MARKS[0], _NOTE_MARKS[1], _NOTE_MARKS[0], ""]
        assert notes.lines() == [("note", f"{_NOTE_MARKS[0]} where"),
                                 ("note", f"{_NOTE_MARKS[1]} how")]

    def test_the_report_prints_each_footnote_once(self) -> None:
        """Ia and Ig2 are read at one point, S and Ri in one zone: the
        rows share their notes."""
        from app.report import _NOTE_MARKS

        lines = _lines()
        footnotes = [text for text in _of(lines, "note")
                     if text[0] in _NOTE_MARKS]
        assert len(footnotes) >= 2
        marks = [text[0] for text in footnotes]
        assert marks == list(_NOTE_MARKS[:len(marks)])
        bodies = [text[1:].strip() for text in footnotes]
        assert len(set(bodies)) == len(bodies)
        # two rows carry the first mark
        named = [row.split("\t")[0] for row in _of(lines, "row")]
        assert sum(_NOTE_MARKS[0] in name for name in named) >= 2


class TestWhereTheSrkComeFrom:

    def test_the_bounds_read_win_over_the_bounds_set(self) -> None:
        basis = srk_basis_of(META)
        assert (basis.zone["ua_min"], basis.zone["ug1_max"]) == (240.0, -6.0)
        assert basis.zone["ug2"] == 250.0
        assert basis.method == SRK_METHOD_COMPUTED

    def test_a_record_with_the_zone_as_set_alone(self) -> None:
        basis = srk_basis_of({"_zone": META["_zone"]})
        assert basis.zone["ua_max"] == 2.0 and basis.method == ""

    def test_the_runs_of_a_measurement_of_their_own_are_counted(
        self,
    ) -> None:
        record = dict(META, srk_method=SRK_METHOD_MEASURED,
                      srk_results=[{}, {}, {}])
        assert srk_basis_of(record).runs == 3
        note = _note_of(_lines(meta=record),
                        _row(_lines(meta=record), "S, mA/V")[0])[0]
        assert note.endswith("; " + EN("report.Srk_measured", n=3))

    @pytest.mark.parametrize("method", sorted(
        SRK_METHODS - {SRK_METHOD_MEASURED, SRK_METHOD_COMPUTED}) + [""])
    def test_a_method_without_words_leaves_the_zone_alone(
        self, method: str,
    ) -> None:
        lines = _lines(meta=dict(META, srk_method=method))
        note = _note_of(lines, _row(lines, "S, mA/V")[0])[0]
        assert note.startswith(EN("report.Note_zone", zone="Ua 240"))
        assert ";" not in note

    def test_the_methods_with_words_are_the_two_that_give_values(
        self,
    ) -> None:
        from app.report import _SRK_METHOD_KEYS

        assert set(_SRK_METHOD_KEYS) == SRK_METHODS - {SRK_METHOD_NONE}

    def test_no_record_no_footnote(self) -> None:
        assert srk_basis_of(None) is None and srk_basis_of({}) is None
        lines = _lines(meta={})
        assert _row(lines, "S, mA/V")[0] == "S, mA/V"

    def test_a_zone_without_all_its_bounds_is_not_printed(self) -> None:
        record = dict(META, zone={"ua_min": 240.0}, _zone={})
        lines = _lines(meta=record)
        assert _note_of(lines, _row(lines, "S, mA/V")[0]) == [
            EN("report.Srk_computed")]

    def test_the_caller_can_say_where_the_values_come_from(self) -> None:
        """S/R/K measured by a run of their own after the scan was
        recorded are not the ones of the record."""
        basis = SrkBasis(method=SRK_METHOD_MEASURED, runs=2, zone={
            "ua_min": 100.0, "ua_max": 120.0, "ug1_min": -3.0,
            "ug1_max": -1.0, "ug2": 200.0})
        lines = _lines(srk_basis=basis)
        zone = (f"Ua 100…120 V, Ug1 {MINUS_SIGN}3…{MINUS_SIGN}1 V, "
                "Ug2 200 V")
        assert _note_of(lines, _row(lines, "S, mA/V")[0]) == [
            EN("report.Note_zone", zone=zone) + "; "
            + EN("report.Srk_measured", n=2)]

    def test_the_zone_of_a_tube_without_a_screen_names_no_screen(
        self,
    ) -> None:
        lines = _lines(_triode(), mode=TOPOLOGY_TRIODE,
                       points=TRIODE_POINTS, srk=SRK_TRIODE)
        assert "Ug2" not in _note_of(lines, _row(lines, "S, mA/V")[0])[0]


# ── a pentode measured triode-connected ────────────────────────────────


class TestATiedPentode:

    def test_without_tied_values_nothing_is_compared(self) -> None:
        lines = _lines(mode=TOPOLOGY_TRIODE_CONNECTED)
        text = _text(lines)
        assert text.count(EN("report.No_nominal_tied")) == 1
        assert "Verdict" not in text and "Catalogue" not in text
        rows = [row.split(TAB) for row in _of(lines, "row")]
        assert [row[0][:2] for row in rows] == ["S,", "Ri", "µ "]
        assert all(row[2:] == [NO_VALUE, NO_VALUE] for row in rows)

    @pytest.mark.parametrize("on", [{"nominal"}, {"quality"}])
    def test_it_is_said_whichever_section_would_have_compared(
        self, on: set,
    ) -> None:
        sections = (set(SECTION_IDS) - {"nominal", "quality"}) | on
        assert EN("report.No_nominal_tied") in _text(_lines(
            mode=TOPOLOGY_TRIODE_CONNECTED, sections=sections))

    def test_it_is_not_said_when_nothing_would_have_compared(self) -> None:
        sections = set(SECTION_IDS) - {"nominal", "quality"}
        assert EN("report.No_nominal_tied") not in _text(_lines(
            mode=TOPOLOGY_TRIODE_CONNECTED, sections=sections))

    def test_a_pentode_scan_of_the_same_tube_is_compared(self) -> None:
        assert EN("report.No_nominal_tied") not in _text(_lines())

    def _tied(self, **more: object) -> List:
        return _lines(_pentode(triode_connected=TIED), srk=SRK_TIED,
                      mode=TOPOLOGY_TRIODE_CONNECTED, **more)

    def test_with_tied_values_the_cathode_current_is_compared(self) -> None:
        lines = self._tied()
        cells = _row(lines, "Ia + Ig2, mA")
        assert cells[1:] == ["31.9", "36", "89 %"]
        assert _note_of(lines, cells[0]) == [EN(
            "report.Note_point_cathode",
            point=f"Ua 250 V, Ug1 {MINUS_SIGN}8.50 V")]
        assert "Ig2, mA" not in [
            row.split(TAB)[0].rstrip("".join(_NOTE_MARKS))
            for row in _of(lines, "row")]

    def test_its_slope_and_resistance_are_not_compared(self) -> None:
        lines = self._tied()
        for name, value in (("S, mA/V", "9.10"), ("Ri, kΩ", "2.20")):
            cells = _row(lines, name)
            assert cells[1:] == [value, NO_VALUE, NO_VALUE]
            assert _note_of(lines, cells[0])[-1] == EN(
                "report.Note_tied_slope")

    def test_its_factor_is_compared(self) -> None:
        cells = _row(self._tied(), "µ = S·Ri")
        assert cells[1:] == ["20.0", "19.5", "103 %"]

    def test_its_point_is_the_tied_one(self) -> None:
        assert ("body", f"Catalogue point: Ua 250 V, Ug1 {MINUS_SIGN}8.5 V;"
                        " heater 6.3 V") in self._tied()

    def test_its_verdict_goes_by_the_cathode_current(self) -> None:
        assert ("body", "Verdict: Good — 89 % of nominal (Ia + Ig2 89 %)"
                ) in self._tied()


# ── the verdict ────────────────────────────────────────────────────────


class TestTheVerdict:

    def test_the_verdict_says_what_gave_it(self) -> None:
        assert ("body", "Verdict: Good — 83 % of nominal (Ia 93 %, S 73 %)"
                ) in _lines()

    def test_the_scale_is_the_one_the_verdict_is_given_by(self) -> None:
        assert ("note", EN(
            "report.Verdict_scale",
            strong=f"{VERDICT_STRONG_MIN_PCT:g}",
            good=f"{VERDICT_GOOD_MIN_PCT:g}",
            weak=f"{VERDICT_WEAK_MIN_PCT:g}")) in _lines()

    def test_a_verdict_by_the_current_alone_names_the_current_alone(
        self,
    ) -> None:
        lines = build_report_lines(
            "PEN", "E1", _pentode(), POINTS, None,
            compute_quality(POINTS, _pentode(), None,
                            mode=TOPOLOGY_PENTODE), mode=TOPOLOGY_PENTODE)
        assert ("body", "Verdict: Good — 93 % of nominal (Ia 93 %)"
                ) in lines

    def test_nothing_compared_no_verdict(self) -> None:
        lines = build_report_lines(
            "PEN", "E1", _pentode(), [], None,
            QualityReport(None, None, None, "N/A"))
        assert "Verdict" not in _text(lines)

    def test_a_verdict_without_a_word_stays_visible(self) -> None:
        quality = QualityReport(98.0, 102.0, None, "Mystery", score=100.0)
        assert "Verdict: Mystery" in _text(build_report_lines(
            "PEN", "E1", _pentode(), quality=quality))

    def test_the_verdict_is_a_section(self) -> None:
        assert "Verdict" not in _text(
            _lines(sections=set(SECTION_IDS) - {"quality"}))


# ── the stage of the working line ──────────────────────────────────────


class TestTheStageBlock:

    def test_the_second_tube_of_a_pair_is_named(self) -> None:
        """The block is given the tube and hands it to the words of the
        stage."""
        pair = ReportStage(
            params=AmpParams(circuit=CIRCUIT_PP, pp_matched=False,
                             ub=300.0, pp_raa=8.0, ug1_bias=-10.0),
            figures=STAGE.figures, tube_b="E2")
        text = _text(_lines(stage=pair))
        assert EN("report.Stage_pair_tube_b", tube="E2") in text
        nameless = ReportStage(params=pair.params, figures=STAGE.figures)
        assert EN("report.Stage_pair_tube_b", tube="E2") not in _text(
            _lines(stage=nameless))

    def test_the_stage_is_named_in_full(self) -> None:
        body = _of(_lines(), "body")
        assert body[-4:] == [
            "Stage of the working line: SE Transformer, Ub 260 V, "
            "Ra 5.2 kΩ, Rdc 0.2 kΩ",
            f"Bias Ug1 {MINUS_SIGN}7.3 V, "
            "drive ±6.80 V (chosen by the analysis), Ug2 250 V",
            "Distortion: THD 4.90 %, HD2 4.50 %, HD3 1.85 %, "
            "Pout 4.20 W — Chebyshev",
            "Q-point: Ua 245 V, Ia 48.0 mA",
        ]

    def test_a_figure_the_method_does_not_give_is_left_out(self) -> None:
        figures = {key: value for key, value in STAGE.figures.items()
                   if key not in ("thd", "pout_mw")}
        stage = ReportStage(params=STAGE.params, figures=figures)
        assert ("body", "Distortion: HD2 4.50 %, HD3 1.85 % — Chebyshev"
                ) in _lines(stage=stage)

    # what makes the figures of a stage not to be trusted, by reason
    _UNTRUSTED_FIGURES = {
        UNTRUSTED_NOT_SOLVED: {"n_not_converged": 3},
        UNTRUSTED_NOT_A_STAGE: {"thd": THD_NOT_A_STAGE_PCT * 1.5},
        UNTRUSTED_BEYOND_SCAN: {
            KEY_GUESSED_SHARE: BEYOND_SCAN_SHARE_MAX * 1.2},
    }

    def test_every_reason_is_tried(self) -> None:
        assert set(self._UNTRUSTED_FIGURES) == set(UNTRUSTED_REASONS)

    @pytest.mark.parametrize("reason", sorted(UNTRUSTED_REASONS))
    def test_figures_not_to_trust_say_so_before_them(self,
                                                     reason: str) -> None:
        """The report prints the figures the window marks as not to be
        trusted under the same line, the reason in words."""
        stage = ReportStage(params=STAGE.params, figures=dict(
            STAGE.figures, **self._UNTRUSTED_FIGURES[reason]))
        lines = _lines(stage=stage)
        warning = ("body", "⚠ " + EN("amp.warn_figures_not_to_trust",
                                      reason=untrusted_reason(reason, EN)))
        assert warning in lines
        distortion = next(i for i, (_role, text) in enumerate(lines)
                          if text.startswith("Distortion:"))
        assert lines.index(warning) == distortion - 1

    def test_figures_to_trust_say_nothing_of_it(self) -> None:
        text = _text(_lines(stage=STAGE))
        assert EN("amp.warn_figures_not_to_trust", reason="").rstrip(
            ": ") not in text

    def test_a_small_power_is_in_milliwatts(self) -> None:
        stage = ReportStage(params=STAGE.params,
                            figures=dict(STAGE.figures, pout_mw=40.0))
        assert "Pout 40.0 mW" in _text(_lines(stage=stage))

    @pytest.mark.parametrize("missing", ["hd2", "hd3"])
    def test_an_analysis_without_figures_says_why(
        self, missing: str, caplog: pytest.LogCaptureFixture,
    ) -> None:
        figures = {key: value for key, value in STAGE.figures.items()
                   if key != missing}
        stage = ReportStage(params=STAGE.params, figures=figures,
                            failure=DIST_ERR_FEW_INTERSECTIONS)
        with caplog.at_level(logging.WARNING, logger="app.report"):
            lines = _lines(stage=stage)
        reason = EN(f"amp.dist_err_{DIST_ERR_FEW_INTERSECTIONS}")
        assert reason != f"amp.dist_err_{DIST_ERR_FEW_INTERSECTIONS}"
        assert ("body", f"Distortion: not computed — {reason}") in lines
        assert "HD2" not in _text(lines) or missing == "hd3"
        assert "THD" not in _text(lines)
        # the stage and its rest point are still named
        assert "Stage of the working line" in _text(lines)
        assert "Q-point: Ua 245 V" in _text(lines)
        assert any(DIST_ERR_FEW_INTERSECTIONS in record.getMessage()
                   for record in caplog.records)

    def test_a_failure_without_words_stays_visible_as_its_code(
        self,
    ) -> None:
        stage = ReportStage(params=STAGE.params, figures=None,
                            failure="brand_new_failure")
        assert ("body", "Distortion: not computed — brand_new_failure"
                ) in _lines(stage=stage)

    def test_a_failure_without_a_code_is_still_said(self) -> None:
        stage = ReportStage(params=STAGE.params, figures={})
        assert ("body", "Distortion: not computed — "
                + EN("report.Distortion_no_reason")) in _lines(stage=stage)

    def test_a_stage_without_a_rest_point_prints_none(self) -> None:
        stage = ReportStage(params=STAGE.params, figures={})
        assert "Q-point" not in _text(_lines(stage=stage))

    def test_no_stage_no_block(self) -> None:
        text = _text(_lines(stage=None))
        assert "Distortion" not in text and "Stage" not in text

    def test_the_stage_is_a_section(self) -> None:
        text = _text(_lines(sections=set(SECTION_IDS) - {"distortion"}))
        assert "Distortion" not in text and "Stage" not in text

    @pytest.mark.parametrize("code", sorted(METHOD_AND_SOURCE_KEYS))
    def test_each_method_is_named_by_its_own_label(self, code: str) -> None:
        stage = ReportStage(params=STAGE.params,
                            figures=dict(STAGE.figures, method=code))
        label = EN(METHOD_AND_SOURCE_KEYS[code])
        assert _text(_lines(stage=stage)).count("— " + label) == 1
        others = {EN(key) for other, key in METHOD_AND_SOURCE_KEYS.items()
                  if other != code}
        assert label not in others

    def test_every_method_the_engine_resolves_has_a_label(self) -> None:
        assert set(METHOD_AND_SOURCE_KEYS) == HD_METHODS - {HD_METHOD_AUTO}
        assert {HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV,
                HD_METHOD_DFT} <= set(METHOD_AND_SOURCE_KEYS)

    @pytest.mark.parametrize("figures, shown", [
        ({"method": "quantum"}, "quantum"), ({}, "?"),
    ])
    def test_a_method_without_a_label_stays_visible(
        self, figures: Dict, shown: str,
    ) -> None:
        kept = {key: value for key, value in STAGE.figures.items()
                if key != "method"}
        stage = ReportStage(params=STAGE.params,
                            figures=dict(kept, **figures))
        assert f"Pout 4.20 W — {shown}" in _text(_lines(stage=stage))


class TestTheStageInWords:

    LOADS = {
        CIRCUIT_SE: "Ra 5.2 kΩ",
        CIRCUIT_SE_XFMR: "Ra 5.2 kΩ, Rdc 0.2 kΩ",
        CIRCUIT_PP: "Raa 8.4 kΩ, Rdc 0.15 kΩ",
        CIRCUIT_CF: "Rk 1.5 kΩ, Rl 22 kΩ",
    }

    @staticmethod
    def _params(circuit: str, **more: object) -> AmpParams:
        return AmpParams(circuit=circuit, ub=260.0, ra=5.2, ra_dc=0.2,
                         pp_raa=8.4, pp_ra_dc=0.15, cf_rk=1.5, cf_rl=22.0,
                         ug1_bias=-7.3, **more)

    def test_every_circuit_has_its_load(self) -> None:
        assert set(self.LOADS) == set(CIRCUITS)

    @pytest.mark.parametrize("circuit", sorted(CIRCUITS))
    def test_a_circuit_names_its_own_load(self, circuit: str) -> None:
        params = self._params(circuit)
        assert stage_load(params) == self.LOADS[circuit]
        first = stage_lines(params, EN)[0]
        assert first == (
            f"Stage of the working line: {EN('amp.circuit_' + circuit)}, "
            f"Ub 260 V, {self.LOADS[circuit]}")

    def test_a_circuit_without_a_name_stays_visible(self) -> None:
        params = self._params("brand_new")
        assert "brand_new, Ub 260 V" in stage_lines(params, EN)[0]

    def _point(self, params: AmpParams, **more: object) -> str:
        return stage_lines(params, EN, **more)[1]

    def test_a_drive_set_on_the_panel(self) -> None:
        params = self._params(CIRCUIT_SE, half_swing=7.0)
        assert self._point(params, analysed_swing=7.0) == (
            f"Bias Ug1 {MINUS_SIGN}7.3 V, drive ±7 V")

    def test_a_drive_held_by_the_measured_levels(self) -> None:
        """Set wider than the measured levels hold, the drive is analysed
        at the widest they do: both are said — the figures are those of
        the smaller one."""
        params = self._params(CIRCUIT_SE, half_swing=7.0)
        assert self._point(params, analysed_swing=3.3) == (
            f"Bias Ug1 {MINUS_SIGN}7.3 V, "
            "drive ±7 V set, ±3.30 V analysed "
            "(limited by the measured levels)")

    def test_a_drive_the_analysis_chose(self) -> None:
        assert self._point(self._params(CIRCUIT_SE), analysed_swing=6.8) \
            == (f"Bias Ug1 {MINUS_SIGN}7.3 V, "
                "drive ±6.80 V (chosen by the analysis)")

    def test_a_drive_nobody_knows(self) -> None:
        assert self._point(self._params(CIRCUIT_SE)) == (
            f"Bias Ug1 {MINUS_SIGN}7.3 V, drive chosen by the analysis")

    def test_the_screen_voltage_the_stage_is_computed_at(self) -> None:
        params = self._params(CIRCUIT_SE, half_swing=7.0, ug2_filter=225.0)
        assert self._point(params).endswith("drive ±7 V, Ug2 225 V")

    @pytest.mark.parametrize("circuit", sorted(CIRCUITS))
    def test_windings_belong_to_transformer_stages(
        self, circuit: str,
    ) -> None:
        params = self._params(circuit, ul_tap=0.43, cathode_winding=0.1)
        text = self._point(params)
        tap = EN("report.Stage_ul", pct="43")
        winding = EN("report.Stage_cathode", pct="10")
        named = circuit in TRANSFORMER_CIRCUITS
        assert (tap in text) == named
        assert (winding in text) == named
        assert (tap + SEP + winding in text) == named

    def test_each_winding_is_named_on_its_own(self) -> None:
        tap = self._point(self._params(CIRCUIT_SE_XFMR, ul_tap=0.2))
        winding = self._point(
            self._params(CIRCUIT_SE_XFMR, cathode_winding=0.05))
        assert EN("report.Stage_ul", pct="20") in tap
        assert EN("report.Stage_cathode", pct="5") in winding
        assert EN("report.Stage_cathode", pct="5") not in tap
        assert EN("report.Stage_ul", pct="20") not in winding

    @pytest.mark.parametrize("circuit", sorted(CIRCUITS))
    def test_a_screen_resistor_belongs_to_the_stages_that_take_one(
        self, circuit: str,
    ) -> None:
        params = self._params(circuit, screen_resistor=1.5)
        named = EN("report.Stage_screen_resistor", r="1.5", supply="260")
        assert (named in self._point(params)) == (
            circuit in SCREEN_RESISTOR_CIRCUITS)

    def test_a_screen_resistor_on_a_supply_of_its_own(self) -> None:
        params = self._params(CIRCUIT_SE, screen_resistor=22.0,
                              screen_supply=310.0)
        assert EN("report.Stage_screen_resistor", r="22", supply="310") \
            in self._point(params)

    def test_a_bypassed_screen_resistor_is_said_to_be(self) -> None:
        plain = self._point(self._params(CIRCUIT_SE, screen_resistor=22.0))
        held = self._point(self._params(CIRCUIT_SE, screen_resistor=22.0,
                                        screen_bypass=True))
        bypassed = EN("report.Stage_screen_bypassed", r="22", supply="260")
        assert bypassed in held and bypassed not in plain
        assert bypassed != EN("report.Stage_screen_resistor", r="22",
                              supply="260")

    def test_a_pair_of_two_alike(self) -> None:
        text = self._point(self._params(CIRCUIT_PP, pp_matched=True),
                           tube_b="E2")
        assert text.endswith(EN("report.Stage_pair_matched"))

    def test_a_pair_of_two_different_tubes_names_the_second(self) -> None:
        text = self._point(self._params(CIRCUIT_PP, pp_matched=False),
                           tube_b="E2")
        assert text.endswith(EN("report.Stage_pair_tube_b", tube="E2"))

    def test_a_pair_of_two_different_tubes_is_never_two_alike(self) -> None:
        text = self._point(self._params(CIRCUIT_PP, pp_matched=False))
        assert EN("report.Stage_pair_matched") not in text
        assert text.endswith(EN("report.Stage_pair_tube_b", tube=NO_VALUE))

    def test_a_single_tube_says_nothing_about_a_pair(self) -> None:
        text = self._point(self._params(CIRCUIT_SE, pp_matched=False),
                           tube_b="E2")
        assert "E2" not in text


# ── every language of the report ───────────────────────────────────────


class TestEveryLanguage:

    @staticmethod
    def _reports(locale: str) -> str:
        tr = translator_for(locale)
        tied = _pentode(triode_connected=TIED)
        failed = ReportStage(
            params=AmpParams(circuit=CIRCUIT_PP, pp_matched=False,
                             ul_tap=0.4, cathode_winding=0.1,
                             screen_resistor=1.0, screen_bypass=True,
                             half_swing=5.0),
            figures={}, failure=DIST_ERR_FEW_INTERSECTIONS, tube_b="E2")
        measured = dict(META, srk_method=SRK_METHOD_MEASURED,
                        srk_results=[{}, {}])
        clean = dict(META)
        clean[CURVE_OUTCOMES_KEY] = {CURVE_STATUS_COMPLETED: 3}
        return "\n".join(_text(lines) for lines in (
            _lines(tr=tr),
            _lines(tr=tr, mode=TOPOLOGY_TRIODE_CONNECTED, stage=failed),
            _lines(tied, tr=tr, mode=TOPOLOGY_TRIODE_CONNECTED,
                   srk=SRK_TIED, meta=measured, stage=None),
            _lines(_triode(), tr=tr, mode=TOPOLOGY_TRIODE,
                   points=TRIODE_POINTS, srk=SRK_TRIODE, meta=clean,
                   stage=ReportStage(
                       params=AmpParams(circuit=CIRCUIT_CF),
                       figures=dict(STAGE.figures, half_swing=None))),
        ))

    @pytest.mark.parametrize("locale", available_locales())
    def test_no_key_and_no_placeholder_is_left_in_the_text(
        self, locale: str,
    ) -> None:
        text = self._reports(locale)
        assert "report." not in text and "amp." not in text
        assert "plot." not in text
        assert "%{" not in text

    @pytest.mark.parametrize("locale", sorted(available_locales()))
    def test_has_a_word_for_every_verdict(self, locale: str) -> None:
        """... of its own; one it does not know stays in sight as its code."""
        tr = translator_for(locale)
        words = {verdict: verdict_word(verdict, tr) for verdict in VERDICTS - {VERDICT_NA}}
        assert words == {verdict: tr(f"report.Verdict_{verdict}") for verdict in words}
        assert not any(word.startswith("report.") for word in words.values())
        assert locale == "en" or not set(words) & set(words.values())
        assert verdict_word("Beyond all", tr) == "Beyond all"
