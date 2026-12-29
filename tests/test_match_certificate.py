"""Matched pair/quad certificate (PDF plan).

Pins:
- health fragments: header/conditions/metrics table from TubeRecords
  (non-symmetric data — a column swap is caught), section gating
  (on/off twins), localized rendering via translator_for;
- compare fragments: match % = 100-delta, quality tier by amp_class,
  lamp rows from entries by _index, pairwise table for a quad;
- pick_match_group: no groups >=2 -> visible warning (None), one
  group -> no dialog, dialog cancel -> None;
- generate_certificate_pdf: valid PDF, OSError on a missing
  directory (QTextDocument.print_ is silent);
- UI: buttons exist and are wired to slots (HealthTab/CompareTab),
  Match-panel button enablement follows the result.
"""


import re

import pytest

from PySide6.QtPdf import QPdfDocument

from app.plotting.legend import LEGEND_MODE_KEYS
from app.match_certificate import (
    build_compare_cert_fragments,
    build_health_cert_fragments,
    generate_certificate_pdf,
    pick_match_group,
)
from app.report_sections import CERT_SECTIONS, CERT_SECTION_IDS
from i18n_setup import available_locales, translator_for
from lm19.config import LampConfig
from lm19.label_formats import MINUS_SIGN, NO_VALUE
from lm19.measurements import get_ug2_mode
from lm19.quality import AMP_CLASS_A, AMP_CLASS_AB, AMP_CLASS_B
from lm19.tube_matching import (
    CURVE_DELTA_THRESHOLDS,
    DELTA_EXCELLENT,
    DELTA_FAIR,
    DELTA_GOOD,
    DELTA_QUALITIES,
    MATCHING_PROTOCOL_INDIVIDUAL,
    MATCHING_PROTOCOL_SHARED,
    MATCHING_PROTOCOL_STRICT,
    MATCHING_PROTOCOLS,
    QUALITIES_IN_TOLERANCE,
    QUALITY_EXCELLENT,
    QUALITY_FAIR,
    QUALITY_GOOD,
    QUALITY_POOR,
    CurveDistanceInfo,
    MatchGroup,
    MatchResult,
    TubeRecord,
    best_split_into_pairs,
    compute_distance,
    group_n,
    delta_quality,
    delta_thresholds,
    match_tubes,
    MATCH_MODE_GROUPS,
    MATCH_MODE_SIMILAR,
)
from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
)
from tests._health_rig import make_health_tab

EN = translator_for("en")


def _localized_cert_locales() -> list:
    """Non-default locales that actually localize certificates
    (sentinel: report.Cert_title differs from the en rendering).
    Derived from locales/*.json — no language is hardcoded."""
    en_title = translator_for("en")("report.Cert_title", tube="X")
    out = [loc for loc in available_locales()
           if loc != "en"
           and translator_for(loc)("report.Cert_title",
                                   tube="X") != en_title]
    assert out, "no localized cert locale found — pin would vanish"
    return out


def QPixmap_stub():
    from PySide6.QtGui import QPixmap
    pm = QPixmap(8, 8)
    pm.fill()
    return pm


def _health_group(an: int = 1) -> MatchGroup:
    """Asymmetric pair: distinct ia/s/r per record pin column wiring.
    ``an`` — the section both tubes were measured on: a section is
    matched to the same section of the other tube."""
    # conditions use the REAL health-measurement key: ug2_mode (lm19/health.py)
    entry_a = {"tube_type": "EL84", "mfg_date": "1962-05",
               "conditions": {"ua": 250.0, "ug1": -7.0, "ug2": 250.0,
                              "an": an, "ug2_mode": TOPOLOGY_PENTODE}}
    entry_b = {"tube_type": "EL84", "mfg_date": "",
               "conditions": {"ua": 250.0, "ug1": -7.0, "ug2": 250.0,
                              "an": an, "ug2_mode": TOPOLOGY_PENTODE}}
    rec_a = TubeRecord(lamp_id="L01", timestamp="2026-07-10T10:00:00",
                       an=an, ia=36.1, s=11.3, r=38.0, index=92.0,
                       entry=entry_a)
    rec_b = TubeRecord(lamp_id="L07", timestamp="2026-07-11T09:00:00",
                       an=an, ia=35.2, s=11.0, r=40.0, index=88.0,
                       entry=entry_b)
    return MatchGroup(number=3, records=[rec_a, rec_b], delta=0.42)


def _text(fragments) -> str:
    return "\n".join(fragments)


class TestHealthCertFragments:
    def test_header_and_metrics_columns(self):
        txt = _text(build_health_cert_fragments(
            _health_group(), tube_type="EL84"))
        assert "Matched Tubes Certificate: EL84" in txt
        assert "Group 3, 2 tubes" in txt and "0.42" in txt
        # both lamps, values in the right cells (asymmetric data)
        assert "L01" in txt and "L07" in txt
        assert "36.1" in txt and "11.30" in txt and "38.00" in txt
        assert "35.2" in txt and "11.00" in txt and "40.00" in txt
        assert "1962-05" in txt          # mfg present for A, dash for B
        # the moment of the measurement, to the minute and without "T"
        assert "2026-07-10 10:00" in txt and "2026-07-10T" not in txt
        # the date of the document stands in the footer alone
        assert "Date:" not in txt

    def test_conditions_section_twin(self):
        on = _text(build_health_cert_fragments(
            _health_group(), tube_type="EL84"))
        assert EN("report.Cert_conditions",
                  point=f"Ua 250 V, Ug1 {MINUS_SIGN}7 V, Ug2 250 V",
                  mode=TOPOLOGY_PENTODE) in on
        off = _text(build_health_cert_fragments(
            _health_group(), tube_type="EL84",
            sections=CERT_SECTION_IDS - {"cert_conditions"}))
        assert "Ua 250 V" not in off

    @pytest.mark.parametrize("mode", [TOPOLOGY_TRIODE,
                                      TOPOLOGY_TRIODE_CONNECTED])
    def test_a_point_without_a_screen_of_its_own_names_none(self, mode):
        group = _health_group()
        for record in group.records:
            record.entry["conditions"]["ug2_mode"] = mode
        txt = _text(build_health_cert_fragments(group, tube_type="EL84"))
        assert EN("report.Cert_conditions",
                  point=f"Ua 250 V, Ug1 {MINUS_SIGN}7 V",
                  mode=EN(LEGEND_MODE_KEYS[mode])) in txt
        # the mode in words, never by its code
        assert mode not in txt or mode == EN(LEGEND_MODE_KEYS[mode])

    def test_metrics_section_twin(self):
        off = _text(build_health_cert_fragments(
            _health_group(), tube_type="EL84",
            sections=CERT_SECTION_IDS - {"cert_metrics"}))
        assert "36.1" not in off

    def test_shared_group_prints_iq_imbalance(self):
        group = _health_group()
        group.iq_imbalance_ma = 4.5
        txt = _text(build_health_cert_fragments(group, tube_type="EL84"))
        expected = translator_for("en")("report.Cert_iq_imbalance", ma="4.5")
        assert expected != "report.Cert_iq_imbalance" and expected in txt

    def test_strict_group_has_no_iq_line(self):
        # Default group (iq_imbalance_ma=None) must not fabricate the line.
        txt = _text(build_health_cert_fragments(
            _health_group(), tube_type="EL84"))
        assert "δIq" not in txt

    def test_iq_line_rides_the_metrics_section(self):
        group = _health_group()
        group.iq_imbalance_ma = 4.5
        off = _text(build_health_cert_fragments(
            group, tube_type="EL84",
            sections=CERT_SECTION_IDS - {"cert_metrics"}))
        assert "δIq" not in off

    @pytest.mark.parametrize("locale", _localized_cert_locales())
    def test_localized_certificate(self, locale):
        tr = translator_for(locale)
        txt = _text(build_health_cert_fragments(
            _health_group(), tube_type="EL84", tr=tr))
        # Expected renderings come from the locale file, not literals.
        title = tr("report.Cert_title", tube="EL84")
        assert title != "report.Cert_title" and title in txt
        group_prefix = tr("report.Cert_group_line", n="3", size="2",
                          delta="", quality="").split("   ")[0]
        assert group_prefix in txt
        assert tr("report.Cert_q_excellent") in txt     # delta=0.42 tier


def _compare_setup():
    entries = [
        {"lamp_type": "EL84", "lamp_id": "A1", "name": "run_a",
         "mfg_date": "1970-01", "timestamp": "2026-07-01T10:00:00",
         "data": {"topology": TOPOLOGY_PENTODE,
                  "scan": {"ug2_mode": TOPOLOGY_PENTODE}}},
        {"lamp_type": "EL84", "lamp_id": "B2", "name": "run_b",
         "mfg_date": "", "timestamp": "2026-07-02T10:00:00",
         "data": {"topology": TOPOLOGY_PENTODE,
                  "scan": {"ug2_mode": TOPOLOGY_PENTODE}}},
        {"lamp_type": "EL84", "lamp_id": "C3", "name": "run_c",
         "mfg_date": "", "timestamp": "2026-07-03T10:00:00",
         "data": {}},
    ]
    pair_info = {
        (0, 1): CurveDistanceInfo(distance=3.0, n_points=40,
                                  low_overlap=False),
        (0, 2): CurveDistanceInfo(distance=4.5, n_points=38,
                                  low_overlap=False),
        (1, 2): CurveDistanceInfo(distance=6.0, n_points=42,
                                  low_overlap=False),
    }
    return entries, pair_info


def _compare_group(indices, delta) -> MatchGroup:
    records = [TubeRecord(lamp_id=f"idx{i}", timestamp="", an=0,
                          ia=0, s=0, r=0, entry={"_index": i})
               for i in indices]
    return MatchGroup(number=1, records=records, delta=delta)


class TestCompareCertFragments:
    def test_match_percent_and_class_tier(self):
        # δ=6.0 discriminates the class: class_b → excellent (≤8),
        # generic Health thresholds → fair (>5) — amp_class must be used
        entries, pair_info = _compare_setup()
        txt = _text(build_compare_cert_fragments(
            _compare_group([0, 1], 6.0), tube_type="EL84",
            entries=entries, pair_info=pair_info, amp_class=AMP_CLASS_B,
            mode_of=lambda entry: TOPOLOGY_PENTODE))
        # one figure, said once: the delta with its tier
        assert EN("report.Cert_group_line", n=1, size=2, delta="6.00",
                  quality=EN("report.Cert_q_excellent")) in txt
        assert "94.0" not in txt              # no second name for it
        # the class the curves were weighted for, by its name
        assert EN("report.Cert_delta_compare",
                  cls=EN("compare.match_Class_B")) in txt
        assert AMP_CLASS_B not in txt
        assert "A1" in txt and "B2" in txt and "run_a" in txt
        assert "1970-01" in txt
        assert EN("report.Cert_mode_line", mode=TOPOLOGY_PENTODE) in txt

    def test_quad_pairwise_table(self):
        entries, pair_info = _compare_setup()
        # shuffled record order: pair keys MUST be (min,max)-normalized
        txt = _text(build_compare_cert_fragments(
            _compare_group([2, 0, 1], 6.0), tube_type="EL84",
            entries=entries, pair_info=pair_info, amp_class=AMP_CLASS_AB))
        assert "Pairwise match:" in txt
        # the delta of each pair with the points it was compared over
        for pair, delta, points in (("C3 + A1", "4.50", "38"),
                                    ("C3 + B2", "6.00", "42"),
                                    ("A1 + B2", "3.00", "40")):
            assert (f"<td>{pair}</td><td>{delta}</td>"
                    f"<td>{points}</td>") in txt

    def test_pair_has_no_pairwise_table(self):
        entries, pair_info = _compare_setup()
        txt = _text(build_compare_cert_fragments(
            _compare_group([0, 1], 3.0), tube_type="EL84",
            entries=entries, pair_info=pair_info))
        assert "Pairwise match:" not in txt


def _lamp() -> LampConfig:
    return LampConfig(
        tube_type="EL84", socket="B", anodes=1, warmup_s=60,
        topology=TOPOLOGY_PENTODE, uh=6.3, ih=0.76, ug1=-7.3, ua=250.0,
        ia=48.0, ug2=250.0, ig2=5.5, s=11.0, r=40.0, k=19.0,
        ranges={}, limits={})


def _curves(current: float, ua_top: float = 300.0):
    """A scan that reaches the catalogue point of the lamp — unless its
    top anode voltage is set below it."""
    return [{"ua": ua, "ug1": ug1, "ug2": 250.0,
             "ia": current * ua / 250.0 * (1.0 + (ug1 + 7.3) / 10.0)}
            for ua in (100.0, 200.0, 250.0, ua_top)
            for ug1 in (-9.0, -7.5, -6.0)]


class TestTheCertificateSaysWhatItIs:
    """A certificate read away from the bench: the tiers its delta is
    read against, what the delta is a delta of, and a plain warning for
    a group that is not a matched one."""

    @pytest.mark.parametrize("amp_class", [None] + sorted(
        CURVE_DELTA_THRESHOLDS))
    def test_the_tiers_are_printed_from_the_thresholds_in_force(
            self, amp_class):
        excellent, good, fair = (CURVE_DELTA_THRESHOLDS[amp_class]
                                 if amp_class else
                                 (DELTA_EXCELLENT, DELTA_GOOD, DELTA_FAIR))
        assert delta_thresholds(amp_class) == (excellent, good, fair)
        line = EN("report.Cert_classes", excellent=f"{excellent:g}",
                  good=f"{good:g}", fair=f"{fair:g}")
        if amp_class is None:
            txt = _text(build_health_cert_fragments(
                _health_group(), tube_type="EL84"))
        else:
            entries, pair_info = _compare_setup()
            txt = _text(build_compare_cert_fragments(
                _compare_group([0, 1], 3.0), tube_type="EL84",
                entries=entries, pair_info=pair_info,
                amp_class=amp_class))
        assert line in txt

    def test_the_classes_have_thresholds_of_their_own(self):
        assert set(CURVE_DELTA_THRESHOLDS) == {
            AMP_CLASS_A, AMP_CLASS_AB, AMP_CLASS_B}
        assert len(set(CURVE_DELTA_THRESHOLDS.values())) == 3

    @pytest.mark.parametrize("delta, tier", [
        (DELTA_EXCELLENT, QUALITY_EXCELLENT),
        (DELTA_EXCELLENT + 0.01, QUALITY_GOOD),
        (DELTA_GOOD, QUALITY_GOOD), (DELTA_GOOD + 0.01, QUALITY_FAIR),
        (DELTA_FAIR, QUALITY_FAIR), (DELTA_FAIR + 0.01, QUALITY_POOR),
    ])
    def test_a_threshold_belongs_to_the_better_tier(self, delta, tier):
        assert delta_quality(delta) == tier

    def test_the_tiers_have_their_words_and_their_order(self):
        assert DELTA_QUALITIES == (QUALITY_EXCELLENT, QUALITY_GOOD,
                                   QUALITY_FAIR, QUALITY_POOR)
        assert QUALITIES_IN_TOLERANCE == {QUALITY_EXCELLENT, QUALITY_GOOD}
        for tier in DELTA_QUALITIES:
            assert EN(f"report.Cert_q_{tier}") != f"report.Cert_q_{tier}"

    @pytest.mark.parametrize("delta, warned", [
        (DELTA_GOOD, False), (DELTA_GOOD + 0.01, True),
        (DELTA_FAIR + 5.0, True), (DELTA_EXCELLENT, False),
    ])
    def test_a_group_worse_than_good_is_said_to_be(self, delta, warned):
        group = _health_group()
        group.delta = delta
        txt = _text(build_health_cert_fragments(group, tube_type="EL84"))
        banner = EN("report.Cert_out_of_tolerance",
                    quality=EN(f"report.Cert_q_{delta_quality(delta)}"),
                    good=EN("report.Cert_q_good"))
        assert (banner in txt) == warned
        assert ("⚠" in txt) == warned

    def test_the_warning_goes_by_the_tiers_of_the_class(self):
        """δ = 6: excellent for class B, fair by the single-point
        thresholds — the same number is and is not a match."""
        entries, pair_info = _compare_setup()

        def certificate(amp_class):
            return _text(build_compare_cert_fragments(
                _compare_group([0, 1], 6.0), tube_type="EL84",
                entries=entries, pair_info=pair_info,
                amp_class=amp_class))

        assert "⚠" not in certificate(AMP_CLASS_B)
        assert "⚠" in certificate(AMP_CLASS_A)
        assert EN("report.Cert_out_of_tolerance",
                  quality=EN("report.Cert_q_fair"),
                  good=EN("report.Cert_q_good")) in certificate(
                      AMP_CLASS_A)

    def test_the_warning_stands_above_the_figures(self):
        group = _health_group()
        group.delta = DELTA_FAIR + 1.0
        parts = build_health_cert_fragments(group, tube_type="EL84")
        banner = next(i for i, part in enumerate(parts) if "⚠" in part)
        table = next(i for i, part in enumerate(parts)
                     if part.startswith("<table"))
        assert banner < table and "<b>" in parts[banner]


class TestTheDeltaOfAHealthMatch:

    WEIGHTS = {"ia": 0.5, "s": 0.3, "r": 0.2}

    def _result(self, group, weights=None, protocol=None):
        return MatchResult(
            mode=MATCH_MODE_GROUPS, groups=[group], unmatched=[],
            weights=dict(weights or self.WEIGHTS), protocol=protocol)

    def test_the_weights_of_the_delta_are_printed(self):
        group = _health_group()
        txt = _text(build_health_cert_fragments(
            group, tube_type="EL84", result=self._result(group)))
        assert EN("report.Cert_delta_health",
                  weights="Ia 0.5, S 0.3, R 0.2") in txt

    def test_a_value_that_does_not_count_is_not_named(self):
        group = _health_group()
        result = self._result(group, {"ia": 0.0, "s": 0.6, "r": 0.4})
        txt = _text(build_health_cert_fragments(
            group, tube_type="EL84", result=result))
        assert EN("report.Cert_delta_health",
                  weights="S 0.6, R 0.4") in txt

    def test_without_the_result_the_delta_is_not_explained(self):
        txt = _text(build_health_cert_fragments(
            _health_group(), tube_type="EL84"))
        assert EN("report.Cert_delta_health", weights="")[:20] not in txt
        assert EN("report.Cert_protocol", protocol="")[:10] not in txt

    @pytest.mark.parametrize("protocol", MATCHING_PROTOCOLS)
    def test_the_protocol_is_named_in_words(self, protocol):
        group = _health_group()
        txt = _text(build_health_cert_fragments(
            group, tube_type="EL84",
            result=self._result(group, protocol=protocol)))
        from app.match_panel import PROTOCOL_ITEMS

        # the words the Match panel offers the protocol by
        key = dict(PROTOCOL_ITEMS)[protocol]
        word = EN(key)
        assert word != key
        assert EN("report.Cert_protocol", protocol=word) in txt
        # never the code of the protocol
        assert EN("report.Cert_protocol", protocol=protocol) not in txt

    def test_a_protocol_without_words_stays_visible(self):
        group = _health_group()
        txt = _text(build_health_cert_fragments(
            group, tube_type="EL84",
            result=self._result(group, protocol="a new protocol")))
        assert EN("report.Cert_protocol",
                  protocol="a new protocol") in txt

    def test_the_protocol_rides_the_conditions_section(self):
        group = _health_group()
        txt = _text(build_health_cert_fragments(
            group, tube_type="EL84",
            sections=CERT_SECTION_IDS - {"cert_conditions"},
            result=self._result(group, protocol=MATCHING_PROTOCOL_SHARED)))
        assert EN("report.Cert_protocol", protocol="")[:10] not in txt

    def test_each_tube_against_the_mean_of_the_group(self):
        txt = _text(build_health_cert_fragments(
            _health_group(), tube_type="EL84"))
        # Ia 36.1 and 35.2 around 35.65; S 11.3 and 11.0 around 11.15
        assert ("<td>36.1</td><td>11.30</td><td>38.00</td>"
                "<td>+1.3</td><td>+1.3</td><td>92</td>") in txt
        assert ("<td>35.2</td><td>11.00</td><td>40.00</td>"
                "<td>-1.3</td><td>-1.3</td><td>88</td>") in txt
        assert f"<th>{EN('report.Cert_th_dev', metric='Ia')}</th>" in txt
        assert f"<th>{EN('report.Cert_th_dev', metric='S')}</th>" in txt

    def test_the_spread_of_the_group(self):
        txt = _text(build_health_cert_fragments(
            _health_group(), tube_type="EL84"))
        # half of the range over the mean: 0.9 / (2 · 35.65) and so on
        assert EN("report.Cert_spread", ia="1.3", s="1.3", r="2.6") in txt

    def test_the_spread_of_each_value_is_its_own(self):
        """Four tubes whose current, slope and resistance spread
        differently: a spread printed under another name shows."""
        group = self._quad()
        txt = _text(build_health_cert_fragments(group, tube_type="EL84"))

        def spread(values):
            mean = sum(values) / len(values)
            return f"{(max(values) - min(values)) / (2.0 * mean) * 100.0:.1f}"

        expected = {key: spread([getattr(record, key)
                                 for record in group.records])
                    for key in ("ia", "s", "r")}
        assert len(set(expected.values())) == 3, expected
        assert EN("report.Cert_spread", **expected) in txt

    def test_the_section_of_a_twin_tube_is_a_column_where_there_is_one(
            self):
        twin = _text(build_health_cert_fragments(
            _health_group(an=2), tube_type="EL84"))
        assert f"<th>{EN('report.Cert_th_an')}</th>" in twin
        assert "<td>L01</td><td>2</td>" in twin
        assert "<td>L07</td><td>2</td>" in twin
        txt = _text(build_health_cert_fragments(
            _health_group(), tube_type="EL84"))
        assert f"<th>{EN('report.Cert_th_an')}</th>" not in txt
        assert "<td>L07</td><td>2026-07-11 09:00</td>" in txt

    def _quad(self):
        values = (("Q1", 36.0, 11.0, 38.0), ("Q2", 36.2, 11.1, 38.5),
                  ("Q3", 33.0, 10.2, 41.0), ("Q4", 33.3, 10.3, 41.4))
        records = [TubeRecord(lamp_id=name, timestamp="2026-07-10T10:00:00",
                              an=1, ia=ia, s=s, r=r, entry={})
                   for name, ia, s, r in values]
        return MatchGroup(number=1, records=records, delta=9.0)

    def test_a_group_of_four_gives_every_pair_and_the_two_to_use(self):
        group = self._quad()
        result = self._result(group)
        txt = _text(build_health_cert_fragments(
            group, tube_type="EL84", result=result))
        records = group.records

        def delta(a, b):
            return compute_distance(a, b, result.weights)

        for i, a in enumerate(records):
            for b in records[i + 1:]:
                assert (f"<td>{a.lamp_id} + {b.lamp_id}</td>"
                        f"<td>{delta(a, b):.2f}</td>") in txt
        # the like go together: Q1 with Q2, Q3 with Q4
        assert EN("report.Cert_split", pairs=", ".join((
            f"Q1 + Q2 (δ {delta(records[0], records[1]):.2f})",
            f"Q3 + Q4 (δ {delta(records[2], records[3]):.2f})"))) in txt

    def test_the_pairs_are_measured_as_the_match_measured_them(self):
        """The worst of the pairs printed is as far apart as the group, in
        whatever company its tubes were matched."""
        four = self._quad().records
        weak = [TubeRecord(lamp_id=f"W{n}", timestamp="", an=1, ia=9.0 + 0.1 * n, s=4.0, r=70.0, entry={})
                for n in range(4)]
        for pool in (four, four + weak):
            result = group_n(pool, 4, dict(self.WEIGHTS))
            result.weights = dict(self.WEIGHTS)
            group = next(found for found in result.groups if found.records[0].lamp_id.startswith("Q"))
            txt = _text(build_health_cert_fragments(group, tube_type="EL84", result=result))
            printed = {float(figure) for figure in re.findall(r"<td>Q\d \+ Q\d</td><td>([\d.]+)</td>", txt)}
            assert len(printed) == 6 and f"{max(printed):.2f}" == f"{group.delta:.2f}"

    def test_a_pair_has_no_table_of_pairs(self):
        group = _health_group()
        txt = _text(build_health_cert_fragments(
            group, tube_type="EL84", result=self._result(group)))
        assert "Pairwise match:" not in txt
        assert EN("report.Cert_split", pairs="")[:12] not in txt

    def test_the_pairs_need_what_the_delta_was_computed_with(self):
        txt = _text(build_health_cert_fragments(
            self._quad(), tube_type="EL84"))
        assert "Pairwise match:" not in txt


class TestTheSplitOfAGroupOfFour:

    @staticmethod
    def _distance(table):
        def distance(a, b):
            return table.get((min(a, b), max(a, b)))
        return distance

    def test_the_split_whose_worse_pair_is_the_best(self):
        table = {(0, 1): 1.0, (2, 3): 9.0,      # worse pair 9
                 (0, 2): 4.0, (1, 3): 5.0,      # worse pair 5  <- best
                 (0, 3): 2.0, (1, 2): 7.0}      # worse pair 7
        assert best_split_into_pairs(
            [0, 1, 2, 3], self._distance(table)) == [(0, 2), (1, 3)]

    def test_a_smaller_sum_does_not_beat_a_better_worse_pair(self):
        """One good pair must not buy a bad one: the split with the
        smallest sum of deltas is not the one to use."""
        table = {(0, 1): 1.0, (2, 3): 6.0,      # worse 6, sum 7 (least)
                 (0, 2): 4.0, (1, 3): 5.0,      # worse 5  <- best
                 (0, 3): 8.0, (1, 2): 8.0}      # worse 8
        assert best_split_into_pairs(
            [0, 1, 2, 3], self._distance(table)) == [(0, 2), (1, 3)]

    def test_a_tie_goes_to_the_smaller_sum(self):
        table = {(0, 1): 5.0, (2, 3): 4.0,      # 5, sum 9
                 (0, 2): 5.0, (1, 3): 1.0,      # 5, sum 6  <- best
                 (0, 3): 5.0, (1, 2): 3.0}      # 5, sum 8
        assert best_split_into_pairs(
            [0, 1, 2, 3], self._distance(table)) == [(0, 2), (1, 3)]

    def test_a_split_with_a_pair_that_cannot_be_compared_is_out(self):
        table = {(0, 1): 1.0, (2, 3): None,
                 (0, 2): 8.0, (1, 3): 8.0,
                 (0, 3): 2.0}                   # (1, 2) is missing
        assert best_split_into_pairs(
            [0, 1, 2, 3], self._distance(table)) == [(0, 2), (1, 3)]

    def test_no_split_that_can_be_compared_is_none(self):
        assert best_split_into_pairs(
            [0, 1, 2, 3], self._distance({(0, 1): 1.0})) is None

    @pytest.mark.parametrize("size", [2, 3, 5])
    def test_only_a_group_of_four_is_split(self, size):
        assert best_split_into_pairs(
            list(range(size)), lambda a, b: 1.0) is None


class TestAMatchSaysWhatItWasComputedWith:

    @staticmethod
    def _entries(count=4):
        return [{
            "lamp_id": f"L{n}", "timestamp": f"2026-07-1{n}T10:00:00",
            "tube_type": "EL84",
            "conditions": {"ua": 250.0, "ug1": -7.0, "ug2": 250.0,
                           "an": 1, "ug2_mode": TOPOLOGY_PENTODE},
            "srk": {"s": 11.0 + 0.2 * n, "r": 38.0 + n},
            "health": {"index": 90.0,
                       "raw": {"ia_op": 35.0 + 0.7 * n}},
        } for n in range(count)]

    @pytest.mark.parametrize("group_size", [2, 4])
    def test_a_grouping_keeps_its_weights_and_protocol(
            self, group_size):
        weights = {"ia": 0.5, "s": 0.3, "r": 0.2}
        result = match_tubes(self._entries(), mode=MATCH_MODE_GROUPS,
                             group_size=group_size, weights=dict(weights),
                             protocol=MATCHING_PROTOCOL_SHARED)
        records = [r for g in result.groups for r in g.records] + list(
            result.unmatched)
        assert len(records) == 4 and result.groups
        assert result.weights == weights
        assert result.protocol == MATCHING_PROTOCOL_SHARED
        # the delta of a group is the delta of these weights
        group = result.groups[0]
        assert group.delta == pytest.approx(max(
            compute_distance(a, b, result.weights)
            for i, a in enumerate(group.records)
            for b in group.records[i + 1:]))

    def test_the_weights_are_those_the_protocol_left(self):
        """A protocol that takes the current out of the match takes its
        weight out of what the certificate prints."""

        entries = self._entries()
        for entry in entries:
            entry["conditions"]["bias_servo"] = True
            entry["health"]["raw"]["ia_plan_ma"] = 30.0
            entry["health"]["metrics"] = {"bias_shift_v": 0.1}
        result = match_tubes(entries, mode=MATCH_MODE_GROUPS,
                             weights={"ia": 0.5, "s": 0.25, "r": 0.25},
                             protocol=MATCHING_PROTOCOL_INDIVIDUAL)
        assert result.weights == {"ia": 0.0, "s": 0.25, "r": 0.25}


class TestTheTubesOfACompareCertificate:
    """Each tube with its current at the catalogue point, read off its
    curves, and its slope."""

    def _setup(self):
        entries, pair_info = _compare_setup()
        entries[0]["points"] = _curves(44.7)
        entries[0]["data"]["srk"] = {"s": 8.02, "r": 45.1, "k": 362.0}
        entries[1]["points"] = _curves(47.2)
        entries[1]["data"]["srk"] = {"s": 9.4, "r": None, "k": None}
        # a scan that stops short of the catalogue point
        entries[2]["points"] = _curves(46.0, ua_top=240.0)[:6]
        return entries, pair_info

    def _txt(self, indices, **more):
        entries, pair_info = self._setup()
        return _text(build_compare_cert_fragments(
            _compare_group(indices, 3.0), tube_type="EL84",
            entries=entries, pair_info=pair_info, amp_class=AMP_CLASS_AB,
            lamp_of=lambda entry: _lamp(),
            mode_of=lambda entry: TOPOLOGY_PENTODE, **more))

    def test_the_current_at_the_catalogue_point_and_the_slope(self):
        txt = self._txt([0, 1])
        assert ("<td>A1</td><td>run_a</td><td>1970-01</td>"
                "<td>2026-07-01 10:00</td><td>44.7</td>"
                "<td>8.02</td>") in txt
        assert "<td>47.2</td><td>9.40</td>" in txt
        assert (f"<th>{EN('report.Cert_th_ia_point')}</th>"
                "<th>S, mA/V</th>") in txt
        assert EN("report.Cert_note_curves") in txt

    def test_a_scan_that_stops_short_of_the_point_gives_a_dash(self):
        txt = self._txt([0, 2])
        assert (f"<td>C3</td><td>run_c</td><td>{NO_VALUE}</td>"
                f"<td>2026-07-03 10:00</td><td>{NO_VALUE}</td>"
                f"<td>{NO_VALUE}</td>") in txt

    def test_a_tube_the_program_does_not_know_gives_a_dash(self):
        entries, pair_info = self._setup()
        txt = _text(build_compare_cert_fragments(
            _compare_group([0, 1], 3.0), tube_type="EL84",
            entries=entries, pair_info=pair_info))
        assert f"<td>{NO_VALUE}</td><td>8.02</td>" in txt

    def test_the_mode_of_each_tube_chooses_its_values(self):
        """A tied scan of a tube whose card has no tied values is not
        read against the pentode point."""
        entries, pair_info = self._setup()
        txt = _text(build_compare_cert_fragments(
            _compare_group([0, 1], 3.0), tube_type="EL84",
            entries=entries, pair_info=pair_info,
            lamp_of=lambda entry: _lamp(),
            mode_of=lambda entry: (TOPOLOGY_TRIODE_CONNECTED
                                   if entry["lamp_id"] == "B2"
                                   else TOPOLOGY_PENTODE)))
        assert "<td>44.7</td>" in txt and "<td>47.2</td>" not in txt

    def test_a_pair_says_how_many_points_it_was_compared_over(self):
        assert EN("report.Cert_common_points", n=40) in self._txt([0, 1])
        assert EN("report.Cert_common_points", n=38) in self._txt([2, 0])

    def test_a_group_of_four_gets_its_two_pairs(self):
        entries, pair_info = self._setup()
        entries.append(dict(entries[0], lamp_id="D4", name="run_d"))
        pair_info.update({
            (0, 3): CurveDistanceInfo(2.0, 41, False),
            (1, 3): CurveDistanceInfo(7.0, 39, False),
            (2, 3): CurveDistanceInfo(5.0, 37, False)})
        txt = _text(build_compare_cert_fragments(
            _compare_group([0, 1, 2, 3], 7.0), tube_type="EL84",
            entries=entries, pair_info=pair_info))
        # (A1+B2 3, C3+D4 5) beats (A1+C3 4.5, B2+D4 7) and
        # (A1+D4 2, B2+C3 6)
        assert EN("report.Cert_split", pairs=", ".join((
            "A1 + B2 (δ 3.00)", "C3 + D4 (δ 5.00)"))) in txt

    def test_the_figures_ride_the_metrics_section(self):
        txt = self._txt([0, 1],
                        sections=CERT_SECTION_IDS - {"cert_metrics"})
        assert "<td>44.7</td>" not in txt
        assert EN("report.Cert_note_curves") not in txt


class TestEveryLanguageOfACertificate:

    @pytest.mark.parametrize("locale", available_locales())
    def test_no_key_and_no_placeholder_is_left(self, locale):
        tr = translator_for(locale)
        quad = TestTheDeltaOfAHealthMatch()._quad()
        result = TestTheDeltaOfAHealthMatch()._result(
            quad, protocol=MATCHING_PROTOCOL_SHARED)
        quad.delta = DELTA_FAIR + 3.0
        quad.iq_imbalance_ma = 2.5
        for record in quad.records:
            record.entry["conditions"] = {
                "ua": 250.0, "ug1": -7.0, "ug2": 250.0,
                "ug2_mode": TOPOLOGY_PENTODE}
        entries, pair_info = TestTheTubesOfACompareCertificate()._setup()
        texts = [
            _text(build_health_cert_fragments(
                quad, tube_type="EL84", tr=tr, result=result)),
            _text(build_compare_cert_fragments(
                _compare_group([0, 1, 2], 25.0), tube_type="EL84",
                entries=entries, pair_info=pair_info,
                amp_class=AMP_CLASS_A, tr=tr,
                lamp_of=lambda entry: _lamp(),
                mode_of=lambda entry: TOPOLOGY_PENTODE)),
            _text(build_compare_cert_fragments(
                _compare_group([0, 1], 3.0), tube_type="EL84",
                entries=entries, pair_info=pair_info,
                amp_class=AMP_CLASS_B, tr=tr)),
        ]
        for text in texts:
            assert "report." not in text and "%{" not in text
            assert "health.match" not in text and "compare." not in text
        assert tr("report.Cert_out_of_tolerance", quality="", good="")[
            :6] in texts[0]


class TestPickMatchGroup:
    def test_no_groups_warns_and_returns_none(self, qapp, monkeypatch):
        import app.match_certificate as mc
        warns = []
        monkeypatch.setattr(
            "PySide6.QtWidgets.QMessageBox.warning",
            staticmethod(lambda *a, **k: warns.append(a)))
        result = MatchResult(mode=MATCH_MODE_GROUPS, groups=[], unmatched=[])
        assert mc.pick_match_group(None, result) is None
        assert warns

    def test_single_record_groups_not_offered(self, qapp, monkeypatch):
        """Similar-mode ranking rows (1 record) are not certificates."""
        warns = []
        monkeypatch.setattr(
            "PySide6.QtWidgets.QMessageBox.warning",
            staticmethod(lambda *a, **k: warns.append(a)))
        lone = MatchGroup(number=1, records=[_health_group().records[0]],
                          delta=0.1)
        result = MatchResult(mode=MATCH_MODE_SIMILAR, groups=[lone], unmatched=[])
        assert pick_match_group(None, result) is None
        assert len(warns) == 1, "nobody was told why there is no certificate"

    def test_single_group_returned_without_dialog(self, qapp, monkeypatch):
        def _boom(*a, **k):
            raise AssertionError("dialog shown for a single group")

        monkeypatch.setattr("PySide6.QtWidgets.QInputDialog.getItem",
                            staticmethod(_boom))
        group = _health_group()
        result = MatchResult(mode=MATCH_MODE_GROUPS, groups=[group], unmatched=[])
        assert pick_match_group(None, result) is group

    def test_dialog_cancel_returns_none(self, qapp, monkeypatch):
        monkeypatch.setattr(
            "PySide6.QtWidgets.QInputDialog.getItem",
            staticmethod(lambda *a, **k: ("", False)))
        g1, g2 = _health_group(), _health_group()
        result = MatchResult(mode=MATCH_MODE_GROUPS, groups=[g1, g2], unmatched=[])
        assert pick_match_group(None, result) is None


class TestGenerateCertificatePdf:
    def test_golden_path(self, qapp, tmp_path):
        out = tmp_path / "cert.pdf"
        generate_certificate_pdf(
            str(out),
            fragments=build_health_cert_fragments(
                _health_group(), tube_type="EL84"))
        assert out.read_bytes().startswith(b"%PDF")
        doc = QPdfDocument()
        assert doc.load(str(out)) == QPdfDocument.Error.None_
        assert doc.pageCount() >= 1
        text = "".join(doc.getAllText(page).text()
                       for page in range(doc.pageCount()))
        for said in ("EL84", "L01", "L07"):
            assert said in text, said

    def test_missing_directory_raises(self, qapp, tmp_path):
        with pytest.raises(OSError):
            generate_certificate_pdf(
                str(tmp_path / "nope" / "c.pdf"),
                fragments=["<p>x</p>"])


class TestCertificateUiWiring:
    def test_health_button_wired(self, qapp, monkeypatch):
        tab = make_health_tab()
        assert tab.match_panel.certificate_btn.toolTip()
        assert not tab.match_panel.certificate_btn.isEnabled()
        # no match result → visible warning through the real slot
        warns = []
        monkeypatch.setattr(
            "PySide6.QtWidgets.QMessageBox.warning",
            staticmethod(lambda *a, **k: warns.append(a)))
        tab.match_panel.certificate_btn.setEnabled(True)
        tab.match_panel.certificate_btn.click()
        assert warns, "certificate click did not reach the slot"

    def test_compare_button_wired(self, qapp, monkeypatch):
        from app.compare_tab import CompareTab
        tab = CompareTab()
        assert tab.matching.certificate_btn.toolTip()
        warns = []
        monkeypatch.setattr(
            "PySide6.QtWidgets.QMessageBox.warning",
            staticmethod(lambda *a, **k: warns.append(a)))
        tab.matching.certificate_btn.click()
        assert warns, "certificate click did not reach the slot"

    def test_compare_cert_plot_covers_group_only(self, qapp, tmp_path,
                                                 monkeypatch):
        """UX fix: the certificate plot must NOT leak other checked
        lamps — only the matched group's own curves are rendered."""
        import app.compare_tab as ct
        from app import compare_files
        import app.export_manager as em
        import app.match_certificate as mc
        import app.report_options_dialog as rod

        from lm19.plot_look import ViewDefaults
        chosen = ViewDefaults(marker_size=11, line_width=3.0)
        tab = ct.CompareTab(get_view=lambda: chosen)
        entries, pair_info = _compare_setup()   # 3 entries, group = 0+1
        entries[0]["points"] = [{"ua": 1.0, "ug1": -1.0, "ia": 1.0}]
        entries[1]["points"] = [{"ua": 2.0, "ug1": -1.0, "ia": 2.0}]
        entries[2]["points"] = [{"ua": 3.0, "ug1": -1.0, "ia": 3.0}]
        from lm19.tube_matching import CurveMatchResult
        tab.matching.entries = entries
        tab.matching.result = CurveMatchResult(
            mode=MATCH_MODE_GROUPS, groups=[_compare_group([0, 1], 3.0)],
            unmatched=[2], pair_info=pair_info)

        monkeypatch.setattr(
            rod, "ask_report_options",
            lambda *a, **k: rod.ReportOptions(
                sections={"cert_metrics", "cert_plot"}, language="en"))
        monkeypatch.setattr(
            compare_files.QFileDialog, "getSaveFileName",
            staticmethod(lambda *a, **k: (str(tmp_path / "c.pdf"), "")))
        monkeypatch.setattr(ct.QMessageBox, "information",
                            staticmethod(lambda *a, **k: None))
        monkeypatch.setattr(
            ct.QMessageBox, "critical",
            staticmethod(lambda parent, title, text, *a, **k:
                         pytest.fail(f"the export failed: {text}")))
        rendered = {}
        monkeypatch.setattr(
            em, "render_group_overlay_pixmap",
            lambda members, title="", view=None: rendered.update(
                members=members, view=view) or QPixmap_stub())
        written = {}
        monkeypatch.setattr(mc, "generate_certificate_pdf",
                            lambda *a, **k: written.update(k))
        built = {}
        real = mc.build_compare_cert_fragments

        def fragments(group, **kwargs):
            built.update(kwargs)
            return real(group, **kwargs)

        monkeypatch.setattr(mc, "build_compare_cert_fragments", fragments)

        tab.matching._export_certificate()
        assert rendered["members"] == [
            ("A1", entries[0]["points"], None),
            ("B2", entries[1]["points"], None),
        ]  # C3 is checked/visible but NOT in the group — must be absent
        # drawn the way the user set the plots of the program
        assert rendered["view"] is chosen
        assert written["image_caption"] == translator_for("en")(
            "report.Cert_caption")
        # the tubes are looked up and read in their own mode
        assert built["lamp_of"] == tab._lamp_of
        assert built["mode_of"] is get_ug2_mode
        assert built["amp_class"] == (
            tab.matching.amp_class_combo.currentData())

    def test_compare_cert_plot_is_drawn_at_one_screen_level(
            self, qapp, tmp_path, monkeypatch):
        """Scans taken at several screen voltages: the plot of the
        certificate draws one level of each lamp and names it."""
        import app.compare_tab as ct
        from app import compare_files
        import app.export_manager as em
        import app.match_certificate as mc
        import app.report_options_dialog as rod
        from lm19.constants import TOPOLOGY_PENTODE
        from lm19.tube_matching import CurveMatchResult

        tab = ct.CompareTab()
        entries, pair_info = _compare_setup()   # 3 entries, group = 0+1
        for shift, entry in enumerate(entries):
            entry["points"] = [
                {"ua": 250.0, "ug1": -7.0, "ug2": level, "ia": 40.0 + shift}
                for level in (150.0, 300.0)]
            entry["data"] = {"scan": {"ug2_mode": TOPOLOGY_PENTODE}}
        tab.matching.entries = entries
        tab.matching.result = CurveMatchResult(
            mode=MATCH_MODE_GROUPS, groups=[_compare_group([0, 1], 3.0)],
            unmatched=[2], pair_info=pair_info)
        monkeypatch.setattr(
            rod, "ask_report_options",
            lambda *a, **k: rod.ReportOptions(
                sections={"cert_metrics", "cert_plot"}, language="en"))
        monkeypatch.setattr(
            compare_files.QFileDialog, "getSaveFileName",
            staticmethod(lambda *a, **k: (str(tmp_path / "c.pdf"), "")))
        monkeypatch.setattr(ct.QMessageBox, "information",
                            staticmethod(lambda *a, **k: None))
        monkeypatch.setattr(
            ct.QMessageBox, "critical",
            staticmethod(lambda parent, title, text, *a, **k:
                         pytest.fail(f"the export failed: {text}")))
        rendered = {}
        monkeypatch.setattr(
            em, "render_group_overlay_pixmap",
            lambda members, title="", view=None: rendered.update(
                members=members) or QPixmap_stub())
        monkeypatch.setattr(mc, "generate_certificate_pdf",
                            lambda *a, **k: None)

        tab.matching._export_certificate()
        # a tube the program does not know: the highest level is drawn
        assert rendered["members"] == [
            ("A1 · Ug2 300 V", [entries[0]["points"][1]], None),
            ("B2 · Ug2 300 V", [entries[1]["points"][1]], None),
        ]

    def test_health_certificate_is_handed_the_match_it_comes_from(
            self, qapp, tmp_path, monkeypatch):
        import app.health_tab as ht
        from app import health_matching
        import app.match_certificate as mc
        import app.report_options_dialog as rod

        tab = make_health_tab()
        group = _health_group()
        tab.matching.result = MatchResult(
            mode=MATCH_MODE_GROUPS, groups=[group], unmatched=[],
            weights={"ia": 0.5, "s": 0.5, "r": 0.0})
        monkeypatch.setattr(
            rod, "ask_report_options",
            lambda *a, **k: rod.ReportOptions(
                sections=set(CERT_SECTION_IDS) - {"cert_plot"},
                language="en"))
        monkeypatch.setattr(
            health_matching.QFileDialog, "getSaveFileName",
            staticmethod(lambda *a, **k: (str(tmp_path / "h.pdf"), "")))
        monkeypatch.setattr(ht.QMessageBox, "information",
                            staticmethod(lambda *a, **k: None))
        monkeypatch.setattr(mc, "generate_certificate_pdf",
                            lambda *a, **k: None)
        built = {}
        monkeypatch.setattr(
            mc, "build_health_cert_fragments",
            lambda group, **kwargs: built.update(kwargs, group=group)
            or [])
        tab.matching._export_certificate()
        assert built["group"] is group
        assert built["result"] is tab.matching.result
        assert built["tube_type"] == "EL84"

    def test_sections_source_of_truth(self):
        assert {s.sid for s in CERT_SECTIONS} == CERT_SECTION_IDS
        assert len(CERT_SECTIONS) == len(CERT_SECTION_IDS)


class TestACertificateOfAServoPool:
    """Under the bias servo every tube was measured at the bias that
    brought it to the reference current: the point of the certificate
    names the plan bias, so the servo is said, with the biases the
    tubes needed — and, under the strict protocol, what the Match
    panel says of such a pool. Matched for one common bias, the tubes are
    given at the plan bias, and that is said instead."""

    BIASES = (-6.2, -5.8)

    def _servo_group(self) -> MatchGroup:
        group = _health_group()
        for record, bias in zip(group.records, self.BIASES):
            record.entry["conditions"]["bias_servo"] = True
            record.entry["health"] = {"bias_servo": {"ug1": bias}}
        return group

    def _result(self, group, protocol):
        return MatchResult(mode=MATCH_MODE_GROUPS, groups=[group], unmatched=[],
                           protocol=protocol)

    def test_the_servo_and_its_biases_are_said(self):
        group = self._servo_group()
        tr = translator_for("en")
        txt = _text(build_health_cert_fragments(
            group, tube_type="EL84", tr=tr,
            result=self._result(group, MATCHING_PROTOCOL_INDIVIDUAL)))
        assert tr("report.Cert_servo", lo=f"{MINUS_SIGN}6.20",
                  hi=f"{MINUS_SIGN}5.80") in txt.replace("&#x27;", "'")
        assert tr("report.Cert_servo_strict") not in txt

    def test_under_the_strict_protocol_ia_is_said_to_tell_little(self):
        group = self._servo_group()
        tr = translator_for("en")
        txt = _text(build_health_cert_fragments(
            group, tube_type="EL84", tr=tr,
            result=self._result(group, MATCHING_PROTOCOL_STRICT)))
        assert tr("report.Cert_servo_strict") in txt.replace("&#x27;", "'")

    def test_a_fixed_bias_pool_says_nothing_of_a_servo(self):
        group = _health_group()
        tr = translator_for("en")
        txt = _text(build_health_cert_fragments(
            group, tube_type="EL84", tr=tr,
            result=self._result(group, MATCHING_PROTOCOL_STRICT)))
        assert "servo" not in txt.lower()
