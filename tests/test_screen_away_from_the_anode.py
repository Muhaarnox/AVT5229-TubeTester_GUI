"""A triode connection with the screen away from the anode is not read
against the catalogue values of the triode connection.

The catalogue gives a pentode in triode connection with its screen ON
the anode. Scanned with the screen following fifty volts below it, the
same good tube draws a fraction of that current: its report said
"Ug2 = Ua + 0 V" (the distance stood in a part of the old record the
report did not read) and "Replace — 24 %". The distance is now read off
the points where the record does not say, and such a measurement is
compared with nothing — with the reason said.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import pytest


from app.compare_report import (
    build_comparison_fragments,
    compared_measurement,
)
from app.main_window import MainWindow
from app.report import build_report_lines
from i18n_setup import t, translator_for
from lm19.config import LampConfig, LampNominal
from lm19.constants import (
    SCREEN_ON_ANODE_TOLERANCE_V,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
    VERDICT_GOOD,
    VERDICT_REPLACE,
    VERDICT_STRONG,
    VERDICT_WEAK,
)
from lm19.label_formats import tracked_screen_text
from lm19.plotting.grids import tracking_offset
from lm19.quality import (
    compute_quality,
    nominal_of,
    screen_off_the_anode,
)
from lm19.tube_matching import build_curve_distance_matrix

pytestmark = [pytest.mark.smoke_ui]

EN = translator_for("en")
# the triode connection of the card: 250 V, −8.5 V, 36 mA of cathode
TIED = LampNominal(ua=250.0, ug1=-8.5, ug2=250.0, ia=36.0, ig2=0.0,
                   s=10.0, r=2.0, k=19.5)
BELOW_V = -50.0
# what a screen channel reads beside the voltage it was set to
JITTER_V = (0.4, -0.3, 0.1, -0.2, 0.0)


def _lamp(**changed: object) -> LampConfig:
    card: Dict = dict(
        tube_type="PEN", socket="B", anodes=1, warmup_s=60,
        topology=TOPOLOGY_PENTODE, uh=6.3, ih=0.76, ug1=-7.3, ua=250.0,
        ia=48.0, ug2=250.0, ig2=5.5, s=11.0, r=40.0, k=19.0,
        ranges={}, limits={}, pa_max=12.0, triode_connected=TIED)
    card.update(changed)
    return LampConfig(**card)


def _points(offset: float = 0.0, share: float = 1.0) -> List[Dict]:
    """A triode-connected scan through the catalogue point of the
    connection; ``share`` — the share of the catalogue current the tube
    draws there."""
    points = []
    for row, ug1 in enumerate((-10.5, -8.5, -6.5)):
        for column, ua in enumerate((200.0, 225.0, 250.0, 275.0, 300.0)):
            jitter = JITTER_V[(row + column) % len(JITTER_V)]
            cathode = share * TIED.ia * (ua / TIED.ua) * (
                1.0 + 0.15 * (ug1 - TIED.ug1))
            points.append({"ua": ua, "ug1": ug1,
                           "ug2": ua + offset + jitter,
                           "ia": 0.9 * cathode, "ig2": 0.1 * cathode})
    return points


class TestTheDistanceOfTheScreenFromTheAnode:

    def test_it_is_read_off_the_points(self) -> None:
        assert tracking_offset(_points(BELOW_V)) == pytest.approx(
            BELOW_V, abs=0.5)
        assert tracking_offset(_points(0.0)) == pytest.approx(0.0, abs=0.5)
        assert tracking_offset(_points(12.0)) == pytest.approx(12.0, abs=0.5)

    def test_it_is_the_middle_of_the_readings_not_their_mean(self) -> None:
        """One wild reading does not move it."""
        points = _points(BELOW_V)
        points[0]["ug2"] = points[0]["ua"] + 400.0
        assert tracking_offset(points) == pytest.approx(BELOW_V, abs=0.5)

    def test_it_is_said_to_the_volt_and_a_setpoint_as_it_was_set(
        self,
    ) -> None:
        assert tracked_screen_text(-49.7) == "Ua − 50 V"
        assert tracked_screen_text(29.6) == "Ua + 30 V"
        # a reading a hair under the anode is "on it", without a minus
        assert tracked_screen_text(-0.3) == "Ua + 0 V"
        assert tracked_screen_text(12.5, measured=False) == "Ua + 12.5 V"
        assert tracked_screen_text(-12.5, measured=False) == (
            "Ua − 12.5 V")

    def test_points_without_a_screen_reading_have_none(self) -> None:
        bare = [{"ua": 100.0, "ug1": -2.0, "ia": 5.0}]
        assert tracking_offset(bare) is None
        assert tracking_offset([]) is None

    def test_the_matching_of_curves_reads_it_the_same_way(self) -> None:
        """Two tubes with their screens at different distances are no
        family of curves — told by the same reading of the points."""
        def entry(lamp: str, offset: float) -> Dict:
            return {"lamp_id": lamp, "lamp_type": "PEN", "name": lamp,
                    "timestamp": "2026-03-01T10:00:00",
                    "points": _points(offset),
                    "data": {"scan": {"ug2_mode": TOPOLOGY_TRIODE_CONNECTED}}}

        apart, _info = build_curve_distance_matrix(
            [entry("a", 0.0), entry("b", BELOW_V)])
        alike, _info = build_curve_distance_matrix(
            [entry("a", BELOW_V), entry("b", BELOW_V)])
        assert apart[0][1] == float("inf")
        assert alike[0][1] == pytest.approx(0.0, abs=1e-6)


class TestAScreenOffTheAnode:

    @pytest.mark.parametrize("offset", [BELOW_V, 30.0])
    def test_it_is_told_with_its_distance(self, offset: float) -> None:
        assert screen_off_the_anode(
            _points(offset), TOPOLOGY_TRIODE_CONNECTED) == pytest.approx(
                offset, abs=0.5)

    @pytest.mark.parametrize("offset", [0.0, 2.0, -2.0])
    def test_a_screen_on_the_anode_is_not(self, offset: float) -> None:
        assert abs(offset) < SCREEN_ON_ANODE_TOLERANCE_V
        assert screen_off_the_anode(
            _points(offset), TOPOLOGY_TRIODE_CONNECTED) is None

    def test_the_tolerance_is_part_of_on_the_anode(self) -> None:
        exactly = [{"ua": 250.0, "ug1": -8.5, "ia": 30.0,
                    "ug2": 250.0 + SCREEN_ON_ANODE_TOLERANCE_V}]
        beyond = [dict(exactly[0], ug2=exactly[0]["ug2"] + 0.5)]
        mode = TOPOLOGY_TRIODE_CONNECTED
        assert screen_off_the_anode(exactly, mode) is None
        assert screen_off_the_anode(beyond, mode) is not None

    @pytest.mark.parametrize("mode", [TOPOLOGY_PENTODE, TOPOLOGY_TRIODE,
                                      None])
    def test_another_mode_has_no_such_thing(
        self, mode: Optional[str],
    ) -> None:
        """A pentode's screen stands where it was set: far from the
        anode at most points, and rightly so."""
        assert screen_off_the_anode(_points(BELOW_V), mode) is None

    def test_no_points_say_nothing(self) -> None:
        mode = TOPOLOGY_TRIODE_CONNECTED
        assert screen_off_the_anode(None, mode) is None
        assert screen_off_the_anode([], mode) is None


class TestWhatItIsComparedWith:

    def test_a_screen_on_the_anode_has_the_values_of_the_connection(
        self,
    ) -> None:
        nominal = nominal_of(_lamp(), TOPOLOGY_TRIODE_CONNECTED, _points())
        assert nominal is TIED

    def test_a_screen_off_the_anode_has_none(self) -> None:
        assert nominal_of(_lamp(), TOPOLOGY_TRIODE_CONNECTED,
                          _points(BELOW_V)) is None

    def test_without_the_points_the_mode_alone_decides(self) -> None:
        assert nominal_of(_lamp(), TOPOLOGY_TRIODE_CONNECTED) is TIED

    def test_a_pentode_scan_keeps_its_values(self) -> None:
        nominal = nominal_of(_lamp(), TOPOLOGY_PENTODE, _points(BELOW_V))
        assert nominal is not None and nominal.ia == 48.0

    def test_a_good_tube_on_the_anode_gets_its_verdict(self) -> None:
        quality = compute_quality(_points(share=0.93), _lamp(), None,
                                  mode=TOPOLOGY_TRIODE_CONNECTED)
        assert quality.verdict != "N/A"
        assert quality.ia_pct == pytest.approx(93.0, abs=1.0)
        assert quality.screen_offset_v is None and not quality.no_nominal

    def test_the_same_tube_fifty_volts_off_gets_none(self) -> None:
        """It draws a quarter of the catalogue current there: read
        against it, "replace"."""
        quality = compute_quality(_points(BELOW_V, share=0.24), _lamp(),
                                  None, mode=TOPOLOGY_TRIODE_CONNECTED)
        assert quality.verdict == "N/A" and quality.no_nominal
        assert quality.ia_pct is None and quality.score is None
        assert quality.screen_offset_v == pytest.approx(BELOW_V, abs=0.5)

    def test_a_card_without_the_connection_gives_no_distance(self) -> None:
        quality = compute_quality(_points(), _lamp(triode_connected=None),
                                  None, mode=TOPOLOGY_TRIODE_CONNECTED)
        assert quality.no_nominal and quality.screen_offset_v is None


class TestTheReport:

    @staticmethod
    def _lines(points: List[Dict], scan: Optional[Dict] = None,
               lamp: Optional[LampConfig] = None) -> List[str]:
        mode = TOPOLOGY_TRIODE_CONNECTED
        lamp = lamp or _lamp()
        meta = {"scan": dict({"ua": {"start": 200, "stop": 300, "step": 25},
                              "ug1": {"start": -10.5, "stop": -6.5,
                                      "step": 2.0}}, **(scan or {}))}
        return [text for _role, text in build_report_lines(
            "PEN", "L1", lamp, points, None,
            compute_quality(points, lamp, None, mode=mode),
            scan_meta=meta, mode=mode)]

    def test_the_distance_is_read_off_the_points_of_an_old_record(
        self,
    ) -> None:
        text = "\n".join(self._lines(_points(BELOW_V)))
        assert "Ug2 = " + tracked_screen_text(BELOW_V) in text
        assert "Ug2 = " + tracked_screen_text(0.0) not in text

    def test_what_the_run_was_set_to_is_printed_as_set(self) -> None:
        text = "\n".join(self._lines(_points(12.5), {"ug2_offset": 12.5}))
        assert "Ug2 = Ua + 12.5 V" in text
        # the record wins where it says: the points wander around it
        text = "\n".join(self._lines(_points(BELOW_V), {"ug2_offset": 0.0}))
        assert "Ug2 = Ua + 0 V" in text

    def test_a_screen_off_the_anode_is_not_compared_and_says_why(
        self,
    ) -> None:
        lines = self._lines(_points(BELOW_V, share=0.24))
        reason = EN("report.No_nominal_screen_off",
                    screen=tracked_screen_text(BELOW_V))
        assert reason in lines
        assert EN("report.No_nominal_tied") not in lines
        text = "\n".join(lines)
        for verdict in (VERDICT_REPLACE, VERDICT_WEAK, VERDICT_GOOD, VERDICT_STRONG):
            assert EN(f"report.Verdict_{verdict}") not in text

    def test_a_screen_on_the_anode_is_compared(self) -> None:
        text = "\n".join(self._lines(_points(share=0.93)))
        assert EN("report.No_nominal_screen_off", screen="")[:25] not in text
        assert EN("report.Verdict_Good") in text

    def test_a_card_without_the_connection_says_its_own_reason(self) -> None:
        lines = self._lines(_points(), lamp=_lamp(triode_connected=None))
        assert EN("report.No_nominal_tied") in lines


class TestTheComparativeReport:

    @staticmethod
    def _text(*offsets: float) -> str:
        measurements = [compared_measurement(
            {"lamp_type": "PEN", "lamp_id": f"L{number}",
             "name": f"scan {number}", "timestamp": "2026-03-01T10:00:00",
             "points": _points(offset), "data": {}},
            _lamp(), TOPOLOGY_TRIODE_CONNECTED)
            for number, offset in enumerate(offsets)]
        return "\n".join(build_comparison_fragments(measurements))

    def test_a_measurement_off_the_anode_carries_no_catalogue_values(
        self,
    ) -> None:
        def measured(offset: float):
            return compared_measurement(
                {"lamp_type": "PEN", "lamp_id": "L1", "name": "scan",
                 "timestamp": "2026-03-01T10:00:00",
                 "points": _points(offset), "data": {}},
                _lamp(), TOPOLOGY_TRIODE_CONNECTED)

        assert measured(BELOW_V).nominal is None
        assert measured(0.0).nominal is TIED

    def test_a_screen_off_the_anode_has_a_note_of_its_own(self) -> None:
        text = self._text(BELOW_V)
        assert EN("report.Cmp_screen_off", who="",
                  screen=tracked_screen_text(BELOW_V))[2:] in text
        assert "Cmp_no_nominal" not in text
        assert EN("report.Cmp_no_nominal", who="")[2:] not in text

    def test_it_does_not_hide_the_note_of_the_tubes_on_the_anode(
        self,
    ) -> None:
        """One type, one connection, two kinds of measurement: each has
        its line, whichever comes first."""
        for offsets in ((BELOW_V, 0.0), (0.0, BELOW_V)):
            text = self._text(*offsets)
            assert EN("report.Cmp_screen_off", who="",
                      screen=tracked_screen_text(BELOW_V))[2:] in text
            assert "250 V" in text and "8.5 V" in text


class TestTheLabelOfTheWindow:

    def test_it_says_why_there_is_no_verdict(
        self, window: MainWindow,
    ) -> None:
        window._update_quality_label(_points(BELOW_V, share=0.24), _lamp(),
                                     None, mode=TOPOLOGY_TRIODE_CONNECTED)
        assert window.quality_label.text() == t(
            "msg.Quality_screen_off", screen=tracked_screen_text(BELOW_V))

    def test_a_screen_on_the_anode_gets_its_verdict(
        self, window: MainWindow,
    ) -> None:
        window._update_quality_label(_points(share=0.93), _lamp(), None,
                                     mode=TOPOLOGY_TRIODE_CONNECTED)
        text = window.quality_label.text()
        assert "93" in text
        assert text != t("msg.Quality_screen_off",
                         screen=tracked_screen_text(0.0))
