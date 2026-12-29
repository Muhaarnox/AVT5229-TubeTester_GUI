"""The current of a tube is compared with the catalogue AT the catalogue
point — read there, or between the measured points around it — and not
at "the nearest measured point".

The nearest point was found by adding squared volts of the anode and of
the grid, a volt for a volt. A scan stops a hot curve short of the
catalogue anode voltage by its power limit; the nearest point was then
one of the next grid level — another regime — and its current gave the
percentage and the verdict of the tube.
"""
from __future__ import annotations

from functools import partial
from types import SimpleNamespace
from typing import Dict, List, Optional

import pytest

from PySide6.QtWidgets import QLabel

from app.compare_report import build_comparison_fragments, compared_measurement
from app.main_window_scan import MainWindowScan
from app.report import build_report_lines
from i18n_setup import t, translator_for
from lm19.config import LampConfig, LampNominal
from lm19.constants import (
    GRID_STANDS_WITHIN_V,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
    VERDICT_GOOD,
    VERDICT_NA,
    VERDICT_REPLACE,
)
from lm19.label_formats import NO_VALUE, as_set
from lm19.plotting.grids import BETWEEN_KEY
from lm19.quality import (
    AT_THE_ANODE_VOLTAGE_V,
    compute_aging_trend,
    compute_quality,
    reading_at_point,
    taken_cold,
)

EN = translator_for("en")
TAB = "\t"

# ── module local constants ──
UA, UG1, UG2 = 250.0, -7.3, 250.0        # the catalogue point
NOMINAL_IA = 48.0
NOMINAL_IG2 = 5.5
SCREEN_SHARE = 0.1                       # the screen current of the anode one
GRID_LEVELS = (-9.0, -8.0, -6.0)         # none at the catalogue grid voltage
ANODE_LEVELS = (100.0, 200.0, 280.0)     # none at the catalogue anode voltage


def _ia(ua: float, ug1: float, ug2: float = UG2) -> float:
    """A current that goes straight along the anode voltage, and as the
    square of the drive of the two grids: read between two points it comes out
    exactly."""
    return (ua / UA) * 0.4 * (10.0 + (ug1 - UG1) + (ug2 - UG2) / 19.0) ** 2


def _point(ua: float, ug1: float, ug2: float = UG2) -> Dict:
    ia = _ia(ua, ug1, ug2)
    return {"ua": ua, "ug1": ug1, "ug2": ug2, "ia": ia,
            "ig2": ia * SCREEN_SHARE}


def _scan(anodes=ANODE_LEVELS, grids=GRID_LEVELS, ug2: float = UG2,
          ) -> List[Dict]:
    """A family at one screen voltage, not in the order of its voltages."""
    return [_point(ua, ug1, ug2) for ug1 in grids for ua in anodes][::-1]


def _pentode(**changed: object) -> LampConfig:
    card: Dict = dict(
        tube_type="PEN", socket="B", anodes=1, warmup_s=60,
        topology=TOPOLOGY_PENTODE, uh=6.3, ih=0.76, ug1=UG1, ua=UA,
        ia=NOMINAL_IA, ug2=UG2, ig2=NOMINAL_IG2, s=11.0, r=40.0, k=19.0,
        ranges={}, limits={}, pa_max=12.0, pig2_max=2.0,
        ua_max_limit=300.0, ia_max_limit=65.0)
    card.update(changed)
    return LampConfig(**card)


def _triode(ua: float = 120.0, ug1: float = -2.0,
            ia: float = 30.0) -> LampConfig:
    return LampConfig(
        tube_type="TRI", socket="A", anodes=2, warmup_s=60,
        topology=TOPOLOGY_TRIODE, uh=6.3, ih=0.75, ug1=ug1, ua=ua,
        ia=ia, ug2=0.0, ig2=0.0, s=11.0, r=1.9, k=20.0,
        ranges={}, limits={}, pa_max=4.8)


class TestThePointItselfWhenMeasured:

    def test_the_very_point_measured_there_is_the_reading(self) -> None:
        points = _scan() + [_point(UA, UG1)]
        reading = reading_at_point(points, UA, UG1, UG2)
        assert reading is points[-1]
        assert BETWEEN_KEY not in reading

    def test_a_reading_of_the_anode_setpoint_stands_for_it(self) -> None:
        """A reading a volt off the anode voltage is of that setpoint."""
        off = _point(UA + AT_THE_ANODE_VOLTAGE_V * 0.9, UG1)
        assert reading_at_point(_scan() + [off], UA, UG1, UG2) is off

    def test_of_two_readings_near_the_voltage_the_nearer_is_taken(
        self,
    ) -> None:
        """The nearer one stands second along the curve: the first of
        the two is not it."""
        far, near = _point(UA - 0.9, UG1), _point(UA + 0.2, UG1)
        assert reading_at_point([near, far], UA, UG1, UG2) is near
        assert reading_at_point([far, near], UA, UG1, UG2) is near


class TestReadBetweenTheMeasuredPoints:

    def test_along_the_anode_voltage_by_the_share_of_the_volts(self) -> None:
        """200 V and 280 V around 250 V: five eighths of the way."""
        curve = [_point(ua, UG1) for ua in ANODE_LEVELS]
        reading = reading_at_point(curve, UA, UG1, UG2)
        assert reading[BETWEEN_KEY]
        assert reading["ua"] == UA
        assert reading["ia"] == pytest.approx(_ia(UA, UG1))
        halfway = (_ia(200.0, UG1) + _ia(280.0, UG1)) / 2.0
        assert reading["ia"] != pytest.approx(halfway)

    def test_between_the_two_curves_around_the_grid_voltage(self) -> None:
        """-8 V and -6 V around -7.3 V, each read at 250 V first."""
        reading = reading_at_point(_scan(), UA, UG1, UG2)
        assert reading[BETWEEN_KEY]
        assert (reading["ua"], reading["ug1"]) == (UA, UG1)
        assert reading["ia"] == pytest.approx(_ia(UA, UG1))
        assert reading["ig2"] == pytest.approx(_ia(UA, UG1) * SCREEN_SHARE)
        on_the_lower_curve = _ia(UA, -8.0)
        assert reading["ia"] != pytest.approx(on_the_lower_curve)

    def test_the_curve_next_but_one_is_not_asked(self) -> None:
        """-9 V stands beside -8 V: the two curves AROUND the voltage
        are -8 V and -6 V."""
        bent = [dict(p, ia=p["ia"] * 3.0) if p["ug1"] == -9.0 else p
                for p in _scan()]
        assert reading_at_point(bent, UA, UG1, UG2)["ia"] == pytest.approx(
            _ia(UA, UG1))

    def test_between_the_two_screen_levels_around_the_screen_voltage(
        self,
    ) -> None:
        """200 V and 275 V around 250 V: two thirds of the way."""
        points = _scan(ug2=200.0) + _scan(ug2=275.0)
        reading = reading_at_point(points, UA, UG1, UG2)
        assert reading[BETWEEN_KEY] and reading["ug2"] == UG2
        assert reading["ia"] == pytest.approx(_ia(UA, UG1, UG2))
        assert reading["ia"] != pytest.approx(
            (_ia(UA, UG1, 200.0) + _ia(UA, UG1, 275.0)) / 2.0)

    def test_of_two_levels_near_the_screen_voltage_the_nearer_is_read(
        self,
    ) -> None:
        """248.2 V and 251 V are two levels, both within reach of
        250 V: the reading is that of the nearer, not of the first."""
        points = _scan(ug2=248.2) + _scan(ug2=251.0)
        assert reading_at_point(points, UA, UG1, UG2)["ia"] == pytest.approx(
            _ia(UA, UG1, 251.0))

    def test_the_level_at_the_screen_voltage_is_read_alone(self) -> None:
        """A level a volt off 250 V is that level; the one at 150 V
        beside it has no say."""
        low = [dict(p, ia=p["ia"] * 5.0) for p in _scan(ug2=150.0)]
        points = low + _scan(ug2=UG2 + 1.0)
        assert reading_at_point(points, UA, UG1, UG2)["ia"] == pytest.approx(
            _ia(UA, UG1, UG2 + 1.0))


class TestTheGridStandsALittleBelowWhatItIsTold:
    """The tester told -2.00 V reads -2.07, and always lower. On a 6AC7 the
    curve taken at the very voltage of the catalogue was "not measured there",
    for the next one, of -1 V, had been ended by the power of its anode."""

    LOWER = 0.07

    @staticmethod
    def _hot_curve_ended(points: List[Dict]) -> List[Dict]:
        return [p for p in points if not (p["ug1"] > UG1 and p["ua"] > 200.0)]

    @pytest.mark.parametrize("ended", [False, True], ids=["both curves around it", "the hotter one ended short"])
    @pytest.mark.parametrize("ua", [UA, 240.0])
    def test_its_current_is_brought_to_the_catalogue_voltage(self, ended: bool, ua: float) -> None:
        points = _scan() + [_point(anode, UG1 - self.LOWER) for anode in ANODE_LEVELS]
        points = self._hot_curve_ended(points) if ended else points
        reading = reading_at_point(points, ua, UG1, UG2)
        assert reading[BETWEEN_KEY] and reading["ug1"] == UG1
        assert reading["ia"] == pytest.approx(_ia(ua, UG1))
        assert reading["ig2"] == pytest.approx(_ia(ua, UG1) * SCREEN_SHARE)

    def test_as_the_coldest_curve_too(self) -> None:
        """... brought by the one above it."""
        coldest = min(GRID_LEVELS)
        points = [p for p in _scan() if p["ug1"] != coldest] + [
            _point(ua, coldest + self.LOWER) for ua in ANODE_LEVELS]
        assert reading_at_point(points, UA, coldest, UG2)["ia"] == pytest.approx(_ia(UA, coldest))

    def test_one_alone_stands_as_it_was_read(self) -> None:
        points = [_point(ua, UG1 - self.LOWER) for ua in ANODE_LEVELS]
        assert reading_at_point(points, UA, UG1, UG2)["ia"] == pytest.approx(_ia(UA, UG1 - self.LOWER))

    def test_another_setting_is_no_such_curve(self) -> None:
        points = self._hot_curve_ended(_scan() + [
            _point(ua, UG1 - GRID_STANDS_WITHIN_V * 1.5) for ua in ANODE_LEVELS])
        assert reading_at_point(points, UA, UG1, UG2) is None

    def test_nor_one_that_ends_short_itself(self) -> None:
        points = [_point(ua, ug1) for ug1 in (UG1 - self.LOWER, -9.0) for ua in (100.0, 200.0)]
        assert reading_at_point(points, UA, UG1, UG2) is None


class TestWhereTheMeasurementDoesNotReach:
    """Nothing is read where nothing was measured around."""

    def test_the_catalogue_curve_stopped_short_of_the_voltage(self) -> None:
        """What the nearest point did: the curve of the catalogue grid
        voltage ends at 107 V, the next one carries a point at 122 V —
        two volts of anode and two of grid away."""
        lamp = _triode()
        hot = [{"ua": ua, "ug1": -2.0, "ia": ua / 2.5} for ua in
               (50.0, 75.0, 100.0, 107.0)]
        cooler = [{"ua": ua, "ug1": -4.0, "ia": ua / 3.1} for ua in
                  (50.0, 75.0, 100.0, 122.0)]
        assert reading_at_point(hot + cooler, lamp.ua, lamp.ug1,
                                is_triode=True) is None

    @pytest.mark.parametrize("ua, ug1, ug2", [
        (300.0, UG1, UG2),      # past the end of the curves
        (50.0, UG1, UG2),       # before their start
        (UA, -5.0, UG2),        # above the top grid level
        (UA, -10.0, UG2),       # below the bottom one
        (UA, UG1, 300.0),       # above the only screen level
        (UA, UG1, 200.0),       # below it
    ])
    def test_outside_the_measured_voltages_there_is_no_reading(
        self, ua: float, ug1: float, ug2: float,
    ) -> None:
        assert reading_at_point(_scan(), ua, ug1, ug2) is None

    def test_one_of_the_two_curves_around_falling_short_is_enough(
        self,
    ) -> None:
        points = [p for p in _scan()
                  if not (p["ug1"] == -6.0 and p["ua"] > 200.0)]
        assert reading_at_point(points, UA, UG1, UG2) is None

    def test_one_of_the_two_screen_levels_falling_short_is_enough(
        self,
    ) -> None:
        short = _scan(anodes=(100.0, 200.0), ug2=275.0)
        assert reading_at_point(_scan(ug2=200.0) + short,
                                UA, UG1, UG2) is None

    def test_no_points_no_reading(self) -> None:
        assert reading_at_point([], UA, UG1, UG2) is None


class TestWhatCountsAsStandingAtTheVoltage:

    def test_an_anode_reading_past_a_volt_is_another_voltage(self) -> None:
        beside = _point(UA + AT_THE_ANODE_VOLTAGE_V * 1.2, UG1)
        curve = [_point(200.0, UG1), beside]
        reading = reading_at_point(curve, UA, UG1, UG2)
        assert reading is not beside and reading[BETWEEN_KEY]
        assert reading["ia"] == pytest.approx(_ia(UA, UG1))


class TestATubeWithoutAScreenOfItsOwn:

    def test_a_screen_tied_to_the_anode_is_no_coordinate(self) -> None:
        """Every point of such a scan reads another screen voltage."""
        tied = [dict(p, ug2=p["ua"] - 3.0) for p in _scan()]
        reading = reading_at_point(tied, UA, UG1, UG2, is_triode=True)
        assert reading["ia"] == pytest.approx(_ia(UA, UG1))
        assert reading_at_point(tied, UA, UG1, UG2) is None

    def test_points_that_read_no_screen_are_one_family(self) -> None:
        bare = [{key: p[key] for key in ("ua", "ug1", "ia")}
                for p in _scan()]
        assert reading_at_point(bare, UA, UG1, UG2)["ia"] == pytest.approx(
            _ia(UA, UG1))

    def test_a_catalogue_without_a_screen_voltage_asks_for_none(self) -> None:
        assert reading_at_point(_scan(ug2=180.0), UA, UG1, 0.0)["ia"] == (
            pytest.approx(_ia(UA, UG1, 180.0)))


class TestTheQualityOfATube:

    def test_the_current_is_that_at_the_catalogue_point(self) -> None:
        quality = compute_quality(_scan(), _pentode(), None,
                                  mode=TOPOLOGY_PENTODE)
        assert quality.ia_pct == pytest.approx(
            _ia(UA, UG1) / NOMINAL_IA * 100.0)
        assert quality.ig2_pct == pytest.approx(
            _ia(UA, UG1) * SCREEN_SHARE / NOMINAL_IG2 * 100.0)
        assert quality.point[BETWEEN_KEY]
        assert not quality.point_not_measured

    def test_a_tied_tube_reads_both_currents_between(self) -> None:
        tied = LampNominal(ua=UA, ug1=UG1, ug2=UG2, ia=36.0, ig2=0.0,
                           s=10.0, r=2.0, k=19.5)
        points = [dict(p, ug2=p["ua"]) for p in _scan()]
        quality = compute_quality(points, _pentode(triode_connected=tied),
                                  None, mode=TOPOLOGY_TRIODE_CONNECTED)
        assert quality.cathode_current
        assert quality.current_ma == pytest.approx(
            _ia(UA, UG1) * (1.0 + SCREEN_SHARE))

    def test_a_scan_that_does_not_reach_gives_no_current(self) -> None:
        """The hot curve of the catalogue grid voltage ends at 107 V:
        the 132 % of the point of the next curve are gone."""
        lamp = _triode()
        hot = [{"ua": ua, "ug1": -2.0, "ia": ua / 2.5} for ua in
               (50.0, 75.0, 100.0, 107.0)]
        cooler = [{"ua": ua, "ug1": -4.0, "ia": ua / 3.1} for ua in
                  (50.0, 75.0, 100.0, 122.0)]
        quality = compute_quality(hot + cooler, lamp, None,
                                  mode=TOPOLOGY_TRIODE)
        assert quality.point is None and quality.ia_pct is None
        assert quality.current_ma is None
        assert quality.point_not_measured
        assert quality.verdict == "N/A"

    def test_the_verdict_is_then_given_by_the_slope_alone(self) -> None:
        lamp = _triode()
        short = [{"ua": ua, "ug1": -2.0, "ia": ua / 2.5}
                 for ua in (50.0, 100.0)]
        quality = compute_quality(short, lamp, {"s": 9.9, "r": 2.0,
                                                "k": 19.8},
                                  mode=TOPOLOGY_TRIODE)
        assert quality.point_not_measured
        assert quality.score == pytest.approx(9.9 / 11.0 * 100.0)
        assert quality.verdict == VERDICT_GOOD

    def test_a_tube_the_catalogue_gives_no_current_for_is_not_flagged(
        self,
    ) -> None:
        quality = compute_quality(_scan(), _pentode(ia=0.0), None,
                                  mode=TOPOLOGY_PENTODE)
        assert quality.point is None and not quality.point_not_measured

    def test_no_points_is_not_a_scan_that_falls_short(self) -> None:
        quality = compute_quality([], _pentode(), None,
                                  mode=TOPOLOGY_PENTODE)
        assert not quality.point_not_measured


def _heated_by(points: List[Dict], uh: float, ih: float) -> List[Dict]:
    return [dict(point, uh=uh, ih=ih) for point in points]


def _next_to_nothing(points: List[Dict]) -> List[Dict]:
    """What is read of a tube that is not hot."""
    return [dict(point, ia=0.02 * point["ia"]) for point in points]


class TestAColdTube:
    """Measured with its heater off - the user may say so - it draws nothing
    and says nothing of its wear: "Replace, 0 %" was its verdict."""

    @pytest.mark.parametrize("uh, ih, cold", [
        (0.0, 0.0, True), (0.1, 0.01, True),
        (6.3, 0.76, False),
        (7.0, 0.3, False),              # (heated by its current)
        (6.3, 0.0, False), (0.0, 0.3, False),       # (a supply that reads one of the two)
    ])
    def test_has_no_verdict(self, uh: float, ih: float, cold: bool) -> None:
        points = _next_to_nothing(_heated_by(_scan(), uh, ih))
        quality = compute_quality(points, _pentode(), {"s": 0.0, "r": None, "k": None}, mode=TOPOLOGY_PENTODE)
        assert quality.cold is cold and (quality.verdict == VERDICT_NA) is cold
        assert (quality.score is None) is cold
        assert quality.ia_pct is not None and quality.s_pct is not None        # (what was read stays)

    @pytest.mark.parametrize("srk", [None, {"s": 10.4, "r": 40.0, "k": 1.0}])
    def test_one_heated_from_elsewhere_is_judged(self, srk: Optional[Dict]) -> None:
        """Nothing on the heater of the tester and 48 mA through the tube: it had
        lost its verdict, "taken with no heater"."""
        quality = compute_quality(_heated_by(_scan(), 0.0, 0.0), _pentode(), srk, mode=TOPOLOGY_PENTODE)
        assert quality.ia_pct > 50.0 and not quality.cold
        assert quality.verdict != VERDICT_NA and quality.score is not None

    @pytest.mark.parametrize("points, cold", [(_scan, False), (lambda **what: _next_to_nothing(_scan(**what)), True)],
                             ids=["heated from elsewhere", "cold"])
    def test_a_scan_that_ends_before_the_point_tells_by_its_current(self, points, cold: bool) -> None:
        short = _heated_by(points(anodes=(20.0, 40.0)), 0.0, 0.0)
        quality = compute_quality(short, _pentode(), None, mode=TOPOLOGY_PENTODE)
        assert quality.point is None and quality.verdict == VERDICT_NA and quality.cold is cold

    @pytest.mark.parametrize("uh, cold", [(0.0, True), (6.3, False)])
    def test_nor_has_one_with_its_slopes_alone(self, uh: float, cold: bool) -> None:
        """An S/R/K saved without a scan: what it was read at tells of the heater."""
        srk = {"s": 0.0, "r": None, "k": None}
        measured = compared_measurement({"lamp_type": "PEN", "lamp_id": "E1", "points": [], "data": {
            "srk": srk, "srk_points": [{"ua": 250.0, "ug1": -7.3, "ia": 0.01, "uh": uh, "ih": 0.76 if uh else 0.0}]}},
            _pentode(), TOPOLOGY_PENTODE)
        assert measured.quality.cold is cold
        assert measured.quality.verdict == (VERDICT_NA if cold else VERDICT_REPLACE)

    @pytest.mark.parametrize("without", [("uh", "ih"), ("uh",), ("ih",)])
    def test_a_file_that_reads_no_heater_is_not_one(self, without: tuple) -> None:
        points = [{key: value for key, value in point.items() if key not in without}
                  for point in _heated_by(_scan(), 0.0, 0.0)]
        assert not taken_cold(points) and not taken_cold([])
        assert not taken_cold([dict(point, **{key: None for key in without}) for point in points])

    def test_a_heater_that_reads_nought_once_does_not_make_one(self) -> None:
        points = _heated_by(_scan(), 6.3, 0.76)
        assert not taken_cold([dict(points[0], uh=0.0, ih=0.0), *points[1:]])

    @pytest.mark.usefixtures("qapp")
    def test_the_label_the_report_and_the_comparison_say_so(self) -> None:
        points, lamp = _next_to_nothing(_heated_by(_scan(), 0.0, 0.0)), _pentode()
        assert _label_of(points, lamp) == t("msg.Quality_cold")
        quality = compute_quality(points, lamp, None, mode=TOPOLOGY_PENTODE)
        said = [text for _role, text in build_report_lines(
            "PEN", "E1", lamp, points, None, quality, mode=TOPOLOGY_PENTODE)]
        assert EN("report.Cold_no_verdict") in said
        warm, cold = (compared_measurement(
            {"lamp_type": "PEN", "lamp_id": "E1", "points": taken}, lamp, TOPOLOGY_PENTODE)
            for taken in (_heated_by(_scan(), 6.3, 0.76), points))
        notes = " ".join(build_comparison_fragments([warm, cold], tr=EN))
        assert EN("report.Cmp_cold", who="#2") in notes and EN("report.Cmp_cold", who="#1") not in notes

    def test_a_scan_that_ends_before_the_point_says_why_there_is_a_dash(self) -> None:
        points, lamp = _heated_by(_scan(), 6.3, 0.76), _pentode()
        whole, short = (compared_measurement(
            {"lamp_type": "PEN", "lamp_id": "E1", "points": taken}, lamp, TOPOLOGY_PENTODE)
            for taken in (points, [p for p in points if p["ua"] < 0.8 * lamp.ua]))
        assert whole.quality.point is not None and short.quality.point is None
        notes = " ".join(build_comparison_fragments([whole, short], tr=EN))
        point = EN("report.Cmp_point_pentode", **{name: as_set(getattr(lamp, name)) for name in ("ua", "ug1", "ug2")})
        told = EN("report.Note_point_not_measured", point=point)
        assert f"#2: {told}" in notes and f"#1: {told}" not in notes


class TestTheTrendOfATube:

    def test_the_current_of_a_measurement_is_read_at_the_point(self) -> None:
        lamp = _pentode()
        covered = {"timestamp": "2026-01-02", "points": _scan()}
        short = {"timestamp": "2026-01-01",
                 "points": _scan(anodes=(100.0, 200.0))}
        first, second = compute_aging_trend([covered, short], lamp)
        assert first.ia_at_op is None
        assert second.ia_at_op == pytest.approx(_ia(UA, UG1))

    def test_one_taken_cold_is_no_step_of_it(self) -> None:
        """A tube that had lost all of its current between two good scans."""
        scans = [_heated_by(_scan(), 6.3, 0.76), _next_to_nothing(_heated_by(_scan(), 0.0, 0.0)),
                 _heated_by(_scan(), 6.3, 0.76)]
        trend = compute_aging_trend([{"timestamp": f"2026-01-0{day}", "points": points}
                                     for day, points in enumerate(scans, 1)], _pentode())
        assert [step.timestamp for step in trend] == ["2026-01-01", "2026-01-03"]


def _label_of(points: List[Dict], lamp: LampConfig, srk=None,
              mode: str = TOPOLOGY_PENTODE) -> str:
    host = SimpleNamespace(quality_label=QLabel())
    host._say_the_verdict = partial(MainWindowScan._say_the_verdict, host)
    MainWindowScan._update_quality_label(host, points, lamp, srk, mode=mode)
    return host.quality_label.text()


@pytest.mark.usefixtures("qapp")
class TestTheLabelOfTheWindow:

    NOT_MEASURED = "msg.Quality_point_not_measured"

    def _said(self) -> str:
        said = t(self.NOT_MEASURED)
        assert said and said != self.NOT_MEASURED
        return said

    def test_a_scan_that_falls_short_says_so_beside_the_verdict(
        self,
    ) -> None:
        short = _scan(anodes=(100.0, 200.0))
        text = _label_of(short, _pentode(), {"s": 10.4, "r": 40.0, "k": 1.0})
        assert text.endswith(self._said())
        assert t("quality.Good") in text and "95" in text

    def test_and_alone_when_nothing_else_gives_a_verdict(self) -> None:
        short = _scan(anodes=(100.0, 200.0))
        assert _label_of(short, _pentode()) == self._said()

    def test_a_scan_that_reaches_says_nothing_of_it(self) -> None:
        assert self._said() not in _label_of(_scan(), _pentode())

    def test_no_tube_no_label(self) -> None:
        assert _label_of(_scan(), None) == ""


class TestTheReport:

    def _lines(self, points: List[Dict]) -> List:
        lamp = _pentode()
        return build_report_lines(
            "PEN", "E1", lamp, points, None,
            compute_quality(points, lamp, None, mode=TOPOLOGY_PENTODE),
            mode=TOPOLOGY_PENTODE)

    def _rows(self, lines: List) -> List[List[str]]:
        return [text.split(TAB) for role, text in lines if role == "row"]

    def _notes(self, lines: List) -> str:
        return " ".join(text for role, text in lines if role == "note")

    @pytest.mark.parametrize("card, heater", [
        ({}, "heater 6.3 V"), (dict(uh=0.0, ih=0.3), "heater 0.3 A")])
    def test_the_heater_of_the_card_is_what_the_tube_is_heated_by(self, card: Dict, heater: str) -> None:
        """A PCC84 was "at 0 V"."""
        lines = build_report_lines("PEN", "E1", _pentode(**card), _scan(), None, None, mode=TOPOLOGY_PENTODE)
        point, = [text for _role, text in lines if text.startswith(EN("report.Nominal_pentode").split(":")[0])]
        assert point.endswith(f"; {heater}")

    def test_a_current_read_between_points_says_so(self) -> None:
        lines = self._lines(_scan())
        assert EN("report.Note_between") in self._notes(lines)
        assert self._rows(lines)[0][1] != NO_VALUE

    def test_a_current_measured_at_the_point_does_not(self) -> None:
        lines = self._lines(_scan() + [_point(UA, UG1)])
        assert EN("report.Note_between") not in self._notes(lines)

    def test_a_scan_that_falls_short_prints_no_current(self) -> None:
        lines = self._lines(_scan(anodes=(100.0, 200.0)))
        name, measured, nominal, score = self._rows(lines)[0]
        assert name.startswith("Ia, mA")
        assert (measured, score) == (NO_VALUE, NO_VALUE)
        assert nominal == "48"
        said = EN("report.Note_point_not_measured", point="X")
        assert said.split("X")[0].strip(" (") in self._notes(lines)
        assert "Ua 250 V" in self._notes(lines)

    def test_no_row_of_the_screen_current_without_a_reading(self) -> None:
        lines = self._lines(_scan(anodes=(100.0, 200.0)))
        assert [row[0][:3] for row in self._rows(lines)] == ["Ia,"]
