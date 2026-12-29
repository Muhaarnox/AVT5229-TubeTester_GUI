"""A transformer stage on measured curves rests where its winding puts it.

The DC line of the winding meets the curve of the bias near the supply
voltage. A hot curve the scan cut short at its dissipation limit ends
before that, and the rest point used to be lost: the signal line was
then laid through the supply voltage at zero current — the line of a
plain resistor — and its crossings gave figures of no stage (a rest
point of 86 V / 15.9 mA off a winding that drops 3 V). The curve is now
continued beyond its scan the way the measured surface of a pair
continues it, the panel says the rest point was read there, and a stage
whose curves give no rest point at all gets no figures and a reason.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import numpy as np
import pytest

from app.amplifier_report import dist_error_html
from i18n_setup import t
from lm19.amp_engine import (
    WARN_REST_BEYOND_SCAN,
    AmplifierEngine,
    AmpParams,
)
from lm19.amplifier import find_intersections, interp_intersection
from lm19.amplifier.constants import (
    CIRCUIT_CF,
    CIRCUIT_SE_XFMR,
    DIST_ERR_ANODE_BEYOND_SCAN,
    DIST_ERR_NO_REST_POINT,
    HD_METHOD_5POINT,
)
from lm19.amplifier.distortion import CurvesOfATube, RestOnCurves, rest_on_curves
from lm19.amplifier.rest_point import _dc_rest_on_level, _find_model_dc_q_point
from lm19.amplifier.loadlines import TransformerLoadLine
from lm19.amplifier.measured_surface import MeasuredCurve, MeasuredSurface
from lm19.constants import MODEL_TYPE_KOREN, SOURCE_MEASUREMENTS
from lm19.tube_sim import load_model

pytestmark = [pytest.mark.smoke_analysis]


# ── module local constants ──
# A linear triode, Ia = S*Ug1 + Ua/ri (no current below cutoff): a
# straight curve continued along its own slope is the curve itself, so
# whatever is read off the continuation has a closed form.
S_MA_V = 5.0
RI_KOHM = 2.0
LEVELS = [-14.0, -12.0, -10.0, -8.0, -6.0, -4.0, -2.0]
UA_STEP_V = 5.0
UA_GRID = [UA_STEP_V * k for k in range(41)]          # 0..200 V
# The stage of the finding's shape: the winding drops a few volts.
UB = 150.0
RA_DC = 0.2
RA_AC = 4.0
BIAS = -8.0
# The scanner stops a curve where Ua*Ia passes the limit: -8 V ends at
# 135 V, short of the rest point at ~143.6 V (~4.6 W).
PA_LIMIT_W = 4.0
CUT_OF_THE_BIAS_CURVE_V = 135.0
TIGHT = 1e-6


def _ia(level: float, ua: float) -> float:
    return max(S_MA_V * level + ua / RI_KOHM, 0.0)


def _scan(levels: Iterable[float] = LEVELS,
          pa_limit_w: Optional[float] = None,
          cut: Optional[Dict[float, float]] = None,
          grid: Iterable[float] = UA_GRID) -> List[Dict]:
    """The linear triode as the scanner reads it: a curve stops where its
    dissipation passes ``pa_limit_w`` or past its ``cut`` voltage."""
    points: List[Dict] = []
    for level in levels:
        for ua in grid:
            ia = _ia(level, ua)
            if pa_limit_w is not None and ua * ia / 1000.0 > pa_limit_w:
                break
            if cut and level in cut and ua > cut[level]:
                break
            points.append({"ug1": level, "ua": float(ua), "ia": ia,
                           "series_id": 0})
    return points


def _rest_ua(level: float, ub: float = UB, ra_dc: float = RA_DC) -> float:
    # S*level + ua/ri = (ub - ua)/ra_dc
    return (ub / ra_dc - S_MA_V * level) / (1.0 / RI_KOHM + 1.0 / ra_dc)


def _line(feedback: float = 0.0) -> TransformerLoadLine:
    return TransformerLoadLine(ub=UB, ra_dc=RA_DC, ra_ac=RA_AC,
                               feedback=feedback)


def _source(points: List[Dict], source: str = SOURCE_MEASUREMENTS,
            series_models: Optional[Dict] = None, **stage: object):
    engine = AmplifierEngine()
    engine.set_data(points, is_triode=True,
                    series_models=series_models or {},
                    series_model_parents={1: 0} if series_models else {})
    params = dict(circuit=CIRCUIT_SE_XFMR, ub=UB, ra=RA_AC, ra_dc=RA_DC,
                  ug1_bias=BIAS)
    params.update(stage)
    result = engine.analyze(AmpParams(
        hd_method=HD_METHOD_5POINT, series_id=0, sources=[source],
        pa_max=100.0, amp_steps=2, ra_steps=2, **params))
    return result.per_source[source], result


class TestTheRestPointOfACurveCutShort:

    def test_it_is_where_the_winding_puts_it(self) -> None:
        rest = rest_on_curves(_scan(pa_limit_w=PA_LIMIT_W), _line(), BIAS)
        ua = _rest_ua(BIAS)
        assert rest is not None
        assert rest.ua == pytest.approx(ua, abs=TIGHT)
        assert rest.ia == pytest.approx((UB - ua) / RA_DC, abs=TIGHT)

    def test_it_is_the_rest_point_of_the_whole_curve(self) -> None:
        cut = rest_on_curves(_scan(pa_limit_w=PA_LIMIT_W), _line(), BIAS)
        whole = rest_on_curves(_scan(), _line(), BIAS)
        assert (cut.ua, cut.ia) == pytest.approx((whole.ua, whole.ia),
                                                 abs=TIGHT)

    def test_it_is_said_to_be_read_beyond_the_scan(self) -> None:
        rest = rest_on_curves(_scan(pa_limit_w=PA_LIMIT_W), _line(), BIAS)
        assert rest.beyond_scan
        assert rest.outside_v == pytest.approx(
            _rest_ua(BIAS) - CUT_OF_THE_BIAS_CURVE_V, abs=TIGHT)

    def test_inside_the_scan_nothing_is_said(self) -> None:
        rest = rest_on_curves(_scan(), _line(), BIAS)
        assert rest.outside_v == 0.0
        assert not rest.beyond_scan

    def test_between_two_levels_the_farther_reading_is_said(self) -> None:
        """-9 V is read between -10 V, crossed inside its scan, and
        -8 V, crossed beyond it: the reading leans on the continuation."""
        points = _scan(pa_limit_w=PA_LIMIT_W)
        assert not rest_on_curves(points, _line(), -10.0).beyond_scan
        rest = rest_on_curves(points, _line(), -9.0)
        assert rest.ua == pytest.approx(_rest_ua(-9.0), abs=TIGHT)
        assert rest.beyond_scan
        assert rest.outside_v == pytest.approx(
            _rest_ua(BIAS) - CUT_OF_THE_BIAS_CURVE_V, abs=TIGHT)

    def test_the_signal_line_runs_through_it(self) -> None:
        """Only the bias curve is cut: the other curves are crossed by
        the AC line through the rest point, none by the line of a plain
        resistor through the supply voltage."""
        points = _scan(cut={BIAS: CUT_OF_THE_BIAS_CURVE_V})
        ua_q = _rest_ua(BIAS)
        ia_q = (UB - ua_q) / RA_DC
        found = find_intersections(points, _line(), ug1_bias=BIAS)
        assert len(found) >= 3
        for p in found:
            assert p["ia"] == pytest.approx(
                ia_q - (p["ua"] - ua_q) / RA_AC, abs=TIGHT)


class TestThePanel:

    def test_names_the_reading(self) -> None:
        source, result = _source(_scan(pa_limit_w=PA_LIMIT_W))
        said = [w for w in source.warnings
                if w["code"] == WARN_REST_BEYOND_SCAN]
        ua = _rest_ua(BIAS)
        assert said == [{"code": WARN_REST_BEYOND_SCAN, "ua": f"{ua:.0f}",
                         "volts": f"{ua - CUT_OF_THE_BIAS_CURVE_V:.0f}"}]
        # the cross on the plot stands on the DC line
        view = result.working_line
        assert view.q_ua == pytest.approx(ua, abs=TIGHT)
        assert view.q_ia == pytest.approx((UB - ua) / RA_DC, abs=TIGHT)

    def test_names_one_within_a_step_of_the_scan_too(self) -> None:
        """The bias curve ends at 140 V, its next reading would stand at
        145: the tube rests at 143.6 V."""
        source, _ = _source(_scan(cut={BIAS: 140.0}))
        assert [w["volts"] for w in source.warnings
                if w["code"] == WARN_REST_BEYOND_SCAN] == ["4"]

    def test_is_silent_inside_the_scan(self) -> None:
        source, _ = _source(_scan())
        assert WARN_REST_BEYOND_SCAN not in [w["code"]
                                             for w in source.warnings]
        assert source.dist is not None

    def test_a_model_reads_its_own_rest_point(self) -> None:
        model = load_model("6N6P")
        source, _ = _source(_scan(pa_limit_w=PA_LIMIT_W),
                            source=MODEL_TYPE_KOREN,
                            series_models={1: model})
        assert WARN_REST_BEYOND_SCAN not in [w["code"]
                                             for w in source.warnings]

    def test_the_engine_passes_the_screen_level(self, monkeypatch) -> None:
        """The rest point is read off the curves of the screen level the
        stage is analysed at, as its crossings are."""
        import lm19.amp_engine as engine_module
        asked: List[Dict] = []
        real = engine_module.rest_on_curves

        def spy(points, line, bias, ug2_filter=None, *rest):
            asked.append({"line": line, "bias": bias,
                          "ug2_filter": ug2_filter})
            return real(points, line, bias, ug2_filter, *rest)

        monkeypatch.setattr(engine_module, "rest_on_curves", spy)
        screens = [dict(p, ug2=250.0) for p in _scan()] + [
            dict(p, ug2=200.0, ia=p["ia"] * 0.5) for p in _scan()]
        engine = AmplifierEngine()
        engine.set_data(screens, is_triode=False)
        engine.analyze(AmpParams(
            circuit=CIRCUIT_SE_XFMR, ub=UB, ra=RA_AC, ra_dc=RA_DC,
            ug1_bias=BIAS, ug2_filter=250.0, hd_method=HD_METHOD_5POINT,
            series_id=0, sources=[SOURCE_MEASUREMENTS], pa_max=100.0,
            amp_steps=2, ra_steps=2))
        assert asked and all(a["ug2_filter"] == 250.0 for a in asked)
        assert all(a["bias"] == BIAS for a in asked)
        assert all(isinstance(a["line"], TransformerLoadLine) for a in asked)


class TestTheCaseOfTheFinding:
    """6N6P scanned to its dissipation limit, a winding of 0.2 kOhm at
    180 V, 4 kOhm reflected, bias -4 V: the -4 V curve ends at 165 V."""

    PA_LIMIT_W = 5.6
    UB = 180.0
    RA_DC = 0.2
    RA_AC = 4.0
    BIAS = -4.0

    @pytest.fixture(scope="class")
    def tube(self):
        model = load_model("6N6P")
        points = []
        for k in range(11):
            level = -10.0 + k
            for ua in range(0, 301, 5):
                ia = model.ia(float(ua), level, 0.0)
                if ua * ia / 1000.0 > self.PA_LIMIT_W:
                    break
                points.append({"ua": float(ua), "ug1": level, "ia": ia,
                               "series_id": 0})
        return model, points

    def test_the_rest_point_is_that_of_the_tube(self, tube) -> None:
        model, points = tube
        line = TransformerLoadLine(ub=self.UB, ra_dc=self.RA_DC,
                                   ra_ac=self.RA_AC)
        rest = rest_on_curves(points, line, self.BIAS)
        ua_m, ia_m = _find_model_dc_q_point(
            model, self.UB, self.RA_DC, self.BIAS, 0.0)
        assert rest.ua == pytest.approx(ua_m, abs=1.0)
        # the end slope of a curve that still bends: within 2 %
        assert rest.ia == pytest.approx(ia_m, rel=0.02)
        assert rest.beyond_scan

    def test_no_figures_of_another_stage(self, tube) -> None:
        """The signal line through the true rest point leaves the
        measured region: no figures, and the reason why — not those of
        the line through the supply voltage, which is another stage."""
        _, points = tube
        source, _ = _source(points, ub=self.UB, ra=self.RA_AC,
                            ra_dc=self.RA_DC, ug1_bias=self.BIAS)
        assert source.dist is None
        assert source.dist_error == DIST_ERR_ANODE_BEYOND_SCAN
        assert WARN_REST_BEYOND_SCAN in [w["code"] for w in source.warnings]


class TestTheContinuation:

    def test_it_follows_the_slope_of_the_end(self) -> None:
        """Supply above the scan of the bias curve, winding of no
        resistance: the current at the supply voltage, not that of the
        last reading."""
        points = _scan(cut={BIAS: CUT_OF_THE_BIAS_CURVE_V})
        rest = _dc_rest_on_level(CurvesOfATube(points), BIAS, UB, 0.0)
        assert rest.ua == UB
        assert rest.ia == pytest.approx(_ia(BIAS, UB), abs=TIGHT)
        assert rest.beyond_scan

    def test_no_farther_than_the_curve_was_scanned(self) -> None:
        """A curve read from 100 to 120 V is continued 20 V along its
        slope; past that its current is held."""
        points = _scan(levels=[BIAS], grid=[100.0, 105.0, 110.0, 115.0,
                                            120.0])
        held = _ia(BIAS, 120.0) + 20.0 / RI_KOHM
        rest = _dc_rest_on_level(CurvesOfATube(points), BIAS, 200.0, 1.0)
        assert rest.ia == pytest.approx(held, abs=TIGHT)
        assert rest.ua == pytest.approx(200.0 - held, abs=TIGHT)

    def test_below_the_scan_along_the_slope_of_its_start(self) -> None:
        """A scan that begins above the rest point is left as well."""
        points = _scan(levels=[BIAS],
                       grid=[120.0, 122.0, 130.0, 140.0, 150.0, 160.0])
        # S*BIAS + ua/ri = (140 - ua)/2
        ua = (140.0 / 2.0 - S_MA_V * BIAS) / (1.0 / RI_KOHM + 0.5)
        rest = _dc_rest_on_level(CurvesOfATube(points), BIAS, 140.0, 2.0)
        assert rest.ua == pytest.approx(ua, abs=TIGHT)
        assert rest.ia == pytest.approx((140.0 - ua) / 2.0, abs=TIGHT)
        assert rest.outside_v == pytest.approx(120.0 - ua, abs=TIGHT)
        assert rest.beyond_scan

    def test_no_rest_point_below_zero_volts(self) -> None:
        """A short hot curve held below its reach still carries current
        at zero volts; a line that meets it only below zero gives no
        rest point, not a negative anode voltage."""
        points = _scan(levels=[-2.0], grid=[100.0, 105.0, 110.0])
        assert _dc_rest_on_level(CurvesOfATube(points), -2.0, 1.0, 0.1) is None

    @pytest.mark.parametrize("outside, said", [
        (0.0, False), (2.0, False), (2.001, True), (UA_STEP_V, True)])
    def test_two_volts_out_is_still_the_last_reading(
            self, outside: float, said: bool) -> None:
        """A scan set to end at the supply reads a volt beside it. A whole
        step of a coarse scan is no reading: a steep triode read every 40 V
        came out at half its current there."""
        assert RestOnCurves(140.0, 30.0, outside).beyond_scan is said

    @pytest.mark.parametrize("of_a_triode", [False, True])
    def test_one_curve_reads_as_the_surface_reads_it(self, of_a_triode: bool) -> None:
        """The single-ended rest point and the pair's surfaces continue
        a curve by one rule."""
        points = _scan(pa_limit_w=PA_LIMIT_W)
        curves = []
        for level in LEVELS:
            mine = [p for p in points if p["ug1"] == level]
            curves.append((level, np.array([p["ua"] for p in mine]),
                           np.array([p["ia"] for p in mine])))
        surface = MeasuredSurface.from_curves(curves, of_a_triode=of_a_triode)
        probe = np.array([-20.0, 0.0, 37.5, 100.0, 133.0, 160.0, 400.0,
                          1000.0])
        for index, (_, curve) in enumerate(MeasuredCurve.family(curves, of_a_triode)):
            expected = surface.current_on_level(
                probe, np.full(probe.shape, index))
            got = [curve.current(float(u)) for u in probe]
            assert got == pytest.approx(expected, abs=TIGHT)
            assert [curve.outside_scan(float(u)) for u in probe] == \
                pytest.approx(surface.outside_scan(
                    probe, np.full(probe.shape, index)), abs=TIGHT)


class TestARestPointNoStageCanHave:
    """The crossings of a follower are read on past the last of them: "Q: -40 V
    / 29.0 mA" of an EL84 stood on the line, and 354 V of a supply of 300."""

    @pytest.mark.parametrize("bias, rests_at", [(-8.0, 25.0 + 8.0 / 0.12), (-16.0, None)])
    def test_is_none(self, bias: float, rests_at: Optional[float]) -> None:
        engine = AmplifierEngine()
        engine.set_data(_scan(), series_labels={}, srk=None, is_triode=True, series_models=None)
        view = engine.analyze(AmpParams(circuit=CIRCUIT_CF, ub=UB, cf_rk=10.0, cf_rl=0.0, ug1_bias=bias)).working_line
        # (5 Ug1 + Ua/2 = (150 - Ua)/10)
        assert view.q_ua == (None if rests_at is None else pytest.approx(rests_at, abs=0.1))
        # (the line of a follower is laid through it)
        assert view.error is None and bool(view.polyline) is (rests_at is not None)


class TestTheTwinWithACathodeWinding:
    """A cathode winding puts every curve against the DC line; a scan
    that ends before the line meets any of them used to give no rest
    point at all."""

    FEEDBACK = 0.1

    def test_the_rest_point_is_that_of_the_whole_scan(self) -> None:
        line = _line(self.FEEDBACK)
        cut = _scan(cut={level: CUT_OF_THE_BIAS_CURVE_V
                         for level in LEVELS})
        whole = rest_on_curves(_scan(), line, BIAS)
        rest = rest_on_curves(cut, line, BIAS)
        assert rest is not None
        assert (rest.ua, rest.ia) == pytest.approx((whole.ua, whole.ia),
                                                   abs=TIGHT)
        assert rest.beyond_scan and not whole.beyond_scan

    def test_the_farther_of_the_two_readings_is_said(self) -> None:
        """The bias is read between the crossing of -10 V, inside its
        scan, and that of -8 V, beyond it."""
        line = _line(self.FEEDBACK)
        rest = rest_on_curves(_scan(cut={BIAS: CUT_OF_THE_BIAS_CURVE_V}),
                              line, BIAS)
        whole = rest_on_curves(_scan(), line, BIAS)
        assert (rest.ua, rest.ia) == pytest.approx((whole.ua, whole.ia),
                                                   abs=TIGHT)
        assert rest.beyond_scan
        assert rest.outside_v == pytest.approx(
            _rest_ua(BIAS) - CUT_OF_THE_BIAS_CURVE_V, abs=TIGHT)


class TestTheReadingBetweenCrossings:
    """What a reading at a grid voltage leans on — the two crossings
    around it, or the two nearest beyond either end — is one choice for
    the reading itself and for how far outside the scan it is said to
    be."""

    CROSSINGS = [{"ug1": -10.0, "ua": 250.0, "ia": 10.0},
                 {"ug1": -8.0, "ua": 240.0, "ia": 20.0},
                 {"ug1": -6.0, "ua": 220.0, "ia": 40.0}]

    @pytest.mark.parametrize("target, ua, ia", [
        (-7.0, 230.0, 30.0),      # between -8 and -6
        (-5.0, 210.0, 50.0),      # above: along -8 .. -6
        (-11.0, 255.0, 5.0),      # below: along -10 .. -8
        (-8.0, 240.0, 20.0),      # on a crossing
    ])
    def test_it_reads_off_the_right_two(self, target: float, ua: float,
                                        ia: float) -> None:
        got = interp_intersection(self.CROSSINGS, target)
        assert (got["ua"], got["ia"]) == pytest.approx((ua, ia), abs=TIGHT)


class TestNoRestPointNoFigures:

    def _one_reading_at_the_bias(self) -> List[Dict]:
        points = [p for p in _scan() if p["ug1"] != BIAS]
        return points + [{"ug1": BIAS, "ua": 100.0, "ia": _ia(BIAS, 100.0),
                          "series_id": 0}]

    def test_the_reason_is_named(self) -> None:
        source, _ = _source(self._one_reading_at_the_bias())
        assert source.dist is None
        assert source.dist_error == DIST_ERR_NO_REST_POINT

    def test_nothing_is_crossed(self) -> None:
        assert find_intersections(self._one_reading_at_the_bias(), _line(),
                                  ug1_bias=BIAS) == []

    def test_the_panel_says_it(self) -> None:
        assert dist_error_html(DIST_ERR_NO_REST_POINT) == t(
            f"amp.dist_err_{DIST_ERR_NO_REST_POINT}")
