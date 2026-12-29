"""The working line over data measured on the virtual instrument.

The geometry of the line and of its kinked push-pull branches is pinned
on synthetic curves elsewhere. What a simulated instrument adds is the
closure synthetic pins cannot reach: the working line is a PREDICTION
about hardware -- bias this tube at Ug1, load it with Ra from Ub, and it
will sit at (Ua_q, Ia_q) -- and here that prediction can be commanded
and measured.

So the pins run in that order:

* the drawn line IS the load line of the circuit it claims (every
  vertex satisfies Ia = (Ub - Ua) / Ra, both ends included);
* its crossings sit on the line and at measured grid biases;
* the operating point lies on the measured characteristic, taken
  through the SAME accessor the renderer uses, not a private copy;
* the instrument, commanded to that operating point, measures it;
* the distortion read off a real scan is physically sane, and the two
  data methods agree.
"""
from __future__ import annotations

import time
from typing import Dict, List, Tuple

import pytest


from lm19.amp_engine import AmplifierEngine, AmpParams
from lm19.amplifier.constants import DIST_ERR_UNKNOWN
from lm19.amplifier.distortion import (
    compute_distortion,
    compute_distortion_chebyshev,
)
from tests._sim_rig import open_link, run_and_stamp, scan_settings
from lm19.protocol import decode_snapshot, encode_ug1
from lm19.scan.settings import ScanRange
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import FAST_SETTLE_SCALE, virtual_timebase

pytest.importorskip("PySide6")

# A triode on a resistive load: the textbook case, and no screen to
# hold at a level while the anode sweeps.
TUBE = "6N6P"
TUBE_UH = 6.3
TUBE_IH = 0.76
# The catalogue rating, passed to the scan the way the application
# passes it. Without it the sweep runs the simulated tube up to its
# emission plateau at some 40 W, and a load line drawn across data no
# real tube survives proves nothing.
TUBE_PA_MAX_W = 4.8

UA = ScanRange(start=40.0, stop=280.0, step=20.0)
UG1 = ScanRange(start=-14.0, stop=-2.0, step=2.0)

# Circuit under analysis.
UB = 250.0
RA_K = 5.0
RA_BIG_K = 20.0
BIAS = -6.0
# Wide enough that the window holds more than the three curves the
# 5-point method needs, so both data methods can be compared on it.
HALF_SWING = 4.0

_SETTLE_S = 0.1
_OP_SETTLE_S = 1.0
# The protocol carries whole volts, so a commanded operating point
# lands within half a volt of the predicted one.
_UA_TOL_V = 1.0
_IA_REL_TOL = 0.02
_IA_ABS_TOL_MA = 0.5
_LINE_TOL_MA = 0.05
# Cross-method agreement: the project band for one quantity computed
# two ways.
_METHOD_RATIO = 3.0
_THD_CEILING_PCT = 70.0
# Half the grid step: a point belongs to the curve of the nearest
# commanded bias, and the steps are 2 V apart.
_SAME_CURVE_V = 0.25
# The most negative bias of the grid: the swing window runs off
# the edge of the measured family, so every harmonic method
# legitimately refuses while the geometry stays known.
EDGE_BIAS = -14.0


def _params(ra: float = RA_K, bias: float = BIAS,
            half_swing: float = HALF_SWING) -> AmpParams:
    return AmpParams(ub=UB, ra=ra, ug1_bias=bias, half_swing=half_swing,
                     series_id=0)


def _line_ia(ua: float, ra: float = RA_K) -> float:
    """Ia [mA] on the load line at Ua [V], with Ub [V] and Ra [kOhm]."""
    return (UB - ua) / ra


@pytest.fixture(scope="module")
def rig():
    """Points from a real scan, an engine over them, and the instrument.

    The instrument stays reachable after the scan: the closure pin
    commands the predicted operating point and reads what comes back.
    """
    own = SimulatorSession()
    own.set_noise(False)
    with virtual_timebase(own, settle_scale=FAST_SETTLE_SCALE):
        link = open_link(own, TUBE, "L1", uh=TUBE_UH, ih=TUBE_IH)
        points = run_and_stamp(link, scan_settings(
            ua=UA, ug1=UG1, is_triode=True, settle_s=_SETTLE_S,
            uh=TUBE_UH, ih=TUBE_IH, pa_max_w=TUBE_PA_MAX_W,
        ))
        assert points, "the scan collected nothing"

        engine = AmplifierEngine()
        engine.set_data(points, series_labels={}, srk=None, is_triode=True)

        def measure(ua: float, ug1: float) -> Dict:
            """Command an operating point and read it back."""
            for _ in range(2):
                link.set_param("Ua", int(round(ua)))
            for _ in range(2):
                link.set_param("Ug1", encode_ug1(ug1))
            time.sleep(_OP_SETTLE_S)
            return decode_snapshot(link.get_snapshot())

        yield points, engine, measure


@pytest.fixture(scope="module")
def view(rig):
    _, engine, _ = rig
    return engine.compute_working_line(_params())


def _curve_at(points: List[Dict], ug1: float) -> List[Dict]:
    curve = [p for p in points if abs(p["ug1"] - ug1) < _SAME_CURVE_V]
    return sorted(curve, key=lambda p: p["ua"])


def _q_point(view) -> Tuple[float, float]:
    """The operating point through the accessor the renderer uses."""
    from app.working_line import WorkingLineController

    q = WorkingLineController._q_for_marker(view)
    assert q is not None, "no operating point to draw"
    return q


class TestTheDrawnLineIsTheLoadLine:
    def test_the_scan_produced_a_line(self, view):
        assert view.error is None, view.error
        assert len(view.polyline) >= 2

    def test_every_vertex_satisfies_the_circuit_equation(self, view):
        for ua, ia in view.polyline:
            assert ia == pytest.approx(_line_ia(ua), abs=_LINE_TOL_MA), (ua, ia)

    def test_both_ends_are_where_the_circuit_puts_them(self, view):
        """Ia=0 at Ua=Ub, Ub/Ra at Ua=0: the ends, not only the middle."""
        xs = [ua for ua, _ in view.polyline]
        ys = [ia for _, ia in view.polyline]
        assert max(xs) == pytest.approx(UB, abs=_UA_TOL_V)
        assert min(ys) == pytest.approx(0.0, abs=_LINE_TOL_MA)
        assert max(ys) == pytest.approx(UB / RA_K, abs=_LINE_TOL_MA)

    def test_a_larger_load_tilts_the_line(self, rig):
        _, engine, _ = rig
        big = engine.compute_working_line(_params(ra=RA_BIG_K))
        assert max(ia for _, ia in big.polyline) == pytest.approx(
            UB / RA_BIG_K, abs=_LINE_TOL_MA)


class TestTheCrossings:
    def test_each_crossing_is_on_the_line(self, view):
        assert view.intersections, "the line crosses nothing"
        for isect in view.intersections:
            assert isect["ia"] == pytest.approx(
                _line_ia(isect["ua"]), abs=_LINE_TOL_MA), isect

    def test_each_crossing_is_at_a_measured_bias(self, rig, view):
        points, _, _ = rig
        measured = {round(p["ug1"], 1) for p in points}
        for isect in view.intersections:
            assert round(isect["ug1"], 1) in measured, isect

    def test_the_crossings_march_up_the_line(self, view):
        """Less negative bias -> more current, at a lower anode voltage."""
        ordered = sorted(view.intersections, key=lambda p: p["ug1"])
        ia = [p["ia"] for p in ordered]
        ua = [p["ua"] for p in ordered]
        assert ia == sorted(ia), ia
        assert ua == sorted(ua, reverse=True), ua


class TestTheOperatingPoint:
    def test_it_sits_on_the_line(self, view):
        q_ua, q_ia = _q_point(view)
        assert q_ia == pytest.approx(_line_ia(q_ua), abs=_LINE_TOL_MA)

    def test_it_sits_on_the_measured_characteristic(self, rig, view):
        """Bracketed by the two measured points it falls between.

        A bracket rather than an interpolation: the curve is convex
        here, so a straight line between the neighbours would need a
        tolerance wide enough to hide a wrong point.
        """
        points, _, _ = rig
        q_ua, q_ia = _q_point(view)
        curve = _curve_at(points, BIAS)
        below = [p for p in curve if p["ua"] <= q_ua]
        above = [p for p in curve if p["ua"] >= q_ua]
        assert below and above, (q_ua, [p["ua"] for p in curve])
        assert below[-1]["ia"] <= q_ia <= above[0]["ia"], (
            below[-1]["ia"], q_ia, above[0]["ia"])

    def test_the_instrument_measures_what_the_line_predicted(self, rig):
        """The closure: the drawn point is a claim about hardware. Told a
        bias, the tester holds the grid a few hundredths below it: the stage
        is computed at the voltage it reads."""
        _, engine, measure = rig
        held = measure(UB / 2.0, BIAS)["ug1"]
        assert 0.0 < BIAS - held < _SAME_CURVE_V
        q_ua, q_ia = _q_point(engine.compute_working_line(_params(bias=held)))
        point = measure(q_ua, BIAS)
        assert point["ua"] == pytest.approx(q_ua, abs=_UA_TOL_V)
        assert point["ia"] == pytest.approx(
            q_ia, rel=_IA_REL_TOL, abs=_IA_ABS_TOL_MA), (q_ia, point["ia"])

    def test_a_larger_load_moves_the_operating_point(self, rig):
        """Discriminates a line that ignores Ra: less current, lower Ua."""
        _, engine, _ = rig
        small_ua, small_ia = _q_point(engine.compute_working_line(_params()))
        big_ua, big_ia = _q_point(
            engine.compute_working_line(_params(ra=RA_BIG_K)))
        assert big_ia < small_ia
        assert big_ua < small_ua


class TestTheOperatingPointSurvivesAFailedDistortion:
    """A refused harmonic analysis must not erase the Q cross.

    At the edge of the measured family every method refuses -- there is
    nothing beyond the last curve to swing into -- but the operating
    point itself is plain geometry and is still known. Dropping it
    would leave the plot with a line and no point on it, and the panel
    with an error and no operating conditions.
    """

    @pytest.fixture(scope="class")
    def edge_view(self, rig):
        _, engine, _ = rig
        return engine.compute_working_line(_params(bias=EDGE_BIAS))

    def test_the_distortion_really_did_fail(self, edge_view):
        assert edge_view.hd is None
        assert edge_view.hd_error, "a failure without a reason"

    def test_the_reason_is_named_not_the_catch_all(self, edge_view):
        assert edge_view.hd_error != DIST_ERR_UNKNOWN, edge_view.hd_error

    def test_the_operating_point_is_still_drawn(self, edge_view):
        q_ua, q_ia = _q_point(edge_view)
        assert q_ia == pytest.approx(_line_ia(q_ua), abs=_LINE_TOL_MA)

    def test_it_comes_from_the_geometry(self, edge_view):
        """Discriminates a Q taken only from the harmonic result."""
        geometry = edge_view.swing_geometry or {}
        assert geometry.get("ua_0") is not None, geometry
        q_ua, q_ia = _q_point(edge_view)
        assert q_ua == pytest.approx(geometry["ua_0"])
        assert q_ia == pytest.approx(geometry["ia_0"])


class TestTheDistortionReadFromRealData:
    def test_it_is_physically_sane(self, view):
        hd = view.hd
        assert hd is not None, view.hd_error
        assert 0.0 < hd["thd"] < _THD_CEILING_PCT, hd["thd"]
        assert hd["hd2"] > 0.0, "a triode is asymmetric: HD2 cannot vanish"

    def test_the_two_data_methods_agree(self, view):
        """One quantity, two ways: inside the project band of x3."""
        isects = view.intersections
        five = compute_distortion(isects, ug1_bias=BIAS,
                                  half_swing=HALF_SWING, ub=UB)
        cheb = compute_distortion_chebyshev(isects, ug1_bias=BIAS,
                                            half_swing=HALF_SWING)
        assert five is not None and cheb is not None
        ratio = max(five["thd"], cheb["thd"]) / min(five["thd"], cheb["thd"])
        assert ratio < _METHOD_RATIO, (five["thd"], cheb["thd"])

    def test_the_swing_markers_straddle_the_operating_point(self, view):
        geo = view.swing_geometry or {}
        q_ua, _ = _q_point(view)
        low, high = geo.get("pt_neg"), geo.get("pt_pos")
        assert low and high, geo
        assert high["ua"] < q_ua < low["ua"], (low["ua"], q_ua, high["ua"])
        for pt in (low, high):
            assert pt["ia"] == pytest.approx(
                _line_ia(pt["ua"]), abs=_LINE_TOL_MA), pt
