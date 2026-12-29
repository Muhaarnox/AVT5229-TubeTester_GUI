"""Joint-solve PP trajectory on the working line.

PP + model: line, intersection markers and swing geometry all come
from the joint pair solve REGARDLESS of the HD method; every plot
feeds from existing view fields (polyline/intersections/geometry).
No model / mismatched pair: the same solve on the measured curves — the
path between the measured levels. No solve to take a path from: the
constructed display line. The line says which of the three it is.

The stub model does not depend on Ua (Ia = gm*(Ug1 - cutoff)):
trajectory slopes are analytically exact and discriminate a straight
Zaa/4 line: class A (both conduct) has dUa/dIa = -Zaa/2;
class B (partner cut off): dUa/dIa = -Zaa/4 through (Ua_q, 0), not Q.

Pins:
  1.  Slopes Zaa/2 / Zaa/4, kink at partner cutoff, pure class A
      without a kink, cutoff end ABOVE the supply, exact grid
      ordinates.
  2.  Discriminator: joint trajectory in the view even at
      hd_method=5POINT (data) — not only for dft.
  3.  polyline/intersections/swing_geometry substituted (markers ON
      the trajectory, DIFFERENT from the straight line).
  4-5. The path on the measured curves and the display line;
      controller kink item + info line.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pytest

from lm19.amplifier import interp_intersection, pp_joint_trajectory
from lm19.amplifier.distortion import cut_off_below
from lm19.amplifier.constants import (
    CIRCUIT_PP,
    CIRCUIT_SE_XFMR,
    HD_METHOD_5POINT,
    HD_METHOD_DFT,
)
from lm19.amplifier.loadlines import PushPullLoadLine
from lm19.amp_engine import (
    PP_LINE_CURVES,
    PP_LINE_DISPLAY,
    PP_LINE_MODEL,
    PP_LINE_SOURCES,
    AmplifierEngine,
    AmpParams,
    WorkingLineView,
)
from lm19.constants import TOPOLOGY_PENTODE, TOPOLOGY_TRIODE
from tests._plots import line_renderer, live_line

pytestmark = [pytest.mark.smoke_analysis]

# ── Module local helpers ──

_GM = 2.0        # mA/V
_CUTOFF = -20.0  # V
UB = 250.0
RAA = 8.0        # kΩ → ra_per_tube = 2, Zaa/2 = 4
BIAS = -10.0     # Iq = 20 mA; the partner cuts off at drive +10 V


class _LinearTube:
    """Ia = gm*(Ug1 - cutoff): depends on neither Ua nor Ug2."""

    topology = TOPOLOGY_TRIODE
    model_type = "stub"
    name = "linear stub"

    @staticmethod
    def ia(ua: float, ug1: float, ug2: float = 0.0) -> float:
        return max(0.0, _GM * (ug1 - _CUTOFF))


def _ll() -> PushPullLoadLine:
    return PushPullLoadLine(ub=UB, ra_aa=RAA, ra_dc=0.1)


def _traj(swing: float, n: int = 65):
    return pp_joint_trajectory(_LinearTube(), _ll(), BIAS, swing, 0.0,
                               n_points=n)


def _slope(p0: Dict, p1: Dict) -> float:
    return (p1["ua"] - p0["ua"]) / (p1["ia"] - p0["ia"])


# ======================================================================
# 1. Pure trajectory physics
# ======================================================================


class TestTrajectoryPhysics:

    def test_class_a_slope_is_zaa_over_2(self):
        """Near Q both tubes conduct: slope -Zaa/2 = -4 kOhm — twice
        as steep as the straight display line (-Zaa/4 = -2 kOhm)."""
        pts = _traj(swing=8.0)["points"]
        n = len(pts)
        s = _slope(pts[n // 2 - 2], pts[n // 2 + 2])
        assert s == pytest.approx(-RAA / 2.0, rel=1e-3)

    def test_no_kink_in_pure_class_a(self):
        """Swing 8 < 10 (partner cutoff): pure class A — no kink."""
        assert _traj(swing=8.0)["kink"] is None

    def test_kink_at_partner_cutoff_and_class_b_slope(self):
        """Swing 12 > 10: kink near ug1_a ~ 0 (partner cut off), then
        slope -Zaa/4."""
        out = _traj(swing=12.0)
        kink = out["kink"]
        assert kink is not None
        assert kink["ug1"] == pytest.approx(0.0, abs=0.5)
        pts = out["points"]
        after = [p for p in pts if p["ug1"] > kink["ug1"] + 0.5]
        assert len(after) >= 2
        s = _slope(after[0], after[-1])
        assert s == pytest.approx(-RAA / 4.0, rel=1e-3)

    def test_cutoff_side_anode_flies_above_supply(self):
        """Cutoff end: the partner pulls the anode ABOVE the supply
        via the transformer (a line through Q understates this)."""
        pts = _traj(swing=8.0)["points"]
        assert pts[0]["ug1"] == pytest.approx(BIAS - 8.0)
        assert pts[0]["ua"] > UB  # 248 + 64 = 312 V for the stub

    def test_grid_contains_exact_geometry_ordinates(self):
        """65-point grid: indices 0, n//4, n//2, 3n//4, n-1 are exactly
        drives -s, -s/2, 0, +s/2, +s (geometry with no interpolation)."""
        pts = _traj(swing=8.0)["points"]
        n = len(pts)
        assert pts[n // 4]["ug1"] == pytest.approx(BIAS - 4.0)
        assert pts[n // 2]["ug1"] == pytest.approx(BIAS)
        assert pts[3 * n // 4]["ug1"] == pytest.approx(BIAS + 4.0)
        assert [p["ug1"] for p in pts] == sorted(p["ug1"] for p in pts)

    def test_degenerate_inputs_return_none(self):
        assert _traj(swing=0.01) is None
        bad = PushPullLoadLine(ub=UB, ra_aa=0.0, ra_dc=0.1)
        assert pp_joint_trajectory(_LinearTube(), bad, BIAS, 8.0) is None


class _QuadraticTube:
    """Ia = c*(Ug1 - cutoff)^2, independent of Ua.

    Discriminates the joint solve against the ANALYTIC polyline
    pp_working_line_ia (display path): for a square-law tube the
    class-A trajectory is curved (the analytic draws a straight Zaa/2)
    and the partner cuts off at ia_a = 4*Iq, not the analytic 2*Iq.
    """

    topology = TOPOLOGY_TRIODE
    model_type = "stub_quad"
    name = "quadratic stub"
    C = 0.05

    @classmethod
    def ia(cls, ua: float, ug1: float, ug2: float = 0.0) -> float:
        d = max(0.0, ug1 - _CUTOFF)
        return cls.C * d * d


class _PowerTube(_QuadraticTube):
    """The same law at ten times the current: 50 mA at rest."""

    name = "quadratic stub of a power tube"
    C = 0.5


def _the_partner_goes_at(tube: _QuadraticTube, drives: List[float], kink: float) -> bool:
    """The kink stands at the first of ``drives`` that leaves the partner no more
    than the current at which a tube counts as cut off -- the one threshold the
    class of the stage goes by."""
    before = drives[drives.index(kink) - 1]
    partner, partner_before = (tube.ia(UB, 2.0 * BIAS - ug1) for ug1 in (kink, before))
    return partner <= cut_off_below(tube.ia(UB, BIAS)) < partner_before


class TestJointVsAnalyticKink:
    """Joint must beat the analytic polyline on a nonlinear tube."""

    # Bias -10 for the square-law stub: Iq = 0.05*10^2 = 5 mA;
    # ia_a - ia_b = 0.05*40*d = 2d -> v = 4d -> ua = ua_q - 4d (class A).

    @staticmethod
    def _qtraj(swing: float):
        return pp_joint_trajectory(_QuadraticTube(), _ll(), BIAS, swing)

    def test_class_a_current_differs_from_analytic_line(self):
        """Drive +4 (index 3n//4 at swing 8): joint ia =
        0.05*14^2 = 9.8 mA at ua = ua_q - 16; the analytic Zaa/2 line
        gives Iq + 16/4 = 9.0 mA — class-A curvature is visible."""
        from lm19.amplifier import pp_working_line_ia
        pts = self._qtraj(swing=8.0)["points"]
        n = len(pts)
        ua_q = pts[n // 2]["ua"]
        iq = pts[n // 2]["ia"]
        assert iq == pytest.approx(5.0, rel=1e-2)
        p4 = pts[3 * n // 4]
        analytic = float(pp_working_line_ia(p4["ua"], ua_q, iq, RAA))
        assert p4["ia"] == pytest.approx(9.8, rel=0.02)
        assert p4["ia"] > analytic + 0.5, (
            f"joint {p4['ia']:.2f} vs analytic {analytic:.2f} — "
            "class-A curvature lost")

    def test_kink_at_true_partner_cutoff_not_at_2iq(self):
        """The square-law partner cuts off at drive +10, i.e.
        ia_a = 0.05*20^2 = 20 mA = 4*Iq. The analytic puts the kink at
        2*Iq = 10 mA — joint must find the real one."""
        out = self._qtraj(swing=12.0)
        kink = out["kink"]
        assert kink is not None
        # The square-law partner fades tangentially — detection at the
        # CUTOFF_IA_MA threshold fires slightly before the 4*Iq=20
        # asymptote (about 18 in practice). Discrimination from the
        # analytic kink (2*Iq=10) keeps a wide margin.
        assert 15.0 < kink["ia"] <= 20.5, kink["ia"]
        assert abs(kink["ia"] - 10.0) > 5.0                  # not 2*Iq

    @pytest.mark.parametrize("tube", [_QuadraticTube(), _PowerTube()], ids=lambda tube: tube.name)
    def test_the_kink_is_where_the_class_of_the_stage_changes(self, tube: _QuadraticTube) -> None:
        """At a figure in milliamperes that of a power tube stood a volt further
        than the drive the panel called the end of class A."""
        out = pp_joint_trajectory(tube, _ll(), BIAS, 12.0)
        assert _the_partner_goes_at(tube, [p["ug1"] for p in out["points"]], out["kink"]["ug1"])


# ======================================================================
# 2-4. Engine: variant-3 routing
# ======================================================================


def _grid_points() -> List[Dict]:
    pts = []
    for ug1 in [-2.0, -6.0, -10.0, -14.0, -18.0]:
        for ua in range(50, 425, 25):
            ia = max(0.0, _GM * (ug1 - _CUTOFF))
            pts.append({"ua": float(ua), "ug1": ug1, "ia": ia,
                        "ug2": 0.0, "series_id": 0})
    return pts


def _engine(with_model: bool = True) -> AmplifierEngine:
    eng = AmplifierEngine()
    eng.set_data(_grid_points(), is_triode=True,
                 series_models={0: _LinearTube()} if with_model else None)
    return eng


def _pp_params(**kw) -> AmpParams:
    base = dict(circuit=CIRCUIT_PP, ub=UB, pp_raa=RAA, ug1_bias=BIAS,
                half_swing=8.0, hd_method=HD_METHOD_5POINT, series_id=0)
    base.update(kw)
    return AmpParams(**base)


OFF_LEVEL_BIAS = -11.0   # between the measured levels -10 V and -14 V
# ... where the root of the current is read along a straight line, and that of
# this straight tube bends
READ_BETWEEN_MA = 0.25


def _rest_current(bias: float) -> float:
    return _GM * (bias - _CUTOFF)


class TestTheRestCrossStandsOnTheLine:
    """The rest point of the 2D line belongs to whatever drew the line.
    A bias between two measured levels shows it: read off the nearest
    measured curve, the cross stands 2 mA away from the line and from
    the rest current of the results."""

    def test_a_model_gives_the_rest_point_of_its_pair(self):
        view = _engine().compute_working_line(
            _pp_params(ug1_bias=OFF_LEVEL_BIAS))
        assert view.pp_line_source == PP_LINE_MODEL
        assert view.q_ia == pytest.approx(_rest_current(OFF_LEVEL_BIAS))
        assert abs(view.q_ia - _rest_current(BIAS)) > 1.0
        geo = view.swing_geometry
        assert (view.q_ua, view.q_ia) == pytest.approx(
            (geo["ua_0"], geo["ia_0"]), abs=0.05)

    def test_a_model_gives_the_rest_point_of_its_single_ended_stage(self):
        """The AC line is drawn through the rest point: it has to pass
        through the markers, which the model gave."""
        view = _engine().compute_working_line(AmpParams(
            circuit=CIRCUIT_SE_XFMR, ub=UB, ra=5.0, ra_dc=0.1,
            ug1_bias=OFF_LEVEL_BIAS, half_swing=4.0,
            hd_method=HD_METHOD_5POINT, series_id=0))
        assert view.q_ia == pytest.approx(_rest_current(OFF_LEVEL_BIAS))
        on_markers = interp_intersection(view.intersections, OFF_LEVEL_BIAS)
        assert (view.q_ua, view.q_ia) == pytest.approx(
            (on_markers["ua"], on_markers["ia"]), abs=0.05)
        (ua_0, ia_0), (ua_1, ia_1) = view.polyline[0], view.polyline[-1]
        on_line = ia_0 + (view.q_ua - ua_0) * (ia_1 - ia_0) / (ua_1 - ua_0)
        assert on_line == pytest.approx(view.q_ia, abs=0.05)

    def test_without_a_model_the_measured_curves_give_it(self):
        """Nothing but the curves drew this line: the curve of the
        level next to the bias is its rest point."""
        view = _engine(with_model=False).compute_working_line(AmpParams(
            circuit=CIRCUIT_SE_XFMR, ub=UB, ra=5.0, ra_dc=0.1,
            ug1_bias=BIAS, half_swing=4.0,
            hd_method=HD_METHOD_5POINT, series_id=0))
        assert view.q_ia == pytest.approx(_rest_current(BIAS))
        assert view.q_ua == pytest.approx(UB - 0.1 * view.q_ia)

    def test_a_pair_on_its_curves_rests_where_its_solve_rests_it(self):
        view = _engine(with_model=False).compute_working_line(
            _pp_params(ug1_bias=OFF_LEVEL_BIAS))
        assert view.pp_line_source == PP_LINE_CURVES
        # read between the levels -10 V and -14 V, not off the nearer
        assert view.q_ia == pytest.approx(_rest_current(OFF_LEVEL_BIAS), abs=READ_BETWEEN_MA)
        assert abs(view.q_ia - _rest_current(BIAS)) > 1.0
        assert view.q_ia == pytest.approx(view.hd["iq_per_tube"])
        assert view.q_ua == pytest.approx(UB - 0.1 * view.q_ia, abs=0.01)
        # the drawn path passes through it, and it is not a marker
        assert pytest.approx((view.q_ua, view.q_ia)) in view.polyline
        assert OFF_LEVEL_BIAS not in [p["ug1"] for p in view.intersections]
        geo = view.swing_geometry
        assert (geo["ua_0"], geo["ia_0"]) == pytest.approx(
            (view.q_ua, view.q_ia))

    def test_a_clamped_swing_is_marked_as_it_was_used(self):
        """Asked for 12 V where the measured levels leave 8 V: the
        numbers are those of 8 V, and so are the marks of the swing."""
        view = _engine(with_model=False).compute_working_line(
            _pp_params(half_swing=12.0))
        assert view.hd["manual_swing_clamped"]
        used = view.hd["half_swing"]
        assert used == pytest.approx(8.0)
        geo = view.swing_geometry
        assert geo["pt_pos"]["ug1"] == pytest.approx(BIAS + used)
        assert geo["pt_neg"]["ug1"] == pytest.approx(BIAS - used)
        ends = (view.pp_trajectory[0]["ug1"], view.pp_trajectory[-1]["ug1"])
        assert ends == pytest.approx((BIAS - used, BIAS + used))

    def test_a_swing_the_data_takes_whole_is_marked_as_asked(self):
        view = _engine(with_model=False).compute_working_line(
            _pp_params(half_swing=6.0))
        assert not view.hd.get("manual_swing_clamped")
        assert view.swing_geometry["pt_pos"]["ug1"] == pytest.approx(
            BIAS + 6.0)

    def test_a_bias_on_a_measured_level_adds_no_point(self):
        view = _engine(with_model=False).compute_working_line(_pp_params())
        assert [p["ug1"] for p in view.pp_trajectory] == [
            -18.0, -14.0, -10.0, -6.0, -2.0]
        assert pytest.approx((view.q_ua, view.q_ia)) in view.polyline


class TestEngineVariant3:

    def test_joint_even_for_data_hd_method(self):
        """THE key pin: method is 5-point (data) but a model exists ->
        the trajectory is joint, not display."""
        view = _engine().compute_working_line(_pp_params())
        assert view.pp_trajectory, "joint trajectory lost for 5point"

    def test_polyline_is_the_trajectory(self):
        """The straight line is REPLACED by the trajectory (a mutant
        keeping the 2-vertex line fails here)."""
        view = _engine().compute_working_line(_pp_params())
        assert len(view.polyline) == len(view.pp_trajectory)
        assert view.polyline == [(p["ua"], p["ia"])
                                 for p in view.pp_trajectory]

    def test_intersections_on_trajectory_not_on_straight_line(self):
        """Markers moved onto the trajectory: in class A their Ua
        differs from the straight Zaa/4 line through Q."""
        view = _engine().compute_working_line(_pp_params())
        isects = view.intersections
        assert isects, "no joint intersections"
        # Markers only inside the swing
        for p in isects:
            assert BIAS - 8.0 <= p["ug1"] <= BIAS + 8.0
        # Point at ug1=-6 (drive +4, class A): joint ua = ua_q -
        # Zaa/2*dIa = 248 - 4*8 = 216; a straight line gives 248 - 16 = 232.
        p6 = next(p for p in isects if abs(p["ug1"] + 6.0) < 0.1)
        assert p6["ua"] == pytest.approx(216.0, abs=2.0)
        assert abs(p6["ua"] - 232.0) > 5.0  # not the display value

    def test_swing_geometry_from_trajectory(self):
        view = _engine().compute_working_line(_pp_params())
        geo = view.swing_geometry
        assert geo["pt_pos"]["ug1"] == pytest.approx(BIAS + 8.0)
        assert geo["pt_neg"]["ug1"] == pytest.approx(BIAS - 8.0)
        # EXACT joint value: ua_q + Zaa/2*dIa = 248 + 4*16 = 312.
        # Display interpolation along Zaa/4 would give 280 — '> UB'
        # does not discriminate; the exact value does.
        assert geo["pt_neg"]["ua"] == pytest.approx(312.0, abs=2.0)
        assert geo["pt_pos"]["ua"] == pytest.approx(184.0, abs=2.0)
        assert geo["pt_low_half"]["ug1"] == pytest.approx(BIAS - 4.0)

    def test_the_line_of_a_model_says_so(self):
        view = _engine().compute_working_line(_pp_params())
        assert view.pp_line_source == PP_LINE_MODEL

    def test_no_model_takes_the_path_of_the_curves(self):
        """The pair solved on its measured curves: the same closed
        forms as the model path, read at the measured levels."""
        view = _engine(with_model=False).compute_working_line(_pp_params())
        assert view.pp_line_source == PP_LINE_CURVES
        assert view.pp_kink is None             # pure class A at 8 V
        # the measured levels inside the swing, and nothing else
        assert [p["ug1"] for p in view.intersections] == [
            -18.0, -14.0, -10.0, -6.0, -2.0]
        assert view.polyline == [(p["ua"], p["ia"])
                                 for p in view.pp_trajectory]
        # class A: ua = ua_q - Zaa/2 * dIa = 248 - 4*8 at drive +4; the
        # straight Zaa/4 line through Q would give 248 - 2*8
        p6 = next(p for p in view.intersections if p["ug1"] == -6.0)
        assert p6["ua"] == pytest.approx(216.0, abs=0.5)
        assert p6["ia"] == pytest.approx(28.0, abs=1e-6)
        geo = view.swing_geometry
        assert geo["pt_neg"]["ua"] == pytest.approx(312.0, abs=0.5)
        assert geo["pt_pos"]["ua"] == pytest.approx(184.0, abs=0.5)
        assert geo["pt_low_half"]["ug1"] == pytest.approx(BIAS - 4.0)
        assert geo["ua_0"] == pytest.approx(248.0, abs=0.5)

    def test_the_path_ends_where_the_swing_does(self):
        """A swing that ends between two measured levels: the path is
        read there, the markers stay on the levels."""
        view = _engine(with_model=False).compute_working_line(
            _pp_params(half_swing=6.0))
        assert [p["ug1"] for p in view.intersections] == [-14.0, -10.0, -6.0]
        ends = (view.pp_trajectory[0], view.pp_trajectory[-1])
        assert [p["ug1"] for p in ends] == pytest.approx([-16.0, -4.0])
        # ua = 248 -/+ 4 kOhm * 12 mA
        assert [p["ua"] for p in ends] == pytest.approx(
            [296.0, 200.0], abs=0.5)
        assert len(view.pp_trajectory) == 5
        # what is drawn is that path, not the tube at every level
        assert view.polyline == [(p["ua"], p["ia"])
                                 for p in view.pp_trajectory]
        assert max(ua for ua, _ia in view.polyline) < 300.0

    def test_the_level_at_the_end_of_the_swing_is_on_it(self):
        """Driven to the level "-14", which the tester has read at -14.04 V: the
        line ended a level before the swing it is drawn for."""
        engine = AmplifierEngine()
        engine.set_data([dict(p, ug1=p["ug1"] - 0.04) for p in _grid_points()], is_triode=True)
        view = engine.compute_working_line(_pp_params(half_swing=4.0))
        assert view.pp_line_source == PP_LINE_CURVES
        assert [p["ug1"] for p in view.intersections] == pytest.approx([-14.04, -10.04, -6.04])

    def test_the_swing_marks_stand_on_the_path_of_the_curves(self):
        """Square-law tube, no model: the half primary carries v = 4 V
        per volt of drive, so at the bottom of an 8 V swing the anode
        stands 32 V above rest and at its half 16 V. The crossings of
        the curves with the constructed line stay lower there (19 V and
        13 V): on a linear tube the two coincide and tell nothing."""
        pts = []
        for ug1 in [-2.0, -6.0, -10.0, -14.0, -18.0]:
            for ua in range(50, 425, 25):
                pts.append({"ua": float(ua), "ug1": ug1,
                            "ia": _QuadraticTube.ia(ua, ug1),
                            "ug2": 0.0, "series_id": 0})
        eng = AmplifierEngine()
        eng.set_data(pts, is_triode=True)
        view = eng.compute_working_line(_pp_params())
        assert view.pp_line_source == PP_LINE_CURVES
        geo = view.swing_geometry
        rest = geo["ua_0"]
        assert geo["pt_neg"]["ug1"] == pytest.approx(BIAS - 8.0)
        assert geo["pt_neg"]["ua"] == pytest.approx(rest + 32.0, abs=1.0)
        assert geo["pt_low_half"]["ua"] == pytest.approx(rest + 16.0, abs=1.0)
        assert geo["pt_pos"]["ua"] == pytest.approx(rest - 32.0, abs=1.0)
        marker = next(p for p in view.intersections if p["ug1"] == -18.0)
        assert marker["ua"] == pytest.approx(rest + 32.0, abs=1.0)

    def test_the_curves_find_the_partner_cut_off(self):
        """Driven past the cut-off of the partner (drive +10 V): the
        first measured level beyond it carries the kink, and the tube
        works on a quarter of the load from there on."""
        points = []
        for ug1 in [float(g) for g in range(-24, 5, 2)]:
            for ua in range(50, 425, 25):
                points.append({"ua": float(ua), "ug1": ug1,
                               "ia": max(0.0, _GM * (ug1 - _CUTOFF)),
                               "ug2": 0.0, "series_id": 0})
        eng = AmplifierEngine()
        eng.set_data(points, is_triode=True)
        view = eng.compute_working_line(_pp_params(half_swing=14.0))
        assert view.pp_line_source == PP_LINE_CURVES
        assert view.pp_kink is not None
        assert view.pp_kink["ug1"] == pytest.approx(0.0)
        beyond = [p for p in view.pp_trajectory if p["ug1"] >= 0.0]
        assert len(beyond) >= 2
        assert _slope(beyond[0], beyond[-1]) == pytest.approx(
            -RAA / 4.0, rel=1e-3)

    @pytest.mark.parametrize("tube", [_QuadraticTube(), _PowerTube()], ids=lambda tube: tube.name)
    def test_the_curves_find_it_by_the_same_threshold(self, tube: _QuadraticTube) -> None:
        levels = [step / 2.0 for step in range(-48, 9)]
        eng = AmplifierEngine()
        eng.set_data([{"ua": float(ua), "ug1": ug1, "ia": tube.ia(ua, ug1), "ug2": 0.0, "series_id": 0}
                      for ug1 in levels for ua in range(50, 425, 25)], is_triode=True)
        view = eng.compute_working_line(_pp_params(half_swing=12.0))
        assert view.pp_line_source == PP_LINE_CURVES
        assert _the_partner_goes_at(tube, levels, view.pp_kink["ug1"])

    def test_a_mismatched_pair_takes_the_path_of_its_curves(self):
        """The model path solves a MATCHED pair; two different tubes
        are solved on their own curves."""
        pts = _grid_points() + [
            {**p, "series_id": 2, "ia": p["ia"] * 0.5}
            for p in _grid_points()]
        eng = AmplifierEngine()
        eng.set_data(pts, is_triode=True,
                     series_models={0: _LinearTube()})
        view = eng.compute_working_line(
            _pp_params(pp_matched=False, pp_tube_b_sid=2))
        assert view.pp_line_source == PP_LINE_CURVES
        p6 = next(p for p in view.intersections if p["ug1"] == -6.0)
        # tube A carries 28 mA, tube B — at the mirror level, with half
        # the slope — 6 mA; a quarter of the load takes what their
        # difference is over that at rest, 20 mA less 10. Both rest 0.1 kOhm
        # of winding below the supply, each by its own current.
        rest_a = UB - 0.1 * 20.0
        assert p6["ia"] == pytest.approx(28.0, abs=1e-6)
        assert p6["ua"] == pytest.approx(
            rest_a - (RAA / 4.0) * ((28.0 - 6.0) - (20.0 - 10.0)), abs=0.5)

    def test_without_a_solve_the_line_is_the_constructed_one(self):
        """A single measured level leaves nothing to solve a pair on."""
        eng = AmplifierEngine()
        eng.set_data([p for p in _grid_points() if p["ug1"] == BIAS],
                     is_triode=True)
        view = eng.compute_working_line(_pp_params())
        assert view.pp_line_source == PP_LINE_DISPLAY
        assert view.pp_trajectory == [] and view.pp_kink is None
        assert len(view.polyline) <= 3

    def test_kink_flows_into_view(self):
        """A method that takes the 12 V whole (the model does; five
        ordinates off the curves stop at the 8 V the levels leave)."""
        view = _engine().compute_working_line(
            _pp_params(half_swing=12.0, hd_method=HD_METHOD_DFT))
        assert not view.hd.get("manual_swing_clamped")
        assert view.pp_kink is not None
        assert view.pp_kink["ug1"] == pytest.approx(0.0, abs=0.5)

    def test_intersections_joint_vs_analytic_on_nonlinear_tube(self):
        """Square-law tube: the joint marker at ug1=-6 (drive +4) sits
        at ua_q-16 (v = 4*drive); the analytic polyline would put the
        intersection at ua_q-19.2 (ia 9.8 = 5 + delta/4). On a linear
        stub both paths coincide — only a nonlinear one discriminates
        the "markers not moved" mutation."""
        pts = []
        for ug1 in [-2.0, -6.0, -10.0, -14.0, -18.0]:
            for ua in range(50, 425, 25):
                pts.append({"ua": float(ua), "ug1": ug1,
                            "ia": _QuadraticTube.ia(ua, ug1),
                            "ug2": 0.0, "series_id": 0})
        eng = AmplifierEngine()
        eng.set_data(pts, is_triode=True,
                     series_models={0: _QuadraticTube()})
        view = eng.compute_working_line(_pp_params())
        ua_q = view.swing_geometry["ua_0"]
        p6 = next(p for p in view.intersections
                  if abs(p["ug1"] + 6.0) < 0.1)
        assert p6["ua"] == pytest.approx(ua_q - 16.0, abs=1.0)   # joint
        assert abs(p6["ua"] - (ua_q - 19.2)) > 1.5               # not analytic

    def test_analyze_path_also_joint(self):
        """Call-site twin: full analyze() builds the view through the
        same internals."""
        result = _engine().analyze(_pp_params())
        assert result.working_line is not None
        assert result.working_line.pp_trajectory


class _Ug2SensitiveTube:
    """Pentode stub with Ug2-dependent Ia: Ia = 2*(Ug1+20) + 0.05*Ug2.

    Linear/square-law stubs ignore Ug2 — the UL wrapper is INVISIBLE
    on them and the mutation "joint gets the raw model instead of the
    wrapped one" would pass every other pin."""

    topology = TOPOLOGY_PENTODE
    model_type = "stub_p"
    name = "ug2 stub"

    @staticmethod
    def ia(ua: float, ug1: float, ug2: float = 0.0) -> float:
        return max(0.0, 2.0 * (ug1 + 20.0) + 0.05 * ug2)

    @staticmethod
    def ig2(ua: float, ug1: float, ug2: float = 0.0) -> float:
        # a tapped screen sends its current through the winding, so the
        # stage model asks for it; this stub draws none
        return 0.0


class TestUlJointInteraction:
    """UL tap>0: the joint trajectory must be computed with the WRAPPED
    model (Ug2_eff = Ug2_nom*(1-tap) + Ua*tap), and the UL family must
    coexist with the joint substitution."""

    def _view(self, ul_tap):
        pts = []
        for ug1 in [-2.0, -6.0, -10.0, -14.0, -18.0]:
            for ua in range(50, 425, 25):
                pts.append({"ua": float(ua), "ug1": ug1,
                            "ia": _Ug2SensitiveTube.ia(ua, ug1, 250.0),
                            "ug2": 250.0, "series_id": 0})
        eng = AmplifierEngine()
        eng.set_data(pts, is_triode=False,
                     series_models={0: _Ug2SensitiveTube()})
        return eng.compute_working_line(_pp_params(
            ug2_filter=250.0, ul_tap=ul_tap))

    def test_trajectory_sees_ul_wrapper(self):
        """tap=0.4 vs tap=None: Ug2_eff depends on Ua, so trajectory
        currents differ. The "raw model in joint" mutant yields
        identical trajectories."""
        base = self._view(None).pp_trajectory
        ul = self._view(0.4).pp_trajectory
        assert base and ul
        d_ia = max(abs(a["ia"] - b["ia"]) for a, b in zip(base, ul))
        assert d_ia > 0.5, "UL wrapper did not reach the joint trajectory"

    def test_ul_family_coexists_with_joint(self):
        view = self._view(0.4)
        assert view.pp_trajectory, "joint lost with UL"
        assert view.model_family, "UL family lost with joint"
        # The family sits on the joint markers' Ug1 grid (one source).
        fam_ug1 = {g for g, _, _ in view.model_family}
        isect_ug1 = {round(p["ug1"], 2) for p in view.intersections}
        assert fam_ug1 == isect_ug1


# ======================================================================
# 5. Controller: kink item + line-source note
# ======================================================================


@pytest.mark.usefixtures("qapp")
class TestControllerJoint:

    @staticmethod
    def _joint_view(kink: bool = True) -> WorkingLineView:
        pts = _traj(swing=12.0 if kink else 8.0)["points"]
        view = WorkingLineView(
            circuit=CIRCUIT_PP,
            polyline=[(p["ua"], p["ia"]) for p in pts],
            intersections=[pts[len(pts) // 2]],
            pp_trajectory=pts,
        )
        if kink:
            view.pp_kink = _traj(swing=12.0)["kink"]
        return view

    def test_kink_item_set_and_cleared(self):
        r = line_renderer()
        wl = live_line(r)
        wl._visible = True
        wl._render_view(self._joint_view(kink=True))
        xs, _ = wl._kink_item.getData()
        assert xs is not None and len(xs) == 1
        wl._render_view(self._joint_view(kink=False))
        xs, _ = wl._kink_item.getData()
        assert xs is None or len(xs) == 0

    def test_info_line_labels_line_source(self):
        from app.working_line import PP_LINE_KEYS
        from i18n_setup import t

        r = line_renderer()
        wl = live_line(r)
        assert set(PP_LINE_KEYS) == PP_LINE_SOURCES
        labels = {}
        for source in sorted(PP_LINE_SOURCES):
            view = self._joint_view()
            view.pp_line_source = source
            text = wl._info_text(view)
            labels[source] = t(PP_LINE_KEYS[source])
            assert labels[source] in text
            for other in PP_LINE_SOURCES - {source}:
                assert t(PP_LINE_KEYS[other]) not in text
        assert len(set(labels.values())) == len(PP_LINE_SOURCES)
        # a view nobody solved a pair for is the constructed line
        assert labels[PP_LINE_DISPLAY] in wl._info_text(
            WorkingLineView(circuit=CIRCUIT_PP))

    def test_every_language_names_every_line_source(self):
        import json

        from app.working_line import PP_LINE_KEYS

        folder = Path(__file__).resolve().parents[1] / "locales"
        files = sorted(folder.glob("*.json"))
        assert len(files) >= 2
        for file in files:
            plot = json.loads(file.read_text(encoding="utf-8"))["plot"]
            texts = [plot[key.split(".", 1)[1]]
                     for key in PP_LINE_KEYS.values()]
            assert all(texts) and len(set(texts)) == len(texts), file.name

    def test_bent_polyline_reaches_controller_line_item(self):
        """The 65-vertex trajectory is drawn by the existing line item
        (architectural invariant: the controller needs no new code)."""
        r = line_renderer()
        wl = live_line(r)
        wl._visible = True
        wl._render_view(self._joint_view())
        xs, _ = wl._line_item.getData()
        assert len(xs) == 65
