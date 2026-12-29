"""The se_xfmr stage from measurements: its load line goes through the
operating point of the model.

A transformer-coupled SE stage sits at Ua ≈ Ub (near-zero DC winding drop)
and swings the anode ABOVE the supply on the AC line through the Q-point —
where a scan has often ended. A straight line from Ub puts the operating point
far below the supply. With a fitted model the optimizer builds intersections
from the model (past the measured Ua too); without one it reads the stage off
the measured curves as the panel does, as far as they go, and says so
(``warning=OPT_WARN_SE_XFMR_NO_MODEL``).
"""

from __future__ import annotations

from typing import Dict, List, Set, Tuple

import pytest

from lm19.amp_engine import AmplifierEngine, AmpParams
from lm19.optimizer import OptimizerConstraints, OptPoint, optimize_measurements, refine_optimum
from lm19.tube_sim import ScanGrid, load_model, quick_pentode, quick_triode
from lm19.amplifier.constants import (
    CIRCUIT_CF,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_DFT,
    KEY_SWING_REACH,
    OPT_TARGET_MAX_POUT,
)
from lm19.constants import SOURCE_MEASUREMENTS
from lm19.optimizer import (
    OPT_ERROR_CODES,
    OPT_WARN_DFT_NO_MODEL_FALLBACK,
    OPT_WARN_SE_XFMR_NO_MODEL,
)

# ── module local constants ──
# The DC winding drop is Iq*ra_dc ≈ 50 mA * 0.1 kΩ = 5 V → the Q-point of a
# transformer stage must sit within a few percent of the supply. A straight
# line from Ub intersects the bias curve FAR below Ub (typically 40-70% of
# it), so this bound cleanly separates the two.
_Q_POINT_MIN_FRACTION_OF_UB = 0.9
_MAX_SANE_THD_PCT = 70.0
# A rest point read between two grid levels, 1.5 V apart: off by up to
# 1.6 V of the anode. On the crossings of the next bias it is 30 V off.
_REST_TOL_V = 3.0


def _xfmr_constraints(**over) -> OptimizerConstraints:
    base = dict(
        circuit=CIRCUIT_SE_XFMR, ra_dc=0.1,
        ug1_range=(-10.0, -4.0), ra_range=(2.0, 8.0),
        ug1_steps=6, ra_steps=6, pa_max_w=12.0,
    )
    base.update(over)
    return OptimizerConstraints(**base)


class TestXfmrModelIsects:
    """With a fitted model the Q-point lands at Ua ≈ Ub."""

    def test_pentode_q_point_at_supply(self) -> None:
        model, pts = quick_pentode("EL84")
        c = _xfmr_constraints()
        r = optimize_measurements(pts, ub=300.0, constraints=c,
                                  ug2_filter=250.0, model=model)
        assert r.error is None
        assert r.best is not None
        # Transformer stage: Ua_q ≈ Ub. The line of a resistor puts it far
        # below — this is the discriminating assertion.
        assert r.best.ua_0 >= 300.0 * _Q_POINT_MIN_FRACTION_OF_UB
        assert r.best.thd < _MAX_SANE_THD_PCT
        assert r.best.pout_mw > 0
        assert r.warning is None            # model present → no warning

    def test_triode_q_point_at_supply(self) -> None:
        model, pts = quick_triode("12AU7")
        c = _xfmr_constraints(
            ra_dc=0.05, ug1_range=(-15.0, -3.0), ra_range=(5.0, 30.0),
            ug1_steps=8, ra_steps=8, pa_max_w=2.75,
        )
        r = optimize_measurements(pts, ub=250.0, constraints=c, model=model)
        assert r.error is None
        assert r.best is not None
        assert r.best.ua_0 >= 250.0 * _Q_POINT_MIN_FRACTION_OF_UB
        assert r.best.thd < _MAX_SANE_THD_PCT

    def test_pentode_grid_not_starved(self) -> None:
        """The historical regression: correct AC line + data-only
        intersections → too few isects → no_valid_points on pentodes.
        The model path must not starve the grid."""
        model, pts = quick_pentode("EL84")
        c = _xfmr_constraints()
        r = optimize_measurements(pts, ub=300.0, constraints=c,
                                  ug2_filter=250.0, model=model)
        valid = [p for p in r.grid_points if p.valid]
        # A healthy sweep yields many feasible points, not a handful.
        assert len(valid) > 10

    def test_swing_phase_uses_per_ug1_cache(self) -> None:
        """Phase-2 swing sweep must find isects under the ug1-keyed cache
        (a stale (ub,ug2,ra)-only lookup would silently return None for
        every top point → zero swing variants), and those of its own bias:
        off the crossings of another one the anode would not be seen to
        rest at the supply less the drop in the winding."""
        model, pts = quick_pentode("EL84")
        # Chebyshev reads the rest point off the crossings themselves
        c = _xfmr_constraints(swing_steps=3, hd_method=HD_METHOD_CHEBYSHEV)
        r = optimize_measurements(pts, ub=300.0, constraints=c,
                                  ug2_filter=250.0, model=model)
        assert r.best is not None
        swings: Dict[Tuple[float, float], Set[float]] = {}
        for p in r.grid_points:
            swings.setdefault((p.ug1, p.ra), set()).add(round(p.half_swing, 6))
            assert p.ua_0 == pytest.approx(
                300.0 - p.ia_0 * c.ra_dc, abs=_REST_TOL_V), (p.ug1, p.ra)
        swept = {ug1 for (ug1, _), found in swings.items() if len(found) > 1}
        assert len(swept) > 1, (
            f"swings swept at the biases {swept} — cache key broken")


class TestXfmrUaRangeExtension:
    """Pin for XFMR_UA_MAX_FACTOR: nothing else notices 1.2 in the
    place of 2.0. The transformer AC line
    swings the anode above Ub — the intersection family MUST contain
    points there, or the negative-bias curves silently vanish."""

    def test_model_ua_max_doubles_for_xfmr(self) -> None:
        from lm19.constants import MODEL_UA_MAX_DEFAULT_V
        from lm19.optimizer_point import (
            UA_MAX_FACTOR,
            XFMR_UA_MAX_FACTOR,
            _model_ua_max,
        )
        assert XFMR_UA_MAX_FACTOR == pytest.approx(2.0)
        assert _model_ua_max(300.0, CIRCUIT_SE_XFMR) == pytest.approx(600.0)
        assert _model_ua_max(300.0, CIRCUIT_SE) == pytest.approx(
            max(300.0 * UA_MAX_FACTOR, MODEL_UA_MAX_DEFAULT_V))

    def test_isects_reach_beyond_default_ceiling(self) -> None:
        """Discriminating M3 pin: the deep-bias intersections of the AC
        line live ABOVE both 1.2×Ub and the MODEL_UA_MAX_DEFAULT_V=500
        floor. A 2.0→1.2 revert caps the search at 500 V and this fails.
        (Grid-level assertions can't see the revert at Ub=300 — the 500 V
        floor masks it — hence the direct-range pin.)"""
        from lm19.optimizer_point import _model_ua_max
        from lm19.amplifier import (
            TransformerLoadLine,
            find_intersections_model,
        )

        model, _ = quick_pentode("EL84")
        ll = TransformerLoadLine(300.0, ra_dc=0.1, ra_ac=8.0)
        isects = find_intersections_model(
            model, ll, [-12.0, -10.0, -8.0, -6.0, -4.0], ug2=250.0,
            ua_range=(1.0, _model_ua_max(300.0, CIRCUIT_SE_XFMR)),
            ug1_bias=-7.0)
        assert len(isects) >= 4
        # Q ≈ (300, ~48 mA) → the −12 V curve crosses the AC line well
        # past 500 V. Truncated range loses it entirely.
        assert max(p["ua"] for p in isects) > 500.0


class TestXfmrOnTheMeasuredCurves:
    """Without a model the stage is the one the panel reads off the curves."""

    UB, SCREEN = 250.0, 250.0

    @pytest.fixture(scope="class")
    def points(self) -> List[Dict]:
        """An EL84 measured to where the signal takes its anode."""
        return [dict(p, series_id=0) for p in load_model("EL84").generate_scan(
            ScanGrid(ua=(0.0, 600.0, 10.0), ug1=(-16.0, 0.0, 1.0), ug2=(self.SCREEN, self.SCREEN, 1.0)))]

    def _asked(self) -> OptimizerConstraints:
        return _xfmr_constraints(target=OPT_TARGET_MAX_POUT, thd_max_pct=8.0, swing_steps=3,
                                 hd_method=HD_METHOD_CHEBYSHEV, tube_has_screen=True, pg2_max_w=2.0)

    def _on_the_panel(self, points: List[Dict], point: OptPoint) -> Dict:
        engine = AmplifierEngine()
        engine.set_data(points)
        return engine.analyze(AmpParams(
            circuit=CIRCUIT_SE_XFMR, ub=self.UB, ra=point.ra, ra_dc=0.1, ug1_bias=point.ug1,
            half_swing=point.half_swing, series_id=0, ug2_filter=self.SCREEN, hd_method=HD_METHOD_CHEBYSHEV,
            sources=[SOURCE_MEASUREMENTS], amp_steps=2, ra_steps=2)).per_source[SOURCE_MEASUREMENTS]

    def test_every_point_has_the_figures_of_the_panel(self, points: List[Dict]) -> None:
        run = optimize_measurements(points, ub=self.UB, constraints=self._asked(), ug2_filter=self.SCREEN)
        assert run.warning == OPT_WARN_SE_XFMR_NO_MODEL
        offered = [point for point in run.grid_points if point.valid]
        assert len(offered) > 10
        refined = refine_optimum(run.best, points, None, self._asked(), ug2_filter=self.SCREEN)
        # (it searches on the same curves, and finds more there than the grid did)
        assert refined is not None and refined.pout_mw > 1.02 * run.best.pout_mw
        for point in [refined, *offered[::9]]:
            shown = self._on_the_panel(points, point)
            assert (point.thd, point.pout_mw, point.pa_mw) == pytest.approx(
                (shown.dist["thd"], shown.dist["pout_mw"], shown.dist["ua_0"] * shown.dist["ia_0"]), rel=0.01)
            # ... and what the tube takes under the signal is weighed too
            assert (point.pa_signal_mw, point.pg2_signal_mw) == pytest.approx(
                (shown.dist["pa_signal_mw"], shown.pg2_signal_mw), rel=0.01)

    def test_the_best_is_that_of_the_tube(self, points: List[Dict]) -> None:
        """Read along a straight line from Ub it gave a half of the power."""
        of_the_curves, of_the_model = (
            optimize_measurements(points, ub=self.UB, constraints=self._asked(), ug2_filter=self.SCREEN,
                                  model=model).best for model in (None, load_model("EL84")))
        assert of_the_curves.pout_mw == pytest.approx(of_the_model.pout_mw, rel=0.1)
        assert of_the_curves.ua_0 >= self.UB * _Q_POINT_MIN_FRACTION_OF_UB

    def test_the_swing_ends_where_the_scan_does(self, points: List[Dict]) -> None:
        short = [point for point in points if point["ua"] <= 300.0]
        whole, cut = (optimize_measurements(some, ub=self.UB, constraints=self._asked(), ug2_filter=self.SCREEN)
                      for some in (points, short))
        assert 0.0 < cut.best.pout_mw < 0.7 * whole.best.pout_mw
        shown = self._on_the_panel(short, cut.best)
        assert cut.best.thd == pytest.approx(shown.dist["thd"], rel=0.01)
        # ... for the refined point too: no further than the levels it crosses
        refined = refine_optimum(cut.best, short, None, self._asked(), ug2_filter=self.SCREEN)
        reach = self._on_the_panel(short, refined).headroom[KEY_SWING_REACH]
        assert refined.max_swing == pytest.approx(reach, abs=0.02) and refined.half_swing <= refined.max_swing + 1e-6

    @pytest.mark.parametrize("ends_at", [0.7, 1.0])
    def test_nothing_is_offered_where_it_leaves_no_swing(self, points: List[Dict], ends_at: float) -> None:
        """The anode has to go up from the supply as far as it goes down. (Along
        a straight line from Ub such a stage was offered: a 17 W one as of
        11.7.) The panel reads nothing there either, and both say why."""
        short = [point for point in points if point["ua"] <= ends_at * self.UB]
        run = optimize_measurements(short, ub=self.UB, constraints=self._asked(), ug2_filter=self.SCREEN)
        assert not any(point.valid for point in run.grid_points) and run.best is None
        assert run.error in OPT_ERROR_CODES and run.warning == OPT_WARN_SE_XFMR_NO_MODEL
        engine = AmplifierEngine()
        engine.set_data(short)
        shown = engine.analyze(AmpParams(
            circuit=CIRCUIT_SE_XFMR, ub=self.UB, ra=5.0, ra_dc=0.1, ug1_bias=-7.0, half_swing=5.0, series_id=0,
            ug2_filter=self.SCREEN, hd_method=HD_METHOD_CHEBYSHEV, sources=[SOURCE_MEASUREMENTS]))
        assert shown.per_source[SOURCE_MEASUREMENTS].dist is None

    def test_both_are_said_where_dft_was_asked_for(self) -> None:
        """The method of the figures, and where the swing ends."""
        _, pts = quick_pentode("EL84")
        c = _xfmr_constraints(hd_method=HD_METHOD_DFT)
        r = optimize_measurements(pts, ub=300.0, constraints=c,
                                  ug2_filter=250.0)
        assert r.warning == OPT_WARN_DFT_NO_MODEL_FALLBACK
        assert OPT_WARN_SE_XFMR_NO_MODEL in r.warnings

    def test_non_xfmr_circuits_never_warn(self) -> None:
        _, pts = quick_pentode("EL84")
        for circuit in (CIRCUIT_SE, CIRCUIT_CF):
            c = _xfmr_constraints(circuit=circuit)
            r = optimize_measurements(pts, ub=300.0, constraints=c,
                                      ug2_filter=250.0)
            assert r.warning is None, circuit
