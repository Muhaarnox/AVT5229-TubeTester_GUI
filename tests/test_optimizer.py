"""Tests for lm19.optimizer — multi-parameter amplifier optimization."""

import dataclasses
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pytest

# Paths anchored to the repo, not CWD — a pytest run
# from another folder must not FileNotFoundError.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]

from lm19.constants import MAX_SANE_THD_PCT as MAX_SANE_THD, TOPOLOGY_TRIODE, UA_ROUND
from lm19.optimizer import (
    OptPoint,
    OptimizerConstraints,
    optimize_measurements,
    optimize_model,
    optimize_pp,
    refine_optimum,
    refine_pareto_front,
    _compute_pareto_front,
    _make_load_line,
    _make_grid,
    _score,
    _sweep_swing_top_n,
    class_a_power_w,
    MIN_SWING_FRACTION,
    TOP_N_FOR_SWING,
)
from lm19.tube_sim import PENTODE_PRESETS, load_model, quick_pentode, quick_triode
from lm19.amplifier.constants import (
    CLASS_A_POWER_OFF,
    HD_METHOD_5POINT,
    HD_METHOD_AUTO,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_CHEBYSHEV_PP,
    HD_METHOD_DFT,
    HD_METHOD_DFT_PP,
    TAP_SWEEP_CUSTOM,
    TAP_SWEEP_OFF,
)


# ── module local constants ──
# Sanity ceiling for individual harmonic components on a PP composite.
# Matched-pair symmetry pulls HD2 toward zero, so this is just a "didn't
# blow up" guard (catches HD=10000% style garbage), not a tight bound.
_HD_MAX_PCT_PP = 100.0
# EL84 PP ceiling: published max ~17 W pentode at Ub=300 V, Ra_aa=8 kΩ.
# Anything above 25 W means the optimizer escaped its operating region.
_EL84_PP_POUT_MAX_MW = 25_000.0
# Mean HD2 over COMMON grid points: the mismatched pair stands several
# times above the matched one; below 1.5× the cancellation is gone.
_MISMATCH_HD2_MEAN_RATIO = 1.5
# Matched/mismatched runs share the phase-1 grid, so the common-key set
# must be substantial: half of the grid.
_MIN_COMMON_PP_GRID_POINTS = 8
# PP vs SE, same tube, target=max_pout: two to four times by theory. 2×
# still fails if PP degenerates to ≤ SE.
_PP_OVER_SE_MIN_RATIO = 2.0
# Chebyshev and 5-point on the same measured crossings: within 20 % of
# each other at the 6P1P optimum (5.27 against 6.19 %; a monotone curve
# through the crossings reads 5.92 %). A minimum that is an artifact of
# one reading is a fraction of the other (0.88 against 5.46 %).
_METHODS_AGREE_RATIO = 1.5


def _pp_transfer_iq(points: list, ug1_target: float, ua_ref: float) -> float:
    """Independent per-tube Iq oracle for PP grid points (triode data).

    Reproduces the physical definition the PP composite is built on —
    Ia interpolated AT Ua=ua_ref (the supply = per-tube DC operating
    plate voltage) per Ug1 level, interpolated at the bias — directly
    from the RAW measurement dicts.  Deliberately NOT derived from
    OptPoint fields, so an ia_0/p_classA_w co-regression to 0 cannot
    satisfy assertions anchored to this oracle. (The former mean-over-Ua
    definition understated triode Iq ~2.4×.)
    """
    by_ug1: dict = {}
    for p in points:
        by_ug1.setdefault(round(p.get("ug1", 0.0), UA_ROUND), []).append(
            (p.get("ua", 0.0), p["ia"]))
    levels = sorted(by_ug1)
    vals = []
    for u in levels:
        pts_sorted = sorted(by_ug1[u])
        ua_arr = np.array([a for a, _ in pts_sorted])
        ia_arr = np.array([b for _, b in pts_sorted])
        vals.append(float(np.interp(ua_ref, ua_arr, ia_arr)))
    return float(np.interp(ug1_target, levels, vals))


def _swept_places(points: List[OptPoint], steps: int) -> Dict[tuple, List[float]]:
    """The places of a grid (Ub, Ug2, Ug1, Ra, tap) computed at more than one
    swing, with the swings of each. They run in even steps from the least
    share of the widest one up to it; a step may be missing, where it holds
    too few measured levels."""
    swings: Dict[tuple, set] = {}
    for p in points:
        swings.setdefault((p.ub, p.ug2, p.ug1, p.ra, p.ul_tap), set()).add(
            round(p.half_swing, 6))
    swept = {place: sorted(found) for place, found in swings.items() if len(found) > 1}
    for place, found in swept.items():
        asked = [found[-1] * (MIN_SWING_FRACTION + (1.0 - MIN_SWING_FRACTION)
                              * i / (steps - 1)) for i in range(steps)]
        assert found[-1] > 0 and all(
            min(abs(s - a) for a in asked) < 1e-3 for s in found), (place, found)
    return swept


def _flat_tube_points() -> List[Dict]:
    """The scan of a tube of 2 mA/V, cut off at -20 V, whose current does not
    see the anode. A pair of them is worked out by hand: a drive of A volts
    puts 4*A mA of peak into a quarter of Raa, 2*A^2*Raa mW, for as long as
    neither tube is cut off."""
    return [{"ua": float(ua), "ug1": float(ug1), "ug2": 0.0, "ia": 2.0 * (ug1 + 20.0)}
            for ug1 in range(-20, 1, 2) for ua in range(0, 401, 25)]


# ── Synthetic data helpers ────────────────────────────────────────

import lm19.amplifier as amplifier
import lm19.optimizer_point as optimizer_point
from lm19.amplifier.distortion import cut_off_below
from lm19.optimizer_point import PairOfTubes, StageSetting, _resolve_class_a_threshold
from tests._fixtures import calls_of, make_triode_points as _make_triode_points
from lm19.amplifier.constants import (
    CIRCUIT_CF,
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    HD_METHOD_5POINT,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_CHEBYSHEV_PP,
    HD_METHOD_DFT,
    HD_METHOD_DFT_PP,
    CLASS_A_POWER_ABSOLUTE,
    CLASS_A_POWER_PERCENT,
    OPT_TARGET_BALANCED,
    OPT_TARGET_MAX_POUT,
    OPT_TARGET_MIN_THD,
    STAGE_CLASS_A,
    STAGE_CLASS_AB,
    TAP_SWEEP_PRESETS,
    TAP_SWEEP_PRESETS_CUSTOM,
)
from lm19.optimizer import (
    OPT_ERR_NO_POINTS_WITHIN_CLASS_A,
    OPT_ERR_NO_POINTS_WITHIN_CONSTRAINTS,
    OPT_ERR_NO_VALID_POINTS,
    OPT_WARN_DFT_NO_MODEL_FALLBACK,
    OPT_WARN_PP_DFT_UG2_FROM_DATA,
)
from lm19.optimizer import (
    OPT_WARN_MIN_THD_NO_POWER_FLOOR,
    OPT_WARN_UG2_FILTER_NO_MATCH,
    OPT_WARN_UG2_FILTER_OTHER_LEVEL,
)
from lm19.constants import (
    TOPOLOGY_PENTODE,
)


# ═══════════════════════════════════════════════════════════════════
#  Unit tests: helpers
# ═══════════════════════════════════════════════════════════════════

class TestHelpers:

    def test_make_grid_none_returns_default(self):
        assert _make_grid(None, 10, default=250.0) == [250.0]

    def test_make_grid_range(self):
        g = _make_grid((100.0, 400.0), 4, default=0.0)
        assert len(g) == 4
        assert g[0] == 100.0
        assert g[-1] == 400.0

    def test_make_grid_single_step(self):
        g = _make_grid((100.0, 400.0), 1, default=0.0)
        assert g == [100.0]

    def test_pp_amp_class_uses_per_tube_minimum(self):
        """PP amp_class must come from the PER-TUBE minimum current at the
        swing of the point. The composite i_min is ≈ −i_max for a matched
        pair, so classifying on it labels EVERY PP point "B". What is left
        of the current of a tube with its grid at the end of the swing says
        which points are class A and which are not."""
        model, pts = quick_pentode("EL84")
        c = OptimizerConstraints(
            circuit=CIRCUIT_PP, pp_raa=8.0, pa_max_w=12.0,
            ug1_range=(-11.0, -8.0), ra_range=(6.0, 10.0),
            ug1_steps=4, ra_steps=3, swing_steps=3,
        )
        r = optimize_pp(pts, ub=300.0, constraints=c, ug2_filter=250.0)
        left = [(p, model.ia(300.0, p.ug1 - p.half_swing, 250.0) / cut_off_below(p.ia_0))
                for p in r.grid_points]
        # one bias on both sides: its small swings and its widest
        assert {p.ug1 for p, share in left if share > 2.0} & {p.ug1 for p, share in left if share < 0.5}
        assert {p.amp_class for p, share in left if share > 2.0} == {STAGE_CLASS_A}
        assert {p.amp_class for p, share in left if share < 0.5} == {STAGE_CLASS_AB}

    def test_score_min_thd(self):
        pt = OptPoint(
            ub=250, ug2=0, ug1=-7, ra=5,
            thd=3.0, hd2=2.0, hd3=1.0,
            pout_mw=1000, pa_mw=2000,
            ia_0=10, ua_0=200, amp_class="A", max_swing=3.0,
        )
        c = OptimizerConstraints(target=OPT_TARGET_MIN_THD)
        assert _score(pt, c) == 3.0

    def test_score_max_pout(self):
        pt = OptPoint(
            ub=250, ug2=0, ug1=-7, ra=5,
            thd=3.0, hd2=2.0, hd3=1.0,
            pout_mw=1000, pa_mw=2000,
            ia_0=10, ua_0=200, amp_class="A", max_swing=3.0,
        )
        c = OptimizerConstraints(target=OPT_TARGET_MAX_POUT)
        assert _score(pt, c) == -1000.0


# ═══════════════════════════════════════════════════════════════════
#  Pareto front
# ═══════════════════════════════════════════════════════════════════

class TestParetoFront:

    def _pt(self, thd: float, pout_mw: float) -> OptPoint:
        return OptPoint(
            ub=250, ug2=0, ug1=-7, ra=5,
            thd=thd, hd2=thd * 0.7, hd3=thd * 0.3,
            pout_mw=pout_mw, pa_mw=2000,
            ia_0=10, ua_0=200, amp_class="A", max_swing=3.0,
        )

    def test_pareto_empty(self):
        assert _compute_pareto_front([]) == []

    def test_pareto_single_point(self):
        front = _compute_pareto_front([self._pt(3.0, 1000)])
        assert len(front) == 1

    def test_pareto_dominated_removed(self):
        """Point with higher THD AND lower Pout is dominated."""
        p1 = self._pt(2.0, 1000)  # better on both axes
        p2 = self._pt(5.0, 500)   # dominated
        front = _compute_pareto_front([p1, p2])
        assert len(front) == 1
        assert front[0].thd == 2.0

    def test_pareto_tradeoff_kept(self):
        """Both points on Pareto front: one has lower THD, other higher Pout."""
        p1 = self._pt(1.0, 500)   # low THD, low Pout
        p2 = self._pt(3.0, 2000)  # high THD, high Pout
        front = _compute_pareto_front([p1, p2])
        assert len(front) == 2

    def test_pareto_three_points(self):
        p1 = self._pt(1.0, 200)
        p2 = self._pt(2.0, 800)   # on front
        p3 = self._pt(3.0, 1500)  # on front
        p4 = self._pt(2.5, 600)   # dominated by p2
        front = _compute_pareto_front([p1, p2, p3, p4])
        assert len(front) == 3
        thds = [p.thd for p in front]
        assert 1.0 in thds
        assert 2.0 in thds
        assert 3.0 in thds


# ═══════════════════════════════════════════════════════════════════
#  Measurements optimization (synthetic data)
# ═══════════════════════════════════════════════════════════════════

class TestOptimizeMeasurements:

    def test_basic_produces_results(self):
        pts = _make_triode_points()
        c = OptimizerConstraints(
            ug1_range=(-9.0, -3.0), ra_range=(3.0, 20.0),
            ug1_steps=8, ra_steps=8,
        )
        r = optimize_measurements(pts, ub=250.0, constraints=c)
        assert r.error is None
        assert len(r.grid_points) > 0
        assert len(r.pareto_front) > 0
        assert r.best is not None

    def test_best_min_thd_has_lowest_thd(self):
        pts = _make_triode_points()
        c = OptimizerConstraints(
            target=OPT_TARGET_MIN_THD,
            ug1_range=(-9.0, -3.0), ra_range=(3.0, 20.0),
            ug1_steps=10, ra_steps=10,
        )
        r = optimize_measurements(pts, ub=250.0, constraints=c)
        valid = [p for p in r.grid_points if p.valid]
        # a THD without its third harmonic is less than it says, and no least
        assert any(p.hd3 is None and p.thd < r.best.thd for p in valid)
        assert r.best.thd == min(p.thd for p in valid if p.hd3 is not None)
        assert all(p.hd3 is not None for p in r.pareto_front)

    def test_nor_does_the_refinement_go_there(self) -> None:
        """Between two levels of the scan there is no third harmonic to read,
        and the least distortion of all: a search that weighs it by itself
        ended at a swing of 1.95 V, with half of its THD."""
        _, points = quick_triode("12AU7")
        asked = OptimizerConstraints(
            target=OPT_TARGET_MIN_THD, circuit=CIRCUIT_SE, pa_max_w=2.75, pout_min_w=0.002, ug1_range=(-10.0, -6.0),
            ug1_steps=3, ra_range=(20.0, 60.0), ra_steps=3, swing_steps=4, hd_method=HD_METHOD_5POINT)
        best = optimize_measurements(points, ub=250.0, constraints=asked).best
        refined = refine_optimum(best, points, None, asked)
        assert best.hd3 is not None and refined.hd3 is not None
        assert refined.thd < best.thd

    def test_best_max_pout_has_highest_pout(self):
        pts = _make_triode_points()
        c = OptimizerConstraints(
            target=OPT_TARGET_MAX_POUT,
            ug1_range=(-9.0, -3.0), ra_range=(3.0, 20.0),
            ug1_steps=10, ra_steps=10,
        )
        r = optimize_measurements(pts, ub=250.0, constraints=c)
        valid = [p for p in r.grid_points if p.valid]
        max_pout = max(p.pout_mw for p in valid)
        assert r.best.pout_mw == pytest.approx(max_pout, abs=1.0)

    def test_pa_max_constraint_filters(self):
        """A limit inside the grid: what lies above it is invalid, some of
        what lies below stays valid, and the front stands under it."""
        pts = _make_triode_points()
        grid = dict(ug1_range=(-9.0, -3.0), ra_range=(3.0, 20.0),
                    ug1_steps=5, ra_steps=5)
        free = optimize_measurements(pts, ub=250.0,
                                     constraints=OptimizerConstraints(**grid))
        powers = sorted(p.pa_mw / 1000.0 for p in free.grid_points)
        limit = powers[len(powers) // 2]
        held = optimize_measurements(
            pts, ub=250.0, constraints=OptimizerConstraints(pa_max_w=limit, **grid))
        above = [p for p in held.grid_points if p.pa_mw / 1000.0 > limit]
        below = [p for p in held.grid_points if p.pa_mw / 1000.0 <= limit]
        assert above and below
        assert not any(p.valid for p in above)
        assert any(p.valid for p in below)
        assert held.pareto_front
        assert all(p.pa_mw / 1000.0 <= limit for p in held.pareto_front)

    def test_pout_min_constraint(self):
        """Points below Pout minimum are invalid; constraint satisfiable.

        The threshold is calibrated from the actually achievable
        maximum (half of it), so the constraint is genuinely
        satisfiable: a fixed 0.5 W would exceed what this grid can
        deliver and best would always be None, checking nothing.
        """
        pts = _make_triode_points()
        base = OptimizerConstraints(
            ug1_range=(-9.0, -3.0), ra_range=(3.0, 20.0),
            ug1_steps=8, ra_steps=8,
        )
        r0 = optimize_measurements(pts, ub=250.0, constraints=base)
        assert r0.best is not None, "unconstrained rig must yield a best"
        max_pout_w = max(p.pout_mw for p in r0.grid_points
                         if p.valid) / 1000.0
        pout_min_w = max_pout_w / 2.0
        c = OptimizerConstraints(
            pout_min_w=pout_min_w,
            ug1_range=(-9.0, -3.0), ra_range=(3.0, 20.0),
            ug1_steps=8, ra_steps=8,
        )
        r = optimize_measurements(pts, ub=250.0, constraints=c)
        assert r.best is not None, "half-of-max pout_min must be reachable"
        assert r.best.pout_mw / 1000.0 >= pout_min_w
        below = [p for p in r.grid_points
                 if p.pout_mw / 1000.0 < pout_min_w]
        assert below, "grid must contain points below the threshold"
        assert all(not p.valid for p in below), (
            "every below-threshold point must be invalid")

    def test_pout_min_real_6p1p_pentode(self):
        """pout_min on a real output pentode (6P1P) actually filters
        degenerate small-Pout points and forces realistic operating
        points. 12AU7 wouldn't hit 0.5W physically — must use a power
        tube with measurement coverage > 1W."""
        import json
        with open(_PROJECT_ROOT / "tests/spice_test_data/converted/pentode_6P1P_real.json") as f:
            pts = json.load(f)["points"]

        # Without constraint — optimizer may pick small-Pout degenerate.
        c_open = OptimizerConstraints(
            target=OPT_TARGET_MIN_THD, circuit=CIRCUIT_SE,
            ug1_range=(-15.0, -7.0), ra_range=(2.0, 15.0),
            ug1_steps=8, ra_steps=8, pa_max_w=12.0,
            hd_method=HD_METHOD_CHEBYSHEV,
        )
        r_open = optimize_measurements(pts, ub=250.0, constraints=c_open, ug2_filter=200.0)
        # No constraint → the least distortion is that of a tiny signal
        # (typical degenerate behavior we want pout_min to suppress)
        assert r_open.best is not None
        assert r_open.best.pout_mw < 100.0

        # With pout_min=0.5W → all valid points must satisfy it.
        c_min = OptimizerConstraints(
            target=OPT_TARGET_MIN_THD, circuit=CIRCUIT_SE,
            ug1_range=(-15.0, -7.0), ra_range=(2.0, 15.0),
            ug1_steps=8, ra_steps=8, pa_max_w=12.0,
            pout_min_w=0.5,
            hd_method=HD_METHOD_CHEBYSHEV,
        )
        r_min = optimize_measurements(pts, ub=250.0, constraints=c_min, ug2_filter=200.0)
        assert r_min.best is not None
        assert r_min.best.pout_mw >= 500.0  # 0.5W = 500mW
        # no other limit cuts this grid: a point is valid when it holds the
        # floor, and there are points on both sides of it
        assert {p.valid for p in r_min.grid_points} == {True, False}
        assert all(p.valid == (p.pout_mw >= 500.0) for p in r_min.grid_points)

        # Unphysical constraint (>> tube can deliver at this Ub) → no result.
        c_impossible = OptimizerConstraints(
            target=OPT_TARGET_MIN_THD, circuit=CIRCUIT_SE,
            ug1_range=(-15.0, -7.0), ra_range=(2.0, 15.0),
            ug1_steps=8, ra_steps=8, pa_max_w=12.0,
            pout_min_w=10.0,  # 6P1P at Ub=250V can't deliver 10W
            hd_method=HD_METHOD_CHEBYSHEV,
        )
        r_imp = optimize_measurements(pts, ub=250.0, constraints=c_impossible, ug2_filter=200.0)
        assert (r_imp.best, r_imp.error) == (None, OPT_ERR_NO_POINTS_WITHIN_CONSTRAINTS)

    def test_no_data_returns_error(self):
        # `is not None` cannot tell the right error code from
        # garbage — pin the exact empty-input contract.
        r = optimize_measurements([], ub=250.0, constraints=OptimizerConstraints())
        assert r.error == OPT_ERR_NO_VALID_POINTS
        assert r.best is None
        assert r.grid_points == []

    def test_impossible_constraints_returns_error(self):
        """Constraints that no point can satisfy."""
        pts = _make_triode_points()
        c = OptimizerConstraints(
            pa_max_w=0.001,  # impossibly low
            ug1_range=(-9.0, -3.0), ra_range=(3.0, 20.0),
            ug1_steps=5, ra_steps=5,
        )
        r = optimize_measurements(pts, ub=250.0, constraints=c)
        assert r.error is not None or len(r.pareto_front) == 0

    def test_pareto_front_is_sorted_by_thd(self):
        pts = _make_triode_points()
        c = OptimizerConstraints(
            ug1_range=(-9.0, -3.0), ra_range=(3.0, 20.0),
            ug1_steps=10, ra_steps=10,
        )
        r = optimize_measurements(pts, ub=250.0, constraints=c)
        thds = [p.thd for p in r.pareto_front]
        assert thds == sorted(thds)

    def test_all_grid_points_have_valid_fields(self):
        """The rest point of each stands on its load line, its dissipation is
        that of the rest point, and the output is within the quarter of the
        supplied power a resistor in the anode leaves."""
        pts = _make_triode_points()
        c = OptimizerConstraints(
            ug1_range=(-9.0, -3.0), ra_range=(3.0, 20.0),
            ug1_steps=5, ra_steps=5,
        )
        r = optimize_measurements(pts, ub=250.0, constraints=c)
        assert len({(pt.ug1, pt.ra) for pt in r.grid_points}) == 25
        for pt in r.grid_points:
            assert pt.ua_0 == pytest.approx(250.0 - pt.ra * pt.ia_0, rel=1e-6)
            assert pt.pa_mw == pytest.approx(pt.ua_0 * pt.ia_0, rel=1e-9)
            assert 0.0 < pt.pout_mw < 250.0 * pt.ia_0 / 4.0
            # (between two curves next to each other only a bend across the
            # rest point is read, and there may be none)
            assert 0.0 < pt.thd < MAX_SANE_THD or (pt.thd == 0.0 and pt.hd3 is None)
            assert pt.amp_class in ("A", "AB", "B")


# ═══════════════════════════════════════════════════════════════════
#  Measurements optimization with real tube data (tube_sim)
# ═══════════════════════════════════════════════════════════════════

class TestOptimizeRealTubeData:

    def test_12au7_triode(self):
        _, pts = quick_triode("12AU7")
        c = OptimizerConstraints(
            target=OPT_TARGET_MIN_THD,
            ug1_range=(-15.0, -3.0), ra_range=(5.0, 30.0),
            ug1_steps=10, ra_steps=10,
            pa_max_w=2.75,
            pout_min_w=0.05,  # require meaningful output power
        )
        r = optimize_measurements(pts, ub=250.0, constraints=c)
        assert r.error is None
        assert r.best is not None
        assert r.best.thd > 0
        assert r.best.pout_mw >= 50.0

    def test_12ax7_high_gain(self):
        _, pts = quick_triode("12AX7")
        c = OptimizerConstraints(
            target=OPT_TARGET_MIN_THD,
            ug1_range=(-3.0, -0.5), ra_range=(50.0, 200.0),
            ug1_steps=8, ra_steps=8,
            pa_max_w=1.0,
        )
        r = optimize_measurements(pts, ub=250.0, constraints=c)
        assert r.error is None
        assert r.best is not None
        # The name promises a high-gain 12AX7 mode — pin
        # physical sanity and the requested ranges, not mere existence.
        assert r.best.valid
        assert 0.0 < r.best.thd < MAX_SANE_THD
        assert r.best.pout_mw > 0.0
        assert -3.0 <= r.best.ug1 <= -0.5
        assert 50.0 <= r.best.ra <= 200.0

    def test_el84_pentode(self):
        _, pts = quick_pentode("EL84")
        c = OptimizerConstraints(
            target=OPT_TARGET_BALANCED,
            ug1_range=(-12.0, -4.0), ra_range=(2.0, 10.0),
            ug1_steps=8, ra_steps=8,
            pa_max_w=12.0,
        )
        r = optimize_measurements(pts, ub=300.0, constraints=c, ug2_filter=250.0)
        assert r.error is None
        assert r.best is not None
        assert r.best.pa_mw / 1000.0 <= 12.0

    def test_pareto_makes_physical_sense(self):
        """On Pareto front: lower THD should generally mean lower Pout."""
        _, pts = quick_triode("12AU7")
        c = OptimizerConstraints(
            ug1_range=(-15.0, -3.0), ra_range=(5.0, 30.0),
            ug1_steps=12, ra_steps=12,
        )
        r = optimize_measurements(pts, ub=250.0, constraints=c)
        assert len(r.pareto_front) >= 2
        # First point: lowest THD; last: highest Pout
        assert r.pareto_front[0].thd <= r.pareto_front[-1].thd
        assert r.pareto_front[0].pout_mw <= r.pareto_front[-1].pout_mw


# ═══════════════════════════════════════════════════════════════════
#  Model optimization
# ═══════════════════════════════════════════════════════════════════

class TestOptimizeModel:

    def test_koren_triode_basic(self):
        model, pts = quick_triode("12AU7")
        ug1_vals = sorted({round(p["ug1"], 1) for p in pts})
        c = OptimizerConstraints(
            target=OPT_TARGET_MIN_THD,
            ug1_range=(-15.0, -3.0), ra_range=(5.0, 30.0),
            ug1_steps=5, ra_steps=5,
            ub_range=(200.0, 300.0), ub_steps=3,
        )
        r = optimize_model(model, c, ug1_values=ug1_vals)
        assert r.error is None
        assert r.best is not None
        assert r.best.ub >= 200.0
        assert r.best.ub <= 300.0

    def test_model_explores_ub_range(self):
        """Multiple Ub values should be present in grid."""
        model, pts = quick_triode("12AU7")
        ug1_vals = sorted({round(p["ug1"], 1) for p in pts})
        c = OptimizerConstraints(
            ug1_range=(-12.0, -5.0), ra_range=(5.0, 20.0),
            ug1_steps=3, ra_steps=3,
            ub_range=(200.0, 350.0), ub_steps=3,
        )
        r = optimize_model(model, c, ug1_values=ug1_vals)
        ubs = {pt.ub for pt in r.grid_points}
        assert len(ubs) > 1

    def test_pentode_model_with_ug2(self):
        model, pts = quick_pentode("EL84")
        ug1_vals = sorted({round(p["ug1"], 1) for p in pts})
        c = OptimizerConstraints(
            target=OPT_TARGET_MAX_POUT,
            ug1_range=(-10.0, -5.0), ra_range=(3.0, 7.0),
            ug1_steps=3, ra_steps=3,
            ub_range=(280.0, 320.0), ub_steps=2,
            ug2_range=(230.0, 270.0), ug2_steps=2,
            pa_max_w=12.0,
        )
        r = optimize_model(model, c, ug1_values=ug1_vals)
        assert r.error is None
        assert r.best is not None
        # Ug2/ub sweeps must land the point INSIDE the ranges.
        assert r.best.valid
        assert 230.0 <= r.best.ug2 <= 270.0
        assert 280.0 <= r.best.ub <= 320.0
        assert r.best.pout_mw > 0.0

    def test_model_no_ub_range_uses_default(self):
        """Without ub_range, Ub is fixed at the 250 V a stage starts with."""
        model, pts = quick_triode("12AU7")
        ug1_vals = sorted({round(p["ug1"], 1) for p in pts})
        c = OptimizerConstraints(
            ug1_range=(-12.0, -5.0), ra_range=(5.0, 20.0),
            ug1_steps=5, ra_steps=5,
            # ub_range=None → fixed
        )
        r = optimize_model(model, c, ug1_values=ug1_vals)
        assert {pt.ub for pt in r.grid_points} == {250.0}

    @pytest.mark.timeout(60)
    def test_model_pareto_physical_sense(self):
        """Model Pareto: lower THD ↔ lower Pout trade-off."""
        model, pts = quick_triode("12AU7")
        ug1_vals = sorted({round(p["ug1"], 1) for p in pts})
        c = OptimizerConstraints(
            ug1_range=(-15.0, -3.0), ra_range=(5.0, 30.0),
            ug1_steps=8, ra_steps=8,
            ub_range=(200.0, 300.0), ub_steps=3,
        )
        r = optimize_model(model, c, ug1_values=ug1_vals)
        assert len(r.pareto_front) >= 2
        assert r.pareto_front[0].thd <= r.pareto_front[-1].thd
        assert r.pareto_front[0].pout_mw <= r.pareto_front[-1].pout_mw

    def test_pentode_model_pareto_has_multiple_points(self):
        """Pentode model Pareto should have multiple trade-off points."""
        model, pts = quick_pentode("EL84")
        ug1_vals = sorted({round(p["ug1"], 1) for p in pts})
        c = OptimizerConstraints(
            target=OPT_TARGET_BALANCED,
            ug1_range=(-10.0, -4.0), ra_range=(2.0, 8.0),
            ug1_steps=4, ra_steps=4,
            ub_range=(280.0, 320.0), ub_steps=2,
            ug2_range=(230.0, 270.0), ug2_steps=2,
            pa_max_w=12.0,
        )
        r = optimize_model(model, c, ug1_values=ug1_vals)
        assert r.error is None
        # The name promises MULTIPLE — >=1 never checked that
        # promise (this grid actually yields 11 points).
        assert len(r.pareto_front) >= 2


# ═══════════════════════════════════════════════════════════════════
#  Measurements with Ug2 sweep
# ═══════════════════════════════════════════════════════════════════

class TestOptimizeMeasurementsUg2:
    """Pentode measurements with multiple Ug2 values."""

    def test_pentode_ug2_values_swept(self):
        """optimize_measurements with ug2_values sweeps every one of them."""
        model = load_model("EL84")
        pts = model.generate_scan(
            dataclasses.replace(PENTODE_PRESETS["EL84"], ug2=(200, 250, 50)))
        levels = sorted({p["ug2"] for p in pts})
        assert len(levels) == 2
        c = OptimizerConstraints(
            target=OPT_TARGET_MIN_THD,
            ug1_range=(-10.0, -4.0), ra_range=(2.0, 8.0),
            ug1_steps=5, ra_steps=5,
            pa_max_w=12.0,
        )
        r = optimize_measurements(pts, ub=300.0, constraints=c, ug2_values=levels)
        assert r.error is None and r.best is not None
        assert sorted({pt.ug2 for pt in r.grid_points}) == levels

    def test_pentode_pareto_across_ug2(self):
        """One front over the screen voltages: it holds points of several of
        them, and no point of the grid is better than all of it."""
        pts = load_model("EL84").generate_scan(
            dataclasses.replace(PENTODE_PRESETS["EL84"], ug2=(200, 300, 50)))
        ug2_available = [200.0, 250.0, 300.0]
        c = OptimizerConstraints(
            target=OPT_TARGET_BALANCED,
            ug1_range=(-10.0, -4.0), ra_range=(2.0, 8.0),
            ug1_steps=6, ra_steps=6,
            pa_max_w=12.0,
        )
        r = optimize_measurements(pts, ub=300.0, constraints=c, ug2_values=ug2_available)
        assert {p.ug2 for p in r.grid_points} == set(ug2_available)
        assert len({p.ug2 for p in r.pareto_front}) >= 2
        # Pareto should be sorted by THD
        thds = [p.thd for p in r.pareto_front]
        assert thds == sorted(thds)
        for p in (p for p in r.grid_points if p.valid):
            assert any(q.thd <= p.thd and q.pout_mw >= p.pout_mw
                       for q in r.pareto_front), p

    def test_pentode_best_has_ug2(self):
        """Best point should have a valid Ug2 value."""
        _, pts = quick_pentode("EL84")
        c = OptimizerConstraints(
            ug1_range=(-10.0, -4.0), ra_range=(2.0, 8.0),
            ug1_steps=5, ra_steps=5,
        )
        r = optimize_measurements(pts, ub=300.0, constraints=c, ug2_filter=250.0)
        assert r.best is not None
        assert r.best.ug2 == 250.0


# ═══════════════════════════════════════════════════════════════════
#  Measurements optimization with Ub sweep (virtual parameter)
# ═══════════════════════════════════════════════════════════════════

class TestOptimizeMeasurementsUbSweep:
    """Ub is a virtual analysis parameter — load line shifts over the
    same measured I-V family. Verify optimize_measurements sweeps Ub
    when constraints.ub_range is set."""

    def test_ub_range_explored_synthetic(self):
        """Synthetic triode data: multiple Ub values appear in grid."""
        pts = _make_triode_points()
        c = OptimizerConstraints(
            ug1_range=(-9.0, -3.0), ra_range=(3.0, 20.0),
            ug1_steps=5, ra_steps=5,
            ub_range=(180.0, 320.0), ub_steps=4,
        )
        r = optimize_measurements(pts, ub=250.0, constraints=c)
        assert r.error is None
        ubs = {round(pt.ub, 1) for pt in r.grid_points}
        assert len(ubs) >= 3, f"Expected ≥3 distinct Ub values, got {ubs}"
        # All Ub values must lie within range
        for ub_v in ubs:
            assert 180.0 <= ub_v <= 320.0

    def test_no_ub_range_keeps_ub_fixed(self):
        """Without ub_range: Ub locked to passed value."""
        pts = _make_triode_points()
        c = OptimizerConstraints(
            ug1_range=(-9.0, -3.0), ra_range=(3.0, 20.0),
            ug1_steps=5, ra_steps=5,
            # ub_range=None → fixed
        )
        r = optimize_measurements(pts, ub=250.0, constraints=c)
        ubs = {pt.ub for pt in r.grid_points}
        assert ubs == {250.0}

    def test_ub_range_real_triode(self):
        """quick_triode 12AU7: Ub-sweep on measurements works."""
        _, pts = quick_triode("12AU7")
        c = OptimizerConstraints(
            target=OPT_TARGET_MIN_THD,
            ug1_range=(-15.0, -3.0), ra_range=(5.0, 30.0),
            ug1_steps=6, ra_steps=6,
            ub_range=(200.0, 350.0), ub_steps=4,
            pa_max_w=2.75,
        )
        r = optimize_measurements(pts, ub=250.0, constraints=c)
        assert r.error is None
        assert r.best is not None
        ubs = {round(pt.ub, 1) for pt in r.grid_points}
        assert len(ubs) >= 2
        # Best Ub within configured range
        assert 200.0 <= r.best.ub <= 350.0
        # Physical sanity
        assert r.best.thd < MAX_SANE_THD
        assert r.best.pout_mw > 0

    def test_ub_range_real_pentode(self):
        """quick_pentode EL84: Ub-sweep on measurements with Ug2 filter."""
        _, pts = quick_pentode("EL84")
        c = OptimizerConstraints(
            target=OPT_TARGET_BALANCED,
            ug1_range=(-10.0, -4.0), ra_range=(2.0, 8.0),
            ug1_steps=5, ra_steps=5,
            ub_range=(250.0, 350.0), ub_steps=3,
            pa_max_w=12.0,
        )
        r = optimize_measurements(pts, ub=300.0, constraints=c, ug2_filter=250.0)
        assert r.error is None
        assert r.best is not None
        ubs = {round(pt.ub, 1) for pt in r.grid_points}
        assert len(ubs) >= 2
        assert 250.0 <= r.best.ub <= 350.0
        assert r.best.ug2 == 250.0
        assert r.best.thd < MAX_SANE_THD

    def test_ub_sweep_finds_better_optimum(self):
        """Ub sweep should find ≤ best THD vs fixed Ub at one end of range."""
        _, pts = quick_triode("12AU7")
        base = dict(
            target=OPT_TARGET_MIN_THD,
            ug1_range=(-15.0, -3.0), ra_range=(5.0, 30.0),
            ug1_steps=6, ra_steps=6,
            pa_max_w=2.75,
        )
        # Fixed at edge of range
        r_fixed = optimize_measurements(
            pts, ub=200.0, constraints=OptimizerConstraints(**base),
        )
        # Sweep across range
        r_swept = optimize_measurements(
            pts, ub=200.0,
            constraints=OptimizerConstraints(
                ub_range=(200.0, 350.0), ub_steps=4, **base,
            ),
        )
        assert r_fixed.best and r_swept.best
        assert r_swept.best.thd <= r_fixed.best.thd + 0.01

    def test_ub_sweep_preserves_pareto_sort(self):
        """Pareto front sorted by THD even with multi-Ub grid."""
        _, pts = quick_triode("12AU7")
        c = OptimizerConstraints(
            ug1_range=(-15.0, -3.0), ra_range=(5.0, 30.0),
            ug1_steps=5, ra_steps=5,
            ub_range=(200.0, 320.0), ub_steps=3,
        )
        r = optimize_measurements(pts, ub=250.0, constraints=c)
        thds = [p.thd for p in r.pareto_front]
        assert thds == sorted(thds)

    def test_ub_sweep_with_swing(self):
        """Ub-sweep + swing-sweep work together."""
        pts = _make_triode_points()
        c = OptimizerConstraints(
            ug1_range=(-9.0, -3.0), ra_range=(3.0, 20.0),
            ug1_steps=5, ra_steps=5,
            ub_range=(200.0, 300.0), ub_steps=3,
            swing_steps=3,
        )
        r = optimize_measurements(pts, ub=250.0, constraints=c)
        assert r.best is not None
        swept = _swept_places(r.grid_points, steps=3)
        assert len(swept) == TOP_N_FOR_SWING
        assert {place[0] for place in swept} == {200.0, 250.0, 300.0}
        assert max(len(swings) for swings in swept.values()) == 3

    def test_refine_with_ub_range_measurements(self):
        """refine_optimum varies Ub when constraints.ub_range is set
        (measurements path, no model)."""
        _, pts = quick_triode("12AU7")
        c = OptimizerConstraints(
            target=OPT_TARGET_MIN_THD,
            ug1_range=(-15.0, -3.0), ra_range=(5.0, 30.0),
            ug1_steps=5, ra_steps=5,
            ub_range=(200.0, 350.0), ub_steps=3,
            pa_max_w=2.75,
        )
        r = optimize_measurements(pts, ub=250.0, constraints=c)
        assert r.best is not None, "deterministic synthetic data must yield a best point"
        refined = refine_optimum(r.best, points=pts, model=None, constraints=c)
        # Unconditional: catches a regression where refine_optimum always
        # returns None (the whole Pareto-refine phase silently dead).
        assert refined is not None, "refine_optimum returned None on well-conditioned data"
        # Refined Ub must stay within configured range
        assert 200.0 <= refined.ub <= 350.0
        # Refined should be at least as good
        assert refined.thd <= r.best.thd
        # Sanity
        assert refined.pout_mw > 0
        assert refined.thd < MAX_SANE_THD

    def test_pp_ub_range_explored_synthetic(self):
        """PP optimizer also sweeps Ub when ub_range set (synthetic)."""
        pts = _make_triode_points()
        c = OptimizerConstraints(
            circuit=CIRCUIT_PP, pp_raa=10.0,
            ug1_range=(-9.0, -3.0), ra_range=(5.0, 15.0),
            ug1_steps=4, ra_steps=4,
            ub_range=(200.0, 320.0), ub_steps=3,
        )
        r = optimize_pp(pts, ub=250.0, constraints=c)
        assert r.error is None
        ubs = {round(pt.ub, 1) for pt in r.grid_points}
        assert len(ubs) >= 2, f"PP expected ≥2 distinct Ub values, got {ubs}"
        for ub_v in ubs:
            assert 200.0 <= ub_v <= 320.0

    def test_pp_no_ub_range_keeps_ub_fixed(self):
        """PP without ub_range: Ub locked to passed value."""
        pts = _make_triode_points()
        c = OptimizerConstraints(
            circuit=CIRCUIT_PP, pp_raa=10.0,
            ug1_range=(-9.0, -3.0), ra_range=(5.0, 15.0),
            ug1_steps=4, ra_steps=4,
        )
        r = optimize_pp(pts, ub=250.0, constraints=c)
        ubs = {pt.ub for pt in r.grid_points}
        assert ubs == {250.0}

    def test_pp_ub_range_real_pentode(self):
        """PP EL84 pentode: Ub-sweep with Ug2 filter."""
        _, pts = quick_pentode("EL84")
        c = OptimizerConstraints(
            circuit=CIRCUIT_PP, pp_raa=8.0,
            ug1_range=(-10.0, -4.0), ra_range=(4.0, 12.0),
            ug1_steps=4, ra_steps=4,
            ub_range=(280.0, 350.0), ub_steps=3,
            pa_max_w=12.0,
        )
        r = optimize_pp(pts, ub=300.0, constraints=c, ug2_filter=250.0)
        assert r.error is None
        assert r.best is not None
        ubs = {round(pt.ub, 1) for pt in r.grid_points}
        assert len(ubs) >= 2
        assert 280.0 <= r.best.ub <= 350.0
        assert r.best.thd < MAX_SANE_THD

    def test_pp_refine_with_ub_range(self):
        """PP refine_optimum varies Ub when ub_range set."""
        _, pts = quick_triode("12AU7")
        c = OptimizerConstraints(
            circuit=CIRCUIT_PP, pp_raa=10.0,
            ug1_range=(-12.0, -5.0), ra_range=(6.0, 14.0),
            ug1_steps=4, ra_steps=4,
            ub_range=(200.0, 350.0), ub_steps=3,
        )
        r = optimize_pp(pts, ub=250.0, constraints=c)
        assert r.best is not None
        refined = refine_optimum(r.best, points=pts, model=None, constraints=c)
        assert refined is not None
        assert 200.0 <= refined.ub <= 350.0
        assert refined.thd < MAX_SANE_THD
        assert refined.pout_mw > 0


# ═══════════════════════════════════════════════════════════════════
#  Scipy refinement
# ═══════════════════════════════════════════════════════════════════

class TestRefineOptimum:

    def test_refine_measurements_improves_or_matches(self):
        pts = _make_triode_points()
        c = OptimizerConstraints(
            target=OPT_TARGET_MIN_THD,
            ug1_range=(-9.0, -3.0), ra_range=(3.0, 20.0),
            ug1_steps=5, ra_steps=5,
        )
        r = optimize_measurements(pts, ub=250.0, constraints=c)
        assert r.best is not None

        refined = refine_optimum(r.best, points=pts, model=None, constraints=c)
        assert refined is not None
        # the least distortion stands between two loads of so coarse a grid:
        # 0.06 % beside the 0.14 % of the nearer one
        assert refined.thd < 0.6 * r.best.thd

    def test_refine_model(self):
        model, pts = quick_triode("12AU7")
        ug1_vals = sorted({round(p["ug1"], 1) for p in pts})
        c = OptimizerConstraints(
            target=OPT_TARGET_MIN_THD,
            ug1_range=(-15.0, -3.0), ra_range=(5.0, 30.0),
            ug1_steps=5, ra_steps=5,
        )
        r = optimize_measurements(pts, ub=250.0, constraints=c)
        assert r.best is not None

        refined = refine_optimum(
            r.best, points=pts, model=model,
            constraints=c, ug1_values=ug1_vals,
        )
        # The refine result went unchecked — a "refine test"
        # that would pass even on return None. Accept-if-better semantics:
        # min_thd must not regress, values must stay physical.
        assert refined is not None
        assert refined.thd <= r.best.thd
        assert 0.0 < refined.thd < 70.0
        assert refined.pout_mw > 0.0
        # Should not crash; may or may not improve
        # (model path uses different evaluation)

    def test_refine_returns_valid_point(self):
        pts = _make_triode_points()
        c = OptimizerConstraints(
            target=OPT_TARGET_MIN_THD,
            ug1_range=(-9.0, -3.0), ra_range=(3.0, 20.0),
            ug1_steps=5, ra_steps=5,
        )
        r = optimize_measurements(pts, ub=250.0, constraints=c)
        assert r.best is not None

        refined = refine_optimum(r.best, points=pts, model=None, constraints=c)
        assert refined is not None
        # (at the least swing of the search the figures of a few points on one
        # straight line may be all there is: the run warns of such a target)
        assert 0.0 <= refined.thd <= r.best.thd
        assert refined.pout_mw > 0
        assert refined.ug1 >= c.ug1_range[0]
        assert refined.ug1 <= c.ug1_range[1]
        assert refined.ra >= c.ra_range[0]
        assert refined.ra <= c.ra_range[1]

    def test_refine_pentode_measurements(self):
        """Refine pentode measurement optimization."""
        _, pts = quick_pentode("EL84")
        c = OptimizerConstraints(
            target=OPT_TARGET_MIN_THD,
            ug1_range=(-10.0, -4.0), ra_range=(2.0, 8.0),
            ug1_steps=5, ra_steps=5,
            pa_max_w=12.0,
        )
        r = optimize_measurements(pts, ub=300.0, constraints=c, ug2_filter=250.0)
        assert r.best is not None
        refined = refine_optimum(
            r.best, points=pts, model=None,
            constraints=c, ug2_filter=250.0,
        )
        assert refined is not None
        assert refined.thd > 0
        assert refined.ug2 == 250.0

    def test_refine_pentode_model(self):
        """Refine pentode model optimization."""
        model, pts = quick_pentode("EL84")
        ug1_vals = sorted({round(p["ug1"], 1) for p in pts})
        c = OptimizerConstraints(
            target=OPT_TARGET_MIN_THD,
            ug1_range=(-10.0, -5.0), ra_range=(3.0, 7.0),
            ug1_steps=3, ra_steps=3,
            pa_max_w=12.0,
        )
        r = optimize_measurements(pts, ub=300.0, constraints=c, ug2_filter=250.0)
        assert r.best is not None
        refined = refine_optimum(
            r.best, points=pts, model=model,
            constraints=c, ug2_filter=250.0,
            ug1_values=ug1_vals,
        )
        # Refined went unchecked (see the triode twin); plus
        # the pentode contract — ug2_filter survives through refine.
        assert refined is not None
        assert refined.thd <= r.best.thd
        assert 0.0 < refined.thd < 70.0
        assert refined.pout_mw > 0.0
        assert refined.ug2 == 250.0
        # Should not crash


# ═══════════════════════════════════════════════════════════════════
#  Swing optimization
# ═══════════════════════════════════════════════════════════════════

class TestSwingOptimization:
    """Tests for swing sweep on top-N points."""

    def test_swing_sweep_produces_varied_swing(self):
        """With swing_steps > 1 the best places of the grid are computed at
        that many swings each, the others at their widest alone."""
        pts = _make_triode_points()
        c = OptimizerConstraints(
            ug1_range=(-9.0, -3.0), ra_range=(3.0, 20.0),
            ug1_steps=8, ra_steps=8, swing_steps=4,
        )
        r = optimize_measurements(pts, ub=250.0, constraints=c)
        swept = _swept_places(r.grid_points, steps=4)
        assert len(swept) == TOP_N_FOR_SWING
        assert max(len(swings) for swings in swept.values()) == 4

    def test_swing_sweep_disabled_when_steps_1(self):
        """swing_steps=1 should skip swing re-evaluation — no extra points."""
        pts = _make_triode_points()
        c_no_sweep = OptimizerConstraints(
            ug1_range=(-9.0, -3.0), ra_range=(3.0, 20.0),
            ug1_steps=5, ra_steps=5, swing_steps=1,
        )
        c_with_sweep = OptimizerConstraints(
            ug1_range=(-9.0, -3.0), ra_range=(3.0, 20.0),
            ug1_steps=5, ra_steps=5, swing_steps=4,
        )
        r_no = optimize_measurements(pts, ub=250.0, constraints=c_no_sweep)
        r_yes = optimize_measurements(pts, ub=250.0, constraints=c_with_sweep)
        # With swing sweep disabled, fewer grid points
        assert len(r_no.grid_points) < len(r_yes.grid_points)

    def test_min_thd_benefits_from_swing(self):
        """min_thd target: the distortion of a triode falls with its swing, so
        the least of the swings of a place takes off it what it takes off the
        swing, and the best of the grid has no more than that."""
        pts = _make_triode_points()
        c_no_swing = OptimizerConstraints(
            target=OPT_TARGET_MIN_THD,
            ug1_range=(-9.0, -3.0), ra_range=(3.0, 20.0),
            ug1_steps=10, ra_steps=10, swing_steps=1,
        )
        c_with_swing = OptimizerConstraints(
            target=OPT_TARGET_MIN_THD,
            ug1_range=(-9.0, -3.0), ra_range=(3.0, 20.0),
            ug1_steps=10, ra_steps=10, swing_steps=5,
        )
        r_no = optimize_measurements(pts, ub=250.0, constraints=c_no_swing)
        r_yes = optimize_measurements(pts, ub=250.0, constraints=c_with_swing)
        assert r_no.best is not None
        assert r_yes.best is not None
        assert r_yes.best.half_swing < r_yes.best.max_swing
        assert r_yes.best.thd < 1.1 * MIN_SWING_FRACTION * r_no.best.thd

    def test_swing_in_pareto_front(self):
        """Pareto front should include points with varied swing."""
        _, pts = quick_triode("12AU7")
        c = OptimizerConstraints(
            ug1_range=(-15.0, -3.0), ra_range=(5.0, 30.0),
            ug1_steps=8, ra_steps=8, swing_steps=4,
        )
        r = optimize_measurements(pts, ub=250.0, constraints=c)
        assert len(r.pareto_front) >= 1
        # Pareto front points have half_swing
        for pt in r.pareto_front:
            assert pt.half_swing > 0

    def test_model_swing_sweep(self):
        """Model optimizer also sweeps swing."""
        model, pts = quick_triode("12AU7")
        ug1_vals = sorted({round(p["ug1"], 1) for p in pts})
        c = OptimizerConstraints(
            target=OPT_TARGET_MIN_THD,
            ug1_range=(-15.0, -3.0), ra_range=(5.0, 30.0),
            ug1_steps=5, ra_steps=5, swing_steps=3,
            ub_range=(200.0, 300.0), ub_steps=2,
        )
        r = optimize_model(model, c, ug1_values=ug1_vals)
        assert r.best is not None
        assert r.best.half_swing > 0
        swept = _swept_places(r.grid_points, steps=3)
        assert len(swept) == TOP_N_FOR_SWING
        # (a model is computed at every swing asked for)
        assert {len(swings) for swings in swept.values()} == {3}

    def test_refine_includes_swing(self):
        """Scipy refinement should also optimize swing."""
        pts = _make_triode_points()
        c = OptimizerConstraints(
            target=OPT_TARGET_MIN_THD,
            ug1_range=(-9.0, -3.0), ra_range=(3.0, 20.0),
            ug1_steps=5, ra_steps=5, swing_steps=4,
        )
        r = optimize_measurements(pts, ub=250.0, constraints=c)
        assert r.best is not None

        refined = refine_optimum(r.best, points=pts, model=None, constraints=c)
        assert refined is not None
        assert refined.half_swing > 0
        # Refined swing should be in valid range
        assert refined.half_swing <= refined.max_swing + 0.1

    def test_sweep_swing_helper_produces_steps(self):
        """_sweep_swing_top_n generates correct number of swing levels."""
        pt = OptPoint(
            ub=250, ug2=0, ug1=-7, ra=10,
            thd=3.0, hd2=2.0, hd3=1.0,
            pout_mw=500, pa_mw=2000,
            ia_0=10, ua_0=200, amp_class="A",
            max_swing=5.0, half_swing=5.0,
        )
        calls = []

        def mock_eval(at, hs):
            assert at is pt
            calls.append(hs)
            return dataclasses.replace(
                pt, thd=3.0 * (hs / 5.0), pout_mw=500 * (hs / 5.0), half_swing=hs)

        c = OptimizerConstraints(swing_steps=5)
        result = _sweep_swing_top_n([pt], mock_eval, c)
        assert len(calls) == 5
        # Swing values should span MIN_SWING_FRACTION * max to max
        assert min(calls) == pytest.approx(MIN_SWING_FRACTION * 5.0)
        assert max(calls) == pytest.approx(5.0)
        assert len(result) == 5

    def test_a_point_without_a_swing_is_counted_once(self):
        """It stands among the points of the grid already."""
        pt = OptPoint(
            ub=250, ug2=0, ug1=-7, ra=10, thd=3.0, hd2=2.0, hd3=1.0,
            pout_mw=500, pa_mw=2000, ia_0=10, ua_0=200, amp_class="A", max_swing=0.0)
        assert _sweep_swing_top_n([pt], lambda at, hs: at, OptimizerConstraints(swing_steps=5)) == []

    def test_pentode_swing_optimization(self):
        """Pentode (EL84) swing optimization works."""
        _, pts = quick_pentode("EL84")
        c = OptimizerConstraints(
            target=OPT_TARGET_MIN_THD,
            ug1_range=(-10.0, -4.0), ra_range=(2.0, 8.0),
            ug1_steps=5, ra_steps=5, swing_steps=3,
            pa_max_w=12.0,
        )
        r = optimize_measurements(pts, ub=300.0, constraints=c, ug2_filter=250.0)
        assert r.error is None
        assert r.best is not None
        assert r.best.half_swing > 0


# ═══════════════════════════════════════════════════════════════════
#  Pareto front refinement (parallel)
# ═══════════════════════════════════════════════════════════════════

class TestRefineParetoFront:

    def test_refine_pareto_basic(self):
        """refine_pareto_front returns a valid Pareto front."""
        pts = _make_triode_points()
        c = OptimizerConstraints(
            target=OPT_TARGET_MIN_THD,
            ug1_range=(-9.0, -3.0), ra_range=(3.0, 20.0),
            ug1_steps=8, ra_steps=8,
        )
        r = optimize_measurements(pts, ub=250.0, constraints=c)
        assert len(r.pareto_front) >= 1

        refined = refine_pareto_front(
            r.pareto_front, points=pts, model=None, constraints=c,
        )
        assert len(refined) >= 1
        # Refined front should be sorted by THD
        thds = [p.thd for p in refined]
        assert thds == sorted(thds)

    def test_refine_pareto_improves_or_matches(self):
        """The refined front is not worse than the grid's: every point of
        the grid front has one at least as good beside it."""
        pts = _make_triode_points()
        c = OptimizerConstraints(
            ug1_range=(-9.0, -3.0), ra_range=(3.0, 20.0),
            ug1_steps=8, ra_steps=8,
        )
        r = optimize_measurements(pts, ub=250.0, constraints=c)
        assert len(r.pareto_front) >= 2
        refined = refine_pareto_front(
            r.pareto_front, points=pts, model=None, constraints=c,
        )
        for p in r.pareto_front:
            assert any(q.thd <= p.thd and q.pout_mw >= p.pout_mw for q in refined), p

    @pytest.mark.timeout(30)
    def test_refine_pareto_with_model(self):
        """Refine Pareto front with model data."""
        model, pts = quick_triode("12AU7")
        ug1_vals = sorted({round(p["ug1"], 1) for p in pts})
        c = OptimizerConstraints(
            target=OPT_TARGET_MIN_THD,
            ug1_range=(-15.0, -3.0), ra_range=(5.0, 30.0),
            ug1_steps=5, ra_steps=5,
            ub_range=(200.0, 300.0), ub_steps=2,
        )
        r = optimize_model(model, c, ug1_values=ug1_vals)
        assert r.pareto_front

        refined = refine_pareto_front(
            r.pareto_front, points=pts, model=model,
            constraints=c, ug1_values=ug1_vals,
            max_points=3, max_workers=2,
        )
        # Refined content went unchecked. Contract: the front
        # is RECOMPUTED over original+merged (its length is NOT capped by
        # max_points — merging only adds candidates), best THD must not
        # regress, points must stay physical.
        assert len(refined) >= 1
        assert min(p.thd for p in refined) <=             min(p.thd for p in r.pareto_front) + 1e-9
        for rp in refined:
            assert 0.0 < rp.thd < MAX_SANE_THD
            assert rp.pout_mw > 0.0

    def test_refine_pareto_cancel(self, monkeypatch):
        """Cancelled before it starts: no point is refined, and the front
        given back is the front given."""
        import lm19.optimizer_refine as optimizer_refine
        pts = _make_triode_points()
        c = OptimizerConstraints(
            ug1_range=(-9.0, -3.0), ra_range=(3.0, 20.0),
            ug1_steps=8, ra_steps=8,
        )
        r = optimize_measurements(pts, ub=250.0, constraints=c)
        assert r.pareto_front
        refines = []
        monkeypatch.setattr(optimizer_refine, "refine_optimum",
                            lambda *a, **k: refines.append(1))
        refined = refine_pareto_front(
            r.pareto_front, points=pts, model=None, constraints=c,
            cancelled=lambda: True,
        )
        assert refines == []
        key = lambda p: (p.ug1, p.ra, p.thd, p.pout_mw)  # noqa: E731
        assert sorted(map(key, refined)) == sorted(map(key, r.pareto_front))

    def test_refine_pareto_progress_callback(self):
        """Progress callback is called for each refined point."""
        pts = _make_triode_points()
        c = OptimizerConstraints(
            ug1_range=(-9.0, -3.0), ra_range=(3.0, 20.0),
            ug1_steps=8, ra_steps=8,
        )
        r = optimize_measurements(pts, ub=250.0, constraints=c)
        assert r.pareto_front

        progress_calls = []
        refine_pareto_front(
            r.pareto_front, points=pts, model=None, constraints=c,
            on_progress=lambda cur, tot: progress_calls.append((cur, tot)),
        )
        assert len(progress_calls) > 0
        # Last call should have current == total
        assert progress_calls[-1][0] == progress_calls[-1][1]

    def test_refine_pareto_max_points(self):
        """When Pareto front is large, only max_points are refined."""
        pts = _make_triode_points()
        c = OptimizerConstraints(
            ug1_range=(-9.0, -3.0), ra_range=(3.0, 20.0),
            ug1_steps=10, ra_steps=10,
        )
        r = optimize_measurements(pts, ub=250.0, constraints=c)

        progress_calls = []
        refine_pareto_front(
            r.pareto_front, points=pts, model=None, constraints=c,
            max_points=3,
            on_progress=lambda cur, tot: progress_calls.append((cur, tot)),
        )
        assert progress_calls
        assert progress_calls[0][1] <= 3


# ═══════════════════════════════════════════════════════════════════
#  Circuit topology support
# ═══════════════════════════════════════════════════════════════════


class TestCircuitTopology:
    """Optimizer correctly uses different load lines per circuit type."""

    def test_se_resistive_default(self, monkeypatch):
        """No circuit named: a stage with a resistor, ResistiveLoadLine."""
        seen = self._spy_load_line_types(monkeypatch)
        pts = _make_triode_points()
        c = OptimizerConstraints(
            ug1_range=(-9.0, -3.0), ra_range=(3.0, 20.0),
            ug1_steps=5, ra_steps=5,
        )
        r = optimize_measurements(pts, ub=250.0, constraints=c)
        assert r.error is None
        assert r.best is not None
        assert seen == {"ResistiveLoadLine"}

    @staticmethod
    def _spy_load_line_types(monkeypatch):
        """Call-site vs function: the trio's docstrings promise
        "uses XxxLoadLine" but the actual line type went unchecked —
        collect the set of types the optimizer really builds."""
        import lm19.optimizer_point as opt_mod
        seen: set = set()
        orig = opt_mod._make_load_line

        def spy(ub_v, ra_v, cons, *windings):
            ll = orig(ub_v, ra_v, cons, *windings)
            seen.add(type(ll).__name__)
            return ll

        monkeypatch.setattr(opt_mod, "_make_load_line", spy)
        return seen

    def test_se_transformer(self, monkeypatch):
        """circuit='se_xfmr' uses TransformerLoadLine."""
        seen = self._spy_load_line_types(monkeypatch)
        pts = _make_triode_points()
        c = OptimizerConstraints(
            circuit=CIRCUIT_SE_XFMR, ra_dc=0.05,
            ug1_range=(-9.0, -3.0), ra_range=(3.0, 20.0),
            ug1_steps=5, ra_steps=5,
        )
        r = optimize_measurements(pts, ub=250.0, constraints=c)
        assert r.error is None
        assert r.best is not None
        assert seen == {"TransformerLoadLine"}

    def test_cathode_follower(self, monkeypatch):
        """circuit='cf' uses CathodeFollowerLoadLine."""
        seen = self._spy_load_line_types(monkeypatch)
        pts = _make_triode_points()
        c = OptimizerConstraints(
            circuit=CIRCUIT_CF, cf_rk=10.0, cf_rl=10.0,
            ug1_range=(-9.0, -3.0), ra_range=(3.0, 20.0),
            ug1_steps=5, ra_steps=5,
        )
        r = optimize_measurements(pts, ub=250.0, constraints=c)
        assert r.error is None
        assert r.best is not None
        assert seen == {"CathodeFollowerLoadLine"}

    def test_se_xfmr_produces_results(self):
        """The anode of a transformer stage rests at the supply, less the drop
        of its current in the winding: 50 ohms here."""
        pts = _make_triode_points()
        c = OptimizerConstraints(
            circuit=CIRCUIT_SE_XFMR, ra_dc=0.05,
            ug1_range=(-9.0, -6.0), ra_range=(5.0, 15.0),
            ug1_steps=3, ra_steps=5,
        )
        r = optimize_measurements(pts, ub=250.0, constraints=c)
        assert r.error is None
        assert r.best is not None
        assert len({(pt.ug1, pt.ra) for pt in r.grid_points}) == 15
        for pt in r.grid_points:
            assert pt.ua_0 == pytest.approx(250.0 - 0.05 * pt.ia_0, abs=1e-6)
            assert 0.0 < pt.thd < MAX_SANE_THD or (pt.thd == 0.0 and pt.hd3 is None)

    def test_cf_vs_se_differ(self):
        """CF and SE give different results."""
        pts = _make_triode_points()
        base = dict(ug1_range=(-9.0, -3.0), ra_range=(5.0, 15.0),
                    ug1_steps=5, ra_steps=5)
        r_se = optimize_measurements(pts, ub=250.0,
                                     constraints=OptimizerConstraints(circuit=CIRCUIT_SE, **base))
        r_cf = optimize_measurements(pts, ub=250.0,
                                     constraints=OptimizerConstraints(circuit=CIRCUIT_CF,
                                                                      cf_rk=5.0, cf_rl=10.0,
                                                                      **base))
        assert r_se.best is not None and r_cf.best is not None
        # The docstring promises CF and SE differ — actually verify it instead
        # of only checking both produced a result.
        assert (r_se.best.thd, r_se.best.pout_mw) != (r_cf.best.thd, r_cf.best.pout_mw), \
            "CF and SE optimizers produced identical best — circuit type not applied"

    def test_model_with_transformer(self, monkeypatch):
        """Model path also respects circuit type."""
        import lm19.optimizer_point as opt_mod
        seen: set = set()
        orig = opt_mod._make_load_line

        def spy(ub_v, ra_v, cons, *windings):
            ll = orig(ub_v, ra_v, cons, *windings)
            seen.add(type(ll).__name__)
            return ll

        monkeypatch.setattr(opt_mod, "_make_load_line", spy)
        model, pts = quick_triode("12AU7")
        ug1_vals = sorted({round(p["ug1"], 1) for p in pts})
        c = OptimizerConstraints(
            circuit=CIRCUIT_SE_XFMR, ra_dc=0.05,
            ug1_range=(-15.0, -3.0), ra_range=(5.0, 20.0),
            ug1_steps=3, ra_steps=3,
            ub_range=(200.0, 300.0), ub_steps=2,
        )
        r = optimize_model(model, c, ug1_values=ug1_vals)
        assert r.error is None
        assert r.best is not None
        assert seen == {"TransformerLoadLine"}


class TestCircuitPhysicalSanity:
    """Physical sanity checks for all circuit types on real tube data."""

    def test_se_12au7_thd_sane(self):
        _, pts = quick_triode("12AU7")
        c = OptimizerConstraints(
            circuit=CIRCUIT_SE,
            ug1_range=(-15.0, -3.0), ra_range=(5.0, 30.0),
            ug1_steps=8, ra_steps=8, pa_max_w=2.75,
            pout_min_w=0.05,
        )
        r = optimize_measurements(pts, ub=250.0, constraints=c)
        assert r.best is not None
        assert r.best.thd < MAX_SANE_THD
        assert r.best.pout_mw > 0

    def test_se_xfmr_12au7_thd_sane(self):
        _, pts = quick_triode("12AU7")
        c = OptimizerConstraints(
            circuit=CIRCUIT_SE_XFMR, ra_dc=0.05,
            ug1_range=(-15.0, -3.0), ra_range=(5.0, 30.0),
            ug1_steps=8, ra_steps=8, pa_max_w=2.75,
            pout_min_w=0.05,
        )
        r = optimize_measurements(pts, ub=250.0, constraints=c)
        assert r.best is not None
        assert r.best.thd < MAX_SANE_THD
        assert r.best.pout_mw > 0

    def test_cf_12au7_thd_sane(self):
        _, pts = quick_triode("12AU7")
        c = OptimizerConstraints(
            circuit=CIRCUIT_CF, cf_rk=10.0, cf_rl=10.0,
            ug1_range=(-15.0, -3.0), ra_range=(5.0, 30.0),
            ug1_steps=8, ra_steps=8,
        )
        r = optimize_measurements(pts, ub=250.0, constraints=c)
        assert r.best is not None
        assert r.best.thd < MAX_SANE_THD

    def test_se_el84_pentode_thd_sane(self):
        _, pts = quick_pentode("EL84")
        c = OptimizerConstraints(
            circuit=CIRCUIT_SE,
            ug1_range=(-10.0, -4.0), ra_range=(2.0, 8.0),
            ug1_steps=6, ra_steps=6, pa_max_w=12.0,
        )
        r = optimize_measurements(pts, ub=300.0, constraints=c, ug2_filter=250.0)
        assert r.best is not None
        assert r.best.thd < MAX_SANE_THD
        assert r.best.pout_mw > 0

    def test_se_xfmr_el84_pentode_thd_sane(self):
        """(Its anode swings above the supply: the curves go on a hundred
        volts past it.)"""
        _, pts = quick_pentode("EL84")
        c = OptimizerConstraints(
            circuit=CIRCUIT_SE_XFMR, ra_dc=0.1,
            ug1_range=(-10.0, -4.0), ra_range=(2.0, 8.0),
            ug1_steps=6, ra_steps=6, pa_max_w=12.0,
        )
        r = optimize_measurements(pts, ub=200.0, constraints=c, ug2_filter=250.0)
        assert r.best is not None
        assert r.best.thd < MAX_SANE_THD

    def test_model_se_xfmr_12au7_sane(self):
        model, pts = quick_triode("12AU7")
        ug1_vals = sorted({round(p["ug1"], 1) for p in pts})
        c = OptimizerConstraints(
            circuit=CIRCUIT_SE_XFMR, ra_dc=0.05,
            ug1_range=(-15.0, -3.0), ra_range=(5.0, 25.0),
            ug1_steps=4, ra_steps=4,
            ub_range=(200.0, 300.0), ub_steps=2,
        )
        r = optimize_model(model, c, ug1_values=ug1_vals)
        assert r.best is not None
        assert r.best.thd < MAX_SANE_THD

    def test_all_circuits_pout_positive(self):
        """Pout > 0 for all supported circuit types (SE, SE_XFMR, CF)."""
        _, pts = quick_triode("12AU7")
        base = dict(ug1_range=(-12.0, -4.0), ra_range=(5.0, 20.0),
                    ug1_steps=5, ra_steps=5, pout_min_w=0.01)
        for circuit, extra in [
            (CIRCUIT_SE, {}),
            (CIRCUIT_SE_XFMR, {"ra_dc": 0.05}),
            (CIRCUIT_CF, {"cf_rk": 10.0, "cf_rl": 10.0}),
        ]:
            c = OptimizerConstraints(circuit=circuit, **extra, **base)
            r = optimize_measurements(pts, ub=250.0, constraints=c)
            assert r.best is not None, f"{circuit}: no best point"
            assert r.best.pout_mw > 0, f"{circuit}: Pout should be positive"


# ═══════════════════════════════════════════════════════════════════
#  Push-Pull optimizer
# ═══════════════════════════════════════════════════════════════════

class TestOptimizePP:
    """Tests for optimize_pp — push-pull specific optimizer."""

    def test_pp_basic_triode_matched(self):
        """PP optimizer produces results for matched triode pair."""
        _, pts = quick_triode("12AU7")
        c = OptimizerConstraints(
            circuit=CIRCUIT_PP, pp_raa=8.0,
            ug1_range=(-15.0, -3.0), ra_range=(4.0, 16.0),
            ug1_steps=6, ra_steps=6,
        )
        r = optimize_pp(pts, ub=250.0, constraints=c)
        assert r.error is None
        assert r.best is not None
        assert r.best.thd > 0
        assert r.best.pout_mw > 0

    def test_pp_pentode_matched(self, monkeypatch):
        """PP optimizer works for pentode (EL84) with Ug2 filter."""
        # Call-site: "with Ug2 filter" — the filter must reach
        # its real consumer, the curves the pair is solved on. OptPoint.ug2
        # additionally carries the resolved screen voltage (metadata for
        # status/Top-N/apply; computationally inert).
        surfaces = calls_of(monkeypatch, optimizer_point, "build_pair_surfaces")
        _, pts = quick_pentode("EL84")
        c = OptimizerConstraints(
            circuit=CIRCUIT_PP, pp_raa=8.0,
            ug1_range=(-10.0, -4.0), ra_range=(4.0, 12.0),
            ug1_steps=5, ra_steps=5, pa_max_w=12.0,
        )
        r = optimize_pp(pts, ub=300.0, constraints=c, ug2_filter=250.0)
        assert r.error is None
        assert r.best is not None
        assert r.best.valid
        assert 0.0 < r.best.thd < MAX_SANE_THD
        assert r.best.pout_mw > 0.0
        assert {call["ug2_filter"] for call in surfaces} == {250.0}
        assert r.best.ug2 == 250.0    # resolved screen stored on point

    def test_pp_pareto_front(self):
        """PP optimizer produces Pareto front."""
        _, pts = quick_triode("12AU7")
        c = OptimizerConstraints(
            circuit=CIRCUIT_PP, pp_raa=8.0,
            ug1_range=(-15.0, -5.0), ra_range=(4.0, 16.0),
            ug1_steps=8, ra_steps=8,
        )
        r = optimize_pp(pts, ub=250.0, constraints=c)
        assert len(r.pareto_front) >= 1
        assert all(p.valid for p in r.pareto_front)
        assert all(0.0 < p.thd < MAX_SANE_THD for p in r.pareto_front)

    def test_pp_swing_sweep(self):
        """PP optimizer with swing sweep produces varied swing values."""
        _, pts = quick_triode("12AU7")
        c = OptimizerConstraints(
            circuit=CIRCUIT_PP, pp_raa=8.0,
            ug1_range=(-12.0, -5.0), ra_range=(5.0, 12.0),
            ug1_steps=5, ra_steps=5, swing_steps=3,
        )
        r = optimize_pp(pts, ub=250.0, constraints=c)
        swept = _swept_places(r.grid_points, steps=3)
        assert len(swept) == TOP_N_FOR_SWING
        assert max(len(swings) for swings in swept.values()) == 3

    def test_pp_ra_means_raa(self):
        """Ra in PP results is Ra_aa (anode-to-anode), not per-tube: the
        output of every point is the one worked out with it so."""
        c = OptimizerConstraints(
            circuit=CIRCUIT_PP, pp_raa=8.0,
            ug1_range=(-10.0, -6.0), ra_range=(4.0, 16.0),   # on its curves
            ug1_steps=3, ra_steps=5,
        )
        r = optimize_pp(_flat_tube_points(), ub=250.0, constraints=c)
        assert {pt.ra for pt in r.grid_points} == {4.0, 7.0, 10.0, 13.0, 16.0}
        for pt in r.grid_points:
            assert pt.pout_mw == pytest.approx(
                2.0 * pt.half_swing ** 2 * pt.ra, rel=1e-6)

    def test_pp_pa_max_constraint(self):
        """The same for a pair: a limit inside the grid holds the front."""
        _, pts = quick_triode("12AU7")
        grid = dict(circuit=CIRCUIT_PP, pp_raa=8.0, ug1_range=(-12.0, -5.0),
                    ra_range=(5.0, 12.0), ug1_steps=5, ra_steps=5)
        free = optimize_pp(pts, ub=250.0, constraints=OptimizerConstraints(**grid))
        powers = sorted(p.pa_mw / 1000.0 for p in free.grid_points)
        limit = powers[len(powers) // 2]
        held = optimize_pp(pts, ub=250.0,
                           constraints=OptimizerConstraints(pa_max_w=limit, **grid))
        above = [p for p in held.grid_points if p.pa_mw / 1000.0 > limit]
        assert above and not any(p.valid for p in above)
        assert held.pareto_front
        assert all(p.pa_mw / 1000.0 <= limit for p in held.pareto_front)


class TestPPPhysicalSanity:
    """Physical sanity for PP optimizer on real tube data."""

    def test_pp_12au7_thd_sane(self):
        _, pts = quick_triode("12AU7")
        c = OptimizerConstraints(
            circuit=CIRCUIT_PP, pp_raa=10.0,
            ug1_range=(-15.0, -3.0), ra_range=(5.0, 20.0),
            ug1_steps=8, ra_steps=8,
        )
        r = optimize_pp(pts, ub=250.0, constraints=c)
        assert r.best is not None
        assert r.best.thd < MAX_SANE_THD
        assert r.best.pout_mw > 0

    def test_pp_el84_thd_sane(self):
        _, pts = quick_pentode("EL84")
        c = OptimizerConstraints(
            circuit=CIRCUIT_PP, pp_raa=8.0,
            ug1_range=(-10.0, -4.0), ra_range=(4.0, 12.0),
            ug1_steps=6, ra_steps=6, pa_max_w=12.0,
        )
        r = optimize_pp(pts, ub=300.0, constraints=c, ug2_filter=250.0)
        assert r.best is not None
        assert r.best.thd < MAX_SANE_THD

    def test_pp_pout_higher_than_se(self):
        """PP should generally deliver more power than SE for same tube.

        Use target=max_pout for a fair comparison — with target=min_thd,
        optimizer finds tiny-swing degenerate points (especially for PP
        matched pair where HD2 cancels by symmetry, pushing min-THD
        toward swing→0).
        """
        _, pts = quick_triode("12AU7")
        common = dict(
            target=OPT_TARGET_MAX_POUT,
            ug1_range=(-15.0, -3.0), ra_range=(5.0, 20.0),
            ug1_steps=8, ra_steps=8,
        )
        c_se = OptimizerConstraints(circuit=CIRCUIT_SE, **common)
        c_pp = OptimizerConstraints(circuit=CIRCUIT_PP, pp_raa=10.0, **common)
        r_se = optimize_measurements(pts, ub=250.0, constraints=c_se)
        r_pp = optimize_pp(pts, ub=250.0, constraints=c_pp)
        # Both runs must find an operating point (an `if ...best:`
        # guard here would turn the test into a silent skip).
        assert r_se.best is not None
        assert r_pp.best is not None
        # PP Pout must be a MULTIPLE of SE
        assert r_pp.best.pout_mw > r_se.best.pout_mw * _PP_OVER_SE_MIN_RATIO, (
            f"PP Pout={r_pp.best.pout_mw:.0f} mW not above SE "
            f"{r_se.best.pout_mw:.0f} mW × {_PP_OVER_SE_MIN_RATIO}"
        )

    def test_pp_matched_hd2_near_zero(self):
        """Matched pair: HD2 should be very low (even harmonic cancellation)."""
        _, pts = quick_triode("12AU7")
        c = OptimizerConstraints(
            circuit=CIRCUIT_PP, pp_raa=10.0,
            ug1_range=(-12.0, -5.0), ra_range=(6.0, 14.0),
            ug1_steps=6, ra_steps=6,
        )
        r = optimize_pp(pts, ub=250.0, constraints=c)
        assert r.best is not None
        # In a perfectly matched pair, HD2 should be < 0.1%
        # Allow some tolerance for numerical precision
        assert r.best.hd2 < 0.5, f"Matched PP HD2={r.best.hd2:.3f}% too high"

    def test_pp_all_points_thd_sane(self):
        """All grid points in PP should have sane THD."""
        _, pts = quick_triode("12AU7")
        c = OptimizerConstraints(
            circuit=CIRCUIT_PP, pp_raa=8.0,
            ug1_range=(-12.0, -5.0), ra_range=(5.0, 15.0),
            ug1_steps=5, ra_steps=5,
        )
        r = optimize_pp(pts, ub=250.0, constraints=c)
        assert len({(pt.ug1, pt.ra) for pt in r.grid_points}) == 25
        for pt in r.grid_points:
            assert 0.0 < pt.thd < MAX_SANE_THD, f"PP Ug1={pt.ug1:.1f} Ra_aa={pt.ra:.1f} THD={pt.thd:.1f}%"
            assert pt.pout_mw > 0


# ═══════════════════════════════════════════════════════════════════
#  _make_load_line unit tests
# ═══════════════════════════════════════════════════════════════════

class TestMakeLoadLine:

    def test_se_returns_resistive(self):
        from lm19.amplifier import ResistiveLoadLine
        c = OptimizerConstraints(circuit=CIRCUIT_SE)
        ll = _make_load_line(250, 10.0, c)
        assert isinstance(ll, ResistiveLoadLine)

    def test_se_xfmr_returns_transformer(self):
        from lm19.amplifier import TransformerLoadLine
        c = OptimizerConstraints(circuit=CIRCUIT_SE_XFMR, ra_dc=0.1)
        ll = _make_load_line(250, 10.0, c)
        assert isinstance(ll, TransformerLoadLine)
        assert ll.ra_dc == 0.1
        assert ll.ra_ac == 10.0

    def test_cf_returns_cathode_follower(self):
        from lm19.amplifier import CathodeFollowerLoadLine
        c = OptimizerConstraints(circuit=CIRCUIT_CF, cf_rk=5.0, cf_rl=8.0)
        ll = _make_load_line(250, 8.0, c)
        assert isinstance(ll, CathodeFollowerLoadLine)
        assert ll.rk == 5.0

    def test_pp_returns_pushpull(self):
        from lm19.amplifier import PushPullLoadLine
        c = OptimizerConstraints(circuit=CIRCUIT_PP, pp_raa=10.0)
        ll = _make_load_line(250, 10.0, c)
        assert isinstance(ll, PushPullLoadLine)
        assert ll.ra_aa == 10.0

    def test_pp_propagates_ra_dc(self):
        """pp_ra_dc from constraints flows into PushPullLoadLine."""
        from lm19.amplifier import PushPullLoadLine
        c = OptimizerConstraints(circuit=CIRCUIT_PP, pp_raa=10.0, pp_ra_dc=0.25)
        ll = _make_load_line(250, 10.0, c)
        assert isinstance(ll, PushPullLoadLine)
        assert ll.ra_dc == 0.25

    def test_pp_default_ra_dc(self):
        """Default pp_ra_dc preserved when not set explicitly."""
        from lm19.amplifier import PushPullLoadLine
        c = OptimizerConstraints(circuit=CIRCUIT_PP, pp_raa=10.0)  # no pp_ra_dc
        ll = _make_load_line(250, 10.0, c)
        assert ll.ra_dc == 0.1   # OptimizerConstraints default


class TestResolveUlTaps:
    """_resolve_ul_taps maps UI mode + state to a sorted list of fractions."""

    def test_off_returns_manual(self):
        from lm19.optimizer import _resolve_ul_taps
        c = OptimizerConstraints(ul_tap_mode=TAP_SWEEP_OFF, ul_tap_manual=0.43)
        assert _resolve_ul_taps(c) == [0.43]

    def test_off_default_is_zero(self):
        from lm19.optimizer import _resolve_ul_taps
        c = OptimizerConstraints()  # mode=off, manual=0
        assert _resolve_ul_taps(c) == [0.0]

    def test_presets_all_enabled(self):
        from lm19.optimizer import _resolve_ul_taps
        c = OptimizerConstraints(
            ul_tap_mode=TAP_SWEEP_PRESETS,
            ul_tap_presets=(0.0, 0.20, 0.35, 0.43, 0.50, 1.0),
            ul_tap_presets_enabled=(True, True, True, True, True, True),
        )
        result = _resolve_ul_taps(c)
        assert result == [0.0, 0.20, 0.35, 0.43, 0.50, 1.0]

    def test_presets_some_disabled(self):
        from lm19.optimizer import _resolve_ul_taps
        c = OptimizerConstraints(
            ul_tap_mode=TAP_SWEEP_PRESETS,
            ul_tap_presets=(0.0, 0.20, 0.43, 1.0),
            ul_tap_presets_enabled=(True, False, True, False),
        )
        assert _resolve_ul_taps(c) == [0.0, 0.43]

    def test_custom_range(self):
        from lm19.optimizer import _resolve_ul_taps
        c = OptimizerConstraints(
            ul_tap_mode=TAP_SWEEP_CUSTOM,
            ul_tap_range=(0.0, 1.0),
            ul_tap_steps=5,
        )
        result = _resolve_ul_taps(c)
        assert result == [0.0, 0.25, 0.5, 0.75, 1.0]

    def test_custom_range_clamped(self):
        from lm19.optimizer import _resolve_ul_taps
        c = OptimizerConstraints(
            ul_tap_mode=TAP_SWEEP_CUSTOM,
            ul_tap_range=(-0.1, 1.5),  # out of [0,1]
            ul_tap_steps=3,
        )
        result = _resolve_ul_taps(c)
        # Clamped to [0,1] then 3 equal steps: 0, 0.5, 1
        assert result == [0.0, 0.5, 1.0]

    def test_presets_custom_union(self):
        from lm19.optimizer import _resolve_ul_taps
        c = OptimizerConstraints(
            ul_tap_mode=TAP_SWEEP_PRESETS_CUSTOM,
            ul_tap_presets=(0.0, 0.43, 1.0),
            ul_tap_presets_enabled=(True, True, True),
            ul_tap_range=(0.10, 0.50),
            ul_tap_steps=3,
        )
        # Presets: {0, 0.43, 1.0}; Custom: {0.10, 0.30, 0.50}
        # Union sorted: [0.0, 0.10, 0.30, 0.43, 0.50, 1.0]
        result = _resolve_ul_taps(c)
        assert result == [0.0, 0.10, 0.30, 0.43, 0.50, 1.0]

    def test_presets_none_enabled(self):
        from lm19.optimizer import _resolve_ul_taps
        c = OptimizerConstraints(
            ul_tap_mode=TAP_SWEEP_PRESETS,
            ul_tap_presets=(0.0, 0.43),
            ul_tap_presets_enabled=(False, False),  # none
        )
        # Empty → fall back to [0.0]
        assert _resolve_ul_taps(c) == [0.0]


class TestOptimizerUlSweepPP:
    """End-to-end: optimize_pp respects ul_tap_mode and produces points
    with varied OptPoint.ul_tap when sweeping."""

    @pytest.mark.timeout(60)
    def test_pp_off_mode_uses_manual_tap(self):
        """ul_tap_mode='off' with non-zero manual — single tap recorded
        on the points of the grid. (No swings are swept here: that they keep
        the tap of their point has a test of its own.)"""
        model, pts = quick_triode("12AU7")
        c = OptimizerConstraints(
            circuit=CIRCUIT_PP, pp_raa=10.0,
            ug1_range=(-12.0, -5.0), ra_range=(6.0, 14.0),
            ug1_steps=3, ra_steps=3, swing_steps=1,
            hd_method=HD_METHOD_DFT,
            ul_tap_mode=TAP_SWEEP_OFF,
            ul_tap_manual=0.43,
        )
        r = optimize_pp(pts, ub=250.0, constraints=c, model=model)
        assert r.grid_points
        taps = {round(p.ul_tap, 2) for p in r.grid_points}
        assert taps == {0.43}, f"Expected single tap 0.43, got {taps}"

    @pytest.mark.timeout(60)
    def test_pp_presets_mode_produces_multiple_taps(self):
        """ul_tap_mode='presets' with model + DFT yields points at each tap.
        DFT is slow (~100ms/eval), so we use a tiny 2×2 grid + swing_steps=1."""
        model, pts = quick_triode("12AU7")
        c = OptimizerConstraints(
            circuit=CIRCUIT_PP, pp_raa=10.0,
            ug1_range=(-12.0, -5.0), ra_range=(8.0, 10.0),
            ug1_steps=2, ra_steps=2, swing_steps=1,
            hd_method=HD_METHOD_DFT,
            ul_tap_mode=TAP_SWEEP_PRESETS,
            ul_tap_presets=(0.0, 0.43, 1.0),
            ul_tap_presets_enabled=(True, True, True),
        )
        r = optimize_pp(pts, ub=250.0, constraints=c, model=model)
        taps = {round(p.ul_tap, 2) for p in r.grid_points}
        # All three taps should appear (some grid points may fail per tap)
        assert taps == {0.0, 0.43, 1.0}, f"Expected {{0,0.43,1}}, got {taps}"

    @pytest.mark.timeout(60)
    def test_refine_optimum_preserves_ul_tap(self):
        """refine_optimum must wrap model with the input point's tap →
        scipy refines around same UL config, not silently fall back to
        pentode. Without this fix, grid winner with tap=43% would get
        refined as if pentode."""
        from lm19.optimizer import refine_optimum
        model, pts = quick_triode("12AU7")
        c = OptimizerConstraints(
            circuit=CIRCUIT_PP, pp_raa=10.0,
            ug1_range=(-12.0, -5.0), ra_range=(8.0, 10.0),
            ug1_steps=2, ra_steps=2, swing_steps=1,
            hd_method=HD_METHOD_DFT,
            ul_tap_mode=TAP_SWEEP_PRESETS,
            ul_tap_presets=(0.43,),
            ul_tap_presets_enabled=(True,),
        )
        r = optimize_pp(pts, ub=250.0, constraints=c, model=model)
        assert r.best is not None
        assert abs(r.best.ul_tap - 0.43) < 0.01
        ref = refine_optimum(r.best, points=pts, model=model, constraints=c)
        assert ref is not None
        assert abs(ref.ul_tap - 0.43) < 0.01, (
            f"Refine lost UL tap: was 0.43, got {ref.ul_tap}"
        )

    @pytest.mark.timeout(120)
    def test_pp_swing_sweep_preserves_ul_tap(self):
        """Phase 2 swing sweep groups top-N points by ul_tap and uses
        per-group wrapped model. Without grouping, swing variants of a
        tap=43% point would silently revert to pentode (tap=0)."""
        model, pts = quick_triode("12AU7")
        c = OptimizerConstraints(
            circuit=CIRCUIT_PP, pp_raa=10.0,
            ug1_range=(-12.0, -5.0), ra_range=(8.0, 10.0),
            ug1_steps=2, ra_steps=2, swing_steps=3,   # >1 to trigger sweep
            hd_method=HD_METHOD_DFT,
            ul_tap_mode=TAP_SWEEP_PRESETS,
            ul_tap_presets=(0.0, 0.43, 1.0),
            ul_tap_presets_enabled=(True, True, True),
        )
        r = optimize_pp(pts, ub=250.0, constraints=c, model=model)
        # All UL taps must appear among grid points (swing variants too).
        # Without grouping, swing sweep would only emit tap=0 variants.
        taps = {round(p.ul_tap, 2) for p in r.grid_points}
        assert taps == {0.0, 0.43, 1.0}, (
            f"Swing sweep dropped UL taps. Expected {{0,0.43,1}}, got {taps}"
        )
        # The swing variants of a grid point carry its tap: beside the point
        # (Ug1, Ra) of the tap there are smaller swings of the same point.
        for tap in (0.43, 1.0):
            swings_of: Dict[Tuple[float, float], set] = {}
            for p in r.grid_points:
                if abs(p.ul_tap - tap) < 0.01:
                    swings_of.setdefault((p.ug1, p.ra), set()).add(
                        round(p.half_swing, 2))
            assert swings_of, tap
            assert any(len(swings) >= 2 for swings in swings_of.values()), (
                tap, swings_of)

    def test_pp_ul_skipped_on_measured_curves(self):
        """The curves of a scan were taken at a screen that stood still: read
        off them, without a model, a pair has no tap to sweep, and only the
        manual one is run."""
        _, pts = quick_triode("12AU7")
        c = OptimizerConstraints(
            circuit=CIRCUIT_PP, pp_raa=10.0,
            ug1_range=(-12.0, -5.0), ra_range=(8.0, 10.0),
            ug1_steps=2, ra_steps=2,
            hd_method=HD_METHOD_5POINT,
            ul_tap_mode=TAP_SWEEP_PRESETS,
            ul_tap_presets=(0.0, 0.43, 1.0),
            ul_tap_presets_enabled=(True, True, True),
            ul_tap_manual=0.0,
        )
        r = optimize_pp(pts, ub=250.0, constraints=c)  # no model
        taps = {round(p.ul_tap, 2) for p in r.grid_points}
        # Only manual tap (0.0) used, not the presets
        assert taps == {0.0}, f"Expected only manual tap, got {taps}"

    @pytest.mark.timeout(180)
    def test_el84_pp_ul_dft_documented_ordering(self):
        """EL84 PP @ Ub=250V, Ra_aa=8k via DFT optimizer: pentode/UL/triode
        modes should produce the documented physical ordering — pentode
        peaks Pout, triode lowest, UL mid. Verifies the integration of
        Phase 1 grid → Phase 2 swing → Phase 3 refine through optimize_pp()
        with hd_method='dft' and a fixed UL tap. Synthetic Koren EL84
        over-predicts Ia in triode mode compared to the datasheet, so we
        use a relaxed Pa ceiling and lower Ub instead of trying to match
        exact Pout numbers.

        target=max_pout: the documented ordering is a MAX-POWER claim;
        with 'balanced' each tap's best lands on a different swing (the
        min-THD pull picks tiny swings) and cross-tap Pout comparison is
        apples-to-oranges."""
        model, pts = quick_pentode("EL84")
        results = {}
        for tap_label, tap in ((TOPOLOGY_PENTODE, 0.0), ("ul43", 0.43), (TOPOLOGY_TRIODE, 1.0)):
            c = OptimizerConstraints(
                target=OPT_TARGET_MAX_POUT, circuit=CIRCUIT_PP, pp_raa=8.0,
                ug1_range=(-12.0, -8.0), ra_range=(6.0, 10.0),
                ug1_steps=3, ra_steps=3, swing_steps=2,
                pa_max_w=18.0,  # relaxed for synthetic Koren triode-mode bias
                hd_method=HD_METHOD_DFT,
                ul_tap_mode=TAP_SWEEP_OFF,
                ul_tap_manual=tap,
            )
            r = optimize_pp(pts, ub=250.0, constraints=c,
                            ug2_filter=250.0, model=model)
            assert r.error is None, f"{tap_label}: {r.error}"
            assert r.best is not None, f"{tap_label}: no best point"
            # Each best point must respect ul_tap and use DFT path
            assert abs(r.best.ul_tap - tap) < 0.01
            assert r.best.hd_method == HD_METHOD_DFT_PP
            # Physical sanity: THD < MAX_SANE_THD, Pout > 0
            assert r.best.thd < MAX_SANE_THD, (
                f"{tap_label}: THD={r.best.thd:.2f}% over sane bound"
            )
            assert r.best.hd2 < _HD_MAX_PCT_PP
            assert r.best.hd3 < _HD_MAX_PCT_PP
            assert r.best.pout_mw > 0
            assert r.best.pout_mw < _EL84_PP_POUT_MAX_MW, (
                f"{tap_label}: Pout={r.best.pout_mw:.0f}mW exceeds EL84 PP ceiling"
            )
            results[tap_label] = r.best
        # Documented ordering (Williamson, Mullard, Brimar EL84 PP refs):
        # pentode delivers most power, triode the least, UL between.
        assert results["pentode"].pout_mw > results["ul43"].pout_mw, (
            f"Expected pentode > UL: pent={results['pentode'].pout_mw:.0f}mW "
            f"ul43={results['ul43'].pout_mw:.0f}mW"
        )
        assert results["ul43"].pout_mw > results["triode"].pout_mw, (
            f"Expected UL > triode: ul43={results['ul43'].pout_mw:.0f}mW "
            f"triode={results['triode'].pout_mw:.0f}mW"
        )


# ═══════════════════════════════════════════════════════════════════
#  PP extended tests: mismatched pair, targets, edge cases, refine
# ═══════════════════════════════════════════════════════════════════

class TestPPExtended:

    def test_pp_mismatched_pair(self):
        """PP optimizer with two different tube datasets.

        Mismatched pair (12AU7 + 12AX7) must show HIGHER mean HD2 than a
        matched pair over the SAME grid points — even-harmonic cancellation
        is imperfect when the tubes differ.  Compared pointwise (not
        best-vs-best) because "best" lands on different operating points,
        and at the hottest bias the matched pair's own clipping asymmetry
        can locally exceed the mismatch residual.
        """
        _, pts_a = quick_triode("12AU7")
        _, pts_b = quick_triode("12AX7")  # different tube type
        c = OptimizerConstraints(
            circuit=CIRCUIT_PP, pp_raa=10.0,
            ug1_range=(-5.0, -1.0), ra_range=(5.0, 15.0),
            ug1_steps=4, ra_steps=4,
        )
        r_matched = optimize_pp(pts_a, ub=250.0, constraints=c)
        r = optimize_pp(pts_a, ub=250.0, constraints=c, points_b=pts_b)
        assert r.error is None
        assert r.best is not None
        assert r_matched.error is None
        # Mismatched pair has HIGHER HD2 than matched (even harmonic
        # cancellation is imperfect) — compared at identical grid keys.
        def _key(p: OptPoint) -> tuple:
            return (round(p.ug1, 3), round(p.ra, 3), round(p.half_swing, 3))
        hd2_matched = {_key(p): p.hd2 for p in r_matched.grid_points}
        hd2_mismatched = {_key(p): p.hd2 for p in r.grid_points}
        common = sorted(set(hd2_matched) & set(hd2_mismatched))
        assert len(common) >= _MIN_COMMON_PP_GRID_POINTS
        mean_matched = float(np.mean([hd2_matched[k] for k in common]))
        mean_mismatched = float(np.mean([hd2_mismatched[k] for k in common]))
        assert mean_mismatched > mean_matched * _MISMATCH_HD2_MEAN_RATIO, (
            f"mismatched mean HD2={mean_mismatched:.3f}% not above matched "
            f"{mean_matched:.3f}% × {_MISMATCH_HD2_MEAN_RATIO}"
        )

    def test_pp_target_max_pout(self):
        _, pts = quick_triode("12AU7")
        c = OptimizerConstraints(
            target=OPT_TARGET_MAX_POUT, circuit=CIRCUIT_PP, pp_raa=8.0,
            ug1_range=(-12.0, -5.0), ra_range=(5.0, 15.0),
            ug1_steps=6, ra_steps=6,
        )
        r = optimize_pp(pts, ub=250.0, constraints=c)
        assert r.best is not None
        valid = [p for p in r.grid_points if p.valid]
        max_pout = max(p.pout_mw for p in valid)
        assert r.best.pout_mw == pytest.approx(max_pout, abs=1.0)

    def test_pp_target_balanced(self):
        _, pts = quick_triode("12AU7")
        c = OptimizerConstraints(
            target=OPT_TARGET_BALANCED, circuit=CIRCUIT_PP, pp_raa=8.0,
            ug1_range=(-12.0, -5.0), ra_range=(5.0, 15.0),
            ug1_steps=6, ra_steps=6,
        )
        r = optimize_pp(pts, ub=250.0, constraints=c)
        assert r.best is not None
        assert r.best.thd < MAX_SANE_THD

    def test_pp_pout_min_constraint(self):
        _, pts = quick_triode("12AU7")
        c = OptimizerConstraints(
            pout_min_w=0.1, circuit=CIRCUIT_PP, pp_raa=10.0,
            ug1_range=(-12.0, -5.0), ra_range=(5.0, 15.0),
            ug1_steps=5, ra_steps=5,
        )
        r = optimize_pp(pts, ub=250.0, constraints=c)
        # a pair of 12AU7 gives 0.1 W on this grid: there is a best
        assert r.best is not None
        assert r.best.pout_mw >= 100.0

    def test_pp_empty_data(self):
        # Exact empty-input contract (twin of the SE variant).
        c = OptimizerConstraints(circuit=CIRCUIT_PP, pp_raa=8.0)
        r = optimize_pp([], ub=250.0, constraints=c)
        assert r.error == OPT_ERR_NO_VALID_POINTS
        assert r.best is None
        assert r.grid_points == []

    def test_pp_refine_optimum(self):
        """refine_optimum works for PP circuit."""
        _, pts = quick_triode("12AU7")
        c = OptimizerConstraints(
            circuit=CIRCUIT_PP, pp_raa=10.0,
            ug1_range=(-12.0, -5.0), ra_range=(5.0, 15.0),
            ug1_steps=5, ra_steps=5,
        )
        r = optimize_pp(pts, ub=250.0, constraints=c)
        assert r.best is not None
        refined = refine_optimum(
            r.best, points=pts, model=None, constraints=c,
        )
        # Should not crash; may or may not improve
        assert refined is not None
        assert refined.thd >= 0
        assert refined.thd < MAX_SANE_THD
        assert refined.pout_mw >= 0

    @pytest.mark.parametrize("power_w, pout_w, error", [
        (50.0, 0.0, OPT_ERR_NO_POINTS_WITHIN_CLASS_A), (50.0, 50.0, OPT_ERR_NO_POINTS_WITHIN_CONSTRAINTS),
        (0.0, 50.0, OPT_ERR_NO_POINTS_WITHIN_CONSTRAINTS)])
    def test_a_class_a_power_nothing_gives_is_the_reason(self, power_w, pout_w, error):
        """"All candidates exceed Pa max or fall below Pout min": neither had
        been asked for anything."""
        _, pts = quick_triode("12AU7")
        r = optimize_pp(pts, ub=250.0, constraints=OptimizerConstraints(
            circuit=CIRCUIT_PP, pp_raa=10.0, ug1_range=(-12.0, -5.0), ra_range=(5.0, 15.0),
            ug1_steps=4, ra_steps=4, pout_min_w=pout_w,
            class_a_power_mode=CLASS_A_POWER_ABSOLUTE, class_a_power_value=power_w))
        assert (r.best, r.error) == (None, error)
        assert r.grid_points and not any(point.valid or point.cap_only_fail for point in r.grid_points)

    @pytest.mark.parametrize("asked, unlike, method", [
        (HD_METHOD_AUTO, True, HD_METHOD_CHEBYSHEV_PP), (HD_METHOD_AUTO, False, HD_METHOD_DFT_PP),
        (HD_METHOD_5POINT, True, HD_METHOD_5POINT), (HD_METHOD_CHEBYSHEV, True, HD_METHOD_CHEBYSHEV_PP)])
    def test_a_pair_is_refined_by_the_method_of_its_grid(self, asked, unlike, method):
        """A model is of a pair alike. Two different tubes were ranked by
        Chebyshev and refined by five ordinates: "THD of 3 %" met at 2.98 was
        3.12 on the panel."""
        model, pts = quick_triode("12AU7")
        c = OptimizerConstraints(
            circuit=CIRCUIT_PP, pp_raa=10.0, hd_method=asked,
            ug1_range=(-12.0, -5.0), ra_range=(5.0, 15.0), ug1_steps=4, ra_steps=4)
        other = [dict(p, ia=0.8 * p["ia"]) for p in pts] if unlike else None
        r = optimize_pp(pts, ub=250.0, constraints=c, points_b=other, model=model)
        refined = refine_optimum(r.best, points=pts, points_b=other, model=model, constraints=c)
        assert r.best.hd_method == refined.hd_method == method

    def test_pp_refine_pareto_front(self):
        """refine_pareto_front works for PP circuit."""
        _, pts = quick_triode("12AU7")
        c = OptimizerConstraints(
            circuit=CIRCUIT_PP, pp_raa=10.0,
            ug1_range=(-12.0, -5.0), ra_range=(5.0, 15.0),
            ug1_steps=6, ra_steps=6,
        )
        r = optimize_pp(pts, ub=250.0, constraints=c)
        assert r.pareto_front
        refined = refine_pareto_front(
            r.pareto_front, points=pts, model=None,
            constraints=c, max_points=3,
        )
        assert len(refined) >= 1
        assert min(p.thd for p in refined) <=             min(p.thd for p in r.pareto_front) + 1e-9
        for rp in refined:
            assert 0.0 < rp.thd < MAX_SANE_THD
            assert rp.pout_mw > 0.0

    def test_hd_method_dispatch_5point_default(self):
        """Default hd_method='5point': every point of the grid is stamped so."""
        _, pts = quick_triode("12AU7")
        c = OptimizerConstraints(
            ug1_range=(-12.0, -5.0), ra_range=(5.0, 15.0),
            ug1_steps=4, ra_steps=4,
        )
        r = optimize_measurements(pts, ub=250.0, constraints=c)
        assert {pt.hd_method for pt in r.grid_points} == {HD_METHOD_5POINT}

    def test_hd_method_dispatch_chebyshev(self):
        """hd_method='chebyshev' produces Chebyshev-evaluated points."""
        _, pts = quick_triode("12AU7")
        c = OptimizerConstraints(
            ug1_range=(-12.0, -5.0), ra_range=(5.0, 15.0),
            ug1_steps=4, ra_steps=4,
            hd_method=HD_METHOD_CHEBYSHEV,
        )
        r = optimize_measurements(pts, ub=250.0, constraints=c)
        assert {pt.hd_method for pt in r.grid_points} == {HD_METHOD_CHEBYSHEV}

    @pytest.mark.timeout(60)
    def test_hd_method_dispatch_dft_with_model(self):
        """hd_method='dft' with model uses DFT throughout."""
        model, pts = quick_triode("12AU7")
        c = OptimizerConstraints(
            ug1_range=(-12.0, -5.0), ra_range=(5.0, 15.0),
            ug1_steps=3, ra_steps=3,
            hd_method=HD_METHOD_DFT,
        )
        r = optimize_measurements(pts, ub=250.0, constraints=c, model=model)
        assert r.warning is None  # DFT succeeded with model
        assert {pt.hd_method for pt in r.grid_points} == {HD_METHOD_DFT}

    def test_hd_method_dispatch_dft_fallback_no_model(self):
        """hd_method='dft' without model falls back to Chebyshev with warning."""
        _, pts = quick_triode("12AU7")
        c = OptimizerConstraints(
            ug1_range=(-12.0, -5.0), ra_range=(5.0, 15.0),
            ug1_steps=4, ra_steps=4,
            hd_method=HD_METHOD_DFT,
        )
        r = optimize_measurements(pts, ub=250.0, constraints=c)  # no model
        assert r.warning == OPT_WARN_DFT_NO_MODEL_FALLBACK
        assert {pt.hd_method for pt in r.grid_points} == {HD_METHOD_CHEBYSHEV}

    def test_hd_method_dispatch_auto_with_model(self):
        """hd_method='auto' with model: grid Chebyshev, refine DFT."""
        from lm19.optimizer import _resolve_methods
        grid, refine, _ = _resolve_methods(HD_METHOD_AUTO, has_model=True)
        assert grid == HD_METHOD_CHEBYSHEV
        assert refine == HD_METHOD_DFT

    def test_hd_method_dispatch_auto_no_model(self):
        """hd_method='auto' without model: Chebyshev throughout."""
        from lm19.optimizer import _resolve_methods
        grid, refine, _ = _resolve_methods(HD_METHOD_AUTO, has_model=False)
        assert grid == HD_METHOD_CHEBYSHEV
        assert refine == HD_METHOD_CHEBYSHEV

    def test_sparse_data_guard_blocks_fake_zero_thd_6p1p(self):
        """Real 6P1P pentode: best.thd > 0.05% with all methods.
        Without the sparse-data guard, 5-point would pick degenerate
        small-swing points reporting near-zero THD."""
        import json
        with open(_PROJECT_ROOT / "tests/spice_test_data/converted/pentode_6P1P_real.json") as f:
            pts = json.load(f)["points"]
        for hd_method in (HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV):
            c = OptimizerConstraints(
                target=OPT_TARGET_MIN_THD, circuit=CIRCUIT_SE,
                ug1_range=(-15.0, -7.0), ra_range=(2.0, 15.0),
                ug1_steps=6, ra_steps=6,
                pa_max_w=12.0,
                pout_min_w=0.05,
                hd_method=hd_method,
            )
            r = optimize_measurements(pts, ub=250.0, constraints=c, ug2_filter=99.0)
            assert r.best is not None, f"{hd_method}: no best point"
            assert r.best.thd > 0.05, (
                f"{hd_method}: best.thd={r.best.thd:.4f}% degenerate"
            )
            assert r.best.thd < MAX_SANE_THD

    def test_methods_agree_on_top_ranking_12au7(self):
        """Top-3 ranking by THD should be similar across HD methods on
        synthetic 12AU7 data (all methods detect the same low-distortion
        operating points within sane THD range)."""
        _, pts = quick_triode("12AU7")
        rankings = {}
        for hd_method in (HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV):
            c = OptimizerConstraints(
                target=OPT_TARGET_MIN_THD, circuit=CIRCUIT_SE,
                ug1_range=(-15.0, -3.0), ra_range=(5.0, 30.0),
                ug1_steps=6, ra_steps=6,
                pout_min_w=0.05,
                hd_method=hd_method,
            )
            r = optimize_measurements(pts, ub=250.0, constraints=c)
            # An empty pareto silently skipped the comparison
            # — both methods must produce a front.
            assert r.pareto_front, f"{hd_method}: empty pareto front"
            top = sorted(r.pareto_front, key=lambda p: p.thd)[:3]
            rankings[hd_method] = [(p.ug1, p.ra) for p in top]
        common = set(rankings["5point"]) & set(rankings["chebyshev"])
        assert len(common) > 0, f"5pt={rankings['5point']} vs cheb={rankings['chebyshev']}"

    def test_chebyshev_and_5point_agree_at_the_optimum(self):
        """A search for the least distortion finds the readings of a
        method that went wrong first: a figure a fraction of the stage's
        is the lowest on the grid. On real pentode data the optimum of
        each method stays within the agreement of the two methods."""
        import json
        with open(_PROJECT_ROOT / "tests/spice_test_data/converted/pentode_6P1P_real.json") as f:
            pts = json.load(f)["points"]
        thds = {}
        for hd_method in (HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV):
            c = OptimizerConstraints(
                target=OPT_TARGET_MIN_THD, circuit=CIRCUIT_SE,
                ug1_range=(-15.0, -7.0), ra_range=(2.0, 15.0),
                ug1_steps=8, ra_steps=8,
                pa_max_w=12.0,
                pout_min_w=0.05,
                hd_method=hd_method,
            )
            r = optimize_measurements(pts, ub=250.0, constraints=c, ug2_filter=99.0)
            assert r.best is not None, f"{hd_method}: no best point"
            thds[hd_method] = r.best.thd
        ratio = thds[HD_METHOD_CHEBYSHEV] / thds[HD_METHOD_5POINT]
        assert 1.0 / _METHODS_AGREE_RATIO < ratio < _METHODS_AGREE_RATIO, thds

    def test_pp_uses_5point_method_by_default(self):
        """PP grid points carry ``hd_method='5point'`` by default."""
        _, pts = quick_triode("12AU7")
        c = OptimizerConstraints(
            circuit=CIRCUIT_PP, pp_raa=10.0,
            ug1_range=(-12.0, -5.0), ra_range=(6.0, 14.0),
            ug1_steps=4, ra_steps=4,
            hd_method=HD_METHOD_5POINT,
        )
        r = optimize_pp(pts, ub=250.0, constraints=c)
        assert r.warning is None
        assert {pt.hd_method for pt in r.grid_points} == {HD_METHOD_5POINT}

    def test_pp_uses_chebyshev_pp_when_requested(self):
        """PP with hd_method='chebyshev' actually runs Chebyshev on composite."""
        _, pts = quick_triode("12AU7")
        c = OptimizerConstraints(
            circuit=CIRCUIT_PP, pp_raa=10.0,
            ug1_range=(-12.0, -5.0), ra_range=(6.0, 14.0),
            ug1_steps=4, ra_steps=4,
            hd_method=HD_METHOD_CHEBYSHEV,
        )
        r = optimize_pp(pts, ub=250.0, constraints=c)
        assert r.warning is None
        assert r.grid_points, "empty grid — vacuous label check"
        cheb_pts = [p for p in r.grid_points if p.hd_method == HD_METHOD_CHEBYSHEV_PP]
        assert len(cheb_pts) > 0, "PP Chebyshev should produce labeled points"

    @pytest.mark.timeout(60)
    def test_pp_uses_dft_pp_when_requested_with_model(self):
        """PP with hd_method='dft' + model uses DFT on composite."""
        model, pts = quick_triode("12AU7")
        c = OptimizerConstraints(
            circuit=CIRCUIT_PP, pp_raa=10.0,
            ug1_range=(-12.0, -5.0), ra_range=(6.0, 14.0),
            ug1_steps=3, ra_steps=3,
            hd_method=HD_METHOD_DFT,
        )
        r = optimize_pp(pts, ub=250.0, constraints=c, model=model)
        assert r.warning is None
        assert r.grid_points, "empty grid — vacuous label check"
        dft_pts = [p for p in r.grid_points if p.hd_method == HD_METHOD_DFT_PP]
        assert len(dft_pts) > 0, "PP DFT should produce labeled points"

    @pytest.mark.timeout(120)
    def test_pp_methods_physical_sanity_6p1p_real(self):
        """All PP methods produce sane THD on real 6P1P pentode data.
        DFT typically gives lowest THD (smooth model symmetry → HD2≈0,
        small HD3); Chebyshev/5-point may be higher due to data
        discretization. All must fall under MAX_SANE_THD_PCT and pass
        the sparse-data anti-degeneracy floor."""
        from lm19.constants import MODEL_TYPE_DEMPWOLF
        from tests._real_data import PENTODE_6P1P, real_fit, real_points
        pts = real_points(PENTODE_6P1P)
        model = real_fit(MODEL_TYPE_DEMPWOLF, PENTODE_6P1P,
                         TOPOLOGY_PENTODE).model

        for method in (HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV, HD_METHOD_DFT):
            c = OptimizerConstraints(
                target=OPT_TARGET_MIN_THD, circuit=CIRCUIT_PP, pp_raa=8.0,
                ug1_range=(-15.0, -7.0), ra_range=(4.0, 12.0),
                ug1_steps=4, ra_steps=4, pa_max_w=12.0,
                pout_min_w=0.5,
                hd_method=method,
            )
            r = optimize_pp(pts, ub=250.0, constraints=c,
                            ug2_filter=200.0, model=model)
            assert r.error is None, f"{method}: {r.error}"
            assert r.best is not None, f"{method}: no best"
            # Anti-degeneracy floor (no fake-zero except for
            # mathematically perfect DFT matched pair)
            # (a matched pair on its measured curves at the small swing
            # the min-THD target picks reads a few hundredths)
            min_thd = 0.005 if method == HD_METHOD_DFT else 0.02
            assert r.best.thd >= min_thd, \
                f"{method}: degenerate THD={r.best.thd:.4f}%"
            assert r.best.thd < MAX_SANE_THD, \
                f"{method}: THD={r.best.thd:.2f}% exceeds sane bound"
            # PP filter forced ≥ 0.5W
            assert r.best.pout_mw >= 500.0
            # Method label correct
            expected_label = {
                HD_METHOD_5POINT: HD_METHOD_5POINT,
                HD_METHOD_CHEBYSHEV: HD_METHOD_CHEBYSHEV_PP,
                HD_METHOD_DFT: HD_METHOD_DFT_PP,
            }[method]
            assert r.best.hd_method == expected_label

    def test_pp_dft_falls_back_to_chebyshev_no_model(self):
        """PP DFT without model → Chebyshev fallback with warning."""
        _, pts = quick_triode("12AU7")
        c = OptimizerConstraints(
            circuit=CIRCUIT_PP, pp_raa=10.0,
            ug1_range=(-12.0, -5.0), ra_range=(6.0, 14.0),
            ug1_steps=4, ra_steps=4,
            hd_method=HD_METHOD_DFT,
        )
        r = optimize_pp(pts, ub=250.0, constraints=c)  # no model
        assert r.warning == OPT_WARN_DFT_NO_MODEL_FALLBACK
        assert {pt.hd_method for pt in r.grid_points} == {HD_METHOD_CHEBYSHEV_PP}

    def test_pp_pentode_el84_targets(self):
        """PP EL84 pentode works with all targets."""
        _, pts = quick_pentode("EL84")
        for target in [OPT_TARGET_MIN_THD, OPT_TARGET_MAX_POUT, OPT_TARGET_BALANCED]:
            c = OptimizerConstraints(
                target=target, circuit=CIRCUIT_PP, pp_raa=8.0,
                ug1_range=(-10.0, -4.0), ra_range=(4.0, 12.0),
                ug1_steps=4, ra_steps=4, pa_max_w=12.0,
            )
            r = optimize_pp(pts, ub=300.0, constraints=c, ug2_filter=250.0)
            assert r.best is not None, f"PP EL84 target={target} failed"
            assert r.best.thd < MAX_SANE_THD


# ═══════════════════════════════════════════════════════════════════
#  Class A power threshold (PP):  P_A = Iq² × Ra_aa / 2
# ═══════════════════════════════════════════════════════════════════

class TestClassAPowerThreshold:
    """Class-A power threshold (P_A) is the output power at which a
    push-pull amp transitions from class A (both tubes conducting)
    to class AB (one tube cuts off at peak). Boundary: ΔI = Iq.

    Formula: P_A = Iq² × Ra_aa / 2  (Iq — of one tube, A; Ra_aa=Ω, P_A=W).
    With Iq in mA and Ra_aa in kΩ → divide by 2000. Against the pair solved
    sample by sample: ``test_the_power_the_optimizer_offers.py``.
    """

    def test_p_classa_quadratic_in_iq(self):
        """P_A ∝ Iq²: doubling Iq quadruples P_A."""
        assert class_a_power_w(100.0, 8.0) / class_a_power_w(50.0, 8.0) == (
            pytest.approx(4.0, rel=1e-9))

    def test_p_classa_linear_in_raa(self):
        """P_A ∝ Ra_aa: doubling Ra_aa doubles P_A."""
        assert class_a_power_w(80.0, 8.0) / class_a_power_w(80.0, 4.0) == (
            pytest.approx(2.0, rel=1e-9))

    def test_resolve_threshold_off(self):
        c = OptimizerConstraints(class_a_power_mode=CLASS_A_POWER_OFF, class_a_power_value=5.0)
        assert _resolve_class_a_threshold(c, pout_mw=10000.0) == 0.0

    def test_resolve_threshold_absolute(self):
        c = OptimizerConstraints(class_a_power_mode=CLASS_A_POWER_ABSOLUTE, class_a_power_value=3.5)
        assert _resolve_class_a_threshold(c, pout_mw=10000.0) == 3.5

    def test_resolve_threshold_percent(self):
        # 20% of 5 W (5000 mW) = 1 W
        c = OptimizerConstraints(class_a_power_mode=CLASS_A_POWER_PERCENT, class_a_power_value=20.0)
        assert _resolve_class_a_threshold(c, pout_mw=5000.0) == pytest.approx(1.0)

    def test_resolve_threshold_negative_value_clamped(self):
        c = OptimizerConstraints(class_a_power_mode=CLASS_A_POWER_ABSOLUTE, class_a_power_value=-3.0)
        assert _resolve_class_a_threshold(c, pout_mw=1000.0) == 0.0

    # ── OptPoint p_classA_w field ─────────────────────────────────

    def test_optpoint_p_classa_filled_for_pp(self):
        """Every PP grid point must have p_classA_w computed correctly."""
        _, pts = quick_triode("12AU7")
        # no winding resistance: the tubes rest AT the supply voltage,
        # where the independent oracle below reads the raw points - on the
        # curves, for between them there is nothing but a guess
        c = OptimizerConstraints(
            circuit=CIRCUIT_PP, pp_raa=10.0, pp_ra_dc=0.0,
            ug1_range=(-12.0, -6.0), ra_range=(6.0, 14.0),
            ug1_steps=4, ra_steps=4,
        )
        r = optimize_pp(pts, ub=250.0, constraints=c)
        assert r.grid_points
        for pt in r.grid_points:
            # Per-tube Iq must be a real positive current.  Anchoring to an
            # oracle built from the RAW points (not OptPoint fields) breaks
            # the 0 ≈ 0 co-regression where a bug zeroes ia_0 and p_classA_w
            # together and the old formula-echo assert still passed.
            assert pt.ia_0 > 0
            iq_indep = _pp_transfer_iq(pts, pt.ug1, ua_ref=250.0)
            assert pt.ia_0 == pytest.approx(iq_indep, rel=1e-6)
            expected_indep = (iq_indep ** 2) * pt.ra / 2000.0
            assert expected_indep > 0
            assert pt.p_classA_w == pytest.approx(expected_indep, rel=1e-6)

    def test_optpoint_p_classa_zero_for_se(self):
        """SE/CF/SE-XFMR: p_classA_w stays 0 (concept doesn't apply)."""
        _, pts = quick_triode("12AU7")
        for circuit, extra in [
            (CIRCUIT_SE, {}),
            (CIRCUIT_SE_XFMR, {"ra_dc": 0.05}),
            (CIRCUIT_CF, {"cf_rk": 10.0, "cf_rl": 10.0}),
        ]:
            c = OptimizerConstraints(
                circuit=circuit, **extra,
                ug1_range=(-12.0, -5.0), ra_range=(6.0, 14.0),
                ug1_steps=4, ra_steps=4,
            )
            r = optimize_measurements(pts, ub=250.0, constraints=c)
            assert {pt.p_classA_w for pt in r.grid_points} == {0.0}, circuit

    # ── Filter behavior ──────────────────────────────────────────

    def test_filter_off_keeps_all(self):
        """mode='off' must not filter anything."""
        _, pts = quick_triode("12AU7")
        c_off = OptimizerConstraints(
            circuit=CIRCUIT_PP, pp_raa=10.0,
            ug1_range=(-12.0, -5.0), ra_range=(6.0, 14.0),
            ug1_steps=4, ra_steps=4,
            class_a_power_mode=CLASS_A_POWER_OFF, class_a_power_value=999.0,
        )
        r = optimize_pp(pts, ub=250.0, constraints=c_off)
        valid = [p for p in r.grid_points if p.valid]
        # 999 W would leave no valid point were the mode not read;
        # "filters NOTHING" = exactly as many valid points as with no
        # class-A parameters at all.
        assert len(valid) > 0
        c_plain = OptimizerConstraints(
            circuit=CIRCUIT_PP, pp_raa=10.0,
            ug1_range=(-12.0, -5.0), ra_range=(6.0, 14.0),
            ug1_steps=4, ra_steps=4,
        )
        r_plain = optimize_pp(pts, ub=250.0, constraints=c_plain)
        assert len(valid) == sum(
            1 for p in r_plain.grid_points if p.valid)  # filter does nothing

    def test_filter_absolute_excludes_low_p_classa(self):
        """All valid points must satisfy p_classA_w >= threshold."""
        _, pts = quick_triode("12AU7")
        # 12AU7 PP on this grid: the formula spans ~0.05..3 W (per-tube Iq
        # 4..20 mA at the supply voltage), so a threshold inside splits the
        # grid — both passing AND filtered points exist.
        threshold_w = 0.4
        # no winding resistance: the tubes rest AT the supply voltage,
        # where the independent oracle below reads the raw points (on the
        # curves: a level every 2 V)
        c = OptimizerConstraints(
            circuit=CIRCUIT_PP, pp_raa=10.0, pp_ra_dc=0.0,
            ug1_range=(-12.0, -4.0), ra_range=(6.0, 14.0),
            ug1_steps=5, ra_steps=5,
            class_a_power_mode=CLASS_A_POWER_ABSOLUTE,
            class_a_power_value=threshold_w,
        )
        r = optimize_pp(pts, ub=250.0, constraints=c)
        valid = [p for p in r.grid_points if p.valid]
        assert valid, "threshold must be feasible on this grid"
        # The filter must have had something to cut — otherwise the
        # test checks nothing.
        assert any(p.p_classA_w < threshold_w - 1e-9 for p in r.grid_points)
        for pt in valid:
            assert pt.p_classA_w >= threshold_w - 1e-9
        # Reverse direction: no below-threshold point may be valid.
        for pt in r.grid_points:
            if pt.p_classA_w < threshold_w - 1e-9:
                assert not pt.valid
        # Absolute anchor: P_A of the hottest valid point is recomputed
        # from an independent Iq (Iq^2 * Ra_aa / 2), not from OptPoint
        # fields.
        hottest = max(valid, key=lambda p: p.p_classA_w)
        iq_indep = _pp_transfer_iq(pts, hottest.ug1, ua_ref=250.0)
        assert iq_indep > 0
        expected_w = (iq_indep ** 2) * hottest.ra / 2000.0
        assert expected_w >= threshold_w
        assert hottest.p_classA_w == pytest.approx(expected_w, rel=1e-6)

    def test_filter_percent_excludes_below_pct(self):
        """percent mode: a point is valid when p_classA_w >= pct × Pout. No
        other limit cuts this grid, and it has points on both sides."""
        _, pts = quick_triode("12AU7")
        pct = 30.0
        c = OptimizerConstraints(
            circuit=CIRCUIT_PP, pp_raa=10.0,
            ug1_range=(-12.0, -5.0), ra_range=(6.0, 14.0),
            ug1_steps=5, ra_steps=5,
            class_a_power_mode=CLASS_A_POWER_PERCENT,
            class_a_power_value=pct,
        )
        r = optimize_pp(pts, ub=250.0, constraints=c)
        assert {pt.valid for pt in r.grid_points} == {True, False}
        for pt in r.grid_points:
            assert pt.valid == (pt.p_classA_w * 1000.0 >= pct / 100.0 * pt.pout_mw), pt

    @pytest.mark.parametrize("pct", [80.0, 100.0])
    def test_a_share_of_class_a_is_held_by_a_smaller_swing(self, pct):
        """... of what the stage gives: at its widest swing the pair has left
        class A, and it was refused without a try at another - "no pair gives as
        much of class A" of 2.7 W that were there."""
        model, pts = quick_pentode("EL84")
        c = OptimizerConstraints(
            target=OPT_TARGET_MAX_POUT, circuit=CIRCUIT_PP, pa_max_w=12.0,
            ug1_range=(-11.0, -9.5), ra_range=(5.0, 8.0), ug1_steps=4, ra_steps=4,
            hd_method=HD_METHOD_AUTO, class_a_power_mode=CLASS_A_POWER_PERCENT, class_a_power_value=pct)
        for of_the_model in (model, None):
            r = optimize_pp(pts, ub=300.0, constraints=c, ug2_filter=250.0, model=of_the_model)
            widest = [p for p in r.grid_points if p.half_swing >= p.max_swing - 1e-6]
            assert widest and not any(p.valid for p in widest)
            assert r.error is None and r.best.half_swing < 0.95 * r.best.max_swing
            assert pct <= 100.0 * r.best.p_classA_w * 1000.0 / r.best.pout_mw < 1.15 * pct
            assert r.best.pout_mw > 1000.0

    def test_a_share_of_class_a_is_no_reason_where_another_limit_stands(self):
        """"... and nothing else": of a point its card refuses it is not said
        that the power of class A stands in its way."""
        _, pts = quick_pentode("EL84")
        asked = dict(circuit=CIRCUIT_PP, pa_max_w=12.0, ug1_range=(-11.0, -9.5), ra_range=(5.0, 8.0),
                     ug1_steps=3, ra_steps=3, class_a_power_mode=CLASS_A_POWER_ABSOLUTE, class_a_power_value=50.0)
        free = optimize_pp(pts, ub=300.0, constraints=OptimizerConstraints(**asked), ug2_filter=250.0)
        held = optimize_pp(pts, ub=300.0, constraints=OptimizerConstraints(**asked, ua_max_v=200.0), ug2_filter=250.0)
        assert {p.class_a_only_fail for p in free.grid_points} == {True}
        assert {p.class_a_only_fail for p in held.grid_points} == {False}

    def test_filter_zero_value_disables(self):
        """mode='absolute' with value=0 doesn't filter (threshold is 0)."""
        _, pts = quick_triode("12AU7")
        base = dict(
            circuit=CIRCUIT_PP, pp_raa=10.0,
            ug1_range=(-12.0, -5.0), ra_range=(6.0, 14.0),
            ug1_steps=4, ra_steps=4,
        )
        r_off = optimize_pp(pts, ub=250.0, constraints=OptimizerConstraints(**base))
        r_zero = optimize_pp(pts, ub=250.0,
                             constraints=OptimizerConstraints(
                                 class_a_power_mode=CLASS_A_POWER_ABSOLUTE, class_a_power_value=0.0,
                                 **base))
        v_off = sum(1 for p in r_off.grid_points if p.valid)
        v_zero = sum(1 for p in r_zero.grid_points if p.valid)
        assert v_off == v_zero

    def test_filter_strict_threshold_rejects_more_points(self):
        """A higher floor of class A power leaves fewer valid points, and
        each one left holds the floor."""
        _, pts = quick_triode("12AU7")
        base = dict(
            circuit=CIRCUIT_PP, pp_raa=10.0,
            ug1_range=(-12.0, -4.0), ra_range=(6.0, 14.0),
            ug1_steps=5, ra_steps=5,
        )
        r_loose = optimize_pp(pts, ub=250.0,
                              constraints=OptimizerConstraints(
                                  class_a_power_mode=CLASS_A_POWER_ABSOLUTE,
                                  class_a_power_value=0.5, **base))
        r_strict = optimize_pp(pts, ub=250.0,
                               constraints=OptimizerConstraints(
                                   class_a_power_mode=CLASS_A_POWER_ABSOLUTE,
                                   class_a_power_value=3.0, **base))
        loose = [p for p in r_loose.grid_points if p.valid]
        strict = [p for p in r_strict.grid_points if p.valid]
        assert strict and len(strict) < len(loose)
        assert all(p.p_classA_w >= 3.0 for p in strict)

    def test_filter_ignored_for_se(self):
        """Class-A filter is PP-specific; SE results unchanged by mode."""
        _, pts = quick_triode("12AU7")
        base = dict(
            circuit=CIRCUIT_SE,
            ug1_range=(-12.0, -5.0), ra_range=(6.0, 14.0),
            ug1_steps=4, ra_steps=4,
        )
        r_off = optimize_measurements(pts, ub=250.0,
                                      constraints=OptimizerConstraints(**base))
        r_strict = optimize_measurements(pts, ub=250.0,
                                         constraints=OptimizerConstraints(
                                             class_a_power_mode=CLASS_A_POWER_ABSOLUTE,
                                             class_a_power_value=999.0, **base))
        v_off = sum(1 for p in r_off.grid_points if p.valid)
        v_strict = sum(1 for p in r_strict.grid_points if p.valid)
        assert v_off == v_strict

    # ── Real-data physical sanity ─────────────────────────────────

    def test_real_el84_pp_finds_class_a_point(self):
        """EL84 PP: feasible class-A threshold yields valid result."""
        _, pts = quick_pentode("EL84")
        c = OptimizerConstraints(
            circuit=CIRCUIT_PP, pp_raa=8.0,
            ug1_range=(-10.0, -4.0), ra_range=(4.0, 12.0),
            ug1_steps=5, ra_steps=5,
            pa_max_w=12.0,
            class_a_power_mode=CLASS_A_POWER_ABSOLUTE,
            class_a_power_value=0.5,
        )
        r = optimize_pp(pts, ub=300.0, constraints=c, ug2_filter=250.0)
        assert r.error is None
        assert r.best is not None
        assert r.best.p_classA_w >= 0.5
        assert r.best.thd < MAX_SANE_THD
        assert r.best.pout_mw > 0

    def test_real_el84_pp_infeasible_threshold(self):
        """Unrealistically high P_A → no valid points (graceful)."""
        _, pts = quick_pentode("EL84")
        c = OptimizerConstraints(
            circuit=CIRCUIT_PP, pp_raa=8.0,
            ug1_range=(-10.0, -4.0), ra_range=(4.0, 12.0),
            ug1_steps=4, ra_steps=4,
            pa_max_w=12.0,
            class_a_power_mode=CLASS_A_POWER_ABSOLUTE,
            class_a_power_value=999.0,  # impossible
        )
        r = optimize_pp(pts, ub=300.0, constraints=c, ug2_filter=250.0)
        # Optimizer must not crash; either error or empty Pareto
        assert r.error is not None or len(r.pareto_front) == 0

    def test_p_classa_is_the_output_at_which_a_tube_cuts_off(self):
        """Driven just as far as takes the second tube to its cut-off, at
        -20 V here, a pair gives the class-A power of its rest point, at
        every bias and every load."""
        c = OptimizerConstraints(
            circuit=CIRCUIT_PP, pp_raa=10.0,
            ug1_range=(-16.0, -12.0), ra_range=(6.0, 14.0),
            ug1_steps=3, ra_steps=3, swing_steps=1,
        )
        points = _flat_tube_points()
        r = optimize_pp(points, ub=250.0, constraints=c)
        assert len(r.grid_points) == 9
        for pt in r.grid_points:
            there = amplifier.pp_distortion(
                points, amplifier.PushPullLoadLine(250.0, ra_aa=pt.ra), pt.ug1, half_swing=20.0 + pt.ug1)
            assert there["pout_mw"] == pytest.approx(1000.0 * pt.p_classA_w, rel=1e-6)


class TestPpDisplayUg2:
    """PP-data OptPoint.ug2 carries the resolved screen voltage
    (filter -> median>0 -> honest 0 for triode data, WITHOUT the UL
    anchor's ub fallback). Metadata for status/Top-N/apply; the eval
    path ignores the value."""

    def _constraints(self):
        return OptimizerConstraints(
            circuit=CIRCUIT_PP, pp_raa=8.0,
            ug1_range=(-10.0, -4.0), ra_range=(4.0, 12.0),
            ug1_steps=3, ra_steps=3, pa_max_w=12.0,
        )

    def test_filter_recorded_on_grid_points(self):
        from lm19.tube_sim import quick_pentode
        _, pts = quick_pentode("EL84")
        r = optimize_pp(pts, ub=300.0, constraints=self._constraints(),
                        ug2_filter=250.0)
        assert r.grid_points
        assert all(p.ug2 == 250.0 for p in r.grid_points)

    def test_median_resolved_without_filter(self):
        from lm19.tube_sim import quick_pentode
        _, pts = quick_pentode("EL84")
        r = optimize_pp(pts, ub=300.0, constraints=self._constraints())
        assert r.best is not None
        assert r.best.ug2 == 250.0     # median of the single level

    def test_triode_data_reports_zero_not_ub(self):
        """Discriminates against reusing _resolve_ul_ug2_nom: its
        fallback is ub — for triode data the status would then claim
        "Ug2=250V", which is false."""
        _, pts = quick_triode("12AU7")
        c = OptimizerConstraints(
            circuit=CIRCUIT_PP, pp_raa=10.0,
            ug1_range=(-12.0, -5.0), ra_range=(6.0, 14.0),
            ug1_steps=3, ra_steps=3,
        )
        r = optimize_pp(pts, ub=250.0, constraints=c)
        assert r.best is not None
        assert r.best.ug2 == 0.0

    def test_swing_sweep_points_carry_screen(self):
        """Phase 2 (swing sweep) — same metadata on the new points."""
        from lm19.tube_sim import quick_pentode
        _, pts = quick_pentode("EL84")
        c = OptimizerConstraints(
            circuit=CIRCUIT_PP, pp_raa=8.0,
            ug1_range=(-10.0, -4.0), ra_range=(4.0, 12.0),
            ug1_steps=3, ra_steps=3, pa_max_w=12.0, swing_steps=3,
        )
        r = optimize_pp(pts, ub=300.0, constraints=c, ug2_filter=250.0)
        swing_pts = [p for p in r.grid_points if p.half_swing > 0]
        assert swing_pts
        assert all(p.ug2 == 250.0 for p in swing_pts)


class TestUg2FilterNoMatchWarning:
    """A filter matching no point silently fell back to the
    unfiltered set (logged, but with no user-visible warning). The
    ug2_filter_no_match code must reach OptimizerResult.warnings."""

    def test_se_no_match_warns_and_still_falls_back(self):
        """The data hold one screen level (250 V): the run takes its
        curves and says so (levels mixed — with several of them, see
        test_a_series_without_a_screen_mixes_no_levels.py)."""
        from lm19.tube_sim import quick_pentode
        _, pts = quick_pentode("EL84")
        c = OptimizerConstraints(
            ug1_range=(-10.0, -4.0), ra_range=(3.0, 8.0),
            ug1_steps=3, ra_steps=3, pa_max_w=12.0,
        )
        r = optimize_measurements(pts, ub=300.0, constraints=c,
                                  ug2_filter=555.0)
        assert OPT_WARN_UG2_FILTER_OTHER_LEVEL in r.warnings
        assert OPT_WARN_UG2_FILTER_NO_MATCH not in r.warnings
        assert r.grid_points        # fallback semantics preserved

    def test_se_matching_filter_no_warning(self):
        """Negative space: a matching filter emits no code."""
        from lm19.tube_sim import quick_pentode
        _, pts = quick_pentode("EL84")
        c = OptimizerConstraints(
            ug1_range=(-10.0, -4.0), ra_range=(3.0, 8.0),
            ug1_steps=3, ra_steps=3, pa_max_w=12.0,
        )
        r = optimize_measurements(pts, ub=300.0, constraints=c,
                                  ug2_filter=250.0)
        assert r.warnings == [OPT_WARN_MIN_THD_NO_POWER_FLOOR]

    def test_pp_twin_no_match_warns(self):
        from lm19.tube_sim import quick_pentode
        _, pts = quick_pentode("EL84")
        c = OptimizerConstraints(
            circuit=CIRCUIT_PP, pp_raa=8.0,
            ug1_range=(-10.0, -4.0), ra_range=(4.0, 12.0),
            ug1_steps=3, ra_steps=3, pa_max_w=12.0,
        )
        r = optimize_pp(pts, ub=300.0, constraints=c, ug2_filter=555.0)
        assert OPT_WARN_UG2_FILTER_OTHER_LEVEL in r.warnings

    def test_ug2_values_path_not_checked(self):
        """ug2_values come from the data — the code is not raised."""
        from lm19.tube_sim import quick_pentode
        _, pts = quick_pentode("EL84")
        c = OptimizerConstraints(
            ug1_range=(-10.0, -4.0), ra_range=(3.0, 8.0),
            ug1_steps=3, ra_steps=3, pa_max_w=12.0,
        )
        r = optimize_measurements(pts, ub=300.0, constraints=c,
                                  ug2_values=[250.0])
        assert r.warnings == [OPT_WARN_MIN_THD_NO_POWER_FLOOR]

    def test_predicate_mirrors_filter_fallback(self):
        """Predicate equivalence with _apply_ug2_filter, plus the
        tolerance boundary (exactly 5.0 V passes)."""
        from lm19.amplifier import ug2_filter_matches_any
        from lm19.amplifier.tube_curves import _apply_ug2_filter
        pts = [{"ua": 100.0, "ug1": -2.0, "ia": 10.0, "ug2": 250.0}]
        assert ug2_filter_matches_any(pts, 250.0) is True
        assert ug2_filter_matches_any(pts, 255.0) is True   # == tol
        assert ug2_filter_matches_any(pts, 255.1) is False  # past bound
        assert ug2_filter_matches_any(pts, None) is True
        # False <=> the filter falls back to the full set
        assert _apply_ug2_filter(pts, 255.1, "pin") == pts
        assert _apply_ug2_filter(pts, 255.0, "pin") == pts  # subset=all


class TestPpDftUg2Resolution:
    """PP DFT with ug2_filter=None used to evaluate the pentode
    model at Ug2=0 — cutoff, every sample None, the whole grid died as
    'no_valid_points' with no cause (real path: empty ug2_calc_combo).
    The screen is now resolved from the measured data (median Ug2)."""

    def test_no_filter_sets_ui_warning(self):
        """The resolution must be visible in the UI: OptimizerResult.warning
        carries 'pp_dft_ug2_from_data' (main_window shows amp.opt_warn_*),
        and stays None when the user did select a Ug2 level."""
        from lm19.optimizer import OptimizerConstraints, optimize_pp
        from lm19.tube_sim import quick_pentode
        model, pts = quick_pentode("EL84")
        c = OptimizerConstraints(
            circuit=CIRCUIT_PP, pp_raa=8.0, pa_max_w=12.0, hd_method=HD_METHOD_DFT,
            ug1_range=(-8.0, -7.0), ra_range=(7.0, 9.0),
            ug1_steps=2, ra_steps=2, swing_steps=2,
        )
        r = optimize_pp(pts, ub=300.0, constraints=c, model=model)
        assert r.warning == OPT_WARN_PP_DFT_UG2_FROM_DATA
        r2 = optimize_pp(pts, ub=300.0, constraints=c, model=model,
                         ug2_filter=250.0)
        assert r2.warning is None

    def test_no_filter_resolves_ug2_from_data(self):
        from lm19.optimizer import OptimizerConstraints
        from lm19.amplifier import NO_COUPLING, PushPullLoadLine
        from lm19.tube_sim import quick_pentode
        model, pts = quick_pentode("EL84")
        ll = PushPullLoadLine(ub=300.0, ra_aa=8.0)

        def figures(ug2_filter):
            return PairOfTubes(
                pts, None, OptimizerConstraints(circuit=CIRCUIT_PP), HD_METHOD_DFT,
                ug2_filter=ug2_filter, ug2_supply=300.0, model=model).figures(
                StageSetting(300.0, 0.0, -11.0, 8.0, NO_COUPLING, half_swing=5.0), ll, model)

        dist = figures(None)
        assert dist is not None,             "PP DFT died at Ug2=0 instead of resolving the measured screen"
        assert dist.get("thd") is not None
        # `is not None` would accept a resolve to ANY non-zero
        # screen. Discriminator: the resolve must yield exactly the
        # measured level — the result matches an explicit ug2_filter=250
        # (the only Ug2 in the quick_pentode grid).
        assert 0.0 < dist["thd"] < 70.0
        dist_explicit = figures(250.0)
        assert dist_explicit is not None
        assert dist["thd"] == pytest.approx(dist_explicit["thd"], rel=1e-9)
        assert dist["pout_mw"] == pytest.approx(
            dist_explicit["pout_mw"], rel=1e-9)
