"""THD-cap constraint (``OptimizerConstraints.thd_max_pct``).

Datasheet-style semantics: with target=max_pout the cap answers
"Pout at X% THD" — grid points over the cap keep swing-sweep
eligibility (``cap_only_fail``), phase 2 finds them a compliant
reduced swing, refine pushes Pout up to the cap boundary.
"""


from dataclasses import replace

import pytest

from lm19.amplifier import NO_COUPLING, ResistiveLoadLine
from lm19.optimizer import (
    OptimizerConstraints,
    OptPoint,
    _search_the_swing,
    _swing_sweep_candidates,
    optimize_measurements,
    optimize_pp,
    refine_optimum,
    TOP_N_FOR_SWING,
)
from lm19.optimizer_point import StageSetting, _build_opt_point, most_in_class_a_mw
from tests._fixtures import figures, make_triode_points
from lm19.amplifier.constants import (
    CIRCUIT_PP,
    HD_METHOD_5POINT,
    CLASS_A_POWER_ABSOLUTE,
    CLASS_A_POWER_PERCENT,
    OPT_TARGET_BALANCED,
    OPT_TARGET_MAX_POUT,
    OPT_TARGET_MIN_THD,
)
from lm19.optimizer import (
    OPT_ERR_NO_POINTS_WITHIN_CONSTRAINTS,
    OPT_ERR_NO_POINTS_WITHIN_THD_CAP,
)


# ── module local constants ──
# Grid kept at ≤ TOP_N_FOR_SWING operating points so phase 2 sweeps
# EVERY candidate — makes the swing-rescue pin deterministic (no
# dependence on score ordering inside the top-N cut).
_UG1_STEPS = 4
_RA_STEPS = 5
_SWING_STEPS = 5


def _constraints(**kw) -> OptimizerConstraints:
    base = dict(
        target=OPT_TARGET_MAX_POUT,
        pa_max_w=100.0,
        ug1_range=(-9.0, -2.0),
        ra_range=(5.0, 20.0),
        ug1_steps=_UG1_STEPS,
        ra_steps=_RA_STEPS,
        swing_steps=_SWING_STEPS,
        hd_method=HD_METHOD_5POINT,
    )
    base.update(kw)
    return OptimizerConstraints(**base)


def _dist(thd: float, pout_mw: float = 500.0) -> dict:
    return figures(pout_mw=pout_mw, ua_0=200.0, ia_0=20.0, thd=thd, hd2=1.0, hd3=0.5)


def _build(thd: float, pout_mw: float = 500.0, **ckw):
    c = _constraints(**ckw)
    ll = ResistiveLoadLine(250.0, 10.0)
    return _build_opt_point(
        _dist(thd, pout_mw), StageSetting(250.0, 0.0, -5.0, 10.0, NO_COUPLING), ll, c,
        HD_METHOD_5POINT, max_swing=0.0)


# ═══════════════════════════════════════════════════════════════════
#  Unit: cap predicate in the point builder
# ═══════════════════════════════════════════════════════════════════

class TestCapPredicate:

    def test_cap_off_high_thd_valid(self):
        pt = _build(thd=50.0, thd_max_pct=0.0)
        assert pt.valid is True
        assert pt.cap_only_fail is False

    def test_boundary_thd_equals_cap_passes(self):
        """≤ semantics: thd == cap is compliant."""
        pt = _build(thd=5.0, thd_max_pct=5.0)
        assert pt.valid is True
        assert pt.cap_only_fail is False

    def test_over_cap_invalid_but_swing_eligible(self):
        pt = _build(thd=5.01, thd_max_pct=5.0)
        assert pt.valid is False
        assert pt.cap_only_fail is True

    def test_hard_fail_plus_cap_not_swing_eligible(self):
        """cap_only_fail requires the HARD constraints to pass: a smaller
        swing cannot fix a Pa violation (Pa is a Q-point property), so
        such points must not enter the phase-2 candidate pool."""
        # dist: ua_0=200 V × ia_0=20 mA → Pa = 4 W > 1 W limit
        pt = _build(thd=5.01, thd_max_pct=5.0, pa_max_w=1.0)
        assert pt.valid is False
        assert pt.cap_only_fail is False

    def test_a_share_of_class_a_is_ranked_by_what_it_leaves(self):
        """A pair of 20 W with 1 W of class A gives 1 W held to it, and one of
        4 W with 3 gives 3: the first of the two is the second."""
        asked = OptimizerConstraints(circuit=CIRCUIT_PP, target=OPT_TARGET_MAX_POUT,
                                     class_a_power_mode=CLASS_A_POWER_PERCENT, class_a_power_value=100.0)
        loud, sound = (OptPoint(ub=300.0, ug2=250.0, ug1=-10.0, ra=8.0, thd=3.0, hd2=1.0, hd3=2.0, pout_mw=watts * 1000.0, pa_mw=9000.0,
                                ia_0=30.0, ua_0=300.0, amp_class="AB", max_swing=9.0, p_classA_w=of_class_a, valid=False,
                                too_wide=True, cap_only_fail=True) for watts, of_class_a in ((20.0, 1.0), (4.0, 3.0)))
        assert most_in_class_a_mw(loud, asked) == 1000.0 and most_in_class_a_mw(sound, asked) == 3000.0
        assert most_in_class_a_mw(loud, OptimizerConstraints(circuit=CIRCUIT_PP)) == 20000.0
        assert _swing_sweep_candidates([loud, sound], asked) == [sound, loud]

    def test_candidates_include_cap_only_fail(self):
        c = _constraints(thd_max_pct=5.0)
        good = _build(thd=2.0, thd_max_pct=5.0)
        capped = _build(thd=8.0, thd_max_pct=5.0)
        hard = _build(thd=8.0, thd_max_pct=5.0, pa_max_w=1.0)
        cands = _swing_sweep_candidates([good, capped, hard], c)
        assert good in cands
        assert capped in cands
        assert hard not in cands

    def test_candidates_respect_top_n(self):
        """The points come SHUFFLED: in ascending order the first N would be
        the best N without any sorting."""
        c = _constraints(target=OPT_TARGET_MIN_THD, thd_max_pct=0.0)
        n = TOP_N_FOR_SWING + 10
        # deterministic permutation of 0..n-1 (stride 7, gcd(7, n) = 1)
        order = [(i * 7) % n for i in range(n)]
        pts = [_build(thd=float(v)) for v in order]
        cands = _swing_sweep_candidates(pts, c)
        assert len(cands) == TOP_N_FOR_SWING
        # min_thd target: exactly the N lowest-THD points selected
        selected = {p.thd for p in cands}
        excluded = {p.thd for p in pts} - selected
        assert max(selected) < min(excluded)

    def test_candidates_order_follows_target(self):
        """With target=max_pout the top-N cut is by SCORE (highest Pout),
        not by THD; the grid is larger than the top N."""
        c = _constraints(target=OPT_TARGET_MAX_POUT, thd_max_pct=0.0)
        n = TOP_N_FOR_SWING + 10
        # equal THD, ascending pout: a thd-sort (stable) or no-sort keeps
        # input order and picks the LOWEST-pout points
        pts = [_build(thd=1.0, pout_mw=100.0 * (i + 1)) for i in range(n)]
        cands = _swing_sweep_candidates(pts, c)
        assert len(cands) == TOP_N_FOR_SWING
        selected = {p.pout_mw for p in cands}
        excluded = {p.pout_mw for p in pts} - selected
        assert min(selected) > max(excluded)


# ═══════════════════════════════════════════════════════════════════
#  Integration: SE (optimize_measurements)
# ═══════════════════════════════════════════════════════════════════

def test_a_stage_clean_until_it_clips_is_not_judged_by_its_widest_swing() -> None:
    """There it is the worst of all. By the figures of that swing alone two
    dozen stages that bend all the way went before it, and it was never looked
    at under the cap, where it gives ten times what they do."""
    cap, widest_v, clean = 2.0, 5.0, -20.5

    def stage(bias: float, share: float) -> OptPoint:
        if bias == clean:
            thd, pout_mw = 1.0 + 72.0 * max(share - 0.6, 0.0), 1000.0 * share ** 2
        else:
            thd, pout_mw = 20.0 * share, 2000.0 * share ** 2
        return replace(_build(thd, pout_mw, thd_max_pct=cap), ug1=bias, max_swing=widest_v,
                       half_swing=share * widest_v)

    grid = [stage(bias, 1.0) for bias in (*(-0.5 * n for n in range(TOP_N_FOR_SWING + 5)), clean)]
    assert all(point.cap_only_fail for point in grid)
    found = _search_the_swing(grid, lambda point, swing: stage(point.ug1, swing / widest_v),
                              _constraints(thd_max_pct=cap, swing_steps=4))
    best = max((point for point in found if point.valid), key=lambda point: point.pout_mw)
    assert best.ug1 == clean and best.pout_mw > 10.0 * max(
        point.pout_mw for point in found if point.valid and point.ug1 != clean)


@pytest.mark.parametrize("ends, swept", [((240.0, 250.0), True), ((250.0, 250.0), False), (None, False)])
def test_a_range_of_one_value_is_that_value(ends, swept: bool) -> None:
    assert _constraints(ub_range=ends).sweeps_the_supply is swept


class TestCapFilterSE:

    @pytest.fixture(scope="class")
    def pts(self):
        return make_triode_points()

    def _run(self, pts, **ckw):
        return optimize_measurements(pts, ub=250.0,
                                     constraints=_constraints(**ckw))

    def test_cap_off_no_flags(self, pts):
        r = self._run(pts, thd_max_pct=0.0)
        assert r.error is None
        assert all(not p.cap_only_fail for p in r.grid_points)

    def test_cap_above_all_equivalent_to_off(self, pts):
        r_off = self._run(pts, thd_max_pct=0.0)
        r_high = self._run(pts, thd_max_pct=1000.0)
        assert r_high.error is None
        assert (r_high.best.ug1, r_high.best.ra, r_high.best.thd,
                r_high.best.pout_mw) == \
               (r_off.best.ug1, r_off.best.ra, r_off.best.thd,
                r_off.best.pout_mw)
        assert (sum(p.valid for p in r_high.grid_points)
                == sum(p.valid for p in r_off.grid_points))

    def test_cap_filters_valid_set_and_best(self, pts):
        r0 = self._run(pts, thd_max_pct=0.0)
        t0 = r0.best.thd
        assert t0 > 0.01, "precondition: max_pout best must have real THD"
        cap = t0 * 0.5
        r = self._run(pts, thd_max_pct=cap)
        assert r.error is None
        assert all(p.thd <= cap for p in r.grid_points if p.valid)
        assert r.best.thd <= cap
        # capping cannot increase the achievable Pout
        assert r.best.pout_mw <= r0.best.pout_mw + 1e-6

    def test_swing_sweep_rescues_capped_points(self, pts):
        """THE discriminating pin vs a naive filter: pick a cap below the
        min THD of the grid phase (swing_steps=1 run — grid points carry
        the auto/max swing) but above the min THD reachable via the
        phase-2 swing sweep. A naive filter (cap-failed points barred
        from top-N) skips phase 2 entirely → error; the two-flag design
        finds the compliant reduced swing."""
        r_grid = self._run(pts, thd_max_pct=0.0, swing_steps=1)
        r0 = self._run(pts, thd_max_pct=0.0)
        t_full = min(p.thd for p in r_grid.grid_points if p.valid)
        t_red = min(p.thd for p in r0.grid_points if p.valid)
        assert t_red < t_full, \
            "precondition: THD must fall with reduced swing on this data"
        cap = (t_red + t_full) / 2.0

        # phase 2 disabled → every (full-swing) point over cap → error
        r1 = self._run(pts, thd_max_pct=cap, swing_steps=1)
        assert r1.error == OPT_ERR_NO_POINTS_WITHIN_THD_CAP
        assert any(p.cap_only_fail for p in r1.grid_points)

        # phase 2 enabled → reduced-swing rescue
        r2 = self._run(pts, thd_max_pct=cap, swing_steps=_SWING_STEPS)
        assert r2.error is None
        assert r2.best is not None
        assert r2.best.thd <= cap

    @pytest.mark.parametrize("share", [0.5, 0.85])
    def test_the_widest_swing_that_holds_it_lies_between_two_steps(self, pts, share):
        """Three steps offered a stage at two thirds of its swing where it
        holds the cap at five sixths, or at the third of it below the first
        step that fits."""
        one_stage = dict(ug1_range=(-6.0, -6.0), ug1_steps=1, ra_range=(10.0, 10.0), ra_steps=1, swing_steps=3)
        widest = optimize_measurements(pts, 250.0, _constraints(**one_stage)).best
        cap = share * widest.thd
        found = optimize_measurements(pts, 250.0, _constraints(thd_max_pct=cap, **one_stage)).best
        assert found.half_swing < widest.half_swing
        assert 0.97 * cap <= found.thd <= cap

    def test_all_capped_specific_error(self, pts):
        r = self._run(pts, thd_max_pct=1e-6, swing_steps=1)
        assert r.error == OPT_ERR_NO_POINTS_WITHIN_THD_CAP
        assert r.best is None

    def test_hard_fail_keeps_generic_error(self, pts):
        """No cap_only_fail points → the generic constraints error (its
        advice about Pa/Pout is then the accurate one)."""
        r = self._run(pts, thd_max_pct=1e-6, pa_max_w=1e-9)
        assert r.error == OPT_ERR_NO_POINTS_WITHIN_CONSTRAINTS

    def test_mixed_failures_specific_error(self, pts):
        """ANY cap-only failure makes the specific error correct: raising
        the cap alone yields valid points. The Pa of the grid spans
        0.39–2.82 W here, so pa_max=1.0 splits it."""
        r = self._run(pts, thd_max_pct=1e-6, pa_max_w=1.0, swing_steps=1)
        flags = [(p.valid, p.cap_only_fail) for p in r.grid_points]
        assert any(cof for _, cof in flags), "precondition: cap-only present"
        assert any(not v and not cof for v, cof in flags), \
            "precondition: pure hard-fail present"
        assert r.error == OPT_ERR_NO_POINTS_WITHIN_THD_CAP

    @pytest.mark.parametrize("target", [OPT_TARGET_MIN_THD, OPT_TARGET_MAX_POUT, OPT_TARGET_BALANCED])
    def test_all_targets_respect_cap(self, pts, target):
        r0 = self._run(pts, target=OPT_TARGET_MIN_THD, thd_max_pct=0.0)
        cap = r0.best.thd * 1.5 + 0.01   # feasible by construction
        r = self._run(pts, target=target, thd_max_pct=cap)
        assert r.error is None
        assert r.best.thd <= cap


# ═══════════════════════════════════════════════════════════════════
#  Integration: refine honours the cap (penalty wall)
# ═══════════════════════════════════════════════════════════════════

class TestCapRefine:

    def test_refined_point_within_cap(self):
        pts = make_triode_points()
        c0 = _constraints(thd_max_pct=0.0)
        r0 = optimize_measurements(pts, ub=250.0, constraints=c0)
        cap = r0.best.thd * 0.5
        c = _constraints(thd_max_pct=cap)
        r = optimize_measurements(pts, ub=250.0, constraints=c)
        assert r.best is not None
        refined = refine_optimum(r.best, points=pts, model=None,
                                 constraints=c)
        assert refined is not None
        assert refined.valid
        assert refined.thd <= cap


# ═══════════════════════════════════════════════════════════════════
#  Integration: PP (optimize_pp)
# ═══════════════════════════════════════════════════════════════════

class TestCapFilterPP:

    def test_pp_cap_filters(self):
        pts = make_triode_points()
        r0 = optimize_pp(pts, ub=250.0,
                         constraints=_constraints(circuit=CIRCUIT_PP,
                                                  thd_max_pct=0.0))
        assert r0.error is None
        thds = sorted(p.thd for p in r0.grid_points if p.valid and p.thd > 0)
        assert len(thds) >= 4, "precondition: PP grid must have THD spread"
        cap = thds[len(thds) // 2]   # median → some points above, some below
        r = optimize_pp(pts, ub=250.0,
                        constraints=_constraints(circuit=CIRCUIT_PP,
                                                 thd_max_pct=cap))
        assert r.error is None
        assert all(p.thd <= cap for p in r.grid_points if p.valid)
        assert r.best.thd <= cap
        if max(thds) > cap:
            assert any(p.cap_only_fail for p in r.grid_points)

    def test_pp_class_a_fail_not_cap_eligible(self):
        """The cap of a pair comes AFTER the class-A filter: the class-A
        threshold is a Q-point property (P_A = Iq²·Ra_aa/2), a smaller swing
        cannot fix it, so such points are NOT cap_only_fail and the error
        stays generic."""
        pts = make_triode_points()
        r = optimize_pp(pts, ub=250.0,
                        constraints=_constraints(
                            circuit=CIRCUIT_PP, thd_max_pct=1e-6,
                            class_a_power_mode=CLASS_A_POWER_ABSOLUTE,
                            class_a_power_value=1e6))
        assert r.grid_points, "precondition: grid evaluated"
        assert not any(p.cap_only_fail for p in r.grid_points)
        assert r.error == OPT_ERR_NO_POINTS_WITHIN_CONSTRAINTS
