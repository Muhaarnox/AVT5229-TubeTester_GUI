"""Equivalence pins for the optimizer vectorization pack.

The optimizer hot paths were vectorized (ia_array kernels, one-call
intersection search, masked vector Newton for DFT, PP transfer-curve
cache, per-Ug1 pre-grouping). All of them promise BIT-IDENTICAL results
to the former scalar paths — these tests pin that promise:

  - ``ia_array`` == scalar ``ia()`` loop for Koren/Dempwolf/Reefman + UL
  - ``find_intersections(CurvesOfATube)`` == plain path
  - ``pp_distortion(transfer=...)`` == plain path
  - vectorized DFT Newton == verbatim scalar reference loop
  - ``refine_optimum(cancelled=True)`` aborts, grid ``on_progress`` fires
"""

from __future__ import annotations

import ast
import math

import numpy as np
import pytest

from lm19.amplifier import (
    PushPullLoadLine,
    ResistiveLoadLine,
    TransformerLoadLine,
    build_pair_surfaces,
    compute_distortion_dft,
    find_intersections,
    find_intersections_model,
    pp_distortion,
)
from lm19.amplifier.constants import FIXED_POINT_CONVERGENCE_MA
from lm19.amplifier import StageCoupling, stage_params, wrap_model_for_stage
from lm19.amplifier.distortion import CurvesOfATube
from lm19.amplifier.stage_params import TriodeConnectedTube
from lm19.optimizer import (
    OptimizerConstraints,
    optimize_measurements,
    optimize_model,
    refine_optimum,
)
from lm19.tube_model_base import (
    ScreenOnAnodeModel,
    has_load_current_hook,
    model_ia_array,
    model_ig2_array,
    model_load_current,
    model_load_current_array,
)
from lm19.constants import TOPOLOGY_PENTODE
from lm19.tube_model_base import MODEL_TYPE_KOREN
from lm19.tube_sim import quick_triode
from tests._fixtures import tapped
from tests._source_cache import files, tree
from lm19.amplifier.constants import (
    HD_METHOD_AUTO,
)

UG1_CURVES = [-2.0, -4.0, -6.0, -8.0, -10.0, -12.0]


# ── ia_array == scalar ia() ──────────────────────────────────────────

class TestIaArrayEquivalence:
    UA = np.linspace(1.0, 400.0, 173)      # non-round count on purpose

    def _check(self, model, ug2: float) -> None:
        for ug1 in (-1.5, -7.0, -12.0):
            scalar = np.array([model.ia(float(u), ug1, ug2) for u in self.UA])
            vec = model.ia_array(self.UA, ug1, ug2)
            assert np.array_equal(scalar, vec)

    def test_koren_pentode(self, el84) -> None:
        self._check(el84[0], 250.0)

    def test_koren_triode(self) -> None:
        model, _ = quick_triode("12AX7")
        self._check(model, 0.0)

    def test_dempwolf_pentode(self, el84) -> None:
        from lm19.dempwolf import fit_dempwolf
        model = fit_dempwolf(el84[1], TOPOLOGY_PENTODE).model
        self._check(model, 250.0)

    def test_reefman_pentode(self, el84) -> None:
        from lm19.reefman import fit_reefman
        model = fit_reefman(el84[1], TOPOLOGY_PENTODE).model
        self._check(model, 250.0)

    def test_ul_wrapper_modulates_screen(self, el84) -> None:
        w = tapped(el84[0], ug2_nom=250.0, tap=0.43)
        scalar = np.array([w.ia(float(u), -7.0) for u in self.UA])
        assert np.array_equal(scalar, w.ia_array(self.UA, -7.0))

    def test_helper_fallback_matches_fast_path(self, el84) -> None:
        model = el84[0]

        class Bare:
            """Protocol-shaped model WITHOUT ia_array → scalar-loop fallback."""
            model_type = MODEL_TYPE_KOREN
            name = topology = TOPOLOGY_PENTODE
            pa_max, uh, ih = 12.0, 6.3, 0.76

            def ia(self, ua, ug1, ug2=0.0):
                return model.ia(ua, ug1, ug2)

            def ig2(self, ua, ug1, ug2):
                return 0.0

            def generate_scan(self, grid):
                return []

            def params_dict(self):
                return {}

        fast = model_ia_array(model, self.UA, -7.0, 250.0)
        slow = model_ia_array(Bare(), self.UA, -7.0, 250.0)
        assert np.array_equal(fast, slow)


# ── ig2_array == scalar ig2() ────────────────────────────────────────

class TestIg2ArrayEquivalence:
    """The screen current joins the circuit equation of a stage with a
    screen tap or a cathode winding, so its vectorized kernels carry the
    same bit-identity promise as ``ia_array``."""

    UA = np.linspace(1.0, 400.0, 173)      # non-round count on purpose
    # Two screen levels and three biases: a kernel that ignored ug2 or
    # ug1 would still match on a single level.
    UG2 = (250.0, 180.0)
    UG1 = (-1.5, -7.0, -12.0)

    def _check(self, model, expect_nonzero: bool) -> None:
        seen_nonzero = False
        for ug2 in self.UG2:
            for ug1 in self.UG1:
                scalar = np.array(
                    [model.ig2(float(u), ug1, ug2) for u in self.UA])
                vec = model.ig2_array(self.UA, ug1, ug2)
                assert vec.shape == self.UA.shape
                assert np.array_equal(scalar, vec)
                seen_nonzero = seen_nonzero or bool(np.any(vec > 0.0))
        # a kernel returning zeros everywhere would pass equality against
        # a scalar path that is broken the same way
        assert seen_nonzero is expect_nonzero

    def test_koren_pentode(self, el84) -> None:
        self._check(el84[0], expect_nonzero=True)

    def test_koren_triode_is_zero(self) -> None:
        model, _ = quick_triode("12AX7")
        self._check(model, expect_nonzero=False)

    def test_dempwolf_pentode(self, el84) -> None:
        from lm19.dempwolf import fit_dempwolf
        model = fit_dempwolf(el84[1], TOPOLOGY_PENTODE).model
        self._check(model, expect_nonzero=True)

    def test_reefman_pentode(self, el84) -> None:
        from lm19.reefman import fit_reefman
        model = fit_reefman(el84[1], TOPOLOGY_PENTODE).model
        self._check(model, expect_nonzero=True)

    def test_a_screen_on_its_anode(self, el84) -> None:
        self._check(ScreenOnAnodeModel(el84[0], 5.0), expect_nonzero=True)

    def test_no_model_reads_its_screen_a_point_at_a_time(self) -> None:
        """The two currents of a stage with a cathode winding are read
        together, hundreds of thousands of times for one of its figures. A
        model that had the anode's alone by arrays held the window for 47 s."""
        methods = {
            f"{rel}: {node.name}": {part.name for part in node.body if isinstance(part, ast.FunctionDef)}
            for rel in files("lm19") for node in ast.walk(tree(rel)) if isinstance(node, ast.ClassDef)}
        by_arrays = {name for name, own in methods.items() if "ia_array" in own}
        assert len(by_arrays) >= 5, by_arrays
        assert {name for name in by_arrays if "ig2_array" not in methods[name]} == set()

    def test_dempwolf_secondary_emission_branch(self, el84) -> None:
        """A fitted pentode has no secondary emission, so the branch that
        moves current from the anode to the screen is exercised with an
        explicit beam-tetrode parameter set."""
        import dataclasses

        from lm19.dempwolf import DempwolfModel, fit_dempwolf
        plain = fit_dempwolf(el84[1], TOPOLOGY_PENTODE).model
        beam = DempwolfModel(
            name="beam", topology=plain.topology,
            dempwolf=dataclasses.replace(
                plain.dempwolf, sigma=0.6, Ks=3.0, lam=6.0, nu=3.0, w=4.0))
        self._check(beam, expect_nonzero=True)
        for ug1 in self.UG1:
            ia = np.array([beam.ia(float(u), ug1, 250.0) for u in self.UA])
            assert np.array_equal(ia, beam.ia_array(self.UA, ug1, 250.0))
        # The emitted electrons only change electrode: the space current
        # is the same with and without secondary emission, while the
        # screen share must really differ somewhere on the grid.
        total_beam = (beam.ia_array(self.UA, -7.0, 250.0)
                      + beam.ig2_array(self.UA, -7.0, 250.0))
        total_plain = (plain.ia_array(self.UA, -7.0, 250.0)
                       + plain.ig2_array(self.UA, -7.0, 250.0))
        assert np.allclose(total_beam, total_plain, rtol=1e-12, atol=1e-12)
        assert np.max(np.abs(beam.ig2_array(self.UA, -7.0, 250.0)
                             - plain.ig2_array(self.UA, -7.0, 250.0))) > 0.1

    def test_broadcasts_over_a_ug1_column(self, el84) -> None:
        """The intersection search evaluates a (curves x ua) grid in one
        call; the screen-current kernel must broadcast the same way."""
        model = el84[0]
        ug1_col = np.array(self.UG1)[:, None]
        grid = model.ig2_array(self.UA[None, :], ug1_col, 250.0)
        assert grid.shape == (len(self.UG1), self.UA.size)
        for row, ug1 in enumerate(self.UG1):
            scalar = np.array(
                [model.ig2(float(u), ug1, 250.0) for u in self.UA])
            assert np.array_equal(grid[row], scalar)

    def test_helper_fallback_matches_fast_path(self, el84) -> None:
        model = el84[0]

        class Bare:
            """Protocol-shaped model WITHOUT ig2_array → scalar loop."""
            model_type = MODEL_TYPE_KOREN
            name = topology = TOPOLOGY_PENTODE
            pa_max, uh, ih = 12.0, 6.3, 0.76

            def ia(self, ua, ug1, ug2=0.0):
                return model.ia(ua, ug1, ug2)

            def ig2(self, ua, ug1, ug2):
                return model.ig2(ua, ug1, ug2)

            def generate_scan(self, grid):
                return []

            def params_dict(self):
                return {}

        fast = model_ig2_array(model, self.UA, -7.0, 250.0)
        slow = model_ig2_array(Bare(), self.UA, -7.0, 250.0)
        assert np.array_equal(fast, slow)
        assert np.any(fast > 0.0)


# ── load current accessor ────────────────────────────────────────────

class TestLoadCurrentAccessor:
    """Circuit solvers ask for the LOAD current. A bare model answers
    with its anode current; a model that feeds the load through extra
    windings answers through its own hook."""

    UA = np.linspace(20.0, 380.0, 37)

    def test_bare_model_load_current_is_anode_current(self, el84) -> None:
        model = el84[0]
        assert has_load_current_hook(model) is False
        assert np.array_equal(
            model_load_current_array(model, self.UA, -7.0, 250.0),
            model_ia_array(model, self.UA, -7.0, 250.0))
        assert model_load_current(model, 210.0, -7.0, 250.0) == \
            model.ia(210.0, -7.0, 250.0)

    def test_a_screen_current_outside_the_load_is_not_read(self, el84, monkeypatch) -> None:
        """The load of a follower takes the current of the cathode, and that of
        a triode-connected tube has both in it already: read once more for
        nothing, the screen doubled the time of an analysis."""
        tied = TriodeConnectedTube(ScreenOnAnodeModel(el84[0], 0.0), 1.1)
        stage = wrap_model_for_stage(tied, StageCoupling(follower=True), ub=300.0, ug2_supply=0.0)
        read = []
        monkeypatch.setattr(stage_params, "model_ig2_array", lambda *asked: read.append(asked))
        load = stage.load_current_array(self.UA, 20.0)
        assert read == [] and np.array_equal(load, 1.1 * stage.ia_array(self.UA, 20.0))

    def test_hook_overrides_anode_current(self, el84) -> None:
        model = el84[0]
        calls = []

        class Hooked:
            """Stand-in for a stage model: load current = Ia + 0.5*Ig2."""
            topology = TOPOLOGY_PENTODE

            def ia(self, ua, ug1, ug2=0.0):
                return model.ia(ua, ug1, ug2)

            def ia_array(self, ua, ug1, ug2=0.0):
                return model.ia_array(ua, ug1, ug2)

            def load_current_array(self, ua, ug1, ug2=0.0):
                calls.append("array")
                return (model.ia_array(ua, ug1, ug2)
                        + 0.5 * model.ig2_array(ua, ug1, ug2))

            def load_current(self, ua, ug1, ug2=0.0):
                calls.append("scalar")
                return model.ia(ua, ug1, ug2) + 0.5 * model.ig2(ua, ug1, ug2)

        hooked = Hooked()
        assert has_load_current_hook(hooked) is True
        load = model_load_current_array(hooked, self.UA, -7.0, 250.0)
        anode = model_ia_array(hooked, self.UA, -7.0, 250.0)
        expected = anode + 0.5 * model.ig2_array(self.UA, -7.0, 250.0)
        assert np.array_equal(load, expected)
        # the two currents must actually differ on this data, otherwise
        # the pin could not tell the hook from the fallback
        assert np.all(load > anode)
        assert model_load_current(hooked, 210.0, -7.0, 250.0) == \
            model.ia(210.0, -7.0, 250.0) + 0.5 * model.ig2(210.0, -7.0, 250.0)
        assert calls == ["array", "scalar"]


# ── intersection search paths ────────────────────────────────────────

class TestIntersectionEquivalence:
    def test_grouped_curves_match_plain_path(self, el84) -> None:
        _, points = el84
        for ug2_f in (250.0, None):
            curves = CurvesOfATube(points, ug2_f)
            for ub, ra in ((300.0, 5.0), (250.0, 2.0), (350.0, 10.0)):
                ll = ResistiveLoadLine(ub, ra)
                plain = find_intersections(points, ll, ug2_filter=ug2_f)
                assert plain == find_intersections(curves, ll)

    def test_model_intersections_physical(self, el84) -> None:
        model, _ = el84
        ll = ResistiveLoadLine(300.0, 5.0)
        isects = find_intersections_model(
            model, ll, UG1_CURVES, ug2=250.0, ua_range=(1.0, 400.0))
        assert len(isects) == len(UG1_CURVES)
        for p in isects:
            # every intersection lies ON the load line and conducts
            assert p["ia"] == pytest.approx(ll.ia_at_ua(p["ua"]), abs=1e-3)
            assert p["ia"] > 0.0

    def test_transformer_bias_path_still_works(self, el84) -> None:
        model, _ = el84
        ll = TransformerLoadLine(300.0, ra_dc=0.1, ra_ac=5.0)
        isects = find_intersections_model(
            model, ll, UG1_CURVES, ug2=250.0, ua_range=(1.0, 400.0),
            ug1_bias=-7.0)
        assert len(isects) >= 3
        # AC line lets Ua exceed Ub — the signature of the Q-point path
        assert max(p["ua"] for p in isects) > 300.0


# ── the curves of a pair, laid out once ──────────────────────────────

class TestThePairOnSurfacesHandedIn:
    def test_pp_distortion_with_surfaces_identical(self, el84) -> None:
        _, points = el84
        ll = PushPullLoadLine(300.0, ra_aa=8.0)
        # the measured surfaces the pair is solved on depend on neither
        # the supply voltage nor the load: one pair serves every line
        surfaces = build_pair_surfaces(points, None, 250.0)
        for line in (ll, PushPullLoadLine(280.0, ra_aa=10.0)):
            plain = pp_distortion(points, line, -7.0, ug2_filter=250.0)
            fast = pp_distortion(points, line, -7.0, ug2_filter=250.0,
                                 surfaces=surfaces)
            assert plain == fast
            assert 0.0 < plain["thd"] < 70.0    # physical sanity


# ── vectorized DFT Newton vs verbatim scalar reference ───────────────

class TestDftNewtonEquivalence:
    def test_se_matches_scalar_reference(self, el84) -> None:
        """The vector Newton must reproduce the former per-sample scalar
        loop bit-for-bit (same cold start, same update sequence)."""
        model, _ = el84
        ll = ResistiveLoadLine(300.0, 5.0)
        n = 128                                  # keep the reference fast
        ug2 = 250.0

        def reference_ia_t(bias: float, hs: float) -> np.ndarray:
            ll_fn = ll.ia_at_ua
            t = np.arange(n)
            ug1_t = bias + hs * np.cos(2.0 * np.pi * t / n)
            eps = ll.endpoints()
            ua_guess = (eps[0][0] + eps[1][0]) / 2.0
            ia_t = np.zeros(n)
            for i in range(n):
                g = float(ug1_t[i])
                ua = ua_guess
                for _ in range(30):
                    err = model.ia(ua, g, ug2) - ll_fn(ua)
                    if abs(err) < FIXED_POINT_CONVERGENCE_MA:
                        break
                    err2 = model.ia(ua + 0.5, g, ug2) - ll_fn(ua + 0.5)
                    deriv = (err2 - err) / 0.5
                    if abs(deriv) > 1e-6:
                        ua -= err / deriv
                    else:
                        ua += 1.0 if err > 0 else -1.0
                    ua = max(0.0, ua)
                ia_t[i] = max(0.0, model.ia(ua, g, ug2))
            return ia_t

        for bias, hs in ((-7.0, 4.0), (-9.0, 6.0)):   # incl. near-clipping
            ref = reference_ia_t(bias, hs)
            spec = np.fft.rfft(ref)
            mag = np.abs(spec) * 2.0 / n
            hd = {k: mag[k] / mag[1] * 100.0 for k in range(2, 10)}
            thd_ref = math.sqrt(sum(v * v for v in hd.values()))
            r = compute_distortion_dft(model, ll, ug1_bias=bias,
                                       half_swing=hs, ug2=ug2, ub=300.0,
                                       n_samples=n)
            assert r["thd"] == pytest.approx(thd_ref, abs=1e-9)

    def test_degenerate_derivative_uses_kick_step(self) -> None:
        """|deriv| ≤ 1e-6 → ±1 V kick instead of a Newton step (the branch
        never fires on smooth models, so pin it directly)."""
        from lm19.amplifier.circuit_solver import _NEWTON_KICK_STEP_V, _newton_solve_vec

        calls: list = []

        def flat_ia(ua_arr, _g):
            calls.append(np.array(ua_arr))
            return np.full_like(np.asarray(ua_arr, dtype=float), 5.0)

        ua, n_div, _ = _newton_solve_vec(
            flat_ia, lambda ua_arr: np.zeros_like(np.asarray(ua_arr)),
            np.array([-7.0]), 100.0, max_iter=3)
        # flat err=+5 → three kicks of +1 V from 100
        assert ua[0] == pytest.approx(100.0 + 3 * _NEWTON_KICK_STEP_V)
        assert n_div == 1                        # never converged

    def test_pp_dft_matched_pair_cancels_even_harmonics(self, el84) -> None:
        from lm19.amplifier import compute_distortion_dft_pp
        model, _ = el84
        ll = PushPullLoadLine(300.0, ra_aa=8.0)
        r = compute_distortion_dft_pp(model, ll, ug1_bias=-7.0,
                                      half_swing=4.0, ug2=250.0)
        assert r is not None
        assert r["hd2"] < 1e-4   # odd-symmetric composite (solver-tolerance noise ~1e-6..1e-5)
        assert 0.0 < r["thd"] < 70.0
        assert r["pout_mw"] > 0.0
        assert r["iq_per_tube"] > 0.0


# ── cancellation + progress plumbing ─────────────────────────────────

class TestRefineCancelAndProgress:
    def _constraints(self) -> OptimizerConstraints:
        return OptimizerConstraints(
            pa_max_w=12.0, ug1_range=(-12.0, -2.0), ra_range=(2.0, 10.0),
            ub_range=(250.0, 350.0), ug2_range=(200.0, 300.0),
            ub_steps=2, ug2_steps=2, ra_steps=4, ug1_steps=4,
            hd_method=HD_METHOD_AUTO,
        )

    def test_refine_cancelled_returns_none(self, el84) -> None:
        model, _ = el84
        c = self._constraints()
        res = optimize_model(model, c, ug1_values=UG1_CURVES)
        assert res.best is not None
        out = refine_optimum(res.best, points=None, model=model,
                             constraints=c, ug1_values=UG1_CURVES,
                             cancelled=lambda: True)
        assert out is None

    def test_grid_progress_monotonic_and_complete(self, el84) -> None:
        model, points = el84
        c = self._constraints()
        seen: list = []
        optimize_model(model, c, ug1_values=UG1_CURVES,
                       on_progress=lambda d, t: seen.append((d, t)))
        assert seen, "on_progress never fired"
        dones = [d for d, _ in seen]
        assert dones == sorted(dones)
        assert seen[-1][0] == seen[-1][1]       # finished the whole grid

        seen.clear()
        c2 = self._constraints()
        c2.ug2_range = None
        optimize_measurements(points, ub=300.0, constraints=c2,
                              ug2_values=[250.0],
                              on_progress=lambda d, t: seen.append((d, t)))
        assert seen and seen[-1][0] == seen[-1][1]
