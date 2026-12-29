"""Dedup guards, maintainability.

- compute_pa_avg is solved by the solver of the DFT
  (_newton_solve_vec), and what a solver leaves without a root is
  counted and said by each of the four that solve a cycle.
- the gm/ra priority (model -> numerical -> SRK) lives in
  _resolve_tube_params; both call sites (SE and the CF twin) must
  go through it and produce the same resolution.
- cluster_nominal/nominal_key — single implementation in
  lm19/plotting/grids.py; curve_data imports the same one
  (identity), the ratchet bans new private copies.
"""

from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from typing import Dict, List

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]

from lm19.amplifier.constants import (
    N_PA_SAMPLES,
    SRK_CHECK_DIVERGENCE,
)
from lm19.amplifier.distortion import (
    compute_distortion_chebyshev_pp_model,
    compute_distortion_dft,
    compute_distortion_dft_pp,
)
from lm19.amplifier.circuit_solver import _DFT_NEWTON_MAX_ITER_SE
from lm19.amplifier.loadlines import (
    CathodeFollowerLoadLine,
    PushPullLoadLine,
    ResistiveLoadLine,
)
from lm19.amplifier.sweeps import compute_pa_avg
from lm19.amplifier.stage_params import (
    _resolve_tube_params,
    compute_stage_params,
)


# ═══════════════════════════════════════════════════════════════════
#  Fake models (both ia and ia_array use bit-identical arithmetic:
#  d·sqrt(d) — math.sqrt/np.sqrt are IEEE-correctly-rounded, unlike **1.5)
# ═══════════════════════════════════════════════════════════════════

class _SpaceChargeModel:
    """Koren-like triode: ia = k*max(ug1 + ua/mu, 0)^(3/2) (mA)."""

    def __init__(self, k: float = 2.0, mu: float = 10.0) -> None:
        self.k = k
        self.mu = mu

    def ia(self, ua: float, ug1: float, ug2: float = 0.0) -> float:
        d = max(ug1 + ua / self.mu, 0.0)
        return self.k * d * math.sqrt(d)

    def ia_array(self, ua: np.ndarray, ug1: np.ndarray,
                 ug2: float = 0.0) -> np.ndarray:
        d = np.maximum(np.asarray(ug1, dtype=float)
                       + np.asarray(ua, dtype=float) / self.mu, 0.0)
        return self.k * d * np.sqrt(d)


class _StepModel:
    """A current that jumps at an anode voltage. Where the circuit is to
    pass there, no anode voltage satisfies it and no solver finds one."""

    def __init__(self, at_v: float) -> None:
        self.at_v = at_v

    def ia(self, ua: float, ug1: float, ug2: float = 0.0) -> float:
        return 10.0 + 2.0 * (ug1 + 5.0) + (200.0 if ua >= self.at_v else 0.0)


class _LinearModel:
    """ia = i0 + gm*(ug1-ug1_ref) + slope*(ua-ua_ref): model_gm_ra
    yields exactly gm and ra = 1/slope (central differences are linear)."""

    def __init__(self, gm: float = 5.0, slope: float = 0.1,
                 i0: float = 10.0, ug1_ref: float = -2.0,
                 ua_ref: float = 200.0) -> None:
        self.gm = gm
        self.slope = slope
        self.i0 = i0
        self.ug1_ref = ug1_ref
        self.ua_ref = ua_ref

    def ia(self, ua: float, ug1: float, ug2: float = 0.0) -> float:
        return max(0.0, self.i0 + self.gm * (ug1 - self.ug1_ref)
                   + self.slope * (ua - self.ua_ref))


class TestPaAvgSharedNewton:
    """The average dissipation under signal is solved by the solver the
    DFT uses, and says what it could not solve."""

    @pytest.mark.parametrize("solve, line, jump_v", [
        (compute_pa_avg, ResistiveLoadLine(ub=300.0, ra=3.0), 100.0),
        (compute_distortion_dft, ResistiveLoadLine(ub=300.0, ra=3.0), 100.0),
        # the pair rests at 279 V, the swing takes a tube of it 16 V lower
        (compute_distortion_dft_pp, PushPullLoadLine(ub=300.0, ra_aa=8.0), 275.0),
        (compute_distortion_chebyshev_pp_model,
         PushPullLoadLine(ub=300.0, ra_aa=8.0), 275.0)],
        ids=lambda value: getattr(value, "__name__", ""))
    def test_samples_without_a_root_are_counted_and_said(self, solve, line,
                                                         jump_v, caplog):
        with caplog.at_level(logging.WARNING, logger="lm19.amplifier"):
            found = solve(_StepModel(jump_v), line, ug1_bias=-5.0, half_swing=2.0)
        assert found is not None
        assert isinstance(found["n_not_converged"], int)
        assert found["n_not_converged"] > 0
        assert "did not converge" in caplog.text

    def test_call_site_uses_shared_solver(self, monkeypatch):
        """Dedup discriminator: reverting to the scalar loop keeps
        equivalence — only a call-site spy catches it."""
        import lm19.amplifier.sweeps as sw
        seen: Dict = {}
        orig = sw._newton_solve_vec

        def spy(ia_fn, ll_fn, ug1_arr, ua_init, max_iter):
            seen["max_iter"] = max_iter
            seen["n"] = int(np.asarray(ug1_arr).shape[0])
            return orig(ia_fn, ll_fn, ug1_arr, ua_init, max_iter)

        monkeypatch.setattr(sw, "_newton_solve_vec", spy)
        r = compute_pa_avg(_SpaceChargeModel(),
                           ResistiveLoadLine(ub=300.0, ra=10.0),
                           ug1_bias=-8.0, half_swing=3.0, ub=300.0)
        assert r is not None
        assert seen.get("max_iter") == _DFT_NEWTON_MAX_ITER_SE
        assert seen.get("n") == N_PA_SAMPLES


# ═══════════════════════════════════════════════════════════════════
#  The single gm/ra resolver and both of its call sites
# ═══════════════════════════════════════════════════════════════════

def _make_intersections() -> List[Dict]:
    return [
        {"ug1": -1.0, "ua": 205.0, "ia": 12.0},
        {"ug1": -3.0, "ua": 195.0, "ia": 8.0},
    ]


def _make_numerical_points(gm: float = 2.0, slope: float = 0.05) -> List[Dict]:
    """Linear law -> _numerical_gm_ra yields exactly gm and ra=1/slope."""
    pts: List[Dict] = []
    for ug1 in (-1.0, -2.0, -3.0):
        for ua in range(160, 250, 10):
            ia = 10.0 + gm * (ug1 + 2.0) + slope * (float(ua) - 200.0)
            pts.append({"ua": float(ua), "ug1": ug1, "ia": ia})
    return pts


class TestResolveTubeParams:
    """Priority model -> numerical -> SRK; the sources give DIFFERENT
    values (degenerate data would hide a wrong routing)."""

    _SRK = {"s": 1.0, "r": 40.0}          # gm=1, ra=40 — unlike others
    _MODEL = _LinearModel(gm=5.0, slope=0.1)   # gm=5, ra=10
    # points: gm=2, ra=20

    def test_model_wins_over_numerical_and_srk(self):
        r = _resolve_tube_params(_make_intersections(), -2.0, self._SRK,
                                 _make_numerical_points(), self._MODEL, 0.0)
        assert r is not None
        assert r["method"] == "model"
        assert r["gm"] == pytest.approx(5.0, rel=1e-6)
        assert r["ra"] == pytest.approx(10.0, rel=1e-6)

    def test_numerical_when_no_model(self):
        r = _resolve_tube_params(_make_intersections(), -2.0, self._SRK,
                                 _make_numerical_points(), None, 0.0)
        assert r is not None
        assert r["method"] == "numerical"
        # (a straight line, of what is taken to go by the power three halves)
        assert r["gm"] == pytest.approx(2.0, rel=1e-3)
        assert r["ra"] == pytest.approx(20.0, rel=1e-3)

    def test_srk_fallback_with_and_without_k(self):
        r = _resolve_tube_params(_make_intersections(), -2.0,
                                 {"s": 1.0, "r": 40.0, "k": 77.0},
                                 None, None, 0.0)
        assert r is not None
        assert (r["method"], r["gm"], r["ra"], r["mu"]) == \
            ("srk", 1.0, 40.0, 77.0)
        assert r["srk_check"] is None      # SRK is the source — no cross-check
        r2 = _resolve_tube_params(_make_intersections(), -2.0,
                                  {"s": 1.0, "r": 40.0}, None, None, 0.0)
        assert r2 is not None and r2["mu"] == pytest.approx(40.0)

    def test_none_when_no_source(self):
        assert _resolve_tube_params(_make_intersections(), -2.0,
                                    None, None, None, 0.0) is None
        # Falsy s — SRK inapplicable (boundary: 0 does not count as data).
        assert _resolve_tube_params(_make_intersections(), -2.0,
                                    {"s": 0.0, "r": 40.0},
                                    None, None, 0.0) is None

    def test_srk_cross_check_divergence_propagates_to_both_twins(self):
        """Twins: SE and CF must propagate divergence identically."""
        srk_off = {"s": 15.0, "r": 10.0}   # gm x3 vs model -> divergence
        inter = _make_intersections()
        se = compute_stage_params(inter, ResistiveLoadLine(ub=300.0, ra=10.0),
                                  ug1_bias=-2.0, srk=srk_off,
                                  model=self._MODEL)
        cf = compute_stage_params(inter,
                                     CathodeFollowerLoadLine(
                                         ub=300.0, rk=10.0, rl=0.0),
                                     ug1_bias=-2.0, srk=srk_off,
                                     model=self._MODEL)
        assert se is not None and cf is not None
        assert se["method"] == cf["method"] == "model"
        assert se["srk_check"] == cf["srk_check"] == SRK_CHECK_DIVERGENCE
        assert se["srk_divergence_pct"] == cf["srk_divergence_pct"] > 0

    def test_both_call_sites_route_through_resolver(self, monkeypatch):
        """Call site vs function: an inline block returning in EITHER
        of the two functions is visible only through a resolver spy."""
        import lm19.amplifier.stage_params as sp
        calls: List[str] = []
        orig = sp._resolve_tube_params

        def spy(*args, **kwargs):
            calls.append("hit")
            return orig(*args, **kwargs)

        monkeypatch.setattr(sp, "_resolve_tube_params", spy)
        inter = _make_intersections()
        se = compute_stage_params(inter, ResistiveLoadLine(ub=300.0, ra=10.0),
                                  ug1_bias=-2.0, model=self._MODEL)
        assert se is not None and len(calls) == 1
        cf = compute_stage_params(inter,
                                     CathodeFollowerLoadLine(
                                         ub=300.0, rk=10.0, rl=0.0),
                                     ug1_bias=-2.0, model=self._MODEL)
        assert cf is not None and len(calls) == 2

    def test_twins_agree_on_resolution(self):
        """Same inputs -> same gm/ra/mu/method in SE and CF."""
        inter = _make_intersections()
        pts = _make_numerical_points()
        se = compute_stage_params(inter, ResistiveLoadLine(ub=300.0, ra=10.0),
                                  ug1_bias=-2.0, points=pts)
        cf = compute_stage_params(inter,
                                     CathodeFollowerLoadLine(
                                         ub=300.0, rk=10.0, rl=0.0),
                                     ug1_bias=-2.0, points=pts)
        assert se is not None and cf is not None
        for k in ("gm", "ra", "mu", "method"):
            assert se[k] == cf[k], k


# ═══════════════════════════════════════════════════════════════════
#  Single implementation of cluster_nominal / nominal_key
# ═══════════════════════════════════════════════════════════════════

class TestClusterNominalSingleSource:

    def test_curve_data_aliases_are_grids_functions(self):
        from lm19 import curve_data
        from lm19.plotting import grids
        assert curve_data._cluster_nominal is grids.cluster_nominal
        assert curve_data._nominal_key is grids.nominal_key

    def test_single_definition_ratchet(self):
        """Exactly one def cluster_nominal/nominal_key in the project
        (lm19/, app/, tools/) — new private copies fail the test."""
        pat = re.compile(
            r"^\s*def\s+_?(cluster_nominal|nominal_key)\s*\(", re.M)
        offenders: List[str] = []
        for sub in ("lm19", "app", "tools"):
            for py in (PROJECT_ROOT / sub).rglob("*.py"):
                for m in pat.finditer(py.read_text(encoding="utf-8")):
                    offenders.append(f"{py.relative_to(PROJECT_ROOT)}"
                                     f":{m.group(0).strip()}")
        assert sorted(offenders) == [
            "lm19\\plotting\\grids.py:def cluster_nominal(",
            "lm19\\plotting\\grids.py:def nominal_key(",
        ], offenders

    def test_shuffled_input_clusters_identically(self):
        """Unsorted input (sorted != input order) — a mutation without
        internal sorting is visible."""
        from lm19.curve_data import _cluster_nominal, _nominal_key
        shuffled = [5.03, 0.0, 5.0, 0.02, 10.1, 10.08]
        noms = _cluster_nominal(shuffled, threshold=0.1)
        assert noms == [0.0, 5.0, 10.08]
        assert _nominal_key(5.01, noms) == 5.0
        assert _nominal_key(10.2, noms) == 10.08
