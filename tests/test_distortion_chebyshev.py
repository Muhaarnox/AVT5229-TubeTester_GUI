"""Tests for compute_distortion_chebyshev() — Chebyshev polynomial HD analysis.

The harmonics it reads, beside the other methods -- test_distortion_cross.py;
which crossings enter the fit -- test_chebyshev_window.py.
"""

import pytest

from lm19.amplifier import compute_distortion_chebyshev
from lm19.amplifier.constants import (
    HD_METHOD_CHEBYSHEV,
)


def _make_pts_from_func(func, ug1_range=(-10.0, -1.0), n=20, ub=250.0, ra=5.0):
    """Generate intersection points from Ia = func(Ug1) on resistive load line."""
    pts = []
    for i in range(n):
        ug1 = ug1_range[0] + (ug1_range[1] - ug1_range[0]) * i / (n - 1)
        ia = max(0.0, func(ug1))
        ua = ub - ia * ra
        pts.append({"ug1": ug1, "ua": ua, "ia": ia})
    return pts


# ═══════════════════════════════════════════════════════════════════
# Boundary cases
# ═══════════════════════════════════════════════════════════════════

class TestBoundary:
    """Edge cases and insufficient data. A swing set, from the threshold up
    -- tests/test_a_swing_set_is_the_swing_read.py."""

    @pytest.mark.parametrize("crossings", [
        [{"ug1": -10.0, "ua": 200.0, "ia": 5.0}, {"ug1": -5.0, "ua": 180.0, "ia": 10.0}],
        [{"ug1": -10.0 + i, "ua": 200.0, "ia": 10.0} for i in range(15)]],
        ids=["two crossings", "a current the grid does not move"])
    def test_no_figures(self, crossings):
        assert compute_distortion_chebyshev(crossings, ug1_bias=-7.0, half_swing=2.0) is None

    @pytest.mark.parametrize("bias, rest, widest", [
        (None, -5.5, 4.5), (-7.0, -7.0, 3.0), (-2.5, -2.5, 1.5)],
        ids=["no bias: the middle", "nearer to the lower end", "nearer to the upper end"])
    def test_with_no_swing_set_it_takes_the_widest(self, bias, rest, widest):
        """As far to either side as the nearer end of the scan, -10 or -1 V."""
        pts = _make_pts_from_func(lambda ug1: 10.0 + 2.0 * (ug1 + 5.5), n=20)
        r = compute_distortion_chebyshev(pts, ug1_bias=bias)
        assert (r["ug1_0"], r["half_swing"]) == pytest.approx((rest, widest))


# ═══════════════════════════════════════════════════════════════════
# Stability with different point counts
# ═══════════════════════════════════════════════════════════════════

class TestStability:
    """Results should be stable across different point densities."""

    @pytest.mark.parametrize("n_pts", [8, 10, 11, 12, 15, 20, 30, 50])
    def test_the_number_of_crossings_does_not_show(self, n_pts):
        """A parabola through any number of its points is that parabola: 22.5
        percent of the second harmonic and nothing else."""
        pts = _make_pts_from_func(
            lambda ug1: 10.0 + 2.0 * (ug1 + 7.0) + 0.3 * (ug1 + 7.0) ** 2, n=n_pts)
        r = compute_distortion_chebyshev(pts, ug1_bias=-7.0, half_swing=3.0)
        assert r["hd2"] == pytest.approx(22.5, rel=1e-6)
        assert r["thd"] == pytest.approx(22.5, rel=1e-6)

    def test_custom_max_harmonic(self):
        pts = _make_pts_from_func(lambda ug1: 10.0 + 2.0 * (ug1 + 7.0), n=20)
        r = compute_distortion_chebyshev(pts, ug1_bias=-7.0, half_swing=3.0, max_harmonic=5)
        assert r is not None
        assert "hd5" in r
        assert "hd6" not in r
        assert r["max_harmonic"] == 5


# ═══════════════════════════════════════════════════════════════════
# Metadata
# ═══════════════════════════════════════════════════════════════════

class TestMetadata:
    """What stands in the result beside the harmonics, of a straight stage:
    10 mA at rest at -7 V, 2 mA/V, 5 kOhm from 250 V."""

    @pytest.mark.parametrize("ub, supplied", [(250.0, (2500.0, 3.6)), (None, (None, None))])
    def test_the_rest_point_and_the_power(self, ub, supplied):
        """12 mA by 60 V from peak to peak: 90 mW, and with the supply named
        what it gives and the share of it that goes out."""
        pts = _make_pts_from_func(lambda ug1: 10.0 + 2.0 * (ug1 + 7.0), n=20)
        r = compute_distortion_chebyshev(pts, ug1_bias=-7.0, half_swing=3.0, ub=ub)
        assert r["method"] == HD_METHOD_CHEBYSHEV
        assert (r["ug1_0"], r["ua_0"], r["ia_0"]) == pytest.approx((-7.0, 200.0, 10.0))
        assert r["pout_mw"] == pytest.approx(90.0)
        assert (r["pdc_mw"], r["eta_pct"]) == (
            supplied if ub is None else pytest.approx(supplied))
