"""Tests for lm19.plotting.grids — pure computation, no Qt required."""


import numpy as np
import pytest

from lm19.plotting.grids import (
    cluster_nominal,
    nominal_key,
    filter_ug2_slice,
    filter_ug2_multi,
    build_ia_grid,
    build_ia_grid_averaged,
    compute_gm_rp_grids,
    build_pa_grid,
    slopes_at_the_centres,
)
from tests._fixtures import TRIODE_MU, LawTriode


def _make_triode_points(n_ug1=3, n_ua=5, ug2=0.0):
    """Simple triode-like grid: Ia linear in Ua and Ug1."""
    pts = []
    for ug1_idx in range(n_ug1):
        ug1 = -1.0 * ug1_idx
        for ua_idx in range(n_ua):
            ua = 50.0 + ua_idx * 50.0
            ia = max(0.0, 10.0 + ug1 * 2.0 + ua * 0.05)
            pts.append({"ua": ua, "ia": ia, "ug1": ug1, "ug2": ug2,
                        "ig2": 0.0, "uh": 6.3, "ih": 0.3})
    return pts


def _make_pentode_points(n_ug1=3, n_ua=5, ug2_values=None):
    """Pentode-like grid with multiple Ug2."""
    if ug2_values is None:
        ug2_values = [150.0, 250.0]
    pts = []
    for ug2 in ug2_values:
        for ug1_idx in range(n_ug1):
            ug1 = -1.0 * ug1_idx
            for ua_idx in range(n_ua):
                ua = 50.0 + ua_idx * 50.0
                ia = max(0.0, 10.0 + ug1 * 2.0 + ua * 0.03 + ug2 * 0.01)
                pts.append({"ua": ua, "ia": ia, "ug1": ug1, "ug2": ug2,
                            "ig2": 0.5, "uh": 6.3, "ih": 0.3})
    return pts


# =====================================================================
# filter_ug2_slice
# =====================================================================

class TestFilterUg2Slice:

    def test_pentode_filters_to_target(self):
        pts = _make_pentode_points(ug2_values=[150.0, 250.0])
        result = filter_ug2_slice(
            pts, is_triode=False,
            select_ug2_slice=lambda p: 250.0,
            ug2_cluster_thr=2.0,
        )
        ug2_vals = {round(p["ug2"]) for p in result}
        assert ug2_vals == {250}
        assert len(result) < len(pts)

    def test_no_slice_callable_returns_all(self):
        pts = _make_pentode_points()
        result = filter_ug2_slice(pts, is_triode=False, select_ug2_slice=None)
        assert len(result) == len(pts)

    def test_empty_points(self):
        result = filter_ug2_slice([], is_triode=True)
        assert result == []


# =====================================================================
# filter_ug2_multi
# =====================================================================

class TestFilterUg2Multi:

    def test_pentode_all_groups(self):
        pts = _make_pentode_points(ug2_values=[150.0, 250.0])
        groups = filter_ug2_multi(pts, is_triode=False)
        assert len(groups) == 2
        assert 150.0 in groups
        assert 250.0 in groups

    def test_pentode_selected_subset(self):
        pts = _make_pentode_points(ug2_values=[100.0, 200.0, 300.0])
        groups = filter_ug2_multi(pts, is_triode=False, ug2_targets=[200.0])
        assert len(groups) == 1
        assert 200.0 in groups
        for p in groups[200.0]:
            assert p["ug2"] == pytest.approx(200.0)

    def test_pentode_multiple_selected(self):
        pts = _make_pentode_points(ug2_values=[100.0, 200.0, 300.0])
        groups = filter_ug2_multi(pts, is_triode=False, ug2_targets=[100.0, 300.0])
        assert len(groups) == 2
        assert 100.0 in groups
        assert 300.0 in groups
        assert 200.0 not in groups

    def test_empty_points(self):
        groups = filter_ug2_multi([], is_triode=False)
        assert groups == {}

    def test_none_targets_returns_all(self):
        pts = _make_pentode_points(ug2_values=[150.0, 250.0])
        groups = filter_ug2_multi(pts, is_triode=False, ug2_targets=None)
        assert len(groups) == 2


# =====================================================================
# build_ia_grid
# =====================================================================

class TestBuildIaGrid:

    def test_basic_grid(self):
        pts = _make_triode_points(n_ug1=3, n_ua=5)
        g = build_ia_grid(pts)
        assert g is not None
        assert len(g["ua_vals"]) == 5
        assert len(g["ug1_vals"]) == 3
        assert g["ia_grid"].shape == (3, 5)
        assert not np.any(np.isnan(g["ia_grid"]))

    def test_nan_for_missing_cells(self):
        pts = _make_triode_points(n_ug1=3, n_ua=5)
        pts = [p for p in pts if not (p["ug1"] == 0.0 and p["ua"] == 250.0)]
        g = build_ia_grid(pts)
        assert g is not None
        assert np.isnan(g["ia_grid"][2, 4])  # ug1=0 is index 2, ua=250 is index 4

    def test_too_few_points(self):
        pts = [{"ua": 100, "ug1": -1, "ia": 5}]
        assert build_ia_grid(pts) is None

    def test_single_ua_returns_none(self):
        pts = [{"ua": 100, "ug1": -i, "ia": i * 5.0} for i in range(5)]
        assert build_ia_grid(pts) is None

    def test_clustering_merges_close_ua(self):
        pts = []
        for ua in [99.8, 100.0, 100.2, 200.0]:
            for ug1 in [-2, -1, 0]:
                pts.append({"ua": ua, "ug1": ug1, "ia": 5.0})
        g = build_ia_grid(pts, ua_cluster_thr=1.0)
        assert g is not None
        assert len(g["ua_vals"]) == 2


# =====================================================================
# build_ia_grid_averaged
# =====================================================================

class TestBuildIaGridAveraged:

    def test_averages_duplicates(self):
        pts = [
            {"ua": 100, "ug1": -1, "ia": 4.0},
            {"ua": 100, "ug1": -1, "ia": 6.0},
            {"ua": 200, "ug1": -1, "ia": 8.0},
            {"ua": 100, "ug1": 0, "ia": 10.0},
            {"ua": 200, "ug1": 0, "ia": 12.0},
        ]
        g = build_ia_grid_averaged(pts)
        assert g is not None
        # (ug1=-1, ua=100) should be average of 4.0 and 6.0 = 5.0
        ug1_idx = g["ug1_vals"].index(nominal_key(-1, g["ug1_vals"]))
        ua_idx = g["ua_vals"].index(nominal_key(100, g["ua_vals"]))
        assert g["ia_grid"][ug1_idx, ua_idx] == pytest.approx(5.0)


# =====================================================================
# compute_gm_rp_grids
# =====================================================================

class TestComputeGmRpGrids:

    def test_linear_ia_constant_gm(self):
        """Ia linear in Ug1 → constant Gm."""
        ua_vals = [100, 200, 300]
        ug1_vals = [-3, -2, -1, 0]
        # Ia = 5 + 2*ug1 + 0.05*ua (Gm = dIa/dUg1 = 2 mA/V)
        ia = np.array([
            [5 + 2 * ug1 + 0.05 * ua for ua in ua_vals]
            for ug1 in ug1_vals
        ], dtype=float)
        gm, rp = compute_gm_rp_grids(ua_vals, ug1_vals, ia)
        assert gm.shape == (3, 3)  # n_ug1-1 x n_ua
        # Gm should be 2.0 everywhere
        valid = gm[~np.isnan(gm)]
        np.testing.assert_allclose(valid, 2.0, atol=0.01)

    def test_linear_ia_constant_rp(self):
        """Ia linear in Ua → constant Rp."""
        ua_vals = [100, 200, 300]
        ug1_vals = [-2, -1, 0]
        # Ia = 5 + 0.05*ua → dIa/dUa = 0.05 → Rp = 1/0.05 = 20 kΩ
        ia = np.array([
            [5 + 0.05 * ua for ua in ua_vals]
            for ug1 in ug1_vals
        ], dtype=float)
        _, rp = compute_gm_rp_grids(ua_vals, ug1_vals, ia)
        assert rp.shape == (3, 2)  # n_ug1 x n_ua-1
        valid = rp[~np.isnan(rp)]
        np.testing.assert_allclose(valid, 20.0, atol=0.01)

    def test_a_falling_curve_has_no_rp(self):
        """The kink of a tetrode: 60 mA at 100 V, 50 at 150, 70 at 250. Its
        magnitude stood on the map as an ordinary 5 kOhm."""
        ua_vals, ug1_vals = [100.0, 150.0, 250.0], [-2.0, -1.0]
        ia = np.array([[60.0, 50.0, 70.0], [80.0, 70.0, 90.0]])
        _, rp = compute_gm_rp_grids(ua_vals, ug1_vals, ia)
        assert np.isnan(rp[:, 0]).all()
        np.testing.assert_allclose(rp[:, 1], 5.0)
        gm_mid, rp_mid = slopes_at_the_centres(ua_vals, ug1_vals, ia)
        # (and no mu, which is the product of the two)
        assert np.isnan(rp_mid[0, 0]) and np.isnan(gm_mid[0, 0])
        assert rp_mid[0, 1] == pytest.approx(5.0) and gm_mid[0, 1] == pytest.approx(20.0)

    def test_constant_ia_has_no_rp(self):
        """Ia constant in Ua → no current step to read a slope off."""
        ua_vals = [100, 200, 300]
        ug1_vals = [-2, -1, 0]
        ia = np.full((3, 3), 10.0)
        _, rp = compute_gm_rp_grids(ua_vals, ug1_vals, ia)
        assert np.all(np.isnan(rp))

    def test_nan_propagation(self):
        """NaN in Ia grid → NaN in Gm/Rp."""
        ua_vals = [100, 200]
        ug1_vals = [-1, 0]
        ia = np.array([[np.nan, 5.0], [3.0, 7.0]])
        gm, rp = compute_gm_rp_grids(ua_vals, ug1_vals, ia)
        assert np.isnan(gm[0, 0])
        assert np.isnan(rp[0, 0])

    def test_gm_units(self):
        """Gm in mA/V: Ia in mA, Ug1 in V."""
        ua_vals = [100, 200]
        ug1_vals = [-2, -1]  # 1V step
        # Ia at ug1=-2: [4, 6], at ug1=-1: [8, 10] → dIa = 4, dUg1 = 1 → Gm = 4
        ia = np.array([[4.0, 6.0], [8.0, 10.0]])
        gm, _ = compute_gm_rp_grids(ua_vals, ug1_vals, ia)
        np.testing.assert_allclose(gm[0, :], [4.0, 4.0])

    def test_rp_units(self):
        """Rp in kΩ: Ia in mA, Ua in V."""
        ua_vals = [100, 200]  # 100V step
        ug1_vals = [-1, 0]
        # Ia at ua=100: 5, at ua=200: 10 → dIa = 5 mA, dUa = 100V → Rp = 100/5 = 20 kΩ
        ia = np.array([[5.0, 10.0], [5.0, 10.0]])
        _, rp = compute_gm_rp_grids(ua_vals, ug1_vals, ia)
        np.testing.assert_allclose(rp[:, 0], [20.0, 20.0])


# =====================================================================
# slopes_at_the_centres: the two that mu is the product of
# =====================================================================

class TestTheSlopesBetweenTwoLevels:

    def test_known_mu(self):
        """mu = Gm * Rp. Gm=2, Rp=50 → mu=100 (like a 12AX7)."""
        ua_vals = [100, 200, 300]
        ug1_vals = [-2, -1, 0]
        # Ia = 2*ug1 + 0.02*ua → Gm=2, slope_ua=0.02 → Rp=50
        ia = np.array([
            [2 * ug1 + 0.02 * ua for ua in ua_vals]
            for ug1 in ug1_vals
        ], dtype=float)
        gm_mid, rp_mid = slopes_at_the_centres(ua_vals, ug1_vals, ia)
        assert gm_mid.shape == rp_mid.shape == (2, 2)
        np.testing.assert_allclose(gm_mid * rp_mid, 100.0, atol=1.0)

    @pytest.mark.parametrize("low, high, told", [
        (4, 4, True), (2, 60, True), (60, 2, True), (3, 3, True),
        (2, 3, False), (0, 5, False), (8, -5, False), (-2, 12, True)])
    def test_its_two_current_steps_together_have_to_be_read(
            self, low: int, high: int, told: bool):
        """In counts of the reading, over ten volts. Asked of each of the two,
        half the map of a pentode had no value: the step of one curve of its
        plateau is as often as not too small."""
        ia = np.array([[10.0, 10.0 + low * 0.01], [15.0, 15.0 + high * 0.01]])
        gm_mid, rp_mid = slopes_at_the_centres([100.0, 110.0], [-2.0, -1.0], ia)
        assert np.isfinite(rp_mid[0, 0]) == np.isfinite(gm_mid[0, 0]) == told
        if told:
            assert rp_mid[0, 0] == pytest.approx(2 * 10.0 / ((low + high) * 0.01))

    @pytest.mark.parametrize("cooler_ma, told", [(0.3, False), (0.9, False), (1.1, True)])
    def test_close_to_cut_off_each_step_has_to_be_read(self, cooler_ma: float, told: bool):
        """A curve of a few tenths of a milliamp bends there: its slope and
        that of the next level make no mean."""
        ia = np.array([[cooler_ma, cooler_ma + 0.04], [2.0, 2.2]])
        _gm, rp_mid = slopes_at_the_centres([100.0, 110.0], [-2.0, -1.0], ia)
        assert np.isfinite(rp_mid[0, 0]) == told
        ia[0, 1] = cooler_ma + 0.08         # (more than the grain by itself)
        assert np.isfinite(slopes_at_the_centres([100.0, 110.0], [-2.0, -1.0], ia)[1][0, 0])

    def test_they_are_judged_by_the_coarser_of_their_counts(self):
        """Above 20 mA an old file holds tenths: three of them are as much
        noise as three hundredths are below."""
        ia = np.array([[15.0, 15.04], [25.0, 25.3]])
        asked = dict(ua_vals=[100.0, 110.0], ug1_vals=[-2.0, -1.0], ia_grid=ia)
        assert np.isfinite(slopes_at_the_centres(**asked)[1][0, 0])
        assert np.isnan(slopes_at_the_centres(**asked, coarse_from_ma=20.0)[1][0, 0])

    def test_each_curve_is_read_between_its_own_measured_points(self):
        """The columns of the others cut a curve into steps too small to
        read; its own points stand further apart."""
        ua_vals = [100.0, 101.0, 102.0, 130.0]
        ia = np.array([[10.0, 10.01, 10.02, 10.3], [15.0, 15.01, 15.02, 15.3]])
        measured = np.array([[True, False, False, True]] * 2)
        levels = [-2.0, -1.0]
        assert np.isnan(slopes_at_the_centres(ua_vals, levels, ia)[1][0, :2]).all()
        rp_mid = slopes_at_the_centres(ua_vals, levels, ia, measured)[1]
        assert rp_mid[0] == pytest.approx([100.0] * 3)


class TestTheTwoSlopesOfMuAreOfOnePoint:
    """The tube of the 3/2 law has one mu everywhere. Its slopes change
    from level to level: the Rp of the lower level under the Gm between
    two of them read that tube as an uneven one."""

    UA = [50.0 + 25.0 * k for k in range(11)]       # 50 .. 300 V

    def _grids(self, step: float):
        tube = LawTriode()
        levels = [float(v) for v in np.arange(-10.0, 0.01, step)]
        ia = np.array([[tube.ia(ua, ug1) for ua in self.UA]
                       for ug1 in levels])
        return levels, slopes_at_the_centres(self.UA, levels, ia)

    def _conducting(self, levels):
        """The cells none of whose corners is cut off: at the edge of
        the cut-off a straight line between two nodes is no slope."""
        return np.array([[low + ua / TRIODE_MU > 0 for ua in self.UA[:-1]]
                         for low in levels[:-1]])

    @pytest.mark.parametrize("step", (0.5, 1.0, 2.0))
    def test_the_map_shows_the_mu_of_the_tube(self, step: float):
        levels, (gm_mid, rp_mid) = self._grids(step)
        inside = self._conducting(levels)
        assert inside.sum() >= 20
        assert (gm_mid * rp_mid)[inside] == pytest.approx(TRIODE_MU, rel=0.05)

    def test_both_slopes_are_those_at_the_centre_of_the_cell(self):
        tube = LawTriode()
        levels, (gm_mid, rp_mid) = self._grids(1.0)
        checked = 0
        for i, j in zip(*np.nonzero(self._conducting(levels))):
            ua = (self.UA[j] + self.UA[j + 1]) / 2.0
            ug1 = (levels[i] + levels[i + 1]) / 2.0
            if ug1 + ua / TRIODE_MU < 2.0:
                continue            # close to cut-off the law bends most
            assert gm_mid[i, j] == pytest.approx(tube.s(ua, ug1), rel=0.02)
            assert rp_mid[i, j] == pytest.approx(tube.r(ua, ug1), rel=0.02)
            checked += 1
        assert checked >= 20

    @pytest.mark.parametrize("corner", [(0, 0), (0, 1), (1, 0), (1, 1)])
    def test_a_cell_without_one_of_its_slopes_has_neither(self, corner: tuple):
        ia = np.array([[2 * ug1 + 0.02 * ua + 20.0 for ua in (100, 200, 300)]
                       for ug1 in (-2, -1, 0)], dtype=float)
        ia[corner] = np.nan
        gm_mid, rp_mid = slopes_at_the_centres([100, 200, 300], [-2, -1, 0], ia)
        assert np.isnan(gm_mid[0, 0]) and np.isnan(rp_mid[0, 0])
        assert gm_mid[1, 1] == pytest.approx(2.0) or corner == (1, 1)
        assert rp_mid[1, 1] == pytest.approx(50.0) or corner == (1, 1)


# =====================================================================
# build_pa_grid
# =====================================================================

class TestBuildPaGrid:

    def test_pa_values(self):
        pts = _make_triode_points(n_ug1=3, n_ua=5)
        g = build_pa_grid(pts)
        assert g is not None
        # Check one point: ua=100, ug1=-1 → ia = 10 + (-1)*2 + 100*0.05 = 13
        # Pa = 100 * 13 / 1000 = 1.3 W
        ug1_idx = g["ug1_vals"].index(nominal_key(-1, g["ug1_vals"]))
        ua_idx = g["ua_vals"].index(nominal_key(100, g["ua_vals"]))
        expected_ia = 10.0 + (-1) * 2.0 + 100 * 0.05
        expected_pa = 100.0 * expected_ia / 1000.0
        assert g["pa_grid"][ug1_idx, ua_idx] == pytest.approx(expected_pa, abs=0.005)

    def test_too_few_points(self):
        assert build_pa_grid([{"ua": 100, "ug1": -1, "ia": 5}]) is None


@pytest.mark.parametrize("readings, spread, levels", [
    ([1.0, 2.0, 3.0], 0.1, [1.0, 2.0, 3.0]),
    ([1.49, 1.50, 1.51], 0.03, [1.49]),
    ([1.0, 1.01, 2.0, 2.005, 3.0], 0.02, [1.0, 2.0, 3.0]),
    ([3.0, 1.0, 2.0], 0.02, [1.0, 2.0, 3.0]),
    ([5.0], 0.02, [5.0]),
    ([], 0.02, []),
], ids=["apart", "one level", "two read twice", "out of order", "one reading",
        "none"])
def test_readings_of_one_level_are_one_level(readings, spread, levels):
    """The first reading of a level names it."""
    assert cluster_nominal(readings, threshold=spread) == pytest.approx(levels)


@pytest.mark.parametrize("reading, levels, level", [
    (2.0, [1.0, 2.0, 3.0], 2.0), (1.8, [1.0, 2.0, 3.0], 2.0), (5.5, [], 5.5)],
    ids=["on a level", "next to one", "no levels"])
def test_a_reading_belongs_to_the_nearest_level(reading, levels, level):
    assert nominal_key(reading, levels) == pytest.approx(level)
