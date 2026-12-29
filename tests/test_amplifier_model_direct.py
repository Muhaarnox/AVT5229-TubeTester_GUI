"""Tests for amplifier direct model solver (find_intersections_model)."""

import pytest

from lm19.amplifier import (
    CathodeFollowerLoadLine,
    ResistiveLoadLine,
    PushPullLoadLine,
    find_intersections,
    find_intersections_model,
)
from lm19.tube_sim import load_model, quick_triode

# The solver halves its interval down to nothing: a crossing stands on the
# load line and on the curve of its grid voltage to a nanoampere.
CROSSING_MA = 1e-6


class TestFindIntersectionsModel:
    """Direct model solver vs point-based solver."""

    def test_matches_point_based(self):
        """The curves of the model and the points taken off them give the
        same crossings: what is left is the chord between two readings that
        stand 10 V of the anode apart."""
        model, points = quick_triode("12AX7")
        ll = ResistiveLoadLine(ub=250, ra=100)

        # Point-based
        isects_pts = find_intersections(points, ll)

        # Model-direct
        ug1_values = sorted({round(p["ug1"], 1) for p in points})
        isects_model = find_intersections_model(
            model, ll, ug1_values, ug2=0.0,
        )

        # every curve of the scan crosses the line, once
        assert [i["ug1"] for i in isects_pts] == ug1_values
        assert [i["ug1"] for i in isects_model] == ug1_values
        for m, p in zip(isects_model, isects_pts):
            assert m["ua"] == pytest.approx(p["ua"], abs=0.1), m["ug1"]

    def test_operating_point_on_load_line(self):
        """Each intersection lies on the load line, and on the curve of its
        grid voltage."""
        model = load_model("12AX7")
        ll = ResistiveLoadLine(ub=250, ra=100)
        ug1_values = [-3.0, -2.0, -1.0, 0.0]
        isects = find_intersections_model(
            model, ll, ug1_values, ug2=0.0,
        )
        assert [isect["ug1"] for isect in isects] == ug1_values
        for isect in isects:
            assert isect["ia"] == pytest.approx(
                ll.ia_at_ua(isect["ua"]), abs=CROSSING_MA)
            assert isect["ia"] == pytest.approx(
                model.ia(isect["ua"], isect["ug1"]), abs=CROSSING_MA)

    def test_empty_ug1_returns_empty(self):
        model = load_model("12AX7")
        ll = ResistiveLoadLine(ub=250, ra=100)
        assert find_intersections_model(model, ll, []) == []

    def test_stability_vs_grid_density(self):
        """Result should be stable regardless of sparse vs dense ScanGrid."""
        model = load_model("12AX7")
        ll = ResistiveLoadLine(ub=250, ra=100)
        ug1_values = [-2.0, -1.0, 0.0]

        isects_200 = find_intersections_model(
            model, ll, ug1_values, n_search=200,
        )
        isects_50 = find_intersections_model(
            model, ll, ug1_values, n_search=50,
        )

        assert len(isects_200) == len(isects_50)
        for a, b in zip(isects_200, isects_50):
            assert abs(a["ua"] - b["ua"]) < 0.5


class TestPentodeUg2Handling:
    """Ug2 derivation for pentode models without explicit filter."""

    def test_pentode_ug2_from_points_median(self):
        """When ug2_filter is None, a pentode model runs at the median of
        the screen readings -- not their mean -- and readings of no screen
        are left out."""
        from lm19.amp_engine import AmplifierEngine, AmpParams
        model = load_model("EL84")
        readings = [150.0, 250.0, 250.0, 260.0]          # mean 227.5
        points = ([{"ua": 200.0, "ug1": -7.0, "ia": 30.0, "ug2": ug2}
                   for ug2 in readings]
                  + [{"ua": 200.0, "ug1": -7.0, "ia": 30.0, "ug2": 0.0}] * 3)
        screen = AmplifierEngine.model_screen(
            AmpParams(ub=250.0, ra=4.0, ug1_bias=-7.0), points, model)
        assert screen == 250.0

    def test_pp_model_intersections(self):
        """Push-Pull load line should work with model direct solver."""
        model = load_model("EL84")
        ll = PushPullLoadLine(ub=250, ra_aa=8)
        ug1_values = [-15.0, -10.0, -7.0, -5.0, -3.0, 0.0]
        isects = find_intersections_model(
            model, ll, ug1_values, ug2=250.0,
        )
        assert [isect["ug1"] for isect in isects] == ug1_values
        # Each intersection should lie on the PP load line
        for isect in isects:
            assert isect["ia"] == pytest.approx(
                ll.ia_at_ua(isect["ua"]), abs=CROSSING_MA)

    def test_cathode_follower_model_intersections(self):
        """CathodeFollowerLoadLine should work with model direct solver."""
        model = load_model("12AX7")
        ll = CathodeFollowerLoadLine(ub=250, rk=1.5, rl=100)
        ug1_values = [-3.0, -2.0, -1.0, 0.0]
        isects = find_intersections_model(
            model, ll, ug1_values, ug2=0.0,
        )
        assert [isect["ug1"] for isect in isects] == ug1_values
        for isect in isects:
            assert isect["ia"] == pytest.approx(
                ll.ia_at_ua(isect["ua"]), abs=CROSSING_MA)
