"""Smoke tests for core analysis pipeline."""


import pytest

from lm19.amplifier import (
    ResistiveLoadLine,
    compute_distortion,
    compute_headroom,
    find_intersections,
)
from lm19.tube_sim import quick_pentode, quick_triode

pytestmark = [pytest.mark.smoke_analysis]


@pytest.mark.smoke
def test_triode_pipeline_quick_smoke_generate_intersect_distortion():
    _, points = quick_triode("12AU7")
    load_line = ResistiveLoadLine(ub=250, ra=10.0)
    intersections = find_intersections(points, load_line)
    dist = compute_distortion(intersections, ug1_bias=-10.0)

    assert len(intersections) >= 3
    assert dist is not None
    assert 0.0 < dist["thd"] < 70.0 and dist["pout_mw"] > 0.0
    # the rest point stands on the load line, between nothing and the supply
    assert 0.0 < dist["ua_0"] < 250.0
    assert dist["ia_0"] == pytest.approx((250.0 - dist["ua_0"]) / 10.0, rel=1e-3)


@pytest.mark.smoke
def test_pentode_pipeline_quick_smoke_generate_intersect_headroom():
    _, points = quick_pentode("EL84")
    load_line = ResistiveLoadLine(ub=300, ra=5.0)
    intersections = find_intersections(points, load_line)
    headroom = compute_headroom(intersections, ug1_bias=-7.0)

    assert len(intersections) >= 3
    assert headroom is not None
    # the grid reaches its cathode 7 V above the bias: no swing beyond it
    assert 0.0 < headroom["max_swing"] <= 7.0
    assert headroom["max_swing"] <= min(headroom["swing_neg"], headroom["swing_pos"])
