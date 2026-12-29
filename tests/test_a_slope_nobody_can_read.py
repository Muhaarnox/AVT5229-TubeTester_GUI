"""Where the readings tell no slope of a curve, the plots show none and say why.

The plateau of a pentode rises by less between two points than the tester can tell: its
R is not to be read there. A curve of R was drawn straight on through such cells - a line
of 15 kOhm where the tube has 37, and the marker read it. The maps of R and of mu of
older records, whose currents above 20 mA are in tenths, stood nearly blank without a
word.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pytest
from PySide6.QtCore import QPointF

from app.plotting import PlotRenderer
from app.plotting.heat_map import why_no_slope
from app.plotting.line_plot import SeriesShown
from i18n_setup import t
from lm19.constants import FLAT_CURVE_MIN_COUNTS, IA_COARSE_FROM_MA, IA_COARSE_SCALE, IA_HW_SCALE, SLOPE_MIN_CURRENT_COUNTS
from lm19.curve_data import CURVE_GM, CURVE_MU, CURVE_RP, CURVE_UA, CURVE_UG1
from lm19.plotting.grids import build_ia_grid, steps_too_small_to_read
from tests._plots import curves_of, full_renderer

FINE_MA, COARSE_MA = SLOPE_MIN_CURRENT_COUNTS * IA_HW_SCALE, SLOPE_MIN_CURRENT_COUNTS * IA_COARSE_SCALE
UA_V = tuple(range(50, 351, 50))
SCREEN_V = 250.0
# What a curve rises by between its points: read, but for one step in the middle.
RISES_MA = (3.0, 2.0, 0.02, 1.0, 1.5, 2.0)


def _curve(ug1: float, first_ma: float, rises: Tuple[float, ...] = RISES_MA) -> List[Dict]:
    return [{"ua": float(ua), "ug1": ug1, "ug2": SCREEN_V, "ig2": 2.0, "ia": round(float(ia), 3), "series_id": 0}
            for ua, ia in zip(UA_V, first_ma + np.concatenate(([0.0], np.cumsum(rises))))]


FLAT_IN_THE_MIDDLE = [p for ug1, first in ((-8.0, 4.0), (-6.0, 7.0), (-4.0, 11.0)) for p in _curve(ug1, first)]


@pytest.fixture
def renderer(qapp: object) -> PlotRenderer:
    return full_renderer()


# ── on the curves ──

def _told(renderer: PlotRenderer) -> str:
    return renderer.on_curves.note_on_top.text


def test_a_curve_has_a_gap_there(renderer: PlotRenderer) -> None:
    renderer.render_curves(FLAT_IN_THE_MIDDLE, CURVE_RP, CURVE_UA, SeriesShown(ids=[0]))
    curves = renderer.on_curves.curves
    assert len(curves) == 3
    for curve in curves:
        assert list(curve.x) == [75.0, 125.0, 175.0, 225.0, 275.0, 325.0]
        assert curve.y == pytest.approx([50.0 / rise if rise > 0.1 else np.nan for rise in RISES_MA], nan_ok=True)
    # ... on the plot as well, not for the marker alone
    drawn = curves_of(renderer.on_curves.by_series[0])
    assert [list(np.isnan(curve.y)) for curve in drawn] == [[False, False, True, False, False, False]] * 3
    assert {curve.opts["connect"] for curve in drawn} == {"finite"}


@pytest.mark.parametrize("quantity, along, says", [
    (CURVE_RP, CURVE_UA, True), (CURVE_RP, CURVE_UG1, True), (CURVE_MU, CURVE_UA, True), (CURVE_GM, CURVE_UG1, False)])
def test_and_the_plot_says_why(renderer: PlotRenderer, quantity: str, along: str, says: bool) -> None:
    """(a slope along the grid is read there all the same)"""
    renderer.render_curves(FLAT_IN_THE_MIDDLE, quantity, along, SeriesShown(ids=[0]))
    assert _told(renderer) == (t("plot.Slope_unread", step=f"{FINE_MA:g}") if says else "")
    # it goes with the drawing it is of
    renderer.render_curves(FLAT_IN_THE_MIDDLE, CURVE_GM, CURVE_UG1, SeriesShown(ids=[0]))
    assert _told(renderer) == ""
    renderer.render_curves(FLAT_IN_THE_MIDDLE, quantity, along, SeriesShown(ids=[0]))
    renderer.on_curves.clear()
    assert _told(renderer) == ""


def test_no_label_of_a_curve_lies_under_it(renderer: PlotRenderer) -> None:
    plot = renderer.curves_plot
    plot.resize(700, 500)
    plot.show()
    renderer.render_curves(FLAT_IN_THE_MIDDLE, CURVE_RP, CURVE_UA, SeriesShown(ids=[0]))
    (room,) = renderer.on_curves.note_on_top.rooms()
    # the curves are drawn so that one of them ends right under the words
    view = plot.getPlotItem().getViewBox()
    ua, rp = renderer.on_curves.curves[0].x[-1], renderer.on_curves.curves[0].y[-1]
    beside = view.mapSceneToView(room.center() - QPointF(30.0, 0.0))
    (ua_lo, ua_hi), (rp_lo, rp_hi) = view.viewRange()
    view.setRange(xRange=(ua_lo + ua - beside.x(), ua_hi + ua - beside.x()),
                  yRange=(rp_lo + rp - beside.y(), rp_hi + rp - beside.y()), padding=0)
    renderer.on_curves.labels.lay_out()
    (room,) = renderer.on_curves.note_on_top.rooms()
    under = [label.toPlainText() for label in renderer.on_curves.labels.shown()
             if label.sceneBoundingRect().adjusted(1.0, 4.0, -1.0, -4.0).intersects(room)]
    assert renderer.on_curves.labels.asked_for() and under == []
    renderer.on_curves.labels.keep_off(lambda: [])
    renderer.on_curves.labels.lay_out()
    assert any(label.sceneBoundingRect().intersects(room) for label in renderer.on_curves.labels.shown())
    plot.close()


def test_it_speaks_of_the_curves_in_sight(renderer: PlotRenderer) -> None:
    """A tube hidden, its "no value" stood on over the curves of another one."""
    flat = [dict(p, series_id=1) for p in FLAT_IN_THE_MIDDLE]
    at_another_level = [dict(p, ug2=200.0, ia=p["ia"] + 0.4 * n) for n, p in enumerate(flat)]
    read = [dict(p, series_id=2) for ug1, first in ((-8.0, 4.0), (-6.0, 7.0))
            for p in _curve(ug1, first, (3.0, 2.0, 0.9, 1.0, 1.5, 2.0))]
    renderer.render_curves(flat + at_another_level + read, CURVE_RP, CURVE_UA, SeriesShown(ids=[1, 2]))
    why = t("plot.Slope_unread", step=f"{FINE_MA:g}")
    assert _told(renderer) == why
    for tubes, says in ({2}, ""), ({1, 2}, why), ({1}, why):
        renderer.set_sid_visibility(tubes)
        assert _told(renderer) == says, tubes
    for levels, says in ([200.0], ""), ([SCREEN_V], why):
        renderer.set_ug2_visibility(levels, 3.0)
        assert _told(renderer) == says, levels


# ── on the maps ──

def _titles(renderer: PlotRenderer) -> Dict[str, str]:
    return {quantity: renderer.maps[quantity].plot.getPlotItem().titleLabel.text
            for quantity in (CURVE_GM, CURVE_RP, CURVE_MU)}


def test_a_map_with_blank_cells_says_why(renderer: PlotRenderer) -> None:
    renderer.render_gm_rp(FLAT_IN_THE_MIDDLE, lambda _points: SCREEN_V)
    why = t("plot.Slope_unread", step=f"{FINE_MA:g}")
    assert {quantity: why in title for quantity, title in _titles(renderer).items()} == {
        CURVE_GM: False, CURVE_RP: True, CURVE_MU: True}
    read = [p for ug1, first in ((-8.0, 4.0), (-6.0, 7.0), (-4.0, 11.0)) for p in _curve(ug1, first, (3.0, 2.0, 0.9, 1.0, 1.5, 2.0))]
    renderer.render_gm_rp(read, lambda _points: SCREEN_V)
    assert not any(t("plot.Slope_unread", step="")[:20] in title for title in _titles(renderer).values())


def test_one_that_is_blank_all_over_says_that_instead_of_too_few_points(renderer: PlotRenderer) -> None:
    flat = [p for ug1, first in ((-8.0, 4.0), (-6.0, 7.0)) for p in _curve(ug1, first, (0.02,) * 6)]
    renderer.render_gm_rp(flat, lambda _points: SCREEN_V)
    notes = {quantity: renderer.maps[quantity].note.text for quantity in (CURVE_GM, CURVE_RP, CURVE_MU)}
    why = t("plot.Slope_unread", step=f"{FINE_MA:g}")
    assert notes == {CURVE_GM: "", CURVE_RP: why, CURVE_MU: why}


# ── what is told ──

def _steps(currents: List[List[float]], coarse_from: Optional[float] = None) -> Tuple[float, ...]:
    ia = np.array(currents)
    return steps_too_small_to_read([50.0 * n for n in range(ia.shape[1])], ia, coarse_from_ma=coarse_from)


def test_the_steps_are_those_of_the_count_the_file_was_read_in() -> None:
    low, high = [5.0, 5.02, 5.04, 5.06], [30.0, 30.2, 30.4, 30.6]
    assert _steps([low, low]) == (FINE_MA,)
    # tenths: three of them are no slope; of a file of hundredths they are thirty counts
    assert _steps([high, high], IA_COARSE_FROM_MA) == (COARSE_MA,) and _steps([high, high]) == ()
    assert _steps([low, high], IA_COARSE_FROM_MA) == (FINE_MA, COARSE_MA)


@pytest.mark.parametrize("flat, told", [(1, False), (2, True)])
def test_a_cell_or_two_of_a_tenth_are_no_matter(flat: int, told: bool) -> None:
    """(ten cells carry a current: more than one of them has to be without a slope)"""
    rises = [0.02] * flat + [1.0] * (5 - flat)
    curve = [5.0, *(5.0 + np.cumsum(rises))]
    assert bool(_steps([curve, [5.0 + 2.0 * n for n in range(6)]])) is told


def test_nor_is_a_curve_without_a_current() -> None:
    """Cut off, it is flat for another reason: nobody looks for a slope there."""
    least = FLAT_CURVE_MIN_COUNTS * IA_HW_SCALE
    cut_off = [0.9 * least] * 4
    assert _steps([cut_off, cut_off]) == () and _steps([[1.1 * least] * 4] * 2) == (FINE_MA,)


def test_they_are_named_from_the_least_to_the_most() -> None:
    assert why_no_slope(()) == ""
    assert why_no_slope([0.5]) == t("plot.Slope_unread", step="0.5")
    assert why_no_slope([0.5, 0.05, 0.1]) == t("plot.Slope_unread", step="0.05" + chr(0x2026) + "0.5")


def test_the_grid_of_a_scan_hands_them_on() -> None:
    grid = build_ia_grid(FLAT_IN_THE_MIDDLE)
    assert steps_too_small_to_read(grid["ua_vals"], grid["ia_grid"], grid["measured"], grid["coarse_from_ma"]) == (FINE_MA,)
