"""What reaches the plot after a scan on the virtual instrument.

The renderer's own grouping is pinned elsewhere, on a synthetic tube with
an analytic law. What these add is the other end of the chain: points that
came out of a real ``run_scan`` against the simulated instrument, so the
figures on the plot are figures a measurement produced — and the pins say
that they are the same figures, in the same units, with the axes labelled
and the screen levels distinguishable.

Three things are checked, in the order they matter:

* **physics** — every value plotted is the value measured, the families
  behave the way a pentode behaves, and nothing is silently rescaled;
* **completeness** — one polyline per measured curve and no stray symbol,
  in both ways of showing the screen voltage;
* **readability** — axes carry their units, and a multi-level scan can be
  told apart by colour or by family rather than by guessing.
"""
from __future__ import annotations


import pytest

from tests._plots import curves_on
from tests._sim_rig import GRID_OFF_V, open_link, run_and_stamp, scan_settings
from lm19.protocol import UA_RESOLUTION_V
from lm19.scan.settings import ScanRange
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import FAST_SETTLE_SCALE, virtual_timebase

pytest.importorskip("PySide6")

from tests.test_ug2_track_render_pins import _make_pm

PENTODE = "EL84"
TRIODE = "6N6P"

UA = ScanRange(start=100.0, stop=250.0, step=50.0)
UG1_PENTODE = ScanRange(start=-10.0, stop=-6.0, step=2.0)
UG2_LEVELS = ScanRange(start=200.0, stop=250.0, step=50.0)

# Settles are short rather than zero: the instrument has to actually be at
# the screen voltage when the point is read, or the first point of a level
# is measured at the previous one. Simulated time, so a wait costs nothing.
_SETTLE_S = 0.2


def _scan(tube_type, **settings_kwargs):
    own = SimulatorSession()
    own.set_noise(False)
    with virtual_timebase(own, settle_scale=FAST_SETTLE_SCALE):
        link = open_link(own, tube_type, "L1")
        return run_and_stamp(link, scan_settings(
            ua=UA, settle_s=_SETTLE_S, **settings_kwargs))


@pytest.fixture(scope="module")
def pentode_points():
    points = _scan(PENTODE, ug1=UG1_PENTODE, ug2=UG2_LEVELS, is_triode=False)
    assert points, "the scan collected nothing"
    return points


@pytest.fixture(scope="module")
def triode_points():
    points = _scan(TRIODE, ug1=ScanRange(start=-6.0, stop=-2.0, step=2.0),
                   is_triode=True)
    assert points, "the scan collected nothing"
    return points


def _curve_groups(points):
    """Measured curves, grouped the way the plot groups a pentode scan."""
    groups = {}
    for point in points:
        key = (round(point["ug1"], 1), round(point.get("ug2", 0.0), 0))
        groups.setdefault(key, []).append(point)
    return {key: curve for key, curve in groups.items() if len(curve) >= 2}


def _plotted(pm):
    """Every curve on the 2D plot as ``(xs, ys)`` lists."""
    return [(list(curve.x), list(curve.y)) for curve in curves_on(pm.renderer.plot)]


class TestTheMeasurementItselfIsPhysical:
    """If the data are wrong the plot cannot be right, so this comes first."""

    def test_the_scan_covers_the_grid_it_was_given(self, pentode_points):
        ua_values = sorted({round(p["ua"]) for p in pentode_points})
        ug1_values = sorted({round(p["ug1"], 2) for p in pentode_points})
        # (the tester drops the fraction of a volt, and its grid comes to
        # rest a little more negative than it is told)
        assert ua_values == pytest.approx([100, 150, 200, 250], abs=UA_RESOLUTION_V)
        assert ug1_values == pytest.approx([-10.0, -8.0, -6.0], abs=GRID_OFF_V)

    def test_a_pentode_draws_screen_current_on_every_point(self,
                                                           pentode_points):
        assert all(p["ig2"] > 0.0 for p in pentode_points)

    def test_current_grows_with_anode_voltage_on_every_curve(self,
                                                             pentode_points):
        for key, curve in _curve_groups(pentode_points).items():
            ia = [p["ia"] for p in sorted(curve, key=lambda q: q["ua"])]
            assert ia == sorted(ia), (key, ia)

    def test_a_higher_screen_passes_more_current(self, pentode_points):
        by_level = {}
        for point in pentode_points:
            by_level.setdefault(round(point["ug2"], -1), []).append(point["ia"])
        levels = sorted(by_level)
        assert len(levels) == 2, levels
        assert max(by_level[levels[1]]) > max(by_level[levels[0]])

    def test_the_true_triode_has_no_screen(self, triode_points):
        assert all(p.get("ug2", 0.0) == 0.0 for p in triode_points)
        assert all(p.get("ig2", 0.0) == 0.0 for p in triode_points)


class TestEveryCurveReachesThePlot:
    @pytest.mark.parametrize("series_mode", [False, True])
    def test_one_polyline_per_measured_curve(self, pentode_points,
                                             series_mode):
        """In both ways of showing Ug2: colour, and one family per level."""
        pm = _make_pm(ug2_track_checked=False, ug2_mode_series=series_mode)
        pm.points = list(pentode_points)
        pm.set_scan_ug2_track(False)
        pm.render_2d_only()

        expected = len(_curve_groups(pentode_points))
        plotted = _plotted(pm)
        lines = [item for item in plotted if len(item[0]) >= 2]
        dots = [item for item in plotted if len(item[0]) == 1]
        assert len(lines) == expected, (len(lines), expected)
        assert dots == [], "a measured curve fell apart into single symbols"

    def test_the_plotted_values_are_the_measured_values(self, pentode_points):
        """No silent rescaling between the measurement and the picture."""
        pm = _make_pm(ug2_track_checked=False)
        pm.points = list(pentode_points)
        pm.set_scan_ug2_track(False)
        pm.render_2d_only()

        measured = {(round(p["ua"], 1), round(p["ia"], 3))
                    for p in pentode_points}
        drawn = {(round(float(x), 1), round(float(y), 3))
                 for xs, ys in _plotted(pm) for x, y in zip(xs, ys)}
        assert drawn == measured

    def test_a_triode_scan_is_curves_too(self, triode_points):
        pm = _make_pm(ug2_track_checked=True, is_triode=True)
        pm.points = list(triode_points)
        pm.set_scan_ug2_track(True)
        pm.render_2d_only()
        lines = [item for item in _plotted(pm) if len(item[0]) >= 2]
        assert len(lines) == len(_curve_groups(triode_points))


class TestThePlotCanBeRead:
    def test_both_axes_carry_their_units(self, pentode_points):
        pm = _make_pm(ug2_track_checked=False)
        pm.points = list(pentode_points)
        pm.render_2d_only()
        plot_item = pm.renderer.plot.getPlotItem()
        # A current axis without its unit is a number without a meaning.
        assert plot_item.getAxis("bottom").labelText == "Ua (V)"
        assert plot_item.getAxis("left").labelText == "Ia (mA)"

    def test_the_two_screen_levels_are_drawn_differently(self,
                                                         pentode_points):
        """Colour is what tells the levels apart when they share the plot."""
        pm = _make_pm(ug2_track_checked=False, ug2_mode_series=False)
        pm.points = list(pentode_points)
        pm.set_scan_ug2_track(False)
        pm.render_2d_only()

        colours = set()
        for item in pm.renderer.plot.listDataItems():
            pen = item.opts.get("pen")
            if pen is None:
                continue
            colour = pen.color() if hasattr(pen, "color") else None
            if colour is not None:
                colours.add(colour.name())
        assert len(colours) > 1, colours

    def test_a_rendered_picture_is_not_blank(self, pentode_points):
        """What a report and a screenshot are made of.

        Rendered offscreen, which is how the export path runs in a
        headless session; a blank image would mean the export is useless
        there even though every other pin passes.
        """
        from app.export_manager import render_plot_pixmap

        pm = _make_pm(ug2_track_checked=False)
        pm.points = list(pentode_points)
        pm.set_scan_ug2_track(False)
        pm.render_2d_only()

        pixmap = render_plot_pixmap(pm.renderer.plot)
        assert pixmap is not None and not pixmap.isNull()
        assert pixmap.width() > 100 and pixmap.height() > 100

        image = pixmap.toImage()
        colours = {image.pixel(x, y)
                   for x in range(0, image.width(), 7)
                   for y in range(0, image.height(), 7)}
        # A single colour means an empty canvas: curves, axes and labels
        # are all missing.
        assert len(colours) > 3, len(colours)
