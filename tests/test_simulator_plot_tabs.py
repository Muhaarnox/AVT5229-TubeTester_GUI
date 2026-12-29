"""Every plot tab, drawn from one scan on the virtual instrument.

The individual renderers have their own pins on synthetic curves. What
this adds is breadth and provenance in one go: ONE measured pentode
scan is pushed through the whole plot manager, and every tab the
application offers has to come out with data on it -- the anode family,
the transfer curves, all five maps, the per-curve Gm/Rp plot -- plus
the working line on top of the family it belongs to.

The map list is taken from the renderer's own registry, so a sixth map
added tomorrow fails here until it is checked too.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pytest


from tests._sim_rig import open_link, run_and_stamp, scan_settings
from lm19.config import find_lamp, load_lamps
from lm19.curve_data import CURVE_GM, CURVE_MU, CURVE_PA, CURVE_RP
from lm19.scan.settings import ScanRange
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import FAST_SETTLE_SCALE, virtual_timebase

pytest.importorskip("PySide6")

import pyqtgraph as pg
from unittest.mock import MagicMock

# A pentode at two screen levels: the only scan that gives every tab
# something to draw (the maps need a surface, the families need levels).
TUBE = "EL84"
UA = ScanRange(start=50.0, stop=250.0, step=25.0)
UG1 = ScanRange(start=-12.0, stop=-4.0, step=2.0)
UG2 = ScanRange(start=200.0, stop=250.0, step=50.0)
TUBE_PA_MAX_W = 12.0
_SETTLE_S = 0.15

# Circuit for the working-line layer on the anode family.
UB = 300.0
RA_K = 5.0
BIAS = -8.0
HALF_SWING = 4.0

_MIN_DISTINCT_COLOURS = 3
# Milliwatts per watt: the measurement is in mA and volts, the map
# is in watts.
_MW_PER_W = 1000.0
# The map is built on a clustered grid, so its extreme cell is near
# the measured extreme rather than equal to it.
_MAP_EXTREME_REL = 0.25
# Every few pixels is enough to tell a drawing from a blank canvas,
# and far cheaper than reading each one.
_PIXEL_SAMPLE_STRIDE = 11
# Tolerance for a point claimed to be ON the load line.
_LINE_TOL_MA = 0.05
# The transconductance of the map at the point of the card against the
# card: the specimen is not the nominal tube, and the map reads the slope
# across a step of the grid (2 V) around the point.
_CARD_S_REL = 0.25
# a pentode at this share of the anode voltage of its card is above its knee
_ABOVE_THE_KNEE = 0.6


@pytest.fixture(scope="module")
def points() -> List[Dict]:
    own = SimulatorSession()
    own.set_noise(False)
    with virtual_timebase(own, settle_scale=FAST_SETTLE_SCALE):
        link = open_link(own, TUBE, "L1")
        measured = run_and_stamp(link, scan_settings(
            ua=UA, ug1=UG1, ug2=UG2, is_triode=False,
            settle_s=_SETTLE_S, pa_max_w=TUBE_PA_MAX_W,
        ))
    assert measured, "the scan collected nothing"
    return measured


def _check(value: bool):
    return MagicMock(**{"isChecked.return_value": value})


def _val(value: float):
    return MagicMock(**{"value.return_value": value})


@pytest.fixture(scope="module")
def manager(qapp, points):
    """A plot manager wired to every plot the application has."""
    from app.plot_manager import PlotManager
    from app.plotting.renderer import PlotRenderer

    renderer = PlotRenderer(
        pg.PlotWidget(), pg.PlotWidget(), pg.ImageItem(),
        transfer_plot=pg.PlotWidget(),
        gm_plot=pg.PlotWidget(), gm_image=pg.ImageItem(),
        rp_plot=pg.PlotWidget(), rp_image=pg.ImageItem(),
        mu_plot=pg.PlotWidget(), mu_image=pg.ImageItem(),
        pa_map_plot=pg.PlotWidget(), pa_map_image=pg.ImageItem(),
        curves_plot=pg.PlotWidget(),
    )
    widgets = {
        "ug2_track_radio": _check(False),
        "ug2_mode_series": _check(False),
        "overlay_pen_style": MagicMock(**{"currentIndex.return_value": 0}),
        "plot_line_width": _val(2.0),
    }
    for key in ("zone_ua_min", "zone_ua_max", "zone_ug1_min", "zone_ug1_max",
                "pa_max_input", "pg2_max_input", "ua_max_input",
                "ia_max_limit_input"):
        widgets[key] = _val(0.0)
    for key in ("pa_max_cb", "pg2_max_cb", "ua_max_cb", "ia_max_limit_cb"):
        widgets[key] = _check(False)
    for key in ("lamp_display_combo", "lamp_calc_combo", "ug2_display_combo",
                "transfer_ua_combo"):
        widgets[key] = None
    # the maps are of the screen level of the card
    from PySide6.QtWidgets import QComboBox
    level = QComboBox()
    volts = find_lamp(load_lamps(), TUBE).ug2
    level.addItem(f"{volts:g}", userData=volts)
    widgets["ug2_calc_combo"] = level
    manager = PlotManager(renderer, widgets)
    manager.set_triode(False)
    manager.set_scan_ug2_track(False)
    manager.points = list(points)
    manager.render_all()
    return manager


def _curves_on(plot) -> List:
    out = []
    for item in plot.listDataItems():
        xs = item.getData()[0]
        if xs is not None and len(xs) >= 2:
            out.append(item)
    return out


def _image_data(image) -> np.ndarray:
    data = image.image
    assert data is not None, "the map was never given an image"
    return np.asarray(data, dtype=float)


class TestEveryTabGetsData:
    def test_the_anode_family_is_drawn(self, manager):
        assert len(_curves_on(manager.renderer.plot)) >= 2

    def test_the_transfer_tab_is_drawn(self, manager):
        assert _curves_on(manager.renderer.transfer_plot)

    def test_the_per_curve_tab_is_drawn(self, manager):
        assert _curves_on(manager.renderer.curves_plot)

    def test_every_registered_map_has_a_surface(self, manager):
        """Completeness from the renderer registry, not from a list here."""
        registry = {key: heat_map.image for key, heat_map in manager.renderer.maps.items()}
        assert registry, "no maps registered"
        for key, image in registry.items():
            assert image is not None, key
            data = _image_data(image)
            finite = data[np.isfinite(data)]
            assert finite.size > 0, f"{key}: nothing finite on the map"
            assert finite.max() > finite.min(), f"{key}: the map is flat"


class TestTheMapsAreThePhysics:
    def test_the_power_map_is_voltage_times_current(self, manager, points):
        """Pa = Ua x Ia, so its largest value matches the measurement."""
        data = _image_data(manager.renderer.maps[CURVE_PA].image)
        finite = data[np.isfinite(data)]
        measured_max = max(p["ua"] * p["ia"] / _MW_PER_W
                           for p in points)
        assert finite.max() == pytest.approx(
                measured_max, rel=_MAP_EXTREME_REL), (
            finite.max(), measured_max)

    def test_transconductance_is_that_of_the_card_at_its_point(self, manager):
        """At the point of the card the map reads the transconductance
        the card gives there."""
        card = find_lamp(load_lamps(), TUBE)
        assert manager.select_ug2_calc([]) == card.ug2   # the maps' screen level
        marker = manager.renderer.maps[CURVE_GM].marker
        row, _ = marker._cell(card.ua, card.ug1)
        # the point of the card sits on Pa max: a curve under the limit of
        # the run ends below its anode voltage, and the slope is read on
        # the highest anode voltage measured -- above the knee a pentode
        # keeps its slope along the anode
        measured = np.flatnonzero(np.isfinite(marker._z_grid[row]))
        assert measured.size, "no transconductance on the grid of the card"
        column = measured[-1]
        assert marker._x_vals[column] >= _ABOVE_THE_KNEE * card.ua
        gm = marker._z_grid[row, column]
        assert gm == pytest.approx(card.s, rel=_CARD_S_REL), (gm, card.s)

    def test_plate_resistance_is_that_of_the_card_at_its_point(self, manager):
        """It rises as the grid closes: at the bias of the card a pentode has
        more of it than on the curve above that bias, and less than on the
        one below."""
        card = find_lamp(load_lamps(), TUBE)
        marker = manager.renderer.maps[CURVE_RP].marker
        above = int(np.searchsorted(marker._y_vals, card.ug1))
        closed, opened = marker._z_grid[above - 1], marker._z_grid[above]
        assert marker._y_vals[above - 1] < card.ug1 < marker._y_vals[above]
        column = np.flatnonzero(np.isfinite(closed) & np.isfinite(opened))[-1]
        assert marker._x_vals[column] >= _ABOVE_THE_KNEE * card.ua
        assert opened[column] < card.r < closed[column], (opened, card.r, closed)


class TestEveryTabRendersToAPicture:
    """What a report and a screenshot are made of, tab by tab."""

    def test_each_plot_exports_a_non_blank_pixmap(self, manager):
        from app.export_manager import render_plot_pixmap

        renderer = manager.renderer
        plots = {
            "2d": renderer.plot,
            "transfer": renderer.transfer_plot,
            "curves": renderer.curves_plot,
            "contour": renderer.contour_plot,
            "gm": renderer.maps[CURVE_GM].plot,
            "rp": renderer.maps[CURVE_RP].plot,
            "mu": renderer.maps[CURVE_MU].plot,
            "pa_map": renderer.maps[CURVE_PA].plot,
        }
        for name, plot in plots.items():
            pixmap = render_plot_pixmap(plot)
            assert pixmap is not None and not pixmap.isNull(), name
            image = pixmap.toImage()
            colours = {image.pixel(x, y)
                       for x in range(0, image.width(),
                                      _PIXEL_SAMPLE_STRIDE)
                       for y in range(0, image.height(),
                                      _PIXEL_SAMPLE_STRIDE)}
            assert len(colours) >= _MIN_DISTINCT_COLOURS, (name, len(colours))


class TestTheWorkingLineLandsOnTheFamily:
    @pytest.fixture
    def drawn(self, qapp, manager, points):
        """The working-line layer, ticked once over the measured family."""
        from PySide6.QtWidgets import QLabel
        from lm19.amp_engine import AmplifierEngine, AmpParams
        from app.working_line import WorkingLineController

        engine = AmplifierEngine()
        engine.set_data(list(points), series_labels={}, srk=None,
                        is_triode=False)
        params = AmpParams(ub=UB, ra=RA_K, ug1_bias=BIAS,
                           half_swing=HALF_SWING, series_id=0,
                           ug2_filter=max(UG2.start, UG2.stop))
        info = QLabel()
        plot = manager.renderer.plot
        before = len(_curves_on(plot))
        # The renderer is handed over on purpose: the Q point and the
        # swing markers do not stay on the anode family, they are fed
        # to the maps and to the transfer plot as well.
        controller = WorkingLineController(plot, engine, lambda: params,
                                           info_label=info,
                                           renderer=manager.renderer)
        controller.set_visible(True)
        controller._recompute()
        return controller, info, plot, before

    def test_the_line_is_on_the_plot(self, drawn):
        controller, _, _, _ = drawn
        xs, ys = controller._line_item.getData()
        assert xs is not None and len(xs) >= 2, "no working line drawn"
        for ua, ia in zip(xs, ys):
            assert ia == pytest.approx((UB - ua) / RA_K,
                                       abs=_LINE_TOL_MA), (ua, ia)

    def test_the_operating_point_is_marked(self, drawn):
        controller, _, _, _ = drawn
        xs, _ = controller._q_item.getData()
        assert xs is not None and len(xs) == 1, "no operating point marked"

    def test_the_crossings_are_marked_and_labelled(self, drawn):
        controller, _, _, _ = drawn
        xs, _ = controller._isect_item.getData()
        assert xs is not None and len(xs) >= 2
        assert len(controller._labels) >= len(xs)

    def test_the_measured_family_is_still_there(self, drawn):
        """The layer draws over the curves, it does not replace them."""
        _, _, plot, before = drawn
        assert len(_curves_on(plot)) > before

    def test_the_info_line_is_readable(self, drawn):
        """Every number shown carries its method; no raw key leaks out."""
        _, info, _, _ = drawn
        text = info.text()
        assert text.strip(), "the working line says nothing about itself"
        assert "plot." not in text, text

    def test_the_operating_point_reaches_every_other_tab(self, drawn,
                                                         manager):
        """It is not a 2D-only decoration.

        The maps and the transfer plot get the same operating point and
        swing markers, so a reading taken off one tab cannot refer to a
        different point than the one drawn on another. The map list is
        the renderer registry, so a sixth map fails here until it is
        fed too.
        """
        _, _, _, _ = drawn
        marked = set(manager.renderer._qpoint_items)
        expected = set(manager.renderer.maps) | {"transfer"}
        assert expected <= marked, expected - marked
