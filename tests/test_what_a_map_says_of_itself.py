"""What the maps - Ia (Contour), Gm, Rp, µ and Pa - say of themselves.

With several tubes on the plots a map is of one of them and at one screen
voltage: only a list above the tabs told which. A map without a picture was an
empty frame on the axes of the data before, or on none at all. The points of a
curve cut short by a limit, each alone in its column of the map, were left out:
the hottest corner of the tube. Gm and Rp stood side by side on frames of their
own, and Gm was put back to its own at every redraw.
"""
from __future__ import annotations

import html
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import pyqtgraph as pg
import pytest
from PySide6.QtCore import QPointF
from PySide6.QtWidgets import QApplication

from app.main_window import MainWindow
from app.plotting.middle_note import MiddleNote
from i18n_setup import t
from lm19.constants import (
    TOPOLOGY_PENTODE, TOPOLOGY_TRIODE, TOPOLOGY_TRIODE_CONNECTED,
)
from lm19.curve_data import CURVE_GM, CURVE_IA, CURVE_MU, CURVE_PA, CURVE_RP
from lm19.plotting.grids import RUN_MODE_KEY

# ── module local constants ──
HOT, COOL, AS_A_TRIODE, SMALL = 1, 2, 3, 4
LEVELS_OF_HOT_V = (200.0, 250.0)
LEVELS_OF_COOL_V = (150.0, 200.0)
UA_V = tuple(range(50, 301, 50))
PA_LIMIT_W = 12.5
NAMES = {HOT: "hot <new>", COOL: "cool", AS_A_TRIODE: "tied", SMALL: "small"}
MAPS = (CURVE_IA, CURVE_GM, CURVE_RP, CURVE_MU, CURVE_PA)


def _current(screen: float, ug1: float, ua: float) -> float:
    """An EL84: 48 mA at 250 V on both and -7.3 V, 10 mA/V there."""
    return 2.4 * max(0.0, screen / 19.0 + ug1 + ua / 180.0) ** 1.5


def _pentode(sid: int, screens: Tuple[float, ...]) -> List[Dict]:
    """Every curve up to the power the anode is allowed: the hottest ones end
    after a point or two."""
    points = [{"ua": float(ua), "ug1": ug1, "ug2": screen, "series_id": sid,
               "ia": _current(screen, ug1, ua), "ig2": 5.0, "lamp_type": "EL84",
               "lamp_id": f"E{sid}", RUN_MODE_KEY: TOPOLOGY_PENTODE}
              for screen in screens for ug1 in (-10.0, -8.0, -6.0, -4.0) for ua in UA_V]
    return [p for p in points if p["ua"] * p["ia"] / 1000.0 <= PA_LIMIT_W]


def _tied() -> List[Dict]:
    return [{"ua": float(ua), "ug1": ug1, "ug2": float(ua), "series_id": AS_A_TRIODE,
             "ia": _current(ua, ug1, ua), "ig2": 3.0, "lamp_type": "EL84", "lamp_id": "E3",
             RUN_MODE_KEY: TOPOLOGY_TRIODE_CONNECTED}
            for ug1 in (-10.0, -8.0, -6.0) for ua in UA_V]


def _small() -> List[Dict]:
    return [{"ua": float(ua), "ug1": ug1, "ug2": 0.0, "ig2": 0.0, "series_id": SMALL,
             "ia": 0.8 * max(0.0, ua / 17.0 + ug1) ** 1.5, "lamp_type": "ECC82", "lamp_id": "T4",
             RUN_MODE_KEY: TOPOLOGY_TRIODE}
            for ug1 in (-8.0, -6.0, -4.0, -2.0) for ua in range(40, 201, 40)]


def _show(window: MainWindow, *runs: List[Dict]) -> None:
    points = [p for run in runs for p in run]
    sids = {p["series_id"] for p in points}
    window._on_compare_show_main_plot(
        points, {sid: NAMES[sid] for sid in sids}, {},
        {sid: sid in (AS_A_TRIODE, SMALL) for sid in sids})


def _choose(window: MainWindow, sid: int, level: Optional[float] = None) -> None:
    window.lamp_calc_combo.setCurrentIndex(window.lamp_calc_combo.findData(sid))
    if level is not None:
        window.ug2_calc_combo.setCurrentIndex(window.ug2_calc_combo.findText(f"{level:g}"))


def _plots(window: MainWindow) -> Dict[str, pg.PlotWidget]:
    return {CURVE_IA: window.contour_plot, CURVE_GM: window.gm_plot, CURVE_RP: window.rp_plot,
            CURVE_MU: window.mu_plot, CURVE_PA: window.pa_map_plot}


def _second_line(plot: pg.PlotWidget) -> str:
    """What stands under the quantity in the title of a map."""
    _quantity, *rest = plot.getPlotItem().titleLabel.text.split("<br>")
    return html.unescape(re.sub("<[^>]*>", "", rest[0])) if rest else ""


def _view(plot: pg.PlotWidget) -> List[List[float]]:
    return plot.getPlotItem().getViewBox().viewRange()


def _note(window: MainWindow, key: str) -> str:
    return window.plot_renderer.maps[key].note.text


@pytest.fixture
def shown(window: MainWindow) -> MainWindow:
    window.lamp_combo.setCurrentText("EL84")
    _show(window, _pentode(HOT, LEVELS_OF_HOT_V), _pentode(COOL, LEVELS_OF_COOL_V),
          _tied(), _small())
    return window


class TestWhoseMapItIs:

    @pytest.mark.parametrize("sid, asked, stood_at", [
        (HOT, 250.0, "250"), (HOT, 200.0, "200"), (COOL, 150.0, "150"),
        # a level the other pentode was scanned at: the map is of the nearest
        (COOL, 250.0, "200"), (AS_A_TRIODE, None, ""), (SMALL, None, "")])
    def test_the_title_names_the_tube_and_the_voltage_its_screen_stood_at(
            self, shown: MainWindow, sid: int, asked: Optional[float], stood_at: str) -> None:
        _choose(shown, sid, asked)
        listed = shown.lamp_calc_combo.currentText()
        assert NAMES[sid] in listed
        for key, plot in _plots(shown).items():
            said = _second_line(plot)
            assert listed in said, key
            assert said.endswith(t("plot.Legend_screen_levels", levels=stood_at)
                                 if stood_at else listed), key
            # the axis is the grid voltage, and nothing else
            assert plot.getAxis("left").labelText == t("plot.Ug1_V"), key

    def test_of_a_measurement_alone_there_is_no_other_to_take_it_for(
            self, window: MainWindow) -> None:
        _show(window, _pentode(HOT, LEVELS_OF_HOT_V))
        level = t("plot.Legend_screen_levels", levels="250")
        assert {_second_line(plot) for plot in _plots(window).values()} == {level}
        _show(window, _small())
        assert {_second_line(plot) for plot in _plots(window).values()} == {""}

    def test_the_second_line_has_room(self, shown: MainWindow) -> None:
        _choose(shown, HOT)
        for key, plot in _plots(shown).items():
            label = plot.getPlotItem().titleLabel
            assert label.maximumHeight() >= label.item.boundingRect().height(), key


class TestEveryMeasuredPointIsOnTheMap:

    def _at(self, image: pg.ImageItem, ua: float, ug1: float) -> float:
        """What the picture shows at these voltages."""
        spot = image.mapFromParent(QPointF(ua, ug1))
        return float(image.image[int(spot.x()), int(spot.y())])

    @pytest.mark.parametrize("sid, level", [(HOT, 250.0), (HOT, 200.0), (COOL, 200.0)])
    def test_the_hottest_corner_too(self, shown: MainWindow, sid: int, level: float) -> None:
        """A curve cut short by the power limit has a point or two, and no
        other curve reaches their anode voltage from above."""
        _choose(shown, sid, level)
        points = [p for p in _pentode(sid, (level,))]
        in_column = {ua: sum(p["ua"] == ua for p in points) for ua in UA_V}
        assert 1 in in_column.values() or level != 250.0
        for p in points:
            assert self._at(shown.contour_image, p["ua"], p["ug1"]) == pytest.approx(p["ia"])
            assert self._at(shown.pa_map_image, p["ua"], p["ug1"]) == pytest.approx(
                p["ua"] * p["ia"] / 1000.0)


class TestTheFrameOfTheMaps:

    def test_the_slopes_stand_on_one_frame_that_holds_the_data(self, shown: MainWindow) -> None:
        plots = _plots(shown)
        for sid in (HOT, SMALL):
            _choose(shown, sid)
            (left, right), (bottom, top) = _view(plots[CURVE_GM])
            for key in (CURVE_RP, CURVE_MU, CURVE_PA):
                assert _view(plots[key]) == [[left, right], [bottom, top]], key
            points = _small() if sid == SMALL else _pentode(HOT, (250.0,))
            for p in points:
                assert left < p["ua"] < right and bottom < p["ug1"] < top
            span = max(p["ua"] for p in points) - min(p["ua"] for p in points)
            assert right - left < 1.5 * span

    def test_a_zoom_outlives_a_redraw_and_not_the_data(self, shown: MainWindow) -> None:
        plots = _plots(shown)
        _choose(shown, HOT, 250.0)
        for plot in plots.values():
            plot.setRange(xRange=(90.0, 160.0), yRange=(-9.0, -7.0), padding=0)
        shown.pa_max_cb.click()
        shown.heatmap_lock_cb.click()
        shown.heatmap_lock_cb.click()
        for key, plot in plots.items():
            assert np.allclose(_view(plot), [[90.0, 160.0], [-9.0, -7.0]]), key
        _choose(shown, SMALL)
        for key in (CURVE_GM, CURVE_RP, CURVE_MU, CURVE_PA):
            assert _view(plots[key])[1][1] > -2.0, key


class TestABlankMap:

    def _is_blank(self, window: MainWindow, key: str, why: str) -> None:
        assert _note(window, key) == t(why), key
        assert _second_line(_plots(window)[key]) == "", key
        for axis, shown in zip((window.plot_renderer._ua_axis, window.plot_renderer._ug1_axis),
                               _view(_plots(window)[key])):
            assert shown[0] <= axis[0] and axis[1] <= shown[1], key
            assert shown[1] - shown[0] < 1.2 * (axis[1] - axis[0]), key

    def test_says_so_before_the_first_data_and_after_the_last(self, window: MainWindow) -> None:
        for key in MAPS:
            self._is_blank(window, key, "plot.Map_no_data")
        _show(window, _pentode(HOT, LEVELS_OF_HOT_V))
        assert [_note(window, key) for key in MAPS] == [""] * len(MAPS)
        window.plot_mgr.clear_all()
        for key in MAPS:
            self._is_blank(window, key, "plot.Map_no_data")

    @pytest.mark.parametrize("set_it, axis", [
        ("apply_ua_axis", (0.0, 432.0)), ("apply_ug1_axis", (-37.0, 0.0))])
    def test_goes_with_either_of_the_axes(
            self, window: MainWindow, set_it: str, axis: Tuple[float, float]) -> None:
        """They are set together for a tube, and one by one by hand."""
        getattr(window.plot_renderer, set_it)(*axis)
        for key in MAPS:
            self._is_blank(window, key, "plot.Map_no_data")

    def test_its_axes_are_those_of_the_tube_chosen(self, window: MainWindow) -> None:
        for tube in ("ECC82", "EL84"):
            window.lamp_combo.setCurrentText(tube)
            for key in MAPS:
                self._is_blank(window, key, "plot.Map_no_data")

    def test_so_do_the_plots_of_the_curves(self, window: MainWindow) -> None:
        """Through the whole of a scan the two stood empty, on axes from 0 to 1.
        (The 2D plot is drawn as the scan goes.)"""
        renderer = window.plot_renderer

        def said() -> List[str]:
            return [shown.note.text for shown in (renderer.on_2d, renderer.on_transfer, renderer.on_curves)]

        nothing_yet = ["", *[t("plot.Curves_no_data")] * 2]
        assert said() == nothing_yet
        _show(window, _pentode(HOT, LEVELS_OF_HOT_V))
        assert said() == [""] * 3
        window.plot_mgr.clear_all()
        assert said() == nothing_yet
        window.plot_mgr.render_curves_only()
        renderer.render_transfer([])
        assert said() == nothing_yet

    def test_with_every_lamp_unticked_they_say_that(self, window: MainWindow) -> None:
        """"No data yet: this plot is drawn when a scan is done" stood over
        measurements the user had hidden."""
        _show(window, _pentode(HOT, LEVELS_OF_HOT_V))
        window.lamp_display_combo.set_checked_values([])
        window.plot_mgr.render_line_plots()
        renderer = window.plot_renderer
        assert [shown.note.text for shown in (renderer.on_transfer, renderer.on_curves)] == [
            t("plot.Curves_all_hidden")] * 2

    def test_the_note_stands_in_the_middle_of_whatever_axes(self, qapp: QApplication) -> None:
        plot = pg.PlotWidget()
        plot.resize(600, 400)
        plot.show()
        note = MiddleNote(plot)
        assert note.text == ""
        note.say("nothing yet")
        for axis in ((0.0, 300.0), (-37.0, 0.0)):
            plot.setXRange(*axis)
            qapp.processEvents()
            middle, stands = plot.getPlotItem().getViewBox().rect().center(), note._label.geometry().center()
            assert (stands.x(), stands.y()) == pytest.approx((middle.x(), middle.y()), abs=2.0)
        note.hide()
        assert note.text == ""
        note.say("again")
        assert note.text == "again"

    def test_one_curve_makes_no_map(self, window: MainWindow) -> None:
        _show(window, [p for p in _small() if p["ug1"] == -2.0])
        for key in MAPS:
            self._is_blank(window, key, "plot.Map_too_few_points")

    def test_of_two_curves_there_is_a_slope_and_a_word_of_it(self, window: MainWindow) -> None:
        """One row of Gm: the marker over it was silent."""
        _show(window, [p for p in _small() if p["ug1"] >= -4.0])
        assert [_note(window, key) for key in (CURVE_IA, CURVE_GM, CURVE_PA)] == [""] * 3
        marker = window.plot_renderer.maps[CURVE_GM].marker
        box = window.gm_plot.getPlotItem().vb
        marker._on_mouse_move((box.mapViewToScene(QPointF(120.0, -3.0)),))
        assert marker.mark.visible
        assert "Gm" in marker.mark.tooltip.text()


class TestTheListOfTheLevelToCalculateAt:

    def test_is_alive_while_something_is_calculated_at_a_level(self, shown: MainWindow) -> None:
        combo = shown.ug2_calc_combo
        for sid, alive in ((HOT, True), (AS_A_TRIODE, False), (SMALL, False), (COOL, True)):
            # (the stage of the amplifier is of the same tube)
            source = shown.amp_control_panel.source_combo
            source.setCurrentIndex(source.findData(sid))
            _choose(shown, sid)
            assert combo.isEnabled() is alive, sid
            assert combo.toolTip() == t(
                "tip.Ug2_calc_combo" if alive else "tip.Ug2_calc_none"), sid

    def test_and_for_the_stage_alone_too(self, shown: MainWindow) -> None:
        source = shown.amp_control_panel.source_combo
        source.setCurrentIndex(source.findData(HOT))
        _choose(shown, SMALL)
        assert shown.amp_control_panel.selected_series_id() == HOT
        assert shown.ug2_calc_combo.isEnabled()

    def test_with_nothing_on_the_plots_there_is_nothing_to_explain(
            self, window: MainWindow) -> None:
        _show(window, _small())
        assert not window.ug2_calc_combo.isEnabled()
        window.plot_mgr.clear_all()
        window.plot_mgr.refresh_ug2_combos([])
        assert window.ug2_calc_combo.isEnabled()
