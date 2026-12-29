"""A measurement may be named at any length, and a map says whose it is in its
title: pyqtgraph makes a plot as wide as its title is long, so the end of the
axis and the colour scale went past the edge of the window. The same in the
window with the difference of two measurements.
"""
from __future__ import annotations

from typing import Iterator

import pyqtgraph as pg
import pytest
from PySide6.QtWidgets import QApplication

from app.main_window import MainWindow
from app.plotting.fitted_title import FittedTitle
from tests._plots import is_whole

# ── module local constants ──
WIDE_PX, MIDDLE_PX, NARROW_PX, HEIGHT_PX = 900, 600, 360, 400
LONG_NAME = "6P14P-ER Pentod 1-11, thirty minutes warm, the second bench, after the repair of the supply"


@pytest.fixture
def plot(qapp: QApplication) -> Iterator[pg.PlotWidget]:
    widget = pg.PlotWidget(title="Rp")
    widget.resize(WIDE_PX, HEIGHT_PX)
    widget.show()
    qapp.processEvents()
    yield widget
    widget.close()


class TestALongTitle:

    def test_is_laid_in_lines_of_the_width_there_is(
            self, plot: pg.PlotWidget, qapp: QApplication) -> None:
        title = FittedTitle(plot)
        assert title.made_with == "Rp"
        title.say(f"Rp<br><small>{LONG_NAME} · {LONG_NAME}</small>")
        heights = {}
        for width in (WIDE_PX, MIDDLE_PX, NARROW_PX, WIDE_PX):
            plot.resize(width, HEIGHT_PX)
            qapp.processEvents()
            assert is_whole(plot), width
            heights.setdefault(width, []).append(plot.getPlotItem().titleLabel.item.boundingRect().height())
        # (more lines in the narrow window, and no room kept for them after)
        assert heights[NARROW_PX][0] > heights[WIDE_PX][0] == heights[WIDE_PX][1]
        title.say("Rp")
        qapp.processEvents()
        assert plot.getPlotItem().titleLabel.item.boundingRect().height() < heights[WIDE_PX][0]

    def test_makes_room_for_a_scale_that_comes_after_it(
            self, plot: pg.PlotWidget, qapp: QApplication) -> None:
        FittedTitle(plot).say(f"Rp<br><small>{LONG_NAME} · {LONG_NAME}</small>")
        qapp.processEvents()
        image = pg.ImageItem()
        plot.addItem(image)
        bar = pg.ColorBarItem(values=(0.0, 1.0), label="kOhm", interactive=False)
        bar.setImageItem(image, insert_in=plot.getPlotItem())
        qapp.processEvents()
        assert is_whole(plot)
        assert bar.sceneBoundingRect().right() <= plot.viewport().width() + 1.0


class TestTheMapsOfALongName:

    def test_stand_side_by_side_whole(self, window: MainWindow, qapp: QApplication) -> None:
        """Gm and Rp share the width of the tab, each with its scale."""
        window.resize(1200, 800)
        window.show()
        points = [{"ua": float(ua), "ug1": ug1, "ug2": 250.0, "ig2": 5.0, "series_id": sid,
                   "ia": 2.4 * max(0.0, 13.2 + ug1 + ua / 180.0) ** 1.5}
                  for sid in (1, 2) for ug1 in (-10.0, -8.0, -6.0) for ua in range(50, 301, 50)]
        window._on_compare_show_main_plot(points, {1: LONG_NAME, 2: "short"}, {}, {1: False, 2: False})
        window.lamp_calc_combo.setCurrentIndex(window.lamp_calc_combo.findData(1))
        window.plot_tabs.setCurrentWidget(window.gm_plot.parentWidget())
        for _turn in range(3):
            qapp.processEvents()
        for plot in (window.gm_plot, window.rp_plot):
            assert plot.isVisible() and LONG_NAME in plot.getPlotItem().titleLabel.text
            assert is_whole(plot)
