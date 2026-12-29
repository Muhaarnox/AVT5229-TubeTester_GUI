"""The power curve on the right axis shares the X axis of its plot.

The two analysis plots draw the output power in a second view over the
distortion curves. A view of its own ranges its own X: the power peak
then stood at another load than the one it belongs to, and the "max
Pout" marker — placed by the X of the plot — was not on the peak.
"""

from __future__ import annotations

from typing import Tuple

import pyqtgraph as pg
import pytest
from PySide6.QtWidgets import QApplication

from app.amplifier_tab import AmplifierTab

pytestmark = pytest.mark.usefixtures("qapp")


# a range no auto-range would pick for the curve below
PLOT_X_RANGE = (2.0, 9.0)
CURVE_X = [0.5, 30.0]
# the link lines the views up by whole pixels of the screen: of a range
# of 7 over some five hundred pixels one pixel is 0.014
ONE_PIXEL = 0.05


@pytest.fixture(scope="module")
def tab() -> AmplifierTab:
    widget = AmplifierTab()
    yield widget
    widget.close()


def _views(tab: AmplifierTab, plot: str) -> Tuple[pg.ViewBox, pg.ViewBox]:
    return getattr(tab, plot).getViewBox(), getattr(tab, plot).power_view


PLOTS = ["thd_pout_plot", "hd_ra_plot"]


class TestThePowerAxisFollowsThePlot:

    @pytest.mark.parametrize("plot", PLOTS)
    def test_the_second_view_is_linked_to_the_plot(
        self, tab, plot: str,
    ) -> None:
        main, power = _views(tab, plot)
        assert power.linkedView(pg.ViewBox.XAxis) is main

    @pytest.mark.parametrize("plot", PLOTS)
    def test_a_range_of_the_plot_is_the_range_of_the_power(
        self, tab, plot: str,
    ) -> None:
        main, power = _views(tab, plot)
        power.addItem(pg.PlotCurveItem(CURVE_X, [0.0, 1.0]))
        # a window never shown lays nothing out: put the second view
        # over the plot the way a resize of the shown window does
        tab.thd_pout_plot.lay_the_power_over()
        tab.hd_ra_plot.lay_the_power_over()
        main.setXRange(*PLOT_X_RANGE, padding=0.0)
        QApplication.processEvents()
        assert power.viewRange()[0] == pytest.approx(
            main.viewRange()[0], abs=ONE_PIXEL)
        assert main.viewRange()[0] == pytest.approx(PLOT_X_RANGE, abs=1e-6)

    @pytest.mark.parametrize("plot", PLOTS)
    def test_a_plot_of_another_size_takes_the_power_along(self, tab, plot: str) -> None:
        main, power = _views(tab, plot)
        power.setGeometry(0.0, 0.0, 1.0, 1.0)
        main.sigResized.emit(main)
        assert power.geometry() == main.sceneBoundingRect()

    @pytest.mark.parametrize("plot", PLOTS)
    def test_laying_the_view_over_the_plot_lines_it_up_again(
        self, tab, monkeypatch, plot: str,
    ) -> None:
        main, power = _views(tab, plot)
        seen = []
        monkeypatch.setattr(
            power, "linkedViewChanged",
            lambda view, axis: seen.append((view, axis)))
        getattr(tab, plot).lay_the_power_over()
        assert seen == [(main, pg.ViewBox.XAxis)]
        assert power.geometry() == main.sceneBoundingRect()

    @pytest.mark.parametrize("plot", PLOTS)
    def test_the_power_keeps_a_scale_of_its_own_in_y(
        self, tab, plot: str,
    ) -> None:
        main, power = _views(tab, plot)
        assert power.linkedView(pg.ViewBox.YAxis) is None
