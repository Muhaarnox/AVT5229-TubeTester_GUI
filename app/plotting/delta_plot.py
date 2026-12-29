"""The plot of the differences between two sets of curves, in a window of its
own: how far the tubes of a match are from one another."""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt

from app.plotting.curve_labels import CurveLabels, LabelAsk
from i18n_setup import t
from lm19.constants import GRID_LEVEL_SPREAD_V
from lm19.label_formats import curve_end_label
from lm19.plot_look import LABEL_DETAIL_UNIT
from lm19.plot_style import COLOR_ZONE, SERIES_PALETTE
from lm19.plotting.grids import GridSteps, cluster_nominal, grid_level_names, nominal_key

# How the difference of two sets of curves is drawn: in milliamperes, or as
# a share of the current.
DELTA_IN_MA = "absolute"
DELTA_IN_PERCENT = "percent"
DELTA_MODES = frozenset({DELTA_IN_MA, DELTA_IN_PERCENT})

# ── module local constants ──
# The names of the curves of a difference stand past their ends: the view
# leaves them this share of itself.
_ROOM_ROUND_THE_DELTAS = 0.045


def draw_matching_curves(plot_widget: pg.PlotWidget, curves: List[Dict],
                         mode: str = DELTA_IN_MA, line_width: float = 2.0,
                         run: Optional[GridSteps] = None) -> Dict[float, str]:
    """Render matching delta curves on a given plot widget.

    A curve is named by its grid voltage at its end. With several screen
    voltages the colour is the screen voltage: which of them is which is
    returned, for the window to say (a legend of seven lines hid a third
    of a plot this low). With one, or none, every curve has a colour of
    its own.

    Args:
        plot_widget: target PlotWidget
        curves: output from quality.compute_matching_curves()
        mode: one of ``DELTA_MODES``
        line_width: curve width
        run: what the grid of the first tube was set to, where its record says it
    """
    palette = list(SERIES_PALETTE)
    plot_widget.clear()
    volts = t("common.V")
    screens = sorted({curve["ug2"] for curve in curves})
    colors = {screen: palette[turn % len(palette)] for turn, screen
              in enumerate(screens)} if len(screens) > 1 else {}
    # (a level stands midway between the readings of the two tubes, at
    # every screen voltage a hundredth of a volt otherwise)
    grids = sorted({curve["ug1"] for curve in curves})
    levels = cluster_nominal(grids, threshold=GRID_LEVEL_SPREAD_V)
    names = grid_level_names([{"ug1": ug1} for ug1 in grids], levels, run)
    asks = []

    for idx, curve in enumerate(curves):
        screen = curve["ug2"]
        xs = np.asarray(curve["ua_values"], dtype=float)
        ys = np.asarray(curve["delta_ia"] if mode == DELTA_IN_MA else curve["delta_pct"],
                        dtype=float)
        told = np.flatnonzero(np.isfinite(ys))
        if not len(told):
            continue
        color = colors.get(screen, palette[idx % len(palette)])
        plot_widget.plot(
            xs, ys, connect="finite",
            pen=pg.mkPen(color, width=line_width),
            symbol="o", symbolSize=3, symbolBrush=color,
        )
        asks.append(LabelAsk(
            0, curve_end_label(names[nominal_key(curve["ug1"], levels)],
                               detail=LABEL_DETAIL_UNIT, volts=volts),
            screen, (float(xs[told[-1]]), float(ys[told[-1]])), color))
    labels = CurveLabels(plot_widget)
    labels.label_curves(asks, lambda chosen: labels.add(
        *chosen.ask.end, chosen.text, chosen.ask.color, rank=chosen.rank))
    plot_widget.getPlotItem().getViewBox().setDefaultPadding(_ROOM_ROUND_THE_DELTAS)

    # Zero reference line
    plot_widget.addItem(pg.InfiniteLine(
        pos=0, angle=0,
        pen=pg.mkPen(COLOR_ZONE, width=1, style=Qt.PenStyle.DashLine),
    ))

    if mode == DELTA_IN_MA:
        plot_widget.setLabel("left", t('plot.Delta_Ia_mA'))
    else:
        plot_widget.setLabel("left", t('plot.Delta_Ia_pct'))
    plot_widget.setLabel("bottom", t('plot.Ua_V'))
    return colors
