"""One tube in two connections, the plots coloured by the screen voltage.

The pentode is coloured by the scale; the triode connection has no screen
voltage to be coloured by and keeps the colour of its row of the Compare table.
The teal of that table is the middle of the scale: the triode was of the colour
of the pentode at 200 V, and only the style of a line told them apart.
"""
from __future__ import annotations

from typing import Dict, List, Set

import pyqtgraph as pg
import pytest

from app.main_window import MainWindow
from lm19.constants import TOPOLOGY_PENTODE, TOPOLOGY_TRIODE_CONNECTED
from lm19.curve_data import CURVE_IA, CURVE_UA
from lm19.plot_style import (
    COLORS_ALIKE_WITHIN, SERIES_PALETTE, colors_alike, colors_off_the_scale,
)
from lm19.plotting.grids import RUN_MODE_KEY

# ── module local constants ──
PENTODE, TIED = 1, 2
SCREENS_V = (150.0, 200.0, 250.0)
RED, TEAL = SERIES_PALETTE[0], SERIES_PALETTE[7]


def _runs() -> List[Dict]:
    pentode = [{"ua": float(ua), "ug1": ug1, "ug2": screen, "series_id": PENTODE, "ig2": 4.0,
                "ia": 2.4 * max(0.0, screen / 19.0 + ug1 + ua / 180.0) ** 1.5,
                "lamp_type": "EL84", "lamp_id": "L1", RUN_MODE_KEY: TOPOLOGY_PENTODE}
               for screen in SCREENS_V for ug1 in (-9.0, -7.0, -5.0) for ua in range(50, 301, 50)]
    return pentode + [dict(p, ug2=p["ua"], series_id=TIED, ia=2.4 * max(0.0, p["ua"] / 19.0 + p["ug1"]) ** 1.5,
                           **{RUN_MODE_KEY: TOPOLOGY_TRIODE_CONNECTED})
                      for p in pentode if p["ug2"] == SCREENS_V[0]]


def _drawn(window: MainWindow) -> Dict[int, List[Set[str]]]:
    """The colours of the lines of each series on the three plots."""
    renderer = window.plot_renderer
    return {sid: [{pg.mkPen(item.opts["pen"]).color().name() for item in store[sid]
                   if isinstance(item, pg.PlotDataItem) and item.getData()[0] is not None}
                  for store in (renderer.on_2d.by_series, renderer.on_transfer.by_series,
                                renderer.on_curves.by_series)]
            for sid in (PENTODE, TIED)}


@pytest.mark.parametrize("given, keeps_it", [(TEAL, False), (RED, True)],
                         ids=["that of 200 V", "one off the scale"])
def test_the_colour_of_the_triode_passes_for_no_screen_voltage(
        window: MainWindow, given: str, keeps_it: bool) -> None:
    window.curves_y_combo.setCurrentText(CURVE_IA)
    window.curves_x_combo.setCurrentText(CURVE_UA)
    window._on_compare_show_main_plot(
        _runs(), {PENTODE: "run 1", TIED: "run 2"}, {PENTODE: SERIES_PALETTE[1], TIED: given},
        {PENTODE: False, TIED: True})
    drawn = _drawn(window)
    (color,), *others = drawn[TIED]
    assert others == [{color}] * 2, "one colour on the three plots"
    assert (color == given) is keeps_it
    for on_a_plot in drawn[PENTODE]:
        assert len(on_a_plot) == len(SCREENS_V)
        assert not any(colors_alike(color, level) for level in on_a_plot)
    # where a colour is a tube, it is the one of the table
    window.ug2_mode_series.setChecked(True)
    assert _drawn(window)[TIED] == [{given}] * 3


def test_the_colours_given_way_to_are_not_shared() -> None:
    scale = ["#440154", "#21918c", "#fde725"]
    colors = colors_off_the_scale({1: RED, 2: TEAL, 3: TEAL, 4: TEAL}, [2, 3], scale)
    assert colors[1] == RED and colors[4] == TEAL, "only the tubes asked about"
    assert len({colors[1], colors[2], colors[3], colors[4]}) == 4
    for sid in (2, 3):
        assert colors[sid] in SERIES_PALETTE
        assert not any(colors_alike(colors[sid], level) for level in scale)
    # with nothing free the colour stays: a wrong one is better than none
    assert colors_off_the_scale({1: TEAL}, [1], scale, palette=[TEAL]) == {1: TEAL}


def test_the_measure_of_two_colours() -> None:
    assert COLORS_ALIKE_WITHIN > 0 and colors_alike(TEAL, TEAL)
    assert colors_alike("#21918c", TEAL) and not colors_alike("#ffffff", "#000000")
    assert not colors_alike(RED, SERIES_PALETTE[1])
