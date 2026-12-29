"""The notes beside the two marked points of the load plot - the least THD and
the most power - lie on nothing.

Each stood where the axes leave it room and knew nothing of the other, nor of
the legend: two loads close to each other laid their notes one on the other,
and the note of a point near the upper left corner lay on the lines of the
legend, on the screen and in the PDF alike.
"""
from __future__ import annotations

from itertools import combinations
from typing import Dict, Iterator, List, Tuple

import pyqtgraph as pg
import pytest
from PySide6.QtCore import QRectF
from PySide6.QtWidgets import QApplication

from app.amplifier_tab import AmplifierTab
from app.exports.pictures import PRINT_PLOT_SIZE, _laid_out_for_print
from app.plotting.curve_labels import _SHARED_MARGIN_PX, lay_out_labels_of
from app.plotting.point_notes import PointNotes
from lm19.amp_engine import AmpParams, AnalysisResult, SourceResult
from lm19.amplifier.constants import CIRCUIT_SE
from lm19.constants import MW_PER_W, SOURCE_MEASUREMENTS
from tests._plots import show_the_sweep

# ── module local constants ──
# A stage of an EL84 with its load swept from 2 to 14 kOhm: the THD falls and
# rises again, the power has its most a step or two away.
LOADS_KOHM = [2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 14.0]
SCENES = {
    # the two points a step apart, low on the axis
    "close": ([9.0, 6.0, 4.0, 3.0, 2.8, 3.5, 5.0, 7.0, 9.0],
              [2.0, 3.0, 4.0, 4.6, 4.5, 4.2, 4.0, 3.5, 3.0]),
    # both at the left end and high: the legend leaves them that corner
    "in the corner": ([8.8, 9.0, 9.2, 9.4, 9.6, 9.7, 9.8, 9.9, 10.0],
                      [4.0, 4.5, 4.3, 4.0, 3.8, 3.5, 3.2, 3.0, 2.8]),
    # a high one at each end: the legend has a corner of neither
    "in both corners": ([8.8, 9.0, 9.2, 9.4, 9.6, 9.7, 9.8, 9.9, 10.0],
                        [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 4.6]),
    # one point for both
    "one point": ([9.0, 6.0, 4.0, 3.0, 3.5, 4.0, 5.0, 7.0, 9.0],
                  [2.0, 3.0, 4.0, 5.0, 4.5, 4.2, 4.0, 3.5, 3.0]),
    # the most power at the right end
    "at the edge": ([9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.2, 2.0],
                    [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 4.4]),
}


@pytest.fixture
def tab(qapp: QApplication) -> Iterator[AmplifierTab]:
    made = AmplifierTab()
    yield made
    made.deleteLater()


def _draw(tab: AmplifierTab, scene: str, everything: bool) -> None:
    thds, pouts = SCENES[scene]
    show_the_sweep(tab.hd_ra_plot, AnalysisResult(
        circuit=CIRCUIT_SE, params=AmpParams(
            circuit=CIRCUIT_SE, ub=250.0, ra=5.0, ug1_bias=-7.3, half_swing=4.0,
            series_id=0, show_gzp=everything, show_hd45=everything),
        per_source={SOURCE_MEASUREMENTS: SourceResult(sweep_ra=[
            {"ra": ra, "thd": thd, "hd2": 0.8 * thd, "hd3": 0.4 * thd, "hd4": 0.1, "hd5": 0.05,
             "pout_mw": pout * MW_PER_W, "gain": 8.0, "zout": 5.0, "pa_mw": 9.0 * MW_PER_W}
            for ra, thd, pout in zip(LOADS_KOHM, thds, pouts)])},
        tools_source=SOURCE_MEASUREMENTS))


def _notes(tab: AmplifierTab) -> List[pg.TextItem]:
    return [item for item in tab.hd_ra_plot.getPlotItem().items if isinstance(item, pg.TextItem)]


def _text_of(note: pg.TextItem) -> QRectF:
    """The room of its text (the margins of two items may share theirs)."""
    return note.sceneBoundingRect().adjusted(0, _SHARED_MARGIN_PX, 0, -_SHARED_MARGIN_PX)


def _shared(one: QRectF, other: QRectF) -> float:
    both = one.intersected(other)
    return both.width() * both.height()


def _in_the_way(tab: AmplifierTab) -> Dict[str, float]:
    """Square pixels the notes share with what is not theirs to lie on."""
    plot_item = tab.hd_ra_plot.getPlotItem()
    room = plot_item.getViewBox().sceneBoundingRect()
    texts = [_text_of(note) for note in _notes(tab)]
    legend = plot_item.legend.sceneBoundingRect()
    return {
        "each other": sum(_shared(one, other) for one, other in combinations(texts, 2)),
        "the legend": sum(_shared(text, legend) for text in texts),
        "outside": sum(text.width() * text.height() - _shared(text, room) for text in texts)}


@pytest.mark.parametrize("everything", [False, True], ids=["four lines", "every line"])
@pytest.mark.parametrize("scene", SCENES)
def test_neither_note_lies_on_the_other_nor_on_the_legend(
        tab: AmplifierTab, scene: str, everything: bool) -> None:
    _draw(tab, scene, everything)
    plot_item = tab.hd_ra_plot.getPlotItem()
    # at the size a report pictures it at, and in a narrower window
    for size in (PRINT_PLOT_SIZE, (520.0, 420.0)):
        with _laid_out_for_print(plot_item):
            plot_item.setGeometry(QRectF(0.0, 0.0, *size))
            plot_item.layout.activate()
            lay_out_labels_of(plot_item)
            assert len(_notes(tab)) == 2
            assert _in_the_way(tab) == {
                "each other": pytest.approx(0.0, abs=1.0),
                "the legend": pytest.approx(0.0, abs=1.0),
                "outside": pytest.approx(0.0, abs=1.0)}


def test_the_scenes_do_put_them_in_the_way(tab: AmplifierTab) -> None:
    """(What the layout is for: as they are drawn, before it.)"""
    met = {"each other": 0.0, "the legend": 0.0}
    plot_item = tab.hd_ra_plot.getPlotItem()
    for scene in SCENES:
        _draw(tab, scene, True)
        with _laid_out_for_print(plot_item):
            plot_item.layout.activate()
            plot_item.getViewBox().prepareForPaint()
            for what, area in _in_the_way(tab).items():
                met[what] = max(met.get(what, 0.0), area)
    assert met["each other"] > 100.0 and met["the legend"] > 100.0


def test_a_note_in_nobody_s_way_stays_where_it_is_best(qapp: QApplication) -> None:
    plot = pg.PlotWidget()
    try:
        plot.plot([0.0, 10.0], [0.0, 10.0])
        notes = [pg.TextItem("the first", anchor=(0.3, 1.0)), pg.TextItem("the other", anchor=(0.7, 0.0))]
        for note, at in zip(notes, ((3.0, 3.0), (7.0, 7.0))):
            note.setPos(*at)
            plot.addItem(note)
        layout = PointNotes(plot)
        layout.put(notes)
        plot_item = plot.getPlotItem()

        def anchors() -> List[Tuple[float, float]]:
            plot_item.layout.activate()
            lay_out_labels_of(plot_item)
            return [(round(note.anchor.x(), 3), round(note.anchor.y(), 3)) for note in notes]

        with _laid_out_for_print(plot_item):
            assert anchors() == [(0.3, 1.0), (0.7, 0.0)]
            notes[1].setPos(3.0, 3.5)
            first, other = anchors()
            assert first == (0.3, 1.0) and other != (0.7, 0.0)
            assert _shared(_text_of(notes[0]), _text_of(notes[1])) < 1.0
            # ... and goes back when the way is free again
            notes[1].setPos(7.0, 7.0)
            assert anchors() == [(0.3, 1.0), (0.7, 0.0)]
    finally:
        plot.close()
