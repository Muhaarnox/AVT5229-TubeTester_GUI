"""Several tubes on the 2D plot are told apart.

Two pentodes shown together in the colour mode were drawn in the same
colours and the same line: which curve was whose could not be told.
The family mode gave each tube a colour and lost its screen levels.

Now, in the colour mode the colour of a curve stays its screen voltage
(one scale for every series with a screen) and a tube is told by its
line style — and by its marker shape when asked for; in the family
mode the colour is the tube and its screen levels go from a light shade
to a dark one. The legend has a line per tube, the current scan among
them, and a curve family is labelled once.
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
from unittest.mock import MagicMock

import numpy as np
import pyqtgraph as pg
import pytest

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QApplication, QGraphicsItem

from app.export_manager import PRINT_PLOT_SIZE, render_plot_pixmap
from app.main_window_builders import two_d_plot_title
from app.plot_manager import PlotManager
from app.plotting import PlotRenderer
from app.plotting.curve_families import CURVES_SYMBOL_SIZE
from app.plotting.curve_labels import (
    _GAP_PX as LABEL_GAP_PX,
    _SHARED_MARGIN_PX as SHARED_MARGIN_PX,
)
from app.plotting.line_plot import SeriesShown
from app.plotting.line_style import SCAN_SYMBOL
from app.plotting.plot_2d import OVERLAY_SYMBOL_SIZE
from app.plotting.legend import (
    LEGEND_MODE_KEYS,
    TubeSample,
    legend_drawn_to_scale,
    legend_text,
    mark_sample,
    series_captions,
    styled_legend,
    tube_caption,
    twin_marks,
)
from i18n_setup import t
from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
    UG2_MODES,
)
from lm19.label_formats import curve_end_label
from lm19.plot_style import (
    COLOR_LEGEND_NEUTRAL,
    LEGEND_FILL,
    LEGEND_FRAME_COLOR,
    LEGEND_SAMPLE_HEIGHT_PX,
    LEGEND_SAMPLE_WIDTH_PX,
    SERIES_MARKER_SIZE,
    SERIES_MARKER_SIZE_MAX,
    SERIES_MARKER_SIZE_MIN,
    SERIES_MARKERS,
    SERIES_PALETTE,
    label_ink,
    level_shades,
)
from tests._plots import (
    AskedLabel, Drawings, OneCurve, asked_labels, checked, curves_of, curves_on, draw_families, holding, plot_manager, texts_on,
)
from tests._main_window import half_window

# ── module local constants ──
UG1_LEVELS_V = (-8.0, -6.0, -4.0)
UA_STEPS_V = (50.0, 100.0, 150.0, 200.0)
SCREENS_A_V = (150.0, 200.0, 250.0)
SCREENS_SCAN_V = (150.0, 250.0)
SCREENS_OTHER_V = (200.0, 300.0)
TUBE_A, TUBE_B, MODEL_SID, UNKNOWN_SID = 1, 2, 5, 7
COLOR_A, COLOR_B = SERIES_PALETTE[0], SERIES_PALETTE[1]
LABELS = {TUBE_A: "EL84 A", TUBE_B: "EL84 B"}
# what the stored measurements of the two series say of their tubes ...
TUBE_TYPE = "EL84"
LAMP_IDS = {TUBE_A: "E1", TUBE_B: "E2"}
TUBES = {sid: f"{TUBE_TYPE} {lamp_id}" for sid, lamp_id in LAMP_IDS.items()}
# ... and two runs of one lamp, named by the user
ONE_LAMP = f"{TUBE_TYPE} E1"
RUNS = {TUBE_A: "heater 90 %", TUBE_B: "heater 100 %"}
# a marker size that is neither the one the field starts from nor the
# stock one of the plotting library
OTHER_SIZE = 10
SOLID, DASH, DOT = (Qt.PenStyle.SolidLine, Qt.PenStyle.DashLine,
                    Qt.PenStyle.DotLine)


def _pentode(sid: int, screens=SCREENS_A_V, gain: float = 1.0) -> List[Dict]:
    return [{"ua": ua, "ug1": ug1, "ug2": screen, "series_id": sid,
             "ia": gain * (20.0 + ug1 * 2.0 + screen / 25.0 + ua / 100.0)}
            for screen in screens for ug1 in UG1_LEVELS_V
            for ua in UA_STEPS_V]


def _triode(sid: int, gain: float = 1.0) -> List[Dict]:
    return [{"ua": ua, "ug1": ug1, "ug2": 0.0, "series_id": sid,
             "ia": gain * max(0.2, ua / 5.0 + ug1 * 4.0)}
            for ug1 in UG1_LEVELS_V for ua in UA_STEPS_V]


def _draw(renderer: PlotRenderer, points: List[Dict], *,
          families: bool = False, track: Optional[Set[int]] = None,
          colors: Optional[Dict[int, str]] = None, first_style: int = 0,
          markers: bool = False, models: Optional[Dict] = None,
          labels: Optional[Dict[int, str]] = None,
          modes: Optional[Dict[int, str]] = None,
          tubes: Optional[Dict[int, str]] = None,
          marker_size: int = SERIES_MARKER_SIZE) -> None:
    renderer.render_plot_2d(points,
                            SeriesShown(labels=LABELS if labels is None else labels, tubes=tubes, modes=modes,
                                        models=models or {}, following=track or set(),
                                        colors={TUBE_A: COLOR_A, TUBE_B: COLOR_B} if colors is None else colors,
                                        families=families, pen_style=first_style, markers=markers,
                                        marker_size=marker_size), models=models or {})


def _drawn(item: object) -> int:
    """Points a plot item holds; none for a legend sample."""
    xs = item.getData()[0]
    return 0 if xs is None else len(xs)


def _curves(renderer: PlotRenderer, sid: int) -> List[OneCurve]:
    """The drawn curves of a series (its legend sample is empty)."""
    return curves_of(renderer.on_2d.by_series.get(sid, []))


def _sample(renderer: PlotRenderer, sid: int):
    (sample,) = [item for item in renderer.on_2d.by_series.get(sid, [])
                 if isinstance(item, pg.PlotDataItem) and _drawn(item) == 0]
    return sample


def _colors(items: List) -> List[str]:
    return [item.opts["pen"].color().name() for item in items]


def _styles(items: List) -> Set:
    return {item.opts["pen"].style() for item in items}


def _plain(markup: str) -> str:
    """A legend line as it reads."""
    return html.unescape(re.sub(r"<[^>]+>", "", markup))


def _legend_lines(plot: pg.PlotWidget) -> List[str]:
    """The lines of a legend as they read, top to bottom."""
    legend = plot.getPlotItem().legend
    return [_plain(label.text) for _sample, label in legend.items]


def _legend_names(renderer: PlotRenderer) -> List[str]:
    return _legend_lines(renderer.plot)


def _legend_sample(renderer: PlotRenderer, sid: int) -> TubeSample:
    item = _sample(renderer, sid)
    (sample,) = [sample for sample, _label
                 in renderer.plot.getPlotItem().legend.items
                 if sample.item is item]
    return sample


def _bar_shown(renderer: PlotRenderer) -> bool:
    return bool(renderer.on_2d.scale is not None
                and renderer.on_2d.scale.isVisible())


def _map_color(renderer: PlotRenderer, screen: float, low: float,
               high: float) -> str:
    return renderer.style.cmap.map((screen - low) / (high - low),
                             mode="qcolor").name()


# ── the colours and the shades ────────────────────────────────────────

class TestTheStyleTable:

    def test_no_two_tubes_share_a_colour(self) -> None:
        """A seventh one has a colour of its own as well."""
        assert len({color.lower() for color in SERIES_PALETTE}) == len(
            SERIES_PALETTE) > 6

    def test_one_level_keeps_the_colour(self) -> None:
        assert level_shades(COLOR_A, 1) == [COLOR_A]
        assert level_shades(COLOR_A, 0) == [COLOR_A]

    @pytest.mark.parametrize("count", [2, 3, 7])
    def test_the_levels_go_from_light_to_dark(self, count: int) -> None:
        shades = level_shades(COLOR_B, count)
        assert len(shades) == count == len(set(shades))
        light = [sum(int(shade[i:i + 2], 16) for i in (1, 3, 5))
                 for shade in shades]
        assert light == sorted(light, reverse=True)
        base = sum(int(COLOR_B[i:i + 2], 16) for i in (1, 3, 5))
        assert light[0] > base > light[-1]

    def test_a_marker_of_its_own_for_four_tubes(self) -> None:
        assert len(set(SERIES_MARKERS)) == len(SERIES_MARKERS) >= 4


# ── the colour mode ───────────────────────────────────────────────────

class TestTheColourMode:

    def test_the_colour_is_the_screen_and_the_line_is_the_tube(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, _pentode(TUBE_A) + _pentode(TUBE_B, gain=0.9))
        first, second = _curves(renderer, TUBE_A), _curves(renderer, TUBE_B)
        assert len(first) == len(second) == (
            len(SCREENS_A_V) * len(UG1_LEVELS_V))
        # the same screens, the same colours — three of them
        assert sorted(_colors(first)) == sorted(_colors(second))
        assert len(set(_colors(first))) == len(SCREENS_A_V)
        low, high = SCREENS_A_V[0], SCREENS_A_V[-1]
        assert set(_colors(first)) == {
            _map_color(renderer, screen, low, high)
            for screen in SCREENS_A_V}
        # ... and a line of its own for each tube
        assert _styles(first) == {SOLID}
        assert _styles(second) == {DASH}
        assert _bar_shown(renderer)

    def test_the_style_of_the_first_series_is_the_one_chosen(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, _pentode(TUBE_A) + _pentode(TUBE_B), first_style=1)
        assert _styles(_curves(renderer, TUBE_A)) == {DASH}
        assert _styles(_curves(renderer, TUBE_B)) == {DOT}

    def test_the_legend_shows_the_line_of_each_tube(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, _pentode(TUBE_A) + _pentode(TUBE_B))
        assert _legend_names(renderer) == [LABELS[TUBE_A], LABELS[TUBE_B]]
        for sid, style in ((TUBE_A, SOLID), (TUBE_B, DASH)):
            sample = _sample(renderer, sid)
            assert sample.opts["pen"].style() == style
            # the colour is taken by the screen voltage
            assert sample.opts["pen"].color().name() == COLOR_LEGEND_NEUTRAL

    def test_the_marker_of_a_legend_line_is_in_its_colour(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, _pentode(TUBE_A) + _triode(TUBE_B),
              track={TUBE_B}, markers=True)
        for sid, color in ((TUBE_A, COLOR_LEGEND_NEUTRAL),
                           (TUBE_B, COLOR_B)):
            marker = _sample(renderer, sid).scatter.opts
            assert marker["brush"].color().name() == color
            assert marker["size"] == SERIES_MARKER_SIZE
        assert _sample(renderer, TUBE_B).scatter.opts["symbol"] == (
            SERIES_MARKERS[1])

    def test_a_level_only_the_second_tube_has_is_labelled_too(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, _pentode(TUBE_A, screens=SCREENS_A_V[:2]) + _pentode(TUBE_B, screens=SCREENS_A_V))
        for tube, levels in ((TUBE_A, 2), (TUBE_B, 3)):
            assert len(_labels_of(renderer, tube)) == levels * len(UG1_LEVELS_V)

    def test_a_tube_without_a_screen_keeps_its_own_colour(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, _pentode(TUBE_A) + _triode(TUBE_B),
              track={TUBE_B})
        triode = _curves(renderer, TUBE_B)
        assert set(_colors(triode)) == {COLOR_B}
        assert _styles(triode) == {DASH}
        assert _sample(renderer, TUBE_B).opts["pen"].color().name() == COLOR_B
        assert _bar_shown(renderer)

    def test_tubes_without_a_screen_show_no_scale(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, _triode(TUBE_A) + _triode(TUBE_B, gain=0.9),
              track={TUBE_A, TUBE_B})
        assert not _bar_shown(renderer)
        assert set(_colors(_curves(renderer, TUBE_A))) == {COLOR_A}


# ── the labels of the curves ──────────────────────────────────────────

def _labels_of(renderer: PlotRenderer, sid: int) -> List[AskedLabel]:
    return [label for label in asked_labels(renderer.plot) if label.series_id == sid]


def _of_the_level_alone(renderer: PlotRenderer, screen: float) -> List[AskedLabel]:
    """What is left of them with the other screen levels hidden."""
    renderer.set_ug2_visibility([screen], renderer.ug2_cluster_thr)
    return asked_labels(renderer.plot)


def _texts(labels: List[AskedLabel]) -> List[str]:
    return sorted(label.text for label in labels)


def _end_ia(sid_gain: float, screen: float, ug1: float) -> float:
    """Where a curve of ``_pentode`` ends."""
    return sid_gain * (20.0 + ug1 * 2.0 + screen / 25.0
                       + UA_STEPS_V[-1] / 100.0)


class TestLevelsSetAlike:

    def test_are_one_on_the_scale_and_in_the_list_of_levels(self, renderer) -> None:
        """Two tubes were set to one screen voltage and read it back half a
        volt apart: a level of its own each was two lines to tick."""
        _draw(renderer, _pentode(TUBE_A, screens=(200.0, 250.0)) + _pentode(TUBE_B, screens=(200.4, 250.4)))
        assert len(renderer.on_2d.by_screen) == 2
        colours = {sid: {item.opts["pen"].color().name() for item in _curves(renderer, sid)}
                   for sid in (TUBE_A, TUBE_B)}
        assert colours[TUBE_A] == colours[TUBE_B] and len(colours[TUBE_A]) == 2


class TestTheLabelsOfTheCurves:
    """A label reads the grid voltage of its curve and nothing else:
    the colour scale or the legend says the rest."""

    def test_curves_coloured_by_the_screen_have_a_short_label_each(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, _pentode(TUBE_A) + _pentode(TUBE_B, gain=0.9))
        assert _texts(asked_labels(renderer.plot)) == sorted(
            curve_end_label(ug1) for ug1 in UG1_LEVELS_V
            for _screen in SCREENS_A_V for _tube in (TUBE_A, TUBE_B))
        assert not any(label.textItem.font().bold()
                       for label in texts_on(renderer.plot))

    def test_each_stands_at_the_end_of_its_own_curve(
            self, renderer: PlotRenderer) -> None:
        """One label for the curves of a voltage, at the higher of the two, left the
        weaker tube with none - and beside its ends those of the other stood."""
        strong = 1.2
        _draw(renderer, _pentode(TUBE_A) + _pentode(TUBE_B, gain=strong))
        for tube, gain in ((TUBE_A, 1.0), (TUBE_B, strong)):
            labels = _labels_of(renderer, tube)
            assert len(labels) == len(SCREENS_A_V) * len(UG1_LEVELS_V)
            assert sorted(label.end[1] for label in labels) == (
                pytest.approx(sorted(
                    _end_ia(gain, screen, ug1)
                    for screen in SCREENS_A_V for ug1 in UG1_LEVELS_V)))
        # ... and is hidden with the screen level of its curve
        for screen in SCREENS_A_V:
            assert len(_of_the_level_alone(renderer, screen)) == 2 * len(UG1_LEVELS_V)

    def test_a_pale_colour_is_darkened_for_the_text(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, _pentode(TUBE_A) + _pentode(TUBE_B))
        low, high = min(SCREENS_A_V), max(SCREENS_A_V)
        pale = _map_color(renderer, high, low, high)
        assert label_ink(pale) != pale
        inks = {label.color.name() for label in texts_on(renderer.plot)}
        assert label_ink(pale) in inks and pale not in inks
        assert inks == {label_ink(_map_color(renderer, screen, low, high))
                        for screen in SCREENS_A_V}

    def test_in_the_family_mode_each_tube_has_its_labels(
            self, renderer: PlotRenderer) -> None:
        """The colour is the tube there: a label says whose curve it
        stands at, and the top curve of each level names the level."""
        _draw(renderer, _pentode(TUBE_A) + _pentode(TUBE_B, gain=0.9),
              families=True)
        top = max(UG1_LEVELS_V)
        wanted = sorted(
            curve_end_label(ug1, screen if ug1 == top else None)
            for screen in SCREENS_A_V for ug1 in UG1_LEVELS_V)
        for sid, base in ((TUBE_A, COLOR_A), (TUBE_B, COLOR_B)):
            labels = _labels_of(renderer, sid)
            assert _texts(labels) == wanted
            shades = level_shades(base, len(SCREENS_A_V))
            assert {label.color for label in labels} == {
                label_ink(shade) for shade in shades}
            # the label that names a level is bold and chooses first
            for label in labels:
                assert label.names_level is (SEP in label.text)
                assert (label.rank > max(lb.end[1] for lb in labels)) is label.names_level
        assert {label.textItem.font().bold() for label in texts_on(renderer.plot)
                if SEP in label.toPlainText()} == {True}

    def test_tubes_without_a_screen_have_their_labels_too(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, _triode(TUBE_A) + _triode(TUBE_B, gain=0.9),
              track={TUBE_A, TUBE_B})
        for sid, color in ((TUBE_A, COLOR_A), (TUBE_B, COLOR_B)):
            labels = _labels_of(renderer, sid)
            assert _texts(labels) == sorted(
                curve_end_label(ug1) for ug1 in UG1_LEVELS_V)
            assert {label.color for label in labels} == {label_ink(color)}

    def test_the_scan_has_its_own_in_the_colour_mode_too(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, _pentode(0, SCREENS_SCAN_V) + _pentode(TUBE_A))
        for tube, screens in ((0, SCREENS_SCAN_V), (TUBE_A, SCREENS_A_V)):
            assert len(_labels_of(renderer, tube)) == len(screens) * len(UG1_LEVELS_V)

    def test_the_scan_has_its_own_in_the_family_mode(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, _pentode(0, SCREENS_SCAN_V) + _pentode(TUBE_A),
              families=True)
        top = max(UG1_LEVELS_V)
        own = _labels_of(renderer, 0)
        assert _texts(own) == sorted(
            curve_end_label(ug1, screen if ug1 == top else None)
            for screen in SCREENS_SCAN_V for ug1 in UG1_LEVELS_V)
        # ... each hidden with the screen level of its curve
        for screen in SCREENS_SCAN_V:
            left = [label for label in _of_the_level_alone(renderer, screen) if label.series_id == 0]
            assert len(left) == len(UG1_LEVELS_V) and set(left) <= set(own)

    def test_a_scan_without_a_screen_among_tubes(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, _triode(0) + _pentode(TUBE_A), track={0})
        assert _texts(_labels_of(renderer, 0)) == sorted(
            curve_end_label(ug1) for ug1 in UG1_LEVELS_V)

    def test_the_next_drawing_starts_with_no_labels(
            self, renderer: PlotRenderer) -> None:
        points = _pentode(TUBE_A) + _pentode(TUBE_B)
        _draw(renderer, points)
        first = list(texts_on(renderer.plot))
        _draw(renderer, points)
        assert len(texts_on(renderer.plot)) == len(first)
        assert all(label.scene() is None for label in first)

    def test_a_cleared_plot_shows_no_labels(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, _pentode(TUBE_A) + _pentode(TUBE_B))
        assert renderer.on_2d.labels.shown()
        renderer.clear()
        assert texts_on(renderer.plot) == []
        assert renderer.on_2d.labels.shown() == []


class TestTheLabelsFindTheirPlaces:
    """Two tubes with the same curves: every label of the second stands
    at the end of a label of the first."""

    @pytest.fixture
    def shown(self, renderer: PlotRenderer, qapp: QApplication):
        renderer.plot.resize(1000, 600)
        # room right of the ends of the curves, as the window leaves it
        renderer.plot.setXRange(0.0, 1.5 * UA_STEPS_V[-1], padding=0)
        renderer.plot.setYRange(*self.WIDE_MA, padding=0)
        renderer.plot.show()
        qapp.processEvents()
        yield renderer
        renderer.plot.close()

    # Current ranges of the view. In the close one the curves of
    # ``_pentode`` end several label heights apart: a label that stands
    # a line above or below its end does not reach the next curve.
    WIDE_MA = (0.0, 40.0)
    CLOSE_MA = (10.0, 26.0)

    def _draw_two_equal_tubes(self, renderer: PlotRenderer) -> None:
        renderer.plot.setYRange(*self.CLOSE_MA, padding=0)
        _draw(renderer, _pentode(TUBE_A) + _pentode(TUBE_B), families=True)

    def _core(self, renderer: PlotRenderer, label: pg.TextItem) -> QRectF:
        view = renderer.plot.getPlotItem().getViewBox()
        at = view.mapViewToScene(label.pos())
        size = label.boundingRect()
        height = size.height() - 2 * SHARED_MARGIN_PX
        return QRectF(at.x() + 1, at.y() - height / 2.0 + 1,
                      size.width() - 2, height - 2)

    def _apart(self, renderer: PlotRenderer) -> bool:
        boxes = [self._core(renderer, label)
                 for label in renderer.on_2d.labels.shown()]
        assert boxes
        return not any(first.intersects(second)
                       for index, first in enumerate(boxes)
                       for second in boxes[index + 1:])

    def _at_the_best_place(self, renderer: PlotRenderer, asked: AskedLabel) -> bool:
        """It stands there, in the colour of its curve."""
        view = renderer.plot.getPlotItem().getViewBox()
        spot = view.mapViewToScene(QPointF(*asked.end))
        for label in renderer.on_2d.labels.shown():
            at = view.mapViewToScene(label.pos())
            if (label.toPlainText() == asked.text and label.own_color.name() == asked.color
                    and abs(at.x() - (spot.x() + LABEL_GAP_PX)) <= 1.5 and abs(at.y() - spot.y()) <= 1.5):
                return True
        return False

    def _alone_at_their_ends(self, renderer: PlotRenderer,
                             sid: int) -> List[AskedLabel]:
        """The plain labels of a tube that no other curve of the same
        tube ends with: only the other tube disputes their places."""
        labels = _labels_of(renderer, sid)
        ends = [label.end for label in labels]
        alone = [label for label in labels
                 if ends.count(label.end) == 1 and not label.names_level]
        assert len(alone) >= 3
        return alone

    def test_a_drawing_lays_the_labels_out(self, shown) -> None:
        self._draw_two_equal_tubes(shown)
        # a label of the first tube stands for that of the second with it: every
        # one of them found a place, and no place is held twice
        assert sorted((*label.curve_end, label.own_color.name()) for label in shown.on_2d.labels.shown()) == sorted(
            (*label.end, label.color) for label in _labels_of(shown, TUBE_A))
        assert self._apart(shown)
        # the labels of the first tube hold the best places
        assert all(self._at_the_best_place(shown, label)
                   for label in self._alone_at_their_ends(shown, TUBE_A))

    def test_hiding_a_tube_gives_its_places_to_the_other(
            self, shown) -> None:
        self._draw_two_equal_tubes(shown)
        second = self._alone_at_their_ends(shown, TUBE_B)
        assert not any(self._at_the_best_place(shown, lb) for lb in second)
        shown.set_sid_visibility({TUBE_B})
        assert all(self._at_the_best_place(shown, lb) for lb in second)

    def test_removing_a_tube_does_the_same(self, shown) -> None:
        self._draw_two_equal_tubes(shown)
        second = self._alone_at_their_ends(shown, TUBE_B)
        shown.remove_series_items({TUBE_A})
        assert all(self._at_the_best_place(shown, lb) for lb in second)

    def test_hiding_a_screen_level_frees_its_places(self, shown) -> None:
        """Two levels whose curves end together: the label of the
        second stands aside until the first level is hidden."""
        twins = [dict(point, ia=point["ia"] - point["ug2"] / 25.0)
                 for point in _pentode(TUBE_A, screens=(150.0, 200.0))]
        _draw(shown, twins + _triode(TUBE_B), families=True,
              track={TUBE_B})
        upper = [label for label in _labels_of(shown, TUBE_A) if label.level == 200.0]
        assert upper
        assert not any(self._at_the_best_place(shown, lb) for lb in upper)
        shown.set_ug2_visibility([200.0], shown.ug2_cluster_thr)
        assert all(self._at_the_best_place(shown, lb) for lb in upper)


# ── the markers ───────────────────────────────────────────────────────

class TestTheMarkers:

    def _symbols(self, renderer: PlotRenderer, sid: int) -> Set:
        return {(item.opts["symbol"], item.opts["symbolSize"])
                for item in _curves(renderer, sid)}

    def test_a_shape_per_tube_when_asked_for(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, _pentode(TUBE_A) + _pentode(TUBE_B), markers=True)
        assert self._symbols(renderer, TUBE_A) == {
            (SERIES_MARKERS[0], SERIES_MARKER_SIZE)}
        assert self._symbols(renderer, TUBE_B) == {
            (SERIES_MARKERS[1], SERIES_MARKER_SIZE)}
        assert _sample(renderer, TUBE_B).opts["symbol"] == SERIES_MARKERS[1]

    def test_plain_dots_when_not(self, renderer: PlotRenderer) -> None:
        _draw(renderer, _pentode(TUBE_A) + _pentode(TUBE_B))
        assert (self._symbols(renderer, TUBE_A)
                == self._symbols(renderer, TUBE_B)
                == {(SCAN_SYMBOL, OVERLAY_SYMBOL_SIZE)})

    def test_the_size_asked_for(self, renderer: PlotRenderer) -> None:
        """... of the tubes, the scan among them, and their samples."""
        assert OTHER_SIZE != SERIES_MARKER_SIZE
        _draw(renderer, _pentode(0, SCREENS_SCAN_V) + _pentode(TUBE_A),
              markers=True, marker_size=OTHER_SIZE)
        assert self._symbols(renderer, 0) == {
            (SERIES_MARKERS[0], OTHER_SIZE)}
        assert self._symbols(renderer, TUBE_A) == {
            (SERIES_MARKERS[1], OTHER_SIZE)}
        for sid in (0, TUBE_A):
            assert _sample(renderer, sid).scatter.opts["size"] == OTHER_SIZE

    def test_the_size_is_for_the_markers_of_tubes_alone(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, _pentode(TUBE_A) + _pentode(TUBE_B),
              marker_size=OTHER_SIZE)
        assert self._symbols(renderer, TUBE_A) == {
            (SCAN_SYMBOL, OVERLAY_SYMBOL_SIZE)}

    def test_the_plot_manager_reads_the_size_off_its_field(self) -> None:
        manager = plot_manager({"series_marker_size": holding(OTHER_SIZE)})
        assert manager._series_marker_size() == OTHER_SIZE
        manager.w = {}
        assert manager._series_marker_size() == SERIES_MARKER_SIZE

    def test_the_plot_manager_hands_the_choice_over(self) -> None:
        box = checked(True)
        manager = plot_manager({"series_markers_cb": box})
        assert manager._series_markers_asked() is True
        box.isChecked.return_value = False
        assert manager._series_markers_asked() is False
        manager.w = {}
        assert manager._series_markers_asked() is False


class TestTheMarkersOnTheOtherLinePlots:
    """Transfer and Curves tell a tube by its line style too — and by
    the same marker when markers are asked for."""

    PLOTS = [("Ug1", True), ("Ua", False)]

    def _draw(self, renderer: PlotRenderer, x_param: str, transfer: bool,
              points: List[Dict], markers: bool,
              size: int = SERIES_MARKER_SIZE,
              families: bool = True) -> pg.PlotWidget:
        return draw_families(renderer, points, SeriesShown(
            labels=LABELS, colors={TUBE_A: COLOR_A, TUBE_B: COLOR_B}, families=families, markers=markers,
            marker_size=size), transfer=transfer, along=x_param)

    @pytest.mark.parametrize("x_param, transfer", PLOTS)
    def test_the_size_asked_for(
            self, renderer: PlotRenderer, x_param: str,
            transfer: bool) -> None:
        plot = self._draw(renderer, x_param, transfer,
                          _pentode(TUBE_A) + _pentode(TUBE_B, gain=0.9),
                          True, OTHER_SIZE)
        assert self._symbols(plot, SOLID) == {(SERIES_MARKERS[0], OTHER_SIZE)}
        assert self._symbols(plot, DASH) == {(SERIES_MARKERS[1], OTHER_SIZE)}
        assert [item.scatter.opts["size"]
                for item in self._samples(plot)] == [OTHER_SIZE, OTHER_SIZE]

    def _symbols(self, plot: pg.PlotWidget, style) -> Set:
        """Marker and size of the drawn curves of the tube whose line
        is ``style``."""
        return {(item.opts["symbol"], item.opts["symbolSize"])
                for item in plot.listDataItems()
                if _drawn(item) > 0 and item.opts["pen"].style() == style}

    def _samples(self, plot: pg.PlotWidget) -> List:
        """The tube lines of the legend (they hold no points), top to
        bottom."""
        return [sample.item for sample, _label
                in plot.getPlotItem().legend.items
                if _drawn(sample.item) == 0]

    @pytest.mark.parametrize("x_param, transfer", PLOTS)
    def test_a_shape_per_tube_when_asked_for(
            self, renderer: PlotRenderer, x_param: str,
            transfer: bool) -> None:
        plot = self._draw(renderer, x_param, transfer,
                          _pentode(TUBE_A) + _pentode(TUBE_B, gain=0.9), True)
        assert self._symbols(plot, SOLID) == {
            (SERIES_MARKERS[0], SERIES_MARKER_SIZE)}
        assert self._symbols(plot, DASH) == {
            (SERIES_MARKERS[1], SERIES_MARKER_SIZE)}

    @pytest.mark.parametrize("x_param, transfer", PLOTS)
    def test_the_legend_line_of_a_tube_carries_its_marker(
            self, renderer: PlotRenderer, x_param: str,
            transfer: bool) -> None:
        plot = self._draw(renderer, x_param, transfer,
                          _pentode(TUBE_A) + _pentode(TUBE_B, gain=0.9), True)
        samples = self._samples(plot)
        assert [item.opts["symbol"] for item in samples] == SERIES_MARKERS[:2]
        # the family mode: the line of a tube is in its colour
        for item, shape, color in zip(samples, SERIES_MARKERS,
                                      (COLOR_A, COLOR_B)):
            marker = item.scatter.opts
            assert marker["symbol"] == shape
            assert marker["size"] == SERIES_MARKER_SIZE
            assert item.opts["pen"].color().name() == color
            assert marker["brush"].color().name() == color
            assert marker["pen"].color().name() == color

    @pytest.mark.parametrize("x_param, transfer", PLOTS)
    def test_in_the_colour_mode_the_marker_of_a_sample_is_neutral(
            self, renderer: PlotRenderer, x_param: str,
            transfer: bool) -> None:
        plot = self._draw(renderer, x_param, transfer,
                          _pentode(TUBE_A) + _pentode(TUBE_B, gain=0.9),
                          True, families=False)
        for item in self._samples(plot):
            marker = item.scatter.opts
            assert item.opts["pen"].color().name() == COLOR_LEGEND_NEUTRAL
            assert marker["brush"].color().name() == COLOR_LEGEND_NEUTRAL
            assert marker["pen"].color().name() == COLOR_LEGEND_NEUTRAL

    @pytest.mark.parametrize("x_param, transfer", PLOTS)
    def test_plain_dots_when_not(
            self, renderer: PlotRenderer, x_param: str,
            transfer: bool) -> None:
        plot = self._draw(renderer, x_param, transfer,
                          _pentode(TUBE_A) + _pentode(TUBE_B, gain=0.9), False)
        plain = {(SCAN_SYMBOL, CURVES_SYMBOL_SIZE)}
        assert self._symbols(plot, SOLID) == self._symbols(plot, DASH) == plain
        assert [item.opts["symbol"]
                for item in self._samples(plot)] == [None, None]

    @pytest.mark.parametrize("x_param, transfer", PLOTS)
    def test_a_tube_alone_keeps_its_dots(
            self, renderer: PlotRenderer, x_param: str,
            transfer: bool) -> None:
        """There is nobody to tell it from."""
        plot = self._draw(renderer, x_param, transfer, _pentode(TUBE_A), True)
        assert self._symbols(plot, SOLID) == {
            (SCAN_SYMBOL, CURVES_SYMBOL_SIZE)}

    def test_what_is_drawn_after_the_tubes_takes_no_marker_of_theirs(
            self, renderer: PlotRenderer) -> None:
        renderer._load_line_intersections = [{"ug1": -4.0, "ua": 120.0, "ia": 20.0},
                                             {"ug1": -6.0, "ua": 180.0, "ia": 10.0}]
        plot = self._draw(renderer, "Ua", False,
                          _pentode(TUBE_A) + _pentode(TUBE_B), True)
        of_the_stage = plot.listDataItems()[-3:]
        assert [item.opts["symbol"] for item in of_the_stage] == [None, "d", None]

    def test_the_drawing_without_markers_follows_one_with_them(
            self, renderer: PlotRenderer) -> None:
        points = _pentode(TUBE_A) + _pentode(TUBE_B, gain=0.9)
        self._draw(renderer, "Ua", False, points, True)
        plot = self._draw(renderer, "Ua", False, points, False)
        assert self._symbols(plot, DASH) == {
            (SCAN_SYMBOL, CURVES_SYMBOL_SIZE)}


class TestTheMarkersCheckboxReachesThePlot:

    def test_ticking_it_redraws_each_plot_once(self, window) -> None:
        manager = window.plot_mgr
        assert manager.w["series_markers_cb"] is window.series_markers_cb
        manager.points = _pentode(TUBE_A) + _pentode(TUBE_B)
        manager.series_labels = dict(LABELS)
        drawn = Drawings(manager.renderer)
        assert not window.series_markers_cb.isChecked()
        for turn, ticked in enumerate((True, False), start=1):
            window.series_markers_cb.setChecked(ticked)
            assert drawn.counts() == [turn] * 3
            assert [series.markers for series in drawn.series()] == [ticked] * 3
            # ... and with the mode of every series, for its legend line
            assert [series.modes for series in drawn.series()] == [
                {TUBE_A: TOPOLOGY_PENTODE, TUBE_B: TOPOLOGY_PENTODE}] * 3

    def test_the_line_plots_are_left_alone_without_points(self) -> None:
        manager = plot_manager()
        manager.render_line_plots()
        assert manager.renderer.mock_calls == []

    def test_it_has_a_tooltip_that_says_what_it_does(self, window) -> None:
        tip = window.series_markers_cb.toolTip()
        assert tip == t("tip.Series_markers") != "tip.Series_markers"


class TestTheSizeOfTheMarkers:
    """A field at the checkbox, without a label of its own."""

    def test_the_field_and_its_range(self, window) -> None:
        spin = window.series_marker_size
        assert window.plot_mgr.w["series_marker_size"] is spin
        assert (spin.minimum(), spin.maximum(), spin.value()) == (
            SERIES_MARKER_SIZE_MIN, SERIES_MARKER_SIZE_MAX,
            SERIES_MARKER_SIZE)
        assert SERIES_MARKER_SIZE_MIN < SERIES_MARKER_SIZE < (
            SERIES_MARKER_SIZE_MAX)

    def test_it_is_live_only_while_markers_are_asked_for(
            self, window) -> None:
        spin = window.series_marker_size
        assert not spin.isEnabled()
        window.series_markers_cb.setChecked(True)
        assert spin.isEnabled()
        window.series_markers_cb.setChecked(False)
        assert not spin.isEnabled()

    def test_its_hint_names_the_range(self, window) -> None:
        tip = window.series_marker_size.toolTip()
        assert tip == t("tip.Series_marker_size",
                        min=SERIES_MARKER_SIZE_MIN,
                        max=SERIES_MARKER_SIZE_MAX)
        assert "%{" not in tip and "tip.Series_marker_size" not in tip
        assert str(SERIES_MARKER_SIZE_MIN) in tip
        assert str(SERIES_MARKER_SIZE_MAX) in tip

    def test_a_new_size_redraws_the_line_plots_with_it(self, window) -> None:
        manager = window.plot_mgr
        manager.points = _pentode(TUBE_A) + _pentode(TUBE_B)
        manager.series_labels = dict(LABELS)
        window.series_markers_cb.setChecked(True)
        drawn = Drawings(manager.renderer)
        window.series_marker_size.setValue(OTHER_SIZE)
        assert drawn.counts() == [1] * 3
        assert [series.marker_size for series in drawn.series()] == [OTHER_SIZE] * 3


class TestTheTitleSaysWhatTheLabelsAre:
    """The labels at the ends of the curves are bare numbers."""

    def test_the_note_names_the_grid_voltage_as_its_axis_does(self) -> None:
        title = two_d_plot_title()
        note = t("plot.Curve_labels_note", what=t("plot.Ug1_V"))
        assert title.startswith(t("plot.Ia_vs_Ua"))
        assert title.endswith(note)
        assert t("plot.Ug1_V") in note and "%{" not in title

    def test_the_2d_plot_carries_it(self, window) -> None:
        assert window.plot.getPlotItem().titleLabel.text == (
            two_d_plot_title())

@pytest.mark.parametrize("families", [False, True])
def test_the_curves_of_a_scan_of_no_level_have_a_colour_each(renderer: PlotRenderer, families: bool) -> None:
    """No filter parts them, and those of one colour are one line."""
    _draw(renderer, _triode(0), track={0}, colors={}, families=families)
    colors = {curve.opts["pen"].color().name(): curve.y[-1] for curve in _curves(renderer, 0)}
    assert len(colors) == len(UG1_LEVELS_V)
    assert sorted(colors.values()) == sorted(max(0.2, UA_STEPS_V[-1] / 5.0 + ug1 * 4.0) for ug1 in UG1_LEVELS_V)


class TestTheLabelsOfAScanAlone:
    """One pentode scanned at several screen voltages. A label at one
    screen level alone left the neighbouring curves — other grid
    voltages at other levels — to be taken for the labelled one."""

    def test_every_curve_is_labelled_in_the_colour_mode(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, _pentode(0))
        labels = _labels_of(renderer, 0)
        assert _texts(labels) == sorted(
            curve_end_label(ug1) for ug1 in UG1_LEVELS_V
            for _screen in SCREENS_A_V)
        low, high = min(SCREENS_A_V), max(SCREENS_A_V)
        for screen in SCREENS_A_V:
            of_level = _of_the_level_alone(renderer, screen)
            assert {label.color for label in of_level} == {
                label_ink(_map_color(renderer, screen, low, high))}
            assert sorted(lb.end[1] for lb in of_level) == (
                pytest.approx(sorted(_end_ia(1.0, screen, ug1)
                                     for ug1 in UG1_LEVELS_V)))

    def test_in_the_family_mode_the_top_curve_of_a_level_names_it(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, _pentode(0), families=True)
        top = max(UG1_LEVELS_V)
        labels = _labels_of(renderer, 0)
        assert _texts(labels) == sorted(
            curve_end_label(ug1, screen if ug1 == top else None)
            for screen in SCREENS_A_V for ug1 in UG1_LEVELS_V)
        for index, screen in enumerate(SCREENS_A_V):
            of_level = _of_the_level_alone(renderer, screen)
            assert len(of_level) == len(UG1_LEVELS_V)
            assert {label.color for label in of_level} == {
                label_ink(renderer.style.palette[index])}

    def test_a_scan_without_a_screen_has_a_label_per_grid_voltage(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, _triode(0), track={0})
        labels = _labels_of(renderer, 0)
        assert _texts(labels) == sorted(
            curve_end_label(ug1) for ug1 in UG1_LEVELS_V)
        assert {label.color for label in labels} == {
            label_ink(renderer.style.palette[index])
            for index in range(len(UG1_LEVELS_V))}

    def test_a_curve_drawn_while_scanning_has_the_colour_it_keeps(self, renderer: PlotRenderer) -> None:
        """Of the scale by the levels come to so far, every one of them but the
        first was of the colour of the highest, till the scan was over."""
        screens = (150.0, 200.0, 250.0)
        whole, labelled, seen = _pentode(0, screens=screens), set(), {}
        ends = (screens[0], screens[-1])
        for screen in screens:
            curve = [p for p in whole if p["ug2"] == screen and p["ug1"] == UG1_LEVELS_V[0]]
            renderer.render_curve_incremental(
                curve, [p for p in whole if p["ug2"] <= screen], {"ug1": UG1_LEVELS_V[0], "ug2": screen}, False,
                labelled, screens=ends)
            seen[screen] = pg.mkPen(curves_on(renderer.plot)[-1].opts["pen"]).color().name()
        assert seen == {screen: renderer.style.screen_color(screen, ends).name() for screen in screens}
        assert len(set(seen.values())) == len(screens)

    def test_a_curve_drawn_while_scanning_reads_the_same_way(
            self, renderer: PlotRenderer) -> None:
        curve = [point for point in _pentode(0, screens=(200.0,))
                 if point["ug1"] == UG1_LEVELS_V[0]]
        renderer.render_curve_incremental(
            curve, curve, {"ug1": UG1_LEVELS_V[0], "ug2": 200.0}, False,
            set())
        assert [label.toPlainText() for label in texts_on(renderer.plot)] == [
            curve_end_label(UG1_LEVELS_V[0])]


# ── the family mode ───────────────────────────────────────────────────

class TestTheFamilyMode:

    def test_the_colour_is_the_tube_and_the_shade_its_screen(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, _pentode(TUBE_A) + _pentode(TUBE_B), families=True)
        for sid, base in ((TUBE_A, COLOR_A), (TUBE_B, COLOR_B)):
            assert set(_colors(_curves(renderer, sid))) == set(
                level_shades(base, len(SCREENS_A_V)))
            assert _sample(renderer, sid).opts["pen"].color().name() == base
        assert not _bar_shown(renderer)
        # no colour scale here: the legend names the screens itself
        levels = t("plot.Legend_screen_levels", levels=" / ".join(
            f"{screen:.0f}" for screen in SCREENS_A_V))
        assert _legend_names(renderer) == [
            f"{LABELS[sid]} · {levels}" for sid in (TUBE_A, TUBE_B)]

    def test_the_lowest_screen_is_the_lightest(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, _pentode(TUBE_A) + _pentode(TUBE_B), families=True)
        shades = level_shades(COLOR_A, len(SCREENS_A_V))
        by_shade = {}
        for curve in _curves(renderer, TUBE_A):
            by_shade.setdefault(curve.opts["pen"].color().name(), []).append(max(curve.y))
        # a higher screen draws more current in these data
        tops = [max(by_shade[shade]) for shade in shades]
        assert tops == sorted(tops)

    def test_a_tube_without_a_screen_is_one_colour(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, _pentode(TUBE_A) + _triode(TUBE_B),
              families=True, track={TUBE_B})
        assert set(_colors(_curves(renderer, TUBE_B))) == {COLOR_B}


# ── the current scan among other series ───────────────────────────────

class TestTheCurrentScanAmongOthers:

    def test_it_leads_the_legend_and_the_line_styles(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, _pentode(0, SCREENS_SCAN_V)
              + _pentode(TUBE_A, SCREENS_OTHER_V))
        assert _legend_names(renderer) == [
            t("plot.Current_scan"), LABELS[TUBE_A]]
        assert _styles(_curves(renderer, 0)) == {SOLID}
        assert _styles(_curves(renderer, TUBE_A)) == {DASH}

    def test_the_scan_is_named_as_it_is_labelled(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, _pentode(0) + _pentode(TUBE_A),
              labels={0: "my scan", TUBE_A: LABELS[TUBE_A]})
        assert _legend_names(renderer)[0] == "my scan"

    def test_one_scale_spans_the_screens_of_both(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, _pentode(0, SCREENS_SCAN_V)
              + _pentode(TUBE_A, SCREENS_OTHER_V))
        low = min(SCREENS_SCAN_V + SCREENS_OTHER_V)
        high = max(SCREENS_SCAN_V + SCREENS_OTHER_V)
        assert set(_colors(_curves(renderer, 0))) == {
            _map_color(renderer, screen, low, high)
            for screen in SCREENS_SCAN_V}
        assert set(_colors(_curves(renderer, TUBE_A))) == {
            _map_color(renderer, screen, low, high)
            for screen in SCREENS_OTHER_V}
        assert _bar_shown(renderer)

    def test_a_scanned_triode_does_not_take_the_scale_away(
            self, renderer: PlotRenderer) -> None:
        """Its curves are one colour, not a colour per grid level that
        the tubes beside it are drawn in too."""
        _draw(renderer, _triode(0) + _pentode(TUBE_A), track={0})
        scan = _curves(renderer, 0)
        assert len(set(_colors(scan))) == 1
        # ... and not the colour of the tube shown beside it
        assert _colors(scan)[0] != COLOR_A
        assert _bar_shown(renderer)
        # the scale spans the screens of the tube that has one, not the
        # readings of the screen channel of the triode
        low, high = SCREENS_A_V[0], SCREENS_A_V[-1]
        assert set(_colors(_curves(renderer, TUBE_A))) == {
            _map_color(renderer, screen, low, high)
            for screen in SCREENS_A_V}

    def test_in_the_family_mode_it_has_a_colour_of_its_own(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, _pentode(0, SCREENS_SCAN_V) + _pentode(TUBE_A),
              families=True)
        scan_shades = set(_colors(_curves(renderer, 0)))
        assert len(scan_shades) == len(SCREENS_SCAN_V)
        taken = set(level_shades(COLOR_A, len(SCREENS_A_V)))
        assert not scan_shades & taken
        base = _sample(renderer, 0).opts["pen"].color().name()
        assert base != COLOR_A
        assert scan_shades == set(level_shades(base, len(SCREENS_SCAN_V)))

    def test_the_markers_follow_the_order_of_the_legend(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, _pentode(0) + _pentode(TUBE_A), markers=True)
        assert {item.opts["symbol"] for item in _curves(renderer, 0)} == {
            SERIES_MARKERS[0]}
        assert {item.opts["symbol"]
                for item in _curves(renderer, TUBE_A)} == {SERIES_MARKERS[1]}

    def test_a_scan_alone_is_drawn_as_it_was(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, _pentode(0), families=True)
        # a family of its own colour for every screen, named in the legend
        assert len(_legend_names(renderer)) == len(SCREENS_A_V)
        assert len(set(_colors(_curves(renderer, 0)))) == len(SCREENS_A_V)


# ── the current axis ──────────────────────────────────────────────────

class TestAutoIaFitsTheTubesShown:
    """A small tube left alone by the Lamps filter stayed a line at
    zero: the axis was fitted to the tubes hidden beside it."""

    def _fitted(self, shown: List[Dict], every: List[Dict]) -> float:
        from app.plotting.renderer import ia_axis_for

        host = half_window(plot_mgr=MagicMock(points=every))
        host.plot_mgr.points_in_sight.return_value = shown
        host.ia_max_input = MagicMock()
        host._auto_ia_axis()
        (value,), _kwargs = host.ia_max_input.setValue.call_args
        assert value == ia_axis_for(max(p["ia"] for p in (shown or every)))
        return value

    def test_the_axis_is_that_of_the_tubes_left_on_the_plot(self) -> None:
        small = _triode(TUBE_B, gain=0.05)
        large = _pentode(TUBE_A)
        assert max(p["ia"] for p in small) < max(p["ia"] for p in large) / 4
        assert self._fitted(small, large + small) < self._fitted(
            large + small, large + small)

    def test_nothing_shown_falls_back_to_all_the_points(self) -> None:
        self._fitted([], _pentode(TUBE_A))

    def test_the_points_shown_are_those_the_filter_leaves(self) -> None:
        manager = plot_manager(points=_pentode(TUBE_A) + _triode(TUBE_B))
        assert manager.shown_points() == manager.points
        manager._get_display_points = lambda: manager.points[:3]
        assert manager.shown_points() == manager.points[:3]


# ── the legend of the Transfer and Curves plots ───────────────────────

class TestTheLegendOfTheOtherPlots:
    """There a tube is told by its line style already; the legend
    showed every tube in one colour of the levels and named every
    screen level once per tube."""

    def _lines(self, plot: pg.PlotWidget) -> List[Tuple[str, object]]:
        """``(text, plot item)`` of the legend lines, top to bottom."""
        return [(_plain(label.text), sample.item)
                for sample, label in plot.getPlotItem().legend.items]

    def test_one_series_names_its_levels_on_every_drawing(
            self, renderer: PlotRenderer) -> None:
        """The family mode of a series shown alone: a colour of the
        palette per screen level, an entry of the legend per level."""
        for _turn in range(2):
            renderer.render_curves(_pentode(0), y_param="Ia", x_param="Ua")
            assert len(self._lines(renderer.curves_plot)) == len(SCREENS_A_V)

    def test_the_scan_is_named_in_the_language_of_the_window(
            self, renderer: PlotRenderer) -> None:
        renderer.render_curves(_pentode(0) + _pentode(TUBE_A), y_param="Ia", x_param="Ua",
                               series=SeriesShown(labels={TUBE_A: LABELS[TUBE_A]}))
        assert _legend_lines(renderer.curves_plot)[0].startswith(
            t("plot.Current_scan"))

    @pytest.mark.parametrize("x_param, transfer", [
        ("Ug1", True), ("Ua", False)])
    def test_a_tube_is_named_as_on_the_2d_plot(
            self, renderer: PlotRenderer, x_param: str,
            transfer: bool) -> None:
        """Its type and lamp ID in bold, then the mode it was taken in."""
        plot = draw_families(renderer, _pentode(TUBE_A) + _triode(TUBE_B), SeriesShown(
            labels=LABELS, tubes=TUBES, modes=MODES, following={TUBE_B}), transfer=transfer, along=x_param)
        raw = [label.text for _sample, label in plot.getPlotItem().legend.items]
        for sid in (TUBE_A, TUBE_B):
            word = t(LEGEND_MODE_KEYS[MODES[sid]])
            assert any(text.startswith(f"<b>{TUBES[sid]}</b> {SEP} {word}")
                       for text in raw), raw

    def test_two_runs_of_one_lamp_are_told_by_their_names(
            self, renderer: PlotRenderer) -> None:
        renderer.render_transfer(_triode(TUBE_A) + _triode(TUBE_B, gain=0.9),
                                 SeriesShown(labels=RUNS, tubes={TUBE_A: ONE_LAMP, TUBE_B: ONE_LAMP},
                                             modes={TUBE_A: TOPOLOGY_TRIODE, TUBE_B: TOPOLOGY_TRIODE},
                                             following={TUBE_A, TUBE_B}))
        word = t(LEGEND_MODE_KEYS[TOPOLOGY_TRIODE])
        assert _legend_lines(renderer.transfer_plot) == [
            f"{ONE_LAMP} {SEP} {word} {SEP} {RUNS[sid]}"
            for sid in (TUBE_A, TUBE_B)]


# ── the legend as it reads ────────────────────────────────────────────

LOCALES_DIR = Path(__file__).resolve().parents[1] / "locales"
MODES = {TUBE_A: TOPOLOGY_PENTODE, TUBE_B: TOPOLOGY_TRIODE_CONNECTED}
STOCK_SAMPLE_WIDTH_PX = 20
SEP = chr(0xB7)        # the dot between the parts of a legend line


def _painted(sample: TubeSample) -> QImage:
    image = QImage(LEGEND_SAMPLE_WIDTH_PX, LEGEND_SAMPLE_HEIGHT_PX,
                   QImage.Format.Format_ARGB32)
    image.fill(QColor("white"))
    painter = QPainter(image)
    sample.paint(painter)
    painter.end()
    return image


def _near(first: QColor, second: QColor, slack: int = 48) -> bool:
    return all(abs(a - b) <= slack for a, b in (
        (first.red(), second.red()), (first.green(), second.green()),
        (first.blue(), second.blue())))


class TestTheLegendBox:
    """The stock legend has a sample twenty pixels wide — a dash
    pattern does not show in it — and no background: the curves ran
    through its text."""

    def test_it_is_filled_and_framed(self, renderer: PlotRenderer) -> None:
        _draw(renderer, _pentode(TUBE_A) + _pentode(TUBE_B))
        legend = renderer.plot.getPlotItem().legend
        fill = legend.brush().color()
        assert (fill.red(), fill.green(), fill.blue(), fill.alpha()) == (
            LEGEND_FILL)
        assert legend.pen().color().name() == LEGEND_FRAME_COLOR
        assert legend.sampleType is TubeSample

    def test_a_legend_made_before_gets_the_same_look(
            self, renderer: PlotRenderer) -> None:
        plot_item = renderer.plot.getPlotItem()
        plain = plot_item.addLegend()
        assert plain.sampleType is not TubeSample
        assert styled_legend(plot_item) is plain
        assert plain.sampleType is TubeSample
        assert plain.pen().color().name() == LEGEND_FRAME_COLOR

    def test_a_sample_is_wide_enough_for_a_line_style(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, _pentode(TUBE_A) + _pentode(TUBE_B))
        sample = _legend_sample(renderer, TUBE_B)
        assert sample.boundingRect().width() == LEGEND_SAMPLE_WIDTH_PX
        assert LEGEND_SAMPLE_WIDTH_PX >= 2 * STOCK_SAMPLE_WIDTH_PX
        (whole,) = sample.segments()
        assert (whole[0], whole[1]) == (0.0, float(LEGEND_SAMPLE_WIDTH_PX))
        assert whole[2].style() == DASH
        assert whole[2].color().name() == COLOR_LEGEND_NEUTRAL

    def test_a_scan_alone_has_the_same_legend(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, _pentode(0), families=True)
        legend = renderer.plot.getPlotItem().legend
        assert legend.sampleType is TubeSample
        assert legend.pen().color().name() == LEGEND_FRAME_COLOR

    @pytest.mark.parametrize("y_param", ["Ia", "Gm"])
    def test_one_tube_with_several_screens_on_the_curves_plot(
            self, renderer: PlotRenderer, y_param: str) -> None:
        """Its screen levels are named in a legend of their own."""
        renderer.render_curves(_pentode(0), y_param=y_param, x_param="Ua")
        legend = renderer.curves_plot.getPlotItem().legend
        assert legend is not None
        assert legend.sampleType is TubeSample
        assert legend.pen().color().name() == LEGEND_FRAME_COLOR

    def test_tubes_without_a_screen_on_the_other_plots(
            self, renderer: PlotRenderer) -> None:
        """No screen levels to name: the legend holds the tubes alone."""
        renderer.render_transfer(_triode(TUBE_A) + _triode(TUBE_B, gain=0.9),
                                 SeriesShown(labels=LABELS, following={TUBE_A, TUBE_B}))
        legend = renderer.transfer_plot.getPlotItem().legend
        assert legend.sampleType is TubeSample
        assert legend.pen().color().name() == LEGEND_FRAME_COLOR
        assert _legend_lines(renderer.transfer_plot) == [
            LABELS[TUBE_A], LABELS[TUBE_B]]

    def test_the_other_line_plots_have_the_same_legend(
            self, renderer: PlotRenderer) -> None:
        points = _pentode(TUBE_A) + _pentode(TUBE_B)
        for transfer in (True, False):
            plot = draw_families(renderer, points, SeriesShown(labels=LABELS), transfer=transfer)
            legend = plot.getPlotItem().legend
            assert legend.sampleType is TubeSample
            assert legend.pen().color().name() == LEGEND_FRAME_COLOR


EXPORT_MARK = "#ff00ff"
SCREEN_PLOT_W, SCREEN_PLOT_H = 400, 300
KEEPS_ITS_SIZE = QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations


def _marked_in_a_row(image: QImage, color: str, slack: int = 70) -> int:
    """The most pixels near ``color`` that one row of a picture holds."""
    wanted = QColor(color)
    image = image.convertToFormat(QImage.Format.Format_RGB32)
    pixels = np.frombuffer(image.constBits(), dtype=np.uint8).reshape(
        image.height(), image.width(), 4).astype(int)
    near = ((abs(pixels[:, :, 0] - wanted.blue()) <= slack)
            & (abs(pixels[:, :, 1] - wanted.green()) <= slack)
            & (abs(pixels[:, :, 2] - wanted.red()) <= slack))
    return int(near.sum(axis=1).max())


class TestTheLegendOfAnExportedPlot:
    """An export draws the plot several times larger than the screen
    does. The legend alone kept its screen size: a few points high on
    the page of a report."""

    @pytest.fixture
    def plot(self, qapp: QApplication):
        widget = pg.PlotWidget()
        widget.resize(SCREEN_PLOT_W, SCREEN_PLOT_H)
        legend = styled_legend(widget.plotItem)
        legend.addItem(
            widget.plot([], [], pen=pg.mkPen(EXPORT_MARK, width=3)), "a tube")
        widget.plot([0.0, 1.0], [0.0, 1.0])
        widget.show()
        qapp.processEvents()
        yield widget
        widget.close()

    def test_the_legend_grows_with_the_plot(self, plot) -> None:
        on_screen = _marked_in_a_row(plot.grab().toImage(), EXPORT_MARK)
        assert on_screen == pytest.approx(LEGEND_SAMPLE_WIDTH_PX, abs=3)
        picture = render_plot_pixmap(plot).toImage()
        # the picture is taken with the plot laid out at the size of a
        # report picture, and drawn larger than that
        grown = picture.width() / PRINT_PLOT_SIZE[0]
        assert grown > 1.5
        assert _marked_in_a_row(picture, EXPORT_MARK) == pytest.approx(
            LEGEND_SAMPLE_WIDTH_PX * grown, rel=0.08)

    def test_on_the_screen_it_keeps_its_size_afterwards(self, plot) -> None:
        legend = plot.plotItem.legend
        assert legend.flags() & KEEPS_ITS_SIZE
        render_plot_pixmap(plot)
        assert legend.flags() & KEEPS_ITS_SIZE
        assert _marked_in_a_row(plot.grab().toImage(), EXPORT_MARK) == (
            pytest.approx(LEGEND_SAMPLE_WIDTH_PX, abs=3))

    def test_a_failed_export_gives_it_its_size_back(self, plot) -> None:
        legend = plot.plotItem.legend
        with pytest.raises(RuntimeError):
            with legend_drawn_to_scale(plot.plotItem):
                assert not legend.flags() & KEEPS_ITS_SIZE
                raise RuntimeError("the export failed")
        assert legend.flags() & KEEPS_ITS_SIZE

    def test_a_plot_without_a_legend_is_exported_as_it_was(
            self, qapp: QApplication) -> None:
        widget = pg.PlotWidget()
        assert widget.plotItem.legend is None
        with legend_drawn_to_scale(widget.plotItem):
            pass
        assert widget.plotItem.legend is None


class TestTheMarkerOfASample:
    """A sample holds no points, and an item without points hands
    nothing of its marker over: shape, size and colours are the stock
    ones until they are set."""

    SHAPE, SIZE, COLOR = "t", 11, "#123456"

    @pytest.fixture
    def item(self, qapp: QApplication):
        widget = pg.PlotWidget()
        yield widget.plot([], [], symbol=self.SHAPE, symbolSize=self.SIZE,
                          symbolBrush=self.COLOR)
        widget.close()

    def test_an_item_without_points_keeps_the_stock_marker(
            self, item) -> None:
        stock = item.scatter.opts
        assert stock["symbol"] != self.SHAPE
        assert stock["size"] != self.SIZE
        assert pg.mkBrush(stock["brush"]).color().name() != self.COLOR

    def test_the_sample_is_given_the_marker_of_its_tube(
            self, item) -> None:
        mark_sample(item, self.SHAPE, self.SIZE, self.COLOR)
        marker = item.scatter.opts
        assert marker["symbol"] == self.SHAPE
        assert marker["size"] == self.SIZE
        assert pg.mkBrush(marker["brush"]).color().name() == self.COLOR
        assert pg.mkPen(marker["pen"]).color().name() == self.COLOR


class TestTheSampleOfALegendLine:

    def test_in_the_family_mode_it_shows_the_shades_of_the_levels(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, _pentode(TUBE_A) + _pentode(TUBE_B), families=True)
        sample = _legend_sample(renderer, TUBE_A)
        shades = level_shades(COLOR_A, len(SCREENS_A_V))
        parts = sample.segments()
        assert [pen.color().name() for _a, _b, pen in parts] == shades
        # the parts lie end to end over the whole sample
        assert parts[0][0] == 0.0
        assert parts[-1][1] == float(LEGEND_SAMPLE_WIDTH_PX)
        assert all(parts[i][1] == parts[i + 1][0]
                   for i in range(len(parts) - 1))
        image = _painted(sample)
        for start, end, pen in parts:
            # a quarter into the part: the marker stands mid-sample
            dot = image.pixelColor(int(start + (end - start) / 4),
                                   LEGEND_SAMPLE_HEIGHT_PX // 2)
            assert _near(dot, pen.color()), (dot.name(), pen.color().name())

    def test_in_the_colour_mode_it_is_one_line(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, _pentode(TUBE_A) + _pentode(TUBE_B))
        assert _sample(renderer, TUBE_A).legend_shades is None
        assert len(_legend_sample(renderer, TUBE_A).segments()) == 1

    def test_a_tube_without_a_screen_has_no_shades(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, _pentode(TUBE_A) + _triode(TUBE_B),
              families=True, track={TUBE_B})
        assert _sample(renderer, TUBE_B).legend_shades is None

    def test_the_marker_stands_in_the_middle_of_it(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, _pentode(TUBE_A) + _triode(TUBE_B),
              track={TUBE_B}, markers=True)
        image = _painted(_legend_sample(renderer, TUBE_B))
        blank = QColor("white")
        mid_x, mid_y = (LEGEND_SAMPLE_WIDTH_PX // 2,
                        LEGEND_SAMPLE_HEIGHT_PX // 2)
        # above the line: paint there is the marker, not the line
        above = mid_y - SERIES_MARKER_SIZE // 2
        assert _near(image.pixelColor(mid_x, above), QColor(COLOR_B))
        assert image.pixelColor(mid_x // 4, above) == blank
        # ... and the line runs on to both ends of the sample
        for x in (2, LEGEND_SAMPLE_WIDTH_PX - 3):
            assert image.pixelColor(x, mid_y) != blank

    def test_the_scan_shows_its_shades_too(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, _pentode(0, SCREENS_SCAN_V) + _pentode(TUBE_A),
              families=True)
        assert len(_sample(renderer, 0).legend_shades) == len(SCREENS_SCAN_V)


class TestTheTextOfALegendLine:

    def test_the_modes_have_a_word_each(self) -> None:
        assert set(LEGEND_MODE_KEYS) == set(UG2_MODES)
        for path in sorted(LOCALES_DIR.glob("*.json")):
            plot = json.loads(path.read_text(encoding="utf-8"))["plot"]
            words = [plot[key.split(".")[1]]
                     for key in LEGEND_MODE_KEYS.values()]
            assert all(words) and len(set(words)) == len(words), path.name
            assert "%{levels}" in plot["Legend_screen_levels"], path.name

    def test_the_name_is_bold_and_taken_literally(self) -> None:
        assert legend_text("A & B <x>") == "<b>A &amp; B &lt;x&gt;</b>"

    @pytest.mark.parametrize("mode", sorted(UG2_MODES))
    def test_the_mode_follows_the_name(self, mode: str) -> None:
        word = t(LEGEND_MODE_KEYS[mode])
        assert legend_text("L1", mode) == f"<b>L1</b> {SEP} {word}"

    def test_a_name_that_says_the_mode_is_not_followed_by_it(self) -> None:
        word = t(LEGEND_MODE_KEYS[TOPOLOGY_TRIODE])
        named = f"T1 {word.upper()}"
        assert legend_text(named, TOPOLOGY_TRIODE) == f"<b>{named}</b>"

    def test_an_unknown_mode_adds_nothing(self) -> None:
        assert legend_text("L1", "") == legend_text("L1") == "<b>L1</b>"

    def test_the_screens_come_last(self) -> None:
        levels = t("plot.Legend_screen_levels", levels="150 / 200")
        word = t(LEGEND_MODE_KEYS[TOPOLOGY_PENTODE])
        assert legend_text("L1", TOPOLOGY_PENTODE, [150.2, 199.6]) == (
            f"<b>L1</b> {SEP} {word} {SEP} {levels}")

    def test_the_tube_stands_where_the_name_stood(self) -> None:
        """The name of a measurement is free text: a run saved without
        one is called alike for every tube."""
        word = t(LEGEND_MODE_KEYS[TOPOLOGY_PENTODE])
        assert legend_text("scan", TOPOLOGY_PENTODE, tube=ONE_LAMP) == (
            f"<b>{ONE_LAMP}</b> {SEP} {word}")

    def test_the_tube_is_taken_literally(self) -> None:
        assert legend_text("n", tube="A<1> & B") == (
            "<b>A&lt;1&gt; &amp; B</b>")

    def test_a_name_that_says_the_mode_does_not_hide_it_from_the_tube(
            self) -> None:
        word = t(LEGEND_MODE_KEYS[TOPOLOGY_PENTODE])
        assert legend_text(f"E1 {word}", TOPOLOGY_PENTODE,
                           tube=ONE_LAMP) == (
            f"<b>{ONE_LAMP}</b> {SEP} {word}")

    def test_the_mark_of_a_twin_stands_between_mode_and_screens(
            self) -> None:
        word = t(LEGEND_MODE_KEYS[TOPOLOGY_PENTODE])
        levels = t("plot.Legend_screen_levels", levels="150")
        assert legend_text("n", TOPOLOGY_PENTODE, [150.0], tube=ONE_LAMP,
                           mark="hot & cold") == (
            f"<b>{ONE_LAMP}</b> {SEP} {word} {SEP} hot &amp; cold "
            f"{SEP} {levels}")

    def test_the_plot_names_each_tube_with_its_mode(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, _pentode(TUBE_A) + _triode(TUBE_B),
              track={TUBE_B}, modes=MODES)
        assert _legend_names(renderer) == [
            f"{LABELS[sid]} {SEP} {t(LEGEND_MODE_KEYS[MODES[sid]])}"
            for sid in (TUBE_A, TUBE_B)]

    def test_the_plot_names_a_tube_by_its_type_and_lamp(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, _pentode(TUBE_A) + _triode(TUBE_B),
              track={TUBE_B}, modes=MODES, tubes=TUBES)
        assert _legend_names(renderer) == [
            f"{TUBES[sid]} {SEP} {t(LEGEND_MODE_KEYS[MODES[sid]])}"
            for sid in (TUBE_A, TUBE_B)]

    def test_two_runs_of_one_lamp_are_told_by_their_names(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, _pentode(TUBE_A) + _pentode(TUBE_B, gain=0.9),
              labels=RUNS, tubes={TUBE_A: ONE_LAMP, TUBE_B: ONE_LAMP},
              modes={TUBE_A: TOPOLOGY_PENTODE, TUBE_B: TOPOLOGY_PENTODE})
        word = t(LEGEND_MODE_KEYS[TOPOLOGY_PENTODE])
        assert _legend_names(renderer) == [
            f"{ONE_LAMP} {SEP} {word} {SEP} {RUNS[sid]}"
            for sid in (TUBE_A, TUBE_B)]

    def test_the_scan_goes_by_its_own_name_beside_a_named_tube(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, _triode(0) + _pentode(TUBE_A), track={0},
              modes={0: TOPOLOGY_TRIODE, TUBE_A: TOPOLOGY_PENTODE},
              tubes={TUBE_A: TUBES[TUBE_A]})
        assert _legend_names(renderer) == [
            f"{t('plot.Current_scan')} {SEP} "
            f"{t(LEGEND_MODE_KEYS[TOPOLOGY_TRIODE])}",
            f"{TUBES[TUBE_A]} {SEP} {t(LEGEND_MODE_KEYS[TOPOLOGY_PENTODE])}"]

    def test_the_next_drawing_forgets_the_tubes_of_the_last(
            self, renderer: PlotRenderer) -> None:
        points = _pentode(TUBE_A) + _pentode(TUBE_B)
        _draw(renderer, points, tubes=TUBES)
        _draw(renderer, points)
        assert _legend_names(renderer) == [LABELS[TUBE_A], LABELS[TUBE_B]]

    def test_the_colour_mode_leaves_the_screens_to_the_scale(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, _pentode(TUBE_A) + _pentode(TUBE_B))
        assert _legend_names(renderer) == [LABELS[TUBE_A], LABELS[TUBE_B]]

    def test_the_scan_is_named_with_its_mode(
            self, renderer: PlotRenderer) -> None:
        _draw(renderer, _triode(0) + _pentode(TUBE_A), track={0},
              modes={0: TOPOLOGY_TRIODE, TUBE_A: TOPOLOGY_PENTODE})
        scan = t("plot.Current_scan")
        word = t(LEGEND_MODE_KEYS[TOPOLOGY_TRIODE])
        assert _legend_names(renderer)[0] == f"{scan} {SEP} {word}"


class TestWhatNamesATube:

    def test_its_type_and_the_id_of_the_lamp(self) -> None:
        assert tube_caption("EL84", "E1") == "EL84 E1"

    def test_the_one_of_them_that_is_known(self) -> None:
        assert tube_caption("EL84", "") == "EL84"
        assert tube_caption("", "E1") == "E1"

    def test_nothing_when_neither_is(self) -> None:
        assert tube_caption("", "") == tube_caption("  ", " ") == ""

    def test_blanks_around_them_are_dropped(self) -> None:
        assert tube_caption(" EL84 ", " E1 ") == "EL84 E1"


class TestTwinSeries:
    """Two runs of one lamp in one mode read alike in a legend."""

    P, TC = TOPOLOGY_PENTODE, TOPOLOGY_TRIODE_CONNECTED

    def test_series_told_by_tube_or_mode_have_no_mark(self) -> None:
        tubes = {1: "EL84 E1", 2: "EL84 E2", 3: "EL84 E1"}
        modes = {1: self.P, 2: self.P, 3: self.TC}
        assert twin_marks(tubes, modes, {1: "a", 2: "b", 3: "c"}) == {}

    def test_twins_are_told_by_the_names_of_their_measurements(self) -> None:
        tubes = {1: "EL84 E1", 2: "EL84 E2", 4: "EL84 E1"}
        modes = {1: self.P, 2: self.P, 4: self.P}
        assert twin_marks(tubes, modes, {1: "cold", 2: "x", 4: "hot"}) == {
            1: "cold", 4: "hot"}

    def test_names_that_repeat_are_numbered_in_the_order_of_series(
            self) -> None:
        # handed over out of order: the numbers follow the series
        tubes = {3: "EL84 E1", 1: "EL84 E1", 2: "EL84 E1"}
        modes = {1: self.P, 2: self.P, 3: self.P}
        names = {1: "scan", 2: "scan", 3: "scan"}
        assert twin_marks(tubes, modes, names) == {
            1: "scan", 2: "scan (2)", 3: "scan (3)"}

    def test_twins_without_names_are_numbered_too(self) -> None:
        tubes = {1: "EL84 E1", 2: "EL84 E1"}
        assert twin_marks(tubes, {1: self.P, 2: self.P}, {}) == {
            1: "", 2: "(2)"}

    def test_series_without_a_tube_are_no_twins(self) -> None:
        assert twin_marks({1: "", 2: ""}, {1: self.P, 2: self.P},
                          {1: "a", 2: "b"}) == {}

    def test_twins_of_an_unknown_mode(self) -> None:
        assert twin_marks({1: "EL84 E1", 2: "EL84 E1"}, {},
                          {1: "a", 2: "b"}) == {1: "a", 2: "b"}


class TestTheCaptionsOfARender:

    P = TOPOLOGY_PENTODE

    def test_each_series_is_said_by_what_is_known_of_it(self) -> None:
        captions = series_captions(
            {1: self.P, 2: self.P, 3: self.P},
            {1: ONE_LAMP, 2: ONE_LAMP},
            {1: "cold", 2: "hot", 3: "L3"})
        word = t(LEGEND_MODE_KEYS[self.P])
        levels = t("plot.Legend_screen_levels", levels="150")
        assert captions.text(1, "cold") == (
            f"<b>{ONE_LAMP}</b> {SEP} {word} {SEP} cold")
        assert captions.text(2, "hot", [150.0]) == (
            f"<b>{ONE_LAMP}</b> {SEP} {word} {SEP} hot {SEP} {levels}")
        # a series that carries no tube goes by its label
        assert captions.text(3, "L3") == f"<b>L3</b> {SEP} {word}"

    def test_nothing_known_leaves_the_name(self) -> None:
        assert series_captions(None, None, None).text(7, "L") == "<b>L</b>"


def _stored(sid: int, lamp_id: str, tube_type: str = TUBE_TYPE) -> List[Dict]:
    """A series shown from a stored measurement: its points carry the
    type of the tube and the ID of the lamp."""
    return [dict(point, lamp_type=tube_type, lamp_id=lamp_id)
            for point in _pentode(sid)]


class TestThePlotManagerNamesTheTubes:

    def _manager(self) -> PlotManager:
        return plot_manager(
            points=(_pentode(0) + _stored(TUBE_A, LAMP_IDS[TUBE_A])
                    + _stored(TUBE_B, "") + _pentode(MODEL_SID)
                    + _pentode(UNKNOWN_SID)),
            series_models={MODEL_SID: object()}, series_model_parents={MODEL_SID: TUBE_A},
            scan_tube_type=TUBE_TYPE)

    def test_the_series_that_carry_a_tube_are_named_by_it(self) -> None:
        """The scan (of the type it was started on), the model (of the
        type of its series) and the series of unknown origin are not:
        they go by their labels."""
        manager = self._manager()
        assert manager.series_tube_type(0) == TUBE_TYPE
        assert manager.series_tube_type(MODEL_SID) == TUBE_TYPE
        assert manager.series.tubes_in_a_legend(manager.points) == {
            TUBE_A: TUBES[TUBE_A], TUBE_B: TUBE_TYPE}

    def test_only_the_series_among_the_points_drawn(self) -> None:
        manager = self._manager()
        drawn = [p for p in manager.points if p["series_id"] == TUBE_A]
        assert manager.series.tubes_in_a_legend(drawn) == {TUBE_A: TUBES[TUBE_A]}

    def _filled(self, window) -> Tuple[PlotManager, Dict, Dict]:
        manager = window.plot_mgr
        manager.points = (_stored(TUBE_A, LAMP_IDS[TUBE_A])
                          + _stored(TUBE_B, LAMP_IDS[TUBE_B]))
        manager.series_labels = dict(LABELS)
        # the screen of the second series followed its anode
        manager.series_ug2_track = {TUBE_B: True}
        return manager, dict(MODES), dict(TUBES)

    @pytest.mark.parametrize("method", ["_render_2d", "_render_transfer", "_render_curves"])
    def test_each_line_plot_is_given_modes_and_tubes(self, window, method: str) -> None:
        manager, modes, tubes = self._filled(window)
        drawn = Drawings(manager.renderer)
        getattr(manager, method)(manager.points)
        (series,) = drawn.series()
        assert (series.modes, series.tubes) == (modes, tubes)
        # ... of the series drawn, not of all there are
        getattr(manager, method)([p for p in manager.points if p["series_id"] == TUBE_B])
        (series,) = drawn.series()
        assert (series.modes, series.tubes) == ({TUBE_B: modes[TUBE_B]}, {TUBE_B: tubes[TUBE_B]})


# ── a model beside the tubes ──────────────────────────────────────────

class TestAModelBesideTheTubes:

    def test_it_is_dashed_and_takes_no_line_from_the_tubes(
            self, renderer: PlotRenderer) -> None:
        model = MagicMock()
        model.ia.side_effect = lambda ua, ug1, ug2: 10.0 + ua / 100.0
        # the model stands BETWEEN the two tubes in the order of series:
        # counted as a tube, it would push the second one to the third
        # line style
        first, model_sid, second = TUBE_A, TUBE_B, MODEL_SID
        assert first < model_sid < second
        points = _pentode(first) + _pentode(model_sid) + _pentode(second)
        _draw(renderer, points, models={model_sid: model},
              colors={first: COLOR_A, model_sid: SERIES_PALETTE[2],
                      second: COLOR_B},
              labels={first: "A", model_sid: "Koren", second: "B"})
        assert _styles(_curves(renderer, model_sid)) == {DASH}
        assert {item.opts["symbol"]
                for item in _curves(renderer, model_sid)} == {None}
        assert _styles(_curves(renderer, first)) == {SOLID}
        assert _styles(_curves(renderer, second)) == {DASH}
