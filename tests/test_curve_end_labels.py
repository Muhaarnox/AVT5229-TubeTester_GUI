"""The labels at the ends of the curves do not sit on one another.

Tubes of one type lay their curves side by side, and a label per curve,
each put at the end of its curve, piled into a heap nobody could read.
A label now reads the grid voltage alone, is written in a colour dark
enough to read, and is given a place no other label holds — or is not
shown when there is none.
"""

from __future__ import annotations

import math
import random
from typing import List

import numpy as np
import pyqtgraph as pg
import pytest

from PySide6.QtCore import QPointF, QRectF
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from app.plotting import curve_labels
from app.plotting.curve_labels import CurveLabels, LabelAsk
from app.plotting.line_names import NameAlongALine, NameOfAPower
from lm19.label_formats import MINUS_SIGN, curve_end_label
from lm19.plot_style import (
    LABEL_INK_MAX_LIGHTNESS,
    LABEL_INK_SHADE_SHARE,
    label_ink,
)

# ── module local constants ──
SEP = chr(0xB7)
VIEW_W, VIEW_H = 600, 400
SPAN = 100.0
MIDDLE = (50.0, 50.0)
INK = "#202020"
PLACES_ROUND_AN_END = 9
PIXEL = 1.5            # what a place may be off by after the mappings
SETTLE_MS = 120        # longer than the pause the layout waits for


@pytest.fixture
def plot(qapp: QApplication):
    widget = pg.PlotWidget()
    widget.resize(VIEW_W, VIEW_H)
    widget.setXRange(0.0, SPAN, padding=0)
    widget.setYRange(0.0, SPAN, padding=0)
    widget.show()
    qapp.processEvents()
    yield widget
    widget.close()


def _view(plot: pg.PlotWidget) -> pg.ViewBox:
    return plot.getPlotItem().getViewBox()


def _spot(plot: pg.PlotWidget, label: pg.TextItem) -> QPointF:
    """Where the end of the curve of a label is, in pixels."""
    return _view(plot).mapViewToScene(QPointF(*label.curve_end))


def _box(plot: pg.PlotWidget, label: pg.TextItem) -> QRectF:
    """The room a label holds, in pixels: its text without the margin
    two labels may share."""
    at = _view(plot).mapViewToScene(label.pos())
    size = label.boundingRect()
    height = size.height() - 2 * curve_labels._SHARED_MARGIN_PX
    return QRectF(at.x(), at.y() - height / 2.0, size.width(), height)


def _right_of_its_end(plot: pg.PlotWidget, label: pg.TextItem) -> bool:
    spot, box = _spot(plot, label), _box(plot, label)
    return (abs(box.left() - (spot.x() + curve_labels._GAP_PX)) <= PIXEL
            and abs(box.center().y() - spot.y()) <= PIXEL)


def _apart(plot: pg.PlotWidget, labels: List[pg.TextItem]) -> bool:
    boxes = [_box(plot, label).adjusted(PIXEL, PIXEL, -PIXEL, -PIXEL)
             for label in labels]
    return not any(first.intersects(second)
                   for index, first in enumerate(boxes)
                   for second in boxes[index + 1:])


# ── what a label reads ────────────────────────────────────────────────

class TestTheTextOfACurveLabel:

    def test_the_minus_is_a_minus_sign(self) -> None:
        assert MINUS_SIGN == chr(0x2212)
        assert curve_end_label(-4.0) == MINUS_SIGN + "4"

    def test_a_whole_voltage_has_no_fraction_and_a_half_keeps_it(
            self) -> None:
        assert curve_end_label(-12.0) == MINUS_SIGN + "12"
        assert curve_end_label(-2.5) == MINUS_SIGN + "2.5"
        assert curve_end_label(1.5) == "1.5"

    def test_the_noise_of_a_level_is_not_shown(self) -> None:
        assert curve_end_label(-4.02) == curve_end_label(-3.98) == (
            MINUS_SIGN + "4")

    def test_zero_has_no_sign(self) -> None:
        assert curve_end_label(0.0) == curve_end_label(-0.04) == "0"

    def test_the_level_follows_where_the_curve_names_it(self) -> None:
        assert curve_end_label(-2.0, 249.7) == (
            f"{MINUS_SIGN}2 {SEP} 250 V")


class TestTheInkOfALabel:

    DARK, PALE = "#1f77b4", "#fde725"

    def _lightness(self, color: str) -> float:
        channels = [int(color[i:i + 2], 16) for i in (1, 3, 5)]
        return (max(channels) + min(channels)) / 510.0

    def test_a_colour_dark_enough_is_kept(self) -> None:
        assert self._lightness(self.DARK) < LABEL_INK_MAX_LIGHTNESS
        assert label_ink(self.DARK) == self.DARK

    def test_a_pale_colour_is_darkened(self) -> None:
        assert self._lightness(self.PALE) > LABEL_INK_MAX_LIGHTNESS
        ink = label_ink(self.PALE)
        wanted = "#" + "".join(
            f"{round(int(self.PALE[i:i + 2], 16) * (1 - LABEL_INK_SHADE_SHARE)):02x}"
            for i in (1, 3, 5))
        assert ink == wanted != self.PALE
        assert self._lightness(ink) < self._lightness(self.PALE)

    def test_the_two_colours_next_to_the_border(self) -> None:
        # red 255 with the green and blue that put the lightness just
        # under the border and just over it
        low = int(LABEL_INK_MAX_LIGHTNESS * 510.0) - 255
        under, over = (f"#ff{level:02x}{level:02x}"
                       for level in (low, low + 1))
        assert self._lightness(under) <= LABEL_INK_MAX_LIGHTNESS < (
            self._lightness(over))
        assert label_ink(under) == under
        assert label_ink(over) != over


# ── the places ────────────────────────────────────────────────────────

class TestThePlaceOfALabel:

    def test_a_label_alone_stands_right_of_the_end_of_its_curve(
            self, plot: pg.PlotWidget) -> None:
        labels = CurveLabels(plot)
        label = labels.add(*MIDDLE, "a", INK)
        labels.lay_out()
        assert _right_of_its_end(plot, label)
        assert labels.shown() == [label]

    def test_before_the_layout_it_stands_at_the_end_itself(
            self, plot: pg.PlotWidget) -> None:
        label = CurveLabels(plot).add(*MIDDLE, "a", INK)
        assert (label.pos().x(), label.pos().y()) == MIDDLE
        # the places are reckoned from the left middle of the text
        assert (label.anchor.x(), label.anchor.y()) == (0.0, 0.5)

    def test_two_labels_at_one_end_do_not_share_a_place(
            self, plot: pg.PlotWidget) -> None:
        labels = CurveLabels(plot)
        pair = [labels.add(*MIDDLE, "aa", INK),
                labels.add(*MIDDLE, "bb", INK)]
        assert not _apart(plot, pair)
        labels.lay_out()
        assert _apart(plot, pair)
        assert labels.shown() == pair
        # the first keeps the best place, the second stands right above
        # it: a line of text higher, the margins of the two shared
        first, second = (_box(plot, label) for label in pair)
        assert _right_of_its_end(plot, pair[0])
        assert second.center().y() == pytest.approx(
            first.center().y() - first.height(), abs=PIXEL)
        assert second.left() == pytest.approx(first.left(), abs=PIXEL)

    def test_the_third_stands_below_and_the_fourth_in_a_second_column(
            self, plot: pg.PlotWidget) -> None:
        labels = CurveLabels(plot)
        four = [labels.add(*MIDDLE, text, INK) for text in ("aa", "bb", "cc", "dd")]
        labels.lay_out()
        first, _second, third, fourth = (_box(plot, lb) for lb in four)
        assert third.center().y() == pytest.approx(
            first.center().y() + first.height(), abs=PIXEL)
        assert fourth.center().y() == pytest.approx(
            first.center().y(), abs=PIXEL)
        assert fourth.left() >= first.right()

    def test_two_labels_at_the_edge_stand_left_above_and_below(
            self, plot: pg.PlotWidget) -> None:
        labels = CurveLabels(plot)
        pair = [labels.add(SPAN, MIDDLE[1], "aa", INK),
                labels.add(SPAN, MIDDLE[1], "bb", INK)]
        labels.lay_out()
        assert labels.shown() == pair
        spot = _spot(plot, pair[0])
        above, below = (_box(plot, label) for label in pair)
        assert above.right() <= spot.x() + PIXEL
        assert below.right() <= spot.x() + PIXEL
        assert above.center().y() < spot.y() < below.center().y()

    def test_a_view_that_fits_itself_is_measured_as_fitted(
            self, plot: pg.PlotWidget) -> None:
        """New curves far from the old range: the view fits itself to
        them when it is painted, the labels are laid out before."""
        plot.enableAutoRange()
        plot.plot([10 * SPAN, 30 * SPAN], [10 * SPAN, 30 * SPAN])
        labels = CurveLabels(plot)
        label = labels.add(20 * SPAN, 20 * SPAN, "a", INK)
        labels.lay_out()
        assert labels.shown() == [label]
        assert _right_of_its_end(plot, label)

    def test_a_closed_plot_is_not_laid_out(
            self, qapp: QApplication) -> None:
        """A layout that waited its turn may come after the window is
        gone, and its labels with it: nothing is touched then."""
        widget = pg.PlotWidget()
        widget.show()
        qapp.processEvents()
        labels = CurveLabels(widget)
        labels.add(*MIDDLE, "a", INK)
        widget.close()
        # vacuity-ok: the labels went with the plot, there is nothing left
        # to look at; a layout that touched them would raise
        labels.lay_out()

    def test_the_higher_rank_chooses_first(
            self, plot: pg.PlotWidget) -> None:
        labels = CurveLabels(plot)
        low = labels.add(*MIDDLE, "low", INK, rank=1.0)
        high = labels.add(*MIDDLE, "high", INK, rank=2.0)
        labels.lay_out()
        assert _right_of_its_end(plot, high)
        assert not _right_of_its_end(plot, low)

    def test_the_rank_is_the_height_of_the_end_unless_given(
            self, plot: pg.PlotWidget) -> None:
        labels = CurveLabels(plot)
        assert labels.add(10.0, 30.0, "a", INK).layout_rank == 30.0
        assert labels.add(10.0, 30.0, "a", INK, rank=7.0).layout_rank == 7.0

    def test_a_label_without_a_free_place_is_not_shown(
            self, plot: pg.PlotWidget) -> None:
        labels = CurveLabels(plot)
        crowd = [labels.add(*MIDDLE, str(turn), INK)
                 for turn in range(PLACES_ROUND_AN_END)]
        crowd += [labels.add(*MIDDLE, text, INK) for text in "xyz"]
        labels.lay_out()
        shown = labels.shown()
        assert shown == crowd[:PLACES_ROUND_AN_END]
        assert _apart(plot, shown)
        assert all(label.opacity() == 0.0
                   for label in crowd[PLACES_ROUND_AN_END:])

    def test_a_label_hidden_by_a_filter_takes_no_place(
            self, plot: pg.PlotWidget) -> None:
        labels = CurveLabels(plot)
        first = labels.add(*MIDDLE, "aa", INK)
        second = labels.add(*MIDDLE, "bb", INK)
        first.setVisible(False)
        labels.lay_out()
        assert _right_of_its_end(plot, second)
        assert labels.shown() == [second]

    @pytest.mark.parametrize("on_a_line", [False, True], ids=["of a hyperbola", "of a line"])
    def test_a_label_keeps_off_the_names_of_the_lines(self, plot: pg.PlotWidget, on_a_line: bool) -> None:
        """The name of a limit lay on "-7", and the curve seemed to have none."""
        x, y = MIDDLE
        if on_a_line:
            line = pg.InfiniteLine(pos=y, angle=0)
            line.label = name = NameAlongALine(line, "Ia_max=50mA", (0.55,))
            plot.addItem(line)
        else:
            # (it stands over its curve in the middle of the view)
            name = NameOfAPower("Pa_max=2.5W", x * y / 1000.0, highest=True)
            plot.addItem(name, ignoreBounds=True)
        labels = CurveLabels(plot)
        label = labels.add(x, y, "-7", INK)
        labels.lay_out()
        assert _right_of_its_end(plot, label)
        labels.keep_off(lambda: [name])
        labels.lay_out()
        assert labels.shown() == [label]
        assert not _box(plot, label).adjusted(PIXEL, PIXEL, -PIXEL, -PIXEL).intersects(name.sceneBoundingRect())
        labels.keep_off(lambda: [])
        labels.lay_out()
        assert _right_of_its_end(plot, label)

    def test_a_label_left_out_comes_back_when_room_appears(
            self, plot: pg.PlotWidget) -> None:
        labels = CurveLabels(plot)
        crowd = [labels.add(*MIDDLE, str(turn), INK)
                 for turn in range(PLACES_ROUND_AN_END + 1)]
        labels.lay_out()
        left_out = crowd[-1]
        assert left_out not in labels.shown()
        crowd[0].setVisible(False)
        labels.lay_out()
        assert left_out in labels.shown()
        assert left_out.opacity() == 1.0

    def test_a_place_outside_the_view_is_not_taken(
            self, plot: pg.PlotWidget) -> None:
        """A curve that ends at the right edge of the view has no room
        right of its end: the label stands left of it."""
        labels = CurveLabels(plot)
        label = labels.add(SPAN, MIDDLE[1], "edge", INK)
        labels.lay_out()
        assert labels.shown() == [label]
        box = _box(plot, label)
        assert box.right() <= _spot(plot, label).x() + PIXEL
        assert _view(plot).sceneBoundingRect().contains(box)

    @pytest.mark.parametrize("one_line", [False, True], ids=["a line each", "one line with gaps"])
    @pytest.mark.parametrize("apart", [6.0, 8.0, 10.0, 12.0])
    def test_one_set_back_from_its_end_stands_on_no_other_curve(
            self, plot: pg.PlotWidget, apart: float, one_line: bool) -> None:
        """Steep curves side by side to the edge of the view, as a triode has
        them: a line up and a little to the left of an end stands the next one,
        and in a report "-10" was written on the curve of -9 V."""
        steep = 1.5
        ends = [15.0 + apart * turn for turn in range(8)]
        curves = [(np.array([SPAN - 10.0, SPAN]), np.array([end - 10.0 * steep, end])) for end in ends]
        if one_line:
            plot.plot(*(np.concatenate([np.append(curve[axis], np.nan) for curve in curves]) for axis in (0, 1)),
                      connect="finite")
        else:
            for curve in curves:
                plot.plot(*curve)
        labels = CurveLabels(plot)
        for turn, end in enumerate(ends):
            labels.add(SPAN, end, f"{MINUS_SIGN}{turn + 1}", INK)
        labels.lay_out()
        for label in labels.shown():
            box = _box(plot, label).adjusted(PIXEL, PIXEL, -PIXEL, -PIXEL)
            for end in (end for end in ends if end != label.curve_end[1]):
                line = [_view(plot).mapViewToScene(QPointF(x, end - steep * (SPAN - x)))
                        for x in np.linspace(SPAN - 10.0, SPAN, 400)]
                assert not any(box.contains(spot) for spot in line), (label.toPlainText(), end)
        # (its own curve does not stand in the way of a label)
        assert labels.shown()

    def test_a_name_too_long_for_its_place_goes_without_the_level(self, plot: pg.PlotWidget) -> None:
        """... and has it again when there is room."""
        for beside in (50.0, 42.0):                     # (what the long one would stand on)
            plot.plot([0.0, SPAN], [beside, beside])
        labels = CurveLabels(plot)
        asks = [LabelAsk(0, "-6", 250.0, (SPAN - 6.0, 46.0), INK, naming_text="-6 at the screen of 250 V")]
        labels.label_curves(asks, lambda chosen: labels.add(*chosen.ask.end, chosen.text, chosen.ask.color,
                                                            rank=chosen.rank))
        labels.lay_out()
        (label,) = labels.shown()
        assert label.toPlainText() == "-6" and _right_of_its_end(plot, label)
        plot.setXRange(0.0, 2 * SPAN, padding=0)
        labels.lay_out()
        assert label.toPlainText() == "-6 at the screen of 250 V" and _right_of_its_end(plot, label)

    def test_an_end_outside_the_view_is_not_labelled(
            self, plot: pg.PlotWidget) -> None:
        labels = CurveLabels(plot)
        label = labels.add(5 * SPAN, MIDDLE[1], "far", INK)
        labels.lay_out()
        assert labels.shown() == []
        assert label.opacity() == 0.0

    def test_a_view_without_a_size_leaves_the_labels_alone(
            self, plot: pg.PlotWidget,
            monkeypatch: pytest.MonkeyPatch) -> None:
        labels = CurveLabels(plot)
        pair = [labels.add(*MIDDLE, "aa", INK),
                labels.add(*MIDDLE, "bb", INK)]
        monkeypatch.setattr(_view(plot), "sceneBoundingRect",
                            lambda: QRectF(0.0, 0.0, 5.0, 5.0))
        labels.lay_out()
        assert [(lb.pos().x(), lb.pos().y()) for lb in pair] == [MIDDLE] * 2
        assert labels.shown() == pair


class TestCurvesThatEndInOnePlaceShareALabel:
    """Three tubes much alike said "-1 -1 -1" at one end, a colour each."""

    COLORS = ("#c00000", "#0000c0", "#007000")
    ONE = f"{MINUS_SIGN}1"

    def _three(self, labels: CurveLabels, apart: float = 1.0, aside: float = 0.0) -> List[pg.TextItem]:
        return [labels.add(MIDDLE[0] + turn * aside, MIDDLE[1] + turn * apart, self.ONE, color)
                for turn, color in enumerate(self.COLORS)]

    @staticmethod
    def _colors(labels: CurveLabels) -> List[str]:
        return [label.color.name() for label in labels.shown()]

    def test_in_the_ink_of_the_plot_at_the_highest_of_them(self, plot: pg.PlotWidget) -> None:
        labels = CurveLabels(plot, ink="#101010")
        three = self._three(labels)
        labels.lay_out()
        assert labels.shown() == [three[2]] and self._colors(labels) == ["#101010"]
        assert _right_of_its_end(plot, three[2])

    def test_curves_of_one_colour_in_that_colour(self, plot: pg.PlotWidget) -> None:
        labels = CurveLabels(plot, ink="#101010")
        for turn in range(2):
            labels.add(MIDDLE[0], MIDDLE[1] + turn, self.ONE, self.COLORS[0])
        labels.lay_out()
        assert self._colors(labels) == [self.COLORS[0]]

    @pytest.mark.parametrize("apart, aside", [(8.0, 0.0), (0.5, 15.0)], ids=["one above another", "side by side"])
    def test_but_not_those_that_end_apart(self, plot: pg.PlotWidget, apart: float, aside: float) -> None:
        """A weak tube beside a strong one: its label says whose curve that is."""
        labels = CurveLabels(plot)
        self._three(labels, apart, aside)
        labels.lay_out()
        assert sorted(self._colors(labels)) == sorted(self.COLORS)

    def test_each_has_its_own_again_where_they_come_apart(self, plot: pg.PlotWidget) -> None:
        labels = CurveLabels(plot)
        self._three(labels)
        labels.lay_out()
        assert len(labels.shown()) == 1
        plot.setYRange(MIDDLE[1] - 5.0, MIDDLE[1] + 5.0, padding=0)
        labels.lay_out()
        assert sorted(self._colors(labels)) == sorted(self.COLORS)

    def test_another_speaks_for_them_when_its_curve_is_hidden(self, plot: pg.PlotWidget) -> None:
        labels = CurveLabels(plot)
        three = self._three(labels)
        labels.lay_out()
        three[2].setVisible(False)
        labels.lay_out()
        assert labels.shown() == [three[1]]
        three[0].setVisible(False)
        labels.lay_out()
        assert self._colors(labels) == [self.COLORS[1]]


class TestTheLayoutFollowsTheView:

    def _settled(self, plot: pg.PlotWidget,
                 qapp: QApplication) -> pg.TextItem:
        """A label laid out, with no layout left waiting: the one its
        adding asked for is over."""
        labels = CurveLabels(plot)
        label = labels.add(*MIDDLE, "a", INK)
        QTest.qWait(SETTLE_MS)
        qapp.processEvents()
        assert _right_of_its_end(plot, label)
        # kept alive with the label: the test holds no other reference
        label.owner = labels
        return label

    def test_the_places_are_found_again_when_the_range_changes(
            self, plot: pg.PlotWidget, qapp: QApplication) -> None:
        label = self._settled(plot, qapp)
        before = label.pos().x()
        plot.setXRange(0.0, 4 * SPAN, padding=0)
        qapp.processEvents()
        # the label is where it was, and that is no longer right of
        # the end by the gap: the same pixels are other volts now
        assert label.pos().x() == before
        assert not _right_of_its_end(plot, label)
        QTest.qWait(SETTLE_MS)
        qapp.processEvents()
        assert _right_of_its_end(plot, label)
        assert label.pos().x() != before

    def test_and_when_the_plot_is_resized(
            self, plot: pg.PlotWidget, qapp: QApplication) -> None:
        """A resize that leaves the range alone still moves the places
        (the same volts are other pixels): it asks for a layout on its
        own account."""
        label = self._settled(plot, qapp)
        waiting = label.owner._timer
        assert not waiting.isActive()
        view = _view(plot)
        view.sigResized.emit(view)
        assert waiting.isActive()
        QTest.qWait(SETTLE_MS)
        qapp.processEvents()
        assert not waiting.isActive()
        assert _right_of_its_end(plot, label)

    def test_a_new_label_is_laid_out_without_being_asked(
            self, plot: pg.PlotWidget, qapp: QApplication) -> None:
        labels = CurveLabels(plot)
        label = labels.add(*MIDDLE, "a", INK)
        assert not _right_of_its_end(plot, label)
        QTest.qWait(SETTLE_MS)
        qapp.processEvents()
        assert _right_of_its_end(plot, label)

    def test_a_label_does_not_move_the_view(
            self, plot: pg.PlotWidget, qapp: QApplication) -> None:
        plot.enableAutoRange()
        plot.plot([10.0, 20.0], [10.0, 20.0])
        qapp.processEvents()
        before = _view(plot).viewRange()
        CurveLabels(plot).add(9 * SPAN, 9 * SPAN, "far", INK)
        qapp.processEvents()
        assert _view(plot).viewRange() == before


class TestALabelIsTakenForItsOwnCurve:
    """The curves of -10 V (3.8 mA) and -12 V (0.8 mA) end a few pixels from
    each other, and "-12" stood above the upper of them, "-10" under the
    lower: every label had a place of its own, and told a lie."""

    @pytest.mark.parametrize("lower_first", [False, True], ids=["by height", "the lower first"])
    @pytest.mark.parametrize("apart_px", [3.0, 6.0, 10.0])
    def test_two_labels_stand_in_the_order_of_their_curves(
            self, plot: pg.PlotWidget, apart_px: float, lower_first: bool) -> None:
        volts = apart_px * SPAN / _view(plot).height()
        labels = CurveLabels(plot)
        upper = labels.add(50.0, 10.0 + volts, "-10", INK, rank=1.0)
        lower = labels.add(50.0, 10.0, "-12", INK, rank=2.0 if lower_first else 0.0)
        labels.lay_out()
        assert len(labels.shown()) == 2
        assert _box(plot, upper).center().y() < _box(plot, lower).center().y()

    def _is_told(self, plot: pg.PlotWidget, labels: CurveLabels) -> None:
        """Beside each other the labels shown stand in the order of the ends of
        their curves, and no other curve ends between a label and its own."""
        ends = [(_spot(plot, label), label.toPlainText()) for label in labels._labels]
        shown = [(label.toPlainText(), _spot(plot, label), _box(plot, label))
                 for label in labels.shown()]
        near = 2 * curve_labels._GAP_PX - PIXEL
        for index, (text, spot, box) in enumerate(shown):
            for other_text, other_spot, other in shown[index + 1:]:
                beside = box.left() < other.right() + near and other.left() < box.right() + near
                if beside and text != other_text and abs(spot.y() - other_spot.y()) > PIXEL:
                    assert (spot.y() - other_spot.y()) * (
                        box.center().y() - other.center().y()) >= -PIXEL, (text, other_text)
            low, high = sorted((spot.y(), box.center().y()))
            between = [name for end, name in ends if name != text
                       and low + 2 * PIXEL < end.y() < high - 2 * PIXEL
                       and abs(end.x() - spot.x()) <= box.width()]
            assert not between, (text, between)
            # ... and none is nearer to it than its own (one set back is told by the lines)
            own = math.hypot(box.left() - spot.x(), box.center().y() - spot.y())
            nearer = [name for end, name in ends if name != text and box.left() >= spot.x()
                      and math.hypot(box.left() - end.x(), box.center().y() - end.y()) < own - 2 * PIXEL]
            assert not nearer, (text, nearer)

    @pytest.mark.parametrize("seed", range(12))
    def test_whatever_the_ends(self, plot: pg.PlotWidget, seed: int) -> None:
        """A family that ends in a few columns, the closer the lower its
        currents - and the highest labels first, as the curves are ranked."""
        dice = random.Random(seed)
        labels = CurveLabels(plot)
        for number in range(28):
            labels.add(dice.choice((60.0, 75.0, 90.0, SPAN)), SPAN * dice.random() ** 2.5,
                       f"-{number}", INK)
        labels.lay_out()
        shown = labels.shown()
        assert len(shown) >= 14 and _apart(plot, shown)
        self._is_told(plot, labels)


    def test_a_place_at_the_end_of_another_curve_is_not_taken(self, plot: pg.PlotWidget) -> None:
        """The curves of a triode end one after another to the right, and the second
        column beside "-6" was where the curve of -7 V goes on to: "-6" stood there."""
        labels = CurveLabels(plot)
        wide = labels.add(*MIDDLE, "-5", INK, rank=9.0)
        view = _view(plot)
        per_px = SPAN / view.width()
        step = wide.boundingRect().width() + 2 * curve_labels._GAP_PX
        blocks = [labels.add(MIDDLE[0], MIDDLE[1] + up, "-5", INK, rank=8.0) for up in (6.0, -6.0)]
        moved = labels.add(MIDDLE[0], MIDDLE[1], "-6", INK, rank=7.0)
        labels.lay_out()
        assert _box(plot, moved).left() == pytest.approx(_spot(plot, moved).x() + step, abs=PIXEL)     # (it is free)
        other = labels.add(MIDDLE[0] + step * per_px, MIDDLE[1], "-7", INK, rank=1.0)
        labels.lay_out()
        assert {wide, *blocks, other} <= set(labels.shown())
        assert moved not in labels.shown() or _box(plot, moved).left() < _spot(plot, moved).x() + step - PIXEL
        self._is_told(plot, labels)


    def test_nor_one_with_the_end_of_another_curve_on_its_way(self, plot: pg.PlotWidget) -> None:
        """A line lower "-12.5" would stand under the end of the curve of -7 V, which is a
        little to the right and lower than its own, and a little farther from it."""
        view = _view(plot)
        per_px_x, per_px_y = SPAN / view.width(), SPAN / view.height()
        labels = CurveLabels(plot)
        x, y = MIDDLE
        labels.add(x, y, "-5", INK, rank=9.0)
        labels.add(x, y + 14.0 * per_px_y, "-5.5", INK, rank=8.0)       # (above there is no room)
        moved = labels.add(x, y, "-12.5", INK, rank=7.0)
        labels.lay_out()
        assert _box(plot, moved).center().y() > _spot(plot, moved).y() + 8.0            # (a line lower)
        labels.add(x + 24.0 * per_px_x, y - 5.0 * per_px_y, "-7", INK, rank=1.0)
        labels.lay_out()
        box, spot = _box(plot, moved), _spot(plot, moved)
        assert moved not in labels.shown() or box.right() < spot.x() or abs(box.center().y() - spot.y()) < PIXEL
        self._is_told(plot, labels)


    @pytest.mark.parametrize("apart_px", [20.0, 26.0, 34.0, 48.0])
    @pytest.mark.parametrize("rise_px", [0.0, 60.0, 400.0], ids=["flat", "a pentode", "a triode"])
    def test_set_back_it_stands_by_its_own_curve(self, plot: pg.PlotWidget, apart_px: float, rise_px: float) -> None:
        """Those of a pentode run side by side to the edge of the plot. A whole line off
        its end "-9" stood in the middle between two of them, nearer to that of -10 V."""
        view = _view(plot)
        px_x, px_y = SPAN / view.width(), SPAN / view.height()
        labels, lines = CurveLabels(plot), {}
        for turn in range(6):
            end = 30.0 + apart_px * px_y * turn
            xs, text = np.linspace(0.0, SPAN, 21), f"-{12 - turn}"
            ys = end - rise_px * px_y * (1.0 - xs / SPAN)
            plot.plot(xs, ys)
            labels.add(SPAN, end, text, INK)
            lines[text] = np.array([(view.mapViewToScene(QPointF(x, y)).x(), view.mapViewToScene(QPointF(x, y)).y())
                                    for x, y in zip(np.linspace(80.0, SPAN, 400), np.interp(np.linspace(80.0, SPAN, 400), xs, ys))])
        labels.lay_out()
        shown = labels.shown()
        # (between curves 20 pixels apart there is no room for a line of text)
        assert len(shown) >= (6 if apart_px > 24.0 else 2) and _apart(plot, shown)
        for label in shown:
            box = _box(plot, label)
            far = {text: np.hypot(line[:, 0] - box.center().x(), line[:, 1] - box.center().y()).min() for text, line in lines.items()}
            assert min(far, key=far.get) == label.toPlainText(), far


class TestALabelIsMadeWhenItHasAPlace:
    """Of the eight hundred curves of four scans a sixth have room for a label, and
    the others took half of the time a drawing did."""

    @staticmethod
    def _asked(plot: pg.PlotWidget, count: int) -> CurveLabels:
        labels = CurveLabels(plot)
        asks = [LabelAsk(0, f"-{turn}", None, (50.0, 50.0 + 0.4 * turn), INK, ua_key=float(turn)) for turn in range(count)]
        labels.label_curves(asks, lambda chosen: labels.add(*chosen.ask.end, chosen.text, chosen.ask.color, rank=chosen.rank))
        return labels

    def test_and_not_before(self, plot: pg.PlotWidget) -> None:
        labels = self._asked(plot, 20)
        assert labels._labels == [] and len(labels.asked_for()) == 20
        labels.lay_out()
        assert 0 < len(labels.shown()) == len(labels._labels) < 20
        # with room for all of them the others are made too, and those there are stay
        first = labels.shown()
        plot.setYRange(48.0, 60.0, padding=0)
        labels.lay_out()
        assert len(labels.shown()) == 20 and set(first) <= set(labels.shown())
        plot.setYRange(0.0, SPAN, padding=0)
        labels.lay_out()
        assert labels.shown() == first and len(labels._labels) == 20

    def test_as_strong_as_its_curve_is_drawn_by_then(self, plot: pg.PlotWidget) -> None:
        labels = self._asked(plot, 20)
        labels.draw_as_strong(lambda ask: 0.3 if ask.ua_key % 2 else 1.0)
        for low, high in ((0.0, SPAN), (48.0, 60.0)):
            plot.setYRange(low, high, padding=0)
            labels.lay_out()
            assert {label.toPlainText(): label.opacity() for label in labels.shown()} == {
                label.toPlainText(): pytest.approx(0.3 if int(label.toPlainText()) % 2 else 1.0) for label in labels.shown()}

    def test_of_the_size_it_is_measured_at(self, plot: pg.PlotWidget) -> None:
        """Its place is found before there is an item: in a larger text, and in bold
        where it names a screen level, it takes more room."""
        labels = CurveLabels(plot)
        asks = [LabelAsk(0, text, 250.0, (50.0, 50.0 + up), INK, naming_text=naming)
                for text, up, naming in (("-4", 8.0, "-4 at 250 V"), ("-6", 0.0, "-6 at 250 V"))]
        labels.label_curves(asks, lambda chosen: labels.add(
            *chosen.ask.end, chosen.text, chosen.ask.color, bold=chosen.names_level, rank=chosen.rank, font_pt=17), 17)
        labels.lay_out()
        assert [label.toPlainText() for label in labels.shown()] == ["-4 at 250 V", "-6"]
        for label in labels.shown():
            assert labels._size(label.toPlainText(), label.face) == (
                label.boundingRect().width(), label.boundingRect().height() - 2 * curve_labels._SHARED_MARGIN_PX)

    def test_and_put_apart_by_that_size(self, plot: pg.PlotWidget) -> None:
        """A line of the usual text holds 15 pixels, one of 24 points twice that."""
        per_px = SPAN / _view(plot).height()
        labels = CurveLabels(plot)
        asks = [LabelAsk(0, f"-{turn}", None, (50.0, 50.0 + 20.0 * per_px * turn), INK) for turn in range(6)]
        labels.label_curves(asks, lambda chosen: labels.add(
            *chosen.ask.end, chosen.text, chosen.ask.color, rank=chosen.rank, font_pt=24), 24)
        labels.lay_out()
        assert len(labels.shown()) >= 3 and _apart(plot, labels.shown())


class TestTheLabelsComeAndGo:

    def test_clear_takes_them_off_the_plot(
            self, plot: pg.PlotWidget) -> None:
        labels = CurveLabels(plot)
        made = [labels.add(*MIDDLE, "a", INK), labels.add(*MIDDLE, "b", INK)]
        labels.clear()
        assert all(label.scene() is None for label in made)
        assert labels.shown() == []

    def test_a_label_taken_off_the_plot_holds_no_place(
            self, plot: pg.PlotWidget) -> None:
        labels = CurveLabels(plot)
        first = labels.add(*MIDDLE, "aa", INK)
        second = labels.add(*MIDDLE, "bb", INK)
        plot.removeItem(first)
        labels.lay_out()
        assert _right_of_its_end(plot, second)
        assert labels.shown() == [second]

    def test_a_label_may_be_bold(self, plot: pg.PlotWidget) -> None:
        labels = CurveLabels(plot)
        assert labels.add(*MIDDLE, "a", INK, bold=True).textItem.font().bold()
        assert not labels.add(*MIDDLE, "a", INK).textItem.font().bold()

    def test_it_is_written_in_the_colour_given(
            self, plot: pg.PlotWidget) -> None:
        label = CurveLabels(plot).add(*MIDDLE, "a", INK)
        assert label.color.name() == INK
        assert label.toPlainText() == "a"
