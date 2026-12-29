"""The legend of the line plots: one line per tube, readable.

The stock legend sample is twenty pixels wide — too short for a dash
pattern to show, so tubes told apart by their line style looked alike
in the legend — and the stock legend has no background, so the curves
run through its text. Here a sample is wide enough for a dash pattern
and a marker, the screen levels of a tube drawn in shades show as the
parts of its line, and the legend stands on a filled, framed box.

A line names the tube — its type and lamp ID — and the mode it was
taken in: the name of a measurement is free text (a run saved without
one is called alike for every tube) and does not say which tube a
curve belongs to.
"""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from html import escape
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import pyqtgraph as pg
from PySide6.QtCore import QPointF, QRectF
from PySide6.QtGui import QPainter, QPen
from PySide6.QtWidgets import QGraphicsItem
from pyqtgraph.graphicsItems.LegendItem import ItemSample, LegendItem
from pyqtgraph.graphicsItems.ScatterPlotItem import drawSymbol

from i18n_setup import t
from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
)
from lm19.plot_look import (
    CORNER_BOTTOM_LEFT,
    CORNER_BOTTOM_RIGHT,
    CORNER_TOP_LEFT,
    CORNER_TOP_RIGHT,
)
from lm19.plot_style import (
    MARKER_OUTLINE_WIDTH,
    LEGEND_FILL,
    LEGEND_FRAME_COLOR,
    LEGEND_SAMPLE_HEIGHT_PX,
    LEGEND_SAMPLE_WIDTH_PX,
)
from lm19.label_formats import PARTS_SEPARATOR

# ── module local constants ──
# The word of the legend for the mode a series was taken in.
LEGEND_MODE_KEYS = {
    TOPOLOGY_PENTODE: "plot.Legend_mode_pentode",
    TOPOLOGY_TRIODE: "plot.Legend_mode_triode",
    TOPOLOGY_TRIODE_CONNECTED: "plot.Legend_mode_triode_connected",
}
# Where a legend is tied to its plot in each corner: the point of the
# legend, the point of the plot, the gap between them in pixels.
LEGEND_GAP_PX = 30
_CORNER_ANCHORS = {
    CORNER_TOP_LEFT: ((0, 0), (0, 0), (LEGEND_GAP_PX, LEGEND_GAP_PX)),
    CORNER_TOP_RIGHT: ((1, 0), (1, 0), (-LEGEND_GAP_PX, LEGEND_GAP_PX)),
    CORNER_BOTTOM_LEFT: ((0, 1), (0, 1), (LEGEND_GAP_PX, -LEGEND_GAP_PX)),
    CORNER_BOTTOM_RIGHT: ((1, 1), (1, 1),
                          (-LEGEND_GAP_PX, -LEGEND_GAP_PX)),
}
_LEVELS_SEPARATOR = " / "
# The name of a measurement that another twin series carries too.
_REPEAT_FORMAT = "{name} ({turn})"


class TubeSample(ItemSample):
    """The sample of a legend line: the line of the tube — in the
    shades of its screen levels where it is drawn in them — and its
    marker in the middle."""

    def __init__(self, item: object) -> None:
        super().__init__(item)
        self.setFixedWidth(LEGEND_SAMPLE_WIDTH_PX)
        self.setFixedHeight(LEGEND_SAMPLE_HEIGHT_PX)

    def boundingRect(self) -> QRectF:
        return QRectF(0, 0, LEGEND_SAMPLE_WIDTH_PX, LEGEND_SAMPLE_HEIGHT_PX)

    def segments(self) -> List[Tuple[float, float, QPen]]:
        """``(from, to, pen)`` of the parts the line is drawn in: one
        part in the pen of the item, or a part per shade."""
        pen = pg.mkPen(self.item.opts["pen"])
        shades = getattr(self.item, "legend_shades", None)
        if not shades:
            return [(0.0, float(LEGEND_SAMPLE_WIDTH_PX), pen)]
        step = LEGEND_SAMPLE_WIDTH_PX / len(shades)
        parts = []
        for index, shade in enumerate(shades):
            part = QPen(pen)
            part.setColor(pg.mkColor(shade))
            parts.append((index * step, (index + 1) * step, part))
        return parts

    def paint(self, painter: QPainter, *args: object) -> None:
        item = self.item
        if not isinstance(item, pg.PlotDataItem) or not item.isVisible():
            # another kind of item, or the mark of a hidden one
            super().paint(painter, *args)
            return
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        middle = LEGEND_SAMPLE_HEIGHT_PX / 2.0
        for start, end, pen in self.segments():
            painter.setPen(pen)
            painter.drawLine(QPointF(start, middle), QPointF(end, middle))
        symbol = item.opts.get("symbol")
        if symbol is not None:
            marker = item.scatter.opts
            painter.translate(LEGEND_SAMPLE_WIDTH_PX / 2.0, middle)
            drawSymbol(painter, symbol, marker["size"],
                       pg.mkPen(marker["pen"]), pg.mkBrush(marker["brush"]))


def styled_legend(plot_item: pg.PlotItem) -> LegendItem:
    """The legend of a line plot, made when there is none: wide
    samples, a filled box and a frame. A legend made before is given
    the same look."""
    legend = getattr(plot_item, "legend", None)
    if legend is None:
        legend = plot_item.addLegend(sampleType=TubeSample)
    else:
        legend.setSampleType(TubeSample)
    legend.setBrush(pg.mkBrush(*LEGEND_FILL))
    legend.setPen(pg.mkPen(LEGEND_FRAME_COLOR))
    return legend


def mark_sample(item: pg.PlotDataItem, symbol: str, size: float,
                color: object, hollow: bool = False) -> None:
    """Give the sample of a legend line the marker of its tube —
    ``hollow`` where the curves carry it as an outline.

    A sample holds no points, and the marker of an item without points
    keeps the stock look: the legend would show a marker of another
    colour than the curves carry."""
    item.scatter.setSymbol(symbol)
    item.scatter.setSize(size)
    item.scatter.setBrush(pg.mkBrush(None if hollow else color))
    item.scatter.setPen(
        pg.mkPen(color, width=MARKER_OUTLINE_WIDTH) if hollow
        else pg.mkPen(color))


@contextmanager
def legend_drawn_to_scale(plot_item: pg.PlotItem) -> Iterator[None]:
    """While a plot is exported, its legend is drawn like the rest of
    the plot.

    A legend keeps its size in screen pixels whatever its view is
    scaled by. An export enlarges the plot several times, and the
    legend alone stayed as small as on the screen — a few points high
    on paper."""
    legend = getattr(plot_item, "legend", None)
    keeps_its_size = QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations
    held = legend is not None and bool(legend.flags() & keeps_its_size)
    if held:
        legend.setFlag(keeps_its_size, False)
    try:
        yield
    finally:
        if held:
            legend.setFlag(keeps_its_size, True)


def tube_caption(tube_type: str, lamp_id: str) -> str:
    """What names a tube in a legend: its type and the ID of the lamp;
    "" when neither is known."""
    return " ".join(
        part for part in (tube_type.strip(), lamp_id.strip()) if part)


def section_caption(tube: str, section: object) -> str:
    """A tube named with the section it was measured on."""
    return f"{tube}{PARTS_SEPARATOR}{section}"


def measurement_labels(tubes: Sequence[str],
                       sections: Sequence[Optional[int]],
                       names: Sequence[str]) -> List[str]:
    """What tells the measurements of one plot apart, a label each: the
    tube (its type and lamp ID — or, where neither is known, the name
    of the measurement). Those that read alike are told apart by their
    section, where they were taken on different ones; then by the name
    of the measurement; then by their turn. A name is free text — every
    unsaved scan is called "scan" — and a legend of two such lines told
    nothing."""
    labels = [tube or name or "?" for tube, name in zip(tubes, names)]

    def repeated() -> Dict[str, List[int]]:
        met: Dict[str, List[int]] = {}
        for index, label in enumerate(labels):
            met.setdefault(label, []).append(index)
        return {label: at for label, at in met.items() if len(at) > 1}

    for label, at in repeated().items():
        named = {sections[index] for index in at if sections[index]}
        if len(named) > 1:
            for index in at:
                if sections[index]:
                    labels[index] = section_caption(label, sections[index])
    for label, at in repeated().items():
        for index in at:
            if names[index] and names[index] != label:
                labels[index] = PARTS_SEPARATOR.join((label, names[index]))
    for label, at in repeated().items():
        for turn, index in enumerate(at[1:], start=2):
            labels[index] = _REPEAT_FORMAT.format(name=label, turn=turn)
    return labels


def twin_marks(tubes: Dict[int, str], modes: Dict[int, Optional[str]],
               names: Dict[int, str]) -> Dict[int, str]:
    """What a legend adds to the line of a series that another series
    shown repeats in tube and mode (two runs of one lamp read alike):
    the name of its measurement, numbered where the names repeat too.
    A series its tube and mode tell from the others is absent."""
    groups: Dict[Tuple[str, Optional[str]], List[int]] = {}
    for sid in sorted(tubes):
        if tubes[sid]:
            groups.setdefault((tubes[sid], modes.get(sid)), []).append(sid)
    marks: Dict[int, str] = {}
    for twins in groups.values():
        if len(twins) < 2:
            continue
        met: Counter = Counter()
        for sid in twins:
            name = names.get(sid, "")
            met[name] += 1
            marks[sid] = (name if met[name] == 1 else _REPEAT_FORMAT.format(
                name=name, turn=met[name]).strip())
    return marks


@dataclass(frozen=True)
class SeriesCaptions:
    """What the legend lines of one render say of its series: the mode
    of each, the tube of those that carry one, the marks of twins."""
    modes: Dict[int, Optional[str]]
    tubes: Dict[int, str]
    marks: Dict[int, str]

    def text(self, series_id: int, name: str,
             levels: Optional[Sequence[float]] = None) -> str:
        """The legend line of the series ``series_id`` named ``name``."""
        return legend_text(
            name, self.modes.get(series_id), levels,
            tube=self.tubes.get(series_id, ""),
            mark=self.marks.get(series_id, ""))


def series_captions(modes: Optional[Dict[int, Optional[str]]],
                    tubes: Optional[Dict[int, str]],
                    names: Optional[Dict[int, str]],
                    names_always: bool = False) -> SeriesCaptions:
    """The captions of a render from what its caller knows of the
    series: their modes, their tubes and their names. With
    ``names_always`` the name of its measurement follows every tube —
    where it says something the tube does not — and not the twins
    alone."""
    modes, tubes = dict(modes or {}), dict(tubes or {})
    names = dict(names or {})
    marks = twin_marks(tubes, modes, names)
    if names_always:
        for sid, tube in tubes.items():
            name = names.get(sid, "")
            if tube and name and name != tube:
                marks.setdefault(sid, name)
    return SeriesCaptions(modes, tubes, marks)


def place_legend(legend: Optional[LegendItem], corner: str) -> None:
    """Stand a legend in a corner of its plot — when it is asked into
    another corner than the one it was put in: the user may have
    dragged it since, and a redraw must not take it back."""
    if legend is None or getattr(legend, "placed_corner", None) == corner:
        return
    item_pos, parent_pos, offset = _CORNER_ANCHORS[corner]
    legend.anchor(itemPos=item_pos, parentPos=parent_pos, offset=offset)
    legend.placed_corner = corner


def legend_text(name: str, mode: Optional[str] = None,
                levels: Optional[Sequence[float]] = None,
                tube: str = "", mark: str = "") -> str:
    """The text of the legend line of a series: the tube (its type and
    lamp ID; the name of the series when those are not known), the mode
    it was taken in (unless said already), the mark that tells it from
    its twin (:func:`twin_marks`) and — where no colour scale shows
    them — its screen voltages."""
    head = tube or name
    parts = [f"<b>{escape(head)}</b>"]
    key = LEGEND_MODE_KEYS.get(mode or "")
    if key is not None and t(key).lower() not in head.lower():
        parts.append(escape(t(key)))
    if mark:
        parts.append(escape(mark))
    if levels:
        parts.append(escape(screens_text(levels)))
    return PARTS_SEPARATOR.join(parts)


def screens_text(levels: Sequence[float]) -> str:
    """The screen voltages of curves, where no colour scale shows them."""
    return t("plot.Legend_screen_levels",
             levels=_LEVELS_SEPARATOR.join(f"{v:.0f}" for v in levels))
