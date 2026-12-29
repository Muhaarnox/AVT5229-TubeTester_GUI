"""The plots pictured for a document, and the plots a document draws itself.

A document is printed on paper. A plot of the program is pictured at one size
whatever size its window has, in its own colours; a plot drawn for the
document alone stands black on white.
"""
from __future__ import annotations

import logging
from contextlib import contextmanager
from html import escape
from typing import TYPE_CHECKING, Dict, Iterator, List, NamedTuple, Optional, Sequence, Tuple

import pyqtgraph as pg
from PySide6.QtCore import QRectF
from PySide6.QtGui import QPixmap

from app.plotting.curve_labels import CurveLabels, LabelAsk, lay_out_labels_of
from app.plotting.legend import LEGEND_GAP_PX, legend_drawn_to_scale, mark_sample, styled_legend
from app.plotting.line_plot import write_axis
from app.plotting.line_style import SERIES_PEN_STYLES
from lm19.curve_data import CURVE_UG1
from lm19.label_formats import PARTS_SEPARATOR, curve_end_label, format_label
from lm19.plot_look import LABEL_DETAIL_NAMED, LABEL_DETAIL_UNIT, PlotLook, ViewDefaults
from lm19.plot_style import (
    MARKER_OUTLINE_WIDTH,
    PLOT_TITLE_EXTRA_PT,
    SERIES_MARKER_SIZE,
    SERIES_MARKERS,
)
from lm19.plotting.grouping import build_curves_2d

if TYPE_CHECKING:
    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QWidget
    from pyqtgraph.exporters import ImageExporter

    from lm19.curve_data import CurveData
    from lm19.plotting.grids import GridSteps

log = logging.getLogger(__name__)

# ── module local constants ──
_PLOT_EXPORT_WIDTH_PX = 1600  # print-quality plot render width for PDF
# The size a plot is laid out at while its picture for a report is
# taken, in the pixels of the screen. One size for every plot: a plot
# that is a strip in its window, or stands upright, comes out in the
# same landscape proportion, two to a page; and the fonts of a plot
# being set in points of the screen, its text comes out at one size on
# paper whatever size the window has.
PRINT_PLOT_SIZE = (800.0, 500.0)
# How many times a picture is taken at most while painting it still
# moves the parts of the plot.
_SETTLE_PASSES = 4
# The lines of the lamps on the overlay of a document are never thinner
# than this: a hairline shows neither its dash pattern nor itself on a
# print.
_OVERLAY_LINE_WIDTH = 1.5
# About this many markers stand on a curve of the overlay: they say
# whose curve it is and must not hide the lines.
_OVERLAY_MARKERS_PER_CURVE = 5
# A document is printed on paper: its own pictures are drawn in black on
# white (pyqtgraph names of colours).
_PAPER, _INK = "w", "k"
_DOCUMENT_AXES = ("left", "bottom")
# The legend of the overlay: the columns its lines go in where they fit;
# the room kept between it and the highest curve, in pixels; the share
# of the height of the plot it may take from the curves.
_OVERLAY_LEGEND_COLUMNS = 2
_OVERLAY_LEGEND_CLEARANCE_PX = 12
_OVERLAY_LEGEND_MAX_SHARE = 0.5
# Beyond the last anode voltage a plot of a document leaves this share of its
# width: the labels of the curves that end there stand in it.
_ROOM_FOR_LABELS = 0.07


class Member(NamedTuple):
    """A lamp on the plot of several."""

    label: str                          # what its line of the legend says
    points: List[Dict]
    run: Optional["GridSteps"] = None   # what its run set the grid to, where its record says it


@contextmanager
def _in_its_colours(plot_item: pg.PlotItem) -> Iterator[None]:
    """A plot shown in greys for a look at it is exported in its
    colours: the preview is for the screen, and a report of a plot left
    in it would come out grey without anyone asking."""
    effect = plot_item.graphicsEffect()
    previewed = effect is not None and effect.isEnabled()
    if previewed:
        effect.setEnabled(False)
    try:
        yield
    finally:
        if previewed:
            effect.setEnabled(True)


@contextmanager
def _laid_out_for_print(plot_item: pg.PlotItem) -> Iterator[None]:
    """The plot laid out at the size of a picture of a report, and as it
    was after. The plot ITEM is laid out in its scene; the widget keeps
    its place in the window, shown or not."""
    before = plot_item.geometry()
    plot_item.setGeometry(QRectF(0.0, 0.0, *PRINT_PLOT_SIZE))
    try:
        yield
    finally:
        plot_item.setGeometry(before)


def _places_of_parts(plot_item: pg.PlotItem) -> Tuple[Tuple[float, ...], ...]:
    """Where the view and the axes of a plot stand once its layout has
    taken in everything asked of it."""
    plot_item.layout.activate()
    parts = [plot_item.getViewBox()] + [
        plot_item.getAxis(name) for name in sorted(plot_item.axes)]
    return tuple(part.geometry().getRect() for part in parts)


def _settled_picture(exporter: "ImageExporter", plot_item: pg.PlotItem) -> Optional["QImage"]:
    """The picture of a plot whose parts stand still.

    An axis learns the width of its tick texts while it is painted, and
    the layout follows only after: the first picture of a plot never
    painted at this size is drawn with margins of a guess, and the next
    one differs from it. The picture is taken again until painting it
    moves nothing.
    """
    image = None
    for _ in range(_SETTLE_PASSES):
        before = _places_of_parts(plot_item)
        # the labels of the curves stand where the size of the window
        # put them: they take their places for the size of the picture
        lay_out_labels_of(plot_item)
        image = exporter.export(toBytes=True)
        if _places_of_parts(plot_item) == before:
            return image
    log.warning("Plot layout kept moving through %d pictures — the last "
                "one is used", _SETTLE_PASSES)
    return image


def render_plot_pixmap(widget: "QWidget") -> QPixmap:
    """Render a pyqtgraph PlotWidget at print resolution (WYSIWYG theme),
    laid out at the one size every picture of a report is taken at
    (:data:`PRINT_PLOT_SIZE`).

    Falls back to a screen-resolution ``grab()`` — loudly — when the
    pyqtgraph exporter is unavailable or fails (e.g. a non-plot widget).
    """
    try:
        from pyqtgraph.exporters import ImageExporter

        with _laid_out_for_print(widget.plotItem), \
                legend_drawn_to_scale(widget.plotItem), \
                _in_its_colours(widget.plotItem):
            exporter = ImageExporter(widget.plotItem)
            exporter.parameters()["width"] = _PLOT_EXPORT_WIDTH_PX
            exporter.parameters()["background"] = (
                widget.backgroundBrush().color())
            image = _settled_picture(exporter, widget.plotItem)
        if image is not None and not image.isNull():
            return QPixmap.fromImage(image)
        log.warning("Plot high-res export returned a null image — "
                    "falling back to grab()")
    except Exception:
        log.warning("Plot high-res export failed — falling back to grab()",
                    exc_info=True)
    return widget.grab()


def render_points_pixmap(points: List[Dict], title: str = "",
                         view: Optional[ViewDefaults] = None,
                         own_screen: bool = True, run: Optional["GridSteps"] = None) -> QPixmap:
    """Print-resolution I-V family of ONE measurement's points.

    Used by the Compare separate-PDF path so each lamp's report carries
    its own curves (the shared compare-plot screenshot showed every
    selected lamp in every PDF). ``view`` — what the user chose in the
    "View" window (:func:`_document_plot`); ``own_screen`` — the screen
    of the tube was on a supply of its own (:func:`_points_curves_widget`);
    ``run`` — what the grid was set to, where the record says it.
    """
    return _pictured_and_let_go(
        _points_curves_widget(points, title, view, own_screen, run))


def _pictured_and_let_go(widget: pg.PlotWidget) -> QPixmap:
    """The picture of an off-screen plot made for it — and the plot
    deleted. Left to the garbage collector, a plot is taken apart at a
    moment of its choosing and in an order Qt does not expect: its
    parts are asked for their sizes after they lost their state."""
    try:
        return render_plot_pixmap(widget)
    finally:
        widget.close()
        widget.deleteLater()


def _document_plot(title: str = "", view: Optional[ViewDefaults] = None) -> pg.PlotWidget:
    """An off-screen plot of anode current against anode voltage for a
    picture a document draws itself.

    It is drawn in black on white whatever colours the plots of the
    program are set to: a document is printed on paper. Of what the user
    chose for the plots of the program (``view``; ``None`` — the
    defaults of the program) the plot takes the density of its grid and
    the size of its text; the curves put on it take the rest.
    """
    look = (view or ViewDefaults()).look
    widget = pg.PlotWidget(background=_PAPER)
    widget.resize(*(int(side) for side in PRINT_PLOT_SIZE))
    if title:
        widget.setTitle(title, color=_INK,
                        size=f"{look.font_pt + PLOT_TITLE_EXTRA_PT}pt")
    widget.setLabel("bottom", "Ua, V")
    widget.setLabel("left", "Ia, mA")
    for name in _DOCUMENT_AXES:
        axis = widget.getAxis(name)
        axis.setPen(_INK)
        axis.setTextPen(_INK)
        write_axis(axis, look.font_pt)
    alpha = look.grid_alpha()
    if alpha is not None:
        widget.showGrid(x=True, y=True, alpha=alpha)
    return widget


def _curves_of_one(points: List[Dict], own_screen: bool = True,
                   run: Optional["GridSteps"] = None) -> List["CurveData"]:
    """The curves of one measurement as the plots of the program take them, and
    called as there: the readings of a level wander by hundredths of a volt, and
    told by the reading a level fell apart into pieces of a curve. From the lowest
    screen voltage up, and from the deepest grid."""
    series = {p.get("series_id", 0) for p in points}
    curves = build_curves_2d(points, track_sids=set() if own_screen else series,
                             grid_steps=dict.fromkeys(series, run) if run is not None else None)
    return sorted(curves, key=lambda curve: (curve.screen_level or 0.0, _grid_of(curve)))


def _grid_of(curve: "CurveData") -> float:
    return float(curve.extra[CURVE_UG1][0])


def _inked_legend(widget: pg.PlotWidget, look: PlotLook) -> pg.LegendItem:
    """The legend of a plot of a document. (It gives its colour and its size
    to the lines added after.)"""
    legend = styled_legend(widget.plotItem)
    legend.setLabelTextColor(_INK)
    legend.setLabelTextSize(f"{look.font_pt}pt")
    return legend


def _detail_of_the_labels(look: PlotLook) -> str:
    """How much the label of a curve says on paper: a number alone is never
    left without its unit."""
    return (LABEL_DETAIL_NAMED if look.label_detail == LABEL_DETAIL_NAMED
            else LABEL_DETAIL_UNIT)


def _label_the_ends(widget: pg.PlotWidget, asks: Sequence[LabelAsk], font_pt: int,
                    legend: Optional[pg.LegendItem] = None) -> None:
    """Name the curves of a plot of a document at their ends, each off the
    others and off the ``legend``, and leave room for the names past the last
    of the voltages. (They take their places when the picture is taken.)"""
    if not asks:
        return
    labels = CurveLabels(widget, ink=_INK)
    labels.label_curves(asks, lambda chosen: labels.add(
        *chosen.ask.end, chosen.text, chosen.ask.color, rank=chosen.rank, font_pt=font_pt), font_pt)
    labels.avoid(legend)
    low, high = widget.plotItem.getViewBox().childrenBounds()[0]
    widget.setXRange(low, high + _ROOM_FOR_LABELS * (high - low))


def _points_curves_widget(points: List[Dict], title: str = "",
                          view: Optional[ViewDefaults] = None, own_screen: bool = True,
                          run: Optional["GridSteps"] = None) -> pg.PlotWidget:
    """Offscreen pyqtgraph widget with the curves of ONE measurement
    (testable), in the colours and the line width of the "View" window.

    A curve is the readings of one grid level and — ``own_screen`` — of
    one screen level. Only a screen on a supply of its own makes curves
    of its levels: one that follows the anode reads another voltage at
    every point, an absent one reads its offset — each point would pass
    for a curve of its own, and the picture would be axes alone.

    A curve is named by its grid voltage at its end. Taken at several screen
    voltages the curves of each are of a colour the legend names; those of a
    single one have a colour each, and the title names it. The words are those
    of the axes: a document may be in another language than the program.
    """
    view = view or ViewDefaults()
    look, palette = view.look, view.look.palette()
    curves = _curves_of_one(points, own_screen, run)
    levels = sorted({curve.screen_level for curve in curves if curve.screen_level is not None})
    if len(levels) == 1:
        title = PARTS_SEPARATOR.join(filter(None, (title, format_label("ug2", levels[0]))))
    widget = _document_plot(title, view)
    legend = _inked_legend(widget, look) if len(levels) > 1 else None
    detail = _detail_of_the_labels(look)
    asks, highest, named = [], 0.0, set()
    for i, curve in enumerate(curves):
        level = curve.screen_level
        color = palette[(i if legend is None else levels.index(level)) % len(palette)]
        widget.plot(curve.x, curve.y, pen=pg.mkPen(color, width=view.line_width),
                    name=None if legend is None or level in named else format_label("ug2", level))
        named.add(level)
        highest = max(highest, float(curve.y.max()))
        asks.append(LabelAsk(
            0, curve_end_label(_grid_of(curve), detail=detail), level,
            (float(curve.x[-1]), float(curve.y[-1])), color,
            naming_text=(curve_end_label(_grid_of(curve), level, detail)
                         if legend is not None and look.label_levels else None)))
    if legend is not None:
        _raise_axis_over_legend(widget, legend, highest)
    if look.labels:
        _label_the_ends(widget, asks, look.font_pt, legend)
    return widget


def render_group_overlay_pixmap(
    members: Sequence[Member], title: str = "",
    view: Optional[ViewDefaults] = None,
) -> QPixmap:
    """Print-resolution overlay of a matched GROUP's lamps only.

    One color, one line style AND one marker shape per lamp (all its
    curves) — the document is printed, and on a black-and-white print two
    colours come out as one grey — with a legend of the labels. The
    certificate must not show other checked lamps' curves — a plain
    compare-plot screenshot would.

    ``view`` — what the user chose in the "View" window (``None`` — the
    defaults of the program). The overlay takes from it the colours of
    the tubes, the width of the lines (never a hairline: that shows
    neither its dash pattern nor itself on a print), the size of the
    markers and whether they are hollow, how many points apart they
    stand (never at every point of a dense scan), the grid and the size
    of the text — and whether the curves are named at their ends.
    """
    return _pictured_and_let_go(_group_overlay_widget(members, title, view))


def _marker_paint(color: str, hollow: bool) -> Dict[str, object]:
    """How the markers of a lamp are painted: filled with its colour,
    or — hollow — as an outline in it, the curve showing through."""
    if hollow:
        return {"symbolBrush": None,
                "symbolPen": pg.mkPen(color, width=MARKER_OUTLINE_WIDTH)}
    return {"symbolBrush": color, "symbolPen": color}


def _group_overlay_widget(members: Sequence[Member], title: str = "",
                          view: Optional[ViewDefaults] = None) -> pg.PlotWidget:
    """Offscreen widget behind render_group_overlay_pixmap (testable)."""
    view = view or ViewDefaults()
    look = view.look
    palette = look.palette()
    width = max(view.line_width, _OVERLAY_LINE_WIDTH)
    size = view.marker_size
    widget = _document_plot(title, view)
    legend = _inked_legend(widget, look)
    detail = _detail_of_the_labels(look)
    highest = 0.0
    asks = []
    for i, (label, points, run) in enumerate(members):
        color = palette[i % len(palette)]
        pen = pg.mkPen(color, width=width,
                       style=SERIES_PEN_STYLES[i % len(SERIES_PEN_STYLES)])
        marker = SERIES_MARKERS[i % len(SERIES_MARKERS)]
        paint = _marker_paint(color, look.marker_hollow)
        # the legend line of the lamp: an item without points, so that
        # its marker is that of the lamp and not of one of its curves
        sample = widget.plot([], [], pen=pen, name=escape(str(label)), symbol=marker,
                             symbolSize=size, **paint)
        mark_sample(sample, marker, size, color, hollow=look.marker_hollow)
        # (a lamp comes with the curves of one screen voltage)
        for curve in _curves_of_one(points, own_screen=False, run=run):
            highest = max(highest, float(curve.y.max()))
            widget.plot(
                curve.x, curve.y, pen=pen,
                symbol=marker,
                symbolSize=_overlay_marker_sizes(
                    len(curve.x), i, len(members), size, look.marker_every),
                **paint,
            )
            asks.append(LabelAsk(0, curve_end_label(_grid_of(curve), detail=detail), None,
                                 (float(curve.x[-1]), float(curve.y[-1])), color))
    _raise_axis_over_legend(widget, legend, highest)
    if look.labels:
        _label_the_ends(widget, asks, look.font_pt, legend)
    return widget


def _overlay_marker_sizes(count: int, member: int, members: int,
                          size: int = SERIES_MARKER_SIZE,
                          every_asked: int = 1) -> List[int]:
    """The sizes of the markers of a curve of ``count`` points: a marker
    of ``size`` pixels at a few of them, nothing between.

    The marker says whose curve it is; one at every point of a dense
    scan hides the lines under a carpet of markers. They stand
    ``every_asked`` points apart — what the user set for the plots — and
    never closer than leaves a handful on the curve. The tubes are
    scanned on one grid, so the markers of each stand at points of their
    own — otherwise they would sit on one another.
    """
    every = max(1, every_asked, round(count / _OVERLAY_MARKERS_PER_CURVE))
    shift = (member * every) // max(members, 1)
    return [size if index % every == shift % every else 0
            for index in range(count)]


def _raise_axis_over_legend(widget: pg.PlotWidget, legend: pg.LegendItem, highest: float) -> None:
    """Raise the top of the current axis so that the legend stands above
    the curves instead of on them.

    The lines of the legend go in two columns where the plot is wide
    enough for them — the legend takes less of the height then. A legend
    too tall even so — it would press the curves into the bottom of the
    plot — is left on the curves.
    """
    if highest <= 0.0:
        return
    plot_item = widget.plotItem
    with _laid_out_for_print(plot_item):
        plot_item.layout.activate()
        view = plot_item.getViewBox().geometry()
    legend.setColumnCount(_OVERLAY_LEGEND_COLUMNS)
    legend.updateSize()
    if legend.boundingRect().width() > view.width() - 2 * LEGEND_GAP_PX:
        legend.setColumnCount(1)
        legend.updateSize()
    taken = (legend.boundingRect().height() + LEGEND_GAP_PX
             + _OVERLAY_LEGEND_CLEARANCE_PX)
    share = taken / view.height() if view.height() > 0 else 1.0
    if share <= _OVERLAY_LEGEND_MAX_SHARE:
        widget.setYRange(0.0, highest / (1.0 - share))
