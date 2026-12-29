"""A plot of lines: the curves on it and all that speaks of them.

The 2D, Transfer and Curves plots are three of a kind. What is drawn on one is
kept by what the filters know a curve by - its series, its screen level, its
anode voltage -, and with a curve goes its label, the legend line of its tube,
the marker that reads it under the mouse, and the colour scale once no curve
coloured by it is left.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Collection, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import pyqtgraph as pg
from PySide6.QtWidgets import QGraphicsColorizeEffect

from app.curve_marker import CurveMarker
from app.plotting.curve_labels import ChosenLabel, CurveLabels, LabelAsk
from app.plotting.legend import SeriesCaptions, place_legend, series_captions, styled_legend
from app.plotting.line_filters import LineFilters
from app.plotting.line_names import LineName
from app.plotting.line_style import Color, ColorRange, LineStyle
from app.plotting.middle_note import MiddleNote, TopNote
from app.ui_theme import plot_text_font
from i18n_setup import t
from lm19.curve_data import CurveData
from lm19.plot_style import (
    DEFAULT_GRID_ALPHA, DEFAULT_LINE_WIDTH, PLOT_FONT_PT, PLOT_TITLE_EXTRA_PT, SERIES_MARKER_SIZE, TRANSFER_DIM_OPACITY,
    label_ink,
)
from lm19.plotting.grids import GridSteps

# ── module local constants ──
_AXES_WITH_TEXT = ("bottom", "left")
# A grey preview takes every colour out of a plot.
_FULL_STRENGTH = 1.0
# A colour scale of the plotting library: the axis its label stands on,
# and the width it gives the axis of its numbers at the usual text size.
_SCALE_LABEL_AXIS = "left"
_SCALE_NUMBERS_WIDTH_PX = 45
# Between two curves of one line.
_GAP = float("nan")
# The opacity of a curve that is not faint.
_AS_DRAWN = 1.0
# What a plot without a curve says where there are some to be shown.
ALL_HIDDEN = "plot.Curves_all_hidden"


def write_axis(axis: pg.AxisItem, point_size: int) -> None:
    """Write an axis — its numbers and its label — in this size; the
    label keeps whatever else it was styled with."""
    axis.setTickFont(plot_text_font(point_size))
    style = dict(axis.labelStyle)
    style["font-size"] = f"{point_size}pt"
    axis.setLabel(axis.labelText, axis.labelUnits, axis.labelUnitPrefix,
                  **style)


def _write_scale(bar: pg.ColorBarItem, point_size: int) -> None:
    """Write a colour scale in this size. Its numbers stand on one axis
    and its label on another, and the axis of the numbers is of a fixed
    width: larger numbers are given a wider one."""
    write_axis(bar.axis, point_size)
    write_axis(bar.getAxis(_SCALE_LABEL_AXIS), point_size)
    bar.axis.setWidth(round(
        _SCALE_NUMBERS_WIDTH_PX * max(point_size, PLOT_FONT_PT) / PLOT_FONT_PT))


class JoinedCurves:
    """Curves that look alike, and that are shown and hidden together, as one
    line parted by gaps. With a line each four large scans kept the window
    deaf for four seconds, "Reset all" among the rest."""

    def __init__(self) -> None:
        self._xs: List[float] = []
        self._ys: List[float] = []
        self._sizes: List[int] = []
        self._sizes_met: Set[int] = set()

    def add(self, xs: Sequence[float], ys: Sequence[float], sizes: Union[int, List[int]]) -> None:
        """``sizes`` - of the symbols: one for them all, or one each."""
        each = sizes if isinstance(sizes, list) else [sizes] * len(xs)
        if self._xs:
            self._xs.append(_GAP)
            self._ys.append(_GAP)
            self._sizes.append(0)
        self._xs += xs
        self._ys += ys
        self._sizes += each
        self._sizes_met.update(each)

    def put_on(self, widget: pg.PlotWidget, **look: object) -> pg.PlotDataItem:
        # (a size to each point takes longer to draw than one for them all)
        sizes = self._sizes if len(self._sizes_met) > 1 else next(iter(self._sizes_met), 0)
        return widget.plot(self._xs, self._ys, connect="finite", symbolSize=sizes, **look)


@dataclass(frozen=True)
class SeriesShown:
    """The series of a drawing, and how the user has asked for them; as it is, a
    scan alone, of which nothing more is said.

    ``labels``, ``tubes``, ``modes`` - what the legend calls each: its name, its
    tube, the connection it was taken in. ``ids`` - every series on the plots,
    those a filter keeps out of the drawing among them: a tube keeps its line,
    its marker and its colour while another one is hidden. ``models`` - those
    that are fitted models, drawn dashed and without markers.
    ``following`` - those of no screen level of their own: a triode, a screen
    that follows the anode. ``colors`` - given with them; ``None`` - each has
    its turn of the palette. ``families`` - the Ug2 mode: a colour is a tube,
    or a level of the only one; without it a colour is a screen voltage.
    ``pen_style`` - of the first series beside the scan, one of
    ``SERIES_PEN_STYLES``. ``markers`` - a marker shape per tube, of
    ``marker_size`` pixels. ``grid_steps`` - what the runs of the series set
    the grid to, of those whose record says it.
    """

    labels: Mapping[int, str] = field(default_factory=dict)
    tubes: Mapping[int, str] = field(default_factory=dict)
    modes: Mapping[int, Optional[str]] = field(default_factory=dict)
    ids: Collection[int] = ()
    models: Collection[int] = ()
    following: Collection[int] = ()
    colors: Optional[Mapping[int, str]] = None
    families: bool = True
    line_width: float = DEFAULT_LINE_WIDTH
    pen_style: int = 0
    markers: bool = False
    marker_size: int = SERIES_MARKER_SIZE
    grid_steps: Mapping[int, GridSteps] = field(default_factory=dict)
    legend_hidden: bool = False

    def name(self, series_id: int) -> str:
        """What a series is called where nothing names its tube."""
        return self.labels.get(series_id) or (
            t("plot.Current_scan") if series_id == 0
            else t("plot.Series_without_a_name", number=series_id))

    def captions(self, style: LineStyle) -> SeriesCaptions:
        """What the legend lines say of them, in this ``style``."""
        return series_captions(self.modes, self.tubes, self.labels, style.look.legend_names)


class LinePlot:
    """One plot of lines, by the ``style`` and under the ``filters`` it shares
    with the others.

    ``by_series``, ``by_screen``, ``by_anode`` - the items drawn on it, by the
    series, the screen level and the anode voltage of their curves: whether an
    item is seen is up to all the filters together, and nothing else shows or
    hides one. ``curves`` - every curve its marker may read. ``scale`` - the
    colour scale beside it, made when it is first needed."""

    def __init__(self, widget: pg.PlotWidget, marker: CurveMarker, style: LineStyle,
                 filters: LineFilters, empty_says: str = "") -> None:
        """``empty_says`` - the key of what it says while it is empty; "" -
        nothing: a scan is drawn on it as it goes."""
        self.widget = widget
        self.marker = marker
        self.style = style
        self._filters = filters
        self.labels = CurveLabels(widget)
        self.by_series: Dict[int, List[pg.GraphicsObject]] = {}
        self.by_screen: Dict[float, List[pg.GraphicsObject]] = {}
        self.by_anode: Dict[float, List[pg.GraphicsObject]] = {}
        # What stands over the curves of several series, while any of them is in
        # sight.
        self._over_several: List[Tuple[pg.GraphicsObject, Collection[int]]] = []
        self.curves: List[CurveData] = []
        self.scale: Optional[pg.ColorBarItem] = None
        self._scale_image: Optional[pg.ImageItem] = None
        # The curves are coloured by a scale worth showing.
        self._scaled = False
        # Drawn since the filters were last applied: every curve is in sight.
        self.drawn_anew = False
        # The title without what it says of the data.
        self._bare_title: Optional[str] = None
        self._empty_says = empty_says
        self.note = MiddleNote(widget)
        # What is to be said of the curves over them, by the series and the screen
        # level, and how.
        self.note_on_top = TopNote(widget)
        self.labels.keep_off(self._names_over_the_curves, self.note_on_top.rooms)
        self._told_of: Mapping[Tuple[int, Optional[float]], Collection[float]] = {}
        self._in_words: Callable[[Collection[float]], str] = str
        # The lines the last drawing gave the legend; none before the first.
        self._legend_lines: Optional[List[Tuple[pg.PlotDataItem, str]]] = None

    # ── a drawing ──

    def start_anew(self) -> None:
        """Take off what was drawn, for another drawing."""
        self._take_off()
        self.drawn_anew = True

    def _take_off(self) -> None:
        self.note.hide()
        self._told_of = {}
        self._say_what_is_left()
        self.widget.clear()
        for store in (self.by_series, self.by_screen, self.by_anode, self._over_several):
            store.clear()
        self.labels.clear()
        self.marker.reattach()

    def clear(self) -> None:
        """There is nothing to draw: the plot stands empty, and nothing beside
        it speaks of the curves that were there."""
        self._take_off()
        self.curves = []
        self.stand_empty()
        if self._bare_title is not None:
            self.widget.setTitle(self._bare_title)

    def stand_empty(self, says: str = "") -> None:
        """Nothing beside it speaks of curves, and it says why there are none:
        ``says`` - the key of it; "" - there is no data."""
        self.leave_nothing_beside()
        if says or self._empty_says:
            self.note.say(t(says or self._empty_says))

    def leave_nothing_beside(self) -> None:
        """The curves are gone, and with them what stood beside them: the
        colour scale, the legend with its frame, the labels."""
        self.show_scale(None)
        self.labels.clear()
        self._note_the_legend()
        self.show_legend()

    def put(self, items: Sequence[pg.GraphicsObject], series_id: Optional[int] = None,
            level: Optional[float] = None, ua: Optional[float] = None) -> None:
        """Keep what was drawn under the filters it is hidden by: that of the
        series, of the screen ``level`` and of the anode voltage ``ua``;
        ``None`` - it is not up to that one."""
        for store, key in ((self.by_series, series_id), (self.by_screen, level),
                           (self.by_anode, ua)):
            if key is not None:
                store.setdefault(key, []).extend(items)

    def _names_over_the_curves(self) -> List[LineName]:
        """What the lines of several series are called on the plot."""
        return [item.label for item, _of in self._over_several if item.isVisible()]

    def put_while_any(self, items: Sequence[pg.GraphicsObject], series_ids: Collection[int]) -> None:
        """The same of what is of several series alike: it is seen while the filters
        leave a curve of one of them."""
        self._over_several += [(item, series_ids) for item in items]

    def put_late(self, items: Sequence[pg.GraphicsObject], series_id: int,
                 level: Optional[float]) -> None:
        """The same of items put on the plot after it was drawn: the curves of
        a scan come one by one, and are seen while the filters leave them, like
        any other."""
        self.put(items, series_id, level)
        for item in items:
            item.setVisible(self._filters.keeps_series(series_id)
                            and self._filters.keeps_screen(level))

    def fade(self, is_faint: Callable[[int, float], bool]) -> None:
        """Make the curves of a series at these anode voltages faint, with their
        labels, and the others as they were drawn."""
        def as_strong(series_id: int, ua: float) -> float:
            return TRANSFER_DIM_OPACITY if is_faint(series_id, ua) else _AS_DRAWN

        series_of = {item: series_id for series_id, items in self.by_series.items() for item in items}
        for ua, items in self.by_anode.items():
            for item in items:
                # (a label without a place is hidden by its opacity)
                if not isinstance(item, pg.TextItem):
                    item.setOpacity(as_strong(series_of[item], ua))
        self.labels.draw_as_strong(
            lambda ask: _AS_DRAWN if ask.ua_key is None else as_strong(ask.series_id, ask.ua_key))

    def drawn(self, curves: Sequence[CurveData]) -> None:
        """The curves of a new drawing: the marker reads them all, the filters
        come after."""
        self.curves = list(curves)
        self.marker.set_curves(list(curves))

    def read(self, curves: Sequence[CurveData]) -> None:
        """The curves the marker may read, of all that are on the plot by now:
        those of a scan join them as each is done."""
        self.curves = list(curves)
        self.marker.set_curves(self._filters.curves_in_sight(self.curves))

    def remove_series(self, series_ids: Collection[int]) -> None:
        """Take these series off the plot."""
        items = {item for sid in series_ids for item in self.by_series.pop(sid, [])}
        for item in items:
            self.widget.removeItem(item)
        # (the colour scale stays while a curve coloured by it is left)
        for level, of_level in self.by_screen.items():
            self.by_screen[level] = [item for item in of_level if item not in items]
        self.labels.forget_series(series_ids)
        self.read([curve for curve in self.curves
                   if curve.extra.get("series_id", 0) not in series_ids])
        self.show_what_is_left()

    # ── the filters ──

    def show_what_is_left(self) -> None:
        """Show what every filter leaves and hide the rest."""
        filters = self._filters
        in_sight: Dict[pg.GraphicsObject, bool] = {}
        for store, keeps in ((self.by_series, filters.keeps_series),
                             (self.by_screen, filters.keeps_screen),
                             (self.by_anode, filters.keeps_anode)):
            for key, items in store.items():
                kept = keeps(key)
                for item in items:
                    in_sight[item] = in_sight.get(item, True) and kept
        for item, kept in in_sight.items():
            item.setVisible(kept)
        with_a_curve = self._series_in_sight()
        for item, of_series in self._over_several:
            item.setVisible(not with_a_curve.isdisjoint(of_series))
        self._say_what_is_left()
        if self._empty_says and self.by_series:
            if any(filters.keeps_series(sid) for sid in self.by_series):
                self.note.hide()
            else:
                self.note.say(t(ALL_HIDDEN))
        self.labels.label_those(filters.keeps_ask)
        if self.scale is not None:
            self.scale.setVisible(
                self._scaled and any(in_sight[item] for items in self.by_screen.values()
                                     for item in items))
        self._keep_the_legend_to_its_curves()
        # those left share the room anew
        self.labels.lay_out()
        if self.curves:
            self.marker.set_curves(filters.curves_in_sight(self.curves, bool(self.by_anode)))

    def _series_in_sight(self) -> Set[int]:
        """Those the filters leave a curve of: a pentode with none of its screen levels
        ticked has none, ticked itself or not."""
        return {curve.extra.get("series_id", 0)
                for curve in self._filters.curves_in_sight(self.curves, bool(self.by_anode))}

    def say_on_top(self, of_curves: Mapping[Tuple[int, Optional[float]], Collection[float]],
                   in_words: Callable[[Collection[float]], str]) -> None:
        """Say over the curves what is to be told of some of them - those of a series at
        a screen level -, while they are in sight: ``in_words`` makes one line of it
        all."""
        self._told_of, self._in_words = of_curves, in_words
        self._say_what_is_left()

    def _say_what_is_left(self) -> None:
        told = {value for (sid, level), values in self._told_of.items()
                if self._filters.keeps_series(sid) and self._filters.keeps_screen(level) for value in values}
        if told:
            self.note_on_top.say(self._in_words(told))
        else:
            self.note_on_top.hide()

    # ── the labels ──

    def label_curves(self, asks: Sequence[LabelAsk]) -> None:
        """Make the labels the curves of a drawing asked for."""
        if self.style.look.labels:
            self.labels.label_curves(asks, self._make_label, self.style.label_font_pt())

    def _make_label(self, chosen: ChosenLabel) -> pg.TextItem:
        """Make the label chosen for a curve and put it under the filters its
        curve is hidden by."""
        ask = chosen.ask
        label = self._write_label(ask.end, chosen.text, ask.color, bold=chosen.names_level,
                                  rank=chosen.rank)
        self.put([label], ask.series_id, ask.ug2_key, ask.ua_key)
        return label

    def label_one(self, end: Tuple[float, float], text: str, color: Color) -> List[pg.TextItem]:
        """The label of a curve that ends here, put on the plot by itself;
        none where the look has the curves without labels."""
        return [self._write_label(end, text, color)] if self.style.look.labels else []

    def _write_label(self, end: Tuple[float, float], text: str, color: Color,
                     bold: bool = False, rank: Optional[float] = None) -> pg.TextItem:
        """A label is in the colour of its curve - darkened when that is too
        pale to read."""
        return self.labels.add(*end, text, label_ink(pg.mkColor(color).name()), bold=bold, rank=rank,
                               font_pt=self.style.label_font_pt())

    # ── the title and the legend ──

    def title(self, title: str, what: str, of_the_data: str = "",
              screens: Sequence[float] = ()) -> None:
        """Title the plot (:meth:`LineStyle.title`). What is said there of the
        data on it - ``of_the_data``, the title with it; ``screens`` - is said
        until the plot is cleared: over the curves of the next run it would be
        a voltage they were not taken at."""
        self._bare_title = self.style.title(title, what)
        self.widget.setTitle(self.style.title(of_the_data or title, what, screens))

    def legend(self) -> pg.LegendItem:
        """The legend of the plot, made ready for the lines of a drawing: a
        legend hands its text size to the lines added after the size was set,
        so it is set before the first of them."""
        legend = styled_legend(self.widget.getPlotItem())
        legend.setLabelTextSize(f"{self.style.look.font_pt}pt")
        return legend

    def finish_legend(self, hidden: bool = False) -> None:
        """Stand the legend in the corner the look names and show it - or not,
        where the user switched the legends off (``hidden``) or the drawing
        left it without a line. The labels of the curves keep off it."""
        self.style.legends_hidden = hidden
        self._note_the_legend()
        legend = self.widget.getPlotItem().legend
        if legend is None:
            return
        place_legend(legend, self.style.look.legend_corner)
        self.show_legend()
        self.labels.avoid(legend)

    def show_legend(self) -> None:
        """Show the legend - unless the user has switched the legends off, or
        it has no line: that is an empty frame."""
        legend = self.widget.getPlotItem().legend
        if legend is not None:
            legend.setVisible(not self.style.legends_hidden and bool(legend.items))

    def _note_the_legend(self) -> None:
        legend = self.widget.getPlotItem().legend
        self._legend_lines = [] if legend is None else [
            (sample.item, label.text) for sample, label in legend.items]

    def _keep_the_legend_to_its_curves(self) -> None:
        """The legend names what is in sight: the line of a tube that was
        hidden stood on with the mark of a hidden curve, and was gone after
        the next drawing."""
        legend = self.widget.getPlotItem().legend
        if legend is None or self._legend_lines is None:
            return
        left = [(item, text) for item, text in self._legend_lines
                if item.scene() is not None and item.isVisible()]
        if [sample.item for sample, _label in legend.items] != [item for item, _text in left]:
            legend.clear()
            for item, text in left:
                legend.addItem(item, text)
        self.show_legend()

    # ── the colour scale ──

    def show_scale(self, color_range: Optional[ColorRange]) -> None:
        """Show the scale of the screen voltages the curves are coloured by -
        and none beside curves that are not (``None``), or are of one voltage
        alone: there is no figure on it."""
        self._scaled = color_range is not None and color_range[0] < color_range[1]
        if not self._scaled:
            if self.scale is not None:
                self.scale.hide()
            return
        if self.scale is None:
            self._scale_image = pg.ImageItem()
            self._scale_image.setLevels(color_range)
            # not interactive: its handles would move the scale away
            # from the colours the curves are drawn in
            self.scale = pg.ColorBarItem(values=color_range, colorMap=self.style.ug2_cmap,
                                         label=t('plot.Ug2_V'), interactive=False)
            self.scale.setImageItem(self._scale_image, insert_in=self.widget.getPlotItem())
            # (it was not there when the size of the texts was chosen)
            size = self.style.label_font_pt()
            if size is not None:
                _write_scale(self.scale, size)
        else:
            # the map may be another than the one the scale was made
            # with: the look can leave its light end out
            self.scale.setColorMap(self.style.ug2_cmap)
            self.scale.setLevels(color_range)
        self.scale.show()

    def recolor_scale(self) -> None:
        """The colour map was chosen anew."""
        if self.scale is not None:
            self.scale.setColorMap(self.style.ug2_cmap)

    # ── the look of the plot itself ──

    def set_grid(self, alpha: Optional[float]) -> None:
        """Draw the grid this dark; ``None`` — no grid."""
        shown = alpha is not None
        self.widget.showGrid(x=shown, y=shown, alpha=alpha if shown else DEFAULT_GRID_ALPHA)

    def write_in(self, point_size: int) -> None:
        """Write the plot in this size: its axes, its colour scale and — a
        step larger — its title. The labels of the curves and the legend take
        the size when they are next made."""
        for name in _AXES_WITH_TEXT:
            write_axis(self.widget.getAxis(name), point_size)
        title = self.widget.getPlotItem().titleLabel
        title.setText(title.text, size=f"{point_size + PLOT_TITLE_EXTRA_PT}pt")
        if self.scale is not None:
            _write_scale(self.scale, point_size)

    def set_grey_preview(self, shown: bool) -> None:
        """Show the plot as a black-and-white printer would give it, or in its
        colours again."""
        item = self.widget.getPlotItem()
        if shown and item.graphicsEffect() is None:
            effect = QGraphicsColorizeEffect()
            effect.setColor(pg.mkColor("k"))
            effect.setStrength(_FULL_STRENGTH)
            item.setGraphicsEffect(effect)
        elif not shown and item.graphicsEffect() is not None:
            item.setGraphicsEffect(None)
