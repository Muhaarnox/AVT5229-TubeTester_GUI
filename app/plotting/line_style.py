"""How the plots of lines are drawn, by the look the user chose for them: the
colours of the tubes and of the screen voltages, the symbols of the points, the
words of the labels and of the titles."""
from __future__ import annotations

from typing import Collection, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor

from app.plotting.curve_labels import labelled_title
from app.plotting.legend import screens_text
from i18n_setup import t
from lm19.label_formats import PARTS_SEPARATOR, curve_end_label
from lm19.plot_look import LABEL_DETAIL_NAMED, PlotLook
from lm19.plot_style import (
    MARKER_OUTLINE_WIDTH,
    PRINT_SCALE_KEPT_SHARE,
    PRINT_SCALE_STOPS,
    SERIES_PALETTE,
    colors_off_the_scale,
    tube_colors,
)

# The screen voltages a colour map spans, the lowest and the highest.
ColorRange = Tuple[float, float]
Color = Union[str, QColor]

# The dots of the measured points of a scan.
SCAN_SYMBOL = "o"
# The line styles tubes shown together are told apart by, in the order
# of the series; the "Overlay" combo picks from them by index.
SERIES_PEN_STYLES = (
    Qt.PenStyle.SolidLine,
    Qt.PenStyle.DashLine,
    Qt.PenStyle.DotLine,
    Qt.PenStyle.DashDotLine,
)


def places_of_tubes(series_ids: Collection[int],
                    models: Collection[int] = ()) -> Dict[int, int]:
    """The place of each measured series among all that are on the plots, the
    current scan first: its line style and its marker go by it, on every plot
    of lines alike. A fitted model has none: it is drawn in a line of its own
    kind."""
    measured = sorted(sid for sid in set(series_ids) if sid not in models)
    return {sid: place for place, sid in enumerate(measured)}


def pen_style_of(series_id: int, place: Optional[int], first: int) -> Qt.PenStyle:
    """The style of the lines of a series by its ``place``
    (:func:`places_of_tubes`): the current scan solid, the others in turn from
    the one the user chose for the ``first`` of them, a model — it has no
    place — dashed."""
    if place is None:
        return Qt.PenStyle.DashLine
    return SERIES_PEN_STYLES[0 if series_id == 0 else (first + place) % len(SERIES_PEN_STYLES)]


def _without_light_end(cmap: pg.ColorMap) -> pg.ColorMap:
    """A colour map without its light end: the same colours from the
    dark end up to the share a print keeps."""
    stops = np.linspace(0.0, 1.0, PRINT_SCALE_STOPS)
    colors = [cmap.map(stop * PRINT_SCALE_KEPT_SHARE,
                       mode="qcolor").getRgb() for stop in stops]
    return pg.ColorMap(stops, colors)


class LineStyle:
    """What the plots of lines are drawn by. The three of them share one: the
    "View" window, the list of the colour maps and the button of the legends
    are for all.

    ``look`` — what the user chose in that window; ``palette`` — the colours
    of the tubes; ``cmap`` — the colour map chosen (the one the screen voltages
    are drawn with is :attr:`ug2_cmap`)."""

    def __init__(self) -> None:
        self.look = PlotLook()
        self.palette: List[str] = list(SERIES_PALETTE)
        self.cmap: pg.ColorMap = pg.colormap.get("viridis")
        # Whether the user has switched the legends off.
        self.legends_hidden = False
        self._cut: Optional[Tuple[pg.ColorMap, pg.ColorMap]] = None

    def take(self, look: PlotLook) -> None:
        self.look = look
        self.palette = look.palette()

    # ── colours ──

    @property
    def ug2_cmap(self) -> pg.ColorMap:
        """The colour map the screen voltages are drawn with: the one
        chosen, or — where the look asks — the one chosen without its
        light end."""
        if not self.look.scale_cut:
            return self.cmap
        if self._cut is None or self._cut[0] is not self.cmap:
            self._cut = (self.cmap, _without_light_end(self.cmap))
        return self._cut[1]

    def screen_color(self, ug2: float, color_range: ColorRange) -> QColor:
        """Colour of a screen voltage on the colour map."""
        low, high = color_range
        norm = 0.0 if high == low else (ug2 - low) / (high - low)
        return self.ug2_cmap.map(norm, mode="qcolor")

    def turn_of_the_palette(self, index: int) -> str:
        return self.palette[index % len(self.palette)]

    def tube_colors(self, series_ids: Collection[int],
                    given: Optional[Dict[int, str]]) -> Dict[int, str]:
        """The colour of each series: the one given with it, else its turn of
        the palette."""
        return tube_colors(series_ids, given, self.palette)

    def off_the_scale(self, colors: Dict[int, str], tubes: Collection[int],
                      screens: Collection[float], color_range: ColorRange) -> Dict[int, str]:
        """``colors`` with those of the ``tubes`` without a screen kept off the
        colours of the ``screens`` beside them."""
        return colors_off_the_scale(colors, sorted(tubes), [
            self.screen_color(level, color_range).name() for level in sorted(set(screens))],
            self.palette)

    # ── symbols ──

    def point_sizes(self, size: int, count: int) -> Union[int, List[int]]:
        """The sizes of the symbols of a curve of ``count`` points: one
        size for all, or — where the look asks for a symbol at every
        N-th point only — a size per point, nothing between."""
        every = self.look.marker_every
        if every <= 1 or not size:
            return size
        return [size if index % every == 0 else 0 for index in range(count)]

    def hollow(self, tube_markers: bool) -> bool:
        """The symbols of a curve are drawn hollow: the look asks for
        hollow markers, and the symbols are the markers of the tubes
        (the plain dots of the measured points stay as they are)."""
        return bool(tube_markers and self.look.marker_hollow)

    def symbol_paint(self, color: Color, tube_markers: bool) -> Dict[str, object]:
        """How the symbols of a curve are painted: filled with the
        colour of the curve, or — hollow — as an outline in it."""
        if self.hollow(tube_markers):
            return {"symbolBrush": None,
                    "symbolPen": pg.mkPen(color, width=MARKER_OUTLINE_WIDTH)}
        return {"symbolBrush": color}

    # ── words ──

    def label_font_pt(self) -> Optional[int]:
        """The text size of a curve label; ``None`` — the size the
        program starts with, that of the application."""
        size = self.look.font_pt
        return None if size == PlotLook().font_pt else size

    def end_label(self, ug1: float, level: Optional[float] = None) -> str:
        """The label of a curve, with the detail the look names and the unit
        of the axes."""
        return curve_end_label(ug1, level, self.look.label_detail, t("common.V"))

    def title(self, title: str, what: str, screens: Sequence[float] = ()) -> str:
        """The title of a line plot: with the screen voltage of its curves
        where nothing else on the plot names it (``screens``), and with the
        note on what its curve labels are while they are bare numbers."""
        if screens:
            title = title + PARTS_SEPARATOR + screens_text(screens)
        if not self.look.labels or self.look.label_detail == LABEL_DETAIL_NAMED:
            return title
        return labelled_title(title, what)
