"""The maps of a quantity over the anode and the grid voltages: Ia, Gm, Rp, µ and
Pa of one series at one screen voltage."""
from __future__ import annotations

import html
from dataclasses import dataclass
from typing import Callable, Collection, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF, Qt

from app.heatmap_marker import AuxGrid, HeatmapMarker
from app.plotting.context import RendererContext
from app.plotting.fitted_title import FittedTitle
from app.plotting.legend import screens_text
from app.plotting.middle_note import MiddleNote
from i18n_setup import t
from lm19.curve_data import CURVE_GM, CURVE_IA, CURVE_MU, CURVE_PA, CURVE_RP
from lm19.label_formats import PARTS_SEPARATOR
from lm19.plot_style import (
    COLOR_LIMIT,
    DEFAULT_GRID_ALPHA,
    HEATMAP_LEVEL_PERCENTILES,
    LEGEND_FILL,
    PLOT_PADDING,
)
from lm19.plotting.grids import (
    build_ia_grid,
    build_ia_grid_averaged,
    build_pa_grid,
    cell_edges,
    compute_gm_rp_grids,
    iso_segments,
    percentile_levels,
    raster_cells,
    screen_levels,
    slopes_at_the_centres,
    steps_too_small_to_read,
)

# What the scale of a map says, by the quantity of the map.
_SCALE_LABELS = {CURVE_IA: 'plot.Ia_mA', CURVE_GM: 'plot.Gm_mA_V', CURVE_RP: 'plot.Rp_kOhm',
                 CURVE_MU: 'plot.mu', CURVE_PA: 'plot.Pa_W'}
# ... and its marker: the name of the quantity, its unit, the format of a
# figure.
_READINGS = {CURVE_IA: (CURVE_IA, "mA", ".2f"), CURVE_GM: (CURVE_GM, "mA/V", ".2f"),
             CURVE_RP: (CURVE_RP, "kΩ", ".2f"), CURVE_MU: ("µ", "", ".1f"),
             CURVE_PA: (CURVE_PA, "W", ".3f")}

# ── module local constants ──
# Iso-lines sit above the heatmap image but below Q-point markers
# (overlays.py uses 899-902 for the Q family).
_ISO_CURVE_Z = 850
_UP_TO = "…"                    # from where to where: "0.05…0.5"

# The screen voltage a map is of, by the points it may be of.
SelectSlice = Callable[[List[Dict]], float]
Levels = Tuple[float, float]


def map_levels(ua_vals: Sequence[float], ug1_vals: Sequence[float]) -> Tuple[float, ...]:
    """The voltages the cells of a grid span: from, to along Ua, along Ug1."""
    ua, ug1 = cell_edges(ua_vals), cell_edges(ug1_vals)
    return ua[0], ua[-1], ug1[0], ug1[-1]


@dataclass(frozen=True)
class Picture:
    """What a map shows: ``values`` — a row per grid voltage ``ug1``, a column
    per anode voltage ``ua``; ``frame`` — the measured voltages of the whole
    grid (:func:`map_levels`): Gm, Rp and µ, each with cells of its own, stand
    on one frame side by side.

    A map between two levels has one row of cells, or one column: its size is
    the step between those levels, ``ua_step`` and ``ug1_step``. ``levels`` —
    the ends of the colour scale; without them the image takes its own.
    ``measured`` — the cells that were read, where not all of them were
    (``None`` — nothing to tell of it). ``beside`` — what else the marker reads
    there."""

    values: np.ndarray
    ua: Sequence[float]
    ug1: Sequence[float]
    frame: Tuple[float, ...]
    ua_step: float = 0.0
    ug1_step: float = 0.0
    levels: Optional[Levels] = None
    measured: Optional[np.ndarray] = None
    beside: Sequence[AuxGrid] = ()


class HeatMap:
    """One map: its picture, the scale beside it, the marker that reads it, the
    title that says whose it is — or the note that says why there is none.
    ``quantity`` — what it is a map of: one of ``CURVE_QUANTITIES``."""

    def __init__(self, quantity: str, plot: pg.PlotWidget, image: pg.ImageItem) -> None:
        self.quantity = quantity
        self.plot = plot
        self.image = image
        self.marker = HeatmapMarker(plot, *_READINGS[quantity])
        # The scale, made with the first picture. Without it the map had no
        # value scale at all — readings existed only in hover tooltips
        # and the color mapping silently changed with every autoLevels.
        self.bar: Optional[pg.ColorBarItem] = None
        # The lines drawn over the picture, and their names.
        self.marks: List[pg.GraphicsObject] = []
        self._title: Optional[FittedTitle] = None
        self.note = MiddleNote(plot)
        # The voltages the picture spans; None — the map is blank.
        self.frame: Optional[Tuple[float, ...]] = None
        # The scale is held, and the levels it is held at: autoLevels would
        # otherwise re-stretch the palette per render, making two scans
        # incomparable by color.
        self.locked = False
        self._locked_levels: Optional[Levels] = None

    @property
    def is_of_the_axes(self) -> bool:
        """It stands on the voltage axes of the window whatever is on it."""
        return self.quantity == CURVE_IA

    def configure(self) -> None:
        self.plot.setLabel("left", t('plot.Ug1_V'))
        self.plot.setLabel("bottom", t('plot.Ua_V'))
        self.plot.showGrid(x=True, y=True, alpha=DEFAULT_GRID_ALPHA)

    # ── a picture, or none ──

    def clear(self) -> None:
        """Take the picture off with all that speaks of it. (A value scale next
        to an empty image would keep claiming the previous scan's range.)"""
        self.image.clear()
        self._take_the_marks_off()
        self.marker.clear()
        if self.bar is not None:
            self.bar.hide()

    def show(self, picture: Picture, details: str, cmap: pg.ColorMap) -> None:
        """Draw it: every cell around the voltage it was measured at and of its
        own width; ``details`` — whose map it is and at what screen voltage."""
        self._stand_on(picture.frame)
        self._say(details)
        x_edges = cell_edges(picture.ua, picture.ua_step)
        y_edges = cell_edges(picture.ug1, picture.ug1_step)
        shown = np.asarray(picture.values)[np.ix_(raster_cells(y_edges),
                                                  raster_cells(x_edges))].T
        if picture.levels is None:
            self.image.setImage(shown, autoLevels=True)
        else:
            self.image.setImage(shown, levels=picture.levels)
        self.image.setRect(QRectF(x_edges[0], y_edges[0],
                                  x_edges[-1] - x_edges[0], y_edges[-1] - y_edges[0]))
        self._hold_the_levels()
        self._sync_bar(cmap)
        # (the ends of the colour scale are display contrast only: the hover
        # tooltip reports the computed value)
        self.marker.set_grid(picture.values, picture.ua, picture.ug1)
        if picture.measured is not None:
            # What is left is read between two measured points of a curve —
            # the marker says so there; about a cell without a value it has
            # nothing to say.
            self.marker.set_measured(picture.measured | np.isnan(picture.values))
        self.marker.set_aux_grids(list(picture.beside))

    def blank(self, any_points: bool = False, why: str = "") -> None:
        """A map without a picture says why - there are no points, or they
        do not make one (``why``, where something else is known of it) - on the
        voltage axes of the window. Left on the axes of the data before, or on
        none, an empty map read as a broken one."""
        self.frame = None
        self._say("")
        self.note.say(why or t('plot.Map_too_few_points' if any_points else 'plot.Map_no_data'))

    def _stand_on(self, frame: Tuple[float, ...]) -> None:
        """The map has a picture: its note goes, and the view takes in the
        measured voltages. Drawn anew on the same voltages the view is left as
        it is: the user may have zoomed."""
        self.note.hide()
        known, self.frame = self.frame, frame
        if not self.is_of_the_axes and known != frame:
            self.plot.setRange(xRange=frame[:2], yRange=frame[2:], padding=PLOT_PADDING)

    def _say(self, details: str) -> None:
        """The quantity of the map and, in a line of its own, whose map it is and
        at what screen voltage (``details``). With several tubes on the plots
        nothing else on a map tells it."""
        if self._title is None:
            self._title = FittedTitle(self.plot)
        self._title.say(self._title.made_with + (
            f"<br><small>{html.escape(details)}</small>" if details else ""))

    # ── the scale ──

    def _sync_bar(self, cmap: pg.ColorMap) -> None:
        """Bring the scale to the current levels of the image (display-only:
        interactive=False — the levels are owned by autoLevels / the lock, not
        by dragging)."""
        if self.bar is None:
            self.bar = pg.ColorBarItem(colorMap=cmap, label=t(_SCALE_LABELS[self.quantity]),
                                       interactive=False)
            self.bar.setImageItem(self.image, insert_in=self.plot.getPlotItem())
        levels = self.image.getLevels()
        if levels is not None:
            self.bar.setLevels(tuple(levels))
        self.bar.show()

    def _hold_the_levels(self) -> None:
        """A drawing has given the picture levels of its own: those it is held
        at come back. A map that had no data when the scale was locked is held
        at those of the first picture."""
        if not self.locked:
            return
        if self._locked_levels is None:
            self._capture_the_levels()
        else:
            self.image.setLevels(self._locked_levels)

    def _capture_the_levels(self) -> None:
        levels = self.image.getLevels() if self.image.image is not None else None
        if levels is not None:
            self._locked_levels = tuple(levels)

    def lock_scale(self, locked: bool) -> None:
        """Hold the colours at the CURRENT levels (two scans become
        color-comparable), or let them follow the data from the next drawing
        on."""
        self.locked = locked
        self._locked_levels = None
        if locked:
            self._capture_the_levels()

    # ── what is drawn over it ──

    def draw_a_limit(self, picture: Picture, level: float, name: str) -> None:
        """Draw where the map holds this ``level``, and its ``name`` in the
        corner, on a fill of its own: dark red on the violet of a cold corner
        of the map cannot be read."""
        self._draw_iso_line(picture, level)
        label = pg.TextItem(name, color=COLOR_LIMIT, anchor=(1, 0), fill=pg.mkBrush(*LEGEND_FILL))
        label.setPos(max(picture.ua), min(picture.ug1))
        self.plot.addItem(label, ignoreBounds=True)
        self.marks.append(label)

    def _draw_iso_line(self, picture: Picture, level: float) -> None:
        """The line runs only through cells whose nodes all carry data
        (:func:`iso_segments`); a map with none of those crossing the
        level gets no line. Between two nodes it stands where the level
        falls between their voltages, whatever the step between them."""
        ends = iso_segments(picture.values, level).reshape(-1, 2)
        if not len(ends):
            return
        xs = np.interp(ends[:, 1], np.arange(len(picture.ua)), picture.ua)
        ys = np.interp(ends[:, 0], np.arange(len(picture.ug1)), picture.ug1)
        iso = pg.PlotCurveItem(
            xs, ys, connect="pairs",
            pen=pg.mkPen(COLOR_LIMIT, width=2, style=Qt.PenStyle.DashLine))
        iso.setZValue(_ISO_CURVE_Z)
        self.plot.addItem(iso, ignoreBounds=True)
        self.marks.append(iso)

    def _take_the_marks_off(self) -> None:
        for mark in self.marks:
            self.plot.removeItem(mark)
        self.marks.clear()


# ── the grids the maps show ──

def details_of(whose: str, subset: Sequence[Dict], screenless: bool) -> str:
    """``whose`` the map is and the screen voltage its points were taken at -
    theirs, whatever level of another tube was asked for."""
    levels = [] if screenless else screen_levels(list(subset))
    return PARTS_SEPARATOR.join(
        part for part in (whose, screens_text(levels) if levels else "") if part)


def current_map(subset: List[Dict], ctx: RendererContext) -> Optional[Picture]:
    """The anode current; ``None`` — the points make no map."""
    grid = build_ia_grid_averaged(subset, ctx.ug1_cluster_thr, ctx.ua_cluster_thr)
    if grid is None:
        return None
    ua, ug1 = grid["ua_vals"], grid["ug1_vals"]
    return Picture(grid["ia_grid"], ua, ug1, map_levels(ua, ug1), measured=grid["measured"])


def slope_maps(subset: List[Dict], ctx: RendererContext) -> Tuple[Dict[str, Picture], str]:
    """The maps of Gm, Rp and µ the points make, by their quantity; each with the
    current the slope is read at. And why a good part of the last two is blank;
    "" - it is not."""
    grid = build_ia_grid(subset, ctx.ug1_cluster_thr, ctx.ua_cluster_thr)
    if grid is None:
        return {}, ""
    ua, ug1, ia = grid["ua_vals"], grid["ug1_vals"], grid["ia_grid"]
    ua_mid = [(one + following) / 2.0 for one, following in zip(ua, ua[1:])]
    ug1_mid = [(one + following) / 2.0 for one, following in zip(ug1, ug1[1:])]
    ua_step, ug1_step = ua[1] - ua[0], ug1[1] - ug1[0]
    frame = map_levels(ua, ug1)
    current: AuxGrid = (*_READINGS[CURVE_IA], ia, ua, ug1)

    gm, rp = (np.abs(slope) for slope in compute_gm_rp_grids(
        ua, ug1, ia, grid["measured"], coarse_from_ma=grid["coarse_from_ma"]))
    gm_mid, rp_mid = slopes_at_the_centres(
        ua, ug1, ia, grid["measured"], coarse_from_ma=grid["coarse_from_ma"])
    mu = gm_mid * rp_mid
    # (The scales of Rp and µ run between percentiles of the map; the image
    # holds the values as computed.)
    maps = {
        CURVE_GM: Picture(gm, ua, ug1_mid, frame, ug1_step=ug1_step, beside=[current]),
        CURVE_RP: Picture(rp, ua_mid, ug1, frame, ua_step=ua_step,
                        levels=percentile_levels(rp, HEATMAP_LEVEL_PERCENTILES),
                        beside=[current]),
        # (Gm and Rp are those mu is the product of, not those of
        # the nearest cells of their own maps)
        CURVE_MU: Picture(mu, ua_mid, ug1_mid, frame, ua_step=ua_step, ug1_step=ug1_step,
                        levels=percentile_levels(mu, HEATMAP_LEVEL_PERCENTILES),
                        beside=[(*_READINGS[CURVE_GM], gm_mid, ua_mid, ug1_mid),
                                (*_READINGS[CURVE_RP], rp_mid, ua_mid, ug1_mid), current])}
    return ({quantity: picture for quantity, picture in maps.items()
             if not np.all(np.isnan(picture.values))},
            why_no_slope(steps_too_small_to_read(ua, ia, grid["measured"], grid["coarse_from_ma"])))


def why_no_slope(steps_ma: Collection[float]) -> str:
    """... in words, by the steps of the current too small to read one; "" - there
    are none."""
    if not steps_ma:
        return ""
    ends = dict.fromkeys((min(steps_ma), max(steps_ma)))
    return t("plot.Slope_unread", step=_UP_TO.join(f"{step:g}" for step in ends))


def power_map(subset: List[Dict], ctx: RendererContext) -> Optional[Picture]:
    """The anode power, watts; ``None`` — the points make no map."""
    grid = build_pa_grid(subset, ctx.ug1_cluster_thr, ctx.ua_cluster_thr)
    if grid is None:
        return None
    ua, ug1 = grid["ua_vals"], grid["ug1_vals"]
    ia = build_ia_grid(subset, ctx.ug1_cluster_thr, ctx.ua_cluster_thr)
    return Picture(
        grid["pa_grid"], ua, ug1, map_levels(ua, ug1), measured=grid["measured"],
        beside=[] if ia is None else [
            (*_READINGS[CURVE_IA], ia["ia_grid"], ia["ua_vals"], ia["ug1_vals"])])
