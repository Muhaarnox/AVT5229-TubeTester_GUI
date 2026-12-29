"""The look of the line plots the user chose ("View" window).

Pure data — no Qt imports. The window builds a :class:`PlotLook` from
its controls, the plot manager hands it to the renderer, the settings
file stores it as a plain dict.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, fields, replace
from typing import Dict, List, Optional

from lm19.plot_style import (
    COLOR_MAPS,
    DEFAULT_GRID_ALPHA,
    DEFAULT_LINE_WIDTH,
    LINE_WIDTH_MAX,
    LINE_WIDTH_MIN,
    SERIES_MARKER_SIZE_MAX,
    SERIES_MARKER_SIZE_MIN,
    SERIES_PEN_STYLE_COUNT,
    GRID_ALPHA_LIGHT,
    GRID_ALPHA_STRONG,
    PLOT_FONT_PT,
    PLOT_FONT_PT_MAX,
    PLOT_FONT_PT_MIN,
    PRINT_LINE_WIDTH,
    PRINT_MARKER_SIZE,
    SERIES_MARKER_SIZE,
    SERIES_PALETTE,
    SERIES_PALETTE_COLOR_BLIND,
    SERIES_PALETTE_GREY,
)

log = logging.getLogger(__name__)

# ── module local constants ──
# How much a curve label says: the number alone, the number with its
# unit, the name of the quantity as well.
LABEL_DETAIL_NUMBER = "number"
LABEL_DETAIL_UNIT = "unit"
LABEL_DETAIL_NAMED = "named"
LABEL_DETAILS = (LABEL_DETAIL_NUMBER, LABEL_DETAIL_UNIT, LABEL_DETAIL_NAMED)

# The colours tubes shown together are drawn in.
TUBE_PALETTE_STANDARD = "standard"
TUBE_PALETTE_COLOR_BLIND = "color_blind"
TUBE_PALETTE_GREY = "grey"
TUBE_PALETTES: Dict[str, List[str]] = {
    TUBE_PALETTE_STANDARD: list(SERIES_PALETTE),
    TUBE_PALETTE_COLOR_BLIND: list(SERIES_PALETTE_COLOR_BLIND),
    TUBE_PALETTE_GREY: list(SERIES_PALETTE_GREY),
}

# How dense the grid of a plot is; ``None`` — no grid.
GRID_OFF = "off"
GRID_LIGHT = "light"
GRID_NORMAL = "normal"
GRID_STRONG = "strong"
GRID_ALPHAS: Dict[str, Optional[float]] = {
    GRID_OFF: None,
    GRID_LIGHT: GRID_ALPHA_LIGHT,
    GRID_NORMAL: DEFAULT_GRID_ALPHA,
    GRID_STRONG: GRID_ALPHA_STRONG,
}

# The corner of a plot its legend stands in.
CORNER_TOP_LEFT = "top_left"
CORNER_TOP_RIGHT = "top_right"
CORNER_BOTTOM_LEFT = "bottom_left"
CORNER_BOTTOM_RIGHT = "bottom_right"
LEGEND_CORNERS = (CORNER_TOP_LEFT, CORNER_TOP_RIGHT, CORNER_BOTTOM_LEFT,
                  CORNER_BOTTOM_RIGHT)

# The looks set in one click.
PRESET_SCREEN = "screen"
PRESET_PRINT_COLOR = "print_color"
PRESET_PRINT_BW = "print_bw"
LOOK_PRESETS = (PRESET_SCREEN, PRESET_PRINT_COLOR, PRESET_PRINT_BW)

# A marker at every N-th measured point, N up to this.
MARKER_EVERY_MAX = 10

# The choices a settings file neither keeps nor gives back.
_NOT_KEPT = ("grey_preview",)
# The choices a preset does not speak of: they stay as they were.
_LEFT_BY_A_PRESET = ("marker_hollow", "legend_corner", "legend_names",
                     "font_pt", "grey_preview")
# The choices a report takes from the preset of its print; the rest of
# the look stays the user's.
_TAKEN_BY_A_PRINT = ("scale_cut", "tube_palette")
# The defaults of the "View" window have a config file of their own —
# the one the program writes, ``config/view.json``. The fields of the
# application config that hold them carry the prefix of that file:
# ``view_grid`` is its key ``grid``.
CONFIG_PREFIX = "view_"
CONFIG_LABEL = "view"


@dataclass(frozen=True)
class PlotLook:
    """What the user chose of the look of the 2D, Transfer and Curves
    plots.

    ``labels`` — the curves carry labels at their ends; ``label_detail``
    — how much a label says (:data:`LABEL_DETAILS`); ``label_levels`` —
    the top curve of a screen level names the level where no colour
    scale does. ``marker_every`` — a symbol stands at every N-th
    measured point. ``marker_hollow`` — the markers of the tubes are
    drawn as outlines, the curve showing through. ``scale_cut`` — the Ug2 colour scale is drawn
    without its light end. ``tube_palette`` — the colours of the tubes
    (:data:`TUBE_PALETTES`). ``grid`` — the density of the grid
    (:data:`GRID_ALPHAS`). ``legend_corner`` — where the legend stands
    (:data:`LEGEND_CORNERS`); ``legend_names`` — a legend line carries
    the name of the measurement after the tube. ``font_pt`` — the size
    of the labels, the axes and the legend text. ``grey_preview`` — the
    plots are shown as a black-and-white printer would give them.
    """
    labels: bool = True
    label_detail: str = LABEL_DETAIL_NUMBER
    label_levels: bool = True
    marker_every: int = 1
    marker_hollow: bool = False
    scale_cut: bool = False
    tube_palette: str = TUBE_PALETTE_STANDARD
    grid: str = GRID_NORMAL
    legend_corner: str = CORNER_TOP_LEFT
    legend_names: bool = False
    font_pt: int = PLOT_FONT_PT
    grey_preview: bool = False

    def palette(self) -> List[str]:
        """The colours of the tubes."""
        return list(TUBE_PALETTES[self.tube_palette])

    def grid_alpha(self) -> Optional[float]:
        """The opacity of the grid lines; ``None`` — no grid."""
        return GRID_ALPHAS[self.grid]

    def tubes_follow_their_table(self) -> bool:
        """The colours a series brings with it (those of the Compare
        table) are used: they are chosen against the standard palette,
        and another palette is asked for to replace them."""
        return self.tube_palette == TUBE_PALETTE_STANDARD

    def to_settings(self) -> Dict[str, object]:
        """The look as a file keeps it: all of it but the preview in
        greys — a switch for a look at the plots, and a window that
        opened grey would read as broken."""
        kept = asdict(self)
        for name in _NOT_KEPT:
            del kept[name]
        return kept

    @classmethod
    def from_settings(cls, stored: object) -> "PlotLook":
        """The look read back from a file: what is missing, of another
        type or outside its vocabulary keeps its default (a file
        edited by hand, written by an older or a newer version)."""
        default = cls()
        if not isinstance(stored, dict):
            return default
        values: Dict[str, object] = {}
        for item in fields(cls):
            value = stored.get(item.name, getattr(default, item.name))
            wanted = type(getattr(default, item.name))
            if type(value) is not wanted or item.name in _NOT_KEPT:
                value = getattr(default, item.name)
            values[item.name] = value
        look = cls(**values)
        return cls(**{
            **values,
            "label_detail": (look.label_detail
                             if look.label_detail in LABEL_DETAILS
                             else default.label_detail),
            "tube_palette": (look.tube_palette
                             if look.tube_palette in TUBE_PALETTES
                             else default.tube_palette),
            "grid": look.grid if look.grid in GRID_ALPHAS else default.grid,
            "legend_corner": (look.legend_corner
                              if look.legend_corner in LEGEND_CORNERS
                              else default.legend_corner),
            "marker_every": min(max(look.marker_every, 1), MARKER_EVERY_MAX),
            "font_pt": min(max(look.font_pt, PLOT_FONT_PT_MIN),
                           PLOT_FONT_PT_MAX),
        })


@dataclass(frozen=True)
class LookPreset:
    """A look set in one click: the choices of :class:`PlotLook` it
    names and, beside them, the line width and the tube markers."""
    line_width: float
    markers: bool
    marker_size: int
    look: PlotLook

    def over(self, shown: PlotLook) -> PlotLook:
        """The look this preset makes of the look it is laid over: the
        choices the preset names, and what it does not speak of — the
        legend, the text size, the preview in greys — as they were."""
        return replace(self.look, **{
            name: getattr(shown, name) for name in _LEFT_BY_A_PRESET})

    def for_print(self, shown: PlotLook) -> PlotLook:
        """The look a report is drawn in for the print this preset is
        for: the look the user set, with only what a print needs taken
        from the preset — the tubes in its colours and the Ug2 colour
        scale cut as it cuts it. Labels, grid, legend and text size are
        the user's."""
        return replace(shown, **{
            name: getattr(self.look, name) for name in _TAKEN_BY_A_PRINT})


@dataclass(frozen=True)
class ViewDefaults:
    """What the "View" window opens with and its reset returns to: the
    look and, beside it, the controls of the window that are not part
    of the look. The program's own unless the config says otherwise
    (:func:`view_defaults`)."""
    look: PlotLook = PlotLook()
    line_width: float = DEFAULT_LINE_WIDTH
    overlay_style: int = 0
    markers: bool = False
    marker_size: int = SERIES_MARKER_SIZE
    colormap: str = COLOR_MAPS[0]

    def to_config(self) -> Dict[str, object]:
        """The defaults as fields of the application config: the
        reverse of :func:`view_defaults`. The preview in greys is no
        default and is left out."""
        values: Dict[str, object] = {
            CONFIG_PREFIX + name: value
            for name, value in self.look.to_settings().items()}
        values.update({
            CONFIG_PREFIX + item.name: getattr(self, item.name)
            for item in fields(self) if item.name != "look"})
        return values


def view_defaults(config: object) -> ViewDefaults:
    """The defaults of the "View" window as the application config
    gives them (its fields ``view_*``, read from ``config/view.json``).

    A value outside its vocabulary or its range is not used: the
    program's own default stands in for it, with a WARNING — a file
    edited by hand must not pass a typo for a choice."""
    own = ViewDefaults()

    def stored(name: str) -> object:
        return getattr(config, CONFIG_PREFIX + name)

    def refused(name: str, value: object, used: object) -> None:
        log.warning("config/%s.json: %s = %r is not usable — %r is used",
                    CONFIG_LABEL, name, value, used)

    def usable(name: str, value: object, fits: bool) -> object:
        if fits:
            return value
        used = getattr(own, name)
        refused(name, value, used)
        return used

    choices = {item.name: stored(item.name) for item in fields(PlotLook)
               if item.name not in _NOT_KEPT}
    look = PlotLook.from_settings(choices)
    for name, value in choices.items():
        if getattr(look, name) != value:
            refused(name, value, getattr(look, name))
    width = stored("line_width")
    style = stored("overlay_style")
    size = stored("marker_size")
    colormap = stored("colormap")
    return ViewDefaults(
        look=look,
        line_width=usable("line_width", width,
                          LINE_WIDTH_MIN <= width <= LINE_WIDTH_MAX),
        overlay_style=usable("overlay_style", style,
                             0 <= style < SERIES_PEN_STYLE_COUNT),
        markers=bool(stored("markers")),
        marker_size=usable(
            "marker_size", size,
            SERIES_MARKER_SIZE_MIN <= size <= SERIES_MARKER_SIZE_MAX),
        colormap=usable("colormap", colormap, colormap in COLOR_MAPS),
    )


def look_preset(name: str) -> LookPreset:
    """The preset ``name`` (:data:`LOOK_PRESETS`).

    The screen — what the program starts with. A colour print —
    thicker lines, a marker shape per tube, labels with their unit. A
    black-and-white print — the same with the tubes in greys and the
    Ug2 colour scale without its light end, the colours of which a
    printer gives too pale to see."""
    if name == PRESET_PRINT_COLOR:
        return LookPreset(PRINT_LINE_WIDTH, True, PRINT_MARKER_SIZE,
                          PlotLook(label_detail=LABEL_DETAIL_UNIT))
    if name == PRESET_PRINT_BW:
        return LookPreset(
            PRINT_LINE_WIDTH, True, PRINT_MARKER_SIZE,
            PlotLook(label_detail=LABEL_DETAIL_UNIT, scale_cut=True,
                     tube_palette=TUBE_PALETTE_GREY))
    if name == PRESET_SCREEN:
        return LookPreset(DEFAULT_LINE_WIDTH, False, SERIES_MARKER_SIZE,
                          PlotLook())
    raise ValueError(f"unknown look preset: {name!r}")
