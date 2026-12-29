"""Plot visual constants: colours, sizes, palettes, rendering defaults.

Pure data — no Qt/pyqtgraph imports.  Safe to import from both ``lm19/``
(logic layer) and ``app/`` (UI layer).

``app/ui_theme.py`` re-exports these so UI modules can pull them from
either path (``from lm19.plot_style import …`` for logic-level code,
``from app.ui_theme import …`` for UI code).
"""


from __future__ import annotations

import math
from typing import Dict, Iterable, Optional, Sequence, Tuple

from lm19.constants import MODEL_TYPE_DEMPWOLF, MODEL_TYPE_KOREN, MODEL_TYPE_REEFMAN

# ── Tube reference: reference model curves on a light background ───
MODEL_PLOT_COLORS = {
    MODEL_TYPE_KOREN: "#1976d2",       # blue
    MODEL_TYPE_REEFMAN: "#2e7d32",     # green
    MODEL_TYPE_DEMPWOLF: "#6a1b9a",    # purple
}
MODEL_PLOT_PA_COLOR = "#d32f2f"        # the Pa max hyperbola
MODEL_PLOT_POINT_COLOR = "#ef6c00"     # the tester's mode
MODEL_PLOT_WIDTH = 2
MODEL_PLOT_POINT_SIZE = 9
# Several tubes, or the user's scans over a model, on one reference plot:
# a colour stands for a grid level, the tubes or scans are told by their
# line or marker. No orange (the tester's points) and no grey (Pa max).
REFERENCE_LEVEL_COLORS = ("#1976d2", "#2e7d32", "#6a1b9a", "#c62828", "#00838f",
                          "#5d4037", "#ad1457", "#827717")
COMPARE_PA_COLOR = "#9e9e9e"
OVERLAY_SCAN_WIDTH = 1
OVERLAY_SCAN_SYMBOL_SIZE = 6
# The points of a computed curve there, and the room a plot leaves above the
# highest of its curves and, for their labels, past the last.
REFERENCE_CURVE_POINTS = 200
REFERENCE_PLOT_HEADROOM = 1.12
REFERENCE_LABEL_ROOM = 1.08

# ── Line rendering ──────────────────────────────────────────────────
DEFAULT_LINE_WIDTH = 2.0
DEFAULT_GRID_ALPHA = 0.3
PLOT_PADDING = 0.05
MODEL_DENSE_SAMPLES = 500       # points per curve for smooth model lines

# ── Series palette (ColorBrewer "Set1") ────────────────────────────
SERIES_PALETTE = [
    "#e41a1c",  # red
    "#377eb8",  # blue
    "#4daf4a",  # green
    "#984ea3",  # purple
    "#ff7f00",  # orange
    "#a65628",  # brown
    # past the first six: tubes shown together must not share a colour
    "#f781bf",  # pink
    "#17a2b8",  # teal
    "#7f8c1f",  # olive
    "#3b3b98",  # indigo
]

# ── Several tubes on one plot ───────────────────────────────────────
# Marker shapes a tube is told by when the user asks for them
# (pyqtgraph symbols), in the order of the legend.
SERIES_MARKERS = ["o", "s", "t", "d", "x"]
# The outline a hollow marker is drawn with, in pixels: thick enough
# for the shape to be read without its fill.
MARKER_OUTLINE_WIDTH = 1.5
# Their size in pixels: what the user starts from and the range the
# size control offers — from a marker a shape can still be read off to
# one that does not hide its curve.
SERIES_MARKER_SIZE = 7
SERIES_MARKER_SIZE_MIN = 3
SERIES_MARKER_SIZE_MAX = 12
# Other colours for the tubes. A set that stays apart for a reader who
# confuses red and green — from "Color Universal Design: the Okabe-Ito
# palette", see DEV_SOURCES_INDEX.md; its pale yellow stands last —
# and greys for a black-and-white print.
SERIES_PALETTE_COLOR_BLIND = [
    "#0072b2", "#d55e00", "#009e73", "#cc79a7", "#e69f00", "#56b4e9",
    "#000000", "#f0e442",
]
SERIES_PALETTE_GREY = ["#000000", "#595959", "#8c8c8c", "#b3b3b3"]
# The grid of a line plot lighter and darker than the usual one
# (DEFAULT_GRID_ALPHA).
GRID_ALPHA_LIGHT = 0.15
GRID_ALPHA_STRONG = 0.6
# The text of the line plots — curve labels, axes, legend — in points:
# what the program starts with and the range the size control offers.
PLOT_FONT_PT = 9
PLOT_FONT_PT_MIN = 7
PLOT_FONT_PT_MAX = 16
# The title of a plot is written this many points larger than its text.
PLOT_TITLE_EXTRA_PT = 2
# The colour maps the heat maps and the screen voltages can be drawn
# with; the first is the one the program starts with.
COLOR_MAPS = ("viridis", "plasma", "inferno", "magma", "cividis")
# The width of a curve the user may ask for, in pixels.
LINE_WIDTH_MIN = 0.5
LINE_WIDTH_MAX = 5.0
# The line styles a tube may be drawn in: solid, dashed, dotted,
# dash-dot.
SERIES_PEN_STYLE_COUNT = 4
# The dash patterns the screen levels of a plot are told by where a colour is
# a tube, in widths of the line: a line, a gap ... - the first is no pattern,
# a solid line. A power tube is scanned at up to nine screen voltages.
LEVEL_DASHES = (
    (), (5, 3), (1, 2.5), (6, 2.5, 1, 2.5), (6, 2.5, 1, 2.5, 1, 2.5), (13, 4),
    (13, 3, 4, 3), (1, 6), (13, 3, 1, 3, 1, 3, 1, 3), (4, 2, 4, 7),
)
# A plot meant for paper: lines thicker and markers larger than on the
# screen, and the Ug2 colour scale drawn with this share of the colour
# map, counted from its dark end — the light end prints too pale to
# see. The cut map is built of this many stops.
PRINT_LINE_WIDTH = 2.5
PRINT_MARKER_SIZE = 8
PRINT_SCALE_KEPT_SHARE = 0.80
PRINT_SCALE_STOPS = 64
# A legend sample where the colour of the curves says something else
# (their screen voltage): the sample shows the line of the tube only.
COLOR_LEGEND_NEUTRAL = "#303030"
# Shades the screen levels of one tube are drawn in, from a tint of its
# colour (this share of white) to a shade (this share of black).
LEVEL_TINT_SHARE = 0.55
LEVEL_SHADE_SHARE = 0.32
# The legend of the line plots. A sample is wide enough for a dash
# pattern to show and a marker to stand in it; the legend is drawn on a
# filled box with a frame — curves run under it.
LEGEND_SAMPLE_WIDTH_PX = 54
LEGEND_SAMPLE_HEIGHT_PX = 20
LEGEND_FILL = (255, 255, 255, 235)
# Under the name of a line: the grid is paler there, the curves are seen through it.
NAME_FILL = (255, 255, 255, 130)
LEGEND_FRAME_COLOR = "#b0b0b0"
_HEX_CHANNELS = ((1, 3), (3, 5), (5, 7))
_CHANNEL_MAX = 255


def _mixed(color: str, towards: int, share: float) -> str:
    """``color`` ("#rrggbb") moved ``share`` of the way to a channel
    value (0 — black, 255 — white)."""
    channels = [int(color[a:b], 16) for a, b in _HEX_CHANNELS]
    return "#" + "".join(
        f"{round(c + (towards - c) * share):02x}" for c in channels)


def level_shades(base: str, count: int) -> list:
    """``count`` shades of ``base`` ("#rrggbb"), light to dark, for the
    levels of one tube in rising order; the colour itself for one."""
    if count <= 1:
        return [base]
    light = _mixed(base, _CHANNEL_MAX, LEVEL_TINT_SHARE)
    dark = _mixed(base, 0, LEVEL_SHADE_SHARE)
    return [_blend(light, dark, index / (count - 1))
            for index in range(count)]


def _blend(first: str, second: str, share: float) -> str:
    """The colour ``share`` of the way from ``first`` to ``second``."""
    one = [int(first[a:b], 16) for a, b in _HEX_CHANNELS]
    two = [int(second[a:b], 16) for a, b in _HEX_CHANNELS]
    return "#" + "".join(
        f"{round(p + (q - p) * share):02x}" for p, q in zip(one, two))


def tube_colors(series_ids: Iterable[int], given: Optional[Dict[int, str]],
                palette: Sequence[str] = tuple(SERIES_PALETTE)
                ) -> Dict[int, str]:
    """The colour of each series where a colour stands for a tube.

    A series shown beside the current scan (any id but 0) takes the
    colour given with it, else its turn of the palette; the current
    scan (id 0) takes the colour given with it, else the first colour
    of the palette no other series holds."""
    ids = sorted(set(series_ids))
    given = given or {}
    colors: Dict[int, str] = {}
    for turn, series_id in enumerate(sid for sid in ids if sid != 0):
        colors[series_id] = (given.get(series_id)
                             or palette[turn % len(palette)])
    if 0 in ids:
        taken = {str(color).lower() for color in colors.values()}
        colors[0] = given.get(0) or next(
            (color for color in palette if color.lower() not in taken),
            palette[0])
    return colors


# Two colours are taken for one another on a line two pixels wide when they are
# nearer than this (CIE 1976: the distance between them in L*a*b*).
COLORS_ALIKE_WITHIN = 28.0
# The white the colours of a screen are told by (D65), and where the curve of
# lightness goes over into a line.
_WHITE_XYZ = (0.95047, 1.0, 1.08883)
_LAB_LINE_BELOW = (6.0 / 29.0) ** 3


def _lab(color: str) -> Tuple[float, float, float]:
    """A colour ("#rrggbb") as the eye tells it: lightness, green to red,
    blue to yellow."""
    red, green, blue = (
        share / 12.92 if share <= 0.04045 else ((share + 0.055) / 1.055) ** 2.4
        for share in (int(color[a:b], 16) / _CHANNEL_MAX for a, b in _HEX_CHANNELS))
    x, y, z = (value / white for value, white in zip((
        0.4124 * red + 0.3576 * green + 0.1805 * blue,
        0.2126 * red + 0.7152 * green + 0.0722 * blue,
        0.0193 * red + 0.1192 * green + 0.9505 * blue), _WHITE_XYZ))
    x, y, z = (value ** (1.0 / 3.0) if value > _LAB_LINE_BELOW
               else value * 841.0 / 108.0 + 4.0 / 29.0 for value in (x, y, z))
    return 116.0 * y - 16.0, 500.0 * (x - y), 200.0 * (y - z)


def colors_alike(one: str, other: str) -> bool:
    """Whether two colours of lines are taken for one another."""
    return math.dist(_lab(one), _lab(other)) < COLORS_ALIKE_WITHIN


def colors_off_the_scale(colors: Dict[int, str], tubes: Iterable[int], scale: Sequence[str],
                         palette: Sequence[str] = tuple(SERIES_PALETTE)) -> Dict[int, str]:
    """``colors`` for a plot where a colour is a screen voltage (``scale`` -
    the colours of those on it) and the ``tubes`` without a screen keep one of
    their own: a colour that passes for a voltage gives way to the first of
    the palette that does not and that no other tube has. (One tube in two
    connections: the triode was of the colour of the pentode at 200 V.)"""
    apart = dict(colors)
    for series_id in tubes:
        if any(colors_alike(apart[series_id], level) for level in scale):
            held = {str(color).lower() for sid, color in apart.items() if sid != series_id}
            apart[series_id] = next(
                (color for color in palette if color.lower() not in held
                 and not any(colors_alike(color, level) for level in scale)), apart[series_id])
    return apart


# The text of a curve label is written in the colour of its curve. A
# pale colour draws a line well and a text badly — on a white ground,
# and all the more on a black-and-white print: a colour lighter than
# this (lightness of the HSL model, 0…1) is darkened by this share of
# black before a label is written in it.
LABEL_INK_MAX_LIGHTNESS = 0.55
LABEL_INK_SHADE_SHARE = 0.38


def label_ink(color: str) -> str:
    """The colour ("#rrggbb") a label of a curve of ``color`` is
    written in: the colour itself, darkened when it is pale."""
    channels = [int(color[a:b], 16) for a, b in _HEX_CHANNELS]
    lightness = (max(channels) + min(channels)) / (2.0 * _CHANNEL_MAX)
    if lightness <= LABEL_INK_MAX_LIGHTNESS:
        return color
    return _mixed(color, 0, LABEL_INK_SHADE_SHARE)

# Canonical Ia/Ig2 series colours (``app/ui_theme.py`` hands them on).
COLOR_IA = SERIES_PALETTE[1]    # blue — anode current
COLOR_IG2 = SERIES_PALETTE[0]   # red — screen current

# ── Overlay / annotation colours ────────────────────────────────────
COLOR_LIMIT = "#cc0000"           # red — Pa_max, Ua_max, Ia_max limits
COLOR_PG2 = "#ff8c00"             # orange — over Pg2_max: the points and the region
COLOR_PG2_INK = "#a85c00"         # ... and the words over it
COLOR_LOAD_LINE = "#0066cc"       # blue — load line, intersections
COLOR_QPOINT = "#cc0000"          # red — Q-point marker + label
COLOR_SWING = "#ff8c00"           # orange — swing endpoints, range shading
COLOR_ZONE = "#888888"            # gray — zone rect, crosshair, zero-ref lines
COLOR_PLOT_NOTE = "#555555"       # dark gray — a note written on an empty plot
# Alpha tints (0–255) of the colours above: the marker of a Q-point is
# COLOR_LOAD_LINE, the zone over a limit COLOR_LIMIT.
LOAD_LINE_MARKER_ALPHA = 220      # Q-point cross marker fill
LOAD_LINE_HALO_ALPHA = 120        # Q-point crosshair lines
# Dashed model UL family of the working line.
WORKING_LINE_FAMILY_ALPHA = 110
DANGER_FILL_ALPHA = 25            # Pa/Ua/Ia over-limit zone fill

# ── Heatmap colour scale ────────────────────────────────────────────
# Ends of the colour scale of the Rp and mu maps, percentiles of the
# map's values: both grow without bound towards cut-off, and a scale
# stretched to the largest value leaves the working region one colour.
# Values past the ends are drawn in the end colours.
HEATMAP_LEVEL_PERCENTILES = (5.0, 95.0)

# ── Heatmap tooltip ─────────────────────────────────────────────────
COLOR_TOOLTIP_BG = "#ffffcc"      # light yellow background
COLOR_TOOLTIP_BORDER = "#999999"  # medium gray border
COLOR_TOOLTIP_TEXT = "#000000"    # black text — tooltip bg is fixed light,
                                  # so its text must not follow the palette
TOOLTIP_FONT_PX = 11              # marker/heatmap/amp tooltip text size

# ── Amplifier-tab curves (THD, gain, Zout, Pa) ──────────────────────
COLOR_HD4 = "#cc77ff"             # purple — HD4 curve
COLOR_HD5 = "#77ccff"             # light blue — HD5 curve
COLOR_GAIN = "#ffcc44"            # amber — Gain curve
COLOR_ZOUT = "#44cccc"            # teal — Zout curve
COLOR_PA = "#ff6644"              # red-orange — Pa curve
COLOR_OPT_PARETO = "#00ccff"      # cyan — Pareto-front markers in optimizer

# -- Transfer tab (Ua filter) ----------------------------------------
# Ua slices outside the working-line swing are dimmed so the eye
# catches the working region at once; the dynamic intersection curve
# is bold with a white underlay, else it merges with the static
# slice family.
TRANSFER_DIM_OPACITY = 0.27       # of an out-of-swing slice and its label
LOAD_LINE_CURVE_MIN_WIDTH = 3.0   # dynamic transfer curve minimum pen width
LOAD_LINE_HALO_EXTRA_W = 2.0      # halo underlay extra width vs main pen
COLOR_CURVE_HALO = "#ffffff"      # halo/underlay stroke behind accent curves
# PP composite transfer curve (magenta — not from SERIES_PALETTE, to
# stand off the slice family; blue is taken by the dynamic SE curve).
COLOR_PP_COMPOSITE = "#cc00aa"

# ── Marker sizes ────────────────────────────────────────────────────
QPOINT_SIZE = 14                  # Q-point symbol size (all plots)

# ── Plot annotation fonts (pt) ──────────────────────────────────────
PLOT_LABEL_FONT_PT = 9            # bold Q / load-line / PP-composite labels
ISECT_LABEL_FONT_PT = 8           # working-line intersection value labels
TREND_LABEL_FONT_PT = 7           # aging-trend timestamp labels (Compare)
