"""Centralized UI colors, styles and style thresholds."""

from typing import Dict

from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import QLayout

from lm19.constants import (
    MODEL_TYPE_DEMPWOLF,
    MODEL_TYPE_KOREN,
    MODEL_TYPE_REEFMAN,
    SOURCE_MEASUREMENTS,
    QUALITY_EXCELLENT,
    QUALITY_FAIR,
    QUALITY_GOOD,
    QUALITY_POOR,
    VERDICT_GOOD,
    VERDICT_REPLACE,
    VERDICT_STRONG,
    VERDICT_WEAK,
)
from lm19.plot_style import SERIES_PALETTE as SERIES_PALETTE  # re-export
from lm19.plot_style import COLOR_IA as COLOR_IA  # re-export
from lm19.plot_style import COLOR_IG2 as COLOR_IG2  # re-export
from lm19.plot_style import (
    COLOR_TOOLTIP_BG, COLOR_TOOLTIP_BORDER, COLOR_TOOLTIP_TEXT, TOOLTIP_FONT_PX,
    ISECT_LABEL_FONT_PT, PLOT_LABEL_FONT_PT, TREND_LABEL_FONT_PT,
)


# Application-wide UI font (applied once in app.main.configure_application)
UI_FONT_FAMILY = "Segoe UI"
UI_FONT_SIZE_PT = 9
# Widget-level font tweaks
SOCKET_LABEL_FONT_PT = 28          # LampPanel socket letter (big bold glyph)
LIVE_EMPHASIS_FONT_DELTA_PT = 2    # LivePanel Uh / Ia readouts: base size + delta
AMP_RESULT_TABLE_FONT_PX = 11      # Amp-tab HTML results table (px, inline CSS)
REFERENCE_TABLE_ROW_PX = 21        # a row of the tables of the reference pages

# Layout density constants
MARGIN = 4
SPACING_TIGHT = 3
SPACING_NORMAL = 4
# Between the boxes of the left column of Health: the column takes the whole
# height of the least window, and what is said of the plan gets the rest.
HEALTH_COLUMN_SPACING = 2


def apply_tight(layout: QLayout) -> QLayout:
    """Apply standard tight margins/spacing (groupbox internals, form rows)."""
    layout.setContentsMargins(MARGIN, MARGIN, MARGIN, MARGIN)
    layout.setSpacing(SPACING_TIGHT)
    return layout


def apply_no_margin(layout: QLayout) -> QLayout:
    """Apply zero margins with tight spacing (panel columns inside splitter)."""
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(SPACING_TIGHT)
    return layout

# Generic colors
COLOR_RED = "#d32f2f"
COLOR_GREEN = "#2e7d32"
COLOR_ORANGE = "#ef6c00"
# Amp-tab warnings block / status-bar warning indicator text color
AMP_WARNING_HTML_COLOR = COLOR_ORANGE
COLOR_BLUE = "#1976d2"
COLOR_ACCENT_BLUE = "#0066cc"
COLOR_LIGHT_BLUE = "#2255aa"
COLOR_WHITE = "#ffffff"
COLOR_LIGHT_GRAY = "#eeeeee"
COLOR_MID_GRAY = "#666666"
COLOR_MUTED_TEXT = "#888888"
COLOR_SECONDARY_TEXT = "#555555"

STYLE_SECONDARY_SMALL = f"color: {COLOR_SECONDARY_TEXT}; font-size: 9pt;"

# ── Validation colors (input fields, status labels) ──────────────
COLOR_ERROR_BG = "#ffe6e6"          # light red background
COLOR_WARN_BG = "#fff9c4"           # light yellow background
COLOR_ERROR_TEXT = "#c62828"         # red text
COLOR_WARN_TEXT = "#e65100"          # orange text
COLOR_PREVIEW_TEXT = "#333366"       # muted blue-gray for previews

# ── Reusable style strings ───────────────────────────────────────
STYLE_BOLD = "font-weight: bold;"
STYLE_BOLD_LARGE = "font-weight: bold; font-size: 12pt;"
STYLE_BOLD_LABEL = "font-weight: bold; padding: 4px;"
STYLE_BOLD_LABEL_SM = "font-weight: bold; padding: 2px 4px;"
STYLE_MUTED_SMALL = f"color: {COLOR_MUTED_TEXT}; font-size: 11px;"
STYLE_MUTED_ITALIC = f"color: {COLOR_MUTED_TEXT}; font-style: italic;"
STYLE_ITALIC_PREVIEW = f"color: {COLOR_PREVIEW_TEXT}; font-style: italic;"
# A bar whose figure nobody has confirmed since: the native one keeps its
# bright green even when it is disabled. Without a border: one makes the bar,
# and the group around it, two pixels taller.
COLOR_OLD_BAR = "#b0b0b0"
COLOR_OLD_BAR_EMPTY = "#dddddd"
STYLE_PROGRESS_OLD = (
    f"QProgressBar {{ border: 0px; background: {COLOR_OLD_BAR_EMPTY};"
    f" color: {COLOR_MID_GRAY}; text-align: right; }}"
    f"QProgressBar::chunk {{ background: {COLOR_OLD_BAR}; }}")

# ── Validation state styles ──────────────────────────────────────
STYLE_INPUT_ERROR = f"background-color: {COLOR_ERROR_BG};"
STYLE_INPUT_WARN = f"background-color: {COLOR_WARN_BG};"
STYLE_STATUS_ERROR = f"color: {COLOR_ERROR_TEXT};"
STYLE_STATUS_WARN = f"color: {COLOR_WARN_TEXT};"
STYLE_STATUS_OK = f"color: {COLOR_GREEN};"
# Top-row warning indicator button
STYLE_WARNING_BOLD = f"color: {AMP_WARNING_HTML_COLOR}; font-weight: bold;"
# Load-line info line under the plot tabs
STYLE_LOAD_LINE_INFO = f"color: {COLOR_ACCENT_BLUE}; {STYLE_BOLD_LABEL_SM}"
# Amp-tab rich-text results label
STYLE_RESULTS_LABEL = "QLabel { padding: 4px; }"

# Quality colors
QUALITY_COLORS: Dict[str, str] = {
    VERDICT_STRONG: "#2196F3",
    VERDICT_GOOD: "#4CAF50",
    VERDICT_WEAK: "#FF9800",
    VERDICT_REPLACE: "#F44336",
}

# Amplifier/analysis colors — used on DARK plot backgrounds (pyqtgraph)
COLOR_LEVEL_GOOD = "#4ecdc4"
COLOR_LEVEL_WARN = "#ffe66d"
COLOR_LEVEL_BAD = "#ff6b6b"
COLOR_POUT = "#a29bfe"

# Same status semantics for HTML text on LIGHT QLabel backgrounds.
# Pastel plot colors lack contrast against white; these are darkened for
# readability (≈4.5:1 contrast ratio on white per WCAG AA).
COLOR_LEVEL_GOOD_TEXT = "#0d8b80"   # dark teal
COLOR_LEVEL_WARN_TEXT = "#996600"   # dark amber
COLOR_LEVEL_BAD_TEXT = "#c0392b"    # dark red

# Data source colors for multi-source amplifier overlay
SOURCE_COLORS = {
    SOURCE_MEASUREMENTS: "#55aaff",  # Blue
    MODEL_TYPE_KOREN: "#ffaa00",     # Orange
    MODEL_TYPE_DEMPWOLF: "#55ff55",  # Green
    MODEL_TYPE_REEFMAN: "#ff55ff",   # Magenta
}
SOURCE_COLOR_DEFAULT = "#aaaaaa"


def source_color(source: str) -> str:
    """What the curves and the figures of a source are drawn in."""
    return SOURCE_COLORS.get(source, SOURCE_COLOR_DEFAULT)


# Amplifier style thresholds
THD_GOOD_MAX = 1.0
THD_WARN_MAX = 5.0
BALANCE_GOOD_MAX = 0.5
BALANCE_WARN_MAX = 2.0
PA_RATIO_GOOD_MAX = 0.8
PA_RATIO_WARN_MAX = 1.0
HEADROOM_GOOD_MIN = 2.0
HEADROOM_WARN_MIN = 0.5


# ── Health tab: step row background colors ──────────────────────────
HEALTH_STEP_OP = QColor(230, 255, 230)              # light green
HEALTH_STEP_SRK = QColor(230, 240, 255)             # light blue
HEALTH_STEP_EMISSION_100 = QColor(255, 245, 220)    # light yellow-orange
HEALTH_STEP_EMISSION_80 = QColor(255, 235, 205)     # deeper orange

# ── Health tab: verdict row background colors ───────────────────────
# (the hues of ``QUALITY_COLORS``: a verdict has one colour in every tab)
HEALTH_VERDICT_STRONG_BG = QColor(210, 230, 255)    # light blue
HEALTH_VERDICT_GOOD_BG = QColor(220, 245, 220)      # light green
HEALTH_VERDICT_WEAK_BG = QColor(255, 240, 210)      # light orange
HEALTH_VERDICT_REPLACE_BG = QColor(255, 220, 220)   # light red

# Cell background for "headline" result columns (Index, Ia) in the
# history table — a near-white cream that pops slightly against the
# verdict row tints without fighting them. Bold font applies on top.
HEALTH_HISTORY_HIGHLIGHT_BG = QColor(255, 252, 235)

# ── Health tab: layout ──────────────────────────────────────────────
HEALTH_SPLITTER_SIZES = [300, 600]                   # left : right initial ratio
HEALTH_TABLES_SPLITTER_SIZES = [400, 250]            # history over the steps, initial
HEALTH_MIN_SECTION_SIZE = 28                         # min column width, px

# ── Health tab: progress bar step mapping (%) ──────────────────────
# where each phase of a test begins; it fills the bar up to the next one
HEALTH_PROGRESS_OP = 10
HEALTH_PROGRESS_HOLD = 20
HEALTH_PROGRESS_SRK = 45
HEALTH_PROGRESS_UH80 = 80
HEALTH_PROGRESS_END = 100

# ── Health tab: preheat poll interval ──────────────────────────────
HEALTH_PREHEAT_POLL_MS = 500
# Hard ceiling on waiting for preheat before a health test.
# Expected wait = lamp.warmup_s; the factor + margin absorb a slow ramp.
# Past the deadline the wait is aborted with a visible error instead of
# polling forever (dead preheat worker / heater fault = silent no-op).
HEALTH_PREHEAT_TIMEOUT_FACTOR = 3.0
HEALTH_PREHEAT_TIMEOUT_MARGIN_S = 30.0

# ── Health tab: matching group row colors (alternating) ────────────
HEALTH_MATCH_GROUP_COLORS = [
    QColor(220, 240, 255),   # light blue
    QColor(255, 240, 220),   # light peach
    QColor(220, 255, 230),   # light green
    QColor(245, 225, 255),   # light lavender
    QColor(255, 255, 210),   # light yellow
    QColor(220, 245, 245),   # light cyan
    QColor(255, 225, 225),   # light rose
    QColor(235, 245, 220),   # light lime
]
HEALTH_MATCH_INACTIVE_FG = QColor(160, 160, 160)   # dimmed text
HEALTH_MATCH_UNMATCHED_BG = QColor(240, 240, 240)  # light gray
HEALTH_MATCH_GROUP_SIZE_MIN = 2
HEALTH_MATCH_GROUP_SIZE_MAX = 8
HEALTH_MATCH_MAX_DELTA_LIMIT = 100.0               # upper bound for UI spinbox

# Delta quality colors (text foreground for Δ display)
HEALTH_MATCH_DELTA_EXCELLENT = QColor(0, 140, 0)   # green  ≤2%
HEALTH_MATCH_DELTA_GOOD = QColor(0, 100, 180)      # blue   ≤5%
HEALTH_MATCH_DELTA_FAIR = QColor(200, 140, 0)      # orange ≤10%
HEALTH_MATCH_DELTA_POOR = QColor(200, 0, 0)        # red    >10%

# Maps for setForeground (QColor) and HTML rendering (.name() hex strings)
DELTA_QUALITY_COLOR_MAP = {
    QUALITY_EXCELLENT: HEALTH_MATCH_DELTA_EXCELLENT,
    QUALITY_GOOD: HEALTH_MATCH_DELTA_GOOD,
    QUALITY_FAIR: HEALTH_MATCH_DELTA_FAIR,
    QUALITY_POOR: HEALTH_MATCH_DELTA_POOR,
}
DELTA_QUALITY_HEX_MAP = {
    k: v.name() for k, v in DELTA_QUALITY_COLOR_MAP.items()
}

# ── Model dialog: compare table ───────────────────────────────────
MODEL_COMPARE_BEST_BG = QColor(200, 255, 200)      # light green for best value

# ── Calibration tab: coefficients table row tints ──────────────────
CAL_ROW_OK_BG = QColor(220, 245, 220)              # light green — calibrated
CAL_ROW_MANUAL_BG = QColor(255, 245, 210)          # light yellow — manual edit
CAL_ROW_DEFAULT_BG = QColor(COLOR_WHITE)           # untouched defaults

# ── SRK results dialog: average row ────────────────────────────────
SRK_AVG_ROW_BG = QColor(220, 240, 255)             # light blue

# ── Optimizer Top-N dialog: rank column tint ───────────────────────
OPT_TOP_N_RANK_COL_BG = QColor("#e8f4f8")          # subtle blue

# ── CSV import dialog: preview header row ──────────────────────────
IMPORT_PREVIEW_HEADER_BG = QColor("#c0c0c0")       # Qt lightGray

# ── Tube reference: pinout drawing and the socket panel ─────────────
# One colour per electrode, shared by pins, leads, the symbol and legend.
COLOR_ELECTRODE_ANODE = "#6a1b9a"       # purple
COLOR_ELECTRODE_GRID1 = COLOR_BLUE
COLOR_ELECTRODE_GRID2 = COLOR_GREEN
COLOR_ELECTRODE_GRID3 = "#00838f"       # teal
COLOR_ELECTRODE_CATHODE = COLOR_RED
COLOR_ELECTRODE_HEATER = COLOR_ORANGE
COLOR_ELECTRODE_SHIELD = "#546e7a"      # blue grey
COLOR_ELECTRODE_INTERNAL = "#9e9e9e"    # a pin connected inside the tube
COLOR_ELECTRODE_FREE = "#d0d0d0"        # a pin nothing uses
COLOR_PINOUT_OUTLINE = "#37474f"
COLOR_PINOUT_PAPER = COLOR_WHITE
COLOR_PINOUT_TEXT = "#212121"
COLOR_PANEL_FACE = "#eceff1"
COLOR_PANEL_EDGE = "#b0bec5"
COLOR_PANEL_SOCKET = "#90a4ae"
COLOR_PANEL_LETTER = "#78909c"
COLOR_PANEL_SIGNAL_TEXT = "#37474f"
COLOR_PANEL_ON = COLOR_LIGHT_BLUE       # the socket the tube goes into
COLOR_PANEL_ON_STRIP = "#e3f2fd"        # the terminal strip when it is J
PINOUT_SMALL_FONT_SCALE = 0.85          # caption, terminals, T/P after a code
# The reference table: the typical mode and the S, Ri, mu columns tinted,
# the rows for calculation only in violet.
COLOR_TUBES_MODE_TINT = "#eef5ff"
COLOR_TUBES_SRK_TINT = "#f1f8e9"
COLOR_TUBES_REFERENCE_ONLY = "#8e24aa"
# The badges of a tube card: where it goes, whether the tester can test
# it, its models and the user's records.
COLOR_BADGE_BG = "#e3f2fd"
COLOR_BADGE_FG = "#0d47a1"
COLOR_BADGE_OK_BG = "#e8f5e9"
COLOR_BADGE_OK_FG = "#1b5e20"
COLOR_BADGE_SIM_BG = "#f3e5f5"
COLOR_BADGE_SIM_FG = "#6a1b9a"
COLOR_BADGE_MINE_BG = "#fff3e0"
COLOR_BADGE_MINE_FG = COLOR_WARN_TEXT
COLOR_BADGE_BAD_BG = COLOR_ERROR_BG
COLOR_BADGE_BAD_FG = COLOR_ERROR_TEXT
BADGE_RADIUS_PX = 4
BADGE_PADDING = "1px 6px"
TUBE_TITLE_FONT_SCALE = 1.7             # the type in the header of a tube card
# Tube types compared: the base's badge. What another pinout is against
# the base's takes the badges above: the same — OK, another — BAD,
# another base — the plain badge, not known — the warning tint.
COLOR_COMPARE_BASE_BG = COLOR_LIGHT_GRAY
COLOR_COMPARE_BASE_FG = COLOR_SECONDARY_TEXT

# ── Manual tab: setpoint-row marker column ──────────────────────────
# Every Set-values row reserves this width right of its spinbox, so the
# heater warning marker appearing (or clearing) never shifts the controls
# beside it and the Set buttons of all rows stay in one column.
MANUAL_WARN_COL_WIDTH = 16

# ── Health tab: column widths ───────────────────────────────────────
# Health History table — only free-text columns need fixed widths.
# All numeric / short-enum / fixed-format columns use QHeaderView.ResizeToContents.
HEALTH_HISTORY_LAMP_ID_MAX_WIDTH = 140      # ... as wide as the IDs there are take, up to this
HEALTH_HISTORY_LAMP_ID_WIDTH = 50   # free-text "tube_001" etc.
HEALTH_HISTORY_NAME_WIDTH = 70      # user-entered measurement name
HEALTH_HISTORY_REF_WIDTH = 60       # reference label (free-text)
HEALTH_STEPS_COL_WIDTHS = [
    80,   # Step
    50, 50, 50,  # Ua Ug1 Ug2
    40,   # Uh
    48,   # Ih
    50,   # Ia
    42,   # Ig2
    48, 48,  # Pa Pg2
    80,   # Details
]


def connection_led_stylesheet(color: str) -> str:
    return f"background-color: {color}; border-radius: 5px; border: 1px solid {COLOR_MID_GRAY};"


def io_activity_stylesheet(active: bool) -> str:
    if active:
        return (
            f"QLabel {{ color: {COLOR_WHITE}; background-color: {COLOR_BLUE}; "
            "border-radius: 3px; padding: 1px 4px; font-weight: 600; }"
        )
    return (
        f"QLabel {{ color: {COLOR_MID_GRAY}; background-color: {COLOR_LIGHT_GRAY}; "
        "border-radius: 3px; padding: 1px 4px; }"
    )


# ── Font factories (the only QFont construction sites in app/) ───────
# A font with an empty family is no font "of the application": Windows gives
# the raster MS Sans Serif for it, without the letters of half the languages.
def app_font() -> QFont:
    """Application-wide default font."""
    return QFont(UI_FONT_FAMILY, UI_FONT_SIZE_PT)


def socket_label_font() -> QFont:
    """Big bold socket glyph in the lamp panel (family from the app font)."""
    font = QFont()
    font.setPointSize(SOCKET_LABEL_FONT_PT)
    font.setBold(True)
    return font


def plot_label_font() -> QFont:
    """Bold annotation labels on plots (Q point, load line, PP composite)."""
    return QFont(UI_FONT_FAMILY, PLOT_LABEL_FONT_PT, QFont.Weight.Bold)


def plot_text_font(point_size: int) -> QFont:
    """The text of a line plot (axis numbers) at the size the user
    chose, in the family of the application: an axis given a font
    without a family brings its painting down."""
    return QFont(UI_FONT_FAMILY, point_size)


def isect_label_font() -> QFont:
    """Working-line intersection value labels."""
    return QFont(UI_FONT_FAMILY, ISECT_LABEL_FONT_PT)


def trend_label_font() -> QFont:
    """Aging-trend timestamp labels (Compare tab)."""
    return QFont(UI_FONT_FAMILY, TREND_LABEL_FONT_PT)


def pinout_bold_font() -> QFont:
    """Pin numbers of a pinout drawing and socket letters of the panel."""
    return QFont(UI_FONT_FAMILY, UI_FONT_SIZE_PT, QFont.Weight.Bold)


def pinout_small_font() -> QFont:
    """The caption of a pinout drawing, terminal names, small T/P marks."""
    font = QFont(UI_FONT_FAMILY)
    font.setPointSizeF(UI_FONT_SIZE_PT * PINOUT_SMALL_FONT_SCALE)
    return font


def tube_title_font() -> QFont:
    """The type in the header of a tube card."""
    font = QFont(UI_FONT_FAMILY)
    font.setPointSizeF(UI_FONT_SIZE_PT * TUBE_TITLE_FONT_SCALE)
    font.setBold(True)
    return font


def text_color_style(color: str) -> str:
    """Stylesheet that sets only the text colour of a widget."""
    return f"color: {color};"


def swatch_stylesheet(color: str) -> str:
    """Flat colour swatch for colour-picker buttons."""
    return f"background-color: {color};"


def badge_stylesheet(background: str, foreground: str) -> str:
    """A small rounded label: the badges of a tube card."""
    return (f"QLabel {{ background-color: {background}; color: {foreground}; "
            f"border-radius: {BADGE_RADIUS_PX}px; padding: {BADGE_PADDING}; }}")


def plot_tooltip_stylesheet() -> str:
    """Viewport tooltip label on pyqtgraph plots (markers, amp-tab).

    Fixed light colours and a fixed text colour: the label paints over the
    plot canvas, not over the widget palette."""
    return (
        f"background-color: {COLOR_TOOLTIP_BG};"
        f" border: 1px solid {COLOR_TOOLTIP_BORDER};"
        f" padding: 4px; font-size: {TOOLTIP_FONT_PX}px; color: {COLOR_TOOLTIP_TEXT};"
    )


def level_color_low_good(value: float, good_max: float, warn_max: float) -> str:
    """Return a TEXT-mode level color (darker, for HTML on light bg)."""
    if value < good_max:
        return COLOR_LEVEL_GOOD_TEXT
    if value < warn_max:
        return COLOR_LEVEL_WARN_TEXT
    return COLOR_LEVEL_BAD_TEXT


def level_color_high_good(value: float, good_min: float, warn_min: float) -> str:
    """Return a TEXT-mode level color (darker, for HTML on light bg)."""
    if value > good_min:
        return COLOR_LEVEL_GOOD_TEXT
    if value > warn_min:
        return COLOR_LEVEL_WARN_TEXT
    return COLOR_LEVEL_BAD_TEXT
