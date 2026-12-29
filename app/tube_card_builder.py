"""The card of one tube: its header and six pages.

The header names the tube, its other names, kind, base and heater, with
badges for where it goes on the tester, whether the tester can test it,
its reference models and the user's records. The pages: the modes of the
tester card and of the datasheets with S, Ri, mu; the pinout and how the
tube is wired to the tester; its analogs; the reference model; the
user's measurements; the local datasheets. Everything shown is read
from ``lm19.tube_reference``; nothing is written.
"""
from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QBrush, QColor, QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from app.pinout_view import PanelMapView, PinoutView, legend_html, pin_label_text
from app.tube_card_overlay import ScanOverlay, draw_overlay, levels_text, regime_of_scans
from app.tube_card_text import (
    DOT_JOINER,
    MODEL_NAMES,
    STAR_OFF,
    STAR_ON,
    number_text,
)
from app.ui_theme import (
    COLOR_BADGE_BAD_BG,
    COLOR_BADGE_BAD_FG,
    COLOR_BADGE_BG,
    COLOR_BADGE_FG,
    COLOR_BADGE_MINE_BG,
    COLOR_BADGE_MINE_FG,
    COLOR_BADGE_OK_BG,
    COLOR_BADGE_OK_FG,
    COLOR_BADGE_SIM_BG,
    COLOR_BADGE_SIM_FG,
    COLOR_PINOUT_TEXT,
    COLOR_SECONDARY_TEXT,
    COLOR_WARN_BG,
    COLOR_WHITE,
    REFERENCE_TABLE_ROW_PX,
    STYLE_MUTED_SMALL,
    apply_no_margin,
    apply_tight,
    badge_stylesheet,
    text_color_style,
    tube_title_font,
)
from i18n_setup import t
from lm19.constants import (
    MODEL_TYPE_DEMPWOLF,
    MODEL_TYPE_KOREN,
    MODEL_TYPE_REEFMAN,
    TOPOLOGY_TRIODE_CONNECTED,
    OHM_PER_KOHM,
)
from lm19.label_formats import MAY_BREAK
from lm19.plot_style import (
    MODEL_PLOT_COLORS,
    MODEL_PLOT_PA_COLOR,
    MODEL_PLOT_POINT_COLOR,
    MODEL_PLOT_POINT_SIZE,
    MODEL_PLOT_WIDTH,
    REFERENCE_CURVE_POINTS,
    REFERENCE_LABEL_ROOM,
    REFERENCE_PLOT_HEADROOM,
)
from lm19.tube_reference_compare import (
    LEVEL_SHARE,
    LEVEL_STEPS,
    UA_SPAN,
    RatedPoint,
    load_reference_model,
    models_in_order,
    operating_point,
)
from lm19.tube_bases import (
    BASE_B7G,
    BASE_JUMBO4,
    BASE_NOVAL,
    BASE_OCTAL,
    BASE_RIMLOCK,
    BASE_SEPTAR,
    BASE_UX4,
)
from lm19.tube_catalog import (
    ELECTRODE_INTERNAL,
    FIT_ANODE_ELSEWHERE,
    FIT_GROUNDED,
    FIT_HEATER_ENDS,
    FIT_NO_HEATER_OPTION,
    FIT_NOT_HEATER,
    FIT_NOT_REACHED,
    FIT_OTHER_BASE,
    FIT_SCREEN_OFF,
    FIT_WRONG_ELECTRODE,
    HEATER_SIGNALS,
    KIND_BEAM_TETRODE,
    KIND_DIRECT_HEATED_TRIODE,
    KIND_DUAL_BEAM_TETRODE,
    KIND_DUAL_TRIODE,
    KIND_PENTODE,
    KIND_TRIODE,
    KIND_TRIODE_PENTODE,
    MODE_CIRCUIT_PUSH_PULL,
    MODE_CIRCUIT_SINGLE,
    MODE_CONNECTION_ULTRALINEAR,
    MODE_TAP,
    ORIGIN_CHINA,
    ORIGIN_EUROPE,
    ORIGIN_JAPAN,
    ORIGIN_SOVIET,
    ORIGIN_UK,
    ORIGIN_US,
    RELATION_EQUIVALENT,
    RELATION_PIN_COMPATIBLE,
    RELATION_SIMILAR,
    RELATION_VARIANT,
    FitProblem,
    Panel,
    Source,
    heater_option_for,
    is_cap,
)
from lm19.tube_params import lookup_tube
from lm19.tube_reference import (
    BEYOND_HEATER_AMPS,
    BEYOND_HEATER_VOLTS,
    BEYOND_GRID_VOLTS,
    BEYOND_NO_MODE,
    BEYOND_PLATE_AMPS,
    BEYOND_PLATE_VOLTS,
    BEYOND_SCREEN_VOLTS,
    CARD_BOTH_SYSTEMS,
    CARD_SCREEN_COMMON,
    MODE_ROW_SHEET,
    MODE_ROW_TESTER,
    MODE_ROW_TESTER_TRIODE,
    PINOUT_FITS_SOCKET,
    PINOUT_MISFITS_SOCKET,
    PINOUT_ONE_SOURCE,
    PINOUT_TWO_SOURCES,
    PINOUT_UNKNOWN,
    BeyondTester,
    ModeRow,
    TubeRecord,
    anode_pins_of_tester,
    card_note,
    differing_values,
    external_wiring,
    fits_the_tester,
    linked_tubes,
    local_datasheets,
    mode_rows,
    pinout_verdict,
    sheet_twin,
    similar_records,
    table_values,
    user_scan_files,
)
from app.plotting.overlays import power_hyperbola

log = logging.getLogger(__name__)

KIND_KEYS = {
    KIND_TRIODE: ("tubes.kind_triode", "tubes.kind_full_triode"),
    KIND_DUAL_TRIODE: ("tubes.kind_dual_triode", "tubes.kind_full_dual_triode"),
    KIND_PENTODE: ("tubes.kind_pentode", "tubes.kind_full_pentode"),
    KIND_BEAM_TETRODE: ("tubes.kind_beam_tetrode", "tubes.kind_full_beam_tetrode"),
    KIND_DUAL_BEAM_TETRODE: ("tubes.kind_dual_beam_tetrode",
                             "tubes.kind_full_dual_beam_tetrode"),
    KIND_TRIODE_PENTODE: ("tubes.kind_triode_pentode", "tubes.kind_full_triode_pentode"),
    KIND_DIRECT_HEATED_TRIODE: ("tubes.kind_direct_heated_triode",
                                "tubes.kind_full_direct_heated_triode"),
}
BASE_KEYS = {BASE_NOVAL: "tubes.base_noval", BASE_OCTAL: "tubes.base_octal",
             BASE_B7G: "tubes.base_b7g", BASE_RIMLOCK: "tubes.base_rimlock",
             BASE_UX4: "tubes.base_ux4", BASE_JUMBO4: "tubes.base_jumbo4",
             BASE_SEPTAR: "tubes.base_septar"}
ORIGIN_KEYS = {ORIGIN_US: "tubes.origin_us", ORIGIN_EUROPE: "tubes.origin_eu",
               ORIGIN_UK: "tubes.origin_gb", ORIGIN_SOVIET: "tubes.origin_su",
               ORIGIN_CHINA: "tubes.origin_cn", ORIGIN_JAPAN: "tubes.origin_jp"}
RELATION_KEYS = {RELATION_EQUIVALENT: "tubes.rel_equivalent",
                 RELATION_VARIANT: "tubes.rel_variant",
                 RELATION_PIN_COMPATIBLE: "tubes.rel_pin_compatible",
                 RELATION_SIMILAR: "tubes.rel_similar"}
CIRCUIT_KEYS = {MODE_CIRCUIT_SINGLE: "tubes.circuit_single",
                MODE_CIRCUIT_PUSH_PULL: "tubes.circuit_push_pull"}
VERDICT_KEYS = {PINOUT_FITS_SOCKET: "tubes.verdict_fits",
                PINOUT_MISFITS_SOCKET: "tubes.verdict_misfits",
                PINOUT_TWO_SOURCES: "tubes.verdict_two",
                PINOUT_ONE_SOURCE: "tubes.verdict_one",
                PINOUT_UNKNOWN: "tubes.verdict_unknown"}
FIT_PROBLEM_KEYS = {FIT_OTHER_BASE: "tubes.fit_other_base", FIT_GROUNDED: "tubes.fit_grounded",
                    FIT_NOT_HEATER: "tubes.fit_not_heater",
                    FIT_SCREEN_OFF: "tubes.fit_screen_off",
                    FIT_WRONG_ELECTRODE: "tubes.fit_wrong_electrode",
                    FIT_NO_HEATER_OPTION: "tubes.fit_no_heater_option",
                    FIT_HEATER_ENDS: "tubes.fit_heater_ends",
                    FIT_ANODE_ELSEWHERE: "tubes.fit_anode_elsewhere",
                    FIT_NOT_REACHED: "tubes.fit_not_reached"}
BEYOND_KEYS = {BEYOND_HEATER_VOLTS: "tubes.beyond_heater_volts",
               BEYOND_HEATER_AMPS: "tubes.beyond_heater_amps",
               BEYOND_PLATE_VOLTS: "tubes.beyond_plate_volts",
               BEYOND_GRID_VOLTS: "tubes.beyond_grid_volts",
               BEYOND_SCREEN_VOLTS: "tubes.beyond_screen_volts",
               BEYOND_PLATE_AMPS: "tubes.beyond_plate_amps",
               BEYOND_NO_MODE: "tubes.beyond_no_mode"}
CARD_NOTE_KEYS = {CARD_BOTH_SYSTEMS: "tubes.note_both_sections",
                  CARD_SCREEN_COMMON: "tubes.note_common_screen"}
# the pages of the card, in order: (title key, tooltip key)
PAGES = (("tubes.tab_modes", "tip.tubes_tab_modes"),
         ("tubes.tab_pinout", "tip.tubes_tab_pinout"),
         ("tubes.tab_analogs", "tip.tubes_tab_analogs"),
         ("tubes.tab_models", "tip.tubes_tab_models"),
         ("tubes.tab_mine", "tip.tubes_tab_mine"),
         ("tubes.tab_datasheets", "tip.tubes_tab_datasheets"))
PAGE_MODES, PAGE_PINOUT, PAGE_ANALOGS, PAGE_MODELS, PAGE_MINE, PAGE_SHEETS = range(len(PAGES))
# the two sides of the models page: the parameters, the scans laid over them
MODEL_SIDE_PAGES = (("tubes.ov_tab_params", "tip.tubes_ov_tab_params"),
                    ("tubes.ov_tab_mine", "tip.tubes_ov_tab_mine"))
SIDE_PARAMS, SIDE_SCANS = range(len(MODEL_SIDE_PAGES))
# the modes table: a value key of a mode and its column title
MODE_COLUMNS = (("ua", "tubes.col_ua"), ("ug2", "tubes.col_ug2"), ("ug1", "tubes.col_ug1"),
                ("rk", "tubes.mcol_rk"), ("ia", "tubes.col_ia"), ("ig2", "tubes.col_ig2"),
                ("s", "tubes.col_s"), ("ri", "tubes.col_ri"), ("mu", "tubes.col_mu"),
                ("ra", "tubes.mcol_ra"), ("pout", "tubes.mcol_pout"), ("thd", "tubes.mcol_thd"))
# the analogs table: value columns
ANALOG_COLUMNS = (("ua", "tubes.col_ua"), ("ia", "tubes.col_ia"), ("s", "tubes.col_s"),
                  ("ri", "tubes.col_ri"), ("mu", "tubes.col_mu"),
                  ("pa_max", "tubes.col_pa_max"))
# each reference model keeps its line style on every plot of the card
MODEL_DASHES = {MODEL_TYPE_KOREN: Qt.PenStyle.SolidLine,
                MODEL_TYPE_REEFMAN: Qt.PenStyle.DashLine,
                MODEL_TYPE_DEMPWOLF: Qt.PenStyle.DotLine}
COMPUTED_MARK = "*"
SAME_VALUE = "="                   # an analog row that is the same tube
# value keys and model parameters as the datasheets and papers write them
VALUE_SYMBOLS = {"s": "S", "ri": "Ri", "mu": chr(0x3BC), "ia": "Ia", "als": chr(0x3B1) + "s",
                 "be": chr(0x3B2), "gamma": chr(0x3B3), "xi": chr(0x3BE),
                 "sigma": chr(0x3C3), "lam": chr(0x3BB), "nu": chr(0x3BD),
                 "mu_b": chr(0x3BC) + "b", "gamma_b": chr(0x3B3) + "b"}

# ── module local constants ──
# the models page: the side with the scans' list and table needs room for
# their names and five columns, the plot takes the rest
_MODEL_SIDE_STRETCH, _MODEL_PLOT_STRETCH = 2, 3
# the panel and its words against the wiring table of the external connector
_PANEL_SIDE_STRETCH, _WIRING_TABLE_STRETCH = 3, 2
# labels of the card that say the same for every tube: cleared, not refilled
_LASTING_LABELS = frozenset({"title", "analogs_note"})
_SIMILAR_SHOWN = 4
_ANALOG_DIFFERENCE_REL = 0.02   # an analog's value differs beyond this
_LEVELS_EACH_SIDE = 2              # model curves: the tester's Ug1 and two each side


def ohms_text(ohms: float) -> str:
    """A resistance in ohms or kilo-ohms, with its unit."""
    if ohms >= OHM_PER_KOHM:
        return t("tubes.value_kohm", v=number_text(ohms / OHM_PER_KOHM))
    return t("tubes.value_ohm", v=number_text(ohms))


def fit_problem_text(problem: FitProblem, socket: str) -> str:
    """One way a pinout disagrees with socket *socket*, in words."""
    electrodes = pin_label_text(problem.found) if problem.found else t("tubes.no_value")
    bases = tuple(problem.bases) + ("", "")
    return t(FIT_PROBLEM_KEYS[problem.code], socket=socket, signal=problem.signal,
             pin=_pins_text(problem.pins[:1]), pins=_pins_text(problem.pins),
             own=_pins_text(problem.expected), electrodes=electrodes,
             base=base_label(bases[0]) if bases[0] else "",
             socket_base=base_label(bases[1]) if bases[1] else "")


def beyond_text(reason: BeyondTester) -> str:
    """One reason the tester cannot test a tube, in words."""
    return t(BEYOND_KEYS[reason.code], value=number_text(reason.value),
             limit=number_text(reason.limit))


def card_note_text(record: TubeRecord) -> str:
    """What has to be known of a card of a tube of two systems, or ""."""
    code = card_note(record)
    return t(CARD_NOTE_KEYS[code]) if code is not None else ""


def limit_scope_text(record: TubeRecord) -> str:
    """Of what the limits of a card are, for a tube of two systems: of the
    one it measures, or of both when it measures them together; else ""."""
    if record.systems_together:
        return " " + t("tubes.both_sections")
    # the card tells two systems by its anodes; one that measures a system
    # with the tester's first anode has one anode, and the pinout tells
    two_systems = ((record.lamp is not None and record.lamp.anodes >= 2)
                   or (record.basing is not None and len(record.basing.systems()) > 1))
    return " " + t("tubes.per_section") if two_systems else ""


def still_air_text(record: TubeRecord) -> str:
    """The dissipation a card's anodes stand without the forced air its
    limit is printed for; "" for a tube that needs none. The catalogue
    gives that of the whole tube: a card of one system has half."""
    air = record.tube.still_air if record.tube is not None else None
    if air is None:
        return ""
    pa = air.pa if record.systems_together else air.pa / 2.0
    return t("tubes.limit_still_air", pa=t("tubes.value_w", v=number_text(pa)))


def symbol_text(name: str) -> str:
    """A model parameter or value key in the notation of the datasheets."""
    return VALUE_SYMBOLS.get(name, name)


def kind_label(kind: str, full: bool = False) -> str:
    keys = KIND_KEYS.get(kind)
    return t(keys[1] if full else keys[0]) if keys else kind


def base_label(base: Optional[str]) -> str:
    return t(BASE_KEYS[base]) if base in BASE_KEYS else t("tubes.no_value")


def source_text(source: Optional[Source]) -> str:
    if source is None:
        return ""
    if source.page is None:
        return source.doc or source.url
    return t("tubes.source_page", doc=source.doc or source.url, page=source.page)


def heater_values_text(uh: Optional[float], ih: Optional[float]) -> str:
    """A heater as the datasheets give it: volts and amps, volts alone, or
    the current of a series string."""
    if uh and ih:
        return t("tubes.heater_volts_amps", uh=number_text(uh), ih=number_text(ih))
    if uh:
        return t("tubes.heater_volts", uh=number_text(uh))
    if ih:
        return t("tubes.heater_series_current", ih=number_text(ih))
    return t("tubes.no_value")


def heater_text(record: TubeRecord) -> str:
    return heater_values_text(*record.heater)


def sheet_mode_text(mode_class: Optional[str], circuit: Optional[str],
                    connection: Optional[str], tap: Optional[float] = None) -> str:
    """A kind of datasheet mode: its class and circuit (or "a point of the
    characteristics"), and the connection when the screen is on the anode
    or on a tap of its winding (``tap`` — the share of the turns, %)."""
    parts = [t("tubes.mode_class", cls=mode_class) if mode_class else t("tubes.mode_point")]
    if mode_class and circuit in CIRCUIT_KEYS:
        parts.append(t(CIRCUIT_KEYS[circuit]))
    if connection == TOPOLOGY_TRIODE_CONNECTED:
        parts.append(t("tubes.connection_triode"))
    elif connection == MODE_CONNECTION_ULTRALINEAR:
        parts.append(t("tubes.connection_ultralinear") if tap is None
                     else t("tubes.connection_ultralinear_tap", tap=number_text(tap)))
    return ", ".join(parts)


def pinout_source_line(record: TubeRecord, panel: Panel) -> str:
    """Where a pinout comes from and how far it is checked."""
    verdict, problems = pinout_verdict(record, panel)
    source = (source_text(record.basing.source) if record.basing is not None
              else t("tubes.no_value"))
    reasons = "; ".join(fit_problem_text(p, record.socket) for p in problems)
    verdict_text = t(VERDICT_KEYS[verdict], socket=record.socket, problems=reasons)
    return t("tubes.pinout_source", source=source) + DOT_JOINER + verdict_text


def table_item(text: str, bold: bool = False) -> QTableWidgetItem:
    item = QTableWidgetItem(text)
    if bold:
        font = item.font()
        font.setBold(True)
        item.setFont(font)
    return item


def _plain_table(headers: Sequence[str], tip_key: str) -> QTableWidget:
    """A read-only table; what it shows is told by its first column title,
    so the explanation does not pop up over every cell."""
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(list(headers))
    table.horizontalHeaderItem(0).setToolTip(t(tip_key))
    table.verticalHeader().setVisible(False)
    table.verticalHeader().setDefaultSectionSize(REFERENCE_TABLE_ROW_PX)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
    table.setShowGrid(False)
    return table


def _badge(text: str, background: str, foreground: str) -> QLabel:
    label = QLabel(text)
    label.setStyleSheet(badge_stylesheet(background, foreground))
    return label


def _pins_text(pins: Sequence[int]) -> str:
    """Pin numbers, then the top terminals named as such: they have no
    numbers of their own to tell them apart by."""
    words = [str(p) for p in pins if not is_cap(p)]
    caps = len(pins) - len(words)
    if caps:
        words.append(t("tubes.top_lead" if caps == 1 else "tubes.top_leads_both"))
    return ", ".join(words)


def _terminals_text(between: Sequence[Sequence[int]]) -> str:
    return chr(0x2013).join("+".join(str(p) for p in terminal) for terminal in between)


@dataclass
class CardWidgets:
    """The widgets of the card the filling functions write into."""

    title: QLabel
    names: QLabel
    line: QLabel
    badges: QHBoxLayout
    actions: QHBoxLayout
    star_button: QToolButton
    sheets_button: QPushButton
    tabs: QTabWidget
    modes_table: QTableWidget
    modes_note: QLabel
    limits_label: QLabel
    pinout_view: PinoutView
    view_bottom: QRadioButton
    view_top: QRadioButton
    legend: QLabel
    heater_line: QLabel
    pinout_source: QLabel
    panel_map: PanelMapView
    wiring_note: QLabel
    connection_text: QLabel
    wiring_table: QTableWidget
    analogs_table: QTableWidget
    analogs_note: QLabel
    models_side: QTabWidget
    model_table: QTableWidget
    model_note: QLabel
    overlay: ScanOverlay
    model_plot: pg.PlotWidget
    mine_counts: QLabel
    mine_table: QTableWidget
    sheets_list: QListWidget
    sheets_open: QPushButton
    sheets_note: QLabel


def build_card_widgets(host: QWidget, panel: Panel) -> CardWidgets:
    """Lay the card out in *host*; the pages start empty."""
    outer = apply_no_margin(QVBoxLayout(host))
    widgets = _build_header(outer)
    tabs = QTabWidget()
    outer.addWidget(tabs, 1)
    pages = (_build_modes_page(), _build_pinout_page(panel), _build_analogs_page(),
             _build_models_page(), _build_mine_page(), _build_sheets_page())
    for (page, of_page), (title_key, tip_key) in zip(pages, PAGES):
        tabs.setTabToolTip(tabs.addTab(page, t(title_key)), t(tip_key))
        widgets.update(of_page)
    return CardWidgets(tabs=tabs, **widgets)


# Each part of the card gives its widgets by their names in ``CardWidgets``.
_Widgets = Dict[str, object]


def _note(text: str = "", muted: bool = False, rich: bool = False) -> QLabel:
    """A text of several lines, to be written by the card."""
    label = QLabel(text)
    label.setWordWrap(True)
    if muted:
        label.setStyleSheet(STYLE_MUTED_SMALL)
    if rich:
        label.setTextFormat(Qt.TextFormat.RichText)
    return label


def _build_header(outer: QVBoxLayout) -> _Widgets:
    """The names of the tube with what can be done with it; under them what it
    is, in a line, and its badges."""
    top = QHBoxLayout()
    title = QLabel()
    title.setFont(tube_title_font())
    names = QLabel()
    names.setStyleSheet(text_color_style(COLOR_SECONDARY_TEXT))
    names.setWordWrap(True)
    top.addWidget(title)
    top.addWidget(names, 1)
    actions = QHBoxLayout()            # a host puts its own buttons here
    top.addLayout(actions)
    # a push button keeps room for its menu arrow (a tool button's arrow
    # covers the end of its text)
    sheets_button = QPushButton(t("tubes.sheets_button"))
    sheets_button.setToolTip(t("tip.tubes_sheets_button"))
    sheets_button.setMenu(QMenu(sheets_button))
    top.addWidget(sheets_button)
    star_button = QToolButton()
    star_button.setCheckable(True)
    star_button.setText(STAR_OFF)
    star_button.setToolTip(t("tip.tubes_star"))
    top.addWidget(star_button)
    outer.addLayout(top)
    second = QHBoxLayout()
    line = QLabel()
    second.addWidget(line)
    badges = QHBoxLayout()
    second.addLayout(badges)
    second.addStretch(1)
    outer.addLayout(second)
    return dict(title=title, names=names, actions=actions, sheets_button=sheets_button,
                star_button=star_button, line=line, badges=badges)


def _build_modes_page() -> Tuple[QWidget, _Widgets]:
    page = QWidget()
    layout = QHBoxLayout(page)
    column = QVBoxLayout()
    table = _plain_table([t("tubes.mcol_mode"), *(t(k) for _, k in MODE_COLUMNS),
                          t("tubes.mcol_source")], "tip.tubes_modes_table")
    column.addWidget(table, 1)
    note = _note(muted=True)
    column.addWidget(note)
    layout.addLayout(column, 4)
    limits_box = QGroupBox(t("tubes.limits_title"))
    limits = _note(rich=True)
    limits.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
    apply_tight(QVBoxLayout(limits_box)).addWidget(limits)
    layout.addWidget(limits_box, 1)
    return page, dict(modes_table=table, modes_note=note, limits_label=limits)


def _build_pinout_page(panel: Panel) -> Tuple[QWidget, _Widgets]:
    page = QWidget()
    layout = QHBoxLayout(page)
    pinout_box, of_the_base = _build_base_box()
    layout.addWidget(pinout_box, 1)
    connection_box, of_the_wiring = _build_connection_box(panel)
    layout.addWidget(connection_box, 1)
    return page, {**of_the_base, **of_the_wiring}


def _build_base_box() -> Tuple[QGroupBox, _Widgets]:
    """The base of the tube, from the side that is asked for, and what its pins
    are."""
    box = QGroupBox(t("tubes.pinout_box"))
    layout = QHBoxLayout(box)
    view = PinoutView()
    layout.addWidget(view, 3)
    side = QVBoxLayout()
    side.addWidget(QLabel(t("tubes.view_label")))
    view_bottom = QRadioButton(t("tubes.view_bottom"))
    view_top = QRadioButton(t("tubes.view_top"))
    for button in (view_bottom, view_top):
        button.setToolTip(t("tip.tubes_view_side"))
        side.addWidget(button)
    view_bottom.setChecked(True)
    group = QButtonGroup(box)
    group.addButton(view_bottom)
    group.addButton(view_top)
    view_top.toggled.connect(view.set_from_above)
    legend = _note(rich=True)
    side.addWidget(legend)
    heater_line = _note()
    side.addWidget(heater_line)
    source = _note(muted=True)
    side.addWidget(source)
    side.addStretch(1)
    layout.addLayout(side, 2)
    return box, dict(pinout_view=view, view_bottom=view_bottom, view_top=view_top,
                     legend=legend, heater_line=heater_line, pinout_source=source)


def _build_connection_box(panel: Panel) -> Tuple[QGroupBox, _Widgets]:
    """The panel and what to do on the left; a tube on the external
    connector has its wiring table beside them, the whole height long --
    it is the instruction for soldering its socket. What the tube must be
    given besides the tester's leads stands above both, as wide as the box."""
    box = QGroupBox(t("tubes.connection_box"))
    column = QVBoxLayout(box)
    wiring_note = _note(rich=True)
    wiring_note.hide()
    column.addWidget(wiring_note)
    layout = QHBoxLayout()
    column.addLayout(layout, 1)
    panel_side = QVBoxLayout()
    panel_map = PanelMapView(panel)
    panel_side.addWidget(panel_map)
    text = _note(rich=True)
    text.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
    panel_side.addWidget(text)
    panel_side.addStretch(1)
    layout.addLayout(panel_side, _PANEL_SIDE_STRETCH)
    table = _plain_table([t("tubes.jcol_signal"), t("tubes.jcol_pins"),
                          t("tubes.jcol_electrode")], "tip.tubes_j_table")
    layout.addWidget(table, _WIRING_TABLE_STRETCH)
    return box, dict(wiring_note=wiring_note, panel_map=panel_map, connection_text=text,
                     wiring_table=table)


def _build_analogs_page() -> Tuple[QWidget, _Widgets]:
    page = QWidget()
    layout = QVBoxLayout(page)
    note = _note(t("tubes.analogs_legend"), muted=True)
    layout.addWidget(note)
    table = _plain_table(
        [t("tubes.acol_tube"), t("tubes.acol_relation"), t("tubes.acol_base"),
         t("tubes.col_socket"), *(t(k) for _, k in ANALOG_COLUMNS), t("tubes.acol_mine")],
        "tip.tubes_analogs_table")
    layout.addWidget(table, 1)
    return page, dict(analogs_table=table, analogs_note=note)


def _build_models_page() -> Tuple[QWidget, _Widgets]:
    """The curves of the models; beside them their parameters, or the user's
    scans to lay over them."""
    page = QWidget()
    layout = QHBoxLayout(page)
    side = QTabWidget()
    params_page = QWidget()
    column = QVBoxLayout(params_page)
    column.addWidget(QLabel(t("tubes.models_params")))
    table = _plain_table(["", *MODEL_NAMES.values()], "tip.tubes_model_params")
    column.addWidget(table, 1)
    note = _note(muted=True)
    column.addWidget(note)
    overlay = ScanOverlay()
    for one, (title_key, tip_key) in zip((params_page, overlay), MODEL_SIDE_PAGES):
        side.setTabToolTip(side.addTab(one, t(title_key, count=0)), t(tip_key))
    layout.addWidget(side, _MODEL_SIDE_STRETCH)
    plot = pg.PlotWidget(background=COLOR_WHITE)
    plot.setToolTip(t("tip.tubes_model_plot"))
    plot.showGrid(x=True, y=True)
    plot.setLabel("bottom", t("tubes.plot_ua"))
    plot.setLabel("left", t("tubes.plot_ia"))
    layout.addWidget(plot, _MODEL_PLOT_STRETCH)
    return page, dict(models_side=side, model_table=table, model_note=note, overlay=overlay,
                      model_plot=plot)


def _build_mine_page() -> Tuple[QWidget, _Widgets]:
    """The user's own measurements of the tube."""
    page = QWidget()
    layout = QVBoxLayout(page)
    counts = _note()
    layout.addWidget(counts)
    table = _plain_table([t("tubes.mine_lamp"), t("tubes.mine_date"), t("tubes.mine_name")],
                         "tip.tubes_mine_table")
    layout.addWidget(table, 1)
    return page, dict(mine_counts=counts, mine_table=table)


def _build_sheets_page() -> Tuple[QWidget, _Widgets]:
    page = QWidget()
    layout = QVBoxLayout(page)
    note = _note()
    layout.addWidget(note)
    sheets = QListWidget()
    sheets.setToolTip(t("tip.tubes_sheets_list"))
    layout.addWidget(sheets, 1)
    open_button = QPushButton(t("tubes.sheets_open"))
    open_button.setToolTip(t("tip.tubes_sheets_open"))
    layout.addWidget(open_button, 0, Qt.AlignmentFlag.AlignLeft)
    return page, dict(sheets_note=note, sheets_list=sheets, sheets_open=open_button)


class TubeCard(QWidget):
    """The card of the row selected; ``set_record(None)`` empties it."""

    star_toggled = Signal(str, bool)     # the tube of the card and whether it has its star now

    def __init__(self, records: Sequence[TubeRecord], panel: Panel,
                 limits: Dict[str, float], datasheets: Path,
                 parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._records = tuple(records)
        self._panel = panel
        self._limits = limits
        self._datasheet_folder = datasheets
        self._record: Optional[TubeRecord] = None
        # what is to be said of the models themselves, before what is drawn
        self._told_of_the_models: List[str] = []
        self.w = build_card_widgets(self, panel)
        self.w.overlay.changed.connect(self._draw_models)
        self.w.star_button.clicked.connect(self._on_star)
        self.w.sheets_open.clicked.connect(self._open_selected_sheet)
        self.w.sheets_list.itemActivated.connect(lambda item: self.open_datasheet(
            Path(item.data(Qt.ItemDataRole.UserRole))))
        self.set_record(None)

    def record(self) -> Optional[TubeRecord]:
        return self._record

    def show_star(self, on: bool) -> None:
        """Whether the tube of the card is a favourite; nothing is asked of
        the host."""
        self.w.star_button.setChecked(on)
        self.w.star_button.setText(STAR_ON if on else STAR_OFF)

    def _on_star(self, on: bool) -> None:
        if self._record is not None:
            self.show_star(on)
            self.star_toggled.emit(self._record.key, on)

    def set_context(self, records: Sequence[TubeRecord], panel: Panel,
                    limits: Dict[str, float], datasheets: Path) -> None:
        """The rows the analogs come from, the panel and the limits; the
        card shown is emptied until a row is set again."""
        self._records = tuple(records)
        self._panel = panel
        self._limits = limits
        self._datasheet_folder = datasheets
        self.w.panel_map.set_panel(panel)
        self.set_record(None)

    def set_record(self, record: Optional[TubeRecord]) -> None:
        self._record = record
        self.setEnabled(record is not None)
        if record is None:
            self._clear()
            return
        self._fill_header(record)
        self._fill_modes(record)
        self._fill_pinout(record)
        self._fill_analogs(record)
        self._fill_models(record)
        self._fill_mine(record)
        self._fill_sheets(record)

    def _clear(self) -> None:
        """No tube: every page empty -- none keeps what the last tube had."""
        w = self.w
        for f in fields(w):
            widget = getattr(w, f.name)
            if isinstance(widget, QTableWidget):
                widget.setRowCount(0)
            elif isinstance(widget, QListWidget):
                widget.clear()
            elif isinstance(widget, QLabel) and f.name not in _LASTING_LABELS:
                widget.clear()
        w.title.setText(t("tubes.no_selection"))
        w.wiring_note.hide()
        _clear_layout(w.badges)
        w.pinout_view.set_basing(None)
        w.panel_map.set_highlight(None)
        w.overlay.set_record(None)
        w.model_plot.clear()
        self._show_plot_axes(False)

    # ── header ──
    def _fill_header(self, record: TubeRecord) -> None:
        w = self.w
        w.title.setText(record.key)
        w.names.setText(DOT_JOINER.join(record.names))
        w.line.setText(t("tubes.card_line", kind=kind_label(record.kind, full=True),
                         base=base_label(record.base), heater=heater_text(record)))
        _clear_layout(w.badges)
        for text, bg, fg in self.badges(record):
            w.badges.addWidget(_badge(text, bg, fg))

    def badges(self, record: TubeRecord) -> List[Tuple[str, str, str]]:
        """(text, background, foreground) of each badge of the header."""
        out: List[Tuple[str, str, str]] = []
        if record.reference_only:
            out.append((t("tubes.badge_reference_only"), COLOR_BADGE_SIM_BG, COLOR_BADGE_SIM_FG))
            fits, reasons = fits_the_tester(record, self._limits)
            if fits:
                out.append((t("tubes.badge_tester_can"), COLOR_BADGE_OK_BG, COLOR_BADGE_OK_FG))
            else:
                out.append((t("tubes.badge_tester_cannot",
                              reasons="; ".join(beyond_text(r) for r in reasons)),
                            COLOR_BADGE_BAD_BG, COLOR_BADGE_BAD_FG))
        else:
            if record.socket == self._panel.external_letter:
                out.append((t("tubes.badge_external", letter=record.socket),
                            COLOR_BADGE_BG, COLOR_BADGE_FG))
            else:
                out.append((t("tubes.badge_socket", socket=record.socket),
                            COLOR_BADGE_BG, COLOR_BADGE_FG))
            # a tester entry is within the tester by its card
            out.append((t("tubes.badge_tester_can"), COLOR_BADGE_OK_BG, COLOR_BADGE_OK_FG))
        if record.models:
            names = DOT_JOINER.join(MODEL_NAMES[m] for m in record.models if m in MODEL_NAMES)
            text = t("tubes.badge_models", models=names)
            if record.model_borrowed_from:
                text += " (" + t("tubes.badge_borrowed", tube=record.model_borrowed_from) + ")"
            out.append((text, COLOR_BADGE_BG, COLOR_BADGE_FG))
        else:
            out.append((t("tubes.badge_no_model"), COLOR_BADGE_BG, COLOR_BADGE_FG))
        if record.measurements or record.health_records:
            out.append((t("tubes.badge_mine", scans=record.measurements,
                          health=record.health_records),
                        COLOR_BADGE_MINE_BG, COLOR_BADGE_MINE_FG))
        return out

    # ── modes and SRK ──
    def _fill_modes(self, record: TubeRecord) -> None:
        table = self.w.modes_table
        rows = mode_rows(record)
        twin = sheet_twin(rows)
        tester = next((r for r in rows if r.kind == MODE_ROW_TESTER), None)
        differs = differing_values(tester, twin) if tester and twin else frozenset()
        table.setRowCount(len(rows))
        for i, row in enumerate(rows):
            bold = row.kind != MODE_ROW_SHEET
            table.setItem(i, 0, table_item(self.mode_label(row), bold))
            for j, (key, _) in enumerate(MODE_COLUMNS, start=1):
                table.setItem(i, j, table_item(self._mode_value(row, key), bold))
                if row is tester and key in differs:
                    table.item(i, j).setBackground(QBrush(QColor(COLOR_WARN_BG)))
            source = t("tubes.source_card") if row.source is None else source_text(row.source)
            table.setItem(i, len(MODE_COLUMNS) + 1, table_item(source, bold))
            if row.note:
                # what the datasheet says about the mode: how a value was
                # derived, per tube or per stage, what a figure stands for
                for j in range(table.columnCount()):
                    table.item(i, j).setToolTip(row.note)
        table.resizeColumnsToContents()
        table.horizontalHeader().setStretchLastSection(True)
        notes = [t("tubes.modes_note_tester")] if tester else []
        if record.systems_together:
            # its current, S and limits are twice those of the datasheet rows
            notes.append(card_note_text(record))
        if differs and twin is not None:
            notes.append(t("tubes.modes_note_differs", values=", ".join(
                f"{symbol_text(key)} {number_text(tester.values[key])} / "
                f"{number_text(twin.values[key])}" for key in sorted(differs))))
        if any(row.computed for row in rows):
            notes.append(t("tubes.modes_note_computed", mark=COMPUTED_MARK))
        if any(row.note for row in rows):
            notes.append(t("tubes.modes_note_notes"))
        if not any(row.kind == MODE_ROW_SHEET for row in rows):
            notes.append(t("tubes.modes_none"))
        self.w.modes_note.setText(" ".join(notes))
        self.w.limits_label.setText(self.limits_html(record))

    @staticmethod
    def mode_label(row: ModeRow) -> str:
        if row.kind == MODE_ROW_TESTER:
            return t("tubes.mode_tester")
        if row.kind == MODE_ROW_TESTER_TRIODE:
            return t("tubes.mode_tester_triode")
        return sheet_mode_text(row.mode_class, row.circuit, row.connection,
                               row.values.get(MODE_TAP))

    @staticmethod
    def _mode_value(row: ModeRow, key: str) -> str:
        value = row.values.get(key)
        if value is None:
            return ""
        if key == "ra":
            text = number_text(value / OHM_PER_KOHM)
        else:
            text = number_text(value)
        return text + (COMPUTED_MARK if key in row.computed else "")

    def limits_html(self, record: TubeRecord) -> str:
        rows: List[str] = [f"<b>{t('tubes.limits_head')}</b>"]
        lamp = record.lamp

        def line(label_key: str, text: str) -> None:
            rows.append(f"{t(label_key)}: <b>{text}</b>")

        if lamp is not None:
            if lamp.ua_max_limit:
                line("tubes.limit_ua", t("tubes.value_v", v=number_text(lamp.ua_max_limit)))
            scope = limit_scope_text(record)
            if lamp.pa_max:
                line("tubes.limit_pa", t("tubes.value_w", v=number_text(lamp.pa_max)) + scope)
                if still_air_text(record):
                    rows.append(still_air_text(record))
            if lamp.pig2_max:
                line("tubes.limit_pg2",
                     t("tubes.value_w", v=number_text(lamp.pig2_max)) + scope)
            if lamp.ia_max_limit:
                line("tubes.limit_ia",
                     t("tubes.value_ma", v=number_text(lamp.ia_max_limit)) + scope)
        else:
            rows.append(t("tubes.no_value"))
        ref = lookup_tube(record.model) if record.model else None
        if ref is not None and ref.caps is not None:
            caps = ref.caps
            # those of another tube are called so, as its model is
            whose = (f" ({t('tubes.badge_borrowed', tube=record.model_borrowed_from)})"
                     if record.model_borrowed_from else "")
            rows.append(f"<br><b>{t('tubes.caps_head')}{whose}</b>")
            if caps.ccg1:
                # some sheets print no capacitance of the anode to the rest
                rows.append(t("tubes.caps_pentode", cin=number_text(caps.ccg1),
                              cout=number_text(caps.ccp) if caps.ccp else t("tubes.no_value"),
                              cag=number_text(caps.cpg1)))
            else:
                rows.append(t("tubes.caps_triode", cgk=number_text(caps.ccg),
                              cga=number_text(caps.cgp), cak=number_text(caps.ccp)))
        if lamp is not None:
            rows.append(f"<br><b>{t('tubes.tester_head')}</b>")
            rows.append(t("tubes.tester_line", socket=lamp.socket, warmup=lamp.warmup_s))
        return "<br>".join(rows)

    # ── pinout and wiring ──
    def _fill_pinout(self, record: TubeRecord) -> None:
        w = self.w
        w.pinout_view.set_basing(record.basing)
        layout = w.pinout_view.layout_shown()
        w.legend.setText(legend_html(layout.legend) if layout is not None else "")
        w.heater_line.setText(self.heater_pins_text(record))
        w.pinout_source.setText(pinout_source_line(record, self._panel))
        letter = record.socket or None
        w.panel_map.set_highlight(letter)
        external = record.socket == self._panel.external_letter
        w.wiring_table.setHidden(not external)
        note = card_note_text(record)
        w.wiring_note.setText(f"<b>{note}</b>" if note else "")
        w.wiring_note.setHidden(not note)
        if record.reference_only:
            w.connection_text.setText(t("tubes.reference_only_note"))
        elif external:
            self._fill_external(record)
        else:
            w.connection_text.setText(self.connection_html(record))

    def heater_pins_text(self, record: TubeRecord) -> str:
        if record.tube is None or not record.tube.heater:
            return ""
        option = ((heater_option_for(record.tube, record.lamp) if record.lamp else None)
                  or record.tube.heater[0])
        return t("tubes.heater_pins", heater=heater_text(record),
                 pins=_terminals_text(option.between))

    def connection_html(self, record: TubeRecord) -> str:
        socket = self._panel.sockets.get(record.socket)
        if socket is None:
            return ""
        lines = [t("tubes.socket_line", socket=record.socket, base=base_label(socket.base))]
        for anode, pins in sorted(anode_pins_of_tester(record, self._panel).items()):
            lines.append(t("tubes.anode_to_pins", anode=anode, pins=_pins_text(pins)))
        heater = sorted(p for p, s in socket.pins.items() if s in HEATER_SIGNALS)
        if heater:
            lines.append(t("tubes.heater_to_pins", pins=_pins_text(heater)))
        if record.basing is not None:
            internal = record.basing.pins_of(ELECTRODE_INTERNAL)
            if internal:
                key = "tubes.ic_note_one" if len(internal) == 1 else "tubes.ic_note"
                lines.append(t(key, pins=_pins_text(internal)))
        return "<br>".join(lines)

    def _fill_external(self, record: TubeRecord) -> None:
        w = self.w
        leads = external_wiring(record, self._panel)
        w.wiring_table.setRowCount(len(leads))
        for i, lead in enumerate(leads):
            w.wiring_table.setItem(i, 0, table_item(lead.signal, bold=True))
            w.wiring_table.setItem(i, 1, table_item(_pins_text(lead.pins) if lead.pins
                                               else t("tubes.no_value")))
            electrodes = " + ".join(pin_label_text([e]) for e in lead.electrodes)
            w.wiring_table.setItem(i, 2, table_item(electrodes or t("tubes.j_not_used")))
        w.wiring_table.resizeColumnsToContents()
        w.wiring_table.horizontalHeader().setStretchLastSection(True)
        resistors = {}
        for socket in self._panel.sockets.values():
            resistors.update(socket.series_ohm)
        series = ", ".join(f"{signal} {ohms_text(ohms)}"
                           for signal, ohms in sorted(resistors.items()))
        text = t("tubes.external_note", letter=record.socket)
        if series:
            text += "<br>" + t("tubes.series_note", resistors=series)
        w.connection_text.setText(text)

    # ── analogs ──
    def analog_rows(self, record: TubeRecord) -> List[Tuple[str, str, Optional[TubeRecord]]]:
        """(name, relation text, the row whose values are shown or None for
        "the same tube") for the selected row and its analogs."""
        rows: List[Tuple[str, str, Optional[TubeRecord]]] = [
            (record.key, t("tubes.rel_selected"), record)]
        listed = {record.key}
        if record.tube is not None:
            for name in record.tube.names:
                origin = t(ORIGIN_KEYS[name.origin]) if name.origin in ORIGIN_KEYS else ""
                relation = t(RELATION_KEYS[name.relation])
                rows.append((name.name, f"{relation} ({origin})" if origin else relation, None))
                listed.add(name.name)
            tubes = [other.tube for other in self._records if other.tube is not None]
            for key, relation in linked_tubes(record.tube, tubes):
                for other in self._records:
                    if other.tube is not None and other.tube.key == key \
                            and other.key not in listed:
                        rows.append((other.key, t(RELATION_KEYS[relation]), other))
                        listed.add(other.key)
        else:
            for name in record.names:
                rows.append((name, t(RELATION_KEYS[RELATION_EQUIVALENT]), None))
                listed.add(name)
        for other in similar_records(record, self._records, _SIMILAR_SHOWN):
            if other.key not in listed:
                rows.append((other.key, t("tubes.rel_by_values"), other))
                listed.add(other.key)
        return rows

    def _fill_analogs(self, record: TubeRecord) -> None:
        table = self.w.analogs_table
        rows = self.analog_rows(record)
        own = table_values(record)
        table.setRowCount(len(rows))
        for i, (name, relation, other) in enumerate(rows):
            first = i == 0
            values = table_values(other) if other is not None else own
            base = other.base if other is not None else record.base
            socket = other.socket if other is not None else record.socket
            cells = [name, relation, base_label(base), socket or t("tubes.no_value")]
            for key, _ in ANALOG_COLUMNS:
                value = values.get(key)
                if other is None:
                    cells.append(SAME_VALUE)        # another name of the same tube
                else:
                    cells.append(number_text(value) if value is not None
                                 else t("tubes.no_value"))
            mine = ((other.measurements, other.health_records) if other is not None
                    else (0, 0))
            cells.append(f"{mine[0]} / {mine[1]}" if any(mine) else "")
            for j, text in enumerate(cells):
                table.setItem(i, j, table_item(text, bold=first))
            if other is not None and not first:
                for j, (key, _) in enumerate(ANALOG_COLUMNS, start=4):
                    a, b = own.get(key), values.get(key)
                    if a is not None and b is not None and not math.isclose(a, b, rel_tol=_ANALOG_DIFFERENCE_REL):
                        table.item(i, j).setBackground(QBrush(QColor(COLOR_WARN_BG)))
        table.resizeColumnsToContents()
        table.horizontalHeader().setStretchLastSection(True)

    # ── models ──
    def _fill_models(self, record: TubeRecord) -> None:
        w = self.w
        w.overlay.set_record(record)
        w.models_side.setTabText(SIDE_SCANS, t(MODEL_SIDE_PAGES[SIDE_SCANS][0],
                                               count=record.measurements))
        ref = lookup_tube(record.model) if record.model else None
        if ref is None:
            w.model_table.setRowCount(0)
            self._told_of_the_models = [t("tubes.models_none")]
            self._draw_models()
            return
        columns = [ref.koren, ref.reefman, ref.dempwolf]
        names: List[str] = []
        for params in columns:
            if params is None:
                continue
            for f in fields(params):
                value = getattr(params, f.name)
                if isinstance(value, (int, float)) and f.name not in names:
                    names.append(f.name)
        w.model_table.setRowCount(len(names))
        for i, name in enumerate(names):
            w.model_table.setItem(i, 0, table_item(symbol_text(name), bold=True))
            for j, params in enumerate(columns, start=1):
                value = getattr(params, name, None) if params is not None else None
                text = (number_text(value) if isinstance(value, (int, float))
                        and not isinstance(value, bool) else t("tubes.no_value"))
                w.model_table.setItem(i, j, table_item(text))
        w.model_table.resizeColumnsToContents()
        note = []
        if record.model_borrowed_from:
            note.append(t("tubes.models_borrowed", tube=record.model_borrowed_from))
        failed = [model_type for model_type in models_in_order(record)
                  if load_reference_model(record.model, model_type) is None]
        if failed:
            log.warning("Reference models %s of %s did not load", failed, record.model)
            note.append(t("tubes.models_failed", models=DOT_JOINER.join(
                MODEL_NAMES.get(m, m) for m in failed)))
        self._told_of_the_models = note
        self._draw_models()

    def _draw_models(self) -> None:
        """The plot of the models page: the scans ticked over the model in
        their regime, else the models around the tester's point. Under the table
        stands what is drawn: said when the tube was chosen, it was "Ug2 = 250 V"
        under the curves of a scan in triode connection."""
        record, w = self._record, self.w
        w.model_plot.clear()
        drawn, drawn_at = False, []
        if record is not None:
            ticked = w.overlay.ticked()
            if ticked:
                model, model_type = w.overlay.model()
                draw_overlay(w.model_plot, record, ticked, model, model_type)
                drawn, drawn_at = True, regime_of_scans(ticked)
            elif record.model is not None and lookup_tube(record.model) is not None:
                point = operating_point(record)
                drawn, drawn_at = point is not None, self._regime_of(point)
                if point is not None:
                    self._plot_models(record, point)
        w.model_note.setText(" ".join([*self._told_of_the_models, *drawn_at]))
        # an empty plot shows no axes: kept, they would read the last tube's
        self._show_plot_axes(drawn)

    @staticmethod
    def _regime_of(point: Optional[RatedPoint]) -> List[str]:
        """What the models are drawn around, in words."""
        if point is None:
            return [t("tubes.models_no_point")]
        # (levels run from the least negative to the most negative)
        said = [levels_text(point.ug2, _levels(point.ug1))]
        return said if point.from_card else [*said, t("tubes.models_sheet_point")]

    def _show_plot_axes(self, shown: bool) -> None:
        plot = self.w.model_plot.getPlotItem()
        for side in ("bottom", "left"):
            plot.showAxis(side, shown)

    def _plot_models(self, record: TubeRecord, point: RatedPoint) -> None:
        plot = self.w.model_plot
        plot.addLegend(labelTextColor=COLOR_PINOUT_TEXT)
        ua, ug2, levels = point.ua, point.ug2, _levels(point.ug1)
        ua_end = ua * UA_SPAN
        ua_axis = np.linspace(1.0, ua_end, REFERENCE_CURVE_POINTS)
        top = point.ia or 0.0
        labelled = False
        for model_type in models_in_order(record):
            model = load_reference_model(record.model, model_type)
            if model is None:
                continue
            color, style = MODEL_PLOT_COLORS[model_type], MODEL_DASHES[model_type]
            for i, ug1 in enumerate(levels):
                curve = np.asarray(model.ia_array(ua_axis, ug1, ug2), dtype=float)
                plot.plot(ua_axis, curve, pen=pg.mkPen(color, width=MODEL_PLOT_WIDTH, style=style),
                          name=MODEL_NAMES[model_type] if i == 0 else None)
                top = max(top, float(np.nanmax(curve)))
                if not labelled:
                    # the levels are named once, at the ends of the first model
                    label = pg.TextItem(number_text(ug1), color=COLOR_SECONDARY_TEXT,
                                        anchor=(0, 0.5))
                    label.setPos(ua_end, float(curve[-1]))
                    plot.addItem(label)
            labelled = True
        y_max = top * REFERENCE_PLOT_HEADROOM
        pa_max = record.lamp.pa_max if record.lamp is not None else None
        if pa_max:
            plot.plot(*power_hyperbola(pa_max, ua * UA_SPAN, y_max),
                      pen=pg.mkPen(MODEL_PLOT_PA_COLOR, width=MODEL_PLOT_WIDTH,
                                   style=Qt.PenStyle.DashLine),
                      name=t("tubes.plot_pa", pa=number_text(pa_max)))
        if point.ia is not None:
            plot.plot([ua], [point.ia], pen=None, symbol="o", symbolBrush=MODEL_PLOT_POINT_COLOR,
                      symbolSize=MODEL_PLOT_POINT_SIZE,
                      name=t("tubes.plot_tester" if point.from_card else "tubes.plot_sheet"))
        plot.setXRange(0, ua_end * REFERENCE_LABEL_ROOM, padding=0)
        plot.setYRange(0, y_max, padding=0)

    # ── my measurements ──
    def _fill_mine(self, record: TubeRecord) -> None:
        w = self.w
        w.mine_counts.setText(t("tubes.mine_counts", scans=record.measurements,
                                health=record.health_records))
        files = user_scan_files(record.key) if not record.reference_only else []
        w.mine_table.setRowCount(len(files))
        for i, entry in enumerate(files):
            w.mine_table.setItem(i, 0, table_item(entry.lamp_id))
            w.mine_table.setItem(i, 1, table_item(entry.when))
            w.mine_table.setItem(i, 2, table_item(entry.name))
        w.mine_table.resizeColumnsToContents()
        w.mine_table.horizontalHeader().setStretchLastSection(True)

    # ── datasheets ──
    def _fill_sheets(self, record: TubeRecord) -> None:
        w = self.w
        sheets = local_datasheets(record, self._datasheet_folder)
        w.sheets_list.clear()
        menu = w.sheets_button.menu()
        menu.clear()
        for sheet in sheets:
            text = t("tubes.sheet_item", maker=sheet.maker, file=sheet.path.name)
            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, str(sheet.path))
            w.sheets_list.addItem(item)
            action = menu.addAction(text)
            action.triggered.connect(lambda _on=False, p=sheet.path: self.open_datasheet(p))
        w.sheets_button.setEnabled(bool(sheets))
        w.sheets_open.setEnabled(bool(sheets))
        w.sheets_list.setHidden(not sheets)
        if sheets:
            note = t("tubes.sheets_count", count=len(sheets))
        elif self._datasheet_folder.is_dir():
            note = t("tubes.sheets_none")
        else:
            # (a path has no spaces to be wrapped at, and would widen the card)
            path = str(self._datasheet_folder)
            note = t("tubes.sheets_no_folder", folder=path.replace(os.sep, os.sep + MAY_BREAK))
        w.sheets_note.setText(note)
        if sheets:
            w.sheets_list.setCurrentRow(0)

    def _open_selected_sheet(self) -> None:
        item = self.w.sheets_list.currentItem()
        if item is not None:
            self.open_datasheet(Path(item.data(Qt.ItemDataRole.UserRole)))

    def open_datasheet(self, path: Path) -> bool:
        """Open a local datasheet in the system's viewer; say so if it fails."""
        opened = QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))
        if not opened:
            log.warning("Datasheet %s could not be opened", path)
            QMessageBox.warning(self, t("tubes.sheets_title"),
                                t("tubes.sheets_failed", file=str(path)))
        return opened


def _clear_layout(layout: QHBoxLayout) -> None:
    """Empty a row of badges at once: a widget only scheduled for deletion
    would stay painted over the new badges until the event loop runs."""
    while layout.count():
        item = layout.takeAt(0)
        widget = item.widget()
        if widget is not None:
            widget.setParent(None)
            widget.deleteLater()


def _levels(ug1: float) -> List[float]:
    """Grid levels of the model curves: the tester's bias on a round step,
    two levels each side, none above zero."""
    target = abs(ug1) / LEVEL_SHARE if ug1 else LEVEL_STEPS[0]
    step = min(LEVEL_STEPS, key=lambda s: abs(math.log(s / target)) if target > 0 else s)
    centre = round(ug1 / step) * step
    levels = [centre + k * step for k in range(_LEVELS_EACH_SIDE, -_LEVELS_EACH_SIDE - 1, -1)]
    return [round(level, 6) for level in levels if level <= 0.0]
