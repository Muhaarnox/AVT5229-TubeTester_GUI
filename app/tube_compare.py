"""Tube types side by side: the view that takes the card's place under the
reference table when the user compares the tubes marked.

Four pages render ``lm19.tube_reference_compare``: the parameters with
the change from the base; the pinouts drawn side by side, each with what
it means against the base's; the typical modes of the datasheets by kind;
the reference model curves of the tubes on common grid levels. The first
tube marked is the base. Nothing here is written anywhere.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Collection, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QTabWidget,
    QTableWidget,
    QVBoxLayout,
    QWidget,
)

from app.pinout_view import PinoutView, pin_label_text
from app.tube_card_builder import (
    COMPUTED_MARK,
    DOT_JOINER,
    MODEL_NAMES,
    base_label,
    heater_values_text,
    kind_label,
    number_text,
    pinout_source_line,
    sheet_mode_text,
    source_text,
    table_item,
)
from app.tube_card_text import MINUS
from app.ui_theme import (
    COLOR_BADGE_BAD_BG,
    COLOR_BADGE_BAD_FG,
    COLOR_BADGE_BG,
    COLOR_BADGE_FG,
    COLOR_BADGE_OK_BG,
    COLOR_BADGE_OK_FG,
    COLOR_COMPARE_BASE_BG,
    COLOR_COMPARE_BASE_FG,
    COLOR_PINOUT_TEXT,
    COLOR_WARN_BG,
    COLOR_WHITE,
    REFERENCE_TABLE_ROW_PX,
    STYLE_MUTED_SMALL,
    apply_no_margin,
    badge_stylesheet,
)
from i18n_setup import t
from lm19.plot_style import (
    COLOR_LEGEND_NEUTRAL,
    COMPARE_PA_COLOR,
    MODEL_PLOT_POINT_COLOR,
    MODEL_PLOT_POINT_SIZE,
    MODEL_PLOT_WIDTH,
    REFERENCE_CURVE_POINTS,
    REFERENCE_LEVEL_COLORS,
    REFERENCE_PLOT_HEADROOM,
)
from lm19.tube_catalog import (
    HEATER_SIGNALS,
    MODE_CIRCUIT_PUSH_PULL,
    SIGNAL_ELECTRODE,
    Panel,
    PinElectrode,
    TypicalMode,
    is_cap,
)
from lm19.tube_reference import MODE_ROW_TESTER, TubeRecord, mode_rows
from lm19.tube_reference_compare import (
    CURVES_DRAWN,
    CURVES_NO_MODEL,
    CURVES_NO_SCREEN,
    CURVES_SAME_MODEL,
    DIFFERENCE_SHOWN_REL,
    MODES_NOT_IN_REFERENCE,
    PINOUT_DIFFERS_FROM_BASE,
    PINOUT_NOT_KNOWN,
    PINOUT_OTHER_BASE,
    PINOUT_SAME_AS_BASE,
    ROW_BASE,
    ROW_HEATER,
    ROW_IA,
    ROW_IG2,
    ROW_IK_MAX,
    ROW_KIND,
    ROW_MINE,
    ROW_MODELS,
    ROW_MU,
    ROW_PA_MAX,
    ROW_PG2_MAX,
    ROW_RI,
    ROW_S,
    ROW_TESTER_MODE,
    ROW_UA_MAX,
    CurvePlan,
    ModeKind,
    PinDifference,
    PinoutComparison,
    compare_pinout,
    curve_plan,
    load_reference_model,
    mode_cell,
    mode_kinds,
    parameter_rows,
)
from lm19.constants import MW_PER_W, OHM_PER_KOHM, PERCENT
from app.plotting.overlays import power_hyperbola

log = logging.getLogger(__name__)

# the pages, in order: (title key, tooltip key)
COMPARE_PAGES = (("tubes.cmp_tab_params", "tip.tubes_cmp_tab_params"),
                 ("tubes.cmp_tab_pinouts", "tip.tubes_cmp_tab_pinouts"),
                 ("tubes.cmp_tab_modes", "tip.tubes_cmp_tab_modes"),
                 ("tubes.cmp_tab_curves", "tip.tubes_cmp_tab_curves"))
PAGE_PARAMS, PAGE_PINOUTS, PAGE_MODES, PAGE_CURVES = range(len(COMPARE_PAGES))
# the title of each row of the parameters page
ROW_LABEL_KEYS: Dict[str, str] = {
    ROW_KIND: "tubes.cmp_row_kind", ROW_BASE: "tubes.cmp_row_base",
    ROW_HEATER: "tubes.cmp_row_heater", ROW_TESTER_MODE: "tubes.cmp_row_mode",
    ROW_IA: "tubes.col_ia", ROW_IG2: "tubes.col_ig2", ROW_S: "tubes.col_s",
    ROW_RI: "tubes.col_ri", ROW_MU: "tubes.cmp_row_mu", ROW_UA_MAX: "tubes.cmp_row_ua_max",
    ROW_PA_MAX: "tubes.cmp_row_pa_max", ROW_PG2_MAX: "tubes.cmp_row_pg2_max",
    ROW_IK_MAX: "tubes.cmp_row_ik_max", ROW_MODELS: "tubes.cmp_row_models",
    ROW_MINE: "tubes.cmp_row_mine"}
# where the values of each row come from: the tooltip of every cell of it
ROW_SOURCE_KEYS: Dict[str, str] = {
    ROW_KIND: "tip.tubes_cmp_src_reference", ROW_BASE: "tip.tubes_cmp_src_reference",
    ROW_HEATER: "tip.tubes_cmp_src_reference", ROW_TESTER_MODE: "tip.tubes_cmp_src_card",
    ROW_IA: "tip.tubes_cmp_src_card", ROW_IG2: "tip.tubes_cmp_src_card",
    ROW_S: "tip.tubes_cmp_src_card", ROW_RI: "tip.tubes_cmp_src_card",
    ROW_MU: "tip.tubes_cmp_src_card", ROW_UA_MAX: "tip.tubes_cmp_src_limits",
    ROW_PA_MAX: "tip.tubes_cmp_src_limits", ROW_PG2_MAX: "tip.tubes_cmp_src_limits",
    ROW_IK_MAX: "tip.tubes_cmp_src_limits", ROW_MODELS: "tip.tubes_cmp_src_models",
    ROW_MINE: "tip.tubes_cmp_src_mine"}
# what a pinout is against the base's: its text and its badge
PINOUT_BADGES: Dict[str, Tuple[str, str]] = {
    PINOUT_SAME_AS_BASE: (COLOR_BADGE_OK_BG, COLOR_BADGE_OK_FG),
    PINOUT_DIFFERS_FROM_BASE: (COLOR_BADGE_BAD_BG, COLOR_BADGE_BAD_FG),
    PINOUT_OTHER_BASE: (COLOR_BADGE_BG, COLOR_BADGE_FG),
    PINOUT_NOT_KNOWN: (COLOR_WARN_BG, COLOR_PINOUT_TEXT)}
BASE_BADGE = (COLOR_COMPARE_BASE_BG, COLOR_COMPARE_BASE_FG)
# a tube of the comparison is told by its line on the curves page
TUBE_DASHES = (Qt.PenStyle.SolidLine, Qt.PenStyle.DashLine, Qt.PenStyle.DotLine,
               Qt.PenStyle.DashDotLine)
MODE_JOINER = " / "

# ── module local constants ──
# four drawings side by side must not widen the window: each may shrink
# below the size a single drawing keeps
_PINOUT_MIN_PX = 200
_LEGEND_COLUMNS = 2           # tubes and levels: half as tall over the curves


def _table(tip_key: str) -> QTableWidget:
    table = QTableWidget(0, 0)
    table.setToolTip(t(tip_key))
    table.verticalHeader().setVisible(False)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
    table.setShowGrid(False)
    table.setWordWrap(True)
    return table


def _note() -> QLabel:
    label = QLabel()
    label.setWordWrap(True)
    label.setStyleSheet(STYLE_MUTED_SMALL)
    return label


def _share_columns(table: QTableWidget) -> None:
    """The titles of the rows as wide as they need, the tubes alike."""
    header = table.horizontalHeader()
    header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
    for column in range(1, table.columnCount()):
        header.setSectionResizeMode(column, QHeaderView.ResizeMode.Stretch)


def change_text(change: float) -> str:
    """A change as a signed whole percentage with a true minus sign; ""
    when it rounds to nothing."""
    pct = round(change * PERCENT)
    return f"{pct:+d}".replace("-", MINUS) if pct else ""


def _top_within(curve: np.ndarray, ua_axis: np.ndarray, pa_max: Optional[float]) -> float:
    """The highest current of a curve the tube may carry: up to where the
    anode takes its whole limit. A power triode drawn as far as a pentode
    beside it runs to amperes, and a scale that holds them lays every other
    tube on the axis. Without a limit, the highest of the curve."""
    allowed = curve if not pa_max else curve[ua_axis * curve <= pa_max * MW_PER_W]
    allowed = allowed[np.isfinite(allowed)]
    return float(allowed.max()) if allowed.size else 0.0


def value_text(code: str, value: object) -> str:
    """What one row of the parameters page shows for one tube."""
    if value is None:
        return t("tubes.no_value")
    if code == ROW_KIND:
        return kind_label(str(value), full=True)
    if code == ROW_BASE:
        base, socket = value  # type: ignore[misc]
        return DOT_JOINER.join((base_label(base), socket or t("tubes.no_socket")))
    if code == ROW_HEATER:
        return heater_values_text(*value)  # type: ignore[misc]
    if code == ROW_TESTER_MODE:
        return MODE_JOINER.join(number_text(v) if v is not None else t("tubes.no_value")
                                for v in value)  # type: ignore[union-attr]
    if code == ROW_MODELS:
        types, borrowed = value  # type: ignore[misc]
        if not types:
            return t("tubes.cmp_no_model")
        text = DOT_JOINER.join(MODEL_NAMES[m] for m in types if m in MODEL_NAMES)
        return text + (" " + t("tubes.cmp_borrowed", tube=borrowed) if borrowed else "")
    if code == ROW_MINE:
        scans, health = value  # type: ignore[misc]
        return f"{scans} / {health}"
    return number_text(float(value))  # type: ignore[arg-type]


def mode_values_text(values: Dict[str, float], circuit: Optional[str] = None,
                     computed: Collection[str] = ()) -> str:
    """A mode in one line: the voltages and Ia, then Ra (plate to plate in
    push-pull), the power and the distortion where the sheet gives them; a
    value the sheet does not print but that is derived carries the mark."""
    def value(key: str, scale: float = 1.0) -> str:
        return number_text(values[key] / scale) + (COMPUTED_MARK if key in computed else "")

    volts = "/".join(value(k) for k in ("ua", "ug2", "ug1") if k in values)
    parts = [t("tubes.cmp_mode_point", volts=volts, ia=value("ia"))
             if "ia" in values else t("tubes.cmp_mode_volts", volts=volts)]
    if "ra" in values:
        key = "tubes.cmp_mode_raa" if circuit == MODE_CIRCUIT_PUSH_PULL else "tubes.cmp_mode_ra"
        parts.append(t(key, ra=value("ra", OHM_PER_KOHM)))
    if "pout" in values:
        parts.append(t("tubes.cmp_mode_pout", pout=value("pout")))
    if "thd" in values:
        parts.append(t("tubes.cmp_mode_thd", thd=value("thd")))
    return DOT_JOINER.join(parts)


def electrodes_text(electrodes: Sequence[PinElectrode]) -> str:
    return pin_label_text(electrodes) if electrodes else t("tubes.no_value")


def difference_text(difference: PinDifference) -> str:
    base, other = electrodes_text(difference.base), electrodes_text(difference.other)
    if is_cap(difference.pin):
        return t("tubes.cmp_pin_cap", base=base, other=other)
    return t("tubes.cmp_pin_one", pin=difference.pin, base=base, other=other)


def pinout_verdict_text(base: TubeRecord, other: TubeRecord,
                        comparison: PinoutComparison) -> str:
    """What the pinout of *other* means against the base's."""
    verdict = comparison.verdict
    if verdict == PINOUT_SAME_AS_BASE:
        if comparison.same_socket:
            text = t("tubes.cmp_pin_same_socket", base=base.key, socket=base.socket)
        else:
            text = t("tubes.cmp_pin_same", base=base.key)
        if comparison.renumbered:
            text += " " + t("tubes.cmp_pin_renumbered")
        return text
    if verdict == PINOUT_DIFFERS_FROM_BASE:
        text = t("tubes.cmp_pin_differs", base=base.key, pins="; ".join(
            difference_text(d) for d in comparison.differences))
        # what the base's socket would drive into the other tube
        driven = [d for d in comparison.differences
                  if d.signal in SIGNAL_ELECTRODE or d.signal in HEATER_SIGNALS]
        if base.socket and driven:
            text += " " + t("tubes.cmp_pin_driven", socket=base.socket, tube=other.key,
                            pins="; ".join(t("tubes.cmp_pin_signal", pin=d.pin, signal=d.signal,
                                             other=electrodes_text(d.other))
                                           for d in driven))
        return text
    if verdict == PINOUT_OTHER_BASE:
        if base.socket:
            return t("tubes.cmp_pin_other_base_socket", base=base_label(other.base),
                     socket=base.socket)
        return t("tubes.cmp_pin_other_base", base=base_label(other.base))
    return t("tubes.cmp_pin_unknown")


@dataclass
class PinoutColumn:
    """One tube on the pinouts page."""

    frame: QFrame
    title: QLabel
    view: PinoutView
    verdict: QLabel
    heater: QLabel
    source: QLabel


class TypeComparison(QWidget):
    """The four pages comparing the tubes marked; the first is the base."""

    def __init__(self, panel: Panel, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._panel = panel
        self._records: Tuple[TubeRecord, ...] = ()
        self.pinout_columns: List[PinoutColumn] = []
        self.plan: Optional[CurvePlan] = None
        self._fit_pending = False
        outer = apply_no_margin(QVBoxLayout(self))
        self.tabs = QTabWidget()
        outer.addWidget(self.tabs, 1)

        params = QWidget()
        params_lay = QVBoxLayout(params)
        self.params_table = _table("tip.tubes_cmp_params_table")
        params_lay.addWidget(self.params_table, 1)
        self.params_note = _note()
        params_lay.addWidget(self.params_note)

        pinouts = QWidget()
        pinouts_lay = QVBoxLayout(pinouts)
        self.pinouts_row = QHBoxLayout()
        pinouts_lay.addLayout(self.pinouts_row, 1)

        modes = QWidget()
        modes_lay = QVBoxLayout(modes)
        self.modes_table = _table("tip.tubes_cmp_modes_table")
        # the columns share the table's width: filled while the page is
        # hidden they are narrow, and rows measured then stay lines too tall
        self.modes_table.horizontalHeader().sectionResized.connect(self._fit_mode_rows)
        modes_lay.addWidget(self.modes_table, 1)
        self.modes_note = _note()
        self.modes_note.setText(t("tubes.cmp_note_modes", mark=COMPUTED_MARK))
        modes_lay.addWidget(self.modes_note)

        curves = QWidget()
        curves_lay = QVBoxLayout(curves)
        self.curves_plot = pg.PlotWidget(background=COLOR_WHITE)
        self.curves_plot.showGrid(x=True, y=True)
        self.curves_plot.setLabel("bottom", t("tubes.plot_ua"))
        self.curves_plot.setLabel("left", t("tubes.plot_ia"))
        self.curves_plot.setToolTip(t("tip.tubes_cmp_curves"))
        self.legend = self.curves_plot.addLegend(labelTextColor=COLOR_PINOUT_TEXT,
                                                 colCount=_LEGEND_COLUMNS)
        curves_lay.addWidget(self.curves_plot, 1)
        self.curves_note = _note()
        curves_lay.addWidget(self.curves_note)

        for page, (title_key, tip_key) in zip((params, pinouts, modes, curves), COMPARE_PAGES):
            index = self.tabs.addTab(page, t(title_key))
            self.tabs.setTabToolTip(index, t(tip_key))

    # ── public ──
    def set_context(self, panel: Panel) -> None:
        """The socket panel the pinouts are read against; the tubes come
        with the next ``set_records``."""
        self._panel = panel

    def records(self) -> Tuple[TubeRecord, ...]:
        return self._records

    def set_records(self, records: Sequence[TubeRecord]) -> None:
        """Compare these tubes; the first is the base."""
        self._records = tuple(records)
        self._fill_params()
        self._fill_pinouts()
        self._fill_modes()
        self._fill_curves()

    # ── parameters ──
    def _column_titles(self) -> List[str]:
        return [t("tubes.cmp_base_column", tube=r.key) if i == 0 else r.key
                for i, r in enumerate(self._records)]

    def _fill_params(self) -> None:
        table = self.params_table
        rows = parameter_rows(self._records) if self._records else []
        table.clear()
        table.setColumnCount(len(self._records) + 1)
        table.setHorizontalHeaderLabels(["", *self._column_titles()])
        table.setRowCount(len(rows))
        warn = QBrush(QColor(COLOR_WARN_BG))
        for i, row in enumerate(rows):
            source = t(ROW_SOURCE_KEYS[row.code])
            label = table_item(t(ROW_LABEL_KEYS[row.code]))
            label.setToolTip(source)
            table.setItem(i, 0, label)
            for j, cell in enumerate(row.cells):
                text = value_text(row.code, cell.value)
                change = change_text(cell.change) if cell.change is not None else ""
                if change:
                    text = t("tubes.cmp_change_power" if row.code == ROW_HEATER else "tubes.cmp_change",
                             value=text, change=change)
                item = table_item(text, bold=j == 0)
                item.setToolTip(source)
                if cell.differs:
                    item.setBackground(warn)
                table.setItem(i, j + 1, item)
            table.setRowHeight(i, REFERENCE_TABLE_ROW_PX)
        _share_columns(table)
        self.params_note.setText(" ".join(self.params_notes(self._records)))

    @staticmethod
    def params_notes(records: Sequence[TubeRecord]) -> List[str]:
        """The sentences under the table: how it marks a difference, then
        the tubes whose cards give the values of two systems together."""
        notes = [t("tubes.cmp_note_params", share=number_text(DIFFERENCE_SHOWN_REL * PERCENT))]
        pairs = [record.key for record in records if record.systems_together]
        if pairs:
            notes.append(t("tubes.cmp_note_pair", tubes=", ".join(pairs)))
        return notes

    # ── pinouts ──
    def _clear_pinouts(self) -> None:
        for column in self.pinout_columns:
            column.frame.setParent(None)
            column.frame.deleteLater()
        self.pinout_columns = []

    def _fill_pinouts(self) -> None:
        self._clear_pinouts()
        if not self._records:
            return
        base = self._records[0]
        for i, record in enumerate(self._records):
            column = self._pinout_column(record)
            if i == 0:
                text, (bg, fg) = t("tubes.cmp_pin_base"), BASE_BADGE
                heater = t("tubes.cmp_heater_base", heater=heater_values_text(*record.heater))
            else:
                comparison = compare_pinout(base, record, self._panel)
                text = pinout_verdict_text(base, record, comparison)
                bg, fg = PINOUT_BADGES[comparison.verdict]
                heater = t("tubes.cmp_heater_other", heater=heater_values_text(*record.heater),
                           base=base.key, base_heater=heater_values_text(*base.heater))
            column.verdict.setText(text)
            column.verdict.setStyleSheet(badge_stylesheet(bg, fg))
            column.heater.setText(heater)
            self.pinouts_row.addWidget(column.frame, 1)
            self.pinout_columns.append(column)

    def _pinout_column(self, record: TubeRecord) -> PinoutColumn:
        frame = QFrame()
        frame.setFrameShape(QFrame.Shape.StyledPanel)
        lay = QVBoxLayout(frame)
        title = QLabel(t("tubes.cmp_pin_title", tube=record.key, base=base_label(record.base),
                         socket=record.socket or t("tubes.no_socket")))
        font = title.font()
        font.setBold(True)
        title.setFont(font)
        lay.addWidget(title)
        view = PinoutView()
        view.setMinimumSize(_PINOUT_MIN_PX, _PINOUT_MIN_PX)
        view.set_basing(record.basing)
        lay.addWidget(view, 1)
        verdict = QLabel()
        verdict.setWordWrap(True)
        lay.addWidget(verdict)
        heater = QLabel()
        heater.setWordWrap(True)
        lay.addWidget(heater)
        source = _note()
        source.setText(pinout_source_line(record, self._panel))
        lay.addWidget(source)
        return PinoutColumn(frame, title, view, verdict, heater, source)

    # ── modes ──
    @staticmethod
    def _modes_text(modes: Sequence[TypicalMode]) -> str:
        first = modes[0]
        text = mode_values_text(first.values, first.circuit, first.computed)
        text += "\n" + source_text(first.source)
        if len(modes) > 1:
            text += "\n" + t("tubes.cmp_mode_more", count=len(modes) - 1)
        return text

    def _tester_text(self, record: TubeRecord) -> str:
        tester = next((r for r in mode_rows(record) if r.kind == MODE_ROW_TESTER), None)
        if tester is None:
            return t("tubes.cmp_mode_no_card")
        return mode_values_text(tester.values) + "\n" + t("tubes.source_card")

    def _fill_modes(self) -> None:
        table = self.modes_table
        kinds: List[ModeKind] = mode_kinds(self._records) if self._records else []
        table.clear()
        table.setColumnCount(len(self._records) + 1)
        table.setHorizontalHeaderLabels(["", *self._column_titles()])
        table.setRowCount(1 + len(kinds) if self._records else 0)
        if not self._records:
            return
        table.setItem(0, 0, table_item(t("tubes.mode_tester"), bold=True))
        for j, record in enumerate(self._records, start=1):
            table.setItem(0, j, table_item(self._tester_text(record), bold=j == 1))
        for i, kind in enumerate(kinds, start=1):
            table.setItem(i, 0, table_item(sheet_mode_text(kind.family, kind.circuit,
                                                      kind.connection), bold=True))
            for j, record in enumerate(self._records, start=1):
                cell = mode_cell(record, kind)
                if cell.modes:
                    text = self._modes_text(cell.modes)
                elif cell.absence == MODES_NOT_IN_REFERENCE:
                    text = t("tubes.cmp_mode_not_in_reference")
                else:
                    text = t("tubes.cmp_mode_none_of_kind")
                item = table_item(text, bold=j == 1)
                # the sheet's notes of the modes of the group: how a value
                # was derived, per tube or per stage
                notes = [m.note for m in cell.modes if m.note]
                if notes:
                    item.setToolTip("\n".join(notes))
                table.setItem(i, j, item)
        _share_columns(table)
        table.resizeRowsToContents()

    # ── curves ──
    def _fit_mode_rows(self, *_section: int) -> None:
        """Measure the rows once the header has settled: it reports each
        section resized before the table takes up the new widths, and the
        sections of one resize come one after another."""
        if not self._fit_pending:
            self._fit_pending = True
            QTimer.singleShot(0, self._refit_mode_rows)

    def _refit_mode_rows(self) -> None:
        self._fit_pending = False
        self.modes_table.resizeRowsToContents()

    def _fill_curves(self) -> None:
        plot = self.curves_plot
        plot.clear()
        self.legend.clear()
        self.plan = None
        if not self._records:
            self.curves_note.setText("")
            return
        plan = curve_plan(self._records)
        self.plan = plan
        if not plan.levels or plan.ua_end <= 0:
            self.curves_note.setText(t("tubes.cmp_curves_none"))
            return
        ua_axis = np.linspace(1.0, plan.ua_end, REFERENCE_CURVE_POINTS)
        top = max((tube.point[1] for tube in plan.tubes if tube.point), default=0.0)
        highest = top
        failed: List[str] = []
        for index, tube in enumerate(plan.tubes):
            dash = TUBE_DASHES[index % len(TUBE_DASHES)]
            name = t("tubes.cmp_base_column", tube=tube.key) if index == 0 else tube.key
            model = None
            if tube.state == CURVES_DRAWN and tube.model and tube.model_type:
                model = load_reference_model(tube.model, tube.model_type)
                if model is None:
                    log.warning("Reference model %s (%s) of %s did not load",
                                tube.model, tube.model_type, tube.key)
                    failed.append(tube.key)
            if model is not None:
                name += f" ({MODEL_NAMES.get(tube.model_type, tube.model_type)})"
                for level_index, ug1 in enumerate(plan.levels):
                    color = REFERENCE_LEVEL_COLORS[level_index % len(REFERENCE_LEVEL_COLORS)]
                    curve = np.clip(np.asarray(model.ia_array(ua_axis, ug1, tube.screen),
                                               dtype=float), 0.0, None)
                    plot.plot(ua_axis, curve,
                              pen=pg.mkPen(color, width=MODEL_PLOT_WIDTH, style=dash))
                    if np.isfinite(curve).any():
                        top = max(top, _top_within(curve, ua_axis, tube.pa_max))
                        highest = max(highest, float(np.nanmax(curve)))
            # the tube's own line in the legend, in a colour that is no level
            plot.plot([], [], pen=pg.mkPen(COLOR_LEGEND_NEUTRAL, width=MODEL_PLOT_WIDTH,
                                           style=dash), name=name)
        y_max = top * REFERENCE_PLOT_HEADROOM if top > 0 else 1.0
        for index, tube in enumerate(plan.tubes):
            dash = TUBE_DASHES[index % len(TUBE_DASHES)]
            if tube.pa_max:
                plot.plot(*power_hyperbola(tube.pa_max, plan.ua_end, y_max),
                          pen=pg.mkPen(COMPARE_PA_COLOR, width=1, style=dash))
            if tube.point is not None:
                plot.plot([tube.point[0]], [tube.point[1]], pen=None, symbol="o",
                          symbolBrush=MODEL_PLOT_POINT_COLOR, symbolSize=MODEL_PLOT_POINT_SIZE)
        # the legend names the tubes and the levels; what grey and orange
        # stand for is told under the plot, where it does not cover curves
        for level_index, ug1 in enumerate(plan.levels):
            color = REFERENCE_LEVEL_COLORS[level_index % len(REFERENCE_LEVEL_COLORS)]
            plot.plot([], [], pen=pg.mkPen(color, width=MODEL_PLOT_WIDTH),
                      name=t("tubes.cmp_level", ug1=number_text(ug1)))
        plot.setXRange(0, plan.ua_end, padding=0)
        plot.setYRange(0, y_max, padding=0)
        self.curves_note.setText(" ".join(self.curve_notes(plan, failed, cut=highest > y_max)))

    @staticmethod
    def curve_notes(plan: CurvePlan, failed: Sequence[str] = (), cut: bool = False) -> List[str]:
        """What the plot shows -- ``cut``: a curve runs off its top -- and,
        per tube, why it shows no curves."""
        notes = []
        if plan.screen is not None:
            notes.append(t("tubes.cmp_curves_screen", ug2=number_text(plan.screen)))
        notes.append(t("tubes.cmp_curves_how"))
        if cut:
            notes.append(t("tubes.cmp_curves_cut"))
        for tube in plan.tubes:
            if tube.state == CURVES_SAME_MODEL:
                notes.append(t("tubes.cmp_curves_same_model", tube=tube.key, other=tube.same_as))
            elif tube.state == CURVES_NO_MODEL:
                notes.append(t("tubes.cmp_curves_no_model", tube=tube.key))
            elif tube.state == CURVES_NO_SCREEN:
                notes.append(t("tubes.cmp_curves_no_screen", tube=tube.key))
        notes.extend(t("tubes.cmp_curves_failed", tube=key) for key in failed)
        return notes
