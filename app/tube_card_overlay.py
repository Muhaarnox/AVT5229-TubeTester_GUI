"""The user's scans of a tube laid over its reference model: a page of the
card's Models tab.

The list holds the user's scans of the type, the ticked ones on top, the
rest newest first; up to ``OVERLAY_MAX`` can be ticked. The first one
ticked sets the regime (mode and screen voltage); a scan taken in another
one cannot join it and says why. Under the list, a table: S, Ri and mu as
each file records them against the tester card, and Ia read off the
scan's curves at the tester's point against the model there (with the
screen on the anode, Ia and Ig2 together). The plot of
the Models tab then draws the model in the regime of the first scan and
the scans over it (``draw_overlay``). The files are only read.
"""
from __future__ import annotations

from html import escape
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QShowEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.exports.words import failure_text
from app.tube_card_text import DOT_JOINER, MINUS, MODEL_NAMES, number_text
from app.ui_theme import COLOR_PINOUT_TEXT, COLOR_SECONDARY_TEXT, COLOR_WARN_BG, REFERENCE_TABLE_ROW_PX, STYLE_MUTED_SMALL
from i18n_setup import t
from lm19.constants import (
    SRK_APPROXIMATE,
    SRK_METHOD_COMPUTED,
    SRK_METHOD_MEASURED,
    SRK_METHOD_NONE,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
    PERCENT,
)
from lm19.label_formats import of_slopes, tracked_screen_text
from lm19.plot_style import (
    COLOR_LEGEND_NEUTRAL,
    MODEL_PLOT_POINT_COLOR,
    MODEL_PLOT_POINT_SIZE,
    MODEL_PLOT_WIDTH,
    OVERLAY_SCAN_SYMBOL_SIZE,
    OVERLAY_SCAN_WIDTH,
    REFERENCE_CURVE_POINTS,
    REFERENCE_LABEL_ROOM,
    REFERENCE_LEVEL_COLORS,
    REFERENCE_PLOT_HEADROOM,
    SERIES_MARKERS,
)
from lm19.plotting.grids import is_screen_voltage, nominal_key
from lm19.quality import offset_off_the_anode
from lm19.tube_reference import TubeRecord
from lm19.tube_reference_overlay import (
    CURVE_MIN_POINTS,
    JOIN_FULL,
    JOIN_OTHER_MODE,
    JOIN_OTHER_OFFSET,
    JOIN_OTHER_SCREEN,
    JOIN_UNREADABLE,
    MEASURED_DIFFERENCE_REL,
    OVERLAY_MAX,
    Reading,
    UserScan,
    card_reading,
    card_values,
    join_refusal,
    marked,
    overlay_level_names,
    overlay_levels,
    overlay_model,
    point_on_curves,
    read_user_scans,
    scan_curves,
    scan_reading,
)

if TYPE_CHECKING:
    from lm19.tube_model_base import TubeModelProtocol

# a scan's mode in the list
MODE_KEYS = {TOPOLOGY_PENTODE: "tubes.ov_mode_pentode",
             TOPOLOGY_TRIODE_CONNECTED: "tubes.ov_mode_triode_connected",
             TOPOLOGY_TRIODE: "tubes.ov_mode_triode"}
# why a scan cannot be ticked
REFUSAL_KEYS = {JOIN_UNREADABLE: "tubes.ov_refused_unreadable",
                JOIN_OTHER_MODE: "tubes.ov_refused_mode",
                JOIN_OTHER_SCREEN: "tubes.ov_refused_screen",
                JOIN_OTHER_OFFSET: "tubes.ov_refused_offset",
                JOIN_FULL: "tubes.ov_refused_full"}
# how the file's S, Ri, mu were obtained
METHOD_KEYS = {SRK_METHOD_MEASURED: "tubes.ov_method_measured",
               SRK_METHOD_COMPUTED: "tubes.ov_method_computed",
               SRK_METHOD_NONE: "tubes.ov_method_none"}
# the columns of the readings table: (title key, what the cell holds)
READING_COLUMNS = ("tubes.ov_col_scan", "tubes.col_s", "tubes.col_ri", "tubes.ov_col_mu",
                   "tubes.ov_col_ia")
# ... and the last of them where the screen is on the anode
CURRENT_OF_BOTH_KEY = "tubes.ov_col_ia_ig2"
# the card's mu of a pentode, from grid 1 to grid 2, as the sheets write it
MU_G1G2 = chr(0x3BC) + "g1g2 = "

# ── module local constants ──
_PATH_ROLE = Qt.ItemDataRole.UserRole
_WHEN_CHARS = len("YYYY-MM-DD hh:mm")   # the time of a scan to the minute


def _lamp_of(scan: UserScan) -> str:
    """The lamp a scan is of, and which section of a double one."""
    section = "" if scan.section is None else str(scan.section)
    return DOT_JOINER.join(part for part in (scan.file.lamp_id, section) if part)


def scan_label(scan: UserScan) -> str:
    """A scan as the legend and the table name it: its lamp and its name."""
    return DOT_JOINER.join(part for part in (_lamp_of(scan), scan.title) if part)


def _change(change: Optional[float]) -> str:
    pct = round(change * PERCENT) if change is not None else 0
    return f"{pct:+d}".replace("-", MINUS)


def _value_with_change(value: Optional[float], change: Optional[float], beside: bool = False) -> str:
    """... ``beside`` - S, R or K read off the curves beside the zone."""
    if value is None:
        return t("tubes.no_value")
    text = of_slopes(number_text(value), {SRK_APPROXIMATE: beside})
    return text if change is None else t("tubes.cmp_change", value=text, change=_change(change))


class ScanOverlay(QWidget):
    """The user's scans of the row, to be ticked and laid over its model."""

    changed = Signal()        # the scans ticked are others now: redraw the plot
    open_requested = Signal(str, list)   # the tube and the files of the ticked scans, for Compare

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._record: Optional[TubeRecord] = None
        self._scans: List[UserScan] = []
        self._ticked: List[Path] = []
        self._kept: Tuple[str, List[Path]] = ("", [])   # see set_record
        self._read = False
        lay = QVBoxLayout(self)
        # the button beside the head: the list and the table need the height
        top = QHBoxLayout()
        self.head = QLabel()
        self.head.setWordWrap(True)
        self.head.setTextFormat(Qt.TextFormat.PlainText)
        top.addWidget(self.head, 1)
        # where there is a Compare tab to open them in: see allow_opening
        self.open_button = QPushButton(t("tubes.ov_open_in_compare"))
        self.open_button.setToolTip(t("tip.tubes_ov_open_in_compare"))
        self.open_button.clicked.connect(self._on_open)
        self.open_button.setHidden(True)
        top.addWidget(self.open_button)
        lay.addLayout(top)
        self.scan_list = QListWidget()
        self.scan_list.setToolTip(t("tip.tubes_ov_list", max=OVERLAY_MAX))
        self.scan_list.itemChanged.connect(self._on_item_changed)
        lay.addWidget(self.scan_list, 1)
        self.table = QTableWidget(0, len(READING_COLUMNS))
        self.table.setHorizontalHeaderLabels([t(key) for key in READING_COLUMNS])
        self.table.horizontalHeaderItem(0).setToolTip(
            t("tip.tubes_ov_table", share=number_text(MEASURED_DIFFERENCE_REL * PERCENT)))
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table.setShowGrid(False)
        lay.addWidget(self.table, 1)
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setStyleSheet(STYLE_MUTED_SMALL)
        lay.addWidget(self.note)

    # ── public ──
    def allow_opening(self) -> None:
        """Offer to open the ticked scans in Compare: for a host that has
        the tab (the picker window has not)."""
        self.open_button.setHidden(False)

    def _on_open(self) -> None:
        if self._record is not None and self._ticked:
            self.open_requested.emit(self._record.key, [s.file.path for s in self.ticked()])

    def set_record(self, record: Optional[TubeRecord]) -> None:
        """Show the scans of this row (read when the page is first shown).
        The ticks outlive a card emptied and filled with the same row — the
        tab reads its rows again each time it is shown, and who comes back
        from Compare would find none — but not a visit to another row."""
        if self._record is not None and self._ticked:
            self._kept = (self._record.key, list(self._ticked))
        if record is not None and record.key != self._kept[0]:
            self._kept = ("", [])
        self._record = record
        self._scans, self._ticked, self._read = [], [], False
        self.head.setText(t("tubes.ov_head", tube=record.key, max=OVERLAY_MAX)
                          if record is not None else "")
        self._fill()
        if self.isVisible():
            self.ensure_read()

    def ensure_read(self) -> None:
        """Read the row's scans, once per row."""
        if self._read or self._record is None:
            return
        self._scans = read_user_scans(self._record)
        self._read = True
        kept, self._kept = self._kept[1], ("", [])
        for path in kept:
            scan = next((s for s in self._scans if s.file.path == path), None)
            if scan is not None and join_refusal(scan, self.ticked()) is None:
                self._ticked.append(path)
        self._fill()
        if self._ticked:
            self.changed.emit()

    def scans(self) -> List[UserScan]:
        return list(self._scans)

    def ticked(self) -> List[UserScan]:
        """The scans ticked, the first ticked first."""
        by_path = {s.file.path: s for s in self._scans}
        return [by_path[p] for p in self._ticked if p in by_path]

    def tick(self, path: Path, on: bool = True) -> bool:
        """Tick or untick a scan as a click would; False when it cannot be."""
        scan = next((s for s in self._scans if s.file.path == path), None)
        if scan is None:
            return False
        if on:
            if path in self._ticked or join_refusal(scan, self.ticked()) is not None:
                return False
            self._ticked.append(path)
        elif path in self._ticked:
            self._ticked.remove(path)
        else:
            return False
        self._fill()
        self.changed.emit()
        return True

    def model(self) -> Tuple[Optional["TubeModelProtocol"], Optional[str]]:
        """(model, its type) drawn under the ticked scans."""
        ticked = self.ticked()
        if self._record is None or not ticked:
            return None, None
        return overlay_model(self._record, ticked[0])

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802
        self.ensure_read()
        super().showEvent(event)

    # ── filling ──
    def _fill(self) -> None:
        self._fill_list()
        self._fill_table()
        self.open_button.setEnabled(bool(self._ticked))

    def _fill_list(self) -> None:
        ticked = self.ticked()
        ticked_paths = set(self._ticked)
        order = ticked + [s for s in self._scans if s.file.path not in ticked_paths]
        with QSignalBlocker(self.scan_list):
            self.scan_list.clear()
            for scan in order:
                mode = t(MODE_KEYS[scan.mode]) if scan.mode in MODE_KEYS else ""
                text = DOT_JOINER.join(p for p in (scan.file.when[:_WHEN_CHARS], _lamp_of(scan),
                                                   scan.title, mode) if p)
                item = QListWidgetItem()
                item.setData(_PATH_ROLE, str(scan.file.path))
                refusal = join_refusal(scan, ticked)
                flags = Qt.ItemFlag.ItemIsUserCheckable
                if refusal is None:
                    flags |= Qt.ItemFlag.ItemIsEnabled
                else:
                    why = t(REFUSAL_KEYS[refusal], max=OVERLAY_MAX,
                            why=failure_text(scan.problem) if scan.problem is not None else "",
                            ug2=number_text(scan.screen) if scan.screen is not None else "",
                            screen=tracked_screen_text(scan.offset or 0.0))
                    text += " " + chr(0x2014) + " " + why
                    item.setToolTip(why)
                item.setText(text)
                item.setFlags(flags)
                item.setCheckState(Qt.CheckState.Checked if scan.file.path in ticked_paths
                                   else Qt.CheckState.Unchecked)
                self.scan_list.addItem(item)
        if self._read and not self._scans:
            self.head.setText(t("tubes.ov_none"))

    def _on_item_changed(self, item: QListWidgetItem) -> None:
        path = Path(item.data(_PATH_ROLE))
        if not self.tick(path, item.checkState() == Qt.CheckState.Checked):
            self._fill_list()       # a refused tick does not stay

    def readings(self) -> Tuple[Optional[Reading], List[Tuple[UserScan, Reading]]]:
        """The card's row and each ticked scan's, as the table shows them."""
        record, ticked = self._record, self.ticked()
        if record is None or record.lamp is None:
            return None, []
        mode = ticked[0].mode if ticked else record.lamp.topology
        model, _ = self.model() if ticked else (None, None)
        card, nominal = card_reading(record, mode, model,
                                     ticked[0].offset if ticked else None)
        return card, [(scan, scan_reading(scan, nominal, model)) for scan in ticked]

    def _fill_table(self) -> None:
        table = self.table
        card, rows = self.readings()
        ticked = self.ticked()
        pentode = bool(ticked) and ticked[0].mode == TOPOLOGY_PENTODE
        tied = bool(ticked) and ticked[0].mode == TOPOLOGY_TRIODE_CONNECTED
        table.horizontalHeaderItem(len(READING_COLUMNS) - 1).setText(
            t(CURRENT_OF_BOTH_KEY if tied else READING_COLUMNS[-1]))
        table.setRowCount((1 if card is not None else 0) + len(rows))
        warn = QBrush(QColor(COLOR_WARN_BG))
        row = 0
        if card is not None:
            mu = (MU_G1G2 + number_text(card.mu) if pentode and card.mu
                  else (number_text(card.mu) if card.mu else t("tubes.no_value")))
            ia = (t("tubes.ov_ia_card", ia=number_text(card.ia), model=number_text(card.ia_model))
                  if card.ia is not None and card.ia_model is not None
                  else (number_text(card.ia) if card.ia is not None else t("tubes.no_value")))
            for col, text in enumerate((t("tubes.ov_card_row"), _value_with_change(card.s, None),
                                        _value_with_change(card.ri, None), mu, ia)):
                item = QTableWidgetItem(text)
                font = item.font()
                font.setBold(True)
                item.setFont(font)
                table.setItem(row, col, item)
            row += 1
        for scan, reading in rows:
            if reading.mu is None:
                mu = t("tubes.no_value")
            elif not reading.mu_compared:
                mu = t("tubes.ov_mu_is_s_ri", mu=_value_with_change(reading.mu, None, scan.slopes_beside))
            else:
                mu = _value_with_change(reading.mu, reading.mu_change, scan.slopes_beside)
            if reading.ia is None:
                # with no card point in this connection there is no point to
                # read the scan at; else the scan's curves stop short of it
                ia = t("tubes.ov_ia_outside") if card is not None else t("tubes.ov_ia_no_point")
            elif reading.ia_change is None:
                ia = number_text(reading.ia)
            else:
                ia = t("tubes.ov_ia_scan", ia=number_text(reading.ia),
                       change=_change(reading.ia_change))
            # the tube's ID names the row; the legend and the tooltip, the scan
            cells = (_lamp_of(scan) or scan_label(scan),
                     _value_with_change(reading.s, reading.s_change, scan.slopes_beside),
                     _value_with_change(reading.ri, reading.ri_change, scan.slopes_beside), mu, ia)
            changes = (None, reading.s_change, reading.ri_change,
                       reading.mu_change if reading.mu_compared else None, None)
            for col, (text, change) in enumerate(zip(cells, changes)):
                item = QTableWidgetItem(text)
                if marked(change):
                    item.setBackground(warn)
                table.setItem(row, col, item)
            table.item(row, 0).setToolTip(scan_label(scan))
            row += 1
        for i in range(table.rowCount()):
            table.setRowHeight(i, REFERENCE_TABLE_ROW_PX)
        table.resizeColumnsToContents()
        table.horizontalHeader().setStretchLastSection(True)
        self.note.setText(" ".join(self.notes()))

    def notes(self) -> List[str]:
        ticked = self.ticked()
        if self._record is None:
            return []
        if not ticked:
            return [t("tubes.ov_note_tick", max=OVERLAY_MAX)] if self._scans else []
        methods = sorted({s.srk_method for s in ticked})
        notes = [t("tubes.ov_note_srk", methods=", ".join(
            t(METHOD_KEYS.get(m, "tubes.ov_method_none")) for m in methods))]
        first = ticked[0]
        nominal = card_values(self._record, first.mode, first.offset)
        if offset_off_the_anode(first.offset) is not None:
            notes.append(t("tubes.ov_note_screen_off",
                           screen=tracked_screen_text(first.offset or 0.0)))
        if nominal is not None and nominal.ua > 0:
            if first.mode == TOPOLOGY_TRIODE_CONNECTED:
                notes.append(t("tubes.ov_note_ia_ig2", ua=number_text(nominal.ua),
                               ug1=number_text(nominal.ug1)))
            elif first.screen is not None:
                notes.append(t("tubes.ov_note_ia_screen", ua=number_text(nominal.ua),
                               ug1=number_text(nominal.ug1), ug2=number_text(first.screen)))
            else:
                notes.append(t("tubes.ov_note_ia", ua=number_text(nominal.ua),
                               ug1=number_text(nominal.ug1)))
            if not point_on_curves(nominal, first.mode, first.screen):
                notes.append(t("tubes.ov_note_point_off", card=number_text(nominal.ug2),
                               ug2=number_text(first.screen or 0.0)))
        if ticked[0].mode == TOPOLOGY_PENTODE:
            notes.append(t("tubes.ov_note_mu"))
        model, _ = self.model()
        notes.append(t("tubes.ov_note_model") if model is not None else t("tubes.ov_note_no_model"))
        notes.append(t("tubes.ov_note_cut", min=CURVE_MIN_POINTS))
        return notes


def levels_text(ug2: Optional[float], levels: Sequence[float]) -> str:
    """The levels a family is drawn at, the least negative first; ``ug2`` - of a
    tube with a screen of its own."""
    ends = dict(high=number_text(levels[0]), low=number_text(levels[-1]))
    return (t("tubes.models_levels", ug2=number_text(ug2), **ends)
            if ug2 is not None and is_screen_voltage(ug2) else t("tubes.models_levels_triode", **ends))


def regime_of_scans(ticked: Sequence[UserScan]) -> List[str]:
    """What the plot of the ticked scans is drawn at, in words: the mode and the
    screen of the first of them, the levels of all."""
    first, levels = ticked[0], overlay_levels(ticked)
    names = overlay_level_names(ticked, levels)
    said = [t("tubes.models_of_scans", mode=t(MODE_KEYS[first.mode]))] if first.mode in MODE_KEYS else []
    return said + ([levels_text(first.screen, [names.get(level, level) for level in levels])] if levels else [])


def draw_overlay(plot: pg.PlotWidget, record: TubeRecord, ticked: Sequence[UserScan],
                 model: Optional["TubeModelProtocol"], model_type: Optional[str]) -> None:
    """The model in the regime of the first scan, on the grid levels of all
    of them, and the scans over it: the model in solid lines, each scan in
    its marker, a colour per grid level."""
    plot.clear()
    plot.addLegend(labelTextColor=COLOR_PINOUT_TEXT)
    first = ticked[0]
    levels = overlay_levels(ticked)
    names = overlay_level_names(ticked, levels)
    color_of: Dict[float, str] = {
        level: REFERENCE_LEVEL_COLORS[i % len(REFERENCE_LEVEL_COLORS)]
        for i, level in enumerate(levels)}
    plates = [p["ua"] for scan in ticked for p in scan.points]
    ua_end = max(plates) if plates else 1.0
    top = 0.0
    screen = first.screen if first.screen is not None else 0.0
    if model is not None and levels:
        ua_axis = np.linspace(1.0, ua_end, REFERENCE_CURVE_POINTS)
        for level in levels:
            curve = np.clip(np.asarray(model.ia_array(ua_axis, level, screen), dtype=float),
                            0.0, None)
            plot.plot(ua_axis, curve, pen=pg.mkPen(color_of[level], width=MODEL_PLOT_WIDTH))
            label = pg.TextItem(number_text(names.get(level, level)), color=COLOR_SECONDARY_TEXT, anchor=(0, 0.5))
            label.setPos(ua_end, float(curve[-1]))
            plot.addItem(label)
            if np.isfinite(curve).any():
                top = max(top, float(np.nanmax(curve)))
        plot.plot([], [], pen=pg.mkPen(COLOR_LEGEND_NEUTRAL, width=MODEL_PLOT_WIDTH),
                  name=t("tubes.ov_legend_model", model=MODEL_NAMES.get(model_type, "")))
    for index, scan in enumerate(ticked):
        symbol = SERIES_MARKERS[index % len(SERIES_MARKERS)]
        for level, curve in scan_curves(scan).items():
            color = color_of.get(nominal_key(level, levels), COLOR_LEGEND_NEUTRAL) \
                if levels else COLOR_LEGEND_NEUTRAL
            xs = [p["ua"] for p in curve]
            ys = [p["ia"] for p in curve]
            plot.plot(xs, ys, pen=pg.mkPen(color, width=OVERLAY_SCAN_WIDTH,
                                           style=Qt.PenStyle.DashLine),
                      symbol=symbol, symbolSize=OVERLAY_SCAN_SYMBOL_SIZE,
                      symbolBrush=color, symbolPen=color)
            top = max(top, max(ys))
        plot.plot([], [], pen=pg.mkPen(COLOR_LEGEND_NEUTRAL, width=OVERLAY_SCAN_WIDTH,
                                       style=Qt.PenStyle.DashLine),
                  symbol=symbol, symbolSize=OVERLAY_SCAN_SYMBOL_SIZE,
                  symbolBrush=COLOR_LEGEND_NEUTRAL, name=escape(scan_label(scan)))
    nominal = card_values(record, first.mode, first.offset)
    if model is not None and point_on_curves(nominal, first.mode, first.screen):
        ia = float(model.ia(nominal.ua, nominal.ug1, screen))
        plot.plot([nominal.ua], [ia], pen=None, symbol="o", symbolBrush=MODEL_PLOT_POINT_COLOR,
                  symbolSize=MODEL_PLOT_POINT_SIZE, name=t("tubes.ov_legend_point"))
        top = max(top, ia)
    plot.setXRange(0, ua_end * REFERENCE_LABEL_ROOM, padding=0)
    plot.setYRange(0, (top or 1.0) * REFERENCE_PLOT_HEADROOM, padding=0)
