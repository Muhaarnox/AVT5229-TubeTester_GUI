"""The measurements of the Compare tab, a row each: which of them are ticked, in
what colour and order, which the filters leave in sight, and what a match says
of each."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from PySide6.QtCore import QObject, QPoint, QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QAbstractItemView, QColorDialog, QComboBox, QHBoxLayout, QHeaderView, QLabel, QMenu, QMessageBox, QTableWidget,
    QTableWidgetItem, QWidget,
)

from app.compare_words import none_measured, section_text, srk_words
from app.health_columns import short_mode_word
from app.health_history import FILTER_ALL, FILTER_UNMATCHED, suspended_resize_to_contents
from app.match_panel import BEST_MARK, TAKEN_MARK
from app.match_words import delta_words
from app.ui_theme import (
    DELTA_QUALITY_COLOR_MAP, HEALTH_MATCH_DELTA_POOR, HEALTH_MATCH_GROUP_COLORS, HEALTH_MATCH_UNMATCHED_BG,
    SERIES_PALETTE,
)
from app.widget_factory import (
    FormattedNumericItem, FormattedTextItem, NoValueItem, SearchField, rows_selected_in_sight,
)
from i18n_setup import t
from lm19.csv_export import mfg_date_of
from lm19.label_formats import NO_VALUE, WARNING_MARK, when_text
from lm19.measurements import dated_by_its_file, get_ug2_mode
from lm19.tube_matching import DOUBT_TOLD_PCT, curve_section_spreads, delta_quality

# ── module local constants ──
_COL_SHOW = 0
_COL_TYPE = 1
_COL_ID = 2
_COL_NAME = 3
_COL_MFG = 4
_COL_AN = 5
_COL_SPREAD = 6   # how far apart the two sections of the tube are
_COL_MODE = 7
_COL_SRK = 8
_COL_TS = 9
_COL_COLOR = 10
_COL_SEL = 11
_COL_GRP = 12
_HEADERS = (
    'compare.col_Show', 'compare.col_Lamp_Type', 'compare.col_Lamp_ID', 'compare.col_Name', 'common.col_Mfg',
    'health.col_An', 'common.col_Section_spread', 'health.col_Mode', 'compare.col_SRK', 'compare.col_Timestamp',
    'compare.col_Color', 'compare.col_Sel', 'compare.col_Grp')
_FIXED_WIDTHS = {_COL_AN: 28, _COL_COLOR: 40, _COL_SEL: 28}
_ROW_H = 22
_LEAST_H = 95


@dataclass(frozen=True)
class RowMark:
    """What a match says of a row."""
    group: Optional[int]        # its number; 0 - the others are ranked against it; None - it is in none
    delta: float = 0.0          # of the group, %, and how much of it may be the curves read between points
    doubt: float = 0.0
    points: int = 0             # the fewest that two tubes of the group were compared over
    is_few: bool = False
    why: str = ""               # it is in no group


@dataclass(frozen=True)
class MatchMarks:
    rows: Dict[int, RowMark]    # by the id of the measurement
    group_names: Sequence[Tuple[str, int]]      # its groups, to filter by
    is_ranking: bool
    amp_class: str              # the one the match was made for, whatever the list of them says by now


@dataclass(frozen=True)
class ShownRow:
    """A measurement as the plots show it."""
    row: int
    entry: Dict
    color: str


def _centered(item: QTableWidgetItem) -> QTableWidgetItem:
    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
    return item


def _spread_item(spread: Optional[float]) -> QTableWidgetItem:
    return _centered(FormattedNumericItem(spread, f"{spread:.1f}") if spread is not None else NoValueItem())


class CompareTable(QObject):
    """The table and the row of its filters, which the tab lays out."""

    # the measurements ticked are others, or one of them has another colour
    shown_changed = Signal()
    # the rows are others, or in another order (nothing of a match is marked yet)
    filled = Signal()
    # ... and the table is ready
    rendered = Signal()
    # another row is selected: its measurement, None - none
    chosen = Signal(object)

    def __init__(self, spread_settings: Callable[[], Tuple[str, int]]) -> None:
        """*spread_settings* - the class of the amplifier and the least number
        of shared points the section spreads are counted by."""
        super().__init__()
        self._spread_settings = spread_settings
        # in the order of the rows
        self.entries: List[Dict] = []
        # what the menu over one row offers: the key of its text, and what it does
        self.of_one_row: Optional[Tuple[str, Callable[[int], None]]] = None
        self._sort_column = -1
        self._sort_order = Qt.SortOrder.AscendingOrder
        # Show-checks and user colors survive re-renders. Keyed by
        # id(entry); rebuilt FRESH from the table on every render (no
        # cross-render accumulation — a recycled id() must not inherit a
        # deleted entry's state).
        self._rendered: List[Dict] = []
        self._checks: Dict[int, Qt.CheckState] = {}
        self._colors: Dict[int, str] = {}
        # ... and the measurements whose colour the user has picked
        self._colors_picked: Set[int] = set()
        # the measurement told of last as the one chosen
        self._chosen: Optional[Dict] = None
        # the rows the program has ticked last, as the ids of their entries
        self._ticked_last: Set[int] = set()
        # the section spreads, and what they were asked
        # with (the class, the shared points, the measurements)
        self._spreads: Dict[int, float] = {}
        self._spreads_asked: Optional[Tuple] = None
        self._marks: Optional[MatchMarks] = None
        self.filters = self._build_filters()
        self._build_table()

    def _build_filters(self) -> QHBoxLayout:
        self.filter_type_combo = QComboBox()
        self.filter_type_combo.addItem(t('health.All'), FILTER_ALL)
        self.filter_type_combo.setToolTip(t('tip.Compare_filter_type'))
        # Resize to longest item so long tube type names are not truncated.
        self.filter_type_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.filter_search = SearchField(t('tip.Compare_filter_search'))
        self.filter_search.setPlaceholderText(t('compare.filter_Search_placeholder'))
        self.filter_group_combo = QComboBox()
        self.filter_group_combo.addItem(t('health.All'), FILTER_ALL)
        self.filter_group_combo.setToolTip(t('tip.Compare_filter_group'))
        self.filter_group_combo.setVisible(False)
        for changed in (self.filter_type_combo.currentIndexChanged, self.filter_search.textChanged,
                        self.filter_group_combo.currentIndexChanged):
            changed.connect(lambda *_: self.hide_the_filtered())
        row = QHBoxLayout()
        row.addWidget(QLabel(t('compare.filter_Type')))
        row.addWidget(self.filter_type_combo)
        row.addWidget(self.filter_search, 1)
        row.addWidget(self.filter_group_combo)
        return row

    def _build_table(self) -> None:
        self.table = QTableWidget(0, len(_HEADERS))
        self.table.setHorizontalHeaderLabels([t(key) for key in _HEADERS])
        self.table.horizontalHeaderItem(_COL_SPREAD).setToolTip(t('tip.Compare_col_section_spread'))
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        # ID and Name stretch to fill remaining space
        for column in (_COL_ID, _COL_NAME):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.Stretch)
        for column, width in _FIXED_WIDTHS.items():
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.Fixed)
            self.table.setColumnWidth(column, width)
        header.setSortIndicatorShown(True)
        self._show_the_match_columns(False)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setMinimumWidth(0)
        self.table.setMinimumHeight(_LEAST_H)
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        header.sectionClicked.connect(self.sort_by)
        self.table.cellDoubleClicked.connect(self._edit_color)
        self.table.itemChanged.connect(self._on_item_changed)
        self.table.itemSelectionChanged.connect(self._on_selection_changed)
        self.table.customContextMenuRequested.connect(self._show_the_menu)

    def _show_the_match_columns(self, shown: bool) -> None:
        self.table.setColumnHidden(_COL_SEL, not shown)
        self.table.setColumnHidden(_COL_GRP, not shown)

    # ── the rows ──

    def add(self, entry: Dict) -> None:
        self.entries.append(entry)
        self.render()

    def render(self, replaced: Sequence[Tuple[Dict, Dict]] = ()) -> None:
        """The table anew from ``entries``: what is ticked and coloured stays so.
        ``replaced``: rows whose measurement became another (what stood
        there, what does) — the row stays ticked and coloured as it was."""
        self._note_the_rows()
        for before, now in replaced:
            for state in (self._checks, self._colors):
                if id(before) in state:
                    state[id(now)] = state[id(before)]
            if id(before) in self._colors_picked:
                self._colors_picked.add(id(now))
        with QSignalBlocker(self.table), suspended_resize_to_contents(self.table):
            self._fill()
        self.filled.emit()
        # A table drawn anew has every row in sight and none of them
        # marked, while the filter fields and the summary of a match beside it
        # say what they said before.
        self._mark_the_match()
        self.hide_the_filtered()
        self.table.resizeColumnsToContents()
        # (a row taken away is told of no more, one read anew as it now reads)
        if self._chosen is not None and all(entry is not self._chosen for entry in self._rendered):
            self._choose(next((now for before, now in replaced if before is self._chosen), None))
        self.rendered.emit()

    def _note_the_rows(self) -> None:
        """What is ticked, and in what colour, of the rows as they stand."""
        self._colors_picked &= set(map(id, self._rendered))
        self._checks, self._colors = {}, {}
        for row, entry in enumerate(self._rendered[:self.table.rowCount()]):
            self._checks[id(entry)] = self.table.item(row, _COL_SHOW).checkState()
            self._colors[id(entry)] = self.table.item(row, _COL_COLOR).text()

    def _fill(self) -> None:
        self.table.setRowCount(0)
        self.table.setRowCount(len(self.entries))
        spreads = self._section_spreads()
        for row, entry in enumerate(self.entries):
            color = self._colors.get(id(entry)) or SERIES_PALETTE[row % len(SERIES_PALETTE)]
            for column, item in self._cells_of(entry, color, spreads.get(id(entry))).items():
                self.table.setItem(row, column, item)
            self.table.setRowHeight(row, _ROW_H)
        self._rendered = list(self.entries)
        self._offer_the_types()

    def _cells_of(self, entry: Dict, color: str, spread: Optional[float]) -> Dict[int, QTableWidgetItem]:
        show = QTableWidgetItem()
        show.setFlags(show.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        show.setCheckState(self._checks.get(id(entry), Qt.CheckState.Unchecked))
        srk = srk_words(entry)
        when = FormattedTextItem(entry["timestamp"], when_text(entry["timestamp"]))
        if dated_by_its_file(entry.get("data")):
            when.setToolTip(t('tip.Compare_date_of_the_file'))
        shade = QColor(color)
        colored = QTableWidgetItem(shade.name())
        colored.setBackground(QBrush(shade))
        return {
            _COL_SHOW: show,
            _COL_TYPE: QTableWidgetItem(entry.get("lamp_type", "")),
            _COL_ID: QTableWidgetItem(entry["lamp_id"]),
            _COL_NAME: QTableWidgetItem(entry.get("name", "")),
            _COL_MFG: QTableWidgetItem(mfg_date_of(entry) or NO_VALUE),
            _COL_AN: _centered(QTableWidgetItem(section_text(entry))),
            _COL_SPREAD: _spread_item(spread),
            _COL_MODE: QTableWidgetItem(short_mode_word(get_ug2_mode(entry))),
            _COL_SRK: QTableWidgetItem(NO_VALUE if none_measured(srk) else t("compare.SRK_compact", **srk)),
            _COL_TS: when,
            _COL_COLOR: colored,
            _COL_SEL: _centered(QTableWidgetItem("")),
            _COL_GRP: _centered(QTableWidgetItem("")),
        }

    def _section_spreads(self) -> Dict[int, float]:
        """How far apart the two sections of each double tube of the
        table are (``curve_section_spreads``), by the class and the
        number of shared points the Match row is set to. Kept while the
        measurements and those two settings stay: the table is drawn
        anew on every sort."""
        amp_class, least_points = self._spread_settings()
        asked = (amp_class, least_points,
                 tuple(sorted((id(entry), len(entry.get("points", []))) for entry in self.entries)))
        if self._spreads_asked != asked:
            self._spreads_asked = asked
            self._spreads = curve_section_spreads(self.entries, amp_class=amp_class, min_overlap=least_points)
        return self._spreads

    def refresh_the_spreads(self) -> None:
        """Put the section spreads of the rows shown under the class and
        the number of shared points the Match row is now set to."""
        spreads = self._section_spreads()
        for row, entry in enumerate(self.entries[:self.table.rowCount()]):
            self.table.setItem(row, _COL_SPREAD, _spread_item(spreads.get(id(entry))))
        # the fill of a matched row covers the new cell too
        self._mark_the_match()

    # ── their order ──

    def sort_by(self, column: int) -> None:
        """By a click on the header of a column, and the other way round by the
        next one. A cell without a value stands last either way."""
        key = self._sort_key(column)
        if key is None:
            return
        ascending, descending = Qt.SortOrder.AscendingOrder, Qt.SortOrder.DescendingOrder
        self._sort_order = (descending if self._sort_column == column and self._sort_order == ascending
                            else ascending)
        self._sort_column = column
        # (the ticks as they stand now are what the Show column is sorted by)
        self._note_the_rows()
        with_value = [entry for entry in self.entries if key(entry) is not None]
        without = [entry for entry in self.entries if key(entry) is None]
        self.entries[:] = sorted(with_value, key=key, reverse=self._sort_order == descending) + without
        self.render()
        self.table.horizontalHeader().setSortIndicator(column, self._sort_order)

    def _sort_key(self, column: int) -> Optional[Callable[[Dict], Any]]:
        """What a measurement is sorted by; None - the column (Color, Sel) is
        no order."""
        spreads = self._section_spreads() if column == _COL_SPREAD else {}

        def group(entry: Dict) -> Optional[int]:
            mark = self._marks.rows.get(id(entry)) if self._marks else None
            return mark.group if mark else None

        return {
            # (a bool: Qt.CheckState has no order)
            _COL_SHOW: lambda entry: self._checks.get(id(entry)) == Qt.CheckState.Checked,
            _COL_TYPE: lambda entry: entry.get("lamp_type", "").lower(),
            _COL_ID: lambda entry: entry.get("lamp_id", "").lower(),
            _COL_NAME: lambda entry: (entry.get("name") or "").lower(),
            _COL_MFG: lambda entry: mfg_date_of(entry) or None,
            # (a str: a section may be named by a letter)
            _COL_AN: lambda entry: section_text(entry) or None,
            _COL_SPREAD: lambda entry: spreads.get(id(entry)),
            _COL_MODE: get_ug2_mode,
            _COL_SRK: lambda entry: ((entry.get("data") or {}).get("srk") or {}).get("s") or None,
            _COL_TS: lambda entry: entry.get("timestamp", ""),
            _COL_GRP: group,
        }.get(column)

    # ── their ticks and colours ──

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        """A measurement that is ticked is drawn, one unticked leaves the
        plot. A cell the program fills is nothing to draw for: drawn anew for
        each row of fifty, the window stood still for half a minute, and no
        button of it was heard - the emergency stop among them."""
        if item.column() == _COL_SHOW:
            self.shown_changed.emit()

    def _rows_ticked(self) -> List[int]:
        return [row for row in range(min(self.table.rowCount(), len(self._rendered)))
                if self.table.item(row, _COL_SHOW).checkState() == Qt.CheckState.Checked]

    def ticked(self) -> List[Dict]:
        """The measurements ticked in the table as it is drawn."""
        return [self._rendered[row] for row in self._rows_ticked()]

    def shown(self) -> List[ShownRow]:
        """What the plot is to show."""
        return self.colored(self._rows_ticked())

    def colored(self, rows: Sequence[int]) -> List[ShownRow]:
        """The measurements of these rows that have points, each in a colour of
        its own among them."""
        self._tell_apart_by_color(rows)
        return [ShownRow(row, self._rendered[row], self.table.item(row, _COL_COLOR).text())
                for row in rows if self._rendered[row].get("points")]

    def tick(self, entries: Sequence[Dict]) -> None:
        """Tick the rows of these measurements, as clicks would, draw them
        once and bring them into sight."""
        wanted = {id(entry) for entry in entries}
        if not wanted:
            return
        cells = [self.table.item(row, _COL_SHOW) for row, entry in enumerate(self._rendered) if id(entry) in wanted]
        if any(cell.checkState() != Qt.CheckState.Checked for cell in cells):
            with QSignalBlocker(self.table):
                for cell in cells:
                    cell.setCheckState(Qt.CheckState.Checked)
            self.shown_changed.emit()
        self._ticked_last = wanted
        # the rows of a table just filled have no places before the event
        # loop has laid them out
        QTimer.singleShot(0, self._bring_the_ticked_into_sight)

    def tick_files(self, files: Sequence[Path]) -> None:
        """Tick the rows of these measurement files, as a click would, and
        draw them once."""
        wanted = {Path(file) for file in files}
        self.tick([entry for entry in self._rendered
                   if Path(str(entry.get("path", ""))) in wanted])

    def _bring_the_ticked_into_sight(self) -> None:
        """Scroll to the first of the rows ticked last by the program."""
        for row, entry in enumerate(self._rendered):
            if id(entry) in self._ticked_last and not self.table.isRowHidden(row):
                self.table.scrollToItem(
                    self.table.item(row, _COL_SHOW), QAbstractItemView.ScrollHint.PositionAtTop)
                return

    def untick_all(self) -> None:
        """(Nobody is told: the table is about to be filled anew.)"""
        with QSignalBlocker(self.table):
            for row in range(self.table.rowCount()):
                self.table.item(row, _COL_SHOW).setCheckState(Qt.CheckState.Unchecked)

    def _edit_color(self, row: int, column: int) -> None:
        if column != _COL_COLOR:
            return
        cell = self.table.item(row, _COL_COLOR)
        color = QColorDialog.getColor(QColor(cell.text()), self.table, t('compare.Select_color'))
        if color.isValid():
            cell.setText(color.name())
            cell.setBackground(QBrush(color))
            self._colors_picked.add(id(self._rendered[row]))
            self.shown_changed.emit()

    def _tell_apart_by_color(self, rows: Sequence[int]) -> None:
        """Measurements shown together are of different colours. The colours go
        to the rows of the table in turn and come round; of two alike the later
        takes the first colour none of ``rows`` has - but for a colour the user
        has picked."""
        cells = {row: self.table.item(row, _COL_COLOR) for row in rows}
        held = [cell.text() for cell in cells.values()]
        met: Set[str] = set()
        for row, cell in cells.items():
            if cell.text() in met and id(self._rendered[row]) not in self._colors_picked:
                free = next((color for color in SERIES_PALETTE if color not in held), cell.text())
                cell.setText(free)
                cell.setBackground(QBrush(QColor(free)))
                held.append(free)
            met.add(cell.text())

    # ── the rows selected ──

    def rows_selected(self) -> List[int]:
        return [row for row in rows_selected_in_sight(self.table) if row < len(self._rendered)]

    def entries_selected(self) -> List[Dict]:
        return [self._rendered[row] for row in self.rows_selected()]

    def entries_in_sight(self) -> List[Dict]:
        return [entry for row, entry in enumerate(self._rendered) if not self.table.isRowHidden(row)]

    def remove_selected(self) -> None:
        rows = self.rows_selected()
        if not rows:
            QMessageBox.information(self.table, t('compare.Remove_selected'), t('compare.Nothing_selected'))
            return
        for row in reversed(rows):
            self.entries.pop(row)
        self.render()

    def _on_selection_changed(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        is_one = bool(rows) and rows[0].row() < len(self._rendered)
        self._choose(self._rendered[rows[0].row()] if is_one else None)

    def _choose(self, entry: Optional[Dict]) -> None:
        self._chosen = entry
        self.chosen.emit(entry)

    def _show_the_menu(self, pos: QPoint) -> None:
        rows = self.rows_selected()
        if not rows:
            return
        menu = QMenu(self.table)
        if len(rows) == 1 and self.of_one_row is not None:
            key, do = self.of_one_row
            menu.addAction(t(key)).triggered.connect(lambda: do(rows[0]))
        menu.exec(self.table.viewport().mapToGlobal(pos))

    # ── the rows in sight ──

    def _offer_the_types(self) -> None:
        """The types there are measurements of, to filter by; the one chosen
        stays while there are any of it."""
        was = self.filter_type_combo.currentData()
        with QSignalBlocker(self.filter_type_combo):
            self.filter_type_combo.clear()
            self.filter_type_combo.addItem(t('health.All'), FILTER_ALL)
            for tube_type in sorted({entry.get("lamp_type", "") for entry in self.entries} - {""}):
                self.filter_type_combo.addItem(tube_type, tube_type)
            self.filter_type_combo.setCurrentIndex(max(0, self.filter_type_combo.findData(was)))
        # Recompute geometry so the combo fits the longest tube type label.
        self.filter_type_combo.adjustSize()

    def hide_the_filtered(self) -> None:
        """Hide rows that don't match type, regex, or group filters."""
        for row, entry in enumerate(self.entries[:self.table.rowCount()]):
            self.table.setRowHidden(row, bool(self._filters_hiding(entry)))

    def _filters_hiding(self, entry: Dict) -> List[QWidget]:
        """The filter fields that keep a measurement out of sight."""
        hiding: List[QWidget] = []
        of_type = self.filter_type_combo.currentData()
        if of_type and of_type != FILTER_ALL and entry.get("lamp_type", "") != of_type:
            hiding.append(self.filter_type_combo)
        regex = self.filter_search.pattern()
        if regex and not any(regex.search(str(entry.get(key, ""))) for key in ("lamp_id", "name")):
            hiding.append(self.filter_search)
        of_group = self.filter_group_combo.currentData()
        if of_group and of_group != FILTER_ALL:
            mark = self._marks.rows.get(id(entry)) if self._marks else None
            wanted = None if of_group == FILTER_UNMATCHED else int(of_group[1:])
            if mark is None or mark.group != wanted:
                hiding.append(self.filter_group_combo)
        return hiding

    def show_the_type(self, tube_type: str) -> None:
        """Narrow the table to one tube type, the way choosing it
        in that list does: the other filters are cleared, or the rows asked
        for could be hidden by what was searched before."""
        index = self.filter_type_combo.findData(tube_type)
        with QSignalBlocker(self.filter_type_combo), QSignalBlocker(self.filter_group_combo):
            if index >= 0:
                self.filter_type_combo.setCurrentIndex(index)
            self.filter_group_combo.setCurrentIndex(0)      # all the groups
        # not silenced: the field hides its clear button by the same signal
        self.filter_search.clear()
        self.hide_the_filtered()

    def bring_into_sight(self, entries: Sequence[Dict]) -> None:
        """A filter that would hide one of these measurements is taken off: a
        file loaded and not shown reads as a file that did not load."""
        hiding = {field for entry in entries for field in self._filters_hiding(entry)}
        if self.filter_search in hiding:
            self.filter_search.clear()
        for choice in (self.filter_type_combo, self.filter_group_combo):
            if choice in hiding:
                choice.setCurrentIndex(0)       # all of them

    # ── what a match says of them ──

    def take_the_match(self, marks: Optional[MatchMarks], keep_the_group: bool = False) -> None:
        """What the rows are marked with from the next rendering on, and the
        groups to filter by; None - there is no match, and the rows keep their
        colours until then. *keep_the_group* - the group filtered by stays the
        one while the match has it."""
        self._marks = marks
        names = marks.group_names if marks else ()
        was = self.filter_group_combo.currentData()
        with QSignalBlocker(self.filter_group_combo):
            self.filter_group_combo.clear()
            self.filter_group_combo.addItem(t('health.All'), FILTER_ALL)
            for name, number in names:
                self.filter_group_combo.addItem(name, f"g{number}")
            if names and any(mark.group is None for mark in marks.rows.values()):
                self.filter_group_combo.addItem(t('compare.filter_Unmatched'), FILTER_UNMATCHED)
            if keep_the_group:
                self.filter_group_combo.setCurrentIndex(max(0, self.filter_group_combo.findData(was)))
        self.filter_group_combo.setVisible(bool(names))
        self._show_the_match_columns(marks is not None)

    def show_the_match(self, marks: MatchMarks) -> None:
        """A match just made. Its groups are new ones: the filter goes back to
        all of them, and the rows a group of the match before hid come back."""
        self.take_the_match(marks)
        self._mark_the_match()
        self.hide_the_filtered()

    def _mark_the_match(self) -> None:
        if self._marks is None:
            return
        # Per-row setText on the Grp column (ResizeToContents) triggers a
        # full-column width recalc on every iteration → O(N²).
        with QSignalBlocker(self.table), suspended_resize_to_contents(self.table):
            for row, entry in enumerate(self.entries[:self.table.rowCount()]):
                self._mark_a_row(row, self._marks.rows.get(id(entry)))

    def _mark_a_row(self, row: int, mark: Optional[RowMark]) -> None:
        """(The fill goes first of all, and the colour of the words: a row that
        left its group would keep those of the match before.)"""
        fill = QBrush()
        if mark is not None and mark.group is None:
            fill = QBrush(HEALTH_MATCH_UNMATCHED_BG)
        elif mark is not None and mark.group > 0:
            fill = QBrush(HEALTH_MATCH_GROUP_COLORS[(mark.group - 1) % len(HEALTH_MATCH_GROUP_COLORS)])
        for column in range(self.table.columnCount()):
            if column != _COL_COLOR:
                self.table.item(row, column).setBackground(fill)
        taken, group = self.table.item(row, _COL_SEL), self.table.item(row, _COL_GRP)
        taken.setText(TAKEN_MARK if mark else "")
        group.setText(self._words_of(mark) if mark else "")
        group.setToolTip(mark.why if mark else "")
        group.setData(Qt.ItemDataRole.ForegroundRole, None)
        if mark is None or mark.group is None:
            return
        if mark.doubt >= DOUBT_TOLD_PCT:
            group.setToolTip(t('compare.match_Doubt', pct=f"{mark.doubt:.1f}"))
        quality = delta_quality(mark.delta, amp_class=self._marks.amp_class)
        group.setForeground(QBrush(DELTA_QUALITY_COLOR_MAP.get(quality, HEALTH_MATCH_DELTA_POOR)))

    def _words_of(self, mark: RowMark) -> str:
        if mark.group is None:
            return NO_VALUE
        if mark.group == 0:
            return BEST_MARK
        doubted = f" {WARNING_MARK}" if mark.is_few or mark.doubt >= DOUBT_TOLD_PCT else ""
        return (f"{'#' if self._marks.is_ranking else ''}{mark.group} ({delta_words(mark.delta, mark.doubt)}, "
                f"{mark.points}{t('compare.match_Points_suffix')}){doubted}{BEST_MARK if mark.group == 1 else ''}")
