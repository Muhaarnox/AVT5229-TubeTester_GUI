"""The tube reference: search, filters, the table of tubes and, below it,
the card of the tube selected or the comparison of the tubes marked.

One widget serves the picker window that opens instead of the tube list
and the Reference tab. The rows come from ``lm19.tube_reference``: one per
tester entry, then the catalogue tubes no entry serves (for calculation
only). Search finds a row by its type or by any of its names in any
spelling; the filter bar narrows the rows; the card below shows the row
selected. Rows ticked in the first column are compared side by side —
the first one ticked is the base — and the ticks stay through any search
and filter.
"""
from __future__ import annotations

import html
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from PySide6.QtCore import QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from app.config_text import folder_lines
from app.exports.words import failure_text
from app.tube_card_builder import DOT_JOINER, TubeCard, base_label, kind_label, number_text
from app.tube_card_text import STAR_ON
from app.tube_compare import TypeComparison
from app.ui_theme import (
    COLOR_TUBES_MODE_TINT,
    COLOR_TUBES_REFERENCE_ONLY,
    COLOR_TUBES_SRK_TINT,
    REFERENCE_TABLE_ROW_PX,
    STYLE_MUTED_SMALL,
    STYLE_STATUS_WARN,
    apply_no_margin,
)
from app.widget_factory import FormattedNumericItem, NoValueItem
from i18n_setup import t
from lm19.app_config import load_favourite_tubes, save_favourite_tubes
from lm19.config import LampConfig, LampsFileError, load_device_limits, load_lamps
from lm19.measurements import unreachable_folders
from lm19.tube_catalog import Panel, SearchTables, catalogue, panel
from lm19.tube_reference import (
    GROUP_DUAL_TRIODES,
    GROUP_PENTODES,
    GROUP_TRIODE_PENTODES,
    GROUP_TRIODES,
    HEATER_12V6,
    HEATER_6V3,
    HEATER_CLASS_VOLTS,
    HEATER_CLASSES,
    HEATER_OTHER,
    HEATER_SERIES,
    RecordFilter,
    TubeRecord,
    build_records,
    count_user_records,
    datasheet_folder,
    passes,
    table_values,
)
from lm19.tube_reference_compare import COMPARE_MAX, COMPARE_MIN, analogs_to_mark
from lm19.tube_search import Hit, is_type_hit, search

log = logging.getLogger(__name__)

# ── the columns of the table: a code, its title and what it means, as pairs ──
COL_MARK = "mark"
COL_TYPE = "type"
COL_FOUND_BY = "found_by"
COL_KIND = "kind_short"
COL_SOCKET = "socket_letter"


@dataclass(frozen=True)
class TableColumn:
    code: str
    title_key: str
    tip_key: str


COLUMNS: Tuple[TableColumn, ...] = (
    TableColumn(COL_MARK, "tubes.col_mark", "tip.tubes_col_mark"),
    TableColumn(COL_TYPE, "tubes.col_type", "tip.tubes_col_type"),
    TableColumn(COL_FOUND_BY, "tubes.col_found_by", "tip.tubes_col_found_by"),
    TableColumn(COL_KIND, "tubes.col_kind", "tip.tubes_col_kind"),
    TableColumn(COL_SOCKET, "tubes.col_socket", "tip.tubes_col_socket"),
    TableColumn("ua", "tubes.col_ua", "tip.tubes_col_ua"),
    TableColumn("ug2", "tubes.col_ug2", "tip.tubes_col_ug2"),
    TableColumn("ug1", "tubes.col_ug1", "tip.tubes_col_ug1"),
    TableColumn("ia", "tubes.col_ia", "tip.tubes_col_ia"),
    TableColumn("ig2", "tubes.col_ig2", "tip.tubes_col_ig2"),
    TableColumn("s", "tubes.col_s", "tip.tubes_col_s"),
    TableColumn("ri", "tubes.col_ri", "tip.tubes_col_ri"),
    TableColumn("mu", "tubes.col_mu", "tip.tubes_col_mu"),
    TableColumn("pa_max", "tubes.col_pa_max", "tip.tubes_col_pa_max"),
)
MODE_COLUMNS = frozenset({"ua", "ug2", "ug1", "ia", "ig2"})
SRK_COLUMNS = frozenset({"s", "ri", "mu"})

# the quick kind buttons: None shows every kind
GROUP_BUTTONS: Tuple[Tuple[Optional[str], str], ...] = (
    (None, "tubes.group_all"),
    (GROUP_TRIODES, "tubes.group_triodes"),
    (GROUP_DUAL_TRIODES, "tubes.group_dual_triodes"),
    (GROUP_PENTODES, "tubes.group_pentodes"),
    (GROUP_TRIODE_PENTODES, "tubes.group_triode_pentodes"),
)
# the classes of the heater filter not named by a voltage
HEATER_KEYS = {HEATER_SERIES: "tubes.heater_series", HEATER_OTHER: "tubes.heater_other"}


def heater_class_label(heater: str) -> str:
    """The item of the heater filter: a voltage class by its voltage."""
    volts = HEATER_CLASS_VOLTS.get(heater)
    if volts is not None:
        return t("tubes.value_v", v=number_text(volts))
    return t(HEATER_KEYS[heater])
# the socket filter: a letter of the panel, the connector, or no socket at all
SOCKET_NONE = ""

# the pages below the table
VIEW_CARD, VIEW_COMPARISON = range(2)

# ── module local constants ──
_TYPE_ROLE = Qt.ItemDataRole.UserRole
_SPLIT_TABLE, _SPLIT_CARD = 260, 420


@dataclass(frozen=True)
class ReferenceData:
    """Everything the reference shows, read once."""

    records: Tuple[TubeRecord, ...]
    tables: SearchTables
    panel: Panel
    limits: Dict[str, float]
    datasheets: Path
    problems: Tuple[str, ...] = ()
    favourites: Tuple[str, ...] = ()     # the tubes with a star
    unreachable: Tuple[Tuple[str, Path], ...] = ()      # (key of app.json, folder)


def load_reference_data(lamps: Optional[Sequence[LampConfig]] = None) -> ReferenceData:
    """The rows from the tester's cards and the catalogue, with the user's
    record counts (read only) and the device limits."""
    problems: Tuple[str, ...] = ()
    if lamps is None:
        try:
            lamps = load_lamps()
        except (OSError, LampsFileError) as exc:
            log.warning("Tube reference: no cards of the tester — %s", exc)
            lamps, problems = [], (failure_text(exc),)
    lamps = list(lamps)
    cat, pnl = catalogue(), panel()
    counts = count_user_records(lamp.tube_type for lamp in lamps)
    return ReferenceData(records=tuple(build_records(lamps, cat, counts)),
                         tables=cat.search, panel=pnl, limits=load_device_limits(),
                         datasheets=datasheet_folder(),
                         problems=problems + tuple(cat.problems) + tuple(pnl.problems),
                         favourites=tuple(load_favourite_tubes()),
                         unreachable=tuple(unreachable_folders()))


def empty_reference_data() -> ReferenceData:
    """The catalogue and the panel without rows: what a host shows before
    it reads the rows (they count the user's files)."""
    cat, pnl = catalogue(), panel()
    return ReferenceData(records=(), tables=cat.search, panel=pnl,
                         limits=load_device_limits(), datasheets=datasheet_folder(),
                         problems=tuple(cat.problems) + tuple(pnl.problems))


class TubeBrowser(QWidget):
    """Search, filters, the table and the card, kept in step."""

    row_selected = Signal(str)        # the key of the row selected; "" - no row is left
    row_activated = Signal(str)       # double click or Enter on a row

    def __init__(self, data: ReferenceData, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._data = data
        self._restriction: Optional[frozenset] = None
        self._by_key = {r.key: r for r in data.records}
        self._hits: List[Tuple[TubeRecord, Hit]] = []
        self._words_of_the_table: Optional[str] = None      # (searched for when it was filled)
        self._marks: List[str] = []       # the rows ticked, in the order ticked
        self._favourites: List[str] = list(data.favourites)
        outer = apply_no_margin(QVBoxLayout(self))
        outer.addLayout(self._build_search_row())
        outer.addLayout(self._build_filter_row())
        self.problems_label = QLabel()
        self.problems_label.setStyleSheet(STYLE_STATUS_WARN)
        self.problems_label.setWordWrap(True)
        self._show_problems()
        outer.addWidget(self.problems_label)
        self.splitter = QSplitter(Qt.Orientation.Vertical)
        top = QWidget()
        top_lay = apply_no_margin(QVBoxLayout(top))
        self.table = self._build_table()
        top_lay.addWidget(self.table, 1)
        self.status_label = QLabel()
        self.status_label.setStyleSheet(STYLE_MUTED_SMALL)
        self.status_label.setWordWrap(True)
        self.status_label.setToolTip(t("tip.tubes_table"))
        top_lay.addWidget(self.status_label)
        self.splitter.addWidget(top)
        self.splitter.addWidget(self._build_lower(data))
        self.splitter.setSizes([_SPLIT_TABLE, _SPLIT_CARD])
        outer.addWidget(self.splitter, 1)
        self._refresh()
        self._marks_changed()

    def _build_lower(self, data: ReferenceData) -> QWidget:
        """The card or the comparison, and the row that switches them."""
        lower = QWidget()
        lay = apply_no_margin(QVBoxLayout(lower))
        row = QHBoxLayout()
        self.view_buttons = QButtonGroup(self)
        self.view_buttons.setExclusive(True)
        self.card_view_button = QToolButton()
        self.card_view_button.setText(t("tubes.view_card"))
        self.card_view_button.setToolTip(t("tip.tubes_view_card"))
        self.compare_view_button = QToolButton()
        self.compare_view_button.setToolTip(t("tip.tubes_view_compare", min=COMPARE_MIN))
        for index, button in ((VIEW_CARD, self.card_view_button),
                              (VIEW_COMPARISON, self.compare_view_button)):
            button.setCheckable(True)
            self.view_buttons.addButton(button, index)
            row.addWidget(button)
        self.card_view_button.setChecked(True)
        self.view_buttons.idClicked.connect(
            lambda index: self.show_comparison(index == VIEW_COMPARISON))
        self.marks_label = QLabel()
        self.marks_label.setWordWrap(True)
        self.marks_label.setTextFormat(Qt.TextFormat.RichText)
        row.addWidget(self.marks_label, 1)
        self.mark_analogs_button = QPushButton(t("tubes.mark_analogs"))
        self.mark_analogs_button.setToolTip(t("tip.tubes_mark_analogs", max=COMPARE_MAX))
        self.mark_analogs_button.clicked.connect(self.mark_analogs)
        row.addWidget(self.mark_analogs_button)
        self.clear_marks_button = QPushButton(t("tubes.clear_marks"))
        self.clear_marks_button.setToolTip(t("tip.tubes_clear_marks"))
        self.clear_marks_button.clicked.connect(self.clear_marks)
        row.addWidget(self.clear_marks_button)
        lay.addLayout(row)
        self.stack = QStackedWidget()
        self.card = TubeCard(data.records, data.panel, data.limits, data.datasheets)
        self.card.star_toggled.connect(self.set_favourite)
        self.comparison = TypeComparison(data.panel)
        self.stack.addWidget(self.card)          # VIEW_CARD
        self.stack.addWidget(self.comparison)    # VIEW_COMPARISON
        lay.addWidget(self.stack, 1)
        return lower

    # ── building ──
    def _build_search_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText(t("tubes.search_placeholder"))
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.setToolTip(t("tip.tubes_search"))
        self.search_edit.textChanged.connect(self._refresh)
        row.addWidget(self.search_edit, 3)
        self.group_buttons = QButtonGroup(self)
        self.group_buttons.setExclusive(True)
        self._group_of_button: Dict[int, Optional[str]] = {}
        for i, (group, key) in enumerate(GROUP_BUTTONS):
            button = QToolButton()
            button.setText(t(key))
            button.setCheckable(True)
            button.setChecked(group is None)
            button.setToolTip(t("tip.tubes_group"))
            self.group_buttons.addButton(button, i)
            self._group_of_button[i] = group
            row.addWidget(button)
        self.group_buttons.idClicked.connect(lambda _id: self._refresh())
        return row

    def _build_filter_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        self.socket_combo = self._combo(row, "tubes.filter_socket", "tip.tubes_filter_socket")
        self.base_combo = self._combo(row, "tubes.filter_base", "tip.tubes_filter_base")
        self._fill_filter_items()
        self.heater_combo = self._combo(row, "tubes.filter_heater", "tip.tubes_filter_heater")
        self.heater_combo.setToolTip(t("tip.tubes_filter_heater", low=heater_class_label(HEATER_6V3),
                                       high=heater_class_label(HEATER_12V6)))
        for heater in HEATER_CLASSES:
            self.heater_combo.addItem(heater_class_label(heater), heater)
        row.addWidget(QLabel(t("tubes.filter_mode")))
        self.mode_combo = QComboBox()
        self.mode_combo.addItem(t("tubes.mode_card"), False)
        self.mode_combo.addItem(t("tubes.mode_triode"), True)
        self.mode_combo.setToolTip(t("tip.tubes_filter_mode"))
        self.mode_combo.currentIndexChanged.connect(lambda _i: self._refresh())
        row.addWidget(self.mode_combo)
        self.mine_check = QCheckBox(t("tubes.with_measurements"))
        self.mine_check.setToolTip(t("tip.tubes_with_measurements"))
        self.mine_check.toggled.connect(lambda _on: self._refresh())
        row.addWidget(self.mine_check)
        self.tester_check = QCheckBox(t("tubes.tester_can"))
        self.tester_check.setToolTip(t("tip.tubes_tester_can"))
        self.tester_check.toggled.connect(lambda _on: self._refresh())
        row.addWidget(self.tester_check)
        self.marked_check = QCheckBox(t("tubes.only_marked"))
        self.marked_check.setToolTip(t("tip.tubes_only_marked"))
        self.marked_check.toggled.connect(lambda _on: self._refresh())
        row.addWidget(self.marked_check)
        self.favourites_check = QCheckBox(STAR_ON)
        self.favourites_check.setToolTip(t("tip.tubes_only_favourites"))
        self.favourites_check.toggled.connect(lambda _on: self._refresh())
        row.addWidget(self.favourites_check)
        row.addStretch(1)
        return row

    def _fill_filter_items(self) -> None:
        """The sockets and bases the rows have; what was chosen stays
        chosen while the rows still have it."""
        records = self._data.records
        sockets: List[Tuple[str, str]] = [(letter, letter) for letter in
                                          sorted({r.socket for r in records if r.socket})]
        if any(r.reference_only for r in records):
            sockets.append((t("tubes.socket_none"), SOCKET_NONE))
        bases = [(base_label(base), base) for base in sorted({r.base for r in records if r.base})]
        for combo, items in ((self.socket_combo, sockets), (self.base_combo, bases)):
            chosen = combo.currentData()
            with QSignalBlocker(combo):
                while combo.count() > 1:          # the first item is "any"
                    combo.removeItem(1)
                for text, value in items:
                    combo.addItem(text, value)
                index = combo.findData(chosen)
                combo.setCurrentIndex(index if index >= 0 else 0)

    def _combo(self, row: QHBoxLayout, label_key: str, tip_key: str) -> QComboBox:
        row.addWidget(QLabel(t(label_key)))
        combo = QComboBox()
        combo.addItem(t("tubes.any"), None)
        combo.setToolTip(t(tip_key))
        combo.currentIndexChanged.connect(lambda _i: self._refresh())
        row.addWidget(combo)
        return combo

    def _build_table(self) -> QTableWidget:
        table = QTableWidget(0, len(COLUMNS))
        for i, column in enumerate(COLUMNS):
            header = QTableWidgetItem(t(column.title_key))
            header.setToolTip(t(column.tip_key))
            table.setHorizontalHeaderItem(i, header)
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        table.setShowGrid(False)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        table.horizontalHeader().setSectionResizeMode(
            COLUMNS.index(_column(COL_MARK)), QHeaderView.ResizeMode.ResizeToContents)
        table.itemSelectionChanged.connect(self._on_selection)
        table.itemActivated.connect(self._on_activated)
        table.itemChanged.connect(self._on_item_changed)
        return table

    # ── public ──
    def set_data(self, data: ReferenceData) -> None:
        """Show these rows instead; the search, the filters and the row
        selected stay while the new rows still have them."""
        self._data = data
        self._by_key = {r.key: r for r in data.records}
        self._favourites = list(data.favourites)
        self._marks = [key for key in self._marks if key in self._by_key]
        self._fill_filter_items()
        self._show_problems()
        self.card.set_context(data.records, data.panel, data.limits, data.datasheets)
        self.comparison.set_context(data.panel)
        self._refresh()
        self._marks_changed()

    def data(self) -> ReferenceData:
        return self._data

    def records(self) -> Tuple[TubeRecord, ...]:
        return self._data.records

    def record(self, key: str) -> Optional[TubeRecord]:
        return self._by_key.get(key)

    def set_search_text(self, text: str) -> None:
        self.search_edit.setText(text)

    def search_text(self) -> str:
        return self.search_edit.text()

    def set_row_restriction(self, keys: Optional[Iterable[str]]) -> None:
        """Show only these rows (``None``: every row), as a host that
        offers a choice among some tubes only needs it."""
        self._restriction = frozenset(keys) if keys is not None else None
        self._refresh()

    def record_filter(self) -> RecordFilter:
        return RecordFilter(
            group=self._group_of_button.get(self.group_buttons.checkedId()),
            socket=self.socket_combo.currentData(), base=self.base_combo.currentData(),
            heater=self.heater_combo.currentData(),
            with_measurements=self.mine_check.isChecked(),
            tester_can=self.tester_check.isChecked())

    def triode_view(self) -> bool:
        return bool(self.mode_combo.currentData())

    def shown_keys(self) -> List[str]:
        """The keys of the rows in the order the table shows them."""
        return [self.table.item(i, 0).data(_TYPE_ROLE) for i in range(self.table.rowCount())]

    def current_key(self) -> Optional[str]:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return None
        return self.table.item(rows[0].row(), 0).data(_TYPE_ROLE)

    def select_key(self, key: str) -> bool:
        """Select the row of *key* if it is shown; False otherwise."""
        for i in range(self.table.rowCount()):
            if self.table.item(i, 0).data(_TYPE_ROLE) == key:
                self.table.selectRow(i)
                self.table.scrollToItem(self.table.item(i, 0))
                return True
        return False

    # ── favourites ──
    def favourites(self) -> List[str]:
        """The tubes with a star, in the order they got it."""
        return list(self._favourites)

    def set_favourite(self, key: str, on: bool) -> None:
        """Give a tube its star or take it, and keep that for the next
        start. The list changed is the one of the file: another window of
        the reference may have written it since these rows were read. What
        could not be written is said, and the star goes back."""
        wanted = [k for k in load_favourite_tubes() if k != key] + ([key] if on else [])
        try:
            save_favourite_tubes(wanted)
        except (OSError, ValueError) as exc:
            log.warning("the favourite tubes could not be saved: %s", exc)
            self.card.show_star(key in self._favourites)
            QMessageBox.warning(self, t("tubes.star_title"),
                                t("tubes.star_not_saved", error=failure_text(exc)))
            return
        self._favourites = wanted
        record = self.card.record()
        if record is not None:
            self.card.show_star(record.key in wanted)
        if self.favourites_check.isChecked():
            self._refresh()
        else:
            self._sync_mark_items()      # the card stays as it is, with its ticks

    # ── marks and the comparison ──
    def marks(self) -> List[str]:
        """The rows ticked, the base first."""
        return list(self._marks)

    def set_marks(self, keys: Iterable[str]) -> None:
        """Tick these rows (known ones, at most ``COMPARE_MAX``), in order."""
        marks: List[str] = []
        for key in keys:
            if key in self._by_key and key not in marks and len(marks) < COMPARE_MAX:
                marks.append(key)
        self._marks = marks
        self._marks_changed()

    def mark_analogs(self) -> None:
        """Tick the row selected and its analogs; the row becomes the base."""
        record = self._by_key.get(self.current_key() or "")
        if record is not None:
            self.set_marks(analogs_to_mark(record, self._data.records, COMPARE_MAX))

    def clear_marks(self) -> None:
        self.set_marks([])

    def comparison_shown(self) -> bool:
        return self.stack.currentIndex() == VIEW_COMPARISON

    def show_comparison(self, on: bool) -> None:
        """Show the comparison of the rows ticked (when there are enough of
        them to compare) or the card."""
        on = on and len(self._marks) >= COMPARE_MIN
        self.stack.setCurrentIndex(VIEW_COMPARISON if on else VIEW_CARD)
        (self.compare_view_button if on else self.card_view_button).setChecked(True)
        if on:
            self.comparison.set_records([self._by_key[k] for k in self._marks])

    def _marks_changed(self) -> None:
        count = len(self._marks)
        self.compare_view_button.setText(t("tubes.view_compare", count=count))
        self.compare_view_button.setEnabled(count >= COMPARE_MIN)
        self.clear_marks_button.setEnabled(count > 0)
        if count:
            names = [html.escape(k) for k in self._marks]
            self.marks_label.setText(t("tubes.marks_line", tubes=DOT_JOINER.join(
                [f"<b>{names[0]}</b>", *names[1:]])))
        else:
            self.marks_label.setText(t("tubes.marks_none", min=COMPARE_MIN, max=COMPARE_MAX))
        self._sync_mark_items()
        if self.marked_check.isChecked():
            # (when the signal of the cell that was clicked is over: the table is
            # filled anew, and that cell is gone)
            QTimer.singleShot(0, self, self._refresh)
        self.show_comparison(self.comparison_shown())

    def _sync_mark_items(self) -> None:
        column = COLUMNS.index(_column(COL_MARK))
        with QSignalBlocker(self.table):
            for i in range(self.table.rowCount()):
                item = self.table.item(i, column)
                ticked = item.data(_TYPE_ROLE) in self._marks
                item.setCheckState(Qt.CheckState.Checked if ticked else Qt.CheckState.Unchecked)
                item.setText(STAR_ON if item.data(_TYPE_ROLE) in self._favourites else "")

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        if item.column() != COLUMNS.index(_column(COL_MARK)):
            return
        key = item.data(_TYPE_ROLE)
        ticked = item.checkState() == Qt.CheckState.Checked
        if ticked and key not in self._marks:
            if len(self._marks) >= COMPARE_MAX:
                self._sync_mark_items()
                self.marks_label.setText(t("tubes.marks_full", max=COMPARE_MAX))
                return
            self._marks.append(key)
        elif not ticked and key in self._marks:
            self._marks.remove(key)
        else:
            return
        self._marks_changed()

    # ── refresh ──
    def _show_problems(self) -> None:
        problems = self._data.problems
        lines = folder_lines(self._data.unreachable)
        if problems:
            lines.insert(0, t("tubes.data_problems", count=len(problems)))
        self.problems_label.setText("\n".join(lines))
        self.problems_label.setHidden(not lines)

    def _shown(self) -> List[Tuple[TubeRecord, Hit]]:
        records = [r for r in self._data.records
                   if (self._restriction is None or r.key in self._restriction)
                   and (not self.marked_check.isChecked() or r.key in self._marks)
                   and (not self.favourites_check.isChecked() or r.key in self._favourites)]
        flt = self.record_filter()
        hits = search(records, self.search_edit.text(), self._data.tables)
        return [(records[h.index], h) for h in hits
                if passes(records[h.index], flt, self._data.limits)]

    def _refresh(self) -> None:
        keep = self.current_key()
        self._hits = self._shown()
        self._fill_table()
        total = len(self._data.records if self._restriction is None
                    else [r for r in self._data.records if r.key in self._restriction])
        self.status_label.setText(t("tubes.status", shown=len(self._hits), total=total))
        if not (keep and self.select_key(keep)) and self._hits:
            self.table.selectRow(0)
        if not self._hits:
            self.card.set_record(None)
            self.row_selected.emit("")

    def _fill_table(self) -> None:
        """The rows found, the best hit first - until somebody clicks a header:
        that order outlives a filter and a visit to another tab, and new words
        end it."""
        table, words = self.table, self.search_edit.text()
        with QSignalBlocker(table):
            table.setSortingEnabled(False)
            # a row selected before must not stay selected over another record
            table.clearSelection()
            table.clearContents()
            table.setRowCount(len(self._hits))
            found_by = any(not is_type_hit(hit) for _, hit in self._hits)
            table.setColumnHidden(COLUMNS.index(_column(COL_FOUND_BY)), not found_by)
            triode = self.triode_view()
            for i, (record, hit) in enumerate(self._hits):
                values = table_values(record, triode)
                for j, column in enumerate(COLUMNS):
                    item = self._cell(record, hit, column, values)
                    _set_the_look(item, column.code, record.reference_only)
                    # every cell knows its row: the first column is read for it
                    item.setData(_TYPE_ROLE, record.key)
                    table.setItem(i, j, item)
                table.setRowHeight(i, REFERENCE_TABLE_ROW_PX)
            if words != self._words_of_the_table:
                self._words_of_the_table = words
                table.horizontalHeader().setSortIndicator(-1, Qt.SortOrder.AscendingOrder)
            table.setSortingEnabled(True)

    def _cell(self, record: TubeRecord, hit: Hit, column: TableColumn,
              values: Dict[str, float]) -> QTableWidgetItem:
        if column.code == COL_MARK:
            item = QTableWidgetItem()
            item.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled
                          | Qt.ItemFlag.ItemIsSelectable)
            item.setCheckState(Qt.CheckState.Checked if record.key in self._marks
                               else Qt.CheckState.Unchecked)
            if record.key in self._favourites:
                item.setText(STAR_ON)
            return item
        if column.code == COL_TYPE:
            return QTableWidgetItem(record.key)
        if column.code == COL_FOUND_BY:
            text = (t("tubes.found_type") if is_type_hit(hit)
                    else t("tubes.found_name", name=hit.found_by))
            return QTableWidgetItem(text)
        if column.code == COL_KIND:
            of_the_kind = QTableWidgetItem(kind_label(record.kind))
            of_the_kind.setToolTip(kind_label(record.kind, full=True))
            return of_the_kind
        if column.code == COL_SOCKET:
            return QTableWidgetItem(record.socket or t("tubes.no_socket"))
        value = values.get(column.code)
        if value is None:
            return NoValueItem()
        return FormattedNumericItem(value, number_text(value))

    # ── selection ──
    def _on_selection(self) -> None:
        key = self.current_key()
        record = self._by_key.get(key) if key else None
        if record is None or record is not self.card.record():
            # (each letter of a search selects the same row anew, and thirty scans
            # laid over its model were read again for every one)
            self.card.set_record(record)
        self.card.show_star(key in self._favourites)
        if key:
            self.row_selected.emit(key)

    def _on_activated(self, item: QTableWidgetItem) -> None:
        key = self.table.item(item.row(), 0).data(_TYPE_ROLE)
        if key:
            # the row activated is the row acted on, selected or not yet
            self.select_key(key)
            self.row_activated.emit(key)


def _column(code: str) -> TableColumn:
    return next(c for c in COLUMNS if c.code == code)


def _set_the_look(item: QTableWidgetItem, code: str, reference_only: bool) -> None:
    """What a cell of the column ``code`` looks like; ``reference_only`` — the
    tester has no card of its tube."""
    if code in MODE_COLUMNS:
        item.setBackground(QBrush(QColor(COLOR_TUBES_MODE_TINT)))
    elif code in SRK_COLUMNS:
        item.setBackground(QBrush(QColor(COLOR_TUBES_SRK_TINT)))
    font = item.font()
    if reference_only:
        item.setForeground(QBrush(QColor(COLOR_TUBES_REFERENCE_ONLY)))
        font.setItalic(True)
    if code == COL_TYPE:
        font.setBold(True)
    if reference_only or code == COL_TYPE:
        item.setFont(font)
    if code not in (COL_TYPE, COL_FOUND_BY, COL_KIND):
        item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
