"""The tests of a tube kept on disk: the table of them with its filters, the
marks of a match in it, its menu, and what is copied and written out of it."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Sequence, Set, Tuple

from PySide6.QtCore import QItemSelectionModel, QObject, QPoint, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QAction, QColor
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QHBoxLayout, QHeaderView, QLabel, QMenu, QMessageBox, QPushButton,
    QTableWidget,
)

from app.config_text import first_lines, mark_what_was_not_read, not_read_text, tell_of_the_folders
from app.export_manager import save_table_csv
from app.health_columns import (
    CONDITION_COLUMNS, HISTORY_COLUMNS, MODE_SHORT_KEYS, HistoryColumn, apply_header, health_verdict_text,
    history_header_tooltips, reserve_tooltip, short_mode_word,
)
from app.health_history import (
    COL_GRP, COL_SEL, FILTER_ALL, FILTER_UNMATCHED, entry_at, entry_matches_filter, mark_the_match,
    populate_history_table, rows_for_a_file, table_to_tsv, verdict_color,
)
from app.match_words import group_name
from app.ui_theme import (
    HEALTH_HISTORY_LAMP_ID_MAX_WIDTH, HEALTH_HISTORY_LAMP_ID_WIDTH, HEALTH_HISTORY_NAME_WIDTH,
    HEALTH_HISTORY_REF_WIDTH, HEALTH_MIN_SECTION_SIZE,
)
from app.widget_factory import SearchField, rows_selected_in_sight
from i18n_setup import t
from lm19.data_paths import HEALTH_MEASUREMENTS_KEY, HEALTH_REFS_KEY
from lm19.health import HEALTH_VERDICT_ORDER
from lm19.health_measurements import delete_health_measurement, health_files_not_read, list_health_entries
from lm19.io_utils import lamp_key
from lm19.label_formats import when_text

if TYPE_CHECKING:
    from app.app_context import AppContext
    from lm19.tube_matching import MatchResult

# ── module local constants ──
# A filter that holds the word for all of them and nothing else.
_ALL_FITS_CHARS = 4
# The columns of text a user has written: a width of their own, which the user
# may change. All the others are as wide as what is in them (and their header:
# a short one does not cut long values).
_TEXT_WIDTHS: Dict[int, int] = {
    HistoryColumn.LAMP_ID: HEALTH_HISTORY_LAMP_ID_WIDTH,
    HistoryColumn.NAME: HEALTH_HISTORY_NAME_WIDTH,
    HistoryColumn.REF: HEALTH_HISTORY_REF_WIDTH,
}
# ... and those of the marks of a match, before all the others.
_MATCH_WIDTHS: Dict[int, int] = {COL_SEL: 24, COL_GRP: 64}

# What a stored test is told by in the table and in a match: its lamp and its time.
Record = Tuple[str, str]
# An entry of the menu over one test: the key of its text, and what it does.
MenuEntry = Tuple[str, Callable[[Dict], None]]


def record_of(entry: Dict) -> Record:
    """What a measurement is told by in the table and in a match."""
    return str(entry.get("lamp_id", "")), str(entry.get("timestamp", ""))


def populate_verdict_filter_combo(combo: QComboBox) -> None:
    """Fill the history verdict filter: translated labels, raw codes as data.

    Best-first reads naturally in a filter. The stored data stays the raw
    code so the filter keeps working across a locale change, and so it
    can be compared against what ``_verdict`` produced.
    """
    combo.clear()
    combo.addItem(t("health.All"), FILTER_ALL)
    for code in reversed(HEALTH_VERDICT_ORDER):
        combo.addItem(health_verdict_text(code), code)


class HealthHistory(QObject):
    """The table and the row of its filters, which the tab lays out. The
    records are read off the disk when the set of them may have changed
    (:meth:`reload`); what only changes which of them are shown goes by those
    read (:meth:`fill`, :meth:`hide_the_filtered`)."""

    # the row of a stored test is chosen: its record
    chosen = Signal(object)
    # the records were read anew, and the table does not hold them yet
    read = Signal()
    # the table holds other rows
    filled = Signal()
    # the records the user had deleted, and those of them that could not be
    deleted = Signal(object, object)

    def __init__(self, ctx: AppContext, get_tube_type: Callable[[], str]) -> None:
        super().__init__()
        self._ctx = ctx
        self._get_tube_type = get_tube_type
        # what the menu offers of a single test, besides taking it away
        self.of_one_test: Sequence[MenuEntry] = ()
        # every test of the tube as last read: the filters work over them, and
        # a keystroke in one does not read all JSON anew
        self.entries: List[Dict] = []
        # ... those of the lamp the list of lamps is set to
        self.shown: List[Dict] = []
        # the files that could not be read, by their names
        self.not_read: List[str] = []
        self._match: Optional[MatchResult] = None
        # the rows it took: the mark in their column, dimming and "Hide
        # inactive" go by it
        self._taken: Set[Record] = set()
        self._hides_the_rest = False
        # what the column of the IDs was made: other than that, the user made it
        self._width_of_the_ids = HEALTH_HISTORY_LAMP_ID_WIDTH
        self.filters = self._build_filters()
        self._build_table()
        self._connect()

    def _build_filters(self) -> QHBoxLayout:
        self.filter_lamp_combo = QComboBox()
        self.filter_lamp_combo.addItem(t("health.All"), FILTER_ALL)
        self.filter_lamp_combo.setToolTip(t("tip.Health_history_filter"))
        # Resize to longest item so long lamp IDs are not truncated. The
        # default AdjustToContentsOnFirstShow freezes the width after the
        # first populate, before real IDs are loaded.
        self.filter_lamp_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToContents)
        # (with no ID in it yet "All" was cut to "Al")
        self.filter_lamp_combo.setMinimumContentsLength(_ALL_FITS_CHARS)
        self.filter_search = SearchField(t("tip.Health_filter_search"))
        self.filter_search.setPlaceholderText(t("health.filter_Search_placeholder"))
        self.filter_mode_combo = QComboBox()
        self.filter_mode_combo.addItem(t("health.All"), FILTER_ALL)
        for mode in MODE_SHORT_KEYS:
            self.filter_mode_combo.addItem(short_mode_word(mode), mode)
        self.filter_mode_combo.setToolTip(t("tip.Health_filter_mode"))
        self.filter_verdict_combo = QComboBox()
        populate_verdict_filter_combo(self.filter_verdict_combo)
        self.filter_verdict_combo.setToolTip(t("tip.Health_filter_verdict"))
        self.filter_group_combo = QComboBox()
        self.filter_group_combo.addItem(t("health.All"), FILTER_ALL)
        self.filter_group_combo.setToolTip(t("tip.Health_filter_group"))
        self.filter_group_combo.setVisible(False)
        self.show_conditions_chk = QCheckBox(t("health.Show_conditions"))
        self.show_conditions_chk.setToolTip(t("tip.Health_show_conditions"))
        self.copy_btn = QPushButton(t("health.Copy_history"))
        self.copy_btn.setToolTip(t("tip.Health_copy_history"))
        self.export_btn = QPushButton(t("health.Export_CSV"))
        self.export_btn.setToolTip(t("tip.Health_export_csv"))
        self.reload_btn = QPushButton(t("health.Reload"))
        self.reload_btn.setToolTip(t("tip.Health_reload"))
        row = QHBoxLayout()
        row.addWidget(QLabel(t("health.Lamp_ID_filter")))
        row.addWidget(self.filter_lamp_combo)
        row.addWidget(self.filter_search, 1)
        for widget in (self.filter_mode_combo, self.filter_verdict_combo, self.filter_group_combo,
                       self.show_conditions_chk, self.copy_btn, self.export_btn, self.reload_btn):
            row.addWidget(widget)
        return row

    def _build_table(self) -> None:
        self.table = QTableWidget(0, len(HISTORY_COLUMNS))
        # Every header carries what its column means and how it is
        # computed; hovering a header is how the user finds out.
        apply_header(self.table, HISTORY_COLUMNS,
                     history_header_tooltips(self._ctx.get_app_config(), self._ctx.get_lamps() or []))
        self.table.setSortingEnabled(True)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QTableWidget.SelectionMode.ExtendedSelection)
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.setToolTip(t("tip.Health_history_table"))
        header = self.table.horizontalHeader()
        # (a row chosen made every header bold, and those of the narrow
        # columns were cut)
        header.setHighlightSections(False)
        header.setMinimumSectionSize(HEALTH_MIN_SECTION_SIZE)
        widths = {**_TEXT_WIDTHS, **_MATCH_WIDTHS}
        for column in range(self.table.columnCount()):
            if column in widths:
                header.setSectionResizeMode(column, QHeaderView.ResizeMode.Interactive)
                self.table.setColumnWidth(column, widths[column])
            else:
                header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        for place, column in enumerate(_MATCH_WIDTHS):
            header.moveSection(column, place)
        self._show_columns(_MATCH_WIDTHS, False)
        # OP-condition columns (Ua/Ug1/Ug2) hidden by default — they
        # rarely vary across a tube's measurements; toggled via the
        # filter-row "Show conditions" checkbox.
        self._show_columns(CONDITION_COLUMNS, False)

    def _show_columns(self, columns: Sequence[int], shown: bool) -> None:
        for column in columns:
            self.table.setColumnHidden(column, not shown)

    def _connect(self) -> None:
        self.filter_lamp_combo.currentIndexChanged.connect(lambda *_: self.fill())
        self.filter_search.textChanged.connect(lambda *_: self.hide_the_filtered())
        for combo in (self.filter_mode_combo, self.filter_verdict_combo, self.filter_group_combo):
            combo.currentIndexChanged.connect(lambda *_: self.hide_the_filtered())
        self.show_conditions_chk.toggled.connect(lambda shown: self._show_columns(CONDITION_COLUMNS, shown))
        self.copy_btn.clicked.connect(self._copy)
        self.export_btn.clicked.connect(self._export_csv)
        self.reload_btn.clicked.connect(self._on_reload_clicked)
        self.table.itemSelectionChanged.connect(self._on_selection_changed)
        self.table.customContextMenuRequested.connect(self._show_the_menu)

    # ── the records ──

    def reload(self) -> None:
        """Re-read all history JSON from disk, then re-apply the filter.

        This full path is for events that actually change the on-disk set:
        tube type change, a saved measurement, the explicit Reload button.
        Field edits that only change what's DISPLAYED (Lamp ID keystroke,
        filter dropdown) call :meth:`fill`, which reuses
        the cached entries and never touches the disk.
        """
        tube_type = self._get_tube_type()
        if not tube_type:
            self.entries, self.not_read = [], []
            self.table.setRowCount(0)
            return
        self.entries = list_health_entries(tube_type)
        self.not_read = health_files_not_read(tube_type, self.entries)
        mark_what_was_not_read(self.reload_btn, t("health.Reload"), t("tip.Health_reload"), self.not_read)
        self.read.emit()
        self.fill()

    def _on_reload_clicked(self) -> None:
        self.reload()
        if self.not_read:
            QMessageBox.warning(self.table, t("msg.Load"), not_read_text(self.not_read))
        tell_of_the_folders(self.table, HEALTH_MEASUREMENTS_KEY, HEALTH_REFS_KEY)

    def fill(self) -> None:
        """Rebuild the lamp filter + table from the cached entries. No disk
        I/O."""
        self._list_the_lamps()
        chosen = self._rows_chosen()
        of_lamp = self.filter_lamp_combo.currentData()
        self.shown = [entry for entry in self.entries
                      if of_lamp in (None, FILTER_ALL) or lamp_key(entry.get("lamp_id", "")) == lamp_key(of_lamp)]
        cfg = self._ctx.get_app_config()
        # The rows chosen are records, and stay chosen: their numbers in the
        # table are others when it is filled anew, and the row of another lamp
        # stood chosen after a test. (Nothing new is shown by it.)
        with QSignalBlocker(self.table):
            populate_history_table(self.table, self.shown, color_fn=self._color_of_the_verdict,
                                   reserve_tooltip=reserve_tooltip(cfg),
                                   lamps=self._ctx.get_lamps() or [], cfg=cfg)
        self._fit_the_ids()
        self.filled.emit()
        # The table was filled anew, with every row in sight: what the
        # filter fields beside it say is applied to the new rows.
        self._mark_the_match()
        self.hide_the_filtered()
        self.choose(chosen)

    def _list_the_lamps(self) -> None:
        """The lamps there are tests of, to filter by; the one chosen stays
        while there are any of it. (One lamp typed in two ways is one entry
        of the list.)"""
        spelled = sorted({str(entry["lamp_id"]) for entry in self.entries if entry.get("lamp_id")}, reverse=True)
        lamps = {lamp_key(lamp_id): lamp_id for lamp_id in spelled}
        was = lamp_key(self.filter_lamp_combo.currentData())
        with QSignalBlocker(self.filter_lamp_combo):
            self.filter_lamp_combo.clear()
            self.filter_lamp_combo.addItem(t("health.All"), FILTER_ALL)
            for lamp_id in sorted(lamps.values()):
                self.filter_lamp_combo.addItem(lamp_id, lamp_id)
            self.filter_lamp_combo.setCurrentIndex(max(0, self.filter_lamp_combo.findData(lamps.get(was))))
        # Recompute geometry so the combo fits the longest lamp_id label.
        self.filter_lamp_combo.adjustSize()

    def _color_of_the_verdict(self, entry: Dict) -> Optional[QColor]:
        return verdict_color(entry, self._ctx.get_app_config())

    def _fit_the_ids(self) -> None:
        """The column of the IDs as wide as they are, within bounds: two lamps
        of one batch differ in the last letter, and it was cut off both. One
        the user has set to another width stays as it is."""
        column = HistoryColumn.LAMP_ID
        if self.table.columnWidth(column) != self._width_of_the_ids:
            return
        needed = max(self.table.sizeHintForColumn(column),
                     self.table.horizontalHeader().sectionSizeHint(column))
        self.table.setColumnWidth(column, min(max(needed, HEALTH_HISTORY_LAMP_ID_WIDTH),
                                              HEALTH_HISTORY_LAMP_ID_MAX_WIDTH))
        self._width_of_the_ids = self.table.columnWidth(column)

    def hide_the_filtered(self) -> None:
        """Hide rows that don't match search regex, mode, or verdict filters,
        nor the group of the match asked for."""
        filters = dict(
            regex=self.filter_search.pattern(),
            mode_filter=self.filter_mode_combo.currentData(),
            verdict_filter=self.filter_verdict_combo.currentData(),
            cfg=self._ctx.get_app_config(),
            group_filter=self.filter_group_combo.currentData(),
            match_result=self._match,
            match_active=self._taken,
            hide_inactive=bool(self._taken) and self._hides_the_rest,
        )
        for row in range(self.table.rowCount()):
            entry = entry_at(self.table, row)
            if entry is not None:
                self.table.setRowHidden(row, not entry_matches_filter(entry, **filters))

    # ── the rows chosen ──

    def entries_selected(self) -> List[Dict]:
        entries = (entry_at(self.table, row) for row in rows_selected_in_sight(self.table))
        return [entry for entry in entries if entry is not None]

    def entries_in_sight(self) -> List[Dict]:
        entries = (entry_at(self.table, row) for row in range(self.table.rowCount())
                   if not self.table.isRowHidden(row))
        return [entry for entry in entries if entry is not None]

    def _on_selection_changed(self) -> None:
        entry = entry_at(self.table, self.table.currentRow())
        if entry is not None:
            self.chosen.emit(entry)

    def _rows_chosen(self) -> List[Record]:
        """The records of the rows selected and in sight, the current one
        first."""
        current = self.table.currentRow()
        rows = sorted(rows_selected_in_sight(self.table), key=lambda row: row != current)
        return [record_of(entry) for entry in (entry_at(self.table, row) for row in rows) if entry is not None]

    def choose(self, records: Sequence[Record], look_at_it: bool = False) -> None:
        """Select the rows of these records, the first of them the current one,
        where the table has them; *look_at_it* - and bring that one in sight.
        Nobody is told: what the panels show does not change by it."""
        model, choice = self.table.selectionModel(), QItemSelectionModel.SelectionFlag
        with QSignalBlocker(self.table):
            model.clearSelection()
            for row in range(self.table.rowCount()):
                entry = entry_at(self.table, row)
                if entry is None or record_of(entry) not in records:
                    continue
                index = self.table.model().index(row, 0)
                model.select(index, choice.Select | choice.Rows)
                if record_of(entry) == records[0]:
                    model.setCurrentIndex(index, choice.NoUpdate)
                    if look_at_it:
                        self.table.scrollToItem(self.table.item(row, 0))

    # ── a match made of them ──

    def take_the_match(self, result: Optional[MatchResult], taken: Set[Record],
                       keep_the_group: bool = False) -> None:
        """What the rows are marked with from the next filling on, and its
        groups to filter by; None - there is no match any more, and the rows
        keep their colours until then. *keep_the_group* - the group
        filtered by stays the one while the match has it."""
        self._match, self._taken = result, taken
        was = self.filter_group_combo.currentData()
        with QSignalBlocker(self.filter_group_combo):
            self.filter_group_combo.clear()
            self.filter_group_combo.addItem(t("health.All"), FILTER_ALL)
            if result and result.groups:
                for group in result.groups:
                    ids = ", ".join(record.lamp_id for record in group.records)
                    self.filter_group_combo.addItem(f"{group_name(result, group.number)} ({ids})", f"g{group.number}")
                if result.unmatched:
                    self.filter_group_combo.addItem(t("health.filter_Unmatched"), FILTER_UNMATCHED)
            if keep_the_group:
                self.filter_group_combo.setCurrentIndex(max(0, self.filter_group_combo.findData(was)))
        self.filter_group_combo.setVisible(result is not None and bool(result.groups))
        if result is None:
            self._show_columns(_MATCH_WIDTHS, False)

    def show_the_match(self, result: MatchResult, taken: Set[Record]) -> None:
        """A match just made: its rows stand by their groups."""
        self.take_the_match(result, taken)
        self._mark_the_match()
        self.table.sortByColumn(COL_GRP, Qt.SortOrder.AscendingOrder)
        self.hide_the_filtered()

    def _mark_the_match(self) -> None:
        if self._match is not None:
            self._show_columns(_MATCH_WIDTHS, True)
            mark_the_match(self.table, self._match, self._taken, self._color_of_the_verdict)

    def hide_the_rest(self, hidden: bool) -> None:
        """Of a match: whether the rows it did not take are shown."""
        self._hides_the_rest = hidden
        self.hide_the_filtered()

    # ── what is done with them ──

    def _show_the_menu(self, pos: QPoint) -> None:
        entries = [entry for entry in self.entries_selected() if entry.get("_file_path")]
        if not entries:
            return
        menu = QMenu(self.table)
        of_one: List[Tuple[QAction, Callable[[Dict], None]]] = []
        if len(entries) == 1:
            of_one = [(QAction(t(key), menu), do) for key, do in self.of_one_test]
            for action, _do in of_one:
                menu.addAction(action)
            menu.addSeparator()
        delete = QAction(t("health.ctx_Delete_selected", count=len(entries)), menu)
        menu.addAction(delete)
        asked = menu.exec(self.table.viewport().mapToGlobal(pos))
        if asked is delete:
            self._delete(entries)
        for action, do in of_one:
            if asked is action:
                do(entries[0])

    def _delete(self, entries: Sequence[Dict]) -> None:
        lines = []
        for entry in entries:
            index = (entry.get("health") or {}).get("index")
            told = f", {t('health.col_Index')} {index:.0f}" if isinstance(index, (int, float)) else ""
            lines.append(f"  • {when_text(str(entry.get('timestamp') or '?'))}  {entry.get('lamp_id', '?')}  "
                         f"{entry.get('name', '')}{told}")
        title = t("health.ctx_Delete_title")
        yes, no = QMessageBox.StandardButton.Yes, QMessageBox.StandardButton.No
        if QMessageBox.question(
                self.table, title,
                t("health.ctx_Delete_confirm", count=len(entries)) + "\n\n" + "\n".join(first_lines(lines)),
                yes | no, no) != yes:
            return
        kept = [entry for entry in entries if not delete_health_measurement(entry["_file_path"])]
        self.reload()
        if kept:
            QMessageBox.warning(self.table, title, t(
                "health.Records_not_deleted",
                files="\n".join(first_lines([str(entry["_file_path"]) for entry in kept]))))
        self.deleted.emit(entries, kept)

    def _copy(self) -> None:
        lines, count = table_to_tsv(self.table, selected_only=True)
        if not count:
            lines, count = table_to_tsv(self.table, selected_only=False)
        if not count:
            return
        QApplication.clipboard().setText("\n".join(lines))
        QMessageBox.information(self.table, t("msg.Save"), t("health.History_copied", count=count))

    def _export_csv(self) -> None:
        rows = (rows_for_a_file(self.table, selected_only=True)
                or rows_for_a_file(self.table, selected_only=False))
        if rows:
            save_table_csv(self.table, t("health.Export_CSV_title"),
                           f"{self._get_tube_type() or 'health'}_health_history.csv", rows,
                           words=[t("health.col_Lamp_ID"), t("health.col_Name"), t("health.col_Ref"),
                                  t("health.col_Note")])
