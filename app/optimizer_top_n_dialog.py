"""Top-N candidates picker dialog for the amplifier optimizer.

Modal dialog showing a sortable table of optimizer Pareto points with
parameters (Ub, Ug2, Ug1, Ra, swing), metrics (THD, Pout, P_A), and
the HD method used. Double-click a row or press Apply to commit the
selected operating point — `dlg.selected_point` then holds the chosen
OptPoint and `dlg.exec()` returns Accepted.

Used from main_window when the user clicks "Top candidates..." in the
optimizer status panel.
"""

from __future__ import annotations

from typing import List, Optional, Tuple, TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHeaderView,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.amplifier_report import method_label
from app.stage_text import LOAD_NAME_KEYS, dissipation_sign, thd_of_a_point
from app.ui_theme import OPT_TOP_N_RANK_COL_BG
from app.widget_factory import FormattedNumericItem
from i18n_setup import t
from lm19.amplifier.constants import CIRCUIT_SE
from lm19.label_formats import AT_LEAST_MARK, NO_VALUE
from lm19.constants import MW_PER_W, PERCENT

if TYPE_CHECKING:
    from lm19.optimizer import OptPoint


# ── Module local constants ──
_PA_COL_INDEX = 8                     # P_A column is hidden when not PP
_UL_COL_INDEX = 10                    # UL tap column hidden if all = 0
_CATHODE_COL_INDEX = 11               # cathode winding, hidden if all = 0
_PG2_COL_INDEX = 13                   # screen dissipation, hidden if all = 0
_BEST_MARK = " \u2605"               # the point the run chose
_TABLE_MIN_WIDTH = 760
_TABLE_MIN_HEIGHT = 320
_THD_PRECISION = 2
_POUT_PRECISION_W = 3
_PA_PRECISION_W = 2
# What the fields of the panel hold of the voltages and the load of a point:
# rounded further, two rows of the list read the same and a bias of four
# hundredths of a volt "-0.0 V".
_FIELD_PRECISION = 2


class OptimizerTopNDialog(QDialog):
    """Modal dialog for selecting an OptPoint from a Pareto/top-N list."""

    def __init__(
        self,
        candidates: List["OptPoint"],
        parent: Optional[QWidget] = None,
        *,
        best: Optional["OptPoint"] = None,
        circuit: str = CIRCUIT_SE,
    ) -> None:
        """``best`` — the point the run chose for its target: its row
        is marked and selected (the first row of the list is merely the
        one with the least distortion). ``circuit`` — the circuit the
        points were computed for: it names the load column."""
        super().__init__(parent)
        self._candidates: List["OptPoint"] = list(candidates)
        self._best = best
        self._circuit = circuit
        self.selected_point: Optional["OptPoint"] = None

        self.setWindowTitle(t("amp.opt_top_n_title"))
        self.setMinimumSize(_TABLE_MIN_WIDTH, _TABLE_MIN_HEIGHT)

        layout = QVBoxLayout(self)

        self.table = self._build_table()
        layout.addWidget(self.table)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel,
            parent=self,
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText(
            t("amp.opt_apply_selected")
        )
        buttons.accepted.connect(self._accept_selection)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    # ── UI construction ──

    def _columns(self) -> List[Tuple[str, str]]:
        """The header of every column with what it says of itself, in pairs:
        a list of the second apart would slip by a column."""
        load = LOAD_NAME_KEYS.get(self._circuit, "amp.opt_col_ra")
        keys = ("amp.opt_col_ub", "amp.opt_col_ug2", "amp.opt_col_ug1", load,
                "amp.opt_col_swing", "amp.opt_col_thd", "amp.opt_col_pout",
                "amp.opt_col_pa", "amp.opt_col_method", "amp.opt_col_ul_tap",
                "amp.opt_col_cathode", "amp.opt_col_pa_rest",
                "amp.opt_col_pg2_rest", "amp.opt_col_class")
        return [("#", t("amp.opt_col_rank_tip", best=_BEST_MARK.strip()))] + [
            (t(key), t(f"{key}_tip")) for key in keys]

    def _build_table(self) -> QTableWidget:
        headers = self._columns()
        table = QTableWidget(len(self._candidates), len(headers), self)
        table.setHorizontalHeaderLabels([name for name, _tip in headers])
        for column, (_name, tip) in enumerate(headers):
            table.horizontalHeaderItem(column).setToolTip(tip)
        # (the rows are numbered by the column of the rank)
        table.verticalHeader().setVisible(False)
        table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        # Sorting must be enabled AFTER population — otherwise each setItem()
        # triggers a re-sort and rows shuffle on insertion.
        table.setSortingEnabled(False)
        table.doubleClicked.connect(lambda _idx: self._accept_selection())

        # P_A column meaningful only when at least one row reports > 0 (PP).
        any_pp = any(p.p_classA_w > 0.0 for p in self._candidates)
        if not any_pp:
            table.setColumnHidden(_PA_COL_INDEX, True)

        # The windings columns are meaningful only when at least one
        # row has the winding (a reversed screen winding is a negative
        # tap — still a tap).
        any_ul = any(p.ul_tap != 0.0 for p in self._candidates)
        if not any_ul:
            table.setColumnHidden(_UL_COL_INDEX, True)
        if not any(p.pg2_mw > 0 for p in self._candidates):
            table.setColumnHidden(_PG2_COL_INDEX, True)
        any_cathode = any(p.cathode_winding != 0.0
                          for p in self._candidates)
        if not any_cathode:
            table.setColumnHidden(_CATHODE_COL_INDEX, True)

        for row, pt in enumerate(self._candidates):
            self._populate_row(table, row, pt)

        # Enable sorting AFTER population is complete, then force ascending
        # rank order so display matches input (otherwise Qt may apply a
        # leftover descending sort indicator from the header).
        table.setSortingEnabled(True)
        table.sortByColumn(0, Qt.SortOrder.AscendingOrder)

        # Auto-resize columns to content; rank column tight
        header = table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        if len(headers) > 1:
            header.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
            table.setColumnWidth(0, 40)

        # The row offered is the point the run chose for its target;
        # without one among the candidates — the first row.
        if self._candidates:
            table.selectRow(self._best_row())

        return table

    def _best_row(self) -> int:
        """Index of the candidate the run chose; 0 when it is none of
        them."""
        for index, point in enumerate(self._candidates):
            if point is self._best:
                return index
        return 0

    def _populate_row(
        self, table: QTableWidget, row: int, pt: "OptPoint",
    ) -> None:
        """Fill one row with values from an OptPoint."""
        cells: List[QTableWidgetItem] = []

        # Rank: numeric cell so the # column sorts 1,2,..,10 not "1","10","2".
        # UserRole still holds the original candidate index (int) for selection.
        rank_item = FormattedNumericItem(
            float(row + 1),
            f"{row + 1}{_BEST_MARK if pt is self._best else ''}")
        rank_item.setData(Qt.ItemDataRole.UserRole, row)
        cells.append(rank_item)

        volts = f"{{:.{_FIELD_PRECISION}f}} V"
        cells.append(self._numeric_item(pt.ub, volts))
        cells.append(self._numeric_item(pt.ug2, "{:.0f} V") if pt.ug2 > 0
                     else self._dash_item())
        cells.append(self._numeric_item(pt.ug1, volts))
        cells.append(self._numeric_item(pt.ra, f"{{:.{_FIELD_PRECISION}f}} kΩ"))
        cells.append(self._numeric_item(pt.half_swing, volts)
                     if pt.half_swing > 0 else self._dash_item())

        cells.append(self._numeric_item(
            pt.thd, f"{{:.{_THD_PRECISION}f}} %{thd_of_a_point(pt, t)}"))

        cells.append(self._numeric_item(
            pt.pout_mw / MW_PER_W, f"{{:.{_POUT_PRECISION_W}f}} W",
        ))

        if pt.p_classA_w > 0:
            cells.append(self._numeric_item(
                pt.p_classA_w, f"{AT_LEAST_MARK} {{:.{_PA_PRECISION_W}f}} W"))
        else:
            cells.append(self._dash_item())

        cells.append(QTableWidgetItem(method_label(pt.hd_method)))

        if pt.ul_tap != 0.0:
            cells.append(self._numeric_item(pt.ul_tap * PERCENT, "{:.0f} %"))
        else:
            cells.append(self._dash_item())

        if pt.cathode_winding != 0.0:
            cells.append(self._numeric_item(
                pt.cathode_winding * PERCENT, "{:.1f} %"))
        else:
            cells.append(self._dash_item())

        # anode dissipation at rest and the class: what a point costs
        # the tube, beside what it gives
        sign = dissipation_sign(pt)
        for rest_mw, signal_mw in ((pt.pa_mw, pt.pa_signal_mw),
                                   (pt.pg2_mw, pt.pg2_signal_mw)):
            if rest_mw <= 0:
                cells.append(self._dash_item())
                continue
            cells.append(self._numeric_item(
                rest_mw / MW_PER_W, f"{sign} {{:.{_PA_PRECISION_W}f}} W".lstrip()))
            told = [t("amp.opt_power_tip", rest=f"{rest_mw / MW_PER_W:.2f}",
                      signal=f"{signal_mw / MW_PER_W:.2f}")] if signal_mw > 0 else []
            if sign:
                told.append(t("amp.opt_pa_estimate_tip",
                              volts=f"{pt.rest_beyond_scan_v:.0f}"))
            cells[-1].setToolTip("\n".join(told))
        cells.append(QTableWidgetItem(pt.amp_class))

        # Color rank column subtly so the table isn't visually flat
        rank_item.setBackground(OPT_TOP_N_RANK_COL_BG)

        for col, item in enumerate(cells):
            item.setTextAlignment(
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight
            )
            table.setItem(row, col, item)

    @staticmethod
    def _numeric_item(value: float, fmt: str) -> QTableWidgetItem:
        """Create a NUMERICALLY-sortable cell holding a formatted number.

        Plain QTableWidgetItem sorts by the DisplayRole string (lexicographic:
        "10 kΩ" < "2 kΩ"); FormattedNumericItem compares the float in __lt__.
        """
        # (adding zero turns the "minus zero" a rounding leaves into zero)
        return FormattedNumericItem(float(value), fmt.format(value + 0.0))

    @staticmethod
    def _dash_item() -> QTableWidgetItem:
        """A '—' cell that still sorts NUMERICALLY (value 0). A plain
        QTableWidgetItem here would mix with FormattedNumericItem in the column
        and break sorting (the C++ vs Python __lt__ paths disagree)."""
        return FormattedNumericItem(0.0, NO_VALUE)

    # ── Actions ──

    def _accept_selection(self) -> None:
        """Resolve the currently selected row to an OptPoint and accept."""
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return
        # The rank in UserRole maps row → original candidate index.
        rank_item = self.table.item(rows[0].row(), 0)
        if rank_item is None:
            return
        original_idx = rank_item.data(Qt.ItemDataRole.UserRole)
        if not isinstance(original_idx, int):
            return
        if 0 <= original_idx < len(self._candidates):
            self.selected_point = self._candidates[original_idx]
            self.accept()
