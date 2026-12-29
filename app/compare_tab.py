"""The Compare tab: measurements side by side.

The tab lays its parts out and passes between them what is ticked, selected and
brought in; each of them owns its widgets and its state: the table
(``compare_table``), the details of a row (``compare_details``), the plot
(``compare_plot``), the match (``compare_matching``), the files the rows come
from (``compare_files``) and what is written of them (``compare_exports``)."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QHBoxLayout, QLabel, QMenu, QMessageBox, QPushButton, QSplitter, QToolButton, QVBoxLayout, QWidget,
)

from app.compare_dead_data import clean_entries, tell_what_was_cleaned
from app.compare_details import DetailsBox
from app.compare_dialogs import show_aging_trend, show_delta_of_two
from app.compare_exports import CompareExports
from app.compare_files import CompareFiles
from app.compare_matching import CompareMatching
from app.compare_plot import ComparePlot
from app.compare_table import CompareTable
from app.compare_words import legend_names, section_number
from i18n_setup import t
from lm19.app_config import AppConfig
from lm19.config import LampConfig, find_lamp
from lm19.constants import TOPOLOGY_TRIODE, TOPOLOGY_TRIODE_CONNECTED, UG1_CLUSTER_THR, UG2_CLUSTER_THR
from lm19.io_utils import lamp_key
from lm19.measurements import get_ug2_mode
from lm19.plot_look import ViewDefaults
from lm19.plotting.grids import RUN_MODE_KEY, RUN_SECTION_KEY
from lm19.quality import compute_aging_trend
from lm19.tube_matching import DEFAULT_GROUP_RULE, PAIR_ALGORITHM_OPTIMAL

# ── module local constants ──
_HANDLE_W = 3
# The table and the details beside it, initial widths; over the plot, initial
# heights.
_TOP_SIZES = [700, 260]
_SIZES = [200, 400]


class CompareTab(QWidget):
    """Compare tab for viewing and comparing multiple measurements."""

    # Emitted when user clicks "Show on main plot".
    # Carries (points, series_labels, series_colors, series_ug2_track,
    # series_meta) — series_meta is the record of every measurement shown, by
    # the series it became.
    show_on_main_plot = Signal(object, object, object, object, object)

    def __init__(self, parent: Optional[QWidget] = None, marker_lock_px: int = 15,
                 ug1_cluster_thr: float = UG1_CLUSTER_THR,
                 ug2_cluster_thr: float = UG2_CLUSTER_THR,
                 ia_dead_thr: float = 0.30,
                 match_algorithm: str = PAIR_ALGORITHM_OPTIMAL,
                 match_group_rule: str = DEFAULT_GROUP_RULE,
                 get_app_config: Optional[Callable[[], AppConfig]] = None,
                 get_lamps: Optional[Callable[[], List[LampConfig]]] = None,
                 get_view: Optional[Callable[[], ViewDefaults]] = None) -> None:
        """*get_lamps* - the tube types the program knows: a report of a
        measurement compares it with the nominal of ITS type; *get_view* - what
        the user chose in the "View" window: the pictures the
        documents written here draw themselves follow it."""
        super().__init__(parent)
        self._get_lamps = get_lamps or (lambda: [])
        self._ia_dead_thr = ia_dead_thr
        get_app_config, get_view = get_app_config or AppConfig, get_view or ViewDefaults
        self.rows = CompareTable(lambda: self.matching.spread_settings())
        self.table = self.rows.table
        self.details = DetailsBox()
        self.curves = ComparePlot(marker_lock_px, ug1_cluster_thr, ug2_cluster_thr)
        self.matching = CompareMatching(self.rows, self._lamp_of, get_app_config, get_view,
                                        match_algorithm, match_group_rule)
        self.files = CompareFiles(self.rows)
        self.exports = CompareExports(self, self.rows, self._lamp_of, get_app_config, get_view)
        self.rows.of_one_row = ('compare.ctx_Find_similar', self.matching.find_similar)
        self.rows.chosen.connect(self.details.show_entry)
        self.rows.rendered.connect(self._draw_what_is_ticked_now)
        self.rows.shown_changed.connect(self._draw)
        self.curves.asked_anew.connect(self._draw)
        self._lay_out()

    # ── what the window asks for ──

    def add_entry(self, entry: Dict) -> None:
        """Append a measurement entry and refresh the table."""
        self.rows.add(entry)

    def add_imported_entries(self, entries: List[Dict]) -> None:
        self.files.add_imported(entries)

    def show_measurements_of(self, tube_type: str,
                             files: Sequence[Path] = ()) -> None:
        """Read the measurements as the Reload button does and narrow the
        table to one tube type. The measurements of
        ``files`` are ticked, and so drawn, and the first of them is in
        sight; without any the table opens with none ticked."""
        self.rows.untick_all()
        self.files.reload()
        self.rows.show_the_type(tube_type)
        self.rows.tick_files(files)

    # ── the layout ──

    def _lay_out(self) -> None:
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.addLayout(self._build_toolbar())
        left_layout.addLayout(self.matching.row)
        left_layout.addLayout(self.rows.filters)
        left_layout.addWidget(self.table, 1)
        top = QSplitter(Qt.Orientation.Horizontal)
        top.addWidget(left)
        top.addWidget(self.details)
        top.setChildrenCollapsible(True)
        top.setHandleWidth(_HANDLE_W)
        top.setStretchFactor(0, 1)
        top.setStretchFactor(1, 0)
        top.setSizes(_TOP_SIZES)
        top.setCollapsible(0, False)

        bottom = QWidget()
        bottom_layout = QHBoxLayout(bottom)
        bottom_layout.addWidget(self.matching.summary)
        bottom_layout.addWidget(self.curves.plot, 1)
        bottom_layout.addWidget(self.curves.levels)
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(top)
        splitter.addWidget(bottom)
        splitter.setChildrenCollapsible(True)
        splitter.setHandleWidth(_HANDLE_W)
        splitter.setSizes(_SIZES)
        QVBoxLayout(self).addWidget(splitter)
        # Parts that are no widgets go with the tab - and after its widgets,
        # which speak to them to the last: a list that is taken down says that
        # nothing is chosen in it.
        for part in (self.rows, self.curves, self.matching):
            part.setParent(self)

    def _build_toolbar(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.addWidget(self.files.reload_btn)
        for key, tip, do in (
                ('compare.Load_external', 'tip.Compare_load_ext', self.files.load_a_file),
                ('compare.Load_folder', 'tip.Compare_load_folder', self.files.load_a_folder),
                ('compare.Show_on_main_plot', 'tip.Compare_show_main', self._show_selected_on_main_plot),
                ('compare.Save_selected', 'tip.Compare_save', self.files.save_the_ticked),
                ('compare.Remove_selected', 'tip.Compare_remove', self.rows.remove_selected),
                ('dead_data.Clean_btn', 'tip.Compare_clean_dead', self._clean_dead_data),
                ('compare.Show_matching', 'tip.Compare_matching', self._show_matching),
                ('compare.Aging_trend', 'tip.Compare_aging', self._show_aging_trend)):
            button = QPushButton(t(key))
            button.setToolTip(t(tip))
            button.clicked.connect(lambda _on=False, do=do: do())
            row.addWidget(button)
        export_btn = QToolButton()
        export_btn.setText(t('compare.Export'))
        export_btn.setToolTip(t('tip.Compare_export'))
        export_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(export_btn)
        for key, write in (('csv.Export_CSV', self.exports.csv), ('utd.Export_utd', self.exports.utd),
                           ('msg.Spice_export', self.exports.spice), ('msg.Export_PDF', self.exports.pdf)):
            menu.addAction(t(key), write)
        export_btn.setMenu(menu)
        row.addWidget(export_btn)
        row.addStretch(1)
        row.addWidget(QLabel(t('plot.Line')))
        row.addWidget(self.curves.line_width)
        return row

    # ── the plot ──

    def _draw(self) -> None:
        self.curves.draw(self.rows.shown())

    def _draw_what_is_ticked_now(self) -> None:
        """The plot shows the measurements ticked in the table, whatever took
        a row out of it or put another in its place: the curves of a lamp
        taken away stood on, and went into the report of the one left."""
        ticked = {id(entry) for entry in self.rows.ticked() if entry.get("points")}
        if ticked != set(map(id, self.curves.drawn)):
            self._draw()

    def _show_selected_on_main_plot(self) -> None:
        """Hand the measurements selected to the main plots, a series each."""
        selected = self.rows.rows_selected()
        if not selected:
            QMessageBox.warning(self, t('msg.Plot'), t('msg.Select_row_for_plot'))
            return
        points: List[Dict] = []
        labels: Dict[int, str] = {}
        colors: Dict[int, str] = {}
        tracks: Dict[int, bool] = {}
        metas: Dict[int, Dict] = {}
        for series, shown in enumerate(self.rows.colored(selected), start=1):     # 0 is reserved for current scan
            entry, mode, section = shown.entry, get_ug2_mode(shown.entry), section_number(shown.entry)
            labels[series] = (entry.get("name") or entry.get("lamp_id")
                              or t("compare.Entry_fallback", index=shown.row + 1))
            colors[series] = shown.color
            tracks[series] = mode in (TOPOLOGY_TRIODE, TOPOLOGY_TRIODE_CONNECTED)
            if entry.get("data") and isinstance(entry["data"], dict):
                metas[series] = entry["data"]
            whose = {
                "series_id": series,
                "lamp_type": entry.get("lamp_type", ""),
                "lamp_id": entry.get("lamp_id", ""),
                # the record of the run goes with the points
                RUN_MODE_KEY: mode,
                **({} if section is None else {RUN_SECTION_KEY: section}),
            }
            points += [{**point, **whose} for point in entry["points"]]
        if not points:
            QMessageBox.warning(self, t('msg.Plot'), t('msg.No_points_in_selection'))
            return
        self.show_on_main_plot.emit(points, labels, colors, tracks, metas)

    # ── what is done with the measurements ticked ──

    def _lamp_of(self, entry: Dict) -> Optional[LampConfig]:
        """The configuration of the tube type of an entry; None for a
        type the program does not know."""
        return find_lamp(self._get_lamps() or [], str(entry.get("lamp_type", "")))

    def _clean_dead_data(self) -> None:
        """Detect and remove dead points from checked measurements, overwriting files."""
        ticked = self.rows.ticked()
        if not ticked:
            QMessageBox.information(self, t('dead_data.Clean_btn'), t('dead_data.Nothing_checked'))
            return
        cleaned = clean_entries(self, ticked, self._ia_dead_thr)
        if cleaned.removed:
            self.rows.render()
            self._draw()
        tell_what_was_cleaned(self, cleaned)

    def _show_matching(self) -> None:
        """Show matching delta dialog for exactly 2 checked measurements."""
        ticked = self.rows.ticked()
        if len(ticked) != 2:
            QMessageBox.warning(self, t('plot.Matching_delta'), t('msg.Select_two_for_matching'))
            return
        # (weighed for the class the match row is set to, as the match beside it)
        show_delta_of_two(self, *ticked, names=legend_names(ticked), amp_class=self.matching.amp_class(),
                          class_name=self.matching.amp_class_combo.currentText(),
                          line_width=self.curves.line_width.value())

    def _show_aging_trend(self) -> None:
        """Show aging trend for checked measurements of the same lamp."""
        ticked = self.rows.ticked()
        lamps = {(entry.get("lamp_type", ""), lamp_key(entry.get("lamp_id", ""))) for entry in ticked}
        if len(ticked) < 2 or len(lamps) > 1:
            QMessageBox.warning(self, t('compare.Aging_trend'), t('msg.Same_lamp_for_aging'))
            return
        trend = compute_aging_trend(
            [{**(entry.get("data") or {}), "points": entry.get("points", []), "section": section_number(entry)}
             for entry in ticked],
            self._lamp_of(ticked[0]), list(map(get_ug2_mode, ticked)))
        show_aging_trend(self, f"{ticked[0].get('lamp_type', '')} / {ticked[-1].get('lamp_id', '')}", trend)
