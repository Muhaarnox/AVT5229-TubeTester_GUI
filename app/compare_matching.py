"""The measurements of the Compare tab matched by their curves: the row of
settings, the match, what it says of the rows and in its summary, and what is
copied and written out of it."""

from __future__ import annotations

import logging
from html import escape
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Tuple

from PySide6.QtCore import QObject, Qt
from PySide6.QtWidgets import (
    QApplication, QComboBox, QFileDialog, QHBoxLayout, QLabel, QMenu, QMessageBox, QProgressBar, QProgressDialog,
    QPushButton, QTextEdit, QToolButton, QVBoxLayout, QWidget,
)

from app.compare_table import CompareTable, MatchMarks, RowMark
from app.compare_words import section_text
from app.export_manager import EXPORT_ERRORS, failure_text, save_table_csv
from app.health_columns import MODE_SHORT_KEYS, short_mode_word
from app.health_history import FILTER_ALL
from app.match_controls import GroupingBox, GroupSizeBox
from app.match_panel import (
    BEST_MARK, MATCH_SOURCE_ALL, MATCH_SOURCE_SELECTED, MATCH_SOURCE_VISIBLE, SECTION_ITEMS, section_deltas_text,
)
from app.match_words import (
    BETWEEN_NOTES, curve_left_reason, delta_words, group_name, groups_of_tubes, names_by_reason,
)
from app.report_sections import SECTION_CERT_CONDITIONS, SECTION_CERT_METRICS, SECTION_CERT_PLOT
from app.ui_theme import DELTA_QUALITY_HEX_MAP, HEALTH_MATCH_INACTIVE_FG, apply_tight
from app.widget_factory import make_double_spinbox, make_int_spinbox
from i18n_setup import t
from lm19.io_utils import lamp_key
from lm19.label_formats import CROSS_SIGN, PARTS_SEPARATOR, WARNING_MARK, warned, when_text
from lm19.measurements import get_ug2_mode
from lm19.quality import AMP_CLASS_A, AMP_CLASS_AB, AMP_CLASS_B
from lm19.tube_matching import (
    DEFAULT_SECTION_MODE,
    DOUBT_TOLD_PCT,
    FAR_SHORTER_TIMES,
    MATCH_MODE_GROUPS,
    MATCH_MODE_SIMILAR,
    PAIR_ALGORITHM_OPTIMAL,
    QUALITY_POOR,
    CurveMatchResult,
    MatchCancelled,
    MatchGroup,
    can_be_matched,
    curves_without_the_gone,
    delta_quality,
    entries_of_group,
    entry_section,
    has_curves,
    left_with_reasons,
    match_curves,
    measurements_of_entry,
    one_per_lamp,
    tubes_by_sections,
)

if TYPE_CHECKING:
    from lm19.app_config import AppConfig
    from lm19.config import LampConfig
    from lm19.plot_look import ViewDefaults

log = logging.getLogger(__name__)

# ── module local constants ──
# The least width of the summary.
MATCH_SUMMARY_W = 220
_AMP_CLASSES = ((AMP_CLASS_A, 'compare.match_Class_A'), (AMP_CLASS_AB, 'compare.match_Class_AB'),
                (AMP_CLASS_B, 'compare.match_Class_B'))


def _measurements_in(entry: Dict) -> List[Dict]:
    """What stands for an entry of a match in the
    table: the entry and — of a tube matched by both sections or by
    their mean — the measurements it was put together from, each a
    row of the table."""
    return [entry] + [member for member in measurements_of_entry(entry) if member is not entry]


class CompareMatching(QObject):
    """One match at a time, of the measurements of the table. It holds no
    longer than they do."""

    def __init__(self, rows: CompareTable, lamp_of: Callable[[Dict], Optional[LampConfig]],
                 get_app_config: Callable[[], AppConfig], get_view: Callable[[], ViewDefaults],
                 algorithm: str, group_rule: str) -> None:
        """*lamp_of* - the card of the tube of a measurement; *get_view* - what
        the plot of a certificate follows; *algorithm*, *group_rule* - what the
        lists begin with."""
        super().__init__()
        self._rows = rows
        self._lamp_of = lamp_of
        self._get_app_config = get_app_config
        self._get_view = get_view
        self.result: Optional[CurveMatchResult] = None
        # what took part in it, by the indexes of the result
        self.entries: List[Dict] = []
        # ... and the points of each measurement as it was matched: one
        # whose points were changed since is not the one of the match.
        self._made_of: Dict[int, Optional[List[Dict]]] = {}
        # Older measurements of lamps the last match took by their
        # latest one: how many were left out of it — and how many because
        # they have no curves; and the later ones too short to stand for their
        # lamp, after the one that does.
        self.left_out = 0
        self.without_curves = 0
        self.too_short: List[Tuple[Dict, List[Dict]]] = []
        # Re-entrancy guard: the progress dialog calls ``processEvents`` so
        # any other queued event (Match button re-click, Clear, dropdown
        # change) can fire mid-loop. Modality protects us only once the
        # dialog is visible. The flag closes that window: a second match
        # returns immediately while the first is still in progress.
        self._is_running = False
        self.row = self._build_the_row()
        self.summary = self._build_the_summary()
        # Apply saved algorithm preset; one the
        # list does not offer keeps the default of Compare, not whatever
        # stands first in the list.
        index = self.algorithm_combo.findData(algorithm)
        if index < 0:
            log.warning("Compare: matching algorithm %r is not one of the "
                        "list, %r is used", algorithm, PAIR_ALGORITHM_OPTIMAL)
            index = self.algorithm_combo.findData(PAIR_ALGORITHM_OPTIMAL)
        self.algorithm_combo.setCurrentIndex(index)
        self.grouping.set_rule(group_rule)
        rows.filled.connect(self._keep_to_the_rows)
        # the section spreads of the table are distances of the same
        # kind: they follow the class and the number of shared points
        self.amp_class_combo.currentIndexChanged.connect(rows.refresh_the_spreads)
        self.min_overlap_spin.valueChanged.connect(rows.refresh_the_spreads)

    # ── its settings ──

    def _build_the_row(self) -> QHBoxLayout:
        self.mode_combo = QComboBox()
        self.mode_combo.addItem(t('health.All'), FILTER_ALL)
        for mode in MODE_SHORT_KEYS:
            self.mode_combo.addItem(short_mode_word(mode), mode)
        self.mode_combo.setToolTip(t('tip.Health_match_tube_mode'))
        self.amp_class_combo = QComboBox()
        for code, key in _AMP_CLASSES:
            self.amp_class_combo.addItem(t(key), code)
        self.amp_class_combo.setCurrentIndex(self.amp_class_combo.findData(AMP_CLASS_AB))
        self.amp_class_combo.setToolTip(t('tip.Compare_match_amp_class'))
        # which sections of a double tube stand for it: the same modes,
        # words and explanation as in the Health match
        self.sections_combo = QComboBox()
        for code, key in SECTION_ITEMS:
            self.sections_combo.addItem(t(key), code)
        self.sections_combo.setToolTip(t('tip.Match_sections'))
        self.group_size_combo = GroupSizeBox()
        self.group_size_combo.setFixedWidth(50)
        # what the list offers follows the size of a group
        self.grouping = GroupingBox(self.group_size_combo)
        self.algorithm_combo = self.grouping.algorithm_combo
        self.max_delta_spin = make_double_spinbox(
            min_val=0.0, max_val=100.0, value=30.0,
            decimals=1, step=0.5, fixed_width=60,
            tooltip_key='tip.Health_match_max_delta',
        )
        self.min_overlap_spin = make_int_spinbox(
            min_val=3, max_val=100, value=10,
            fixed_width=55, tooltip_key='tip.Compare_match_min_pts',
        )
        run_btn = QToolButton()
        run_btn.setText(t('compare.Match_groups'))
        run_btn.setToolTip(t('tip.Compare_match_groups'))
        run_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(run_btn)
        menu.addAction(t('compare.Match_all'), lambda: self.run(MATCH_SOURCE_ALL))
        menu.addAction(t('compare.Match_visible'), lambda: self.run(MATCH_SOURCE_VISIBLE))
        menu.addAction(t('compare.Match_selected'), lambda: self.run(MATCH_SOURCE_SELECTED))
        run_btn.setMenu(menu)
        self.clear_btn = QPushButton(t('compare.Match_clear'))
        self.clear_btn.setToolTip(t('tip.Compare_match_clear'))
        self.clear_btn.setEnabled(False)
        self.clear_btn.clicked.connect(self.clear)
        row = QHBoxLayout()
        for key, field in (
                ('health.match_Tube_mode', self.mode_combo),
                ('compare.match_Amp_class', self.amp_class_combo),
                ('common.match_Sections', self.sections_combo),
                ('health.match_Group_size', self.group_size_combo),
                ('health.match_Algorithm', self.grouping),
                ('health.match_Max_delta', self.max_delta_spin),
                ('compare.match_Min_pts', self.min_overlap_spin)):
            row.addWidget(QLabel(t(key)))
            row.addWidget(field)
        row.addWidget(run_btn)
        row.addWidget(self.clear_btn)
        row.addStretch(1)
        return row

    def _build_the_summary(self) -> QWidget:
        """(Hidden until there is a match.)"""
        summary = QWidget()
        layout = QVBoxLayout(summary)
        apply_tight(layout)
        self.summary_text = QTextEdit()
        self.summary_text.setReadOnly(True)
        self.summary_text.setLineWrapMode(QTextEdit.LineWrapMode.WidgetWidth)
        layout.addWidget(self.summary_text, 1)
        self.copy_btn = QPushButton(t('compare.match_Copy_groups'))
        self.copy_btn.setToolTip(t('tip.Compare_match_copy'))
        self.copy_btn.clicked.connect(self._copy)
        self.export_btn = QPushButton(t('compare.match_Export_CSV'))
        self.export_btn.setToolTip(t('tip.Compare_match_export'))
        self.export_btn.clicked.connect(self._export_csv)
        self.certificate_btn = QPushButton(t('report.Cert_btn'))
        self.certificate_btn.setToolTip(t('report.Tip_cert_btn'))
        self.certificate_btn.clicked.connect(self._export_certificate)
        buttons = QHBoxLayout()
        for button in (self.copy_btn, self.export_btn, self.certificate_btn):
            buttons.addWidget(button)
        layout.addLayout(buttons)
        # as wide as its three buttons: in some languages their words are longer
        margins = layout.contentsMargins()
        summary.setFixedWidth(max(
            MATCH_SUMMARY_W, buttons.sizeHint().width() + margins.left() + margins.right()))
        summary.setVisible(False)
        return summary

    def amp_class(self) -> str:
        """The amplifier class the curves are weighted for."""
        return self.amp_class_combo.currentData() or AMP_CLASS_AB

    def spread_settings(self) -> Tuple[str, int]:
        """What the spreads of the sections of a tube are counted by."""
        return self.amp_class(), self.min_overlap_spin.value()

    # ── the match ──

    def run(self, source: str = MATCH_SOURCE_ALL) -> None:
        """Match all the measurements, those in sight or those selected into
        groups."""
        if self._is_running:
            return
        measured = {MATCH_SOURCE_SELECTED: self._rows.entries_selected,
                    MATCH_SOURCE_VISIBLE: self._rows.entries_in_sight}.get(source, lambda: list(self._rows.entries))()
        mode = self.mode_combo.currentData()
        if mode and mode != FILTER_ALL:
            measured = [entry for entry in measured if get_ug2_mode(entry) == mode]
        self._match(measured, mode=MATCH_MODE_GROUPS,
                    group_size=self.group_size_combo.size_set(),
                    algorithm=self.algorithm_combo.currentData() or PAIR_ALGORITHM_OPTIMAL,
                    rule=self.grouping.rule())

    def find_similar(self, row: int) -> None:
        """Rank the measurements of the same mode against that of a row."""
        anchor = self._rows.entries[row]
        if not has_curves(anchor):
            self._say(t('compare.ctx_Find_similar'), t('compare.match_Anchor_no_curves'))
            return
        mode = get_ug2_mode(anchor)
        index = self.mode_combo.findData(mode)
        if index >= 0:
            self.mode_combo.setCurrentIndex(index)
        self._match([entry for entry in self._rows.entries if get_ug2_mode(entry) == mode],
                    anchor, mode=MATCH_MODE_SIMILAR)

    def _match(self, measured: Sequence[Dict], anchor: Optional[Dict] = None, **how: Any) -> None:
        """A lamp is matched by one measurement, not by each of
        the measurements it has — the *anchor* by the one that was clicked —
        and a double tube by the sections the list names."""
        entries, left_out, too_short = one_per_lamp(
            measured, keep=anchor, min_overlap=self.min_overlap_spin.value())
        entries, _other_section = tubes_by_sections(
            entries, self.sections_combo.currentData() or DEFAULT_SECTION_MODE)
        if anchor is not None:
            at = next((index for index, entry in enumerate(entries)
                       if any(member is anchor for member in _measurements_in(entry))), None)
            if at is None:
                # the clicked measurement is of the section the match is not
                # set to: said, not answered about another measurement
                self._say(t('compare.ctx_Find_similar'), t('health.match_Anchor_other_section'))
                return
            how["anchor_idx"] = at
        if len(entries) < 2:
            # A match made before is of other rows than those asked about now,
            # and goes.
            if self.result is not None:
                self.clear()
            self._say(t('compare.Match_groups'),
                      t('compare.match_No_data', count=len(measured), lamps=len(entries)))
            return
        labels = [f"{entry.get('lamp_type', '')} {entry.get('lamp_id', '')}".strip() for entry in entries]
        result = self._match_with_progress(
            entries, labels, max_delta=self.max_delta_spin.value(),
            min_overlap=self.min_overlap_spin.value(), amp_class=self.amp_class(), **how)
        if result is not None:
            self.show(result, entries, left_out=left_out, too_short=too_short)

    def _say(self, title: str, text: str) -> None:
        QMessageBox.information(self._rows.table, title, text)

    def _match_with_progress(self, entries: List[Dict], labels: List[str],
                             **how: Any) -> Optional[CurveMatchResult]:
        """Run :func:`match_curves` behind a modal QProgressDialog; ``None`` if
        the user cancelled.

        QProgressDialog avoids a worker thread: ``setValue`` internally
        calls ``processEvents`` so the dialog repaints and Cancel
        responds while the heavy loop runs on the main thread. The
        window-modal dialog blocks Match/Clear/dropdown for the whole
        run; ``_is_running`` is defensive backup for the brief
        pre-show window.
        """
        dialog = QProgressDialog(
            t('compare.match_Progress'), t('compare.match_Cancel'),
            0, max(1, len(entries)), self._rows.table,
        )
        dialog.setWindowTitle(t('compare.Match_groups'))
        dialog.setWindowModality(Qt.WindowModality.WindowModal)
        dialog.setMinimumDuration(0)
        # ``%v / %m  %p%`` = value, max, percent (Qt placeholders).
        bar = dialog.findChild(QProgressBar)
        if bar is not None:
            bar.setFormat("%v / %m  %p%")
        dialog.setValue(0)
        dialog.show()

        def goes_on(done: int, total: int) -> bool:
            dialog.setMaximum(total)
            dialog.setValue(done)
            return not dialog.wasCanceled()

        self._is_running = True
        try:
            return match_curves(entries, labels, progress=goes_on, **how)
        except MatchCancelled:
            return None
        finally:
            dialog.close()
            self._is_running = False

    def show(self, result: CurveMatchResult, entries: List[Dict], *, left_out: Sequence[Dict],
             too_short: Sequence[Tuple[Dict, List[Dict]]] = ()) -> None:
        """Put a match on the rows, into the summary and into the group
        filter. ``left_out`` — the measurements others stand for, ``too_short``
        — those of them that are later than the one standing (``one_per_lamp``)."""
        self.result, self.entries = result, entries
        self.without_curves = sum(1 for entry in left_out if not can_be_matched(entry, result.min_overlap))
        self.too_short = list(too_short)
        self.left_out = len(left_out) - self.without_curves - sum(len(later) for _taken, later in self.too_short)
        self._made_of = {id(member): member.get("points")
                         for entry in entries for member in measurements_of_entry(entry)}
        self.clear_btn.setEnabled(True)
        self._rows.show_the_match(self._marks())
        self.update_the_summary()
        self.summary.setVisible(True)

    def clear(self) -> None:
        """Clear matching results and restore normal table view."""
        # Don't race with a Match in progress: it would re-render the
        # table after we've reset state. User should cancel via the
        # progress dialog if they want to abort.
        if not self._is_running:
            self._forget()
            self._rows.render()

    def _forget(self) -> None:
        """Back to no match: its marks, its summary and its groups in the
        filter. The rows keep their colours until the table is drawn anew."""
        self.result, self.entries, self._made_of = None, [], {}
        self.left_out, self.without_curves, self.too_short = 0, 0, []
        self.clear_btn.setEnabled(False)
        self.summary.setVisible(False)
        self._rows.take_the_match(None)

    def _keep_to_the_rows(self) -> None:
        """A match holds no longer than the measurements it was made of. A
        group that lost one is no group, and with nothing left there is no
        match: its summary, its filter and its certificate would go on
        speaking of lamps the table does not hold. Reload reads every
        measurement anew, and cleaning takes points out of one — those are
        other measurements than the matched ones too."""
        if self.result is None:
            return
        rows = set(map(id, self._rows.entries))

        def as_matched(member: Dict) -> bool:
            points = member.get("points")
            return id(member) in rows and self._made_of.get(id(member), points) is points

        def there(index: int) -> bool:
            return all(map(as_matched, measurements_of_entry(self.entries[index])))

        left = curves_without_the_gone(self.result, there, self._name_of)
        if left is self.result:
            return
        if left is None:
            self._forget()
            return
        self.result = left
        self._rows.take_the_match(self._marks(), keep_the_group=True)
        self.update_the_summary()

    # ── what it says ──

    def _name_of(self, index: int, with_type: bool = False) -> str:
        """What a match calls an entry of it: by its lamp and, where the match
        holds another entry of a lamp called so, by what tells them apart -
        the type, the connection. Without that a lamp in a pair stood among
        those left over."""
        entry = self.entries[index]
        tube_type, lamp_id = str(entry.get("lamp_type", "")), str(entry.get("lamp_id", "?"))
        called_so = [other for other in self.entries
                     if lamp_key(other.get("lamp_id", "?")) == lamp_key(lamp_id)]
        told = []
        if not with_type and len({str(other.get("lamp_type", "")) for other in called_so}) > 1:
            told.append(tube_type)
        if len(set(map(get_ug2_mode, called_so))) > 1:
            told.append(short_mode_word(get_ug2_mode(entry)))
        name = f"{tube_type} {lamp_id}".strip() if with_type else lamp_id
        return f"{name} ({', '.join(told)})" if told else name

    def _indexes_in(self, group: MatchGroup) -> List[int]:
        return [index for index in entries_of_group(group) if index < len(self.entries)]

    def _names_in(self, group: MatchGroup, with_type: bool = False) -> List[str]:
        return [self._name_of(index, with_type) for index in self._indexes_in(group)]

    def _is_ranking(self) -> bool:
        return self.result.mode == MATCH_MODE_SIMILAR

    def _basis_of(self, group: MatchGroup) -> Tuple[int, bool, float]:
        """What the distance of a group of the match rests on: the fewest
        points two of its tubes were compared over, whether those are few,
        and how much the distance may be off for being read between curves —
        of a ranked tube, its comparison with the one it was ranked against."""
        members = entries_of_group(group)
        if self._is_ranking() and self.result.anchor_idx is not None:
            members = [self.result.anchor_idx] + members
        pairs = [info for at, one in enumerate(members)
                 for other in members[at + 1:]
                 for info in (self.result.pair_info.get((one, other)),)
                 if info is not None]
        if not pairs:
            return 0, False, 0.0
        return (min(info.n_points for info in pairs),
                any(info.low_overlap for info in pairs),
                max(info.doubt for info in pairs))

    def _left_over(self) -> List[Tuple[int, str]]:
        """The entries of the match in no group, each with why in words."""
        near_of = dict(zip(self.result.unmatched, (near for _why, near in self.result.why_left)))
        left: List[Tuple[int, str]] = []
        for index, why in left_with_reasons(self.result):
            if index < len(self.entries):
                near = near_of.get(index)
                left.append((index, curve_left_reason(
                    self.result, index, why, near, self._name_of(near) if near is not None else "")))
        return left

    def _marks(self) -> MatchMarks:
        """What it says of the rows of the table."""
        marks: Dict[int, RowMark] = {}

        def put(index: int, mark: RowMark) -> None:
            for member in _measurements_in(self.entries[index]):
                marks[id(member)] = mark

        for group in self.result.groups:
            points, is_few, doubt = self._basis_of(group)
            for index in self._indexes_in(group):
                put(index, RowMark(group.number, group.delta, doubt, points, is_few))
        anchor = self.result.anchor_idx
        if anchor is not None and anchor < len(self.entries):
            put(anchor, RowMark(0))
        for index, why in self._left_over():
            put(index, RowMark(None, why=why))
        return MatchMarks(
            rows=marks,
            group_names=[(f"{group_name(self.result, group.number)} ({', '.join(self._names_in(group))})", group.number)
                         for group in self.result.groups],
            is_ranking=self._is_ranking(), amp_class=self.result.amp_class)

    def _what_was_matched(self) -> str:
        """The first words of the summary and of the copied text: how many
        groups of how many tubes, or what the others were ranked against."""
        result = self.result
        if self._is_ranking() and result.anchor_idx is not None:
            return t("compare.match_Similar_to", count=len(result.groups), anchor=self._name_of(result.anchor_idx))
        return f"{t('compare.match_Summary')}: {len(result.groups)} {CROSS_SIGN} {result.group_size}"

    def update_the_summary(self) -> None:
        """What was matched and for which
        class, the groups, and the tubes in none — each with why."""
        result = self.result
        self.certificate_btn.setEnabled(bool(groups_of_tubes(result)))
        parts = self._summary_head()
        for group in result.groups:
            parts.append(self._summary_of(group))
        most_doubt = max((self._basis_of(group)[2] for group in result.groups), default=0.0)
        if most_doubt >= DOUBT_TOLD_PCT:
            parts.append(warned(escape(t("compare.match_Doubt", pct=f"{most_doubt:.1f}"))))
        if result.unmatched:
            parts.append(f'<span style="color:{HEALTH_MATCH_INACTIVE_FG.name()}">— '
                         f"{t('compare.match_Unmatched_label')}:</span>")
            parts += [f"&nbsp;&nbsp;{escape(line)}" for line in names_by_reason(
                (self._name_of(index), why) for index, why in self._left_over())]
        self.summary_text.setHtml("<br/>".join(parts))

    def _summary_head(self) -> List[str]:
        result = self.result
        class_name = self.amp_class_combo.itemText(self.amp_class_combo.findData(result.amp_class))
        header = [f"<b>{escape(self._what_was_matched())}</b>",
                  escape(f"{t('compare.match_Amp_class')} {class_name}")]
        if result.unmatched:
            header.append(f"{t('compare.match_Unmatched_label')}: {len(result.unmatched)}")
        parts = [", ".join(header)]
        types = {str(entry.get("lamp_type", "")) for entry in self.entries if not entry.get("type_unknown")}
        if len(types) > 1:
            parts.append(t("compare.match_Types_apart", count=len(types)))
        if self.left_out:
            parts.append(t("compare.match_Older_left_out", count=self.left_out))
        if self.without_curves:
            parts.append(t("compare.match_Without_curves", count=self.without_curves))
        return parts + self._fuller_ones_taken()

    def _fuller_ones_taken(self) -> List[str]:
        """Of the lamps of the match, those that stand by an earlier scan than
        their latest: a line for each."""
        lines: List[str] = []
        for taken, later in self.too_short:
            index = next((at for at, entry in enumerate(self.entries)
                          if any(member is taken for member in _measurements_in(entry))), None)
            if index is None:
                continue        # (of the section the match did not take)
            section = f"{PARTS_SEPARATOR}{section_text(taken)}" if self._names_a_section(index) else ""
            lines.append(warned(escape(t(
                "compare.match_Fuller_taken", lamp=self._name_of(index) + section,
                when=when_text(str(taken.get("timestamp", ""))), points=len(taken["points"]),
                times=FAR_SHORTER_TIMES, count=len(later),
                latest=when_text(str(later[-1].get("timestamp", ""))), short=len(later[-1]["points"])))))
        return lines

    def _names_a_section(self, index: int) -> bool:
        """The entry of a match stands for a tube of two sections."""
        return len(measurements_of_entry(self.entries[index])) > 1

    def _summary_of(self, group: MatchGroup) -> str:
        points, is_few, doubt = self._basis_of(group)
        best = f" {BEST_MARK}" if group.number == 1 else ""
        doubted = f" {WARNING_MARK}" if is_few or doubt >= DOUBT_TOLD_PCT else ""
        color = DELTA_QUALITY_HEX_MAP.get(delta_quality(group.delta, amp_class=self.result.amp_class),
                                          DELTA_QUALITY_HEX_MAP[QUALITY_POOR])
        # tubes compared section by section: the delta is that of
        # the worse section, and both are said
        by_section = section_deltas_text(group.section_deltas)
        return (f'<span style="color:{color}">'
                f"<b>{group_name(self.result, group.number)}{best}</b> {delta_words(group.delta, doubt)} "
                f"({points}{t('compare.match_Points_suffix')}){doubted}"
                + (PARTS_SEPARATOR + by_section if by_section else "")
                + "</span><br/>"
                f"&nbsp;&nbsp;{escape(' + '.join(self._names_in(group)))}")

    # ── what goes out of it ──

    def _copy(self) -> None:
        """Copy curve match groups to clipboard."""
        if not self.result:
            return
        # of a ranking, whom the others stand against
        lines = [self._what_was_matched()] if self._is_ranking() else []
        for group in self.result.groups:
            by_section = section_deltas_text(group.section_deltas)
            lines.append(
                f"{group_name(self.result, group.number)}: {' + '.join(self._names_in(group, with_type=True))} "
                f"{delta_words(group.delta, self._basis_of(group)[2])}"
                + (f" ({by_section})" if by_section else ""))
        if self.result.unmatched:
            left = [(self._name_of(index, with_type=True), why) for index, why in self._left_over()]
            lines.append(f"{t('compare.match_Unmatched_label')}: {', '.join(name for name, _why in left)}")
            lines.extend(f"  {line}" for line in names_by_reason((name, why) for name, why in left if why))
        QApplication.clipboard().setText("\n".join(lines))

    def _export_csv(self) -> None:
        """Export curve match groups to CSV."""
        if not self.result:
            return
        rows = [[t('compare.match_Group_prefix'), t('compare.col_Lamp_Type'), t('health.col_Lamp_ID'),
                 t('health.col_Name'), "Δ (%)", t('report.Cert_th_points'), t('health.col_An'),
                 t('health.col_Note')]]

        def add(index: int, group: str, delta: str, points: str, note: str) -> None:
            # a row per measurement: a tube matched by both sections or by
            # their mean is two of them
            rows.extend([group, entry.get("lamp_type", ""), entry.get("lamp_id", ""), entry.get("name", ""),
                         delta, points, section_text(entry), note]
                        for entry in measurements_of_entry(self.entries[index]))

        if self._is_ranking() and self.result.anchor_idx is not None:
            add(self.result.anchor_idx, BEST_MARK, "", "", t('common.match_Ranked_against'))
        for group in self.result.groups:
            points, is_few, doubt = self._basis_of(group)
            told = [t('compare.match_Low_overlap')] if is_few else []
            if doubt >= DOUBT_TOLD_PCT:
                told.append(t('compare.match_Doubt', pct=f"{doubt:.1f}"))
            for index in self._indexes_in(group):
                add(index, str(group.number), f"{group.delta:.1f}", str(points), BETWEEN_NOTES.join(told))
        for index, why in self._left_over():
            add(index, "", "", "", why)
        save_table_csv(self._rows.table, t('compare.match_Export_CSV'), "", rows, words=[t(name) for name in (
            'compare.col_Lamp_Type', 'health.col_Lamp_ID', 'health.col_Name', 'health.col_Note')])

    def _export_certificate(self) -> None:
        """Matched pair/quad PDF certificate for a curve-match group."""
        from app.compare_report import compared_measurement, overlay_members
        from app.export_manager import render_group_overlay_pixmap
        from app.match_certificate import (
            build_compare_cert_fragments,
            generate_certificate_pdf,
            pick_match_group,
        )
        from app.report_sections import CERT_SECTIONS
        from app.report_options_dialog import ask_report_options
        from i18n_setup import translator_for

        parent, result, title = self._rows.table, self.result, t("report.Cert_btn")
        # (one pair in two connections makes two groups of the same lamps)
        group = pick_match_group(parent, result, lambda one: self._names_in(one, with_type=True))
        if group is None:
            return
        available = {SECTION_CERT_CONDITIONS: "", SECTION_CERT_METRICS: "",
                     SECTION_CERT_PLOT: ""}
        opts = ask_report_options(parent, available, self._get_app_config(),
                                  specs=CERT_SECTIONS, session_key="cert")
        if opts is None:
            return
        path, _ = QFileDialog.getSaveFileName(parent, title, "", t("msg.PDF_filter"))
        if not path:
            return
        tr = translator_for(opts.language)
        indexes = [index for index in ((record.entry or {}).get("_index") for record in group.records)
                   if index is not None and index < len(self.entries)]
        first = self.entries[indexes[0]] if indexes else {}
        # the plot shows ONLY the group's lamps — a compare-plot
        # screenshot would leak every other checked lamp into the
        # document — each under its lamp ID, at one screen voltage
        # — and a tube matched by both sections, or by their mean, by
        # the curves of each of its sections
        chosen = [member for index in indexes
                  for member in measurements_of_entry(self.entries[index])]
        whole = len(chosen) > len(indexes)
        members = overlay_members(
            [compared_measurement(entry, self._lamp_of(entry), get_ug2_mode(entry)) for entry in chosen],
            tr, labels=[
                str(entry.get("lamp_id", ""))
                + (f"{PARTS_SEPARATOR}{entry_section(entry)}" if whole else "")
                for entry in chosen])
        try:
            generate_certificate_pdf(
                path,
                fragments=build_compare_cert_fragments(
                    group, tube_type=str(first.get("lamp_type", "") or "?"), entries=self.entries,
                    pair_info=result.pair_info, amp_class=result.amp_class,
                    sections=opts.sections, tr=tr,
                    lamp_of=self._lamp_of, mode_of=get_ug2_mode),
                image=(render_group_overlay_pixmap(
                           members, view=self._get_view())
                       if SECTION_CERT_PLOT in opts.sections and members
                       else None),
                image_caption=tr("report.Cert_caption"),
                tr=tr)
            QMessageBox.information(parent, title, t("msg.PDF_saved", path=path))
        except EXPORT_ERRORS as exc:
            log.exception("Certificate export failed")
            QMessageBox.critical(parent, title, t("msg.PDF_error", error=failure_text(exc)))
