"""Match panel widget for Tube Health tab — settings & summary for tube matching."""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QCheckBox,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from app.match_controls import GroupingBox, GroupSizeBox
from app.health_columns import short_mode_word
from app.match_words import delta_words, group_name, groups_of_tubes, hold_lines, left_lines, record_notes
from app.widget_factory import make_double_spinbox

from app.ui_theme import (
    apply_tight, apply_no_margin,
    HEALTH_MATCH_MAX_DELTA_LIMIT,
    DELTA_QUALITY_HEX_MAP,
)
from app.stage_text import LIST_SEPARATOR_KEY
from i18n_setup import t
from lm19.app_config import AppConfig
from lm19.constants import TOPOLOGY_PENTODE
from lm19.tube_matching import (
    DEFAULT_WEIGHTS_PENTODE, MatchResult,
    default_weights_for_mode, delta_quality,
    MATCHING_PROTOCOL_STRICT, MATCHING_PROTOCOL_SHARED,
    MATCHING_PROTOCOL_INDIVIDUAL,
    DEFAULT_PAIR_ALGORITHM,
    DEFAULT_SECTION_MODE, LEGACY_SECTION_MODES,
    SECTIONS_BOTH, SECTIONS_FIRST, SECTIONS_SECOND, SECTIONS_MEAN,
    SERVO_AND_FIXED, SERVO_OF_THE_KEY,
    TubeRecord,
    MATCH_MODE_GROUPS,
    MATCH_MODE_SIMILAR,
    MATCH_USE_BEST,
    MATCH_USE_LATEST,
    QUALITY_POOR,
)
from lm19.label_formats import NO_VALUE, PARTS_SEPARATOR, figure_text, warned

# Whose measurements are matched, of both tables: all of them, the rows the
# filters leave in sight, the rows selected.
MATCH_SOURCE_ALL = "all"
MATCH_SOURCE_VISIBLE = "visible"
MATCH_SOURCE_SELECTED = "selected"
MATCH_SOURCES = frozenset({
    MATCH_SOURCE_ALL, MATCH_SOURCE_VISIBLE, MATCH_SOURCE_SELECTED})

# Marks of the columns Sel and Grp of both tables: a measurement the match
# took; the first of its groups, or the tube the others were ranked against.
TAKEN_MARK = "●"
BEST_MARK = "★"

# Section mode → i18n label key, in the order the lists offer them; the
# same words serve the Health and the Compare match (completeness pin:
# the lists hold all of lm19.tube_matching.SECTION_MODES).
SECTION_ITEMS = (
    (SECTIONS_BOTH, "common.match_Sections_both"),
    (SECTIONS_FIRST, "common.match_Sections_first"),
    (SECTIONS_SECOND, "common.match_Sections_second"),
    (SECTIONS_MEAN, "common.match_Sections_mean"),
)


def section_deltas_text(deltas: Optional[Dict[int, float]]) -> str:
    """The distance of a group on each of its sections, in words; empty
    for tubes compared as one figure each."""
    if not deltas:
        return ""
    return t(LIST_SEPARATOR_KEY).join(
        t("common.match_Section_delta", an=an, delta=f"{deltas[an]:.1f}")
        for an in sorted(deltas))


def member_lines(record: TubeRecord) -> List[str]:
    """What the summary says of one tube of a group: the figures of each
    of its sections where it was compared by them, the mean of them
    (named so) where it was compared as their mean — and what has to be
    known of those figures (``record_notes``)."""
    lines: List[str] = []
    for part in record.sections or (record,):
        name = (f"{part.lamp_id}{PARTS_SEPARATOR}{part.an}"
                if record.sections else record.lamp_id)
        line = (f"{name}  Ia:{figure_text(part.ia, 1)}  "
                f"S:{figure_text(part.s, 2)}")
        if record.mean_of:
            line += "  " + t("health.match_Mean_of_sections")
        lines.append("  ".join([line] + record_notes(part)))
    return lines


# Registry code → i18n label key. The completeness pin derives the combo
# contents from MATCHING_PROTOCOLS, so a protocol added to the registry
# without a row here fails CI instead of silently missing from the UI.
PROTOCOL_ITEMS = (
    (MATCHING_PROTOCOL_STRICT, "health.match_Protocol_strict"),
    (MATCHING_PROTOCOL_SHARED, "health.match_Protocol_shared"),
    (MATCHING_PROTOCOL_INDIVIDUAL, "health.match_Protocol_individual"),
)

log = logging.getLogger(__name__)

# ── module local constants ──
_WEIGHT_FIELD_W = 58


@dataclass(frozen=True)
class MatchSettings:
    """What a match of the history is asked for."""
    mode: str
    tube_mode: Optional[str]        # the connection; None - the list of them is empty
    use: str
    sections: str
    group_size: int
    max_delta: float
    algorithm: str
    rule: str
    protocol: str
    conditions: Optional[Tuple]     # the key of the pool; None - none is on offer
    weights: Dict[str, float]
    source: str = MATCH_SOURCE_ALL


class MatchPanel(QWidget):
    """Left-panel widget for the Match tab.

    Emits ``calculate_requested`` with the settings when the user clicks Calculate.
    """

    calculate_requested = Signal(object)        # MatchSettings
    clear_requested = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        # What a match of pentodes weighs by default: the configuration
        # says it (``load_from_config``). Of a triode the program does.
        self._weights_of_a_pentode = dict(DEFAULT_WEIGHTS_PENTODE)
        self._build_ui()

    # ── UI construction ──────────────────────────────────────────────

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        apply_no_margin(layout)
        self.info_label = QLabel()
        self.info_label.setWordWrap(True)
        layout.addWidget(self.info_label)
        layout.addWidget(self._build_the_settings())
        layout.addWidget(self._build_the_summary(), 1)
        layout.addLayout(self._build_the_documents())
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        self.tube_mode_combo.currentIndexChanged.connect(self._on_tube_mode_changed)
        self.protocol_combo.currentIndexChanged.connect(self._on_protocol_changed)
        self._on_mode_changed()
        self._on_protocol_changed()

    def _build_the_settings(self) -> QGroupBox:
        settings_box = QGroupBox(t("health.match_tab_Match"))
        form = QVBoxLayout(settings_box)
        apply_tight(form)
        # Conditions: the pool the last match ran on, and the choice of
        # the pool for the next one
        self.conditions_label = QLabel(NO_VALUE)
        # (the hint under the point is a sentence: on one line it was as wide
        # as the window, and the history beside it gave way)
        self.conditions_label.setWordWrap(True)
        form.addWidget(self.conditions_label)
        form.addLayout(self._build_the_pool())
        form.addLayout(self._build_the_choices())
        form.addLayout(self._build_the_weights())
        form.addLayout(self._build_the_buttons())
        return settings_box

    def _build_the_pool(self) -> QHBoxLayout:
        pool_row = QHBoxLayout()
        self.pool_combo = QComboBox()
        self.pool_combo.setToolTip(t(
            "tip.Health_match_pool",
            both=t("health.match_Cond_servo_and_fixed")))
        # the sets of conditions on offer, in the order of the list
        self._pool_sets: List[Tuple] = []
        pool_row.addWidget(QLabel(t("health.match_Conditions")))
        pool_row.addWidget(self.pool_combo, 1)
        return pool_row

    def _build_the_choices(self) -> QGridLayout:
        # Grid: 3 rows × 4 cols (label, control, label, control)
        grid = QGridLayout()
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)

        # Row 0: Tube mode | Match mode
        self.tube_mode_combo = QComboBox()
        self.tube_mode_combo.setToolTip(t("tip.Health_match_tube_mode"))
        self.mode_combo = QComboBox()
        self.mode_combo.addItem(t("health.match_Mode_groups"), MATCH_MODE_GROUPS)
        self.mode_combo.addItem(t("health.match_Mode_similar"), MATCH_MODE_SIMILAR)
        self.mode_combo.setToolTip(t("tip.Health_match_mode"))
        grid.addWidget(QLabel(t("health.match_Tube_mode")), 0, 0)
        grid.addWidget(self.tube_mode_combo, 0, 1)
        grid.addWidget(QLabel(t("health.match_Mode")), 0, 2)
        grid.addWidget(self.mode_combo, 0, 3)

        # Row 1: Use | Anode
        self.use_combo = QComboBox()
        self.use_combo.addItem(t("health.match_Use_latest"), MATCH_USE_LATEST)
        self.use_combo.addItem(t("health.match_Use_best"), MATCH_USE_BEST)
        self.use_combo.setToolTip(t("tip.Health_match_use"))
        self.sections_combo = QComboBox()
        for code, label_key in SECTION_ITEMS:
            self.sections_combo.addItem(t(label_key), code)
        self.sections_combo.setToolTip(t("tip.Match_sections"))
        grid.addWidget(QLabel(t("health.match_Use")), 1, 0)
        grid.addWidget(self.use_combo, 1, 1)
        grid.addWidget(QLabel(t("common.match_Sections")), 1, 2)
        grid.addWidget(self.sections_combo, 1, 3)

        # Row 2: Max Δ | Size
        self.max_delta_spin = make_double_spinbox(
            min_val=0.0, max_val=HEALTH_MATCH_MAX_DELTA_LIMIT,
            value=0.0, decimals=1, step=0.5,
            tooltip_key="tip.Health_match_max_delta",
        )
        # setSpecialValueText not in factory — special "—" sentinel for value=min.
        self.max_delta_spin.setSpecialValueText(NO_VALUE)
        self._group_size_label = QLabel(t("health.match_Group_size"))
        self.group_size_combo = GroupSizeBox()
        grid.addWidget(QLabel(t("health.match_Max_delta")), 2, 0)
        grid.addWidget(self.max_delta_spin, 2, 1)
        grid.addWidget(self._group_size_label, 2, 2)
        grid.addWidget(self.group_size_combo, 2, 3)

        # Row 3a: how the groups are made — what the list offers follows
        # the size of a group
        self.grouping = GroupingBox(self.group_size_combo)
        self.algorithm_combo = self.grouping.algorithm_combo
        grid.addWidget(QLabel(t("health.match_Algorithm")), 3, 0)
        grid.addWidget(self.grouping, 3, 1, 1, 3)

        # Row 4: Matching protocol — how the target amplifier biases its
        # tubes (decides pool, metric and pairwise gates in match_tubes).
        self.protocol_combo = QComboBox()
        for code, label_key in PROTOCOL_ITEMS:
            self.protocol_combo.addItem(t(label_key), code)
        self.protocol_combo.setToolTip(t("tip.Health_match_protocol"))
        grid.addWidget(QLabel(t("health.match_Protocol")), 4, 0)
        grid.addWidget(self.protocol_combo, 4, 1, 1, 3)
        return grid

    def _build_the_weights(self) -> QHBoxLayout:
        """Weights Ia[ ] S[ ] R[ ]"""
        row = QHBoxLayout()
        row.addWidget(QLabel(t("health.match_Weights")))

        def field(name: str, weight: float, tip: str) -> QDoubleSpinBox:
            made = make_double_spinbox(
                min_val=0.0, max_val=1.0, value=weight,
                decimals=2, step=0.05, fixed_width=_WEIGHT_FIELD_W, tooltip_key=tip)
            row.addWidget(QLabel(name))
            row.addWidget(made)
            return made
        self.weight_ia_spin = field("Ia", DEFAULT_WEIGHTS_PENTODE["ia"], "tip.Health_match_weight_ia")
        self.weight_s_spin = field("S", DEFAULT_WEIGHTS_PENTODE["s"], "tip.Health_match_weight_s")
        self.weight_r_spin = field("R", DEFAULT_WEIGHTS_PENTODE["r"], "tip.Health_match_weight_r")
        row.addStretch(1)
        return row

    def _build_the_buttons(self) -> QHBoxLayout:
        """[All] [Visible] [Selected] [Clear] ☐ Hide inactive"""
        row = QHBoxLayout()

        def button(key: str, tip: str, source: str) -> QPushButton:
            made = QPushButton(t(key))
            made.setToolTip(t(tip))
            made.clicked.connect(lambda: self.calculate_requested.emit(replace(self.get_config(), source=source)))
            row.addWidget(made)
            return made
        self.calc_all_btn = button("health.match_Calc_all", "tip.Health_match_calculate", MATCH_SOURCE_ALL)
        self.calc_filtered_btn = button(
            "health.match_Calc_filtered", "tip.Health_match_calc_filtered", MATCH_SOURCE_VISIBLE)
        self.calc_selected_btn = button(
            "health.match_Calc_selected", "tip.Health_match_calc_selected", MATCH_SOURCE_SELECTED)
        self.clear_btn = QPushButton(t("health.match_Clear"))
        self.clear_btn.setToolTip(t("tip.Health_match_clear"))
        self.clear_btn.setEnabled(False)
        self.hide_inactive_cb = QCheckBox(t("health.match_Hide_inactive"))
        self.hide_inactive_cb.setToolTip(t("tip.Health_match_hide_inactive"))
        self.clear_btn.clicked.connect(self.clear_requested)
        row.addWidget(self.clear_btn)
        row.addWidget(self.hide_inactive_cb)
        row.addStretch(1)
        return row

    def _build_the_summary(self) -> QGroupBox:
        summary_box = QGroupBox(t("health.match_Summary"))
        summary_layout = QVBoxLayout(summary_box)
        apply_tight(summary_layout)
        self.summary_info = QLabel(NO_VALUE)
        # a sentence wraps instead of being cut by the edge of the panel
        self.summary_info.setWordWrap(True)
        self.summary_info.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        summary_layout.addWidget(self.summary_info)

        # Scrollable group list
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self._groups_container = QWidget()
        self._groups_layout = QVBoxLayout(self._groups_container)
        apply_tight(self._groups_layout)
        self._groups_layout.addStretch(1)
        scroll.setWidget(self._groups_container)
        summary_layout.addWidget(scroll, 1)
        return summary_box

    def _build_the_documents(self) -> QHBoxLayout:
        btn_row = QHBoxLayout()
        self.copy_btn = QPushButton(t("health.match_Copy_groups"))
        self.copy_btn.setToolTip(t("tip.Health_match_copy_groups"))
        self.export_btn = QPushButton(t("health.match_Export_CSV"))
        self.export_btn.setToolTip(t("tip.Health_match_export_csv"))
        self.certificate_btn = QPushButton(t("report.Cert_btn"))
        self.certificate_btn.setToolTip(t("report.Tip_cert_btn"))
        self.copy_btn.setEnabled(False)
        self.export_btn.setEnabled(False)
        self.certificate_btn.setEnabled(False)
        btn_row.addWidget(self.copy_btn)
        btn_row.addWidget(self.export_btn)
        btn_row.addWidget(self.certificate_btn)
        return btn_row

    # ── Mode toggle ──────────────────────────────────────────────────

    def _on_mode_changed(self) -> None:
        is_groups = self.mode_combo.currentData() == MATCH_MODE_GROUPS
        self.group_size_combo.setVisible(is_groups)
        self._group_size_label.setVisible(is_groups)

    def _on_tube_mode_changed(self) -> None:
        """Update default weights when tube mode changes."""
        mode = self.tube_mode_combo.currentData()
        if mode:
            self._show_weights(dict(self._weights_of_a_pentode)
                               if mode == TOPOLOGY_PENTODE
                               else default_weights_for_mode(mode))

    def _show_weights(self, weights: Dict[str, float]) -> None:
        self.weight_ia_spin.setValue(weights["ia"])
        self.weight_s_spin.setValue(weights["s"])
        self.weight_r_spin.setValue(weights["r"])

    def _on_protocol_changed(self) -> None:
        """individual_bias zeroes the Ia weight inside match_tubes — grey
        the spin out so the UI does not promise a knob that has no effect."""
        individual = (self.protocol_combo.currentData()
                      == MATCHING_PROTOCOL_INDIVIDUAL)
        self.weight_ia_spin.setEnabled(not individual)
        self.weight_ia_spin.setToolTip(
            t("tip.Health_match_weight_ia_ignored") if individual
            else t("tip.Health_match_weight_ia"))

    # ── Calculate ────────────────────────────────────────────────────

    def get_config(self) -> MatchSettings:
        return MatchSettings(
            mode=self.mode_combo.currentData(),
            tube_mode=self.tube_mode_combo.currentData() or None,
            use=self.use_combo.currentData(),
            sections=self.sections_combo.currentData() or DEFAULT_SECTION_MODE,
            group_size=self.group_size_combo.size_set(),
            max_delta=self.max_delta_spin.value(),
            algorithm=self.algorithm_combo.currentData() or DEFAULT_PAIR_ALGORITHM,
            rule=self.grouping.rule(),
            protocol=self.protocol(),
            conditions=self.chosen_conditions(),
            weights={
                "ia": self.weight_ia_spin.value(),
                "s": self.weight_s_spin.value(),
                "r": self.weight_r_spin.value(),
            },
        )

    def protocol(self) -> str:
        """The matching protocol chosen: what a pool holds follows it."""
        return self.protocol_combo.currentData() or MATCHING_PROTOCOL_STRICT

    def set_algorithm(self, algorithm: str) -> None:
        """Pre-select pair-matching algorithm from saved settings."""
        idx = self.algorithm_combo.findData(algorithm)
        if idx >= 0:
            self.algorithm_combo.setCurrentIndex(idx)
        else:
            log.warning("matching algorithm %r is not one of the list, "
                        "%r stays", algorithm, self.algorithm_combo.currentData())

    def set_protocol(self, protocol: str) -> None:
        """Pre-select matching protocol from saved settings."""
        idx = self.protocol_combo.findData(protocol)
        if idx >= 0:
            self.protocol_combo.setCurrentIndex(idx)
        else:
            log.warning("matching protocol %r is not one of the list, "
                        "%r stays", protocol, self.protocol_combo.currentData())

    # ── Load defaults from config ────────────────────────────────────

    def load_from_config(self, cfg: AppConfig) -> None:
        """Load default values from AppConfig."""
        self._weights_of_a_pentode = {
            "ia": cfg.health_matching_weight_ia,
            "s": cfg.health_matching_weight_s,
            "r": cfg.health_matching_weight_r}
        self._show_weights(self._weights_of_a_pentode)
        self._on_tube_mode_changed()    # a list of modes may stand already
        self.max_delta_spin.setValue(cfg.health_matching_max_delta)
        size = cfg.health_matching_group_size
        self.group_size_combo.set_size(size)
        if self.group_size_combo.size_set() != size:
            log.warning("config/health.json: matching_group_size %r is no "
                        "size of a group — %d is taken", size,
                        self.group_size_combo.size_set())
        # Use
        idx = self.use_combo.findData(cfg.health_matching_use)
        if idx >= 0:
            self.use_combo.setCurrentIndex(idx)
        # Sections (a config written before the modes were renamed still
        # says what it meant)
        wanted = cfg.health_matching_anode
        idx = self.sections_combo.findData(
            LEGACY_SECTION_MODES.get(wanted, wanted))
        if idx >= 0:
            self.sections_combo.setCurrentIndex(idx)
        else:
            log.warning("config/health.json: matching_anode %r is not a "
                        "section mode — the default is used", wanted)

    # ── Update conditions display ────────────────────────────────────

    def set_conditions(self, ua: float, ug1: float, ug2: float,
                       ug2_mode: str = "",
                       servo: Optional[bool] = False) -> None:
        """Show the pool's operating point INCLUDING the bias-servo flag —
        servo and fixed-bias pools at the same Ua/Ug1/Ug2 are different
        pools and must not display identically; a pool of both
        (``SERVO_AND_FIXED``, shared bias) says so."""
        text = self._point_text(ua, ug1, ug2)
        if ug2_mode:
            text += f"  {short_mode_word(ug2_mode)}"
        text += self._servo_text(servo)
        if servo and self.protocol() == MATCHING_PROTOCOL_STRICT:
            # Every servo record sits at the reference current, so
            # under strict the Ia term barely discriminates — point
            # at the protocols built for servo pools.
            text += "\n" + t("report.Cert_servo_strict")
        self.conditions_label.setText(text)

    @staticmethod
    def _point_text(ua: float, ug1: float, ug2: float) -> str:
        return f"Ua={ua:.0f}  Ug1={ug1:.1f}  Ug2={ug2:.0f}"

    @staticmethod
    def _servo_text(servo: Optional[bool]) -> str:
        """The words the bias-servo flag of a pool is told by: none for
        fixed-bias runs."""
        if servo is SERVO_AND_FIXED:
            return "  " + t("health.match_Cond_servo_and_fixed")
        return "  " + t("health.match_Cond_servo") if servo else ""

    # ── The pool the tubes are matched in ────────────────────────────

    def set_condition_sets(self, sets: Sequence[Tuple[Tuple, int]]) -> None:
        """Offer the sets of conditions tubes can be matched under, each
        ``(conditions, lamps)`` with ``conditions`` the key of the pool —
        (Ua, Ug1, Ug2, connection, bias servo) — in the order given: the
        caller puts the one to start with first. The set that was chosen
        stays chosen while it is still on offer; else a set at its
        operating point (another protocol offers the point with another
        servo flag); else the first."""
        chosen = self.chosen_conditions()
        keys = [tuple(key) for key, _lamps in sets]
        with QSignalBlocker(self.pool_combo):
            self.pool_combo.clear()
            for key, lamps in sets:
                ua, ug1, ug2, _mode, servo = key
                point = self._point_text(ua, ug1, ug2) + self._servo_text(
                    servo)
                self.pool_combo.addItem(
                    t("health.match_Pool_item", point=point, lamps=lamps))
            self._pool_sets = keys
            if keys:
                self.pool_combo.setCurrentIndex(
                    self._index_to_keep(keys, chosen))

    @staticmethod
    def _index_to_keep(keys: List[Tuple], chosen: Optional[Tuple]) -> int:
        if chosen in keys:
            return keys.index(chosen)
        if chosen is not None:
            point = chosen[:SERVO_OF_THE_KEY]
            for index, key in enumerate(keys):
                if key[:SERVO_OF_THE_KEY] == point:
                    return index
        return 0

    def chosen_conditions(self) -> Optional[Tuple]:
        """The conditions chosen for the next match; None while no set
        is on offer."""
        index = self.pool_combo.currentIndex()
        if 0 <= index < len(self._pool_sets):
            return self._pool_sets[index]
        return None

    # ── Update available tube modes ──────────────────────────────────

    def take_mode(self, mode: str) -> None:
        """Set the panel to a connection the list offers: its weights and its
        pools go with it."""
        index = self.tube_mode_combo.findData(mode)
        if index >= 0:
            self.tube_mode_combo.setCurrentIndex(index)

    def set_available_modes(self, mode_counts: Dict[str, int],
                            default_mode: str = "") -> None:
        """Populate tube mode combo from {ug2_mode: lamp_count} dict.

        Preserves current selection if still available.
        """
        prev = self.tube_mode_combo.currentData()
        # Bulk repopulation fires currentIndexChanged on every
        # addItem — _on_tube_mode_changed then STOMPS user-edited weights
        # even when the effective mode did not change. The blocker is the
        # correct pattern for clear+addItem×N (same as refresh_*_combos);
        # a REAL mode transition is re-dispatched manually below.
        with QSignalBlocker(self.tube_mode_combo):
            self.tube_mode_combo.clear()
            for mode, count in sorted(mode_counts.items()):
                self.tube_mode_combo.addItem(f"{short_mode_word(mode)} ({count})", mode)

            # Restore previous or set default
            target = prev if prev and self.tube_mode_combo.findData(prev) >= 0 else default_mode
            idx = self.tube_mode_combo.findData(target)
            if idx >= 0:
                self.tube_mode_combo.setCurrentIndex(idx)
        if self.tube_mode_combo.currentData() != prev:
            self._on_tube_mode_changed()

    # ── Update info label ────────────────────────────────────────────

    def set_info(self, lamp_count: int, total_count: int,
                 source: str = "") -> None:
        text = t("health.match_Lamps_found", count=lamp_count, total=total_count)
        if source:
            text = f"{text}  [{source}]"
        self.info_label.setText(text)

    # ── Set "similar to" mode with anchor ────────────────────────────

    def set_similar_mode(self) -> None:
        idx = self.mode_combo.findData(MATCH_MODE_SIMILAR)
        if idx >= 0:
            self.mode_combo.setCurrentIndex(idx)

    # ── Update summary from result ───────────────────────────────────

    def set_result(self, result: Optional[MatchResult],
                   reasons: Sequence[str] = ()) -> None:
        """Show a result; ``reasons`` \u2014 what kept the tubes of a result
        without a group apart (``empty_reason_lines``), said above the
        tubes left without a pair. Each of those is named with its own
        reason."""
        has_result = result is not None and bool(result.groups or result.unmatched)
        self.copy_btn.setEnabled(has_result)
        self.export_btn.setEnabled(has_result)
        self.certificate_btn.setEnabled(bool(groups_of_tubes(result)))
        self.clear_btn.setEnabled(result is not None)
        self._clear_groups_list()

        if result is None:
            # no match: the panel says what it said before the first one
            self.info_label.clear()
            self.conditions_label.setText(NO_VALUE)
            self.summary_info.setText(NO_VALUE)
            return
        if not result.groups:
            self.summary_info.setText(NO_VALUE)
            for line in reasons:
                self._add_group_label(line, wrap=True)
            self._add_unmatched(result, reasons)
            return

        # Info line
        if result.mode == MATCH_MODE_SIMILAR:
            best_d = result.groups[0].delta if result.groups else 0
            self.summary_info.setText(
                t("health.match_Summary_similar",
                  anchor=result.anchor.lamp_id if result.anchor else NO_VALUE,
                  count=len(result.groups), best=f"{best_d:.1f}"))
        else:
            size = len(result.groups[0].records) if result.groups else 0
            self.summary_info.setText(
                t("health.match_Summary_groups",
                  count=len(result.groups), size=size,
                  unmatched=len(result.unmatched)))

        # Group detail list
        best_num = result.groups[0].number if result.groups else 0
        for g in result.groups:
            star = f" {BEST_MARK}" if g.number == best_num else ""
            dq = delta_quality(g.delta)
            dq_color = DELTA_QUALITY_HEX_MAP.get(
                dq, DELTA_QUALITY_HEX_MAP[QUALITY_POOR])
            header = f"{group_name(result, g.number)}  {delta_words(g.delta, g.doubt)}{star}"
            # shared_bias protocol: predicted quiescent-current imbalance
            # of the group in a common-bias amplifier (method visibility \u2014
            # the gate that shaped the selection shows its number).
            if g.iq_imbalance_ma is not None:
                header += "  " + t("health.match_dIq",
                                   ma=f"{g.iq_imbalance_ma:.1f}")
            # tubes compared section by section: the delta is that of the
            # worse section, and both are said
            by_section = section_deltas_text(g.section_deltas)
            if by_section:
                header += f"  ({by_section})"
            self._add_group_label(
                f"<b><span style='color:{dq_color}'>{header}</span></b>")
            for rec in g.records:
                for line in member_lines(rec):
                    self._add_group_label(f"  {line}", indent=8, wrap=True)

        for line in hold_lines(result):
            self._add_group_label(warned(line), wrap=True)
        self._add_unmatched(result)
        self._add_group_label(t("health.match_Known_to"), wrap=True)

    def _add_unmatched(self, result: MatchResult,
                       told: Sequence[str] = ()) -> None:
        """The tubes without a group, each with why; ``told`` \u2014 the
        sentences that say it of them all already."""
        if not result.unmatched:
            return
        un = t("health.match_Unmatched_label")
        self._add_group_label(f"<b>\u2014 {un} \u2014</b>")
        for line in left_lines(result, told):
            self._add_group_label(f"  {line}", indent=8, wrap=True)

    def group_lines(self) -> List[str]:
        """The texts of the summary list, top to bottom."""
        lines = []
        for index in range(self._groups_layout.count()):
            widget = self._groups_layout.itemAt(index).widget()
            if isinstance(widget, QLabel):
                lines.append(widget.text())
        return lines

    def _add_group_label(self, text: str, indent: int = 0,
                         wrap: bool = False) -> None:
        label = QLabel(text)
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        # a sentence wraps within the list instead of widening the panel
        label.setWordWrap(wrap)
        if indent:
            label.setIndent(indent)
        # Insert before the trailing stretch
        self._groups_layout.insertWidget(
            self._groups_layout.count() - 1, label)

    def _clear_groups_list(self) -> None:
        """Remove all widgets from groups container except the stretch."""
        while self._groups_layout.count() > 1:
            item = self._groups_layout.takeAt(0)
            w = item.widget()
            if w:
                # (it lives, and is painted, until the event loop comes round:
                # the new lines would stand over the old ones)
                w.hide()
                w.deleteLater()
