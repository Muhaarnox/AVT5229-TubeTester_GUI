"""The tests of a tube as its history shows them: what each figure has to be
read with, which rows a filter leaves, the filling of the table and the marks
of a match in it, and what goes out of it into a file."""

from __future__ import annotations

import logging
import re
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Dict, FrozenSet, Iterator, List, Optional, Sequence, Set, Tuple

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QHeaderView,
    QTableWidget,
    QTableWidgetItem,
)

from lm19.analysis import slope_share
from lm19.app_config import AppConfig
from lm19.health import (
    CARRIED_KEY,
    COMPARED_CURRENT_KEY,
    EMISSION_VERDICT_NA,
    HEALTH_VERDICT_GOOD, HEALTH_VERDICT_REPLACE, HEALTH_VERDICT_STRONG,
    HEALTH_VERDICT_WEAK, _verdict, at_the_ceiling, brought_current, compared_current,
    begun_before_it_was_warm, index_as_counted_now, recorded_heater_off, recorded_power, recorded_reserve,
    reserve_is_an_estimate, scored_point,
)
from app.ui_theme import (
    DELTA_QUALITY_COLOR_MAP,
    HEALTH_MATCH_DELTA_POOR,
    HEALTH_MATCH_GROUP_COLORS,
    HEALTH_MATCH_INACTIVE_FG,
    HEALTH_MATCH_UNMATCHED_BG,
    HEALTH_VERDICT_STRONG_BG,
    HEALTH_VERDICT_GOOD_BG,
    HEALTH_VERDICT_WEAK_BG,
    HEALTH_VERDICT_REPLACE_BG,
    HEALTH_HISTORY_HIGHLIGHT_BG,
)
from app.health_columns import (
    HIGHLIGHTED_COLUMNS, HistoryColumn, emission_verdict_text, health_verdict_text, held_words, short_mode_word)
from app.widget_factory import (
    FormattedNumericItem as _FormattedNumericItem,
    FormattedTextItem as _FormattedTextItem,
    NoValueItem as _NoValueItem,
    rows_selected_in_sight,
)
from i18n_setup import t
from lm19.config import LampConfig, LampNominal, find_lamp
from lm19.health_config import EMISSION_SCALE_HEATER
from lm19.health_hold import HOLD_KEY, drift_of, gone_while_held, held_alike, held_for
from lm19.health_index import BEST_WITH_THE_CATHODE
from lm19.health_records import cathode_verdict_of, emission_told_elsewhere, verdict_of
from lm19.io_utils import in_one_cell, lamp_key
from lm19.health_refs import (
    REFERENCE_BAD_VALUES_KEY,
    REFERENCE_KIND_DATASHEET,
    REFERENCE_KIND_PERSONAL,
    REFERENCE_KIND_TYPE,
    REFERENCE_POINT_KEYS,
    REFERENCE_SOURCE_DATASHEET,
    compared_with,
    section_measured,
)
from app.match_panel import BEST_MARK, TAKEN_MARK, section_deltas_text
from app.match_words import (
    BETWEEN_NOTES, delta_words, hold_doubt, hold_lines, left_lines, left_reason, record_notes)
from app.plotting.legend import LEGEND_MODE_KEYS
from app.stage_text import LIST_SEPARATOR_KEY
from lm19.tube_matching import (
    DEFAULT_MATCHING_PROTOCOL,
    SERVO_OF_THE_KEY,
    MatchResult,
    TubeRecord,
    _conditions_compatible,
    _conditions_key,
    delta_quality,
    left_with_reasons,
    measurements_of,
    section_spreads,
    sections_named,
    servo_of_pool,
    MATCH_MODE_SIMILAR,
)
from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
    PERCENT,
)
from lm19.label_formats import (
    AT_LEAST_MARK, ESTIMATE_MARK, format_label, NO_VALUE, significant, tracked_screen_text, WARNING_MARK,
    change_text, figure_text, warned, when_text,
)

# Where the key of the conditions of a measurement — (Ua, Ug1, Ug2,
# connection, bias servo) — keeps the connection.
_MODE_OF_THE_CONDITIONS = 3

# The columns of the history, by the names the rest of the tab knows them by.
COL_DBIAS = HistoryColumn.DBIAS
COL_INDEX = HistoryColumn.INDEX
# percentages of the reference, limited at a ceiling
COL_PERCENTS = (HistoryColumn.IA_PCT, HistoryColumn.S_PCT, HistoryColumn.R_PCT, HistoryColumn.K_PCT)
COL_IA_PCT, COL_S_PCT, COL_R_PCT, COL_K_PCT = COL_PERCENTS
# what a percentage on that ceiling reads with: the figure or more
AT_THE_CEILING_MARK = AT_LEAST_MARK
COL_IA = HistoryColumn.IA
COL_DRIFT = HistoryColumn.DRIFT
COL_EMISSION = HistoryColumn.EMISSION
COL_RESERVE = HistoryColumn.RESERVE
COL_REF = HistoryColumn.REF
COL_SECTION_SPREAD = HistoryColumn.SECTION_SPREAD
COL_SEL = HistoryColumn.SEL
COL_GRP = HistoryColumn.GRP


# ---------------------------------------------------------------------------
# Pure-logic helpers (testable without Qt)
# ---------------------------------------------------------------------------

# Sentinel stored as combo data for "no filtering on this axis". Shared
# so the predicate and the combo populators cannot drift apart.
FILTER_ALL = "all"
# ... and the choice of the group filters for the tubes left without a group.
FILTER_UNMATCHED = "unmatched"

# What the Ref cell of a run taken off the operating point of its
# reference ends with.
OFF_REFERENCE_MARK = f" {WARNING_MARK}"
# The mark of a run whose tube was over its anode rating, beside the
# current that put it there.
OVER_PA_MARK = f" {WARNING_MARK}"
# ... of a figure that says something else than it seems to.
_DOUBT_MARK = f" {WARNING_MARK}"
# The mark of a figure taken against a value the card of the tube does not
# have any more.
EARLIER_CARD_MARK = "*"
# Two values of a card this share apart are two values, and not the rounding
# of a percentage.
_CARD_CHANGED_REL = 0.02
# ... and so far apart that the card is of something else by now: both systems
# of a tube where it was one, another connection
_CARD_OF_ANOTHER_THING = 1.5
# the percentages the index is made of (with the share of the screen)
_IN_THE_INDEX = frozenset({COL_IA_PCT, COL_S_PCT})
# a run stands at the point of the card within this share of each voltage
_AT_THE_POINT_REL = 0.05
# The columns of text a user has written: too narrow for some of it, they have
# the whole of it in the tooltip.
_TEXT_OF_THE_USER = frozenset({HistoryColumn.LAMP_ID, HistoryColumn.NAME, HistoryColumn.REF})
# What a cell holds for a file where that is not what it shows - a figure
# without its mark, a moment to the second - and what its mark says.
_IN_A_FILE_ROLE = Qt.ItemDataRole.UserRole + 2
_NOTE_ROLE = Qt.ItemDataRole.UserRole + 3

log = logging.getLogger(__name__)


def _is_set(choice: Optional[str]) -> bool:
    return bool(choice) and choice != FILTER_ALL


def entry_matches_filter(
    entry: Dict,
    *,
    regex: Optional[re.Pattern] = None,
    mode_filter: Optional[str] = None,
    verdict_filter: Optional[str] = None,
    cfg: Optional[AppConfig] = None,
    group_filter: Optional[str] = None,
    match_result: Optional[MatchResult] = None,
    match_active: Optional[Set[Tuple[str, str]]] = None,
    hide_inactive: bool = False,
) -> bool:
    """Return True if *entry* should be visible given the active filters;
    *cfg* - the thresholds of the verdicts, for the filter by them."""
    # Row identity, not lamp identity: twin-anode records of one lamp
    # participate independently and must not hide each other.
    row = (str(entry.get("lamp_id", "")), str(entry.get("timestamp", "")))
    if regex and not (regex.search(row[0]) or regex.search(str(entry.get("name", "")))):
        return False
    if _is_set(mode_filter) and (entry.get("conditions") or {}).get("ug2_mode", "") != mode_filter:
        return False
    if _is_set(verdict_filter) and verdict_of(entry, cfg) != verdict_filter:
        return False
    if _is_set(group_filter) and match_result and row not in _rows_of_a_group(match_result, group_filter):
        return False
    return not (hide_inactive and match_active) or row in match_active


def _rows_of_a_group(result: MatchResult, group_filter: str) -> Set[Tuple[str, str]]:
    """The rows of what a filter by the groups asks for: of one of them, or
    of the tubes left without any. (A tube taken as a whole stands for two
    rows, one a section.)"""
    records = result.unmatched if group_filter == FILTER_UNMATCHED else [
        record for group in result.groups if f"g{group.number}" == group_filter for record in group.records]
    return {row for record in records for row in _rows_of(record)}


# The background of an index, by its verdict.
_VERDICT_BG = {
    HEALTH_VERDICT_STRONG: HEALTH_VERDICT_STRONG_BG,
    HEALTH_VERDICT_GOOD: HEALTH_VERDICT_GOOD_BG,
    HEALTH_VERDICT_WEAK: HEALTH_VERDICT_WEAK_BG,
    HEALTH_VERDICT_REPLACE: HEALTH_VERDICT_REPLACE_BG,
}


def verdict_color(entry: Dict, cfg: AppConfig) -> Optional[QColor]:
    """The background of the row of a test."""
    verdict = verdict_of(entry, cfg)
    return _VERDICT_BG[verdict] if verdict else None


def extract_row_values(entry: Dict,
                       section_spread: Optional[float] = None,
                       lamp: Optional[LampConfig] = None) -> List:
    """Extract display values from a health entry dict.

    Returns a list of 25 values matching the history table columns 0..24.
    Column order: Timestamp, Lamp ID, Name, Mfg, An, Mode,
                  Ua, Ug1, Ug2, Δbias, Index, Ia%, S%, R%, K%,
                  Ia, Drift, S, R, K, µg2, Emission, Reserve, Ref, Δsections.
    Ug1 is the PLAN bias (the matching protocol); Δbias is the servo
    shift actually applied — plan + Δbias = the bias measured at.
    Mfg is stored YYYY-MM and sorts lexicographically == chronologically.
    ``section_spread`` — how far this measurement stands from the other
    section of its tube; it takes the other measurements of the history
    to know (``lm19.tube_matching.section_spreads``), so the caller
    brings it. ``lamp`` — the card of the tube: a record of before the point
    of its reference was kept is told by it (``off_reference_text``).
    """
    # `.get(k, {})` does not protect against an explicit null in
    # a hand-edited/corrupt JSON — `or {}` does.
    h = entry.get("health") or {}
    metrics = h.get("metrics") or {}
    srk = entry.get("srk") or {}
    cond = entry.get("conditions") or {}
    an_val = cond.get("an")
    raw = h.get("raw") or {}
    drift = drift_of(entry)
    return [
        entry.get("timestamp", ""),
        entry.get("lamp_id", ""),
        entry.get("name", ""),
        entry.get("mfg_date", ""),
        an_val if an_val is not None else "",
        short_mode_word(cond.get("ug2_mode")),
        cond.get("ua"),
        cond.get("ug1"),
        cond.get("ug2"),
        metrics.get("bias_shift_v"),
        h.get("index"),
        metrics.get("ia_pct"),
        metrics.get("s_pct"),
        metrics.get("r_pct"),
        metrics.get("k_pct"),
        raw.get("ia_op"),
        drift.pct if drift is not None else None,
        srk.get("s"),
        srk.get("r"),
        srk.get("k"),
        srk.get("mu_g1g2"),
        metrics.get("emission_ratio"),
        recorded_reserve(entry)[0],
        _reference_cell(entry, lamp),
        section_spread,
    ]


# What a run was compared with, by the words of the list that asks for it.
REFERENCE_KIND_KEYS: Dict[str, str] = {
    REFERENCE_KIND_DATASHEET: "health.RefMode_datasheet",
    REFERENCE_KIND_TYPE: "health.RefMode_type",
    REFERENCE_KIND_PERSONAL: "health.RefMode_personal",
}


def _reference_cell(entry: Dict, lamp: Optional[LampConfig] = None) -> str:
    """The reference a run was compared with — what it was, not the mode
    asked for (a personal mode compares the first run of a lamp with the
    data sheet); a record written before that was told carries the
    mode — marked when the run was taken off the operating point of
    that reference: its percentages compare two points. A tube has as many
    references of its type as anybody has made: the one is named."""
    health = entry.get("health") or {}
    of_kind, name = compared_with(entry)
    key = REFERENCE_KIND_KEYS.get(of_kind)
    kind = t(key) if key else of_kind
    if of_kind == REFERENCE_KIND_TYPE and name:
        kind = f"{kind}: {name}"
    # ... or with a reference measured in another connection of the tube
    # (figures carried to its point are compared there: ``about_columns``)
    return f"{kind}{OFF_REFERENCE_MARK}" if (
        (health.get("off_reference_point") and not health.get(CARRIED_KEY)) or health.get("reference_connection")
        or _off_the_card(entry, lamp) is not None) else kind


def about_columns(entry: Dict) -> FrozenSet[int]:
    """The figures of a run that were worked out at the point of its reference,
    the run having been taken at another one, and are shown as such. (A bias
    servo has led the tube to the current of the reference: only the index
    has the one at the bias of the plan in it.)"""
    if not (entry.get("health") or {}).get(CARRIED_KEY):
        return frozenset()
    led = (entry.get("conditions") or {}).get("bias_servo")
    return frozenset({COL_INDEX}) if led else frozenset({COL_INDEX, COL_IA_PCT, COL_S_PCT, COL_R_PCT})


@dataclass(frozen=True)
class _Percentage:
    """A percentage of the card in a record, and the value of the card it is
    read against now."""

    column: int
    name: str
    unit: str
    measured: object                 # the figure of the tube
    pct: Optional[float]             # ... in per cent of the card of then
    now: float                       # the card of now, 0 — it has none

    @property
    def was(self) -> float:
        """The value of the card the percentage was taken against: the figure
        over the percentage; of one limited at its ceiling the most that
        value can have been. 0 — there is no percentage."""
        return (self.measured / self.pct * PERCENT
                if self.pct is not None and self.pct > 0 else 0.0)

    @property
    def changed(self) -> bool:
        """Whether the card has another value by now. At the ceiling that is
        told by a percentage of today's card below the ceiling."""
        if self.was <= 0:
            return False
        return _another(self.was, self.now) and (
            not at_the_ceiling(self.pct) or self.now > self.was)

    def note(self) -> str:
        key = ("health.Earlier_card_at_most" if at_the_ceiling(self.pct)
               else "health.Earlier_card_value")
        return t(key, was=self._of_the_card(self.was), now=self._of_the_card(self.now))

    def _of_the_card(self, value: float) -> str:
        return f"{value:.3g} {self.unit}".rstrip()


def earlier_card_notes(entry: Dict, lamp: Optional[LampConfig]) -> Dict[int, str]:
    """By column, what the figures of a run compared with the card of its
    tube have to be read with, where a test made now is compared with other
    values.

    A record keeps the percentages it was saved with. Corrected from a data
    sheet, a card gives others to the same tube: an S of 4.8 mA/V is 117 % of
    4.1 and 98 % of 4.9 — beside each other they read as wear. What the
    percentage would be now is told for a run at the point the card has now,
    and not where the card has become that of something else (both systems of
    a GU-29 for one) or the bias servo sought another current. The index is
    marked for what it is made of: the current, S and the share of the
    screen, not R and K.

    A run with the screen on the anode was once compared with the values of
    the pentode: its percentages are of another connection. And the K of a
    pentode's card was once compared with S x R of its anode: that percentage
    is of another figure and tells nothing of the K the card had. S and R of a
    run with the screen on the anode were once those of the anode alone,
    compared with those of the two together."""
    health = entry.get("health") or {}
    conditions = entry.get("conditions") or {}
    metrics = health.get("metrics") or {}
    if lamp is None or compared_with(entry)[0] != REFERENCE_KIND_DATASHEET:
        return {}
    if (health.get("reference_no_values_for")
            or health.get("reference_screen_away_v") is not None or health.get(CARRIED_KEY) is False):
        return {}           # nothing was compared, and the run says why
    mode = conditions.get("ug2_mode")
    tied = mode == TOPOLOGY_TRIODE_CONNECTED and not lamp.is_triode
    if tied and not health.get("cathode_current"):
        shown = {COL_INDEX: health.get("index"), COL_IA_PCT: metrics.get("ia_pct"),
                 COL_S_PCT: metrics.get("s_pct"), COL_R_PCT: metrics.get("r_pct"),
                 COL_K_PCT: metrics.get("k_pct")}
        return {column: t("health.Earlier_card_pentode")
                for column, value in shown.items() if value is not None}
    nominal = lamp.nominal_for(mode)
    if nominal is None:
        return {}

    own_screen = not (lamp.is_triode or tied)
    # (the records that compare the gain of the first grid to the screen are
    # those that name the kind of their reference)
    of_the_anode = own_screen and health.get("reference_kind") is None
    raw, srk = health.get("raw") or {}, entry.get("srk") or {}
    of_both = "_both" if tied and health.get("cathode_slopes") else ""
    point = scored_point(entry)
    # (of a tied pentode the anode and the screen together, and of a test
    # without a servo the current as it was brought to the bias of the card)
    measured = compared_current(point, tied) if tied else raw.get("ia_op")
    brought = brought_current(entry) if health.get(COMPARED_CURRENT_KEY) else None
    if brought is not None and not conditions.get("bias_servo"):
        measured = brought.ia
    s, r = srk.get(f"s{of_both}"), srk.get(f"r{of_both}")
    if brought is not None and COL_S_PCT in about_columns(entry) and s and r:
        steeper = slope_share(brought.ia / brought.ia_read)
        s, r = s * steeper, r / steeper
    figures = [figure for figure in (
        _Percentage(COL_IA_PCT, "Ia", t("common.mA"), measured, metrics.get("ia_pct"), nominal.ia),
        _Percentage(COL_S_PCT, "S", t("health.Unit_s"), s, metrics.get("s_pct"), nominal.s),
        _Percentage(COL_R_PCT, "R", t("health.Unit_r"), r, metrics.get("r_pct"), nominal.r),
        # (the K of a pentode's card is that of its first grid to its screen)
        _Percentage(COL_K_PCT, "K", "", srk.get("mu_g1g2" if own_screen else "k"),
                    None if of_the_anode else metrics.get("k_pct"), nominal.k))
        if _positive(figure.measured) and figure.now > 0]
    changed = [figure for figure in figures if figure.changed]
    lacked = [figure.name for figure in figures
              if figure.pct is None and figure.column in _IN_THE_INDEX]

    screen = ""
    if (own_screen and nominal.ia > 0 and nominal.ig2 > 0
            and _positive(point.get("ia")) and _positive(point.get("ig2"))):
        score = metrics.get("screen_score")
        if score is None:
            lacked.append("Ig2")
        else:
            screen = _note_of_the_screen(point["ig2"] / point["ia"], score,
                                         nominal.ig2 / nominal.ia)

    comparable = (_at_the_point_of(conditions, nominal)
                  and all(max(figure.was / figure.now, figure.now / figure.was)
                          < _CARD_OF_ANOTHER_THING for figure in changed)
                  and not (conditions.get("bias_servo")
                           and any(figure.column == COL_IA_PCT for figure in changed)))
    notes: Dict[int, str] = {}
    for figure in changed:
        notes[figure.column] = figure.note()
        if comparable:
            notes[figure.column] += " " + t(
                "health.Earlier_card_percent",
                pct=f"{figure.measured / figure.now * PERCENT:.0f}")
    if of_the_anode and metrics.get("k_pct") is not None and nominal.k > 0:
        notes[COL_K_PCT] = t("health.Earlier_card_gain")
        gain = srk.get("mu_g1g2")
        if comparable and _positive(gain):
            notes[COL_K_PCT] += " " + t(
                "health.Earlier_card_gain_percent",
                pct=f"{gain / nominal.k * PERCENT:.0f}")
    index: List[str] = []
    if tied and not of_both:
        of_the_anode_alone = {column: t("health.Earlier_card_slopes")
                              for column, name in ((COL_S_PCT, "s_pct"), (COL_R_PCT, "r_pct"))
                              if metrics.get(name) is not None}
        notes.update(of_the_anode_alone)
        index += list(of_the_anode_alone.values())[:1]
    if any(figure.column in _IN_THE_INDEX for figure in changed):
        index.append(t("health.Earlier_card_columns", mark=EARLIER_CARD_MARK))
    if screen:
        index.append(screen)
    if lacked:
        index.append(t("health.Earlier_card_lacked", values=", ".join(lacked)))
    if index:
        notes[COL_INDEX] = "\n".join([t("health.Earlier_card_index"), *index])
    return notes


def _note_of_the_screen(measured: float, score: float, now: float) -> str:
    """What the share of the screen current in the index was counted by,
    when the card has another by now; "" — it has not. The score is the
    share of the card over the one measured; one at its ceiling tells the
    least the card can have had."""
    was = measured * score / PERCENT
    if score <= 0 or not _another(was, now) or (at_the_ceiling(score) and now >= was):
        return ""
    key = ("health.Earlier_card_screen_at_least" if at_the_ceiling(score)
           else "health.Earlier_card_screen")
    return t(key, was=f"{was * PERCENT:.3g}", now=f"{now * PERCENT:.3g}")


def _positive(value: object) -> bool:
    """A figure a tube can have."""
    return isinstance(value, (int, float)) and value > 0


def _another(was: float, now: float) -> bool:
    """Two values of a card, and not one and its rounding."""
    return abs(was - now) > _CARD_CHANGED_REL * now


def _at_the_point_of(conditions: Dict, nominal: LampNominal) -> bool:
    """Whether a run was taken at the voltages a card names."""
    for name, wanted in (("ua", nominal.ua), ("ug1", nominal.ug1), ("ug2", nominal.ug2)):
        if name == "ug2" and conditions.get("ug2_mode") != TOPOLOGY_PENTODE:
            continue        # a triode has none, and a tied screen follows the anode
        value = conditions.get(name)
        if not isinstance(value, (int, float)):
            return False
        if abs(value - wanted) > _AT_THE_POINT_REL * max(abs(wanted), 1.0):
            return False
    return True


def connection_word(mode: object) -> str:
    """A connection of a tube in words; one without a word stays
    visible as its code."""
    key = LEGEND_MODE_KEYS.get(str(mode))
    return t(key) if key else str(mode)


def off_hold_text(own_s: Optional[float], reference_s: Optional[float]) -> str:
    """The line that says a test and its reference are of tubes that were not
    equally warm: they were held for other times, s, before they were read; empty
    where they were held alike, and where one of the two does not say."""
    return "" if held_alike(own_s, reference_s) else t(
        "health.Off_hold", own=held_words(own_s), ref=held_words(reference_s))


def recorded_hold_text(entry: Dict) -> str:
    """... of a stored test."""
    return off_hold_text(held_for(entry.get("conditions")), (entry.get("health") or {}).get("reference_hold_s"))


def drift_text(entry: Dict, cfg: AppConfig, tr: Callable[..., str] = t) -> str:
    """The line that says the current of a tube had not settled when it was
    tested; empty for every other run."""
    drift = drift_of(entry)
    if drift is None or abs(drift.pct) <= cfg.health_drift_mark_pct:
        return ""
    return tr("health.Drift_large", pct=change_text(drift.pct))


def hold_drift_text(entry: Dict, cfg: AppConfig, tr: Callable[..., str] = t) -> str:
    """The line that says the current of a tube went far while it was held, before
    it was read; empty for every other run."""
    before = gone_while_held(entry)
    if before is None or abs(before.pct) <= cfg.health_op_hold_drift_mark_pct:
        return ""
    return tr("health.Hold_drift_large", pct=change_text(before.pct))


def hold_cut_text(entry: Dict, tr: Callable[..., str] = t) -> str:
    """The line that says a tube was not kept at its point as long as asked, and
    which of its powers was over the one it would have been kept under; empty for
    every other run."""
    held = (entry.get("health") or {}).get(HOLD_KEY) or {}
    cut = held.get("cut")
    if not cut:
        return ""
    return tr("health.Hold_cut", seconds=f"{held['held_s']:.0f}", what=tr(f"common.{cut['kind'].capitalize()}"),
              power=f"{cut['power_w']:.2f}", limit=f"{cut['limit_w']:.2f}", rating=f"{cut['rating_w']:.2f}")


def how_the_current_went(entry: Dict) -> str:
    """From what to what the current of a run went: while the tube was held at its
    point, and from there to the end of the test; empty where it was read once."""
    drift = drift_of(entry)
    if drift is None:
        return ""
    held, before = (entry.get("health") or {}).get(HOLD_KEY) or {}, gone_while_held(entry)
    return _lines(
        t("health.Drift_not_held") if before is None else t(
            "health.Drift_held", seconds=f"{held.get('held_s') or 0.0:.0f}",
            was=significant(before.was_ma), now=significant(before.now_ma)),
        t("health.Drift_told", was=significant(drift.was_ma), now=significant(drift.now_ma)))


def off_connection_text(entry: Dict) -> str:
    """The line that says a run was compared with a reference measured
    in another connection of the tube; empty for every other run."""
    measured_in = (entry.get("health") or {}).get("reference_connection")
    if not measured_in:
        return ""
    return t("health.Result_off_connection",
             plan=connection_word(
                 (entry.get("conditions") or {}).get("ug2_mode")),
             ref=connection_word(measured_in))


def reference_title(reference: Dict) -> str:
    """What the reference line calls a reference: its label, else its
    id; the baseline of a lamp — which carries neither — by its lamp."""
    named = reference.get("label") or reference.get("id")
    if named:
        return str(named)
    lamp = reference.get("lamp_id")
    return (t("health.Reference_personal_label", lamp=lamp) if lamp
            else REFERENCE_SOURCE_DATASHEET)


def bad_reference_values_text(reference: Dict) -> str:
    """The line that names the values of a reference no tube can have,
    which were taken out of it; empty for a reference without such."""
    bad = reference.get(REFERENCE_BAD_VALUES_KEY)
    if not bad:
        return ""
    return t("health.Reference_bad_values", values=t(LIST_SEPARATOR_KEY).join(
        f"{name} {value:g}" for name, value in sorted(bad.items())))


def operating_point_text(point: Dict, is_triode: bool) -> str:
    """An operating point in words: the anode, the grid and — for a
    tube that has one — the screen."""
    values = dict(ua=f"{float(point['ua']):.0f}",
                  ug1=f"{float(point['ug1']):.1f}")
    if is_triode:
        return t("health.Point_triode", **values)
    return t("health.Point_pentode", ug2=f"{float(point['ug2']):.0f}",
             **values)


def _off_the_card(entry: Dict, lamp: Optional[LampConfig]) -> Optional[Dict]:
    """The catalogue point of the tube of a run that was compared with its card
    at another one, where the record is of before its test looked at that; None
    for every other run. A card corrected since names a point a little off the
    one it had: only voltages that are others are told of."""
    health, conditions = entry.get("health") or {}, entry.get("conditions") or {}
    mode = conditions.get("ug2_mode")
    if (lamp is None or "off_reference_point" in health or compared_with(entry)[0] != REFERENCE_KIND_DATASHEET
            or mode not in (TOPOLOGY_TRIODE, TOPOLOGY_PENTODE)):
        return None         # (with the screen on the anode: ``earlier_card_notes``)
    if not all(isinstance(conditions.get(key), (int, float)) for key in REFERENCE_POINT_KEYS):
        return None
    nominal = lamp.nominal_for(mode)
    if nominal is None or _at_the_point_of(conditions, nominal):
        return None
    return {"ua": nominal.ua, "ug1": nominal.ug1, "ug2": nominal.ug2}


def off_reference_text(entry: Dict, lamp: Optional[LampConfig] = None) -> str:
    """The line that says a run was taken off the operating point of its
    reference; empty for a run at that point. A file written before the point
    was kept is told by the card of its tube (``lamp``)."""
    health = entry.get("health") or {}
    reference = _off_the_card(entry, lamp)
    if reference is None:
        reference = health.get("reference_point") if health.get("off_reference_point") else None
    conditions = entry.get("conditions") or {}
    if not isinstance(reference, dict):
        return ""
    is_triode, carried = conditions.get("ug2_mode") == TOPOLOGY_TRIODE, health.get(CARRIED_KEY)
    brought = brought_current(entry) if carried else None
    try:
        points = dict(plan=operating_point_text(conditions, is_triode), ref=operating_point_text(reference, is_triode))
        if brought is not None:
            return t("health.Result_carried_servo" if conditions.get("bias_servo") else "health.Result_carried",
                     ia_read=significant(brought.ia_read), ia=significant(brought.ia), **points)
        return warned(t("health.Result_too_far", **points)) if carried is False else t(
            "health.Result_off_reference", **points)
    except (KeyError, TypeError, ValueError):
        # a hand-edited file: the mark of the history still stands
        log.warning("Health entry carries an unreadable operating point")
        return ""


def no_reference_values_text(entry: Dict) -> str:
    """The line that says why a run carries no percentages and no index:
    the card of its tube gives no values for the connection it was
    tested in — or gives them with the screen on the anode, and the
    screen was set away from it. Empty for every other run."""
    health = entry.get("health") or {}
    if not health.get("reference_no_values_for"):
        return ""
    return reference_no_values_line(
        str(entry.get("tube_type", "")),
        health.get("reference_screen_away_v"))


def reference_no_values_line(tube: str,
                             screen_away_v: Optional[float] = None) -> str:
    """Why a catalogue reference carries no values: none for the
    connection, or — with ``screen_away_v`` — the screen set that far
    from the anode, where the card gives the connection with it on the
    anode."""
    if screen_away_v is not None:
        return t("health.Reference_screen_away", tube=tube,
                 screen=tracked_screen_text(float(screen_away_v),
                                            measured=False))
    return t("health.Reference_no_values", tube=tube)


def cathode_current_text(entry: Dict) -> str:
    """The line that says which current Ia % compares: with the screen
    tied to the anode — the current of the two together, and with a data
    sheet for the reference S and R of the two as well. Empty where the
    anode current alone is compared, and where nothing was compared."""
    health = entry.get("health") or {}
    metrics = health.get("metrics") or {}
    if not health.get("cathode_current") or metrics.get("ia_pct") is None:
        return ""
    srk = entry.get("srk") or {}
    s, r = srk.get("s_both"), srk.get("r_both")
    if health.get("cathode_slopes") and s is not None and r is not None:
        return t("health.Result_cathode_slopes", s=f"{s:.2f}", r=f"{r:.2f}")
    return t("health.Result_cathode_current")


def srk_of_another_current_text(entry: Dict) -> str:
    """The line that says at what current S, R and K of the reference were
    measured, where its servo had led it off the point both tests began at;
    empty for every other run."""
    of_ia = (entry.get("health") or {}).get("reference_srk_of_ia")
    if of_ia is None:
        return ""
    return t("health.Result_srk_of_a_servo", ia=f"{of_ia:.1f}")


def over_pa_max_text(entry: Dict, lamp: Optional[LampConfig] = None, tr: Callable[..., str] = t) -> str:
    """The line that says a run had its tube over the anode rating for
    the whole test; empty for a run within it. A file written before the
    power was kept is told by the card of its tube (``lamp``)."""
    power = recorded_power(entry, lamp)
    if power is None or not (entry.get("health") or {}).get("over_pa_max", power.over_rating):
        return ""
    return tr("health.Result_over_pa_max", pct=f"{power.pct:.0f}",
              pa=f"{power.pa_w:.2f}", pa_max=f"{power.pa_max_w:.2f}")


def brought_current_text(entry: Dict) -> str:
    """The line that says at what bias the current of a run is compared with
    its reference, where it was not read there; empty where the two biases are
    one as they are written."""
    health = entry.get("health") or {}
    brought = brought_current(entry) if health.get(COMPARED_CURRENT_KEY) else None
    if brought is None or health.get(CARRIED_KEY):      # (``off_reference_text``)
        return ""
    to, read = f"{brought.ug1:.2f}", f"{brought.ug1_read:.2f}"
    return "" if to == read else t("health.Result_ia_brought", to=to, read=read,
                                   ia=significant(brought.ia), ia_read=significant(brought.ia_read))


def _heater_and_scale(heater: float) -> Dict[str, str]:
    """The share of the heater an emission was told at beside that of its scale,
    per cent, for a text about them."""
    return dict(heater=f"{heater * PERCENT:.0f}", scale=f"{EMISSION_SCALE_HEATER * PERCENT:.0f}")


def _index_now_text(entry: Dict, lamp: Optional[LampConfig], cfg: AppConfig) -> str:
    """What the index of a run would be now, where the run was counted
    otherwise than a test counts; empty for every other run. *lamp*: the card
    of its tube."""
    now = index_as_counted_now(entry, cfg, lamp)
    if now is None:
        return ""
    result = dict(index=f"{now.index:.0f}", verdict=health_verdict_text(
        _verdict(now.index, cfg, cathode_verdict_of(entry, cfg))))
    if now.carried:
        return t("health.Index_carried", **result)
    if now.emission_heater is not None:
        return t("health.Index_of_the_emission", **_heater_and_scale(now.emission_heater), **result)
    if now.by_the_servo or now.brought is None:
        return t("health.Index_by_the_servo", **result)
    return t("health.Index_as_read", read=f"{now.brought.ug1_read:.2f}", to=f"{now.brought.ug1:.2f}", **result)


def cold_heater_text(entry: Dict, tr: Callable[..., str] = t) -> str:
    """The line that says a tube was measured on another heater than its own,
    or before it had warmed up on its own; empty for every other run. The user
    is asked before such a test, and its record is read by somebody who was
    not: "replace, 23 %"."""
    heater = recorded_heater_off(entry)
    if heater is None:
        return tr("health.Result_not_warmed") if begun_before_it_was_warm(entry) else ""
    unit = "uh_unit" if heater.by_voltage else "ih_unit"
    return tr("health.Result_heater_off", reads=format_label(unit, heater.reads),
             nominal=format_label(unit, heater.nominal), pct=f"{heater.pct:.0f}")


def emission_doubts(entry: Dict) -> List[str]:
    """Why the emission of a run is not to be taken as it stands: it was told at
    a heater its scale is not made for, its current was read before it had
    settled, its sweep was cut short."""
    health = entry.get("health") or {}
    settling = (health.get("raw") or {}).get("uh80_stabilization") or {}
    sweep = health.get("emission_sweep") or {}
    said: List[str] = []
    elsewhere = emission_told_elsewhere(entry)
    if elsewhere is not None:
        said.append(t("health.Emission_told_elsewhere", **_heater_and_scale(elsewhere)))
    if settling.get("stable") is False:
        said.append(t("health.Emission_not_settled", seconds=settling.get("elapsed_s", NO_VALUE)))
    elif any(step.get("stable") is False for step in sweep.get("curve") or []):
        said.append(t("health.Emission_sweep_not_settled"))
    if sweep.get("truncated"):
        said.append(t("health.Emission_sweep_cut"))
    return said


def cell_notes(entry: Dict, lamp: Optional[LampConfig],
               cfg: Optional[AppConfig] = None) -> Dict[int, Tuple[str, str]]:
    """By column, the mark a figure of a run is shown with and what it says:
    what the figure has to be read with. *cfg* — the weights and the scale of
    the index in force."""
    notes = {column: (EARLIER_CARD_MARK, text)
             for column, text in earlier_card_notes(entry, lamp).items()}
    now = _index_now_text(entry, lamp, cfg) if cfg is not None else ""
    if now:
        _mark, said = notes.get(COL_INDEX, ("", ""))
        notes[COL_INDEX] = (EARLIER_CARD_MARK, _lines(said, now))
    if (entry.get("health") or {}).get(CARRIED_KEY) is None and off_reference_text(entry, lamp):
        # (its index is of two points: beside the others it says nothing)
        _mark, said = notes.get(COL_INDEX, ("", ""))
        notes[COL_INDEX] = (_DOUBT_MARK, said)
    cold = cold_heater_text(entry)
    if cold:
        _mark, said = notes.get(COL_INDEX, ("", ""))
        notes[COL_INDEX] = (_DOUBT_MARK, _lines(cold, said))
    over_pa = over_pa_max_text(entry, lamp)
    if over_pa:
        notes[COL_IA] = (OVER_PA_MARK, over_pa)
    far = (drift_text(entry, cfg), hold_drift_text(entry, cfg)) if cfg is not None else ()
    gone = _lines(*far, hold_cut_text(entry))
    if gone:
        notes[COL_DRIFT] = (_DOUBT_MARK, gone)
    doubts = emission_doubts(entry)
    cathode = cathode_verdict_of(entry, cfg) if cfg is not None else EMISSION_VERDICT_NA
    if cathode in BEST_WITH_THE_CATHODE:
        # (the index has a seventh of its weight in this, and may stand high)
        doubts.insert(0, t("health.Emission_cell_verdict", verdict=emission_verdict_text(cathode),
                           most=health_verdict_text(BEST_WITH_THE_CATHODE[cathode])))
    if doubts:
        notes[COL_EMISSION] = (_DOUBT_MARK, "\n".join(doubts))
    if reserve_is_an_estimate(entry):
        notes[COL_RESERVE] = (_DOUBT_MARK, t("health.Reserve_estimate"))
    return notes


def index_may_be_compared(entry: Dict, lamps: Sequence[LampConfig],
                          cfg: Optional[AppConfig]) -> bool:
    """Whether the index of a run is of the scale a test made now would be on:
    one with a mark beside it is not. *lamps*: the cards of the tester."""
    lamp = find_lamp(lamps, str(entry.get("tube_type") or ""))
    return (isinstance((entry.get("health") or {}).get("index"), (int, float))
            and COL_INDEX not in cell_notes(entry, lamp, cfg))


def previous_test(entry: Dict, history: Sequence[Dict],
                  may_be_compared: Callable[[Dict], bool]) -> Optional[Dict]:
    """The last test of the same lamp before this one that its index may be set
    beside: of the same section, at the same operating point in the same
    connection, led to the reference current by the servo or not, against the
    same reference - an index is a share of one. (One tube gave 100 with the
    servo and 89 without it: its slopes are those of two currents.) None where
    there is none, or the index of this test is of no such scale."""
    def of_what(run: Dict) -> Tuple:
        return (lamp_key(run.get("lamp_id", "")), section_measured(run),
                _conditions_key(run), compared_with(run),
                (run.get("health") or {}).get("reference_timestamp"))

    if not may_be_compared(entry):
        return None
    when, wanted = str(entry.get("timestamp", "")), of_what(entry)
    before = [run for run in history if str(run.get("timestamp", "")) < when
              and of_what(run) == wanted and may_be_compared(run)]
    return max(before, key=lambda run: str(run.get("timestamp", "")), default=None)


def _format_cell(col: int, val: object, mark: str = "", about: bool = False) -> QTableWidgetItem:
    """Create a formatted QTableWidgetItem for the given column and value;
    ``mark`` is shown after the number without touching its sort value, and
    the sign of a figure worked out (``about``) before it."""
    if isinstance(val, (int, float)):
        # Numeric column: see ``_FormattedNumericItem`` for the Qt-quirk
        # workaround that keeps trailing zeros visible (``-7.0`` stays
        # ``-7.0``, not stripped to ``-7``) while numeric sort still
        # works.
        if col == HistoryColumn.AN:     # integer, no trailing-zero issue
            return _FormattedNumericItem(int(val), str(int(val)))
        if col in (HistoryColumn.UA, HistoryColumn.UG2):    # (read to a volt)
            text = f"{float(val):.0f}"
        elif col == HistoryColumn.UG1:
            text = f"{float(val):.1f}"
        elif col == COL_DBIAS:
            # Explicit sign: the direction IS the diagnosis (a positive
            # shift = the tube needed opening = lost current).
            text = f"{float(val):+.2f}"
        elif col in COL_PERCENTS and at_the_ceiling(float(val)):
            # limited there: the figure of the tube is that or more
            text = f"{AT_THE_CEILING_MARK}{float(val):.0f}"
        elif col in (COL_INDEX, *COL_PERCENTS):
            text = f"{float(val):.0f}"
        elif col == COL_DRIFT:
            text = change_text(float(val))
        elif col == HistoryColumn.MU_G2:
            text = f"{float(val):.1f}"
        elif col == HistoryColumn.EMISSION:
            text = f"{float(val):.3f}"
        elif col == COL_RESERVE:  # cathode reserve, % of nominal heater
            text = f"{float(val):.0f}"
        elif col == COL_SECTION_SPREAD:  # a distance, shown as the deltas
            text = f"{float(val):.1f}"
        else:
            text = f"{float(val):.2f}"
        told = f"{ESTIMATE_MARK}{text}" if about and not text.startswith(AT_THE_CEILING_MARK) else text
        item = _FormattedNumericItem(float(val), told + mark)
        item.setData(_IN_A_FILE_ROLE, text)
        if col in HIGHLIGHTED_COLUMNS:
            font = item.font()
            font.setBold(True)
            item.setFont(font)
            item.setBackground(HEALTH_HISTORY_HIGHLIGHT_BG)
        return item
    else:
        if val in (None, ""):
            # no value in this column — of numbers as of texts: a cell
            # that sorts after every value, not a string beside numbers
            item = _NoValueItem()
            item.setData(_IN_A_FILE_ROLE, "")
            return item
        text_val = str(val)
        if col == HistoryColumn.TIMESTAMP and val:
            # (shown to the minute, sorted and filed to the second)
            item = _FormattedTextItem(text_val, when_text(text_val))
            item.setData(_IN_A_FILE_ROLE, text_val)
            return item
        item = _FormattedTextItem(text_val, text_val)
        if col in _TEXT_OF_THE_USER:
            item.setToolTip(text_val)
    return item


def entry_at(table: QTableWidget, row: int) -> Optional[Dict]:
    """The record a row of the table stands for."""
    item = table.item(row, 0)
    entry = item.data(Qt.ItemDataRole.UserRole) if item else None
    return entry if isinstance(entry, dict) else None


@contextmanager
def suspended_resize_to_contents(table: QTableWidget) -> Iterator[None]:
    """Temporarily flip ResizeToContents columns to Interactive.

    ``QHeaderView.ResizeToContents`` recomputes a column's width on
    every ``setItem``/``setText`` that changes its display value — and
    the recompute scans **all** rows in that column. During bulk
    inserts or per-row updates this turns the operation O(N²) and is
    visible as a freeze on Match/Clear with 50+ entries. We flip the
    affected columns to ``Interactive`` for the duration of the bulk
    operation, then restore — Qt does a single final recompute on
    restore instead of one per row.
    """
    header = table.horizontalHeader()
    to_contents = QHeaderView.ResizeMode.ResizeToContents
    columns = [column for column in range(table.columnCount())
               if header.sectionResizeMode(column) == to_contents]
    for column in columns:
        header.setSectionResizeMode(column, QHeaderView.ResizeMode.Interactive)
    try:
        yield
    finally:
        for column in columns:
            header.setSectionResizeMode(column, to_contents)


def populate_history_table(
    table: QTableWidget,
    entries: List[Dict],
    color_fn: Optional[Callable[[Dict], Optional[QColor]]] = None,
    *,
    reserve_tooltip: str,
    lamps: Sequence[LampConfig] = (),
    cfg: Optional[AppConfig] = None,
) -> None:
    """Fill *table* rows from *entries*.

    *color_fn*: ``(entry) -> Optional[QColor]`` for verdict background.

    *lamps*: the cards of the tester, *cfg*: the configuration in force —
    what a figure has to be read with is told by a mark beside it and the
    tooltip of its cell (:func:`cell_notes`).

    The rows stand as the header of the table says: the order the user chose
    is not taken back by a test that ends.

    *reserve_tooltip*: the explanation every reserve cell carries. It
    quotes the configured sweep floor, so the caller builds it from the
    configuration in force; no default, because a translation read here
    without its values would show the placeholders raw.
    """
    with suspended_resize_to_contents(table):
        table.setSortingEnabled(False)
        table.setRowCount(len(entries))
        spreads = section_spreads(entries)
        for row, entry in enumerate(entries):
            tint = color_fn(entry) if color_fn else None
            lamp = find_lamp(lamps, str(entry.get("tube_type", "")))
            for col, item in enumerate(_cells_of_a_record(entry, lamp, spreads.get(id(entry)), cfg, reserve_tooltip)):
                # Apply verdict tint to the whole row EXCEPT the headline
                # highlight columns — those keep their own bg so Index/Ia
                # stay visually distinct on every verdict variant.
                if tint is not None and col not in HIGHLIGHTED_COLUMNS:
                    item.setBackground(tint)
                table.setItem(row, col, item)
            for extra_col in (COL_SEL, COL_GRP):
                table.setItem(row, extra_col, QTableWidgetItem())
        table.setSortingEnabled(True)
        header = table.horizontalHeader()
        table.sortByColumn(max(header.sortIndicatorSection(), 0), header.sortIndicatorOrder())


def _cells_of_a_record(entry: Dict, lamp: Optional[LampConfig], spread: Optional[float],
                       cfg: Optional[AppConfig], reserve_tooltip: str) -> Iterator[QTableWidgetItem]:
    """The cells of a record, one after another, each with what its figure has
    to be read with: in its tooltip, and what a mark stands for in the role a
    file takes it from."""
    notes, about, elsewhere = cell_notes(entry, lamp, cfg), about_columns(entry), off_reference_text(entry, lamp)
    for col, val in enumerate(extract_row_values(entry, spread, lamp)):
        mark, note = notes.get(col, ("", ""))
        item = _format_cell(col, val, mark, about=col in about)
        told = _lines(elsewhere, note) if col in (COL_INDEX, *about) else note
        if col == HistoryColumn.TIMESTAMP:
            item.setData(Qt.ItemDataRole.UserRole, entry)
        elif col == COL_DRIFT:
            told = _lines(note, how_the_current_went(entry))
        elif col == COL_REF:
            note = _lines(elsewhere, off_connection_text(entry), recorded_hold_text(entry))
            told = _lines(item.toolTip(), note)
        elif col == COL_IA_PCT:
            told = _lines(told, brought_current_text(entry))
        elif col == COL_DBIAS and isinstance(val, (int, float)):
            told = _where_the_servo_measured(entry) or note
        elif col == COL_RESERVE and isinstance(val, (int, float)):
            if recorded_reserve(entry)[1]:
                # The knee lies below the swept range: the value
                # is a LOWER BOUND on the reserve, not the knee.
                at_least = f"{AT_LEAST_MARK}{float(val):.0f}"
                item = _FormattedNumericItem(float(val), at_least + mark)
                item.setData(_IN_A_FILE_ROLE, at_least)
            # Interpretation hint: bands are engineering guides
            # derived from the Miram-curve sources, not factory
            # thresholds — the tooltip says so.
            told = _lines(note, reserve_tooltip)
        if told:
            item.setToolTip(told)
        if note:
            item.setData(_NOTE_ROLE, note)
        yield item


def _where_the_servo_measured(entry: Dict) -> str:
    """The Ug1 column shows the PLAN bias (the matching
    protocol); hover reveals where the servo actually
    measured and what the tube gave at the plan point. "" - it did not say."""
    health = entry.get("health") or {}
    actual = (health.get("bias_servo") or {}).get("ug1")
    if not isinstance(actual, (int, float)):
        return ""
    tip = t("health.Dbias_tooltip", ug1=f"{actual:.2f}")
    # (the current the percentage is of)
    brought = brought_current(entry) if health.get(COMPARED_CURRENT_KEY) else None
    plan_ma = brought.ia if brought is not None else (health.get("raw") or {}).get("ia_plan_ma")
    plan_pct = (health.get("metrics") or {}).get("ia_plan_pct")
    if isinstance(plan_ma, (int, float)) and isinstance(plan_pct, (int, float)):
        mark = AT_THE_CEILING_MARK if at_the_ceiling(plan_pct) else ""
        figures = dict(ia=f"{plan_ma:.1f}", pct=f"{mark}{plan_pct:.0f}")
        tip += "\n" + (t("health.Dbias_tooltip_carried", read=f"{brought.ia_read:.1f}", **figures)
                       if brought is not None and health.get(CARRIED_KEY) else t("health.Dbias_tooltip_plan", **figures))
    return _lines(tip, brought_current_text(entry))


def _lines(*texts: str) -> str:
    """Those of the texts there are, one under another."""
    return "\n".join(filter(None, texts))


def build_match_entry_info(result: MatchResult) -> Dict[Tuple[str, str], Tuple[int, float]]:
    """Build a lookup from (lamp_id, timestamp) -> (group_number, delta).

    Group number 0 means unmatched.
    """
    info: Dict[Tuple[str, str], Tuple[int, float]] = {}
    for g in result.groups:
        for rec in g.records:
            for row in _rows_of(rec):
                info[row] = (g.number, g.delta)
    for rec in result.unmatched:
        for row in _rows_of(rec):
            info[row] = (0, 0.0)
    return info


def _rows_of(record: TubeRecord) -> List[Tuple[str, str]]:
    """(lamp_id, timestamp) of every table row a record of a match
    stands for: a tube matched by both sections, or by their mean, is
    two measurements."""
    return [(part.lamp_id, part.timestamp)
            for part in measurements_of(record)]


def anchor_rows(result: MatchResult) -> Set[Tuple[str, str]]:
    """(lamp_id, timestamp) of the rows of the anchor of a similar match:
    an anchor taken as the whole tube — by both sections or by their
    mean — is two measurements, and both rows are the reference."""
    if result.mode != MATCH_MODE_SIMILAR or result.anchor is None:
        return set()
    return set(_rows_of(result.anchor))


def build_match_active(result: MatchResult) -> Set[Tuple[str, str]]:
    """(lamp_id, timestamp) of every row participating in the match:
    group members, unmatched pool members and the similar-mode anchor.

    Row identity, not one-slot-per-lamp: a lamp_id-keyed dict made
    twin-anode records of one lamp (and the anchor vs its own candidate
    twin) evict each other, dimming rows that DID participate.
    """
    active: Set[Tuple[str, str]] = set()
    for g in result.groups:
        for rec in g.records:
            active.update(_rows_of(rec))
    for rec in result.unmatched:
        active.update(_rows_of(rec))
    if result.anchor is not None:
        active.update(_rows_of(result.anchor))
    return active


def mark_the_match(table: QTableWidget, result: MatchResult, taken: Set[Tuple[str, str]],
                   color_fn: Callable[[Dict], Optional[QColor]]) -> None:
    """The two columns of a match and the colours of its rows. *taken* - the
    rows that take part in it; the others are dimmed. *color_fn* - the tint of
    the verdict of a test, which the table is filled with."""
    groups, references = build_match_entry_info(result), anchor_rows(result)
    with QSignalBlocker(table):
        table.setSortingEnabled(False)
        for row in range(table.rowCount()):
            entry = entry_at(table, row)
            if entry is None:
                continue
            record = (str(entry.get("lamp_id", "")), str(entry.get("timestamp", "")))
            group, is_taken = groups.get(record), record in taken
            _wash(table, row, color_fn(entry))
            mark = QTableWidgetItem(TAKEN_MARK if is_taken else "")
            mark.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            table.setItem(row, COL_SEL, mark)
            table.setItem(row, COL_GRP, _group_cell(result, group, record in references))
            if group is not None and is_taken:
                number = group[0]
                color = (HEALTH_MATCH_GROUP_COLORS[(number - 1) % len(HEALTH_MATCH_GROUP_COLORS)] if number > 0
                         else HEALTH_MATCH_UNMATCHED_BG)
                for item in _cells_of(table, row):
                    item.setBackground(color)
            elif not is_taken and taken:
                for item in _cells_of(table, row):
                    item.setForeground(HEALTH_MATCH_INACTIVE_FG)
    table.setSortingEnabled(True)


def _cells_of(table: QTableWidget, row: int) -> List[QTableWidgetItem]:
    return [item for item in (table.item(row, column) for column in range(table.columnCount())) if item]


def _wash(table: QTableWidget, row: int, tint: Optional[QColor]) -> None:
    """Off with the colours of the match before, which would add up from one
    to the next, and back to the tint of the verdict."""
    for column in range(table.columnCount()):
        item = table.item(row, column)
        if item is None:
            continue
        item.setData(Qt.ItemDataRole.ForegroundRole, None)
        if column in HIGHLIGHTED_COLUMNS:
            continue        # headline cells keep their own bg
        if tint is not None:
            item.setBackground(tint)
        else:
            item.setData(Qt.ItemDataRole.BackgroundRole, None)


def _group_cell(result: MatchResult, group: Optional[Tuple[int, float]],
                is_reference: bool) -> QTableWidgetItem:
    """The number of the group and its Δ; a sort goes by the number, and in a
    ranking by the Δ. Rows without either stand last."""
    number, delta = group if group is not None else (0, 0.0)
    if is_reference:
        # The reference row of "Find similar": mark it and sort it
        # to the top — without a marker it reads as an inactive row.
        cell = _FormattedNumericItem(-1.0, BEST_MARK)
    elif number <= 0:
        cell = _FormattedNumericItem(float("inf"), NO_VALUE if group is not None else "")
    elif result.mode == MATCH_MODE_SIMILAR:
        cell = _FormattedNumericItem(delta, f"#{number} ({delta:.1f}){BEST_MARK if number == 1 else ''}")
    else:
        best = BEST_MARK if number == result.groups[0].number else ""
        cell = _FormattedNumericItem(number, f"{number} ({delta:.1f}){best}")
    cell.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
    if number > 0:
        cell.setForeground(DELTA_QUALITY_COLOR_MAP.get(delta_quality(delta), HEALTH_MATCH_DELTA_POOR))
    return cell


def matching_condition_sets(
    entries: List[Dict],
    tube_mode: str,
    protocol: str = DEFAULT_MATCHING_PROTOCOL,
) -> List[Tuple[tuple, int]]:
    """The sets of conditions tubes of one connection can be matched
    under, each with the number of lamps it holds — the most numerous
    first; of equals, the one measured last.

    Tubes are matched within one such set: a current at another
    operating point is another number. A set is what ``protocol`` pools
    — read off ``lm19.tube_matching._conditions_compatible``, the test
    the matching itself applies: strict keeps runs with and without the
    bias servo apart; shared bias pools both at one operating point, so
    a point measured both ways is ONE set, its servo flag
    ``SERVO_AND_FIXED``; individual bias pools servo runs only, so a
    point measured without the servo is no set. A set offered by another
    rule than the one the match runs by holds other lamps than it says.
    The key of a set is a key of conditions — the operating point and
    the servo flag of what the set holds (``servo_of_pool``).
    """
    lamps: Dict[tuple, Set[str]] = {}
    newest: Dict[tuple, str] = {}
    for entry in entries:
        key = _conditions_key(entry)
        if key[_MODE_OF_THE_CONDITIONS] != tube_mode:
            continue
        lamps.setdefault(key, set()).add(lamp_key(entry.get("lamp_id", "")))
        newest[key] = max(newest.get(key, ""),
                          str(entry.get("timestamp", "")))
    pools: Dict[frozenset, tuple] = {}
    for wanted in lamps:
        members = frozenset(key for key in lamps
                            if _conditions_compatible(key, wanted, protocol))
        if members:
            pools[members] = (wanted[:SERVO_OF_THE_KEY]
                              + (servo_of_pool(members),))
    sets = [(pool_key,
             len(set().union(*(lamps[key] for key in members))),
             max(newest[key] for key in members))
            for members, pool_key in pools.items()]
    return [(pool_key, count) for pool_key, count, _latest in sorted(
        sets, key=lambda item: (item[1], item[2]), reverse=True)]


def build_matching_conditions(
    entries: List[Dict],
    tube_mode: str,
    chosen: Optional[tuple] = None,
    protocol: str = DEFAULT_MATCHING_PROTOCOL,
) -> Optional[tuple]:
    """The conditions the tubes of ``entries`` are matched under: the
    set of ``protocol`` (``matching_condition_sets``) that pools what
    ``chosen`` pools, when measurements of this connection hold one;
    else the set most lamps were measured under.

    Returns ``(ua, ug1, ug2, tube_mode, bias_servo)`` or None — the same
    shape as ``lm19.tube_matching._conditions_key``, which the matching
    compares against this tuple (``_conditions_compatible``). A shape
    drift between the two silently empties every match pool.

    The set is the one of ``entries``: under shared bias the point
    chosen in the panel may be measured both ways in the history and
    one way among selected rows, and the match then says the one way.

    The pool is not the conditions of whatever row happens to stand
    first in the table: sorted another way the same history gave another
    pool, down to a single lamp.
    """
    sets = matching_condition_sets(entries, tube_mode, protocol)
    if not sets:
        return None
    if chosen is not None:
        wanted = tuple(chosen)
        for key, _lamps in sets:
            if _conditions_compatible(key, wanted, protocol):
                return key
    return sets[0][0]


def indexes_of_one_scale(entries: Sequence[Dict], may_be_compared: Callable[[Dict], bool],
                         keep: Optional[Tuple[Optional[str], Optional[str]]] = None) -> List[Dict]:
    """The tests a match by the best index chooses from. Of a tube with a test
    whose index may be set beside another's those alone, in the same section
    and at the same conditions: one counted from a card since put right was
    the best of them for its reference alone. *keep* - the ID and the moment of
    a test asked about by itself."""
    def of_what(entry: Dict) -> Tuple:
        return lamp_key(entry.get("lamp_id", "")), section_measured(entry), _conditions_key(entry)

    sound = {id(entry) for entry in entries if may_be_compared(entry)}
    told = {of_what(entry) for entry in entries if id(entry) in sound}
    return [entry for entry in entries if id(entry) in sound or of_what(entry) not in told
            or (str(entry.get("lamp_id", "")), str(entry.get("timestamp", ""))) == keep]


def format_match_groups_text(result: MatchResult, group_label: str = "Group",
                             unmatched_label: str = "Unmatched") -> List[str]:
    """Build human-readable lines from a MatchResult.

    Returns list of formatted strings, one per group + unmatched section —
    the names of it, and why each of them is there.
    """
    lines = []
    ranked = result.anchor is not None
    if ranked and result.groups:
        lines.append(t("health.match_Summary_similar",
                       anchor=result.anchor.lamp_id,
                       count=len(result.groups),
                       best=f"{result.groups[0].delta:.1f}"))
    for g in result.groups:
        ids = ", ".join(r.lamp_id for r in g.records)
        # shared_bias protocol: the predicted quiescent-current imbalance
        # rides along - it shaped the selection, so the copied text
        # carries it too (method visibility).
        diq = g.iq_imbalance_ma
        diq_part = f", \u03b4Iq\u2248{diq:.1f} mA" if diq is not None else ""
        # tubes compared section by section: the delta is that of the
        # worse section, and the copied text says both
        by_section = section_deltas_text(g.section_deltas)
        sections_part = f"; {by_section}" if by_section else ""
        lines.append(
            f"{f'#{g.number}' if ranked else f'{group_label} {g.number}'} "
            f"({delta_words(g.delta, g.doubt)}{diq_part}{sections_part}): {ids}")
    lines.extend(warned(line) for line in hold_lines(result))
    if result.unmatched:
        ids = ", ".join(r.lamp_id for r in result.unmatched)
        lines.append(f"{unmatched_label}: {ids}")
        lines.extend(f"  {line}" for line in left_lines(result)
                     if line != ids)
    return lines


def format_match_csv_rows(result: MatchResult) -> List[List[str]]:
    """Build CSV rows from a MatchResult.

    Returns list of rows (each a list of strings), WITHOUT header.
    Columns: Group, Lamp ID, Mfg, Ia, S, R, Δ, how much Δ may be off, δIq, An,
    Note. The δIq
    column is always present for a stable schema; it carries a value only
    for shared_bias-protocol groups and "—" otherwise. A row holds the
    figures that were compared: a tube matched section by section gives
    a row per section, a tube matched as the mean of its sections — one
    row of the mean, its An naming both. The note says why a tube is in no
    group, and what has to be known of its figures (``record_notes``). Of a
    ranking the tube the others stand against comes first, marked.
    """
    def _mfg(rec: TubeRecord) -> str:
        return str((rec.entry or {}).get("mfg_date") or "")

    def _figures(rec: TubeRecord, group: str, delta: str, doubt: str, diq: str,
                 why: str = "") -> List[List[str]]:
        shown = rec.sections or (rec,)
        return [[group, part.lamp_id, _mfg(part),
                 figure_text(part.ia, 2), figure_text(part.s, 3),
                 figure_text(part.r, 1), delta, doubt, diq, sections_named(part),
                 BETWEEN_NOTES.join(
                     ([why] if why else []) + record_notes(part))]
                for part in shown]

    rows = []
    if result.anchor is not None:
        rows.extend(_figures(result.anchor, BEST_MARK, NO_VALUE, NO_VALUE, NO_VALUE,
                             t("common.match_Ranked_against")))
    for g in result.groups:
        diq_str = NO_VALUE if g.iq_imbalance_ma is None else f"{g.iq_imbalance_ma:.1f}"
        for rec in g.records:
            rows.extend(_figures(rec, str(g.number), f"{g.delta:.1f}", f"{g.doubt:.1f}",
                                 diq_str, hold_doubt(result, g)))
    for rec, why in left_with_reasons(result):
        rows.extend(_figures(rec, NO_VALUE, NO_VALUE, NO_VALUE, NO_VALUE,
                             left_reason(result, why)))
    return rows


def rows_for_a_file(table: QTableWidget, selected_only: bool = False) -> List[List[str]]:
    """The history as a table of figures, its header first; empty without rows
    to give. A cell holds the figure alone - a mark beside it made a text of a
    current - a moment is whole, and what is not there is empty; what the marks
    say stands in a column of its own, the last. The columns of a match are
    there while there is one."""
    rows = _rows_to_give(table, selected_only)
    if not rows:
        return []
    columns = [c for c in range(table.columnCount())
               if c not in (COL_SEL, COL_GRP) or not table.isColumnHidden(c)]
    header = {c: _text_of(table.horizontalHeaderItem(c)) for c in columns}

    def figure(item: Optional[QTableWidgetItem]) -> str:
        held = item.data(_IN_A_FILE_ROLE) if item is not None else None
        return _text_of(item) if held is None else in_one_cell(str(held))

    def told(row: int) -> str:
        notes = {c: item.data(_NOTE_ROLE) for c in columns for item in (table.item(row, c),) if item is not None}
        return BETWEEN_NOTES.join(f"{header[c]}: {in_one_cell(note)}" for c, note in notes.items() if note)

    return [[*header.values(), t("health.col_Note")],
            *([*(figure(table.item(r, c)) for c in columns), told(r)] for r in rows)]


def _rows_to_give(table: QTableWidget, selected_only: bool) -> List[int]:
    """(Filters hide rows: an export of "the table" must match what the user
    sees, not resurrect filtered-out measurements.)"""
    return (rows_selected_in_sight(table) if selected_only
            else [r for r in range(table.rowCount()) if not table.isRowHidden(r)])


def _text_of(item: Optional[QTableWidgetItem]) -> str:
    return in_one_cell(item.text()) if item else ""


def table_rows(table: QTableWidget, selected_only: bool = False) -> List[List[str]]:
    """The texts of a table, a list of cells per row, its header first;
    empty for a table without rows to give.

    A cell is one piece of text on one line: a tab or a line break pasted
    into a name is a blank here. Joined into lines and split again, a row
    with such a name was a cell longer than the header."""
    rows = _rows_to_give(table, selected_only)
    if not rows:
        return []
    columns = range(table.columnCount())
    return [[_text_of(table.horizontalHeaderItem(c)) for c in columns],
            *([_text_of(table.item(r, c)) for c in columns] for r in rows)]


def table_to_tsv(
    table: QTableWidget,
    selected_only: bool = False,
) -> Tuple[List[str], int]:
    """Extract rows from a QTableWidget as TSV lines.

    Returns ``(lines_with_header, data_row_count)``.
    """
    rows = table_rows(table, selected_only)
    return ["\t".join(cells) for cells in rows], max(len(rows) - 1, 0)
