"""The tubes of a history matched: what the Match panel asks for is run over the
records of the history, and the match is marked among them, copied and written
out."""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Set, Tuple

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from app.export_manager import EXPORT_ERRORS, failure_text, save_table_csv
from app.health_history import (
    COL_SEL, build_match_active, build_matching_conditions, entry_at, format_match_csv_rows,
    format_match_groups_text, index_may_be_compared, indexes_of_one_scale, matching_condition_sets,
)
from app.health_history_table import Record, record_of
from app.match_panel import (
    MATCH_SOURCE_ALL, MATCH_SOURCE_SELECTED, MATCH_SOURCE_VISIBLE, MatchPanel,
)
from app.match_words import empty_reason_lines
from app.report_sections import SECTION_CERT_CONDITIONS, SECTION_CERT_METRICS, SECTION_CERT_PLOT
from i18n_setup import t
from lm19.config import find_lamp
from lm19.constants import TOPOLOGY_PENTODE
from lm19.health_refs import section_measured
from lm19.io_utils import lamp_key
from lm19.tube_matching import (
    ANCHOR_ERR_INCOMPATIBLE,
    ANCHOR_ERR_NOT_CHOSEN,
    ANCHOR_ERR_NOT_FOUND,
    ANCHOR_ERR_OTHER_SECTION,
    MATCH_MODE_GROUPS,
    MATCH_MODE_SIMILAR,
    MATCH_USE_BEST,
    SECTION_OF_MODE,
    SERVO_OF_THE_KEY,
    MatchResult,
    _conditions_compatible,
    _conditions_key,
    match_tubes,
    servo_of_pool,
    without_the_gone,
)

if TYPE_CHECKING:
    from app.app_context import AppContext
    from app.health_history_table import HealthHistory
    from app.match_panel import MatchSettings

log = logging.getLogger(__name__)

# ── module local constants ──
# Anchor-error code -> i18n key. A bijection with the registry is pinned
# (lm19.tube_matching.MATCH_ANCHOR_ERRORS).
ANCHOR_ERROR_KEYS = {
    ANCHOR_ERR_NOT_CHOSEN: "health.match_Anchor_not_chosen",
    ANCHOR_ERR_NOT_FOUND: "health.match_Anchor_missing",
    ANCHOR_ERR_INCOMPATIBLE: "health.match_Anchor_incompatible",
    ANCHOR_ERR_OTHER_SECTION: "health.match_Anchor_other_section",
}


def _connection_of(entry: Dict) -> str:
    return (entry.get("conditions") or {}).get("ug2_mode", TOPOLOGY_PENTODE)


@dataclass(frozen=True)
class Anchor:
    """What the others are ranked against."""
    lamp_id: str
    # a twin-triode's An2 row must not anchor on the lamp's An1 record
    an: int
    # the moment of the one measurement asked for; None - the latest or the
    # best of the lamp, as the panel says
    timestamp: Optional[str] = None


class HealthMatching(QObject):
    """One match at a time, of the history the table shows. It holds no longer
    than the records it was made of."""

    # its panel is what the user is to look at now
    called = Signal()

    def __init__(self, ctx: AppContext, history: HealthHistory, get_tube_type: Callable[[], str]) -> None:
        super().__init__()
        self._ctx = ctx
        self._history = history
        self._get_tube_type = get_tube_type
        self.result: Optional[MatchResult] = None
        # Rows participating in the current match, by row identity
        # (lamp_id, timestamp). Rebuilt from every match result.
        self.taken: Set[Record] = set()
        # The tube type whose history the match was run on.
        self._tube = ""
        # The measurements of its pool, by the same identity, and the words
        # for whose they were: what the line above the settings counts.
        self._pool: List[Record] = []
        self._source = ""
        # User's measurement picks: (lamp_key, an) -> timestamp pinned
        # via the Sel column. Survives recalculation — it is an INPUT of
        # the match (entries are pre-filtered to honour it), never rebuilt
        # from the result.
        self.picks: Dict[Tuple[str, int], str] = {}
        self.anchor: Optional[Anchor] = None

        cfg = ctx.get_app_config()
        self.panel = MatchPanel()
        self.panel.set_algorithm(cfg.health_matching_algorithm)
        self.panel.grouping.set_rule(cfg.health_matching_group_rule)
        self.panel.set_protocol(cfg.health_matching_protocol)
        self.panel.calculate_requested.connect(self._match_as_set)
        self.panel.clear_requested.connect(self._clear)
        self.panel.tube_mode_combo.currentIndexChanged.connect(self._offer_the_conditions)
        # what a set of conditions holds follows the protocol
        self.panel.protocol_combo.currentIndexChanged.connect(self._offer_the_conditions)
        self.panel.hide_inactive_cb.toggled.connect(history.hide_the_rest)
        self.panel.copy_btn.clicked.connect(self._copy)
        self.panel.export_btn.clicked.connect(self._export_csv)
        self.panel.certificate_btn.clicked.connect(self._export_certificate)
        history.table.cellClicked.connect(self._on_cell_clicked)
        history.read.connect(self._keep_to_the_records)
        history.filled.connect(self._offer_the_connections)

    # ── what is matched ──

    def find_similar(self, entry: Dict, *, this_measurement: bool = False) -> None:
        """Rank the others against the lamp of this entry.

        ``this_measurement=False`` (default) anchors on the lamp's latest/best
        measurement; ``True`` anchors on the SPECIFIC clicked measurement.
        """
        self.anchor = Anchor(str(entry.get("lamp_id", "")), section_measured(entry),
                             str(entry.get("timestamp", "")) if this_measurement else None)
        self.panel.set_similar_mode()
        self.called.emit()
        # Auto-detect tube mode from the anchor entry
        connection = _connection_of(entry)
        self.panel.take_mode(connection)     # the weights are those of a connection
        self.run(replace(self.panel.get_config(), tube_mode=connection))

    def _match_as_set(self, config: MatchSettings) -> None:
        """Match as the panel is set, asked by one of its buttons. A ranking
        is made around the lamp whose row is selected."""
        if config.mode == MATCH_MODE_SIMILAR:
            self._anchor_on_the_selected_lamp()
        self.run(config)

    def _anchor_on_the_selected_lamp(self) -> None:
        """Rank around the lamp of the selected row. With no row selected, or
        rows of several lamps, the one asked about before stays — and with
        none asked about the match says that it wants to know. A measurement
        that was asked about by itself stays the one while its row is it."""
        chosen = self._history.entries_selected()
        if len({lamp_key(entry.get("lamp_id", "")) for entry in chosen}) != 1:
            return
        lamp_id, when = record_of(chosen[0])
        if self.anchor is None or (self.anchor.lamp_id, self.anchor.timestamp) != (lamp_id, when):
            self.anchor = Anchor(lamp_id, section_measured(chosen[0]))

    def _on_cell_clicked(self, row: int, col: int) -> None:
        """Sel-column click: pin/unpin this measurement for its lamp+anode.

        The pick lands in ``picks`` (an INPUT of the match — entries
        are pre-filtered to honour it) and the match re-runs. Clicking the
        already-pinned row unpins it (back to latest/best).
        """
        entry = entry_at(self._history.table, row)
        if col != COL_SEL or self.result is None or entry is None or not entry.get("lamp_id"):
            return
        lamp_id, when = record_of(entry)
        lamp = (lamp_key(lamp_id), section_measured(entry))
        if self.picks.get(lamp) == when:
            del self.picks[lamp]
        else:
            self.picks[lamp] = when
        self.run(self.panel.get_config())

    def entries_of(self, source: str = MATCH_SOURCE_ALL) -> List[Dict]:
        """The measurements of one of ``MATCH_SOURCES`` — every entry of the
        history, the rows the filters leave in sight, the rows selected."""
        if source == MATCH_SOURCE_SELECTED:
            return self._history.entries_selected()
        if source == MATCH_SOURCE_VISIBLE:
            return self._history.entries_in_sight()
        return list(self._history.shown)

    def as_picked(self, entries: List[Dict], keep: Optional[Record] = None) -> List[Dict]:
        """Honour the user's measurement picks by pre-filtering *entries*.

        For each pinned (``lamp_key``, an) -> timestamp, the lamp's OTHER
        entries sharing the picked entry's conditions key are dropped, so
        ``match_tubes``'s latest/best selector trivially picks the pinned
        one. Entries in other pools stay — a pick acts within its pool
        only. A stale pick (entry no longer present) is ignored with a
        warning. *keep* — (lamp_id, timestamp) of an explicit
        similar-mode anchor, never dropped.
        """
        def is_of(entry: Dict, lamp: Tuple[str, int]) -> bool:
            return (lamp_key(entry.get("lamp_id", "")), section_measured(entry)) == lamp

        left = list(entries)
        for lamp, when in self.picks.items():
            picked = next((entry for entry in left
                           if is_of(entry, lamp) and str(entry.get("timestamp", "")) == when), None)
            if picked is None:
                log.warning("Measurement pick (%s, an%d) -> %s no longer matches "
                            "any entry — ignored", *lamp, when)
                continue
            key = _conditions_key(picked)
            left = [entry for entry in left
                    if entry is picked or record_of(entry) == keep
                    or not is_of(entry, lamp) or _conditions_key(entry) != key]
        return left

    # ── the match ──

    def run(self, config: MatchSettings) -> None:
        """Execute matching with given config and update table."""
        entries = self.entries_of(config.source)
        self._tube = self._get_tube_type()
        self._source = {
            MATCH_SOURCE_VISIBLE: t("health.match_Source_filtered", count=len(entries)),
            MATCH_SOURCE_SELECTED: t("health.match_Source_selected", count=len(entries)),
        }.get(config.source, "")
        self._pool = []
        if not entries:
            self._nothing_to_match()
            return
        config = self._of_a_connection_there_is(config, entries)

        anchor = self.anchor if config.mode == MATCH_MODE_SIMILAR else None
        # An explicit "this measurement" anchor is exempt from the picks —
        # the click names an exact entry and must win over a pick on the
        # same lamp.
        keep = (anchor.lamp_id, anchor.timestamp) if anchor and anchor.timestamp is not None else None
        entries = self.as_picked(entries, keep=keep)
        cfg = self._ctx.get_app_config()
        if config.use == MATCH_USE_BEST:
            entries = indexes_of_one_scale(
                entries, lambda entry: index_may_be_compared(entry, self._ctx.get_lamps() or [], cfg), keep)

        # the pool is the one chosen in the panel — and, where nothing of
        # it is among these entries, the one most of their lamps share
        conditions = build_matching_conditions(
            entries, config.tube_mode, chosen=config.conditions, protocol=config.protocol)
        self.result = match_tubes(
            entries,
            mode=config.mode,
            group_size=config.group_size,
            use=config.use,
            sections=config.sections,
            weights=config.weights,
            max_delta=config.max_delta,
            conditions=conditions,
            anchor_lamp_id=anchor.lamp_id if anchor else None,
            anchor_timestamp=anchor.timestamp if anchor else None,
            anchor_an=anchor.an if anchor else None,
            algorithm=config.algorithm,
            rule=config.rule,
            protocol=config.protocol,
            max_iq_imbalance_pct=cfg.health_matching_max_iq_imbalance_pct,
            bias_adjust_range_pct=cfg.health_matching_bias_adjust_range_pct,
            # (the rows left out of the match, too, tell how well a tube repeats)
            history=self.entries_of(),
        )
        self.taken = build_match_active(self.result)
        self._say_the_pool(entries, self.result.conditions_used or conditions, config.protocol)
        self._say_the_result(config)
        self._history.show_the_match(self.result, self.taken)

    def _nothing_to_match(self) -> None:
        """No row is selected, or none is in sight: said in words, and
        the marks and the groups of the match before go."""
        self.result = MatchResult(mode=MATCH_MODE_GROUPS, groups=[], unmatched=[])
        self.taken = set()
        self.panel.set_info(0, 0, self._source)
        self.panel.set_result(self.result, [t("health.match_No_data")])
        self._history.show_the_match(self.result, self.taken)

    def _of_a_connection_there_is(self, config: MatchSettings, entries: List[Dict]) -> MatchSettings:
        """The config with the connection the match is of."""
        asked = config.tube_mode or self.panel.tube_mode_combo.currentData()
        connections = Counter(map(_connection_of, entries))
        if asked in connections:
            return replace(config, tube_mode=asked)
        # none of the rows asked for is of the connection the panel is set
        # to: the match is of theirs, by the weights and the conditions of
        # that one, and the panel says so
        config = replace(config, tube_mode=connections.most_common(1)[0][0])
        if asked:
            self.panel.take_mode(config.tube_mode)
            now_set = self.panel.get_config()
            config = replace(config, weights=now_set.weights, conditions=now_set.conditions)
        return config

    def _say_the_pool(self, entries: List[Dict], used: Optional[Tuple], protocol: str) -> None:
        """The pool the match ACTUALLY ran on (similar mode may switch to
        the anchor's conditions — possibly another ug2_mode, so the
        count runs over ALL pick-filtered entries, keyed by the used
        tuple): the label must not promise lamps the pool never
        admitted."""
        in_pool = [entry for entry in entries if used is not None
                   and _conditions_compatible(_conditions_key(entry), used, protocol)]
        self._pool = [record_of(entry) for entry in in_pool]
        self._say_what_was_matched()
        if used:
            # the servo flag of what the pool held
            # — under shared bias the pool of an anchor's servo run holds the
            # fixed-bias runs of its point too
            self.panel.set_conditions(
                *used[:SERVO_OF_THE_KEY],
                servo=servo_of_pool(map(_conditions_key, in_pool)) if in_pool else used[SERVO_OF_THE_KEY])

    def _say_the_result(self, config: MatchSettings) -> None:
        # a result without a group says what kept the tubes apart, with
        # the figures this match ran with
        cfg = self._ctx.get_app_config()
        self.panel.set_result(self.result, empty_reason_lines(
            self.result, group_size=config.group_size, max_delta=config.max_delta,
            iq_limit_pct=cfg.health_matching_max_iq_imbalance_pct,
            bias_limit_pct=cfg.health_matching_bias_adjust_range_pct,
            one_section=config.sections in SECTION_OF_MODE))
        error = self.result.anchor_error
        if error is None:
            return
        if error not in ANCHOR_ERROR_KEYS:
            log.warning("Unknown anchor error code: %r", error)
            error = ANCHOR_ERR_NOT_FOUND
        self.panel.summary_info.setText(t(ANCHOR_ERROR_KEYS[error], menu=t("health.ctx_Find_similar")))

    def _say_what_was_matched(self) -> None:
        """The lamps of the match and the measurements of its pool — one lamp
        measured on two sections is one."""
        self.panel.set_info(len({lamp_key(lamp) for lamp, _when in self.taken}), len(self._pool), self._source)

    # ── the history it is of ──

    def _keep_to_the_records(self) -> None:
        """A match holds no longer than the records it was made of: a group
        that lost one is no group, and with nothing left there is no match —
        a list of lamps that are gone would go on to the certificate. So do a
        measurement picked for the match, and the lamp it is ranked around."""
        there = {record_of(entry) for entry in self._history.entries}
        lamps = {(lamp_key(lamp), when) for lamp, when in there}
        self.picks = {lamp: when for lamp, when in self.picks.items() if (lamp[0], when) in lamps}
        if self.anchor is not None:
            if lamp_key(self.anchor.lamp_id) not in {lamp for lamp, _when in lamps}:
                self.anchor = None
            elif (self.anchor.lamp_id, self.anchor.timestamp) not in there:
                self.anchor = replace(self.anchor, timestamp=None)
        if self.result is None:
            return
        left = without_the_gone(self.result, lambda record: (record.lamp_id, record.timestamp) in there)
        if left is self.result:
            return
        if left is None:
            self.forget()
            return
        self.result, self.taken = left, build_match_active(left)
        self._pool = [record for record in self._pool if record in there]
        self._say_what_was_matched()
        self.panel.set_result(left)
        self._history.take_the_match(left, self.taken, keep_the_group=True)

    def on_tube_changed(self, tube_type: str) -> None:
        """Its groups are of lamps the history of another tube does not hold: a
        filter by one of them left that history empty."""
        if self.result is not None and tube_type != self._tube:
            self.forget()

    def _offer_the_connections(self) -> None:
        """Offer the panel the connections of the history; of a tube
        without any it offers nothing."""
        lamps: Dict[str, Set[str]] = {}
        for entry in self._history.shown:
            lamps.setdefault(_connection_of(entry), set()).add(lamp_key(entry.get("lamp_id", "")))
        first = _connection_of(self._history.shown[0]) if self._history.shown else ""
        self.panel.set_available_modes({mode: len(ids) for mode, ids in lamps.items()}, first)
        self._offer_the_conditions()

    def _offer_the_conditions(self) -> None:
        """Offer the panel the sets of conditions the lamps of the
        history were measured under in the connection chosen there — the
        one most lamps were measured under first."""
        mode = self.panel.tube_mode_combo.currentData()
        self.panel.set_condition_sets(
            matching_condition_sets(self._history.shown, mode, self.panel.protocol()) if mode else [])

    def _clear(self) -> None:
        self.forget()
        # Restore original colors on next reload
        self._history.reload()

    def forget(self) -> None:
        """Back to no match: its marks, its groups in the filter, its
        picks and its anchor. The rows keep their colours until the
        table is filled anew, which is the caller's to ask for."""
        self.result, self.taken, self.picks, self.anchor = None, set(), {}, None
        self.panel.set_result(None)
        self._history.take_the_match(None, self.taken)

    # ── what goes out of it ──

    def _copy(self) -> None:
        """Copy match groups to clipboard as text."""
        if self.result:
            QApplication.clipboard().setText("\n".join(format_match_groups_text(
                self.result,
                group_label=t("health.match_Group_prefix"),
                unmatched_label=t("health.match_Unmatched_label"),
            )))

    def _export_csv(self) -> None:
        """Export match groups to CSV."""
        if self.result:
            header = [t("health.match_Group_prefix"), t("health.col_Lamp_ID"), t("common.col_Mfg"),
                      "Ia (mA)", "S (mS)", "R (kΩ)", "Δ (%)", "± (%)", "δIq (mA)",
                      t("health.col_An"), t("health.col_Note")]
            save_table_csv(self.panel, t("health.match_Export_CSV"), "",
                           [header, *format_match_csv_rows(self.result)],
                           words=[t("health.col_Lamp_ID"), t("health.col_Note")])

    def _export_certificate(self) -> None:
        """Generate a matched pair/quad PDF certificate."""
        from app.match_certificate import (
            build_health_cert_fragments,
            generate_certificate_pdf,
            pick_match_group,
        )
        from app.report_sections import CERT_SECTIONS
        from app.report_options_dialog import ask_report_options
        from i18n_setup import translator_for

        group = pick_match_group(self.panel, self.result)
        if group is None:
            return
        cfg = self._ctx.get_app_config()
        available = {SECTION_CERT_CONDITIONS: "", SECTION_CERT_METRICS: "",
                     SECTION_CERT_PLOT: "report.Na_no_image"}
        opts = ask_report_options(self.panel, available, cfg,
                                  specs=CERT_SECTIONS, session_key="cert")
        if opts is None:
            return
        title = t("report.Cert_btn")
        path, _ = QFileDialog.getSaveFileName(
            self.panel, title, "", t("msg.PDF_filter"))
        if not path:
            return
        tr = translator_for(opts.language)
        tube_type = str((group.records[0].entry or {}).get("tube_type", "") or self._get_tube_type())
        try:
            generate_certificate_pdf(
                path,
                fragments=build_health_cert_fragments(
                    group, tube_type=tube_type, sections=opts.sections,
                    tr=tr, result=self.result,
                    lamp=find_lamp(self._ctx.get_lamps() or [], tube_type), cfg=cfg),
                tr=tr)
            QMessageBox.information(self.panel, title, t("msg.PDF_saved", path=path))
        except EXPORT_ERRORS as exc:
            log.exception("Certificate export failed")
            QMessageBox.critical(self.panel, title, t("msg.PDF_error", error=failure_text(exc)))
