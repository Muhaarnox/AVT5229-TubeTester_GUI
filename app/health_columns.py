"""Health tab tables: what every column is called and what it means.

Each column is one entry holding the key of its header text and the key of
its header tooltip side by side. A separate list of tooltips would let an
explanation slide onto the neighbouring column without anything noticing.

The index, its verdict scale and the emission ratio are explained from the
configuration in force (weights, thresholds), never from numbers typed into
a translation: those would keep describing the shipped defaults after the
configuration changed.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Dict, List, Sequence, Tuple

from i18n_setup import t
from lm19.health import (
    EMISSION_VERDICT_EXHAUSTED,
    EMISSION_VERDICT_NA,
    EMISSION_VERDICT_NORMAL,
    EMISSION_VERDICT_WEAKENED,
    HEALTH_VERDICT_GOOD,
    HEALTH_VERDICT_NA,
    HEALTH_VERDICT_REPLACE,
    HEALTH_VERDICT_STRONG,
    HEALTH_VERDICT_WEAK,
    INDEX_COMPONENT_EMISSION,
    INDEX_COMPONENT_IA,
    INDEX_COMPONENT_RH,
    INDEX_COMPONENT_S,
    INDEX_COMPONENT_SCREEN,
    INDEX_COMPONENTS,
    SCORE_CLAMP_MAX_PCT,
    index_weights,
)
from lm19.constants import PERCENT, TOPOLOGY_PENTODE, TOPOLOGY_TRIODE, TOPOLOGY_TRIODE_CONNECTED
from lm19.health_config import EMISSION_SCALE_HEATER
from lm19.health_index import BEST_WITH_THE_CATHODE
from enum import IntEnum

if TYPE_CHECKING:
    from PySide6.QtWidgets import QTableWidget

    from lm19.app_config import AppConfig
    from lm19.config import LampConfig

log = logging.getLogger(__name__)


# ── verdict vocabularies -> i18n keys ──

# Emission-verdict code -> i18n key. Every code in EMISSION_VERDICTS must
# appear here, and every key must exist in every locale (pinned).
EMISSION_VERDICT_KEYS = {
    EMISSION_VERDICT_NORMAL: "health.Emission_verdict_normal",
    EMISSION_VERDICT_WEAKENED: "health.Emission_verdict_weakened",
    EMISSION_VERDICT_EXHAUSTED: "health.Emission_verdict_exhausted",
    EMISSION_VERDICT_NA: "health.Emission_verdict_na",
}


def emission_verdict_text(code: object) -> str:
    """Translate an emission-verdict code; unknown codes degrade to N/A, and
    so does none: a record can be older than the verdict."""
    key = EMISSION_VERDICT_KEYS.get(EMISSION_VERDICT_NA if code is None else str(code))
    if key is None:
        log.warning("Unknown emission verdict code: %r", code)
        return t(EMISSION_VERDICT_KEYS[EMISSION_VERDICT_NA])
    return t(key)


# Composite verdict code -> i18n key. The codes are persisted and
# filtered on as strings, so they stay English in the data; only the
# rendering is localized.
HEALTH_VERDICT_KEYS = {
    HEALTH_VERDICT_STRONG: "quality.Strong",
    HEALTH_VERDICT_GOOD: "quality.Good",
    HEALTH_VERDICT_WEAK: "quality.Weak",
    HEALTH_VERDICT_REPLACE: "quality.Replace",
    HEALTH_VERDICT_NA: "quality.NA",
}


def health_verdict_text(code: object) -> str:
    """Translate a composite verdict; unknown codes degrade to N/A."""
    key = HEALTH_VERDICT_KEYS.get(str(code))
    if key is None:
        log.warning("Unknown health verdict code: %r", code)
        return t(HEALTH_VERDICT_KEYS[HEALTH_VERDICT_NA])
    return t(key)


# ── column specs ──

@dataclass(frozen=True)
class TableColumn:
    """One table column: the i18n keys of its header text and tooltip."""

    label_key: str
    tip_key: str


# Tooltips assembled from the configuration rather than read as one key;
# the key named here is the opening line of the assembled text.
TIP_INDEX = "tip.Health_col_index"
TIP_EMISSION = "tip.Health_col_emission"
TIP_MODE = "tip.Health_col_mode"
TIP_DRIFT = "tip.Health_col_drift"
# The reserve explanation is the one the reserve cells and the result
# panel carry too: one text, so the three cannot say different things.
TIP_RESERVE = "health.Reserve_tooltip"
# Of the resistance of the heater, while no card has what it is reckoned by.
TIP_RH_NOT_COUNTED = "tip.Health_index_part_rh_none"

class HistoryColumn(IntEnum):
    """The columns of the history of tests, left to right: those that
    ``health_history.extract_row_values`` fills, then the two of a match."""
    TIMESTAMP = 0
    LAMP_ID = 1
    NAME = 2
    MFG = 3
    AN = 4
    MODE = 5
    UA = 6
    UG1 = 7
    UG2 = 8
    DBIAS = 9                # the shift of the bias servo; empty for a test at the bias of its plan
    INDEX = 10
    IA_PCT = 11              # of the reference, held to a ceiling
    S_PCT = 12
    R_PCT = 13
    K_PCT = 14
    IA = 15                  # at the operating point
    DRIFT = 16               # how far it went within the test, %; empty where it was read once
    S = 17
    R = 18
    K = 19
    MU_G2 = 20
    EMISSION = 21
    RESERVE = 22             # of the cathode, off the sweep of the heater; empty without one
    REF = 23
    SECTION_SPREAD = 24      # how far apart the two sections of the tube are
    SEL = 25                 # the mark of a measurement a match took
    GRP = 26                 # the number of its group, or how far it is from the one asked for


_OF_THE_HISTORY: Dict[HistoryColumn, TableColumn] = {
    HistoryColumn.TIMESTAMP: TableColumn("health.col_Timestamp", "tip.Health_col_timestamp"),
    HistoryColumn.LAMP_ID: TableColumn("health.col_Lamp_ID", "tip.Health_col_lamp_id"),
    HistoryColumn.NAME: TableColumn("health.col_Name", "tip.Health_col_name"),
    HistoryColumn.MFG: TableColumn("common.col_Mfg", "tip.Health_col_mfg"),
    HistoryColumn.AN: TableColumn("health.col_An", "tip.Health_col_an"),
    HistoryColumn.MODE: TableColumn("health.col_Mode", TIP_MODE),
    HistoryColumn.UA: TableColumn("common.Ua", "tip.Health_col_ua"),
    HistoryColumn.UG1: TableColumn("common.Ug1", "tip.Health_col_ug1"),
    HistoryColumn.UG2: TableColumn("common.Ug2", "tip.Health_col_ug2"),
    HistoryColumn.DBIAS: TableColumn("health.col_Dbias", "tip.Health_col_dbias"),
    HistoryColumn.INDEX: TableColumn("health.col_Index", TIP_INDEX),
    HistoryColumn.IA_PCT: TableColumn("health.Pct_Ia", "tip.Health_col_ia_pct"),
    HistoryColumn.S_PCT: TableColumn("health.Pct_S", "tip.Health_col_s_pct"),
    HistoryColumn.R_PCT: TableColumn("health.Pct_R", "tip.Health_col_r_pct"),
    HistoryColumn.K_PCT: TableColumn("health.Pct_K", "tip.Health_col_k_pct"),
    HistoryColumn.IA: TableColumn("common.Ia", "tip.Health_col_ia"),
    HistoryColumn.DRIFT: TableColumn("health.col_Drift", TIP_DRIFT),
    HistoryColumn.S: TableColumn("health.S_short", "tip.Health_col_s"),
    HistoryColumn.R: TableColumn("health.R_short", "tip.Health_col_r"),
    HistoryColumn.K: TableColumn("health.K_short", "tip.Health_col_k"),
    HistoryColumn.MU_G2: TableColumn("health.col_Mu_g2", "tip.Health_col_mu_g2"),
    HistoryColumn.EMISSION: TableColumn("health.col_Emission", TIP_EMISSION),
    HistoryColumn.RESERVE: TableColumn("health.col_Reserve", TIP_RESERVE),
    HistoryColumn.REF: TableColumn("health.col_Ref", "tip.Health_col_ref"),
    HistoryColumn.SECTION_SPREAD: TableColumn("common.col_Section_spread", "tip.Health_col_section_spread"),
    HistoryColumn.SEL: TableColumn("health.match_col_Sel", "tip.Health_col_sel"),
    HistoryColumn.GRP: TableColumn("health.match_col_Grp", "tip.Health_col_grp"),
}
HISTORY_COLUMNS: Tuple[TableColumn, ...] = tuple(_OF_THE_HISTORY[column] for column in HistoryColumn)
# The figures a test is asked for: set off, whatever the colour of their row.
HIGHLIGHTED_COLUMNS = (HistoryColumn.INDEX, HistoryColumn.IA)
# Alike from test to test of a tube: hidden until the user asks for them.
CONDITION_COLUMNS = (HistoryColumn.UA, HistoryColumn.UG1, HistoryColumn.UG2)


class StepsColumn(IntEnum):
    """The columns of the steps of a test, left to right."""
    STEP = 0
    UA = 1
    UG1 = 2
    UG2 = 3
    UH = 4
    IH = 5
    IA = 6
    IG2 = 7
    PA = 8
    PG2 = 9
    DETAILS = 10


_OF_THE_STEPS: Dict[StepsColumn, TableColumn] = {
    StepsColumn.STEP: TableColumn("health.col_Step", "tip.Health_steps_col_step"),
    StepsColumn.UA: TableColumn("common.Ua", "tip.Health_steps_col_ua"),
    StepsColumn.UG1: TableColumn("common.Ug1", "tip.Health_steps_col_ug1"),
    StepsColumn.UG2: TableColumn("common.Ug2", "tip.Health_steps_col_ug2"),
    StepsColumn.UH: TableColumn("common.Uh", "tip.Health_steps_col_uh"),
    StepsColumn.IH: TableColumn("common.Ih", "tip.Health_steps_col_ih"),
    StepsColumn.IA: TableColumn("common.Ia", "tip.Health_steps_col_ia"),
    StepsColumn.IG2: TableColumn("common.Ig2", "tip.Health_steps_col_ig2"),
    StepsColumn.PA: TableColumn("common.Pa", "tip.Health_steps_col_pa"),
    StepsColumn.PG2: TableColumn("common.Pg2", "tip.Health_steps_col_pg2"),
    StepsColumn.DETAILS: TableColumn("health.col_Details", "tip.Health_steps_col_details"),
}
STEPS_COLUMNS: Tuple[TableColumn, ...] = tuple(_OF_THE_STEPS[column] for column in StepsColumn)

# Index component -> its line in the index explanation. A bijection with
# ``lm19.health.INDEX_COMPONENTS`` is pinned: a component added to the
# formula without a line here would be missing from the explanation.
INDEX_PART_KEYS: Dict[str, str] = {
    INDEX_COMPONENT_IA: "tip.Health_index_part_ia",
    INDEX_COMPONENT_S: "tip.Health_index_part_s",
    INDEX_COMPONENT_RH: "tip.Health_index_part_rh",
    INDEX_COMPONENT_SCREEN: "tip.Health_index_part_screen",
    INDEX_COMPONENT_EMISSION: "tip.Health_index_part_emission",
}


# ── composed explanations ──

def verdict_scale_text(cfg: AppConfig) -> str:
    """The index thresholds and the verdict of every band; what a worn cathode
    makes of it."""
    by_the_index = t(
        "tip.Health_index_scale",
        strong=f"{cfg.health_verdict_strong_min:g}",
        good=f"{cfg.health_verdict_good_min:g}",
        weak=f"{cfg.health_verdict_weak_min:g}",
        v_strong=health_verdict_text(HEALTH_VERDICT_STRONG),
        v_good=health_verdict_text(HEALTH_VERDICT_GOOD),
        v_weak=health_verdict_text(HEALTH_VERDICT_WEAK),
        v_replace=health_verdict_text(HEALTH_VERDICT_REPLACE),
    )
    held = BEST_WITH_THE_CATHODE
    return "\n".join((by_the_index, t(
        "tip.Health_verdict_cathode",
        weakened=emission_verdict_text(EMISSION_VERDICT_WEAKENED),
        good=health_verdict_text(held[EMISSION_VERDICT_WEAKENED]),
        exhausted=emission_verdict_text(EMISSION_VERDICT_EXHAUSTED),
        weak=health_verdict_text(held[EMISSION_VERDICT_EXHAUSTED]))))


def health_index_tooltip(cfg: AppConfig, lamps: Sequence[LampConfig] = ()) -> str:
    """What the Health Index is and how it is computed.

    Lists only the components that carry weight in *cfg*, in formula
    order, with the weights as configured; the full formula is the one
    of a pentode with the emission step on (``index_weights``). Of *lamps*,
    the cards of the tester, it takes whether the resistance of the heater is
    counted at all: it is where a card gives both the voltage and the current.
    """
    rh_is_counted = any(lamp.uh > 0 and lamp.ih > 0 for lamp in lamps)
    lines = [t(TIP_INDEX, max=f"{SCORE_CLAMP_MAX_PCT:g}")]
    weights = index_weights(cfg, is_triode=False, emission_enabled=True)
    for component in INDEX_COMPONENTS:
        weight = weights[component]
        if weight > 0:
            key = (TIP_RH_NOT_COUNTED if component == INDEX_COMPONENT_RH and lamps and not rh_is_counted
                   else INDEX_PART_KEYS[component])
            lines.append(t(key, w=f"{weight:.2f}"))
    lines.append(t("tip.Health_index_renorm"
                   if cfg.health_renormalize_weights_if_metric_missing
                   else "tip.Health_index_no_renorm"))
    lines.append(t("tip.Health_index_not_counted"))
    lines.append(t("tip.Health_index_about"))
    lines.append(verdict_scale_text(cfg))
    lines.append(t("tip.Health_index_not_life"))
    return "\n".join(lines)


def health_verdict_tooltip(cfg: AppConfig) -> str:
    """The verdict: what it is derived from, and the configured scale."""
    return "\n".join((t("tip.Health_result_verdict"), verdict_scale_text(cfg)))


def emission_scale_text(cfg: AppConfig) -> str:
    """One line: the absolute emission-ratio scale, thresholds from *cfg*."""
    return t("tip.Health_emission_scale", heater=f"{EMISSION_SCALE_HEATER * PERCENT:.0f}",
             good=f"{cfg.health_emission_ratio_good_min:.2f}",
             weak=f"{cfg.health_emission_ratio_weak_min:.2f}",
             v_normal=emission_verdict_text(EMISSION_VERDICT_NORMAL),
             v_weakened=emission_verdict_text(EMISSION_VERDICT_WEAKENED),
             v_exhausted=emission_verdict_text(EMISSION_VERDICT_EXHAUSTED))


def emission_ratio_tooltip(cfg: AppConfig) -> str:
    """The emission ratio and its absolute scale, thresholds from *cfg*."""
    return "\n".join((t(TIP_EMISSION), emission_scale_text(cfg)))


# What a reserve of the heater says of the cathode, by the least it takes, % of
# the nominal heater (the bands of the explanation, ``health.Reserve_tooltip``).
RESERVE_BANDS = ((30.0, "health.Reserve_healthy"), (15.0, "health.Reserve_used"), (0.0, "health.Reserve_low"))


def reserve_judged(reserve_pct: float) -> str:
    """The judgement of the reserve a sweep has found, in a word or two."""
    return next(t(key) for least, key in RESERVE_BANDS if reserve_pct >= least or least == 0.0)


def reserve_tooltip(cfg: AppConfig) -> str:
    """The cathode-reserve explanation, its sweep floor from *cfg*.

    The deepest reserve a sweep can find is what lies above that floor,
    so the top of the "healthy" band is derived from it as well.
    """
    floor_pct = cfg.health_emission_uh_sweep_abs_min_ratio * PERCENT
    return t(TIP_RESERVE, floor=f"{floor_pct:g}",
             reserve_max=f"{PERCENT - floor_pct:g}")


# A connection of a tube in a word that fits a cell, in the order the lists
# offer them.
MODE_SHORT_KEYS: Dict[str, str] = {
    TOPOLOGY_PENTODE: "health.Mode_short_pentode",
    TOPOLOGY_TRIODE_CONNECTED: "health.Mode_short_triode_connected",
    TOPOLOGY_TRIODE: "health.Mode_short_triode",
}


def short_mode_word(mode: object) -> str:
    """The short word of a connection; one without a word stays visible as
    its code."""
    key = MODE_SHORT_KEYS.get(str(mode or ""))
    return t(key) if key else str(mode or "")


def held_words(seconds: float, tr: Callable[..., str] = t) -> str:
    """How long a tube stood at its point before a test read it."""
    return tr("health.Held_for", seconds=f"{seconds:g}") if seconds > 0 else tr("health.Held_not")


def mode_tooltip() -> str:
    """The Mode column, naming the short labels its cells show."""
    return t(TIP_MODE,
             tri=short_mode_word(TOPOLOGY_TRIODE),
             pent=short_mode_word(TOPOLOGY_PENTODE),
             tric=short_mode_word(TOPOLOGY_TRIODE_CONNECTED))


def history_header_tooltips(cfg: AppConfig, lamps: Sequence[LampConfig] = ()) -> List[str]:
    """Header tooltip of every history column, in column order.

    Every plain tooltip receives the score clamp: the percentage columns
    state it, and ``t`` leaves an unfilled placeholder in the text.
    """
    composed: Dict[str, Callable[[], str]] = {
        TIP_INDEX: lambda: health_index_tooltip(cfg, lamps),
        TIP_EMISSION: lambda: emission_ratio_tooltip(cfg),
        TIP_MODE: mode_tooltip,
        TIP_DRIFT: lambda: t(TIP_DRIFT, mark=f"{cfg.health_drift_mark_pct:g}",
                             held=f"{cfg.health_op_hold_drift_mark_pct:g}"),
        TIP_RESERVE: lambda: reserve_tooltip(cfg),
    }
    clamp = f"{SCORE_CLAMP_MAX_PCT:g}"
    return [composed[col.tip_key]() if col.tip_key in composed
            else t(col.tip_key, max=clamp)
            for col in HISTORY_COLUMNS]


def steps_header_tooltips() -> List[str]:
    """Header tooltip of every steps-table column, in column order."""
    return [t(col.tip_key) for col in STEPS_COLUMNS]


def apply_header(table: QTableWidget, columns: Sequence[TableColumn],
                 tooltips: Sequence[str]) -> None:
    """Set the header text and the header tooltip of every column.

    A count mismatch is a programming error and fails loudly: a short
    tooltip list would leave the last columns unexplained, and a table
    narrower than its spec would drop a column the data still fills.
    """
    if not table.columnCount() == len(columns) == len(tooltips):
        raise ValueError(
            f"table has {table.columnCount()} columns, spec {len(columns)}, "
            f"tooltips {len(tooltips)}")
    table.setHorizontalHeaderLabels([t(col.label_key) for col in columns])
    for index, tooltip in enumerate(tooltips):
        table.horizontalHeaderItem(index).setToolTip(tooltip)
