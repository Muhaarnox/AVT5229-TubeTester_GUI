"""The words of a tube match: why it made no group, why a tube is in none, and
what a figure it goes by is. The same ones wherever a match is told — the panel
of Health, the summary of Compare, the tables and the files of both."""

from __future__ import annotations

import logging
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from app.health_columns import held_words
from app.stage_text import LIST_SEPARATOR_KEY
from i18n_setup import t
from lm19.curve_family import (
    APART_ANODES,
    APART_GRIDS,
    APART_NO_CURVES,
    APART_SCREENS,
)
from lm19.health_hold import held_alike
from lm19.label_formats import NO_VALUE, figure_text, when_text
from lm19.tube_matching import (
    APART_FEW_POINTS,
    APART_OTHER_CONNECTION,
    APART_OTHER_OFFSET,
    APART_OTHER_TYPE,
    APART_SAME_LAMP,
    DOUBT_TOLD_PCT,
    EMPTY_GATE_LIMIT,
    EMPTY_GATE_UNKNOWN,
    EMPTY_MAX_DELTA,
    EMPTY_NEEDS_SERVO,
    EMPTY_NO_FIGURE,
    EMPTY_NO_MEASUREMENTS,
    EMPTY_NO_SECTION,
    EMPTY_OTHER_SECTIONS,
    EMPTY_OTHER_TARGET,
    EMPTY_TOO_FEW,
    LEFT_NO_PARTNER,
    LEFT_ONE_GONE,
    LEFT_TOO_FAR,
    MATCH_MODE_SIMILAR,
    MATCHING_PROTOCOL_INDIVIDUAL,
    MATCHING_PROTOCOL_SHARED,
    CurveDistanceInfo,
    CurveMatchResult,
    MatchGroup,
    MatchResult,
    TubeRecord,
    WhyLeft,
    figures_lacking,
    goes_apart,
    left_with_reasons,
    measurements_of,
)

log = logging.getLogger(__name__)

# ── module local constants ──
# The figures of a tube a match compares, by their key.
FIGURE_NAMES: Dict[str, str] = {"ia": "Ia", "s": "S", "r": "R"}
_STRETCH = "…"                  # from where to where: "-11…-6"
BETWEEN_NOTES = "; "            # ... of one tube, in a cell of a file

# Why a match gave no group → its words (completeness pin: every code of
# lm19.tube_matching.MATCH_EMPTY_REASONS has words). A similar match
# ranks the tubes against one: two of its reasons read otherwise; the
# gate is told by the protocol that set it.
EMPTY_REASON_KEYS: Dict[str, str] = {
    EMPTY_NO_MEASUREMENTS: "health.match_Why_no_measurements",
    EMPTY_NEEDS_SERVO: "health.match_Why_needs_servo",
    EMPTY_NO_SECTION: "health.match_No_measurements_of_section",
    EMPTY_TOO_FEW: "health.match_Why_too_few",
    EMPTY_NO_FIGURE: "health.match_Why_no_figure",
    EMPTY_OTHER_TARGET: "health.match_Why_other_target",
    EMPTY_OTHER_SECTIONS: "health.match_Why_other_sections",
    EMPTY_MAX_DELTA: "health.match_Why_max_delta",
}
SIMILAR_EMPTY_REASON_KEYS: Dict[str, str] = {
    EMPTY_NO_SECTION: "health.match_No_other_of_section",
    EMPTY_TOO_FEW: "health.match_Why_no_other",
}
# too few tubes when the match takes one section: those measured on it
TOO_FEW_OF_SECTION_KEY = "health.match_Why_too_few_of_section"
GATE_REASON_KEYS: Dict[Tuple[str, str], str] = {
    (EMPTY_GATE_LIMIT, MATCHING_PROTOCOL_SHARED):
        "health.match_Why_gate_limit_shared",
    (EMPTY_GATE_LIMIT, MATCHING_PROTOCOL_INDIVIDUAL):
        "health.match_Why_gate_limit_individual",
    (EMPTY_GATE_UNKNOWN, MATCHING_PROTOCOL_SHARED):
        "health.match_Why_gate_unknown_shared",
    (EMPTY_GATE_UNKNOWN, MATCHING_PROTOCOL_INDIVIDUAL):
        "health.match_Why_gate_unknown_individual",
}

# Why a tube is in no group → its words, in both tabs (completeness pin: all
# of lm19.tube_matching.LEFT_REASONS).
LEFT_REASON_KEYS: Dict[str, str] = {
    LEFT_NO_PARTNER: "common.match_Left_no_partner",
    LEFT_TOO_FAR: "common.match_Left_too_far",
    LEFT_ONE_GONE: "common.match_Left_one_gone",
    EMPTY_MAX_DELTA: "common.match_Left_max_delta",
}
# ... the nearest of it is in no group either: what is left is fewer tubes
# than a group takes
LEFT_TOO_FEW_KEY = "common.match_Left_too_few"
# What makes two measurements no pair on Compare → its words (completeness
# pin: all of lm19.tube_matching.APART_REASONS).
APART_REASON_KEYS: Dict[str, str] = {
    APART_SAME_LAMP: "compare.match_Apart_same_lamp",
    APART_OTHER_TYPE: "compare.match_Apart_other_type",
    APART_NO_CURVES: "compare.match_Apart_no_curves",
    APART_OTHER_CONNECTION: "compare.match_Apart_other_connection",
    APART_OTHER_OFFSET: "compare.match_Apart_other_offset",
    EMPTY_OTHER_SECTIONS: "compare.match_Apart_other_sections",
    APART_SCREENS: "compare.match_Apart_screens",
    APART_GRIDS: "compare.match_Apart_grids",
    APART_ANODES: "compare.match_Apart_anodes",
    APART_FEW_POINTS: "compare.match_Apart_few_points",
}
# ... the one without curves is the other of the two
NO_CURVES_THERE_KEY = "compare.match_Apart_no_curves_there"


def delta_words(delta: float, doubt: float) -> str:
    """The distance of a group as it is written: with how much it may be
    off, where that is worth telling."""
    told = f" ±{doubt:.1f}" if doubt >= DOUBT_TOLD_PCT else ""
    return f"Δ={delta:.1f}%{told}"


def figure_names(keys: Iterable[str]) -> str:
    return t(LIST_SEPARATOR_KEY).join(FIGURE_NAMES[key] for key in keys)


def figures_and_doubt(doubt: Mapping[str, float], tr: Callable[..., str]) -> str:
    """Figures of a tube, each with how far a test of it may be off, per cent."""
    return tr(LIST_SEPARATOR_KEY).join(f"{FIGURE_NAMES[key]} ±{pct:.0f} %" for key, pct in doubt.items())


def record_notes(record: TubeRecord) -> List[str]:
    """What has to be known of the figures a tube was matched by: one that
    was not measured, S and R recalculated to another current, tests that do
    not repeat, a measurement that stands for a later one."""
    notes: List[str] = []
    lacking = figures_lacking(record)
    if lacking:
        notes.append(t("health.match_Not_measured",
                       figures=figure_names(lacking)))
    if record.brought:
        notes.append(t("health.match_Brought"))
    if goes_apart(record):
        notes.append(t("health.match_Goes_apart", figures=figures_and_doubt(goes_apart(record), t)))
    for part in measurements_of(record):
        if part.instead_of is not None:
            notes.append(t(
                "health.match_Instead", when=when_text(part.timestamp),
                latest=when_text(part.instead_of.timestamp),
                figures=figure_names(figures_lacking(part.instead_of))))
    return notes


def held_differently(records: Iterable[TubeRecord], tr: Callable[..., str] = t) -> str:
    """The line that says that tubes set beside each other were not equally warm:
    they stood at their point for other times before they were read. Empty where
    they were held alike, as far as anybody knows."""
    held = sorted({part.held_s for record in records for part in measurements_of(record)} - {None})
    if not held or held_alike(held[0], held[-1]):
        return ""
    return tr("health.match_Held_differently",
              held=tr(LIST_SEPARATOR_KEY).join(held_words(seconds, tr) for seconds in held))


# ── a match of Health ──

def hold_doubt(result: MatchResult, group: MatchGroup) -> str:
    """... of a group; in a ranking, of its tube and the one it stands beside."""
    return held_differently([*([result.anchor] if result.anchor is not None else []), *group.records])


def hold_lines(result: MatchResult) -> List[str]:
    """The groups that is to be said of, those of the same times on a line."""
    doubts = [(group_name(result, group.number), hold_doubt(result, group)) for group in result.groups]
    return names_by_reason((name, doubt) for name, doubt in doubts if doubt)


def _servo_currents(result: MatchResult) -> str:
    """The currents the bias servo brought the tubes of a match to."""
    records = [record for group in result.groups for record in group.records]
    records += result.unmatched
    if result.anchor is not None:
        records.append(result.anchor)
    reached = {round(current, 1) for record in records
               for part in measurements_of(record) if part.servo
               for current in (part.servo_target or part.ia,)
               if current is not None}
    return t(LIST_SEPARATOR_KEY).join(f"{current:g}"
                                      for current in sorted(reached))


def _pool_reason(code: str, result: MatchResult, *, iq_limit_pct: float,
                 bias_limit_pct: float, **figures: object) -> str:
    """The sentence of one of ``MATCH_EMPTY_REASONS``; empty for a refusal
    of a protocol that has no words."""
    if code in (EMPTY_GATE_LIMIT, EMPTY_GATE_UNKNOWN):
        key = GATE_REASON_KEYS.get((code, result.protocol or ""))
        if key is None:
            log.warning("No words for the %s refusal of protocol %r",
                        code, result.protocol)
            return ""
        limit = (iq_limit_pct if result.protocol == MATCHING_PROTOCOL_SHARED
                 else bias_limit_pct)
        return t(key, pct=f"{limit:g}")
    key = EMPTY_REASON_KEYS[code]
    if result.mode == MATCH_MODE_SIMILAR:
        key = SIMILAR_EMPTY_REASON_KEYS.get(code, key)
    return t(key, currents=_servo_currents(result),
             servo=t("health.Plan_bias_servo"), **figures)


def empty_reason_lines(result: MatchResult, *, group_size: int,
                       max_delta: float, iq_limit_pct: float,
                       bias_limit_pct: float,
                       one_section: bool = False) -> List[str]:
    """What kept the tubes of a match without a group apart, a line per
    reason; the figures are the ones the match ran with. ``one_section``
    — the match takes one section of the tubes: the tubes it counts are
    those measured on it, not every tube of the pool its list names."""
    lacking = sum(1 for _tube, why in left_with_reasons(result)
                  if why is not None and why.code == EMPTY_NO_FIGURE)
    figures = dict(count=len(result.unmatched) - lacking, lacking=lacking,
                   size=group_size, max=f"{max_delta:g}")
    lines: List[str] = []
    for code in result.empty_reasons:
        if (code == EMPTY_TOO_FEW and one_section
                and result.mode != MATCH_MODE_SIMILAR):
            lines.append(t(TOO_FEW_OF_SECTION_KEY, **figures))
            continue
        lines.append(_pool_reason(
            code, result, iq_limit_pct=iq_limit_pct,
            bias_limit_pct=bias_limit_pct, **figures))
    return [line for line in lines if line]


def _left_text(why: WhyLeft, nearest: str) -> str:
    """The words of a reason both tabs have; empty for one of the other
    vocabularies."""
    key = LEFT_REASON_KEYS.get(why.code)
    if key is None:
        return ""
    if why.code == LEFT_NO_PARTNER and why.group is None:
        key = LEFT_TOO_FEW_KEY
    return t(key, nearest=nearest, group=why.group,
             delta=figure_text(why.distance, 1))


def left_reason(result: MatchResult, why: Optional[WhyLeft]) -> str:
    """Why one tube of a Health match is in no group; empty where the match
    does not say."""
    if why is None:
        return ""
    if why.code == EMPTY_NO_FIGURE:
        return t("health.match_Left_no_figure",
                 figures=figure_names(why.figures))
    if why.code == EMPTY_TOO_FEW:
        return t("health.match_Why_no_other")
    return (_left_text(why, why.nearest)
            or _pool_reason(why.code, result,
                            iq_limit_pct=result.max_iq_imbalance_pct,
                            bias_limit_pct=result.bias_adjust_range_pct))


def left_lines(result: MatchResult,
               told: Sequence[str] = ()) -> List[str]:
    """The tubes a Health match left without a group, a line per reason:
    who, and why. A reason among the sentences ``told`` above them already
    is not said again."""
    left: List[Tuple[str, str]] = []
    for record, why in left_with_reasons(result):
        reason = left_reason(result, why)
        left.append((record.lamp_id, "" if reason in told else reason))
    return names_by_reason(left)


def names_by_reason(left: Iterable[Tuple[str, str]]) -> List[str]:
    """Tubes with why they were left over, those of one reason on a line."""
    names: Dict[str, List[str]] = {}
    for name, reason in left:
        names.setdefault(reason, []).append(name)
    separator = t(LIST_SEPARATOR_KEY)
    return [separator.join(of_it) + (f": {reason}" if reason else "")
            for reason, of_it in names.items()]


# ── a match of Compare ──

def _volt(level: float) -> str:
    """A voltage read off a scan, whose readings stand hundredths off it."""
    return f"{round(level, 1):g}"


def _volts(levels: Sequence[float]) -> str:
    """From where to where a voltage went: one figure where it stood."""
    if not levels:
        return NO_VALUE
    ends = [_volt(levels[0]), _volt(levels[-1])]
    return ends[0] if ends[0] == ends[1] else _STRETCH.join(ends)


def apart_text(reason: str, nearest: str, *,
               own: Sequence[float] = (), other: Sequence[float] = (),
               points: int = 0, min_points: int = 0) -> str:
    """What makes a measurement no pair with another (``APART_REASONS``):
    ``nearest`` — what the other is called, ``own`` and ``other`` — the
    voltages that keep them apart."""
    key = APART_REASON_KEYS[reason]
    if reason == APART_NO_CURVES and nearest:
        key = NO_CURVES_THERE_KEY
    if reason == APART_SCREENS:
        separator = t(LIST_SEPARATOR_KEY)
        stood = [separator.join(map(_volt, levels)) or NO_VALUE
                 for levels in (own, other)]
    else:
        stood = [_volts(own), _volts(other)]
    return t(key, nearest=nearest, own=stood[0], other=stood[1],
             count=points, min=min_points)


def group_name(result: Union[MatchResult, CurveMatchResult], number: int) -> str:
    """What a group of a match is called; in a ranking, where each of them is
    one tube, that is its place."""
    if result.mode == MATCH_MODE_SIMILAR:
        return f"#{number}"
    return f"{t('health.match_Group_prefix')} {number}"


def groups_of_tubes(result: Union[MatchResult, CurveMatchResult, None]) -> List[MatchGroup]:
    """The groups of two tubes and more: a certificate is issued of those, not
    of a tube left over, nor of one in a ranking."""
    return [group for group in (result.groups if result is not None else []) if len(group.records) > 1]


def curve_left_reason(result: CurveMatchResult, index: int,
                      why: Optional[WhyLeft], near: Optional[int],
                      nearest: str) -> str:
    """Why an entry of a curve match is in no group; empty where the match
    does not say. ``near`` — the entry it came the nearest to, ``nearest`` —
    what that one is called."""
    if why is None:
        return ""
    if why.code == EMPTY_TOO_FEW:
        return t("compare.match_Apart_alone")
    text = _left_text(why, nearest or why.nearest)
    if text:
        return text
    info = (result.pair_info.get((index, near))
            if near is not None else None) or CurveDistanceInfo(
                distance=float("inf"), n_points=0, low_overlap=True)
    own, other = info.apart_at
    if near is not None and near < index:
        own, other = other, own
    return apart_text(why.code, nearest if near is not None else "",
                      own=own, other=other, points=info.n_points,
                      min_points=result.min_overlap)
