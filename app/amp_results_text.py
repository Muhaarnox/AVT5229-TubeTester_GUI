"""The text of the results of the amplifier tab: of one source, of several
beside each other, of a pair. It is put together of the lines of
``amplifier_report``; no widget is asked or built."""
from __future__ import annotations

from html import escape
from typing import Callable, Dict, List, Mapping, Optional, Sequence

from app.amplifier_report import (
    HD2_DECIMALS_PAIR, dist_error_html, format_source_results, format_warnings_html, harmonics_line,
    high_harmonics_lines, imd_line, method_label, muted, pair_dissipation_line, pair_drive_limit_lines,
    pair_screen_line, screen_feed_lines, source_label, srk_beside_lines, swing_clamped_lines, swing_lines,
    tube_b_dissipation_line, windings_lines,
)
from app.stage_text import hd2_alone_mark
from app.ui_theme import (
    AMP_RESULT_TABLE_FONT_PX, BALANCE_GOOD_MAX, BALANCE_WARN_MAX, level_color_low_good, source_color,
)
from i18n_setup import t
from lm19.amp_engine import SOURCE_MEASUREMENTS, AmpParams, AnalysisResult, SourceResult
from lm19.amplifier import PushPullLoadLine
from lm19.amplifier.constants import CIRCUIT_PP, KEY_HD3_NOT_READ, SWING_HOLD_TOLERANCE_V
from lm19.amplifier.distortion import KEY_TAIL_SPAN_V
from lm19.constants import PERCENT
from lm19.label_formats import NO_VALUE, watts_text

# ── module local constants ──
# Anode-to-anode impedance over the impedance one half of the primary
# presents: half the turns, a quarter of the impedance.
PP_HALVES_SQUARED = 4.0
# The notice "the swing reaches N V beyond tube B's measured range"
# names the span to a tenth of a volt: a span that would print as
# "0.0 V" is no span to tell about.
TAIL_SPAN_SHOWN_V = 0.05
# What sources are compared by, under the names of the rows of their table.
_COMPARED = (("HD2, %", "hd2"), ("HD3, %", "hd3"), ("THD, %", "thd"), ("Pout, W", "pout_mw"))


def source_shown(result: AnalysisResult) -> str:
    """The source the figures shown are of: that of the pair; of several, the
    one the detailed block is of — the first that has figures."""
    if result.circuit == CIRCUIT_PP:
        return result.pp_source
    return next((name for name, sr in result.per_source.items() if sr.dist),
                next(iter(result.per_source)))


def swing_shown(result: AnalysisResult) -> Optional[float]:
    """The half-swing those figures were read at."""
    dist = (result.pp_dist if result.circuit == CIRCUIT_PP
            else result.per_source[source_shown(result)].dist if result.per_source else None)
    return (dist or {}).get("half_swing")


def results_html(result: AnalysisResult, held_to: Optional[AmpParams], whose_limits: str,
                 names_of_series: Callable[[], Mapping[int, str]]) -> str:
    """The results of a stage. ``held_to`` — its settings with the limits the
    figures shown stand beside, ``whose_limits`` — what is to be said of those;
    ``names_of_series`` — the series on the plots by their numbers."""
    tubes: List[str] = []
    if result.circuit == CIRCUIT_PP:
        tubes = tubes_of_the_pair(result.params, names_of_series)
        figures = pair_html(result, held_to)
    elif len(result.per_source) > 1:
        figures = sources_beside_html(result, held_to)
    else:
        figures = _of_a_source(next(iter(result.per_source.values())), held_to)
    notes = [whose_limits] if whose_limits else []
    per_anode = next(iter(result.per_source.values())).load_per_anode
    if per_anode != 1.0:
        notes.append(t("amp.screen_through_the_load", pct=f"{(per_anode - 1.0) * PERCENT:.0f}"))
    return "<br>".join([*tubes, figures, *map(muted, notes)])


def _of_a_source(source: SourceResult, held_to: AmpParams) -> str:
    return format_source_results(source, held_to.pa_max, ug2_filter=held_to.ug2_filter, pg2_max=held_to.pg2_max)


# ── several sources ──

def sources_beside_html(result: AnalysisResult, held_to: AmpParams) -> str:
    """The figures of a source, and those of all in a table with what sets the
    last apart from the first."""
    detailed = source_shown(result)
    # (a source without figures says why, under its own name)
    without = [
        f"<b>{source_label(name, result.reference_tubes)}</b>: "
        + dist_error_html(sr.dist_error, sr.dist_error_params) + "<br>"
        for name, sr in result.per_source.items() if not sr.dist and name != detailed]
    whose = f"<b>{source_label(detailed, result.reference_tubes)}</b><br>"

    dists = [sr.dist or {} for sr in result.per_source.values()]
    # the swing each was read at: with none set every source takes its
    # own, and figures at two swings are those of two stages
    swings = [dist.get("half_swing") for dist in dists]
    read = [swing for swing in swings if swing is not None]
    one_swing = not read or max(read) - min(read) <= SWING_HOLD_TOLERANCE_V
    rows = [
        "<tr><th></th>" + "".join(
            f"<th style='color:{source_color(name)}'>{source_label(name, result.reference_tubes)}</th>"
            for name in result.per_source) + "<th>Δ%</th></tr>",
        _row(t("amp.half_swing_v"),
             [NO_VALUE if swing is None else f"±{swing:.2f}" for swing in swings], "")]
    for label, key in _COMPARED:
        values = [dist.get(key) for dist in dists]
        # a THD of the second harmonic alone against a whole one is
        # no difference of two stages
        unlike = key == "thd" and (bool(dists[0].get(KEY_HD3_NOT_READ)) != bool(dists[-1].get(KEY_HD3_NOT_READ)))
        rows.append(_row(label, [_cell(key, dist) for dist in dists],
                         _apart(values) if one_swing and not unlike else NO_VALUE))
    gains = [sr.stage.get("gain", 0) if sr.stage else 0 for sr in result.per_source.values()]
    if all(gain > 0 for gain in gains):
        rows.append(_row("Gain", [f"{gain:.1f}" for gain in gains], _apart(gains)))
    table = (
        "<br><table border='1' cellpadding='3' cellspacing='0' "
        f"style='border-collapse:collapse; font-size:{AMP_RESULT_TABLE_FONT_PX}px;'>"
        + "".join(rows) + "</table>"
    )
    return "".join([*without, whose, _of_a_source(result.per_source[detailed], held_to), table,
                    *([] if one_swing else [muted(t("amp.sources_at_other_swings"))])])


def _row(label: str, cells: Sequence[str], apart: str) -> str:
    return (f"<tr><td><b>{label}</b></td>" + "".join(f"<td>{cell}</td>" for cell in cells)
            + f"<td>{apart}</td></tr>")


def _cell(key: str, dist: Dict) -> str:
    value = dist.get(key)
    if value is None:
        return NO_VALUE
    if key == "pout_mw":
        return watts_text(value)
    return f"{value:.2f}" + (hd2_alone_mark(dist, t) if key == "thd" else "")


def _apart(values: Sequence[Optional[float]]) -> str:
    """By how much the last of them is off the first, % of that."""
    first, last = values[0], values[-1]
    if len(values) < 2 or first is None or last is None or first == 0:
        return NO_VALUE
    delta = (last - first) / abs(first) * PERCENT
    return f"{'+' if delta > 0 else ''}{delta:.1f}%"


# ── a pair ──

def tubes_of_the_pair(params: Optional[AmpParams],
                      names_of_series: Callable[[], Mapping[int, str]]) -> List[str]:
    """Which of the series tubes A and B of a pair made of two are: the
    lines below speak of them by the letter alone."""
    if params is None or not params.two_tubes:
        return []
    names = names_of_series()
    tubes = [names.get(sid if sid is not None else 0, NO_VALUE)
             for sid in (params.series_id, params.pp_tube_b_sid)]
    return [t("amp.pp_tubes_line", a=escape(tubes[0]), b=escape(tubes[1]))]


def pair_html(result: AnalysisResult, held_to: Optional[AmpParams]) -> str:
    """The one set of figures a pair has, whatever sources are ticked."""
    measured = result.per_source.get(SOURCE_MEASUREMENTS)
    dist, line = result.pp_dist, result.load_line
    warnings = [] if measured is None else format_warnings_html(measured.warnings)
    if not dist or not isinstance(line, PushPullLoadLine):
        return "<br>".join([*warnings, dist_error_html(result.pp_dist_error)])
    return "<br>".join([
        *warnings,
        *swing_clamped_lines(dist),
        *_tail_lines(dist),
        _pair_load_line(line, measured),
        harmonics_line(dist, HD2_DECIMALS_PAIR),
        *high_harmonics_lines(dist),
        *_pair_swing_lines(dist, line),
        *_pair_dissipation_lines(dist, line, measured, held_to or AmpParams(pa_max=0.0)),
        *([] if measured is None else [
            *srk_beside_lines(measured, "A" if result.params and result.params.two_tubes else ""),
            *windings_lines(measured.windings, measured.stage),
            *screen_feed_lines(measured.screen_feed)]),
        _balance_line(dist["balance_error"]),
        *_pair_basis_lines(result),
        # (a pair has no intermodulation figures: said, with why)
        *([] if measured is None else imd_line(measured.imd, measured.imd_error)),
        *pair_drive_limit_lines(next(iter(result.per_source.values())).headroom if result.per_source else None)])


def _tail_lines(dist: Dict) -> List[str]:
    """Part of the swing is read below what was measured."""
    span = dist.get(KEY_TAIL_SPAN_V, 0.0)
    return [t("amp.pp_tail_notice", span=f"{span:.1f}")] if span >= TAIL_SPAN_SHOWN_V else []


def _pair_load_line(line: PushPullLoadLine, measured: Optional[SourceResult]) -> str:
    """The load as the transformer is specified: the impedance of the ANODE
    winding. With a cathode winding the line the tube works on is larger — the
    windings block says so."""
    windings = measured.windings if measured is not None else None
    ra_aa = windings["load_anode_kohm"] if windings else line.ra_aa
    return t("amp.pp_summary", ra_aa=f"{ra_aa:.1f}", ra_per_tube=f"{ra_aa / PP_HALVES_SQUARED:.2f}")


def _pair_swing_lines(dist: Dict, line: PushPullLoadLine) -> List[str]:
    """The composite carries no ends of the anode voltage: its swing is that of
    the current on the load of a tube."""
    i_min, i_max = dist.get("i_min"), dist.get("i_max")
    anode = ([] if i_min is None or i_max is None else
             [t("amp.swing_ua_pp_only", upp=f"{abs(i_max - i_min) * line.ra_per_tube:.0f}")])
    return anode + swing_lines(dist, pair=True)


def _pair_dissipation_lines(dist: Dict, line: PushPullLoadLine, measured: Optional[SourceResult],
                            limits: AmpParams) -> List[str]:
    """The anodes and the screens of the tubes, each against its own card."""
    lines = (
        pair_dissipation_line(dist, line.ub, line.ra_dc, limits.pa_max),
        tube_b_dissipation_line(dist, line.ub, line.ra_dc, limits.pa_max_b or limits.pa_max),
        None if measured is None else pair_screen_line(
            (measured.pg2_mw, measured.pg2_signal_mw, limits.pg2_max),
            (measured.pg2_b_mw, measured.pg2_b_signal_mw, limits.pg2_max_b or limits.pg2_max)))
    return [text for text in lines if text]


def _balance_line(error: float) -> str:
    color = level_color_low_good(error, BALANCE_GOOD_MAX, BALANCE_WARN_MAX)
    return (f"<span style='color:{color}'>{t('amp.balance_error', value=f'{error:.2f}')}</span> "
            f"{t('amp.balance_note')}")


def _pair_basis_lines(result: AnalysisResult) -> List[str]:
    """The method the figures were read by, and what the pair was computed on."""
    method = result.pp_dist.get("method")
    source = source_label(result.pp_source, result.reference_tubes)
    return [*([muted(t("amp.opt_method_used", method=method_label(method)))] if method else []),
            muted(t("amp.pp_source_line", source=source))]
