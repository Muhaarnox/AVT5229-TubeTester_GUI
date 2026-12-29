"""What the user is told of a scan that has run: how its curves ended, what its
readings went over, and what broke it off."""
from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional

from app.config_text import first_lines
from app.srk_widget import limit_name
from app.trip_words import names_of_the_error, why_nothing_is_read
from app.workers import told_to_the_user
from i18n_setup import t
from lm19.constants import PERCENT
from lm19.label_formats import clock_text, warned
from lm19.scan.events import (
    COUNT_OFF_SETPOINT,
    COUNT_READ_AGAIN,
    COUNT_UNSTABLE,
    CURVE_STATUS_COMPLETED,
    CURVE_STATUS_HEATER_LOST,
    CURVE_STATUS_PA_PARTIAL,
    CURVE_STATUS_USER_STOP,
)
from lm19.scan.exceptions import HeaterNotHeldError, ProtectionError
from lm19.scan.forecast import CROSSES_IA, CROSSES_IG2, CROSSES_PA, CROSSES_PG2

# How the summary of a scan words what the run counted of its own readings.
COUNTS_TOLD = {
    COUNT_OFF_SETPOINT: "msg.Scan_summary_out_of_tolerance",
    COUNT_READ_AGAIN: "msg.Scan_summary_outlier_rereads",
    COUNT_UNSTABLE: "msg.Scan_summary_unstable_points",
}

# ── module local constants ──
# The order a summary names the limits of a run in: the screen first — it
# has the least to spare — then the anode, then the range of the
# instrument.
_OVER_LIMIT_ORDER = (CROSSES_PG2, CROSSES_IG2, CROSSES_PA, CROSSES_IA)
# More curves than this without a single point, for one reason, are counted in
# a line of the summary: a scan stopped at its beginning named 124 of them, and
# the button of the dialog stood below the screen.
EMPTY_NAMED_ONE_BY_ONE = 3
# What the curves a run did not come to its end with are called.
_CUT_SHORT = frozenset({CURVE_STATUS_USER_STOP, CURVE_STATUS_HEATER_LOST})
# The curves that ended as a scan means them to: at the end of their range, or
# at the dissipation limit.
_AS_MEANT = frozenset({CURVE_STATUS_COMPLETED, CURVE_STATUS_PA_PARTIAL})


def what_broke_it_off(failure: Exception) -> str:
    """What a scan does not go on over: the heater of its tube, a trip, a
    tester that does not answer."""
    if isinstance(failure, ProtectionError) and failure.er:
        return t('cal.Trip_stands', error=names_of_the_error(failure.er))
    if isinstance(failure, (ProtectionError, HeaterNotHeldError)):
        return told_to_the_user(failure)
    return t('msg.Scan_link_lost', message=why_nothing_is_read(failure))


def ended_early(summary: Optional[Dict]) -> bool:
    """Whether a run was over before its last curve: stopped, or broken off.
    (One stopped as its last point was read has all of them.)"""
    return summary is not None and (summary.get("ended_by") is not None or any(
        _status_of(curve) in _CUT_SHORT for curve in summary.get("curves", [])))


def _status_of(curve: Dict) -> str:
    return curve.get("status", CURVE_STATUS_USER_STOP)


# ── the summary ──

def summary_text(summary: Dict, *, screen_levels: bool, saved: bool) -> str:
    """The summary of a scan, a paragraph each: that there is no file of it
    (not ``saved``), how its curves ended, what broke it off, what it counted
    of its readings.

    A curve that ran up to the dissipation limit and stopped there
    is a regular outcome — a scan range is meant to reach the limit
    — and is counted in one line; the curves listed one by one are
    those that came out short for another reason. ``screen_levels``
    is False for a run without screen levels of its own (a triode,
    a screen following the anode): its curves are named by Ug1
    alone.
    """
    at_pa_limit = sum(curve.get("status") == CURVE_STATUS_PA_PARTIAL for curve in summary.get("curves", []))
    return "\n\n".join([
        *([] if saved else [warned(t("msg.Not_saved"))]),
        _how_the_curves_ended(summary, screen_levels),
        *([] if summary.get("ended_by") is None else [what_broke_it_off(summary["ended_by"])]),
        *([t("msg.Scan_summary_pa_limit", count=at_pa_limit)] if at_pa_limit else []),
        *filter(None, ["\n".join(_what_the_readings_were(summary))])])


def _how_the_curves_ended(summary: Dict, screen_levels: bool) -> str:
    took = dict(count=summary.get("total_points", 0), duration=clock_text(summary.get("duration_s", 0.0)))
    short = [curve for curve in summary.get("curves", []) if curve.get("status") not in _AS_MEANT]
    if not short:
        return t("msg.Scan_summary_short", **took)
    # those nothing was taken of, by the reason - where they are many
    empty = Counter(_status_of(curve) for curve in short if not curve.get("points"))
    counted = {status: count for status, count in empty.items() if count > EMPTY_NAMED_ONE_BY_ONE}
    named = [_line_of(curve, screen_levels) for curve in short
             if curve.get("points") or _status_of(curve) not in counted]
    return "\n".join((t("msg.Scan_summary_issues", **took), *first_lines(named), *(
        t("msg.Scan_curves_without_a_point", count=count, reason=t(f"msg.Scan_status_{status}"))
        for status, count in counted.items())))


def _line_of(curve: Dict, screen_levels: bool) -> str:
    """A curve that came out short: where it is, what was taken, and why."""
    told = dict(ug1=f"{curve.get('ug1', 0):.1f}", points=curve.get("points", 0),
                reason=t(f"msg.Scan_status_{_status_of(curve)}"))
    if screen_levels:
        return t("msg.Scan_curve_line", ug2=f"{curve.get('ug2', 0):.0f}", **told)
    return t("msg.Scan_curve_line_no_screen", **told)


def _what_the_readings_were(summary: Dict) -> List[str]:
    """What the run counted of its readings, even of a scan that is otherwise
    clean (the log alone is not where a user reads), and what it read above its
    limits, each on a line of its own: a curve "stopped at the limit" says
    nothing of a reading that went over it."""
    over = summary.get("over_limit") or {}
    return [
        *(t(key, count=summary[what]) for what, key in COUNTS_TOLD.items() if summary.get(what)),
        *(t("msg.Scan_summary_over_limit", limit=limit_name(name),
            count=over[name]["readings"], saved=over[name]["saved"],
            pct=f"{over[name]['worst_share'] * PERCENT:.0f}") for name in over_limit_order(over))]


def over_limit_order(told: Dict) -> List[str]:
    """The limits a summary has something to say of, in the order it
    names them; a limit the order does not know comes last rather than
    not at all."""
    known = [name for name in _OVER_LIMIT_ORDER if name in told]
    return known + sorted(name for name in told
                          if name not in _OVER_LIMIT_ORDER)
