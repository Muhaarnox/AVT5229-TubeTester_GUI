"""PDF report generation for tube test measurements.

The report is about ONE measurement: one tube in one mode.

Three layers, split on purpose:

- ``app.report_sections`` — the parts it may be made of (the options
  dialog and the settings take them from there too);
- :func:`build_report_lines` — a pure function producing the ordered
  ``(role, text)`` body lines (the content pins assert it directly);
- :func:`_render_report` — dumb painter layout of lines + plot images.

The report language is independent from the UI language: callers pass a
locale code and the text goes through ``i18n_setup.translator_for``.
"""

from __future__ import annotations

import datetime as dt
import logging
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Dict, Iterator, List, Optional, Set, Tuple

from PySide6.QtCore import QMarginsF, QRect, Qt
from PySide6.QtGui import (
    QFont,
    QFontMetrics,
    QPageLayout,
    QPageSize,
    QPainter,
    QPdfWriter,
    QPixmap,
    QTextLayout,
    QTextOption,
)

from app.plotting.legend import LEGEND_MODE_KEYS
from app.stage_text import (
    LIST_SEPARATOR_KEY,
    hd2_alone_mark,
    stage_lines,
    untrusted_reason,
    METHOD_AND_SOURCE_KEYS,
)
from i18n_setup import translator_for
from lm19.amplifier.constants import KEY_HD3_NOT_READ
from lm19.amplifier.distortion import figures_not_to_trust
from lm19.constants import (
    SRK_APPROXIMATE,
    SRK_METHOD_COMPUTED,
    SRK_METHOD_MEASURED,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
    PERCENT,
)
from lm19.label_formats import (
    NO_VALUE,
    as_set,
    of_slopes,
    percent_text,
    power_text,
    significant,
    tracked_screen_text,
    warned,
    when_text,
    PARTS_SEPARATOR,
)
from lm19.analysis import MeasuredSrk, Zone, relative_uncertainty
from lm19.measurements import dated_by_its_file, section_of_two
from lm19.plotting.grids import BETWEEN_KEY, offset_of_a_run
from lm19.quality import (
    SCORE_DECIMALS,
    VERDICT_GOOD_MIN_PCT,
    VERDICT_NA,
    VERDICT_STRONG_MIN_PCT,
    VERDICT_WEAK_MIN_PCT,
    nominal_of,
    screen_off_the_anode,
    verdict_of,
)
from lm19.scan.events import (
    CURVE_OUTCOMES_KEY,
    CURVE_STATUS_COMPLETED,
    CURVE_STOPS_AT_LIMIT,
    CURVE_STATUS_HEATER_LOST,
)
from lm19.version import APP_VERSION
from app.report_sections import (
    SECTION_DISTORTION,
    SECTION_IDS,
    SECTION_NOMINAL,
    SECTION_PLOT_CURVES,
    SECTION_PLOT_TRANSFER,
    SECTION_QUALITY,
    SECTION_SCAN_SETTINGS,
    SECTION_SRK,
)

if TYPE_CHECKING:
    from lm19.amp_engine import AmpParams
    from lm19.config import LampConfig
    from lm19.quality import QualityReport

log = logging.getLogger(__name__)

# How the S/R/K of a record were obtained → the words of the footnote.
_SRK_METHOD_KEYS = {
    SRK_METHOD_MEASURED: "report.Srk_measured",
    SRK_METHOD_COMPUTED: "report.Srk_computed",
}

# ── module local constants ──
_REPORT_DPI = 150             # QPdfWriter render resolution
_PAGE_MARGIN_MM = 15.0        # A4 margins (QPageLayout default unit is mm)
_LINE_HEIGHT_IN = 0.2         # body line height, inches
DOCUMENT_WHEN = "%Y-%m-%d %H:%M:%S"     # the date of a document, in its footer
_FONT_FAMILY = "Arial"
_TITLE_FONT_PT = 16
_BODY_FONT_PT = 10
_SMALL_FONT_PT = 8
_TITLE_GAP = 1.5              # line-height multiples after the title line
_NOTE_ADVANCE = 0.85          # a footnote line is set tighter than the body
_SECTION_GAP = 0.3            # small vertical gap between text sections
_PLOT_GAP = 1.3               # gap between last text line and first image
_FOOTER_RAISE = 0.5           # footer baseline offset from page bottom
# Where the columns of the parameter table start, in shares of the page
# width: parameter, measured, nominal, per cent of nominal.
_TABLE_COLUMN_SHARES = (0.0, 0.34, 0.56, 0.76)
_TABLE_GUTTER_SHARE = 0.02    # free space kept between two columns
_CELL_SEPARATOR = "\t"

# Line roles produced by build_report_lines: role → advance multiplier.
# "title" uses the title font; "gap" draws nothing (spacer); "head" and
# "row" are lines of the parameter table, their cells separated by tabs;
# "note" is a footnote in the small font.
_ROLE_ADVANCE = {"title": _TITLE_GAP, "body": 1.0, "head": 1.0, "row": 1.0,
                 "note": _NOTE_ADVANCE, "gap": _SECTION_GAP}
_TABLE_ROLES = frozenset({"head", "row"})

# Marks tying a row of the table to its footnote, in order of appearance.
_NOTE_MARKS = ("¹", "²", "³", "⁴", "⁵")
# Between the parts of one footnote.
_NOTE_PART_SEPARATOR = "; "
# Rows of the parameter table: symbols and units, the same in every
# language of the report.
_ROW_IA = "Ia, mA"
_ROW_CATHODE = "Ia + Ig2, mA"
_ROW_IG2 = "Ig2, mA"
_ROW_S = "S, mA/V"
_ROW_RI = "Ri, kΩ"
_ROW_MU = "µ = S·Ri"
_SCORE_IA = "Ia"
_SCORE_CATHODE = "Ia + Ig2"
_SCORE_S = "S"

ReportLine = Tuple[str, str]  # (role, text)
Translator = Callable[..., str]


@dataclass(frozen=True)
class ReportStage:
    """The amplifier stage the working line on the plot of the report
    belongs to: what the stage is and what its analysis gave."""

    params: "AmpParams"
    # Distortion figures and the rest point of the stage (the dict the
    # plot markers are drawn from); None or without the harmonics — the
    # analysis gave none.
    figures: Optional[Dict] = None
    # Why the analysis gave no figures: a ``DIST_ERR_*`` code.
    failure: Optional[str] = None
    # The second tube of a pair made of two different ones.
    tube_b: str = ""


@dataclass(frozen=True)
class SrkBasis:
    """Where and how the S/R/K of a measurement were obtained."""

    method: str = ""              # one of SRK_METHODS; "" — not recorded
    zone: Optional[Dict] = None   # ua_min / ua_max / ug1_min / ug1_max / ug2
    runs: int = 0                 # runs of a measurement of their own


def paper_font(point_size: int = _BODY_FONT_PT,
               bold: bool = False) -> QFont:
    """The font of the printed documents: one family for all of them,
    the body size unless told otherwise."""
    return QFont(_FONT_FAMILY, point_size,
                 QFont.Weight.Bold if bold else QFont.Weight.Normal)


def srk_basis_of(record: Optional[Dict]) -> Optional[SrkBasis]:
    """Where and how the S/R/K kept in a measurement ``record`` were
    obtained; None for no record."""
    if not record:
        return None
    # ``zone`` holds the bounds the S/R/K were read in, ``_zone`` — the
    # zone as it was set, the screen voltage among it: the bounds read
    # win, the rest comes from the setting
    zone: Dict = {}
    for key in ("_zone", "zone"):
        part = record.get(key)
        if isinstance(part, dict):
            zone.update(part)
    return SrkBasis(
        method=str(record.get("srk_method") or ""),
        zone=zone or None,
        runs=len(record.get("srk_results") or []),
    )


def measured_srk(figures: Optional[Dict], basis: Optional[SrkBasis],
                 mode: str) -> Optional[MeasuredSrk]:
    """S, R and K of a measurement of their own, taken in the connection
    ``mode``, with the zone they stand for. ``None`` — they were computed
    from a scan, one of them is missing, or it is not known where they were
    taken (a screen fed by itself has a voltage of its own to know)."""
    if basis is None or basis.method != SRK_METHOD_MEASURED or not basis.zone:
        return None
    zone = basis.zone
    known = ("ua_min", "ua_max", "ug1_min", "ug1_max") + (
        ("ug2",) if mode == TOPOLOGY_PENTODE else ())
    if any(zone.get(key) is None for key in known) or not figures or any(
            figures.get(key) is None for key in ("s", "r")):
        return None
    return MeasuredSrk(figures["s"], figures["r"], figures.get("k"), Zone(
        **{key: float(zone[key]) for key in known},
        is_triode=mode == TOPOLOGY_TRIODE,
        ug2_track_ua=mode == TOPOLOGY_TRIODE_CONNECTED,
        ug2_offset=float(zone.get("ug2_offset") or 0.0)))


def mode_word(mode: Optional[str], tr: Translator) -> str:
    """The mode of a measurement in words; a mode without a word stays
    visible as its code, no mode gives nothing."""
    if not mode:
        return ""
    key = LEGEND_MODE_KEYS.get(mode)
    return tr(key) if key else mode


def section_word(record: Optional[Dict], lamp: Optional["LampConfig"],
                 tr: Translator) -> str:
    """The section a measurement was taken on, for the name of a tube with
    two of them: both carry one type and one lamp ID. Nothing for a tube
    with one and for a record that names none."""
    section = section_of_two({"data": record or {}}, getattr(lamp, "anodes", 1))
    return "" if section is None else tr("report.Section", an=section)


def subject_text(tube_type: str, lamp_id: str, record: Optional[Dict],
                 lamp: Optional["LampConfig"], mode: Optional[str], tr: Translator) -> str:
    """What was measured, in a line: the tube, the lamp, its section, the mode -
    as far as they are known."""
    return PARTS_SEPARATOR.join(part for part in (
        tube_type, lamp_id, section_word(record, lamp, tr), mode_word(mode, tr)) if part)


def _measured_when(record: Dict, tr: Translator) -> str:
    """When a measurement was taken, as its record says."""
    when = when_text(str(record.get("timestamp") or ""))
    if not when:
        return NO_VALUE
    return tr("report.Taken_by_the_file", when=when) if dated_by_its_file(record) else when


def _span(name: str, rng: Dict, tr: Translator) -> str:
    """A scanned range in words: its ends and, when it was stepped
    through, the step."""
    start, stop = rng.get("start", 0), rng.get("stop", 0)
    step = rng.get("step", 0)
    if start == stop:
        return f"{name} {as_set(start)} V"
    if not step:
        return tr("report.Scan_span", name=name, start=as_set(start),
                  stop=as_set(stop))
    return tr("report.Scan_range", name=name, start=as_set(start),
              stop=as_set(stop), step=as_set(step))


def _condition_lines(scan_meta: Dict, mode: Optional[str],
                     tr: Translator,
                     points: Optional[List[Dict]] = None,
                     ) -> List[ReportLine]:
    """What the measurement was taken under: the heater, the ranges
    scanned, the protection limits of the run and what they stopped.
    ``points`` — the measurement itself: where the record of the run
    does not say how far the screen followed the anode (files written
    before that was recorded), the points do."""
    separator = tr(LIST_SEPARATOR_KEY)
    lines: List[ReportLine] = []
    sc = scan_meta.get("scan") or {}
    # the heater fields are what was SET; a zero is "not set", not a
    # heater current of zero amperes
    heater = [f"{name} {as_set(sc[key])} {unit}"
              for name, key, unit in (("Uh", "uh", "V"), ("Ih", "ih", "A"))
              if sc.get(key)]
    if heater:
        lines.append(("body", tr("report.Heater_set",
                                 parts=separator.join(heater))))
    recorded = str(sc.get("ug2_mode") or scan_meta.get("topology") or "")
    mode = mode or recorded
    ua, ug1, ug2 = sc.get("ua"), sc.get("ug1"), sc.get("ug2")
    if ua and ug1:
        parts = [_span("Ua", ua, tr), _span("Ug1", ug1, tr)]
        if mode == TOPOLOGY_TRIODE_CONNECTED:
            parts.append("Ug2 = " + tracked_screen_text(*offset_of_a_run(sc, points or [])))
        elif mode == TOPOLOGY_PENTODE and ug2:
            parts.append(_span("Ug2", ug2, tr))
        lines.append(("body", tr("report.Scan_ranges",
                                 parts="; ".join(parts))))
    limits = _limit_parts(sc)
    if limits:
        lines.append(("body", tr("report.Scan_limits",
                                 parts=separator.join(limits))))
    lines.extend(_stop_lines(scan_meta.get(CURVE_OUTCOMES_KEY), tr))
    return lines


def _limit_parts(sc: Dict) -> List[str]:
    """The protection limits a run was made with: the rated value and
    the overshoot allowed over it."""
    parts: List[str] = []
    for name, key, over in (("Pa", "pa_max_w", "pa_over_pct"),
                            ("Pg2", "pig2_max_w", "pig2_over_pct")):
        limit = sc.get(key)
        if not limit:
            continue
        text = f"{name} {as_set(limit)} W"
        if sc.get(over):
            text += f" + {as_set(sc[over])} %"
        parts.append(text)
    return parts


def _stop_lines(curves: Optional[Dict], tr: Translator) -> List[ReportLine]:
    """How the curves of the run ended: how many were stopped at a
    protection limit and at which one, how many came out short for
    another reason. Nothing for a record that does not say."""
    if not isinstance(curves, dict) or not curves:
        return []
    total = sum(int(n) for n in curves.values())
    at_limit: Dict[str, int] = {}
    unfinished = without_heater = 0
    for status, count in curves.items():
        limit = CURVE_STOPS_AT_LIMIT.get(status)
        if limit:
            at_limit[limit] = at_limit.get(limit, 0) + int(count)
        elif status == CURVE_STATUS_HEATER_LOST:
            without_heater = int(count)
        elif status != CURVE_STATUS_COMPLETED:
            unfinished += int(count)
    lines: List[ReportLine] = []
    if at_limit:
        parts = [f"{limit} {count}" for limit, count in at_limit.items()]
        lines.append(("body", tr(
            "report.Scan_stops", n=sum(at_limit.values()), total=total,
            parts=tr(LIST_SEPARATOR_KEY).join(parts))))
    else:
        lines.append(("body", tr("report.Scan_stops_none", total=total)))
    if unfinished:
        lines.append(("body", tr("report.Scan_unfinished", n=unfinished)))
    if without_heater:
        lines.append(("body", tr("report.Scan_heater_lost", n=without_heater)))
    return lines


def _nominal_lines(lamp_config: "LampConfig", nominal: object,
                   screen: bool, tr: Translator) -> List[ReportLine]:
    """The catalogue point the measurement is compared at and the
    catalogue limits of the tube."""
    lines: List[ReportLine] = []
    # (one heated by its current has no voltage on its card: "heater 0 V")
    heater = (f"{as_set(lamp_config.ih)} A" if lamp_config.heated_by_current
              else f"{as_set(lamp_config.uh)} V")
    point = dict(ua=as_set(nominal.ua), ug1=as_set(nominal.ug1), heater=heater)
    if screen:
        lines.append(("body", tr("report.Nominal_pentode", **point,
                                 ug2=as_set(nominal.ug2))))
    else:
        lines.append(("body", tr("report.Nominal_triode", **point)))
    limits = [f"{name} {as_set(value)} {unit}"
              for name, value, unit in (
                  ("Pa max", getattr(lamp_config, "pa_max", None), "W"),
                  ("Pg2 max", getattr(lamp_config, "pig2_max", None), "W"),
                  ("Ik max", getattr(lamp_config, "ia_max_limit", None), "mA"),
                  ("Ua max", getattr(lamp_config, "ua_max_limit", None), "V"))
              if value]
    if limits:
        lines.append(("body", tr("report.Nominal_limits",
                                 parts=tr(LIST_SEPARATOR_KEY).join(limits))))
    return lines


class _Notes:
    """The footnotes of the parameter table: each text once, marked in
    the order the rows name it."""

    def __init__(self) -> None:
        self._texts: List[str] = []

    def mark(self, text: str) -> str:
        """The mark of ``text``; an empty text has none."""
        if not text:
            return ""
        if text not in self._texts:
            self._texts.append(text)
        return _NOTE_MARKS[self._texts.index(text)]

    def lines(self) -> List[ReportLine]:
        return [("note", f"{_NOTE_MARKS[i]} {text}")
                for i, text in enumerate(self._texts)]


def _point_text(point: Dict, screen: bool) -> str:
    """A measured point by its voltages."""
    parts = [f"Ua {significant(point.get('ua'))} V",
             f"Ug1 {significant(point.get('ug1'))} V"]
    if screen and point.get("ug2") is not None:
        parts.append(f"Ug2 {significant(point['ug2'])} V")
    return ", ".join(parts)


def _srk_note(basis: Optional[SrkBasis], screen: bool,
              tr: Translator, srk: Dict) -> str:
    """Where and how the S/R/K were obtained, as far as the record says."""
    if basis is None:
        return ""
    parts: List[str] = []
    zone = basis.zone or {}
    if all(zone.get(key) is not None
           for key in ("ua_min", "ua_max", "ug1_min", "ug1_max")):
        text = (f"Ua {as_set(zone['ua_min'])}…{as_set(zone['ua_max'])} V, "
                f"Ug1 {as_set(zone['ug1_min'])}…{as_set(zone['ug1_max'])} V")
        if screen and zone.get("ug2"):
            text += f", Ug2 {as_set(zone['ug2'])} V"
        parts.append(tr("report.Note_zone", zone=text))
    key = _SRK_METHOD_KEYS.get(basis.method)
    if key:
        parts.append(tr(key, n=basis.runs))
    if srk.get(SRK_APPROXIMATE):
        parts.append(tr("report.Srk_approximate"))
    return "; ".join(parts)


def _point_of(nominal: Optional[object]) -> Dict:
    """The catalogue point of a tube by its voltages."""
    return {key: getattr(nominal, key, None) for key in ("ua", "ug1", "ug2")}


class _Table:
    """The parameter table — measured | nominal | per cent of nominal — with a
    footnote saying where and how each value was obtained.

    ``nominal``, ``quality`` — as the sections of the report ask for them:
    ``None`` — a column of dashes. ``screen`` — the tube has a screen with a
    supply of its own, ``tied`` — it was measured with the screen on the anode:
    the current judged is that of the cathode."""

    def __init__(self, nominal: Optional[object], quality: Optional["QualityReport"],
                 screen: bool, tied: bool, tr: Translator) -> None:
        self._nominal = nominal
        self._quality = quality
        self._screen = screen
        self._tied = tied
        self._tr = tr
        self._notes = _Notes()
        self._rows: List[ReportLine] = []

    def lines(self) -> List[ReportLine]:
        if not self._rows:
            return []
        head = _CELL_SEPARATOR.join(self._tr(key) for key in (
            "report.Col_param", "report.Col_measured", "report.Col_nominal", "report.Col_pct"))
        return [("head", head), *self._rows, *self._notes.lines()]

    def _row(self, name: str, measured: str, nominal: str = NO_VALUE,
             score: str = NO_VALUE) -> None:
        self._rows.append(("row", _CELL_SEPARATOR.join((name, measured, nominal, score))))

    def _nominal_cell(self, key: str) -> str:
        value = getattr(self._nominal, key, None)
        return as_set(value) if value else NO_VALUE

    def _score_cell(self, name: str) -> str:
        return percent_text(getattr(self._quality, name, None))

    def currents(self, point: Dict) -> None:
        """The currents of the point the tube was judged at. A scan that does
        not reach around the catalogue ``point`` has none: no current of another
        point is printed in its place."""
        quality, tr = self._quality, self._tr
        if quality is None:
            return
        current = _ROW_CATHODE if self._tied else _ROW_IA
        read = quality.point
        if read is None:
            if quality.point_not_measured:
                mark = self._notes.mark(tr("report.Note_point_not_measured",
                                           point=_point_text(point, self._screen)))
                self._row(current + mark, NO_VALUE, self._nominal_cell("ia"))
            return
        where = tr("report.Note_point_cathode" if self._tied else "report.Note_point",
                   point=_point_text(read, self._screen))
        if read.get(BETWEEN_KEY):
            where += _NOTE_PART_SEPARATOR + tr("report.Note_between")
        mark = self._notes.mark(where)
        self._row(current + mark,
                  significant(quality.current_ma if quality.current_ma is not None
                              else read.get("ia")),
                  self._nominal_cell("ia"), self._score_cell("ia_pct"))
        if self._screen and read.get("ig2") is not None:
            self._row(_ROW_IG2 + mark, significant(read["ig2"]),
                      self._nominal_cell("ig2"), self._score_cell("ig2_pct"))

    def slopes(self, srk: Dict, basis: Optional[SrkBasis]) -> None:
        """S, R and K."""
        where = self._notes.mark(_srk_note(basis, self._screen, self._tr, srk))
        # the slope and the resistance of a tube measured triode-connected
        # are of its anode current alone — the catalogue ones are not
        apart = (self._notes.mark(self._tr("report.Note_tied_slope"))
                 if self._nominal is not None and self._tied else "")
        for name, key in ((_ROW_S, "s"), (_ROW_RI, "r")):
            self._row(name + where + apart, _with_its_spread(srk, key),
                      NO_VALUE if apart else self._nominal_cell(key),
                      self._score_cell(f"{key}_pct"))
        factor = getattr(self._nominal, "k", None)
        if self._screen and factor:
            other = self._notes.mark(self._tr("report.Note_mu_pentode", k=as_set(factor)))
            self._row(_ROW_MU + where + other, _with_its_spread(srk, "k"))
        else:
            self._row(_ROW_MU + where, _with_its_spread(srk, "k"),
                      self._nominal_cell("k"), self._score_cell("k_pct"))


def _with_its_spread(srk: Dict, key: str) -> str:
    """S, R or K, and how far it may be off where that is known."""
    text = of_slopes(significant(srk.get(key)), srk)
    relative = relative_uncertainty(srk.get("uncertainty") or {}, key)
    if srk.get(key) is not None and relative is not None:
        text += f" ±{relative * PERCENT:.0f} %"
    return text


def score_text(score: Optional[float]) -> str:
    """The figure a verdict was given by, in per cent of the nominal: whole
    or, where rounding would carry it over a threshold, with the decimals
    that keep it on its side — "80" beside a "weak" that ends at 80 is a
    contradiction."""
    if score is None:
        return NO_VALUE
    for digits in range(SCORE_DECIMALS + 1):
        shown = round(score, digits) + 0.0
        if verdict_of(shown) == verdict_of(score):
            break
    return f"{shown:.{digits}f}"


def verdict_scale(key: str, tr: Translator) -> str:
    """The scale a verdict is read against, in the words of ``key``."""
    return tr(key, strong=f"{VERDICT_STRONG_MIN_PCT:g}",
              good=f"{VERDICT_GOOD_MIN_PCT:g}", weak=f"{VERDICT_WEAK_MIN_PCT:g}")


def verdict_word(verdict: str, tr: Translator) -> str:
    """A verdict in words. One without a word stays visible as its code: a new
    verdict must not vanish from a report."""
    key = f"report.Verdict_{verdict}"
    word = tr(key)
    return verdict if word == key else word


def _verdict_lines(quality: "QualityReport",
                   tr: Translator) -> List[ReportLine]:
    """The verdict with what it was given by and the scale it is read
    against; of a cold tube, that there is none."""
    if quality.cold:
        return [("body", tr("report.Cold_no_verdict"))]
    if quality.verdict == VERDICT_NA:
        return []
    scores = [(_SCORE_CATHODE if quality.cathode_current else _SCORE_IA,
               quality.ia_pct), (_SCORE_S, quality.s_pct)]
    parts = [f"{name} {percent_text(value)}"
             for name, value in scores if value is not None]
    return [
        ("body", tr("report.Verdict_line", verdict=verdict_word(quality.verdict, tr),
                    score=score_text(quality.score),
                    parts=tr(LIST_SEPARATOR_KEY).join(parts))),
        ("note", verdict_scale("report.Verdict_scale", tr)),
    ]


def _failure_text(code: Optional[str], tr: Translator) -> str:
    """Why the analysis of the stage gave no figures, in words; a code
    without words stays visible as it is."""
    if not code:
        return tr("report.Distortion_no_reason")
    key = f"amp.dist_err_{code}"
    text = tr(key)
    return text if text != key else code


def _stage_block(stage: ReportStage, tr: Translator) -> List[ReportLine]:
    """The stage the working line on the plot belongs to and what its
    analysis gave. An analysis that gave no figures says so: the line is
    on the plot, and a report silent about it reads as a stage that was
    never analysed."""
    figures = stage.figures or {}
    lines: List[ReportLine] = [
        ("body", text) for text in stage_lines(
            stage.params, tr, analysed_swing=figures.get("half_swing"),
            tube_b=stage.tube_b)]
    # a third harmonic the method did not read is a figure of its own (a
    # dash), not an analysis that gave none
    hd3_unread = bool(figures.get(KEY_HD3_NOT_READ))
    if figures.get("hd2") is None or (figures.get("hd3") is None
                                      and not hd3_unread):
        log.warning("PDF report: the stage analysis gave no distortion "
                    "figures (%s)", stage.failure)
        lines.append(("body", tr("report.Distortion_failed",
                                 reason=_failure_text(stage.failure, tr))))
    else:
        # The rule the window and the amplifier report say it by: figures
        # printed without it read as those of a working stage.
        untrusted = (figures_not_to_trust(figures)
                     if figures.get("thd") is not None else "")
        if untrusted:
            lines.append(("body", warned(tr(
                "amp.warn_figures_not_to_trust",
                reason=untrusted_reason(untrusted, tr)))))
        parts = []
        if figures.get("thd") is not None:
            parts.append(f"THD {significant(figures['thd'])} %"
                         + hd2_alone_mark(figures, tr))
        parts.append(f"HD2 {significant(figures['hd2'])} %")
        parts.append("HD3 " + (NO_VALUE if hd3_unread
                               else f"{significant(figures['hd3'])} %"))
        if figures.get("pout_mw"):
            parts.append(f"Pout {power_text(figures['pout_mw'])}")
        method_code = figures.get("method")
        method_key = METHOD_AND_SOURCE_KEYS.get(method_code)
        method = tr(method_key) if method_key else str(method_code or "?")
        lines.append(("body", tr(
            "report.Distortion", method=method,
            figures=tr(LIST_SEPARATOR_KEY).join(parts))))
        if hd3_unread:
            lines.append(("body", warned(tr("amp.warn_hd3_not_read"))))
    if figures.get("ua_0") is not None and figures.get("ia_0") is not None:
        lines.append(("body", tr("report.Q_point",
                                 ua=significant(figures["ua_0"]),
                                 ia=significant(figures["ia_0"]))))
    return lines


def build_report_lines(
    tube_type: str,
    lamp_id: str,
    lamp_config: Optional["LampConfig"] = None,
    points: Optional[List[Dict]] = None,
    srk: Optional[Dict] = None,
    quality: Optional["QualityReport"] = None,
    stage: Optional[ReportStage] = None,
    mfg_date: str = "",
    *,
    sections: Optional[Set[str]] = None,
    scan_meta: Optional[Dict] = None,
    tr: Optional[Translator] = None,
    mode: Optional[str] = None,
    srk_basis: Optional[SrkBasis] = None,
) -> List[ReportLine]:
    """Build the ordered text-body lines of the report (pure content model).

    ``sections=None`` means "all sections" (data presence still gates each
    block); ``tr=None`` renders in English. ``mode`` — the mode the
    measurement was taken in: it is named in the title and chooses the
    catalogue values compared with. ``srk_basis`` — where and how the
    S/R/K were obtained; by default as the record ``scan_meta`` says.
    The date of the DOCUMENT is not a line of the body: it stands in the
    footer, and the header names the date of the measurement.
    """
    tr = tr or translator_for("en")
    secs = SECTION_IDS if sections is None else sections
    scan_meta = scan_meta or {}
    basis = srk_basis if srk_basis is not None else srk_basis_of(scan_meta)
    nominal = nominal_of(lamp_config, mode, points)
    screen_off = screen_off_the_anode(points, mode)
    # a screen with a supply of its own: its voltage is a coordinate of
    # every point and its current a reading of its own
    screen = (mode == TOPOLOGY_PENTODE if mode
              else lamp_config is not None
              and not getattr(lamp_config, "is_triode", False))

    lines: List[ReportLine] = [("title", tr("report.Title", tube=subject_text(
        str(tube_type), str(lamp_id or ""), scan_meta, lamp_config, mode, tr)))]
    name = str(scan_meta.get("name") or "")
    if name or scan_meta.get("timestamp"):
        lines.append(("body", tr(
            "report.Meas_line", name=name or NO_VALUE,
            ts=_measured_when(scan_meta, tr))))
    if mfg_date:
        lines.append(("body", tr("report.Manufactured", date=mfg_date)))

    lines.append(("gap", ""))
    if scan_meta and SECTION_SCAN_SETTINGS in secs:
        lines.extend(_condition_lines(scan_meta, mode, tr, points))
    lines.append(("body", tr("report.Scan_points",
                             n=len(points) if points else 0)))
    lines.append(("gap", ""))

    if lamp_config is not None and nominal is None:
        # a pentode measured triode-connected on a card without the
        # values of that connection: said once, whichever of the two
        # sections would have used them
        if secs & {SECTION_NOMINAL, SECTION_QUALITY}:
            # ... or a screen that followed the anode at a distance: the
            # catalogue gives the connection with the screen ON it
            lines.append(("body", (
                tr("report.No_nominal_screen_off",
                   screen=tracked_screen_text(screen_off))
                if screen_off is not None
                else tr("report.No_nominal_tied"))))
    elif nominal is not None and SECTION_NOMINAL in secs:
        lines.extend(_nominal_lines(lamp_config, nominal, screen, tr))

    table = _Table(nominal if SECTION_NOMINAL in secs else None,
                   quality if SECTION_QUALITY in secs else None,
                   screen, quality is not None and quality.cathode_current, tr)
    table.currents(_point_of(nominal))
    if srk and SECTION_SRK in secs:
        table.slopes(srk, basis)
    lines.extend(table.lines())
    if quality is not None and SECTION_QUALITY in secs:
        lines.extend(_verdict_lines(quality, tr))

    if stage is not None and SECTION_DISTORTION in secs:
        lines.append(("gap", ""))
        lines.extend(_stage_block(stage, tr))
    return lines


def generate_pdf_report(
    path: str,
    tube_type: str,
    lamp_id: str,
    lamp_config: Optional["LampConfig"] = None,
    points: Optional[List[Dict]] = None,
    srk: Optional[Dict] = None,
    quality: Optional["QualityReport"] = None,
    stage: Optional[ReportStage] = None,
    plot_image: Optional[QPixmap] = None,
    transfer_image: Optional[QPixmap] = None,
    mfg_date: str = "",
    *,
    sections: Optional[Set[str]] = None,
    language: str = "en",
    scan_meta: Optional[Dict] = None,
    mode: Optional[str] = None,
    srk_basis: Optional[SrkBasis] = None,
) -> None:
    """Generate a PDF report with tube test results.

    Args:
        path: output PDF file path
        tube_type: tube type name
        lamp_id: lamp identifier
        lamp_config: LampConfig with nominal values
        points: measurement points
        srk: dict with s, r, k values
        quality: QualityReport object
        stage: the stage of the working line on the plot and its figures
        plot_image: QPixmap of the 2D plot
        transfer_image: QPixmap of the transfer plot
        mfg_date: manufacturing date "YYYY-MM" ("" = unknown, line omitted)
        sections: enabled section ids (None = all of ``REPORT_SECTIONS``)
        language: report text locale code (independent from the UI locale)
        scan_meta: the record of the measurement (timestamp / name /
            topology / scan / zone / how the S/R/K were obtained)
        mode: the mode the measurement was taken in
        srk_basis: where and how ``srk`` was obtained, when not as the
            record says

    Raises:
        OSError: when the output file cannot be opened for writing
            (file locked by a viewer, directory missing, no permission).
    """
    tr = translator_for(language or "en")
    secs = SECTION_IDS if sections is None else sections

    lines = build_report_lines(
        tube_type, lamp_id, lamp_config,
        points, srk, quality, stage, mfg_date,
        sections=sections, scan_meta=scan_meta, tr=tr,
        mode=mode, srk_basis=srk_basis,
    )
    with pdf_on_paper(path) as (writer, painter):
        _render_report(
            painter, writer, lines, dt.datetime.now().strftime(DOCUMENT_WHEN),
            plot_image if SECTION_PLOT_CURVES in secs else None,
            transfer_image if SECTION_PLOT_TRANSFER in secs else None,
            tr,
        )


@contextmanager
def pdf_on_paper(path: str) -> Iterator[Tuple[QPdfWriter, QPainter]]:
    """A PDF file on the paper of the printed documents, open to be painted.

    Raises:
        OSError: when the file cannot be opened for writing, or is empty at the
            end. Qt says nothing of it, let alone why (``QPainter.begin()``
            returns False).
    """
    with open(path, "ab"):
        pass
    writer = QPdfWriter(path)
    writer.setPageLayout(QPageLayout(
        QPageSize(QPageSize.PageSizeId.A4),
        QPageLayout.Orientation.Portrait,
        QMarginsF(_PAGE_MARGIN_MM, _PAGE_MARGIN_MM,
                  _PAGE_MARGIN_MM, _PAGE_MARGIN_MM),
    ))
    writer.setResolution(_REPORT_DPI)
    painter = QPainter(writer)
    if not painter.isActive():
        raise OSError(f"cannot write the PDF file: '{path}'")
    try:
        yield writer, painter
    finally:
        painter.end()
    if Path(path).stat().st_size == 0:
        raise OSError(f"PDF write produced an empty file: '{path}'")


def _wrapped(text: str, font: QFont, writer: QPdfWriter,
             width: int) -> List[str]:
    """``text`` broken into lines not wider than ``width`` on the page —
    at word boundaries, and inside a word that alone is wider than the
    line. Nothing of the text is dropped."""
    layout = QTextLayout(text, font, writer)
    option = QTextOption()
    option.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
    layout.setTextOption(option)
    lines: List[str] = []
    layout.beginLayout()
    while True:
        line = layout.createLine()
        if not line.isValid():
            break
        line.setLineWidth(width)
        start = line.textStart()
        lines.append(text[start:start + line.textLength()].rstrip())
    layout.endLayout()
    return lines or [text]


class _Pages:
    """The pages of the report being painted: where the next line goes, and the
    footer each page gets when it is left (``footer`` gives it by the number of
    the page)."""

    def __init__(self, painter: QPainter, writer: QPdfWriter,
                 footer: Callable[[int], str]) -> None:
        self._painter = painter
        self._writer = writer
        self._footer = footer
        self._width, self._height = writer.width(), writer.height()
        self._line = int(writer.resolution() * _LINE_HEIGHT_IN)
        body, self._small = paper_font(), paper_font(_SMALL_FONT_PT)
        self._fonts = {"title": paper_font(_TITLE_FONT_PT, bold=True), "body": body,
                       "head": paper_font(bold=True), "row": body, "note": self._small}
        self._y = 0
        self._number = 1

    def close(self) -> None:
        """Put the footer on the page being left."""
        self._painter.setFont(self._small)
        self._painter.drawText(0, self._height - int(self._line * _FOOTER_RAISE),
                               self._footer(self._number))

    def _new_page(self) -> None:
        self.close()
        self._writer.newPage()
        self._number += 1
        self._y = 0

    def skip(self, lines: float) -> None:
        """Leave the height of so many lines white."""
        self._y += int(self._line * lines)

    def text(self, role: str, text: str) -> None:
        """A line of the report, in as many lines of the page as it takes; one of
        the table is cut to its columns."""
        advance = int(self._line * _ROLE_ADVANCE[role])
        font = self._fonts[role]
        self._painter.setFont(font)
        in_columns = role in _TABLE_ROLES
        for piece in [text] if in_columns else _wrapped(text, font, self._writer, self._width):
            if self._y + advance + self._line > self._height:
                self._new_page()
                self._painter.setFont(font)
            if in_columns:
                self._cells(piece, font)
            else:
                self._painter.drawText(0, self._y + self._line, piece)
            self._y += advance

    def _cells(self, text: str, font: QFont) -> None:
        """One line of the table: every cell in its column, cut to it."""
        metrics = QFontMetrics(font, self._writer)
        starts = [int(self._width * share) for share in _TABLE_COLUMN_SHARES]
        ends = starts[1:] + [self._width]
        gutter = int(self._width * _TABLE_GUTTER_SHARE)
        for cell, start, end in zip(text.split(_CELL_SEPARATOR), starts, ends):
            self._painter.drawText(start, self._y + self._line, metrics.elidedText(
                cell, Qt.TextElideMode.ElideRight, end - start - gutter))

    def picture(self, image: QPixmap) -> None:
        """Draw a picture across the page. One that does not fit under
        what the page holds already starts a new page: shrunk to the
        room left, its text would be too small to read. Only a picture
        taller than a whole page is fitted to the page."""
        width = self._width
        height = int(width * image.height() / max(image.width(), 1))
        if self._y > 0 and height > self._height - self._y - self._line:
            self._new_page()
        available = self._height - self._y - self._line  # the footer line stays free
        if height > available:
            height = available
            width = int(height * image.width() / max(image.height(), 1))
        self._painter.drawPixmap(QRect(0, self._y, width, height), image)
        self._y += height
        self.skip(_SECTION_GAP)


def _render_report(
    painter: QPainter,
    writer: QPdfWriter,
    lines: List[ReportLine],
    timestamp: str,
    plot_image: Optional[QPixmap],
    transfer_image: Optional[QPixmap],
    tr: Optional[Translator] = None,
) -> None:
    """Lay the content lines and plot images out onto the painter."""
    tr = tr or translator_for("en")
    pages = _Pages(painter, writer, lambda number: tr(
        "report.Footer", date=timestamp, page=number, version=APP_VERSION))
    for role, text in lines:
        if role == "gap":
            pages.skip(_ROLE_ADVANCE[role])
        else:
            pages.text(role, text)
    pages.skip(_PLOT_GAP - 1.0)
    for image in (plot_image, transfer_image):
        if image is not None and not image.isNull():
            pages.picture(image)
    pages.close()
