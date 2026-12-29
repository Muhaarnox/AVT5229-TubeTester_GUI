"""Matched pair/quad PDF certificate.

Both matching UIs hand a ``MatchGroup`` here: the Health Match panel
(Ia/S/R at the operating point) and the Compare tab (full-curve match).
No free-text fields by design. The certificate language is the report
language of the configuration (``translator_for``), so a document for a
buyer can be printed in any available locale.

A certificate is read by somebody who was not at the bench: it says what
its delta is a delta of, prints the tiers the delta is read against,
gives the figures of every tube and says in so many words when the group
is not a matched one.
"""

from __future__ import annotations

import logging
from html import escape
from itertools import combinations
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Sequence, Tuple, TypeVar, Union

from PySide6.QtGui import QPixmap

from app.compare_report import ComparedMeasurement, compared_measurement
from app.health_history import (
    COL_INDEX, about_columns, cell_notes, cold_heater_text, drift_text, hold_drift_text, over_pa_max_text)
from app.match_panel import PROTOCOL_ITEMS
from app.match_words import (
    FIGURE_NAMES,
    figure_names,
    figures_and_doubt,
    groups_of_tubes,
    held_differently,
)
from app.pdf_doc import TABLE_OPEN as _TABLE_OPEN
from app.report import mode_word
from app.report_sections import CERT_SECTION_IDS, SECTION_CERT_CONDITIONS, SECTION_CERT_METRICS
from app.stage_text import LIST_SEPARATOR_KEY
from app.ui_theme import AMP_WARNING_HTML_COLOR, COLOR_MUTED_TEXT
from i18n_setup import translator_for
from lm19.app_config import AppConfig
from lm19.calibration import CHANNEL_UA, CHANNEL_UG1, CHANNEL_UG2
from lm19.config import LampConfig
from lm19.constants import PERCENT, TOPOLOGY_PENTODE
from lm19.health_refs import (
    REFERENCE_KIND_DATASHEET,
    REFERENCE_KIND_PERSONAL,
    REFERENCE_KIND_TYPE,
    compared_with,
)
from lm19.label_formats import (
    NO_VALUE, PARTS_SEPARATOR, as_set, of_slopes, significant, warned,
    figure_text, when_text,
    ESTIMATE_MARK,
)
from lm19.measurements import dated_by_its_file
from lm19.quality import AMP_CLASS_A, AMP_CLASS_AB, AMP_CLASS_B
from lm19.tube_matching import (
    DOUBT_TOLD_PCT,
    MATCHING_PROTOCOL_SHARED,
    MATCHING_PROTOCOL_STRICT,
    MEAN_OF_KEY,
    METRIC_KEYS,
    QUALITIES_IN_TOLERANCE,
    QUALITY_GOOD,
    CurveDistanceInfo,
    CurveMatchResult,
    MatchGroup,
    MatchResult,
    TubeRecord,
    best_split_into_pairs,
    delta_quality,
    delta_thresholds,
    entries_of_group,
    entry_section,
    figures_lacking,
    goes_apart,
    measurements_of,
    measurements_of_entry,
    sections_named,
    tube_distance,
)

if TYPE_CHECKING:
    from PySide6.QtWidgets import QWidget

log = logging.getLogger(__name__)


# ── module local constants ──
_HALF = 2.0
_FIRST_SECTION = "1"            # what a tube with one system is measured on
_PAIR_SEPARATOR = " + "
# What a health index was taken against, by the kind of the reference.
_REFERENCE_KEYS = {
    REFERENCE_KIND_DATASHEET: "report.Cert_ref_datasheet",
    REFERENCE_KIND_TYPE: "report.Cert_ref_type",
    REFERENCE_KIND_PERSONAL: "report.Cert_ref_personal",
}
# The name of an amplifier class the curves were weighted for.
_AMP_CLASS_KEYS = {
    AMP_CLASS_A: "compare.match_Class_A",
    AMP_CLASS_AB: "compare.match_Class_AB",
    AMP_CLASS_B: "compare.match_Class_B",
}

Translator = Callable[..., str]
# A tube of a group: its record, or in a match of curves the place of its entry.
_Member = TypeVar("_Member", TubeRecord, int)


def pick_match_group(parent: Optional[QWidget], result: Union[MatchResult, CurveMatchResult],
                     names_in: Callable[[MatchGroup], Sequence[str]] = lambda group: [
                         record.lamp_id for record in group.records]) -> Optional[MatchGroup]:
    """Select a ≥2-tube group from a match result; ``None`` = no groups
    (warned visibly) or user cancel. Single-record "groups" (similar-mode
    ranking rows) are not certificate material. ``names_in`` — what the match
    calls the tubes of a group."""
    from PySide6.QtWidgets import QInputDialog, QMessageBox

    from i18n_setup import t

    groups = groups_of_tubes(result)
    if not groups:
        QMessageBox.warning(parent, t("report.Cert_btn"),
                            t("report.Cert_no_groups"))
        return None
    if len(groups) == 1:
        return groups[0]
    labels = [t("report.Cert_group_label", n=g.number,
                delta=f"{g.delta:.2f}",
                ids=_PAIR_SEPARATOR.join(names_in(g)))
              for g in groups]
    item, ok = QInputDialog.getItem(parent, t("report.Cert_btn"),
                                    t("report.Cert_pick_group"),
                                    labels, 0, False)
    if not ok:
        return None
    return groups[labels.index(item)]


def _line(text: str) -> str:
    return f"<p>{escape(text)}</p>"


def _muted(text: str) -> str:
    return f'<p style="color:{COLOR_MUTED_TEXT}">{escape(text)}</p>'


def _servo_bias(record: TubeRecord) -> Optional[float]:
    """The grid bias the bias servo settled a measurement on; ``None``
    for a run without the servo or a record that did not keep it."""
    servo = ((record.entry or {}).get("health") or {}).get("bias_servo")
    actual = (servo or {}).get("ug1")
    return float(actual) if isinstance(actual, (int, float)) else None


def _table(headings: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    parts = [_TABLE_OPEN, "<tr>" + "".join(
        f"<th>{escape(text)}</th>" for text in headings) + "</tr>"]
    parts.extend("<tr>" + "".join(f"<td>{escape(cell)}</td>"
                                  for cell in row) + "</tr>"
                 for row in rows)
    parts.append("</table>")
    return "".join(parts)


def _head(tube_type: str, group: MatchGroup, tr: Translator,
          amp_class: Optional[str] = None) -> List[str]:
    """The title, the group with its delta and tier, the warning for a
    group that is not a matched one, and the tiers the delta is read
    against. The date of the document stands in the footer."""
    tier = delta_quality(group.delta, amp_class)
    quality = tr(f"report.Cert_q_{tier}")
    parts = [
        f"<h2>{escape(tr('report.Cert_title', tube=tube_type))}</h2>",
        _line(tr(
            "report.Cert_group_line", n=group.number,
            size=len(group.records), delta=f"{group.delta:.2f}",
            quality=quality)),
    ]
    if tier not in QUALITIES_IN_TOLERANCE:
        # the document is issued all the same — and says what it is
        parts.append(
            f'<p style="color:{AMP_WARNING_HTML_COLOR}"><b>'
            + warned(escape(tr("report.Cert_out_of_tolerance", quality=quality,
                               good=tr(f"report.Cert_q_{QUALITY_GOOD}"))))
            + "</b></p>")
    excellent, good, fair = delta_thresholds(amp_class)
    parts.append(_muted(tr(
        "report.Cert_classes", excellent=f"{excellent:g}",
        good=f"{good:g}", fair=f"{fair:g}")))
    return parts


def _how_sections_were_compared(group: MatchGroup, means: Optional[str], tr: Translator) -> List[str]:
    """How the tubes of two sections were compared, said before the figures.
    ``means`` — the words for tubes matched by the mean of their sections;
    None where they were not."""
    if group.section_deltas:
        return [_line(tr(
            "report.Cert_sections_both",
            deltas=tr(LIST_SEPARATOR_KEY).join(
                tr("common.match_Section_delta", an=an,
                   delta=f"{group.section_deltas[an]:.2f}")
                for an in sorted(group.section_deltas))))]
    return [_line(tr(means))] if means is not None else []


def _pair_by_pair(members: Sequence[_Member],
                  distance: Callable[[_Member, _Member], Optional[float]],
                  name: Callable[[_Member], str], tr: Translator,
                  also: Optional[Tuple[str, Callable[[_Member, _Member], str]]] = None) -> List[str]:
    """How far apart every two tubes of a group of more than two are, and the
    two pairs a group of four goes into a stage as. ``distance`` — None for
    two that were not compared; ``also`` — the heading of one more column, and
    what it says of two."""
    headings = [tr("report.Cert_th_pair"), "δ"]
    rows = [[f"{name(a)}{_PAIR_SEPARATOR}{name(b)}", f"{distance(a, b):.2f}"]
            + ([also[1](a, b)] if also is not None else [])
            for a, b in combinations(members, 2) if distance(a, b) is not None]
    if also is not None:
        headings.append(also[0])
    parts = [_line(tr("report.Cert_pairwise")), _table(headings, rows)]
    split = best_split_into_pairs(members, distance)
    if split is not None:
        pairs = [f"{name(a)}{_PAIR_SEPARATOR}{name(b)} "
                 f"(δ {distance(a, b):.2f})" for a, b in split]
        parts.append(_line(tr("report.Cert_split", pairs=tr(LIST_SEPARATOR_KEY).join(pairs))))
    return parts


def _mean(values: Sequence[Optional[float]]) -> Optional[float]:
    """The mean of a figure over the group; None where a tube of it has
    none — the mean of the others is not the group's."""
    known = [value for value in values if value is not None]
    return sum(known) / len(known) if len(known) == len(values) else None


def _deviation(value: Optional[float], mean: Optional[float]) -> str:
    """How far a tube is from the mean of its group, signed per cent."""
    if not mean or value is None:
        return NO_VALUE
    return f"{(value - mean) / mean * PERCENT:+.1f}"


def _spread(values: Sequence[Optional[float]]) -> str:
    """Half of the range of a metric over the group, per cent of its
    mean: two tubes at 95 and 105 are "±5 %"."""
    mean = _mean(values)
    if not mean:
        return NO_VALUE
    return f"{(max(values) - min(values)) / (_HALF * mean) * PERCENT:.1f}"


def _reference_words(record: TubeRecord, tr: Translator) -> str:
    """What the index of a measurement was taken against."""
    kind, name = compared_with(record.entry or {})
    key = _REFERENCE_KEYS.get(kind)
    return tr(key, name=name or record.lamp_id) if key else (
        kind or tr("report.Cert_ref_unknown"))


def _one_scale(records: Sequence[TubeRecord]) -> bool:
    """Whether the health indices of these measurements may stand side by
    side. An index is a share of a reference: 100 of one tube against its own
    baseline and 100 of another against another's are no equal tubes."""
    against = {compared_with(record.entry or {}) for record in records}
    lamps = {record.lamp_id for record in records}
    return len(against) == 1 and not (
        len(lamps) > 1
        and next(iter(against))[0] == REFERENCE_KIND_PERSONAL)


def _index_text(record: TubeRecord) -> str:
    """The health index of a tube, with the sign of one that was worked out at
    another point than its test was taken at."""
    about = any(COL_INDEX in about_columns(part.entry or {}) for part in measurements_of(record))
    return f"{ESTIMATE_MARK if about else ''}{figure_text(record.index, 0)}"


def _index_line(shown: Sequence[TubeRecord], names: Callable[[TubeRecord], str],
                tr: Translator) -> List[str]:
    """What the health indices of these tubes, which have one, are taken
    against; where that is not one reference, the indices themselves, each
    with its own."""
    if not shown:
        return []
    if _one_scale(shown):
        return [_muted(tr("report.Cert_index_against",
                          reference=_reference_words(shown[0], tr)))]
    return [_line(tr(
        "report.Cert_index_apart", list=tr(LIST_SEPARATOR_KEY).join(
            tr("report.Cert_index_of", lamp=names(record),
               index=_index_text(record),
               reference=_reference_words(record, tr))
            for record in shown)))]


def _figures_notes(records: Sequence[TubeRecord],
                   tr: Translator) -> List[str]:
    """What has to be known of the figures of the table: S and R
    recalculated to another current, an older measurement in the place of the
    latest, tests that do not repeat, tubes that were not held alike, a dash."""
    parts = [part for record in records for part in measurements_of(record)]
    separator = tr(LIST_SEPARATOR_KEY)
    notes: List[str] = []
    brought = [record.lamp_id for record in records if record.brought]
    if brought:
        notes.append(tr("report.Cert_brought",
                        lamps=separator.join(brought)))
    for part in parts:
        if part.instead_of is not None:
            notes.append(tr(
                "report.Cert_instead", lamp=part.lamp_id,
                when=when_text(part.timestamp),
                latest=when_text(part.instead_of.timestamp),
                figures=figure_names(figures_lacking(part.instead_of))))
    for part in (part for record in records for part in (record.sections or (record,))):
        if goes_apart(part):
            notes.append(tr("report.Cert_goes_apart", lamp=part.lamp_id,
                            figures=figures_and_doubt(goes_apart(part), tr)))
    held = held_differently(records, tr)
    if held:
        notes.append(held)
    if any(figures_lacking(part) for part in parts):
        notes.append(tr("report.Cert_not_measured"))
    return [_muted(note) for note in notes]


def _doubts(parts: Sequence[TubeRecord], names: Callable[[TubeRecord], str],
            lamp: Optional[LampConfig], cfg: Optional[AppConfig], tr: Translator) -> List[str]:
    """What a buyer has to know of the tests the figures are of, and the
    history of the seller says by its marks: a tube tested over its anode
    rating, one that was not heated through, one whose current had not settled or
    had gone far before it did."""
    def told_of(entry: Dict) -> List[str]:
        far = [text(entry, cfg, tr) for text in (drift_text, hold_drift_text)] if cfg is not None else []
        return [over_pa_max_text(entry, lamp, tr), cold_heater_text(entry, tr), *(warned(said) for said in far if said)]

    return [f'<p style="color:{AMP_WARNING_HTML_COLOR}">{escape(names(part))}: {escape(said)}</p>'
            for part in parts for said in told_of(part.entry or {}) if said]


def _voltage(output: str, conditions: Dict) -> str:
    """A voltage of the operating point; one the record does not name is no
    nought."""
    name, value = output.capitalize(), conditions.get(output)
    return f"{name} {NO_VALUE}" if value is None else f"{name} {as_set(value)} V"


def _conditions_of(records: Sequence[TubeRecord], protocol: Optional[str],
                   tr: Translator) -> List[str]:
    """The operating point the tubes were measured at, and the protocol they
    were matched by."""
    entry = records[0].entry or {}
    conditions = entry.get("conditions") or {}
    if not conditions:
        return []
    # health measurements store the mode as conditions["ug2_mode"]
    mode = str(conditions.get("ug2_mode") or conditions.get("mode")
               or entry.get("ug2_mode") or "")
    point = [_voltage(CHANNEL_UA, conditions), _voltage(CHANNEL_UG1, conditions)]
    # a screen voltage is part of the point where the screen has a
    # supply of its own
    if mode == TOPOLOGY_PENTODE:
        point.append(_voltage(CHANNEL_UG2, conditions))
    parts = [_line(tr(
        "report.Cert_conditions",
        point=tr(LIST_SEPARATOR_KEY).join(point),
        mode=mode_word(mode, tr) or NO_VALUE,
    ))]
    if protocol:
        # the words the Match panel offers the protocol by; one
        # without words stays visible as its code
        key = dict(PROTOCOL_ITEMS).get(protocol)
        parts.append(_line(tr("report.Cert_protocol", protocol=tr(key) if key else protocol)))
    # (Matched for one common bias, the tubes are given at the plan bias
    # itself.)
    if conditions.get("bias_servo") and protocol != MATCHING_PROTOCOL_SHARED:
        parts.extend(_servo_notes(records, protocol, tr))
    return parts


def _servo_notes(records: Sequence[TubeRecord], protocol: Optional[str], tr: Translator) -> List[str]:
    """The operating point names the plan bias; under the servo every tube was
    measured at the bias that brought it to the reference current — said,
    with the range of those biases."""
    biases = [bias for bias in (
        _servo_bias(part) for rec in records
        for part in (rec.sections or (rec,))) if bias is not None]
    notes = [_line(tr("report.Cert_servo", lo=significant(min(biases)),
                      hi=significant(max(biases))))] if biases else []
    if protocol == MATCHING_PROTOCOL_STRICT:
        # what the Match panel says of such a pool
        notes.append(_muted(tr("report.Cert_servo_strict")))
    return notes


class _HealthFigures:
    """The figures that were compared: of a tube matched section by section —
    each section, against the same section of the other tubes; of a tube
    matched as the mean of its sections — the mean."""

    def __init__(self, records: Sequence[TubeRecord], lamp: Optional[LampConfig],
                 cfg: Optional[AppConfig], tr: Translator) -> None:
        self._records = records
        self._lamp, self._cfg = lamp, cfg
        self._tr = tr
        self._shown = [part for rec in records for part in (rec.sections or (rec,))]
        self._of_section: Dict[str, List[TubeRecord]] = {}
        for part in self._shown:
            self._of_section.setdefault(sections_named(part), []).append(part)
        # the section of a twin tube is told only where there is one
        self._twin = any(name != _FIRST_SECTION for name in self._of_section)
        # (an index of another scale is no figure to stand beside the others)
        self._with_index = [rec for rec in self._shown if rec.index is not None and not any(
            COL_INDEX in cell_notes(part.entry or {}, lamp, cfg) for part in measurements_of(rec))]

    def told(self) -> List[str]:
        """The table, what has to be known to read it, and the spread of each
        figure over the group."""
        tests = [part for rec in self._shown for part in measurements_of(rec)]
        return [self._as_a_table(), *_figures_notes(self._records, self._tr),
                *_doubts(tests, self._called, self._lamp, self._cfg, self._tr),
                *_index_line(self._with_index, self._called, self._tr), *self._spreads()]

    def _called(self, rec: TubeRecord) -> str:
        return rec.lamp_id + (f"{PARTS_SEPARATOR}{sections_named(rec)}" if self._twin else "")

    def _as_a_table(self) -> str:
        tr = self._tr
        means_of = {name: {key: _mean([getattr(r, key) for r in parts_of]) for key in METRIC_KEYS}
                    for name, parts_of in self._of_section.items()}
        side_by_side = bool(self._with_index) and _one_scale(self._with_index)
        headings = [tr("report.Cert_th_lamp"),
                    *([tr("report.Cert_th_an")] if self._twin else []),
                    tr("report.Cert_th_ts"), tr("report.Cert_th_mfg"),
                    "Ia, mA", "S, mA/V", "R, kΩ",
                    tr("report.Cert_th_dev", metric="Ia"),
                    tr("report.Cert_th_dev", metric="S"),
                    *([tr("report.Cert_th_index")] if side_by_side else [])]
        rows: List[List[str]] = []
        for rec in self._shown:
            of_the_group = means_of[sections_named(rec)]
            row = [rec.lamp_id, *([sections_named(rec)] if self._twin else []),
                   when_text(rec.timestamp),
                   str((rec.entry or {}).get("mfg_date", "") or NO_VALUE),
                   figure_text(rec.ia, 1), figure_text(rec.s, 2), figure_text(rec.r, 2),
                   _deviation(rec.ia, of_the_group["ia"]),
                   _deviation(rec.s, of_the_group["s"])]
            if side_by_side:
                row.append(_index_text(rec) if rec in self._with_index else NO_VALUE)
            rows.append(row)
        return _table(headings, rows)

    def _spreads(self) -> List[str]:
        """... of each section: the two are never mixed."""
        tr, lines = self._tr, []
        for name in sorted(self._of_section):
            parts_of = self._of_section[name]
            spread = tr("report.Cert_spread",
                        ia=_spread([r.ia for r in parts_of]),
                        s=_spread([r.s for r in parts_of]),
                        r=_spread([r.r for r in parts_of]))
            lines.append(_line(spread if len(self._of_section) == 1
                               else tr("report.Cert_of_section", an=name, text=spread)))
        return lines


def build_health_cert_fragments(
    group: MatchGroup,
    *,
    tube_type: str,
    sections: Optional[frozenset] = None,
    tr: Optional[Translator] = None,
    result: Optional[MatchResult] = None,
    lamp: Optional[LampConfig] = None,
    cfg: Optional[AppConfig] = None,
) -> List[str]:
    """Certificate body for a Health match group (Ia/S/R at the OP).

    ``result`` — the match result the group comes from: it says what the
    delta was computed with (weights, protocol). Without
    it the certificate still gives the figures of the tubes, but not the
    make-up of the delta. ``lamp``, the card of the type, and ``cfg`` tell
    what has to be known of a record made before its test kept it.
    """
    tr = tr or translator_for("en")
    secs = CERT_SECTION_IDS if sections is None else sections
    records = list(group.records)
    weights = (result.weights if result is not None else None) or {}
    parts = _head(tube_type, group, tr)
    if group.doubt > 0.0:
        parts.append(_line(tr("report.Cert_known_to", pct=f"{group.doubt:.1f}")))
    parts.append(_muted(tr("report.Cert_basis_health")))
    if weights:
        counted = [f"{FIGURE_NAMES[key]} {as_set(weights[key])}"
                   for key in METRIC_KEYS if weights.get(key)]
        parts.append(_muted(tr(
            "report.Cert_delta_health",
            weights=tr(LIST_SEPARATOR_KEY).join(counted))))

    if SECTION_CERT_CONDITIONS in secs:
        parts.extend(_conditions_of(records, result.protocol if result is not None else None, tr))

    if SECTION_CERT_METRICS in secs:
        parts.extend(_how_sections_were_compared(
            group, "report.Cert_sections_mean" if any(rec.mean_of for rec in records) else None, tr))
        parts.extend(_HealthFigures(records, lamp, cfg, tr).told())
        # shared_bias protocol: the buyer of a common-bias amp cares about
        # exactly this number — the current split the pair will settle at.
        if group.iq_imbalance_ma is not None:
            parts.append(_line(tr("report.Cert_iq_imbalance", ma=f"{group.iq_imbalance_ma:.1f}")))
        if len(records) > 2 and weights:
            parts.extend(_pair_by_pair(
                records, lambda a, b: tube_distance(a, b, weights), lambda rec: rec.lamp_id, tr))
    return parts


def _at_the_catalogue_point(measurement: ComparedMeasurement) -> str:
    """The current of a tube read off its curves at the catalogue
    point; a dash where the scan does not reach around that point (the
    reading itself says so) or the catalogue has none for the tube in its
    mode. The catalogue voltage is a setpoint and the ends of a scan are
    readings: a scan begun at -7.3 V that reads -7.28 V was taken there."""
    quality = measurement.quality
    if quality is None or quality.point is None:
        return NO_VALUE
    return significant(quality.current_ma)


def _measurements_table(
    shown: Sequence[Tuple[str, Dict]],
    lamp_of: Callable[[Dict], Optional[object]],
    mode_of: Callable[[Dict], str],
    tr: Translator,
) -> str:
    """The measurements of a group matched by curves, each with the name of
    its tube: a tube matched by both sections, or by their mean, has a row for
    each."""
    # the section of a twin tube is a column only where there is one
    twin = any(entry_section(e) != int(_FIRST_SECTION) for _name, e in shown)
    headings = [tr("report.Cert_th_lamp"),
                *([tr("report.Cert_th_an")] if twin else []),
                tr("report.Cert_th_name"),
                tr("report.Cert_th_mfg"), tr("report.Cert_th_ts"),
                tr("report.Cert_th_ia_point"), "S, mA/V"]
    rows = []
    for name, e in shown:
        measured = compared_measurement(e, lamp_of(e), mode_of(e))
        data, taken = e.get("data") or {}, when_text(str(e.get("timestamp", "")))
        rows.append([
            name, *([str(entry_section(e))] if twin else []),
            str(e.get("name", "")),
            str(e.get("mfg_date") or data.get("mfg_date") or NO_VALUE),
            tr("report.Taken_by_the_file", when=taken) if dated_by_its_file(data) else taken,
            _at_the_catalogue_point(measured),
            of_slopes(significant((measured.srk or {}).get("s")), measured.srk or {})])
    return _table(headings, rows)


def build_compare_cert_fragments(
    group: MatchGroup,
    *,
    tube_type: str,
    entries: List[Dict],
    pair_info: Dict[Tuple[int, int], CurveDistanceInfo],
    amp_class: Optional[str] = None,
    sections: Optional[frozenset] = None,
    tr: Optional[Translator] = None,
    lamp_of: Optional[Callable[[Dict], Optional[object]]] = None,
    mode_of: Optional[Callable[[Dict], str]] = None,
) -> List[str]:
    """Certificate body for a Compare curve-match group.

    ``entries`` is the entry list the match ran on (``entries_of_group``);
    ``pair_info`` is ``CurveMatchResult.pair_info``. ``lamp_of`` and
    ``mode_of`` give the configuration of the tube type of an entry and the
    mode it was taken in: with them every tube is printed with its current at
    the catalogue point and its slope.
    """
    tr = tr or translator_for("en")
    secs = CERT_SECTION_IDS if sections is None else sections
    lamp_of = lamp_of or (lambda _entry: None)
    mode_of = mode_of or (lambda _entry: "")
    parts = _head(tube_type, group, tr, amp_class)
    parts.append(_muted(tr("report.Cert_basis_compare")))
    class_key = _AMP_CLASS_KEYS.get(amp_class or "")
    parts.append(_muted(tr(
        "report.Cert_delta_compare",
        cls=tr(class_key) if class_key else (amp_class or NO_VALUE))))

    places = [i for i in entries_of_group(group) if i < len(entries)]

    def info_of(a: int, b: int) -> Optional[CurveDistanceInfo]:
        return pair_info.get((min(a, b), max(a, b)))

    def distance(a: int, b: int) -> Optional[float]:
        info = info_of(a, b)
        return None if info is None else info.distance

    def name(place: int) -> str:
        return str(entries[place].get("lamp_id", ""))

    if SECTION_CERT_CONDITIONS in secs and places:
        parts.append(_line(tr(
            "report.Cert_mode_line",
            mode=mode_word(mode_of(entries[places[0]]), tr) or NO_VALUE)))

    if SECTION_CERT_METRICS in secs:
        of_means = any(MEAN_OF_KEY in entries[place] for place in places)
        parts.extend(_how_sections_were_compared(
            group, "report.Cert_sections_mean_curves" if of_means else None, tr))
        parts.append(_measurements_table(
            [(name(place), member) for place in places
             for member in measurements_of_entry(entries[place])], lamp_of, mode_of, tr))
        parts.append(_muted(tr("report.Cert_note_curves")))

        compared = [info for a, b in combinations(places, 2)
                    for info in (info_of(a, b),) if info is not None]
        doubt = max((info.doubt for info in compared), default=0.0)
        if doubt >= DOUBT_TOLD_PCT:
            # the tubes were scanned at other grid voltages, a wide step
            # apart: the currents between two curves are not measured ones
            parts.append("<p>" + warned(escape(tr(
                "report.Cert_doubt", pct=f"{doubt:.1f}"))) + "</p>")
        if len(places) == 2 and compared:
            parts.append(_line(tr("report.Cert_common_points", n=compared[0].n_points)))
        if len(places) > 2:
            parts.extend(_pair_by_pair(
                places, distance, name, tr,
                also=(tr("report.Cert_th_points"), lambda a, b: str(info_of(a, b).n_points))))
    return parts


def generate_certificate_pdf(
    path: str,
    *,
    fragments: List[str],
    image: Optional[QPixmap] = None,
    image_caption: str = "",
    tr: Optional[Translator] = None,
) -> None:
    """Write the certificate PDF (shared HTML printer, footer appended).

    Raises:
        OSError: when the file cannot be written (see ``pdf_doc``).
    """
    from app.pdf_doc import print_html_pdf, report_footer

    images = [(image_caption, image)] if image is not None else []
    print_html_pdf(path, fragments, images,
                   footer=report_footer(tr or translator_for("en")))
