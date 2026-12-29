"""Comparative test report — several measurements side by side.

What Compare writes when several measurements go into ONE document: a
row of a table per measurement (the tube and the lamp, the mode, where
its current was read and what it is against the catalogue, its S/R/K,
its verdict) and one plot with the curves of all of them, a line style
and a marker per measurement. Every measurement is compared with the
catalogue values of ITS tube in ITS mode: nothing is merged, so tubes of
different types and one tube in two connections can stand in one table.
"""

import textwrap
from dataclasses import dataclass
from html import escape
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

from PySide6.QtGui import QPixmap

from app.exports.pictures import Member
from app.pdf_doc import TABLE_OPEN_WIDE as _TABLE_OPEN
from app.report import (
    mode_word, score_text, section_word, subject_text, verdict_scale, verdict_word,
)
from app.report_sections import COMPARISON_SECTION_IDS, SECTION_CMP_TABLE
from app.ui_theme import COLOR_MUTED_TEXT
from i18n_setup import translator_for
from lm19.constants import TOPOLOGY_PENTODE, UG2_ROUND
from lm19.label_formats import (
    NO_VALUE,
    as_set,
    of_slopes,
    percent_text,
    significant,
    tracked_screen_text,
    when_text,
    PARTS_SEPARATOR,
)
from lm19.measurements import dated_by_its_file
from lm19.plotting.grids import (
    grid_steps_of,
    level_to_start_with,
    nominal_key,
    reads_a_screen,
    screen_levels,
)
from lm19.quality import VERDICT_NA, QualityReport, compute_quality, nominal_of


# ── module local constants ──
_POINT_SEPARATOR = " / "
# Twelve columns stand across an upright page in this size of text.
_TABLE_FONT_PT = 8
# A cell whose text is one piece — a number, a date, a short word — is
# never broken: a column too narrow for it would break it mid-word. A few
# words of the program (a heading, a mode) are laid in lines of so many signs:
# in one they took the width of the page from the words of the user.
_CELL_WHOLE = (f"<{{tag}} style='font-size:{_TABLE_FONT_PT}pt; "
               "white-space:nowrap'>")
_SIGNS_IN_A_LINE = 14
# A cell of free text is broken between its words: its column has what the
# others leave of the page, which has to be a word at least.
_CELL_WORDS = f"<{{tag}} style='font-size:{_TABLE_FONT_PT}pt'>"
_LINE_BREAK = "<br>"
_SCREEN_READING = "ug2"         # the key of a point, see the point format

Translator = Callable[..., str]


@dataclass(frozen=True)
class ComparedMeasurement:
    """One measurement of the comparison, scored against the catalogue
    values of its own tube in its own mode."""

    tube_type: str
    lamp_id: str
    name: str
    taken: str
    mode: str
    points: List[Dict]
    srk: Optional[Dict]
    # None — the program does not know the tube
    quality: Optional[QualityReport]
    # the catalogue values compared with; None — unknown tube, or no
    # values for this mode
    nominal: Optional[object]
    # the record of the measurement and the configuration of its tube: what
    # names the section of a double tube
    record: Optional[Dict] = None
    lamp: Optional[object] = None

    @property
    def screen(self) -> bool:
        """A screen with a supply of its own."""
        return self.mode == TOPOLOGY_PENTODE


def compared_measurement(entry: Dict, lamp: Optional[object],
                         mode: str) -> ComparedMeasurement:
    """An entry of the Compare table as a row of the comparison.
    ``lamp`` — the configuration of its tube type (None for a type the
    program does not know), ``mode`` — the mode it was taken in."""
    data = entry.get("data")
    record = data if isinstance(data, dict) else {}
    points = list(entry.get("points") or [])
    srk = record.get("srk") or None
    return ComparedMeasurement(
        tube_type=str(entry.get("lamp_type") or ""),
        lamp_id=str(entry.get("lamp_id") or ""),
        name=str(entry.get("name") or ""),
        taken=str(entry.get("timestamp") or record.get("timestamp") or ""),
        mode=mode,
        points=points,
        srk=srk,
        quality=(compute_quality(points, lamp, srk, mode=mode, srk_points=record.get("srk_points") or ())
                 if lamp is not None else None),
        nominal=nominal_of(lamp, mode, points),
        record=record,
        lamp=lamp,
    )


def legend_labels(measurements: Sequence[ComparedMeasurement],
                  tr: Optional[Translator] = None) -> List[str]:
    """What each measurement is called on the plot: its tube, lamp and
    mode. Two that read alike are told apart by the name of the
    measurement, and by their number in the table when the names read
    alike too — two lines of one name cannot be told apart."""
    tr = tr or translator_for("en")
    labels = [subject_text(m.tube_type, m.lamp_id, m.record, m.lamp, m.mode, tr)
              for m in measurements]
    for attempt in ("name", "number"):
        repeated = {label for label in labels if labels.count(label) > 1}
        if not repeated:
            break
        for index, measurement in enumerate(measurements):
            if labels[index] not in repeated:
                continue
            extra = (measurement.name if attempt == "name"
                     else f"#{index + 1}")
            if extra:
                labels[index] += PARTS_SEPARATOR + extra
    return labels


def drawn_curves(
    measurement: ComparedMeasurement,
) -> Tuple[List[Dict], Optional[float]]:
    """The curves the plot of a comparison draws of a measurement, and
    the screen voltage they were taken at (None — the tube has no screen
    of its own).

    A scan taken at several screen voltages is drawn at ONE of them —
    the nearest to the catalogue point of its tube, the highest when the
    catalogue names none: the families of several screen levels of
    several tubes laid on one plot cannot be told apart.
    """
    points = measurement.points
    if not measurement.screen:
        # A screen that follows the anode reads another voltage at every
        # point: left in, each point would pass for a curve of its own.
        return [{key: value for key, value in point.items()
                 if key != _SCREEN_READING} for point in points], None
    levels = screen_levels(points)
    if not levels:
        return points, None
    nominal = measurement.nominal
    level = level_to_start_with(levels, getattr(nominal, "ug2", 0.0) or 0.0)
    kept = [point for point in points if reads_a_screen(point)
            and nominal_key(round(point["ug2"], UG2_ROUND), levels) == level]
    return kept, level


def overlay_members(
    measurements: Sequence[ComparedMeasurement],
    tr: Optional[Translator] = None,
    labels: Optional[Sequence[str]] = None,
) -> List[Member]:
    """What the plot of a comparison shows, a member for every
    measurement. The name is the one its row of the table goes by
    (``labels`` — other names, one per measurement) and says the screen
    voltage of the curves drawn (:func:`drawn_curves`)."""
    tr = tr or translator_for("en")
    names = (list(labels) if labels is not None
             else legend_labels(measurements, tr))
    members: List[Member] = []
    for name, measurement in zip(names, measurements):
        points, level = drawn_curves(measurement)
        if level is not None:
            name = PARTS_SEPARATOR.join(part for part in (
                name, tr("report.Cmp_level", v=significant(level)))
                if part)
        members.append(Member(name, points, grid_steps_of(measurement.record)))
    return members


def _when(measurement: ComparedMeasurement, tr: Translator) -> List[str]:
    """The lines of the cell that says when a measurement was taken: its
    date, its time of day — and that they are those of an imported file."""
    lines = when_text(measurement.taken).split()
    if lines and dated_by_its_file(measurement.record):
        lines.append(tr("report.Cmp_date_of_the_file"))
    return lines


def _point_cell(measurement: ComparedMeasurement) -> str:
    quality = measurement.quality
    point = quality.point if quality is not None else None
    if point is None:
        return NO_VALUE
    volts = [point.get("ua"), point.get("ug1")]
    if measurement.screen and point.get("ug2") is not None:
        volts.append(point["ug2"])
    return _POINT_SEPARATOR.join(significant(value) for value in volts)


def _cell(tag: str, content: object, whole: bool = True) -> str:
    """A cell of the table. ``content`` — its text, or the lines of it;
    ``whole`` — the lines are never broken (those of the user's words are,
    between the words)."""
    lines = [content] if isinstance(content, str) else list(content)
    opened = (_CELL_WHOLE if whole else _CELL_WORDS).format(tag=tag)
    return (opened + _LINE_BREAK.join(escape(line) for line in lines)
            + f"</{tag}>")


def _in_lines(text: str) -> List[str]:
    """A few words of the program in lines short enough for a column of
    figures; none begins with the slash between two quantities."""
    return textwrap.wrap(text.replace(" /", "\N{NO-BREAK SPACE}/"), _SIGNS_IN_A_LINE,
                         break_long_words=False)


# The cells of a row that hold the words of the user: the lamp, the name of
# the measurement.
_WORD_COLUMNS = (1, 2)


def _row_cells(number: int, measurement: ComparedMeasurement,
               tr: Translator) -> List[object]:
    quality = measurement.quality
    srk = measurement.srk or {}

    def against_nominal(text: str, share: str) -> List[str]:
        """A figure and, under it, its share of the nominal — one of those
        the verdict is given by."""
        percent = getattr(quality, share, None)
        return [text, *([] if percent is None else [percent_text(percent)])]

    slopes = {key: of_slopes(significant(srk.get(key)), srk) for key in ("s", "r", "k")}

    judged = quality is not None and quality.verdict != VERDICT_NA
    return [
        str(number),
        [line for line in (
            PARTS_SEPARATOR.join(
                part for part in (measurement.tube_type, measurement.lamp_id)
                if part),
            section_word(measurement.record, measurement.lamp, tr)) if line],
        measurement.name or NO_VALUE,
        _when(measurement, tr) or NO_VALUE,
        _in_lines(mode_word(measurement.mode, tr)) or NO_VALUE,
        _point_cell(measurement),
        against_nominal(significant(getattr(quality, "current_ma", None)), "ia_pct"),
        against_nominal(slopes["s"], "s_pct"),
        slopes["r"],
        slopes["k"],
        f"{score_text(quality.score)} %" if judged else NO_VALUE,
        verdict_word(quality.verdict, tr) if judged else NO_VALUE,
    ]


def _catalogue_point(measurement: ComparedMeasurement, tr: Translator) -> str:
    """The voltages the catalogue gives the current of its tube at."""
    nominal = measurement.nominal
    volts = {"ua": as_set(nominal.ua), "ug1": as_set(nominal.ug1)}
    return (tr("report.Cmp_point_pentode", ug2=as_set(nominal.ug2), **volts) if measurement.screen
            else tr("report.Cmp_point_triode", **volts))


def _nominal_notes(measurements: Sequence[ComparedMeasurement],
                   tr: Translator) -> List[str]:
    """What each kind of tube among the measurements is compared with:
    one line per tube type and mode, in the order of the table."""
    # (by its number in the table)
    notes: List[str] = [
        tr("report.Cmp_cold", who=f"#{number}") for number, measurement in enumerate(measurements, start=1)
        if measurement.quality is not None and measurement.quality.cold]
    notes += [f"#{number}: " + tr("report.Note_point_not_measured", point=_catalogue_point(measurement, tr))
              for number, measurement in enumerate(measurements, start=1)
              if measurement.nominal is not None and measurement.quality is not None
              and measurement.quality.point is None and not measurement.quality.cold]
    seen: Set[Tuple[str, str, Optional[int]]] = set()
    for measurement in measurements:
        # a screen that followed the anode at a distance is a kind of
        # its own: the catalogue values of the connection are not its
        offset = (measurement.quality.screen_offset_v
                  if measurement.quality is not None else None)
        kind = (measurement.tube_type, measurement.mode,
                None if offset is None else round(offset))
        if kind in seen:
            continue
        seen.add(kind)
        who = PARTS_SEPARATOR.join(
            part for part in (measurement.tube_type,
                              mode_word(measurement.mode, tr)) if part)
        nominal = measurement.nominal
        if offset is not None:
            notes.append(tr("report.Cmp_screen_off", who=who,
                            screen=tracked_screen_text(offset)))
            continue
        if nominal is None:
            notes.append(tr("report.Cmp_no_nominal", who=who))
            continue
        notes.append(tr(
            "report.Cmp_nominal", who=who, point=_catalogue_point(measurement, tr),
            ia=as_set(nominal.ia) if nominal.ia else NO_VALUE))
    return notes


def build_comparison_fragments(
    measurements: Sequence[ComparedMeasurement],
    *,
    sections: Optional[Set[str]] = None,
    tr: Optional[Translator] = None,
) -> List[str]:
    """The body of the comparative report as HTML fragments."""
    tr = tr or translator_for("en")
    secs = COMPARISON_SECTION_IDS if sections is None else sections
    tubes: List[str] = []
    for measurement in measurements:
        if measurement.tube_type and measurement.tube_type not in tubes:
            tubes.append(measurement.tube_type)
    parts = [
        "<h2>" + escape(tr("report.Cmp_title", tubes=", ".join(tubes)))
        + "</h2>",
        "<p>" + escape(tr("report.Cmp_count", n=len(measurements)))
        + "</p>",
    ]
    if SECTION_CMP_TABLE not in secs:
        return parts

    headings = ["#", tr("report.Cmp_th_lamp"), tr("report.Cmp_th_name"),
                tr("report.Cmp_th_taken"), tr("report.Cmp_th_mode"),
                tr("report.Cmp_th_point"), "Ia, mA", "S, mA/V", "Ri, kΩ", "µ",
                tr("report.Col_pct"), tr("report.Cmp_th_verdict")]
    rows = [_TABLE_OPEN,
            "<tr>" + "".join(
                _cell("th", _in_lines(text), whole=column not in _WORD_COLUMNS)
                for column, text in enumerate(headings)) + "</tr>"]
    for number, measurement in enumerate(measurements, start=1):
        cells = _row_cells(number, measurement, tr)
        rows.append("<tr>" + "".join(
            _cell("td", cell, whole=column not in _WORD_COLUMNS)
            for column, cell in enumerate(cells)) + "</tr>")
    rows.append("</table>")
    parts.append("".join(rows))

    notes = [tr("report.Cmp_note_point"),
             verdict_scale("report.Cmp_note_verdict", tr),
             *_nominal_notes(measurements, tr),
             tr("report.Cmp_note_srk")]
    parts.append(f'<p style="color:{COLOR_MUTED_TEXT}">'
                 + _LINE_BREAK.join(escape(note) for note in notes) + "</p>")
    return parts


def generate_comparison_pdf(
    path: str,
    *,
    fragments: List[str],
    image: Optional[QPixmap] = None,
    image_caption: str = "",
    tr: Optional[Translator] = None,
) -> None:
    """Write the comparative report PDF (shared HTML printer).

    Raises:
        OSError: when the file cannot be written (see ``pdf_doc``).
    """
    from app.pdf_doc import print_html_pdf, report_footer

    images = [(image_caption, image)] if image is not None else []
    print_html_pdf(path, fragments, images,
                   footer=report_footer(tr or translator_for("en")))
