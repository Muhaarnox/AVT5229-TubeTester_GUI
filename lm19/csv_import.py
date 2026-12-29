"""Universal CSV/TSV importer for tube measurement data.

Handles CSV files from LM19 own export, uTracer (via Excel), and other
tube testers. Provides auto-detection of separator and column mapping, and
of a file of the program's own what it says of its measurements.

No Qt dependency -- pure business logic, fully testable.
"""


from __future__ import annotations

import csv
import logging
import math
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from lm19.constants import UG2_MODES
from lm19.csv_export import (
    EXPORT_MARK,
    LAMP_ID_COLUMN,
    LAMP_TYPE_COLUMN,
    MATRIX_MARK,
    MFG_COLUMN,
    SAID_DATE,
    SAID_DATE_OF_A_FILE,
    SAID_GRID,
    SAID_LAMP,
    SAID_MFG,
    SAID_MODE,
    SAID_NAME,
    SAID_SECTION,
    SAID_SERIES,
    SAID_TUBE,
    SERIES_COLUMN,
    SERIES_COLUMNS,
)
from lm19.label_formats import MINUS_SIGN
from lm19.measurements import POINT_REQUIRED_KEYS
from lm19.plotting.grids import GridSteps

log = logging.getLogger(__name__)

# ── units of a column ──
# A point is kept in volts, milliamps and (the heater) amps; a file may
# name another unit in its header — "Ia (A)", "Ua [kV]".
UNIT_VOLT = "V"
UNIT_MILLIVOLT = "mV"
UNIT_KILOVOLT = "kV"
UNIT_AMP = "A"
UNIT_MILLIAMP = "mA"
UNIT_MICROAMP = "µA"

# what one unit of the column is in the unit the point is kept in; the
# first unit of a kind is the one the point is kept in
_VOLTAGE_UNITS: Dict[str, float] = {
    UNIT_VOLT: 1.0, UNIT_MILLIVOLT: 1e-3, UNIT_KILOVOLT: 1e3}
_CURRENT_UNITS: Dict[str, float] = {
    UNIT_MILLIAMP: 1.0, UNIT_AMP: 1e3, UNIT_MICROAMP: 1e-3}
_HEATER_CURRENT_UNITS: Dict[str, float] = {
    UNIT_AMP: 1.0, UNIT_MILLIAMP: 1e-3}
_UNITS_OF_KEY: Dict[str, Dict[str, float]] = {
    "ua": _VOLTAGE_UNITS, "ug1": _VOLTAGE_UNITS, "ug2": _VOLTAGE_UNITS,
    "uh": _VOLTAGE_UNITS, "ia": _CURRENT_UNITS, "ig2": _CURRENT_UNITS,
    "ih": _HEATER_CURRENT_UNITS,
}
# the letters of the units as another alphabet has them: a header typed on
# its keyboard names the same units
_NATIVE_LETTERS = {"A": chr(0x410), "V": chr(0x412), "m": chr(0x43C), "k": chr(0x43A),
                   "a": chr(0x430), "v": chr(0x432)}
# the spellings of a unit met in headers, lowercase prefix kept apart
# from the uppercase one: "mA" is not "MA"
_LETTERS_OF_A_UNIT: Dict[str, str] = {
    "V": UNIT_VOLT, "v": UNIT_VOLT, "mV": UNIT_MILLIVOLT, "mv": UNIT_MILLIVOLT,
    "kV": UNIT_KILOVOLT, "KV": UNIT_KILOVOLT, "kv": UNIT_KILOVOLT,
    "A": UNIT_AMP, "a": UNIT_AMP, "mA": UNIT_MILLIAMP, "ma": UNIT_MILLIAMP,
    "µA": UNIT_MICROAMP, "μA": UNIT_MICROAMP, "uA": UNIT_MICROAMP, "ua": UNIT_MICROAMP,
}
_UNIT_SPELLINGS: Dict[str, str] = {
    **_LETTERS_OF_A_UNIT,
    **{"".join(_NATIVE_LETTERS.get(letter, letter) for letter in spelling): unit
       for spelling, unit in _LETTERS_OF_A_UNIT.items()},
    # (there a micro is two letters)
    _NATIVE_LETTERS["m"] + _NATIVE_LETTERS["k"] + _NATIVE_LETTERS["A"]: UNIT_MICROAMP,
    _NATIVE_LETTERS["m"] + _NATIVE_LETTERS["k"] + _NATIVE_LETTERS["a"]: UNIT_MICROAMP,
}
# ... and the units by their names, in any case and in either number
_UNIT_NAMES: Dict[str, str] = {
    "volt": UNIT_VOLT, "millivolt": UNIT_MILLIVOLT, "kilovolt": UNIT_KILOVOLT,
    "amp": UNIT_AMP, "ampere": UNIT_AMP, "milliamp": UNIT_MILLIAMP, "milliampere": UNIT_MILLIAMP,
    "microamp": UNIT_MICROAMP, "microampere": UNIT_MICROAMP,
}
_HEADER_UNIT = re.compile(r"[(\[]\s*([^)\]]*?)\s*[)\]]")
# a unit after a comma: "Ia, mA"
_UNIT_AFTER_A_COMMA = re.compile(r"\s*,\s*([^\s,]+)\s*$")
# what some programs write into a cell that holds no reading (in any case)
_NO_READING = "nan"
# What stands at the ends of a line beside its cells (a tab parts them).
_BLANKS = " \r\n"


# Known column name aliases -> LM19 canonical key
_COLUMN_ALIASES: Dict[str, str] = {
    # LM19 native names
    "ua": "ua", "ug1": "ug1", "ug2": "ug2",
    "ia": "ia", "ig2": "ig2", "uh": "uh", "ih": "ih",
    # uTracer names
    "va": "ua", "vg": "ug1", "vs": "ug2",
    "is": "ig2", "vh": "uh",
    # Common variants
    "v_a": "ua", "v_g": "ug1", "v_s": "ug2",
    "i_a": "ia", "i_s": "ig2", "v_h": "uh", "i_h": "ih",
    "vanode": "ua", "vgrid": "ug1", "vscreen": "ug2",
    "ianode": "ia", "iscreen": "ig2", "vheater": "uh",
    "anode_voltage": "ua", "grid_voltage": "ug1",
    "screen_voltage": "ug2", "anode_current": "ia",
    "screen_current": "ig2", "heater_voltage": "uh",
    "heater_current": "ih",
    # With units in parens (stripped during matching)
}

# All valid LM19 keys for column mapping
VALID_KEYS = ("ua", "ug1", "ug2", "ia", "ig2", "uh", "ih")


def detect_separator(text: str) -> str:
    """Auto-detect CSV separator from the first few lines.

    Checks tab, semicolon, comma in priority order.

    Args:
        text: file content (or first ~10 lines).

    Returns:
        Detected separator character: '\\t', ';', or ','.
    """
    # Take first 10 non-comment, non-empty lines
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            lines.append(stripped)
        if len(lines) >= 10:
            break

    if not lines:
        return ","

    # Count separators across all sample lines
    tab_count = sum(ln.count("\t") for ln in lines)
    semi_count = sum(ln.count(";") for ln in lines)
    comma_count = sum(ln.count(",") for ln in lines)

    # Prefer tab if present in most lines
    if tab_count >= len(lines):
        return "\t"
    if semi_count >= len(lines):
        return ";"
    if comma_count >= len(lines):
        return ","

    # Fallback: highest total count
    counts = {"\t": tab_count, ";": semi_count, ",": comma_count}
    return max(counts, key=counts.get)  # type: ignore[arg-type]


def _unit_spelled(text: str) -> Optional[str]:
    """The unit a text spells; ``None`` for one not known here."""
    return _UNIT_SPELLINGS.get(text) or _UNIT_NAMES.get(text.lower().removesuffix("s"))


def _unit_text(header: str) -> str:
    """What a header has in the place of its unit: the text in parentheses
    or brackets, else a known unit after a comma; "" for none."""
    in_brackets = _HEADER_UNIT.search(header)
    if in_brackets:
        return in_brackets.group(1)
    after = _UNIT_AFTER_A_COMMA.search(header)
    return after.group(1) if after and _unit_spelled(after.group(1)) else ""


def _normalize_header(name: str) -> str:
    """Normalize a column header for matching.

    Strips the unit, whitespace, and lowercases.
    """
    # Remove the unit: "Ia (mA)" -> "Ia", "Ia [mA]" -> "Ia", "Ia, mA" -> "Ia"
    if _unit_text(name) and not _HEADER_UNIT.search(name):
        name = _UNIT_AFTER_A_COMMA.sub("", name)
    name = _HEADER_UNIT.sub("", name)
    return name.strip().lower().replace(" ", "_")


def units_for(key: str) -> Tuple[str, ...]:
    """The units a column of ``key`` can be read in; the first is the
    unit a point is kept in."""
    return tuple(_UNITS_OF_KEY[key])


def unit_scale(key: str, unit: str) -> float:
    """What one ``unit`` of a column of ``key`` is in the unit a point
    is kept in. A unit the key cannot be read in is an error of the
    caller, not of the file."""
    return _UNITS_OF_KEY[key][unit]


def detect_units(headers: List[str]) -> Dict[int, str]:
    """The unit each header names, in parentheses, in brackets or after a
    comma.

    Returns:
        dict mapping column_index -> unit; a column whose header names
        no unit, or one not known here, is omitted.
    """
    named = {idx: _unit_spelled(_unit_text(raw)) for idx, raw in enumerate(headers)}
    return {idx: unit for idx, unit in named.items() if unit}


def units_not_known(headers: List[str]) -> Dict[int, str]:
    """column_index -> what its header has in the place of a unit, where that
    is no unit known here. The column is then read in the unit a point is
    kept in, and whoever takes it has to be asked whether it is that."""
    in_its_place = {idx: _unit_text(raw) for idx, raw in enumerate(headers)}
    return {idx: text for idx, text in in_its_place.items() if text and not _unit_spelled(text)}


def detect_columns(headers: List[str]) -> Dict[int, str]:
    """Auto-detect column mapping from header names.

    Args:
        headers: list of raw column header strings.

    Returns:
        dict mapping column_index -> LM19 key (ua, ug1, ...).
        Columns that cannot be mapped are omitted.
    """
    mapping: Dict[int, str] = {}
    used_keys: set = set()

    for idx, raw in enumerate(headers):
        norm = _normalize_header(raw)
        if norm in _COLUMN_ALIASES:
            key = _COLUMN_ALIASES[norm]
            if key not in used_keys:
                mapping[idx] = key
                used_keys.add(key)

    return mapping


def split_fields(line: str, separator: str) -> List[str]:
    """The fields of one line of the file. A field in quotes keeps the
    separator inside it as text: the multi-measurement export quotes a
    name or an ID that holds the separator."""
    return next(csv.reader([line], delimiter=separator), [])


# A comment a spreadsheet has saved: it makes a row of it, as wide as the table
# ("# Tube: EL84;;;;;"), and puts one that has a quote in it into quotes.
_COMMENT_OF_A_SPREADSHEET = re.compile(r'^(?:"(?P<quoted>#(?:[^"]|"")*)"|(?P<plain>#.*?))[;,\t]*$')


def comments_as_written(text: str) -> str:
    """The text of a CSV file, its comments as they were before a spreadsheet
    saved it: read with what it adds, they named no date and no mode. (A row
    whose name begins with "#" keeps its empty cells.)"""
    lines: List[str] = []
    header = ""
    for line in text.splitlines():
        saved = _COMMENT_OF_A_SPREADSHEET.match(line)
        if saved is None:
            header = header or line.strip()
        elif not header or not _is_a_row_under(header, line.strip(_BLANKS)):
            line = saved["plain"] or saved["quoted"].replace('""', '"')
        lines.append(line)
    return "\n".join(lines) + "\n"


def skip_comment_lines(lines: List[str]) -> List[str]:
    """Filter out comment lines (starting with ``#``) and empty lines. A
    measurement may be called "#2 after 10 h": a line that has the cells of the
    table is a row of it, not a comment (:func:`_is_a_row_under`)."""
    kept: List[str] = []
    for line in lines:
        written = line.strip()
        if written and (not written.startswith("#") or (kept and _is_a_row_under(kept[0], line.strip(_BLANKS)))):
            kept.append(line)
    return kept


def _is_a_row_under(header: str, line: str) -> bool:
    """Whether a line has as many cells as the header, and figures in them,
    where the table has a column for the name of the measurement: in the file of
    another program a reading behind a "#" is one somebody has taken out. (A
    spreadsheet makes a comment as wide as the table: its cells are empty.)"""
    separator = detect_separator(header)
    titles, cells = split_fields(header, separator), split_fields(line, separator)
    return SERIES_COLUMN in titles and len(cells) == len(titles) and not names_the_columns(cells[1:])


def _number(cell: str) -> float:
    """The number of a cell: a comma is as good a decimal mark as a dot
    (files of many locales write ``12,5``), and the minus of a text as that of
    a keyboard. ``ValueError`` — it is none, an infinity among them."""
    number = float(cell.strip().replace(",", ".").replace(MINUS_SIGN, "-"))
    if not math.isfinite(number):
        raise ValueError(f"{cell!r} is no reading")
    return number


def names_the_columns(fields: Sequence[str],
                      read: Optional[Iterable[int]] = None) -> bool:
    """Whether a first line is the header: no cell of it is a number — of
    the columns ``read``, where they are chosen. A file may come without
    one: its first line is a reading like the rest."""
    cells = (list(fields) if read is None
             else [fields[index] for index in read if index < len(fields)])
    for cell in cells:
        try:
            _number(cell)
        except ValueError:
            continue
        return False
    return True


def parse_csv(
    text: str,
    mapping: Dict[int, str],
    separator: str = ",",
    stats: Optional[Dict] = None,
    units: Optional[Dict[int, str]] = None,
) -> List[Dict]:
    """Parse CSV text into LM19 measurement points.

    Args:
        text: full file content.
        mapping: column_index -> LM19 key (ua, ug1, ug2, ia, ig2, uh, ih).
        separator: column separator.
        units: column_index -> unit the column is written in (see
            :func:`units_for`); a column not named is in the unit a
            point is kept in — volts, milliamps, the heater in amps.
        stats: optional out-dict — filled with ``skipped_rows``/``bad_cells``
            counters so the UI can surface the loss (failure-visibility rule: the
            WARNING alone is not a user-facing channel).

    Returns:
        list of point dicts: a key for each reading the row holds -- a
        column not mapped, an empty cell and a "nan" are no reading. A row without
        a reading of Ua, Ug1 or Ia is no point: it is left out and counted
        with the skipped rows.

    Failure-visibility trade-off: a row with ANY mapped, non-empty cell that
    will not parse is dropped whole (no silent 0.0) and counted in a WARNING.
    This means one corrupt optional field (e.g. a garbage ig2) discards the
    row's otherwise-good ua/ia — preferred over importing contaminated data,
    and the WARNING makes the loss visible. Grouped-thousands cells like
    "1,234.5" become "1.234.5" via the comma-decimal replace and are treated
    as corrupt.
    """
    lines = skip_comment_lines(text.splitlines())
    if not lines:
        return []

    named = names_the_columns(split_fields(lines[0], separator), mapping)
    data_lines = lines[1:] if named else lines
    scale = {col_idx: unit_scale(key, units[col_idx])
             for col_idx, key in mapping.items()
             if units and col_idx in units}

    points: List[Dict] = []
    bad_cells = 0
    skipped_rows = 0
    incomplete_rows = 0
    for line in data_lines:
        cols = split_fields(line, separator)
        point: Dict = {}
        valid = False
        row_bad = False
        for col_idx, key in mapping.items():
            if col_idx >= len(cols):
                continue
            raw = cols[col_idx].strip()
            if not raw or raw.lower() == _NO_READING:
                continue
            try:
                point[key] = _number(raw) * scale.get(col_idx, 1.0)
                valid = True
            except ValueError:
                # A mapped, non-empty cell that won't parse is corruption, not
                # an absent column — drop the whole row instead of silently
                # leaving 0.0 in that slot (failure-visibility, no silent
                # contaminated data).
                bad_cells += 1
                row_bad = True
        if row_bad:
            skipped_rows += 1
        elif valid and all(key in point for key in POINT_REQUIRED_KEYS):
            points.append(point)
        elif valid:
            incomplete_rows += 1
            skipped_rows += 1

    if bad_cells or skipped_rows:
        log.warning(
            "CSV import: skipped %d row(s) out of %d data row(s): %d "
            "unparseable cell(s), %d row(s) without a reading of %s",
            skipped_rows, len(data_lines), bad_cells, incomplete_rows,
            ", ".join(POINT_REQUIRED_KEYS))
    if stats is not None:
        stats["skipped_rows"] = skipped_rows
        stats["bad_cells"] = bad_cells
        stats["incomplete_rows"] = incomplete_rows

    return points


# ── a file the program has written itself ──

@dataclass(frozen=True)
class OwnMeasurement:
    """One measurement of a CSV file the program has written, as the file
    names it (what it does not say is empty), and the lines of its table."""

    tube_type: str = ""
    lamp_id: str = ""
    name: str = ""
    section: Optional[int] = None
    taken: str = ""
    of_a_file: bool = False     # ... which is the date of the file it was imported from
    mfg_date: str = ""
    mode: str = ""              # one of UG2_MODES
    run: Optional[GridSteps] = None     # what the grid was set to
    lines: Tuple[str, ...] = ()


# A word of the export with its value, the first in a comment or two blanks
# after the one before.
_SAID = re.compile("(?:^|  )(" + "|".join((
    SAID_TUBE, SAID_LAMP, SAID_SECTION, SAID_NAME, SAID_DATE, SAID_DATE_OF_A_FILE, SAID_MFG, SAID_MODE,
    SAID_GRID, SAID_SERIES)) + "): ")
# ... whose value is a text of the user: it runs to the end of the comment
_FREE_TEXT = (SAID_NAME, SAID_SERIES)


_GRID_SAID = re.compile(r"(-?[\d.]+) V by ([\d.]+) V")


def _run_of(said: str) -> Optional[GridSteps]:
    """What the file says the grid was set to; ``None`` - it does not say, or
    somebody has changed it into something else."""
    found = _GRID_SAID.fullmatch(said)
    try:
        run = GridSteps(*map(float, found.groups())) if found is not None else None
    except ValueError:
        return None
    return run if run is not None and run.step > 0.0 else None


def _said_in(comment: str) -> Dict[str, str]:
    """What a comment of the export says, word by word."""
    said: Dict[str, str] = {}
    at = _SAID.match(comment)
    while at is not None:
        word, begins = at.group(1), at.end()
        at = None if word in _FREE_TEXT else _SAID.search(comment, begins)
        said[word] = comment[begins:at.start() if at is not None else None].strip()
    return said


def _own(said: Dict[str, str], lines: Sequence[str], **of_the_rows: str) -> OwnMeasurement:
    section, mode = said.get(SAID_SECTION, ""), said.get(SAID_MODE, "")
    labels = {"tube_type": said.get(SAID_TUBE, ""), "lamp_id": said.get(SAID_LAMP, ""),
              "name": said.get(SAID_SERIES) or said.get(SAID_NAME, ""),
              "mfg_date": said.get(SAID_MFG, ""), **of_the_rows}
    return OwnMeasurement(**labels, taken=said.get(SAID_DATE) or said.get(SAID_DATE_OF_A_FILE, ""),
                          of_a_file=SAID_DATE not in said and SAID_DATE_OF_A_FILE in said,
                          section=int(section) if section.isdigit() else None,
                          mode=mode if mode in UG2_MODES else "",
                          run=_run_of(said.get(SAID_GRID, "")), lines=tuple(lines))


def is_a_matrix_of_the_program(text: str) -> bool:
    """A table to look at, with the grid down its side: it has no column of a
    reading, and cannot be brought back."""
    first = next(iter(text.splitlines()), "").lstrip("# ")
    return first.startswith(EXPORT_MARK) and first.rstrip().endswith(MATRIX_MARK)


def own_measurements(text: str, separator: str) -> List[OwnMeasurement]:
    """The measurements of a flat CSV file the program has written: the one
    its comments speak of, or those told apart by its columns, in their
    order. Read as one, the rows of several made a lamp of two. None for a
    file somebody else has written."""
    comments = [line.strip().lstrip("#").strip() for line in text.splitlines()
                if line.strip().startswith("#")]
    if not comments or not comments[0].startswith(EXPORT_MARK):
        return []
    said = [found for found in map(_said_in, comments) if found]
    header, *rows = skip_comment_lines(text.splitlines()) or [""]
    titles = split_fields(header, separator)
    if not set(SERIES_COLUMNS) <= set(titles):
        one: Dict[str, str] = {}
        for found in said:
            one.update(found)
        return [_own(one, [header, *rows])]

    at = [titles.index(column) for column in SERIES_COLUMNS]
    of_each: Dict[Tuple[str, ...], List[str]] = {}
    for row in rows:
        cells = split_fields(row, separator)
        if len(cells) > max(at):
            of_each.setdefault(tuple(cells[index] for index in at), []).append(row)
    found_of: List[OwnMeasurement] = []
    for whose, its_rows in of_each.items():
        # (as the comments are read: without the space somebody has left at the end)
        cell = {column: text.strip() for column, text in zip(SERIES_COLUMNS, whose)}
        # (a file written before says no more of a measurement than its name)
        its = next((one for one in said if one.get(SAID_SERIES, cell[SERIES_COLUMN]) == cell[SERIES_COLUMN]
                    and one.get(SAID_LAMP, cell[LAMP_ID_COLUMN]) == cell[LAMP_ID_COLUMN]
                    and one.get(SAID_TUBE, cell[LAMP_TYPE_COLUMN]) == cell[LAMP_TYPE_COLUMN]), {})
        if its:
            said.remove(its)
        found_of.append(_own(
            its, [header, *its_rows], tube_type=cell[LAMP_TYPE_COLUMN], lamp_id=cell[LAMP_ID_COLUMN],
            name=cell[SERIES_COLUMN],
            # (a cell of a date is what a table processor has made of it)
            mfg_date=its.get(SAID_MFG) or cell[MFG_COLUMN]))
    return found_of
