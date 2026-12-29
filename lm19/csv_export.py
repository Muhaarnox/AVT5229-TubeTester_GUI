"""CSV export for tube measurement data.

Provides flat-table and matrix formats for measured points.
Pure functions — no Qt dependency.

A file says of itself, in its comments and in the columns of a file of
several measurements, what was measured: the words are named here, and the
import of the program reads a file back by them (``lm19.csv_import``).
"""


from __future__ import annotations

from typing import Callable, Dict, List, NamedTuple, Optional, Tuple
import csv
import io

from lm19.constants import (
    MW_PER_W, SRK_APPROXIMATE, TOPOLOGY_PENTODE, TOPOLOGY_TRIODE, TOPOLOGY_TRIODE_CONNECTED,
)
from lm19.io_utils import on_one_line
from lm19.measurements import dated_by_its_file, get_section, get_ug2_mode
from lm19.plotting.grids import GridSteps, grid_steps_of, tracking_offset
from lm19.plotting.grouping import level_tables

# What a matrix can hold, in the order the dialog of the export offers it.
# The words stand in the list of the dialog and in the header of the matrix.
MATRIX_IA = "Ia"
MATRIX_IG2 = "Ig2"
MATRIX_PA = "Pa"
MATRIX_QUANTITIES = (MATRIX_IA, MATRIX_IG2, MATRIX_PA)
_MATRIX_UNITS = {MATRIX_IA: "mA", MATRIX_IG2: "mA", MATRIX_PA: "W"}
# What a point reads of each; None where it has no such reading.
_MATRIX_READINGS: Dict[str, Callable[[Dict], Optional[float]]] = {
    MATRIX_IA: lambda p: p.get("ia"),
    MATRIX_IG2: lambda p: p.get("ig2"),
    MATRIX_PA: lambda p: p["ua"] * p["ia"] / MW_PER_W,
}

# ── what a file of the program says of a measurement ──
EXPORT_MARK = "LM19 Tube Tester Export"         # how its first comment begins
MATRIX_MARK = "(matrix format)"                 # ... and ends, where a table is not a flat one
SAID_TUBE = "Tube"
SAID_LAMP = "ID"
SAID_SECTION = "Section"
SAID_NAME = "Name"
SAID_DATE = "Date"
SAID_DATE_OF_A_FILE = "Date of the file"        # ... of a measurement that names none itself
SAID_MFG = "Manufactured"
SAID_MODE = "Mode"                              # one of UG2_MODES
SAID_GRID = "Ug1 set"                           # from where, and by what step
SAID_SERIES = "Series"
# ... and the columns of a file of several that say whose a row is
SERIES_COLUMN = "Series"
LAMP_TYPE_COLUMN = "Lamp_Type"
LAMP_ID_COLUMN = "Lamp_ID"
MFG_COLUMN = "Mfg"
SERIES_COLUMNS = (SERIES_COLUMN, LAMP_TYPE_COLUMN, LAMP_ID_COLUMN, MFG_COLUMN)

# The separator of the file that is for the Excel of a country that writes
# 12,5: it parts the columns of a file by semicolons, and takes 12.5 for the
# twelfth of May. The figures of such a file have a comma, and the file the
# mark by which Excel knows a UTF-8 text.
EXCEL_SEPARATOR = ";"


def _comment(*said: Tuple[str, object]) -> str:
    """A comment that says these of a measurement; what is empty is left out,
    and nothing at all makes no comment."""
    told = "  ".join(f"{what}: {value}" for what, value in said if value)
    return on_one_line(f"# {told}") + "\n" if told else ""


def _tube_line(tube_type: str, lamp_id: str, section: Optional[int], name: str) -> str:
    """The comment that says what was measured. Both sections of a double tube
    have its type and its ID."""
    return _comment((SAID_TUBE, tube_type), (SAID_LAMP, lamp_id), (SAID_SECTION, section),
                    (SAID_NAME, name))


def _date_said(timestamp: object, of_a_file: bool) -> Tuple[str, object]:
    return SAID_DATE_OF_A_FILE if of_a_file else SAID_DATE, timestamp


def _grid_said(run: Optional[GridSteps]) -> str:
    """What a run set the grid to. The readings stand some hundredths of a volt
    off it, and tell it only where it was set to whole volts, halves, quarters."""
    return f"{run.first:g} V by {run.step:g} V" if run is not None else ""


def _figure(value: Optional[float], decimals: int, separator: str) -> str:
    """A cell of a figure. No reading is an empty cell: written as a nought,
    it read as a current that was measured, and came back as one."""
    if value is None:
        return ""
    text = f"{value:.{decimals}f}"
    return text.replace(".", ",") if separator == EXCEL_SEPARATOR else text


class _Column(NamedTuple):
    """A column of figures: its title, its decimals, what a point has in it."""

    title: str
    decimals: int
    of: Callable[[Dict], Optional[float]]
    of_a_screen: bool = False           # a true triode has no such column


def _product(first: str, second: str) -> Callable[[Dict], Optional[float]]:
    """The power of a voltage and a current of a point; None without either."""
    def of(point: Dict) -> Optional[float]:
        volts, milliamps = point.get(first), point.get(second)
        return None if volts is None or milliamps is None else volts * milliamps / MW_PER_W
    return of


def _cathode_current(point: Dict) -> Optional[float]:
    ia, ig2 = point.get("ia"), point.get("ig2")
    return None if ia is None or ig2 is None else ia + ig2


_READ = (
    _Column("Ua", 1, lambda p: p.get("ua")),
    _Column("Ug1", 2, lambda p: p.get("ug1")),
    _Column("Ug2", 1, lambda p: p.get("ug2"), of_a_screen=True),
    _Column("Ia", 3, lambda p: p.get("ia")),
    _Column("Ig2", 3, lambda p: p.get("ig2"), of_a_screen=True),
    _Column("Uh", 2, lambda p: p.get("uh")),
    _Column("Ih", 3, lambda p: p.get("ih")),
)
_COMPUTED = (
    _Column("Pa", 3, _product("ua", "ia")),
    _Column("Pg2", 3, _product("ug2", "ig2"), of_a_screen=True),
    _Column("Ik", 3, _cathode_current, of_a_screen=True),
)


def _columns(is_triode: bool, include_computed: bool) -> List[_Column]:
    """The columns of figures of a flat file."""
    columns = _READ + (_COMPUTED if include_computed else ())
    return [column for column in columns if not (is_triode and column.of_a_screen)]


def format_csv(
    points: List[Dict],
    *,
    tube_type: str = "",
    lamp_id: str = "",
    section: Optional[int] = None,
    name: str = "",
    timestamp: str = "",
    of_a_file: bool = False,
    mfg_date: str = "",
    mode: str = "",
    srk: Optional[Dict] = None,
    run: Optional[GridSteps] = None,
    separator: str = ";",
    include_computed: bool = True,
    is_triode: bool = False,
) -> str:
    """Format measurement points as a flat CSV table.

    Args:
        points: list of dicts with ua, ug1, ug2, ia, ig2, uh, ih.
        tube_type: tube type name for header comment.
        lamp_id: lamp identifier for header comment.
        section: which section of a double tube, for header comment.
        name: measurement name for header comment.
        timestamp: measurement timestamp for header comment.
        of_a_file: it is that of the file the measurement was imported from.
        mode: the mode the points were taken in, one of ``UG2_MODES``, for
            header comment.
        srk: optional {s, r, k} dict for header comment.
        run: what the grid was set to, where the record says it.
        separator: column separator (";" or "," or "\\t"); the figures of a
            file by semicolons have a comma (``EXCEL_SEPARATOR``).
        include_computed: add Pa, Pg2, Ik computed columns.

    Returns:
        Complete CSV content as string.
    """
    buf = io.StringIO()
    sep = separator

    # Header comments
    buf.write(f"# {EXPORT_MARK}\n")
    buf.write(_tube_line(tube_type, lamp_id, section, name))
    buf.write(_comment(_date_said(timestamp, of_a_file)))
    buf.write(_comment((SAID_MFG, mfg_date)))
    buf.write(_comment((SAID_MODE, mode)))
    if srk:
        s = srk.get("s")
        r = srk.get("r")
        k = srk.get("k")
        parts = []
        if s is not None:
            parts.append(f"S: {s:.2f} mA/V")
        if r is not None:
            parts.append(f"R: {r:.2f} kOhm")
        if k is not None:
            parts.append(f"K: {k:.3f}")
        if parts:
            about = "  (approximate: read off the curves beside the zone)" if srk.get(SRK_APPROXIMATE) else ""
            buf.write(f"# {'  '.join(parts)}{about}\n")
    buf.write(_comment((SAID_GRID, _grid_said(run))))
    buf.write(f"# Points: {len(points)}\n")
    buf.write("#\n")

    columns = _columns(is_triode, include_computed)
    buf.write(sep.join(column.title for column in columns) + "\n")
    for p in points:
        buf.write(sep.join(_figure(column.of(p), column.decimals, sep) for column in columns) + "\n")

    return buf.getvalue()


def format_matrix(
    points: List[Dict],
    *,
    tube_type: str = "",
    lamp_id: str = "",
    section: Optional[int] = None,
    name: str = "",
    timestamp: str = "",
    of_a_file: bool = False,
    mfg_date: str = "",
    separator: str = ";",
    parameter: str = MATRIX_IA,
    mode: str = TOPOLOGY_PENTODE,
) -> str:
    """Format measurement points as a matrix (Ug1 rows x Ua columns).

    The rows and the columns are the levels of the scan and not the readings
    (:func:`lm19.plotting.grouping.level_tables`): one matrix per voltage of
    a screen on a supply of its own, a single one for the other modes. A cell
    the scan has no reading in is empty.
    The matrix value is selected by ``parameter``, one of
    ``MATRIX_QUANTITIES``; another is an error of the caller (``KeyError``):
    the matrix would be written without a figure in it.

    Args:
        points: measurement data.
        tube_type: for header comment.
        lamp_id: for header comment.
        section: which section of a double tube, for header comment.
        name: for header comment.
        timestamp: for header comment.
        of_a_file: it is that of the file the measurement was imported from.
        separator: column separator.
        parameter: which value to put in the matrix cells.
        mode: the mode the points were taken in, one of ``UG2_MODES``.

    Returns:
        CSV content with matrix blocks.
    """
    units = _MATRIX_UNITS[parameter]
    if not points:
        return ""

    buf = io.StringIO()
    sep = separator

    buf.write(f"# {EXPORT_MARK} {MATRIX_MARK}\n")
    buf.write(_tube_line(tube_type, lamp_id, section, name))
    buf.write(_comment(_date_said(timestamp, of_a_file)))
    buf.write(_comment((SAID_MFG, mfg_date)))
    buf.write("#\n")

    reading = _MATRIX_READINGS[parameter]
    own_screen = mode == TOPOLOGY_PENTODE and any("ug2" in p for p in points)
    for table in level_tables(points, own_screen):
        head = f"# {parameter} ({units})"
        if table.ug2 is not None:
            head += f" at Ug2={table.ug2:.1f}V"
        elif mode == TOPOLOGY_TRIODE_CONNECTED:
            away = round(tracking_offset(points) or 0.0)
            head += " at Ug2=Ua" + (f"{away:+d}V" if away else "")
        buf.write(head + "\n")
        if table.shared_cells:
            # (a value that is not one reading says so)
            buf.write(f"# the mean of repeated readings in {table.shared_cells} cell(s)\n")

        # Header row: Ua values
        buf.write(f"Ua:{sep}" + sep.join(_figure(ua, 1, sep) for ua in table.ua) + "\n")
        for ug1 in table.ug1:
            row = [f"Ug1={_figure(ug1, 2, sep)}"]
            for ua in table.ua:
                read = [value for value in map(reading, table.cells.get((ug1, ua), []))
                        if value is not None]
                row.append(_figure(sum(read) / len(read) if read else None, 3, sep))
            buf.write(sep.join(row) + "\n")

        buf.write("\n")

    return buf.getvalue()


def mode_of_an_entry(entry: Dict, is_triode: bool) -> str:
    """The mode a measurement of an export was taken in, one of
    ``UG2_MODES``: a triode where all of them are, else the one the entry
    names or its record says."""
    return TOPOLOGY_TRIODE if is_triode else str(entry.get("mode") or get_ug2_mode(entry))


def mfg_date_of(entry: Dict) -> str:
    """When the lamp of a measurement was made, YYYY-MM; "" — not known. A
    measurement just made says it itself, one read from a file in its
    ``data``."""
    data = entry.get("data")
    return str(entry.get("mfg_date")
               or (data.get("mfg_date") if isinstance(data, dict) else "") or "")


def format_multi_csv(
    entries: List[Dict],
    *,
    separator: str = ";",
    include_computed: bool = True,
    is_triode: bool = False,
) -> str:
    """Format multiple measurements into a single CSV with series column.

    Args:
        entries: list of dicts with keys: lamp_type, lamp_id, name,
                 timestamp, points, and optionally data (full measurement),
                 mode and section (without the key, those of the record in
                 data; a section of None is one not to be named).
        separator: column separator, as for :func:`format_csv`.
        include_computed: add Pa, Pg2, Ik columns.

    Returns:
        CSV content with Series column identifying each measurement. A
        comment says of each what its rows do not: when and in which mode it
        was taken, on which section of the tube - and when the tube was made,
        which a table processor turns from "1962-05" into a date of its own.
    """
    buf = io.StringIO()
    sep = separator

    # the names and IDs are the user's text, and each stays on its line
    names = [on_one_line(str(entry.get("name") or f"#{number}"))
             for number, entry in enumerate(entries, start=1)]

    buf.write(f"# {EXPORT_MARK} (multi-measurement)\n")
    buf.write(f"# Measurements: {len(entries)}\n")
    for series_name, entry in zip(names, entries):
        section = entry["section"] if "section" in entry else get_section(entry)
        buf.write(_comment(
            _date_said(entry.get("timestamp"), dated_by_its_file(entry.get("data"))),
            (SAID_TUBE, entry.get("lamp_type")),
            (SAID_LAMP, entry.get("lamp_id")), (SAID_SECTION, section),
            (SAID_MFG, mfg_date_of(entry)),
            (SAID_MODE, mode_of_an_entry(entry, is_triode)),
            (SAID_GRID, _grid_said(grid_steps_of(entry.get("data")))), (SAID_SERIES, series_name)))
    buf.write("#\n")

    columns = _columns(is_triode, include_computed)
    # one that holds the separator is written in quotes, or it would shift
    # the columns after it
    writer = csv.writer(buf, delimiter=sep, lineterminator="\n")
    writer.writerow([*SERIES_COLUMNS, *(column.title for column in columns)])

    for series_name, entry in zip(names, entries):
        lamp_type = on_one_line(str(entry.get("lamp_type", "")))
        lamp_id = on_one_line(str(entry.get("lamp_id", "")))
        mfg = mfg_date_of(entry)
        for p in entry.get("points", []):
            writer.writerow([series_name, lamp_type, lamp_id, mfg, *(
                _figure(column.of(p), column.decimals, sep) for column in columns)])

    return buf.getvalue()


def write_csv(path: str, content: str, separator: str) -> None:
    """Write CSV content to file; one by semicolons with the mark by which
    Excel knows a UTF-8 text (``EXCEL_SEPARATOR``)."""
    encoding = "utf-8-sig" if separator == EXCEL_SEPARATOR else "utf-8"
    with open(path, "w", encoding=encoding, newline="") as f:
        f.write(content)
