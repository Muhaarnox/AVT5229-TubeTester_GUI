"""uTracer .utd file parser and converter to LM19 format.

Parses measurement data exported by the uTracer GUI (Ronald Dekker)
via "Save Measurement Matrix". Supports output curves I(Va, Vg) and
transfer curves I(Vg, Va), with optional screen current Is.

No Qt dependency -- pure business logic, fully testable.
"""


from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple
from lm19.constants import IMPORT_SCREEN_MAX_V
from lm19.io_utils import FILE_CUT_SHORT, FILE_WITHOUT_CURVES, FileNotTaken, text_of_file
from lm19.utracer_export import UTD_OUTPUT, UTD_TRANSFER

log = logging.getLogger(__name__)

# ── module local constants ──
# Ten counts of the file's resolution (0.001 mA): above this a current
# was read, and a zero further up the curve is a cell without a reading.
_READING_FLOOR_MA = 0.01
# The voltages of the tracer by the names its files give them.
_ANODE = "Va"
_GRID = "Vg"
_SCREEN = "Vs"
# A voltage by its name, or several driven as one: "Va", "Va=Vs".
_NAME = r"V[A-Za-z]\w*(?:\s*=\s*V[A-Za-z]\w*)*"
_RUNNING = re.compile(rf"\s*({_NAME})")
_STEP = re.compile(rf"({_NAME})\s*=\s*([-+.\d]\S*)\s*V")


class UtdKindError(ValueError):
    """A file of a measurement whose curves are not Ia over the anode and the
    grid voltage. The tracer takes such ones too — over the screen or the
    heater voltage — and a file of them says nothing of what the anode or the
    grid stood at. ``running`` — the voltage along the rows of the file,
    ``stepped`` — the one its columns stand at."""

    def __init__(self, running: str, stepped: str) -> None:
        self.running = running
        self.stepped = stepped
        super().__init__(f"the curves of the file are over {running}, stepped in "
                         f"{stepped}: not the anode current over {_ANODE} and {_GRID}")


def _no_curves(message: str) -> FileNotTaken:
    return FileNotTaken(message, FILE_WITHOUT_CURVES, program="uTracer")


def _voltages_of(name: str) -> FrozenSet[str]:
    """The voltages a name stands for: one, or those driven as one."""
    return frozenset(part.strip().capitalize() for part in name.split("="))


def _is_the_anode(voltages: FrozenSet[str]) -> bool:
    """The anode, alone or with the screen strapped to it."""
    return voltages in ({_ANODE}, {_ANODE, _SCREEN})


def _kind_of(header_line: str, step_line: str) -> Tuple[bool, bool]:
    """``(output, tied)`` of a file: whether the anode voltage runs along its
    rows (else the grid voltage), and whether the file says that the screen
    went with the anode. ``UtdKindError`` — any other kind."""
    running = _RUNNING.match(header_line)
    stepped = list(dict.fromkeys(name for name, _ in _STEP.findall(step_line)))
    names = (running.group(1) if running else header_line.strip()), ", ".join(stepped)
    x, step = _voltages_of(names[0]), _voltages_of(names[1])
    if _is_the_anode(x) and step == {_GRID}:
        return True, _SCREEN in x
    if x == {_GRID} and _is_the_anode(step):
        return False, _SCREEN in step
    raise UtdKindError(*names)


def parse_utd(filepath: str, stats: Optional[Dict] = None) -> Dict:
    """Parse a uTracer .utd file.

    Args:
        filepath: path to the .utd file.
        stats: optional out-dict — ``skipped_rows`` counts the rows that
            could not be read, so the UI can say so.

    Returns:
        dict with keys:
          format      -- 'output' (Va on X) or 'transfer' (Vg on X)
          tied        -- True if the file says the screen went with the anode
          has_is      -- True if screen current (Is) data present
          x_name      -- 'Va' or 'Vg'
          step_name   -- 'Vg' or 'Va'
          step_values -- list of stepping-variable values
          x_values    -- list of running-variable values
          ia_matrix   -- ia_matrix[x_idx][step_idx]
          is_matrix   -- is_matrix[x_idx][step_idx] or None

    Raises:
        UtdKindError: a measurement of another kind than Ia over Va and Vg.
        FileNotTaken: if the file cannot be parsed.
    """
    lines = [ln.rstrip() for ln in text_of_file(Path(filepath)).splitlines()]

    if len(lines) < 3:
        raise _no_curves("File too short: need at least 3 lines (header, steps, data)")

    # --- Row 0: header --------------------------------------------------
    header_line = lines[0]
    has_is = "Is" in header_line

    # --- Row 1: stepping values -----------------------------------------
    step_line = lines[1]
    raw_step_values = [float(v) for _, v in _STEP.findall(step_line)]
    if not raw_step_values:
        raise _no_curves("No stepping values found in line 2")
    is_output, tied = _kind_of(header_line, step_line)

    # For pentode files, each Vg appears twice (Ia + Is columns).
    # Deduplicate by taking every other value when has_is is True.
    if has_is and len(raw_step_values) >= 2:
        step_values = raw_step_values[::2]
    else:
        step_values = raw_step_values

    # --- Rows 2+: data matrix -------------------------------------------
    rows, not_numbers = _rows_of_numbers(lines[2:])
    if not rows:
        raise _no_curves("No data rows found")
    # A row shorter than the expected column count is truncation —
    # zero-filling fabricated Ia=0 points (a dead-tube look) silently.
    # Skip such rows (with their x value) and surface the count.
    columns_of_a_step = 2 if has_is else 1
    expected_cols = len(step_values) * columns_of_a_step
    whole = [(x, row) for x, row in rows if len(row) >= expected_cols]
    short_rows = len(rows) - len(whole)
    if short_rows or not_numbers:
        log.warning(
            "uTracer import: skipped %d truncated data row(s) (expected %d "
            "columns) and %d that hold something else than numbers",
            short_rows, expected_cols, not_numbers)
    if stats is not None:
        stats["short_rows"] = short_rows
        stats["skipped_rows"] = short_rows + not_numbers
    if not whole:
        raise FileNotTaken(
            "All data rows are shorter than the expected column count "
            f"({expected_cols}) — file truncated or header mismatch",
            FILE_CUT_SHORT, columns=expected_cols)

    def current(first: int) -> List[List[float]]:
        return [row[first:expected_cols:columns_of_a_step] for _x, row in whole]

    return {
        "format": UTD_OUTPUT if is_output else UTD_TRANSFER,
        "tied": tied,
        "has_is": has_is,
        "x_name": _ANODE if is_output else _GRID,
        "step_name": _GRID if is_output else _ANODE,
        "step_values": step_values,
        "x_values": [x for x, _row in whole],
        "ia_matrix": current(0),
        "is_matrix": current(1) if has_is else None,
    }


def _rows_of_numbers(lines: Sequence[str]) -> Tuple[List[Tuple[float, List[float]]], int]:
    """The rows of the matrix — the running voltage and the currents beside it —
    and how many lines hold something else than numbers."""
    rows: List[Tuple[float, List[float]]] = []
    not_numbers = 0
    for cells in filter(None, (line.split() for line in lines)):
        try:
            x, *currents = (float(cell) for cell in cells)
        except ValueError:
            not_numbers += 1
            continue
        if all(map(math.isfinite, (x, *currents))):
            rows.append((x, currents))
        else:
            not_numbers += 1
    return rows, not_numbers


def _cells_without_reading(
    cells: List[Tuple[float, float, float]],
) -> Set[Tuple[float, float]]:
    """The (ua, ug1) cells of a matrix that hold no reading.

    The format has no empty cell: where a curve was not measured the
    file carries a zero. The anode current of a tube falls neither as
    its anode voltage rises nor as its grid voltage rises, so a zero is
    such a cell where

    - a LOWER anode voltage of the same grid level reads a current (the
      curve was cut short above), or
    - a MORE NEGATIVE grid level reads a current at the same anode
      voltage (the curve was entered from above and stopped before it
      came down: the low end of a hot curve of a pentode).

    A zero with nothing read below it either way — the foot of a curve,
    a curve of zeros (the tube is cut off) — is a reading.
    """
    along_anode: Dict[float, List[Tuple[float, float]]] = {}
    along_grid: Dict[float, List[Tuple[float, float]]] = {}
    for ua, ug1, ia in cells:
        along_anode.setdefault(ug1, []).append((ua, ia))
        along_grid.setdefault(ua, []).append((ug1, ia))
    empty: Set[Tuple[float, float]] = set()
    for ug1, curve in along_anode.items():
        largest = 0.0
        for ua, ia in sorted(curve):
            if ia == 0.0 and largest > _READING_FLOOR_MA:
                empty.add((ua, ug1))
            largest = max(largest, ia)
    for ua, column in along_grid.items():
        largest = 0.0
        for ug1, ia in sorted(column):
            if ia == 0.0 and largest > _READING_FLOOR_MA:
                empty.add((ua, ug1))
            largest = max(largest, ia)
    return empty


def utd_to_lm19_points(
    parsed: Dict,
    vs: float = 0.0,
    vh: float = 0.0,
    stats: Optional[Dict] = None,
) -> List[Dict]:
    """Convert parsed .utd data to LM19 measurement points.

    Args:
        parsed: result of parse_utd().
        vs: screen grid voltage (Ug2/Vs) -- not stored in .utd file; of
            no use for one that says the screen went with the anode.
        vh: heater voltage (Uh/Vh) -- not stored in .utd file.
        stats: optional out-dict — ``cells_without_reading`` counts the
            cells left out (see :func:`_cells_without_reading`), so the
            UI can say so.

    Returns:
        list of point dicts: ua, ug1, ia always; ig2 where the file holds
        the screen current; ug2 (that of the anode where the file says so)
        and uh as given, none when not given (0); no ih -- the file holds
        no heater current.
    """
    points: List[Dict] = []
    is_output = parsed["format"] == UTD_OUTPUT
    has_is = parsed["is_matrix"] is not None

    cells: List[Tuple[float, float, float, float]] = []
    for x_idx, x_val in enumerate(parsed["x_values"]):
        for s_idx, s_val in enumerate(parsed["step_values"]):
            ua, ug1 = (x_val, s_val) if is_output else (s_val, x_val)
            ia = parsed["ia_matrix"][x_idx][s_idx]
            ig2 = parsed["is_matrix"][x_idx][s_idx] if has_is else None
            cells.append((ua, ug1, ia, ig2))

    empty = _cells_without_reading([cell[:3] for cell in cells])
    if empty:
        log.warning(".utd import: %d cell(s) read zero where a lower anode "
                    "voltage of the grid level or a more negative grid "
                    "level reads a current — no reading there, left out",
                    len(empty))
    if stats is not None:
        stats["cells_without_reading"] = len(empty)

    for ua, ug1, ia, ig2 in cells:
        if (ua, ug1) in empty:
            continue
        point = {"ua": ua, "ug1": ug1, "ia": ia}
        if ig2 is not None:
            point["ig2"] = ig2
        if parsed.get("tied"):
            point["ug2"] = ua
        elif vs:
            point["ug2"] = vs
        if vh:
            point["uh"] = vh
        points.append(point)

    return points


def guess_meta_from_filename(filename: str) -> Dict:
    """Try to extract tube type, Vs, and lamp ID from the file name.

    Heuristics:
      - A trailing ``_<number>`` is interpreted as Vs (e.g. ``EL84_250.utd`` -> Vs=250),
        one no screen stands at — as a part of the name (``KT88_2000``).
      - The base name (before ``_<number>``) is the tube type.
      - The full stem is the lamp ID.

    Args:
        filename: file name (with or without directory/extension).

    Returns:
        dict with optional keys: tube_type, vs, lamp_id.
    """
    stem = Path(filename).stem
    result: Dict = {"lamp_id": stem}

    # Try to split off trailing _<digits> as Vs
    m = re.match(r"^(.+?)_(\d+)$", stem)
    if m and float(m.group(2)) <= IMPORT_SCREEN_MAX_V:
        result["tube_type"] = m.group(1)
        result["vs"] = float(m.group(2))
    else:
        result["tube_type"] = stem

    return result
