"""eTracer CSV v2.0 parser and converter to LM19 points.

Parses CSV files exported by eTracer software (Essues Technologies).
Format: groups of 6 rows per curve-set (HV1_V, HV1_I, HV2_V, HV2_I,
NEGV, SWEEP_SOURCE).

No Qt dependency -- pure business logic, fully testable.
"""

from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
)
from lm19.import_helpers import date_in_comments
from lm19.io_utils import FILE_WITHOUT_CURVES, FileNotTaken, text_of_file

log = logging.getLogger(__name__)

# ── module local constants ──
_ROWS_PER_CURVE = 6
# The rows of a set with a reading per point, in the order of the file; the last
# row says what was swept.
_READINGS = ("hv1_v", "hv1_i", "hv2_v", "hv2_i", "negv")
_SWEEP_HV2 = 2.0

Setting = Optional[Tuple[float, float, float]]
# What a comment may say, and what is taken of it.
_COMMENTS: Tuple[Tuple[str, Callable[[re.Match], Dict]], ...] = (
    (r"ETRACER_CSV_FORMAT_VERSION:\s*(\S+)", lambda m: {"version": m[1]}),
    (r"ETD_FILE:\s*(.+)", lambda m: {"etd_file": m[1].strip()}),
    (r"HV2:(\w+)\s+HV2_LINK:(\w+)", lambda m: {
        "hv2_on": m[1].upper() == "ON", "hv2_link": m[2].upper() == "ON"}),
    (r"NEGV_SETTING:\s*\[([^\]]+)\]", lambda m: {"negv_setting": _parse_setting(m[1])}),
    (r"HV2_SETTING:\s*\[([^\]]+)\]", lambda m: {"hv2_setting": _parse_setting(m[1])}),
)


def _no_curves(message: str) -> FileNotTaken:
    return FileNotTaken(message, FILE_WITHOUT_CURVES, program="eTracer")


def parse_etracer_csv(filepath: str, stats: Optional[Dict] = None) -> Dict:
    """Parse an eTracer CSV v2.0 file.

    Args:
        filepath: path to the .csv file.
        stats: optional out-dict — ``nan_points`` counts the points without
            a reading of one of their values, ``skipped_rows`` those and the
            lines of the file that could not be used, so the UI can say so.

    Returns:
        dict with keys:
          version: str (format version, e.g. '2.0')
          etd_file: str (original .etd path from header)
          taken: str or None (ISO date of the measurement, where a
            comment of the file names one)
          hv2_on: bool
          hv2_link: bool
          negv_setting: tuple(start, stop, step) or None
          hv2_setting: tuple(start, stop, step) or None
          curves: list of dicts, each with:
            curve_idx: int
            hv1_v: list[float]  (anode voltages)
            hv1_i: list[float]  (anode currents, mA)
            hv2_v: list[float]  (screen/unit2 voltages)
            hv2_i: list[float]  (screen/unit2 currents, mA)
            negv: list[float]   (grid voltages)
            sweep_src: float    (0, 1, or 2)

    Raises:
        FileNotTaken: if the file cannot be parsed.
    """
    text = text_of_file(Path(filepath))
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    data_lines = [line for line in lines if not line.startswith("#")]
    if not data_lines:
        raise _no_curves("No data rows found in eTracer CSV file")

    rows_by_idx, unused_lines = _rows_by_curve(data_lines)
    curves: List[Dict] = []
    nan_points = 0
    for idx, rows in sorted(rows_by_idx.items()):
        if len(rows) < _ROWS_PER_CURVE:
            # (a file cut short ends in the middle of a set)
            unused_lines += len(rows)
            continue
        curve, without_a_reading = _curve_of(idx, rows)
        nan_points += without_a_reading
        if curve is not None:
            curves.append(curve)

    if nan_points or unused_lines:
        log.warning(
            "eTracer import: dropped %d point(s) that lack a reading and %d "
            "line(s) that belong to no whole curve-set", nan_points, unused_lines)
    if stats is not None:
        stats["nan_points"] = nan_points
        stats["skipped_rows"] = nan_points + unused_lines
    if not curves:
        raise _no_curves("No valid curve-sets found in eTracer CSV file")
    return {**_said_in_the_comments(lines), "taken": date_in_comments(text), "curves": curves}


def _said_in_the_comments(lines: Sequence[str]) -> Dict:
    """What the comments at the head of a file say of the run: the last word of
    each counts."""
    said = {"version": "", "etd_file": "", "hv2_on": False, "hv2_link": False,
            "negv_setting": None, "hv2_setting": None}
    for line in lines:
        if not line.startswith("#"):
            continue
        comment = line.lstrip("#").strip()
        for pattern, take in _COMMENTS:
            found = re.search(pattern, comment)
            if found:
                said.update(take(found))
    return said


def _rows_by_curve(lines: Sequence[str]) -> Tuple[Dict[int, List[List[float]]], int]:
    """The rows of each curve-set by its number, and how many lines are of none.
    A cell without a figure is a NaN."""
    rows: Dict[int, List[List[float]]] = {}
    unused = 0
    for line in lines:
        number, *cells = line.split(",")
        try:
            idx = int(float(number))
        except (ValueError, OverflowError):
            unused += 1
            continue
        rows.setdefault(idx, []).append([_figure(cell) for cell in cells])
    return rows, unused


def _figure(cell: str) -> float:
    """(An infinity is no figure: taken for a current, it was drawn, and the
    file it was saved in could not be read back.)"""
    try:
        number = float(cell)
    except ValueError:
        return math.nan
    return number if math.isfinite(number) else math.nan


def _curve_of(idx: int, rows: List[List[float]]) -> Tuple[Optional[Dict], int]:
    """A curve by the rows of its set — ``None``, where no point has all of its
    readings — and how many of its points lack one."""
    *readings, sweep = (_strip_nan(row) for row in rows[:_ROWS_PER_CURVE])
    # A set is as long as the shortest of its rows: past the end of that
    # one a point lacks a reading.
    lengths = [len(row) for row in (*readings, sweep)]
    # Drop just the points a corrupt cell is in: the valid data after them stay.
    keep = [i for i in range(min(lengths)) if not any(math.isnan(row[i]) for row in readings)]
    lost = max(lengths) - len(keep)
    if not keep:
        return None, lost
    # All sweep_src values in a curve should be the same; take the
    # first FINITE one (a corrupt first cell must not become 'nan').
    return {"curve_idx": idx,
            **{name: [row[i] for i in keep] for name, row in zip(_READINGS, readings)},
            "sweep_src": next((v for v in sweep if not math.isnan(v)), 0.0)}, lost


def detect_topology(parsed: Dict) -> str:
    """Detect tube topology from parsed eTracer data.

    Returns:
        'triode' — pure triode (HV2 off)
        'triode_connected' — pentode in triode wiring (HV2 linked to HV1)
        'pentode' — true pentode mode (HV2 swept independently)
    """
    if not parsed.get("hv2_on"):
        return TOPOLOGY_TRIODE
    if parsed.get("hv2_link"):
        return TOPOLOGY_TRIODE_CONNECTED
    # Check sweep source: if any curve uses HV2 as sweep, it's pentode.
    for curve in parsed.get("curves", []):
        if curve.get("sweep_src") == _SWEEP_HV2:
            return TOPOLOGY_PENTODE
    # HV2 on but not linked and not sweeping — fixed screen voltage
    return TOPOLOGY_PENTODE


def etracer_to_lm19_points(
    parsed: Dict,
    *,
    vh: float = 0.0,
) -> List[Dict]:
    """Convert parsed eTracer data to LM19 measurement points.

    Args:
        parsed: result of parse_etracer_csv().
        vh: heater voltage (not stored in eTracer CSV).

    Returns:
        list of point dicts: ua, ug1, ia always; ug2 and ig2 of a tube
        with a screen; uh as given, none when not given (0); no ih -- the
        file holds no heater current.
    """
    topology = detect_topology(parsed)
    points: List[Dict] = []

    for curve in parsed.get("curves", []):
        sweep_src = curve.get("sweep_src", 0.0)
        n = len(curve["hv1_v"])

        for i in range(n):
            ua = curve["hv1_v"][i]
            ia = curve["hv1_i"][i]

            # (eTracer stores the grid voltage as positive)
            ug1 = -abs(curve["negv"][i])
            # HV2 is a driven screen, tied to the anode or on its own voltage,
            # of any tube but a triode
            has_screen = sweep_src == _SWEEP_HV2 or topology != TOPOLOGY_TRIODE
            ug2, ig2 = (curve["hv2_v"][i], curve["hv2_i"][i]) if has_screen else (None, None)

            # (+ 0.0: a grid at nought is not written "-0.0")
            point = {"ua": round(ua, 2), "ug1": round(ug1, 2) + 0.0, "ia": round(ia, 3)}
            if ug2 is not None:
                point["ug2"] = round(ug2, 2)
                point["ig2"] = round(ig2, 3)
            if vh:
                point["uh"] = vh
            points.append(point)

    return points


def guess_meta_from_etracer(filepath: str, parsed: Dict) -> Dict:
    """Guess tube metadata from eTracer CSV file path and header.

    Priority: CSV filename stem (user-visible) > ETD_FILE header (fallback
    when CSV stem is unusable, e.g. contains spaces).

    Returns:
        dict with keys: tube_type, lamp_id, name, topology.
    """
    path = Path(filepath)
    stem = path.stem

    # Primary: CSV filename stem
    tube_type = _clean_tube_name(stem)

    # If CSV stem is problematic (spaces, empty), fall back to ETD header
    if not tube_type or " " in tube_type:
        etd_file = parsed.get("etd_file", "")
        if etd_file:
            etd_clean = _clean_tube_name(Path(etd_file).stem)
            if etd_clean and " " not in etd_clean:
                tube_type = etd_clean

    # Last resort: raw stem
    if not tube_type:
        tube_type = stem

    topology = detect_topology(parsed)

    return {
        "tube_type": tube_type,
        "lamp_id": stem,
        "name": stem,
        "topology": topology,
    }


# ── internal helpers ──

_TUBE_NAME_SUFFIXES = re.compile(
    r"[_-](triode|pentode|Quintet|DRU?|DR|VT\d+)$", re.IGNORECASE,
)


def _clean_tube_name(name: str) -> str:
    """Strip common suffixes from an eTracer tube name.

    Repeatedly removes trailing _triode, _pentode, _Quintet, _DR, _DRU
    to get the base tube type.
    """
    clean = name.strip()
    prev = ""
    while clean != prev:
        prev = clean
        clean = _TUBE_NAME_SUFFIXES.sub("", clean)
    return clean


def extract_heater_from_etd(csv_path: str, etd_filename: str) -> Optional[float]:
    """Try to find a companion .etd file and extract HEATER_V.

    Looks for the .etd file in the same directory as the CSV, using
    the filename from the ETD_FILE header.  Returns None if not found.
    """
    if not etd_filename:
        return None
    etd_name = Path(etd_filename).name
    candidate = Path(csv_path).parent / etd_name
    if not candidate.is_file():
        return None
    try:
        text = text_of_file(candidate)
        m = re.search(r"HEATER_V\s*=\s*([\d.]+)", text)
        if m:
            return float(m.group(1))
    except (OSError, ValueError) as exc:
        # (the dialog of the import then opens with no heater voltage in it)
        log.warning("eTracer import: the heater voltage of %s could not be "
                    "read: %s", candidate, exc)
    return None


def _parse_setting(s: str) -> Setting:
    """Parse a setting string like '0.0:70.0:10.0' into (start, stop, step)."""
    parts = s.strip().split(":")
    if len(parts) == 3:
        try:
            return (float(parts[0]), float(parts[1]), float(parts[2]))
        except ValueError:
            pass
    return None


def _strip_nan(values: List[float]) -> List[float]:
    """Return values with trailing NaN (alignment padding) removed.

    Only TRAILING NaN is padding; an interior NaN is a corrupt
    cell and is handled per-point by the caller: behind it the data go on.
    """
    end = len(values)
    while end > 0 and isinstance(values[end - 1], float) and math.isnan(values[end - 1]):
        end -= 1
    return values[:end]
