"""The measurements of tubes on disk — a file for each scan or import, in a
folder for each tube type (``measurements/``) — and what an entry read of one
says of itself: the connection the tube was measured in and its section.

A file may come from another program. What of it is taken for a number, for a
reading, for a point is decided here, once, by ``take_the_file``.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

from lm19.data_paths import measurements_root, unreachable, unreachable_data_dirs
from lm19.io_utils import (
    FILE_PART_NOT_A_RECORD,
    FILE_POINT_LACKS,
    FILE_POINT_NOT_A_NUMBER,
    FILE_POINT_NOT_A_RECORD,
    FILE_POINTS_NOT_A_LIST,
    FILE_WITHOUT_POINTS,
    FileNotTaken,
    RecordUnreadable,
    files_left_out,
    in_a_file_name,
    make_unique_path,
    read_record,
    stored_name,
    strings_at_the_head,
    write_json,
)
from lm19.schema import (
    MEASUREMENT_SCHEMA_VERSION,
    _check_schema_version,
    stamp_schema_version,
)
from lm19.constants import (
    FILE_NAME_PARTS,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
    SCREEN_ON_ANODE_TOLERANCE_V,
)

log = logging.getLogger(__name__)

# ── who says when an imported measurement was taken ──
# ``TIMESTAMP_SOURCE_KEY`` of its record: the file itself, or — where it says
# nothing of it — the date the file has on the disk, which is not earlier.
TIMESTAMP_SOURCE_KEY = "timestamp_source"
TIMESTAMP_OF_THE_MEASUREMENT = "named_in_the_file"
TIMESTAMP_OF_THE_FILE = "date_of_the_file"
TIMESTAMP_SOURCES = frozenset({TIMESTAMP_OF_THE_MEASUREMENT, TIMESTAMP_OF_THE_FILE})

# ── module local constants ──
_MEASUREMENT_LABEL = "measurement"
# What a measurement is told by in a list, by the keys of its file.
_LABELS_OF_A_FILE = ("lamp_id", "timestamp", "name")
# The readings a point cannot do without.
POINT_REQUIRED_KEYS = ("ua", "ug1", "ia")
# The readings of a point: numbers, all of them. What else a point carries
# (the range it was read on, the error of the tester) is no reading.
_POINT_READING_KEYS = POINT_REQUIRED_KEYS + ("ug2", "ig2", "uh", "ih")
# The parts of a measurement beside its points: an object each, of figures
# and of words.
_SECTIONS = ("scan", "zone", "_zone", "srk", "conditions")
# ... and the one the program itself writes a null into, for what it has not found
_WITH_NULLS = ("srk",)


class MeasurementFileError(FileNotTaken):
    """The points of a measurement file cannot be read as points."""


def _spelled_number(text: str) -> Union[int, float, None]:
    """The finite number a text spells; ``None`` for any other text."""
    for read in (int, float):
        try:
            number = read(text)
        except ValueError:
            continue
        return number if math.isfinite(number) else None
    return None


def _reading(value: object) -> Union[int, float, None]:
    """A reading as a number. Converters of third-party data write one as
    text: handed on as it is, the current ``"48.0"`` made an array of texts,
    and the plot library took the whole program down with it. ``None`` —
    what stands there is no number."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return value if math.isfinite(value) else None
    return _spelled_number(value) if isinstance(value, str) else None


def _is_no_reading(value: object) -> bool:
    """A null, or the NaN some writers put in its place."""
    return value is None or (isinstance(value, float) and math.isnan(value))


def points_from_file(points: object) -> List[Dict]:
    """The points of a measurement file as the program reads them.

    A point carries a key only where it carries a reading. A file may
    write "no reading" as a null instead — converters of third-party
    data do, for the screen current of a tube measured without one —
    and every ``p.get("ig2", 0.0)`` would then be handed ``None``. Here
    a null leaves with its key.

    A reading is a number, also where the file spells it as text
    (:func:`_reading`); one that is neither fails the file.

    A point left without one of ``POINT_REQUIRED_KEYS`` is not a point,
    and a file that holds one is not read in part: raises
    ``MeasurementFileError`` naming the point.

    Points that need no change are returned as they are, the others as
    copies; the list handed in is not changed.
    """
    if not isinstance(points, list):
        raise MeasurementFileError(
            f"points: a list expected, got {type(points).__name__}", FILE_POINTS_NOT_A_LIST)
    read: List[Dict] = []
    for index, point in enumerate(points):
        if not isinstance(point, dict):
            raise MeasurementFileError(
                f"point {index}: an object expected, "
                f"got {type(point).__name__}", FILE_POINT_NOT_A_RECORD, point=index)
        if any(_is_no_reading(value) for value in point.values()):
            point = {key: value for key, value in point.items()
                     if not _is_no_reading(value)}
        numbers = {key: _reading(point[key]) for key in _POINT_READING_KEYS
                   if key in point}
        unread = [key for key, number in numbers.items() if number is None]
        if unread:
            raise MeasurementFileError(
                f"point {index}: {unread[0]} is {point[unread[0]]!r}, not a number",
                FILE_POINT_NOT_A_NUMBER, point=index, name=unread[0], value=repr(point[unread[0]]))
        if any(number is not point[key] for key, number in numbers.items()):
            point = {**point, **numbers}
        lacking = [key for key in POINT_REQUIRED_KEYS if key not in point]
        if lacking:
            raise MeasurementFileError(
                f"point {index}: no reading of {', '.join(lacking)}",
                FILE_POINT_LACKS, point=index, keys=", ".join(lacking))
        read.append(point)
    return read


def _with_numbers(value: object) -> object:
    """The same, with every text that spells a number in its place."""
    if isinstance(value, dict):
        return {key: _with_numbers(part) for key, part in value.items()}
    if isinstance(value, str):
        number = _spelled_number(value)
        return value if number is None else number
    return value


def _without_nulls(value: object) -> object:
    """The same, without the keys of a null: a setting the file does not have,
    and every reader of one asks for it as for a number."""
    if not isinstance(value, dict):
        return value
    return {key: _without_nulls(part) for key, part in value.items() if part is not None}


def take_the_file(data: Dict) -> None:
    """Put a measurement file into the form the program reads: its points
    (:func:`points_from_file`), and the parts beside them, whose figures a
    converter may write as text like those of the points. A part that is a
    null is a part the file does not have. ``MeasurementFileError`` — there
    are no points or they cannot be read, or something else stands where a
    part belongs."""
    if data.get("points") is None:
        raise MeasurementFileError("it holds no points", FILE_WITHOUT_POINTS)
    data["points"] = points_from_file(data["points"])
    for name in _SECTIONS:
        part = data.get(name)
        if part is None:
            data.pop(name, None)
        elif isinstance(part, dict):
            part = _with_numbers(part)
            data[name] = part if name in _WITH_NULLS else _without_nulls(part)
        else:
            raise MeasurementFileError(
                f"{name}: an object expected, got {type(part).__name__}",
                FILE_PART_NOT_A_RECORD, name=name)


def _read_points(data: Dict, path: Path) -> bool:
    """Put the file ``data`` into the form the program reads
    (:func:`take_the_file`); False when it cannot be read — the file is
    then to be skipped, and the log says why."""
    try:
        take_the_file(data)
    except MeasurementFileError as exc:
        log.warning("Unreadable measurement %s, skipping: %s", path, exc)
        return False
    return True


def _root() -> Path:
    return Path(__file__).resolve().parents[1]


def _lamp_dir(lamp_type: str) -> Path:
    base = measurement_folder() / stored_name(lamp_type)
    base.mkdir(parents=True, exist_ok=True)
    return base


def record_file_name(*parts: str, of_last_resort: str) -> str:
    """The name of the file a record is kept in: those of its parts that say
    anything."""
    return f"{FILE_NAME_PARTS.join(part for part in parts if part) or of_last_resort}.json"


def _measurement_filename(lamp_id: str, timestamp: str, name: str) -> str:
    return record_file_name(in_a_file_name(lamp_id), stored_name(timestamp), in_a_file_name(name),
                            of_last_resort="measurement")


def _import_measurement_filename(lamp_id: str, source: str, source_stem: str) -> str:
    return record_file_name(in_a_file_name(lamp_id), f"import_{stored_name(source).lower()}",
                            in_a_file_name(source_stem), of_last_resort="imported")


def measurement_path(lamp_type: str, lamp_id: str, timestamp: str, name: str) -> Path:
    return _lamp_dir(lamp_type) / _measurement_filename(lamp_id, timestamp, name)


def measurement_filename(measurement: Dict) -> str:
    lamp_id = str(measurement.get("lamp_id", ""))
    timestamp = str(measurement.get("timestamp", ""))
    name = str(measurement.get("name", ""))
    return _measurement_filename(lamp_id, timestamp, name)


def save_measurement(lamp_type: str, lamp_id: str, measurement: Dict) -> Path:
    stamp_schema_version(measurement, MEASUREMENT_SCHEMA_VERSION)
    timestamp = str(measurement.get("timestamp", ""))
    name = str(measurement.get("name", ""))
    path = make_unique_path(
        measurement_path(lamp_type, lamp_id, timestamp, name)
    )
    write_json(path, measurement)
    return path


def save_imported_measurement(
    lamp_type: str,
    lamp_id: str,
    measurement: Dict,
    *,
    source: str,
    source_stem: str,
    in_place_of: Optional[Path] = None,
) -> Path:
    """Save imported measurement using filename without timestamp.

    Pattern: <lamp_id>__import_<source>__<source_stem>.json;
    ``in_place_of`` — the file of an earlier import it replaces
    (:func:`earlier_imports`).
    """
    stamp_schema_version(measurement, MEASUREMENT_SCHEMA_VERSION)
    path = in_place_of or make_unique_path(
        _lamp_dir(lamp_type) / _import_measurement_filename(lamp_id, source, source_stem)
    )
    write_json(path, measurement)
    return path


def labels_of_a_file(path: Path) -> Dict[str, str]:
    """What a measurement file says of itself before its points: of which lamp
    it is (``lamp_id``), when it was taken (``timestamp``), what it was called
    (``name``) - those of them there are."""
    try:
        return strings_at_the_head(path, _LABELS_OF_A_FILE, before="points")
    except RecordUnreadable as exc:
        log.warning("Measurement %s: %s", path, exc)
        return {}


# What makes two imports the same measurement: the file they are of and what it
# was called.
_SAME_IMPORT = ("source_file", "tube_type", "lamp_id", "name")


def earlier_imports(measurement: Dict) -> List[Tuple[Path, Dict]]:
    """The records of the store, and their files, that the same file gave
    before under the same labels, by their names. A file of the same name with
    another lamp in it is another measurement."""
    folder, found = measurement_folder() / stored_name(measurement["tube_type"]), []
    # (a record without these words is none of them, and need not be taken
    # apart: a file of fifty measurements held the window for twenty seconds)
    said = [json.dumps(measurement.get(key), ensure_ascii=False).encode("utf-8") for key in _SAME_IMPORT
            if measurement.get(key) is not None]
    for path in sorted(folder.glob(f"*{FILE_NAME_PARTS}import_*.json")):
        try:
            written = path.read_bytes()
            if not all(words in written for words in said):
                continue
            record = read_record(path)
        except (OSError, RecordUnreadable):
            continue        # (told by whoever reads the store)
        if all(record.get(key) == measurement.get(key) for key in _SAME_IMPORT):
            found.append((path, record))
    return found


def measurement_folder() -> Path:
    """The folder the measurements are kept in."""
    return measurements_root(_root())


def unreachable_folders() -> List[Tuple[str, Path]]:
    """The folders of the user's data -- the measurements, the records and the
    references of Health -- that cannot be looked into: the key of
    ``app.json`` that names each, and the folder."""
    return unreachable_data_dirs(_root())


def list_measurement_entries() -> List[Dict]:
    root = measurement_folder()
    entries: List[Dict] = []
    if unreachable(root):
        return entries
    for lamp_dir in root.iterdir():
        if not lamp_dir.is_dir():
            continue
        lamp_type = lamp_dir.name
        for file_path in lamp_dir.glob("*.json"):
            try:
                data = read_record(file_path)
            except RecordUnreadable as exc:
                log.warning("Unreadable measurement %s, skipping: %s",
                            file_path, exc)
                continue
            _check_schema_version(data, MEASUREMENT_SCHEMA_VERSION,
                                  _MEASUREMENT_LABEL, str(file_path))
            if not _read_points(data, file_path):
                continue
            entries.append(
                {
                    # (a label of a file somebody else wrote may be a null
                    # or a number: a cell of the table takes neither)
                    "lamp_type": str(data.get("tube_type") or lamp_type),
                    "lamp_id": str(data.get("lamp_id") or ""),
                    "timestamp": str(data.get("timestamp") or ""),
                    "name": str(data.get("name") or ""),
                    "mfg_date": str(data.get("mfg_date") or ""),
                    "points": data.get("points", []),
                    "data": data,
                    "path": str(file_path),
                }
            )
    return entries


def measurement_files_not_read(entries: Sequence[Dict]) -> List[str]:
    """The files of the store of measurements that gave none of *entries*, the
    measurements read of it."""
    return files_left_out(measurement_folder(), "*/*.json", (str(entry.get("path", "")) for entry in entries))


# ---------------------------------------------------------------------------
# Topology detection
# ---------------------------------------------------------------------------

def get_ug2_mode(entry: Dict) -> str:
    """Determine ug2_mode from measurement entry data.

    Returns 'triode', 'triode_connected', or 'pentode'.

    Falls back to auto-detection from point data when scan metadata
    is missing (older measurement files).
    """
    data = entry.get("data", {})
    scan = data.get("scan", {})
    if "ug2_mode" in scan:
        return scan["ug2_mode"]
    topology = data.get("topology", "")
    if topology == TOPOLOGY_TRIODE:
        return TOPOLOGY_TRIODE
    if scan.get("ug2_track_ua", False):
        return TOPOLOGY_TRIODE_CONNECTED
    # Auto-detect from point data for files without explicit metadata
    points = entry.get("points", [])
    if points and is_ug2_track_mode(entry, points):
        return TOPOLOGY_TRIODE_CONNECTED
    return TOPOLOGY_PENTODE


def get_section(entry: Dict) -> Optional[int]:
    """The section of a double tube a measurement was taken on, as the anode
    of the instrument: ``scan.an`` of a scan, ``conditions.an`` of a Health
    record; None where the measurement names none."""
    data = entry.get("data") or {}
    section = (data.get("scan") or {}).get("an")
    if section is None:
        section = (data.get("conditions") or {}).get("an")
    try:
        return int(section) if section else None
    except (TypeError, ValueError):
        return None


def section_of_two(entry: Dict, sections: int) -> Optional[int]:
    """The section of a tube of several (``sections`` — how many its card
    has) a measurement was taken on: both carry one type and one lamp ID, and
    whatever names the measurement has to name it too. ``None`` — the tube
    has one, or the measurement says nothing."""
    section = get_section(entry)
    return section if section is not None and max(section, sections) > 1 else None


def connection_shown_by(points: List[Dict]) -> Optional[str]:
    """The connection of a pentode its readings were taken in: the one their
    run recorded, else the one they show by themselves - the screen went
    along with the anode, or stood while the anode was moved. None - the
    anode was not moved between them, and they would read the same either
    way; or the tube has no screen."""
    from lm19.plotting.grids import recorded_mode_of
    recorded = recorded_mode_of(points)
    if recorded is not None:
        return None if recorded == TOPOLOGY_TRIODE else recorded
    ua = [p.get("ua", 0.0) for p in points]
    if not ua or max(ua) - min(ua) <= 2 * SCREEN_ON_ANODE_TOLERANCE_V:
        return None
    return (TOPOLOGY_TRIODE_CONNECTED if is_ug2_track_mode({}, points)
            else TOPOLOGY_PENTODE)


def is_entry_triode(entry: Dict) -> bool:
    """Check if measurement entry is from a true triode."""
    return get_ug2_mode(entry) == TOPOLOGY_TRIODE


def _follows_the_anode(point: Dict, offset: float) -> bool:
    """Whether a reading has its screen *offset* from its anode, or at
    nothing below an anode the offset takes under zero."""
    # (the one rule of a screen voltage; its module is heavy to import)
    from lm19.plotting.grids import is_screen_voltage
    ua, ug2 = point.get("ua", 0.0), point.get("ug2", 0.0)
    return (abs(ug2 - ua - offset) <= SCREEN_ON_ANODE_TOLERANCE_V
            or (not is_screen_voltage(ug2) and ua + offset <= SCREEN_ON_ANODE_TOLERANCE_V))


def dated_by_its_file(record: Optional[Dict]) -> bool:
    """Whether the date of a measurement is that of the file it was imported
    from: the file itself does not say when it was taken."""
    return (record or {}).get(TIMESTAMP_SOURCE_KEY) == TIMESTAMP_OF_THE_FILE


def is_ug2_track_mode(entry: Dict, points: List[Dict]) -> bool:
    """Check if measurement was done in Ug2-tracks-Ua mode.

    Uses explicit scan flag if present; otherwise auto-detects from
    point data: most of the points have the screen at one distance from the
    anode (``plotting.grids.tracking_offset``; at nothing where that offset
    would take it under zero), and it moved. Most and not all: a screen set
    above its anode comes to the end of its supply before the anode does,
    and one reading may be wrong. Tolerates ADC noise up to
    ``SCREEN_ON_ANODE_TOLERANCE_V`` V per point.
    """
    data = entry.get("data", {})
    scan = data.get("scan", {})
    if "ug2_track_ua" in scan:
        return scan["ug2_track_ua"]

    if not points or len(points) < 2:
        return False

    from lm19.plotting.grids import reads_a_screen, tracking_offset
    offset = tracking_offset(points)
    if offset is None:
        return False
    following = [point for point in points if _follows_the_anode(point, offset)]
    screen = [point["ug2"] for point in following if reads_a_screen(point)]
    return (2 * len(following) > len(points) and bool(screen)
            and max(screen) - min(screen) > 2 * SCREEN_ON_ANODE_TOLERANCE_V)
