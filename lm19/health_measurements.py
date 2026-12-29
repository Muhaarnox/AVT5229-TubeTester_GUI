"""The records of Health tests on disk: a file for each test, in a folder for
each tube type (``health_measurements/``). They are the user's: a record is
written once and never changed, and taken away at the user's word alone."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from lm19.data_paths import health_measurements_root, unreachable
from lm19.io_utils import (
    RecordUnreadable,
    files_left_out,
    in_a_file_name,
    make_unique_path,
    read_record,
    stored_name,
    write_json,
)
from lm19.schema import (
    HEALTH_MEASUREMENT_SCHEMA_VERSION,
    _check_schema_version,
    stamp_schema_version,
)
from lm19.measurements import record_file_name

log = logging.getLogger(__name__)

_HEALTH_LABEL = "health_measurement"
# The parts of a record, and of what it says of the tube, that hold others: a
# null in the place of one is a part the record does not have.
_PARTS = ("health", "srk", "conditions", "measurement_plan", "measurement_points")
_PARTS_OF_HEALTH = ("metrics", "raw", "bias_servo", "emission_sweep")


def _root() -> Path:
    return Path(__file__).resolve().parents[1]


def _tube_dir(tube_type: str) -> Path:
    path = health_measurements_root(_root()) / stored_name(tube_type)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_health_measurement(tube_type: str, lamp_id: str, measurement: Dict) -> Path:
    stamp_schema_version(measurement, HEALTH_MEASUREMENT_SCHEMA_VERSION)
    timestamp = str(measurement.get("timestamp", ""))
    name = str(measurement.get("name", ""))
    path = make_unique_path(_tube_dir(tube_type) / record_file_name(
        in_a_file_name(lamp_id), stored_name(timestamp), in_a_file_name(name), of_last_resort="health"))
    write_json(path, measurement)
    return path


def list_health_entries(tube_type: Optional[str] = None) -> List[Dict]:
    root = health_measurements_root(_root())
    out: List[Dict] = []
    if unreachable(root):
        return out

    dirs = [stored_name(tube_type)] if tube_type else [p.name for p in root.iterdir() if p.is_dir()]
    for d in dirs:
        t_dir = root / d
        if not t_dir.exists():
            continue
        for file_path in t_dir.glob("*.json"):
            try:
                data = read_record(file_path)
            except RecordUnreadable as exc:
                log.warning("Failed to parse health measurement %s: %s", file_path, exc)
                continue
            _check_schema_version(data, HEALTH_MEASUREMENT_SCHEMA_VERSION,
                                  _HEALTH_LABEL, str(file_path))
            _without_the_nulls(data)
            data["_file_path"] = str(file_path)
            out.append(data)
    out.sort(key=lambda d: str(d.get("timestamp", "")), reverse=True)
    return out


def _without_the_nulls(record: Dict) -> None:
    """Take the nulls out of the places of the parts of a record. (A click on
    such a row ended in an error of the program, with the figures of the row
    before under its name.)"""
    for holder, parts in ((record, _PARTS), (record.get("health"), _PARTS_OF_HEALTH)):
        for name in parts:
            if isinstance(holder, dict) and name in holder and holder[name] is None:
                del holder[name]


def health_files_not_read(tube_type: str, entries: Sequence[Dict]) -> List[str]:
    """The files of a tube type in the Health store that gave none of
    *entries*, the records read of it."""
    return files_left_out(health_measurements_root(_root()) / stored_name(tube_type), "*.json",
                          (str(entry.get("_file_path", "")) for entry in entries))


def delete_health_measurement(file_path: str) -> bool:
    """Take a record of the Health store away for good; whether it is gone.
    A file outside the store is no record of it, whatever it is called."""
    p = Path(file_path)
    try:
        if not p.resolve().is_relative_to(health_measurements_root(_root()).resolve()):
            log.warning("Not deleted, for it is not in the Health store: %s", p)
            return False
        if not p.exists() or p.suffix != ".json":
            return False
        p.unlink()
    except OSError as exc:
        log.warning("Failed to delete %s: %s", p, exc)
        return False
    log.info("Deleted health measurement: %s", p)
    return True
