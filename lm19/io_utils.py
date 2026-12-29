"""Filesystem helpers shared across save/export call sites.

Pure utility module — no Qt, no logger, no config. Functions here
must be safe to call from any thread and from any layer.
"""

from __future__ import annotations

import codecs
import json
import locale
import re
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

# ── module local constants ──
# So many signs of a name go into the name of a file: with its folder, the
# other parts and the ending it stays below what Windows takes.
_IN_A_FILE_NAME = 80
# What a file says of itself stands at its head (of a measurement about a
# thousand bytes), before its points.
_HEAD_BYTES = 8192

# ── why a file gives nothing to take; the window words it ──
FILE_NOT_TEXT = "file_not_text"                 # not the text it should be
FILE_NOT_JSON = "file_not_json"                 # ... ``line`` and ``column`` it breaks at
FILE_NOT_A_RECORD = "file_not_a_record"         # JSON of something else than a record
FILE_WITHOUT_POINTS = "file_without_points"     # a record of no measurement
FILE_ITEM_NOT_A_RECORD = "file_item_not_a_record"       # ... of a list, its number ``item``
FILE_POINTS_NOT_A_LIST = "file_points_not_a_list"
FILE_POINT_NOT_A_RECORD = "file_point_not_a_record"     # ``point`` — its number
FILE_POINT_NOT_A_NUMBER = "file_point_not_a_number"     # ... the ``name`` of a reading, its ``value``
FILE_POINT_LACKS = "file_point_lacks"                   # ... and the ``keys`` it has no reading of
FILE_PART_NOT_A_RECORD = "file_part_not_a_record"       # ``name`` — of the part
FILE_WITHOUT_CURVES = "file_without_curves"     # nothing in it reads as curves of ``program``
FILE_CUT_SHORT = "file_cut_short"               # its rows are shorter than its header of ``columns``
FILE_FAILURES = frozenset({
    FILE_NOT_TEXT, FILE_NOT_JSON, FILE_NOT_A_RECORD, FILE_WITHOUT_POINTS, FILE_ITEM_NOT_A_RECORD,
    FILE_POINTS_NOT_A_LIST, FILE_POINT_NOT_A_RECORD, FILE_POINT_NOT_A_NUMBER, FILE_POINT_LACKS,
    FILE_PART_NOT_A_RECORD, FILE_WITHOUT_CURVES, FILE_CUT_SHORT})


class FileNotTaken(ValueError):
    """A file that gives nothing to take. The message is for the log; the
    window says it in its own language, by ``code`` (one of
    ``FILE_FAILURES``) and the ``said`` that goes with it."""

    def __init__(self, message: str, code: str = "", **said: object) -> None:
        super().__init__(message)
        self.code = code
        self.said = said


class RecordUnreadable(FileNotTaken):
    """A stored record that cannot be taken; the message says why."""


def read_json(path: Path) -> Any:
    """The JSON stored at *path*. ``RecordUnreadable`` — it cannot be read,
    is not UTF-8 text or is not JSON. (The mark some editors put before a
    UTF-8 text is no part of it.)"""
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except OSError as exc:
        raise RecordUnreadable(str(exc)) from exc
    except UnicodeDecodeError as exc:
        raise RecordUnreadable(str(exc), FILE_NOT_TEXT) from exc
    except json.JSONDecodeError as exc:
        raise RecordUnreadable(str(exc), FILE_NOT_JSON, line=exc.lineno, column=exc.colno) from exc


def read_record(path: Path) -> Dict[str, Any]:
    """The JSON object stored at *path*.

    Raises ``RecordUnreadable`` naming why it cannot be taken: as
    :func:`read_json`, or it holds JSON of something other than an object
    (a list, a number, a text). A reader of a store skips such a record and
    says so in the log -- one broken file must not take the listing of the
    rest down with it, nor vanish from it without a word.
    """
    data = read_json(path)
    if not isinstance(data, dict):
        raise RecordUnreadable(
            f"it holds a JSON {type(data).__name__}, not an object", FILE_NOT_A_RECORD)
    return data


def strings_at_the_head(path: Path, keys: Iterable[str], before: str) -> Dict[str, str]:
    """The strings a JSON file holds under ``keys`` ahead of the key ``before``,
    those of them there are: thirty large files are told by the first bytes of
    each. :class:`RecordUnreadable` - it does not open, or one of them is
    broken."""
    try:
        with path.open("rb") as file:
            head = file.read(_HEAD_BYTES).decode("utf-8", errors="ignore").partition(f'"{before}"')[0]
    except OSError as exc:
        raise RecordUnreadable(f"does not open: {exc}") from exc
    said: Dict[str, str] = {}
    for key in keys:
        found = re.search(rf'"{key}"\s*:\s*("(?:[^"\\]|\\.)*")', head)
        try:
            if found is not None:
                said[key] = json.loads(found[1])
        except ValueError as exc:
            raise RecordUnreadable(f"its {key} is not readable: {exc}", FILE_NOT_JSON) from exc
    return said


def text_of_file(path: Path) -> str:
    """The text of a file another program wrote: UTF-8, marked or not; a
    marked UTF-16, which Excel calls "Unicode text"; else the code page of
    this Windows, which many a program of it still writes in -- taken for
    UTF-8, a name in such a file came out as signs of nothing. A byte that
    stands for nothing there either is left as such a sign."""
    raw = path.read_bytes()
    if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return raw.decode("utf-16", errors="replace")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode(locale.getencoding(), errors="replace")


def stored_name(name: object) -> str:
    """What a type, an id or a name is called in the stores of the program.
    Their files are found again by it: another rule would lose them. (Dots
    alone are no name: ".." leads out of the store.)"""
    called = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name).strip())
    return called if called.strip(".") else "unknown"


def in_a_file_name(name: object) -> str:
    """``stored_name`` of a part of a file name nobody finds the file by: of a
    long one its beginning. The record holds it whole; with a name of 280
    signs there was no file at all."""
    return stored_name(name)[:_IN_A_FILE_NAME]


def files_left_out(folder: Path, pattern: str, read: Iterable[str]) -> List[str]:
    """The names of the files of a store that are none of those *read* of it:
    the ones that could not be."""
    known = {Path(path) for path in read}
    return sorted(path.name for path in folder.glob(pattern) if path not in known) if folder.is_dir() else []


def lamp_key(lamp_id: object) -> str:
    """What tells one lamp from another: the ID it was given, whatever the
    case of its letters. "P1_L2" and "P1_l2" are one lamp typed twice: the
    stores of the program are files, and theirs are one file."""
    return str(lamp_id).strip().casefold()


def on_one_line(text: str) -> str:
    """A text that is to stay on its line of a file: a line break pasted into
    a name is a blank."""
    return " ".join(text.splitlines())


def in_one_cell(text: str) -> str:
    """A text that is to stay in its cell of a table parted by tabs: a tab in
    it is a blank as well."""
    return on_one_line(text.replace("\t", " "))


def subcircuit_name(tube: str) -> str:
    """What a tube is called in a SPICE file: by its subcircuit, by the
    schematic that calls it, by the name of the file."""
    return "".join(c if c.isalnum() or c == "_" else "_" for c in tube)


def make_unique_path(path: Path) -> Path:
    """Return *path* unchanged if it doesn't exist, otherwise append
    ``_1``, ``_2``, … to the stem until a non-existing name is found.

    Preserves the original suffix (``.json``, ``.csv``, etc.) so the
    helper isn't silently json-only — callers that pass a non-json
    target still get a sensibly-named unique file.

    Used by save_measurement / save_health_measurement / save_imported_
    measurement / compare_tab export — same-second scans of the same
    lamp produce identical timestamp-based filenames; this is the
    sequential-collision counter that lets them coexist.

    Note: this is a pre-write check, not an atomic create.
    Concurrent writers from a second process could still collide;
    the desktop app does not have such writers, so the simpler
    pattern is sufficient. If concurrency is later introduced,
    swap the loop for ``os.open(..., O_CREAT|O_EXCL)``.
    """
    if not path.exists():
        return path
    stem = path.stem
    suffix = path.suffix
    counter = 1
    candidate = path.with_name(f"{stem}_{counter}{suffix}")
    while candidate.exists():
        counter += 1
        candidate = path.with_name(f"{stem}_{counter}{suffix}")
    return candidate


def write_json(path: Path, data: Any, *, indent: int = 2,
               ensure_ascii: bool = False) -> None:
    """Write *data* as UTF-8 JSON with LF endings and a trailing newline.

    Single writer for every JSON artifact of the project (configs, saved
    measurements, health refs, calibration). Two invariants it exists to
    hold, neither of which a bare ``write_text`` gives:

    - LF regardless of platform. ``write_text``/``open(..., "w")`` run in
      text mode, so on Windows they translate ``\\n`` to ``\\r\\n`` and flip
      the line endings of an otherwise unchanged file — a whole-file diff
      on every save, which is how unrelated work gets lost during cleanup
      reverts.
    - Trailing newline, so appending a line yields a one-line diff and
      POSIX line-oriented tools see a complete last line.

    Bytes are written directly: ``json.dumps`` never emits CR, so the
    encode is the only translation step and it is explicit.
    """
    text = json.dumps(data, ensure_ascii=ensure_ascii, indent=indent) + "\n"
    path.write_bytes(text.encode("utf-8"))


def append_json_line(path: Path, data: Any, *,
                     default: Optional[Callable[[Any], Any]] = None) -> None:
    """Append *data* as one line of JSON to a file of records (JSON Lines).

    The same invariants as ``write_json`` -- UTF-8, LF, every line ended --
    for a file that grows one record at a time: appending in text mode
    would end each line with CR LF on Windows. *default* turns a value
    JSON cannot hold into one it can, as for ``json.dumps``.
    """
    line = json.dumps(data, ensure_ascii=False, default=default) + "\n"
    with open(path, "ab") as fh:
        fh.write(line.encode("utf-8"))
