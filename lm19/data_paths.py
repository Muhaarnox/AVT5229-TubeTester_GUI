"""Resolve configurable data directories (measurements / health refs /
datasheets) — the one module that puts their paths together.

Anchored on the application folder so test fixtures that monkey-patch
``_root`` in the consuming module continue to work — the anchor is passed in
by the caller. Relative paths in ``config/app.json`` resolve against this
anchor; absolute paths are used as-is. Missing directories the program writes
to are auto-created with a one-shot WARNING per unique path per process; one
it only reads from (the datasheets) is not, and is warned about the same way.
So is one that cannot be made — on a drive that is not there: its path is
given all the same, the readers of the stores find nothing in it, the writers
fail and say so, and it is all there again when the drive is
(:func:`unreachable_data_dirs` for who tells the user).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Tuple

from lm19.io_utils import RecordUnreadable, read_record

log = logging.getLogger(__name__)

# The folders the program keeps its data in: the key of ``app.json`` each is
# named by, and the one used where the file names none.
MEASUREMENTS_KEY = "measurements_dir"
HEALTH_MEASUREMENTS_KEY = "health_measurements_dir"
HEALTH_REFS_KEY = "health_refs_dir"
DATA_DIRS = {
    MEASUREMENTS_KEY: "measurements",
    HEALTH_MEASUREMENTS_KEY: "health_measurements",
    HEALTH_REFS_KEY: "config/health_refs",
}

# What we've already warned about: a path created or not there to be read, a
# config that cannot be (one-shot per process).
_warned_paths: set[str] = set()


def _warn_once(what: str, message: str, *args: object) -> None:
    if what not in _warned_paths:
        _warned_paths.add(what)
        log.warning(message, *args)


def resolve_data_dir(anchor: Path, key: str, default_subdir: str) -> Path:
    """Resolve a data directory the program writes to from
    ``<anchor>/config/app.json``.

    Args:
        anchor: project root. Used to locate ``config/app.json`` and as the
            base for relative paths in the config.
        key: key name to read from ``app.json`` (e.g. ``"measurements_dir"``).
        default_subdir: subdirectory under ``anchor`` used when the key is
            missing or empty. May be nested (e.g. ``"config/health_refs"``).

    Returns:
        Absolute, normalized ``Path``. Directory is auto-created if missing
        (with a one-shot WARNING log); one that cannot be is given too.
    """
    resolved = _configured_dir(anchor, key, default_subdir)
    _ensure_dir(resolved)
    return resolved


def _configured_dir(anchor: Path, key: str, default_subdir: str) -> Path:
    """The folder ``app.json`` names under *key*; created or not is for the
    caller."""
    app_json = anchor / "config" / "app.json"
    named = None
    if app_json.exists():
        try:
            named = read_record(app_json).get(key)
        except RecordUnreadable as exc:
            _warn_once(f"{app_json}: {key}", "Failed to read %s for key %r: %s",
                       app_json, key, exc)
    if named is not None and not isinstance(named, str):
        _warn_once(f"{app_json}: {key}", "%s: %r is %r, which is no folder; %r is taken",
                   app_json, key, named, default_subdir)
        named = None

    raw = (named or "").strip()
    if raw:
        candidate = Path(raw)
        if not candidate.is_absolute():
            candidate = anchor / candidate
    else:
        candidate = anchor / default_subdir
    return candidate.resolve()


def measurements_root(anchor: Path) -> Path:
    """Resolve the I-V measurements root directory for the given project anchor."""
    return resolve_data_dir(anchor, MEASUREMENTS_KEY, DATA_DIRS[MEASUREMENTS_KEY])


def health_measurements_root(anchor: Path) -> Path:
    """Resolve the Tube Health measurements root directory for the given anchor."""
    return resolve_data_dir(anchor, HEALTH_MEASUREMENTS_KEY, DATA_DIRS[HEALTH_MEASUREMENTS_KEY])


def health_refs_root(anchor: Path) -> Path:
    """Resolve the Tube Health reference root (holds ``type/`` and ``personal/``).

    Defaults under ``config/`` rather than next to the measurement archives:
    type refs are curated instrument settings, not captured data. Both halves
    share one root so the whole reference set relocates as a unit.
    """
    return resolve_data_dir(anchor, HEALTH_REFS_KEY, DATA_DIRS[HEALTH_REFS_KEY])


def datasheets_root(anchor: Path) -> Path:
    """Resolve the folder of the local tube datasheets.

    It is only read, so it is never created: an empty folder at a mistyped
    path would look like a tube without datasheets. A missing one is warned
    about once, and the window names it where it would list the sheets.
    """
    folder = _configured_dir(anchor, "datasheets_dir", "external_sources/lamp_datasheets")
    if not folder.is_dir():
        _warn_once(str(folder), "Datasheet folder does not exist (app.json, datasheets_dir): %s",
                   folder)
    return folder


def unreachable(folder: Path) -> bool:
    """The folder cannot be looked into: it or its drive is not there, access
    to it is refused, a file stands in its place."""
    try:
        next(folder.iterdir(), None)
    except OSError:
        return True
    return False


def unreachable_data_dirs(anchor: Path) -> List[Tuple[str, Path]]:
    """The data folders that cannot be looked into: the key of ``app.json``
    that names each, and the folder."""
    folders = [(key, resolve_data_dir(anchor, key, default))
               for key, default in DATA_DIRS.items()]
    return [(key, folder) for key, folder in folders if unreachable(folder)]


def _ensure_dir(p: Path) -> None:
    try:
        if p.exists():
            return
        p.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        _warn_once(str(p), "Data directory cannot be reached: %s (%s)", p, exc)
        return
    _warn_once(str(p), "Data directory did not exist; auto-created: %s", p)


def _reset_warning_cache() -> None:
    """Test helper — clear the one-shot warning cache."""
    _warned_paths.clear()
