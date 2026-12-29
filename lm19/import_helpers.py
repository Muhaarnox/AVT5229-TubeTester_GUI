"""Pure helpers for measurement import — Qt-free, unit-testable."""


from __future__ import annotations

import datetime as dt
import re
from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
    UA_CLUSTER_THR,
    UG2_CLUSTER_THR,
    UG2_MODES,
)
from lm19.csv_import import (
    detect_separator, names_the_columns, skip_comment_lines, split_fields,
)
from lm19.label_formats import DAY_LENGTH
from lm19.measurements import (
    TIMESTAMP_OF_THE_FILE, TIMESTAMP_OF_THE_MEASUREMENT, is_ug2_track_mode)
from lm19.utracer_export import UTD_OUTPUT

# How a line of a description is said: ``t`` of the window that shows it.
Translator = Callable[..., str]

# When the program took an imported measurement in, a key of its record.
IMPORTED_AT_KEY = "imported_at"

# The type of a tube the file does not name and the user has not given: a
# word of the record and of its folder, the same in every language.
NAMELESS_TUBE = "external"

# ── module local constants ──
_COMMENT_MARKS = "#%"
# "# Date: <moment>", "% * Date / time: <moment>"
_DATE_LINE = re.compile(r"[\s*]*(?:date(?:\s*/\s*time)?|timestamp)\s*[:=]\s*(.+)", re.IGNORECASE)
_DATE_COLUMNS = frozenset({"date", "timestamp", "datetime", "date_time"})
_TIME_COLUMN = "time"
# Forms of a date beside the ISO one that can be read in one way only: a day
# and a month parted by slashes stand in either order.
_DATE_FORMS = tuple(f"{day}{clock}" for day in ("%d.%m.%Y", "%Y/%m/%d", "%Y.%m.%d")
                    for clock in (" %H:%M:%S", " %H:%M", ""))


@dataclass(frozen=True)
class Taken:
    """When a measurement was taken, and who says so."""

    timestamp: str              # ISO: the moment, or the day alone
    source: str = TIMESTAMP_OF_THE_MEASUREMENT      # one of TIMESTAMP_SOURCES


def moment_of(text: str) -> Optional[str]:
    """The ISO form of a moment — of a day alone where the text names no
    time — or ``None`` for a text that names none for certain."""
    text = text.strip().strip("\"'")
    try:
        read = dt.datetime.fromisoformat(text)
        day_alone = len(text) <= DAY_LENGTH
    except ValueError:
        for form in _DATE_FORMS:
            try:
                read = dt.datetime.strptime(text, form)
            except ValueError:
                continue
            day_alone = "%H" not in form
            break
        else:
            return None
    if day_alone:
        return read.date().isoformat()
    if read.tzinfo is not None:
        read = read.astimezone().replace(tzinfo=None)
    return read.isoformat(timespec="seconds")


def _the_one_moment(named: Sequence[Optional[str]]) -> Optional[str]:
    """The moment all of the texts name; ``None`` where they name several."""
    moments = {moment for moment in named if moment}
    return moments.pop() if len(moments) == 1 else None


def date_in_comments(text: str) -> Optional[str]:
    """The date the comments of a file name as that of its measurement."""
    found = []
    for line in text.splitlines():
        line = line.strip()
        if line[:1] and line[0] in _COMMENT_MARKS:
            named = _DATE_LINE.fullmatch(line.lstrip(_COMMENT_MARKS))
            if named:
                found.append(moment_of(named.group(1)))
    return _the_one_moment(found)


def date_in_columns(text: str) -> Optional[str]:
    """The date of the first row of a table that has a column of dates (and
    maybe one of times beside it)."""
    lines = skip_comment_lines(text.splitlines())[:2]
    if len(lines) < 2:
        return None
    separator = detect_separator(text)
    names = [re.sub(r"[\s/]+", "_", name.strip().lower())
             for name in split_fields(lines[0], separator)]
    first = split_fields(lines[1], separator)
    day = next((cell for name, cell in zip(names, first) if name in _DATE_COLUMNS), "")
    clock = next((cell for name, cell in zip(names, first) if name == _TIME_COLUMN), "")
    return moment_of(f"{day.strip()} {clock.strip()}".strip()) or moment_of(day)


def when_taken(path: str, named: Optional[str], of_a_file: bool = False) -> Taken:
    """When the measurement of a file was taken: as the file itself says
    (``named``) or, where it says nothing, by its date on the disk. The day
    it is imported is neither: an old file dated by it stood in a match for
    the lamp, in the place of its latest scan. ``of_a_file`` - the date named
    is that of the file the measurement came from before."""
    if named:
        return Taken(named, TIMESTAMP_OF_THE_FILE if of_a_file else TIMESTAMP_OF_THE_MEASUREMENT)
    written = dt.datetime.fromtimestamp(Path(path).stat().st_mtime)
    return Taken(written.isoformat(timespec="seconds"), TIMESTAMP_OF_THE_FILE)


def taken_line(taken: Taken, tr: Translator) -> str:
    """The line of the description that says when it was, and who says so."""
    return tr("import.Desc_taken" if taken.source == TIMESTAMP_OF_THE_MEASUREMENT
              else "import.Desc_taken_by_the_file", when=taken.timestamp)


@dataclass(frozen=True)
class OfTheScreen:
    """What a file says of the screen grid of its tube."""

    connection: Optional[str] = None    # the one it names or shows, of UG2_MODES
    voltage: bool = False               # it reads the voltage of the screen
    trace: bool = False                 # ... or has something else of one

    def connection_to_offer(self, is_triode: Optional[bool]) -> str:
        """The connection the dialog of an import opens with: the one of the
        file; else that of the tube, where its type is known (``is_triode``);
        else a triode's -- unless the file has a trace of a screen: a tube
        nobody knows, in a file without a word of a screen, went into the
        store as a pentode at a screen voltage of zero."""
        if self.connection is not None:
            return self.connection
        if is_triode is None:
            is_triode = not self.trace
        return TOPOLOGY_TRIODE if is_triode else TOPOLOGY_PENTODE


def of_the_screen(points: Sequence[Dict], named: Optional[str] = None,
                  guessed_v: float = 0.0) -> OfTheScreen:
    """What the readings of a file say of the screen: it stood at a voltage, or
    went along with the anode, or drew a current. ``named`` — the connection
    the file itself gives, where it does; ``guessed_v`` — the screen voltage
    its name seems to give."""
    # (the one rule of a screen voltage; its module is heavy to import)
    from lm19.plotting.grids import is_screen_voltage, reads_a_screen
    voltage = any(reads_a_screen(point) for point in points)
    shown = None
    if voltage:
        shown = (TOPOLOGY_TRIODE_CONNECTED if is_ug2_track_mode({}, list(points))
                 else TOPOLOGY_PENTODE)
    return OfTheScreen(named or shown, voltage, trace=is_screen_voltage(guessed_v)
                       or any(point.get("ig2") for point in points))


def grid_lacks_its_minus(points: Sequence[Dict]) -> bool:
    """Whether the voltages of the grid are written without their minus: none of
    them is below zero, and between points of one anode and one screen voltage
    the current falls as that number grows. (A grid that is driven above zero
    raises it.)"""
    at_one_point: Dict[Tuple[int, int], List[Tuple[float, float]]] = defaultdict(list)
    for point in points:
        ug1 = point.get("ug1", 0.0)
        if ug1 < 0.0:
            return False
        where = round(point["ua"] / UA_CLUSTER_THR), round((point.get("ug2") or 0.0) / UG2_CLUSTER_THR)
        at_one_point[where].append((ug1, point["ia"]))
    grown = [after[1] - before[1] for readings in at_one_point.values()
             for before, after in pairwise(sorted(readings)) if after[0] > before[0]]
    return sum(step < 0.0 for step in grown) > sum(step > 0.0 for step in grown)


def screen_on_the_anode(points: Sequence[Dict]) -> None:
    """Put into the points of a triode connection the screen voltage their
    file has no place for: that of the anode, which is what the connection
    is. Without one they read as those of a tube without a screen."""
    for point in points:
        point.setdefault("ug2", point["ua"])


def import_topology_payload(ug2_mode: str) -> Dict:
    """Build topology/scan dict fragment from a ug2_mode string."""
    # Validated against the registry, not a local copy of it: a mode added
    # to UG2_MODES would otherwise be silently rewritten to pentode here.
    mode = ug2_mode if ug2_mode in UG2_MODES else TOPOLOGY_PENTODE
    topology = TOPOLOGY_TRIODE if mode == TOPOLOGY_TRIODE else TOPOLOGY_PENTODE
    return {
        "topology": topology,
        "scan": {
            "ug2_mode": mode,
            "ug2_track_ua": mode == TOPOLOGY_TRIODE_CONNECTED,
        },
    }


def first_non_comment_csv_header(text: str) -> str:
    """Return the first non-comment, non-empty line from CSV text."""
    for ln in text.splitlines():
        s = ln.strip()
        if s and not s.startswith("#"):
            return s
    return ""


def csv_comment_lines(text: str, max_lines: int = 5) -> List[str]:
    """Extract leading comment lines (stripped of '#') from CSV text."""
    out: List[str] = []
    for ln in text.splitlines():
        s = ln.strip()
        if not s:
            continue
        if s.startswith("#"):
            out.append(s.lstrip("#").strip())
            if len(out) >= max_lines:
                break
        elif out:
            break
    return out


def _description(source: str, path: str, tr: Translator, *lines: str) -> str:
    """What an imported file is, a line each; an empty one is left out."""
    return "\n".join((tr("import.Desc_source", source=source),
                      tr("import.Desc_file", name=Path(path).name), *filter(None, lines)))


def build_utd_description(path: str, parsed: Dict, guessed_vs: float, tr: Translator) -> str:
    """Build a human-readable description for an imported uTracer file."""
    kind = "utd.Output_curves" if parsed.get("format") == UTD_OUTPUT else "utd.Transfer_curves"
    return _description(
        "uTracer (.utd)", path, tr, tr(kind),
        tr("import.Desc_with_is" if parsed.get("has_is") else "import.Desc_without_is"),
        tr("import.Desc_matrix", rows=len(parsed.get("x_values", [])),
           columns=len(parsed.get("step_values", []))),
        tr("import.Desc_vs_guessed", vs=f"{guessed_vs:g}") if guessed_vs > 0 else "")


def build_csv_description(path: str, text: str, tr: Translator) -> str:
    """Build a human-readable description for an imported CSV file."""
    header = first_non_comment_csv_header(text)
    if not names_the_columns(split_fields(header, detect_separator(text))):
        header = ""     # a row of readings: the file came without one
    comments = csv_comment_lines(text)
    return _description(
        "CSV/TSV", path, tr, tr("import.Desc_header", header=header) if header else "",
        "\n".join((tr("import.Desc_comments"), *(f"- {c}" for c in comments))) if comments else "")


def build_etracer_description(path: str, parsed: Dict, tr: Translator) -> str:
    """Build a human-readable description for an imported eTracer file."""
    curves = parsed.get("curves", [])
    etd = parsed.get("etd_file", "")
    negv = parsed.get("negv_setting")
    if parsed.get("hv2_link"):
        screen = "import.Desc_hv2_linked"
    else:
        screen = "import.Desc_hv2_on" if parsed.get("hv2_on") else "import.Desc_hv2_off"
    return _description(
        "eTracer CSV", path, tr,
        tr("import.Desc_version", version=parsed["version"]) if parsed.get("version") else "",
        tr("import.Desc_curves", curves=len(curves),
           points=sum(len(curve.get("hv1_v", [])) for curve in curves)),
        tr(screen),
        tr("import.Desc_etd", name=Path(etd).name) if etd else "",
        tr("import.Desc_negv", start=negv[0], stop=negv[1], step=negv[2]) if negv else "")


def build_ctd_description(path: str, parsed: Dict, tr: Translator) -> str:
    """Build a human-readable description for an imported CurveTraceData file."""
    sample = str(parsed.get("sample_name", "")).strip()
    return _description(
        "CurveTraceData (.dat)", path, tr,
        tr("import.Desc_points", points=len(parsed.get("points", []))),
        tr("import.Desc_sample", sample=sample) if sample else "",
        tr("import.Desc_amps"))
