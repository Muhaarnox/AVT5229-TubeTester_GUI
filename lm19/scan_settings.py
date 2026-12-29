"""The file of scan settings: what its values have to be.

The file is applied to the controls of the window value by value. A
value of the wrong kind — a text where a voltage belongs, a list where
a section does — stops that in the middle: the controls before it have
taken the file, the ones after it have not, and nothing says so. The
file is therefore judged as a whole before the first control is
touched: :func:`settings_problems` names every value that cannot be
applied.

``SETTINGS_SHAPE`` is the one list of what the file holds: the window
writes the file by it (:func:`file_of`), reads it by it
(:func:`values_of`) and says by it what a file has under another name
(:func:`unknown_settings`) or does not have (:func:`absent_from`). A
value is called by where it stands, ``("scan", "ua", "start")``; the
user is told its name, ``scan.ua.start``.

No Qt dependency — pure logic.
"""

from __future__ import annotations

import math
from typing import Collection, Dict, Iterator, List, Mapping, Tuple, Union

# ── module local constants ──
# kinds of a value
_NUMBER = "number"
_FLAG = "flag"
_TEXT = "text"
_LEVEL = "level"        # a number, or the text of one
# what stands for the file itself in the list of problems
ROOT_NAME = "(file)"

_Shape = Dict[str, Union[str, "_Shape"]]
# where a value or a section stands in the file: the keys that lead to it
Place = Tuple[str, ...]

_RANGE: _Shape = {"start": _NUMBER, "stop": _NUMBER, "step": _NUMBER}
# The values a scan is set by, by section. A key not named here is
# not applied and not judged; a section is an object of the file.
SETTINGS_SHAPE: _Shape = {
    "lamp_type": _TEXT,
    "scan": {
        "ua": _RANGE,
        "ug1": _RANGE,
        "ug2": _RANGE,
        "uh": _NUMBER,
        "ih": _NUMBER,
        "pa_over_pct": _NUMBER,
        "pig2_over_pct": _NUMBER,
        "ia_samples": _NUMBER,
        "refine": _FLAG,
        "ug2_scan_mode": _TEXT,
        "ug2_offset": _NUMBER,
    },
    "srk": {
        "zone": {"ua_min": _NUMBER, "ua_max": _NUMBER,
                 "ug1_min": _NUMBER, "ug1_max": _NUMBER, "ug2": _NUMBER},
        "repeats": _NUMBER,
        "measure_separately": _FLAG,
        "sweep": _FLAG,
    },
    "preheat": {
        "enabled": _FLAG,
        "warmup_s": _NUMBER,
    },
    "plot": {
        "ia_max": _NUMBER,
        "ug2_mode": _TEXT,
        "ug2_calc": _LEVEL,
    },
}
# What a value was called in older files.
_OLD_NAMES: Dict[Place, Place] = {("plot", "ug2_slice"): ("plot", "ug2_calc")}
# What older files hold and the window has another place for: how the plots
# are drawn is no setting of a scan.
_KEPT_ELSEWHERE = (("plot", "line_width"),)
_REMARK = "_"           # a key that begins with it is no setting


def _is_kind(value: object, kind: str) -> bool:
    if kind == _FLAG:
        return isinstance(value, bool)
    if kind == _TEXT or (kind == _LEVEL and isinstance(value, str)):
        return isinstance(value, str)
    # a flag is no number, and neither is "not a number"
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def _problems_of(section: object, shape: _Shape, name: str) -> List[str]:
    if not isinstance(section, dict):
        return [name or ROOT_NAME]
    problems: List[str] = []
    for key, kind in shape.items():
        if key not in section:
            continue
        dotted = f"{name}.{key}" if name else key
        if isinstance(kind, dict):
            problems += _problems_of(section[key], kind, dotted)
        elif not _is_kind(section[key], kind):
            problems.append(dotted)
    return problems


def settings_problems(data: object) -> List[str]:
    """Dotted names of the values of a scan settings file that cannot
    be applied, in the order of the file's sections: a section that is
    not an object, a number that is not a finite number, a flag that is
    not true / false, a name that is not text. A file that is not an
    object at all is named ``ROOT_NAME``. Empty — the file can be
    applied as a whole. A key that is absent is no problem: the control
    keeps its value."""
    return _problems_of(data, SETTINGS_SHAPE, "")


def _places(shape: _Shape, section: Place = ()) -> Iterator[Place]:
    for key, kind in shape.items():
        if isinstance(kind, dict):
            yield from _places(kind, section + (key,))
        else:
            yield section + (key,)


def values_of(data: Dict) -> Dict[Place, object]:
    """The values of a file that has no problems, by their places."""
    given: Dict[Place, object] = {}
    for place in (*_places(SETTINGS_SHAPE), *_OLD_NAMES):
        section = data
        for key in place[:-1]:
            section = section.get(key, {})
        if place[-1] in section:
            given[place] = section[place[-1]]
    for old, place in _OLD_NAMES.items():
        if old in given:
            given.setdefault(place, given.pop(old))
    return given


def file_of(values: Mapping[Place, object]) -> Dict:
    """The file that holds these values: all of the shape, ``KeyError`` for
    one that is not among them."""
    data: Dict = {}
    for place in _places(SETTINGS_SHAPE):
        section = data
        for key in place[:-1]:
            section = section.setdefault(key, {})
        section[place[-1]] = values[place]
    return data


def unknown_settings(data: Dict) -> List[str]:
    """Names of what a file has and nobody takes: a slip in a name leaves its
    value out, and so does a value of a newer version."""
    def unknown(section: Dict, shape: _Shape, name: Place) -> Iterator[Place]:
        for key, value in section.items():
            place, kind = name + (key,), shape.get(key)
            if kind is None:
                yield place
            elif isinstance(kind, dict) and isinstance(value, dict):
                yield from unknown(value, kind, place)

    return [".".join(place) for place in unknown(data, SETTINGS_SHAPE, ())
            if not place[-1].startswith(_REMARK)
            and place not in _OLD_NAMES and place not in _KEPT_ELSEWHERE]


def absent_from(values: Collection[Place], shape: _Shape = SETTINGS_SHAPE,
                name: Place = ()) -> List[Place]:
    """Where a file with these values has nothing; a section it has nothing
    of is named as one."""
    absent: List[Place] = []
    for key, kind in shape.items():
        place = name + (key,)
        if not isinstance(kind, dict):
            absent += [] if place in values else [place]
            continue
        inside = absent_from(values, kind, place)
        whole = inside == [place + (part,) for part in kind]
        absent += [place] if whole else inside
    return absent
