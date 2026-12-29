"""What the files of the exports are called, and the measurements in them: by
the tube, the lamp and the section."""
from __future__ import annotations

from collections import Counter
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from app.plotting.legend import measurement_labels
from lm19.config import LampConfig
from lm19.measurements import get_section, section_of_two

# How the files of a measurement without a type of a tube are called.
UNNAMED_TUBE = "unknown"


def safe_stem(*parts: object) -> str:
    """A file name stem of what is exported: the type of the tube, its id
    (a number, in a file made elsewhere), the name of the measurement. Each
    is said once: what was imported has the name of its file for both, and
    that mostly begins with the type."""
    said: List[str] = []
    for part in (str(part) for part in parts if part not in (None, "")):
        if part in said:
            continue
        if said and part.startswith(f"{said[-1]}_"):
            said.pop()
        said.append(part)
    name = "".join(c if c.isalnum() or c in "_-." else "_" for c in "_".join(said))
    return name.strip("_") or "export"


def section_part(section: Optional[int]) -> str:
    """How the name of a file says which section of a double tube is in it."""
    return "" if section is None else f"section{section}"


def section_in_a_name(entry: Dict, lamp: Optional[LampConfig]) -> str:
    """The same of a measurement; empty for a tube with one section."""
    return section_part(section_of_two(entry, getattr(lamp, "anodes", 1)))


def measurement_stems(entries: Sequence[Dict],
                      lamp_of: Callable[[Dict], Optional[LampConfig]]) -> List[str]:
    """What the files of several measurements are called, one each: by the
    tube, the ID of the lamp and the section of a double tube; those that
    read alike — by the name of the measurement too, and then by the time it
    was taken. A bare number after the second of two told nobody which one it
    was, and at the end of a .utd name it is read as the screen voltage."""
    parts = [[str(entry.get("lamp_type") or UNNAMED_TUBE), str(entry.get("lamp_id") or ""),
              section_in_a_name(entry, lamp_of(entry))] for entry in entries]

    def stems() -> List[str]:
        return [safe_stem(*of_one) for of_one in parts]

    for more in ("name", "timestamp"):
        # (one name in two cases is one file)
        met = Counter(stem.lower() for stem in stems())
        for entry, of_one, stem in zip(entries, parts, stems()):
            if met[stem.lower()] > 1:
                of_one.append(str(entry.get(more) or ""))
    return stems()


def utd_stems(entries: Sequence[Dict],
              lamp_of: Callable[[Dict], Optional[LampConfig]]) -> List[str]:
    """The same for .utd files, to which their screen voltage is added. One
    measurement alone keeps the plain name of the format, its tube — and the
    section of a double tube: the file has no place of its own to say it."""
    if len(entries) != 1:
        return measurement_stems(entries, lamp_of)
    entry, = entries
    return [safe_stem(str(entry.get("lamp_type") or UNNAMED_TUBE), section_in_a_name(entry, lamp_of(entry)))]


def named_apart(entries: List[Dict], *, a_file_each: bool = False) -> List[Dict]:
    """The measurements of one LAMP under names that differ: a name is free
    text, and the rows of two sections of one lamp, both "scan", could not
    be told apart in the file. Those of one name are told by their section,
    then by their turn; the entries themselves are not changed. Two lamps
    keep the name they share: the file gives the type and the ID beside it,
    and a "(2)" read as a second run of the first. So do two sections, where
    each goes into a file of its own (``a_file_each``) that says its own."""
    names = [str(entry.get("name") or f"#{number}")
             for number, entry in enumerate(entries, start=1)]
    of_lamps: Dict[Tuple[str, str, Optional[int]], List[int]] = {}
    for index, entry in enumerate(entries):
        lamp = (str(entry.get("lamp_type", "")), str(entry.get("lamp_id", "")),
                entry.get("section") if a_file_each else None)
        of_lamps.setdefault(lamp, []).append(index)
    for at in of_lamps.values():
        told = measurement_labels([names[index] for index in at],
                                  [get_section(entries[index]) for index in at],
                                  [""] * len(at))
        for index, name in zip(at, told):
            names[index] = name
    return [dict(entry, name=name) for entry, name in zip(entries, names)]
