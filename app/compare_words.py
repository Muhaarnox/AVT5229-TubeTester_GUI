"""What a measurement of the Compare tab says of itself where several stand side
by side: its names, its section, its S, R and K."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

from app.plotting.legend import measurement_labels, tube_caption
from lm19.label_formats import NO_VALUE, figure_text, of_slopes


def srk_words(entry: Dict) -> Dict[str, str]:
    """S, R and K of a measurement as they are written: one that was not
    measured is a dash - no tube has a nought of them."""
    srk = (entry.get("data") or {}).get("srk") or {}
    return {name: of_slopes(figure_text(value if isinstance(value, (int, float)) and value else None, 2), srk)
            for name, value in ((name, srk.get(name)) for name in ("s", "r", "k"))}


def none_measured(srk: Dict[str, str]) -> bool:
    return set(srk.values()) == {NO_VALUE}


def section_text(entry: Dict) -> str:
    """The section a measurement names, as the An column shows it:
    ``scan.an`` of a scan, ``conditions.an`` of a Health record;
    empty where it names none."""
    data = entry.get("data", {})
    an = data.get("scan", {}).get("an")
    if an is None:
        an = data.get("conditions", {}).get("an")
    return str(an) if an else ""


def section_number(entry: Dict) -> Optional[int]:
    """The section a measurement names, as a number; None where it
    names none (or names it in words)."""
    text = section_text(entry)
    return int(text) if text.isdigit() else None


def legend_names(entries: Sequence[Dict]) -> List[str]:
    """What the measurements ``entries`` are called where they stand
    side by side — the legend of the plot, the list of the series
    they become on the main plots (``measurement_labels``). A tube
    the file does not name is called by its measurement."""
    return measurement_labels(
        [tube_caption(
            "" if entry.get("type_unknown")
            else str(entry.get("lamp_type", "")),
            str(entry.get("lamp_id", ""))) for entry in entries],
        [section_number(entry) for entry in entries],
        [str(entry.get("name") or "") for entry in entries])
