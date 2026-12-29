"""Points of a measurement at screens where the tube gave nothing, taken out of it
at the word of the user - and out of its file."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence

from PySide6.QtWidgets import QMessageBox, QWidget

from i18n_setup import t
from lm19.io_utils import write_json
from lm19.measurements import get_ug2_mode
from lm19.quality import DeadDataReport, clean_dead_points, detect_dead_data

log = logging.getLogger(__name__)


@dataclass
class Cleaned:
    """What came of it, over several measurements."""
    found: int = 0
    removed: int = 0
    remaining: int = 0          # ... of all of them, cleaned or not
    # those whose points are gone from the table alone: an entry of a file from
    # elsewhere, a failed write. On the next reload they are back
    unsaved: List[str] = field(default_factory=list)


def _name_of(entry: Dict, unnamed: str = "?") -> str:
    return str(entry.get("name", entry.get("lamp_id", unnamed)))


def _question(entry: Dict, report: DeadDataReport) -> str:
    """What of the measurement is dead, and whether it may go."""
    lines = [f"{_name_of(entry, '')}:"]
    if report.dead_ug2_levels:
        lines.append(t("dead_data.Dead_levels", levels=", ".join(f"{v:.0f} V" for v in report.dead_ug2_levels)))
    if report.partial_ug2_levels:
        lines.append(t("dead_data.Partial_levels", levels=", ".join(
            f"Ug2={ug2:.0f} V (Ug1>={ug1:.1f} V)" for ug2, ug1 in report.partial_ug2_levels)))
    counts = dict(dead=str(report.dead_points), total=str(report.total_points))
    lines.append(t("dead_data.Summary", pct=f"{report.dead_pct:.0f}", **counts))
    return "\n".join(lines) + "\n\n" + t("dead_data.Clean_confirm", **counts)


def persist_cleaned_entry(entry: Dict, cleaned: List[Dict]) -> bool:
    """Write cleaned points back to the entry + its source JSON file.

    Returns True when the on-disk file was overwritten (missing path /
    failed write returns False).
    """
    entry["points"] = cleaned
    data = entry.get("data")
    if isinstance(data, dict):
        data["points"] = cleaned
    if not entry.get("path"):
        # External entries carry no source file — the cleanup is
        # in-memory only; the caller surfaces this.
        log.warning("Cleaned entry %r has no source path — not persisted", _name_of(entry))
        return False
    try:
        path = Path(entry["path"])
        if not (path.exists() and isinstance(data, dict)):
            log.warning("Cleaned entry %r not persisted: %s %s", _name_of(entry), path,
                        "holds no record of it" if path.exists() else "is gone")
            return False
        write_json(path, data)
        return True
    except (OSError, TypeError, ValueError) as exc:
        # Narrow: programming errors must propagate, disk/data errors
        # are reported to the caller.
        log.warning("Failed to overwrite %s: %s", entry["path"], exc)
    return False


def clean_entry(parent: QWidget, entry: Dict, ia_dead_thr: float, total: Cleaned) -> None:
    """Detect dead points of one entry and, asked of them, take them out;
    counted in *total*."""
    points = entry.get("points", [])
    if not points:
        return
    report = detect_dead_data(points, ia_thr=ia_dead_thr, topology=get_ug2_mode(entry))
    if report.has_dead_data:
        total.found += report.dead_points
        yes, no = QMessageBox.StandardButton.Yes, QMessageBox.StandardButton.No
        if QMessageBox.question(parent, t('dead_data.Title'), _question(entry, report), yes | no, no) == yes:
            cleaned = clean_dead_points(points, report=report)
            total.removed += len(points) - len(cleaned)
            if not persist_cleaned_entry(entry, cleaned) and len(cleaned) < len(points):
                total.unsaved.append(_name_of(entry))
            points = cleaned
    total.remaining += len(points)


def clean_entries(parent: QWidget, entries: Sequence[Dict], ia_dead_thr: float) -> Cleaned:
    total = Cleaned()
    for entry in entries:
        clean_entry(parent, entry, ia_dead_thr, total)
    return total


def tell_what_was_cleaned(parent: QWidget, total: Cleaned) -> None:
    title = t('dead_data.Clean_btn')
    if total.removed:
        told = t('dead_data.Clean_done', removed=str(total.removed), remaining=str(total.remaining))
        if total.unsaved:
            told += "\n" + t('dead_data.Clean_not_persisted', names=", ".join(total.unsaved))
        QMessageBox.information(parent, title, told)
    elif not total.found:
        # (of those the user has kept there is nothing to say)
        QMessageBox.information(parent, title, t('dead_data.No_dead_data'))
