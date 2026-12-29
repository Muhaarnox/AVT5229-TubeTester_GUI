"""Tubes to be matched, and everything a match of them is told by.

A power pentode by its formula -- written here, apart from the program --
scanned on whatever lattice of voltages a test asks for, and the records of a
Health test of it. The two tabs with such measurements in them, and what their
tables, summaries, files and certificates say after a match: read off the
buttons a user presses, not off the functions behind them.
"""
from __future__ import annotations

import csv
import html
import math
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pytest

from i18n_setup import t
from lm19.constants import TOPOLOGY_PENTODE
from lm19.health_refs import REFERENCE_KIND_DATASHEET
from lm19.measurements import measurement_folder

if TYPE_CHECKING:
    from PySide6.QtWidgets import QPushButton, QWidget

    from app.compare_tab import CompareTab
    from app.health_tab import HealthTab

# The operating point of the tube of the formula, V, and what it draws there.
UA_V, UG1_V, UG2_V = 250.0, -7.3, 250.0
IA_MA, S_MA_V, R_KOHM = 48.0, 11.3, 38.0
ANODES = tuple(range(50, 301, 25))
WHOLE_VOLTS = tuple(range(-11, 0))


def anode_current(ua: float, ug1: float, ug2: float = UG2_V, strength: float = 1.0) -> float:
    """What an EL84 draws, mA: the pentode formula of Koren with the figures
    published for it -- 51 mA at the point of its sheet."""
    mu, ex, kg1, kp, kvb = 21.29, 1.24, 401.7, 111.04, 17.9
    drive = ug2 / kp * math.log1p(math.exp(kp * (1.0 / mu + ug1 / ug2)))
    return strength * 1000.0 * 2.0 * drive ** ex / kg1 * math.atan(ua / kvb)


def scan(ug1s: Iterable[float] = WHOLE_VOLTS, uas: Iterable[float] = ANODES, *,
         ug2: Optional[float] = UG2_V, strength: float = 1.0) -> List[Dict]:
    """A family of curves; ``ug2=None`` -- the screen on the anode."""
    return [{"ua": float(ua), "ug1": float(ug1),
             "ug2": float(ua if ug2 is None else ug2),
             "ia": anode_current(ua, ug1, ua if ug2 is None else ug2, strength), "ig2": 5.0}
            for ug1 in ug1s for ua in uas]


def shifted(by: float, ug1s: Iterable[float] = WHOLE_VOLTS) -> Tuple[float, ...]:
    """A lattice of grid voltages set ``by`` volts more negative."""
    return tuple(ug1 - by for ug1 in ug1s)


def measurement(lamp: str, points: Sequence[Dict], *, day: int = 1, tube: str = "EL84",
                mode: str = TOPOLOGY_PENTODE, an: Optional[int] = None,
                srk: Optional[Dict] = None) -> Dict:
    """A row of the Compare table: a stored measurement of a lamp."""
    run = {"ug2_mode": mode}
    if an is not None:
        run["an"] = an
    points = list(points)
    return {"lamp_type": tube, "lamp_id": lamp, "timestamp": f"2026-05-{day:02d}T10:00:00",
            "name": f"{lamp} of {day}", "points": points,
            "data": {"scan": run, "points": points, "srk": srk or {}}}


def of_the_store(rows: List[Dict]) -> List[Dict]:
    """... as they are read from it: each with its file."""
    for row in rows:
        row["path"] = str(measurement_folder() / row["lamp_type"] / f"{row['lamp_id']}.json")
    return rows


def srk_alone(lamp: str, *, day: int) -> Dict:
    """S, R and K saved by their button: a measurement without a curve."""
    return measurement(lamp, [], day=day, srk={"s": S_MA_V, "r": R_KOHM, "k": 430.0})


def health_record(lamp: str, ia: float = IA_MA, s: Optional[float] = S_MA_V,
                  r: Optional[float] = R_KOHM, *, day: int = 1, index: float = 90.0,
                  servo: Optional[float] = None, ia_plan: Optional[float] = None,
                  mode: str = TOPOLOGY_PENTODE, **health: Any) -> Dict:
    """A stored Health test. ``servo`` -- the current the bias servo brought
    the tube to, ``ia_plan`` the one it draws at the bias of the plan."""
    raw: Dict[str, Any] = {"ia_op": ia}
    said: Dict[str, Any] = {
        "raw": raw, "index": index, "reference_mode": REFERENCE_KIND_DATASHEET,
        "reference_kind": REFERENCE_KIND_DATASHEET, "reference_label": "Datasheet"}
    if servo is not None:
        raw["ia_plan_ma"] = ia_plan
        said.update(bias_servo={"ref_ia": servo, "ug1": UG1_V + 0.4},
                    metrics={"bias_shift_v": 0.4})
    said.update(health)
    return {"lamp_id": lamp, "tube_type": "EL84", "timestamp": f"2026-05-{day:02d}T10:00:00",
            "conditions": {"ua": UA_V, "ug1": UG1_V, "ug2": UG2_V, "an": 1, "ug2_mode": mode,
                           "bias_servo": servo is not None},
            "srk": {"s": s, "r": r}, "health": said}


# ── the two tabs with these measurements in them ──

def compare_tab(entries: Sequence[Dict], **given: Any) -> "CompareTab":
    from app.compare_tab import CompareTab

    tab = CompareTab(**given)
    tab.rows.entries = list(entries)
    tab.rows.render()
    return tab


def health_tab(entries: List[Dict], monkeypatch: pytest.MonkeyPatch, **settings: Any) -> "HealthTab":
    """``entries`` is the disk: what a test takes out of the list or puts into
    it is there when the history is read again."""
    import app.health_history_table as module
    from tests._health_rig import health_config, make_health_tab

    monkeypatch.setattr(module, "list_health_entries", lambda _tube: sorted(
        entries, key=lambda entry: entry["timestamp"], reverse=True))
    tab = make_health_tab(health_config(**settings))
    tab.tube_combo.addItem("EL84")
    tab.tube_combo.setCurrentText("EL84")
    tab.history.reload()
    return tab


def button_of(tab: "QWidget", key: str) -> "QPushButton":
    """The one button of the tab that says this."""
    from PySide6.QtWidgets import QPushButton

    (button,) = [button for button in tab.findChildren(QPushButton) if button.text() == t(key)]
    return button


def press(tab: "QWidget", key: str) -> None:
    button_of(tab, key).click()


def match_all(tab: Any) -> None:
    """Press the button that matches everything there is."""
    if hasattr(tab, "match_panel"):
        tab.match_panel.calc_all_btn.click()
    else:
        tab.matching.run()


def groups(tab: Any) -> List[List[str]]:
    """The lamps of every group shown, each group in the order of the names."""
    result = tab.matching.result
    if hasattr(tab, "match_panel"):
        return [sorted(record.lamp_id for record in group.records) for group in result.groups]
    return [sorted(tab.matching.entries[record.entry["_index"]]["lamp_id"]
                   for record in group.records) for group in result.groups]


def summary(tab: Any) -> str:
    """Everything the summary of a match says, as it is read."""
    if hasattr(tab, "match_panel"):
        panel = tab.match_panel
        lines = [panel.info_label.text(), panel.summary_info.text(), *panel.group_lines()]
        return _read("\n".join(lines))
    return tab.matching.summary_text.toPlainText()


def _read(marked_up: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", " ", marked_up))


def said_of(lamp: str, text: str) -> str:
    """The line of a text that says why a lamp was left over."""
    lines = [line for line in text.splitlines()
             if re.match(rf"\W*(?:[^:]*, )?{re.escape(lamp)}(?:, [^:]*)?: ", line)]
    assert len(lines) == 1, f"{lamp}: {lines} in\n{text}"
    return lines[0].split(": ", 1)[1]


# ── the files ──

def saved_rows(tab: Any, folder: Path, monkeypatch: pytest.MonkeyPatch) -> List[Dict[str, str]]:
    """The file of the groups, saved by its button: a dict per row."""
    path = folder / "groups.csv"
    monkeypatch.setattr("PySide6.QtWidgets.QFileDialog.getSaveFileName",
                        staticmethod(lambda *_a, **_k: (str(path), "")))
    said: List[str] = []
    monkeypatch.setattr("PySide6.QtWidgets.QMessageBox.information",
                        staticmethod(lambda _parent, _title, text, *_a: said.append(text)))
    button = tab.match_panel.export_btn if hasattr(tab, "match_panel") else tab.matching.export_btn
    button.click()
    # (a file that opens by itself in a table processor of any system)
    with open(path, newline="", encoding="utf-8-sig") as file:
        head, *rows = csv.reader(file, delimiter=";")
    assert {len(row) for row in rows} <= {len(head)}
    assert len(said) == 1 and str(path) in said[0], "that it was saved, and where, is to be told"
    return [dict(zip(head, row)) for row in rows]


def certificate(tab: Any, monkeypatch: pytest.MonkeyPatch, *, number: int = 0) -> str:
    """The text of the certificate of a group, issued by its button."""
    import app.export_manager as export_manager
    import app.match_certificate as match_certificate
    import app.report_options_dialog as options
    from app.report_sections import CERT_SECTION_IDS

    written: Dict[str, Any] = {}
    monkeypatch.setattr(options, "ask_report_options", lambda *_a, **_k: options.ReportOptions(
        sections=set(CERT_SECTION_IDS) - {"cert_plot"}, language="en"))
    monkeypatch.setattr("PySide6.QtWidgets.QFileDialog.getSaveFileName",
                        staticmethod(lambda *_a, **_k: ("certificate.pdf", "")))
    monkeypatch.setattr("PySide6.QtWidgets.QInputDialog.getItem", staticmethod(
        lambda _parent, _title, _label, items, *_a: (items[number], True)))
    monkeypatch.setattr("PySide6.QtWidgets.QMessageBox.information",
                        staticmethod(lambda *_a, **_k: None))
    for kind in ("warning", "critical"):
        monkeypatch.setattr(f"PySide6.QtWidgets.QMessageBox.{kind}", staticmethod(
            lambda _parent, _title, text, *_a: pytest.fail(f"no certificate: {text}")))
    monkeypatch.setattr(export_manager, "render_group_overlay_pixmap", lambda *_a, **_k: None)
    monkeypatch.setattr(match_certificate, "generate_certificate_pdf",
                        lambda *_a, **more: written.update(more))
    button = (tab.match_panel.certificate_btn if hasattr(tab, "match_panel")
              else tab.matching.certificate_btn)
    button.click()
    assert written, "no certificate was issued"
    return _read("\n".join(written["fragments"]))


@pytest.fixture
def told(monkeypatch: pytest.MonkeyPatch) -> List[str]:
    """What the message boxes said, instead of the boxes."""
    said: List[str] = []
    for kind in ("information", "warning", "critical"):
        monkeypatch.setattr(f"PySide6.QtWidgets.QMessageBox.{kind}", staticmethod(
            lambda _parent, _title, text="", *_a, **_k: said.append(text)))
    return said
