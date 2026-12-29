"""What was measured by hand goes into files: the points of the Manual tab and
the S/R/K of the last measurement of its own.

Each goes under the lamp it was made on. The panel may show another one by now,
and only the user knows whether it has been put right since: that is asked.
"""
from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING, Callable, Dict, List, NamedTuple, Optional, Set, Tuple

from PySide6.QtWidgets import QMessageBox, QWidget

from app.lamp_panel import lamp_by_now
from app.srk_widget import run_connection
from i18n_setup import t
from lm19.analysis import srk_of_a_record
from lm19.config import LampConfig, find_lamp
from lm19.constants import (
    TOPOLOGY_PENTODE, TOPOLOGY_TRIODE, TOPOLOGY_TRIODE_CONNECTED,
)
from lm19.label_formats import PARTS_SEPARATOR, warned
from lm19.measurements import connection_shown_by

if TYPE_CHECKING:
    from app.manual_tab import ManualTab
    from app.plot_records import RecordsOfThePlots
    from app.srk_widget import Lamp, SrkController

# ── module local constants ──
# What a measurement saved by hand is called when nobody named it.
_UNNAMED = "manual"


class _Part(NamedTuple):
    """Of what was measured by hand, that which was measured together."""

    measured_on: Set[Lamp]
    called: List[str]               # what it is, in the words of a question
    points: List[Dict]
    with_srk: bool


class SavedByHand:
    """Saves what was measured by hand, a record for each lamp, connection
    and anode."""

    def __init__(self, window: QWidget, manual: "ManualTab", srk: "SrkController",
                 records: "RecordsOfThePlots", *, lamps: Callable[[], List[LampConfig]],
                 lamp_on_the_panel: Callable[[], Lamp], labels_of: Callable[[str], Dict],
                 save: Callable[[Dict, List[Dict]], bool], may_be_filed: Callable[[], bool]) -> None:
        """``labels_of`` — what the controls said of a tube while it stood
        there; ``save`` — writes a record with its points; whether there is a
        file of it; ``may_be_filed`` — whether the lamp on the panel has an ID, or
        goes without one by the word of the user."""
        self._window = window
        self._manual = manual
        self._srk = srk
        self._records = records
        self._lamps = lamps
        self._lamp_on_the_panel = lamp_on_the_panel
        self._labels_of = labels_of
        self._save = save
        self._may_be_filed = may_be_filed

    def save_what_is_chosen(self) -> None:
        """The button beside the S/R/K: with the points of the Manual tab
        where that says so."""
        include = self._manual.include_points_cb.isChecked()
        self.save(list(self._manual.manual_points) if include else [])

    def save(self, points: List[Dict]) -> None:
        """The S/R/K that stand and the *points* of the Manual tab. Each goes
        under the lamp, type and ID, it was made on - made while another one
        stood on the panel, under the one the user names."""
        now = self._lamp_on_the_panel()
        parts = self._parts(points, now)
        if not parts:
            QMessageBox.information(self._window, t('msg.Save'), t('msg.Nothing_measured_by_hand'))
            return

        records: Dict[Lamp, Tuple[List[Dict], bool]] = {}
        for part in parts:
            lamp = (now if part.measured_on == {now} else self._ask_under_which_lamp(
                part.measured_on, now, ", ".join(part.called)))
            if lamp == now and not self._may_be_filed():
                return
            if lamp is not None:
                kept_points, has_srk = records.get(lamp, ([], False))
                records[lamp] = kept_points or part.points, has_srk or part.with_srk
        told = []
        for lamp, (own_points, with_srk) in records.items():
            for kept_points, has_srk in self._each_in_its_connection(
                    lamp[0], own_points, with_srk):
                kept = self._save(self._record(lamp, kept_points, has_srk), kept_points)
                saved = (warned(t('msg.Not_saved')) if not kept
                         else t('msg.Saved_points', count=len(kept_points)) if kept_points
                         else t('msg.Saved_srk'))
                told.append(saved if lamp == now else f"{PARTS_SEPARATOR.join(lamp)}: {saved}")
        if told:
            QMessageBox.information(self._window, t('msg.Save'), "\n".join(told))

    def _parts(self, points: List[Dict], now: Lamp) -> List[_Part]:
        """What there is to save: the points and the S/R/K, in one where they
        are of one lamp."""
        srk_of = self._lamp_of_the_srk()
        points_of = {lamp_by_now(lamp, now) for lamp in self._manual.lamps_of_points() or {now}} if points else set()
        together = srk_of is not None and points_of == {srk_of}
        parts = []
        if points:
            parts.append(_Part(points_of, [
                *(["S/R/K"] if together else []),
                t('msg.Points_of_the_tab', tab=t('tab.Manual'), count=len(points)),
            ], points, together))
        if srk_of is not None and not together:
            parts.append(_Part({srk_of}, ["S/R/K"], [], True))
        return parts

    def _lamp_of_the_srk(self) -> Optional[Lamp]:
        """The lamp, type and ID, the S/R/K of the last measurement of its own
        was made on; None - no figure stands, or it is in the record of a scan
        of another lamp than the one on the panel: nothing is left to keep."""
        results = self._srk.srk_results
        if not any(r.get("s") is not None for r in results):
            return None
        now = self._lamp_on_the_panel()
        measured_on = self._records.srk_measured_on
        lamp = lamp_by_now((measured_on.tube, measured_on.lamp_id), now) if measured_on else now
        recorded = results is self._records.srk_of_the_scan
        return None if recorded and lamp != now else lamp

    def _ask_under_which_lamp(self, measured: Set[Lamp], now: Lamp, what: str) -> Optional[Lamp]:
        """*What* was measured while another lamp than the one *now* on the
        panel stood there: it is of that one, or the panel has been put right
        since. Only the user knows. None - it is not to be saved."""
        def named(lamp: Lamp) -> str:
            return PARTS_SEPARATOR.join(lamp)

        box = QMessageBox(self._window)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle(t('msg.Save'))
        box.setText(t('msg.Measured_on_another_tube', what=what, tube=named(now),
                      measured=", ".join(named(lamp) for lamp in sorted(measured))))
        # (what was measured on several lamps is of no one of them)
        offered = [*(measured if len(measured) == 1 else ()), now]
        buttons = {lamp: box.addButton(named(lamp), QMessageBox.ButtonRole.AcceptRole)
                   for lamp in offered}
        leave_out = box.addButton(t('msg.Do_not_save'), QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(buttons[offered[0]])
        box.setEscapeButton(leave_out)
        box.exec()
        return next((lamp for lamp, button in buttons.items()
                     if box.clickedButton() is button), None)

    # ── a record is of one connection, on one anode ──

    def _connection_of(self, tube: str, points: List[Dict], with_srk: bool) -> str:
        """The connection of what was measured by hand on *tube* - a triode
        has one. S/R/K have that of their measurement. Points show theirs
        where the anode was moved between them; else it is that of the
        controls as they stood for their tube."""
        lamp = find_lamp(self._lamps(), tube)
        if lamp is not None and lamp.is_triode:
            return TOPOLOGY_TRIODE
        if with_srk and self._srk.mode_of_run not in (None, TOPOLOGY_TRIODE):
            return self._srk.mode_of_run
        stood = self._labels_of(tube)["_zone"]
        return connection_shown_by(points) or run_connection(False, stood["ug2_track_ua"])

    def _each_in_its_connection(self, tube: str, points: List[Dict],
                                with_srk: bool) -> List[Tuple[List[Dict], bool]]:
        """A record has one connection, and what is read in it - the mode of
        the curves, the card values the S/R/K stand next to - is of that one:
        S/R/K measured in another than the points are a record of their own.
        And it is of one anode of the tester: on the other stands another tube
        of a double one."""
        on_anode: Dict[int, List[Dict]] = {}
        for point in points:
            on_anode.setdefault(self._manual.anode_of(point), []).append(point)
        srk_goes_with = None
        if with_srk and points and (self._connection_of(tube, points, False)
                                    == self._connection_of(tube, [], True)):
            # (one that is not known is no other anode)
            srk_on = self._anode_of_the_srk()
            srk_goes_with = next((anode for anode in on_anode if not srk_on or anode in (srk_on, 0)), None)
        parts = [(own, anode == srk_goes_with) for anode, own in sorted(on_anode.items())]
        if with_srk and not any(has_srk for _own, has_srk in parts):
            parts.append(([], True))
        return parts or [([], with_srk)]

    def _anode_of_the_srk(self) -> int:
        """The anode of the tester the last S/R/K of its own was measured on;
        0 - it is not known."""
        measured_on = self._records.srk_measured_on
        return measured_on.an if measured_on is not None else 0

    # ── the record ──

    def _name_of(self, measured_on: Lamp) -> str:
        """What the user called a lamp: the name on the panel while it is the
        lamp there, else the one its S/R/K were measured under."""
        labels = self._labels_of(measured_on[0])
        if labels["lamp_id"] == measured_on[1]:
            return labels["name"]
        srk_on = self._records.srk_measured_on
        return srk_on.name if srk_on and lamp_by_now(srk_on[:2], measured_on) == measured_on else ""

    def _date_of(self, measured_on: Lamp) -> str:
        """The date of manufacture given for a lamp, as ``_name_of``."""
        labels = self._labels_of(measured_on[0])
        return labels.get("mfg_date", "") if labels["lamp_id"] == measured_on[1] else ""

    def _record(self, measured_on: Lamp, points: List[Dict], with_srk: bool) -> Dict:
        """The record of what was measured by hand on a lamp, its type and ID,
        in one connection. The zone is that of the S/R/K."""
        tube, lamp_id = measured_on
        zone = ((self._srk.results_zone if with_srk else None)
                or self._labels_of(tube)["_zone"])
        mode = self._connection_of(tube, points, with_srk)
        lamp = find_lamp(self._lamps(), tube)
        results = self._srk.srk_results if with_srk else []

        def swept(key: str) -> Dict[str, float]:
            values = [point[key] for point in points] or [0]
            return {"start": min(values), "stop": max(values), "step": 0}

        # (an S/R/K kept by itself was read on a heater as well)
        last = ([*(self._srk.srk_points if with_srk else []), *points] or [{}])[-1]
        # (what it is set by: the other of the two readings is what that gives)
        by_current = lamp is not None and lamp.heated_by_current
        record = {
            "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
            "tube_type": tube,
            "lamp_id": lamp_id,
            "name": self._name_of(measured_on) or _UNNAMED,
            "topology": lamp.topology if lamp is not None else TOPOLOGY_PENTODE,
            "source": "manual",
            "scan": {
                "ua": swept("ua"), "ug1": swept("ug1"), "ug2": swept("ug2"),
                "uh": 0.0 if by_current else last.get("uh", 0.0),
                "ih": last.get("ih", 0.0) if by_current else 0.0,
                "ug2_track_ua": mode == TOPOLOGY_TRIODE_CONNECTED,
                "ug2_mode": mode,
            },
            "zone": {bound: zone[bound]
                     for bound in ("ua_min", "ua_max", "ug1_min", "ug1_max")},
            **srk_of_a_record(results),
            "srk_points": self._srk.srk_points if with_srk else [],
            "points": points,
        }
        # (what is not known is not in a record)
        anode = ((self._manual.anode_of(points[0]) if points else 0)
                 or (self._anode_of_the_srk() if with_srk else 0))
        if anode:
            record["scan"]["an"] = anode
        made = self._date_of(measured_on)
        if made:
            record["mfg_date"] = made
        return record
