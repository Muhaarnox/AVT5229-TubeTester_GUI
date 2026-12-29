"""Whose labels a scan is saved under.

The panel stays free while a scan runs: its tube may be left for another - to
arm the next run, to look at a card - and chosen again. What is typed there
belongs to the scan only while the tube of the scan stands on it.
"""
from __future__ import annotations

import copy
import logging
from typing import Callable, Dict, Optional

log = logging.getLogger(__name__)

# What a scan nobody named is called in its record.
UNNAMED_SCAN = "scan"

# ── module local constants ──
# What a label of a run takes along when the user changes it: another ID is
# another lamp, and its date comes with it. A date put right leaves the ID.
_LABEL_TAKES_ALONG = {"lamp_id": ("lamp_id", "mfg_date"),
                      "mfg_date": ("mfg_date",), "name": ("name",)}
_ZONE_BOUNDS = ("ua_min", "ua_max", "ug1_min", "ug1_max", "ug2")


class LabelsOfTheRun:
    """The labels (the ID, the name, the date) and the zone of the scan that
    runs or has just ended, and the record it was started with."""

    def __init__(self, live: Callable[[], Dict], record_now: Callable[[], Dict], *,
                 chosen_tube: Callable[[], str], scan_runs: Callable[[], bool]) -> None:
        """``live`` — the labels and the zone as they stand on the panel,
        ``record_now`` — the record of a run its controls are set for."""
        self._live = live
        self._record_now = record_now
        self._chosen_tube = chosen_tube
        self._scan_runs = scan_runs
        # of the scan, as it was started; None — none has been
        self.record: Optional[Dict] = None
        # the tube the controls stand for, and what they said of the tubes
        # chosen before it
        self._tube = ""
        self._said_of: Dict[str, Dict] = {}
        # ... and what they said of the scan that runs when its tube was left
        # there, and when it was chosen again
        self._left_with: Optional[Dict] = None
        self._back_with: Optional[Dict] = None

    # ── the tube chosen on the panel changes ──

    def leave_for(self, tube_type: str) -> None:
        """Another tube is being chosen: its card has not reached the
        controls yet, and they still speak of the one before."""
        before = self._tube
        if before and before != tube_type:
            self._said_of[before] = self._live()
            if self._is_the_tube_of_the_run(before):
                self._left_with = self.of_the_run()
                self._back_with = None
        self._tube = tube_type

    def stands_there(self, tube_type: str) -> None:
        """The card of the tube chosen is in the controls. Of the tube of the
        scan, left a while ago: from here on what differs is the user's, and
        the cards read anew meanwhile begin nothing again."""
        if (self._left_with is not None and self._back_with is None
                and self._is_the_tube_of_the_run(tube_type)):
            self._back_with = self._live()

    def _is_the_tube_of_the_run(self, tube_type: str) -> bool:
        return bool(self._scan_runs() and self.record is not None
                    and self.record["tube_type"] == tube_type)

    # ── whose they are ──

    def of_tube(self, tube_type: str) -> Dict:
        """The labels and the zone that stand for *tube_type*: those of the
        panel or, when another tube is chosen there, those that stood until
        then. (Of a scan: :meth:`of_the_run`.)"""
        live = self._live()
        if tube_type == self._chosen_tube():
            return live
        said = self._said_of.get(tube_type)
        return live if said is None else {**said, "timestamp": live["timestamp"]}

    def of_the_run(self) -> Dict:
        """The labels and the zone of the scan that runs or has just ended.

        While its tube stands on the panel they are the panel's: the ID and
        the name are typed, the zone is tuned while it runs. Another type
        chosen there makes the panel that of the next run. What stood for the
        scan is kept then, and back on its tube only what the user changes
        counts: the ID that stands there by now may have been typed for the
        tube looked at meanwhile. The panel itself is never written into -
        what is typed there is for the run that comes next."""
        live = self._live()
        if self._left_with is None:
            return live
        labels = {**self._left_with, "timestamp": live["timestamp"]}
        back = self._back_with
        if back is None:
            return labels
        for changed, along in _LABEL_TAKES_ALONG.items():
            if live.get(changed) != back.get(changed):
                for label in along:
                    labels.pop(label, None)
                    if label in live:
                        labels[label] = live[label]
        if any(live["_zone"][bound] != back["_zone"][bound] for bound in _ZONE_BOUNDS):
            labels["_zone"] = live["_zone"]
        return labels

    # ── the record of the run ──

    def freeze(self) -> None:
        """Snapshot the settings the starting run is made with.

        The scan controls stay live for the whole run (a scan takes tens
        of minutes and the next one is routinely armed meanwhile), so
        reading them at save time records the run being ARMED, not the
        one that produced the points. ``ug2_mode`` is the worst of them:
        on load an explicit flag outranks the Ug2 ≈ Ua + offset
        auto-detection, so a mis-stamped triode-connected file is
        regrouped per point and falls apart into symbols.

        Call this only once the run's derived values are settled — the
        auto Ug1 step is computed and written back into its spinbox, and
        freezing before that records step 0 instead of the step actually
        swept.
        """
        self.record = self._record_now()
        # (its tube stands on the panel, and has not been left)
        self._left_with = self._back_with = None

    def record_for_the_file(self) -> Dict:
        """Metadata of the run that produced the points (see the freeze).

        Everything describing the RUN comes from the snapshot; the
        labelling fields come from the UI as it stands now
        (:meth:`of_the_run`) — freezing those would discard a
        name or lamp id typed while the scan was running.
        """
        if self.record is None:
            log.warning(
                "No scan-start metadata snapshot — saving the CURRENT UI "
                "state instead; recorded scan settings may not match the "
                "run that produced these points")
            return self._record_now()
        meta = copy.deepcopy(self.record)
        labels = self.of_the_run()
        meta.update(labels, name=labels["name"] or UNNAMED_SCAN)
        if "mfg_date" not in labels:
            # Cleared while the scan ran: absence means "no data", and an
            # empty value must not be written (measurement format rule).
            meta.pop("mfg_date", None)
        return meta
