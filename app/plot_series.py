"""The series on the plots: their points and what is known of each.

A series goes by its id: 0 is the current scan, the others are measurements
shown from Compare and models fitted on the plots. The tube it was measured
on, the lamp, the mode belong to the data and are read off them: the lists of
the window say what the NEXT run is armed for.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from app.plotting.legend import measurement_labels, section_caption, tube_caption
from app.series_choice import SCAN_SERIES
from i18n_setup import t
from lm19.analysis import get_available_series
from lm19.constants import TOPOLOGY_PENTODE, TOPOLOGY_TRIODE, TOPOLOGY_TRIODE_CONNECTED
from lm19.label_formats import PARTS_SEPARATOR
from lm19.plotting.grids import (
    RUN_SECTION_KEY,
    GridSteps,
    grid_steps_of,
    has_screen,
    recorded_mode_of,
    screens_of,
)

if TYPE_CHECKING:
    from lm19.tube_model_base import TubeModelProtocol
    from lm19.tube_sim import ScanGrid


class SeriesOnThePlots:
    """What the plots hold. By the id of a series: ``labels``, ``colors`` — as
    given with it; ``ug2_track`` — its screen follows the anode; ``meta`` — the
    record of the measurement it was shown from (the root of its file: name,
    timestamp, scan, srk, mfg_date): a report of that series is headed by it,
    never by the record of another; ``models`` — of the fitted ones, ``grids`` —
    what those are computed over, ``model_parents`` — the series each was fitted
    to: a model answers for that series and lives as long as its data does.

    ``scan_tube_type`` — the tube type the current scan was started on,
    ``scan_mode`` — the mode it was started in ("" before any scan),
    ``scan_grid_steps`` — what it sets the grid to, ``scan_screens`` — between
    what it takes the screen (None before any)."""

    def __init__(self, armed_to_follow: Callable[[], bool]) -> None:
        """``armed_to_follow`` — the window is set up for a run whose screen
        follows the anode: that is asked of a scan with no record of its own."""
        self._armed_to_follow = armed_to_follow
        self.clear()

    def clear(self) -> None:
        """There is nothing on the plots."""
        self.points: List[Dict] = []
        self.labels: Dict[int, str] = {}
        self.colors: Dict[int, str] = {}
        self.ug2_track: Dict[int, bool] = {}
        self.meta: Dict[int, Dict] = {}
        self.models: Dict[int, "TubeModelProtocol"] = {}
        self.grids: Dict[int, "ScanGrid"] = {}
        self.model_parents: Dict[int, int] = {}
        self.scan_tube_type = ""
        self.scan_mode = ""
        self.scan_grid_steps: Optional[GridSteps] = None
        self.scan_screens: Optional[Tuple[float, float]] = None

    def take_the_run(self, record: Mapping) -> None:
        """What a scan sets the tube to, by its record."""
        self.scan_grid_steps, self.scan_screens = grid_steps_of(record), screens_of(record)

    # ── which series there are ──

    def ids(self, points: Optional[Sequence[Dict]] = None) -> List[int]:
        """Every series on the plots — or among ``points`` —, the current scan
        first."""
        return sorted({p.get("series_id", SCAN_SERIES)
                       for p in (self.points if points is None else points)})

    def points_of(self, sid: int) -> List[Dict]:
        return [p for p in self.points if p.get("series_id", SCAN_SERIES) == sid]

    def measured(self) -> List[int]:
        """The series that hold measured points — not the points of a fitted
        model — in rising order."""
        return [sid for sid in self.ids() if sid not in self.models]

    def free_id(self) -> int:
        """The next id no series has, of points or of a model."""
        used = {*self.ids(), *self.models}
        sid = SCAN_SERIES + 1
        while sid in used:
            sid += 1
        return sid

    def models_of(self, parents: Iterable[int]) -> Set[int]:
        """Model series fitted to any of the series ``parents``."""
        wanted = set(parents)
        return {model_sid for model_sid, parent in self.model_parents.items()
                if parent in wanted}

    def drop(self, sids: Iterable[int]) -> None:
        """Take these series off with all that is known of them."""
        gone = set(sids)
        self.points = [p for p in self.points if p.get("series_id", SCAN_SERIES) not in gone]
        for sid in gone:
            for known in (self.labels, self.colors, self.ug2_track, self.meta):
                known.pop(sid, None)
            self._forget_the_model(sid)

    def _forget_the_model(self, sid: int) -> None:
        for known in (self.models, self.grids, self.model_parents):
            known.pop(sid, None)

    def replace_those_beside_the_scan(
            self, points: List[Dict], labels: Dict[int, str], colors: Dict[int, str],
            ug2_track: Optional[Dict[int, bool]], meta: Optional[Dict[int, Dict]]) -> None:
        """Swap every series but the current scan for a new set.

        The scan stays on the plot, so its own bookkeeping must survive the
        swap — rebuilding the dicts from the incoming data alone would drop the
        scan's Ug2-track flag and re-derive it from the scan-setup widgets.

        Model entries are dropped for the sids the incoming series take
        over: a leftover entry on a reused sid makes that series render as a
        dashed curve driven by someone else's model. Models on other sids stay —
        a fitted model is a result of its own, still offered as an analysis
        source on the amp tab, and dropping it would force a refit after every
        "show on main plot".
        """
        def with_the_scan(new: Optional[Dict], old: Dict) -> Dict:
            of_the_scan = {sid: said for sid, said in old.items()
                           if sid == SCAN_SERIES and said is not None}
            return {**(new or {}), **of_the_scan}

        self.points = self.points_of(SCAN_SERIES) + list(points)
        self.labels = with_the_scan(labels, self.labels)
        self.colors = with_the_scan(colors, self.colors)
        self.ug2_track = with_the_scan(ug2_track, self.ug2_track)
        self.meta = dict(meta or {})
        # Every series beside the scan is replaced: a model fitted to one of
        # them describes data that is gone. Models of the scan stay.
        orphaned = {sid for sid, parent in self.model_parents.items() if parent != SCAN_SERIES}
        for sid in {*self.ids(points), *(labels or {}), *orphaned}:
            self._forget_the_model(sid)

    # ── the mode of a series ──

    def recorded_mode(self, sid: int) -> Optional[str]:
        """The mode the run of a series recorded: the current scan
        keeps the mode it was started in, a series shown from a stored
        measurement carries it in its points; ``None`` — no record (a
        file of third-party data, a model series)."""
        if sid == SCAN_SERIES:
            return self.scan_mode or None
        return recorded_mode_of(self.points_of(sid))

    def has_screen(self, sid: int) -> bool:
        """Whether a series was taken with a screen grid: by the record
        of its run, else by its readings (:func:`has_screen`)."""
        return has_screen(self.points_of(sid), self.recorded_mode(sid))

    def screenless(self, points: Sequence[Dict]) -> Set[int]:
        """The series among ``points`` that have no screen grid."""
        return {sid for sid in self.ids(points) if not self.has_screen(sid)}

    def follows(self, sid: int) -> bool:
        """The series is of no screen level: a triode, or a screen that follows
        the anode.

        For the current scan the recorded flag wins over the scan-setup widgets:
        it describes the data actually on the plot, while the widgets describe
        the run being armed next. They only have a say before any scan has been
        recorded."""
        if sid == SCAN_SERIES:
            recorded = self.ug2_track.get(SCAN_SERIES)
            return self._armed_to_follow() if recorded is None else recorded
        return self.ug2_track.get(sid, False)

    def following(self, points: Optional[Sequence[Dict]] = None) -> Set[int]:
        """Those of the series that are of no screen level."""
        return {sid for sid in self.ids(points) if self.follows(sid)}

    def topology(self, sid: int) -> str:
        """Tube mode of a series, read off its own data: a triode
        (no screen voltage in its points), a pentode in triode
        connection (the screen follows the anode) or a pentode.

        The scan-setup widgets do not answer this: they describe the
        run being armed next, and the lamp picked there may be another
        tube than the one on the plot.
        """
        if not self.has_screen(sid):
            return TOPOLOGY_TRIODE
        return TOPOLOGY_TRIODE_CONNECTED if self.follows(sid) else TOPOLOGY_PENTODE

    def modes(self, points: Sequence[Dict]) -> Dict[int, str]:
        """The mode each series among ``points`` was taken in."""
        return {sid: self.topology(sid) for sid in self.ids(points)}

    def grid_steps(self) -> Dict[int, GridSteps]:
        """What the runs of the series set the grid to, of those whose record
        says it."""
        found = {**{sid: grid_steps_of(record) for sid, record in self.meta.items()},
                 SCAN_SERIES: self.scan_grid_steps}
        return {sid: steps for sid, steps in found.items() if steps is not None}

    # ── the tube of a series ──

    def _said_by_a_point(self, sid: int, key: str, unknown: object) -> object:
        """What the points of a series shown from Compare carry of their
        measurement; ``unknown`` — they do not say."""
        return next((p.get(key, unknown) for p in self.points
                     if p.get("series_id", SCAN_SERIES) == sid), unknown)

    def lamp_id(self, sid: int) -> str:
        """The lamp a series shown from Compare was measured on; "" when not
        known. The current scan is of the lamp on the lamp panel — the caller's
        to tell."""
        return str(self._said_by_a_point(sid, "lamp_id", ""))

    def section(self, sid: int) -> Optional[int]:
        """The section of its tube a series shown from Compare was measured on;
        None where the measurement names none."""
        return self._said_by_a_point(sid, RUN_SECTION_KEY, None)

    def tube_type(self, sid: int) -> str:
        """The tube type a series was measured on; "" when not known.

        Like the screen mode, it belongs to the data and not to the lamp
        selector, which says what the NEXT run is armed for: the current
        scan carries the type it was started on, a series shown from
        Compare carries it in its points, a model is of the tube it was
        fitted to.
        """
        sid = self.model_parents.get(sid, sid)
        if sid == SCAN_SERIES:
            return self.scan_tube_type
        return str(self._said_by_a_point(sid, "lamp_type", ""))

    # ── what a series is called ──

    def tubes_in_a_legend(self, points: Sequence[Dict]) -> Dict[int, str]:
        """What names the tube of a series among ``points`` in a legend
        — its type and lamp ID — for the series that carry them: those
        shown from stored measurements. The current scan (the lamp
        panel may name another lamp by now), a model and a series of
        unknown origin are absent and go by their labels."""
        tubes: Dict[int, str] = {}
        for sid in self.ids(points):
            if sid != SCAN_SERIES and sid not in self.models:
                tube = tube_caption(self.tube_type(sid), self.lamp_id(sid))
                if tube:
                    tubes[sid] = tube
        # Two sections of one lamp shown together are two tubes to the
        # eye: each is named with its section — else they read alike and
        # are told apart by the names of their measurements, which are
        # free text ("scan", "scan (2)").
        shown_as: Dict[str, List[int]] = {}
        for sid, tube in tubes.items():
            shown_as.setdefault(tube, []).append(sid)
        for tube, sids in shown_as.items():
            sections = {sid: self.section(sid) for sid in sids}
            if len({section for section in sections.values() if section}) > 1:
                for sid in sids:
                    if sections[sid]:
                        tubes[sid] = section_caption(tube, sections[sid])
        return tubes

    def sources(self) -> List[Dict]:
        """The series as the lists offer them: ``series_id``, ``label``,
        ``n_points``. One without a label of its own is named in the language of
        the program, as the legends name it."""
        labels = {sid: self.labels.get(sid) or (
            t("plot.Current_scan") if sid == SCAN_SERIES
            else t("plot.Series_without_a_name", number=sid))
            for sid in self.ids()}
        sources = get_available_series(self.points, labels)
        for source, label in zip(sources, self._told_apart(sources)):
            source["label"] = label
        return sources

    def _told_apart(self, sources: List[Dict]) -> List[str]:
        """What the lists of series call each of ``sources``: a series
        shown from a stored measurement by its lamp and the name of the
        measurement — the name alone is free text, and two lamps
        measured under one name (or two unsaved "scan"s) were two equal
        lines to choose between. Lines that still read alike are told
        apart by their section, then by their turn."""
        lines: List[str] = []
        for source in sources:
            sid, name = source["series_id"], str(source["label"])
            lamp = "" if sid in self.models else self.lamp_id(sid)
            lines.append(PARTS_SEPARATOR.join((lamp, name))
                         if lamp and lamp not in name else name)
        return measurement_labels(
            lines, [self.section(source["series_id"])
                    for source in sources], [""] * len(sources))

    def listed(self) -> Dict[int, str]:
        """The series by what the lists call them — the current scan among them:
        unsaved, it has no label of its own, and a list built of the labels
        alone left it out (an export then took a series shown from Compare for
        the scan the panel analysed)."""
        return {source["series_id"]: source["label"] for source in self.sources()}

    def name(self, sid: int) -> str:
        """What the lists call the series ``sid``; "" for one without a label
        of its own (the current scan), which every place names in its own
        words."""
        own = self.labels.get(sid, "")
        return self.listed().get(sid, own) if own else ""
