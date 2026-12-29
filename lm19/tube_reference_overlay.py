"""The user's scans of a tube type laid over its reference model.

The Models page of the card lists the user's scans of the type; up to
``OVERLAY_MAX`` of them, ticked, are drawn over the reference model. The
first one ticked sets the regime: the model is drawn in its mode (with
the screen on the anode when the scan had it there) and at its screen
voltage, on the grid levels of all the scans ticked, and only scans of the
same mode and screen voltage can join it. For each scan the page tells S, Ri and mu as
the file records them against the tester card, and Ia read off the
scan's curves at the tester's point against the model's Ia there. With the
screen on the anode a card gives the current of the two together: the scan
and the model, which read the two apart, are added up as well.

The files are only read. A file that cannot be read is listed with the
reason and cannot be ticked.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple

from lm19.constants import (
    SCREEN_ON_ANODE_TOLERANCE_V,
    SRK_APPROXIMATE,
    SRK_METHOD_NONE,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
    UG1_CLUSTER_THR,
)
from lm19.io_utils import FILE_WITHOUT_POINTS, FileNotTaken, read_record
from lm19.measurements import MeasurementFileError, get_ug2_mode, section_of_two, take_the_file
from lm19.plotting.grids import (
    GridSteps, curves_of, grid_level_names, grid_nominals, grid_steps_of, level_to_start_with, nominal_key,
    screen_levels,
)
from lm19.quality import offset_off_the_anode, reading_at_point
from lm19.tube_model_base import ScreenOnAnodeModel, screen_offset
from lm19.tube_reference import ScanFile, TubeRecord, user_scan_files
from lm19.tube_reference_compare import SAME_SCREEN_REL, load_reference_model, models_in_order, relative_change

if TYPE_CHECKING:
    from lm19.config import LampNominal
    from lm19.tube_model_base import TubeModelProtocol

log = logging.getLogger(__name__)

OVERLAY_MAX = 4
# a grid level with fewer points was cut short by the protection: it is
# not a curve and is not drawn
CURVE_MIN_POINTS = 3
# a measured S or Ri apart from the tester card by this share or more is
# marked: wider than between two types, as a good tube of a type
# spreads this much around its card
MEASURED_DIFFERENCE_REL = 0.10

# ── why a scan cannot join the ones drawn ──
JOIN_UNREADABLE = "scan_unreadable"
JOIN_OTHER_MODE = "scan_in_another_mode"
JOIN_OTHER_SCREEN = "scan_at_another_screen"
JOIN_OTHER_OFFSET = "scan_at_another_offset"    # its screen followed the anode at another distance
JOIN_FULL = "overlay_full"
JOIN_REFUSALS = frozenset({JOIN_UNREADABLE, JOIN_OTHER_MODE, JOIN_OTHER_SCREEN,
                           JOIN_OTHER_OFFSET, JOIN_FULL})

# ── module local constants ──
_TINY = 1e-9                  # rounding of a share computed from printed values
# two levels this share of a grid step apart are readings of one setpoint (a
# setpoint reads up to 0.1 V off, the finest usual step is 0.5 V)
_SAME_LEVEL_SHARE = 1.0 / 3.0


@dataclass(frozen=True)
class UserScan:
    """One scan file of the user, read for the overlay."""

    file: ScanFile
    mode: Optional[str]                 # TOPOLOGY_*; None when unreadable
    screen: Optional[float]             # the screen level read (pentode mode)
    offset: Optional[float]             # screen minus anode (screen on the anode)
    points: Tuple[Dict, ...]            # the points of that screen level
    srk: Optional[Dict[str, float]]     # "s", "r", "k" as the file records them
    srk_method: str
    problem: Optional[FileNotTaken] = None      # why the file cannot be read
    title: str = ""                     # the name the user gave it (its file name else)
    slopes_beside: bool = False         # S, R and K were read off the curves beside the zone
    run: Optional[GridSteps] = None     # what the grid was set to, where the file says it
    section: Optional[int] = None       # of a double tube


@dataclass(frozen=True)
class Reading:
    """One row of the table under the scans: the card's, or a scan's."""

    s: Optional[float]
    ri: Optional[float]
    mu: Optional[float]
    ia: Optional[float]                 # at the tester's point; with the screen's, where it is tied
    ia_model: Optional[float]           # the model there
    s_change: Optional[float] = None    # against the card
    ri_change: Optional[float] = None
    mu_change: Optional[float] = None   # None also where mu is not compared
    ia_change: Optional[float] = None   # against the model
    mu_compared: bool = True


def _screen_of(points: Sequence[Dict], mode: str,
               card_ug2: float) -> Tuple[Optional[float], Optional[float], List[Dict]]:
    """(screen level read, screen offset, the points of that level)."""
    if mode == TOPOLOGY_TRIODE_CONNECTED:
        return None, screen_offset(list(points)), list(points)
    if mode != TOPOLOGY_PENTODE:
        return None, None, list(points)
    levels = screen_levels(list(points))
    level = level_to_start_with(levels, card_ug2)
    if level is None:
        return None, None, list(points)
    return level, None, [p for p in points if "ug2" in p
                         and nominal_key(p["ug2"], levels) == level]


def read_scan(file: ScanFile, card_ug2: float, sections: int = 1) -> UserScan:
    """Read one scan file of a tube of so many ``sections``; a file that cannot
    be read comes back with the reason, and the log says why."""
    try:
        data = read_record(file.path)
        take_the_file(data)
        points = data["points"]
        if not points:
            raise MeasurementFileError("no points", FILE_WITHOUT_POINTS)
    except FileNotTaken as exc:
        log.warning("Scan %s cannot be laid over the model: %s", file.path, exc)
        return UserScan(file, None, None, None, (), None, SRK_METHOD_NONE, exc,
                        title=file.name)
    entry = {"data": data, "points": points}
    mode = get_ug2_mode(entry)
    screen, offset, level_points = _screen_of(points, mode, card_ug2)
    raw = data.get("srk")
    srk = ({k: float(raw[k]) for k in ("s", "r", "k") if isinstance(raw.get(k), (int, float))
            and raw[k]} if isinstance(raw, dict) else None) or None
    name = data.get("name")
    return UserScan(file, mode, screen, offset, tuple(level_points), srk,
                    str(data.get("srk_method", SRK_METHOD_NONE)),
                    title=name if isinstance(name, str) and name.strip() else file.name,
                    slopes_beside=isinstance(raw, dict) and bool(raw.get(SRK_APPROXIMATE)),
                    run=grid_steps_of(data), section=section_of_two(entry, sections))


def read_user_scans(record: TubeRecord) -> List[UserScan]:
    """The user's scans of a row, newest first; none for a tube the tester
    does not measure."""
    if record.lamp is None:
        return []
    card_ug2 = 0.0 if record.lamp.is_triode else record.lamp.ug2
    return [read_scan(f, card_ug2, record.lamp.anodes) for f in user_scan_files(record.key)]


def join_refusal(scan: UserScan, ticked: Sequence[UserScan]) -> Optional[str]:
    """Why *scan* cannot be drawn with the ticked ones (None: it can, or
    it is one of them)."""
    if scan.problem is not None:
        return JOIN_UNREADABLE
    if not ticked or any(scan.file.path == t.file.path for t in ticked):
        return None
    first = ticked[0]
    if scan.mode != first.mode:
        return JOIN_OTHER_MODE
    if first.screen is not None and (scan.screen is None or abs(scan.screen - first.screen)
                                     > SAME_SCREEN_REL * first.screen):
        return JOIN_OTHER_SCREEN
    if first.offset is not None and (scan.offset is None or abs(scan.offset - first.offset)
                                     > SCREEN_ON_ANODE_TOLERANCE_V):
        return JOIN_OTHER_OFFSET
    if len(ticked) >= OVERLAY_MAX:
        return JOIN_FULL
    return None


def overlay_model(record: TubeRecord,
                  first: UserScan) -> Tuple[Optional["TubeModelProtocol"], Optional[str]]:
    """(model, its type) drawn under the scans: the row's reference model
    of the first type it has, read in the mode of the first scan."""
    if record.model is None:
        return None, None
    for model_type in models_in_order(record):
        model = load_reference_model(record.model, model_type)
        if model is None:
            continue
        if first.mode == TOPOLOGY_TRIODE_CONNECTED and first.offset is not None \
                and getattr(model, "topology", TOPOLOGY_TRIODE) != TOPOLOGY_TRIODE:
            model = ScreenOnAnodeModel(model, first.offset)
        return model, model_type
    return None, None


def scan_curves(scan: UserScan) -> Dict[float, List[Dict]]:
    """The scan's curves by grid level, without the levels the protection
    cut down to a point."""
    return {level: curve for level, curve in curves_of(list(scan.points)).items()
            if len(curve) >= CURVE_MIN_POINTS}


def overlay_levels(scans: Sequence[UserScan]) -> List[float]:
    """The grid levels the scans laid together are drawn on, the least
    negative first. The readings of one setpoint in two scans differ by
    hundredths of a volt: levels within a share of the finest step of the
    scans of each other are one, that of the scan ticked first. A level only
    one scan has, also one half-way between two others, stands for itself."""
    own = [sorted(scan_curves(scan), reverse=True) for scan in scans]
    steps = [upper - lower for levels in own for upper, lower in zip(levels, levels[1:])]
    same = min([UG1_CLUSTER_THR, *(step * _SAME_LEVEL_SHARE for step in steps)])
    found: List[float] = []
    for levels in own:
        # (among the levels of the scans before: those of one scan are apart)
        found += [level for level in levels
                  if all(abs(level - known) >= same for known in found)]
    return sorted(found, reverse=True)


def overlay_level_names(scans: Sequence[UserScan], levels: Sequence[float]) -> Dict[float, float]:
    """What each of the ``levels`` is called: by the setting of the scan ticked
    first of those that have it, as on every other plot. Its readings stand a
    few hundredths of a volt below: "-7.06" for -7."""
    names: Dict[float, float] = {}
    for scan in scans:
        own = grid_nominals(scan.points)
        called = grid_level_names(scan.points, own, scan.run)
        for level in set(own).intersection(levels):
            names.setdefault(level, called.get(level, level))
    return names


def _screen_arg(scan: UserScan) -> float:
    return scan.screen if scan.screen is not None else 0.0


def card_values(record: TubeRecord, mode: str,
                offset: Optional[float] = None) -> Optional["LampNominal"]:
    """The values of the card for a scan taken in *mode*. ``None`` where the
    card gives none, or the screen followed the anode at a distance
    (*offset*, V): a card gives the triode connection with the screen on the
    anode."""
    if record.lamp is None or offset_off_the_anode(offset) is not None:
        return None
    return record.lamp.nominal_for(mode)


def _model_current(model: "TubeModelProtocol", mode: str, ua: float, ug1: float,
                   ug2: float) -> float:
    """The current of a model as a card gives it in *mode*."""
    ia = float(model.ia(ua, ug1, ug2))
    return ia + float(model.ig2(ua, ug1, ug2)) if mode == TOPOLOGY_TRIODE_CONNECTED else ia


def point_on_curves(nominal: Optional["LampNominal"], mode: str,
                    screen: Optional[float]) -> bool:
    """Whether the card's point lies on the family drawn for *mode* at the
    scan's *screen*: always without a screen, else at the same screen
    voltage. Off it, the model's Ia at the point belongs to other curves."""
    if nominal is None or nominal.ua <= 0:
        return False
    if mode != TOPOLOGY_PENTODE:
        return True
    return screen is not None and abs(nominal.ug2 - screen) <= SAME_SCREEN_REL * screen


def card_reading(record: TubeRecord, mode: str, model: Optional["TubeModelProtocol"],
                 offset: Optional[float] = None) -> Tuple[Optional[Reading],
                                                          Optional["LampNominal"]]:
    """The card's row in *mode* and the nominal it comes from (None when
    the card gives none for the mode: see :func:`card_values`)."""
    nominal = card_values(record, mode, offset)
    if nominal is None or nominal.ua <= 0:
        return None, nominal
    ug2 = nominal.ug2 if mode == TOPOLOGY_PENTODE else 0.0
    ia_model = (_model_current(model, mode, nominal.ua, nominal.ug1, ug2)
                if model is not None else None)
    return Reading(s=nominal.s or None, ri=nominal.r or None, mu=nominal.k or None,
                   ia=nominal.ia or None, ia_model=ia_model,
                   ia_change=relative_change(nominal.ia or None, ia_model)), nominal


def scan_reading(scan: UserScan, nominal: Optional["LampNominal"],
                 model: Optional["TubeModelProtocol"]) -> Reading:
    """A scan's row: S, Ri, mu from the file against the card, Ia on the
    scan's curves at the card's point against the model there. A pentode
    scan's mu is S times Ri — not the card's mu of grid 1 to grid 2, so
    it is not compared. With the screen on the anode S and Ri of a scan are
    those of the anode alone, and the card's of the two together: their
    product alone is the same quantity."""
    srk = scan.srk or {}
    s, ri, mu = srk.get("s"), srk.get("r"), srk.get("k")
    mu_compared = scan.mode != TOPOLOGY_PENTODE
    slopes_compared = scan.mode != TOPOLOGY_TRIODE_CONNECTED
    ia = ia_model = None
    if nominal is not None and nominal.ua > 0:
        read = reading_at_point(list(scan.points), nominal.ua, nominal.ug1,
                                _screen_arg(scan), is_triode=scan.mode != TOPOLOGY_PENTODE)
        if read is not None and "ia" in read:
            ia = float(read["ia"]) + (float(read.get("ig2", 0.0))
                                      if scan.mode == TOPOLOGY_TRIODE_CONNECTED else 0.0)
        if model is not None:
            ia_model = _model_current(model, str(scan.mode), nominal.ua, nominal.ug1,
                                      _screen_arg(scan))
    card_s = nominal.s if nominal is not None else None
    card_r = nominal.r if nominal is not None else None
    card_k = nominal.k if nominal is not None else None
    return Reading(s=s, ri=ri, mu=mu, ia=ia, ia_model=ia_model,
                   s_change=relative_change(s, card_s or None) if slopes_compared else None,
                   ri_change=relative_change(ri, card_r or None) if slopes_compared else None,
                   mu_change=relative_change(mu, card_k or None) if mu_compared else None,
                   ia_change=relative_change(ia, ia_model), mu_compared=mu_compared)


def marked(change: Optional[float]) -> bool:
    """A measured value apart from the card by the marked share or more
    (a share computed exactly at the boundary counts as reaching it)."""
    return change is not None and abs(change) >= MEASURED_DIFFERENCE_REL - _TINY
