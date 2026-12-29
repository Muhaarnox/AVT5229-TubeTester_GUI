"""Reference sets tied to the data sheets: how those of
config/tube_params.json were made, and how to make them again.

A Koren set has five numbers (six for a pentode); a data sheet prints one
to four static points. Fitted to the points alone the set is
underdetermined and bends anywhere else, so two sources are joined:

* the SHAPE of the curves -- a published model of a measured tube
  (Reefman's TubeLib.inc, Tube_IM.lib) or points read off the curves the
  sheet itself prints;
* the LEVEL -- current, transconductance, amplification factor, screen
  current -- the static points of the sheet, read from the tube catalogue.

The anode current of a Koren pentode does not give the internal
resistance of a real one (its curves are too flat above the knee), and
its screen current does not depend on the anode voltage: Ri of a pentode
is not fitted. Kg2 only scales the screen current, so it is the geometric
mean of what the screen currents of the sheet ask for -- the printed ones
and, where the sheet draws the screen current towards zero bias, those
read off that curve: a KT88 draws 3 mA at its nominal point and 48 at
0 V, and a set made for the first alone makes the second look harmless.

The two Dempwolf sets of power tubes are fitted by the program's own
fitter to the curves of the same library, brought to the level of the
sheet (``DEMPWOLF_RECIPES``).

    py tools/refit_reference_models.py              all Koren recipes: old and new set against the sheet
    py tools/refit_reference_models.py ECC85 6V6    only these
    py tools/refit_reference_models.py --json       the new sets, one JSON object per line
    py tools/refit_reference_models.py --dempwolf   the Dempwolf sets instead (a minute each)

Reads only: config/tube_params.json is edited by hand from the output.
The library files are the local copies of "TubeLib.inc" and "Tube_IM.lib",
see SOURCES_INDEX.md; a checkout without them cannot refit.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "tools"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from scipy.optimize import least_squares  # noqa: E402

from lm19.constants import (  # noqa: E402
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
)
from lm19.dempwolf import DempwolfModel, fit_dempwolf, load_dempwolf_model  # noqa: E402
from lm19.reefman import ReefmanModel, load_reefman_model  # noqa: E402
from lm19.koren import (  # noqa: E402
    _TRIODE_KVB_MAX,
    _TRIODE_KVB_MIN,
    _koren_ia,
    _koren_ia_pentode,
    _koren_ig2_pentode,
)
from lm19.tube_catalog import MODE_CIRCUIT_SINGLE, catalogue  # noqa: E402
from lm19.tube_params import ReefmanParams, lookup_tube  # noqa: E402
from parse_tubelib import TUBELIB, extract_reefman_params, parse_tubelib  # noqa: E402

TUBE_IM = ROOT / "external_sources" / "data" / "Tube_IM.lib"

# ── module local constants ──
_SET = ("mu", "ex", "kg1", "kp", "kvb")
_PENTODE_START = {"mu": 10.0, "ex": 1.35, "kg1": 800.0, "kp": 100.0, "kvb": 24.0}
LIB_TUBELIB = "TubeLib.inc"
LIB_IM = "Tube_IM.lib"
_MA = 1000.0
# How far a fitted value may stand from its source, as one standard
# deviation of the logarithm: the level of the sheet is held tightly, the
# shape of one measured sample loosely.
_SIGMA_IA = 0.02
_SIGMA_S = 0.06
_SIGMA_MU = 0.06
_SIGMA_TIED = 0.06
_SIGMA_SHAPE = 0.10
_SIGMA_CURVE = 0.08
# ...and from the numbers it starts with: the measured tube decides the
# exponent, the sheet the rest.
_SIGMA_START = {"mu": 0.5, "ex": 0.08, "kp": 1.0, "kvb": 1.0}
_SHAPE_FLOOR = 0.05             # of the nominal current: the noise floor of a curve
_SHAPE_WEIGHT = 4.0             # the whole shape counts as this many sheet values
# Space charge asks for 1.5; a fit to one sample may end lower, but below 1
# the set would lose transconductance as its current grows.
_EX_MIN, _EX_MAX = 1.0, 2.5
_STEP_UG1_V = 0.02
_STEP_UA_V = 0.5
_UA_SHARES = (0.12, 0.2, 0.3, 0.45, 0.6, 0.8, 1.0, 1.2, 1.4)
_UG1_STEPS = 9
_UG2_SHARES = (0.6, 0.8, 1.0, 1.2)
_CURRENT_CEILING = 2.5          # of the nominal current: beyond it nothing is asked
_DIGITS = 4
# Voltages printed from the far end of the cathode resistor: a Soviet
# handbook does so (its own curves agree with the point only then: 6P18P
# 173 V, 6S19P 98 V), and any sheet that prints the supply voltage instead
# of the anode's.
_FROM_GROUND = "Soviet"
_SUPPLY_NOTE = "supply voltage"


@dataclass(frozen=True)
class Recipe:
    """What a set is made of: the catalogue tube (and the documents) whose
    static points set the level, and where the shape comes from."""

    key: str
    tube: str
    docs: Tuple[str, ...]
    shape: Optional[Tuple[str, str]] = None
    # (Ua, Ug1, Ug2, Ia) read off the curves of a sheet
    curves: Tuple[Tuple[float, float, float, float], ...] = ()
    curves_doc: str = ""
    # one cathode resistor for both systems of the tube
    common_cathode_resistor: bool = False
    # the screen current at the first point, where the sheet prints none of its own
    screen_ma: Optional[float] = None
    # (Ua, Ug1, Ug2, Ig2) read off the curve of the screen current
    screen_curve: Tuple[Tuple[float, float, float, float], ...] = ()
    # keep the stored set and only give it the screen current of the sheet
    screen_only: bool = False


@dataclass(frozen=True)
class SheetPoint:
    """One static point, all voltages from the cathode."""

    ua: float
    ug1: float
    ug2: float
    ia: float
    ig2: Optional[float]
    s: Optional[float]
    ri: Optional[float]
    mu: Optional[float]
    tied: bool


# Plate characteristics of the Tung-Sol 6J5, 6J5GT (1948), p. 3. The Soviet
# 6S2S is this tube, and one unit of a 6SN7 is another ("same ratings,
# characteristics and application for each unit as types 6J5", its sheet, p. 2).
_PLATE_FAMILY_6J5 = (
    (20.0, 0.0, 0.0, 1.6), (40.0, 0.0, 0.0, 3.55), (60.0, 0.0, 0.0, 5.95),
    (80.0, 0.0, 0.0, 8.5), (100.0, 0.0, 0.0, 11.3), (120.0, 0.0, 0.0, 14.5),
    (60.0, -2.0, 0.0, 1.65), (80.0, -2.0, 0.0, 3.45), (100.0, -2.0, 0.0, 5.55),
    (120.0, -2.0, 0.0, 8.0), (160.0, -2.0, 0.0, 13.1), (100.0, -4.0, 0.0, 1.75),
    (120.0, -4.0, 0.0, 3.4), (140.0, -4.0, 0.0, 5.35), (160.0, -4.0, 0.0, 7.55),
    (198.0, -4.0, 0.0, 13.2), (140.0, -6.0, 0.0, 2.0), (160.0, -6.0, 0.0, 3.5),
    (180.0, -6.0, 0.0, 5.3), (200.0, -6.0, 0.0, 7.5), (235.0, -6.0, 0.0, 12.0),
    (180.0, -8.0, 0.0, 1.8), (200.0, -8.0, 0.0, 3.35), (220.0, -8.0, 0.0, 5.2),
    (240.0, -8.0, 0.0, 7.5), (259.0, -8.0, 0.0, 10.0), (220.0, -10.0, 0.0, 2.0),
    (240.0, -10.0, 0.0, 3.65), (260.0, -10.0, 0.0, 5.4), (280.0, -10.0, 0.0, 7.5),
    (296.0, -10.0, 0.0, 9.5), (260.0, -12.0, 0.0, 2.2), (280.0, -12.0, 0.0, 3.7),
    (300.0, -12.0, 0.0, 5.5), (320.0, -12.0, 0.0, 8.0), (340.0, -16.0, 0.0, 2.6),
    (360.0, -16.0, 0.0, 4.0), (380.0, -16.0, 0.0, 5.5))
_DOC_6J5 = "plate characteristics of the 6J5, Tung-Sol 6J5, 6J5GT (1948), p. 3"


RECIPES: Tuple[Recipe, ...] = (
    Recipe("12AX7", "12AX7", ("Philips ECC83",), (LIB_TUBELIB, "ECC83"),
           curves=((250.0, 0.0, 0.0, 5.75), (250.0, -0.5, 0.0, 4.5), (250.0, -1.0, 0.0, 3.3),
                   (250.0, -1.5, 0.0, 2.2), (250.0, -2.0, 0.0, 1.2), (250.0, -2.5, 0.0, 0.53),
                   (250.0, -3.0, 0.0, 0.17), (100.0, 0.0, 0.0, 2.13), (100.0, -0.5, 0.0, 1.2),
                   (100.0, -1.0, 0.0, 0.5), (100.0, -1.5, 0.0, 0.1)),
           curves_doc="mutual characteristics of the same sheet, p. 6"),
    Recipe("12AT7", "12AT7", ("Philips ECC81",), (LIB_TUBELIB, "ECC81")),
    Recipe("6DJ8", "6DJ8", ("Philips ECC88",), (LIB_IM, "6N23P")),
    Recipe("ECC35", "ECC35", ("Mullard",), (LIB_TUBELIB, "6SL7")),
    Recipe("6AS7", "6AS7", ("Soviet",), (LIB_TUBELIB, "6H13C")),
    Recipe("6N5S", "6N5S", ("Soviet",), (LIB_TUBELIB, "6H13C")),
    Recipe("ECC85", "ECC85", ("Philips ECC85 (1954)",), (LIB_TUBELIB, "ECC85")),
    Recipe("6N1P", "6N1P", ("Soviet",), (LIB_TUBELIB, "6N1P-EV")),
    Recipe("ECC99", "ECC99", ("JJ",), (LIB_TUBELIB, "ECC99")),
    Recipe("E180CC", "E180CC", ("Philips",), (LIB_TUBELIB, "ECC85")),
    Recipe("E182CC", "E182CC", ("Philips",), (LIB_TUBELIB, "ECC99")),
    Recipe("6N6P", "6N6P", ("Soviet",), (LIB_TUBELIB, "6N6P")),
    Recipe("6N30P", "6N30P", ("Soviet",), (LIB_IM, "6N30P-DR")),
    # the published model runs at half the current of the sheet near zero bias
    Recipe("6S19P", "6S19P", ("Soviet",),
           curves=((21.0, -5.0, 0.0, 10.0), (40.6, -5.0, 0.0, 50.0), (53.0, -5.0, 0.0, 100.0),
                   (60.0, -20.0, 0.0, 10.0), (79.0, -20.0, 0.0, 40.0), (101.0, -20.0, 0.0, 100.0),
                   (101.0, -40.0, 0.0, 10.0), (124.5, -40.0, 0.0, 40.0), (149.0, -40.0, 0.0, 100.0),
                   (145.0, -60.0, 0.0, 10.0), (173.0, -60.0, 0.0, 40.0), (197.0, -60.0, 0.0, 100.0),
                   (186.0, -80.0, 0.0, 10.0), (214.0, -80.0, 0.0, 40.0), (235.0, -80.0, 0.0, 90.0),
                   (224.0, -100.0, 0.0, 10.0), (255.0, -100.0, 0.0, 40.0),
                   (272.0, -100.0, 0.0, 80.0)),
           curves_doc="anode characteristics of the same sheet, p. 2"),
    Recipe("6S2S", "6S2S", ("Soviet bilingual",), curves=_PLATE_FAMILY_6J5, curves_doc=_DOC_6J5),
    Recipe("6SN7", "6SN7", ("Tung-Sol",), curves=_PLATE_FAMILY_6J5, curves_doc=_DOC_6J5),
    Recipe("ECC40", "ECC40", ("Philips ECC40 (1953)",), (LIB_TUBELIB, "ECC40")),
    Recipe("ECC91", "ECC91", ("Tung-Sol",), (LIB_TUBELIB, "6J6"), common_cathode_resistor=True),
    Recipe("PCC84", "PCC84", ("La Radiotechnique",), (LIB_IM, "ECC84")),
    Recipe("PCC85", "PCC85", ("Philips PCC85 (1955-57)",), (LIB_TUBELIB, "ECC85")),
    Recipe("6SC7", "6SC7", ("Tung-Sol",), (LIB_TUBELIB, "6SL7")),
    Recipe("6N3P", "6N3P", ("Soviet",), (LIB_IM, "6N3P")),
    Recipe("6N7S", "6N7S", ("Soviet",), (LIB_TUBELIB, "6N7")),
    Recipe("PCL86_triode", "PCL86", ("Philips PCL86 (1968-69)",), (LIB_TUBELIB, "PCL86_C")),
    Recipe("ECL86_triode", "ECL86", ("Philips ECL86 (1970)",), (LIB_TUBELIB, "PCL86_C")),
    Recipe("ECL82_triode", "ECL82", ("Philips ECL82 (1969)",), (LIB_TUBELIB, "ECL82_C")),
    Recipe("6V6", "6V6", ("Tung-Sol", "General Electric"), (LIB_TUBELIB, "6V6GT")),
    Recipe("6F6", "6F6", ("Tung-Sol", "RCA"), (LIB_TUBELIB, "6F6")),
    Recipe("EL90", "EL90", ("Tung-Sol",), (LIB_TUBELIB, "6AQ5")),
    Recipe("EL95", "EL95", ("Philips EL95",),
           curves=((250.0, 0.0, 250.0, 90.0), (250.0, -2.5, 250.0, 69.5),
                   (250.0, -5.0, 250.0, 50.0), (250.0, -7.5, 250.0, 33.5),
                   (250.0, -10.0, 250.0, 19.0), (250.0, -12.5, 250.0, 8.6),
                   (200.0, 0.0, 200.0, 67.0), (200.0, -2.5, 200.0, 47.5),
                   (200.0, -5.0, 200.0, 30.5), (200.0, -7.5, 200.0, 17.0),
                   (200.0, -10.0, 200.0, 7.0), (50.0, 0.0, 250.0, 69.0),
                   (50.0, -4.0, 250.0, 44.0), (25.0, -4.0, 250.0, 35.0),
                   (50.0, -8.0, 250.0, 22.5)),
           curves_doc="curves A and B of the same sheet, pp. 4-5"),
    # its screen at 0 V: GEC KT66 issue 5, pp. 6-7
    Recipe("KT66", "KT66", ("JJ", "GEC"), (LIB_TUBELIB, "6L6GC"), screen_ma=7.0,
           screen_curve=((250.0, 0.0, 250.0, 20.0), (250.0, 0.0, 300.0, 25.0))),
    Recipe("6SJ7", "6SJ7", ("Tung-Sol", "RCA"), (LIB_IM, "6J8")),
    # the same sheet, p. 2, screen current against the grid
    Recipe("6AC7", "6AC7", ("General Electric",), (LIB_IM, "6J4"),
           screen_curve=((300.0, 0.0, 150.0, 8.7), (300.0, -1.0, 150.0, 5.2))),
    Recipe("6P1P", "6P1P", ("Soviet",), (LIB_TUBELIB, "6AQ5"),
           curves=((200.0, 0.0, 250.0, 111.0), (200.0, -5.0, 250.0, 78.0),
                   (200.0, -10.0, 250.0, 50.0), (200.0, -15.0, 250.0, 29.5),
                   (200.0, -20.0, 250.0, 14.0), (200.0, -25.0, 250.0, 6.0)),
           curves_doc="anode curves of 6P1P-EV, same sheet, p. 2", screen_ma=4.5),
    Recipe("PCL86_pentode", "PCL86", ("Philips PCL86 (1968-69)",), (LIB_TUBELIB, "PCL86_L")),
    Recipe("ECL86_pentode", "ECL86", ("Philips ECL86 (1970)",), (LIB_TUBELIB, "PCL86_L")),
    Recipe("ECL82_pentode", "ECL82", ("Philips ECL82 (1956)",), (LIB_TUBELIB, "ECL82_L")),
    Recipe("6P18P", "6P18P", ("Soviet bilingual",), (LIB_IM, "6P18P_P"),
           curves=((180.0, -2.0, 170.0, 126.0), (180.0, -4.0, 170.0, 95.0),
                   (180.0, -6.0, 170.0, 64.5), (180.0, -8.0, 170.0, 41.0),
                   (180.0, -10.0, 170.0, 24.0), (180.0, -12.0, 170.0, 10.0)),
           curves_doc="anode curves of both sheets at Ug2 170 V, mean"),
    Recipe("EL34", "EL34", ("Philips EL34",), screen_only=True),
    # its screen at 0 V: GEC KT77 issue 2, pp. 7-8
    Recipe("KT77", "KT77", ("JJ",), (LIB_TUBELIB, "EL34"),
           screen_curve=((250.0, 0.0, 200.0, 21.0), (250.0, 0.0, 300.0, 42.0))),
    Recipe("EL84", "EL84", ("Philips EL84",), screen_only=True),
    # its screen at 0 V: the same sheet, p. 7
    Recipe("KT88", "KT88", ("GEC",), screen_only=True,
           screen_curve=((250.0, 0.0, 200.0, 21.0), (250.0, 0.0, 300.0, 48.0))),
    Recipe("6L6", "6L6", ("Tung-Sol 6L6GC",), screen_only=True),
)


@dataclass(frozen=True)
class DempwolfRecipe:
    """A Dempwolf set fitted to a scan computed from the Reefman set of the
    same tube (a measured one), scaled to the first point of *docs*."""

    key: str
    docs: Tuple[str, ...]
    ug2_levels: Tuple[float, ...]
    ua_top: float


DEMPWOLF_RECIPES: Tuple[DempwolfRecipe, ...] = (
    DempwolfRecipe("EL34", ("Philips EL34 (1969)",), (150.0, 200.0, 265.0, 300.0, 350.0), 500.0),
    DempwolfRecipe("6L6", ("Tung-Sol 6L6GC",), (150.0, 200.0, 250.0, 300.0, 350.0), 450.0),
)
# The scan stops short of the grid current region: from one level there the
# fitter would make up a grid current that swallows the anode's above 0 V.
_SCAN_UG1 = (-1.5, *(-2.5 * n for n in range(1, 17)))
_SCAN_IA_MA = (0.2, 300.0)
_SCAN_PA_W = 40.0
_SCAN_PG2_W = 15.0


# ── the published libraries ────────────────────────────────────────────────

def _im_blocks() -> Dict[str, str]:
    blocks: Dict[str, str] = {}
    name: Optional[str] = None
    lines: List[str] = []
    for line in TUBE_IM.read_text(encoding="latin-1").splitlines():
        if re.match(r"\.subckt", line, re.I):
            name, lines = line.split()[1], []
        elif re.match(r"\.ends", line, re.I) and name is not None:
            blocks[name] = "\n".join(lines)
            name = None
        elif name is not None:
            lines.append(line)
    return blocks


def _im_value(text: str, key: str) -> Optional[float]:
    found = re.search(r"\b" + key + r"\s*=\s*([-+]?[\d.]+(?:E[-+]?\d+)?)", text, re.I)
    return float(found.group(1)) if found else None


Curve = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]
Start = Dict[str, float]


def library_model(library: str, name: str) -> Tuple[Curve, Start]:
    """A published model: its anode current f(Ua, Ug1, Ug2), mA, and the
    numbers of it a Koren set has too."""
    if library == LIB_TUBELIB:
        for subckt, kind, params in parse_tubelib(TUBELIB):
            if subckt != name:
                continue
            if kind == "TriodeK":
                # the library divides E1^Ex by Kg1, the canonical form 2 E1^Ex
                p = (params["MU"], params["EX"], 2.0 * params["KG1"], params["KP"], params["KVB"])
                return (lambda ua, ug1, ug2: _koren_ia(ua, ug1, *p) * _MA,
                        dict(zip(_SET, p)))
            fields = extract_reefman_params(kind, params)
            model = ReefmanModel(name=name, topology=TOPOLOGY_PENTODE, reefman=ReefmanParams(**fields))
            # its Kvb is no knee: the knee of a Koren pentode starts at its default
            return (lambda ua, ug1, ug2: model.ia_array(ua, ug1, ug2),
                    {key: fields[key] for key in ("mu", "ex", "kp")})
        raise KeyError(f"{name} is not in {library}")
    text = _im_blocks()[name]
    mu, ex, kg1, kp, kvb = (_im_value(text, key) for key in ("MU", "EX", "KG1", "KP", "KVB"))
    vct = _im_value(text, "VCT") or 0.0
    start = dict(zip(_SET, (mu, ex, kg1, kp, kvb)))
    if re.search(r"SQRT\(KVB", text, re.I):
        return lambda ua, ug1, ug2: _koren_ia(ua, ug1 + vct, mu, ex, kg1, kp, kvb) * _MA, start
    if re.search(r"TANH", text, re.I):
        # the knee of this library: 1.57 tanh(2 Ua / (pi Kvb)) for arctan(Ua / Kvb)
        def tanh_knee(ua: np.ndarray, ug1: np.ndarray, ug2: np.ndarray) -> np.ndarray:
            flat = _koren_ia_pentode(np.full_like(ua, 1e9), ug1, ug2, mu, ex, kg1, kp, kvb)
            return flat * np.tanh(2.0 * ua / (math.pi * kvb)) * _MA
        return tanh_knee, start
    return lambda ua, ug1, ug2: _koren_ia_pentode(ua, ug1, ug2, mu, ex, kg1, kp, kvb) * _MA, start


# ── the sheet ──────────────────────────────────────────────────────────────

def sheet_points(recipe: Recipe) -> List[SheetPoint]:
    """The static points of the named documents, from the cathode."""
    tube = catalogue().tubes[recipe.tube]
    topology = _topology(recipe)
    points: List[SheetPoint] = []
    for mode in tube.modes:
        if mode.circuit != MODE_CIRCUIT_SINGLE or not mode.source.doc.startswith(recipe.docs):
            continue
        tied = mode.connection == TOPOLOGY_TRIODE_CONNECTED
        if (mode.connection == TOPOLOGY_TRIODE) != (topology == TOPOLOGY_TRIODE):
            continue
        v = mode.values
        if v.get("ua") is None or v.get("ia") is None:
            continue
        if topology == TOPOLOGY_PENTODE and not tied and v.get("ug2") is None:
            continue
        rk = v.get("rk")
        drop = rk * (v["ia"] + (v.get("ig2") or 0.0)) / _MA if rk else 0.0
        if recipe.common_cathode_resistor:
            drop *= 2.0
        ug1 = v["ug1"] if v.get("ug1") is not None else -drop
        if v.get("ug1") is None and not rk:
            continue
        # (the catalogue has worked some of them out already)
        raised = drop if "ua" not in mode.computed and (
            mode.source.doc.startswith(_FROM_GROUND) or _SUPPLY_NOTE in mode.note) else 0.0
        ua = v["ua"] - raised
        ug2 = ua if tied else (v["ug2"] - raised if v.get("ug2") is not None else 0.0)
        points.append(SheetPoint(ua, ug1, ug2, v["ia"], None if tied else v.get("ig2"),
                                 v.get("s"), v.get("ri"), v.get("mu"), tied))
    if not points:
        raise ValueError(f"{recipe.key}: no static point in {recipe.docs}")
    return points


def _topology(recipe: Recipe) -> str:
    if recipe.key.endswith("_" + TOPOLOGY_PENTODE) or recipe.key.endswith("_" + TOPOLOGY_TRIODE):
        return recipe.key.rsplit("_", 1)[1]
    kinds = {mode.connection for mode in catalogue().tubes[recipe.tube].modes}
    return TOPOLOGY_TRIODE if kinds == {TOPOLOGY_TRIODE} else TOPOLOGY_PENTODE


# ── the set at a point ─────────────────────────────────────────────────────

def _ia(p: Sequence[float], topology: str, ua: np.ndarray, ug1: np.ndarray,
        ug2: np.ndarray) -> np.ndarray:
    """Anode current, mA, of (mu, ex, kg1, kp, kvb)."""
    if topology == TOPOLOGY_TRIODE:
        return _koren_ia(ua, ug1, *p) * _MA
    return _koren_ia_pentode(ua, ug1, ug2, *p) * _MA


def values_at(p: Sequence[float], topology: str, point: SheetPoint,
              kg2: Optional[float] = None) -> Dict[str, float]:
    """Ia, S, mu (and Ig2) of a set at a sheet point; of a tied pentode the
    current of the anode and the screen together."""
    def total(ua: float, ug1: float) -> float:
        ug2 = ua if point.tied else point.ug2
        ia = float(_ia(p, topology, np.float64(ua), np.float64(ug1), np.float64(ug2)))
        if point.tied and kg2:
            ia += float(_koren_ig2_pentode(np.float64(ug1), np.float64(ug2), p[0], p[1], kg2)) * _MA
        return ia

    s = ((total(point.ua, point.ug1 + _STEP_UG1_V) - total(point.ua, point.ug1 - _STEP_UG1_V))
         / (2.0 * _STEP_UG1_V))
    g = ((total(point.ua + _STEP_UA_V, point.ug1) - total(point.ua - _STEP_UA_V, point.ug1))
         / (2.0 * _STEP_UA_V))
    out = {"ia": total(point.ua, point.ug1), "s": s, "ri": 1.0 / g if g > 0 else math.inf}
    out["mu"] = out["s"] * out["ri"]
    if kg2 and not point.tied:
        out["ig2"] = float(_koren_ig2_pentode(np.float64(point.ug1), np.float64(point.ug2),
                                              p[0], p[1], kg2)) * _MA
    return out


# ── the fit ────────────────────────────────────────────────────────────────

def _shape_grid(recipe: Recipe, points: Sequence[SheetPoint], topology: str,
                curve: Curve) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(Ua, Ug1, Ug2, Ia) of the library model over the region the sheet
    points live in, down to cutoff and up to a multiple of their current."""
    own = [pt for pt in points if not pt.tied] or list(points)
    ua0 = max(pt.ua for pt in own)
    ug1_low = 1.8 * min(pt.ug1 for pt in own)
    if ug1_low > -1.0:
        ug1_low = -1.0 - ua0 / 100.0
    levels = [0.0] if topology == TOPOLOGY_TRIODE else \
        [own[0].ug2 * share for share in _UG2_SHARES]
    ua, ug1, ug2 = (np.array(column, dtype=float) for column in zip(*(
        (ua0 * share, level, screen) for screen in levels
        for level in np.linspace(ug1_low, 0.0, _UG1_STEPS) for share in _UA_SHARES)))
    ia = np.asarray(curve(ua, ug1, ug2), dtype=float)
    ceiling = _CURRENT_CEILING * max(pt.ia for pt in own)
    keep = (ia > 0.0) & (ia < ceiling)
    return ua[keep], ug1[keep], ug2[keep], ia[keep]


def refit(recipe: Recipe) -> Dict[str, float]:
    """The Koren set of a recipe, rounded to the digits it is stored with."""
    topology = _topology(recipe)
    points = sheet_points(recipe)
    nominal = points[0]
    triode = topology == TOPOLOGY_TRIODE
    if recipe.screen_only:
        stored = lookup_tube(recipe.key).koren
        kept = {key: getattr(stored, key) for key in _SET}
        return {**kept, "kg2": _rounded(_kg2(recipe, points, stored.mu, stored.ex))}

    residual_parts: List[Callable[[np.ndarray, np.ndarray], np.ndarray]] = []

    def sheet_part(p: np.ndarray, extra: np.ndarray) -> np.ndarray:
        out = []
        for pt in points:
            got = values_at(p, topology, pt)
            sigma = _SIGMA_TIED if pt.tied else _SIGMA_IA
            if len(points) > 1 and pt is not nominal:
                sigma = max(sigma, _SIGMA_TIED)
            out.append(math.log(max(got["ia"], 1e-6) / pt.ia) / sigma)
            if pt.s:
                out.append(math.log(max(got["s"], 1e-6) / pt.s) / _SIGMA_S)
            if triode and (pt.mu or (pt.ri and pt.s)):
                out.append(math.log(max(got["mu"], 1e-6) / (pt.mu or pt.ri * pt.s)) / _SIGMA_MU)
        return np.array(out)

    residual_parts.append(sheet_part)
    start = dict(_PENTODE_START)
    if recipe.shape is not None:
        curve, own = library_model(*recipe.shape)
        start.update(own)
        ua, ug1, ug2, ia = _shape_grid(recipe, points, topology, curve)
        weight = math.sqrt(_SHAPE_WEIGHT / len(ia))

        def shape_part(p: np.ndarray, extra: np.ndarray) -> np.ndarray:
            level = math.exp(extra[0])
            want = ia * level
            got = _ia(p, topology, ua, ug1, ug2)
            return weight * (got - want) / (_SIGMA_SHAPE * (want + _SHAPE_FLOOR * nominal.ia))

        residual_parts.append(shape_part)
    if recipe.curves:
        cua, cug1, cug2, cia = (np.array(c, dtype=float) for c in zip(*recipe.curves))

        def curve_part(p: np.ndarray, extra: np.ndarray) -> np.ndarray:
            got = _ia(p, topology, cua, cug1, cug2)
            return (got - cia) / (_SIGMA_CURVE * (cia + _SHAPE_FLOOR * nominal.ia))

        residual_parts.append(curve_part)

    def unpack(x: np.ndarray) -> np.ndarray:
        return np.exp(x[:5])

    # Kvb within what the fits of the program take as a start
    lo = np.log([1.0, _EX_MIN, 1.0, 2.0,
                 _TRIODE_KVB_MIN if triode else 1.0]).tolist() + [-4.0]
    hi = np.log([300.0, _EX_MAX, 1e6, 3000.0,
                 _TRIODE_KVB_MAX if triode else 120.0]).tolist() + [4.0]
    x0 = np.clip(np.log([max(start[key], 1e-3) for key in _SET]).tolist() + [0.0], lo, hi)
    pull = np.array([1.0 / _SIGMA_START[key] if key in _SIGMA_START else 0.0
                     for key in _SET] + [0.2])

    def residuals(x: np.ndarray) -> np.ndarray:
        p = unpack(x)
        parts = [part(p, x[5:]) for part in residual_parts]
        # a weak pull to the start keeps what the data do not say in place
        parts.append((x - x0) * pull)
        return np.concatenate(parts)

    best = None
    for kp_scale in (1.0, 0.4, 2.5):
        seed = x0.copy()
        seed[3] += math.log(kp_scale)
        fit = least_squares(residuals, np.clip(seed, lo, hi), bounds=(lo, hi), max_nfev=4000)
        if best is None or fit.cost < best.cost:
            best = fit
    mu, ex, kg1, kp, kvb = unpack(best.x)
    out = {"mu": mu, "ex": ex, "kg1": kg1, "kp": kp, "kvb": kvb}
    if not triode:
        out["kg2"] = _kg2(recipe, points, mu, ex)
    return {key: _rounded(value) for key, value in out.items()}


def screen_readings(recipe: Recipe, points: Sequence[SheetPoint],
                    ) -> List[Tuple[float, float, float]]:
    """(Ug1, Ug2, Ig2) of every screen current known of a tube: printed at
    the static points, named by the recipe where the sheet prints none,
    read off its curve."""
    own = [pt for pt in points if not pt.tied]
    given = [(pt.ug1, pt.ug2, pt.ig2) for pt in own if pt.ig2]
    if not given and recipe.screen_ma:
        given = [(own[0].ug1, own[0].ug2, recipe.screen_ma)]
    return given + [(ug1, ug2, ig2) for _, ug1, ug2, ig2 in recipe.screen_curve]


def _kg2(recipe: Recipe, points: Sequence[SheetPoint], mu: float, ex: float) -> float:
    """The geometric mean of the Kg2 each known screen current asks for."""
    given = screen_readings(recipe, points)
    if not given:
        raise ValueError(f"{recipe.key}: the sheet gives no screen current and the recipe names none")
    asked = [max(ug1 + ug2 / mu, 1e-6) ** ex / ig2 * _MA for ug1, ug2, ig2 in given]
    return math.exp(sum(map(math.log, asked)) / len(asked))


def _rounded(value: float) -> float:
    return float(f"{value:.{_DIGITS}g}")


def refit_dempwolf(recipe: DempwolfRecipe) -> DempwolfModel:
    """The Dempwolf model of a recipe."""
    shape = load_reefman_model(recipe.key)
    level = next(pt for pt in sheet_points(Recipe(recipe.key, recipe.key, recipe.docs))
                 if not pt.tied and pt.ig2)
    k_ia = level.ia / shape.ia(level.ua, level.ug1, level.ug2)
    k_ig2 = level.ig2 / shape.ig2(level.ua, level.ug1, level.ug2)
    ua_levels = [*range(10, 121, 10), *range(140, int(recipe.ua_top) + 1, 30)]
    points = []
    for ug2 in recipe.ug2_levels:
        for ug1 in _SCAN_UG1:
            for ua in ua_levels:
                ia = k_ia * shape.ia(ua, ug1, ug2)
                ig2 = k_ig2 * shape.ig2(ua, ug1, ug2)
                if (_SCAN_IA_MA[0] <= ia <= _SCAN_IA_MA[1] and ia * ua / _MA <= _SCAN_PA_W
                        and ig2 * ug2 / _MA <= _SCAN_PG2_W):
                    points.append({"ua": float(ua), "ug1": ug1, "ug2": ug2, "ia": ia, "ig2": ig2})
    return fit_dempwolf(points, TOPOLOGY_PENTODE).model


def _report_dempwolf() -> None:
    for recipe in DEMPWOLF_RECIPES:
        points = sheet_points(Recipe(recipe.key, recipe.key, recipe.docs))
        for label, model in (("now", load_dempwolf_model(recipe.key)),
                             ("refit", refit_dempwolf(recipe))):
            stored = {name: _rounded(value) for name, value in vars(model.dempwolf).items()
                      if value is not None}
            print(f"== {recipe.key} {label}: {json.dumps(stored)}")
            for pt in points:
                if pt.tied:
                    continue
                s = ((model.ia(pt.ua, pt.ug1 + _STEP_UG1_V, pt.ug2)
                      - model.ia(pt.ua, pt.ug1 - _STEP_UG1_V, pt.ug2)) / (2.0 * _STEP_UG1_V))
                print(f"      {pt.ua:.0f}/{pt.ug2:.0f}/{pt.ug1:.2f}: "
                      f"Ia x{model.ia(pt.ua, pt.ug1, pt.ug2) / pt.ia:.2f}"
                      + (f" s x{s / pt.s:.2f}" if pt.s else "")
                      + (f" ig2 x{model.ig2(pt.ua, pt.ug1, pt.ug2) / pt.ig2:.2f}" if pt.ig2 else ""))


# ── the report ─────────────────────────────────────────────────────────────

def _against(p: Dict[str, float], topology: str, points: Sequence[SheetPoint]) -> List[str]:
    values = [p[key] for key in ("mu", "ex", "kg1", "kp", "kvb")]
    rows = []
    for pt in points:
        got = values_at(values, topology, pt, p.get("kg2"))
        cells = [f"Ia {got['ia']:.3g}/{pt.ia:g} x{got['ia'] / pt.ia:.2f}"]
        for name, want in (("s", pt.s), ("ig2", pt.ig2)):
            if want and name in got:
                cells.append(f"{name} x{got[name] / want:.2f}")
        if topology == TOPOLOGY_TRIODE and (pt.mu or pt.ri):
            want = pt.mu or pt.ri * (pt.s or got["s"])
            cells.append(f"mu x{got['mu'] / want:.2f}")
        rows.append(f"{pt.ua:.0f}/{pt.ug2:.0f}/{pt.ug1:.2f}{' tied' if pt.tied else ''}: " + " ".join(cells))
    return rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("keys", nargs="*", help="only these sets")
    parser.add_argument("--json", action="store_true", help="print the new sets as JSON lines")
    parser.add_argument("--dempwolf", action="store_true", help="the Dempwolf sets instead")
    args = parser.parse_args(argv)
    if args.dempwolf:
        _report_dempwolf()
        return 0
    unknown = set(args.keys) - {recipe.key for recipe in RECIPES}
    if unknown:
        parser.error(f"no recipe for {sorted(unknown)}")
    for recipe in RECIPES:
        if args.keys and recipe.key not in args.keys:
            continue
        new = refit(recipe)
        if args.json:
            print(json.dumps({recipe.key: new}))
            continue
        topology, points = _topology(recipe), sheet_points(recipe)
        ref = lookup_tube(recipe.key)
        print(f"== {recipe.key} ({topology}), shape {recipe.shape}")
        if ref is not None and ref.koren is not None and ref.topology == topology:
            old = {k: v for k, v in vars(ref.koren).items() if v is not None}
            print(f"   {ref.name} now: {old}")
            for row in _against(old, topology, points):
                print("     ", row)
        print(f"   refit: {new}")
        for row in _against(new, topology, points):
            print("     ", row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
