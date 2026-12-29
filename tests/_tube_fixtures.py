"""A small world for the tube reference window tests.

A synthetic catalogue on the shipped socket panel, with real model names
so that the reference models are found: a pentode on a panel socket with
names of three origins and a pin-compatible tube that borrows its model,
a dual triode with two heater options, a dual triode with a common
cathode on the external connector, two directly heated triodes for
calculation only (one the tester can take, one it cannot) and a tester
entry the catalogue does not describe yet. Built so that each filter of
the window keeps a different set of rows.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from lm19.config import LampConfig, LampNominal, LampRange
from lm19.constants import TOPOLOGY_PENTODE, TOPOLOGY_TRIODE, TOPOLOGY_TRIODE_CONNECTED
from lm19.tube_bases import BASE_NOVAL, BASE_OCTAL, BASE_UX4
from lm19.tube_catalog import (
    ELECTRODE_ANODE as A,
    ELECTRODE_CATHODE as K,
    ELECTRODE_FILAMENT as F,
    ELECTRODE_FREE as NC,
    ELECTRODE_GRID1 as G1,
    ELECTRODE_GRID2 as G2,
    ELECTRODE_GRID3 as G3,
    ELECTRODE_HEATER as H,
    ELECTRODE_HEATER_TAP as HCT,
    ELECTRODE_INTERNAL as IC,
    KIND_DIRECT_HEATED_TRIODE,
    KIND_DUAL_TRIODE,
    KIND_PENTODE,
    MODE_CIRCUIT_SINGLE,
    MODE_CLASS_A,
    MODE_CLASS_A1,
    ORIGIN_EUROPE,
    ORIGIN_SOVIET,
    ORIGIN_UK,
    ORIGIN_US,
    RELATION_EQUIVALENT,
    RELATION_PIN_COMPATIBLE,
    RELATION_VARIANT,
    SECTION_FIRST,
    SECTION_SECOND,
    SECTION_SEPARATOR,
    Catalogue,
    panel,
    parse_catalogue,
)

SOURCE = {"url": "https://example.invalid/sheet.pdf", "page": 2, "doc": "Sheet 1969"}
LIMITS = {"ua_max": 300.0, "uh_max": 15.0, "ih_max": 2.5}
SOVIET_6P14P = "6" + chr(0x41F) + "14" + chr(0x41F)
COUNTS = {"EL84": (34, 71), "ECC82": (0, 2)}


def sec(code: str, section: str) -> str:
    return f"{code}{SECTION_SEPARATOR}{section}"


def catalogue_dict() -> dict:
    noval_pentode = {"1": [IC], "2": [G1], "3": [K, G3], "4": [H], "5": [H], "6": [IC],
                     "7": [A], "8": [IC], "9": [G2]}
    return {
        "_schema_version": 1,
        "search": {"transliteration": {chr(0x43F): "p"}, "lookalike": {}},
        "basings": {
            "9CVX": {"base": BASE_NOVAL, "source": SOURCE, "pins": noval_pentode},
            "9AX": {"base": BASE_NOVAL, "source": SOURCE, "cross_check": SOURCE,
                    "pins": {"1": [sec(A, SECTION_FIRST)], "2": [sec(G1, SECTION_FIRST)],
                             "3": [sec(K, SECTION_FIRST)], "4": [H], "5": [H],
                             "6": [sec(A, SECTION_SECOND)], "7": [sec(G1, SECTION_SECOND)],
                             "8": [sec(K, SECTION_SECOND)], "9": [HCT]}},
            "8SX": {"base": BASE_OCTAL, "source": SOURCE, "cross_check": SOURCE,
                    "pins": {"1": [NC], "2": [sec(A, SECTION_FIRST)],
                             "3": [sec(G1, SECTION_FIRST)], "4": [sec(G1, SECTION_SECOND)],
                             "5": [sec(A, SECTION_SECOND)], "6": [K], "7": [H], "8": [H]}},
            "4DX": {"base": BASE_UX4, "source": SOURCE,
                    "pins": {"1": [F], "2": [A], "3": [G1], "4": [F]}},
        },
        "tubes": {
            "EL84": {"kind": KIND_PENTODE, "basing": "9CVX",
                     "heater": [{"uh": 6.3, "ih": 0.76, "between": [[4], [5]]}],
                     "names": [{"name": "6BQ5", "relation": RELATION_EQUIVALENT,
                                "origin": ORIGIN_US},
                               {"name": SOVIET_6P14P, "relation": RELATION_EQUIVALENT,
                                "origin": ORIGIN_SOVIET},
                               {"name": "N709", "relation": RELATION_EQUIVALENT,
                                "origin": ORIGIN_UK},
                               {"name": "6BQ5A", "relation": RELATION_VARIANT}],
                     "related": [{"tube": "6P18X", "relation": RELATION_PIN_COMPATIBLE}],
                     "modes": [{"class": MODE_CLASS_A, "circuit": MODE_CIRCUIT_SINGLE,
                                "connection": TOPOLOGY_PENTODE, "ua": 250, "ug2": 250,
                                "ug1": -7.3, "rk": 135, "ia": 48, "ig2": 5.5, "s": 11.3,
                                "ri": 38, "mu": 19, "ra": 5200, "pout": 5.7, "thd": 10,
                                "source": SOURCE},
                               {"class": MODE_CLASS_A, "circuit": MODE_CIRCUIT_SINGLE,
                                "connection": TOPOLOGY_TRIODE_CONNECTED, "ua": 250,
                                "ug1": -9.2, "rk": 270, "ia": 34, "computed": ["ug1"],
                                "source": SOURCE}],
                     "tester": {"EL84": None}, "model": "EL84"},
            "6P18X": {"kind": KIND_PENTODE, "basing": "9CVX",
                      "heater": [{"uh": 6.3, "ih": 0.9, "between": [[4], [5]]}],
                      "related": [{"tube": "EL84", "relation": RELATION_PIN_COMPATIBLE}],
                      "tester": {"6P18X": None}, "model": "EL84"},
            "12AU7": {"kind": KIND_DUAL_TRIODE, "basing": "9AX",
                      "heater": [{"uh": 6.3, "ih": 0.3, "between": [[9], [4, 5]]},
                                 {"uh": 12.6, "ih": 0.15, "between": [[4], [5]]}],
                      "names": [{"name": "ECC82", "relation": RELATION_EQUIVALENT,
                                 "origin": ORIGIN_EUROPE}],
                      "tester": {"ECC82": None}, "model": "12AU7"},
            "6SC7X": {"kind": KIND_DUAL_TRIODE, "basing": "8SX",
                      "heater": [{"uh": 6.3, "ih": 0.3, "between": [[7], [8]]}],
                      "tester": {"6SC7": None}, "model": "6SC7"},
            "BIGDHT": {"kind": KIND_DIRECT_HEATED_TRIODE, "basing": "4DX",
                       "heater": [{"uh": 10.0, "ih": 3.25, "between": [[1], [4]]}],
                       "modes": [{"class": MODE_CLASS_A1, "circuit": MODE_CIRCUIT_SINGLE,
                                  "connection": TOPOLOGY_TRIODE, "ua": 1250, "ug1": -150,
                                  "ia": 75, "source": SOURCE}]},
            "SMALLDHT": {"kind": KIND_DIRECT_HEATED_TRIODE, "basing": "4DX",
                         "heater": [{"uh": 2.5, "ih": 2.5, "between": [[1], [4]]}],
                         "modes": [{"class": MODE_CLASS_A1, "circuit": MODE_CIRCUIT_SINGLE,
                                    "connection": TOPOLOGY_TRIODE, "ua": 250, "ug1": -45,
                                    "ia": 60, "source": SOURCE}],
                         "model": "2A3"},
        },
    }


def world_catalogue() -> Catalogue:
    return parse_catalogue(catalogue_dict())


def lamp(entry: str, *, socket: str, topology: str = TOPOLOGY_PENTODE, uh: float = 6.3,
         anodes: int = 1, ua: float = 250.0, ug1: float = -7.3, ug2: float = 250.0,
         ia: float = 48.0, ig2: float = 5.5, s: float = 11.0, r: float = 40.0,
         k: float = 19.0, pa: Optional[float] = 12.0,
         tied: Optional[LampNominal] = None) -> LampConfig:
    span = LampRange(0.0, 1.0, 1.0)
    return LampConfig(tube_type=entry, socket=socket, anodes=anodes, warmup_s=120,
                      topology=topology, uh=uh, ih=0.0, ug1=ug1, ua=ua, ia=ia, ug2=ug2,
                      ig2=ig2, s=s, r=r, k=k, ranges={"ua": span, "ug1": span, "ug2": span},
                      limits={}, pa_max=pa, ua_max_limit=300.0, ia_max_limit=65.0,
                      triode_connected=tied)


TIED_EL84 = LampNominal(ua=250.0, ug1=-9.2, ug2=0.0, ia=34.0, ig2=0.0, s=0.0, r=0.0, k=0.0)


def world_lamps() -> List[LampConfig]:
    return [
        lamp("EL84", socket="B", tied=TIED_EL84),
        lamp("6P18X", socket="B", ua=170.0, ug1=-12.5, ug2=170.0, ia=70.0, ig2=5.0, s=10.0,
             r=23.0, k=8.0),
        lamp("ECC82", socket="G", topology=TOPOLOGY_TRIODE, uh=12.6, anodes=2, ug1=-8.5,
             ug2=0.0, ia=10.5, ig2=0.0, s=2.2, r=7.7, k=17.0, pa=2.75),
        lamp("6SC7", socket="J", topology=TOPOLOGY_TRIODE, anodes=2, ug1=-2.0, ug2=0.0,
             ia=2.0, ig2=0.0, s=1.325, r=53.0, k=70.0, pa=1.2),
        lamp("ECC83", socket="G", topology=TOPOLOGY_TRIODE, anodes=2, ug1=-2.0, ug2=0.0,
             ia=1.2, ig2=0.0, s=1.6, r=62.5, k=100.0, pa=1.0),
    ]


def world_data(datasheets: Path):
    """The reference data of the window over this world."""
    from app.tube_browser import ReferenceData
    from lm19.tube_reference import build_records
    cat = world_catalogue()
    return ReferenceData(records=tuple(build_records(world_lamps(), cat, dict(COUNTS))),
                         tables=cat.search, panel=panel(), limits=dict(LIMITS),
                         datasheets=datasheets, problems=())


def keys_sorted() -> List[str]:
    return sorted(["EL84", "6P18X", "ECC82", "6SC7", "ECC83", "BIGDHT", "SMALLDHT"],
                  key=str.casefold)
