"""Rows of the tube reference: joining, modes, wiring, neighbours, filters.

The catalogue here is synthetic and small; the tester cards are built
with ``LampConfig`` directly. The user's measurement folders are never
read: the stores are pointed at a temporary folder.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Dict, List, Optional

import pytest

from lm19 import tube_catalog
from lm19.config import LampConfig, LampNominal, LampRange
from lm19.constants import (
    MODEL_TYPE_KOREN,
    MODEL_TYPE_REEFMAN,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
)
from lm19.io_utils import write_json
from lm19.tube_bases import BASE_B7G, BASE_JUMBO4, BASE_NOVAL
from lm19.tube_catalog import (
    ELECTRODE_ANODE as A,
    ELECTRODE_CATHODE as K,
    ELECTRODE_FILAMENT as F,
    ELECTRODE_GRID1 as G1,
    ELECTRODE_GRID2 as G2,
    ELECTRODE_GRID3 as G3,
    ELECTRODE_HEATER as H,
    ELECTRODE_FREE as NC,
    ELECTRODE_INTERNAL as IC,
    ELECTRODE_SHIELD as S,
    KIND_DIRECT_HEATED_TRIODE,
    KIND_DUAL_BEAM_TETRODE,
    KIND_DUAL_TRIODE,
    KIND_PENTODE,
    MODE_CIRCUIT_SINGLE,
    MODE_CLASS_A,
    RELATION_EQUIVALENT,
    RELATION_PIN_COMPATIBLE,
    RELATION_SIMILAR,
    SECTION_FIRST,
    SECTION_SECOND,
    SECTION_SEPARATOR,
    SIGNAL_A1,
    SIGNAL_A2,
    SIGNAL_G1,
    SIGNAL_G2,
    SIGNAL_H1,
    SIGNAL_H2,
    SIGNAL_K,
    SIGNAL_SCREEN,
    Panel,
    PanelSocket,
    PinElectrode,
    cap_pin,
    parse_catalogue,
)
from lm19.tube_reference import (
    BEYOND_GRID_VOLTS,
    BEYOND_HEATER_AMPS,
    BEYOND_PLATE_AMPS,
    BEYOND_PLATE_VOLTS,
    BEYOND_SCREEN_VOLTS,
    CARD_BOTH_SYSTEMS,
    CARD_SCREEN_COMMON,
    GROUP_DUAL_TRIODES,
    GROUP_PENTODES,
    GROUP_TRIODES,
    HEATER_12V6,
    HEATER_6V3,
    HEATER_OTHER,
    HEATER_SERIES,
    MODE_ROW_SHEET,
    MODE_ROW_TESTER,
    MODE_ROW_TESTER_TRIODE,
    PINOUT_FITS_SOCKET,
    PINOUT_MISFITS_SOCKET,
    PINOUT_ONE_SOURCE,
    PINOUT_TWO_SOURCES,
    PINOUT_UNKNOWN,
    BeyondTester,
    RecordFilter,
    build_records,
    card_note,
    count_user_records,
    differing_values,
    external_wiring,
    heater_class,
    kind_group,
    linked_tubes,
    local_datasheets,
    mode_rows,
    passes,
    pinout_verdict,
    sheet_twin,
    similar_records,
    table_values,
    anode_pins_of_tester,
    fits_the_tester,
    user_scan_files,
)

SOURCE = {"url": "https://example.invalid/sheet.pdf", "page": 2, "doc": "sheet"}
LIMITS = {"ua_max": 300.0, "uh_max": 15.0, "ih_max": 2.5}


def _sec(code: str, section: str) -> str:
    return f"{code}{SECTION_SEPARATOR}{section}"


def _catalogue():
    return parse_catalogue(_raw_catalogue())


def _raw_catalogue() -> dict:
    return {
        "_schema_version": 1,
        "search": {},
        "basings": {
            "PEN9": {"base": BASE_NOVAL, "source": SOURCE,
                     "pins": {"1": [IC], "2": [G1], "3": [K, G3], "4": [H],
                              "5": [H], "6": [IC], "7": [A], "8": [IC], "9": [G2]}},
            "DHT4": {"base": BASE_JUMBO4, "source": SOURCE,
                     "pins": {"1": [F], "2": [A], "3": [G1], "4": [F]}},
            "DUO7": {"base": BASE_B7G, "source": SOURCE, "cross_check": SOURCE,
                     "pins": {"1": [_sec(A, SECTION_FIRST)],
                              "2": [_sec(A, SECTION_SECOND)],
                              "3": [H], "4": [H],
                              "5": [_sec(G1, SECTION_FIRST)],
                              "6": [_sec(G1, SECTION_SECOND)], "7": [K]}},
        },
        "tubes": {
            "PEN": {"kind": KIND_PENTODE, "basing": "PEN9",
                    "heater": [{"uh": 6.3, "ih": 0.76, "between": [[4], [5]]}],
                    "names": [{"name": "PEN-B", "relation": RELATION_EQUIVALENT}],
                    "modes": [{"class": MODE_CLASS_A, "circuit": MODE_CIRCUIT_SINGLE,
                               "connection": TOPOLOGY_PENTODE, "ua": 250, "ug2": 250,
                               "ug1": -7.3, "ia": 48, "s": 11.3, "ri": 38, "mu": 19,
                               "source": SOURCE}],
                    "tester": {"PEN": None},
                    "model": "EL84"},
            "PCOPY": {"kind": KIND_PENTODE, "basing": "PEN9",
                      "heater": [{"uh": 6.3, "ih": 0.82, "between": [[4], [5]]}],
                      "tester": {"PCOPY": None},
                      "model": "PEN"},
            "DUO": {"kind": KIND_DUAL_TRIODE, "basing": "DUO7",
                    "heater": [{"uh": 6.3, "ih": 0.45, "between": [[3], [4]]}],
                    "tester": {"DUO": None, "DUO_1": SECTION_FIRST}},
            "BIG": {"kind": KIND_DIRECT_HEATED_TRIODE, "basing": "DHT4",
                    "heater": [{"uh": 10.0, "ih": 3.25, "between": [[1], [4]]}],
                    "modes": [{"class": MODE_CLASS_A, "circuit": MODE_CIRCUIT_SINGLE,
                               "connection": TOPOLOGY_TRIODE, "ua": 1250, "ia": 75,
                               "source": SOURCE}],
                    "model": "845"},
        },
    }


def _lamp(entry: str, *, topology: str = TOPOLOGY_PENTODE, uh: float = 6.3,
          ih: float = 0.0, anodes: int = 1, s: float = 11.0, r: float = 40.0,
          k: float = 19.0, pa: Optional[float] = 12.0, socket: str = "B",
          tied: Optional[LampNominal] = None,
          anode_default: Optional[int] = None) -> LampConfig:
    span = LampRange(0.0, 1.0, 1.0)
    return LampConfig(tube_type=entry, socket=socket, anodes=anodes, warmup_s=0,
                      topology=topology, uh=uh, ih=ih, ug1=-7.3, ua=250.0, ia=48.0,
                      ug2=250.0, ig2=5.5, s=s, r=r, k=k,
                      ranges={"ua": span, "ug1": span, "ug2": span}, limits={},
                      pa_max=pa, triode_connected=tied, anode_default=anode_default)


def _records(lamps: List[LampConfig], counts=None):
    return {r.key: r for r in build_records(lamps, _catalogue(), counts)}


PANEL = Panel(name="P", source=None, sockets={
    "B": PanelSocket("B", BASE_NOVAL, {2: SIGNAL_G1, 3: SIGNAL_K, 4: SIGNAL_H1,
                                       5: SIGNAL_H2, 7: SIGNAL_A1, 9: SIGNAL_G2},
                     {}, 1.0, 0.0),
    "I": PanelSocket("I", BASE_NOVAL, {1: SIGNAL_A1, 3: SIGNAL_A1, 6: SIGNAL_A2},
                     {}, 5.0, 0.5)},
    external_letter="J",
    external_signals=(SIGNAL_A2, SIGNAL_A1, SIGNAL_G2, SIGNAL_SCREEN, SIGNAL_G1,
                      SIGNAL_K, SIGNAL_H1, SIGNAL_H2),
    problems=())


class TestBuildRecords:
    def test_a_described_entry_takes_names_kind_and_model_from_the_catalogue(self):
        rows = _records([_lamp("PEN")])
        pen = rows["PEN"]
        assert pen.names == ("PEN-B",)
        assert pen.kind == KIND_PENTODE and pen.base == BASE_NOVAL
        assert pen.model == "EL84" and pen.model_borrowed_from is None
        assert set(pen.models) >= {MODEL_TYPE_KOREN, MODEL_TYPE_REEFMAN}

    def test_a_model_that_is_another_catalogue_tube_is_called_borrowed(self):
        rows = _records([_lamp("PCOPY")])
        assert rows["PCOPY"].model_borrowed_from == "PEN"

    def test_links_hold_both_ways_own_ones_first_each_tube_once(self):
        raw = _raw_catalogue()
        tubes = raw["tubes"]
        tubes["PEN"]["related"] = [{"tube": "DUO", "relation": RELATION_SIMILAR}]
        tubes["DUO"]["related"] = [{"tube": "PEN", "relation": RELATION_PIN_COMPATIBLE}]
        tubes["PCOPY"]["related"] = [{"tube": "PEN", "relation": RELATION_PIN_COMPATIBLE}]
        tubes["BIG"]["related"] = [{"tube": "PEN", "relation": RELATION_SIMILAR},
                                   {"tube": "DUO", "relation": RELATION_PIN_COMPATIBLE}]
        cat = parse_catalogue(raw)
        listed = list(cat.tubes.values())
        # PEN's own link keeps its relation; the others link back with the
        # relation of their link to PEN, in key order; a tube passed twice
        # (two entries of one tube) is still listed once
        assert linked_tubes(cat.tubes["PEN"], listed + listed) == [
            ("DUO", RELATION_SIMILAR), ("BIG", RELATION_SIMILAR),
            ("PCOPY", RELATION_PIN_COMPATIBLE)]
        assert linked_tubes(cat.tubes["BIG"], listed) == [
            ("PEN", RELATION_SIMILAR), ("DUO", RELATION_PIN_COMPATIBLE)]
        del tubes["BIG"]["related"]
        cat = parse_catalogue(raw)
        assert linked_tubes(cat.tubes["BIG"], list(cat.tubes.values())) == []

    def test_a_reference_only_tube_with_another_tubes_model_says_so_too(self):
        raw = _raw_catalogue()
        raw["tubes"]["RCOPY"] = {"kind": KIND_PENTODE, "basing": "PEN9",
                                 "heater": [{"uh": 6.3, "ih": 0.9, "between": [[4], [5]]}],
                                 "model": "PEN"}
        rows = {r.key: r for r in build_records([_lamp("PEN")], parse_catalogue(raw))}
        assert rows["RCOPY"].reference_only and rows["RCOPY"].model_borrowed_from == "PEN"
        # a model of the model table that is no catalogue tube is the tube's own
        assert rows["BIG"].model == "845" and rows["BIG"].model_borrowed_from is None

    def test_an_entry_not_yet_described_falls_back_to_the_model_table(self):
        ecc83 = _records([_lamp("ECC83", topology=TOPOLOGY_TRIODE, anodes=2)])["ECC83"]
        assert ecc83.tube is None and ecc83.basing is None
        assert ecc83.kind == KIND_DUAL_TRIODE
        assert ecc83.model == "12AX7"
        assert "12AX7" in ecc83.names and "ECC83" not in ecc83.names

    def test_a_tube_no_entry_serves_is_a_reference_only_row(self):
        rows = _records([_lamp("PEN")])
        assert rows["BIG"].reference_only and rows["BIG"].socket == ""
        assert not rows["PEN"].reference_only

    def test_a_section_entry_keeps_its_section(self):
        rows = _records([_lamp("DUO_1", topology=TOPOLOGY_TRIODE)])
        assert rows["DUO_1"].section == SECTION_FIRST

    def test_rows_come_sorted_by_key_ignoring_case(self):
        keys = [r.key for r in build_records([_lamp("pen2"), _lamp("PEN")],
                                             _catalogue())]
        assert keys == sorted(keys, key=str.casefold)

    def test_counts_are_attached(self):
        rows = _records([_lamp("PEN")], counts={"PEN": (34, 71)})
        assert (rows["PEN"].measurements, rows["PEN"].health_records) == (34, 71)


class TestUserRecordCounts:
    def test_the_stores_own_roots_are_counted(self, stores):
        scans = stores / "measurements" / "GU-29"
        scans.mkdir(parents=True)
        for i in range(3):
            (scans / f"s{i}.json").write_text("{}", encoding="utf-8")
        (scans / "note.txt").write_text("x", encoding="utf-8")
        health = stores / "health_measurements" / "GU-29"
        health.mkdir(parents=True)
        (health / "h.json").write_text("{}", encoding="utf-8")
        counts = count_user_records(["GU-29", "EL84"])
        assert counts == {"GU-29": (3, 1), "EL84": (0, 0)}


class TestUserScanFiles:
    def test_they_are_called_as_their_files_say(self, stores):
        """A file name has Latin letters only: two lamps of the user were both
        "_1", a third had no name, and an import the date "import_utd"."""
        folder = stores / "measurements" / "EL84"
        folder.mkdir(parents=True)
        for name, lamp_id, when, called in (
                ("_1__2026-04-02T11_59_43___.json", "\u041b1", "2026-04-02T11:59:43", "\u043f\u043e\u0441\u043b\u0435 10 \u0447"),
                ("_1__2026-04-03T11_59_43___.json", "\u04111", "2026-04-03T11:59:43", 'the "second"'),
                ("L7__import_utd__run.json", "L7", "2026-04-01T10:00:00", "run")):
            write_json(folder / name, {"timestamp": when, "tube_type": "EL84", "lamp_id": lamp_id, "name": called,
                                       "scan": {}, "points": [{"ua": 1.0, "name": "of a point"}] * 500})
        assert [(f.lamp_id, f.when, f.name) for f in user_scan_files("EL84")] == [
            ("\u04111", "2026-04-03 11:59", 'the "second"'),
            ("\u041b1", "2026-04-02 11:59", "\u043f\u043e\u0441\u043b\u0435 10 \u0447"),
            ("L7", "2026-04-01 10:00", "run")]

    def test_a_label_that_cannot_be_read_is_told_by_the_name(self, stores, caplog):
        """One such file in the folder, and the page of the tube was an error of
        the program."""
        folder = stores / "measurements" / "EL84"
        folder.mkdir(parents=True)
        (folder / "L1__2026-04-02T11_59_43__a.json").write_text(
            '{"timestamp": "2026-04-02T11:59:43", "lamp_id": "L\\q1", "name": "a", "points": []}', encoding="utf-8")
        (one,) = user_scan_files("EL84")
        assert (one.lamp_id, one.when, one.name) == ("L1", "2026-04-02 11:59", "a")
        assert "lamp_id is not readable" in caplog.text

    def test_what_a_file_does_not_say_its_name_tells(self, stores):
        folder = stores / "measurements" / "EL84"
        folder.mkdir(parents=True)
        for name in ("L1__2026-04-02T11_59_43__a_b.json", "L2__import_utracer__run.json",
                     "L3__2026-08-01T15_49_30__c.json"):
            (folder / name).write_text("not json at all", encoding="utf-8")
        files = user_scan_files("EL84")
        assert [(f.lamp_id, f.when, f.name) for f in files] == [
            ("L3", "2026-08-01 15:49", "c"), ("L1", "2026-04-02 11:59", "a_b"),
            ("L2", "import_utracer", "run")]

    def test_a_type_without_files_has_none_and_no_folder_is_made(self, stores):
        assert user_scan_files("GU-29") == []
        assert not (stores / "measurements" / "GU-29").exists()


class TestTableAndModes:
    def _pen(self, tied: Optional[LampNominal] = None):
        return _records([_lamp("PEN", tied=tied)])["PEN"]

    def test_the_table_shows_the_card_mode_and_pa(self):
        values = table_values(self._pen())
        assert values["ua"] == 250.0 and values["ug2"] == 250.0
        assert values["ri"] == 40.0 and values["mu"] == 19.0
        assert values["pa_max"] == 12.0

    def test_the_triode_view_shows_the_tied_values_or_nothing(self):
        tied = LampNominal(ua=250.0, ug1=-9.2, ug2=0.0, ia=34.0, ig2=0.0,
                           s=0.0, r=0.0, k=0.0)
        assert table_values(self._pen(), triode_connected=True) == {"pa_max": 12.0}
        with_tied = table_values(self._pen(tied), triode_connected=True)
        assert with_tied == {"ua": 250.0, "ug1": -9.2, "ia": 34.0, "pa_max": 12.0}

    def test_a_triode_is_a_triode_in_either_view(self):
        duo = _records([_lamp("DUO", topology=TOPOLOGY_TRIODE)])["DUO"]
        assert table_values(duo, True) == table_values(duo, False)
        assert "ug2" not in table_values(duo)

    def test_a_zero_bias_is_a_value_and_a_zero_figure_is_none(self):
        at_zero = dataclasses.replace(
            _lamp("DUO", topology=TOPOLOGY_TRIODE, r=0.0), ug1=0.0)
        values = table_values(_records([at_zero])["DUO"])
        assert values["ug1"] == 0.0 and "ri" not in values
        # a card without a mode has no bias either
        empty = dataclasses.replace(at_zero, ua=0.0, ia=0.0)
        assert "ug1" not in table_values(_records([empty])["DUO"])

    def test_the_modes_list_card_then_triode_then_sheet(self):
        tied = LampNominal(ua=250.0, ug1=-9.2, ug2=0.0, ia=34.0, ig2=0.0,
                           s=0.0, r=0.0, k=0.0)
        rows = mode_rows(self._pen(tied))
        assert [r.kind for r in rows] == [MODE_ROW_TESTER, MODE_ROW_TESTER_TRIODE,
                                         MODE_ROW_SHEET]
        assert rows[1].connection == TOPOLOGY_TRIODE_CONNECTED
        assert rows[2].source is not None and rows[2].source.page == 2

    def test_the_sheet_twin_and_the_values_the_card_states_differently(self):
        rows = mode_rows(self._pen())
        twin = sheet_twin(rows)
        assert twin is not None and twin.kind == MODE_ROW_SHEET
        # card S 11 vs sheet 11.3 and Ri 40 vs 38 differ; mu 19 = 19
        assert differing_values(rows[0], twin) == {"s", "ri"}

    def test_the_twin_is_taken_in_the_card_s_own_connection(self):
        rows = mode_rows(self._pen())
        card, sheet = rows[0], rows[-1]
        # the same grid and screen voltages, but the tube triode-connected
        tied = dataclasses.replace(sheet, connection=TOPOLOGY_TRIODE_CONNECTED,
                                   values={**sheet.values, "ia": 34.0})
        assert sheet_twin([card, tied, sheet]) is sheet

    def test_no_twin_when_the_sheet_point_differs(self):
        lamp = _lamp("PEN")
        object.__setattr__(lamp, "ug1", -8.4)
        rows = mode_rows(_records([lamp])["PEN"])
        assert sheet_twin(rows) is None

    @pytest.mark.parametrize("key", ["ua", "ug2", "ug1"])
    def test_a_sheet_mode_off_in_any_one_voltage_is_no_twin(self, key):
        rows = mode_rows(self._pen())
        card, sheet = rows[0], rows[-1]
        off = dataclasses.replace(sheet, values={**sheet.values, key: sheet.values[key] * 1.5})
        assert sheet_twin([card, off]) is None
        assert sheet_twin([card, sheet]) is sheet

    @pytest.mark.parametrize("name", ["s", "ri", "mu", "ia"])
    def test_each_value_compared_is_told_apart_on_its_own(self, name):
        rows = mode_rows(self._pen())
        same = {"s": 11.0, "ri": 40.0, "mu": 19.0, "ia": 48.0}
        card = dataclasses.replace(rows[0], values={**rows[0].values, **same})
        sheet = dataclasses.replace(rows[-1], values={**rows[-1].values, **same,
                                                      name: 2.0 * same[name]})
        assert differing_values(card, sheet) == {name}


class TestWiring:
    def test_a_pinout_on_its_socket_fits(self):
        pen = _records([_lamp("PEN")])["PEN"]
        assert pinout_verdict(pen, PANEL) == (PINOUT_FITS_SOCKET, [])

    def test_a_pinout_the_socket_contradicts_is_named(self):
        verdict, problems = pinout_verdict(_records([_lamp("PEN", socket="I")])["PEN"],
                                           PANEL)
        assert verdict == PINOUT_MISFITS_SOCKET and problems

    def test_off_the_panel_the_sources_decide(self):
        duo = _records([_lamp("DUO", topology=TOPOLOGY_TRIODE, socket="J")])["DUO"]
        assert pinout_verdict(duo, PANEL) == (PINOUT_TWO_SOURCES, [])
        pen = _records([_lamp("PEN", socket="J")])["PEN"]
        assert pinout_verdict(pen, PANEL) == (PINOUT_ONE_SOURCE, [])
        unknown = _records([_lamp("ECC83", topology=TOPOLOGY_TRIODE)])["ECC83"]
        assert pinout_verdict(unknown, PANEL) == (PINOUT_UNKNOWN, [])

    def test_tester_anodes_map_to_their_socket_pins(self):
        rec = _records([_lamp("PEN", socket="I")])["PEN"]
        assert anode_pins_of_tester(rec, PANEL) == {1: (1, 3), 2: (6,)}
        assert anode_pins_of_tester(_records([_lamp("PEN", socket="J")])["PEN"], PANEL) == {}

    def _leads(self, entry: str, **kw) -> Dict[str, tuple]:
        rec = _records([_lamp(entry, socket="J", **kw)])[entry]
        return {lead.signal: lead.pins for lead in external_wiring(rec, PANEL)}

    def test_a_dual_triode_on_the_connector_uses_both_anodes_in_order(self):
        leads = self._leads("DUO", topology=TOPOLOGY_TRIODE, anodes=2)
        assert leads[SIGNAL_A1] == (1,) and leads[SIGNAL_A2] == (2,)
        assert leads[SIGNAL_G1] == (5, 6) and leads[SIGNAL_K] == (7,)
        assert leads[SIGNAL_H1] == (3,) and leads[SIGNAL_H2] == (4,)
        assert leads[SIGNAL_G2] == () and leads[SIGNAL_SCREEN] == ()

    def test_a_one_section_entry_feeds_only_its_section(self):
        leads = self._leads("DUO_1", topology=TOPOLOGY_TRIODE)
        assert leads[SIGNAL_A1] == (1,) and leads[SIGNAL_A2] == ()
        assert leads[SIGNAL_G1] == (5,)

    @pytest.mark.parametrize("measuring, measured_on, other_on", [
        (1, SIGNAL_A1, SIGNAL_A2), (2, SIGNAL_A2, SIGNAL_A1)])
    def test_a_two_anode_card_of_one_section_puts_it_on_the_anode_it_measures_with(
            self, measuring, measured_on, other_on):
        # the cards of the two systems of one tube share an adapter: the
        # measured system on the card's anode, the other on the other anode
        # -- wired otherwise, the card's anode would reach nothing while
        # its screen and grid supplies are on
        leads = self._leads("DUO_1", topology=TOPOLOGY_TRIODE, anodes=2,
                            anode_default=measuring)
        assert leads[measured_on] == (1,) and leads[other_on] == (2,)
        assert leads[SIGNAL_G1] == (5,)

    def test_a_pentode_on_the_connector_uses_its_screen_and_one_anode(self):
        leads = self._leads("PEN")
        assert leads[SIGNAL_A1] == (7,) and leads[SIGNAL_A2] == ()
        assert leads[SIGNAL_G2] == (9,) and leads[SIGNAL_K] == (3,)

    def test_anodes_at_the_top_of_the_bulb_get_leads_of_their_own(self):
        cat = _catalogue()
        duo = cat.basings["DUO7"]
        capped = dataclasses.replace(
            duo, pins={**duo.pins, 1: (PinElectrode(NC),), 2: (PinElectrode(NC),)},
            top_caps=((PinElectrode(A, SECTION_FIRST),), (PinElectrode(A, SECTION_SECOND),)))
        cat = dataclasses.replace(cat, basings={**cat.basings, "DUO7": capped})
        rec = {r.key: r for r in build_records(
            [_lamp("DUO", socket="J", topology=TOPOLOGY_TRIODE, anodes=2)], cat)}["DUO"]
        leads = {lead.signal: lead.pins for lead in external_wiring(rec, PANEL)}
        assert leads[SIGNAL_A1] == (cap_pin(0),) and leads[SIGNAL_A2] == (cap_pin(1),)
        assert leads[SIGNAL_G1] == (5, 6)

    def test_a_one_anode_card_of_the_whole_tube_joins_its_anodes(self):
        # both systems measured at once: the tester's second anode stays
        # free, and no anode of the tube is left without a supply
        leads = self._leads("DUO", topology=TOPOLOGY_TRIODE, anodes=1)
        assert leads[SIGNAL_A1] == (1, 2) and leads[SIGNAL_A2] == ()
        assert leads[SIGNAL_G1] == (5, 6) and leads[SIGNAL_K] == (7,)

    def test_joined_top_anodes_follow_the_pins_the_first_one_first(self):
        # one anode on a pin, two at the top: the pins of the base come
        # first, then the top terminals in their own order
        cat = _catalogue()
        duo = cat.basings["DUO7"]
        capped = dataclasses.replace(
            duo, pins={**duo.pins, 1: (PinElectrode(A, "3"),), 2: (PinElectrode(NC),)},
            top_caps=((PinElectrode(A, SECTION_FIRST),), (PinElectrode(A, SECTION_SECOND),)))
        cat = dataclasses.replace(cat, basings={**cat.basings, "DUO7": capped})
        rec = {r.key: r for r in build_records(
            [_lamp("DUO", socket="J", topology=TOPOLOGY_TRIODE, anodes=1)], cat)}["DUO"]
        lead = {lead.signal: lead for lead in external_wiring(rec, PANEL)}[SIGNAL_A1]
        assert lead.pins == (1, cap_pin(0), cap_pin(1))
        assert [e.section for e in lead.electrodes] == ["3", SECTION_FIRST, SECTION_SECOND]

    @pytest.mark.parametrize("beside, grounded", [
        (None, True), (K, True), (G1, False), (A, False), (G2, False), (H, False)])
    def test_a_shield_is_grounded_only_where_its_pin_may_be(self, beside, grounded):
        # a shield brought out with a grid is driven with the grid: the
        # ground terminal on that pin would short the grid's supply
        cat = _catalogue()
        pen = cat.basings["PEN9"]
        pin = (PinElectrode(S),) if beside is None else (PinElectrode(beside), PinElectrode(S))
        shielded = dataclasses.replace(pen, pins={**pen.pins, 6: pin})
        cat = dataclasses.replace(cat, basings={**cat.basings, "PEN9": shielded})
        rec = {r.key: r for r in build_records([_lamp("PEN", socket="J")], cat)}["PEN"]
        leads = {lead.signal: lead.pins for lead in external_wiring(rec, PANEL)}
        assert leads[SIGNAL_SCREEN] == ((6,) if grounded else ())

    def test_the_connector_order_is_the_panels(self):
        rec = _records([_lamp("PEN", socket="J")])["PEN"]
        assert [lead.signal for lead in external_wiring(rec, PANEL)] == list(
            PANEL.external_signals)


class TestWhatACardMeasuresOfADualTube:
    """A tube of two tetrodes with one screen grid between them, as the
    829B: measured by halves, the idle half sends its cathode current into
    that screen; measured whole, what the card states is the pair's."""

    @staticmethod
    def _record(entry: str, own_screens: bool = False, **kw):
        raw = _raw_catalogue()
        pins = {"1": [_sec(A, SECTION_FIRST)], "2": [_sec(A, SECTION_SECOND)], "3": [H],
                "4": [H], "5": [_sec(G1, SECTION_FIRST)], "6": [_sec(G1, SECTION_SECOND)],
                "7": [K]}
        raw["basings"]["DUO7"]["pins"] = pins
        raw["basings"]["DUO7"]["top_caps"] = (
            [[_sec(G2, SECTION_FIRST)], [_sec(G2, SECTION_SECOND)]] if own_screens else [[G2]])
        raw["tubes"]["DUO"]["kind"] = KIND_DUAL_BEAM_TETRODE
        cat = parse_catalogue(raw)
        assert cat.problems == ()
        return {r.key: r for r in build_records([_lamp(entry, socket="J", **kw)], cat)}[entry]

    def test_both_at_once_the_card_speaks_of_the_pair(self):
        rec = self._record("DUO", anodes=1)
        assert rec.systems_together and card_note(rec) == CARD_BOTH_SYSTEMS

    def test_one_at_a_time_the_idle_one_loads_the_common_screen(self):
        rec = self._record("DUO", anodes=2)
        assert not rec.systems_together and card_note(rec) == CARD_SCREEN_COMMON

    def test_a_named_system_is_one_at_a_time_whatever_the_anodes(self):
        for anodes in (1, 2):
            rec = self._record("DUO_1", anodes=anodes)
            assert not rec.systems_together and card_note(rec) == CARD_SCREEN_COMMON

    def test_with_screens_of_their_own_there_is_nothing_to_say(self):
        assert card_note(self._record("DUO", own_screens=True, anodes=2)) is None

    def test_a_triode_card_leaves_the_screen_supply_off(self):
        assert card_note(self._record("DUO", anodes=2, topology=TOPOLOGY_TRIODE)) is None

    def test_a_tube_of_one_system_has_no_such_note(self):
        rec = _records([_lamp("PEN")])["PEN"]
        assert not rec.systems_together and card_note(rec) is None

    def test_without_a_card_or_a_pinout_there_is_no_note(self):
        big = _records([])["BIG"]
        assert big.lamp is None and not big.systems_together and card_note(big) is None
        unknown = _records([_lamp("ECC83", topology=TOPOLOGY_TRIODE)])["ECC83"]
        assert unknown.basing is None and not unknown.systems_together
        assert card_note(unknown) is None

    def test_a_whole_tube_of_the_reference_alone_is_not_measured_together(self):
        # no card, so nothing joins its anodes: its sheet speaks per system
        duo = _records([])["DUO"]
        assert duo.lamp is None and not duo.systems_together and card_note(duo) is None


class TestNeighbours:
    def test_nearest_first_same_topology_only(self):
        lamps = [_lamp("PEN", s=11.0, r=40.0, pa=12.0),
                 _lamp("NEAR", s=12.0, r=38.0, pa=12.0),
                 _lamp("FAR", s=4.0, r=50.0, pa=14.0),
                 _lamp("TRI", topology=TOPOLOGY_TRIODE, s=11.0, r=40.0, pa=12.0)]
        rows = _records(lamps)
        near = similar_records(rows["PEN"], list(rows.values()), 5)
        assert [r.key for r in near] == ["NEAR", "FAR"]

    def test_mu_stands_in_when_the_row_has_no_ri(self):
        lamps = [_lamp("X", r=0.0, k=20.0, s=2.6, pa=2.5),
                 _lamp("Y", r=7.7, k=21.0, s=2.2, pa=2.75),
                 _lamp("Z", r=7.7, k=100.0, s=2.2, pa=2.75)]
        rows = _records(lamps)
        assert [r.key for r in similar_records(rows["X"], list(rows.values()), 1)] == ["Y"]

    def test_ri_decides_when_the_row_has_it(self):
        # one neighbour shares Ri, the other shares mu: Ri must win
        lamps = [_lamp("X", r=40.0, k=19.0),
                 _lamp("SAME_RI", r=40.0, k=50.0),
                 _lamp("SAME_MU", r=80.0, k=19.0)]
        rows = _records(lamps)
        near = similar_records(rows["X"], list(rows.values()), 1)
        assert [r.key for r in near] == ["SAME_RI"]

    def test_a_row_without_features_has_no_neighbours(self):
        rows = _records([_lamp("X", s=0.0), _lamp("Y")])
        assert similar_records(rows["X"], list(rows.values()), 3) == []


class TestDatasheets:
    def test_every_local_copy_of_the_tube_is_listed_with_its_maker(self, tmp_path):
        for name in ("PEN_philips.pdf", "PEN_jj.pdf", "PEN_philips_handbook.pdf",
                     "PENX_other.pdf", "PEN.md"):
            (tmp_path / name).write_bytes(b"%PDF")
        # second copies lie in a folder of their own and are not offered
        (tmp_path / "duplicates").mkdir()
        (tmp_path / "duplicates" / "PEN_jj_copy.pdf").write_bytes(b"%PDF")
        pen = _records([_lamp("PEN")])["PEN"]
        sheets = local_datasheets(pen, tmp_path)
        assert [(s.path.name, s.maker) for s in sheets] == [
            ("PEN_jj.pdf", "jj"), ("PEN_philips.pdf", "philips"),
            ("PEN_philips_handbook.pdf", "philips handbook")]

    def test_one_under_another_name_of_the_tube_comes_after_them(self, tmp_path):
        """A sheet of the 6Zh4 was in the folder, and no tube showed it."""
        for name in ("6AC7_rca.pdf", "6Zh4_eandc.pdf", "6Zh9_eandc.pdf"):
            (tmp_path / name).write_bytes(b"%PDF")
        (own,) = [row for row in build_records([_lamp("6AC7")], tube_catalog.catalogue()) if row.key == "6AC7"]
        assert [(sheet.path.name, sheet.maker) for sheet in local_datasheets(own, tmp_path)] == [
            ("6AC7_rca.pdf", "rca"), ("6Zh4_eandc.pdf", "6Zh4 eandc")]

    def test_no_folder_or_no_copy_gives_nothing(self, tmp_path):
        pen = _records([_lamp("PEN")])["PEN"]
        assert local_datasheets(pen, tmp_path / "absent") == []
        assert local_datasheets(pen, tmp_path) == []


class TestFiltersAndVerdicts:
    def _rows(self):
        return _records([
            _lamp("PEN"),
            _lamp("DUO", topology=TOPOLOGY_TRIODE, anodes=2, socket="J"),
            _lamp("SER", topology=TOPOLOGY_TRIODE, uh=0.0, ih=0.3, socket="G"),
            _lamp("TWELVE", topology=TOPOLOGY_TRIODE, uh=12.6, socket="G")],
            counts={"PEN": (2, 0)})

    def test_kind_groups(self):
        rows = self._rows()
        assert kind_group(rows["PEN"]) == GROUP_PENTODES
        assert kind_group(rows["DUO"]) == GROUP_DUAL_TRIODES
        assert kind_group(rows["BIG"]) == GROUP_TRIODES

    def test_heater_classes(self):
        rows = self._rows()
        assert heater_class(rows["PEN"]) == HEATER_6V3
        assert heater_class(rows["TWELVE"]) == HEATER_12V6
        assert heater_class(rows["SER"]) == HEATER_SERIES
        assert heater_class(rows["BIG"]) == HEATER_OTHER

    def test_a_catalogue_tube_a_card_heats_by_current_is_in_the_series_class(self):
        # the catalogue gives the series tube's heater as volts and amps
        # (7 V x 0.3 A): the card heating it by current decides the class
        raw = _raw_catalogue()
        raw["tubes"]["PCOPY"]["heater"] = [{"uh": 7.0, "ih": 0.3, "between": [[4], [5]]}]
        cat = parse_catalogue(raw)
        by_current = _lamp("PCOPY", uh=0.0, ih=0.3, socket="G")
        by_voltage = _lamp("PCOPY", uh=7.0, socket="G")
        rows = {r.key: r for r in build_records([by_current], cat)}
        assert rows["PCOPY"].heater == (7.0, 0.3)
        assert heater_class(rows["PCOPY"]) == HEATER_SERIES
        rows = {r.key: r for r in build_records([by_voltage], cat)}
        assert heater_class(rows["PCOPY"]) == HEATER_OTHER

    def test_a_card_giving_both_voltage_and_current_is_heated_by_voltage(self):
        # a card states the current its voltage draws: it is no series card
        both = _lamp("PEN", uh=6.3, ih=0.76)
        assert not both.heated_by_current
        assert _lamp("SER", uh=0.0, ih=0.3).heated_by_current
        rows = _records([both])
        assert heater_class(rows["PEN"]) == HEATER_6V3

    def test_a_tube_whose_entries_are_all_missing_from_the_cards_stays_described(self):
        # the cards are the user's: an entry may be gone; the tube then
        # shows for calculation only instead of vanishing from the window
        rows = _records([_lamp("PEN")])
        assert "PCOPY" in rows and rows["PCOPY"].reference_only
        assert rows["PCOPY"].lamp is None and rows["PCOPY"].tube.key == "PCOPY"
        assert "DUO" in rows and rows["DUO"].reference_only

    # PCOPY's card is not among these: its tube shows for calculation only
    @pytest.mark.parametrize("flt, expected", [
        (RecordFilter(group=GROUP_PENTODES), {"PEN", "PCOPY"}),
        (RecordFilter(socket="J"), {"DUO"}),
        (RecordFilter(base=BASE_B7G), {"DUO"}),
        (RecordFilter(heater=HEATER_SERIES), {"SER"}),
        (RecordFilter(with_measurements=True), {"PEN"}),
        (RecordFilter(tester_can=True), {"PEN", "DUO", "SER", "TWELVE"}),
        (RecordFilter(), {"PEN", "DUO", "SER", "TWELVE", "BIG", "PCOPY"}),
    ])
    def test_each_filter_keeps_exactly_its_rows(self, flt, expected):
        rows = self._rows()
        assert {k for k, r in rows.items() if passes(r, flt, LIMITS)} == expected

    def test_a_reference_only_tube_says_why_the_tester_cannot(self):
        big = self._rows()["BIG"]
        fits, reasons = fits_the_tester(big, LIMITS)
        assert not fits
        assert reasons == [BeyondTester(BEYOND_HEATER_AMPS, 3.25, LIMITS["ih_max"]),
                           BeyondTester(BEYOND_PLATE_VOLTS, 1250.0, LIMITS["ua_max"])]

    def test_the_lowest_plate_voltage_of_the_sheet_decides(self):
        # a tube rated at 1250 V and at 250 V: the tester can test it at 250
        raw = _raw_catalogue()
        raw["tubes"]["BIG"]["modes"].append(
            {"class": MODE_CLASS_A, "circuit": MODE_CIRCUIT_SINGLE,
             "connection": TOPOLOGY_TRIODE, "ua": 250, "ia": 60, "source": SOURCE})
        rows = {r.key: r for r in build_records([_lamp("PEN")], parse_catalogue(raw))}
        heater_room = {"ua_max": 300.0, "uh_max": 15.0, "ih_max": 5.0}
        assert fits_the_tester(rows["BIG"], heater_room) == (True, [])

    def test_the_limit_itself_still_fits(self):
        big = self._rows()["BIG"]
        roomy = {"ua_max": 1250.0, "uh_max": 10.0, "ih_max": 3.25}
        assert fits_the_tester(big, roomy) == (True, [])

    # what the tester gives, whole: its bias is stated without the sign
    WHOLE = {**LIMITS, "ug1_max": 24.0, "ug2_max": 300.0, "ia_max": 200.0, "ih_max": 5.0}

    @pytest.mark.parametrize("modes, expected", [
        ([{"ua": 250, "ug1": -45, "ia": 60}], [(BEYOND_GRID_VOLTS, -45.0, -24.0)]),
        ([{"ua": 250, "ug1": -24, "ia": 200}], []),                # the limits themselves
        ([{"ua": 250, "ug1": -10, "ia": 350}], [(BEYOND_PLATE_AMPS, 350.0, 200.0)]),
        ([{"ua": 250, "ug2": 450, "ug1": -10, "ia": 50}], [(BEYOND_SCREEN_VOLTS, 450.0, 300.0)]),
        # each mode misses something else: no mode fits, and the one that
        # misses least is told, not the pieces of two
        ([{"ua": 200, "ug1": -40, "ia": 60}, {"ua": 600, "ug1": -20, "ia": 60},
          {"ua": 900, "ug1": -90, "ia": 60}], [(BEYOND_GRID_VOLTS, -40.0, -24.0)]),
        # one of them is enough
        ([{"ua": 900, "ug1": -90, "ia": 60}, {"ua": 200, "ug1": -20, "ia": 60}], []),
        # a bias the sheet gives as a cathode resistor: 780 ohm x 40 mA
        ([{"ua": 300, "rk": 780, "ia": 40}], [(BEYOND_GRID_VOLTS, -31.2, -24.0)]),
        # ... is told only where no mode prints one
        ([{"ua": 300, "rk": 780, "ia": 40}, {"ua": 250, "ug1": -45, "ia": 60}],
         [(BEYOND_GRID_VOLTS, -45.0, -24.0)])])
    def test_every_limit_of_the_tester_has_a_say(self, modes, expected):
        raw = _raw_catalogue()
        raw["tubes"]["BIG"]["modes"] = [
            {"class": MODE_CLASS_A, "circuit": MODE_CIRCUIT_SINGLE,
             "connection": TOPOLOGY_TRIODE, "source": SOURCE, **mode} for mode in modes]
        rows = {r.key: r for r in build_records([_lamp("PEN")], parse_catalogue(raw))}
        fits, reasons = fits_the_tester(rows["BIG"], self.WHOLE)
        assert fits is (not expected)
        assert [(r.code, pytest.approx(r.value), r.limit) for r in reasons] == expected

    def test_what_the_tester_can_do_with_the_shipped_tubes_it_has_no_card_of(self):
        """300B and 2A3 rest at -37 V and deeper, and the window said "the
        tester can test it"."""
        from lm19.config import load_device_limits, load_lamps
        from lm19.tube_catalog import load_catalogue
        limits = load_device_limits()
        said = {row.key: {reason.code for reason in fits_the_tester(row, limits)[1]}
                for row in build_records(load_lamps(), load_catalogue()) if row.lamp is None}
        assert said == {
            "6550": set(), "7027": set(),
            "2A3": {BEYOND_GRID_VOLTS}, "300B": {BEYOND_GRID_VOLTS},
            "KT120": {BEYOND_PLATE_VOLTS},
            "211": {BEYOND_HEATER_AMPS, BEYOND_PLATE_VOLTS, BEYOND_GRID_VOLTS},
            "845": {BEYOND_HEATER_AMPS, BEYOND_PLATE_VOLTS, BEYOND_GRID_VOLTS}}

    def test_a_tester_entry_always_fits(self):
        assert fits_the_tester(self._rows()["PEN"], {"ua_max": 1.0}) == (True, [])


def test_the_shipped_reference_builds(stores):
    """The real cards and catalogue join without an error and every
    tester entry gets one row."""
    from lm19.config import load_lamps
    from lm19.tube_catalog import load_catalogue

    lamps = load_lamps()
    rows = build_records(lamps, load_catalogue(),
                         count_user_records([lamp.tube_type for lamp in lamps]))
    keys = [r.key for r in rows]
    assert {lamp.tube_type for lamp in lamps} <= set(keys)
    assert len(keys) == len(set(keys))
    assert json.dumps(keys)  # plain strings only
    assert Path(stores / "measurements").is_dir()


def test_the_other_entry_of_a_tube_is_no_analog_of_it():
    """GU-29_half, one system of the tube, was listed "by values" among the
    analogs of a GU-29."""
    from lm19.config import load_lamps
    from lm19.tube_catalog import load_catalogue
    rows = {r.key: r for r in build_records(load_lamps(), load_catalogue())}
    assert rows["GU-29"].tube is rows["GU-29_half"].tube
    checked = 0
    for row in rows.values():
        near = similar_records(row, list(rows.values()), len(rows))
        if row.tube is None or not near:
            continue
        assert all(other.tube is None or other.tube.key != row.tube.key for other in near), row.key
        checked += 1
    assert checked > 40
