"""The tube catalogue and panel readers, and the questions they answer.

Synthetic data throughout, built so that the right and the plausible
wrong answer differ: two heater options where the first is not the one a
12.6 V card uses; a dual triode whose second section a one-section entry
must not be blamed for; one basing that suits a triode card and fails a
pentode card for the missing screen.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import pytest

import lm19.tube_catalog as tc
from lm19.config import LampConfig, LampRange
from lm19.constants import TOPOLOGY_PENTODE, TOPOLOGY_TRIODE, TOPOLOGY_TRIODE_CONNECTED
from lm19.tube_bases import BASE_NOVAL, BASE_OCTAL
from lm19.tube_catalog import (
    ELECTRODE_ANODE as A,
    ELECTRODE_CATHODE as K,
    ELECTRODE_GRID1 as G1,
    ELECTRODE_GRID2 as G2,
    ELECTRODE_GRID3 as G3,
    ELECTRODE_HEATER as H,
    ELECTRODE_HEATER_TAP as HCT,
    ELECTRODE_FREE as NC,
    ELECTRODE_INTERNAL as IC,
    KIND_DUAL_TRIODE,
    KIND_PENTODE,
    LAYOUT_SECTIONS,
    LAYOUT_TURN,
    MODE_CIRCUIT_PUSH_PULL,
    MODE_CIRCUIT_SINGLE,
    MODE_CLASS_A,
    MODE_CLASS_AB,
    MODE_CONNECTION_ULTRALINEAR,
    ORIGIN_SOVIET,
    ORIGIN_US,
    RELATION_EQUIVALENT,
    RELATION_PIN_COMPATIBLE,
    RELATION_VARIANT,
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
    PanelSocket,
    PinElectrode,
    heater_option_for,
    parse_catalogue,
    parse_panel,
    socket_fit_problems,
    index_tester_entries,
)

SOURCE = {"url": "https://example.invalid/sheet.pdf", "page": 1, "doc": "sheet"}
SOVIET_P = chr(0x43F)          # lower-case "pe"
SOVIET_EN = chr(0x43D)         # lower-case "en"


def _sec(code: str, section: str) -> str:
    return f"{code}{SECTION_SEPARATOR}{section}"


def _catalogue_dict() -> dict:
    return {
        "_schema_version": 1,
        "search": {"transliteration": {SOVIET_P: "p", SOVIET_EN: "n"},
                   "lookalike": {SOVIET_EN: "h"}},
        "basings": {
            "PEN9": {"base": BASE_NOVAL, "source": SOURCE,
                     "pins": {"1": [IC], "2": [G1], "3": [K, G3], "4": [H],
                              "5": [H], "6": [IC], "7": [A], "8": [IC],
                              "9": [G2]}},
            "DUO9": {"base": BASE_NOVAL, "source": SOURCE,
                     "cross_check": SOURCE,
                     "pins": {"1": [_sec(A, SECTION_FIRST)],
                              "2": [_sec(G1, SECTION_FIRST)],
                              "3": [_sec(K, SECTION_FIRST)],
                              "4": [H], "5": [H],
                              "6": [_sec(A, SECTION_SECOND)],
                              "7": [_sec(G1, SECTION_SECOND)],
                              "8": [_sec(K, SECTION_SECOND)],
                              "9": [HCT]}},
        },
        "tubes": {
            "PEN": {"kind": KIND_PENTODE, "basing": "PEN9",
                    "heater": [{"uh": 6.3, "ih": 0.76, "between": [[4], [5]]}],
                    "names": [{"name": "PEN-B", "relation": RELATION_EQUIVALENT,
                               "origin": ORIGIN_US},
                              {"name": "PEN-V", "relation": RELATION_VARIANT}],
                    "related": [{"tube": "DUO", "relation": RELATION_PIN_COMPATIBLE}],
                    "modes": [{"class": MODE_CLASS_A, "circuit": MODE_CIRCUIT_SINGLE,
                               "connection": TOPOLOGY_PENTODE, "ua": 250, "ug2": 250,
                               "ug1": -7.3, "ia": 48, "source": SOURCE},
                              {"class": MODE_CLASS_AB, "circuit": MODE_CIRCUIT_PUSH_PULL,
                               "connection": TOPOLOGY_TRIODE_CONNECTED, "ua": 250,
                               "ug1": -9.2, "rk": 270, "ia": 34, "computed": ["ug1"],
                               "source": SOURCE, "note": "bias computed"}],
                    "tester": {"PEN": None},
                    "model": "EL84"},
            "DUO": {"kind": KIND_DUAL_TRIODE, "basing": "DUO9",
                    "heater": [{"uh": 6.3, "ih": 0.3, "between": [[9], [4, 5]]},
                               {"uh": 12.6, "ih": 0.15, "between": [[4], [5]]}],
                    "names": [{"name": "DUO-S", "relation": RELATION_EQUIVALENT,
                               "origin": ORIGIN_SOVIET}],
                    "tester": {"DUO": None, "DUO_1": SECTION_FIRST,
                               "DUO_2": {"section": SECTION_SECOND, "model": "12AU7"}},
                    "model": "12AT7"},
        },
    }


def _lamp(*, uh: float = 6.3, ih: float = 0.0, topology: str = TOPOLOGY_PENTODE,
          anodes: int = 1, anode_default: Optional[int] = None) -> LampConfig:
    span = LampRange(0.0, 1.0, 1.0)
    return LampConfig(tube_type="X", socket="", anodes=anodes, warmup_s=0,
                      topology=topology, uh=uh, ih=ih, ug1=-1.0, ua=100.0,
                      ia=1.0, ug2=0.0, ig2=0.0, s=1.0, r=1.0, k=1.0,
                      ranges={"ua": span, "ug1": span, "ug2": span}, limits={},
                      anode_default=anode_default)


def _found(problems, code: str) -> List[tc.FitProblem]:
    return [p for p in problems if p.code == code]


def _socket(pins: Dict[int, str], base: str = BASE_NOVAL) -> PanelSocket:
    return PanelSocket(letter="Z", base=base, pins=pins, series_ohm={},
                       column=0.0, row=0.0)


PENTODE_SOCKET = {2: SIGNAL_G1, 3: SIGNAL_K, 4: SIGNAL_H1, 5: SIGNAL_H2,
                  7: SIGNAL_A1, 9: SIGNAL_G2}
DUO_SOCKET = {1: SIGNAL_A1, 2: SIGNAL_G1, 3: SIGNAL_K, 4: SIGNAL_H1,
              5: SIGNAL_H2, 6: SIGNAL_A2, 7: SIGNAL_G1, 8: SIGNAL_K}


class TestParseCatalogue:
    def test_a_valid_catalogue_parses_every_part(self):
        cat = parse_catalogue(_catalogue_dict())
        assert cat.problems == ()
        assert set(cat.tubes) == {"PEN", "DUO"}
        pen = cat.tubes["PEN"]
        assert pen.basing == "PEN9"
        assert cat.basings["PEN9"].pins[3] == (tc.PinElectrode(K), tc.PinElectrode(G3))
        assert cat.basings["PEN9"].pins_of(A) == (7,)
        assert [n.relation for n in pen.names] == [RELATION_EQUIVALENT, RELATION_VARIANT]
        assert pen.names[1].origin is None
        assert pen.related == (tc.TubeLink("DUO", RELATION_PIN_COMPATIBLE),)
        tied = pen.modes[1]
        assert tied.values == {"ua": 250.0, "ug1": -9.2, "rk": 270.0, "ia": 34.0}
        assert tied.computed == frozenset({"ug1"})
        assert tied.note == "bias computed"
        assert cat.search.transliteration == {SOVIET_P: "p", SOVIET_EN: "n"}
        assert cat.basings["DUO9"].cross_check is not None
        assert cat.basings["PEN9"].cross_check is None

    def test_tester_entries_carry_a_section_and_their_own_model(self):
        duo = parse_catalogue(_catalogue_dict()).tubes["DUO"]
        assert duo.tester["DUO"] == tc.EntryScope(None)
        assert duo.tester["DUO_1"] == tc.EntryScope(SECTION_FIRST)
        assert duo.tester["DUO_2"] == tc.EntryScope(SECTION_SECOND, "12AU7")
        assert duo.model_of("DUO_2") == "12AU7"
        assert duo.model_of("DUO_1") == "12AT7"
        assert duo.model_of("not-an-entry") == "12AT7"
        assert duo.basing == "DUO9"

    @pytest.mark.parametrize("path, bad, words", [
        (("basings", "PEN9", "pins", "2"), ["g7"], "unknown electrode"),
        (("basings", "PEN9", "pins", "2"), [_sec(G1, "9")], "unknown section"),
        (("basings", "PEN9", "base"), "loctal", "unknown base"),
        (("basings", "PEN9", "source"), {"page": 1}, "needs a url"),
        (("tubes", "PEN", "kind"), "heptode", "unknown kind"),
        (("tubes", "PEN", "names", 0, "relation"), "cousin", "unknown relation"),
        (("tubes", "PEN", "names", 0, "origin"), "XX", "unknown origin"),
        (("tubes", "PEN", "related", 0, "relation"), "cousin", "known relation"),
        (("tubes", "PEN", "modes", 0, "class"), "C", "unknown class"),
        (("tubes", "PEN", "modes", 0, "circuit"), "bridge", "unknown circuit"),
        (("tubes", "PEN", "modes", 0, "connection"), "tetrode", "unknown connection"),
        (("tubes", "PEN", "modes", 0, "section"), "9", "unknown section"),
        # an ultra-linear mode names its tap, and no other mode has one
        (("tubes", "PEN", "modes", 0, "connection"), MODE_CONNECTION_ULTRALINEAR,
         "go together"),
        (("tubes", "PEN", "modes", 0, "tap"), 43, "go together"),
        (("tubes", "PEN", "modes", 0, "ua"), "250", "not a number"),
        # what a tube stands without its fan: a figure, with its sheet
        (("tubes", "PEN", "still_air"), {"pa": 0, "source": SOURCE}, "needs a dissipation"),
        (("tubes", "PEN", "still_air"), {"pa": 30}, "needs a url"),
        (("tubes", "PEN", "still_air"), 30, "an object"),
        (("tubes", "PEN", "modes", 1, "computed"), ["thd"], "computed"),
        (("tubes", "PEN", "heater", 0, "between"), [[4], [12]], "no pin 12"),
        (("tubes", "PEN", "tester", "PEN"), "9", "unknown section"),
        (("tubes", "PEN", "basing"), "NOPE", "no basing"),
        (("basings", "DUO9", "layout"), {"tilt": 36}, "unknown layout hints"),
        (("basings", "DUO9", "layout"), {LAYOUT_TURN: "36"}, "not a number"),
        (("basings", "DUO9", "layout"), {LAYOUT_SECTIONS: [SECTION_FIRST]},
         "section order"),
        (("basings", "DUO9", "layout"),
         {LAYOUT_SECTIONS: [SECTION_FIRST, SECTION_FIRST]}, "section order"),
        (("basings", "PEN9", "layout"), {LAYOUT_SECTIONS: [SECTION_FIRST]},
         "section order"),
        (("basings", "DUO9", "layout"), [LAYOUT_TURN], "an object"),
    ])
    def test_a_bad_field_skips_its_entry_and_names_it(self, path, bad, words, caplog):
        data = _catalogue_dict()
        node = data
        for step in path[:-1]:
            node = node[step]
        node[path[-1]] = bad
        cat = parse_catalogue(data)
        assert any(words in p for p in cat.problems), cat.problems
        assert any("entry skipped" in r.getMessage() for r in caplog.records)
        owner_kind, owner = path[0], path[1]
        assert owner not in getattr(cat, owner_kind)

    def test_layout_hints_are_read_and_absent_ones_left_to_the_drawing(self):
        data = _catalogue_dict()
        data["basings"]["DUO9"]["layout"] = {
            LAYOUT_TURN: 36, LAYOUT_SECTIONS: [SECTION_SECOND, SECTION_FIRST]}
        cat = parse_catalogue(data)
        assert cat.basings["DUO9"].layout == tc.LayoutHints(
            turn=36.0, sections=(SECTION_SECOND, SECTION_FIRST))
        assert cat.basings["PEN9"].layout == tc.LayoutHints()
        assert cat.basings["PEN9"].layout.turn is None

    def test_one_top_terminal_or_several(self):
        data = _catalogue_dict()
        data["basings"]["PEN9"]["top_cap"] = [tc.ELECTRODE_ANODE]
        data["basings"]["DUO9"]["top_caps"] = [
            [tc.ELECTRODE_ANODE + tc.SECTION_SEPARATOR + SECTION_FIRST],
            [tc.ELECTRODE_ANODE + tc.SECTION_SEPARATOR + SECTION_SECOND]]
        cat = parse_catalogue(data)
        assert cat.problems == ()
        assert cat.basings["PEN9"].top_caps == ((tc.PinElectrode(tc.ELECTRODE_ANODE),),)
        duo = cat.basings["DUO9"]
        assert duo.top_caps == ((tc.PinElectrode(tc.ELECTRODE_ANODE, SECTION_FIRST),),
                                (tc.PinElectrode(tc.ELECTRODE_ANODE, SECTION_SECOND),))
        terminals = duo.terminals()
        assert terminals[tc.cap_pin(0)] == duo.top_caps[0]
        assert terminals[tc.cap_pin(1)] == duo.top_caps[1]
        assert set(terminals) - set(duo.pins) == {tc.cap_pin(0), tc.cap_pin(1)}
        assert all(tc.is_cap(n) for n in (tc.cap_pin(0), tc.cap_pin(1)))
        assert not any(tc.is_cap(n) for n in duo.pins)
        assert cat.basings["DUO9"].pins == parse_catalogue(_catalogue_dict()).basings["DUO9"].pins

    def test_the_systems_of_a_tube_are_told_by_their_anodes(self):
        data = _catalogue_dict()
        cat = parse_catalogue(data)
        assert cat.basings["PEN9"].systems() == ()
        assert cat.basings["DUO9"].systems() == (SECTION_FIRST, SECTION_SECOND)
        # an anode at the top of the bulb counts as any other
        anodes = [int(pin) for pin, codes in data["basings"]["DUO9"]["pins"].items()
                  if any(c.startswith(tc.ELECTRODE_ANODE + tc.SECTION_SEPARATOR)
                         for c in codes)]
        assert len(anodes) == 2
        top = {"top_caps": [data["basings"]["DUO9"]["pins"][str(pin)] for pin in anodes]}
        for pin in anodes:
            data["basings"]["DUO9"]["pins"][str(pin)] = [tc.ELECTRODE_FREE]
        data["basings"]["DUO9"].update(top)
        moved = parse_catalogue(data).basings["DUO9"]
        assert moved.pins_of(tc.ELECTRODE_ANODE) == ()
        assert moved.systems() == (SECTION_FIRST, SECTION_SECOND)

    def test_an_electrode_is_common_when_the_systems_have_one_between_them(self):
        data = _catalogue_dict()
        duo, pen = (parse_catalogue(data).basings[k] for k in ("DUO9", "PEN9"))
        assert not duo.is_common(tc.ELECTRODE_GRID1)      # one each
        assert not duo.is_common(tc.ELECTRODE_GRID2)      # none at all
        assert not pen.is_common(tc.ELECTRODE_GRID2)      # a tube of one system
        data["basings"]["DUO9"]["top_cap"] = [tc.ELECTRODE_GRID2]
        assert parse_catalogue(data).basings["DUO9"].is_common(tc.ELECTRODE_GRID2)
        # a lead of one system beside the common one: not common to both
        data["basings"]["DUO9"].pop("top_cap")
        data["basings"]["DUO9"]["top_caps"] = [
            [tc.ELECTRODE_GRID2],
            [tc.ELECTRODE_GRID2 + tc.SECTION_SEPARATOR + SECTION_SECOND]]
        assert not parse_catalogue(data).basings["DUO9"].is_common(tc.ELECTRODE_GRID2)

    @pytest.mark.parametrize("caps", [
        {"top_cap": [tc.ELECTRODE_ANODE], "top_caps": [[tc.ELECTRODE_ANODE]]},
        {"top_caps": [tc.ELECTRODE_ANODE]},
        {"top_caps": [[]]},
        {"top_cap": tc.ELECTRODE_ANODE}])
    def test_top_terminals_written_wrongly_are_refused(self, caps):
        data = _catalogue_dict()
        data["basings"]["PEN9"].update(caps)
        cat = parse_catalogue(data)
        assert "PEN9" not in cat.basings
        assert any("PEN9" in p and "top" in p for p in cat.problems), cat.problems

    def test_a_characteristic_point_without_a_class_is_read(self):
        data = _catalogue_dict()
        data["tubes"]["PEN"]["modes"][0]["class"] = None
        cat = parse_catalogue(data)
        assert cat.problems == ()
        assert cat.tubes["PEN"].modes[0].mode_class is None

    def test_one_bad_tube_does_not_lose_the_others(self):
        data = _catalogue_dict()
        data["tubes"]["PEN"]["kind"] = "heptode"
        cat = parse_catalogue(data)
        assert set(cat.tubes) == {"DUO"}
        assert len(cat.problems) == 1

    def test_a_basing_must_describe_every_pin_of_its_base(self):
        data = _catalogue_dict()
        del data["basings"]["PEN9"]["pins"]["6"]
        cat = parse_catalogue(data)
        assert "PEN9" not in cat.basings
        assert any("[6]" in p for p in cat.problems)
        # the tube built on it cannot stand either
        assert "PEN" not in cat.tubes

    @pytest.mark.parametrize("table", [
        {"ab": "x"}, {SOVIET_P: chr(0x43F)}, {"p": "p"}, {SOVIET_P: ""}])
    def test_a_bad_letter_table_is_refused_whole(self, table):
        data = _catalogue_dict()
        data["search"]["lookalike"] = table
        cat = parse_catalogue(data)
        assert cat.search == tc.SearchTables({}, {})
        assert cat.problems

    def test_a_wrong_schema_version_is_reported_but_the_data_is_read(self):
        data = _catalogue_dict()
        data["_schema_version"] = 99
        cat = parse_catalogue(data)
        assert any("schema version" in p for p in cat.problems)
        assert set(cat.tubes) == {"PEN", "DUO"}

    def test_not_an_object_gives_an_empty_catalogue(self):
        cat = parse_catalogue([1, 2])
        assert cat.tubes == {} and cat.problems


class TestParsePanel:
    def _panel(self) -> dict:
        return {"_schema_version": 1,
                "panel": {"name": "P", "source": SOURCE},
                "sockets": {"B": {"base": BASE_NOVAL, "column": 1, "row": 0,
                                  "pins": {str(p): s for p, s in PENTODE_SOCKET.items()},
                                  "series_ohm": {SIGNAL_A1: 10}}},
                "external": {"letter": "J",
                             "signals": [SIGNAL_A2, SIGNAL_A1, SIGNAL_K]}}

    def test_a_valid_panel_parses(self):
        pan = parse_panel(self._panel())
        assert pan.problems == ()
        assert pan.sockets["B"].pins == PENTODE_SOCKET
        assert pan.sockets["B"].series_ohm == {SIGNAL_A1: 10.0}
        assert pan.external_signals == (SIGNAL_A2, SIGNAL_A1, SIGNAL_K)

    @pytest.mark.parametrize("mutate, words", [
        (lambda d: d["sockets"]["B"]["pins"].update({"3": "HV"}), "unknown signal"),
        (lambda d: d["sockets"]["B"]["pins"].update({"10": SIGNAL_K}), "no pin 10"),
        (lambda d: d["sockets"]["B"].update({"base": "loctal"}), "unknown base"),
    ])
    def test_a_bad_socket_is_skipped_and_named(self, mutate, words):
        data = self._panel()
        mutate(data)
        pan = parse_panel(data)
        assert "B" not in pan.sockets
        assert any(words in p for p in pan.problems)

    def test_an_unknown_external_signal_drops_the_connector_loudly(self):
        data = self._panel()
        data["external"]["signals"].append("HV")
        pan = parse_panel(data)
        assert pan.external_signals == ()
        assert any("external" in p for p in pan.problems)


class TestFilesAndCache:
    def test_a_missing_file_gives_an_empty_reference_with_a_reason(self, tmp_path):
        cat = tc.load_catalogue(tmp_path / "none.json")
        assert cat.tubes == {} and "not found" in cat.problems[0]
        pan = tc.load_panel(tmp_path / "none.json")
        assert pan.sockets == {} and "not found" in pan.problems[0]

    def test_a_broken_file_gives_an_empty_reference_with_a_reason(self, tmp_path):
        bad = tmp_path / "bad.json"
        bad.write_bytes(b"{not json")
        assert "unreadable" in tc.load_catalogue(bad).problems[0]

    def test_the_shared_copies_are_read_once_and_reset_on_request(
            self, tmp_path, monkeypatch):
        (tmp_path / "tube_catalog.json").write_text(
            json.dumps(_catalogue_dict()), encoding="utf-8")
        monkeypatch.setattr(tc, "_config_dir", lambda: tmp_path)
        tc.reset_caches()
        try:
            first = tc.catalogue()
            assert set(first.tubes) == {"PEN", "DUO"}
            assert tc.catalogue() is first
            (tmp_path / "tube_catalog.json").write_text(
                json.dumps({"_schema_version": 1}), encoding="utf-8")
            assert tc.catalogue() is first
            tc.reset_caches()
            assert tc.catalogue().tubes == {}
        finally:
            tc.reset_caches()


class TestHeaterOption:
    def _duo(self) -> tc.CatalogTube:
        return parse_catalogue(_catalogue_dict()).tubes["DUO"]

    def test_a_card_picks_the_option_of_its_voltage_not_the_first(self):
        option = heater_option_for(self._duo(), _lamp(uh=12.6))
        assert option is not None and option.uh == pytest.approx(12.6)
        assert option.between == ((4,), (5,))

    def test_the_card_voltage_matches_within_rounding(self):
        option = heater_option_for(self._duo(), _lamp(uh=6.2))
        assert option is not None and option.uh == pytest.approx(6.3)

    def test_a_current_heated_card_picks_by_current(self):
        option = heater_option_for(self._duo(), _lamp(uh=0.0, ih=0.15))
        assert option is not None and option.ih == pytest.approx(0.15)

    def test_no_matching_option_is_none(self):
        assert heater_option_for(self._duo(), _lamp(uh=4.0)) is None


class TestSocketFit:
    def _cat(self) -> tc.Catalogue:
        return parse_catalogue(_catalogue_dict())

    def _fit(self, tube: str, pins: Dict[int, str], lamp: LampConfig,
             section=None, base: str = BASE_NOVAL) -> List[str]:
        cat = self._cat()
        t = cat.tubes[tube]
        return socket_fit_problems(t, cat.basings[t.basing], _socket(pins, base),
                                   lamp, section)

    def test_a_tube_wired_as_the_socket_expects_fits(self):
        assert self._fit("PEN", PENTODE_SOCKET, _lamp()) == []
        assert self._fit("DUO", DUO_SOCKET, _lamp(uh=12.6, topology=TOPOLOGY_TRIODE,
                                                  anodes=2)) == []

    def test_a_driven_pin_on_the_wrong_electrode_is_named(self):
        moved = dict(PENTODE_SOCKET)
        del moved[7]
        moved[6] = SIGNAL_A1                     # anode feed onto an i.c. pin
        problems = self._fit("PEN", moved, _lamp())
        (wrong,) = _found(problems, tc.FIT_WRONG_ELECTRODE)
        assert wrong.pins == (6,) and wrong.signal == SIGNAL_A1
        assert [e.code for e in wrong.found] == [IC]
        (unreached,) = _found(problems, tc.FIT_NOT_REACHED)
        assert unreached.found == (PinElectrode(A),) and unreached.pins == (7,)

    def test_a_grounded_anode_is_named(self):
        grounded = dict(PENTODE_SOCKET)
        grounded[7] = SIGNAL_K
        (problem,) = _found(self._fit("PEN", grounded, _lamp()), tc.FIT_GROUNDED)
        assert problem.pins == (7,) and problem.found == (PinElectrode(A),)

    def test_a_heater_feed_on_other_pins_is_named(self):
        shifted = dict(PENTODE_SOCKET)
        shifted.update({3: SIGNAL_H1, 4: SIGNAL_K, 5: SIGNAL_H2})
        problems = self._fit("PEN", shifted, _lamp())
        (ends,) = _found(problems, tc.FIT_HEATER_ENDS)
        assert ends.pins == (3, 5) and ends.expected == (4, 5)
        assert [p.pins for p in _found(problems, tc.FIT_NOT_HEATER)] == [(3,)]

    def test_a_heater_feed_onto_a_pin_without_heater_is_named(self):
        # the heater option still names pins 4 and 5, so only the pin tells
        data = _catalogue_dict()
        data["basings"]["PEN9"]["pins"]["4"] = [IC]
        cat = parse_catalogue(data)
        problems = socket_fit_problems(cat.tubes["PEN"], cat.basings["PEN9"],
                                       _socket(PENTODE_SOCKET), _lamp(), None)
        assert [(p.code, p.pins) for p in problems] == [(tc.FIT_NOT_HEATER, (4,))]

    @pytest.mark.parametrize("section, anodes, anode_default, fits", [
        (SECTION_FIRST, 1, None, True), (SECTION_SECOND, 1, None, False),
        (SECTION_SECOND, 2, 2, True), (SECTION_SECOND, 2, None, False),
        (SECTION_FIRST, 2, 2, False), (SECTION_FIRST, 2, 1, True), (None, 1, None, True)])
    def test_a_card_measuring_one_system_needs_its_anode_on_that_system(
            self, section, anodes, anode_default, fits):
        # DUO_SOCKET puts the tester's anode 1 on pin 1 (section 1's anode)
        # and anode 2 on pin 6 (section 2's): a card measures with anode 1
        # unless a two-anode card names anode 2
        lamp = _lamp(uh=12.6, topology=TOPOLOGY_TRIODE, anodes=anodes,
                     anode_default=anode_default)
        problems = self._fit("DUO", DUO_SOCKET, lamp, section=section)
        assert (problems == []) == fits, problems
        if not fits:
            (problem,) = problems
            signal = SIGNAL_A2 if anode_default == 2 else SIGNAL_A1
            assert problem.code == tc.FIT_ANODE_ELSEWHERE and problem.signal == signal
            assert problem.pins == ((6,) if signal == SIGNAL_A2 else (1,))
            assert problem.expected == ((1,) if section == SECTION_FIRST else (6,))
            assert problem.found == (PinElectrode(A, section),)

    @pytest.mark.parametrize("pin_6, fits", [([NC], True), ([IC], True), ([A], False)])
    def test_a_triode_card_leaves_the_screen_feed_off(self, pin_6, fits):
        # a socket that wires G2 holds a single triode: with the screen
        # supply off, the pin must only not carry an electrode needing drive
        data = _catalogue_dict()
        data["basings"]["TRI9"] = {"base": BASE_NOVAL, "source": SOURCE, "pins": {
            "1": [A], "2": [G1], "3": [K], "4": [H], "5": [H], "6": pin_6,
            "7": [IC], "8": [IC], "9": [IC]}}
        data["tubes"]["TRI"] = {"kind": tc.KIND_TRIODE, "basing": "TRI9",
                                "heater": [{"uh": 6.3, "ih": 0.3, "between": [[4], [5]]}],
                                "tester": {"TRI": None}}
        cat = parse_catalogue(data)
        socket = _socket({1: SIGNAL_A1, 2: SIGNAL_G1, 3: SIGNAL_K, 4: SIGNAL_H1,
                          5: SIGNAL_H2, 6: SIGNAL_G2})
        triode = _lamp(topology=TOPOLOGY_TRIODE)
        problems = socket_fit_problems(cat.tubes["TRI"], cat.basings["TRI9"], socket,
                                       triode, None)
        assert (problems == []) == fits, problems
        if not fits:
            assert [p.code for p in problems] == [tc.FIT_SCREEN_OFF]
        pentode_card = socket_fit_problems(cat.tubes["TRI"], cat.basings["TRI9"], socket,
                                           _lamp(), None)
        assert any(p.code == tc.FIT_WRONG_ELECTRODE and p.pins == (6,) for p in pentode_card)

    def test_the_screen_is_needed_by_a_pentode_card_only(self):
        no_screen = {p: s for p, s in PENTODE_SOCKET.items() if s != SIGNAL_G2}
        unreached = _found(self._fit("PEN", no_screen, _lamp()), tc.FIT_NOT_REACHED)
        assert [p.found for p in unreached] == [(PinElectrode(G2),)]
        assert self._fit("PEN", no_screen, _lamp(topology=TOPOLOGY_TRIODE)) == []

    def test_a_one_section_entry_is_not_blamed_for_the_other_section(self):
        first_only = {p: s for p, s in DUO_SOCKET.items() if p not in (6, 7, 8)}
        triode = _lamp(uh=12.6, topology=TOPOLOGY_TRIODE)
        whole = self._fit("DUO", first_only, triode)
        assert PinElectrode(K, SECTION_SECOND) in {
            p.found[0] for p in _found(whole, tc.FIT_NOT_REACHED)}
        assert self._fit("DUO", first_only, triode, section=SECTION_FIRST) == []

    def test_a_joined_heater_option_does_not_fit_a_two_pin_feed(self):
        # a 6.3 V card picks the 9-to-(4+5) option, which pins 4-5 cannot feed
        problems = self._fit("DUO", DUO_SOCKET, _lamp(uh=6.3, topology=TOPOLOGY_TRIODE))
        (ends,) = _found(problems, tc.FIT_HEATER_ENDS)
        assert ends.pins == (4, 5) and ends.expected == (4, 5, 9)

    def test_a_card_whose_heater_the_tube_lacks_is_named(self):
        problems = self._fit("PEN", PENTODE_SOCKET, _lamp(uh=12.6))
        assert [p.code for p in problems] == [tc.FIT_NO_HEATER_OPTION]

    def test_another_base_is_one_plain_answer(self):
        problems = self._fit("PEN", {1: SIGNAL_K}, _lamp(), base=BASE_OCTAL)
        assert problems == [tc.FitProblem(tc.FIT_OTHER_BASE, bases=(BASE_NOVAL, BASE_OCTAL))]


class TestASectionOfTheWrongTypeDoesNotStopTheFile:
    """The window reads both files as it is built: a section that is no
    object must be lost and named, not raise and stop the program."""

    def test_the_catalogue(self):
        cat = parse_catalogue({"_schema_version": 1, "basings": ["x"], "tubes": "y",
                               "search": 5})
        assert cat.tubes == {} and cat.basings == {}
        assert {"basings: not an object", "tubes: not an object",
                "search: not an object"} <= set(cat.problems)

    def test_the_panel(self):
        pan = parse_panel({"_schema_version": 1, "panel": [], "sockets": [],
                           "external": "J"})
        assert pan.sockets == {} and pan.external_signals == ()
        assert {"panel: not an object", "sockets: not an object",
                "external: not an object"} <= set(pan.problems)

    def test_good_sections_are_still_read(self):
        data = _catalogue_dict()
        data["search"] = []
        cat = parse_catalogue(data)
        assert cat.tubes and "search: not an object" in cat.problems


def _places(node: object, place: Tuple = ()) -> Iterator[Tuple]:
    """Where every value of an entry stands, whatever holds it."""
    if isinstance(node, (dict, list)):
        for key, value in (node.items() if isinstance(node, dict) else enumerate(node)):
            yield place + (key,)
            yield from _places(value, place + (key,))


class TestASlipInOneEntryCostsThatEntryAlone:
    """Whatever a hand leaves in whatever field of it: a null for the list of
    the names of one tube ended the reading of the whole catalogue, and the
    reference stood empty."""

    THINGS = (None, 7, "x", [], {}, [None], [[]], {"a": []}, True)

    @staticmethod
    def _with(data: dict, place: Tuple, thing: object) -> dict:
        spoilt = json.loads(json.dumps(data))       # (no part of it is shared)
        node = spoilt
        for key in place[:-1]:
            node = node[key]
        node[place[-1]] = thing
        return spoilt

    @pytest.mark.parametrize("kind", ["tubes", "basings"])
    def test_of_the_catalogue(self, kind: str) -> None:
        data = _catalogue_dict()
        tried = 0
        for name, entry in data[kind].items():
            # (a tube goes with the drawing of its base)
            others = {(part, one) for part in ("tubes", "basings") for one in data[part]
                      if (part, one) != (kind, name) and data[part][one].get("basing") != name}
            for place in _places(entry, (kind, name)):
                for thing in self.THINGS:
                    read = parse_catalogue(self._with(data, place, thing))
                    kept = {(part, one) for part in ("tubes", "basings") for one in getattr(read, part)}
                    assert others <= kept, (place, thing)
                    assert (kind, name) in kept or read.problems, (place, thing)
                    tried += 1
        assert tried > 300

    def test_of_the_panel(self) -> None:
        data = TestParsePanel()._panel()
        data["sockets"]["C"] = copy.deepcopy(data["sockets"]["B"])
        for place in _places(data["sockets"]["B"], ("sockets", "B")):
            for thing in self.THINGS:
                read = parse_panel(self._with(data, place, thing))
                assert "C" in read.sockets and ("B" in read.sockets or read.problems), (place, thing)
        for thing in self.THINGS:
            assert set(parse_panel(self._with(data, ("external", "signals"), thing)).sockets) == {"B", "C"}


class TestTesterIndex:
    def test_every_entry_finds_its_tube_section_and_model(self):
        index = index_tester_entries(parse_catalogue(_catalogue_dict()))
        assert index["PEN"] == tc.EntryLink("PEN", None, "EL84")
        assert index["DUO_1"] == tc.EntryLink("DUO", SECTION_FIRST, "12AT7")
        assert index["DUO_2"] == tc.EntryLink("DUO", SECTION_SECOND, "12AU7")

    def test_an_entry_claimed_twice_keeps_its_first_claim(self):
        data = _catalogue_dict()
        data["tubes"]["DUO"]["tester"]["PEN"] = None
        index = index_tester_entries(parse_catalogue(data))
        assert index["PEN"].tube == "PEN"


def test_path_helper_points_at_the_shipped_config():
    assert tc._config_dir() == Path(tc.__file__).resolve().parents[1] / "config"
