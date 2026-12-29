"""Guards on the shipped tube catalogue and socket panel.

Every check below is a function that returns its complaints. The shipped
data must give none, and each check is also run on a corrupted copy that
it must complain about — a guard that cannot fail does not guard.

Completeness is taken from the sources of truth (``lamps.json``, the
reference model table), not from a hand list. The lists of what is not
entered yet are two-way: an entry described AND still listed fails as
well, so they only shrink — the data stage of the plan empties them.
"""
from __future__ import annotations

import copy
import dataclasses
import unicodedata
from typing import Dict, List, Optional, Tuple

import pytest

from lm19.config import LampConfig, find_lamp, load_lamps
from lm19.constants import TOPOLOGY_PENTODE
from lm19.tube_catalog import (
    ELECTRODE_ANODE,
    ELECTRODE_CATHODE,
    ELECTRODE_FREE,
    ELECTRODE_GRID1,
    GROUND_SIGNALS,
    MODE_CLASS_A2,
    MODE_CLASS_AB2,
    Basing,
    Catalogue,
    Panel,
    PinElectrode,
    SIGNAL_A1,
    SIGNAL_A2,
    SIGNAL_G1,
    SIGNAL_G2,
    SIGNAL_H1,
    SIGNAL_H2,
    SIGNAL_K,
    load_catalogue,
    load_panel,
    socket_fit_problems,
    index_tester_entries,
)
from lm19.tube_params import list_tubes, lookup_tube
from lm19.tube_reference import TubeRecord, build_records, external_wiring
from lm19.tube_search import search

SOVIET_PE = chr(0x41F)

# Tester entries (lamps.json types) the catalogue does not describe yet.
NOT_YET_ENTERED: frozenset = frozenset()
# Reference models (tube_params.json keys) no catalogue tube uses yet.
NOT_YET_MODELS: frozenset = frozenset()
# Tester entries whose card puts them on a panel socket their pinout does
# not fit: a finding about the card, not about the catalogue, shown as a
# misfit in the window until the card is corrected.
KNOWN_MISFITS: Dict[str, str] = {}

# the transmitting triodes of the reference (211, 845) are rated at 1250 V
# on the plate; a slipped digit lands far beyond
_MAX_PLATE_V = 1500.0
_MAX_POSITIVE_BIAS_V = 0.0


@pytest.fixture(scope="module")
def cat() -> Catalogue:
    return load_catalogue()


@pytest.fixture(scope="module")
def lamps() -> List[LampConfig]:
    return load_lamps()


# ── the checks ──────────────────────────────────────────────────────────

def _key(name: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKC", name).casefold()
                   if ch.isalnum())


def uncited(cat: Catalogue) -> List[str]:
    out = [f"basing {b.key}" for b in cat.basings.values() if b.source.page is None]
    for tube in cat.tubes.values():
        out += [f"{tube.key} mode {i + 1}" for i, m in enumerate(tube.modes)
                if m.source.page is None]
    return out


def misfits(cat: Catalogue, lamps: List[LampConfig]) -> Dict[str, List[str]]:
    """Tester entries on a panel socket whose pinout the socket contradicts."""
    pan = load_panel()
    out: Dict[str, List[str]] = {}
    for entry, link in index_tester_entries(cat).items():
        lamp = find_lamp(lamps, entry)
        socket = pan.sockets.get(lamp.socket) if lamp else None
        tube = cat.tubes[link.tube]
        if socket is None or tube.basing is None:
            continue
        problems = socket_fit_problems(tube, cat.basings[tube.basing], socket,
                                       lamp, link.section)
        if problems:
            out[entry] = problems
    return out


def name_clashes(cat: Catalogue) -> Dict[str, List[str]]:
    """Name keys that belong to more than one catalogue tube."""
    owners: Dict[str, set] = {}
    for tube in cat.tubes.values():
        spellings = [tube.key] + [n.name for n in tube.names] + list(tube.tester)
        for spelling in spellings:
            owners.setdefault(_key(spelling), set()).add(tube.key)
    return {k: sorted(v) for k, v in owners.items() if len(v) > 1}


def implausible_modes(cat: Catalogue) -> List[str]:
    out = []
    for tube in cat.tubes.values():
        for i, mode in enumerate(tube.modes):
            v, where = mode.values, f"{tube.key} mode {i + 1}"
            if not 0.0 < v.get("ua", 0.0) <= _MAX_PLATE_V:
                out.append(f"{where}: plate voltage {v.get('ua')}")
            for name in ("ia", "s", "ri", "mu", "ra", "pout", "rk"):
                if name in v and v[name] <= 0.0:
                    out.append(f"{where}: {name} {v[name]} is not positive")
            if "thd" in v and not 0.0 < v["thd"] < 100.0:
                out.append(f"{where}: distortion {v['thd']} %")
            positive_grid = mode.mode_class in (MODE_CLASS_A2, MODE_CLASS_AB2)
            if "ug1" in v and v["ug1"] > _MAX_POSITIVE_BIAS_V and not positive_grid:
                out.append(f"{where}: grid {v['ug1']} V in class {mode.mode_class}")
            if mode.connection == TOPOLOGY_PENTODE and "ug2" not in v:
                out.append(f"{where}: a pentode mode without the screen voltage")
    return out


def other_models(cat: Catalogue, lamps: List[LampConfig]
                 ) -> Dict[str, Tuple[Optional[str], Optional[str]]]:
    """Entries whose name finds another reference model (what the model
    dialog, the amplifier, the SPICE export and the simulator do) than the
    one the catalogue names: {entry: (found, named)}."""
    out = {}
    for entry, link in index_tester_entries(cat).items():
        if find_lamp(lamps, entry) is None:
            continue
        ref = lookup_tube(entry)
        found, named = (ref.name if ref else None), cat.tubes[link.tube].model_of(entry)
        if found != named:
            out[entry] = (found, named)
    return out


def _on_the_connector(records: List[TubeRecord], pan: Panel) -> List[TubeRecord]:
    return [r for r in records if r.lamp is not None and r.tube is not None
            and r.socket == pan.external_letter]


def miswired(records: List[TubeRecord], pan: Panel) -> List[str]:
    """What is wrong with the wiring told for the external connector: a
    terminal of the tube two feeds reach (the two grounds may share one),
    a feed the card needs that reaches nothing."""
    out = []
    for rec in _on_the_connector(records, pan):
        leads = {lead.signal: lead.pins for lead in external_wiring(rec, pan)}
        feeds: Dict[int, set] = {}
        for signal, pins in leads.items():
            for pin in pins:
                feeds.setdefault(pin, set()).add(signal)
        out += [f"{rec.key}: pin {pin} on {' + '.join(sorted(signals))}"
                for pin, signals in sorted(feeds.items())
                if len(signals) > 1 and not signals <= GROUND_SIGNALS]
        needed = [(SIGNAL_A1, SIGNAL_A2)[rec.lamp.measuring_anode - 1], SIGNAL_K, SIGNAL_G1,
                  SIGNAL_H1, SIGNAL_H2]
        if not rec.lamp.is_triode:
            needed.append(SIGNAL_G2)
        out += [f"{rec.key}: {signal} reaches nothing" for signal in needed if not leads[signal]]
    return out


def joined_on_the_panel(records: List[TubeRecord], pan: Panel) -> List[str]:
    """Cards that measure the two systems of a tube at once from a socket of
    the panel: its contacts keep the anodes apart, only a connector of the
    user's own can join them."""
    return [r.key for r in records if r.systems_together and r.socket != pan.external_letter]


# ── the shipped data ────────────────────────────────────────────────────

class TestTheShippedFiles:
    def test_they_load_without_a_problem(self, cat):
        assert cat.problems == ()
        assert load_panel().problems == ()

    def test_every_basing_and_every_mode_cites_a_page(self, cat):
        assert uncited(cat) == []

    def test_the_modes_are_physically_plausible(self, cat):
        assert implausible_modes(cat) == []


    def test_a_sheet_that_counts_from_the_ground_is_told_from_the_cathode(self, cat):
        """The sheet of the 6S19P prints 110 V and -7 V to the ground, with
        130 ohms in the cathode. The mode had the first of them as it stood: a
        tube reads the 95 mA of the sheet at 98 V to its cathode, and at 110 V
        some 130 of them."""
        (mode,) = cat.tubes["6S19P"].modes
        said = mode.values
        across_the_cathode = said["rk"] * said["ia"] / 1000.0
        assert said["ua"] == pytest.approx(110.0 - across_the_cathode)
        assert said["ug1"] == pytest.approx(-7.0 - across_the_cathode)
        assert {"ua", "ug1"} <= mode.computed           # neither is printed there


class TestCompleteness:
    def test_every_tester_entry_is_described_or_pending(self, cat, lamps):
        entries = {lamp.tube_type for lamp in lamps}
        claimed = set(index_tester_entries(cat))
        assert claimed <= entries, f"claims of unknown entries: {claimed - entries}"
        assert entries - claimed == NOT_YET_ENTERED
        assert not claimed & NOT_YET_ENTERED

    def test_no_tester_entry_is_claimed_by_two_tubes(self, cat):
        claims: Dict[str, List[str]] = {}
        for tube in cat.tubes.values():
            for entry in tube.tester:
                claims.setdefault(entry, []).append(tube.key)
        assert {e: t for e, t in claims.items() if len(t) > 1} == {}

    def test_every_model_named_exists(self, cat):
        known = set(list_tubes())
        named = {tube.model_of(entry) for tube in cat.tubes.values()
                 for entry in tube.tester} | {t.model for t in cat.tubes.values()}
        named.discard(None)
        assert named - known == set()

    def test_every_reference_model_is_used_or_pending(self, cat):
        used = {tube.model_of(entry) for tube in cat.tubes.values()
                for entry in tube.tester} | {t.model for t in cat.tubes.values()}
        assert set(list_tubes()) - used == NOT_YET_MODELS

    def test_related_tubes_exist_or_are_pending(self, cat):
        missing = [(t.key, link.tube) for t in cat.tubes.values()
                   for link in t.related
                   if link.tube not in cat.tubes and link.tube not in NOT_YET_ENTERED]
        assert missing == []


class TestPinoutsAgreeWithThePanel:
    def test_every_tube_on_a_panel_socket_fits_it_or_is_a_known_finding(self, cat, lamps):
        assert set(misfits(cat, lamps)) == set(KNOWN_MISFITS)

    def test_at_least_one_tube_is_checked_on_each_kind_of_base(self, cat, lamps):
        """An empty check passes vacuously; the pilot covers three bases."""
        pan = load_panel()
        bases = {pan.sockets[find_lamp(lamps, entry).socket].base
                 for entry in index_tester_entries(cat)
                 if find_lamp(lamps, entry).socket in pan.sockets}
        assert len(bases) >= 2


class TestTheModelOfAnEntry:
    def test_its_name_finds_the_model_the_catalogue_names(self, cat, lamps):
        assert other_models(cat, lamps) == {}


class TestTheExternalConnector:
    def test_the_wiring_told_feeds_every_electrode_once(self, cat, lamps):
        pan = load_panel()
        records = build_records(lamps, cat)
        assert len(_on_the_connector(records, pan)) >= 2
        assert miswired(records, pan) == []

    def test_anodes_are_joined_only_where_the_user_wires_them(self, cat, lamps):
        pan = load_panel()
        records = build_records(lamps, cat)
        assert any(r.systems_together for r in records)
        assert joined_on_the_panel(records, pan) == []


class TestCardsOfTubesOfTwoSystems:
    def test_the_card_of_the_pair_is_two_of_the_cards_of_one(self, cat, lamps):
        """Two systems in parallel: the current, S and what may be
        dissipated add up, the load halves, the voltages and the factor of
        the grids stay."""
        records = build_records(lamps, cat)
        compared = 0
        for pair in (r for r in records if r.systems_together):
            for one in (r for r in records if r.tube is pair.tube and r.section is None
                        and not r.systems_together):
                compared += 1
                for name in ("ia", "ig2", "s", "pa_max", "pig2_max", "ia_max_limit"):
                    assert getattr(pair.lamp, name) == pytest.approx(
                        2.0 * getattr(one.lamp, name)), (pair.key, name)
                assert pair.lamp.ra == pytest.approx(one.lamp.ra / 2.0)
                for name in ("ua", "ug1", "ug2", "uh", "k", "ua_max_limit", "socket",
                             "topology", "warmup_s"):
                    assert getattr(pair.lamp, name) == getattr(one.lamp, name), (pair.key, name)
        assert compared >= 1

    def test_a_system_like_another_type_has_the_card_of_that_type(self, cat, lamps):
        """ECC832: its sheet gives one system the values of the ECC82 and
        sends to that type for the limits, the other to the ECC83."""
        compared = 0
        for tube in cat.tubes.values():
            for entry, scope in tube.tester.items():
                like = cat.tubes.get(scope.model) if scope.model else None
                if like is None or like is tube:
                    continue
                card = find_lamp(lamps, entry)
                for other in (find_lamp(lamps, name) for name in like.tester):
                    compared += 1
                    for name in ("ua", "ug1", "ia", "s", "r", "k", "pa_max", "ua_max_limit",
                                 "ia_max_limit"):
                        assert getattr(card, name) == getattr(other, name), (
                            entry, other.tube_type, name)
        assert compared >= 2


class TestNames:
    # what a tube is sold and asked for under, beside its own name
    SOLD_AS = {
        "ECC83": ("12AX7A", "12AX7WA", "E83CC", "7025", "5751", "6681", "CV4004"),
        "ECC82": ("12AU7A", "E82CC", "5814A", "6189", "CV4003"),
        "ECC81": ("12AT7WA", "E81CC", "6201", "6060", "CV4024"),
        "ECC88": ("E88CC", "6922", "7308", "E188CC", "CCa", "6\u041d23\u041f", "6N23P-EV"),
        "EF86": ("6267", "Z729", "6\u041632\u041f", "6J32P"),
        "EL34": ("6CA7", "6\u041f27\u0421"), "EL84": ("6BQ5", "7189", "6\u041f14\u041f-\u0415\u0420", "EL84M"),
        "ECL82P": ("6BM8", "6\u04243\u041f"), "6L6G": ("5881", "6\u041f3\u0421", "6P3S-E"),
        "6SN7": ("6SN7GTB", "6\u041d8\u0421", "VT-231"), "6SL7": ("6\u041d9\u0421", "VT229"),
        "6N1P": ("6\u041d1\u041f-\u0415\u0412", "6N1P-VI"), "6N2P": ("6\u041d2\u041f-\u0415\u0412",),
        "6SC7": ("6\u041d10\u0421",), "ECC91": ("6J6", "6\u041d15\u041f"), "GU-29": ("829B", "\u0413\u0423-29"),
        "6AS7": ("6080", "6\u041d13\u0421", "ECC230"), "6SJ7": ("6\u04168", "5693"), "6AC7": ("1852", "6\u04164"),
    }

    @pytest.mark.parametrize("entry", sorted(SOLD_AS))
    def test_a_tube_is_found_by_what_it_is_sold_as(self, cat, lamps, entry):
        """6Zh32P in its own letters found nothing, with an EF86 in the list."""
        records = build_records(lamps, cat)
        for name in self.SOLD_AS[entry]:
            found = [records[hit.index].key for hit in search(records, name, cat.search)]
            assert entry in found[:3], (name, found[:5])

    def test_a_name_belongs_to_one_tube(self, cat):
        assert name_clashes(cat) == {}

    def test_a_tube_with_a_set_of_its_own_uses_it(self, cat):
        """The names of a tube lead to the set it names: a tube that named
        another's while it has one would be drawn with the wrong tube."""
        sets = set(list_tubes())
        assert [t.key for t in cat.tubes.values()
                if t.key in sets and t.model != t.key] == []


# ── the checks must be able to fail ─────────────────────────────────────

def _corrupt_pins(cat: Catalogue, basing_key: str, swap: Dict[int, int]) -> Catalogue:
    basing = cat.basings[basing_key]
    pins = dict(basing.pins)
    for a, b in swap.items():
        pins[a], pins[b] = basing.pins[b], basing.pins[a]
    bad = Basing(key=basing.key, base=basing.base, pins=pins,
                 top_caps=basing.top_caps, source=basing.source,
                 cross_check=basing.cross_check, layout=basing.layout)
    basings = dict(cat.basings)
    basings[basing_key] = bad
    return Catalogue(tubes=cat.tubes, basings=basings, search=cat.search,
                     problems=cat.problems)


class TestTheChecksCanFail:
    def test_a_heater_moved_onto_the_cathode_pin_misfits(self, cat, lamps):
        el84 = cat.tubes["EL84"].basing
        assert "EL84" in misfits(_corrupt_pins(cat, el84, {3: 4}), lamps)

    def test_an_anode_swapped_with_a_grid_misfits(self, cat, lamps):
        assert "EL84" in misfits(_corrupt_pins(cat, cat.tubes["EL84"].basing, {7: 2}), lamps)

    def test_the_wrong_pinout_of_the_old_el90_note_misfits(self, cat, lamps):
        """The note had the heater on 4-5; socket F feeds 3-4."""
        el90 = cat.tubes["EL90"].basing
        assert "EL90" in misfits(_corrupt_pins(cat, el90, {3: 5}), lamps)

    def test_a_section_swap_on_a_dual_triode_misfits(self, cat, lamps):
        sn7 = cat.tubes["6SN7"].basing
        assert "6SN7" in misfits(_corrupt_pins(cat, sn7, {2: 3}), lamps)

    def test_a_model_of_the_other_system_is_named(self, cat, lamps):
        tube = copy.deepcopy(cat.tubes["ECC832"])
        first, second = (tube.tester[e] for e in ("ECC832_1", "ECC832_2"))
        object.__setattr__(tube, "tester", {"ECC832_1": second, "ECC832_2": first})
        bad = Catalogue(dict(cat.tubes, ECC832=tube), cat.basings, cat.search, ())
        assert set(other_models(bad, lamps)) == {"ECC832_1", "ECC832_2"}

    @staticmethod
    def _with_pin(cat: Catalogue, basing_key: str, pin: int, electrodes: tuple) -> Catalogue:
        basing = cat.basings[basing_key]
        bad = dataclasses.replace(basing, pins={**basing.pins, pin: electrodes})
        return dataclasses.replace(cat, basings={**cat.basings, basing_key: bad})

    def test_a_grid_on_the_cathode_pin_of_the_connector_is_named(self, cat, lamps):
        key = cat.tubes["PCC84"].basing
        pin = cat.basings[key].pins_of(ELECTRODE_CATHODE)[0]
        bad = self._with_pin(cat, key, pin, cat.basings[key].pins[pin]
                             + (PinElectrode(ELECTRODE_GRID1),))
        found = miswired(build_records(lamps, bad), load_panel())
        assert found == [f"PCC84: pin {pin} on {SIGNAL_G1} + {SIGNAL_K}"]

    def test_an_electrode_the_connector_does_not_reach_is_named(self, cat, lamps):
        key = cat.tubes["GU-29"].basing
        pin = cat.basings[key].pins_of(ELECTRODE_CATHODE)[0]
        bad = self._with_pin(cat, key, pin, (PinElectrode(ELECTRODE_FREE),))
        found = miswired(build_records(lamps, bad), load_panel())
        assert found == [f"GU-29: {SIGNAL_K} reaches nothing",
                         f"GU-29_half: {SIGNAL_K} reaches nothing"]

    def test_anodes_joined_on_a_panel_socket_are_named(self, cat, lamps):
        one_anode = [dataclasses.replace(lamp, anodes=1) if lamp.tube_type == "ECC83" else lamp
                     for lamp in lamps]
        assert joined_on_the_panel(build_records(one_anode, cat), load_panel()) == ["ECC83"]

    def test_a_name_given_to_two_tubes_clashes(self, cat):
        twin = copy.deepcopy(cat.tubes["6SN7"])
        object.__setattr__(twin, "key", "TWIN")
        tubes = dict(cat.tubes, TWIN=twin)
        assert name_clashes(Catalogue(tubes, cat.basings, cat.search, ()))

    def test_an_implausible_mode_is_named(self, cat):
        tube = copy.deepcopy(cat.tubes["EL84"])
        mode = tube.modes[0]
        object.__setattr__(mode, "values", dict(mode.values, ia=-48.0))
        tubes = dict(cat.tubes, EL84=tube)
        assert implausible_modes(Catalogue(tubes, cat.basings, cat.search, ()))

    @pytest.mark.parametrize("ua, named", [(_MAX_PLATE_V, False), (_MAX_PLATE_V * 10, True),
                                           (0.0, True)])
    def test_a_plate_voltage_out_of_reach_is_named(self, cat, ua, named):
        # a slipped digit (2500 for 250) is past any tube of the reference
        tube = copy.deepcopy(cat.tubes["EL84"])
        mode = tube.modes[0]
        object.__setattr__(mode, "values", dict(mode.values, ua=ua))
        found = implausible_modes(Catalogue(dict(cat.tubes, EL84=tube), cat.basings,
                                            cat.search, ()))
        assert any("plate voltage" in p and p.startswith("EL84") for p in found) is named

    def test_a_basing_without_a_page_is_named(self, cat):
        basing = cat.basings[cat.tubes["EL84"].basing]
        source = copy.deepcopy(basing.source)
        object.__setattr__(source, "page", None)
        bad = Basing(basing.key, basing.base, basing.pins, basing.top_caps, source,
                     basing.cross_check, basing.layout)
        basings = dict(cat.basings, **{basing.key: bad})
        assert uncited(Catalogue(cat.tubes, basings, cat.search, ()))

    def test_the_key_folds_width_case_and_separators(self):
        wide = "".join(chr(0xFF00 + ord(c) - 0x20) for c in "EL84")
        assert _key(wide) == _key("el-84") == _key("EL 84")
        assert _key("6" + SOVIET_PE) != _key("6P")


def test_pin_electrode_is_hashable_for_set_checks():
    assert len({PinElectrode(ELECTRODE_ANODE), PinElectrode(ELECTRODE_ANODE)}) == 1
