"""Unit tests for tube_params reference database.

Covers:
  - Database loading and indexing
  - Name extraction from lamps.json type codes
  - Names (Western ↔ European ↔ Soviet): the catalogue's, one list
  - Combo tube section mapping (PCL86/ECL86/ECL82, ECC832)
  - Whose set stands in for a tube without one of its own
  - Public API: lookup_tube
"""

import os
import json
from types import SimpleNamespace
from unittest import mock

import pytest

from lm19 import tube_params
from lm19.tube_catalog import catalogue, index_tester_entries
from lm19.tube_params import (
    lookup_tube,
    list_tubes,
    names_of_set,
    reference_borrowed_from,
    _extract_base_type,
)
from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    MODEL_TYPE_DEMPWOLF,
    MODEL_TYPE_KOREN,
)
from lm19.tube_search import spellings


# ======================================================================
# Database loading
# ======================================================================

class TestTubeParamsLoading:
    """Test tube_params.json loading and indexing."""

    def test_database_loads(self):
        """Database should load without errors."""
        tubes = list_tubes()
        assert len(tubes) > 10, "Should have many tube entries"

    def test_12ax7_exists(self):
        """12AX7 should be in the database."""
        ref = lookup_tube("12AX7")
        assert ref is not None
        assert ref.name == "12AX7"
        assert ref.topology == TOPOLOGY_TRIODE

    def test_a_set_is_read_as_the_file_holds_it(self):
        """Every Koren number of every entry reaches the program: a key
        read under another name would leave a default behind."""
        path = os.path.join(os.path.dirname(__file__), "..", "config", "tube_params.json")
        with open(path, encoding="utf-8") as f:
            stored = json.load(f)["tubes"]
        assert set(stored) == set(list_tubes())
        for key, item in stored.items():
            koren = lookup_tube(key).koren
            assert {name: getattr(koren, name) for name in item["koren"]} == item["koren"], key

    def test_12ax7_capacitances(self):
        """12AX7 should have capacitance values."""
        ref = lookup_tube("12AX7")
        assert ref.caps is not None
        assert ref.caps.ccg > 0
        assert ref.caps.cgp > 0
        assert ref.caps.ccp > 0

    def test_kt88_pentode(self):
        """KT88 should be a pentode with kg2."""
        ref = lookup_tube("KT88")
        assert ref is not None
        assert ref.topology == TOPOLOGY_PENTODE
        assert ref.koren is not None
        assert ref.koren.kg2 is not None
        assert ref.koren.kg2 > 0


# ======================================================================
# Name resolution
# ======================================================================

class TestTubeParamsNameResolution:
    """Test mapping from lamps.json type codes to database entries."""

    def test_caps_triode_fields(self):
        """Triode caps: ccg, cgp, ccp, and no pentode fields."""
        caps = lookup_tube("12AX7").caps
        assert caps is not None
        # TubeLib values for 12AX7
        assert caps.ccg == pytest.approx(1.6)
        assert caps.cgp == pytest.approx(1.6)
        assert caps.ccp == pytest.approx(0.33)
        # Pentode-specific fields should be 0
        assert caps.ccg1 == pytest.approx(0.0)

    def test_caps_pentode_fields(self):
        """Pentode caps: ccg1, ccg2, cpg1, cg1g2, ccp from TubeLib."""
        caps = lookup_tube("EL84").caps
        assert caps is not None
        # TubeLib pentode values for EL84
        assert caps.ccg1 == pytest.approx(10.8)
        assert caps.ccg2 == pytest.approx(0.0)
        assert caps.cpg1 == pytest.approx(0.5)
        assert caps.cg1g2 == pytest.approx(0.0)
        assert caps.ccp == pytest.approx(6.5)
        # Triode-only fields must be 0 on a pentode entry
        assert caps.ccg == pytest.approx(0.0), "triode ccg not used for pentodes"
        assert caps.cgp == pytest.approx(0.0), "triode cgp not used for pentodes"

    def test_caps_pentode_el34(self):
        """Philips EL34 (1969), p. 2: 15.2, at most 1.1, and 8.4 pF."""
        caps = lookup_tube("EL34").caps
        assert caps is not None
        assert caps.ccg1 == pytest.approx(15.2)
        assert caps.cpg1 == pytest.approx(1.1)
        assert caps.ccp == pytest.approx(8.4)


@pytest.mark.parametrize("asked, base", [
    ("ECC81", "ECC81"), ("6N1P", "6N1P"), ("6SL7", "6SL7"), ("E180CC", "E180CC"),
    ("PCL86T", "PCL86_triode"), ("ECL86P", "ECL86_pentode")])
def test_the_section_of_a_combined_tube_is_its_last_letter(asked, base):
    """A letter after a combined tube names its section; a letter that is
    part of the name stays in it."""
    assert _extract_base_type(asked) == base


@pytest.mark.parametrize("asked, name, topology", [
    ("EL84", "EL84", TOPOLOGY_PENTODE),
    # a set of its own: 53 mA where the EL84 gives 14
    ("6P18P", "6P18P", TOPOLOGY_PENTODE),
    ("PCL86T", "PCL86_triode", TOPOLOGY_TRIODE),
    ("PCL86P", "PCL86_pentode", TOPOLOGY_PENTODE),
    # the card at -8.5 V and 10.5 mA measures the medium-mu system (pins
    # 1-3), which the 12DW7 sheet calls similar to the 12AU7; the one at
    # -2 V and 1.2 mA the high-mu system (pins 6-8), similar to the 12AX7
    ("ECC832_1", "12AU7", TOPOLOGY_TRIODE),
    ("ECC832_2", "12AX7", TOPOLOGY_TRIODE),
])
def test_the_set_of_a_tube(asked, name, topology):
    found = lookup_tube(asked)
    assert found is not None
    assert (found.name, found.topology) == (name, topology)


@pytest.mark.parametrize("asked, name", [
    ("12AX7A", "12AX7"), ("EL34B", "EL34"), ("ECC83S", "12AX7"), ("6J4P", None), ("6J4", "6AC7")])
def test_a_letter_after_the_name_is_a_version_of_the_tube_or_another_tube(asked, name):
    """The P of a Soviet name says that the bulb is a miniature one: a 6J4P is
    no 6J4, and took its parameters without a word."""
    found = lookup_tube(asked)
    assert (found.name if found else None) == name


def test_a_name_no_one_knows_has_no_set():
    assert lookup_tube("XXXX") is None


# ======================================================================
# The names: one list, the catalogue's
# ======================================================================

# The names the reference file listed beside its sets before the catalogue
# became the only list of names: each of them still finds its set. A name
# dropped from the catalogue, or given to another tube, shows up here.
_NAMES_OF_SETS = {
    "12AX7": ("ECC83", "6N2P", "ECC803", "7025", "5751", "CV4004", "B339", "B759"),
    "12AU7": ("ECC82", "ECC802", "5814", "CV4003", "B329"),
    "12AT7": ("ECC81", "ECC801", "6201", "CV4024"),
    "6DJ8": ("ECC88", "6922", "PCC88", "7308", "CV5358", "E88CC"),
    "6SN7": ("6SN7GT", "6SN7GTB", "6SN7GTA", "CV1988", "6N8S", "6\u041d8\u0421"),
    "6SL7": ("6SL7GT", "CV1985", "6N9S", "6\u041d9\u0421"),
    "ECC35": ("ECC35",),
    "6AS7": ("6AS7G", "6080", "6N13S", "6520"),
    "6N5S": ("6N5S",),
    "ECC85": ("6AQ8",),
    "6N1P": ("6N1P",),
    "E180CC": ("7062",),
    "E182CC": ("7119",),
    "6N6P": ("6\u041d6\u041f",),
    "6N30P": ("6H30Pi", "6H30", "6\u041d30\u041f"),
    "6S19P": ("6\u042119\u041f",),
    "ECC91": ("6J6", "CV858"),
    "PCC84": ("7AN7",),
    "PCC85": ("9AQ8",),
    "6N3P": ("2C51", "5670", "396A", "6CC42", "6\u041d3\u041f"),
    "6N7S": ("6N7", "6N7G", "6\u041d7\u0421"),
    "6S2S": ("6J5GT", "6\u04212\u0421"),
    "EL34": ("6CA7", "E34L", "7D11"),
    "KT77": ("KT77",),
    "KT88": ("KT90",),
    "EL84": ("6BQ5", "6P14P", "6\u041f14\u041f", "N709", "CV2975"),
    "6P18P": ("6P18P", "6\u041f18\u041f"),
    "6L6": ("6L6GC", "6L6G", "5881", "7027", "6P3S", "6\u041f3\u0421"),
    "6V6": ("6V6GT", "6V6S", "6\u041f6\u0421", "7184"),
    "6F6": ("6F6S", "6\u04246\u0421", "6F6GT"),
    "EF86": ("6267", "6CF8", "Z729"),
    "6SJ7": ("6SJ7GT", "6Zh8", "6\u04168"),
    "6AC7": ("1852", "6J4", "6\u04164", "6F10", "6AC7GT", "1511", "VR136"),
    "6P1P": ("6\u041f1\u041f",),
    "EL90": ("6AQ5", "6005"),
    "EL95": ("6DL5",),
    "6550": ("6550A",),
    "300B": ("WE300B",),
    "2A3": ("RCA 2A3",),
    "845": ("845A", "845B", "RCA 845"),
    "211": ("VT-4C", "VT4C"),
    "KT120": ("Tung-Sol KT120",),
}
# tubes drawn with the set of another tube, and whose it is
_BORROWERS = {"6N2P": "12AX7", "PCC88": "6DJ8", "7027": "6L6",
              "ECC832_1": "12AU7", "ECC832_2": "12AX7"}


class TestTheNamesAreTheCatalogues:

    def test_every_former_name_finds_its_set(self):
        assert sum(len(n) for n in _NAMES_OF_SETS.values()) >= 113
        lost = {name: key for key, names in _NAMES_OF_SETS.items() for name in names
                if lookup_tube(name) is None or lookup_tube(name).name != key}
        assert lost == {}

    def test_every_name_of_a_catalogue_tube_finds_the_set_it_names(self):
        wrong = []
        for tube in catalogue().tubes.values():
            if tube.model is None:
                continue
            for name in (tube.key, *(known.name for known in tube.names)):
                found = lookup_tube(name)
                if found is None or found.name != tube.model:
                    wrong.append((tube.key, name, found and found.name))
        assert wrong == []

    def test_every_tester_entry_finds_the_set_the_catalogue_gives_it(self):
        links = {entry: link.model for entry, link in index_tester_entries(catalogue()).items()
                 if link.model}
        assert len(links) > 50
        assert {entry: lookup_tube(entry).name for entry in links} == links

    def test_the_reference_file_lists_no_names_of_its_own(self):
        path = os.path.join(os.path.dirname(__file__), "..", "config", "tube_params.json")
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        assert "section_map" not in data
        assert [key for key, item in data["tubes"].items() if "aliases" in item] == []

    def test_a_name_is_found_in_the_spelling_of_the_search(self):
        """Lower case, spaces and dashes, the native script with letters
        that look like those of the other: what the window finds, the
        model lookup finds."""
        for written, key in (("6p14p", "EL84"), ("el 84", "EL84"), ("vt4c", "211"),
                             ("6\u043f18\u043f", "6P18P"), ("6\u041d1\u041f", "6N1P"),
                             ("6C19\u041f", "6S19P")):
            found = lookup_tube(written)
            assert found is not None, ascii(written)
            assert found.name == key, ascii(written)

    def test_a_name_the_user_made_up_finds_nothing(self):
        """The name of a file is not the name of a tube: the caller says
        which tube the data are of."""
        for written in ("EL84_L1", "my tube", "ECC83 pair 2", ""):
            assert lookup_tube(written) is None, written

    def test_the_names_of_a_set_are_those_of_its_own_tube(self):
        names = names_of_set("12AX7")
        assert names[0] == "12AX7"
        assert "ECC83" in names
        # another tube, drawn with this set
        borrower = catalogue().tubes["6N2P"]
        assert borrower.model == "12AX7"
        assert borrower.names
        for name in ("6N2P", *(known.name for known in borrower.names)):
            assert name not in names
        assert names_of_set("PCL86_triode") == ["PCL86_triode"]


class TestWhichNameWins:
    """No name of the shipped catalogue stands for two sets; should one
    ever, the nearer meaning wins: the key of a set is that set, a tester
    entry its own tube, and only then the other names of the tubes."""

    def test_the_key_then_the_entry_then_the_names(self):
        tube = SimpleNamespace
        cat = SimpleNamespace(search=catalogue().search, tubes={
            "T1": tube(key="T1", model="SETA", names=(tube(name="SETB"),)),
            "T2": tube(key="T2", model="SETB", names=(tube(name="ENTRY1"),))})
        entries = {"ENTRY1": SimpleNamespace(model="SETA", tube="T1")}
        with mock.patch.object(tube_params, "catalogue", lambda: cat), \
                mock.patch.object(tube_params, "index_tester_entries", lambda _cat: entries):
            index = tube_params._index_names({"SETA": object(), "SETB": object()})

        def meant(name):
            return index[spellings(name, cat.search)[0]]

        assert (meant("SETB").set_key, meant("SETB").tube) == ("SETB", None)
        assert (meant("ENTRY1").set_key, meant("ENTRY1").tube) == ("SETA", "T1")
        assert (meant("T2").set_key, meant("T2").tube) == ("SETB", "T2")


class TestWhoseSetStandsIn:

    def test_the_borrowers_are_named_with_their_lenders(self):
        for name, lender in _BORROWERS.items():
            assert reference_borrowed_from(name) == lender
            assert lookup_tube(name).name == lender

    def test_a_tube_with_its_own_set_borrows_nothing(self):
        for name in ("EL84", "6P14P", "ECC83", "6P18P", "PCL86T", "12AX7A", "ECC81_G11",
                     "PCL86_pentode"):
            assert lookup_tube(name) is not None, name
            assert reference_borrowed_from(name) is None, name

    def test_a_tube_nobody_knows_borrows_nothing(self):
        assert reference_borrowed_from("XXXX") is None

    def test_the_firmware_form_of_a_borrower_is_one_too(self):
        assert reference_borrowed_from("6N2P__G11") == "12AX7"
        assert reference_borrowed_from("ECC832G21") == "12AX7"


class TestTheCatalogueTubeOfAName:
    """The tube a name belongs to, not the one its set was made for."""

    def test_a_tube_drawn_with_the_set_of_another_is_itself(self):
        for name, lender in (("7027", "6L6"), ("PCC88", "6DJ8"), ("6N2P", "12AX7")):
            assert tube_params.reference_borrowed_from(name) == lender
            assert tube_params.catalogue_tube_of(name) == name

    def test_any_name_of_it_will_do(self):
        for name, tube in (("ECC83", "12AX7"), ("12AX7", "12AX7"), ("KT90", "KT88"),
                           ("ECL82T", "ECL82"), ("ECC832_1", "ECC832")):
            assert tube_params.catalogue_tube_of(name) == tube

    def test_an_unknown_name_is_of_no_tube(self):
        assert tube_params.catalogue_tube_of("no such tube") is None


class TestTheWidthOfTheBendOfASet:
    """A Dempwolf set may say how the bend of its cut-off widens; the
    published ones do not, and theirs has one width."""

    _PUBLISHED = {"mu": 100, "G": 2.2e-3, "gamma": 1.26, "C": 3.4,
                  "Gg": 6.2e-4, "xi": 1.3, "Cg": 9.9}

    @pytest.mark.parametrize("more, width", [({}, 0.0), ({"Kw": 0.004}, 0.004)])
    def test_it_is_what_the_set_says(self, more, width):
        read = {}
        tube_params._load_tube_entry(
            "A", {MODEL_TYPE_DEMPWOLF: {**self._PUBLISHED, **more}}, read)
        assert read["A"].dempwolf.Kw == width


class TestTubeParamsConcurrency:
    """The reference database is loaded once, and no caller sees it half
    built: the loader is held inside its load while a second caller asks."""

    def test_a_second_caller_waits_for_the_first_load(self, monkeypatch):
        import threading
        import lm19.tube_params as tp

        monkeypatch.setattr(tp, "_db", None)
        monkeypatch.setattr(tp, "_lookup", None)
        inside, release = threading.Event(), threading.Event()
        real_entry = tp._load_tube_entry
        held = []

        def entry(key, item, db):
            if not held:
                held.append(key)
                inside.set()
                release.wait(timeout=10.0)
            return real_entry(key, item, db)

        monkeypatch.setattr(tp, "_load_tube_entry", entry)
        found = {}
        first = threading.Thread(
            target=lambda: found.setdefault("first", tp.lookup_tube("EL84")))
        second = threading.Thread(
            target=lambda: found.setdefault("second", tp.lookup_tube("EL84")))
        first.start()
        try:
            assert inside.wait(timeout=10.0), "the loader never started"
            assert tp._db is None, "the database is published half built"
            second.start()
            second.join(timeout=0.3)
            assert second.is_alive(), "the second caller did not wait"
        finally:
            release.set()
            first.join(timeout=10.0)
            second.join(timeout=10.0)
        assert found["first"].name == "EL84"
        assert found["second"].name == "EL84"
        assert len(held) == 1


class TestCorruptDbDegradation:
    """A hand-edited typo must degrade loudly, not crash lookup_tube with a raw exception (and retry the parse on
    every subsequent lookup because _db stayed None)."""

    @pytest.fixture()
    def reload_with(self, tmp_path, monkeypatch):
        """The database read anew from a file that holds this; what there was
        comes back after the test."""
        import lm19.tube_params as tp

        def reload_with(content: str):
            path = tmp_path / "tube_params.json"
            path.write_text(content, encoding="utf-8")
            monkeypatch.setattr(tp, "_db", None)
            monkeypatch.setattr(tp, "_lookup", None)
            monkeypatch.setattr(tp, "_resolve_config_path", lambda: path)
            found = tp.lookup_tube("EL84")
            return found, tp._db is not None, tp
        return reload_with

    def test_corrupt_json_degrades_without_raise(self, reload_with):
        result, loaded, _ = reload_with("{broken json")
        assert result is None
        # _db must be published (empty) — no re-parse retry per lookup
        assert loaded

    def test_broken_entry_skipped_others_load(self, reload_with):
        content = json.dumps({"tubes": {
            "BADTUBE": {MODEL_TYPE_KOREN: {"mu": 100}},          # missing ex/kg1/...
            "EL84": {"topology": TOPOLOGY_PENTODE,
                     MODEL_TYPE_KOREN: {"mu": 19, "ex": 1.35, "kg1": 570,
                                        "kp": 105, "kvb": 12, "kg2": 4500}},
        }})
        result, loaded, _ = reload_with(content)
        assert loaded
        assert result is not None  # healthy entry survives
        assert result.koren.mu == pytest.approx(19)
