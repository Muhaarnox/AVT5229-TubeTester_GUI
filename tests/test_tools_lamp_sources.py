"""Guards of the tools that make the lamp catalogue.

- extract_lamps.py: BOOTSTRAP-ONLY — running with an existing
  lamps.json is forbidden without --force-overwrite; placeholder
  types are filtered unconditionally; manual lamps are carried over.
- revise_lamp_params_from_tdsl.py: _to_float on negative ranges;
  ug2/ig2 None semantics against clobbering the nominal.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_tool(name: str):
    script_path = PROJECT_ROOT / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"{name}_under_test", script_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def xl():
    return _load_tool("extract_lamps")


@pytest.fixture(scope="module")
def tdsl():
    return _load_tool("revise_lamp_params_from_tdsl")


# Firmware names are built from per-char tokens — exactly 9 chars.
_FIRMWARE_SNIPPET = """
lamprom[FLAMP] = {
{'E','C','C','8','3','_','G','1','1', 63, 30, 20, 250, 12, 0, 0, 16, 625, 1000},
{'P','w','r','S','u','p','p','l','y', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
{'F','o','r','F','u','t','U','s','e', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
};
"""


@pytest.fixture
def fake_paths(xl, tmp_path, monkeypatch):
    fw = tmp_path / "TTesterLCD.c"
    fw.write_text(_FIRMWARE_SNIPPET, encoding="utf-8")
    out = tmp_path / "lamps.json"
    monkeypatch.setattr(xl, "FIRMWARE", fw)
    monkeypatch.setattr(xl, "OUT", out)
    monkeypatch.setattr(xl, "LIMITS", tmp_path / "lamp_limits.json")
    return out


def _lamp_types(out: Path) -> list[str]:
    data = json.loads(out.read_text(encoding="utf-8"))
    return [x["type"] for x in data["lamps"]]


# ═══════════════════════════════════════════════════════════════════
#  extract_lamps.py: what it keeps, what it starts from
# ═══════════════════════════════════════════════════════════════════

class TestExtractLampsGuard:

    def test_initial_export_writes_without_flag(self, xl, fake_paths):
        assert xl.main([]) == 0
        assert fake_paths.exists()
        assert "ECC83" in _lamp_types(fake_paths)

    def test_placeholders_filtered_unconditionally(self, xl, fake_paths):
        """Conditionality discriminator: the existing file has
        NO manual 6P18P — the old PwrSupply filter was dead in this
        branch, and ForFutUse was never filtered."""
        xl.main([])
        types = _lamp_types(fake_paths)
        assert "PwrSupply" not in types
        assert "ForFutUse" not in types

    def test_rerun_refused_without_flag(self, xl, fake_paths, capsys):
        """Bootstrap-only: a re-run without --force-overwrite is
        forbidden, the file stays untouched, a warning is printed."""
        xl.main([])
        before = fake_paths.read_text(encoding="utf-8")
        fake_paths.write_text(before.replace("ECC83", "ECC83X"),
                              encoding="utf-8")  # manual edit
        marked = fake_paths.read_text(encoding="utf-8")
        assert xl.main([]) == 2
        assert fake_paths.read_text(encoding="utf-8") == marked, \
            "refused run must not touch the curated file"
        err = capsys.readouterr().err
        assert "REFUSED" in err and "force-overwrite" in err

    def test_force_overwrite_carries_manual_lamps(self, xl, fake_paths):
        """A manually added lamp (absent from the
        firmware, like GU-29) survives forced regen; a placeholder not."""
        manual = {"type": "GU-29", "socket": "J", "topology": TOPOLOGY_PENTODE,
                  "uh": 12.6, "Pa_max": 40.0}
        fake_paths.write_text(json.dumps(
            {"lamps": [manual, {"type": "PwrSupply"}]},
            ensure_ascii=False), encoding="utf-8")
        assert xl.main(["--force-overwrite"]) == 0
        data = json.loads(fake_paths.read_text(encoding="utf-8"))
        by_type = {x["type"]: x for x in data["lamps"]}
        assert "GU-29" in by_type
        assert by_type["GU-29"]["Pa_max"] == 40.0
        assert "PwrSupply" not in by_type
        assert "ECC83" in by_type

    def test_manual_6p18p_still_replaces_firmware(self, xl, fake_paths):
        """6P18P mechanism regression: a manual record replaces the
        firmware one and is not duplicated by the carry-over."""
        fw = xl.FIRMWARE
        snippet = fw.read_text(encoding="utf-8").replace(
            "{'E','C','C','8','3','_','G','1','1'",
            "{'6','P','1','8','P','_','B','0','2'")
        fw.write_text(snippet, encoding="utf-8")
        curated = {"type": "6P18P", "socket": "B", "uh": 6.3,
                   "Pa_max": 12.0}
        fake_paths.write_text(json.dumps({"lamps": [curated]}),
                              encoding="utf-8")
        assert xl.main(["--force-overwrite"]) == 0
        data = json.loads(fake_paths.read_text(encoding="utf-8"))
        entries = [x for x in data["lamps"] if x["type"] == "6P18P"]
        assert len(entries) == 1, "manual 6P18P must not be duplicated"
        assert entries[0]["Pa_max"] == 12.0, "manual curation must win"

    def test_help_does_not_execute(self, xl, fake_paths):
        """Without argparse --help EXECUTED the script, overwriting the
        config."""
        xl.main([])
        before = fake_paths.read_text(encoding="utf-8")
        with pytest.raises(SystemExit) as exc:
            xl.main(["--help"])
        assert exc.value.code == 0
        assert fake_paths.read_text(encoding="utf-8") == before


class TestTheAnodeOfARow:
    """A row of the firmware table ends in socket, anode, warm-up; the
    tester itself measures a row of anode 2 with its second anode."""

    _TABLE = """
lamprom[FLAMP] = {
{'E','C','C','8','3','2','G','1','1',126,  0, 85,250, 105,  0,   0, 22, 77,170 },
{'E','C','C','8','3','2','G','2','1',126,  0, 20,250,  12,  0,   0, 16,625,999 },
{'E','C','C','8','2','_','G','1','1',126,  0, 85,250, 105,  0,   0, 22, 77,170 },
{'E','C','C','8','2','_','G','2','1',126,  0, 85,250, 105,  0,   0, 22, 77,170 },
{'E','C','L','8','2','P','J','2','2', 63,  0,115,170, 410,170, 650, 75,160, 95 },
{'P','C','C','8','4','_','G','1','1',  0, 30, 15, 90, 120,  0,   0, 60,  0,  0 },
{'P','C','C','8','4','_','G','2','1',  0, 30, 15, 90, 120,  0,   0, 60,  0,  0 },
};
"""

    @pytest.fixture
    def cards(self, xl, fake_paths):
        xl.FIRMWARE.write_text(self._TABLE, encoding="utf-8")
        assert xl.main([]) == 0
        data = json.loads(fake_paths.read_text(encoding="utf-8"))
        return {x["type"]: x for x in data["lamps"]}

    def test_rows_that_differ_make_two_cards_each_with_its_own_anode(self, cards):
        first, second = cards["ECC832_1"], cards["ECC832_2"]
        assert (first["ug1"], second["ug1"]) == (-8.5, -2.0)
        assert first["anodes"] == 1 and "anode_default" not in first
        assert second["anodes"] == 2 and second["anode_default"] == 2

    def test_rows_alike_make_one_card_of_two_anodes(self, cards):
        card = cards["ECC82"]
        assert card["anodes"] == 2 and card["anode_default"] == 1

    def test_a_single_row_keeps_the_anode_it_names(self, cards):
        assert cards["ECL82P"]["anodes"] == 2 and cards["ECL82P"]["anode_default"] == 2

    def test_a_tube_its_socket_does_not_fit_goes_to_the_connector(self, cards):
        assert cards["PCC84"]["socket"] == "J"
        assert cards["ECC82"]["socket"] == "G"

    def test_no_working_key_is_left_in_a_card(self, cards):
        assert not any(key.startswith("_") for card in cards.values() for key in card)

    def test_an_export_of_the_shipped_table_agrees_with_the_cards(self, xl, tmp_path,
                                                                  monkeypatch):
        """Where a tube is plugged in, the anode it is measured with and its
        limits: an export that differs would undo a correction."""
        if not xl.FIRMWARE.exists():
            pytest.skip("the firmware source is not in this checkout")
        curated = json.loads(xl.OUT.read_text(encoding="utf-8"))["lamps"]
        monkeypatch.setattr(xl, "OUT", tmp_path / "lamps.json")
        assert xl.main([]) == 0
        exported = {x["type"]: x for x in
                    json.loads(xl.OUT.read_text(encoding="utf-8"))["lamps"]}
        keys = ("socket", "anodes", "anode_default", "Pa_max", "Pig2_max", "ua_max",
                "ia_max", "uh_max", "ih_max")
        both = [card for card in curated if card["type"] in exported]
        assert len(both) == len(exported) > 40
        assert [(card["type"], key, exported[card["type"]].get(key), card.get(key))
                for card in both for key in keys
                if exported[card["type"]].get(key) != card.get(key)] == []


# ═══════════════════════════════════════════════════════════════════
#  _to_float on ranges with negative numbers
# ═══════════════════════════════════════════════════════════════════

class TestToFloat:

    @pytest.mark.parametrize("text,expected", [
        ("-2--4", -3.0),    # range of two negatives — old crash
        ("-2-4", 1.0),      # negative first — old crash
        ("2--4", -1.0),     # negative second
        ("2-4", 3.0),       # plain range
        ("2 - 4", 3.0),     # with spaces
        ("-5", -5.0),       # BOUNDARY: single negative — NOT a range
        ("5", 5.0),
        ("1,5", 1.5),       # comma decimal
    ])
    def test_table(self, tdsl, text, expected):
        assert tdsl._to_float(text) == pytest.approx(expected)

    @pytest.mark.parametrize("text", ["", "abc", "3-", "-"])
    def test_unparseable_returns_none(self, tdsl, text):
        assert tdsl._to_float(text) is None


# ═══════════════════════════════════════════════════════════════════
#  Ug2/ig2 None semantics (do not clobber the nominal with 0)
# ═══════════════════════════════════════════════════════════════════

class TestExtractNominal:

    _BASE_ROW = {"VaV": "250", "Vg1V": "-2", "IamA": "10",
                 "SmA/V": "5", "RaΩ": "10000"}

    def test_pentode_missing_vg2_stays_none(self, tdsl):
        """The discriminator: the old `ug2 or 0.0` yielded 0.0 which
        passed the `if v is not None` merge filter and clobbered the
        nominal."""
        nom = tdsl._extract_nominal(dict(self._BASE_ROW), TOPOLOGY_PENTODE)
        assert nom is not None
        assert nom["ug2"] is None
        assert nom["ig2"] is None   # twin

    def test_pentode_present_vg2_parsed(self, tdsl):
        row = dict(self._BASE_ROW, **{"Vg2V": "250", "Ig2mA": "2.5"})
        nom = tdsl._extract_nominal(row, TOPOLOGY_PENTODE)
        assert nom["ug2"] == pytest.approx(250.0)
        assert nom["ig2"] == pytest.approx(2.5)

    def test_triode_literal_zero_preserved(self, tdsl):
        """The triode branch stores a literal 0.0 — semantics, not a skip."""
        nom = tdsl._extract_nominal(dict(self._BASE_ROW), TOPOLOGY_TRIODE)
        assert nom["ug2"] == 0.0
        assert nom["ig2"] == 0.0

    def test_none_survives_merge_filter(self, tdsl):
        """Contract with the main() merge loop (`if v is not None`):
        None from the builder must preserve the existing nominal."""
        nom = tdsl._extract_nominal(dict(self._BASE_ROW), TOPOLOGY_PENTODE)
        lamp = {"ug2": 250.0, "ig2": 2.0}
        for k, v in nom.items():
            if v is not None:
                lamp[k] = v
        assert lamp["ug2"] == 250.0
        assert lamp["ig2"] == 2.0


# ═══════════════════════════════════════════════════════════════════
#  The tools that fetch from TDSL write over values read from the sheets
# ═══════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("name", ["sync_tdsl_limits", "revise_lamp_params_from_tdsl"])
class TestTdslIsAskedForTwice:

    @pytest.fixture
    def tool(self, name, tmp_path, monkeypatch):
        mod = _load_tool(name)
        for attr, text in (("LAMPS_PATH", _CARDS), ("LIMITS_PATH", _LIMITS)):
            copy = tmp_path / f"{attr}.json"
            copy.write_text(text, encoding="utf-8", newline="")
            monkeypatch.setattr(mod, attr, copy)
        if hasattr(mod, "REPORT_PATH"):
            monkeypatch.setattr(mod, "REPORT_PATH", tmp_path / "report.md")
        return mod

    def test_refused_without_the_flag(self, tool, monkeypatch, capsys):
        monkeypatch.setattr(tool, "_fetch", lambda url: pytest.fail("asked TDSL"))
        assert tool.main([]) == 2
        assert tool.LAMPS_PATH.read_text("utf-8") == _CARDS
        assert tool.LIMITS_PATH.read_text("utf-8") == _LIMITS
        said = capsys.readouterr().err
        assert "REFUSED" in said and "--force-overwrite" in said

    def test_with_the_flag_it_goes_to_tdsl(self, tool, monkeypatch):
        asked = []

        def fetch(url):
            asked.append(url)
            raise OSError("no network in a test")

        monkeypatch.setattr(tool, "_fetch", fetch)
        assert tool.main(["--force-overwrite"]) == 0
        assert asked and all("tdsl" in url for url in asked)


_CARDS = json.dumps({"lamps": [
    {"type": "EL84", "topology": TOPOLOGY_PENTODE, "uh": 6.3, "ua": 250.0,
     "ug1": -7.3, "ia": 48.0, "ug2": 250.0, "ig2": 5.5}]})
_LIMITS = json.dumps({"limits": {"EL84": {"Pa_max": 12.0, "source": "a sheet"}}})
