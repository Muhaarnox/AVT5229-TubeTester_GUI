"""The tester cards carry what the data sheets print.

A card is where the program takes the nominal of a verdict, the limits a
scan stops at and the heater ceiling from. Its numbers are checked against
tests/test_data/sheet_limits.json — the limits as the pages print them,
one row per sheet — and against the static points of the tube catalogue.
A limit no sheet prints is named there with the reason the card has it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]

from lm19.config import load_lamps
from lm19.tube_catalog import MODE_CIRCUIT_SINGLE, catalogue
from lm19.constants import TOPOLOGY_PENTODE, TOPOLOGY_TRIODE
from lm19.amplifier.constants import CLASS_A_POWER_ABSOLUTE

CARDS: Dict[str, Dict[str, Any]] = {
    card["type"]: card for card in json.loads(
        (PROJECT_ROOT / "config" / "lamps.json").read_text("utf-8"))["lamps"]}
LIMITS: Dict[str, Dict[str, Any]] = json.loads(
    (PROJECT_ROOT / "config" / "lamp_limits.json").read_text("utf-8"))["limits"]
_PRINTED = json.loads(
    (PROJECT_ROOT / "tests" / "test_data" / "sheet_limits.json").read_text("utf-8"))
SHEETS: List[Dict[str, Any]] = _PRINTED["sheets"]
NOT_PRINTED: Dict[str, Dict[str, str]] = _PRINTED["not_printed"]

# field of a card -> field of a sheet row
PRINTED_AS = {"Pa_max": "pa", "Pig2_max": "pg2", "ua_max": "ua",
              "ia_max": "ik", "uh_max": "uh_max", "ih_max": "ih"}
# the heater ceiling of a card where the sheet prints the nominal alone
HEATER_HEADROOM = 1.1
_PLACEHOLDER = "ForFutUse"


def _rows(entry: str) -> List[Dict[str, Any]]:
    return [row for row in SHEETS if entry in row["cards"]]


def _printed(entry: str, field: str, own: bool = False) -> List[float]:
    """The values the sheets of a card print for a limit; ``own`` — without
    the sheets of its twins."""
    return [row[PRINTED_AS[field]] for row in _rows(entry)
            if PRINTED_AS[field] in row and not (own and "twin" in row)]


class TestTheLimits:

    def test_the_two_files_say_the_same(self) -> None:
        assert set(LIMITS) - {_PLACEHOLDER} == set(CARDS)
        for entry, card in CARDS.items():
            assert LIMITS[entry]["source"], entry
            for field in PRINTED_AS:
                assert LIMITS[entry].get(field) == card.get(field), (entry, field)

    # an entry made from that of another card, and one that is no tube
    WITHOUT_ADDRESS = {"GU-29_half", "ForFutUse"}

    def test_every_entry_gives_the_address_of_its_sheet(self) -> None:
        """The name of a document alone does not lead a reader to it."""
        assert {entry for entry, item in LIMITS.items()
                if "://" not in item["source"]} == self.WITHOUT_ADDRESS

    def test_every_card_has_a_sheet(self) -> None:
        without = [e for e in CARDS if not _rows(e) and e not in NOT_PRINTED]
        assert without == []
        assert {e for row in SHEETS for e in row["cards"]} <= set(CARDS)

    @pytest.mark.parametrize("entry", sorted(CARDS))
    def test_every_limit_is_printed_or_explained(self, entry: str) -> None:
        for field in PRINTED_AS:
            value = CARDS[entry].get(field)
            if value is None:
                continue
            explained = NOT_PRINTED.get(entry, {}).get(field)
            if field == "uh_max" and explained is None:
                continue            # see test_the_heater_ceiling
            found = any(value == pytest.approx(p, rel=1e-6)
                        for p in _printed(entry, field))
            # an explanation of a value that is printed would hide the next one
            assert found != bool(explained), (entry, field, value, explained)

    @pytest.mark.parametrize("entry", sorted(CARDS))
    def test_no_limit_is_above_the_sheets_of_the_tube(self, entry: str) -> None:
        """Not above the highest value its own sheets print: the values of
        a stronger twin (6L6GC, 6SN7GTB) are no excuse."""
        above = [field for field in PRINTED_AS
                 if (own := _printed(entry, field, own=True))
                 and CARDS[entry].get(field, 0.0) > max(own) + 1e-9]
        assert above == []

    def test_of_two_columns_the_card_has_the_lower(self) -> None:
        """A sheet may print a design maximum and an absolute one. A scan
        adds its own allowance to the limit of the card: added to the
        absolute one, it ends beyond what the tube stands at all."""
        beyond, sheets = [], 0
        for entry, card in CARDS.items():
            for doc in {row["doc"] for row in _rows(entry)}:
                by_system = {row.get("system"): row for row in _rows(entry)
                             if row["doc"] == doc}
                if not {"design maximum", CLASS_A_POWER_ABSOLUTE} <= set(by_system):
                    continue
                sheets += 1
                design = by_system["design maximum"]
                beyond += [(entry, field) for field, name in (
                    ("Pa_max", "pa"), ("Pig2_max", "pg2"))
                    if design.get(name) and card.get(field, 0.0) > design[name]]
        assert sheets >= 3          # the three KT tubes
        assert beyond == []

    @pytest.mark.parametrize("entry", sorted(CARDS))
    def test_a_limit_the_sheets_print_is_on_the_card(self, entry: str) -> None:
        missing = [field for field in PRINTED_AS
                   if CARDS[entry].get(field) is None and _printed(entry, field, own=True)]
        assert missing == []

    @pytest.mark.parametrize("entry", sorted(CARDS))
    def test_the_heater_ceiling(self, entry: str) -> None:
        card, printed = CARDS[entry], _printed(entry, "uh_max")
        if printed:
            assert card["uh_max"] <= max(printed), entry
            return
        nominal = card["uh"] or self._heater_of_the_sheet(entry)
        assert nominal and card["uh_max"] <= HEATER_HEADROOM * nominal + 0.05, entry

    @staticmethod
    def _heater_of_the_sheet(entry: str) -> Optional[float]:
        """A card of a series heater is fed by current and has no voltage."""
        for tube in catalogue().tubes.values():
            if entry in tube.tester:
                return tube.heater[0].uh
        return None


class TestWhatAScanIsOffered:
    """The ranges the window puts into its fields when a tube is chosen."""

    def test_the_anode_stays_under_the_limit_of_the_card(self) -> None:
        offered = {lamp.tube_type: lamp.ranges["ua"].max
                   for lamp in load_lamps() if lamp.ua_max_limit}
        assert len(offered) > 40
        assert {tube: top for tube, top in offered.items()
                if top > CARDS[tube]["ua_max"]} == {}
        # ... and is not cut where the card allows more
        assert offered["ECC88"] == 130.0 and offered["EL34"] == 300.0

    def test_the_screen_stays_under_what_the_sheets_print(self) -> None:
        above = {}
        for lamp in load_lamps():
            printed = [row["ug2"] for row in _rows(lamp.tube_type)
                       if "ug2" in row and "twin" not in row]
            if printed and lamp.ranges["ug2"].max > max(printed):
                above[lamp.tube_type] = (lamp.ranges["ug2"].max, max(printed))
        assert above == {}


class TestTheNominalPoint:

    # The point of this card is that of a bench, not of the sheet: 180 V on
    # both electrodes is above the 12 W and the 75 mA of the tube.
    ABOVE_ITS_LIMITS = {"6P18P"}
    # whole volts times whole milliamps of a printed point
    ROUNDING = 1.002

    @pytest.mark.parametrize("entry", sorted(CARDS))
    def test_it_stands_within_the_limits(self, entry: str) -> None:
        card = CARDS[entry]
        loads = {
            "ua_max": card["ua"],
            "Pa_max": card["ua"] * card["ia"] / 1000.0,
            "Pig2_max": card["ug2"] * card["ig2"] / 1000.0,
            "ia_max": card["ia"] + card["ig2"],
        }
        over = [field for field, load in loads.items()
                if card.get(field) is not None
                and load > card[field] * self.ROUNDING]
        assert bool(over) == (entry in self.ABOVE_ITS_LIMITS), over

    @pytest.mark.parametrize("entry", sorted(CARDS))
    def test_the_nominals_a_verdict_needs_are_there(self, entry: str) -> None:
        card = CARDS[entry]
        assert card["s"] > 0.0
        assert (card["ig2"] > 0.0) == (card["topology"] == TOPOLOGY_PENTODE)
        # three digits of nines are the end of a scale, not a resistance
        assert 99.9 not in (card["r"], card["k"])

    @pytest.mark.parametrize("entry", sorted(
        e for e, c in CARDS.items()
        if c["topology"] == TOPOLOGY_TRIODE and c["r"] and c["k"]))
    def test_the_three_of_a_triode_fit_together(self, entry: str) -> None:
        """Barkhausen: S * Ri = mu. A sheet rounds each of them."""
        card = CARDS[entry]
        assert card["s"] * card["r"] == pytest.approx(card["k"], rel=0.12)

    # its sheet gives S at 100 to 150 mA, and the Soviet one that of a twin
    # with another nominal point
    SLOPE_OF_A_RANGE = {"6AS7"}
    # no sheet of the tube prints S together with a current
    WITHOUT_A_SLOPE = {"GU-29", "GU-29_half"}

    def test_the_slope_is_that_of_a_sheet_at_the_current_of_the_card(self) -> None:
        """A card may stand where no sheet prints a point (the -30 V of the
        6N5S are beyond the tester). The slope of a tube goes with the cube
        root of its current: carried over so from a printed point, it is
        that of the card."""
        unmatched = set()
        for tube in catalogue().tubes.values():
            for entry in tube.tester:
                card = CARDS[entry]
                carried = [v["s"] * (card["ia"] / v["ia"]) ** (1.0 / 3.0)
                           for v in (mode.values for mode in tube.modes
                                     if mode.circuit == MODE_CIRCUIT_SINGLE
                                     and mode.connection == card["topology"])
                           if v.get("s") and v.get("ia")
                           and 0.4 < card["ia"] / v["ia"] < 2.6]
                if not carried:
                    unmatched.add(entry)
                elif entry not in self.SLOPE_OF_A_RANGE:
                    assert any(card["s"] == pytest.approx(s, rel=0.06)
                               for s in carried), (entry, card["s"], carried)
        assert unmatched == self.WITHOUT_A_SLOPE

    def test_a_card_at_a_printed_point_carries_its_figures(self) -> None:
        """Where the voltages of a card are those of a static point of its
        sheets, the currents and the slope are too — those of one of the
        sheets at least: at 265 V on the screen an EL34 has 11 mA/V on
        three of them and 12.5 on the fourth."""
        compared = 0
        for tube in catalogue().tubes.values():
            for entry in tube.tester:
                card = CARDS[entry]
                here = [mode.values for mode in tube.modes
                        if self._at_the_point(card, mode)
                        and self._same_system(card, mode.values)]
                compared += bool(here)
                for name in ("ia", "ig2", "s"):
                    printed = [v[name] for v in here if v.get(name)]
                    assert not printed or any(
                        card[name] == pytest.approx(value, rel=0.03)
                        for value in printed), (entry, name, printed)
        assert compared >= 35

    @staticmethod
    def _at_the_point(card: Dict[str, Any], mode: Any) -> bool:
        v = mode.values
        names = ["ua", "ug1"] + (["ug2"] if card["topology"] == TOPOLOGY_PENTODE else [])
        # a bias worked out from a cathode resistor leaves open what the
        # other voltages are counted from
        return (mode.circuit == MODE_CIRCUIT_SINGLE
                and mode.connection == card["topology"]
                and "ug1" not in mode.computed
                and all(v.get(name) == pytest.approx(card[name], abs=0.051)
                        for name in names))

    @staticmethod
    def _same_system(card: Dict[str, Any], values: Dict[str, Any]) -> bool:
        """The two systems of an ECC832 share a sheet: the current tells
        which of them a point is of."""
        ia = values.get("ia")
        return ia is not None and 0.5 < ia / card["ia"] < 2.0
