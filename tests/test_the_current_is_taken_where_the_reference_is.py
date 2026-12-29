"""The current of a Health test is compared with its reference at one bias.

The grid of a real tester stands some hundredths of a volt below the bias it is
told. The current read there was set against the one a data sheet gives at the
bias itself: a good ECC83 was 90 % of its card, and one a little worn "weak".
"""
from __future__ import annotations

from typing import Dict, List

import pytest

from app.health_history import (
    COL_IA_PCT, COL_INDEX, EARLIER_CARD_MARK, brought_current_text, cell_notes, previous_test)
from app.health_tab import HealthTab
from i18n_setup import t
from lm19 import health_refs
from lm19.app_config import AppConfig
from lm19.constants import TOPOLOGY_TRIODE_CONNECTED
from lm19.health import (
    BIAS_SERVO_OK, COMPARED_CURRENT_KEY, STEP_BIAS_SERVO_OP, _at_the_bias_of_the_reference, brought_current,
    index_as_counted_now)
from lm19.health_events import STEP_OP
from lm19.health_refs import (
    REFERENCE_GRID_OFF_KEY, REFERENCE_KIND_TYPE, REFERENCE_SOURCE_MEASURED, build_reference_from_measurement,
    resolve_reference, save_type_ref)
from tests._card_tube import CardTube, Connected, every_card, health_test_of
from tests._health_rig import make_health_tab
from tests._tubes_to_match import health_record, health_tab

# (a point over the 300 V of the tester is tested below it, and is another one)
CARDS = [of for of in every_card() if of.card.ug1 < 0.0 and of.card.ua <= of.card.ua_reach]
TIED = [Connected(of.card, TOPOLOGY_TRIODE_CONNECTED, point) for of in CARDS if not of.card.is_triode
        for point in (of.card.nominal_for(TOPOLOGY_TRIODE_CONNECTED),) if point is not None and point.s]
# How near to its card a tube that is its card comes out, per cent.
NEAR = 1.0


def _named(name: str) -> Connected:
    return next(of for of in CARDS if of.card.tube_type == name)


def _tested(name: str = "ECC83", *, emission: float = 1.0, **how: object) -> Dict:
    of = _named(name)
    return health_test_of(of, CardTube(of.card, emission=emission), **{"reads_low": True, **how})


def _metrics(test: Dict) -> Dict:
    return test["health"]["metrics"]


def _as_reference(test: Dict, **values: object) -> Dict:
    """A reference of the type made of a test."""
    return {"id": "made", "label": "made", "source": REFERENCE_SOURCE_MEASURED, "timestamp": test["timestamp"],
            "conditions": test["conditions"], "reference": {**build_reference_from_measurement(test), **values}}


class TestAgainstTheDataSheet:

    @pytest.mark.parametrize("of", CARDS, ids=str)
    def test_a_tube_that_is_its_card_is_a_hundred_per_cent_of_it(self, of: Connected) -> None:
        test = health_test_of(of, CardTube(of.card), reads_low=True)
        assert test["measurement_points"][0]["ug1"] < of.card.ug1 - 0.02, "the grid is to stand lower"
        assert _metrics(test)["ia_pct"] == pytest.approx(100.0, abs=NEAR)
        truly = health_test_of(of, CardTube(of.card))
        assert test["health"]["index"] == pytest.approx(truly["health"]["index"], abs=2.0)

    @pytest.mark.parametrize("of", TIED, ids=str)
    def test_so_it_is_with_its_screen_on_the_anode(self, of: Connected) -> None:
        test = health_test_of(of, CardTube(of.card, of.point), reads_low=True)
        assert _metrics(test)["ia_pct"] == pytest.approx(100.0, abs=NEAR)

    @pytest.mark.parametrize("name", ["ECC83", "6AC7", "EL84"])
    def test_a_worn_one_is_as_worn_whether_the_servo_moves_it_or_not(self, name: str) -> None:
        with_it, without = (_tested(name, emission=0.85, servo=servo) for servo in (True, False))
        assert with_it["health"]["bias_servo"]["status"] == BIAS_SERVO_OK
        assert _metrics(with_it)["ia_plan_pct"] == pytest.approx(85.0, abs=2.0)
        assert _metrics(without)["ia_pct"] == pytest.approx(85.0, abs=2.0)
        assert with_it["health"]["index"] == pytest.approx(without["health"]["index"], abs=3.0)

    def test_what_was_read_stays_as_it_was_read(self) -> None:
        """Only what is compared is brought: the current shown, the power, the
        point of the table."""
        test = _tested()
        read = test["measurement_points"][0]
        assert test["health"]["raw"]["ia_op"] == read["ia"] == brought_current(test).ia_read
        assert test["health"]["pa_op_w"] == pytest.approx(read["ua"] * read["ia"] / 1000.0)
        assert brought_current(test).ug1_read == read["ug1"]
        assert brought_current(test).ug1 == _named("ECC83").card.ug1

    def test_a_tester_that_reads_true_has_nothing_to_bring(self) -> None:
        test = _tested(reads_low=False)
        assert test["health"][COMPARED_CURRENT_KEY] is None and brought_current(test) is None


    def test_the_slope_is_that_of_the_current_it_brings(self) -> None:
        """The servo measures S where it has taken the tube to. A triode by its
        law, 1.2 mA at -2 V, was read at -2.05 V and led to -1.5 V."""
        def draws(volts: float) -> float:
            return 1.2 * ((volts + 4.0) / 2.0) ** 1.5

        def slope(volts: float) -> float:
            return (draws(volts + 1e-4) - draws(volts - 1e-4)) / 2e-4

        for led_to in (-2.05, -1.5):
            brought = _at_the_bias_of_the_reference(draws(-2.05), -2.05, -2.0, 0.0, slope(led_to), draws(led_to))
            assert brought.ia == pytest.approx(draws(-2.0), rel=0.003), led_to


class TestAgainstAReferenceOfTheTester:

    def test_the_same_tube_is_a_hundred_per_cent_of_it(self) -> None:
        reference = _as_reference(_tested())
        assert reference["reference"][REFERENCE_GRID_OFF_KEY] == pytest.approx(-0.05, abs=0.03)
        again = _tested(reference=reference)
        assert _metrics(again)["ia_pct"] == pytest.approx(100.0, abs=0.5)

    def test_one_that_does_not_tell_how_its_grid_stood_is_compared_as_read(self) -> None:
        """Both stood as low: brought to the bias of the plan, the tube would
        be seven per cent better than itself."""
        reference = _as_reference(_tested(), **{REFERENCE_GRID_OFF_KEY: None})
        again = _tested(reference=reference)
        assert again["health"][COMPARED_CURRENT_KEY] is None
        assert _metrics(again)["ia_pct"] == pytest.approx(100.0, abs=0.5)

    @pytest.mark.parametrize("made_low, tested_low", [(True, False), (False, True)])
    def test_the_current_goes_to_where_the_grid_of_the_reference_stood(self, made_low: bool, tested_low: bool) -> None:
        reference = _as_reference(_tested(reads_low=made_low))
        again = _tested(reads_low=tested_low, reference=reference)
        assert brought_current(again) is not None
        # (the current of this tube is a straight line about its point, and the
        # one of a tube is not: half a per cent in a tenth of a volt of an ECC83)
        assert _metrics(again)["ia_pct"] == pytest.approx(100.0, abs=NEAR + 0.5)

    def test_the_median_of_several_tells_the_middle_of_theirs(self) -> None:
        def put(offs: List[object]) -> Dict:
            for number, off in enumerate(offs):
                save_type_ref("ECC83", f"r{number}", {
                    "id": f"r{number}", "reference": {"ia": 1.1 + 0.1 * number, "s": 1.6, REFERENCE_GRID_OFF_KEY: off}})
            return resolve_reference(REFERENCE_KIND_TYPE, "ECC83", "L1", None, _named("ECC83").card)

        assert health_refs.grid_off_v(put([-0.04, -0.07, -0.05])) == pytest.approx(-0.05)
        # (where one of them does not tell, nobody knows where the middle one stood)
        assert health_refs.grid_off_v(put([-0.04, None, -0.05])) is None


class TestTheMedianOfReferencesSomeMadeWithAServo:
    """The servo of a test goes to the current S and R of its reference were
    measured at. Of a median that is one only where every one of them has it."""

    @staticmethod
    def _median(*led_to: object) -> Dict:
        for number, ia_srk in enumerate(led_to):
            save_type_ref("EL84", f"r{number}", {
                "id": f"r{number}", "reference": {"ia": 40.0 + 2.0 * number, "s": 11.0, "r": 38.0, "ia_srk": ia_srk}})
        return resolve_reference(REFERENCE_KIND_TYPE, "EL84", "L1", None, _named("EL84").card)

    def test_some_of_them_give_no_current_of_the_slopes(self) -> None:
        median = self._median(None, 48.0, 49.0)
        assert median["reference"]["ia"] == 42.0
        assert median["reference"].get("ia_srk") is None
        test = _tested("EL84", emission=0.8, servo=True, reference=median)
        assert test["health"]["bias_servo"]["ref_ia"] == 42.0

    def test_all_of_them_give_the_middle_one(self) -> None:
        median = self._median(47.0, 48.0, 49.0)
        assert median["reference"]["ia_srk"] == 48.0
        test = _tested("EL84", emission=0.8, servo=True, reference=median)
        assert test["health"]["bias_servo"]["ref_ia"] == 48.0


# ── what the window says ──

@pytest.fixture
def tab(qapp: object):
    built = make_health_tab(lamps=[_named("ECC83").card])
    built.tube_combo.setCurrentText("ECC83")
    yield built
    built.close()


def _shown(tab: HealthTab, *tests: Dict) -> None:
    tab.history.entries = list(tests)
    tab.history.fill()


class TestTheWindowTellsBothCurrents:

    def test_the_result_and_the_cell_of_the_history(self, tab: HealthTab) -> None:
        test = _tested()
        _shown(tab, test)
        tab.table.selectRow(0)
        brought = brought_current(test)
        said = brought_current_text(test)
        assert f"{brought.ug1:.2f}" in said and f"{brought.ug1_read:.2f}" in said
        for label in (tab.result.pct, tab.result.ia_abs):
            assert said in label.toolTip()
        assert said in tab.table.item(0, COL_IA_PCT).toolTip()
        # the current beside them is the one that was read
        assert f"{test['health']['raw']['ia_op']:.2f}" in tab.result.ia_abs.text()

    def test_nothing_is_said_where_nothing_was_brought(self, tab: HealthTab) -> None:
        test = _tested(reads_low=False)
        _shown(tab, test)
        tab.table.selectRow(0)
        assert brought_current_text(test) == ""
        assert tab.result.pct.toolTip() == t("tip.Health_result_pct")

    def test_the_card_is_not_said_to_have_changed(self) -> None:
        """The value of the card is told by a percentage and the current it is
        of, and that is the one brought."""
        assert cell_notes(_tested(), _named("ECC83").card, AppConfig()) == {}


class TestARecordOfBefore:
    """Its index was counted by the current as read: another scale."""

    @pytest.fixture
    def old(self, monkeypatch: pytest.MonkeyPatch) -> Dict:
        with monkeypatch.context() as before:
            before.setattr("lm19.health._at_the_bias_of_the_reference", lambda *_figures: None)
            test = _tested()
        del test["health"][COMPARED_CURRENT_KEY]
        assert _metrics(test)["ia_pct"] < 95.0
        return {**test, "timestamp": "2026-01-10T10:00:00"}

    def test_it_is_marked_with_what_a_test_would_make_of_it(self, old: Dict) -> None:
        card, cfg = _named("ECC83").card, AppConfig()
        new = _tested()
        now = index_as_counted_now(old, cfg)
        assert now.index == pytest.approx(new["health"]["index"], abs=0.5) and not now.by_the_servo
        mark, said = cell_notes(old, card, cfg)[COL_INDEX]
        assert mark == EARLIER_CARD_MARK and f"{now.index:.0f}" in said
        assert index_as_counted_now(new, cfg) is None

    def test_so_is_one_counted_by_the_current_the_servo_had_set(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Led to the current of the card, a tube at 70 % of it had a third of
        its index at full marks: "strong, 94"."""
        led = health_record("L1", 48.0, 10.0, index=93.9, servo=48.0, ia_plan=33.6, metrics={
            "bias_shift_v": 0.4, "ia_pct": 100.0, "ia_plan_pct": 70.0, "s_pct": 88.5, "screen_score": 100.0})
        cell = health_tab([led], monkeypatch).table.item(0, COL_INDEX)
        assert cell.text() == "94" + EARLIER_CARD_MARK
        assert cell.toolTip() == t("health.Index_by_the_servo", index=80, verdict=t("quality.Good"))

    def test_and_one_of_the_first_servo_that_kept_no_current_of_its_plan(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The reading of that step is among its points: "strong, 103" was the
        best index of a lamp at three quarters of its current."""
        led = health_record("L1", 48.0, 10.0, index=93.9, servo=48.0, metrics={
            "bias_shift_v": 0.4, "ia_pct": 100.0, "s_pct": 88.5, "screen_score": 100.0})
        led["measurement_points"] = [
            {"step": STEP_OP, "ua": 250.0, "ug1": -7.3, "ia": 33.6, "ig2": 3.5},
            {"step": STEP_BIAS_SERVO_OP, "ua": 250.0, "ug1": -6.1, "ia": 48.0, "ig2": 5.0}]
        cell = health_tab([led], monkeypatch).table.item(0, COL_INDEX)
        assert cell.text() == "94" + EARLIER_CARD_MARK
        assert cell.toolTip() == t("health.Index_by_the_servo", index=80, verdict=t("quality.Good"))

    def test_no_change_since_it_is_told(self, old: Dict) -> None:
        """Beside it a tube that is as it was would have got better."""
        card, cfg = _named("ECC83").card, AppConfig()

        def of_one_scale(run: Dict) -> bool:
            return COL_INDEX not in cell_notes(run, card, cfg)

        assert previous_test(_tested(), [old], of_one_scale) is None
