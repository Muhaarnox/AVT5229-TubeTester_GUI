"""A Health test of a triode connection with the screen set away from the
anode is not compared with the catalogue.

The card gives the triode connection with the screen ON the anode; twenty
volts above it the same tube draws another current. The scan already
gives such data no verdict and names the reason; Health compared them
with the card of the connection all the same — an index of 119 %,
"Strong", Ia at the ceiling. Now the catalogue reference of such a plan
carries no values, the run has no percentages, no index and verdict N/A,
and the plan, the reference line and the result say why — with the
offset. A screen within the tolerance of the anode is "on" it, as for
the scan.
"""
from __future__ import annotations

from typing import Any, Dict

import pytest
from PySide6.QtWidgets import QApplication

from app.health_history import (
    no_reference_values_text,
    reference_no_values_line,
)
from app.health_tab import HealthTab
from i18n_setup import t
from lm19.constants import (
    SCREEN_ON_ANODE_TOLERANCE_V,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE_CONNECTED,
)
from lm19.health import HEALTH_VERDICT_NA, plan_mode, plan_screen_offset
from lm19.health_refs import (
    REFERENCE_KIND_DATASHEET,
    REFERENCE_NO_VALUES_KEY,
    REFERENCE_SCREEN_AWAY_KEY,
    resolve_reference,
)
from lm19.label_formats import tracked_screen_text
from tests._health_rig import TIED, health_lamp, health_plan, run_the_plan, tab_of_the_card

pytestmark = pytest.mark.usefixtures("no_waiting")

# a screen set this far from the anode: away from it, either side
AWAY_V = 4.0 * SCREEN_ON_ANODE_TOLERANCE_V
# one within the tolerance: on the anode
NEAR_V = 0.5 * SCREEN_ON_ANODE_TOLERANCE_V


def _values(reference: Dict) -> Dict:
    return reference["reference"]


def _away(offset: float) -> Dict:
    return health_plan(ug2_offset=offset)


def _reference(plan: Dict) -> Dict:
    lamp = health_lamp(tied=TIED)
    return resolve_reference(
        REFERENCE_KIND_DATASHEET, lamp.tube_type, "L1", None, lamp,
        tube_mode=plan_mode(plan, lamp),
        screen_offset_v=plan_screen_offset(plan, lamp))


class TestTheOffsetOfAPlan:

    def test_a_tied_screen_stands_where_it_is_set(self) -> None:
        lamp = health_lamp(tied=TIED)
        assert plan_screen_offset(_away(AWAY_V), lamp) == AWAY_V
        assert plan_screen_offset(_away(-AWAY_V), lamp) == -AWAY_V

    def test_a_screen_on_its_own_supply_has_none(self) -> None:
        lamp = health_lamp(tied=TIED)
        assert plan_screen_offset(health_plan(tied=False, ug2_offset=AWAY_V),
                                  lamp) is None


class TestTheCatalogueReference:

    @pytest.mark.parametrize("offset", [AWAY_V, -AWAY_V])
    def test_away_from_the_anode_it_carries_no_values(
            self, offset: float) -> None:
        reference = _reference(_away(offset))
        assert reference[REFERENCE_NO_VALUES_KEY] == TOPOLOGY_TRIODE_CONNECTED
        assert reference[REFERENCE_SCREEN_AWAY_KEY] == offset
        values = _values(reference)
        assert [values[key] for key in ("ia", "s", "r", "k")] == [None] * 4

    @pytest.mark.parametrize("offset", [0.0, NEAR_V, -NEAR_V,
                                        SCREEN_ON_ANODE_TOLERANCE_V])
    def test_on_the_anode_it_is_the_card_of_the_connection(
            self, offset: float) -> None:
        reference = _reference(_away(offset))
        assert REFERENCE_NO_VALUES_KEY not in reference
        assert _values(reference)["ia"] == TIED.ia

    @pytest.mark.parametrize("mode", [TOPOLOGY_PENTODE, None])
    def test_an_offset_counts_in_the_triode_connection_only(
            self, mode: Any) -> None:
        """The offset given with a pentode (or no) connection is no
        screen away from the anode: the screen has its own supply."""
        lamp = health_lamp(tied=TIED)
        reference = resolve_reference(
            REFERENCE_KIND_DATASHEET, lamp.tube_type, "L1", None, lamp,
            tube_mode=mode, screen_offset_v=AWAY_V)
        assert REFERENCE_NO_VALUES_KEY not in reference
        assert REFERENCE_SCREEN_AWAY_KEY not in reference
        assert _values(reference)["ia"] == lamp.ia

    def test_a_pentode_plan_is_not_touched_by_the_offset(self) -> None:
        reference = _reference(health_plan(ua=250.0, ug1=-7.3, tied=False,
                                           ug2_offset=AWAY_V))
        assert REFERENCE_NO_VALUES_KEY not in reference
        assert _values(reference)["ia"] == 48.0


class TestTheRun:

    def test_no_percentages_no_index_and_the_reason_recorded(self) -> None:
        plan = _away(AWAY_V)
        health = run_the_plan(health_lamp(tied=TIED), plan, reference=_reference(plan))[
            "health"]
        assert [health["metrics"][key] for key in
                ("ia_pct", "s_pct", "r_pct", "k_pct")] == [None] * 4
        assert health["index"] is None
        assert health["verdict"] == HEALTH_VERDICT_NA
        assert health["reference_screen_away_v"] == AWAY_V

    def test_on_the_anode_it_is_compared(self) -> None:
        plan = _away(NEAR_V)
        health = run_the_plan(health_lamp(tied=TIED), plan, reference=_reference(plan))[
            "health"]
        assert health["index"] is not None
        assert health["reference_screen_away_v"] is None

    def test_the_result_names_the_offset(self) -> None:
        plan = _away(AWAY_V)
        measurement = run_the_plan(health_lamp(tied=TIED), plan,
                                   reference=_reference(plan))
        text = no_reference_values_text(measurement)
        assert text == t("health.Reference_screen_away",
                         tube=measurement["tube_type"],
                         screen=tracked_screen_text(AWAY_V, measured=False))
        assert text != t("health.Reference_no_values",
                         tube=measurement["tube_type"])

    def test_a_record_written_before_reads_as_before(self) -> None:
        old = {"tube_type": "EL84", "health": {
            "reference_no_values_for": TOPOLOGY_TRIODE_CONNECTED}}
        assert no_reference_values_text(old) == t(
            "health.Reference_no_values", tube="EL84")


class TestTheTab:

    @pytest.fixture
    def tab(self, qapp: QApplication) -> Any:
        built = tab_of_the_card(health_lamp(tied=TIED))
        built.plan.ug2_track_radio.setChecked(True)
        yield built
        built.close()

    @staticmethod
    def _reason(tab: HealthTab) -> str:
        return reference_no_values_line(tab.tube_combo.currentText(), AWAY_V)

    def test_the_plan_says_why(self, tab: HealthTab) -> None:
        assert self._reason(tab) not in tab.plan.validation_label.text()
        tab.plan.ug2_offset.setValue(AWAY_V)
        assert self._reason(tab) in tab.plan.validation_label.text()
        # the test is still allowed: the tube can be measured
        assert tab._validate_plan() is True

    def test_the_reference_handed_to_a_run_has_no_values(
            self, tab: HealthTab) -> None:
        lamp = tab.ctx.get_lamps()[0]
        assert _values(tab.references.resolve(lamp))["ia"] == TIED.ia
        tab.plan.ug2_offset.setValue(AWAY_V)
        reference = tab.references.resolve(lamp)
        assert reference[REFERENCE_SCREEN_AWAY_KEY] == AWAY_V
        assert _values(reference)["ia"] is None

    def test_the_reference_line_says_why(self, tab: HealthTab) -> None:
        tab.plan.ug2_offset.setValue(AWAY_V)
        tab.references.tell_of_the_one_chosen()
        assert self._reason(tab) in tab.references.ref_info.text()
