"""A pentode tested with its screen tied to the anode is compared with the
values of that connection — or, where its card gives none, with nothing.

Wired as a triode a pentode is another tube as far as its numbers go: an
internal resistance of a couple of kilohms instead of forty, a current
into anode and screen together. Health compared it with the pentode
values of its card all the same: R at four per cent of "nominal", the
anode current against a pentode's — verdicts that said nothing of the
tube. Now the catalogue reference is the one of the connection the plan
tests the tube in; the current compared is the one of anode and screen
together; and where the card gives no values for the connection there
are no percentages and no index, and the plan, the reference line and
the result say why.
"""
from __future__ import annotations

import dataclasses
from typing import Any, Dict, List, Optional

import pytest
from PySide6.QtWidgets import QApplication

import lm19.health as health_core
import lm19.health_refs as health_refs
from app.health_history import (
    cathode_current_text,
    no_reference_values_text,
)
from app.health_tab import HealthTab
from i18n_setup import t
from lm19.config import LampConfig
from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
)
from lm19.health import (
    HEALTH_VERDICT_NA,
    compared_current,
    plan_mode,
    reference_gap,
)
from lm19.health_refs import (
    REFERENCE_KIND_DATASHEET,
    REFERENCE_KIND_TYPE,
    REFERENCE_NO_VALUES_KEY,
    REFERENCE_SOURCE_DATASHEET,
    build_reference_from_measurement,
    reference_point,
    resolve_reference,
    save_type_ref,
)
from tests._health_rig import (
    TIED,
    FakeClient,
    health_config,
    health_lamp,
    health_plan,
    run_the_plan,
    tab_of_the_card,
)

pytestmark = pytest.mark.usefixtures("no_waiting")


# The pentode values of the card of ``health_lamp``: 48 mA, 11 mA/V, 40 kOhm,
# 19 at 250 V / -7.3 V with 5.5 mA of screen current; its values in triode
# connection are ``TIED``. This one gives the current there and nothing else.
TIED_CURRENT_ONLY = dataclasses.replace(TIED, s=0.0, r=0.0, k=0.0)


def _datasheet(lamp: LampConfig, mode: Optional[str]) -> Dict:
    return resolve_reference(REFERENCE_KIND_DATASHEET, lamp.tube_type, "L1", None,
                             lamp, tube_mode=mode)


def _values(reference: Dict) -> Dict:
    return reference["reference"]


class TestTheCatalogueReferenceIsTheOneOfTheConnection:

    def test_as_a_pentode_it_is_the_pentode_values(self) -> None:
        lamp = health_lamp(tied=TIED)
        for mode in (TOPOLOGY_PENTODE, None):
            values = _values(_datasheet(lamp, mode))
            # the K of a pentode's card is µg1g2, compared as that
            assert (values["ia"], values["s"], values["r"],
                    values["mu_g1g2"], values["k"]) == (
                48.0, 11.0, 40.0, 19.0, None)
            assert values["screen_ratio"] == pytest.approx(5.5 / 48.0)
            assert REFERENCE_NO_VALUES_KEY not in _datasheet(lamp, mode)

    def test_with_the_screen_on_the_anode_it_is_the_values_of_that(
            self) -> None:
        reference = _datasheet(health_lamp(tied=TIED), TOPOLOGY_TRIODE_CONNECTED)
        values = _values(reference)
        assert (values["ia"], values["s"], values["r"], values["k"]) == (
            34.0, 7.5, 2.4, 18.0)
        # there is no share of the screen to compare in that connection
        assert values["screen_ratio"] is None
        assert reference["source"] == REFERENCE_SOURCE_DATASHEET
        assert REFERENCE_NO_VALUES_KEY not in reference

    def test_what_the_card_leaves_out_is_no_value_and_not_a_zero(
            self) -> None:
        values = _values(_datasheet(health_lamp(tied=TIED_CURRENT_ONLY),
                                    TOPOLOGY_TRIODE_CONNECTED))
        assert values["ia"] == 34.0
        assert (values["s"], values["r"], values["k"]) == (None, None, None)

    def test_a_card_without_such_values_gives_none_and_says_which(
            self) -> None:
        reference = _datasheet(health_lamp(), TOPOLOGY_TRIODE_CONNECTED)
        assert reference[REFERENCE_NO_VALUES_KEY] == TOPOLOGY_TRIODE_CONNECTED
        values = _values(reference)
        assert [values[key] for key in ("ia", "s", "r", "k",
                                        "screen_ratio")] == [None] * 5
        # the heater is the same heater in any connection
        assert values["rh"] == pytest.approx(6.3 / 0.76)

    def test_a_true_triode_is_its_own_card_in_any_mode(self) -> None:
        lamp = health_lamp(TOPOLOGY_TRIODE)
        for mode in (TOPOLOGY_TRIODE, TOPOLOGY_TRIODE_CONNECTED, None):
            reference = _datasheet(lamp, mode)
            assert _values(reference)["ia"] == 48.0
            assert REFERENCE_NO_VALUES_KEY not in reference
            # and its point is its catalogue point: no screen in it
            assert reference_point(reference, lamp) == {
                "ua": 250.0, "ug1": -7.3, "ug2": 0.0}

    def test_a_measured_reference_is_not_touched_by_the_mode(self) -> None:
        measured = {"id": "nos", "label": "NOS", "source": "measured",
                    "tube_type": "EL84", "active": True,
                    "reference": {"ia": 30.0, "s": 7.0}}
        health_refs.save_type_ref("EL84", "nos", measured)
        found = resolve_reference(
            "type", "EL84", "L1", None, health_lamp(),
            tube_mode=TOPOLOGY_TRIODE_CONNECTED)
        assert _values(found)["ia"] == 30.0
        assert REFERENCE_NO_VALUES_KEY not in found


class TestThePointOfSuchAReference:

    def test_it_is_the_catalogue_point_of_the_connection(self) -> None:
        lamp = health_lamp(tied=TIED)
        point = reference_point(
            _datasheet(lamp, TOPOLOGY_TRIODE_CONNECTED), lamp)
        # the screen of the point stands where its anode does
        assert point == {"ua": TIED.ua, "ug1": TIED.ug1,
                         "ug2": TIED.ua}

    def test_a_reference_without_values_has_no_point(self) -> None:
        lamp = health_lamp()
        assert reference_point(
            _datasheet(lamp, TOPOLOGY_TRIODE_CONNECTED), lamp) is None

    def test_a_plan_at_the_pentode_point_stands_off_it(self) -> None:
        """The grid bias of the pentode point is not the one the data
        sheet gives for the triode connection."""
        lamp = health_lamp(tied=TIED)
        reference = _datasheet(lamp, TOPOLOGY_TRIODE_CONNECTED)
        assert reference_gap(health_plan(), lamp, reference).off == ()
        assert reference_gap(health_plan(ug1=-7.3), lamp, reference).off == (
            "ug1",)
        lowered = health_plan(ug2_offset=-50.0)
        assert reference_gap(lowered, lamp, reference).off == ("ug2",)

    def test_the_mode_of_a_plan(self) -> None:
        pentode, triode = health_lamp(), health_lamp(TOPOLOGY_TRIODE)
        assert plan_mode(health_plan(tied=True), pentode) == (
            TOPOLOGY_TRIODE_CONNECTED)
        assert plan_mode(health_plan(tied=False), pentode) == TOPOLOGY_PENTODE
        assert plan_mode(health_plan(tied=True), triode) == TOPOLOGY_TRIODE
        assert plan_mode(None, pentode) == TOPOLOGY_PENTODE


# ── the run ────────────────────────────────────────────────────────────


def _op(measurement: Dict) -> Dict:
    return next(point for point in measurement["measurement_points"]
                if point.get("step") == "op")


class TestTheCurrentCompared:

    def test_of_anode_and_screen_together_where_they_are_tied(self) -> None:
        point = {"ia": 26.2, "ig2": 3.1}
        assert compared_current(point, tied=True) == pytest.approx(29.3)
        assert compared_current(point, tied=False) == pytest.approx(26.2)
        assert compared_current({"ia": 26.2}, tied=True) == pytest.approx(
            26.2)

    def test_the_run_scores_that_current_against_the_card_of_the_connection(
            self) -> None:
        measurement = run_the_plan(health_lamp(tied=TIED), health_plan())
        point = _op(measurement)
        assert point["ig2"] > 1.0
        together = point["ia"] + point["ig2"]
        metrics = measurement["health"]["metrics"]
        assert metrics["ia_pct"] == pytest.approx(100.0 * together / 34.0)
        # not the anode alone, and not against the pentode's 48 mA
        assert metrics["ia_pct"] != pytest.approx(100.0 * point["ia"] / 34.0)
        assert metrics["ia_pct"] != pytest.approx(100.0 * together / 48.0)
        assert measurement["health"]["cathode_current"] is True

    def test_the_index_takes_the_current_of_the_two_together(self) -> None:
        """With the current the only component of the index, the index
        is the percentage of that current."""
        only_current = health_config(health_weight_ia=1.0, health_weight_s=0.0,
                                     health_weight_rh=0.0, health_weight_screen=0.0,
                                     health_weight_emission=0.0)
        measurement = run_the_plan(health_lamp(tied=TIED), health_plan(), cfg=only_current)
        point = _op(measurement)
        together = point["ia"] + point["ig2"]
        assert measurement["health"]["index"] == pytest.approx(
            100.0 * together / 34.0)
        assert measurement["health"]["index"] != pytest.approx(
            100.0 * point["ia"] / 34.0)

    def test_as_a_pentode_the_anode_current_alone_is_scored(self) -> None:
        measurement = run_the_plan(health_lamp(tied=TIED),
                                   health_plan(ua=250.0, ug1=-7.3, tied=False))
        point = _op(measurement)
        assert measurement["health"]["metrics"]["ia_pct"] == pytest.approx(
            100.0 * point["ia"] / 48.0)
        assert measurement["health"]["cathode_current"] is False

    def test_s_r_and_k_are_those_of_the_connection_too(self) -> None:
        measurement = run_the_plan(health_lamp(tied=TIED), health_plan())
        srk, metrics = measurement["srk"], measurement["health"]["metrics"]
        assert metrics["s_pct"] == pytest.approx(
            min(130.0, 100.0 * srk["s"] / 7.5))
        assert metrics["r_pct"] == pytest.approx(
            min(130.0, 100.0 * srk["r"] / 2.4))

    def test_s_and_r_are_of_the_anode_and_the_screen_together(self) -> None:
        """... as the card gives them; the record keeps those of the anode
        beside them. (Of a card near to the tube: over the ceiling of the
        scores the two read alike.)"""
        card = dataclasses.replace(TIED, s=12.0, r=36.0)
        measurement = run_the_plan(health_lamp(tied=card), health_plan())
        srk, metrics, point = measurement["srk"], measurement["health"]["metrics"], _op(measurement)
        together = 1.0 + point["ig2"] / point["ia"]
        assert srk["s"] == pytest.approx(FakeClient.S_MA_V, rel=0.02)
        assert srk["r"] == pytest.approx(FakeClient.R_KOHM, rel=0.05)
        assert together > 1.1
        assert srk["s_both"] == pytest.approx(srk["s"] * together, rel=0.01)
        assert srk["r_both"] == pytest.approx(srk["r"] / together, rel=0.01)
        assert metrics["s_pct"] == pytest.approx(100.0 * srk["s_both"] / card.s)
        assert metrics["r_pct"] == pytest.approx(100.0 * srk["r_both"] / card.r)

    def test_the_screen_has_no_share_to_score(self) -> None:
        cfg = health_config(health_weight_screen=0.3)
        tied = run_the_plan(health_lamp(tied=TIED), health_plan(), cfg=cfg)
        assert tied["health"]["metrics"]["screen_score"] is None
        as_pentode = run_the_plan(health_lamp(tied=TIED),
                                  health_plan(ua=250.0, ug1=-7.3, tied=False), cfg=cfg)
        assert as_pentode["health"]["metrics"]["screen_score"] is not None

    def test_a_missing_screen_share_does_not_pull_the_index_down(
            self) -> None:
        """With the weights taken as they stand (not spread over what is
        there) a screen that cannot be scored would count as a zero."""
        with_screen = health_config(health_weight_screen=0.3,
                                    health_renormalize_weights_if_metric_missing=False)
        without = health_config(health_weight_screen=0.0,
                                health_renormalize_weights_if_metric_missing=False)
        lamp = health_lamp(tied=TIED)
        assert run_the_plan(lamp, health_plan(), cfg=with_screen)["health"]["index"] == (
            pytest.approx(run_the_plan(lamp, health_plan(), cfg=without)["health"]["index"]))


class TestACardWithoutValuesForTheConnection:

    def test_there_are_no_percentages_and_no_index(self) -> None:
        health = run_the_plan(health_lamp(), health_plan())["health"]
        metrics = health["metrics"]
        assert [metrics[key] for key in ("ia_pct", "s_pct", "r_pct",
                                         "k_pct")] == [None] * 4
        assert health["index"] is None
        assert health["verdict"] == HEALTH_VERDICT_NA
        assert health["reference_no_values_for"] == TOPOLOGY_TRIODE_CONNECTED
        assert health["reference_point"] is None

    def test_the_tube_is_measured_all_the_same(self) -> None:
        measurement = run_the_plan(health_lamp(), health_plan())
        assert measurement["srk"]["s"] is not None
        assert _op(measurement)["ia"] > 1.0
        assert measurement["conditions"]["ug2_mode"] == (
            TOPOLOGY_TRIODE_CONNECTED)

    def test_the_heater_alone_makes_no_index(self) -> None:
        """Without the rule the index would be made of what is left —
        the heater resistance — and read "strong"."""
        health = run_the_plan(health_lamp(), health_plan())["health"]
        assert health["metrics"]["rh_score"] is not None
        assert health["index"] is None

    def test_with_the_current_alone_there_is_an_index(self) -> None:
        health = run_the_plan(health_lamp(tied=TIED_CURRENT_ONLY), health_plan())["health"]
        assert health["metrics"]["ia_pct"] is not None
        assert health["metrics"]["s_pct"] is None
        assert isinstance(health["index"], float)
        assert health["reference_no_values_for"] is None

    def test_as_a_pentode_the_same_card_is_compared_as_before(self) -> None:
        health = run_the_plan(health_lamp(),
                              health_plan(ua=250.0, ug1=-7.3, tied=False))["health"]
        assert health["metrics"]["ia_pct"] is not None
        assert health["reference_no_values_for"] is None
        assert isinstance(health["index"], float)


class TestAReferenceThatWasMeasured:
    """One tube, tested twice in triode connection: its own first test for
    the reference of the second. The test took the two currents together and
    the reference held the anode's alone: "Ia 111 %, index 105", and the servo
    moved the bias by a quarter of a volt, to a smaller current."""

    LAMP = health_lamp(tied=TIED)

    def _reference(self, plan: Dict, **without: None) -> Dict:
        # (at the bias of the plan: moved to the card's current, the first
        # test would hold a current of another point)
        first = run_the_plan(self.LAMP, {**plan, "bias_servo": {"enabled": False}})
        values = {**build_reference_from_measurement(first), **without}
        return {"lamp_id": "L1", "source": "measured",
                "conditions": first["conditions"], "reference": values}

    @pytest.mark.parametrize("without", [{}, {"ig2": None}],
                             ids=("with its screen", "of the anode alone"))
    @pytest.mark.parametrize("servo", [False, True])
    def test_the_tube_is_what_it_was(self, without: Dict, servo: bool) -> None:
        """Whether the reference is made today or was made before it kept the
        screen: like is compared with like."""
        plan = health_plan(bias_servo={"enabled": servo})
        result = run_the_plan(self.LAMP, plan, self._reference(plan, **without))
        health = result["health"]
        assert health["metrics"]["ia_pct"] == pytest.approx(100.0, abs=0.5)
        assert health["index"] == pytest.approx(100.0, abs=1.0)
        assert abs(health["metrics"]["bias_shift_v"] or 0.0) < 0.06
        # and the line under the result says which of the two it was
        assert health["cathode_current"] is (not without)

    @pytest.mark.parametrize("share", (0.8, 1.2))
    def test_the_index_takes_the_current_of_the_reference_at_the_plan(
            self, share: float) -> None:
        """A tube that draws more or less than its reference did."""
        plan = health_plan()
        for without in ({}, {"ig2": None}):
            reference = self._reference(plan, **without)
            values = reference["reference"]
            for name in ("ia", "ig2"):
                values[name] = values[name] and values[name] / share
            metrics = run_the_plan(self.LAMP, plan, reference)["health"]["metrics"]
            assert metrics["ia_pct"] == pytest.approx(100.0 * share, rel=0.01)

    def test_it_holds_the_screen_current_of_the_point(self) -> None:
        tied = run_the_plan(self.LAMP, health_plan())
        values = build_reference_from_measurement(tied)
        point = next(p for p in tied["measurement_points"] if p["step"] == "op")
        assert (values["ia"], values["ig2"]) == (point["ia"], point["ig2"])
        assert values["ig2"] > 1.0

    def test_a_triode_has_none_to_hold(self) -> None:
        triode = health_lamp(TOPOLOGY_TRIODE)
        values = build_reference_from_measurement(
            run_the_plan(triode, health_plan(250.0, -7.3, tied=False)))
        assert values["ig2"] is None and values["ia"] > 1.0

    def test_as_a_pentode_the_anode_alone_is_compared_as_ever(self) -> None:
        plan = health_plan(250.0, -7.3, tied=False)
        result = run_the_plan(self.LAMP, plan, self._reference(plan))
        assert result["health"]["metrics"]["ia_pct"] == pytest.approx(100.0, abs=0.5)
        assert result["health"]["cathode_current"] is False

    def test_the_median_of_the_type_takes_the_screen_of_all_or_of_none(
            self, stores: Any) -> None:
        """Some made before the screen was kept: theirs would stand for the
        anodes of all."""
        new = {"ia": 30.0, "ig2": 4.0, "s": 9.0}
        old = {"ia": 32.0, "s": 9.5}
        for number, values in enumerate((new, {**new, "ia": 34.0}, old)):
            save_type_ref("EL84", f"r{number}", {
                "id": f"r{number}", "active": False, "reference": values})
        median = resolve_reference(REFERENCE_KIND_TYPE, "EL84", "L1", None, self.LAMP,
                                   tube_mode=TOPOLOGY_TRIODE_CONNECTED)["reference"]
        assert median["ia"] == 32.0 and "ig2" not in median
        save_type_ref("EL84", "r2", {
            "id": "r2", "active": False, "reference": {**old, "ig2": 5.0}})
        median = resolve_reference(REFERENCE_KIND_TYPE, "EL84", "L1", None, self.LAMP,
                                   tube_mode=TOPOLOGY_TRIODE_CONNECTED)["reference"]
        assert (median["ia"], median["ig2"]) == (32.0, 4.0)


class TestTheServoIsGivenTheAnodeShare:

    def test_of_the_current_of_the_two_together(self) -> None:
        point = {"ia": 27.0, "ig2": 3.0}
        assert health_core._servo_reference(34.0, point, True) == (
            pytest.approx(34.0 * 27.0 / 30.0))

    def test_as_a_pentode_the_reference_is_the_anode_current(self) -> None:
        assert health_core._servo_reference(
            48.0, {"ia": 27.0, "ig2": 3.0}, False) == 48.0

    def test_as_a_pentode_it_is_handed_on_untouched(self) -> None:
        """Not multiplied by one and divided back: the servo of a
        pentode gets the very number of its reference, in whatever form
        the reference keeps it."""
        whole = 48
        handed = health_core._servo_reference(
            whole, {"ia": 26.2, "ig2": 3.14}, False)
        assert handed is whole and isinstance(handed, int)

    def test_without_a_reference_there_is_none_to_give(self) -> None:
        assert health_core._servo_reference(
            None, {"ia": 27.0, "ig2": 3.0}, True) is None

    def test_a_tube_that_draws_nothing_leaves_it_as_it_is(self) -> None:
        assert health_core._servo_reference(
            34.0, {"ia": 0.0, "ig2": 0.0}, True) == 34.0

    def test_the_run_hands_it_to_the_servo(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        given: List[Optional[float]] = []
        real = health_core._servo_ug1_to_ref_ia

        def noted(*args: Any, **named: Any) -> Any:
            given.append(named["ref_ia"])
            return real(*args, **named)

        monkeypatch.setattr(health_core, "_servo_ug1_to_ref_ia", noted)
        measurement = run_the_plan(health_lamp(tied=TIED), health_plan())
        point = _op(measurement)
        assert given == [pytest.approx(
            34.0 * point["ia"] / (point["ia"] + point["ig2"]))]
        given.clear()
        run_the_plan(health_lamp(tied=TIED), health_plan(ua=250.0, ug1=-7.3, tied=False))
        assert given == [48.0]


# ── what the user is told ──────────────────────────────────────────────

class TestTheResultSaysWhatWasCompared:

    def test_no_values_are_named_with_the_tube(self) -> None:
        measurement = run_the_plan(health_lamp(), health_plan())
        assert no_reference_values_text(measurement) == t(
            "health.Reference_no_values", tube="EL84")
        assert cathode_current_text(measurement) == ""

    def test_the_current_of_the_two_is_named_where_it_was_compared(
            self) -> None:
        measurement = run_the_plan(health_lamp(tied=TIED), health_plan())
        srk = measurement["srk"]
        assert cathode_current_text(measurement) == t(
            "health.Result_cathode_slopes", s=f"{srk['s_both']:.2f}", r=f"{srk['r_both']:.2f}")
        # (of a reference that was measured S and R are those of its anode)
        measurement["health"]["cathode_slopes"] = False
        assert cathode_current_text(measurement) == t("health.Result_cathode_current")
        assert no_reference_values_text(measurement) == ""

    def test_a_pentode_run_carries_neither_line(self) -> None:
        measurement = run_the_plan(health_lamp(tied=TIED),
                                   health_plan(ua=250.0, ug1=-7.3, tied=False))
        assert cathode_current_text(measurement) == ""
        assert no_reference_values_text(measurement) == ""

    def test_a_file_written_before_says_nothing(self) -> None:
        old = {"tube_type": "EL84", "health": {"metrics": {"ia_pct": 90.0}}}
        assert cathode_current_text(old) == ""
        assert no_reference_values_text(old) == ""
        assert no_reference_values_text({}) == ""


class TestTheTabFollowsTheConnectionOfThePlan:

    @pytest.fixture
    def bare(self, qapp: QApplication) -> HealthTab:
        """The tab of a tube whose card has no triode-connection values."""
        built = tab_of_the_card(health_lamp())
        yield built
        built.close()

    @pytest.fixture
    def carded(self, qapp: QApplication) -> HealthTab:
        built = tab_of_the_card(health_lamp(tied=TIED))
        yield built
        built.close()

    @staticmethod
    def _reason() -> str:
        return t("health.Reference_no_values", tube="EL84")

    def test_as_a_pentode_nothing_is_said(self, bare: HealthTab) -> None:
        assert self._reason() not in bare.plan.validation_label.text()
        assert self._reason() not in bare.references.ref_info.text()

    def test_tying_the_screen_names_the_missing_values_in_the_plan(
            self, bare: HealthTab) -> None:
        bare.plan.ug2_track_radio.setChecked(True)
        assert self._reason() in bare.plan.validation_label.text()
        # the test is still allowed: the tube can be measured
        assert bare._validate_plan() is True

    def test_and_beside_the_reference(self, bare: HealthTab) -> None:
        bare.plan.ug2_track_radio.setChecked(True)
        bare.references.tell_of_the_one_chosen()
        assert self._reason() in bare.references.ref_info.text()

    def test_the_reference_handed_to_a_run_is_the_one_of_the_plan(
            self, carded: HealthTab) -> None:
        lamp = carded.ctx.get_lamps()[0]
        assert _values(carded.references.resolve(lamp))["ia"] == 48.0
        carded.plan.ug2_track_radio.setChecked(True)
        assert _values(carded.references.resolve(lamp))["ia"] == 34.0

    def test_a_card_with_values_says_nothing_of_missing_ones(
            self, carded: HealthTab) -> None:
        carded.plan.ug2_track_radio.setChecked(True)
        assert self._reason() not in carded.plan.validation_label.text()

    def test_the_result_shows_the_lines_under_the_verdict(
            self, bare: HealthTab) -> None:
        bare.result.show_test(run_the_plan(health_lamp(), health_plan()))
        assert self._reason() in bare.result.off_point.text()
        assert not bare.result.off_point.isHidden()
        tied = run_the_plan(health_lamp(tied=TIED), health_plan())
        bare.result.show_test(tied)
        assert cathode_current_text(tied) in bare.result.off_point.text()
        assert self._reason() not in bare.result.off_point.text()
