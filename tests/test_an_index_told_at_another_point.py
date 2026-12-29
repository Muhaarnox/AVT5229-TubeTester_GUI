"""The index of a tube tested at another operating point than its reference.

The current and the slope of a tube are those of one point. Compared as they
were read, an EL84 wired as a triode and left at the -7.3 V of its pentode came
out at 120: 53 mA against the 34 mA a data sheet gives at -9.2 V. Its own slopes
tell what it would have drawn there; the index is told by that, and is shown as
one worked out. Where the current there is more than twice another there is none.
"""
from __future__ import annotations

import logging
import time
from html import unescape
from typing import Any, Dict, Iterator, List, Optional

import pytest
from PySide6.QtWidgets import QApplication, QTableWidget

from app.health_columns import HISTORY_COLUMNS, HistoryColumn, health_index_tooltip
from app.health_history import (
    OFF_REFERENCE_MARK, about_columns, brought_current_text, earlier_card_notes, index_may_be_compared,
    off_reference_text, operating_point_text, populate_history_table, rows_for_a_file,
)
from app.match_certificate import build_health_cert_fragments
from i18n_setup import locale_override, t
from lm19.analysis import current_after, slope_share
from lm19.app_config import AppConfig
from lm19.calibration import CalibrationData
from lm19.config import LampConfig, find_lamp, load_lamps
from lm19.constants import SIMULATED_PORT, TOPOLOGY_PENTODE, TOPOLOGY_TRIODE_CONNECTED
from lm19.health import (
    BIAS_SERVO_OK, HEALTH_VERDICT_NA, index_can_be_carried, plan_anode_power, run_health_test,
)
from lm19.health_index import CARRIED_KEY, COMPARED_CURRENT_KEY, _at_the_point_of_the_reference
from lm19.health_records import brought_current, index_as_counted_now
from lm19.health_refs import REFERENCE_KIND_DATASHEET, baseline_from_measurement, resolve_reference
from lm19.health_targets import (
    _current_at_the_plan, _parse_health_targets, gap_between, grid_volts_between, within_reach)
from lm19.label_formats import ESTIMATE_MARK, NO_VALUE, WARNING_MARK
from lm19.protocol import LM19Serial
from lm19.scan.io import command_heater
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import virtual_timebase
from lm19.tube_matching import match_tubes
from tests._health_rig import health_config, make_health_tab
from tests._sim_rig import WARMED_UP_S

EL84, ECC82 = (find_lamp(load_lamps(), name) for name in ("EL84", "ECC82"))
CFG = AppConfig()
# How far the index of a test at another point may be from that of the same tube
# at the point of its reference. (On scans of the tubes of the bench that is a
# point as a rule and four at the most, nine times of ten. The slope of the
# simulated EL84 follows its current by a power of 0.3: such are the furthest
# from the half the program takes.)
NEAR_INDEX = 6.0


@pytest.fixture(scope="module")
def tested() -> Iterator[Any]:
    """Tests of the tubes of the simulated tester, whose curves are those of
    tubes and no straight lines. Each is made once."""
    session, made = SimulatorSession(), {}
    session.set_noise(False)

    def run(card: LampConfig = EL84, *, tied: bool = False, servo: bool = False, emission: bool = False,
            reference: Optional[Dict] = None, **point: float) -> Dict:
        nominal = card.nominal_for(TOPOLOGY_TRIODE_CONNECTED if tied else card.topology)
        at = {"ua": nominal.ua, "ug1": nominal.ug1, "ug2": card.ug2, **point}
        key = (card.tube_type, tied, servo, emission, tuple(at.values()), reference is None or id(reference))
        if key not in made:
            session.insert(card.tube_type, "L1")
            link = LM19Serial(SIMULATED_PORT)
            link.ser = session.open_port()
            command_heater(link, card.uh, card.ih)
            time.sleep(WARMED_UP_S)
            made[key] = run_health_test(
                client=link, lamp=card, cfg=health_config(), calibration=CalibrationData(), lamp_id="L1", name="t",
                reference_mode=REFERENCE_KIND_DATASHEET,
                reference=reference or resolve_reference(
                    REFERENCE_KIND_DATASHEET, card.tube_type, "L1", None, card,
                    tube_mode=TOPOLOGY_TRIODE_CONNECTED if tied else None, screen_offset_v=0.0 if tied else None),
                emission_enabled=emission, warmup_s=0,
                measurement_plan={"ug2_track_ua": tied, "ug2_offset": 0.0, "op": {**at, "uh": card.uh, "ih": card.ih},
                                  "srk": {"delta_ua": 15, "delta_ug1": 0.4, "points": 5, "repeats": 1},
                                  "bias_servo": {"enabled": servo}})
        return made[key]

    with virtual_timebase(session):
        yield run


def _index(test: Dict) -> Optional[float]:
    return test["health"]["index"]


class TestTheSameTubeAtAnotherPoint:

    @pytest.mark.parametrize("card, tied, point", [
        (EL84, True, {"ug1": -7.8}), (EL84, True, {"ug1": -10.5}), (EL84, True, {"ua": 225.0}),
        (EL84, False, {"ug1": -8.5}), (EL84, False, {"ug1": -6.8}), (EL84, False, {"ua": 200.0}),
        (EL84, False, {"ug2": 225.0}), (EL84, False, {"ua": 225.0, "ug1": -8.0, "ug2": 235.0}),
        (ECC82, False, {"ug1": -9.5}), (ECC82, False, {"ua": 225.0}),
    ], ids=str)
    def test_its_index_is_near_that_of_the_point_of_the_reference(
            self, tested: Any, card: LampConfig, tied: bool, point: Dict[str, float]) -> None:
        there, here = tested(card, tied=tied), tested(card, tied=tied, **point)
        assert here["health"][CARRIED_KEY] is True and there["health"][CARRIED_KEY] is None
        # (compared as they were read, the currents would tell of another tube)
        apart = abs(here["health"]["raw"]["ia_op"] / there["health"]["raw"]["ia_op"] - 1.0)
        assert _index(here) == pytest.approx(_index(there), abs=NEAR_INDEX)
        for name in ("ia_pct", "s_pct", "r_pct"):
            own, of_there = (test["health"]["metrics"][name] for test in (here, there))
            if of_there is not None:
                assert own == pytest.approx(of_there, rel=0.12 if name == "ia_pct" else 0.25), name
        assert apart > 0.005

    def test_wired_as_a_triode_it_goes_by_the_slope_of_both_currents(self, tested: Any) -> None:
        """At the bias of its pentode, 42 mA of the two for 24: by the slope of
        the anode alone the tube would be a tenth better than it is."""
        there, here = tested(tied=True), tested(tied=True, ug1=EL84.ug1)
        assert here["srk"]["s_both"] > 1.05 * here["srk"]["s"]
        assert here["health"]["metrics"]["ia_pct"] == pytest.approx(there["health"]["metrics"]["ia_pct"], rel=0.03)

    def test_what_was_read_is_kept_as_it_was_read(self, tested: Any) -> None:
        test = tested(tied=True, ug1=-7.8)
        point = test["measurement_points"][0]
        assert test["health"]["raw"]["ia_op"] == point["ia"]
        assert test["conditions"]["ug1"] == -7.8 and test["health"]["off_reference_point"] == ["ug1"]
        brought = brought_current(test)
        assert brought.ia_read == pytest.approx(point["ia"] + point["ig2"]) and brought.ug1_read == point["ug1"]
        assert brought.ug1 == EL84.triode_connected.ug1
        assert test["health"]["metrics"]["ia_pct"] == pytest.approx(100.0 * brought.ia / EL84.triode_connected.ia)

    def test_the_servo_leaves_only_the_current_of_the_plan_to_be_worked_out(self, tested: Any) -> None:
        """S and R were read at the current of the reference: they are compared
        as they are."""
        there, here = (tested(servo=True, ug1=ug1) for ug1 in (EL84.ug1, -8.5))
        assert here["health"]["bias_servo"]["status"] == BIAS_SERVO_OK
        assert here["health"]["metrics"]["s_pct"] == pytest.approx(100.0 * here["srk"]["s"] / EL84.s)
        assert here["health"]["metrics"]["ia_pct"] == pytest.approx(100.0, abs=3.0)
        assert here["health"]["metrics"]["ia_plan_pct"] == pytest.approx(
            there["health"]["metrics"]["ia_plan_pct"], abs=5.0)
        assert _index(here) == pytest.approx(_index(there), abs=NEAR_INDEX)

    def test_a_baseline_is_compared_with_at_its_own_point(self, tested: Any) -> None:
        """The first test of the lamp was made at -8.5 V, and this one at the
        point of the card: it is the same tube."""
        baseline = baseline_from_measurement(tested(ug1=-8.5))
        again = tested(reference=baseline)
        assert again["health"][CARRIED_KEY] is True
        assert again["health"]["metrics"]["ia_pct"] == pytest.approx(100.0, abs=4.0)
        assert again["health"]["metrics"]["s_pct"] == pytest.approx(100.0, abs=9.0)


    def test_the_slopes_go_to_the_current_the_reference_has_them_of(self, tested: Any) -> None:
        """A servo had led the tube of the baseline on: its current is that of
        -7.3 V, and its S that of 48 mA. The same tube, read at 45 mA without a
        servo, has very nearly that S as it is: brought to the current of -7.3 V
        it was to be a fifth worse than itself."""
        baseline = baseline_from_measurement(tested(servo=True))
        values = baseline["reference"]
        assert values["ia_srk"] > 1.2 * values["ia"]
        again = tested(ug1=-6.6, reference=baseline)
        health = again["health"]
        assert health[CARRIED_KEY] is True and health["raw"]["ia_op"] > 1.1 * values["ia"]
        assert health["metrics"]["ia_pct"] == pytest.approx(100.0, abs=4.0)
        assert health["metrics"]["s_pct"] == pytest.approx(100.0, abs=5.0)
        assert health["metrics"]["r_pct"] == pytest.approx(100.0, abs=12.0)
        assert health["index"] == pytest.approx(100.0, abs=5.0)
        # (they are of one current now: nobody is told that they are of two)
        assert health["reference_srk_of_ia"] is None

    def test_from_far_off_that_current_they_are_not_told(self, tested: Any) -> None:
        """14 mA read, S of 48: over twice another, though the current of the
        point itself is near enough."""
        baseline = baseline_from_measurement(tested(servo=True, ug1=-9.0))
        again = tested(ug1=-10.2, reference=baseline)
        assert again["health"][CARRIED_KEY] is True
        assert again["health"]["metrics"]["s_pct"] is None and again["health"]["metrics"]["ia_pct"] is not None


class TestTooFar:

    def test_there_is_no_index_and_no_percentage_of_two_points(self, tested: Any, caplog: Any) -> None:
        with caplog.at_level(logging.WARNING, logger="lm19.health"):
            health = tested(ug1=-13.0)["health"]
        assert health[CARRIED_KEY] is False and health[COMPARED_CURRENT_KEY] is None
        assert (health["index"], health["verdict"]) == (None, HEALTH_VERDICT_NA)
        assert [health["metrics"][name] for name in ("ia_pct", "s_pct", "r_pct")] == [None] * 3
        # (the factor of the first grid to the screen is that of the tube, wherever it stands)
        assert health["metrics"]["k_pct"] == pytest.approx(100.0, abs=25.0)
        assert health["raw"]["ia_op"] > 1.0
        assert any("too far off" in record.getMessage() for record in caplog.records)

    @pytest.mark.parametrize("share, near", [(0.5, True), (2.0, True), (0.49, False), (2.01, False), (0.0, False)])
    def test_twice_another_is_the_furthest(self, share: float, near: bool) -> None:
        assert within_reach(share) is near

    def test_a_sound_cathode_alone_makes_no_index(self, tested: Any) -> None:
        """... nor a verdict: "strong" of a tube whose current nobody can tell."""
        health = tested(ug1=-13.0, emission=True)["health"]
        assert health["metrics"]["emission_score"] is not None
        assert (health["index"], health["verdict"]) == (None, HEALTH_VERDICT_NA)

    def test_a_servo_run_too_far_keeps_what_it_led_to(self, tested: Any) -> None:
        """Its S is of the current of the reference and stands; how worn the tube
        is at the bias of the plan nobody knows, and there is no index."""
        health = tested(servo=True, ug1=-10.5)["health"]
        assert health["bias_servo"]["status"] == BIAS_SERVO_OK
        assert health["metrics"]["s_pct"] is not None and health["metrics"]["ia_pct"] == pytest.approx(100.0, abs=3.0)
        assert health["index"] is None and health[CARRIED_KEY] is False
        assert health["metrics"]["ia_plan_pct"] is None


class TestWhatThePlanCanTell:
    """... by the slopes of the reference, before anything is read."""

    def _current(self, values: Dict, plan: Dict[str, float], point: Dict[str, float], tied: bool = False) -> Any:
        return _current_at_the_plan(values, gap_between(plan, point),
                                    _parse_health_targets({"op": plan, "ug2_track_ua": tied}, EL84))

    def test_the_factor_of_a_card_does_without_a_resistance(self) -> None:
        """The sheet of a 6N1P gives S and mu: 150 V for 250 are four volts of
        its grid, and half its current."""
        card = find_lamp(load_lamps(), "6N1P")
        assert card.r == 0.0 and card.k > 0.0
        reference = resolve_reference(REFERENCE_KIND_DATASHEET, "6N1P", "L1", None, card)
        at_150_v = {"op": {"ua": card.ua - 100.0, "ug1": card.ug1}}
        assert not index_can_be_carried(at_150_v, card, reference)
        near = {"op": {"ua": card.ua - 10.0, "ug1": card.ug1}}
        assert index_can_be_carried(near, card, reference)
        power = plan_anode_power(near, card, reference)
        assert power.estimated and power.pa_w < (card.ua - 10.0) * card.ia / 1000.0

    def test_that_of_a_pentode_is_of_its_screen(self) -> None:
        """19 of an EL84, whose anode tells four hundred times less than its grid:
        by it 50 V of the anode took half its current. With the screen on the
        anode it is of the two together, and counts."""
        here, there = {"ua": 200.0, "ug1": -7.3, "ug2": 250.0}, {"ua": 250.0, "ug1": -7.3, "ug2": 250.0}
        assert self._current({"ia": 48.0, "s": 11.0, "k": 19.0}, here, there) is None
        assert self._current({"ia": 48.0, "s": 11.0, "r": 40.0, "k": 19.0}, here, there) > 45.0
        here["ug2"] = 200.0
        assert 15.0 < self._current({"ia": 48.0, "s": 11.0, "k": 19.0}, here, there, tied=True) < 35.0

    def test_the_slope_of_a_servo_is_brought_to_the_current_of_the_point(self) -> None:
        """30 mA at -7.3 V, and 11 mA/V at the 48 mA a servo led the tube to."""
        here, there = {"ua": 250.0, "ug1": -9.4, "ug2": 250.0}, {"ua": 250.0, "ug1": -7.3, "ug2": 250.0}
        led = {"ia": 30.0, "s": 11.0, "r": 38.0, "ia_srk": 48.0}
        own = {"ia": 30.0, "s": 11.0 * (30.0 / 48.0) ** 0.5, "r": 38.0}
        assert self._current(led, here, there) == pytest.approx(self._current(own, here, there))
        assert self._current(led, here, there) > 1.1 * self._current({**led, "ia_srk": None}, here, there)

    def test_what_it_does_not_know_it_leaves_open(self) -> None:
        """An EL84 as a triode has no S on its card: the warning of the plan
        tells both ways it may go."""
        reference = resolve_reference(REFERENCE_KIND_DATASHEET, "EL84", "L1", None, EL84,
                                      tube_mode=TOPOLOGY_TRIODE_CONNECTED, screen_offset_v=0.0)
        plan = {"op": {"ua": 250.0, "ug1": -16.0, "ug2": 250.0}, "ug2_track_ua": True}
        assert index_can_be_carried(plan, EL84, reference)
        for locale in ("en", "ru"):
            with locale_override(locale):
                assert ESTIMATE_MARK in t("health.Plan_warn_carried", point="")


class TestTheLaw:

    def test_the_root_of_the_current_goes_evenly_with_the_grid(self) -> None:
        """A tube of I = (U / 2)^2 mA: at 14 V it draws 49 mA at 7 mA/V."""
        def draws(volts: float) -> float:
            return (volts / 2.0) ** 2

        for step in (-4.0, -0.5, 0.0, 0.5, 3.0):
            assert current_after(draws(14.0), 7.0, step) == pytest.approx(draws(14.0 + step))
        assert current_after(49.0, 7.0, -20.0) == 0.0
        # ... and its slope with its current
        assert 7.0 * slope_share(draws(10.0) / 49.0) == pytest.approx(5.0)

    @pytest.mark.parametrize("off, k, mu, tied, volts", [
        (("ua",), 20.0, None, False, 1.0), (("ua", "ug2"), 400.0, 20.0, False, 0.05 + 2.0),
        (("ug1",), None, None, False, 0.0), (("ua", "ug2"), 20.0, None, True, 2.0), (("ug2",), 20.0, None, True, 2.0),
        # nobody knows how much a voltage tells
        (("ua",), None, None, False, None), (("ug2",), 400.0, None, False, None), (("ua",), 0.0, None, False, None)])
    def test_a_volt_of_another_electrode_counts_so_many_times_less(
            self, off: tuple, k: Optional[float], mu: Optional[float], tied: bool, volts: Optional[float]) -> None:
        one, other = {"ua": 230.0, "ug1": -9.0, "ug2": 210.0}, {"ua": 250.0, "ug1": -7.0, "ug2": 250.0}
        got = grid_volts_between(one, other, off, k=k, mu_g1g2=mu, tied=tied)
        assert got == (None if volts is None else pytest.approx(volts))

    def test_a_reference_that_does_not_tell_how_its_grid_stood_stood_as_this_one(self) -> None:
        gap = gap_between({"ua": 250.0, "ug1": -8.0, "ug2": 250.0}, {"ua": 250.0, "ug1": -7.0, "ug2": 250.0})
        said, silent = (_at_the_point_of_the_reference(gap, 40.0, -8.05, off, 10.0, 40.0, k=400.0, mu_g1g2=19.0, tied=False)
                        for off in (-0.05, None))
        assert (said.ia, said.ug1) == pytest.approx((silent.ia, silent.ug1)) and said.ug1 == pytest.approx(-7.05)

    def test_without_a_slope_it_cannot_be_told(self) -> None:
        gap = gap_between({"ua": 250.0, "ug1": -8.0, "ug2": 250.0}, {"ua": 250.0, "ug1": -7.0, "ug2": 250.0})
        for s, ia, stood in ((None, 40.0, -8.0), (0.0, 40.0, -8.0), (10.0, 0.0, -8.0), (10.0, 40.0, None)):
            assert _at_the_point_of_the_reference(gap, ia, stood, 0.0, s, 40.0, k=400.0, mu_g1g2=19.0, tied=False) is None


# ── what the window shows ──

@pytest.fixture
def table(qapp: QApplication) -> Iterator[QTableWidget]:
    made = QTableWidget(0, len(HISTORY_COLUMNS))
    yield made
    made.deleteLater()


def _cells(table: QTableWidget, record: Dict) -> List[str]:
    populate_history_table(table, [record], None, reserve_tooltip="", lamps=[EL84], cfg=CFG)
    return [table.item(0, column).text() for column in range(len(HISTORY_COLUMNS))]


WORKED_OUT = (HistoryColumn.INDEX, HistoryColumn.IA_PCT, HistoryColumn.S_PCT, HistoryColumn.R_PCT)


class TestTheHistory:

    def test_the_figures_worked_out_have_their_sign(self, tested: Any, table: QTableWidget) -> None:
        test = tested(ug1=-8.0)
        cells, metrics = _cells(table, test), test["health"]["metrics"]
        assert cells[HistoryColumn.INDEX] == f"{ESTIMATE_MARK}{_index(test):.0f}"
        assert cells[HistoryColumn.IA_PCT] == f"{ESTIMATE_MARK}{metrics['ia_pct']:.0f}"
        assert cells[HistoryColumn.S_PCT] == f"{ESTIMATE_MARK}{metrics['s_pct']:.0f}"
        # ... what was read has none, nor has the reference its mark
        assert cells[HistoryColumn.IA] == f"{test['health']['raw']['ia_op']:.2f}"
        assert not cells[HistoryColumn.S].startswith(ESTIMATE_MARK)
        assert cells[HistoryColumn.REF] == t("health.RefMode_datasheet")
        assert all(ESTIMATE_MARK not in cells[column] for column in set(HistoryColumn) - set(WORKED_OUT))

    def test_their_hints_say_from_where_to_where(self, tested: Any, table: QTableWidget) -> None:
        test = tested(ug1=-8.0)
        _cells(table, test)
        brought = brought_current(test)
        told = t("health.Result_carried", ia_read=f"{brought.ia_read:.1f}", ia=f"{brought.ia:.1f}",
                 plan=operating_point_text(test["conditions"], False),
                 ref=operating_point_text({"ua": EL84.ua, "ug1": EL84.ug1, "ug2": EL84.ug2}, False))
        assert off_reference_text(test, EL84) == told
        for column in (*WORKED_OUT, HistoryColumn.REF):
            assert told in table.item(0, column).toolTip(), column.name
        assert brought_current_text(test) == ""         # (it would say the same in other words)

    def test_a_file_has_the_bare_figure_and_the_words(self, tested: Any, table: QTableWidget) -> None:
        test = tested(ug1=-8.0)
        _cells(table, test)
        _header, row = rows_for_a_file(table)
        assert row[HistoryColumn.INDEX] == f"{_index(test):.0f}"
        assert off_reference_text(test, EL84) in row[-1]

    def test_too_far_there_is_a_dash_with_the_reason(self, tested: Any, table: QTableWidget) -> None:
        test = tested(ug1=-13.0)
        cells = _cells(table, test)
        assert cells[HistoryColumn.INDEX] == cells[HistoryColumn.IA_PCT] == NO_VALUE
        assert cells[HistoryColumn.REF] == t("health.RefMode_datasheet") + OFF_REFERENCE_MARK
        said = off_reference_text(test, EL84)
        assert said.startswith(WARNING_MARK) and table.item(0, HistoryColumn.INDEX).toolTip() == said

    def test_a_servo_run_has_its_index_worked_out_and_nothing_else(self, tested: Any, table: QTableWidget) -> None:
        test = tested(servo=True, ug1=-8.5)
        assert about_columns(test) == {HistoryColumn.INDEX}
        cells = _cells(table, test)
        assert cells[HistoryColumn.INDEX].startswith(ESTIMATE_MARK)
        assert not cells[HistoryColumn.S_PCT].startswith(ESTIMATE_MARK)
        assert off_reference_text(test, EL84).startswith(
            t("health.Result_carried_servo", plan="|", ref="|", ia_read="|", ia="|").split("|")[0])

    def test_the_hint_of_the_servo_tells_the_two_currents_apart(self, tested: Any, table: QTableWidget) -> None:
        """What was read at the bias of the plan, and what that would be at the
        point of the reference: the second stood there as the first."""
        test = tested(servo=True, ug1=-8.5)
        _cells(table, test)
        brought, pct = brought_current(test), test["health"]["metrics"]["ia_plan_pct"]
        hint = table.item(0, HistoryColumn.DBIAS).toolTip()
        assert t("health.Dbias_tooltip_carried", read=f"{brought.ia_read:.1f}", ia=f"{brought.ia:.1f}",
                 pct=f"{pct:.0f}") in hint
        assert brought.ia > 1.2 * brought.ia_read
        _cells(table, tested(servo=True))
        plain = t("health.Dbias_tooltip_plan", ia="|", pct="|").split("|")[0]
        assert plain in table.item(0, HistoryColumn.DBIAS).toolTip() and plain not in hint

    def test_another_point_of_another_connection_has_its_index_marked(self, tested: Any, table: QTableWidget) -> None:
        """It is compared as it is, and is no figure to stand beside the others."""
        baseline = baseline_from_measurement(tested(tied=True, ug1=-7.8))
        test = tested(reference=baseline)
        assert _cells(table, test)[HistoryColumn.INDEX].endswith(WARNING_MARK)
        assert not index_may_be_compared(test, [EL84], CFG)

    def test_no_card_of_before_is_invented(self, tested: Any) -> None:
        """The percentage of S is of the S worked out, and not of the one read:
        beside that one it told of a card that never was."""
        assert earlier_card_notes(tested(ug1=-8.5), EL84) == {}
        assert earlier_card_notes(tested(tied=True, ug1=-7.8), EL84) == {}

    def test_tests_of_one_lamp_so_counted_may_be_set_beside_each_other(self, tested: Any) -> None:
        assert index_may_be_compared(tested(ug1=-8.0), [EL84], CFG)

    def test_the_index_explains_its_sign(self) -> None:
        assert t("tip.Health_index_about") in health_index_tooltip(CFG)


class TestATestOfBefore:
    """The JJ of the bench: 47.7 and 4.9 mA at -7.3 V wired as a triode, held at
    130 % of the 34 mA of -9.2 V, "120, strong"."""

    def _record(self, **more: Any) -> Dict:
        return {
            "timestamp": "2026-12-27T17:10:07", "tube_type": "EL84", "lamp_id": "JJ_L1", "name": "JJ EL84",
            "conditions": {"ua": 250.0, "ug1": -7.3, "ug2": 250.0, "ug2_mode": TOPOLOGY_TRIODE_CONNECTED,
                           "bias_servo": False},
            "srk": {"s": 11.23, "r": 1.669, "k": 18.73, "s_both": 12.40, "r_both": 1.513, "mu_g1g2": None},
            "measurement_points": [{"step": "op", "ua": 249.0, "ug1": -7.34, "ug2": 249.0, "ia": 47.66, "ig2": 4.9}],
            "health": {"index": 120.0, "reference_kind": REFERENCE_KIND_DATASHEET, "cathode_current": True,
                       "cathode_slopes": True, "off_reference_point": ["ug1"],
                       "reference_point": {"ua": 250.0, "ug1": -9.2, "ug2": 250.0}, "compared_current": None,
                       "raw": {"ia_op": 47.66},
                       "metrics": {"ia_pct": 130.0, "s_pct": None, "emission_ratio": 0.866, "emission_score": 96.2},
                       **more}}

    def test_it_says_what_its_index_is_worth(self, table: QTableWidget) -> None:
        record = self._record()
        now = index_as_counted_now(record, CFG, EL84)
        # (at the settled point of its pentode the tube is worth 96)
        assert now.carried and now.index == pytest.approx(95.0, abs=2.0)
        cells = _cells(table, record)
        assert cells[HistoryColumn.INDEX] == f"120 {WARNING_MARK}"
        assert t("health.Index_carried", index=f"{now.index:.0f}", verdict=t("quality.Strong")) in table.item(
            0, HistoryColumn.INDEX).toolTip()
        assert cells[HistoryColumn.REF].endswith(OFF_REFERENCE_MARK)

    def test_it_is_not_set_beside_the_others(self) -> None:
        """Nor taken for the best test of its tube."""
        assert not index_may_be_compared(self._record(), [EL84], CFG)

    def test_without_the_card_nothing_is_reckoned(self) -> None:
        assert index_as_counted_now(self._record(), CFG) is None

    def test_a_test_made_now_is_not_reckoned_anew(self, tested: Any) -> None:
        assert index_as_counted_now(tested(ug1=-8.0), CFG, EL84) is None
        assert index_as_counted_now(tested(), CFG, EL84) is None


class TestThePanelAndThePlan:

    @pytest.fixture
    def tab(self, qapp: QApplication) -> Iterator[Any]:
        built = make_health_tab(lamps=[EL84], tube_type="EL84", lamp_id="L1")
        built.refresh_lamps()
        yield built
        built.close()

    def test_the_result_shows_the_sign_and_the_reason(self, tab: Any, tested: Any) -> None:
        test = tested(ug1=-8.0)
        tab.result.show_test(test)
        assert tab.result.index.text() == t("health.Index_line", index=f"{ESTIMATE_MARK}{_index(test):.0f}")
        # (that of R stands at the ceiling, which has a sign of its own)
        ia, s, *_others = tab.result.pct.text().split("  ")
        assert all(f": {ESTIMATE_MARK}" in figure for figure in (ia, s))
        assert ESTIMATE_MARK not in tab.result.pct.text().split("  ")[-1]
        assert off_reference_text(test, EL84) in tab.result.off_point.text()

    def test_the_line_of_the_servo_names_the_point_of_its_share(self, tab: Any, tested: Any) -> None:
        for test, key, mark in ((tested(servo=True, ug1=-8.5), "health.Result_bias_carried", ESTIMATE_MARK),
                                (tested(servo=True), "health.Result_bias_plan", "")):
            tab.result.show_test(test)
            pct = test["health"]["metrics"]["ia_plan_pct"]
            assert t(key, pct=f"{mark}{pct:.0f}") in tab.result.bias.text()

    def test_so_it_does_without_an_index(self, tab: Any, tested: Any) -> None:
        test = tested(ug1=-13.0)
        tab.result.show_test(test)
        assert tab.result.index.text() == t("health.Index_none")
        assert off_reference_text(test, EL84) in tab.result.off_point.text()

    @pytest.mark.parametrize("ug1, key", [(-8.5, "health.Plan_warn_carried"), (-13.0, "health.Plan_warn_too_far"),
                                          (-7.3, None)])
    def test_the_plan_says_beforehand_what_is_to_come(self, tab: Any, ug1: float, key: Optional[str]) -> None:
        tab.plan.ug1_target.setValue(ug1)
        said = tab.plan.validation_label.text()
        point = operating_point_text({"ua": EL84.ua, "ug1": EL84.ug1, "ug2": EL84.ug2}, False)
        for other in ("health.Plan_warn_carried", "health.Plan_warn_too_far", "health.Plan_warn_off_reference"):
            assert (t(other, point=point) in said) is (other == key)

    def test_as_near_as_the_test_itself_will_find_it(self, tested: Any) -> None:
        """The plan reckons by the slopes of the reference, the test by those of
        the tube: for a tube like its card the two agree but near the edge."""
        reference = resolve_reference(REFERENCE_KIND_DATASHEET, "EL84", "L1", None, EL84)
        for ug1 in (-6.8, -8.5, -13.0):
            plan = {"op": {"ua": 250.0, "ug1": ug1, "ug2": 250.0}}
            assert index_can_be_carried(plan, EL84, reference) is tested(ug1=ug1)["health"][CARRIED_KEY]

    def test_two_connections_are_compared_as_they_are(self) -> None:
        """... whatever their points: that they are two tubes is said."""
        from lm19.health import reference_gap
        of_the_triode = {"source": "measured", "reference": {"ia": 40.0, "s": 11.0, "r": 1.7}, "conditions": {
            "ua": 250.0, "ug1": -8.0, "ug2": 250.0, "ug2_mode": TOPOLOGY_TRIODE_CONNECTED}}
        plan = {"op": {"ua": 250.0, "ug1": -7.3, "ug2": 250.0}}
        gap = reference_gap(plan, EL84, of_the_triode)
        assert gap.off == ("ug1",) and gap.connections == (TOPOLOGY_PENTODE, TOPOLOGY_TRIODE_CONNECTED)


def test_the_certificate_of_a_pair_has_the_sign_too(tested: Any) -> None:
    """... beside each index, in the table and where the two are of references
    of their own."""
    one, other = dict(tested(ug1=-8.0), lamp_id="A"), dict(tested(ug1=-8.0), lamp_id="B")
    result = match_tubes([one, other])
    (group,) = result.groups
    told = unescape("".join(build_health_cert_fragments(group, tube_type="EL84", result=result, lamp=EL84, cfg=CFG)))
    assert told.count(f"{ESTIMATE_MARK}{_index(one):.0f}") == 2
    at_the_point = [dict(tested(), lamp_id=lamp) for lamp in ("A", "B")]
    result = match_tubes(at_the_point)
    told = unescape("".join(build_health_cert_fragments(
        result.groups[0], tube_type="EL84", result=result, lamp=EL84, cfg=CFG)))
    assert f"{_index(at_the_point[0]):.0f}" in told and f"{ESTIMATE_MARK}{_index(at_the_point[0]):.0f}" not in told


def test_a_test_against_another_connection_is_not_carried(tested: Any) -> None:
    baseline = baseline_from_measurement(tested(tied=True, ug1=-7.8))
    health = tested(reference=baseline)["health"]
    assert health["reference_connection"] == TOPOLOGY_TRIODE_CONNECTED
    assert health[CARRIED_KEY] is None and health["index"] is not None
