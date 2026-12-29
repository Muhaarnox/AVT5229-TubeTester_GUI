"""A Health plan that stands at the anode rating says so before the test,
and a test whose tube ran above the rating says so under its verdict and
in the history. Nothing else changes: the limits and the scoring are as
they were.

A catalogue operating point can sit right at the rating of the tube (the
EL84: 250 V x 48 mA = 12 W = Pa max). A test at a fixed bias then puts a
tube that draws more than the catalogue above the rating for its whole
length, and scores it "strong".
"""
from __future__ import annotations

import re
import time
from dataclasses import replace
from typing import Any, Callable, Dict, List

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication


from app import health_plan
from app.health_history import (
    COL_IA,
    OVER_PA_MARK,
    extract_row_values,
    off_reference_text,
    over_pa_max_text,
    populate_history_table,
    srk_of_another_current_text,
)
from app.health_tab import HealthTab
from app.ui_theme import (
    STYLE_INPUT_WARN,
    STYLE_STATUS_ERROR,
    STYLE_STATUS_OK,
    STYLE_STATUS_WARN,
)
from i18n_setup import t
from lm19 import health
from lm19.app_config import AppConfig, load_app_config
from lm19.calibration import CalibrationData
from lm19.config import LampConfig, find_lamp, load_lamps
from lm19.constants import SIMULATED_PORT
from lm19.health import (
    AnodePower,
    plan_anode_power,
    run_health_test,
)
from lm19.health_refs import REFERENCE_SOURCE_DATASHEET, resolve_reference
from lm19.health_targets import PA_OVER_RATING_TOLERANCE
from lm19.protocol import LM19Serial, encode_ih, encode_uh
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import virtual_timebase
from lm19.simulator.tube import SpecimenSpec
from tests._health_rig import make_health_tab
from tests._sim_rig import WARMED_UP_S

pytestmark = [pytest.mark.timeout(120)]

TUBE = "EL84"
REFERENCE_MODE_TYPE = "type"
SRK = {"delta_ua": 25, "delta_ug1": 0.84, "points": 5, "repeats": 1}
# A tube that draws well over the catalogue current, and one well under.
HOT = SpecimenSpec("HOT", gm_scale=1.5)
COOL = SpecimenSpec("COOL", gm_scale=0.6)


@pytest.fixture(scope="module")
def lamp() -> LampConfig:
    found = find_lamp(load_lamps(), TUBE)
    # the catalogue point of this tube is its anode rating
    assert found.ua * found.ia / 1000.0 == pytest.approx(found.pa_max)
    return found


def _catalogue(lamp: LampConfig, ia: float = None) -> Dict:
    return {"source": REFERENCE_SOURCE_DATASHEET,
            "reference": {"ia": lamp.ia if ia is None else ia,
                          "s": lamp.s, "r": lamp.r, "k": lamp.k}}


def _plan(lamp: LampConfig, servo: bool = False, **op: float) -> Dict:
    point = {"ua": lamp.ua, "ug1": lamp.ug1, "ug2": lamp.ug2,
             "uh": lamp.uh, "ih": 0.0}
    point.update(op)
    return {"op": point, "srk": dict(SRK), "bias_servo": {"enabled": servo}}


class TestThePowerOfAPlan:

    def test_it_is_the_power_of_the_reference_tube_at_the_plan_point(
            self, lamp: LampConfig) -> None:
        power = plan_anode_power(_plan(lamp), lamp, _catalogue(lamp))
        assert power.pa_w == pytest.approx(lamp.ua * lamp.ia / 1000.0)
        assert power.pa_max_w == lamp.pa_max
        assert power.pct == pytest.approx(100.0)

    def test_the_point_and_the_current_are_those_of_the_reference(
            self, lamp: LampConfig) -> None:
        """A reference made of a measurement at another point, and a plan
        standing at that point: neither the voltage nor the current of
        the catalogue enters."""
        ua, ia = lamp.ua - 50.0, 40.0
        measured = {"source": "measured",
                    "conditions": {"ua": ua, "ug1": lamp.ug1,
                                   "ug2": lamp.ug2},
                    "reference": {"ia": ia}}
        power = plan_anode_power(_plan(lamp, ua=ua), lamp, measured)
        assert power.pa_w == pytest.approx(ua * ia / 1000.0)
        assert power.pct == pytest.approx(100.0 * ua * ia / 1000.0
                                          / lamp.pa_max)

    @pytest.mark.parametrize("why, change", [
        ("the tube has no rating",
         lambda lamp, plan, ref: (replace(lamp, pa_max=None), plan, ref)),
        ("the plan stands off the point of the reference, which gives no slope",
         lambda lamp, plan, ref: (lamp, _plan(lamp, ua=lamp.ua - 50.0), {
             **ref, "reference": {**ref["reference"], "r": None}})),
        ("the bias servo brings the current to the reference",
         lambda lamp, plan, ref: (lamp, _plan(lamp, servo=True), ref)),
        ("the reference names no operating point",
         lambda lamp, plan, ref: (lamp, plan, {"reference": {"ia": lamp.ia}})),
        ("the reference names no current",
         lambda lamp, plan, ref: (
             lamp, plan, {"source": REFERENCE_SOURCE_DATASHEET,
                          "reference": {"s": lamp.s}})),
        ("there is no reference", lambda lamp, plan, ref: (lamp, plan, None)),
    ])
    def test_nothing_is_claimed_where_nothing_can_be(
            self, lamp: LampConfig, why: str, change: Callable) -> None:
        args = change(lamp, _plan(lamp), _catalogue(lamp))
        assert plan_anode_power(args[1], args[0], args[2]) is None, why

    @pytest.mark.parametrize("op, less_than_the_grid", [
        ({"ug1": 1.3}, lambda lamp: 1.0), ({"ua": -40.0}, lambda lamp: lamp.s * lamp.r),
        ({"ug2": -30.0}, lambda lamp: lamp.k)])
    def test_off_that_point_the_current_is_brought_along_the_slopes(
            self, lamp: LampConfig, op: Dict[str, float], less_than_the_grid: Callable) -> None:
        """A volt nearer to zero this tube is far over its rating; the plan
        spoke of the point alone. (The square root of the current of a tube goes
        evenly with its grid.)"""
        (name, away), = op.items()
        plan = _plan(lamp, **{name: getattr(lamp, name) + away})
        reference = resolve_reference(REFERENCE_SOURCE_DATASHEET, lamp.tube_type, "L1", None, lamp)
        power = plan_anode_power(plan, lamp, reference)
        root = lamp.ia ** 0.5 + lamp.s / (2.0 * lamp.ia ** 0.5) * away / less_than_the_grid(lamp)
        ia = root ** 2
        assert power.estimated and power.pa_w == pytest.approx(plan["op"]["ua"] * ia / 1000.0)
        assert not plan_anode_power(_plan(lamp), lamp, _catalogue(lamp)).estimated

    def test_a_reading_at_the_rating_is_not_a_tube_over_it(self) -> None:
        edge = 12.0 * (1.0 + PA_OVER_RATING_TOLERANCE)
        assert not AnodePower(12.0, 12.0).over_rating
        assert not AnodePower(edge, 12.0).over_rating
        assert AnodePower(edge + 0.01, 12.0).over_rating
        assert 0.0 < PA_OVER_RATING_TOLERANCE <= 0.05
        assert AnodePower(15.0, 12.0).pct == pytest.approx(125.0)


@pytest.fixture(scope="module")
def measured(lamp: LampConfig) -> Dict[str, Dict]:
    """The Health test of the hot tube and of the cool one, each run once
    on the simulated tester with the configuration of the application."""
    config = load_app_config()
    session = SimulatorSession()
    session.set_noise(False)
    results: Dict[str, Dict] = {}
    with virtual_timebase(session):
        for specimen in (HOT, COOL):
            session.insert(TUBE, specimen)
            link = LM19Serial(SIMULATED_PORT)
            link.ser = session.open_port()
            link.set_param("Uh", encode_uh(lamp.uh))
            link.set_param("Ih", encode_ih(lamp.ih))
            time.sleep(WARMED_UP_S)
            results[specimen.specimen_id] = run_health_test(
                client=link, lamp=lamp, cfg=config,
                calibration=CalibrationData(),
                lamp_id=specimen.specimen_id, name="",
                reference_mode=REFERENCE_MODE_TYPE,
                reference=_catalogue(lamp), emission_enabled=False,
                # (read at once: a tube over its rating is not held at its point,
                # and its result says that as well)
                warmup_s=0, measurement_plan=_plan(lamp, hold_s=0.0))
    return results


def _op_point(measurement: Dict) -> Dict:
    return next(point for point in measurement["measurement_points"]
                if point.get("step") == "op")


class TestWhatATestRecords:

    @pytest.mark.parametrize("tube", [HOT.specimen_id, COOL.specimen_id])
    def test_the_power_at_the_operating_point_and_the_rating(
            self, measured: Dict, lamp: LampConfig, tube: str) -> None:
        block = measured[tube]["health"]
        point = _op_point(measured[tube])
        assert block["pa_op_w"] == pytest.approx(
            point["ua"] * block["raw"]["ia_op"] / 1000.0)
        assert block["pa_max_w"] == lamp.pa_max
        # watts of a small power tube, not milliwatts or kilowatts
        assert 3.0 < block["pa_op_w"] < 25.0

    def test_a_tube_that_drew_more_than_the_catalogue_ran_over_the_rating(
            self, measured: Dict, lamp: LampConfig) -> None:
        hot, cool = measured[HOT.specimen_id], measured[COOL.specimen_id]
        assert hot["health"]["pa_op_w"] > 1.1 * lamp.pa_max
        assert hot["health"]["over_pa_max"] is True
        assert cool["health"]["pa_op_w"] < 0.9 * lamp.pa_max
        assert cool["health"]["over_pa_max"] is False

    def test_the_scoring_is_as_it_was(self, measured: Dict) -> None:
        """Only told: a tube over its rating is still scored by what it
        gives."""
        hot, cool = measured[HOT.specimen_id], measured[COOL.specimen_id]
        assert hot["health"]["index"] > cool["health"]["index"]
        assert hot["health"]["metrics"]["ia_pct"] > 100.0

    def test_a_tube_without_a_rating_records_none(
            self, lamp: LampConfig) -> None:
        assert health._anode_power(250.0, 60.0,
                                   replace(lamp, pa_max=None)) is None
        assert health._anode_power(250.0, None, lamp) is None
        assert health._anode_power(250.0, 60.0, lamp).pa_w == pytest.approx(
            15.0)


class TestTheLineOfTheResult:

    def test_it_names_the_share_the_power_and_the_rating(
            self, measured: Dict, lamp: LampConfig) -> None:
        hot = measured[HOT.specimen_id]
        block = hot["health"]
        assert over_pa_max_text(hot) == t(
            "health.Result_over_pa_max",
            pct=f"{100.0 * block['pa_op_w'] / lamp.pa_max:.0f}",
            pa=f"{block['pa_op_w']:.2f}", pa_max=f"{lamp.pa_max:.2f}")
        assert f"{lamp.pa_max:.2f}" in over_pa_max_text(hot)

    def test_a_test_within_the_rating_has_no_line(self, measured: Dict) -> None:
        assert over_pa_max_text(measured[COOL.specimen_id]) == ""

    @pytest.mark.parametrize("block", [
        {}, {"over_pa_max": True},
        {"over_pa_max": True, "pa_op_w": 15.0},
        {"over_pa_max": True, "pa_op_w": 15.0, "pa_max_w": 0.0},
        {"over_pa_max": False, "pa_op_w": 15.0, "pa_max_w": 12.0},
        {"over_pa_max": True, "pa_op_w": "15", "pa_max_w": 12.0}])
    def test_a_file_without_the_figures_has_no_line(self, block: Dict) -> None:
        assert over_pa_max_text({"health": block}) == ""
        assert over_pa_max_text({}) == ""


class TestTheResultPanelAndTheHistory:

    def test_the_line_stands_under_the_verdict(
            self, qapp: QApplication, measured: Dict) -> None:
        tab = make_health_tab(lamps=load_lamps(), tube_type=TUBE)
        tab.result.show_test(measured[HOT.specimen_id])
        assert not tab.result.off_point.isHidden()
        assert tab.result.off_point.text() == over_pa_max_text(
            measured[HOT.specimen_id])

    def test_the_current_of_the_reference_stands_there_too(
            self, qapp: QApplication, measured: Dict) -> None:
        tab = make_health_tab(lamps=load_lamps(), tube_type=TUBE)
        run = dict(measured[COOL.specimen_id])
        run["health"] = dict(run["health"], reference_srk_of_ia=48.2)
        tab.result.show_test(run)
        assert tab.result.off_point.text() == srk_of_another_current_text(run) != ""
        assert not tab.result.off_point.isHidden()

    def test_a_test_within_the_rating_shows_nothing_there(
            self, qapp: QApplication, measured: Dict) -> None:
        tab = make_health_tab(lamps=load_lamps(), tube_type=TUBE)
        tab.result.show_test(measured[HOT.specimen_id])
        tab.result.show_test(measured[COOL.specimen_id])
        assert tab.result.off_point.isHidden()
        assert tab.result.off_point.text() == ""

    def test_it_stands_beside_the_line_of_another_operating_point(
            self, qapp: QApplication, measured: Dict) -> None:
        both = dict(measured[HOT.specimen_id])
        both["health"] = dict(both["health"],
                              off_reference_point=["ua"],
                              reference_point={"ua": 200.0, "ug1": -7.3,
                                               "ug2": 250.0})
        assert off_reference_text(both), "the stand-in is off its point"
        tab = make_health_tab(lamps=load_lamps(), tube_type=TUBE)
        tab.result.show_test(both)
        # (the first is what the tube has paid for: there is room for two)
        assert tab.result.off_point.text().split("\n") == [
            over_pa_max_text(both), off_reference_text(both)]

    def test_the_current_of_such_a_run_is_marked_in_the_history(
            self, qapp: QApplication, measured: Dict) -> None:
        tab = make_health_tab(lamps=load_lamps(), tube_type=TUBE)
        entries = [measured[COOL.specimen_id], measured[HOT.specimen_id]]
        populate_history_table(tab.table, entries, reserve_tooltip="reserve")
        cool, hot = (tab.table.item(row, COL_IA) for row in (0, 1))
        hot_ia = extract_row_values(measured[HOT.specimen_id])[COL_IA]
        assert hot_ia == measured[HOT.specimen_id]["health"]["raw"]["ia_op"]
        assert hot.text() == f"{hot_ia:.2f}{OVER_PA_MARK}"
        assert hot.toolTip() == over_pa_max_text(measured[HOT.specimen_id])
        # the mark is shown, the value sorted by stays the number
        assert hot.data(Qt.ItemDataRole.EditRole) == pytest.approx(hot_ia)
        assert OVER_PA_MARK.strip() not in cool.text()
        assert cool.toolTip() == ""

    def test_no_other_cell_of_the_row_carries_the_mark(
            self, qapp: QApplication, measured: Dict) -> None:
        tab = make_health_tab(lamps=load_lamps(), tube_type=TUBE)
        populate_history_table(tab.table, [measured[HOT.specimen_id]],
                               reserve_tooltip="reserve")
        marked = [column for column in range(tab.table.columnCount())
                  if tab.table.item(0, column) is not None
                  and OVER_PA_MARK.strip() in tab.table.item(0, column).text()]
        assert marked == [COL_IA]


def _select(tab: HealthTab) -> LampConfig:
    index = tab.tube_combo.findText(TUBE)
    assert index >= 0
    tab.tube_combo.setCurrentIndex(index)
    tab._on_tube_changed(TUBE)
    tab.plan.bias_servo.setChecked(False)
    return find_lamp(load_lamps(), TUBE)


def _warning(tab: HealthTab, lamp: LampConfig) -> str:
    """The warning of the plan as the tab words it for this tube at its
    catalogue point."""
    return t("health.Plan_warn_over_pa_max", pct="100",
             pa=f"{lamp.pa_max:.2f}", pa_max=f"{lamp.pa_max:.2f}")


class TestThePlanSaysItStandsAtTheRating:

    def test_the_catalogue_point_of_this_tube_is_told(
            self, qapp: QApplication) -> None:
        tab = make_health_tab(lamps=load_lamps(), tube_type=TUBE)
        lamp = _select(tab)
        assert tab._validate_plan() is True      # told, not refused
        assert _warning(tab, lamp) in tab.plan.validation_label.text()
        assert tab.plan.ua_target.styleSheet() == STYLE_INPUT_WARN
        assert tab.run.quick_btn.isEnabled()

    def test_a_point_well_under_the_rating_is_not(
            self, qapp: QApplication) -> None:
        config = AppConfig()
        tab = make_health_tab(config, lamps=load_lamps(), tube_type=TUBE)
        lamp = _select(tab)
        assert _warning(tab, lamp) in tab.plan.validation_label.text()
        config.health_pa_plan_warn_pct = 100.5
        tab._validate_plan()
        assert _warning(tab, lamp) not in tab.plan.validation_label.text()

    def test_the_share_that_is_told_is_the_one_configured(
            self, qapp: QApplication) -> None:
        config = AppConfig()
        assert config.health_pa_plan_warn_pct == 90.0
        # the shipped configuration carries the key, with that value
        assert load_app_config().health_pa_plan_warn_pct == 90.0
        config.health_pa_plan_warn_pct = 100.0     # the point is at 100 %
        tab = make_health_tab(config, lamps=load_lamps(), tube_type=TUBE)
        lamp = _select(tab)
        assert _warning(tab, lamp) in tab.plan.validation_label.text()

    def test_with_the_servo_on_nothing_is_told_and_at_once(
            self, qapp: QApplication) -> None:
        tab = make_health_tab(lamps=load_lamps(), tube_type=TUBE)
        lamp = _select(tab)
        assert _warning(tab, lamp) in tab.plan.validation_label.text()
        tab.plan.bias_servo.setChecked(True)       # no other call made
        assert _warning(tab, lamp) not in tab.plan.validation_label.text()
        tab.plan.bias_servo.setChecked(False)
        assert _warning(tab, lamp) in tab.plan.validation_label.text()

    def test_the_plan_and_the_reference_of_the_tab_are_what_is_asked_about(
            self, qapp: QApplication,
            monkeypatch: pytest.MonkeyPatch) -> None:
        tab = make_health_tab(lamps=load_lamps(), tube_type=TUBE)
        lamp = _select(tab)
        asked: List[Any] = []
        monkeypatch.setattr(
            health_plan, "plan_anode_power",
            lambda plan, tube, reference: asked.append(
                (plan, tube, reference)))
        tab.plan.ua_target.setValue(lamp.ua - 10.0)
        plan, tube, reference = asked[-1]
        assert plan["op"]["ua"] == lamp.ua - 10.0
        assert tube.tube_type == TUBE
        assert reference == tab.references.resolve(lamp)


def _worded(*keys: str) -> re.Pattern[str]:
    """One of these texts of the interface, whatever its figures are."""
    mark = "\x00"
    places = {name: mark for name in ("pct", "pa", "pa_max", "margin")}
    return re.compile("|".join(".+?".join(map(re.escape, t(key, **places).split(mark))) for key in keys))


class TestThePowerIsTheFirstThingSaid:
    """The column of the plan has rows for a few lines, and what does not
    fit is cut off at the bottom: the warning the tube pays for stood last,
    and its end was out of sight."""

    OF_THE_POWER = ("health.Plan_warn_near_pa_max", "health.Plan_warn_over_pa_max")

    def test_whatever_else_is_to_be_said_of_the_plan(
            self, qapp: QApplication) -> None:
        """Every tube of the card file, at its own plan."""
        tab = make_health_tab(lamps=load_lamps(), tube_type=TUBE)
        tab.plan.bias_servo.setChecked(False)
        of_the_power = _worded(*self.OF_THE_POWER)
        alone, with_others = [], []
        for lamp in load_lamps():
            tab.tube_combo.setCurrentText(lamp.tube_type)
            tab._on_tube_changed(lamp.tube_type)
            lines = tab.plan.validation_label.text().split("\n")
            at = [n for n, line in enumerate(lines)
                  if of_the_power.fullmatch(line)]
            if at:
                assert at == [0], lamp.tube_type
                (with_others if len(lines) > 1 else alone).append(
                    lamp.tube_type)
        assert alone and with_others, (
            "tubes with that warning alone and with others beside it")

    def test_what_does_not_fit_is_in_the_tooltip(
            self, qapp: QApplication) -> None:
        tab = make_health_tab(lamps=load_lamps(), tube_type=TUBE)
        _select(tab)
        label = tab.plan.validation_label
        assert label.styleSheet() == STYLE_STATUS_WARN
        valid = t("health.Plan_valid")
        assert label.toolTip() == f"{valid}\n{label.text()}"
        # the column has no row to spare for the good news
        assert valid not in label.text()
        # ... and where even this does not fit, the beginning is seen
        assert label.alignment() & Qt.AlignmentFlag.AlignTop

    def test_a_plan_with_nothing_to_warn_of_is_called_valid(
            self, qapp: QApplication) -> None:
        tab = make_health_tab(lamps=load_lamps(), tube_type=TUBE)
        lamp = _select(tab)
        tab.plan.bias_servo.setChecked(True)
        label = tab.plan.validation_label
        assert _warning(tab, lamp) not in label.toolTip()
        assert label.text() == label.toolTip() == t("health.Plan_valid")
        assert label.styleSheet() == STYLE_STATUS_OK

    def test_an_error_stands_alone(self, qapp: QApplication) -> None:
        """The plan is not to be run: what else could be said of it waits,
        and the tooltip of the plan before does not stay."""
        tab = make_health_tab(lamps=load_lamps(), tube_type=TUBE)
        lamp = _select(tab)
        tab.plan.ua_target.setValue(350.0)
        label = tab.plan.validation_label
        error = t("health.Plan_err_beyond", name="Ua", value="350", low="0", high="300")
        assert label.text() == label.toolTip() == error
        assert label.styleSheet() == STYLE_STATUS_ERROR
        assert not tab.run.quick_btn.isEnabled()
        tab.plan.ua_target.setValue(lamp.ua)
        assert error not in label.text() + label.toolTip()
        assert tab.run.quick_btn.isEnabled()

    @pytest.mark.parametrize("ug1, near", [(-8.0, False), (-7.3, True), (-6.0, True)])
    def test_the_estimate_at_another_point_is_called_one(self, qapp: QApplication, ug1: float, near: bool) -> None:
        tab = make_health_tab(lamps=load_lamps(), tube_type=TUBE)
        lamp = _select(tab)
        tab.plan.ug1_target.setValue(ug1)
        said = tab.plan.validation_label.text()
        assert bool(_worded("health.Plan_warn_over_pa_max", "health.Plan_warn_near_pa_max").search(said)) == near
        assert (t("health.Plan_power_estimated") in said) == (near and ug1 != lamp.ug1)

    def test_how_much_stronger_a_tube_has_to_be_is_said(self, qapp: QApplication) -> None:
        """At 96 % "a stronger tube" is one stronger by a twentieth."""
        tab = make_health_tab(lamps=load_lamps(), tube_type=TUBE)
        lamp = _select(tab)
        tab.ctx.get_lamps = lambda: [replace(lamp, pa_max=lamp.ua * lamp.ia / 1000.0 / 0.96)]
        tab._validate_plan()
        assert t("health.Plan_warn_near_pa_max", pct="96", margin="4", pa=f"{lamp.ua * lamp.ia / 1000.0:.2f}",
                 pa_max=f"{lamp.ua * lamp.ia / 1000.0 / 0.96:.2f}") in tab.plan.validation_label.text()
