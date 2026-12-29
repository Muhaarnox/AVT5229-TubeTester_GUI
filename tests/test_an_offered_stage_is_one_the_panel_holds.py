"""A stage the optimizer offers is one the fields of the panel hold.

The fields hold a hundredth of a volt; the search went over any figures and
found its best where the figures of its method break — at a swing that just took
one more measured level in. Applied, the best stage of a cathode follower
(THD 0.017 %) was one the panel refused to compute, and others came out with
twice the distortion they had been offered with.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Callable, Dict, List, Tuple

import pytest

import lm19.optimizer_refine as optimizer_refine
from app.amp_control_panel import AmpControlPanel
from app.main_window import MainWindow
from app.optimize_worker import OptimizeWorker
from lm19.amplifier.constants import (
    CIRCUIT_CF,
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    HD_METHOD_5POINT,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_DFT,
    SWING_HOLD_TOLERANCE_V,
)
from lm19.amplifier.winding_forms import (
    CATHODE_FORM_ANODE_TURNS,
    CATHODE_FORM_IMPEDANCE,
    CATHODE_FORM_TOTAL_TURNS,
    CathodeWinding,
)
from lm19.constants import MODEL_TYPE_KOREN
from lm19.optimizer import OptPoint
from lm19.tube_sim import load_model

# (a run of the optimizer in a window)
pytestmark = pytest.mark.timeout(90)

TUBE = "ECC82"
BIAS_LEVELS = tuple(-14.0 + k for k in range(15))
SMALL = dict(ub_steps=2, ra_steps=3, ug1_steps=5, swing_steps=2)
# What the figures of a point and of the panel may differ by: a pair and a tube
# on their curves are read by the same arithmetic of the same points; a model is
# solved by the panel from another starting voltage.
SAME, SOLVED_ANEW = 1e-9, 5e-3


def _scan() -> List[Dict]:
    """Levels a tester reads: a volt apart, a few hundredths off it."""
    model = load_model(TUBE)
    levels = [round(level - 0.03 - 0.01 * (k % 3), 2)
              for k, level in enumerate(BIAS_LEVELS)]
    return [{"ua": float(ua), "ug1": level, "series_id": 0,
             "ia": round(model.ia(float(ua), level), 2)}
            for level in levels for ua in range(10, 301, 10)]


@pytest.fixture
def optimized(window: MainWindow, monkeypatch: pytest.MonkeyPatch,
              ) -> Callable[..., Tuple[AmpControlPanel, List[OptPoint]]]:
    """``optimized(circuit, method, on_a_model)`` — the panel, and every point
    a run started by its button offers."""
    monkeypatch.setattr(OptimizeWorker, "start", lambda self: self.run())
    # (where a refinement stands counts here, not how near it is to the best)
    monkeypatch.setattr(optimizer_refine, "REFINE_MAX_ITER", 12)
    real = AmpControlPanel.optimizer_constraints
    monkeypatch.setattr(
        AmpControlPanel, "optimizer_constraints",
        lambda self: dataclasses.replace(real(self), **SMALL))

    def run(circuit: str, method: str, on_a_model: bool,
            ) -> Tuple[AmpControlPanel, List[OptPoint]]:
        panel, plots = window.amp_control_panel, window.plot_mgr
        panel.hd_method_combo.setCurrentIndex(panel.hd_method_combo.findData(method))
        panel.circuit_combo.setCurrentIndex(panel.circuit_combo.findData(circuit))
        plots.points = _scan()
        if on_a_model:
            plots.series_models[1] = load_model(TUBE)
            plots.series_model_parents[1] = 0
            plots.points = plots.points + [{**p, "series_id": 1} for p in _scan()]
        plots.refresh_lamp_combos()
        plots.invalidate_cache()
        plots.render_all()
        if on_a_model:
            panel.data_source_combo.set_checked_values([MODEL_TYPE_KOREN])
            panel.settings_changed.emit()
        panel.optimizer.setChecked(True)
        panel.pa_max_spin.setValue(100.0)
        # (five times this load is swept: no step of its grid but the ends
        # falls on a figure of the field by itself)
        panel.windings.load_field.setValue(10.01)
        panel.optimizer.opt_run_btn.click()
        result = window.amplifier.optimizer.result
        assert result is not None, panel.optimizer.opt_status_label.text()
        offered = [result.best, result.refined, *result.pareto_front, *result.refined_pareto]
        return panel, list({id(p): p for p in offered if p is not None}.values())
    return run


class TestFromTheButtonToTheFields:

    @pytest.mark.parametrize("circuit, method, on_a_model", [
        (CIRCUIT_SE, HD_METHOD_5POINT, False),
        (CIRCUIT_CF, HD_METHOD_CHEBYSHEV, False),
        (CIRCUIT_CF, HD_METHOD_5POINT, False),
        (CIRCUIT_PP, HD_METHOD_CHEBYSHEV, False),
        (CIRCUIT_SE_XFMR, HD_METHOD_CHEBYSHEV, True),
        (CIRCUIT_PP, HD_METHOD_DFT, True),
    ])
    def test_a_point_applied_is_the_point(
            self, optimized: Callable[..., Tuple[AmpControlPanel, List[OptPoint]]],
            window: MainWindow, circuit: str, method: str, on_a_model: bool) -> None:
        panel, offered = optimized(circuit, method, on_a_model)
        assert len(offered) >= 3
        fields = panel.optimizer_constraints().fields
        assert {p.ra for p in window.amplifier.optimizer.result.grid_points} == {
            fields.load_at(p.ra) for p in window.amplifier.optimizer.result.grid_points}
        for point in offered:
            assert (point.ub, point.ug1, point.ra, point.half_swing) == pytest.approx((
                fields.supply_at(point.ub), fields.bias_at(point.ug1),
                fields.load_at(point.ra), fields.swing_at(point.half_swing)), abs=1e-9)
        within = SOLVED_ANEW if on_a_model else SAME
        # the best two and every fourth of the fronts (each is a whole analysis)
        for point in [*offered[:2], *offered[2::4]]:
            window.amplifier.result = None
            window.amplifier.optimizer.apply(point)
            for spin, value in ((panel.ub_spin, point.ub), (panel.ug1_spin, point.ug1),
                                (panel.windings.load_field, point.ra),
                                (panel.swing_spin, point.half_swing)):
                assert spin.value() == pytest.approx(value, abs=1e-9)
            result = window.amplifier.result
            source = next(iter(result.per_source.values()))
            figures = result.pp_dist if circuit == CIRCUIT_PP else source.dist
            assert figures is not None, point
            # (of a follower the point gives what its load receives)
            share = (source.follower or {}).get("load_share", 1.0)
            assert figures["thd"] == pytest.approx(point.thd, rel=within, abs=1e-9)
            assert figures["pout_mw"] * share == pytest.approx(point.pout_mw, rel=within)

    def test_it_stays_inside_what_was_asked(
            self, optimized: Callable[..., Tuple[AmpControlPanel, List[OptPoint]]],
            ) -> None:
        """Rounding does not take a bias past the last level measured, nor a
        supply out of its range."""
        panel, offered = optimized(CIRCUIT_SE, HD_METHOD_5POINT, False)
        asked = panel.optimizer_constraints()
        levels = sorted({p["ug1"] for p in _scan()})
        for point in offered:
            assert levels[0] <= point.ug1 <= levels[-1]
            assert asked.ub_range[0] <= point.ub <= asked.ub_range[1]
            assert asked.ra_range[0] <= point.ra <= asked.ra_range[1]
            # (a tester reads its levels a few hundredths of a volt off, and
            # the swing is held as far as the level stands for)
            assert point.half_swing <= (
                min(levels[-1] - point.ug1, point.ug1 - levels[0])
                + SWING_HOLD_TOLERANCE_V)


class TestWhatThePanelTellsOfItsFields:

    @pytest.fixture
    def panel(self, qapp) -> AmpControlPanel:
        return AmpControlPanel()

    def test_the_places_they_hold(self, panel: AmpControlPanel) -> None:
        fields = panel.optimizer_constraints().fields
        assert (fields.ub, fields.ug1, fields.load, fields.swing) == (2, 2, 2, 2)
        panel.ub_spin.setDecimals(1)
        panel.ug1_spin.setDecimals(3)
        panel.ra_spin.setDecimals(4)
        panel.swing_spin.setDecimals(0)
        fields = panel.optimizer_constraints().fields
        assert (fields.ub, fields.ug1, fields.load, fields.swing) == (1, 3, 4, 0)

    @pytest.mark.parametrize("circuit, spin, beyond", [
        (CIRCUIT_PP, "pp_raa_spin", 60.0), (CIRCUIT_CF, "cf_rl_spin", 90.0)])
    def test_no_load_its_field_does_not_take(
            self, panel: AmpControlPanel, circuit: str, spin: str,
            beyond: float) -> None:
        """Five times the load of the panel is swept — as far as the field
        of the circuit goes."""
        panel.circuit_combo.setCurrentIndex(panel.circuit_combo.findData(circuit))
        field = getattr(panel, spin)
        field.setValue(beyond)
        assert 5 * beyond > field.maximum()
        assert panel.optimizer_constraints().ra_range[1] == field.maximum()

    @pytest.mark.parametrize("form, value", [
        (CATHODE_FORM_ANODE_TURNS, 12.5), (CATHODE_FORM_TOTAL_TURNS, 20.0),
        (CATHODE_FORM_IMPEDANCE, 90.0)])
    def test_the_load_beside_a_cathode_winding(
            self, panel: AmpControlPanel, form: str, value: float) -> None:
        """In one of its forms the field holds the impedance of the whole
        winding: a load found for that of the anode comes back as it was."""
        panel.circuit_combo.setCurrentIndex(panel.circuit_combo.findData(CIRCUIT_SE_XFMR))
        panel.windings.cathode_form_combo.setCurrentIndex(panel.windings.cathode_form_combo.findData(form))
        panel.ra_spin.setValue(6.0)
        panel.windings.cathode_winding_spin.setValue(value)
        winding = panel.windings.cathode_winding()
        fields = panel.optimizer_constraints().fields
        for found in (3.14159, 7.77777, 11.0001):
            load = fields.load_at(found, winding.gamma)
            assert load == pytest.approx(found, abs=0.006)
            panel.set_stage_load(load, cathode_winding=winding.gamma)
            assert panel.windings.cathode_winding().load_anode_kohm == pytest.approx(load, abs=1e-9)


class TestRoundingToAField:

    @pytest.fixture
    def fields(self) -> object:
        from lm19.stage_fields import StageFields
        return StageFields(ub=1, ug1=2, ug2=0, load=2, swing=2, winding=1,
                           load_most=100.0)

    def test_the_nearest_it_holds(self, fields: object) -> None:
        assert (fields.supply_at(249.96), fields.bias_at(-7.2449),
                fields.screen_at(199.6), fields.load_at(5.2051)) == (
            250.0, -7.24, 200.0, 5.21)

    def test_inside_the_range(self, fields: object) -> None:
        """A range whose ends stand between two steps is rounded inwards."""
        assert fields.bias_at(-3.571, (-13.548, -3.576)) == -3.58
        assert fields.bias_at(-13.548, (-13.548, -3.576)) == -13.54
        assert fields.load_at(140.0) == 100.0

    def test_a_swing_goes_down(self, fields: object) -> None:
        """The next one up may take the grid past the last level."""
        assert fields.swing_at(5.9587) == 5.95
        # one that stands at a step a hair short of itself stays
        for step in (5.95, 0.29, 4.35, 8.2):
            assert fields.swing_at(step) == fields.swing_at(math.nextafter(step, 0)) == step
            assert fields.holds_the_swing(math.nextafter(step, 0))
        assert not fields.holds_the_swing(5.9587)

    def test_a_cathode_winding_as_its_field_prints_it(self) -> None:
        from lm19.stage_fields import StageFields
        of_the_anode = StageFields(winding=1, form=CATHODE_FORM_ANODE_TURNS)
        assert of_the_anode.winding_at(0.041666) == pytest.approx(0.042)
        of_the_whole = StageFields(winding=1, form=CATHODE_FORM_TOTAL_TURNS)
        held = of_the_whole.winding_at(0.0833)
        assert CathodeWinding(held, 5.0).total_turns_pct == pytest.approx(7.7)
        assert of_the_whole.winding_at(0.0) == 0.0

    def test_without_a_panel_any_figure_does(self) -> None:
        from lm19.stage_fields import StageFields
        fields = StageFields()
        figure = 5.123456789
        assert (fields.supply_at(figure), fields.bias_at(-figure), fields.load_at(figure, 0.1),
                fields.swing_at(figure), fields.winding_at(0.0123456)) == (
            figure, -figure, figure, figure, 0.0123456)
        assert fields.holds_the_swing(figure)
