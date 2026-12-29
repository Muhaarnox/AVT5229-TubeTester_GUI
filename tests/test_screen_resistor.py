"""A resistor in series with the screen.

A pentode's screen is seldom on a stiff supply: a dropping resistor
from the anode supply (hundreds of kilohms in a voltage amplifier), or a
stopper of a few hundred ohms in an output stage. Without a capacitor
across it the screen current of the moment drops on it — the screen
follows its own current, a local feedback through the screen.

The closed forms are written from the circuit of a linear valve
(ia = I0 + S*(ugk + ug2k/M) + uak/Ri, ig2 = sigma*ia) and from nothing
in the code under test.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pytest

from lm19.amplifier import (
    NO_COUPLING,
    CoupledStageModel,
    ResistiveLoadLine,
    StageCoupling,
    stage_at_rest,
    stage_rest_voltage,
    windings_need_model,
    wrap_model_for_stage,
)
from lm19.constants import TOPOLOGY_TRIODE
from tests._coupling_stubs import LinearValve, SourceEquationValve

# ── a linear pentode ──
S_MA_V = 1.6
RI_KOHM = 400.0
SCREEN_MU = 18.0            # screen volts that do the work of a grid volt
SIGMA = 0.24                # screen current per anode current
I0_MA = 1.0
UB = 300.0
US = 280.0                  # what the screen resistor is fed from
RS_KOHM = 220.0
# every slope of the tube is divided by this once the screen follows
# its own current
LOOP = 1.0 + S_MA_V * RS_KOHM * SIGMA / SCREEN_MU
EXACT = 1e-9


def _valve() -> LinearValve:
    return LinearValve(S_MA_V, RI_KOHM, SCREEN_MU, sigma=SIGMA, i0_ma=I0_MA)


def _stage(resistor: float = RS_KOHM, **windings: float) -> CoupledStageModel:
    return wrap_model_for_stage(
        _valve(), StageCoupling(screen_resistor=resistor, **windings),
        ub=UB, ug2_supply=US)


def _anode_current(ua: float, grid: float) -> float:
    # ia = I0 + S*g + S*(Us - Rs*sigma*ia)/M + ua/Ri
    return (I0_MA + S_MA_V * grid + S_MA_V * US / SCREEN_MU
            + ua / RI_KOHM) / LOOP


class TestTheCouplingCarriesIt:

    def test_a_resistor_makes_the_stage_other_than_plain(self) -> None:
        coupling = StageCoupling(screen_resistor=RS_KOHM)
        assert not coupling.is_identity
        assert not coupling.has_windings
        assert (coupling.beta, coupling.kappa, coupling.load_scale) == (
            0.0, 0.0, 1.0)
        assert NO_COUPLING.screen_resistor == 0.0 and NO_COUPLING.is_identity

    def test_no_negative_resistor(self) -> None:
        with pytest.raises(ValueError):
            StageCoupling(screen_resistor=-1.0)

    def test_a_follower_has_none(self) -> None:
        with pytest.raises(ValueError):
            StageCoupling(follower=True, screen_resistor=1.0)

    def test_the_screen_moves_so_measured_curves_do_not_hold(self) -> None:
        coupling = StageCoupling(screen_resistor=RS_KOHM)
        assert windings_need_model(coupling, is_triode=False)
        # a triode has no screen to feed
        assert not windings_need_model(coupling, is_triode=True)

    def test_a_triode_gets_no_wrapper_for_it(self) -> None:
        valve = _valve()
        valve.topology = TOPOLOGY_TRIODE
        assert wrap_model_for_stage(
            valve, StageCoupling(screen_resistor=RS_KOHM),
            ub=UB, ug2_supply=US) is valve

    def test_without_a_resistor_nothing_is_wrapped(self) -> None:
        valve = _valve()
        assert wrap_model_for_stage(
            valve, StageCoupling(), ub=UB, ug2_supply=US) is valve


class TestScreenBehindTheResistor:

    @pytest.mark.parametrize("ua, grid", [
        (250.0, -2.0), (120.0, -1.0), (60.0, -3.5), (290.0, 0.0)])
    def test_currents_and_screen_voltage(self, ua: float, grid: float) -> None:
        stage = _stage()
        anode = _anode_current(ua, grid)
        assert anode > 0.3
        assert stage.ia(ua, grid) == pytest.approx(anode, rel=EXACT)
        assert stage.ig2(ua, grid) == pytest.approx(SIGMA * anode, rel=EXACT)
        assert stage.screen_voltage(ua, grid) == pytest.approx(
            US - RS_KOHM * SIGMA * anode, rel=EXACT)
        # the feed is what it was; the resistor stands behind it
        assert stage.screen_feed_voltage(ua) == US
        assert US - stage.screen_voltage(ua, grid) > 20.0

    def test_many_points_in_one_pass(self) -> None:
        stage = _stage()
        ua = np.array([250.0, 120.0, 60.0, 290.0])
        grid = np.array([-2.0, -1.0, -3.5, 0.0])
        expected = [_anode_current(u, g) for u, g in zip(ua, grid)]
        assert stage.ia_array(ua, grid) == pytest.approx(expected, rel=EXACT)
        assert stage.ig2_array(ua, grid) == pytest.approx(
            [SIGMA * i for i in expected], rel=EXACT)
        assert stage.screen_voltage(ua, grid) == pytest.approx(
            [US - RS_KOHM * SIGMA * i for i in expected], rel=EXACT)
        # one drive for all, as a family of curves is read
        assert stage.ia_array(ua, -2.0) == pytest.approx(
            [_anode_current(u, -2.0) for u in ua], rel=EXACT)

    def test_every_slope_is_divided_by_the_loop(self) -> None:
        stage, bare = _stage(), _valve()
        step = 0.5
        slope = (stage.ia(200.0, -2.0 + step)
                 - stage.ia(200.0, -2.0)) / step
        assert slope == pytest.approx(S_MA_V / LOOP, rel=1e-9)
        free = (bare.ia(200.0, -2.0 + step, US)
                - bare.ia(200.0, -2.0, US)) / step
        assert free == pytest.approx(S_MA_V, rel=1e-9)
        assert LOOP > 5.0

    def test_a_cut_off_tube_drops_nothing(self) -> None:
        """No screen current — the screen stands on its feed, and it
        does not go below the cathode by its own resistor."""
        stage = _stage()
        assert stage.screen_voltage(100.0, -200.0) == pytest.approx(US)
        assert stage.ia(100.0, -200.0) < 0.0     # the linear law itself
        deep = wrap_model_for_stage(
            SourceEquationValve(), StageCoupling(screen_resistor=1.0e4),
            ub=450.0, ug2_supply=450.0)
        screen = deep.screen_voltage(np.array([300.0, 300.0]),
                                     np.array([-60.0, -5.0]))
        assert screen[0] == pytest.approx(450.0)
        assert 0.0 <= screen[1] < 450.0
        # many points at once: the cut-off one among working ones
        both = stage.screen_voltage(np.array([100.0, 250.0]),
                                    np.array([-200.0, -2.0]))
        assert both[0] == pytest.approx(US)
        assert both[1] < US - 20.0

    def test_the_drive_is_needed(self) -> None:
        stage = _stage()
        with pytest.raises(TypeError):
            stage.screen_voltage(200.0)
        plain = wrap_model_for_stage(
            _valve(), StageCoupling(screen_tap=0.4), ub=UB, ug2_supply=UB)
        assert plain.screen_voltage(200.0) == plain.screen_voltage(200.0, -2.0)

    def test_a_curved_tube_balances_too(self) -> None:
        """The source's own pentode equation: the screen voltage found
        is the one at which its current drops exactly what is missing."""
        valve = SourceEquationValve()
        resistor = 2.2
        stage = wrap_model_for_stage(
            valve, StageCoupling(screen_resistor=resistor),
            ub=450.0, ug2_supply=450.0)
        ua = np.array([450.0, 300.0, 120.0, 40.0])
        grid = np.array([-36.2, -20.0, -10.0, -2.0])
        screen = stage.screen_voltage(ua, grid)
        current = valve.ig2_array(ua, grid, screen)
        assert screen + resistor * current == pytest.approx(450.0, abs=1e-6)
        assert np.all(current > 1.0) and np.all(screen < 450.0)
        assert stage.ig2_array(ua, grid) == pytest.approx(current, rel=1e-9)

    def test_with_a_tap_the_resistor_stands_behind_the_tap(self) -> None:
        tap = 0.4
        stage = _stage(screen_tap=tap)
        ua, grid = 220.0, -2.0
        feed = US + tap * (ua - UB)
        # ia = I0 + S*g + S*(feed - Rs*sigma*ia)/M + ua/Ri
        anode = (I0_MA + S_MA_V * grid + S_MA_V * feed / SCREEN_MU
                 + ua / RI_KOHM) / LOOP
        assert stage.screen_feed_voltage(ua) == pytest.approx(feed)
        assert stage.ia(ua, grid) == pytest.approx(anode, rel=EXACT)
        # both currents of the load are read at ONE screen voltage
        assert stage.load_current(ua, grid) == pytest.approx(
            anode * (1.0 + tap * SIGMA), rel=EXACT)
        assert stage.load_current_array(
            np.array([ua]), np.array([grid]))[0] == pytest.approx(
                anode * (1.0 + tap * SIGMA), rel=EXACT)

    def test_with_a_cathode_winding_the_grid_is_the_tubes_own(self) -> None:
        """The screen current follows the grid-to-CATHODE voltage: the
        drive less what the cathode winding takes back."""
        gamma = 0.25
        beta = gamma / (1.0 + gamma)
        stage = _stage(cathode_winding=gamma)
        ua, drive = 180.0, 20.0
        grid = drive + beta * (ua - UB)
        feed = US + beta * (ua - UB)        # no tap: the screen share is beta
        anode = (I0_MA + S_MA_V * grid + S_MA_V * feed / SCREEN_MU
                 + ua / RI_KOHM) / LOOP
        assert grid < -3.0 < 3.0 < drive and anode > 1.0
        assert stage.ia(ua, drive) == pytest.approx(anode, rel=EXACT)
        assert stage.screen_voltage(ua, drive) == pytest.approx(
            feed - RS_KOHM * SIGMA * anode, rel=EXACT)
        assert stage.ia_array(np.array([ua]), np.array([drive]))[0] == (
            pytest.approx(anode, rel=EXACT))

    def test_it_is_written_into_the_parameters(self) -> None:
        params: Dict = _stage().params_dict()
        assert params["stage_screen_resistor"] == RS_KOHM
        assert _stage().screen_resistor == RS_KOHM


# ── with a capacitor across the resistor ──

RL_KOHM = 25.0              # anode resistor of the stage the screen rests in
BIAS = -1.5
# rest of the resistive stage: ia*(LOOP + RL/Ri) = I0 + S*g + S*Us/M + Ub/Ri
IA_REST = ((I0_MA + S_MA_V * BIAS + S_MA_V * US / SCREEN_MU + UB / RI_KOHM)
           / (LOOP + RL_KOHM / RI_KOHM))
UA_REST = UB - RL_KOHM * IA_REST
DROP_REST = RS_KOHM * SIGMA * IA_REST
REST_TOLERANCE_V = 0.02     # the rest point is found by bisection
# a hundredth of a volt of anode voltage moves the current, and with it
# the drop, by this little
DROP_TOLERANCE_V = 1e-3
# the screen current of the tube that jumps, and where it jumps
JUMP_AT_V = 190.0
JUMP_MA = 1.0


def _line(load: float = RL_KOHM) -> ResistiveLoadLine:
    return ResistiveLoadLine(UB, load)


def _held(bias: float = BIAS, load: float = RL_KOHM) -> CoupledStageModel:
    return wrap_model_for_stage(
        _valve(), StageCoupling(screen_resistor=RS_KOHM, screen_bypassed=True),
        ub=UB, ug2_supply=US, rest=(_line(load), bias))


def _rest_current(bias: float, load: float) -> float:
    return ((I0_MA + S_MA_V * bias + S_MA_V * US / SCREEN_MU + UB / RI_KOHM)
            / (LOOP + load / RI_KOHM))


class TestTheNumbersOfTheStage:

    def test_the_rest_point_is_a_working_one(self) -> None:
        assert 3.0 < IA_REST < 6.0
        assert 150.0 < UA_REST < UB
        assert 50.0 < DROP_REST < US - 20.0
        # the equation of the tube itself holds there
        screen = US - DROP_REST
        assert _valve().ia(UA_REST, BIAS, screen) == pytest.approx(IA_REST)


class TestCapacitorAcrossTheResistor:

    def test_the_rest_point_does_not_know_the_capacitor(self) -> None:
        following = _stage()
        assert stage_rest_voltage(following, _line(), BIAS) == pytest.approx(
            UA_REST, abs=REST_TOLERANCE_V)
        assert stage_rest_voltage(_held(), _line(), BIAS) == pytest.approx(
            UA_REST, abs=REST_TOLERANCE_V)

    def test_it_holds_the_drop_of_the_rest_current(self) -> None:
        held = _held()
        assert held.screen_bypassed and not held.screen_follows_current
        assert _stage().screen_follows_current
        assert not _stage().screen_bypassed
        assert held.screen_resistor == RS_KOHM
        assert held.ug2_supply == US
        assert held.screen_drop == pytest.approx(
            DROP_REST, abs=DROP_TOLERANCE_V)
        assert held.screen_voltage(UA_REST) == pytest.approx(
            US - DROP_REST, abs=DROP_TOLERANCE_V)
        assert _stage().screen_drop == 0.0

    def test_under_signal_the_screen_stands_still(self) -> None:
        held = _held()
        screen = US - held.screen_drop
        for ua, grid in ((UA_REST - 30.0, BIAS + 1.0),
                         (UA_REST + 30.0, BIAS - 1.0)):
            assert held.screen_voltage(ua, grid) == screen
            assert held.ia(ua, grid) == pytest.approx(
                _valve().ia(ua, grid, screen), rel=EXACT)
        # the tube keeps its own slope: nothing is fed back
        step = 0.5
        slope = (held.ia(UA_REST, BIAS + step) - held.ia(UA_REST, BIAS)) / step
        assert slope == pytest.approx(S_MA_V, rel=1e-9)

    def test_without_the_rest_point_there_is_no_such_stage(self) -> None:
        with pytest.raises(ValueError):
            wrap_model_for_stage(
                _valve(),
                StageCoupling(screen_resistor=RS_KOHM, screen_bypassed=True),
                ub=UB, ug2_supply=US)
        # the flag alone, without a resistor, asks for nothing
        valve = _valve()
        assert wrap_model_for_stage(
            valve, StageCoupling(screen_bypassed=True),
            ub=UB, ug2_supply=US) is valve
        assert StageCoupling(screen_bypassed=True).is_identity

    def test_the_rest_point_is_not_needed_without_the_capacitor(self) -> None:
        stage = wrap_model_for_stage(
            _valve(), StageCoupling(screen_resistor=RS_KOHM),
            ub=UB, ug2_supply=US, rest=(_line(), BIAS))
        assert stage.screen_follows_current and stage.screen_drop == 0.0

    def test_it_is_written_into_the_parameters(self) -> None:
        params: Dict = _held().params_dict()
        assert params["stage_screen_bypassed"] is True
        assert params["stage_screen_drop"] == pytest.approx(
            DROP_REST, abs=DROP_TOLERANCE_V)
        assert _stage().params_dict()["stage_screen_bypassed"] is False
        assert _stage().params_dict()["stage_screen_drop"] == 0.0

    def test_with_a_tap_the_capacitor_holds_the_drop_not_the_screen(
        self,
    ) -> None:
        tap = 0.4
        held = wrap_model_for_stage(
            _valve(),
            StageCoupling(screen_tap=tap, screen_resistor=RS_KOHM,
                          screen_bypassed=True),
            ub=UB, ug2_supply=US, rest=(_line(), BIAS))
        low, high = UA_REST - 40.0, UA_REST + 40.0
        assert (held.screen_voltage(high, BIAS)
                - held.screen_voltage(low, BIAS)) == pytest.approx(
                    tap * (high - low))
        assert held.screen_feed_voltage(low) - held.screen_voltage(
            low, BIAS) == pytest.approx(held.screen_drop)
        assert held.screen_drop > 20.0


class TestTheStageAtAnotherRestPoint:
    """The drop a capacitor holds belongs to one rest point: a sweep of
    the bias or of the load asks for the model of every point."""

    def test_another_bias_another_drop(self) -> None:
        other = BIAS - 1.0
        moved = stage_at_rest(_held(), _line(), other)
        assert moved.screen_drop == pytest.approx(
            RS_KOHM * SIGMA * _rest_current(other, RL_KOHM),
            abs=DROP_TOLERANCE_V)
        assert moved.screen_drop < _held().screen_drop - 5.0
        assert moved.screen_bypassed and moved.ug2_supply == US
        assert moved.screen_resistor == RS_KOHM

    def test_another_load_another_drop(self) -> None:
        other = RL_KOHM / 2.0
        moved = stage_at_rest(_held(), _line(other), BIAS)
        assert moved.screen_drop == pytest.approx(
            RS_KOHM * SIGMA * _rest_current(BIAS, other),
            abs=DROP_TOLERANCE_V)
        assert abs(moved.screen_drop - _held().screen_drop) > 0.5

    def test_the_same_point_gives_the_same_stage(self) -> None:
        again = stage_at_rest(_held(), _line(), BIAS)
        assert again.screen_drop == pytest.approx(_held().screen_drop)

    def test_windings_survive(self) -> None:
        held = wrap_model_for_stage(
            _valve(),
            StageCoupling(screen_tap=0.3, cathode_winding=0.1,
                          screen_resistor=RS_KOHM, screen_bypassed=True),
            ub=UB, ug2_supply=US, rest=(_line(), BIAS))
        moved = stage_at_rest(held, _line(), BIAS - 0.5)
        assert (moved.beta, moved.kappa, moved.ub) == (
            held.beta, held.kappa, held.ub)
        assert moved.beta > 0.0 and moved.kappa > 0.0

    @pytest.mark.parametrize("kind", ["none", "bare", "following", "tapped"])
    def test_every_other_model_comes_back_as_it_is(self, kind: str) -> None:
        subject = {
            "none": None,
            "bare": _valve(),
            "following": _stage(),
            "tapped": wrap_model_for_stage(
                _valve(), StageCoupling(screen_tap=0.4),
                ub=UB, ug2_supply=US),
        }[kind]
        assert stage_at_rest(subject, _line(), BIAS - 1.0) is subject

    def test_a_cut_off_stage_rests_at_the_supply(self) -> None:
        assert stage_rest_voltage(_stage(), _line(), -300.0) == UB


class TestOnePointAndManyAgree:
    """A single point and an array are solved by different iterations;
    both have to land on the same screen voltage."""

    def test_on_a_curved_tube(self) -> None:
        stage = wrap_model_for_stage(
            SourceEquationValve(), StageCoupling(screen_resistor=4.7),
            ub=450.0, ug2_supply=450.0)
        ua = np.array([450.0, 300.0, 120.0, 40.0, 300.0])
        grid = np.array([-36.2, -20.0, -10.0, -2.0, -60.0])
        many = stage.screen_voltage(ua, grid)
        single = [stage.screen_voltage(float(u), float(g))
                  for u, g in zip(ua, grid)]
        assert many == pytest.approx(single, abs=1e-6)
        assert isinstance(single[0], float)
        assert many.shape == ua.shape
        assert 100.0 < min(single) < max(single) <= 450.0
        # a grid of points keeps its shape
        block = stage.screen_voltage(ua[:4].reshape(2, 2),
                                     grid[:4].reshape(2, 2))
        assert block.shape == (2, 2)
        assert block.ravel() == pytest.approx(many[:4], abs=1e-9)

    def test_a_tube_newton_cannot_settle_on(self) -> None:
        """The screen current jumps at one screen voltage: there the
        drop passes through what is missing without ever equalling it.
        The bracketed search still closes in on that voltage."""

        class Jumping(LinearValve):
            def ig2_array(self, ua, ug1, ug2=0.0) -> np.ndarray:
                shape = np.broadcast(np.asarray(ua), np.asarray(ug1),
                                     np.asarray(ug2)).shape
                screen = np.broadcast_to(np.asarray(ug2, dtype=float), shape)
                return np.where(screen >= JUMP_AT_V, JUMP_MA, 0.0)

        stage = wrap_model_for_stage(
            Jumping(S_MA_V, RI_KOHM, SCREEN_MU),
            StageCoupling(screen_resistor=RS_KOHM), ub=UB, ug2_supply=US)
        assert US - RS_KOHM * JUMP_MA < JUMP_AT_V < US
        many = stage.screen_voltage(np.array([200.0, 100.0]),
                                    np.array([-2.0, -1.0]))
        assert many == pytest.approx([JUMP_AT_V, JUMP_AT_V], abs=1e-6)
        assert stage.screen_voltage(200.0, -2.0) == pytest.approx(
            JUMP_AT_V, abs=1e-6)


class TestChoosingTheDroppingResistor:
    """The rule a screen dropping resistor is chosen by: the volts to
    lose over the screen current. The analysis has to put the screen
    where the rule says."""

    # from "Valve Wizard — The Small-Signal Pentode", see SOURCES_INDEX.md
    # worked example: 150 V to drop at 0.38 mA of screen current, 395k
    VOLTS_TO_DROP = 150.0
    SCREEN_MA = 0.38
    RESISTOR_KOHM = 395.0

    def test_the_screen_lands_where_the_rule_puts_it(self) -> None:
        supply = 300.0
        wanted = supply - self.VOLTS_TO_DROP
        assert self.VOLTS_TO_DROP / self.SCREEN_MA == pytest.approx(
            self.RESISTOR_KOHM, rel=1e-3)
        # a small-signal pentode that draws that screen current with
        # its screen on the wanted voltage
        gm, screen_mu, sigma, ri = 2.0, 38.0, 0.2, 2500.0
        ua, anode = 150.0, self.SCREEN_MA / sigma
        grid = (anode - ua / ri) / gm - wanted / screen_mu
        tube = LinearValve(gm, ri, screen_mu, sigma=sigma)
        assert tube.ig2(ua, grid, wanted) == pytest.approx(self.SCREEN_MA)
        assert -6.0 < grid < -1.0
        stage = wrap_model_for_stage(
            tube, StageCoupling(screen_resistor=self.RESISTOR_KOHM),
            ub=supply, ug2_supply=supply)
        # 395k is the rule rounded: a tenth of a volt off
        assert stage.screen_voltage(ua, grid) == pytest.approx(
            wanted, abs=0.2)
        # the same resistor on a tube whose screen takes twice the share
        # of the current leaves the screen lower (not by half the drop:
        # a lower screen draws less)
        thirsty = wrap_model_for_stage(
            LinearValve(gm, ri, screen_mu, sigma=2.0 * sigma),
            StageCoupling(screen_resistor=self.RESISTOR_KOHM),
            ub=supply, ug2_supply=supply)
        assert thirsty.screen_voltage(ua, grid) < wanted - 10.0


class TestLossOfGainWithoutTheCapacitor:
    """The loss of gain of a resistance-coupled pentode whose screen
    resistor is not bypassed, as the handbook gives it."""

    # from "Radiotron Designer's Handbook, 4th ed.", see SOURCES_INDEX.md
    # eqn (1a): B = 1 + Rs*gm / (m * mu_t * (1 + RL/rp)), where m is the
    # ratio of plate to screen current and mu_t the triode mu; the
    # limiting loss of gain at very low frequencies is 1/B.
    @staticmethod
    def _handbook_b(rs: float, gm: float, m: float, mu_t: float,
                    rl: float, rp: float) -> float:
        return 1.0 + rs * gm / (m * mu_t * (1.0 + rl / rp))

    @staticmethod
    def _stage_gain(stage: object, rl: float, ua: float, grid: float) -> float:
        """Gain of a resistive stage from the slopes of its tube:
        gm*RL / (1 + RL/ra)."""
        dg, da = 0.01, 1.0
        gm = (stage.ia(ua, grid + dg) - stage.ia(ua, grid - dg)) / (2 * dg)
        ga = (stage.ia(ua + da, grid) - stage.ia(ua - da, grid)) / (2 * da)
        return gm * rl / (1.0 + rl * ga)

    def test_the_loss_is_the_handbook_factor(self) -> None:
        following, held = _stage(), _held()
        ratio = (self._stage_gain(held, RL_KOHM, UA_REST, BIAS)
                 / self._stage_gain(following, RL_KOHM, UA_REST, BIAS))
        expected = self._handbook_b(
            RS_KOHM, S_MA_V, 1.0 / SIGMA, SCREEN_MU, RL_KOHM, RI_KOHM)
        assert ratio == pytest.approx(expected, rel=1e-6)
        assert expected > 4.0

    def test_the_handbook_example(self) -> None:
        """6J7, RL 0.25 megohm, Rs 1.5 megohms, gm 850 micromhos, triode
        mu 20, m = 4: B is about 16.5 by the short form of the handbook
        (the plate resistance of megohms left out)."""
        gm, mu_t, m, rl, rs = 0.85, 20.0, 4.0, 250.0, 1500.0
        supply, bias = 250.0, -2.5
        megohms = 1.0e6
        short = self._handbook_b(rs, gm, m, mu_t, rl, megohms)
        assert short == pytest.approx(16.5, rel=0.04)
        tube = LinearValve(gm, megohms, mu_t, sigma=1.0 / m)
        line = ResistiveLoadLine(supply, rl)
        following = wrap_model_for_stage(
            tube, StageCoupling(screen_resistor=rs),
            ub=supply, ug2_supply=supply)
        held = wrap_model_for_stage(
            tube, StageCoupling(screen_resistor=rs, screen_bypassed=True),
            ub=supply, ug2_supply=supply, rest=(line, bias))
        ua = stage_rest_voltage(following, line, bias)
        assert 100.0 < ua < 150.0
        ratio = (self._stage_gain(held, rl, ua, bias)
                 / self._stage_gain(following, rl, ua, bias))
        assert ratio == pytest.approx(short, rel=1e-3)
