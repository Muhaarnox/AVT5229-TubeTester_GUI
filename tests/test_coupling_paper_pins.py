"""Paper pins for the winding coupling of an output stage.

Independent re-implementations of the published equations the stage
model rests on. No expectation here is produced by the code under test:
do not refactor these onto ``lm19`` helpers, a pin that computes its
expectation with the code it guards proves nothing.

Equations 3.1.2 and 3.1.9 of "Special Coupling Techniques Between the
Valves and the Transformer", see SOURCES_INDEX.md

Appendix of "Williamson & Walker — Amplifiers and Superlatives",
see SOURCES_INDEX.md
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pytest

from lm19.amplifier import (
    CoupledStageModel,
    StageCoupling,
    build_stage_load_line,
    model_gm_ra,
    wrap_model_for_stage,
)
from lm19.amplifier.constants import (
    CIRCUIT_CF,
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
)
from tests._coupling_stubs import LinearValve, SourceEquationValve

# Screen and anode supplies differ on purpose: a law pivoted on the
# wrong voltage gives the same numbers when they are equal.
VA0 = 450.0
VG20 = 380.0
# (screen winding x, cathode winding gamma), both relative to the anode
# winding. Named points of the source plus the classic 1:9 arrangement.
COUPLINGS = (
    (0.33, 0.0),        # ultralinear
    (1.0, 0.0),         # triode connection
    (0.0, 0.1),         # cathode winding, screen on its own supply
    (0.0, 1.0 / 9.0),   # the same with a 1:9 winding
    (-0.33, 0.1),       # positive screen feedback
    (0.33, 0.1),        # cathode winding plus screen tap
    (1.0, 0.1),         # cathode winding plus triode connection
    (-1.0, 1.0),        # unity coupled
)
# Anode voltages against GROUND and drive voltages: uneven grids that
# straddle the supply voltage and reach positive drive.
VA_GROUND = (95.0, 210.0, 333.0, 450.0, 512.0, 640.0)
V_DRIVE = (-61.0, -36.2, -9.5, 14.0)


def _source_frame(
    valve: SourceEquationValve, va: float, vg1: float, x: float, gamma: float,
) -> Dict[str, float]:
    """Electrode voltages and currents exactly as the source writes them:
    everything is expressed through the anode voltage against ground."""
    dva = va - VA0
    vk = -gamma * dva
    vg1k = vg1 + gamma * dva
    vg2k = VG20 + (x + gamma) * dva
    vak = va + gamma * dva
    ia = valve.ia(vak, vg1k, vg2k)
    ig2 = valve.ig2(vak, vg1k, vg2k)
    ik = ia + ig2
    return {
        "vk": vk, "vg1k": vg1k, "vg2k": vg2k, "vak": vak,
        "ia": ia, "ig2": ig2,
        "ieff": ia + x * ig2 + gamma * ik,
    }


def _stage_model(x: float, gamma: float) -> CoupledStageModel:
    model = wrap_model_for_stage(
        SourceEquationValve(), StageCoupling(screen_tap=x, cathode_winding=gamma),
        ub=VA0, ug2_supply=VG20)
    assert isinstance(model, CoupledStageModel)
    return model


class TestElectrodeVoltagesFollowTheSource:
    """The stage model works in the tube's own coordinates (anode to
    cathode); the source works against ground. Both must describe the
    same valve state."""

    @pytest.mark.parametrize("x,gamma", COUPLINGS)
    def test_voltages_and_currents_match(self, x: float, gamma: float) -> None:
        valve = SourceEquationValve()
        model = _stage_model(x, gamma)
        saw_current = False
        for va in VA_GROUND:
            for vg1 in V_DRIVE:
                src = _source_frame(valve, va, vg1, x, gamma)
                ua = src["vak"]
                assert model.grid_voltage(ua, vg1) == pytest.approx(
                    src["vg1k"], abs=1e-9)
                assert model.screen_voltage(ua) == pytest.approx(
                    src["vg2k"], abs=1e-9)
                assert model.ia(ua, vg1) == pytest.approx(
                    src["ia"], rel=1e-12, abs=1e-12)
                assert model.ig2(ua, vg1) == pytest.approx(
                    src["ig2"], rel=1e-12, abs=1e-12)
                saw_current = saw_current or src["ia"] > 1.0
        assert saw_current, "grid never drove the valve into conduction"

    @pytest.mark.parametrize("x,gamma", COUPLINGS)
    def test_load_current_is_the_effective_current(
        self, x: float, gamma: float,
    ) -> None:
        """The source's Ieff drives the anode half-winding; the stage
        model's load current drives the whole anode-plus-cathode winding.
        Same ampere-turns: Ieff = (1 + gamma) * load current."""
        valve = SourceEquationValve()
        model = _stage_model(x, gamma)
        screen_share_matters = False
        for va in VA_GROUND:
            for vg1 in V_DRIVE:
                src = _source_frame(valve, va, vg1, x, gamma)
                load = model.load_current(src["vak"], vg1)
                assert load * (1.0 + gamma) == pytest.approx(
                    src["ieff"], rel=1e-12, abs=1e-12)
                if abs(src["ieff"] - (1.0 + gamma) * src["ia"]) > 0.5:
                    screen_share_matters = True
        # unity coupling is the one arrangement where the screen current
        # cancels out of the load exactly
        assert screen_share_matters is (x + gamma != 0.0)

    @pytest.mark.parametrize("x,gamma", COUPLINGS)
    def test_array_methods_equal_the_scalar_ones(
        self, x: float, gamma: float,
    ) -> None:
        model = _stage_model(x, gamma)
        ua = np.array([s["vak"] for s in (
            _source_frame(SourceEquationValve(), va, -20.0, x, gamma)
            for va in VA_GROUND)])
        for vg1 in V_DRIVE:
            assert np.array_equal(
                model.ia_array(ua, vg1),
                np.array([model.ia(float(u), vg1) for u in ua]))
            assert np.array_equal(
                model.ig2_array(ua, vg1),
                np.array([model.ig2(float(u), vg1) for u in ua]))
            assert np.array_equal(
                model.load_current_array(ua, vg1),
                np.array([model.load_current(float(u), vg1) for u in ua]))


class TestLoadSeenByTheTube:
    """A cathode winding puts more turns between anode and cathode than
    the anode winding has: the tube sees a larger load than the impedance
    printed for the anode winding."""

    RA_ANODE = 3.3      # kOhm, AC impedance of the anode winding
    RA_DC = 0.12        # kOhm, its DC resistance

    @staticmethod
    def _to_tube_frame(
        va: float, ieff: float, gamma: float,
    ) -> Tuple[float, float]:
        """(anode-to-cathode voltage, load current) of a source-frame
        state (anode voltage against ground, effective current)."""
        return va + gamma * (va - VA0), ieff / (1.0 + gamma)

    @pytest.mark.parametrize("x,gamma", COUPLINGS)
    def test_ac_load_line_of_a_single_ended_stage(
        self, x: float, gamma: float,
    ) -> None:
        coupling = StageCoupling(screen_tap=x, cathode_winding=gamma)
        ll = build_stage_load_line(
            CIRCUIT_SE_XFMR, VA0, self.RA_ANODE, ra_dc=self.RA_DC,
            coupling=coupling)
        # Two states on the source's AC line of the anode winding:
        # va - va_q = -Ra * (ieff - ieff_q), currents in mA, Ra in kOhm.
        va_q, ieff_q = 441.0, 52.0
        ieff_1 = 131.0
        va_1 = va_q - self.RA_ANODE * (ieff_1 - ieff_q)
        ua_q, il_q = self._to_tube_frame(va_q, ieff_q, gamma)
        ua_1, il_1 = self._to_tube_frame(va_1, ieff_1, gamma)
        assert ua_1 - ua_q == pytest.approx(
            -ll.ra_ac * (il_1 - il_q), rel=1e-12)
        assert ll.ra_ac == pytest.approx(
            self.RA_ANODE * (1.0 + gamma) ** 2, rel=1e-12)

    @pytest.mark.parametrize("x,gamma", COUPLINGS)
    def test_dc_drop_counts_the_cathode_winding_once(
        self, x: float, gamma: float,
    ) -> None:
        """With winding resistance proportional to turns the cathode
        winding adds gamma * Ra_dc, and it carries the cathode current:
        the anode-to-cathode voltage at rest is Ub - Ra_dc * Ieff."""
        coupling = StageCoupling(screen_tap=x, cathode_winding=gamma)
        for circuit in (CIRCUIT_SE_XFMR, CIRCUIT_PP):
            ll = build_stage_load_line(
                circuit, VA0, self.RA_ANODE, ra_dc=self.RA_DC,
                coupling=coupling)
            ia, ig2 = 47.0, 6.5
            drop_anode = self.RA_DC * (ia + x * ig2)
            lift_cathode = gamma * self.RA_DC * (ia + ig2)
            vak_rest = VA0 - drop_anode - lift_cathode
            ieff = ia + x * ig2 + gamma * (ia + ig2)
            load_current = ieff / (1.0 + gamma)
            assert vak_rest == pytest.approx(
                VA0 - ll.ra_dc * load_current, rel=1e-12)

    @pytest.mark.parametrize("x,gamma", COUPLINGS)
    def test_push_pull_load_scales_like_single_ended(
        self, x: float, gamma: float,
    ) -> None:
        coupling = StageCoupling(screen_tap=x, cathode_winding=gamma)
        ll = build_stage_load_line(
            CIRCUIT_PP, VA0, self.RA_ANODE, ra_dc=self.RA_DC,
            coupling=coupling)
        assert ll.ra_aa == pytest.approx(
            self.RA_ANODE * (1.0 + gamma) ** 2, rel=1e-12)
        assert ll.ra_per_tube == pytest.approx(
            self.RA_ANODE * (1.0 + gamma) ** 2 / 4.0, rel=1e-12)

    def test_plain_stage_keeps_the_printed_load_bit_for_bit(self) -> None:
        for circuit in (CIRCUIT_SE_XFMR, CIRCUIT_PP):
            ll = build_stage_load_line(
                circuit, VA0, self.RA_ANODE, ra_dc=self.RA_DC)
            ra = ll.ra_ac if circuit == CIRCUIT_SE_XFMR else ll.ra_aa
            assert ra == self.RA_ANODE
            assert ll.ra_dc == self.RA_DC

    @pytest.mark.parametrize("circuit", (CIRCUIT_SE, CIRCUIT_CF))
    def test_windings_are_refused_where_there_is_no_transformer(
        self, circuit: str,
    ) -> None:
        # each says what it lacks: a transformer, or windings on it
        with pytest.raises(ValueError, match="transformer"):
            build_stage_load_line(
                circuit, VA0, self.RA_ANODE, cf_rk=1.0, cf_rl=1.0,
                coupling=StageCoupling(cathode_winding=0.1))
        # and without windings the resistive stages build as before
        build_stage_load_line(circuit, VA0, self.RA_ANODE,
                              cf_rk=1.0, cf_rl=1.0)


class TestSmallSignalFormulas:
    """Gain and output resistance of the published small-signal analysis,
    reproduced by numerical differentiation of the stage model.

    In the paper mu = gm*Ra, m = Es/Eg, x is the common part of the
    winding as a fraction of the TOTAL winding, RL the load on that total
    winding, and the screen current in the load is neglected.
    """

    S = 4.53            # mA/V
    RI = 31.4           # kOhm
    M = 10.4            # screen volts per grid volt
    RL = 3.9            # kOhm, load on the total winding
    UB = 400.0
    UG2 = 340.0
    BIAS = -21.0
    X_VALUES = (0.1, 0.25, 0.43)

    def _valve(self, sigma: float = 0.0) -> LinearValve:
        return LinearValve(self.S, self.RI, self.M, sigma=sigma, i0_ma=120.0)

    def _measured(self, model: object) -> Tuple[float, float]:
        """(gain, output resistance) of the stage from finite differences."""
        p = model_gm_ra(model, self.UB, self.BIAS, self.UG2)
        assert p is not None
        gain = p["gm"] * p["ra"] * self.RL / (p["ra"] + self.RL)
        return gain, p["ra"]

    def _paper_distributed(self, x: float) -> Tuple[float, float]:
        mu = self.S * self.RI
        a0 = mu * self.RL / (self.RI + self.RL)
        gain = a0 / (1.0 + x * (mu / self.M) * self.RL / (self.RI + self.RL))
        rout = mu / (self.S * (1.0 + x * mu / self.M))
        return gain, rout

    @pytest.mark.parametrize("x", X_VALUES)
    def test_distributed_load(self, x: float) -> None:
        """Screen tapped on the primary: gain and output resistance."""
        model = wrap_model_for_stage(
            self._valve(), StageCoupling(screen_tap=x),
            ub=self.UB, ug2_supply=self.UG2)
        gain, rout = self._measured(model)
        paper_gain, paper_rout = self._paper_distributed(x)
        assert gain == pytest.approx(paper_gain, rel=1e-6)
        assert rout == pytest.approx(paper_rout, rel=1e-6)
        # sanity: feedback through the screen lowers both
        plain_gain, plain_rout = self._measured(self._valve())
        assert gain < plain_gain and rout < plain_rout

    @pytest.mark.parametrize("x", X_VALUES)
    def test_common_winding_in_the_cathode(self, x: float) -> None:
        """The common part of the winding moved into the cathode: the
        same screen feedback plus grid feedback of the same fraction."""
        gamma = x / (1.0 - x)       # cathode turns over anode turns
        model = wrap_model_for_stage(
            self._valve(), StageCoupling(cathode_winding=gamma),
            ub=self.UB, ug2_supply=self.UG2)
        gain, rout = self._measured(model)
        mu = self.S * self.RI
        a, rout_distributed = self._paper_distributed(x)
        paper_gain = a / (1.0 + x * a)
        mu_dash = mu / (1.0 + x * mu / self.M)
        paper_rout = rout_distributed / (1.0 + x * mu_dash)
        assert gain == pytest.approx(paper_gain, rel=1e-6)
        assert rout == pytest.approx(paper_rout, rel=1e-6)
        # the grid feedback must be visible on top of the screen feedback
        assert gain < 0.8 * a
        assert rout < 0.5 * rout_distributed

    @pytest.mark.parametrize("x,gamma", COUPLINGS)
    def test_gain_with_screen_current_in_the_load(
        self, x: float, gamma: float,
    ) -> None:
        """The source counts the screen current among the ampere-turns.
        Its circuit, solved in its own frame for a linear valve:

            dIeff = c*S*(dvin + [gamma + (x+gamma)/m + (1+gamma)/mu]*dVa)
            dVa   = -Ra * dIeff,     c = (1+gamma) + (x+gamma)*sigma
        """
        sigma = 0.17
        ra_anode = 2.6
        model = wrap_model_for_stage(
            self._valve(sigma), StageCoupling(x, gamma),
            ub=self.UB, ug2_supply=self.UG2)
        ll = build_stage_load_line(
            CIRCUIT_SE_XFMR, self.UB, ra_anode,
            coupling=StageCoupling(x, gamma))
        p = model_gm_ra(model, self.UB, self.BIAS, self.UG2)
        assert p is not None
        gain_tube_frame = p["gm"] * p["ra"] * ll.ra_ac / (p["ra"] + ll.ra_ac)

        mu = self.S * self.RI
        c = (1.0 + gamma) + (x + gamma) * sigma
        feedback = gamma + (x + gamma) / self.M + (1.0 + gamma) / mu
        gain_anode_winding = (ra_anode * c * self.S
                              / (1.0 + ra_anode * c * self.S * feedback))
        # anode-to-cathode swing is (1 + gamma) times the anode-winding one
        assert gain_tube_frame / (1.0 + gamma) == pytest.approx(
            gain_anode_winding, rel=1e-6)


class TestNamedArrangements:
    """Fractions of the published arrangements in the tube's own frame."""

    @pytest.mark.parametrize("x,gamma,beta,kappa", [
        (0.0, 0.0, 0.0, 0.0),                   # pentode
        (0.33, 0.0, 0.0, 0.33),                 # ultralinear
        (1.0, 0.0, 0.0, 1.0),                   # triode connection
        (0.0, 1.0 / 9.0, 0.1, 0.1),             # 1:9 cathode winding
        (1.0, 0.1, 1.0 / 11.0, 1.0),            # screen still tied to anode
        (-1.0, 1.0, 0.5, 0.0),                  # unity coupled
    ])
    def test_fractions(
        self, x: float, gamma: float, beta: float, kappa: float,
    ) -> None:
        coupling = StageCoupling(screen_tap=x, cathode_winding=gamma)
        assert coupling.beta == pytest.approx(beta, abs=1e-12)
        assert coupling.kappa == pytest.approx(kappa, abs=1e-12)
        assert coupling.load_scale == pytest.approx((1.0 + gamma) ** 2)
        assert coupling.dc_scale == pytest.approx(1.0 + gamma)
        assert coupling.is_identity is (x == 0.0 and gamma == 0.0)

    def test_cathode_winding_in_the_wrong_sense_is_refused(self) -> None:
        with pytest.raises(ValueError, match="cathode_winding"):
            StageCoupling(cathode_winding=-0.1)

    def test_plain_stage_gets_the_bare_model_back(self) -> None:
        valve = SourceEquationValve()
        assert wrap_model_for_stage(
            valve, StageCoupling(), ub=VA0, ug2_supply=VG20) is valve
        assert wrap_model_for_stage(
            valve, None, ub=VA0, ug2_supply=VG20) is valve
