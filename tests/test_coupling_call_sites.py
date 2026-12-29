"""Call-site pins for the winding coupling of an output stage.

Two questions are asked of every place that touches a coupled stage:

* does the circuit equation use the LOAD current (the anode current plus
  the share of the screen current that flows through the windings),
  while everything reported as an anode quantity stays the anode current;
* is the stage model built from the same windings, supply voltage and
  screen supply as the load line it is solved against.

The solver pins run on a linear valve, for which a transformer stage has
a closed-form solution. That solution is written here from the circuit
equations; none of it is computed with the code under test.
"""

from __future__ import annotations

import ast
import dataclasses
from typing import Callable, Dict, List, Optional, Set, Tuple

import numpy as np
import pytest

import lm19.amp_engine as amp_engine
import lm19.amp_stage as amp_stage
import lm19.amp_summaries as amp_summaries
import lm19.amplifier.sweeps as sweeps_module
import lm19.optimizer as optimizer
import lm19.optimizer_point as optimizer_point
from lm19.amp_engine import (
    ENGINE_WARNING_CODES,
    VIEW_NOTE_FIXED_UG2,
    WARN_COUPLING_NEEDS_MODEL,
    WARN_COUPLING_NOT_APPLICABLE,
    WARN_SCREEN_CURRENT_UNKNOWN,
    WARN_SCREEN_OUTSIDE_MEASURED,
    WARN_UL_TAP_IGNORED_BY_METHOD,
    WINDINGS_DROPPED_WARNINGS,
    AmplifierEngine,
    AmpParams,
    SourceResult,
    numbers_lack_windings,
)
from lm19.amplifier import (
    FOLLOWER_COUPLING,
    KEY_GRID_CATHODE,
    KEY_LOAD_CURRENT,
    KEY_SCREEN_CATHODE,
    NO_COUPLING,
    TRANSFORMER_CIRCUITS,
    CoupledStageModel,
    StageCoupling,
    build_stage_load_line,
    compute_distortion,
    compute_distortion_chebyshev,
    compute_distortion_chebyshev_pp_model,
    compute_distortion_dft,
    compute_distortion_dft_pp,
    compute_headroom,
    compute_imd,
    compute_pa_avg,
    compute_stage_params,
    find_intersections_model,
    find_stage_intersections,
    interp_intersection,
    model_gm_ra,
    model_ua_ceiling,
    pp_joint_trajectory,
    sweep_pp_amplitude_model,
    sweep_ra,
    window_b1_probe,
    wrap_model_for_stage,
)
from lm19.amplifier.constants import (
    CIRCUIT_CF,
    CIRCUIT_PP,
    CIRCUIT_SE_XFMR,
    CIRCUITS,
    DIST_ERR_STAGE_NEEDS_MODEL,
    HD_METHOD_5POINT,
    HD_METHOD_AUTO,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_DFT,
    RA_DC_NEAR_ZERO_KOHM,
    LIMIT_DATA,
    LIMIT_GRID_CURRENT,
    SRK_CHECK_OK,
)
from lm19.amplifier.rest_point import _find_model_dc_q_point
from lm19.constants import (
    MODEL_TYPE_KOREN,
    MODEL_TYPE_REEFMAN,
    MODEL_UA_MAX_DEFAULT_V,
    MODEL_UA_MIN_V,
    SOURCE_MEASUREMENTS,
    TOPOLOGY_TRIODE,
)
from lm19.tube_sim import (
    PENTODE_PRESETS,
    load_model,
    quick_triode,
)
from tests import _source_cache
from tests._coupling_stubs import (
    SOURCE_BIAS_V,
    SOURCE_SUPPLY_V,
    LinearValve,
    SourceEquationValve,
)

# ── the linear stage of the solver pins ──
# Every number is chosen so that a plausible slip shows: the screen
# supply differs from the anode supply, both windings are present, and
# the screen carries a fifth of the anode current.
S_MA_V = 6.0
RI_KOHM = 20.0
SCREEN_MU = 12.0
SIGMA = 0.22
SCREEN_TAP = 0.3
CATHODE_WINDING = 0.25
UB = 380.0
UG2 = 300.0
BIAS = -14.0
HALF_SWING = 4.0
RA_ANODE = 3.0          # kOhm, impedance of the anode winding (single-ended)
RAA_ANODE = 6.4         # kOhm, anode-to-anode impedance of the anode winding
RA_DC = 0.18            # kOhm, DC resistance of the anode winding (per half)

COUPLING = StageCoupling(screen_tap=SCREEN_TAP,
                         cathode_winding=CATHODE_WINDING)

# The same stage in the tube's own coordinates, d = ua - UB:
#   grid to cathode    drive + BETA * d
#   screen to cathode  UG2 + KAPPA * d
#   anode current      ia = A + G * ua + S * drive
#   load current       il = C * ia
BETA = CATHODE_WINDING / (1.0 + CATHODE_WINDING)
KAPPA = (SCREEN_TAP + CATHODE_WINDING) / (1.0 + CATHODE_WINDING)
C = 1.0 + KAPPA * SIGMA
G = 1.0 / RI_KOHM + S_MA_V * (BETA + KAPPA / SCREEN_MU)
A = S_MA_V * (UG2 / SCREEN_MU - (BETA + KAPPA / SCREEN_MU) * UB)
TURNS = 1.0 + CATHODE_WINDING       # anode-plus-cathode turns per anode turn

# ── tolerances ──
UA_TOL_V = 0.02         # the rest point is bisected to a hundredth of a volt
I_TOL_MA = 0.05
AC_TOL = 2e-3           # relative, signal amplitudes and powers
SAMPLED_PEAK_TOL = 5e-3  # relative, a peak read off Chebyshev nodes
RESIDUAL_THD_PCT = 0.01  # a linear stage does not distort
UA_RANGE = (MODEL_UA_MIN_V, MODEL_UA_MAX_DEFAULT_V)


class _LinearStage:
    """Closed-form solution of a transformer stage around the linear
    valve: ``rdc`` and ``rac`` are the DC and AC resistances the load
    current of ONE valve meets (kOhm, anode to cathode)."""

    def __init__(self, rdc: float, rac: float) -> None:
        self.rdc = rdc
        self.rac = rac

    @property
    def ua_rest(self) -> float:
        # C * (A + G*ua + S*BIAS) = (UB - ua) / rdc
        return ((UB / self.rdc - C * (A + S_MA_V * BIAS))
                / (C * G + 1.0 / self.rdc))

    @property
    def il_rest(self) -> float:
        return (UB - self.ua_rest) / self.rdc

    @property
    def ia_rest(self) -> float:
        return self.il_rest / C

    def ua_shift(self, drive_shift: float) -> float:
        # C * (G*dua + S*e) = -dua / rac
        return -C * S_MA_V * drive_shift / (C * G + 1.0 / self.rac)

    def il_shift(self, drive_shift: float) -> float:
        return -self.ua_shift(drive_shift) / self.rac

    def ia_shift(self, drive_shift: float) -> float:
        return self.il_shift(drive_shift) / C

    def ua(self, drive: float) -> float:
        return self.ua_rest + self.ua_shift(drive - BIAS)

    def il(self, drive: float) -> float:
        return self.il_rest + self.il_shift(drive - BIAS)

    def ia(self, drive: float) -> float:
        return self.ia_rest + self.ia_shift(drive - BIAS)

    def grid_to_cathode(self, drive: float) -> float:
        return drive + BETA * (self.ua(drive) - UB)

    def mean_dissipation_mw(self, half_swing: float) -> float:
        """Mean of ua * ia over a sine drive: the anode voltage and the
        anode current swing in antiphase."""
        return (self.ua_rest * self.ia_rest
                + self.ua_shift(half_swing) * self.ia_shift(half_swing) / 2.0)


def _single_ended() -> _LinearStage:
    return _LinearStage(RA_DC * TURNS, RA_ANODE * TURNS ** 2)


def _push_pull_class_a() -> _LinearStage:
    """While both valves conduct each one sees half the anode-to-anode
    impedance."""
    return _LinearStage(RA_DC * TURNS, RAA_ANODE * TURNS ** 2 / 2.0)


def _push_pull_single_tube_view() -> _LinearStage:
    """The per-tube line through the rest point that single-tube helpers
    use for a push-pull load: a quarter of the anode-to-anode impedance."""
    return _LinearStage(RA_DC * TURNS, RAA_ANODE * TURNS ** 2 / 4.0)


def _linear_model() -> CoupledStageModel:
    model = wrap_model_for_stage(
        LinearValve(S_MA_V, RI_KOHM, SCREEN_MU, sigma=SIGMA),
        COUPLING, ub=UB, ug2_supply=UG2)
    assert isinstance(model, CoupledStageModel)
    return model


def _load_line(circuit: str):
    ra = RAA_ANODE if circuit == CIRCUIT_PP else RA_ANODE
    return build_stage_load_line(circuit, UB, ra, ra_dc=RA_DC,
                                 coupling=COUPLING)


class TestClosedFormIsDiscriminating:
    """The pins below tell the load current from the anode current only
    if the two differ by much more than the tolerances."""

    def test_load_and_anode_current_are_far_apart(self) -> None:
        stage = _single_ended()
        assert stage.il_rest - stage.ia_rest > 50.0 * I_TOL_MA
        assert C > 1.0 + 20.0 * AC_TOL
        # a rest point computed with the anode current alone lies elsewhere
        anode_only = ((UB / stage.rdc - (A + S_MA_V * BIAS))
                      / (G + 1.0 / stage.rdc))
        assert abs(anode_only - stage.ua_rest) > 20.0 * UA_TOL_V

    def test_stage_stays_in_class_a(self) -> None:
        for stage in (_single_ended(), _push_pull_class_a(),
                      _push_pull_single_tube_view()):
            assert stage.ia(BIAS - HALF_SWING) > 10.0
            assert 0.0 < stage.ua(BIAS + HALF_SWING) < stage.ua_rest


class TestSolversUseTheLoadCurrent:
    """Every place that solves the circuit equation with a model."""

    def test_rest_point(self) -> None:
        stage = _single_ended()
        q = _find_model_dc_q_point(
            _linear_model(), UB, stage.rdc, BIAS, UG2)
        assert q is not None
        assert q[0] == pytest.approx(stage.ua_rest, abs=UA_TOL_V)
        assert q[1] == pytest.approx(stage.il_rest, abs=I_TOL_MA)

    def test_rest_point_without_winding_resistance(self) -> None:
        q = _find_model_dc_q_point(
            _linear_model(), UB, RA_DC_NEAR_ZERO_KOHM / 2.0, BIAS, UG2)
        assert q is not None
        assert q[0] == UB
        assert q[1] == pytest.approx(
            C * (A + G * UB + S_MA_V * BIAS), rel=1e-9)

    @pytest.mark.parametrize("circuit,stage", [
        (CIRCUIT_SE_XFMR, _single_ended()),
        (CIRCUIT_PP, _push_pull_class_a()),
    ])
    def test_intersections(self, circuit: str, stage: _LinearStage) -> None:
        drives = [-19.0, -16.5, -14.0, -11.0, -8.5]
        points = find_intersections_model(
            _linear_model(), _load_line(circuit), drives, ug2=UG2,
            ua_range=UA_RANGE, ug1_bias=BIAS)
        assert [p["ug1"] for p in points] == drives
        for p in points:
            drive = p["ug1"]
            assert p["ua"] == pytest.approx(stage.ua(drive), abs=UA_TOL_V)
            assert p[KEY_LOAD_CURRENT] == pytest.approx(
                stage.il(drive), abs=I_TOL_MA)
            assert p["ia"] == pytest.approx(stage.ia(drive), abs=I_TOL_MA)
            assert p[KEY_GRID_CATHODE] == pytest.approx(
                stage.grid_to_cathode(drive), abs=UA_TOL_V)

    def test_dft_single_ended(self) -> None:
        stage = _single_ended()
        dist = compute_distortion_dft(
            _linear_model(), _load_line(CIRCUIT_SE_XFMR), BIAS, HALF_SWING,
            ug2=UG2, ub=UB)
        assert dist is not None
        il_1 = stage.il_shift(HALF_SWING)
        ua_1 = -stage.ua_shift(HALF_SWING)
        # signal: the load current
        assert dist["b1"] == pytest.approx(il_1, rel=AC_TOL)
        assert dist["pout_fund_mw"] == pytest.approx(
            il_1 * ua_1 / 2.0, rel=AC_TOL)
        assert dist["pout_mw"] == pytest.approx(il_1 * ua_1 / 2.0, rel=AC_TOL)
        assert dist["thd"] < RESIDUAL_THD_PCT
        # anode quantities: the anode current
        assert dist["ua_0"] == pytest.approx(stage.ua_rest, abs=UA_TOL_V)
        assert dist["ia_0"] == pytest.approx(stage.ia_rest, abs=I_TOL_MA)
        assert dist["i_max"] == pytest.approx(
            stage.ia(BIAS + HALF_SWING), abs=I_TOL_MA)
        assert dist["i_min"] == pytest.approx(
            stage.ia(BIAS - HALF_SWING), abs=I_TOL_MA)
        assert dist["pa_avg_mw"] == pytest.approx(
            stage.mean_dissipation_mw(HALF_SWING), rel=AC_TOL)
        assert dist["pdc_mw"] == pytest.approx(UB * stage.ia_rest, rel=AC_TOL)

    def test_push_pull_trajectory(self) -> None:
        stage = _push_pull_class_a()
        traj = pp_joint_trajectory(
            _linear_model(), _load_line(CIRCUIT_PP), BIAS, HALF_SWING, UG2,
            n_points=9)
        assert traj is not None
        assert traj["kink"] is None, "the pair must stay in class A"
        assert len(traj["points"]) == 9
        for p in traj["points"]:
            drive = p["ug1"]
            assert p["ua"] == pytest.approx(stage.ua(drive), abs=UA_TOL_V)
            assert p[KEY_LOAD_CURRENT] == pytest.approx(
                stage.il(drive), abs=I_TOL_MA)
            assert p["ia"] == pytest.approx(stage.ia(drive), abs=I_TOL_MA)
            assert p[KEY_GRID_CATHODE] == pytest.approx(
                stage.grid_to_cathode(drive), abs=UA_TOL_V)

    @pytest.mark.parametrize("solver,peak_tol", [
        (compute_distortion_dft_pp, AC_TOL),
        (compute_distortion_chebyshev_pp_model, SAMPLED_PEAK_TOL),
    ])
    def test_push_pull_distortion(
        self, solver: Callable[..., Optional[Dict]], peak_tol: float,
    ) -> None:
        stage = _push_pull_class_a()
        load_line = _load_line(CIRCUIT_PP)
        dist = solver(_linear_model(), load_line, BIAS, HALF_SWING, UG2)
        assert dist is not None
        # the pair delivers the DIFFERENCE of the two load currents
        composite_1 = 2.0 * stage.il_shift(HALF_SWING)
        power = composite_1 ** 2 * load_line.ra_per_tube / 2.0
        assert dist["pout_fund_mw"] == pytest.approx(power, rel=AC_TOL)
        assert dist["pout_mw"] == pytest.approx(power, rel=AC_TOL)
        assert dist["i_max"] == pytest.approx(composite_1, rel=peak_tol)
        assert dist["i_min"] == pytest.approx(-composite_1, rel=peak_tol)
        assert dist["thd"] < RESIDUAL_THD_PCT
        # per-tube anode quantities
        assert dist["iq_per_tube"] == pytest.approx(
            stage.ia_rest, abs=I_TOL_MA)
        assert dist["i_min_per_tube"] == pytest.approx(
            stage.ia(BIAS - HALF_SWING), abs=I_TOL_MA)
        assert dist["pa_avg_mw"] == pytest.approx(
            stage.mean_dissipation_mw(HALF_SWING), rel=AC_TOL)

    def test_average_dissipation(self) -> None:
        stage = _single_ended()
        res = compute_pa_avg(
            _linear_model(), _load_line(CIRCUIT_SE_XFMR), BIAS, HALF_SWING,
            ug2=UG2, ub=UB)
        assert res is not None
        assert res["n_not_converged"] == 0
        assert res["ia_avg"] == pytest.approx(stage.ia_rest, abs=I_TOL_MA)
        assert res["ia_peak"] == pytest.approx(
            stage.ia(BIAS + HALF_SWING), abs=I_TOL_MA)
        assert res["pa_avg_mw"] == pytest.approx(
            stage.mean_dissipation_mw(HALF_SWING), rel=AC_TOL)
        assert res["pdc_avg_mw"] == pytest.approx(
            UB * stage.ia_rest, rel=AC_TOL)

    def test_small_signal_parameters(self) -> None:
        params = model_gm_ra(_linear_model(), 350.0, BIAS, UG2)
        assert params is not None
        assert params["gm"] == pytest.approx(C * S_MA_V, rel=1e-9)
        assert params["ra"] == pytest.approx(1.0 / (C * G), rel=1e-9)

    def test_load_sweep_sees_every_load_through_the_windings(self) -> None:
        """The swept value stays the impedance of the anode winding; the
        line the valve works on is that impedance seen through the
        cathode winding."""
        stage = _single_ended()
        # the sweep reads only the drive grid and the anode range off the
        # points; the currents come from the model
        points = [{"ug1": g, "ua": 450.0, "ia": 1.0}
                  for g in (-22.0, -18.0, -14.0, -10.0, -6.0)]
        rows = sweep_ra(
            points, UB, ra_min=RA_ANODE, ra_max=RA_ANODE, ug1_bias=BIAS,
            half_swing=HALF_SWING, steps=1, model=_linear_model(),
            model_ug2=UG2, transformer=True, ra_dc=RA_DC,
            hd_method=HD_METHOD_DFT, coupling=COUPLING)
        assert len(rows) == 1
        assert rows[0]["ra"] == RA_ANODE
        power = stage.il_shift(HALF_SWING) * -stage.ua_shift(HALF_SWING) / 2.0
        assert rows[0]["pout_mw"] == pytest.approx(power, rel=AC_TOL)
        assert rows[0]["pa_mw"] == pytest.approx(
            stage.ua_rest * stage.ia_rest, rel=AC_TOL)
        # the unscaled load would have given a visibly different power
        bare = _LinearStage(RA_DC, RA_ANODE)
        bare_power = (bare.il_shift(HALF_SWING)
                      * -bare.ua_shift(HALF_SWING) / 2.0)
        assert abs(bare_power - power) > 0.1 * power


# ── consumers of intersection points ──

_CENTER = -7.0
_STEP = 1.0


def _coupled_points() -> List[Dict]:
    """Intersection points of a coupled stage whose ANODE current is a
    straight line in the drive voltage while the LOAD current is larger
    and curved. A consumer that reads the wrong one reports no
    distortion and a smaller signal."""
    out: List[Dict] = []
    for k in range(-5, 6):
        drive = _CENTER + k * _STEP
        ia = 40.0 + 3.0 * (drive - _CENTER)
        out.append({
            "ug1": drive,
            "ua": 200.0 - 9.0 * (drive - _CENTER),
            "ia": ia,
            KEY_LOAD_CURRENT: 1.1 * ia + 0.15 * (drive - _CENTER) ** 2,
            KEY_GRID_CATHODE: 0.5 * drive - 3.0,
        })
    return out


class TestPointConsumersUseTheSignalCurrent:

    SWING = 4.0
    # load current at the centre and at +-swing, +-swing/2
    IL_0 = 44.0
    IL_POS = 1.1 * 52.0 + 0.15 * 16.0
    IL_NEG = 1.1 * 28.0 + 0.15 * 16.0
    IL_HIGH_HALF = 1.1 * 46.0 + 0.15 * 4.0
    IL_LOW_HALF = 1.1 * 34.0 + 0.15 * 4.0

    def _five_point(self) -> Tuple[float, float]:
        """(fundamental, second harmonic) of the load current by the
        selected-ordinate formulas."""
        swing = self.IL_POS - self.IL_NEG
        half_diff = self.IL_HIGH_HALF - self.IL_LOW_HALF
        b1 = (swing + half_diff) / 3.0
        b2 = (self.IL_POS + self.IL_NEG - 2.0 * self.IL_0) / 4.0
        return b1, b2

    def test_five_point(self) -> None:
        dist = compute_distortion(
            _coupled_points(), ug1_bias=_CENTER, half_swing=self.SWING)
        assert dist is not None
        b1, b2 = self._five_point()
        assert dist["hd2"] == pytest.approx(100.0 * b2 / b1, rel=1e-9)
        assert dist["hd2"] > 5.0, "the anode current alone has no curvature"
        ua_swing = 9.0 * 2.0 * self.SWING
        assert dist["pout_mw"] == pytest.approx(
            (self.IL_POS - self.IL_NEG) * ua_swing / 8.0, rel=1e-9)
        # reported currents are those of the anode
        assert dist["ia_0"] == pytest.approx(40.0)
        assert dist["i_max"] == pytest.approx(52.0)
        assert dist["i_min"] == pytest.approx(28.0)

    def test_chebyshev(self) -> None:
        dist = compute_distortion_chebyshev(
            _coupled_points(), ug1_bias=_CENTER, half_swing=self.SWING)
        assert dist is not None
        # il = 44 + 3.3*e + 0.15*e^2 with e = SWING*cos: the second
        # harmonic is 0.15*SWING^2/2, the fundamental 3.3*SWING
        fundamental = 3.3 * self.SWING
        second = 0.15 * self.SWING ** 2 / 2.0
        assert dist["b1"] == pytest.approx(fundamental, rel=1e-6)
        assert dist["hd2"] == pytest.approx(
            100.0 * second / fundamental, rel=1e-6)
        ua_swing = 9.0 * 2.0 * self.SWING
        assert dist["pout_mw"] == pytest.approx(
            2.0 * fundamental * ua_swing / 8.0, rel=1e-6)
        assert dist["ia_0"] == pytest.approx(40.0)
        assert dist["i_max"] == pytest.approx(52.0)
        assert dist["i_min"] == pytest.approx(28.0)

    def test_intermodulation(self) -> None:
        imd = compute_imd(
            _coupled_points(), ug1_bias=_CENTER, half_swing=self.SWING)
        assert imd is not None
        # the LOAD current: 3.3 mA/V with a second order of 0.15; the
        # low tone is 0.8 of the swing. The anode current is a straight
        # line — read instead, it would give no intermodulation.
        # (the curve through the crossings is piecewise: it reads the
        # quadratic to parts in 10^4)
        assert imd["imd2"] == pytest.approx(
            100.0 * 2.0 * 0.15 * 0.8 * self.SWING / 3.3, rel=1e-3)
        assert imd["imd3"] == pytest.approx(0.0, abs=1e-2)

    def test_signal_window_probe(self) -> None:
        probe = window_b1_probe(
            _coupled_points(), ug1_bias=_CENTER, half_swing=self.SWING)
        assert probe is not None
        assert probe["b1"] == pytest.approx(self._five_point()[0], rel=1e-9)
        assert probe["i_max"] == pytest.approx(52.0)
        assert probe["i_min"] == pytest.approx(28.0)

    def test_interpolation_carries_the_coupled_keys(self) -> None:
        drive = _CENTER + 0.5 * _STEP
        got = interp_intersection(_coupled_points(), drive)
        assert got is not None
        il_lo = self.IL_0
        il_hi = 1.1 * 43.0 + 0.15
        assert got[KEY_LOAD_CURRENT] == pytest.approx((il_lo + il_hi) / 2.0)
        assert got[KEY_GRID_CATHODE] == pytest.approx(0.5 * drive - 3.0)
        assert got["ia"] == pytest.approx(41.5)

    def test_plain_points_stay_plain(self) -> None:
        plain = [{k: v for k, v in p.items()
                  if k not in (KEY_LOAD_CURRENT, KEY_GRID_CATHODE)}
                 for p in _coupled_points()]
        got = interp_intersection(plain, _CENTER + 0.5 * _STEP)
        assert got is not None
        assert KEY_LOAD_CURRENT not in got and KEY_GRID_CATHODE not in got
        dist = compute_distortion(plain, ug1_bias=_CENTER,
                                  half_swing=self.SWING)
        assert dist is not None
        assert dist["hd2"] == pytest.approx(0.0, abs=1e-9)


class TestHeadroomCountsFromTheCathode:
    """Grid current starts where the grid reaches the CATHODE, not where
    the drive voltage reaches zero."""

    BIAS = -4.0

    @staticmethod
    def _points(
        drives: List[float], grid_to_cathode: Optional[Callable[[float], float]],
    ) -> List[Dict]:
        out: List[Dict] = []
        for drive in drives:
            p = {"ug1": drive, "ua": 250.0 - 6.0 * drive,
                 "ia": 30.0 + 1.5 * drive}
            if grid_to_cathode is not None:
                p[KEY_GRID_CATHODE] = grid_to_cathode(drive)
            out.append(p)
        return out

    def test_limit_lies_where_the_grid_meets_the_cathode(self) -> None:
        drives = [-16.0, -12.0, -8.0, -4.0, 0.0, 4.0, 8.0, 12.0]
        # the grid reaches the cathode at a drive of +6 V, between points
        pts = self._points(drives, lambda drive: 0.5 * drive - 3.0)
        res = compute_headroom(pts, self.BIAS)
        assert res is not None
        assert res["clip_pos"] == LIMIT_GRID_CURRENT
        assert res["swing_pos"] == pytest.approx(6.0 - self.BIAS)

    def test_zero_drive_is_no_limit_while_the_grid_is_below_the_cathode(
        self,
    ) -> None:
        drives = [-16.0, -12.0, -8.0, -4.0, 0.0]
        coupled = self._points(drives, lambda drive: 0.5 * drive - 3.0)
        res = compute_headroom(coupled, self.BIAS)
        assert res is not None
        assert res["clip_pos"] == LIMIT_DATA
        assert res["swing_pos"] == pytest.approx(0.0 - self.BIAS)
        # the same drives without a cathode winding ARE grid-limited
        plain = compute_headroom(self._points(drives, None), self.BIAS)
        assert plain is not None
        assert plain["clip_pos"] == LIMIT_GRID_CURRENT
        assert plain["swing_pos"] == pytest.approx(0.0 - self.BIAS)

    def test_limit_just_beyond_the_last_point_is_extrapolated(self) -> None:
        drives = [-16.0, -12.0, -8.0, -4.0, 0.0, 4.0]
        # at the last point the grid is 0.05 V below the cathode
        pts = self._points(drives, lambda drive: 0.5 * drive - 2.05)
        res = compute_headroom(pts, self.BIAS)
        assert res is not None
        assert res["clip_pos"] == LIMIT_GRID_CURRENT
        assert res["swing_pos"] == pytest.approx(4.1 - self.BIAS)


# ── stage assembly: engine ──

Wrap = Tuple[Optional[StageCoupling], float, float]
Line = Tuple[str, float, float, float, Optional[StageCoupling]]


def _spy_stage_assembly(
    monkeypatch: pytest.MonkeyPatch, module: object,
) -> Tuple[List[Wrap], List[Line]]:
    """Record every stage model and every load line ``module`` builds."""
    wraps: List[Wrap] = []
    lines: List[Line] = []
    real_wrap = module.wrap_model_for_stage
    real_line = module.build_stage_load_line

    def wrap(model, coupling, *, ub, ug2_supply, **rest):
        wraps.append((coupling, float(ub), float(ug2_supply)))
        return real_wrap(model, coupling, ub=ub, ug2_supply=ug2_supply,
                         **rest)

    def line(circuit, ub, ra, *, ra_dc=0.0, cf_rk=0.0, cf_rl=0.0,
             coupling=None):
        lines.append((circuit, float(ub), float(ra), float(ra_dc), coupling))
        return real_line(circuit, ub, ra, ra_dc=ra_dc, cf_rk=cf_rk,
                         cf_rl=cf_rl, coupling=coupling)

    monkeypatch.setattr(module, "wrap_model_for_stage", wrap)
    monkeypatch.setattr(module, "build_stage_load_line", line)
    return wraps, lines


ENGINE_UB = 320.0
# a scan that reaches past ENGINE_UB, where a transformer stage rests
ENGINE_SCANNED_TO_V = 400.0
ENGINE_UG2 = 250.0
ENGINE_BIAS = -9.0
ENGINE_SWING = 6.0
ENGINE_RAA = 8.0
ENGINE_PP_RA_DC = 0.15
ENGINE_RA = 5.2
ENGINE_RA_DC = 0.07
ENGINE_TAP = 0.4
ENGINE_CATHODE = 0.1
ENGINE_COUPLING = StageCoupling(screen_tap=ENGINE_TAP,
                                cathode_winding=ENGINE_CATHODE)
NO_PA_LIMIT_W = 1000.0
TRIODE_NAME = "12AU7"
# A scan of several screen levels, for the checks that need them.
TUBE_WITH_SCREEN_LEVELS = "EL84"
MULTI_LEVEL_PRESET = "EL84_multi_ug2"
# Methods the panel can ask for, the automatic choice included.
PANEL_HD_METHODS = frozenset({HD_METHOD_AUTO, HD_METHOD_5POINT,
                              HD_METHOD_CHEBYSHEV, HD_METHOD_DFT})


def _engine(model: object, points: List[Dict]) -> AmplifierEngine:
    engine = AmplifierEngine()
    engine.set_data(points, series_labels={}, srk=None, is_triode=False,
                    series_models={0: model})
    return engine


def _params(circuit: str, **overrides: object) -> AmpParams:
    """Engine request in which no two voltages and no two resistances
    are equal: a swapped argument cannot hide."""
    fields: Dict[str, object] = dict(
        ub=ENGINE_UB, ug1_bias=ENGINE_BIAS, half_swing=ENGINE_SWING,
        circuit=circuit, pp_raa=ENGINE_RAA, pp_ra_dc=ENGINE_PP_RA_DC,
        ra=ENGINE_RA, ra_dc=ENGINE_RA_DC, ug2_filter=ENGINE_UG2,
        hd_method=HD_METHOD_DFT, series_id=0,
        sources=([SOURCE_MEASUREMENTS] if circuit == CIRCUIT_PP
                 else [MODEL_TYPE_KOREN]),
        ul_tap=ENGINE_TAP, cathode_winding=ENGINE_CATHODE,
    )
    fields.update(overrides)
    return AmpParams(**fields)


def _warning_codes(result: object) -> Set[str]:
    return {w["code"] for sr in result.per_source.values()
            for w in sr.warnings}


def _distortion(result: object) -> Dict:
    if result.circuit == CIRCUIT_PP:
        dist = result.pp_dist
    else:
        dist = next(iter(result.per_source.values())).dist
    assert dist is not None
    return dist


class TestEngineAssemblesTheStageFromOneCoupling:

    def test_push_pull(self, el84, monkeypatch) -> None:
        model, points = el84
        wraps, lines = _spy_stage_assembly(monkeypatch, amp_stage)
        result = _engine(model, points).analyze(_params(CIRCUIT_PP))
        assert result.error is None
        assert wraps and set(wraps) == {
            (ENGINE_COUPLING, ENGINE_UB, ENGINE_UG2)}
        assert lines and set(lines) == {
            (CIRCUIT_PP, ENGINE_UB, ENGINE_RAA, ENGINE_PP_RA_DC,
             ENGINE_COUPLING)}
        assert result.load_line.ra_aa == pytest.approx(
            ENGINE_RAA * (1.0 + ENGINE_CATHODE) ** 2)

    def test_single_ended_transformer(self, el84, monkeypatch) -> None:
        model, points = el84
        wraps, lines = _spy_stage_assembly(monkeypatch, amp_stage)
        sweeps: List[Dict] = []
        real_sweep = amp_engine.sweep_ra

        def sweep(*args, **kwargs):
            sweeps.append(kwargs)
            return real_sweep(*args, **kwargs)

        monkeypatch.setattr(amp_engine, "sweep_ra", sweep)
        result = _engine(model, points).analyze(_params(CIRCUIT_SE_XFMR))
        assert result.error is None
        assert wraps and set(wraps) == {
            (ENGINE_COUPLING, ENGINE_UB, ENGINE_UG2)}
        assert lines and set(lines) == {
            (CIRCUIT_SE_XFMR, ENGINE_UB, ENGINE_RA, ENGINE_RA_DC,
             ENGINE_COUPLING)}
        assert result.load_line.ra_ac == pytest.approx(
            ENGINE_RA * (1.0 + ENGINE_CATHODE) ** 2)
        # the load sweep works on the same stage
        assert len(sweeps) == 1
        assert sweeps[0]["coupling"] == ENGINE_COUPLING
        assert isinstance(sweeps[0]["model"], CoupledStageModel)
        assert sweeps[0]["ra_dc"] == ENGINE_RA_DC

    @pytest.mark.parametrize("circuit", sorted(TRANSFORMER_CIRCUITS))
    def test_live_working_line(self, el84, monkeypatch, circuit: str) -> None:
        model, points = el84
        wraps, lines = _spy_stage_assembly(monkeypatch, amp_stage)
        view = _engine(model, points).compute_working_line(_params(circuit))
        assert view.error is None
        assert wraps and set(wraps) == {
            (ENGINE_COUPLING, ENGINE_UB, ENGINE_UG2)}
        assert lines and {line[4] for line in lines} == {ENGINE_COUPLING}

    @pytest.mark.parametrize("method", (HD_METHOD_DFT, HD_METHOD_CHEBYSHEV))
    def test_push_pull_numbers_are_those_of_the_coupled_stage(
        self, el84, method: str,
    ) -> None:
        """The panel numbers equal a direct solve of the stage built by
        hand from the same request."""
        model, points = el84
        result = _engine(model, points).analyze(
            _params(CIRCUIT_PP, hd_method=method))
        stage_model = wrap_model_for_stage(
            model, ENGINE_COUPLING, ub=ENGINE_UB, ug2_supply=ENGINE_UG2)
        load_line = build_stage_load_line(
            CIRCUIT_PP, ENGINE_UB, ENGINE_RAA, ra_dc=ENGINE_PP_RA_DC,
            coupling=ENGINE_COUPLING)
        solver = (compute_distortion_dft_pp if method == HD_METHOD_DFT
                  else compute_distortion_chebyshev_pp_model)
        direct = solver(stage_model, load_line, ENGINE_BIAS, ENGINE_SWING,
                        ENGINE_UG2)
        assert direct is not None
        dist = _distortion(result)
        assert dist["thd"] == pytest.approx(direct["thd"], rel=1e-9)
        assert dist["pout_mw"] == pytest.approx(direct["pout_mw"], rel=1e-9)
        assert 0.0 < dist["thd"] < 70.0 and dist["pout_mw"] > 0.0
        # and they are not the numbers of the plain pentode
        plain = _distortion(_engine(model, points).analyze(_params(
            CIRCUIT_PP, hd_method=method, ul_tap=None, cathode_winding=None)))
        assert abs(plain["thd"] - dist["thd"]) > 0.1 * dist["thd"]

    def test_single_ended_numbers_are_those_of_the_coupled_stage(
        self, el84,
    ) -> None:
        model, points = el84
        result = _engine(model, points).analyze(_params(CIRCUIT_SE_XFMR))
        stage_model = wrap_model_for_stage(
            model, ENGINE_COUPLING, ub=ENGINE_UB, ug2_supply=ENGINE_UG2)
        load_line = build_stage_load_line(
            CIRCUIT_SE_XFMR, ENGINE_UB, ENGINE_RA, ra_dc=ENGINE_RA_DC,
            coupling=ENGINE_COUPLING)
        direct = compute_distortion_dft(
            stage_model, load_line, ENGINE_BIAS, ENGINE_SWING,
            ug2=ENGINE_UG2, ub=ENGINE_UB)
        assert direct is not None
        dist = _distortion(result)
        assert dist["thd"] == pytest.approx(direct["thd"], rel=1e-9)
        assert dist["pout_mw"] == pytest.approx(direct["pout_mw"], rel=1e-9)
        assert 0.0 < dist["thd"] < 70.0 and dist["pout_mw"] > 0.0

    @pytest.mark.parametrize(
        "circuit", sorted(CIRCUITS - TRANSFORMER_CIRCUITS))
    def test_stage_without_a_transformer_gets_no_windings(
        self, el84, monkeypatch, circuit: str,
    ) -> None:
        model, points = el84
        wraps, lines = _spy_stage_assembly(monkeypatch, amp_stage)
        extra = dict(cf_rk=1.0, cf_rl=4.0)
        result = _engine(model, points).analyze(_params(circuit, **extra))
        assert result.error is None
        # the windings of the request reach neither object; a follower
        # keeps the one coupling that is its own
        own = (FOLLOWER_COUPLING if circuit == CIRCUIT_CF else NO_COUPLING)
        assert wraps and all(w[0] == own for w in wraps)
        assert lines and all(
            line[4] is None or line[4] == own for line in lines)
        assert WARN_COUPLING_NOT_APPLICABLE in _warning_codes(result)
        # the request is dropped, not half-applied
        plain = _engine(model, points).analyze(_params(
            circuit, ul_tap=None, cathode_winding=None, **extra))
        assert WARN_COUPLING_NOT_APPLICABLE not in _warning_codes(plain)
        assert _distortion(result)["thd"] == _distortion(plain)["thd"]
        assert _distortion(result)["pout_mw"] == _distortion(plain)["pout_mw"]


class _NoScreenCurrent:
    """A pentode model that does not describe its screen current."""

    def __init__(self, model: object) -> None:
        self._model = model

    def ig2(self, ua: float, ug1: float, ug2: float = 0.0) -> float:
        return 0.0

    def ig2_array(self, ua, ug1, ug2=0.0) -> np.ndarray:
        return np.zeros(np.broadcast(ua, ug1, ug2).shape)

    def __getattr__(self, name: str) -> object:
        return getattr(self._model, name)


class TestEngineWarnings:

    @pytest.mark.parametrize("circuit", sorted(CIRCUITS))
    @pytest.mark.parametrize("request_fields", [
        dict(ul_tap=ENGINE_TAP, cathode_winding=None),
        dict(ul_tap=None, cathode_winding=ENGINE_CATHODE),
    ])
    def test_windings_need_a_transformer(
        self, el84, circuit: str, request_fields: Dict,
    ) -> None:
        model, points = el84
        result = _engine(model, points).analyze(_params(
            circuit, cf_rk=1.0, cf_rl=4.0, **request_fields))
        assert result.error is None
        warned = WARN_COUPLING_NOT_APPLICABLE in _warning_codes(result)
        assert warned is (circuit not in TRANSFORMER_CIRCUITS)

    @pytest.mark.parametrize("circuit", sorted(CIRCUITS))
    def test_plain_request_is_never_warned_about(
        self, el84, circuit: str,
    ) -> None:
        model, points = el84
        result = _engine(model, points).analyze(_params(
            circuit, cf_rk=1.0, cf_rl=4.0, ul_tap=None, cathode_winding=None))
        codes = _warning_codes(result)
        assert WARN_COUPLING_NOT_APPLICABLE not in codes
        assert WARN_SCREEN_CURRENT_UNKNOWN not in codes

    @pytest.mark.parametrize("circuit", sorted(TRANSFORMER_CIRCUITS))
    def test_missing_screen_current_is_reported(
        self, el84, circuit: str,
    ) -> None:
        model, points = el84
        silent = _engine(_NoScreenCurrent(model), points).analyze(
            _params(circuit))
        assert WARN_SCREEN_CURRENT_UNKNOWN in _warning_codes(silent)
        # a model that does describe it gives no cause for the warning
        described = _engine(model, points).analyze(_params(circuit))
        assert WARN_SCREEN_CURRENT_UNKNOWN not in _warning_codes(described)

    def test_screen_current_is_not_missed_where_it_plays_no_part(
        self, el84,
    ) -> None:
        """A screen winding equal and opposite to the cathode winding
        keeps the screen at a fixed voltage against the cathode: no
        screen current reaches the load, whatever the model says."""
        model, points = el84
        result = _engine(_NoScreenCurrent(model), points).analyze(_params(
            CIRCUIT_PP, ul_tap=-ENGINE_CATHODE))
        assert result.error is None
        assert WARN_SCREEN_CURRENT_UNKNOWN not in _warning_codes(result)

    def test_headroom_of_a_cathode_winding_stage(self, el84) -> None:
        """With a cathode winding the grid reaches the cathode at a drive
        far above zero volts: the stage is followed up to there, not
        just to the highest grid voltage the tube was measured at."""
        model, points = el84
        # dissipation limit out of the way: it would cap the swing first
        plain = _engine(model, points).analyze(_params(
            CIRCUIT_PP, ul_tap=None, cathode_winding=None,
            pa_max=NO_PA_LIMIT_W))
        coupled = _engine(model, points).analyze(_params(
            CIRCUIT_PP, ul_tap=None, pa_max=NO_PA_LIMIT_W))
        plain_headroom = plain.per_source[SOURCE_MEASUREMENTS].headroom
        coupled_headroom = coupled.per_source[SOURCE_MEASUREMENTS].headroom
        assert plain_headroom["clip_pos"] == LIMIT_GRID_CURRENT
        assert plain_headroom["swing_pos"] == pytest.approx(-ENGINE_BIAS)
        assert coupled_headroom["clip_pos"] == LIMIT_GRID_CURRENT
        assert coupled_headroom["swing_pos"] > 2.0 * plain_headroom["swing_pos"]
        # the limit is where the stage model puts the grid on the cathode
        stage_model = wrap_model_for_stage(
            model, StageCoupling(cathode_winding=ENGINE_CATHODE),
            ub=ENGINE_UB, ug2_supply=ENGINE_UG2)
        load_line = build_stage_load_line(
            CIRCUIT_PP, ENGINE_UB, ENGINE_RAA, ra_dc=ENGINE_PP_RA_DC,
            coupling=StageCoupling(cathode_winding=ENGINE_CATHODE))
        limit = find_intersections_model(
            stage_model, load_line,
            [ENGINE_BIAS + coupled_headroom["swing_pos"]], ug2=ENGINE_UG2,
            ua_range=UA_RANGE, ug1_bias=ENGINE_BIAS)
        assert limit[0][KEY_GRID_CATHODE] == pytest.approx(0.0, abs=0.2)


class TestWorkingLineOfACoupledStage:
    """What the plot is given for a stage with windings."""

    @pytest.mark.parametrize("circuit", sorted(TRANSFORMER_CIRCUITS))
    def test_rest_marker_shows_the_anode_current(
        self, el84, monkeypatch, circuit: str,
    ) -> None:
        """The marker sits on the tube's own curves. The solver behind
        it works with the load current, which is larger by the screen
        share."""
        model, points = el84
        # the measured curves cannot describe this stage: the rest point
        # is the model's, the curves are not even asked
        monkeypatch.setattr(
            amp_stage, "data_rest_point",
            lambda *args, **kwargs: pytest.fail(
                "the rest point of a stage with windings is the model's"))
        view = _engine(model, points).compute_working_line(_params(circuit))
        assert view.error is None and view.q_ua is not None
        stage_model = wrap_model_for_stage(
            model, ENGINE_COUPLING, ub=ENGINE_UB, ug2_supply=ENGINE_UG2)
        anode = stage_model.ia(view.q_ua, ENGINE_BIAS)
        load = stage_model.load_current(view.q_ua, ENGINE_BIAS)
        assert load - anode > 0.3, "the screen share must be visible"
        assert view.q_ia == pytest.approx(anode, rel=1e-9)

    @pytest.mark.parametrize("request_fields", [
        dict(ul_tap=ENGINE_TAP, cathode_winding=None),
        dict(ul_tap=None, cathode_winding=ENGINE_CATHODE),
    ])
    def test_windings_without_a_model_are_noted(
        self, el84, request_fields: Dict,
    ) -> None:
        """Without a model the measured curves are all there is, and
        they were taken with every electrode on its own supply: the view
        says that the windings are not in the picture."""
        _model, points = el84
        engine = AmplifierEngine()
        engine.set_data(points, series_labels={}, srk=None, is_triode=False)
        view = engine.compute_working_line(
            _params(CIRCUIT_PP, **request_fields))
        assert view.note == VIEW_NOTE_FIXED_UG2
        plain = engine.compute_working_line(
            _params(CIRCUIT_PP, ul_tap=None, cathode_winding=None))
        assert plain.note != VIEW_NOTE_FIXED_UG2


class _TriodeValve(LinearValve):
    topology = TOPOLOGY_TRIODE


class TestTriodeHasNoScreen:
    """Only the cathode winding acts on a triode."""

    def test_screen_tap_alone_leaves_a_triode_bare(self) -> None:
        valve = _TriodeValve(S_MA_V, RI_KOHM, SCREEN_MU)
        assert wrap_model_for_stage(
            valve, StageCoupling(screen_tap=SCREEN_TAP),
            ub=UB, ug2_supply=UG2) is valve

    def test_cathode_winding_reaches_the_grid_only(self) -> None:
        valve = _TriodeValve(S_MA_V, RI_KOHM, SCREEN_MU, sigma=SIGMA)
        model = wrap_model_for_stage(valve, COUPLING, ub=UB, ug2_supply=UG2)
        assert isinstance(model, CoupledStageModel)
        assert model.kappa == 0.0
        assert model.beta == pytest.approx(BETA)
        assert model.screen_voltage(250.0) == UG2
        assert model.load_current(250.0, BIAS) == model.ia(250.0, BIAS)

    def test_engine_does_not_look_for_a_triode_screen_current(self) -> None:
        model, points = quick_triode(TRIODE_NAME)
        engine = AmplifierEngine()
        engine.set_data(points, series_labels={}, srk=None, is_triode=True,
                        series_models={0: model})
        result = engine.analyze(AmpParams(
            ub=250.0, ra=20.0, ug1_bias=-6.0, half_swing=3.0,
            circuit=CIRCUIT_SE_XFMR, hd_method=HD_METHOD_DFT, series_id=0,
            sources=[MODEL_TYPE_KOREN], ul_tap=ENGINE_TAP))
        assert result.error is None
        assert _distortion(result)["thd"] > 0.0
        assert WARN_SCREEN_CURRENT_UNKNOWN not in _warning_codes(result)


# ── stage assembly: optimizer ──

OPT_TAP = 0.43
OPT_UB_GRID = (290.0, 310.0)


def _constraints(**overrides: object) -> "optimizer.OptimizerConstraints":
    fields: Dict[str, object] = dict(
        circuit=CIRCUIT_PP, pp_raa=8.0, pa_max_w=12.0,
        hd_method=HD_METHOD_DFT,
        ug1_range=(-12.0, -10.0), ra_range=(8.0, 8.0),
        ug1_steps=2, ra_steps=1, swing_steps=1,
        ub_range=OPT_UB_GRID, ub_steps=2,
        ul_tap_manual=OPT_TAP,
    )
    fields.update(overrides)
    return optimizer.OptimizerConstraints(**fields)


def _coupled(wraps: List[Wrap]) -> List[Wrap]:
    return [w for w in wraps if w[0] is not None and not w[0].is_identity]


class TestOptimizerAssemblesTheStageFromOneCoupling:

    TAP_COUPLING = StageCoupling(screen_tap=OPT_TAP)

    def _assert_paired(self, wraps: List[Wrap], lines: List[Line]) -> None:
        """Every stage model has a load line of the same windings and
        the same supply voltage, and rests on the measured screen level."""
        coupled = _coupled(wraps)
        assert coupled
        assert {w[0] for w in coupled} == {self.TAP_COUPLING}
        assert {w[2] for w in coupled} == {ENGINE_UG2}
        line_keys = {(line[4], line[1]) for line in lines}
        assert {(w[0], w[1]) for w in coupled} <= line_keys

    def test_grid(self, el84, monkeypatch) -> None:
        model, points = el84
        wraps, lines = _spy_stage_assembly(monkeypatch, optimizer_point)
        result = optimizer.optimize_pp(
            points, ub=300.0, constraints=_constraints(), model=model)
        assert result.best is not None
        self._assert_paired(wraps, lines)
        # one stage model per supply voltage of the grid
        assert sorted(w[1] for w in _coupled(wraps)) == list(OPT_UB_GRID)

    def test_swing_sweep(self, el84, monkeypatch) -> None:
        """The sweep re-evaluates the best grid points at other drive
        levels: every such evaluation builds its own stage model AND its
        own load line, on top of what the grid alone builds."""
        model, points = el84
        wraps, lines = _spy_stage_assembly(monkeypatch, optimizer_point)

        def run(swing_steps: int) -> Tuple[int, int]:
            wraps.clear()
            lines.clear()
            result = optimizer.optimize_pp(
                points, ub=300.0,
                constraints=_constraints(swing_steps=swing_steps),
                model=model)
            assert result.best is not None
            self._assert_paired(wraps, lines)
            assert {w[1] for w in _coupled(wraps)} <= set(OPT_UB_GRID)
            return (len(_coupled(wraps)),
                    sum(1 for line in lines if line[4] == self.TAP_COUPLING))

        grid_models, grid_lines = run(swing_steps=1)
        all_models, all_lines = run(swing_steps=3)
        sweep_models = all_models - grid_models
        sweep_lines = all_lines - grid_lines
        assert sweep_models > 0
        assert sweep_lines == sweep_models

    def test_refinement(self, el84, monkeypatch) -> None:
        model, points = el84
        constraints = _constraints()
        result = optimizer.optimize_pp(
            points, ub=300.0, constraints=constraints, model=model)
        assert result.best is not None and result.best.ul_tap == OPT_TAP
        wraps, lines = _spy_stage_assembly(monkeypatch, optimizer_point)
        refined = optimizer.refine_optimum(
            result.best, points, model, constraints)
        assert refined is not None
        self._assert_paired(wraps, lines)
        # the refinement moves the supply voltage off the grid values,
        # and the stage model follows it
        assert {w[1] for w in _coupled(wraps)} - set(OPT_UB_GRID)
        assert refined.ul_tap == OPT_TAP

    def test_plain_grid_builds_no_stage_model(self, el84, monkeypatch) -> None:
        model, points = el84
        wraps, _lines = _spy_stage_assembly(monkeypatch, optimizer_point)
        result = optimizer.optimize_pp(
            points, ub=300.0, constraints=_constraints(ul_tap_manual=0.0),
            model=model)
        assert result.best is not None
        assert wraps and not _coupled(wraps)


# ── one place builds stage objects ──

_SCANNED_DIRS = ("lm19", "app")
_OWNER = "lm19/amplifier/stage_params.py"
_MODEL_CLASSES = frozenset({"CoupledStageModel"})
_TRANSFORMER_LINE_CLASSES = frozenset(
    {"TransformerLoadLine", "PushPullLoadLine"})
# Direct constructions that are legitimate: the anode-to-anode sweep on
# the measured composite has neither a model nor windings to pair with.
_ALLOWED_LINE_CALLS = frozenset({
    ("lm19/amplifier/sweeps.py", "PushPullLoadLine"),
})


def _constructor_calls(names: frozenset) -> Set[Tuple[str, str]]:
    """(file, class) for every call of one of ``names`` in the package."""
    found: Set[Tuple[str, str]] = set()
    for rel in _source_cache.files(*_SCANNED_DIRS):
        for node in ast.walk(_source_cache.tree(rel)):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = (func.id if isinstance(func, ast.Name)
                    else func.attr if isinstance(func, ast.Attribute)
                    else None)
            if name in names:
                found.add((rel, name))
    return found


class TestStageObjectsAreBuiltInOnePlace:
    """A stage model built by hand can disagree with the load line it is
    solved against (another supply voltage, another winding). Only the
    owner module pairs them."""

    def test_scan_detects_the_owner(self) -> None:
        calls = _constructor_calls(_MODEL_CLASSES | _TRANSFORMER_LINE_CLASSES)
        assert (_OWNER, "CoupledStageModel") in calls
        assert (_OWNER, "TransformerLoadLine") in calls
        assert (_OWNER, "PushPullLoadLine") in calls

    def test_stage_model_is_constructed_by_the_owner_only(self) -> None:
        outside = {c for c in _constructor_calls(_MODEL_CLASSES)
                   if c[0] != _OWNER}
        assert outside == set()

    def test_transformer_load_lines_are_constructed_by_the_owner_only(
        self,
    ) -> None:
        outside = {c for c in _constructor_calls(_TRANSFORMER_LINE_CLASSES)
                   if c[0] != _OWNER}
        # exact match: an allowance nobody uses any more must be removed
        assert outside == set(_ALLOWED_LINE_CALLS)


# ── the screen-tap law before and after ──

class _ScreenBlendModel:
    """The screen-tap law in its earlier form, re-implemented: the screen
    sits at ``nominal * (1 - tap) + ua * tap`` and the load receives the
    anode current only."""

    def __init__(self, model: object, nominal: float, tap: float) -> None:
        self._model = model
        self._nominal = nominal
        self._tap = tap

    def _screen(self, ua):
        return self._nominal * (1.0 - self._tap) + ua * self._tap

    def ia(self, ua: float, ug1: float, ug2: float = 0.0) -> float:
        return self._model.ia(ua, ug1, self._screen(ua))

    def ia_array(self, ua, ug1, ug2=0.0) -> np.ndarray:
        ua_arr = np.asarray(ua, dtype=float)
        return self._model.ia_array(ua_arr, ug1, self._screen(ua_arr))

    def __getattr__(self, name: str) -> object:
        return getattr(self._model, name)


class _SourceValveWithoutScreenCurrent(SourceEquationValve):

    def ig2_array(self, ua, ug1, ug2=0.0) -> np.ndarray:
        return np.zeros(np.broadcast(ua, ug1, ug2).shape)


class TestScreenTapLawBeforeAndAfter:

    TAP = 0.43
    ZAA = 3.3
    Z_SE = 2.4
    SWING = 20.0

    def _pair(self, valve: object, screen_supply: float):
        new = wrap_model_for_stage(
            valve, StageCoupling(screen_tap=self.TAP),
            ub=SOURCE_SUPPLY_V, ug2_supply=screen_supply)
        old = _ScreenBlendModel(valve, screen_supply, self.TAP)
        return new, old

    def test_same_numbers_without_screen_current_on_a_common_supply(
        self,
    ) -> None:
        """Screen fed from the anode supply and no screen current: the
        general model IS the earlier law."""
        new, old = self._pair(
            _SourceValveWithoutScreenCurrent(), SOURCE_SUPPLY_V)
        pp_line = build_stage_load_line(
            CIRCUIT_PP, SOURCE_SUPPLY_V, self.ZAA, ra_dc=0.1)
        got = compute_distortion_dft_pp(
            new, pp_line, SOURCE_BIAS_V, self.SWING, SOURCE_SUPPLY_V)
        want = compute_distortion_dft_pp(
            old, pp_line, SOURCE_BIAS_V, self.SWING, SOURCE_SUPPLY_V)
        assert got is not None and want is not None
        for key in ("thd", "hd3", "pout_mw", "pout_fund_mw", "iq_per_tube",
                    "pa_avg_mw"):
            assert got[key] == pytest.approx(want[key], rel=1e-12), key
        assert 0.1 < got["thd"] < 70.0 and got["pout_mw"] > 1000.0

        se_line = build_stage_load_line(
            CIRCUIT_SE_XFMR, SOURCE_SUPPLY_V, self.Z_SE, ra_dc=0.1)
        got = compute_distortion_dft(
            new, se_line, SOURCE_BIAS_V, self.SWING, ug2=SOURCE_SUPPLY_V)
        want = compute_distortion_dft(
            old, se_line, SOURCE_BIAS_V, self.SWING, ug2=SOURCE_SUPPLY_V)
        assert got is not None and want is not None
        for key in ("thd", "hd2", "pout_mw", "pout_fund_mw", "ia_0"):
            assert got[key] == pytest.approx(want[key], rel=1e-12), key
        assert 0.1 < got["thd"] < 70.0 and got["pout_mw"] > 100.0

    def test_screen_current_adds_to_the_delivered_power(self) -> None:
        """The screen current flows through the tapped part of the
        winding: the load receives it too."""
        new, old = self._pair(SourceEquationValve(), SOURCE_SUPPLY_V)
        pp_line = build_stage_load_line(
            CIRCUIT_PP, SOURCE_SUPPLY_V, self.ZAA, ra_dc=0.1)
        got = compute_distortion_dft_pp(
            new, pp_line, SOURCE_BIAS_V, self.SWING, SOURCE_SUPPLY_V)
        want = compute_distortion_dft_pp(
            old, pp_line, SOURCE_BIAS_V, self.SWING, SOURCE_SUPPLY_V)
        assert got is not None and want is not None
        assert 1.02 < got["pout_fund_mw"] / want["pout_fund_mw"] < 1.25

    def test_screen_rests_on_its_own_supply(self) -> None:
        """With a separate screen supply the screen idles at that supply;
        the earlier law put it somewhere between the two supplies."""
        screen_supply = SOURCE_SUPPLY_V - 120.0
        new, old = self._pair(SourceEquationValve(), screen_supply)
        assert new.screen_voltage(SOURCE_SUPPLY_V) == pytest.approx(
            screen_supply)
        blended = old._screen(SOURCE_SUPPLY_V)
        assert blended == pytest.approx(screen_supply + self.TAP * 120.0)
        assert new.ia(SOURCE_SUPPLY_V, SOURCE_BIAS_V) < old.ia(
            SOURCE_SUPPLY_V, SOURCE_BIAS_V)


# ── intersections at the measured grid levels ──

LEVELS = [-18.0, -15.0, -12.0, -9.0, -6.0, -3.0, 0.0]


def _drive_for_grid_level(stage: _LinearStage, level: float) -> float:
    """Drive voltage at which the grid of the linear stage sits at
    ``level`` against the cathode: grid-to-cathode voltage
    = drive + BETA * (ua(drive) - UB), with ua linear in the drive."""
    slope = -stage.ua_shift(1.0)        # volts of anode fall per drive volt
    return ((level - BETA * (stage.ua_rest + slope * BIAS - UB))
            / (1.0 - BETA * slope))


class TestStageIntersectionsSitOnTheMeasuredCurves:

    @pytest.mark.parametrize("circuit,stage", [
        (CIRCUIT_SE_XFMR, _single_ended()),
        (CIRCUIT_PP, _push_pull_class_a()),
    ])
    def test_points_are_at_the_requested_grid_levels(
        self, circuit: str, stage: _LinearStage,
    ) -> None:
        # levels the linear stage reaches while staying in class A
        levels = [-14.5, -14.0, -13.5, -13.0]
        points = find_stage_intersections(
            _linear_model(), _load_line(circuit), levels, ug2=UG2,
            ua_range=UA_RANGE, ug1_bias=BIAS)
        assert len(points) == len(levels)
        for level, p in zip(levels, points):
            drive = _drive_for_grid_level(stage, level)
            assert p[KEY_GRID_CATHODE] == pytest.approx(level, abs=0.05)
            assert p["ug1"] == pytest.approx(drive, abs=0.1)
            assert p["ua"] == pytest.approx(stage.ua(drive), abs=0.5)
        # the drive runs several times further than the grid levels do
        drive_span = points[-1]["ug1"] - points[0]["ug1"]
        assert drive_span > 3.0 * (levels[-1] - levels[0])

    def test_without_a_cathode_winding_levels_are_the_drive(self) -> None:
        """No grid feedback: exactly the plain intersection search."""
        valve = LinearValve(S_MA_V, RI_KOHM, SCREEN_MU, sigma=SIGMA)
        tap_only = StageCoupling(screen_tap=SCREEN_TAP)
        load_line = build_stage_load_line(
            CIRCUIT_SE_XFMR, UB, RA_ANODE, ra_dc=RA_DC, coupling=tap_only)
        for model in (valve, wrap_model_for_stage(
                valve, tap_only, ub=UB, ug2_supply=UG2)):
            got = find_stage_intersections(
                model, load_line, LEVELS, ug2=UG2, ua_range=UA_RANGE,
                ug1_bias=BIAS)
            want = find_intersections_model(
                model, load_line, LEVELS, ug2=UG2, ua_range=UA_RANGE,
                ug1_bias=BIAS)
            assert got == want and len(got) == len(LEVELS)

    def test_points_carry_the_screen_voltage(self) -> None:
        stage = _single_ended()
        points = find_intersections_model(
            _linear_model(), _load_line(CIRCUIT_SE_XFMR), [-16.0, -12.0],
            ug2=UG2, ua_range=UA_RANGE, ug1_bias=BIAS)
        assert len(points) == 2
        for p in points:
            assert p[KEY_SCREEN_CATHODE] == pytest.approx(
                UG2 + KAPPA * (stage.ua(p["ug1"]) - UB), abs=UA_TOL_V)

    def test_a_screen_on_its_own_supply_is_not_reported_as_moving(
        self,
    ) -> None:
        """Equal and opposite screen and cathode windings leave the
        screen at its supply against the cathode: no screen key."""
        fixed_screen = StageCoupling(screen_tap=-CATHODE_WINDING,
                                     cathode_winding=CATHODE_WINDING)
        model = wrap_model_for_stage(
            LinearValve(S_MA_V, RI_KOHM, SCREEN_MU, sigma=SIGMA),
            fixed_screen, ub=UB, ug2_supply=UG2)
        load_line = build_stage_load_line(
            CIRCUIT_SE_XFMR, UB, RA_ANODE, ra_dc=RA_DC, coupling=fixed_screen)
        points = find_intersections_model(
            model, load_line, [-16.0, -12.0], ug2=UG2, ua_range=UA_RANGE,
            ug1_bias=BIAS)
        assert points
        for p in points:
            assert KEY_GRID_CATHODE in p and KEY_SCREEN_CATHODE not in p

    @pytest.mark.parametrize("sweep", ("amplitude", "load"))
    def test_sweeps_search_at_the_measured_grid_levels(
        self, monkeypatch, sweep: str,
    ) -> None:
        """Every sweep that derives its drive grid from the measured
        points must look for the stage at those grid levels."""
        calls: List[Tuple[object, List[float]]] = []
        real = sweeps_module.find_stage_intersections

        def spy(model, load_line, grid_levels, **kwargs):
            calls.append((model, list(grid_levels)))
            return real(model, load_line, grid_levels, **kwargs)

        monkeypatch.setattr(sweeps_module, "find_stage_intersections", spy)
        model = _linear_model()
        load_line = _load_line(CIRCUIT_SE_XFMR)
        points = [{"ug1": g, "ua": 450.0, "ia": 1.0} for g in LEVELS]
        if sweep == "amplitude":
            sweeps_module.sweep_amplitude(
                points, load_line, BIAS, steps=3, model=model,
                model_ug2=UG2, hd_method=HD_METHOD_DFT)
        else:
            sweeps_module.sweep_ra(
                points, UB, ra_min=RA_ANODE, ra_max=RA_ANODE, ug1_bias=BIAS,
                half_swing=HALF_SWING, steps=1, model=model, model_ug2=UG2,
                transformer=True, ra_dc=RA_DC, hd_method=HD_METHOD_DFT,
                coupling=COUPLING)
        assert calls == [(model, LEVELS)]


class TestStageParametersAreReferredToTheAnodeWinding:
    """Gain and resistances come out the way the load is specified —
    against the anode winding — and SRK is compared with the tube."""

    def _stage_parameters(self, **kwargs) -> Dict:
        model = _linear_model()
        load_line = _load_line(CIRCUIT_SE_XFMR)
        points = find_intersections_model(
            model, load_line, [-16.0, -15.0, -14.0, -13.0, -12.0], ug2=UG2,
            ua_range=UA_RANGE, ug1_bias=BIAS)
        params = compute_stage_params(
            points, load_line, ug1_bias=BIAS, model=model, model_ug2=UG2,
            **kwargs)
        assert params is not None
        return params

    def test_gain_and_resistances(self) -> None:
        got = self._stage_parameters(coupling=COUPLING)
        gm = C * S_MA_V * TURNS
        ra = 1.0 / (C * G) / TURNS ** 2
        assert got["gm"] == pytest.approx(gm, rel=1e-6)
        assert got["ra"] == pytest.approx(ra, rel=1e-6)
        assert got["gain"] == pytest.approx(
            gm * ra * RA_ANODE / (ra + RA_ANODE), rel=1e-6)
        # the winding hands the load itself over: the tube alone drives it
        assert (got["zout"], got["load"]) == pytest.approx(
            (ra, RA_ANODE), rel=1e-6)
        # the same stage in the tube's own coordinates is another number
        tube_frame = self._stage_parameters()
        assert tube_frame["gain"] == pytest.approx(got["gain"] * TURNS,
                                                  rel=1e-6)
        assert tube_frame["zout"] == pytest.approx(
            got["zout"] * TURNS ** 2, rel=1e-6)

    def test_gain_is_the_anode_winding_swing_per_volt_of_drive(self) -> None:
        stage = _single_ended()
        anode_winding_swing = -stage.ua_shift(1.0) / TURNS
        assert self._stage_parameters(coupling=COUPLING)["gain"] == (
            pytest.approx(anode_winding_swing, rel=1e-6))

    def test_srk_is_compared_with_the_tube_alone(self) -> None:
        """SRK measures the tube; the stage model includes local
        feedback that lowers its resistance many times over."""
        srk = {"s": S_MA_V, "r": RI_KOHM, "k": S_MA_V * RI_KOHM}
        got = self._stage_parameters(coupling=COUPLING, srk=srk)
        assert got["srk_check"] == SRK_CHECK_OK
        assert got["srk_divergence_pct"] == pytest.approx(0.0, abs=0.5)
        assert got["ra"] < 0.1 * RI_KOHM

    def test_the_tube_alone_is_taken_at_its_actual_electrode_voltages(
        self, el84,
    ) -> None:
        """A real tube: its slope depends on where the grid and the
        screen actually sit. A winding resistance large enough to move
        both away from the drive voltage and from the screen supply
        tells the three readings of "the tube alone" apart."""
        model, _points = el84
        winding_dc = 0.6
        stage_model = wrap_model_for_stage(
            model, ENGINE_COUPLING, ub=ENGINE_UB, ug2_supply=ENGINE_UG2)
        load_line = build_stage_load_line(
            CIRCUIT_SE_XFMR, ENGINE_UB, ENGINE_RA, ra_dc=winding_dc,
            coupling=ENGINE_COUPLING)
        isects = find_intersections_model(
            stage_model, load_line,
            [ENGINE_BIAS + step for step in (-4.0, -2.0, 0.0, 2.0, 4.0)],
            ug2=ENGINE_UG2, ua_range=(MODEL_UA_MIN_V, 2.0 * ENGINE_UB),
            ug1_bias=ENGINE_BIAS)
        rest = interp_intersection(isects, ENGINE_BIAS)
        ua_q = rest["ua"]
        grid = float(stage_model.grid_voltage(ua_q, ENGINE_BIAS))
        screen = float(stage_model.screen_voltage(ua_q))
        tube = model_gm_ra(model, ua_q, grid, screen)
        # the alternatives are other tubes
        at_drive = model_gm_ra(model, ua_q, ENGINE_BIAS, screen)
        at_supply = model_gm_ra(model, ua_q, grid, ENGINE_UG2)
        assert abs(at_drive["gm"] - tube["gm"]) > 0.03 * tube["gm"]
        assert abs(at_supply["gm"] - tube["gm"]) > 0.03 * tube["gm"]
        srk = {"s": tube["gm"], "r": tube["ra"], "k": tube["mu"]}
        got = compute_stage_params(
            isects, load_line, ug1_bias=ENGINE_BIAS, srk=srk,
            model=stage_model, model_ug2=ENGINE_UG2,
            coupling=ENGINE_COUPLING)
        assert got["srk_divergence_pct"] == pytest.approx(0.0, abs=0.05)

    @pytest.mark.parametrize("circuit", sorted(TRANSFORMER_CIRCUITS))
    def test_engine_hands_the_windings_to_the_stage_parameters(
        self, el84, monkeypatch, circuit: str,
    ) -> None:
        model, points = el84
        seen: List[object] = []
        real = amp_summaries.compute_stage_params

        def spy(*args, **kwargs):
            seen.append(kwargs.get("coupling"))
            return real(*args, **kwargs)

        monkeypatch.setattr(amp_summaries, "compute_stage_params", spy)
        _engine(model, points).analyze(_params(circuit))
        assert seen == [ENGINE_COUPLING]


class TestMethodsThatCannotSeeTheWindings:
    """A method that works on the measured curves gives the numbers of
    the stage WITHOUT windings, on the load line without them, and the
    result says so."""

    @staticmethod
    def _run(model: object, points: List[Dict], **overrides: object):
        return _engine(model, points).analyze(
            _params(CIRCUIT_PP, **overrides))

    @pytest.mark.parametrize("left_out", (
        (), ("cathode_winding",), ("ul_tap",)))
    def test_five_point_gives_the_plain_stage_and_says_so(
        self, el84, left_out: Tuple[str, ...],
    ) -> None:
        """Both windings, the screen tap alone, the cathode winding
        alone: whichever is asked for, the method cannot see it."""
        model, points = el84
        with_windings = self._run(
            model, points, hd_method=HD_METHOD_5POINT,
            **{name: None for name in left_out})
        plain = self._run(model, points, hd_method=HD_METHOD_5POINT,
                          ul_tap=None, cathode_winding=None)
        assert WARN_UL_TAP_IGNORED_BY_METHOD in _warning_codes(with_windings)
        assert WARN_UL_TAP_IGNORED_BY_METHOD not in _warning_codes(plain)
        got, want = _distortion(with_windings), _distortion(plain)
        # a load line scaled for the cathode winding would move both
        assert got["thd"] == want["thd"]
        assert got["pout_mw"] == want["pout_mw"]

    @pytest.mark.parametrize("method", (HD_METHOD_DFT, HD_METHOD_CHEBYSHEV))
    def test_model_methods_see_the_windings(self, el84, method: str) -> None:
        model, points = el84
        result = self._run(model, points, hd_method=method)
        codes = _warning_codes(result)
        assert WARN_UL_TAP_IGNORED_BY_METHOD not in codes
        assert WARN_COUPLING_NEEDS_MODEL not in codes

    @pytest.mark.parametrize("method", sorted(PANEL_HD_METHODS))
    def test_without_a_model_the_windings_are_dropped_as_a_whole(
        self, el84, method: str,
    ) -> None:
        _model, points = el84
        engine = AmplifierEngine()
        engine.set_data(points, series_labels={}, srk=None, is_triode=False)
        with_windings = engine.analyze(_params(CIRCUIT_PP, hd_method=method))
        plain = engine.analyze(_params(
            CIRCUIT_PP, hd_method=method, ul_tap=None, cathode_winding=None))
        assert WARN_COUPLING_NEEDS_MODEL in _warning_codes(with_windings)
        assert WARN_COUPLING_NEEDS_MODEL not in _warning_codes(plain)
        # no half-applied windings: the load is the anode winding's
        assert with_windings.load_line.ra_aa == ENGINE_RAA
        assert _distortion(with_windings)["thd"] == _distortion(plain)["thd"]
        assert with_windings.per_source[SOURCE_MEASUREMENTS].windings is None

    def test_a_mismatched_pair_gets_no_windings(
        self, el84, monkeypatch,
    ) -> None:
        """The stage model solves a matched pair; a second, different
        tube runs on the measured composite. The first tube HAS a model:
        neither it nor the load line may get the windings."""
        model, points = el84
        second = [dict(p, series_id=5, ia=0.9 * p["ia"]) for p in points]
        engine = AmplifierEngine()
        engine.set_data(points + second, series_labels={}, srk=None,
                        is_triode=False, series_models={0: model})
        wraps, lines = _spy_stage_assembly(monkeypatch, amp_stage)
        result = engine.analyze(_params(
            CIRCUIT_PP, pp_matched=False, pp_tube_b_sid=5))
        assert result.error is None
        assert WARN_COUPLING_NEEDS_MODEL in _warning_codes(result)
        assert result.load_line.ra_aa == ENGINE_RAA
        assert wraps and all(w[0].is_identity for w in wraps)
        assert lines and all(
            line[4] is None or line[4].is_identity for line in lines)
        assert all(KEY_GRID_CATHODE not in p
                   for p in result.working_line.intersections)

    def test_single_ended_needs_a_model_among_its_sources(self, el84) -> None:
        model, _points = el84
        # past the supply of the stage: a source that lost its model
        # reads the curves, and they must reach the rest point
        points = model.generate_scan(dataclasses.replace(
            PENTODE_PRESETS["EL84"], ua=(0.0, ENGINE_SCANNED_TO_V, 10.0)))
        engine = AmplifierEngine()
        engine.set_data(points, series_labels={}, srk=None, is_triode=False,
                        series_models={0: model})
        with_windings = pytest.approx(
            ENGINE_RA * (1.0 + ENGINE_CATHODE) ** 2)
        # the series has a fitted model: both sources run on it
        both = engine.analyze(_params(
            CIRCUIT_SE_XFMR, sources=[SOURCE_MEASUREMENTS, MODEL_TYPE_KOREN]))
        assert WARN_COUPLING_NEEDS_MODEL not in _warning_codes(both)
        assert both.load_line.ra_ac == with_windings
        # a source whose model is gone: nothing left to carry the windings
        missing = engine.analyze(_params(
            CIRCUIT_SE_XFMR, sources=[MODEL_TYPE_REEFMAN]))
        assert WARN_COUPLING_NEEDS_MODEL in _warning_codes(missing)
        assert missing.load_line.ra_ac == ENGINE_RA
        assert missing.per_source[MODEL_TYPE_REEFMAN].dist is not None
        # one source has its model, the other lost it: the stage keeps
        # its windings for the one that can carry them, and the other —
        # one load line serves both — has no figures and says why
        mixed = engine.analyze(_params(
            CIRCUIT_SE_XFMR, sources=[MODEL_TYPE_KOREN, MODEL_TYPE_REEFMAN]))
        assert WARN_COUPLING_NEEDS_MODEL not in _warning_codes(mixed)
        assert mixed.load_line.ra_ac == with_windings
        carried, lost = (mixed.per_source[name] for name in (
            MODEL_TYPE_KOREN, MODEL_TYPE_REEFMAN))
        assert carried.windings is not None and carried.dist is not None
        assert lost.dist is None and lost.windings is None
        assert lost.dist_error == DIST_ERR_STAGE_NEEDS_MODEL

    def test_numbers_without_the_windings_are_flagged(self, el84) -> None:
        """One answer for whoever sets these numbers against a
        computation of the stage WITH its windings."""
        model, points = el84
        bare = AmplifierEngine()
        bare.set_data(points, series_labels={}, srk=None, is_triode=False)

        def lacks(result: object) -> bool:
            return numbers_lack_windings(
                result.per_source[SOURCE_MEASUREMENTS])

        assert not lacks(self._run(model, points))
        assert not lacks(self._run(model, points, hd_method=HD_METHOD_5POINT,
                                   ul_tap=None, cathode_winding=None))
        assert lacks(self._run(model, points, hd_method=HD_METHOD_5POINT))
        assert lacks(bare.analyze(_params(CIRCUIT_PP)))

    def test_only_the_registered_warnings_flag(self) -> None:
        assert WINDINGS_DROPPED_WARNINGS == {
            WARN_COUPLING_NEEDS_MODEL, WARN_UL_TAP_IGNORED_BY_METHOD}
        assert WINDINGS_DROPPED_WARNINGS < ENGINE_WARNING_CODES
        assert not numbers_lack_windings(SourceResult())
        for code in sorted(ENGINE_WARNING_CODES):
            flagged = numbers_lack_windings(
                SourceResult(warnings=[{"code": code}]))
            assert flagged is (code in WINDINGS_DROPPED_WARNINGS), code


class TestWindingsSummary:
    """What the result tells about a stage with windings."""

    @pytest.mark.parametrize("circuit", sorted(TRANSFORMER_CIRCUITS))
    def test_voltages_at_the_ends_of_the_swing(
        self, el84, circuit: str,
    ) -> None:
        model, points = el84
        result = _engine(model, points).analyze(_params(circuit))
        summary = next(iter(result.per_source.values())).windings
        assert summary is not None
        load = ENGINE_RAA if circuit == CIRCUIT_PP else ENGINE_RA
        assert summary["screen_tap"] == ENGINE_TAP
        assert summary["cathode_winding"] == ENGINE_CATHODE
        assert summary["beta"] == pytest.approx(ENGINE_COUPLING.beta)
        assert summary["kappa"] == pytest.approx(ENGINE_COUPLING.kappa)
        assert summary["load_anode_kohm"] == load
        assert summary["load_tube_kohm"] == pytest.approx(
            load * (1.0 + ENGINE_CATHODE) ** 2)
        assert summary["half_swing"] == ENGINE_SWING
        assert summary["drive_pos_v"] == pytest.approx(
            ENGINE_BIAS + ENGINE_SWING)
        assert summary["drive_neg_v"] == pytest.approx(
            ENGINE_BIAS - ENGINE_SWING)
        # the cathode rises on the positive half-wave and takes part of
        # the drive away from the grid
        assert summary["cathode_pos_v"] > summary["cathode_rest_v"] + 1.0
        assert summary["cathode_neg_v"] < summary["cathode_rest_v"] - 1.0
        assert summary["ugk_pos_v"] == pytest.approx(
            summary["drive_pos_v"] - summary["cathode_pos_v"], abs=1e-6)
        assert summary["ugk_neg_v"] == pytest.approx(
            summary["drive_neg_v"] - summary["cathode_neg_v"], abs=1e-6)
        assert (summary["ugk_pos_v"] - summary["ugk_neg_v"]
                < 2.0 * ENGINE_SWING - 2.0)
        # the screen falls with the anode on the positive half-wave
        assert summary["ug2k_pos_v"] < summary["ug2k_rest_v"] - 5.0
        assert summary["ug2k_min_v"] == summary["ug2k_pos_v"]
        assert summary["ug2k_max_v"] == summary["ug2k_neg_v"]
        assert summary["ug2k_rest_v"] == pytest.approx(ENGINE_UG2, abs=3.0)

    @pytest.mark.parametrize("circuit", sorted(CIRCUITS))
    def test_plain_stage_has_no_summary(self, el84, circuit: str) -> None:
        model, points = el84
        result = _engine(model, points).analyze(_params(
            circuit, cf_rk=1.0, cf_rl=4.0, ul_tap=None, cathode_winding=None))
        assert all(sr.windings is None for sr in result.per_source.values())

    def test_screen_beyond_the_measured_levels_is_reported(self, el84) -> None:
        """The scan holds one screen level; a tapped screen leaves it by
        tens of volts — the model is extrapolating there."""
        model, points = el84
        result = _engine(model, points).analyze(_params(CIRCUIT_PP))
        warning = [w for sr in result.per_source.values()
                   for w in sr.warnings
                   if w["code"] == WARN_SCREEN_OUTSIDE_MEASURED]
        assert len(warning) == 1
        summary = result.per_source[SOURCE_MEASUREMENTS].windings
        # one measured level reads as one number, a swing as its two ends
        assert warning[0]["measured"] == f"{ENGINE_UG2:.0f}"
        assert warning[0]["screen"] == (
            f"{summary['ug2k_min_v']:.0f}…{summary['ug2k_max_v']:.0f}")
        assert summary["ug2k_max_v"] - summary["ug2k_min_v"] > 10.0

    def test_screen_within_the_measured_levels_is_not(self) -> None:
        model = load_model(TUBE_WITH_SCREEN_LEVELS)
        points = model.generate_scan(PENTODE_PRESETS[MULTI_LEVEL_PRESET])
        levels = sorted({p["ug2"] for p in points})
        assert len(levels) >= 3 and levels[0] < ENGINE_UG2 < levels[-1]
        result = _engine(model, points).analyze(_params(
            CIRCUIT_PP, half_swing=2.0, ul_tap=0.2, cathode_winding=None))
        summary = result.per_source[SOURCE_MEASUREMENTS].windings
        assert levels[0] < summary["ug2k_min_v"]
        assert summary["ug2k_max_v"] < levels[-1]
        assert WARN_SCREEN_OUTSIDE_MEASURED not in _warning_codes(result)

    @pytest.mark.parametrize("side", ("below", "above"))
    def test_one_side_of_the_measured_levels_is_enough(
        self, side: str,
    ) -> None:
        """The screen rests near one end of the measured levels and
        leaves them on that side only: each end is checked on its own."""
        model = load_model(TUBE_WITH_SCREEN_LEVELS)
        points = model.generate_scan(PENTODE_PRESETS[MULTI_LEVEL_PRESET])
        levels = sorted({p["ug2"] for p in points})
        lo, hi = levels[0], levels[-1]
        assert hi - lo > 60.0
        rest = lo + 5.0 if side == "below" else hi - 5.0
        result = _engine(model, points).analyze(_params(
            CIRCUIT_PP, ug2_filter=rest, ul_tap=0.3, cathode_winding=None))
        summary = result.per_source[SOURCE_MEASUREMENTS].windings
        swing_down = rest - summary["ug2k_min_v"]
        swing_up = summary["ug2k_max_v"] - rest
        assert 10.0 < swing_down < hi - lo - 10.0
        assert 10.0 < swing_up < hi - lo - 10.0
        # the scenario is one-sided
        assert (summary["ug2k_min_v"] < lo) is (side == "below")
        assert (summary["ug2k_max_v"] > hi) is (side == "above")
        assert WARN_SCREEN_OUTSIDE_MEASURED in _warning_codes(result)

    def test_a_cathode_winding_alone_moves_the_screen_too(self, el84) -> None:
        """Screen on its own supply, cathode on a winding: the screen
        voltage AGAINST THE CATHODE still swings."""
        model, points = el84
        result = _engine(model, points).analyze(_params(
            CIRCUIT_PP, ul_tap=None))
        summary = result.per_source[SOURCE_MEASUREMENTS].windings
        assert summary["kappa"] == pytest.approx(
            ENGINE_CATHODE / (1.0 + ENGINE_CATHODE))
        assert summary["ug2k_pos_v"] < summary["ug2k_rest_v"] - 1.0


class TestPushPullAmplitudeSweep:
    """With windings the sweep of the pair runs on the stage model."""

    def test_closed_form(self) -> None:
        stage = _push_pull_class_a()
        load_line = _load_line(CIRCUIT_PP)
        rows = sweep_pp_amplitude_model(
            _linear_model(), load_line, BIAS, ug2=UG2, max_swing=HALF_SWING,
            steps=4, hd_method=HD_METHOD_DFT)
        assert len(rows) == 4
        assert rows[-1]["half_swing"] == pytest.approx(HALF_SWING)
        assert rows[0]["half_swing"] < rows[-1]["half_swing"]
        for row in rows:
            composite = 2.0 * stage.il_shift(row["half_swing"])
            assert row["pout_mw"] == pytest.approx(
                composite ** 2 * load_line.ra_per_tube / 2.0, rel=AC_TOL)
            assert row["thd"] < RESIDUAL_THD_PCT

    def test_nothing_to_sweep(self) -> None:
        assert sweep_pp_amplitude_model(
            _linear_model(), _load_line(CIRCUIT_PP), BIAS, ug2=UG2,
            max_swing=0.0) == []

    @pytest.mark.parametrize("method,solver", [
        (HD_METHOD_DFT, "compute_distortion_dft_pp"),
        (HD_METHOD_CHEBYSHEV, "compute_distortion_chebyshev_pp_model"),
    ])
    def test_rows_come_from_the_method_asked_for(
        self, monkeypatch, method: str, solver: str,
    ) -> None:
        """A linear stage cannot tell the two solvers apart by their
        numbers — the call can."""
        called: List[str] = []
        for name in ("compute_distortion_dft_pp",
                     "compute_distortion_chebyshev_pp_model"):
            real = getattr(sweeps_module, name)

            def spy(*args, _name=name, _real=real, **kwargs):
                called.append(_name)
                return _real(*args, **kwargs)

            monkeypatch.setattr(sweeps_module, name, spy)
        rows = sweep_pp_amplitude_model(
            _linear_model(), _load_line(CIRCUIT_PP), BIAS, ug2=UG2,
            max_swing=HALF_SWING, steps=3, hd_method=method)
        assert len(rows) == 3
        assert called == [solver] * 3

    @pytest.mark.parametrize("method", (HD_METHOD_DFT, HD_METHOD_CHEBYSHEV))
    def test_engine_sweeps_the_stage_model(
        self, el84, monkeypatch, method: str,
    ) -> None:
        model, points = el84
        calls: List[Dict] = []
        real = amp_engine.sweep_pp_amplitude_model

        def spy(stage_model, load_line, bias, **kwargs):
            calls.append(dict(kwargs, model=stage_model, line=load_line,
                              bias=bias))
            return real(stage_model, load_line, bias, **kwargs)

        monkeypatch.setattr(amp_engine, "sweep_pp_amplitude_model", spy)
        monkeypatch.setattr(
            amp_engine, "sweep_pp_amplitude",
            lambda *a, **k: pytest.fail("the data sweep must not run"))
        result = _engine(model, points).analyze(
            _params(CIRCUIT_PP, hd_method=method, pa_max=NO_PA_LIMIT_W))
        source = result.per_source[SOURCE_MEASUREMENTS]
        assert len(calls) == 1
        call = calls[0]
        assert isinstance(call["model"], CoupledStageModel)
        assert call["line"] is result.load_line
        assert call["bias"] == ENGINE_BIAS and call["ug2"] == ENGINE_UG2
        # a pair is swept to its POSITIVE limit: the tube cut off on the
        # negative side is the partner of the one that works there
        assert source.headroom["swing_pos"] > 1.5 * source.headroom["max_swing"]
        assert call["max_swing"] == source.headroom["swing_pos"]
        assert call["hd_method"] == method
        assert source.sweep_amp and source.sweep_amp[-1]["half_swing"] == (
            pytest.approx(source.headroom["swing_pos"]))

    def test_five_point_sweeps_the_data_on_the_plain_line(
        self, el84, monkeypatch,
    ) -> None:
        model, points = el84
        lines: List[object] = []
        real = amp_engine.sweep_pp_amplitude

        def spy(pts, load_line, bias, **kwargs):
            lines.append(load_line)
            return real(pts, load_line, bias, **kwargs)

        monkeypatch.setattr(amp_engine, "sweep_pp_amplitude", spy)
        monkeypatch.setattr(
            amp_engine, "sweep_pp_amplitude_model",
            lambda *a, **k: pytest.fail("the model sweep must not run"))
        _engine(model, points).analyze(
            _params(CIRCUIT_PP, hd_method=HD_METHOD_5POINT))
        assert len(lines) == 1 and lines[0].ra_aa == ENGINE_RAA

    def test_plain_stage_on_a_data_method_keeps_the_data_sweep(
        self, el84, monkeypatch,
    ) -> None:
        """Chebyshev of a pair without windings reads the measured
        composite — and so does the sweep beside it."""
        model, points = el84
        monkeypatch.setattr(
            amp_engine, "sweep_pp_amplitude_model",
            lambda *a, **k: pytest.fail("the model sweep must not run"))
        result = _engine(model, points).analyze(_params(
            CIRCUIT_PP, ul_tap=None, cathode_winding=None,
            hd_method=HD_METHOD_CHEBYSHEV))
        assert result.per_source[SOURCE_MEASUREMENTS].sweep_amp

    def test_without_a_known_headroom_it_goes_to_the_swing_of_the_panel(
        self, el84, monkeypatch,
    ) -> None:
        """On the model still, and no sweep of the stage without windings in
        its place: the panel numbers have the windings, a sweep next to
        them must not lack them unannounced."""
        model, points = el84
        monkeypatch.setattr(amp_summaries, "compute_headroom",
                            lambda *a, **k: None)
        monkeypatch.setattr(
            amp_engine, "sweep_pp_amplitude",
            lambda *a, **k: pytest.fail("the data sweep must not run"))
        result = _engine(model, points).analyze(_params(CIRCUIT_PP))
        source = result.per_source[SOURCE_MEASUREMENTS]
        assert source.sweep_amp[-1]["half_swing"] == pytest.approx(
            result.pp_dist["half_swing"])
        assert source.sweep_amp[-1]["thd"] == pytest.approx(result.pp_dist["thd"])
        assert not numbers_lack_windings(source)


class TestWorkingLineMarkersOfACoupledStage:
    """Markers and line the plot gets for a stage with windings."""

    @pytest.mark.parametrize("circuit", sorted(TRANSFORMER_CIRCUITS))
    def test_markers_carry_the_actual_electrode_voltages(
        self, el84, circuit: str,
    ) -> None:
        model, points = el84
        view = _engine(model, points).compute_working_line(_params(circuit))
        stage_model = wrap_model_for_stage(
            model, ENGINE_COUPLING, ub=ENGINE_UB, ug2_supply=ENGINE_UG2)
        assert len(view.intersections) >= 3
        for p in view.intersections:
            assert p[KEY_GRID_CATHODE] == pytest.approx(
                stage_model.grid_voltage(p["ua"], p["ug1"]), abs=0.05)
            assert p[KEY_SCREEN_CATHODE] == pytest.approx(
                stage_model.screen_voltage(p["ua"]), abs=0.05)

    def test_single_ended_markers_sit_at_the_measured_grid_levels(
        self, el84,
    ) -> None:
        model, points = el84
        view = _engine(model, points).compute_working_line(
            _params(CIRCUIT_SE_XFMR))
        measured = sorted({round(p["ug1"], 1) for p in points})
        on_level = [min(abs(p[KEY_GRID_CATHODE] - g) for g in measured)
                    for p in view.intersections]
        assert max(on_level) < 0.1

    def test_single_ended_line_is_what_the_anode_does(self, el84) -> None:
        """The load current runs along a straight line; the anode
        current, which the plot shows, leaves it by the screen share."""
        model, points = el84
        view = _engine(model, points).compute_working_line(
            _params(CIRCUIT_SE_XFMR))
        stage_model = wrap_model_for_stage(
            model, ENGINE_COUPLING, ub=ENGINE_UB, ug2_supply=ENGINE_UG2)
        line = view.polyline
        assert len(line) == amp_engine.STAGE_TRAJECTORY_POINTS
        ua = np.array([p[0] for p in line])
        ia = np.array([p[1] for p in line])
        assert np.all(np.diff(ua) < 0.0), "the anode falls as the drive rises"
        drives = [p["ug1"] for p in view.intersections]
        drives += [ENGINE_BIAS - ENGINE_SWING, ENGINE_BIAS + ENGINE_SWING]
        grid = np.linspace(min(drives), max(drives),
                           amp_engine.STAGE_TRAJECTORY_POINTS)
        # every vertex is a state of the stage: the model's anode current
        for k in (0, len(line) // 2, len(line) - 1):
            assert ia[k] == pytest.approx(
                stage_model.ia(float(ua[k]), float(grid[k])), abs=0.05)
        # and the load current there differs: the line is not the AC line
        load = np.array([stage_model.load_current(float(u), float(g))
                         for u, g in zip(ua, grid)])
        assert np.max(load - ia) > 0.3

    def test_plain_single_ended_line_stays_straight(self, el84) -> None:
        model, points = el84
        view = _engine(model, points).compute_working_line(_params(
            CIRCUIT_SE_XFMR, ul_tap=None, cathode_winding=None))
        assert len(view.polyline) == 2
        assert all(KEY_GRID_CATHODE not in p for p in view.intersections)

    @pytest.mark.parametrize("circuit", sorted(TRANSFORMER_CIRCUITS))
    def test_every_marker_sits_on_its_dashed_curve(
        self, el84, circuit: str,
    ) -> None:
        """Also above the last measured anode voltage, where a
        transformer stage spends half of its swing: each curve runs over
        the measured range and on to its own marker — no further, so a
        curve nobody follows does not stretch the plot."""
        model, points = el84
        view = _engine(model, points).compute_working_line(_params(circuit))
        measured_top = max(p["ua"] for p in points)
        curves = {level: (ua, ia) for level, ua, ia in view.model_family}
        assert len(curves) == len(view.intersections) >= 3
        beyond = 0
        for p in view.intersections:
            ua, ia = curves[round(p["ug1"], 2)]
            assert ua[0] == MODEL_UA_MIN_V
            assert ua[-1] == pytest.approx(max(measured_top, p["ua"]))
            if p["ua"] > measured_top:
                beyond += 1
                # the curve ends exactly in the marker
                assert ia[-1] == pytest.approx(p["ia"], abs=0.1)
                assert float(np.max(ia[ua > measured_top])) <= p["ia"] + 0.1
        if circuit == CIRCUIT_SE_XFMR:
            # the supply lies above the scan: the negative half of the
            # swing is beyond the measured range
            assert beyond >= 1
            tops = {round(float(ua[-1]), 1) for ua, _ia in curves.values()}
            assert len(tops) >= 2, "every curve has its own end"

    @pytest.mark.parametrize("circuit", sorted(TRANSFORMER_CIRCUITS))
    def test_view_names_the_load_of_the_tube_and_of_the_winding(
        self, el84, circuit: str,
    ) -> None:
        model, points = el84
        view = _engine(model, points).compute_working_line(_params(circuit))
        load = ENGINE_RAA if circuit == CIRCUIT_PP else ENGINE_RA
        assert view.windings["load_anode_kohm"] == load
        assert view.windings["load_tube_kohm"] == pytest.approx(
            load * (1.0 + ENGINE_CATHODE) ** 2)
        assert view.windings["beta"] == pytest.approx(ENGINE_COUPLING.beta)

    @pytest.mark.parametrize("circuit", sorted(CIRCUITS))
    def test_plain_view_has_no_windings(self, el84, circuit: str) -> None:
        model, points = el84
        view = _engine(model, points).compute_working_line(_params(
            circuit, cf_rk=1.0, cf_rl=4.0, ul_tap=None, cathode_winding=None))
        assert view.windings is None

    @pytest.mark.parametrize("circuit", sorted(TRANSFORMER_CIRCUITS))
    def test_live_view_solves_no_swing_ends(
        self, el84, monkeypatch, circuit: str,
    ) -> None:
        """The live line is recomputed on every tick of a spin box: it
        takes the part of the summary that needs no extra solve."""
        model, points = el84
        monkeypatch.setattr(
            amp_stage.Stage, "ends_of_swing",
            lambda *a, **k: pytest.fail("no swing solve for the live line"))
        view = _engine(model, points).compute_working_line(_params(circuit))
        assert view.windings is not None
        assert "drive_pos_v" not in view.windings


# ── a model search reaches the supply voltage ──

class TestModelSearchReachesTheSupply:
    """The rest point of a transformer stage sits at the supply whether
    or not the scan went that far."""

    def test_ceiling_is_the_measured_range_but_not_below_the_supply(
        self,
    ) -> None:
        points = [{"ua": 120.0}, {"ua": 300.0}, {"ua": 250.0}]
        assert model_ua_ceiling(points, 320.0) == 320.0
        assert model_ua_ceiling(points, 250.0) == 300.0
        assert model_ua_ceiling([], 100.0) == MODEL_UA_MAX_DEFAULT_V

    @pytest.mark.parametrize("method", (HD_METHOD_DFT, HD_METHOD_CHEBYSHEV,
                                        HD_METHOD_5POINT))
    def test_rest_point_above_the_last_measured_anode_voltage(
        self, el84, method: str,
    ) -> None:
        """Plain single-ended transformer stage, supply above the scan:
        the intersection family runs through the rest point the circuit
        has — a search that stops at the last measured voltage misses
        it and lands hundreds of volts away."""
        model, points = el84
        assert max(p["ua"] for p in points) < ENGINE_UB
        result = _engine(model, points).analyze(_params(
            CIRCUIT_SE_XFMR, hd_method=method, ul_tap=None,
            cathode_winding=None))
        rest = _find_model_dc_q_point(
            model, ENGINE_UB, ENGINE_RA_DC, ENGINE_BIAS, ENGINE_UG2)
        assert rest is not None and rest[0] > ENGINE_UB - 10.0
        assert result.working_line.swing_geometry["ua_0"] == pytest.approx(
            rest[0], abs=1.0)
        dist = _distortion(result)
        assert dist["ua_0"] == pytest.approx(rest[0], abs=0.01)
        if method == HD_METHOD_DFT:
            # the mean of the sampled wave is a figure of its own: this
            # swing is asymmetric, and the current it adds drops its share on
            # the resistance of the winding
            assert dist["ia_mean"] > dist["ia_0"] + 1.0
            assert dist["ua_mean"] == pytest.approx(
                ENGINE_UB - ENGINE_RA_DC * dist["ia_mean"], abs=0.05)

    @pytest.mark.parametrize("sweep", ("amplitude", "load"))
    def test_sweeps_search_up_to_the_supply(
        self, monkeypatch, sweep: str,
    ) -> None:
        calls: List[float] = []
        real = sweeps_module.model_ua_ceiling

        def spy(points, ub):
            calls.append(ub)
            return real(points, ub)

        monkeypatch.setattr(sweeps_module, "model_ua_ceiling", spy)
        model = _linear_model()
        load_line = _load_line(CIRCUIT_SE_XFMR)
        points = [{"ug1": g, "ua": 200.0, "ia": 1.0} for g in LEVELS]
        if sweep == "amplitude":
            sweeps_module.sweep_amplitude(
                points, load_line, BIAS, steps=3, model=model,
                model_ug2=UG2, hd_method=HD_METHOD_DFT)
        else:
            sweeps_module.sweep_ra(
                points, UB, ra_min=RA_ANODE, ra_max=RA_ANODE, ug1_bias=BIAS,
                half_swing=HALF_SWING, steps=1, model=model, model_ug2=UG2,
                transformer=True, ra_dc=RA_DC, hd_method=HD_METHOD_DFT,
                coupling=COUPLING)
        assert calls == [UB]
