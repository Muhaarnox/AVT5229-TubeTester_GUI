"""Windings of the output transformer applied to MEASURED curves.

Measured curves hold every electrode at a fixed voltage against the
cathode. They stay valid in a stage with windings while the screen does
not move against the cathode — a triode, or a screen winding equal and
opposite to the cathode winding. The windings then do two things: the
tube sees a larger load, and the drive that puts the grid at a measured
level is higher by the cathode voltage.

The pins here run on a linear triode, for which the stage has a closed
form (written below from the circuit equations, none of it computed with
the code under test) and on which linear interpolation of the "measured"
points is exact — so the data path has to hit the closed form to
rounding. A real triode is then checked against its own model.
"""

from __future__ import annotations

import ast
from typing import Dict, List, Optional, Set, Tuple

import pytest

import lm19.amp_stage as amp_stage
import lm19.optimizer as optimizer
import lm19.optimizer_point as optimizer_point
from lm19.amp_engine import (
    WARN_COUPLING_NEEDS_MODEL,
    WARN_UL_TAP_IGNORED_BY_METHOD,
    AmplifierEngine,
    AmpParams,
    numbers_lack_windings,
)
from lm19.amplifier import (
    KEY_GRID_CATHODE,
    KEY_LOAD_CURRENT,
    NO_COUPLING,
    StageCoupling,
    build_stage_load_line,
    composite_characteristic,
    compute_distortion,
    compute_distortion_chebyshev,
    compute_distortion_chebyshev_pp,
    compute_stage_params,
    find_intersections,
    pp_distortion,
    stage_composite,
    sweep_pp_amplitude,
    windings_need_model,
)
from lm19.amplifier.constants import (
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    HD_METHOD_5POINT,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_DFT,
    TAP_SWEEP_CUSTOM,
)
from lm19.amplifier.distortion import (
    KEY_TAIL_SHAPES_RESULT, KEY_TAIL_SHARE, KEY_TAIL_SPAN_V, data_rest_point,
)
from lm19.amplifier.pair_composite import composite_on_load
from lm19.constants import MODEL_TYPE_KOREN, SOURCE_MEASUREMENTS
from lm19.optimizer import (
    OPT_WARN_UL_SWEEP_SKIPPED,
    OPT_WARN_WINDINGS_NOT_APPLIED,
    OptimizerConstraints,
)
from lm19.tube_sim import quick_pentode, quick_triode
from tests import _source_cache

# ── the linear triode and its stage ──
# ia = S * ugk + uak / RI (mA), cut off at zero. Nothing here is round:
# two different resistances, a supply that is no multiple of the grid
# step, a bias between two measured levels once the cathode has moved.
S_MA_V = 2.2
RI_KOHM = 7.5
MU = S_MA_V * RI_KOHM
UB = 260.0
BIAS = -8.0
HALF_SWING = 6.0
GAMMA = 0.15
RA_ANODE = 10.0         # kOhm, anode winding (single-ended)
RAA_ANODE = 12.0        # kOhm, anode to anode
RA_DC = 0.4             # kOhm, DC resistance of the anode winding
COUPLING = StageCoupling(cathode_winding=GAMMA)
TURNS = 1.0 + GAMMA
BETA = GAMMA / TURNS
# The tube in its stage, d = ua - UB:  ia = A + G*ua + S*drive
G = 1.0 / RI_KOHM + S_MA_V * BETA
A = -S_MA_V * BETA * UB
RDC_TUBE = RA_DC * TURNS
RAC_TUBE = RA_ANODE * TURNS ** 2
RA_PER_TUBE = RAA_ANODE * TURNS ** 2 / 4.0
LEVELS = [float(g) for g in range(-20, 1)]
UA_GRID = [4.0 * k for k in range(151)]         # 0..600 V, UB on the grid
EXACT = 1e-9            # linear data, linear interpolation
# The pair rests between two measured levels, where the root of the current is
# read along a straight line: that of this straight tube bends, by hundredths
# of a milliampere where one of the two is all but cut off.
PAIR_EXACT = 0.02
PAIR_POWER_REL = 2e-3
MIN_CURRENT_MA = 0.5    # away from the cut-off kink of the data


def _measured_triode() -> List[Dict]:
    return [{"ug1": g, "ua": ua,
             "ia": max(S_MA_V * g + ua / RI_KOHM, 0.0)}
            for g in LEVELS for ua in UA_GRID]


def _ua_rest() -> float:
    # A + G*ua + S*BIAS = (UB - ua) / RDC_TUBE
    return ((UB / RDC_TUBE - A - S_MA_V * BIAS)
            / (G + 1.0 / RDC_TUBE))


def _ia_rest() -> float:
    return (UB - _ua_rest()) / RDC_TUBE


def _ua_at(drive: float, rac: float = RAC_TUBE) -> float:
    # A + G*ua + S*drive = ia_rest - (ua - ua_rest) / rac
    return _ua_rest() - S_MA_V * (drive - BIAS) / (G + 1.0 / rac)


def _ia_at(drive: float, rac: float = RAC_TUBE) -> float:
    return _ia_rest() - (_ua_at(drive, rac) - _ua_rest()) / rac


def _line(circuit: str, coupling: StageCoupling = COUPLING):
    load = RAA_ANODE if circuit == CIRCUIT_PP else RA_ANODE
    return build_stage_load_line(circuit, UB, load, ra_dc=RA_DC,
                                 coupling=coupling)


# The pair, both tubes solved together (class A). With v the voltage
# across half the primary, d the drive off the bias:
#   tube A:  S*(BIAS + d + BETA*(ua_rest - v - UB)) + (ua_rest - v)/RI
#   tube B:  S*(BIAS - d + BETA*(ua_rest + v - UB)) + (ua_rest + v)/RI
#   their difference feeds the load:  2*S*d - 2*(S*BETA + 1/RI)*v = v/R
# so a volt of drive gives 2*S / PAIR_LOOP milliamperes of composite
# current: the cathode winding and the tubes' own internal resistance
# both take their share.
PAIR_LOOP = (1.0 + 2.0 * S_MA_V * BETA * RA_PER_TUBE
             + 2.0 * RA_PER_TUBE / RI_KOHM)
# The grid moves by what is left of the drive after the cathode: the
# measured 1-V levels lie PAIR_SHEAR volts apart on the drive axis, so
# the pair is driven over more volts than the single-ended stage to
# have as many measured levels inside the swing (still class A).
PAIR_SHEAR = PAIR_LOOP / (1.0 + 2.0 * RA_PER_TUBE / RI_KOHM)
PAIR_HALF_SWING = 16.0


def _composite_at(drive: float) -> float:
    return 2.0 * S_MA_V * (drive - BIAS) / PAIR_LOOP


def _grid_rest() -> float:
    # the cathode winding carries the rest current too: the grid at
    # rest sits below the bias by its share of the DC drop
    return BIAS + BETA * (_ua_rest() - UB)


class TestWhenTheCurvesStayValid:

    def test_a_stage_without_windings_needs_nothing(self) -> None:
        assert not windings_need_model(NO_COUPLING, is_triode=False)
        assert not windings_need_model(None, is_triode=False)

    @pytest.mark.parametrize("coupling", [
        StageCoupling(cathode_winding=0.2),
        StageCoupling(screen_tap=0.43),
        StageCoupling(screen_tap=-0.3, cathode_winding=0.2),
    ])
    def test_a_triode_has_no_screen_to_move(
        self, coupling: StageCoupling,
    ) -> None:
        assert not windings_need_model(coupling, is_triode=True)

    @pytest.mark.parametrize("coupling", [
        StageCoupling(screen_tap=0.43),          # ultralinear
        StageCoupling(cathode_winding=0.1),      # screen on its supply
        StageCoupling(screen_tap=0.33, cathode_winding=0.1),
        StageCoupling(screen_tap=-0.33, cathode_winding=0.1),
    ])
    def test_a_moving_screen_needs_the_model(
        self, coupling: StageCoupling,
    ) -> None:
        assert coupling.kappa != 0.0
        assert windings_need_model(coupling, is_triode=False)

    def test_a_screen_winding_that_follows_the_cathode_holds_it_still(
        self,
    ) -> None:
        """Equal and opposite to the cathode winding: unity coupling."""
        for gamma in (0.1, 0.25, 1.0):
            still = StageCoupling(screen_tap=-gamma, cathode_winding=gamma)
            assert not windings_need_model(still, is_triode=False)

    def test_nearly_still_counts_as_still_and_no_more(self) -> None:
        within = StageCoupling(screen_tap=-0.0995, cathode_winding=0.1)
        beyond = StageCoupling(screen_tap=-0.09, cathode_winding=0.1)
        assert 0.0 < abs(within.kappa) < 1e-3 < abs(beyond.kappa)
        assert not windings_need_model(within, is_triode=False)
        assert windings_need_model(beyond, is_triode=False)


class TestTheLineCarriesTheFeedback:

    @pytest.mark.parametrize("circuit", (CIRCUIT_SE_XFMR, CIRCUIT_PP))
    def test_transformer_lines(self, circuit: str) -> None:
        assert _line(circuit).feedback == pytest.approx(BETA)
        assert _line(circuit, NO_COUPLING).feedback == 0.0
        assert _line(circuit, StageCoupling(screen_tap=0.4)).feedback == 0.0


class TestSingleEndedStageOnMeasuredCurves:

    def test_rest_point(self) -> None:
        rest = data_rest_point(_measured_triode(), _line(CIRCUIT_SE_XFMR),
                               BIAS)
        assert rest is not None
        assert rest[0] == pytest.approx(_ua_rest(), rel=EXACT)
        assert rest[1] == pytest.approx(_ia_rest(), rel=EXACT)

    def test_rest_point_is_not_that_of_the_nearest_curve(self) -> None:
        """The grid at rest sits below the bias by the DC voltage of the
        cathode winding: reading the rest point off the curve of the
        bias level is another point."""
        line = _line(CIRCUIT_SE_XFMR)
        nearest = data_rest_point(_measured_triode(), _line(CIRCUIT_SE_XFMR, NO_COUPLING), BIAS)
        assert nearest is not None
        assert nearest[1] - _ia_rest() > 0.3
        grid_at_rest = BIAS + BETA * (_ua_rest() - UB)
        assert BIAS - grid_at_rest > 0.2
        assert round(grid_at_rest) != grid_at_rest      # between two levels

    def test_a_winding_without_resistance_does_not_shift_the_grid(
        self,
    ) -> None:
        """No DC voltage on the cathode winding: the grid at rest is at
        the bias, the rest point is that of the bias curve at the
        supply voltage."""
        points = _measured_triode()
        line = build_stage_load_line(
            CIRCUIT_SE_XFMR, UB, RA_ANODE, ra_dc=0.0, coupling=COUPLING)
        assert line.feedback == pytest.approx(BETA)
        rest = data_rest_point(points, line, BIAS)
        assert rest is not None
        assert rest[0] == pytest.approx(UB, rel=EXACT)
        assert rest[1] == pytest.approx(
            S_MA_V * BIAS + UB / RI_KOHM, rel=EXACT)

    def test_without_feedback_it_is_where_the_curve_of_the_bias_meets_the_winding(self) -> None:
        line = _line(CIRCUIT_SE_XFMR, NO_COUPLING)
        ua, ia = data_rest_point(_measured_triode(), line, BIAS)
        assert ia == pytest.approx(S_MA_V * BIAS + ua / RI_KOHM, rel=EXACT)
        assert ia == pytest.approx((UB - ua) / line.ra_dc, rel=EXACT)

    def test_points_sit_on_the_measured_curves_at_their_drive(self) -> None:
        found = find_intersections(
            _measured_triode(), _line(CIRCUIT_SE_XFMR), ug1_bias=BIAS)
        live = [p for p in found if p["ia"] > MIN_CURRENT_MA]
        assert len(live) >= 8
        levels = {p[KEY_GRID_CATHODE] for p in live}
        assert levels <= set(LEVELS) and len(levels) == len(live)
        for p in live:
            # the drive of a measured level lies higher by the cathode
            assert p["ug1"] == pytest.approx(
                p[KEY_GRID_CATHODE] - BETA * (p["ua"] - UB), rel=EXACT)
            assert p["ua"] == pytest.approx(_ua_at(p["ug1"]), rel=EXACT)
            assert p["ia"] == pytest.approx(_ia_at(p["ug1"]), rel=EXACT)
            # no screen in the load: the signal is the anode current
            assert KEY_LOAD_CURRENT not in p
        drives = [p["ug1"] for p in live]
        assert drives == sorted(drives)
        # the drive runs further than the grid does
        span_drive = drives[-1] - drives[0]
        span_grid = max(levels) - min(levels)
        assert span_drive > 2.0 * span_grid

    def test_a_line_without_feedback_leaves_the_points_alone(self) -> None:
        for circuit, line in (
                (CIRCUIT_SE_XFMR, _line(CIRCUIT_SE_XFMR, NO_COUPLING)),
                (CIRCUIT_SE, build_stage_load_line(CIRCUIT_SE, UB, RA_ANODE))):
            found = find_intersections(_measured_triode(), line,
                                       ug1_bias=BIAS)
            assert found, circuit
            assert all(KEY_GRID_CATHODE not in p for p in found), circuit
            assert {p["ug1"] for p in found} <= set(LEVELS), circuit

    @pytest.mark.parametrize("solver", (
        compute_distortion, compute_distortion_chebyshev))
    def test_power_and_distortion(self, solver) -> None:
        found = find_intersections(
            _measured_triode(), _line(CIRCUIT_SE_XFMR), ug1_bias=BIAS)
        dist = solver(found, ug1_bias=BIAS, half_swing=HALF_SWING, ub=UB)
        assert dist is not None
        swing = _ia_at(BIAS + HALF_SWING) - _ia_at(BIAS - HALF_SWING)
        assert dist["pout_mw"] == pytest.approx(
            swing ** 2 * RAC_TUBE / 8.0, rel=1e-6)
        assert dist["thd"] < 1e-6
        assert dist["ia_0"] == pytest.approx(_ia_rest(), rel=1e-6)
        # a load line of the anode winding alone gives another power
        assert swing ** 2 * RAC_TUBE / 8.0 != pytest.approx(
            swing ** 2 * RA_ANODE / 8.0, rel=0.2)

    def test_the_precomputed_curves_path_refers_to_the_drive_too(
        self,
    ) -> None:
        """The optimizer hands in curves put together once: same points."""
        from lm19.amplifier.distortion import CurvesOfATube
        line = _line(CIRCUIT_SE_XFMR)
        fast = find_intersections(CurvesOfATube(_measured_triode()), line)
        assert fast and all(KEY_GRID_CATHODE in p for p in fast)
        for p in fast:
            assert p["ug1"] == pytest.approx(
                p[KEY_GRID_CATHODE] - BETA * (p["ua"] - UB), rel=EXACT)


class TestStageParametersFromTheTubeAlone:
    """Measured curves and SRK give the parameters of the TUBE; the
    stage has its local feedback on top."""

    @staticmethod
    def _closed_form() -> Dict[str, float]:
        ra_stage = RI_KOHM / (1.0 + BETA * MU)        # = 1 / G
        return {
            "gm": S_MA_V * TURNS,
            "ra": ra_stage / TURNS ** 2,
            # anode-winding swing per volt of drive
            "gain": S_MA_V / (G + 1.0 / RAC_TUBE) / TURNS,
        }

    def _parameters(self, **source: object) -> Dict:
        points = _measured_triode()
        line = _line(CIRCUIT_SE_XFMR)
        found = find_intersections(points, line, ug1_bias=BIAS)
        got = compute_stage_params(
            found, line, ug1_bias=BIAS, coupling=COUPLING, **source)
        assert got is not None
        return got

    def test_closed_form_is_consistent(self) -> None:
        want = self._closed_form()
        assert 1.0 / G == pytest.approx(RI_KOHM / (1.0 + BETA * MU))
        mu = want["gm"] * want["ra"]
        assert want["gain"] == pytest.approx(
            mu * RA_ANODE / (want["ra"] + RA_ANODE))

    def test_from_the_measured_curves(self) -> None:
        got = self._parameters(points=_measured_triode())
        want = self._closed_form()
        assert got["method"] != "model"
        assert got["gm"] == pytest.approx(want["gm"], rel=0.01)
        assert got["ra"] == pytest.approx(want["ra"], rel=0.01)
        assert got["gain"] == pytest.approx(want["gain"], rel=0.01)

    def test_from_srk(self) -> None:
        got = self._parameters(
            srk={"s": S_MA_V, "r": RI_KOHM, "k": MU})
        want = self._closed_form()
        assert got["gm"] == pytest.approx(want["gm"], rel=1e-9)
        assert got["ra"] == pytest.approx(want["ra"], rel=1e-9)
        assert got["gain"] == pytest.approx(want["gain"], rel=1e-9)

    def test_the_feedback_matters(self) -> None:
        """Turns alone would leave the internal resistance several
        times too high."""
        want = self._closed_form()
        assert RI_KOHM / TURNS ** 2 > 2.0 * want["ra"]


class TestSlopeIsReadAtTheGridVoltageOfTheRestPoint:
    """A cathode winding with DC resistance holds the grid at rest
    below the bias; the slope of a real tube depends on where it is
    read. A square-law tube makes the difference large and exact:
    its slope is proportional to the distance from cut-off."""

    K_MA_V2 = 0.12
    MU_SQ = 20.0
    BIAS_SQ = -5.0
    WINDING = StageCoupling(cathode_winding=1.0)      # half fed back
    RA_DC_SQ = 1.5                                    # kOhm, anode winding
    STEP_V = 0.5
    # the lattice of measured levels limits how closely a fitted slope
    # can follow the rest point: half a step of what the slope spans
    LATTICE_REL = 0.08

    def _points(self) -> List[Dict]:
        levels = [-14.0 + self.STEP_V * k for k in range(29)]     # ..0 V
        return [{"ug1": g, "ua": ua,
                 "ia": self.K_MA_V2 * max(g + ua / self.MU_SQ, 0.0) ** 2}
                for g in levels for ua in UA_GRID]

    def _rest(self) -> Tuple[float, float]:
        """(ua, grid-to-cathode volts) at rest, by bisection of the
        circuit equation — independent of the code under test."""
        beta = self.WINDING.beta
        rdc = self.RA_DC_SQ * self.WINDING.total_turns

        def unbalance(ua: float) -> float:
            grid = self.BIAS_SQ + beta * (ua - UB)
            ia = self.K_MA_V2 * max(grid + ua / self.MU_SQ, 0.0) ** 2
            return ia - (UB - ua) / rdc

        lo, hi = 0.0, UB
        assert unbalance(lo) < 0.0 < unbalance(hi)
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if unbalance(mid) > 0.0:
                hi = mid
            else:
                lo = mid
        ua = 0.5 * (lo + hi)
        return ua, self.BIAS_SQ + beta * (ua - UB)

    def test_slope_and_internal_resistance(self) -> None:
        points = self._points()
        line = build_stage_load_line(
            CIRCUIT_SE_XFMR, UB, RA_ANODE, ra_dc=self.RA_DC_SQ,
            coupling=self.WINDING)
        ua_rest, grid_rest = self._rest()
        # the grid at rest is several measured levels below the bias
        assert self.BIAS_SQ - grid_rest > 5 * self.STEP_V
        found = find_intersections(points, line, ug1_bias=self.BIAS_SQ)
        got = compute_stage_params(
            found, line, ug1_bias=self.BIAS_SQ, coupling=self.WINDING,
            points=points)
        assert got is not None and got["method"] != "model"

        turns, beta = self.WINDING.total_turns, self.WINDING.beta
        slope = 2.0 * self.K_MA_V2 * (grid_rest + ua_rest / self.MU_SQ)
        ri = self.MU_SQ / slope
        assert got["gm"] == pytest.approx(
            slope * turns, rel=self.LATTICE_REL)
        assert got["ra"] == pytest.approx(
            ri / (1.0 + beta * self.MU_SQ) / turns ** 2,
            rel=self.LATTICE_REL)
        # read at the bias level instead, the slope is far off
        at_bias = 2.0 * self.K_MA_V2 * (
            self.BIAS_SQ + ua_rest / self.MU_SQ)
        assert at_bias > 1.5 * slope


class TestPairOnMeasuredCurves:

    def test_composite_is_sheared_along_the_drive(self) -> None:
        composite = stage_composite(
            _measured_triode(), None, _line(CIRCUIT_PP), ug1_bias=BIAS)
        # class A, both tubes inside their measured levels: neither cut off,
        # and the second tube's level — the mirror of the first one's
        # about the level they rest at — inside what was measured
        live = [p for p in composite
                if p["ia_a"] > MIN_CURRENT_MA and p["ia_b"] > MIN_CURRENT_MA
                and LEVELS[0] <= 2.0 * _grid_rest() - p[KEY_GRID_CATHODE]
                <= LEVELS[-1]]
        assert len(live) >= 8
        for p in live:
            level = p[KEY_GRID_CATHODE]
            # one of the two stands on a measured level
            assert min(abs(measured - grid) for measured in LEVELS
                       for grid in (level, 2.0 * _grid_rest() - level)) < PAIR_EXACT
            assert p["ug1"] - BIAS == pytest.approx(
                (level - _grid_rest()) * PAIR_SHEAR, abs=PAIR_EXACT)
            assert p["ia_composite"] == pytest.approx(
                _composite_at(p["ug1"]), abs=PAIR_EXACT)
            # each tube is read where its anode is
            half_primary = RA_PER_TUBE * p["ia_composite"]
            assert p["ua_a"] == pytest.approx(
                _ua_rest() - half_primary, abs=PAIR_EXACT)
            assert p["ia_a"] == pytest.approx(
                S_MA_V * level + p["ua_a"] / RI_KOHM, abs=5.0 * PAIR_EXACT)
        assert PAIR_SHEAR > 2.0
        # read at the supply voltage the pair came out with this much
        # more current per volt of grid
        assert PAIR_LOOP / (PAIR_LOOP - 2.0 * RA_PER_TUBE / RI_KOHM) > 1.3

    def test_each_tube_follows_its_line_at_the_drive(self) -> None:
        """The points of ONE tube of the pair (what the plot marks): in
        class A it works into half the anode-to-anode load, and its
        cathode moves like that of a single-ended stage."""
        found = find_intersections(
            _measured_triode(), _line(CIRCUIT_PP), ug1_bias=BIAS)
        half_load = 2.0 * RA_PER_TUBE
        # below twice the rest current the partner still conducts
        class_a = [p for p in found
                   if MIN_CURRENT_MA < p["ia"] < 1.8 * _ia_rest()]
        assert len(class_a) >= 6
        for p in class_a:
            assert p[KEY_GRID_CATHODE] in LEVELS
            assert p["ug1"] == pytest.approx(
                p[KEY_GRID_CATHODE] - BETA * (p["ua"] - UB), rel=EXACT)
            assert p["ua"] == pytest.approx(
                _ua_at(p["ug1"], half_load), rel=EXACT)
            assert p["ia"] == pytest.approx(
                _ia_at(p["ug1"], half_load), rel=EXACT)
        # the same rest point as the single-ended stage: same DC path
        rest = data_rest_point(_measured_triode(), _line(CIRCUIT_PP), BIAS)
        assert rest == pytest.approx((_ua_rest(), _ia_rest()), rel=EXACT)

    def test_a_missing_result_is_explained_on_the_drive_axis(self) -> None:
        """The reason a result is missing is looked up on the same
        axis the result would have been computed on: a swing that holds
        five measured levels of a plain pair holds one of this one."""
        from lm19.amplifier import diagnose_pp_distortion
        from lm19.amplifier.constants import DIST_ERR_SPARSE_DATA
        points = _measured_triode()
        small = 2.0
        assert small < PAIR_SHEAR < 2.0 * small
        assert diagnose_pp_distortion(
            points, _line(CIRCUIT_PP, NO_COUPLING), BIAS,
            half_swing=small) != DIST_ERR_SPARSE_DATA
        assert diagnose_pp_distortion(
            points, _line(CIRCUIT_PP), BIAS,
            half_swing=small) == DIST_ERR_SPARSE_DATA

    def test_measured_composite_keeps_the_grid_levels(self) -> None:
        line = _line(CIRCUIT_PP)
        as_measured = stage_composite(
            _measured_triode(), None, line, ug1_bias=BIAS, as_measured=True)
        plain = composite_characteristic(
            _measured_triode(), None, ug1_bias=BIAS, ua_ref=UB)
        assert as_measured == plain
        assert all(KEY_GRID_CATHODE not in p for p in as_measured)
        assert [p["ug1"] for p in as_measured] == LEVELS
        # currents at the supply voltage: 2*S per volt of grid
        for p in as_measured:
            if p["ia_a"] > MIN_CURRENT_MA and p["ia_b"] > MIN_CURRENT_MA:
                assert p["ia_composite"] == pytest.approx(
                    2.0 * S_MA_V * (p["ug1"] - BIAS), abs=1e-9)

    @pytest.mark.parametrize("solver", (
        pp_distortion, compute_distortion_chebyshev_pp))
    def test_power_and_distortion(self, solver) -> None:
        dist = solver(_measured_triode(), _line(CIRCUIT_PP), BIAS,
                      half_swing=PAIR_HALF_SWING)
        assert dist is not None
        assert dist["half_swing"] == PAIR_HALF_SWING
        # class A over the whole swing: the closed form below holds
        iq = _ia_rest()
        swing = (_composite_at(BIAS + PAIR_HALF_SWING)
                 - _composite_at(BIAS - PAIR_HALF_SWING))
        # ... the idle tube still conducts at the peak (its anode is up
        # by the swing of half the primary), on levels that were measured
        grid_peak = PAIR_HALF_SWING / PAIR_SHEAR
        half_primary = RA_PER_TUBE * swing / 2.0
        assert (S_MA_V * (_grid_rest() - grid_peak)
                + (_ua_rest() + half_primary) / RI_KOHM) > 2.0
        assert LEVELS[0] < _grid_rest() - grid_peak
        assert _grid_rest() + grid_peak < LEVELS[-1]
        assert dist["pout_mw"] == pytest.approx(
            swing ** 2 * RA_PER_TUBE / 8.0, rel=PAIR_POWER_REL)
        assert dist["thd"] < 0.05
        assert dist["iq_per_tube"] == pytest.approx(iq, rel=PAIR_POWER_REL)
        # the rest current is that of the stage: below the tube's at
        # the supply voltage by what the windings drop
        assert iq < S_MA_V * BIAS + UB / RI_KOHM - 0.5

    def test_few_measured_levels_inside_a_small_swing(self) -> None:
        """The same swing that holds seven levels of a plain pair holds
        three of this one. The polynomial method takes the level beyond
        each edge of the swing into its fit, and both methods read the
        ends of the swing between levels — on the closed form."""
        points = _measured_triode()
        small = 3.0
        assert PAIR_SHEAR < small < 2.0 * PAIR_SHEAR

        def inside(coupling: StageCoupling) -> int:
            composite = stage_composite(
                points, None, _line(CIRCUIT_PP, coupling), ug1_bias=BIAS)
            return sum(abs(p["ug1"] - BIAS) <= small for p in composite)

        assert inside(NO_COUPLING) == 7
        assert inside(COUPLING) == 3
        for solver in (compute_distortion_chebyshev_pp, pp_distortion):
            dist = solver(points, _line(CIRCUIT_PP), BIAS, half_swing=small)
            assert dist is not None, solver.__name__
            assert dist["half_swing"] == small
            assert dist["i_max"] == pytest.approx(
                _composite_at(BIAS + small), rel=PAIR_EXACT)
            assert dist["i_min"] == pytest.approx(
                _composite_at(BIAS - small), rel=PAIR_EXACT)

    @pytest.mark.parametrize("lowest_level, carries", ((LEVELS[0], False), (-14.0, True)))
    @pytest.mark.parametrize("solver", (
        pp_distortion, compute_distortion_chebyshev_pp))
    def test_a_pair_driven_to_its_highest_level_says_what_lies_below_the_lowest(
        self, solver, lowest_level: float, carries: bool,
    ) -> None:
        """The tube that conducts comes to its highest level, on the drive
        axis; the other goes as far down. Measured to -14 V alone, it still
        carries current there, and what it carries below was not measured."""
        points = [p for p in _measured_triode() if p["ug1"] >= lowest_level]
        line = _line(CIRCUIT_PP)
        dist = solver(points, line, BIAS)
        top = stage_composite(points, None, line, ug1_bias=BIAS)[-1]
        assert top[KEY_GRID_CATHODE] == pytest.approx(LEVELS[-1])
        assert dist["half_swing"] == pytest.approx(top["ug1"] - BIAS)
        assert (dist[KEY_TAIL_SPAN_V] > 0.5, dist[KEY_TAIL_SHARE] > 0.0) == (carries, carries)
        assert dist[KEY_TAIL_SHAPES_RESULT] is carries

    def test_the_drive_range_is_the_grid_range_stretched(self) -> None:
        """Without a swing of its own the pair is driven as far as the
        tube was measured — further on the drive axis."""
        plain = pp_distortion(_measured_triode(),
                              _line(CIRCUIT_PP, NO_COUPLING), BIAS)
        wound = pp_distortion(_measured_triode(), _line(CIRCUIT_PP), BIAS)
        assert plain is not None and wound is not None
        assert plain["half_swing"] == pytest.approx(
            min(BIAS - LEVELS[0], LEVELS[-1] - BIAS))
        # beyond class A the composite bends, so the stretch is no
        # longer the class-A one — but it is a stretch
        assert wound["half_swing"] > 1.5 * plain["half_swing"]

    def test_amplitude_sweep_runs_on_the_stage(self) -> None:
        rows = sweep_pp_amplitude(
            _measured_triode(), _line(CIRCUIT_PP), BIAS, steps=6)
        wound = pp_distortion(_measured_triode(), _line(CIRCUIT_PP), BIAS)
        assert rows and rows[-1]["half_swing"] == pytest.approx(
            wound["half_swing"])
        small = [r for r in rows if r["half_swing"] <= PAIR_HALF_SWING]
        assert len(small) >= 2
        for row in small:
            swing = (_composite_at(BIAS + row["half_swing"])
                     - _composite_at(BIAS - row["half_swing"]))
            assert row["pout_mw"] == pytest.approx(
                swing ** 2 * RA_PER_TUBE / 8.0, rel=PAIR_POWER_REL)


# ── a real triode: measured curves against its own model ──

TRIODE = "12AU7"
REAL_UB = 250.0
REAL_BIAS = -8.0
REAL_RA = 20.0
REAL_RAA = 40.0
REAL_RA_DC = 0.3
REAL_GAMMA = 0.15
NO_PA_LIMIT_W = 1000.0


@pytest.fixture(scope="module")
def triode() -> Tuple[object, List[Dict]]:
    return quick_triode(TRIODE)


def _engine(points: List[Dict], model: Optional[object] = None,
            is_triode: bool = True) -> AmplifierEngine:
    engine = AmplifierEngine()
    engine.set_data(points, series_labels={}, srk=None, is_triode=is_triode,
                    series_models={0: model} if model is not None else None)
    return engine


def _real(circuit: str, **overrides: object) -> AmpParams:
    fields: Dict[str, object] = dict(
        circuit=circuit, ub=REAL_UB, ug1_bias=REAL_BIAS,
        ra=REAL_RA, ra_dc=REAL_RA_DC, pp_raa=REAL_RAA, pp_ra_dc=REAL_RA_DC,
        half_swing=14.0, hd_method=HD_METHOD_CHEBYSHEV, series_id=0,
        sources=[SOURCE_MEASUREMENTS], pa_max=NO_PA_LIMIT_W,
        cathode_winding=REAL_GAMMA,
    )
    fields.update(overrides)
    return AmpParams(**fields)


def _codes(result: object) -> Set[str]:
    return {w["code"] for sr in result.per_source.values()
            for w in sr.warnings}


class TestEngineOnMeasuredTriodeCurves:

    def test_single_ended_agrees_with_the_model(self, triode) -> None:
        """Same tube, same stage: once from the measured points, once
        from the model those points were generated with."""
        model, points = triode
        by_data = _engine(points).analyze(_real(CIRCUIT_SE_XFMR))
        source = by_data.per_source[SOURCE_MEASUREMENTS]
        assert source.dist is not None
        # the scan ends below what the stage swings to: the usable
        # drive is shorter than asked, and the result says how much
        swing = source.dist["half_swing"]
        assert 5.0 < swing < 14.0
        by_model = _engine(points, model).analyze(_real(
            CIRCUIT_SE_XFMR, half_swing=swing, hd_method=HD_METHOD_DFT,
            sources=[MODEL_TYPE_KOREN]))
        reference = by_model.per_source[MODEL_TYPE_KOREN]
        assert reference.dist is not None
        assert source.dist["pout_mw"] == pytest.approx(
            reference.dist["pout_mw"], rel=0.05)
        assert source.dist["thd"] == pytest.approx(
            reference.dist["thd"], rel=0.25)
        assert source.stage["gain"] == pytest.approx(
            reference.stage["gain"], rel=0.03)
        # the slope read off the curves is a fit over the measured
        # levels around the rest point, the model's is local: the
        # internal resistance agrees to the step of the scan, while a
        # missing feedback term would be off four times
        assert source.stage["ra"] == pytest.approx(
            reference.stage["ra"], rel=0.10)
        for key in ("cathode_neg_v", "cathode_pos_v",
                    "ugk_neg_v", "ugk_pos_v", "load_tube_kohm", "beta"):
            assert source.windings[key] == pytest.approx(
                reference.windings[key], rel=0.05, abs=0.15), key
        assert 0.0 < source.dist["thd"] < 70.0

    def test_the_windings_are_applied_and_nothing_is_missing(
        self, triode,
    ) -> None:
        _model, points = triode
        result = _engine(points).analyze(_real(CIRCUIT_SE_XFMR))
        source = result.per_source[SOURCE_MEASUREMENTS]
        turns = 1.0 + REAL_GAMMA
        assert result.load_line.ra_ac == pytest.approx(REAL_RA * turns ** 2)
        assert result.load_line.feedback == pytest.approx(
            REAL_GAMMA / turns)
        assert _codes(result).isdisjoint(
            {WARN_COUPLING_NEEDS_MODEL, WARN_UL_TAP_IGNORED_BY_METHOD})
        assert not numbers_lack_windings(source)
        assert source.windings["kappa"] == 0.0
        assert "ug2k_min_v" not in source.windings
        markers = result.working_line.intersections
        assert markers and all(KEY_GRID_CATHODE in p for p in markers)
        assert result.working_line.windings["load_tube_kohm"] == (
            pytest.approx(REAL_RA * turns ** 2))

    def test_rest_marker_is_read_with_the_feedback(
        self, triode, monkeypatch,
    ) -> None:
        """Single-ended: the measured curves are read on the line that
        carries the feedback of the cathode winding."""
        _model, points = triode
        seen: List[Tuple[float, float]] = []
        marker = (231.5, 7.25)

        def spy(pts, line, bias, **kwargs):
            seen.append((line.feedback, bias))
            return marker

        monkeypatch.setattr(amp_stage, "data_rest_point", spy)
        view = _engine(points).compute_working_line(
            _real(CIRCUIT_SE_XFMR, half_swing=None))
        assert seen == [(pytest.approx(REAL_GAMMA / (1.0 + REAL_GAMMA)),
                         REAL_BIAS)]
        assert (view.q_ua, view.q_ia) == marker

    def test_rest_marker_of_a_pair_is_that_of_its_solve(self, triode) -> None:
        """A pair is drawn by its joint solve on the measured curves:
        the marker stands where that solve rests the tube — with the
        feedback of the cathode winding in it."""
        _model, points = triode
        view = _engine(points).compute_working_line(
            _real(CIRCUIT_PP, half_swing=None))
        line = view.load_line
        assert line.feedback == pytest.approx(
            REAL_GAMMA / (1.0 + REAL_GAMMA))
        rest = composite_on_load(
            points, None, line, ug1_bias=REAL_BIAS).rest_point
        assert (view.q_ua, view.q_ia) == (rest["ua"], rest["ia"])
        # the winding puts its share of the DC drop on the grid
        plain = composite_on_load(
            points, None,
            build_stage_load_line(CIRCUIT_PP, REAL_UB, REAL_RAA,
                                  ra_dc=REAL_RA_DC),
            ug1_bias=REAL_BIAS)
        assert abs(plain.rest_point["ia"] - view.q_ia) > 0.05

    def test_a_tap_alone_leaves_a_triode_stage_plain(self, triode) -> None:
        """No screen, no cathode winding: nothing to summarise, with a
        model or without."""
        model, points = triode
        for engine in (_engine(points), _engine(points, model)):
            result = engine.analyze(_real(
                CIRCUIT_SE_XFMR, cathode_winding=None, ul_tap=0.43))
            source = result.per_source[SOURCE_MEASUREMENTS]
            assert source.dist is not None
            assert source.windings is None
            assert result.working_line.windings is None

    def test_the_winding_changes_the_numbers(self, triode) -> None:
        _model, points = triode
        wound = _engine(points).analyze(_real(CIRCUIT_SE_XFMR))
        plain = _engine(points).analyze(_real(
            CIRCUIT_SE_XFMR, cathode_winding=None))
        gain_wound = wound.per_source[SOURCE_MEASUREMENTS].stage["gain"]
        gain_plain = plain.per_source[SOURCE_MEASUREMENTS].stage["gain"]
        assert gain_wound < 0.5 * gain_plain

    def test_a_screen_tap_means_nothing_to_a_triode(self, triode) -> None:
        _model, points = triode
        tapped = _engine(points).analyze(_real(
            CIRCUIT_SE_XFMR, cathode_winding=None, ul_tap=0.43))
        plain = _engine(points).analyze(_real(
            CIRCUIT_SE_XFMR, cathode_winding=None))
        got = tapped.per_source[SOURCE_MEASUREMENTS].dist
        want = plain.per_source[SOURCE_MEASUREMENTS].dist
        assert got["thd"] == want["thd"] and got["pout_mw"] == want["pout_mw"]
        assert WARN_COUPLING_NEEDS_MODEL not in _codes(tapped)

    @pytest.mark.parametrize("method", (
        HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV))
    def test_pair_methods_on_data_see_the_winding(
        self, triode, method: str,
    ) -> None:
        _model, points = triode
        engine = _engine(points)
        wound = engine.analyze(_real(
            CIRCUIT_PP, hd_method=method, half_swing=None))
        plain = engine.analyze(_real(
            CIRCUIT_PP, hd_method=method, half_swing=None,
            cathode_winding=None))
        assert wound.pp_dist is not None and plain.pp_dist is not None
        assert _codes(wound).isdisjoint(
            {WARN_COUPLING_NEEDS_MODEL, WARN_UL_TAP_IGNORED_BY_METHOD})
        turns = 1.0 + REAL_GAMMA
        assert wound.load_line.ra_aa == pytest.approx(REAL_RAA * turns ** 2)
        # driven over the same measured grid range: more drive
        assert wound.pp_dist["half_swing"] > 1.5 * plain.pp_dist["half_swing"]
        composite = wound.working_line.pp_composite
        assert composite and all(KEY_GRID_CATHODE in p for p in composite)
        sweep = wound.per_source[SOURCE_MEASUREMENTS].sweep_amp
        assert sweep and sweep[-1]["half_swing"] == pytest.approx(
            wound.pp_dist["half_swing"])

    def test_a_mismatched_pair_gets_no_windings(self, triode) -> None:
        _model, points = triode
        second = [dict(p, series_id=5, ia=0.9 * p["ia"]) for p in points]
        engine = AmplifierEngine()
        engine.set_data(points + second, series_labels={}, srk=None,
                        is_triode=True)
        result = engine.analyze(_real(
            CIRCUIT_PP, pp_matched=False, pp_tube_b_sid=5, half_swing=None))
        assert WARN_COUPLING_NEEDS_MODEL in _codes(result)
        assert result.load_line.ra_aa == REAL_RAA
        assert result.load_line.feedback == 0.0


class TestEngineOnMeasuredPentodeCurves:
    """A pentode's curves stay valid only while its screen stands
    still against the cathode."""

    @pytest.fixture(scope="class")
    def el84(self) -> Tuple[object, List[Dict]]:
        return quick_pentode("EL84")

    @staticmethod
    def _params(**windings: object) -> AmpParams:
        return AmpParams(
            circuit=CIRCUIT_SE_XFMR, ub=250.0, ug1_bias=-7.0, ra=5.2,
            ra_dc=0.1, ug2_filter=250.0, hd_method=HD_METHOD_CHEBYSHEV,
            series_id=0, sources=[SOURCE_MEASUREMENTS],
            pa_max=NO_PA_LIMIT_W, **windings)

    def test_screen_held_still_by_its_own_winding(self, el84) -> None:
        _model, points = el84
        result = _engine(points, is_triode=False).analyze(
            self._params(ul_tap=-0.1, cathode_winding=0.1))
        assert WARN_COUPLING_NEEDS_MODEL not in _codes(result)
        assert result.load_line.ra_ac == pytest.approx(5.2 * 1.1 ** 2)
        assert result.load_line.feedback == pytest.approx(0.1 / 1.1)
        source = result.per_source[SOURCE_MEASUREMENTS]
        assert source.windings is not None
        assert source.windings["kappa"] == 0.0

    def test_the_plotted_composite_stays_as_measured_under_a_model(
        self, el84,
    ) -> None:
        """A model carries these windings, the curves cannot: the
        composite drawn from the curves is the measured one, whatever
        the windings."""
        model, points = el84
        engine = _engine(points, model, is_triode=False)

        def composite(**windings: object) -> List[Dict]:
            result = engine.analyze(AmpParams(
                circuit=CIRCUIT_PP, ub=300.0, ug1_bias=-10.0, pp_raa=8.0,
                pp_ra_dc=0.1, ug2_filter=250.0, hd_method=HD_METHOD_DFT,
                series_id=0, sources=[SOURCE_MEASUREMENTS],
                pa_max=NO_PA_LIMIT_W, **windings))
            assert result.pp_dist is not None
            return result.working_line.pp_composite

        plain = composite()
        wound = composite(cathode_winding=0.1)
        as_measured = composite_characteristic(
            points, None, ug1_bias=-10.0, ug2_filter=250.0, ua_ref=300.0)
        assert as_measured and wound == as_measured
        assert all(KEY_GRID_CATHODE not in p for p in wound)
        # without windings the curves DO give the pair: both tubes
        # solved together, each at its own anode voltage
        assert plain != as_measured and all("ua_a" in p for p in plain)

    @pytest.mark.parametrize("windings", [
        {"cathode_winding": 0.1},
        {"ul_tap": 0.43},
        {"ul_tap": 0.43, "cathode_winding": 0.1},
    ])
    def test_a_moving_screen_drops_the_windings(
        self, el84, windings: Dict[str, float],
    ) -> None:
        _model, points = el84
        result = _engine(points, is_triode=False).analyze(
            self._params(**windings))
        assert WARN_COUPLING_NEEDS_MODEL in _codes(result)
        assert result.load_line.ra_ac == 5.2
        assert result.load_line.feedback == 0.0
        assert result.per_source[SOURCE_MEASUREMENTS].windings is None


class TestOptimizerOnMeasuredCurves:

    @staticmethod
    def _pair(**overrides: object) -> OptimizerConstraints:
        fields: Dict[str, object] = dict(
            circuit=CIRCUIT_PP, pp_raa=REAL_RAA, pp_ra_dc=REAL_RA_DC,
            pa_max_w=NO_PA_LIMIT_W, hd_method=HD_METHOD_5POINT,
            ug1_range=(-10.0, -6.0), ug1_steps=3,
            ra_range=(REAL_RAA, REAL_RAA), ra_steps=1, swing_steps=1,
        )
        fields.update(overrides)
        return OptimizerConstraints(**fields)

    @staticmethod
    def _codes(result: object) -> Set[str]:
        codes = set(result.warnings)
        if result.warning:
            codes.add(result.warning)
        return codes

    def test_triode_pair_takes_the_cathode_winding(self, triode) -> None:
        _model, points = triode
        wound = optimizer.optimize_pp(
            points, ub=REAL_UB,
            constraints=self._pair(cathode_winding=REAL_GAMMA))
        plain = optimizer.optimize_pp(
            points, ub=REAL_UB, constraints=self._pair())
        assert wound.best is not None and plain.best is not None
        assert OPT_WARN_WINDINGS_NOT_APPLIED not in self._codes(wound)
        assert {(p.ul_tap, p.cathode_winding) for p in wound.grid_points} == {
            (0.0, REAL_GAMMA)}
        assert wound.best.max_swing > 1.5 * plain.best.max_swing

    def test_triode_pair_sweeps_the_cathode_winding(self, triode) -> None:
        _model, points = triode
        result = optimizer.optimize_pp(
            points, ub=REAL_UB,
            constraints=self._pair(cathode_winding_range=(0.0, 0.2),
                                   cathode_winding_steps=3))
        assert {p.cathode_winding for p in result.grid_points} == {
            0.0, 0.1, 0.2}
        assert OPT_WARN_UL_SWEEP_SKIPPED not in self._codes(result)

    def test_a_triode_has_no_screen_tap_to_sweep(self, triode) -> None:
        _model, points = triode
        result = optimizer.optimize_pp(
            points, ub=REAL_UB,
            constraints=self._pair(
                ul_tap_mode=TAP_SWEEP_CUSTOM, ul_tap_range=(0.0, 0.5),
                ul_tap_steps=3, cathode_winding=REAL_GAMMA))
        assert OPT_WARN_UL_SWEEP_SKIPPED in self._codes(result)
        assert {(p.ul_tap, p.cathode_winding) for p in result.grid_points} == {
            (0.0, REAL_GAMMA)}

    def test_a_mismatched_triode_pair_gets_no_windings(self, triode) -> None:
        """Two different tubes do not share one composite shear."""
        _model, points = triode
        second = [dict(p, ia=0.9 * p["ia"]) for p in points]
        result = optimizer.optimize_pp(
            points, ub=REAL_UB, points_b=second,
            constraints=self._pair(cathode_winding=REAL_GAMMA))
        assert result.grid_points
        assert OPT_WARN_WINDINGS_NOT_APPLIED in self._codes(result)
        assert {(p.ul_tap, p.cathode_winding) for p in result.grid_points} == {
            (0.0, 0.0)}

    def test_refinement_keeps_the_winding_without_a_model(
        self, triode, monkeypatch,
    ) -> None:
        _model, points = triode
        constraints = self._pair(cathode_winding=REAL_GAMMA)
        best = optimizer.optimize_pp(
            points, ub=REAL_UB, constraints=constraints).best
        assert best is not None
        lines: List[Optional[StageCoupling]] = []
        real = optimizer_point.build_stage_load_line

        def spy(circuit, ub, ra, **kwargs):
            lines.append(kwargs.get("coupling"))
            return real(circuit, ub, ra, **kwargs)

        monkeypatch.setattr(optimizer_point, "build_stage_load_line", spy)
        refined = optimizer.refine_optimum(best, points, None, constraints)
        assert refined is not None
        assert set(lines) == {StageCoupling(cathode_winding=REAL_GAMMA)}
        assert refined.cathode_winding == REAL_GAMMA

    def test_single_ended_triode_stage(self, triode) -> None:
        _model, points = triode
        constraints = OptimizerConstraints(
            circuit=CIRCUIT_SE_XFMR, ra_dc=REAL_RA_DC,
            pa_max_w=NO_PA_LIMIT_W, hd_method=HD_METHOD_CHEBYSHEV,
            ug1_range=(-10.0, -6.0), ug1_steps=3,
            ra_range=(REAL_RA, REAL_RA), ra_steps=1, swing_steps=1,
            cathode_winding=REAL_GAMMA)
        result = optimizer.optimize_measurements(
            points, ub=REAL_UB, constraints=constraints)
        assert result.grid_points
        assert OPT_WARN_WINDINGS_NOT_APPLIED not in self._codes(result)
        assert {p.cathode_winding for p in result.grid_points} == {REAL_GAMMA}

    def test_pentode_pair_needs_the_model(self) -> None:
        _model, points = quick_pentode("EL84")
        result = optimizer.optimize_pp(
            points, ub=300.0, ug2_filter=250.0,
            constraints=self._pair(
                pp_raa=8.0, ra_range=(8.0, 8.0), ug1_range=(-12.0, -9.0),
                cathode_winding=REAL_GAMMA))
        assert OPT_WARN_WINDINGS_NOT_APPLIED in self._codes(result)
        assert {(p.ul_tap, p.cathode_winding) for p in result.grid_points} == {
            (0.0, 0.0)}


class TestOnePlaceBuildsTheCompositeOfAStage:
    """A composite read off measured curves needs the stage's supply
    voltage and its cathode feedback: stage code takes it from
    ``stage_composite`` and never assembles the pieces itself."""

    _RAW = "composite_characteristic"
    # the definition and those that offer it on
    _ALLOWED = frozenset({
        "lm19/amplifier/pair_composite.py", "lm19/amplifier/distortion.py",
        "lm19/amplifier/__init__.py",
    })

    def _users(self) -> Set[str]:
        found: Set[str] = set()
        for rel in _source_cache.files("lm19", "app"):
            for node in ast.walk(_source_cache.tree(rel)):
                named = (
                    (isinstance(node, ast.Name) and node.id == self._RAW)
                    or (isinstance(node, ast.alias)
                        and node.name == self._RAW)
                    or (isinstance(node, ast.Attribute)
                        and node.attr == self._RAW))
                if named:
                    found.add(rel)
        return found

    def test_only_the_owners_touch_the_raw_composite(self) -> None:
        assert self._users() - self._ALLOWED == set()

    def test_the_scan_finds_the_owners(self) -> None:
        assert self._ALLOWED <= self._users()
