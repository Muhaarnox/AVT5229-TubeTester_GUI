"""A push-pull pair on measured curves: the two tubes solved together.

The methods that read measured curves used to take each tube's current
at the supply voltage. Under signal the anodes leave it — one falls, the
other rises by the same amount — and each tube has to be read where its
anode is. The pair is solved together on the measured surfaces: one
unknown per grid level, the voltage ``v`` across half the primary,

    Ia_A(Ua_rest - v, level) - Ia_B(Ua_rest + v, mirror level) = v / R.

The closed forms below are written from the circuit of a linear tube
(ia = S*ugk + (ua - Ub)/Ri + I0) and from nothing in the code under
test; interpolation of its "measured" points is exact, so the solution
has to hit them.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pytest

import lm19.amplifier.pair_composite as pair_composite
import lm19.amplifier.sweeps as sweeps
import lm19.optimizer as optimizer
import lm19.optimizer_point as optimizer_point
from lm19.amp_engine import (
    WARN_PP_ANODE_BEYOND_SCAN,
    AmplifierEngine,
    AmpParams,
)
from lm19.amplifier import (
    KEY_GRID_CATHODE,
    StageCoupling,
    build_pair_surfaces,
    build_stage_load_line,
    composite_characteristic,
    compute_distortion_chebyshev_pp,
    compute_distortion_dft_pp,
    figures_not_to_trust,
    pp_distortion,
    stage_composite,
    sweep_pp_amplitude,
)
from lm19.amplifier.constants import (
    CIRCUIT_PP,
    HD_METHOD_5POINT,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_DFT,
    KEY_GUESSED_SHARE,
    PP_COMPOSITE_METHODS,
    OPT_TARGET_MAX_POUT,
)
from lm19.amplifier.distortion import KEY_CUT_OFF_SHARE, stage_class
from lm19.amplifier.pair_composite import composite_on_load
from lm19.constants import SOURCE_MEASUREMENTS
from lm19.optimizer import (
    OPT_WARN_PP_ANODE_BEYOND_SCAN,
    OptimizerConstraints,
)
from lm19.tube_sim import ScanGrid, quick_pentode, quick_triode

# ── a linear pair ──
S_MA_V = 2.0
RI_KOHM = 8.0
I_AT_ZERO_GRID_MA = 40.0        # at the supply voltage
UB = 250.0
BIAS = -8.0
RAA = 40.0
LOAD = RAA / 4.0                # one tube of the pair
LEVELS = [float(g) for g in range(-30, 1)]
UA_GRID = [10.0 * k for k in range(61)]
# the anode swing takes this much of every tube's current back
ANODE_FEEDBACK = 1.0 + 2.0 * LOAD / RI_KOHM
CLASS_A_REACH = 6.0             # volts of grid either side of the bias
EXACT = 1e-6
# Between two curves the root of the current runs straight; that of this tube
# runs straight itself, and the two part by so much of a level.
BETWEEN_THE_LEVELS_MA = 0.02
# A measured curve crosses the cut-off corner of the tube on a chord
# between two anode voltages; the closed forms hold away from it.
AWAY_FROM_CUTOFF_MA = 2.0 * (UA_GRID[1] - UA_GRID[0]) / RI_KOHM


def _linear_ia(ua: float, grid: float) -> float:
    return max(I_AT_ZERO_GRID_MA + S_MA_V * grid + (ua - UB) / RI_KOHM, 0.0)


def _measured(levels: Optional[List[float]] = None) -> List[Dict]:
    return [{"ug1": g, "ua": ua, "ia": _linear_ia(ua, g)}
            for g in (levels or LEVELS) for ua in UA_GRID]


def _line(ra_dc: float = 0.0, gamma: float = 0.0):
    return build_stage_load_line(
        CIRCUIT_PP, UB, RAA, ra_dc=ra_dc,
        coupling=StageCoupling(cathode_winding=gamma) if gamma else None)


def _by_level(composite: List[Dict]) -> Dict[float, Dict]:
    return {round(p.get(KEY_GRID_CATHODE, p["ug1"]), 6): p
            for p in composite}


class TestClassA:

    def test_composite_current(self) -> None:
        """i = 2*S*x / (1 + 2R/Ri): each tube gives up the share of its
        current its own anode swing costs."""
        composite = stage_composite(_measured(), None, _line(), ug1_bias=BIAS)
        checked = 0
        for p in composite:
            x = p["ug1"] - BIAS
            if abs(x) > CLASS_A_REACH:
                continue
            checked += 1
            expected = 2.0 * S_MA_V * x / ANODE_FEEDBACK
            assert p["ia_composite"] == pytest.approx(expected, abs=EXACT)
            # each tube is read where its anode is
            v = LOAD * expected
            assert p["ua_a"] == pytest.approx(UB - v, abs=EXACT)
            assert p["ua_b"] == pytest.approx(UB + v, abs=EXACT)
            assert p["ia_a"] == pytest.approx(
                _linear_ia(UB - v, BIAS + x), abs=EXACT)
            assert p["ia_b"] == pytest.approx(
                _linear_ia(UB + v, BIAS - x), abs=EXACT)
        assert checked == 2 * int(CLASS_A_REACH) + 1

    def test_the_curves_read_at_the_supply_voltage_give_more(self) -> None:
        """The construction this replaces — still there as the
        "as measured" composite — is off by exactly that share."""
        joint = _by_level(stage_composite(
            _measured(), None, _line(), ug1_bias=BIAS))
        as_measured = _by_level(stage_composite(
            _measured(), None, _line(), ug1_bias=BIAS, as_measured=True))
        plain = _by_level(composite_characteristic(
            _measured(), ug1_bias=BIAS, ua_ref=UB))
        for level in (BIAS + 2.0, BIAS + 5.0, BIAS - 4.0):
            ratio = as_measured[level]["ia_composite"] / (
                joint[level]["ia_composite"])
            assert ratio == pytest.approx(ANODE_FEEDBACK, abs=EXACT)
            assert as_measured[level]["ia_composite"] == (
                plain[level]["ia_composite"])
        assert ANODE_FEEDBACK == 3.5

    def test_power_and_rest_current(self) -> None:
        half_swing = 5.0
        peak = 2.0 * S_MA_V * half_swing / ANODE_FEEDBACK
        for solver in (pp_distortion, compute_distortion_chebyshev_pp):
            got = solver(_measured(), _line(), BIAS, half_swing=half_swing)
            assert got is not None
            assert got["pout_mw"] == pytest.approx(
                peak ** 2 * LOAD / 2.0, rel=1e-6)
            assert got["iq_per_tube"] == pytest.approx(
                _linear_ia(UB, BIAS), rel=1e-6)
            assert got["thd"] < 1e-4
            assert got["half_swing"] == half_swing


class TestClassAB:
    """A cold bias: once the partner is cut off, the working tube feeds
    the load of one tube alone."""

    COLD = -18.0

    def test_the_kink_comes_out_of_the_circuit(self) -> None:
        composite = stage_composite(
            _measured(), None, _line(), ug1_bias=self.COLD)
        alone = [p for p in composite
                 if p["ia_b"] == 0.0 and p["ia_a"] > AWAY_FROM_CUTOFF_MA]
        together = [p for p in composite
                    if p["ia_b"] > AWAY_FROM_CUTOFF_MA
                    and p["ia_a"] > AWAY_FROM_CUTOFF_MA]
        assert len(alone) >= 5 and len(together) >= 3
        for p in alone:
            level = p["ug1"]
            # I0 + S*g + (ua - Ub)/Ri = (Ub - ua)/R
            v = (I_AT_ZERO_GRID_MA + S_MA_V * level) / (
                1.0 / RI_KOHM + 1.0 / LOAD)
            assert p["ua_a"] == pytest.approx(UB - v, abs=EXACT)
            assert p["ia_composite"] == pytest.approx(v / LOAD, abs=EXACT)
        # the slope of the pair doubles... and halves: two tubes in
        # class A, one beyond the kink
        def slope(points: List[Dict]) -> float:
            points = sorted(points, key=lambda p: p["ug1"])
            return ((points[-1]["ia_composite"] - points[0]["ia_composite"])
                    / (points[-1]["ug1"] - points[0]["ug1"]))
        assert slope(together) == pytest.approx(
            2.0 * S_MA_V / ANODE_FEEDBACK, rel=1e-6)
        assert slope(alone) == pytest.approx(
            S_MA_V / (1.0 + LOAD / RI_KOHM), rel=1e-6)

    def test_the_composite_stays_odd(self) -> None:
        composite = sorted(stage_composite(
            _measured(), None, _line(), ug1_bias=self.COLD),
            key=lambda p: p["ug1"])
        drive = np.array([p["ug1"] for p in composite])
        current = np.array([p["ia_composite"] for p in composite])
        for x in (2.0, 5.0, 9.0):
            assert np.interp(self.COLD + x, drive, current) == pytest.approx(
                -np.interp(self.COLD - x, drive, current), abs=EXACT)


class TestCathodeWinding:
    """A triode pair with a cathode winding: the same solution, the
    drive further out by what the cathodes take back."""

    GAMMA = 0.1
    BETA = GAMMA / (1.0 + GAMMA)

    def _tube_load(self) -> float:
        return LOAD * (1.0 + self.GAMMA) ** 2

    def test_the_drive_axis_stretches(self) -> None:
        load = self._tube_load()
        composite = stage_composite(
            _measured(), None, _line(gamma=self.GAMMA), ug1_bias=BIAS)
        feedback = 1.0 + 2.0 * load / RI_KOHM
        stretch = 1.0 + 2.0 * S_MA_V * self.BETA * load / feedback
        checked = 0
        for p in composite:
            x = p[KEY_GRID_CATHODE] - BIAS
            if abs(x) > 4.0:
                continue
            checked += 1
            assert p["ug1"] - BIAS == pytest.approx(x * stretch, abs=EXACT)
            assert p["ia_composite"] == pytest.approx(
                2.0 * S_MA_V * x / feedback, abs=EXACT)
        assert checked == 9 and stretch > 1.5

    def test_winding_resistance_moves_the_rest_point(self) -> None:
        """The cathode winding carries the rest current too: the grid at
        rest sits below the bias by its share of the DC drop, and the
        pair is balanced at the BIAS, not at a measured level."""
        ra_dc = 0.3
        line = _line(ra_dc=ra_dc, gamma=self.GAMMA)
        # I0 + S*(bias + beta*d) + d/Ri = -d/ra_dc,  d = ua_rest - Ub
        drop = -(I_AT_ZERO_GRID_MA + S_MA_V * BIAS) / (
            S_MA_V * self.BETA + 1.0 / RI_KOHM + 1.0 / line.ra_dc)
        composite = sorted(stage_composite(
            _measured(), None, line, ug1_bias=BIAS), key=lambda p: p["ug1"])
        drive = np.array([p["ug1"] for p in composite])
        assert np.interp(BIAS, drive, [p["ia_composite"] for p in composite]
                         ) == pytest.approx(0.0, abs=BETWEEN_THE_LEVELS_MA)
        assert np.interp(BIAS, drive, [p["ua_a"] for p in composite]
                         ) == pytest.approx(UB + drop, abs=ra_dc * BETWEEN_THE_LEVELS_MA * 2.0)
        assert np.interp(BIAS, drive, [p[KEY_GRID_CATHODE] for p in composite]
                         ) == pytest.approx(BIAS + self.BETA * drop, abs=BETWEEN_THE_LEVELS_MA)
        assert drop < -3.0


    def test_the_solve_reports_the_tube_at_rest(self) -> None:
        """In the form of a point of its path: the drive (the bias),
        the anode and the current at rest and — with a cathode winding —
        the grid-to-cathode voltage the tube rests at."""
        ra_dc = 0.3
        line = _line(ra_dc=ra_dc, gamma=self.GAMMA)
        drop = -(I_AT_ZERO_GRID_MA + S_MA_V * BIAS) / (
            S_MA_V * self.BETA + 1.0 / RI_KOHM + 1.0 / line.ra_dc)
        pair = composite_on_load(_measured(), None, line, ug1_bias=BIAS)
        rest = pair.rest_point
        assert set(rest) == {"ug1", "ua", "ia", KEY_GRID_CATHODE}
        assert rest["ug1"] == BIAS
        assert rest["ua"] == pytest.approx(
            UB + drop, abs=line.ra_dc * BETWEEN_THE_LEVELS_MA)
        assert rest["ia"] == pytest.approx(-drop / line.ra_dc, abs=BETWEEN_THE_LEVELS_MA)
        assert rest["ia"] == pair.iq_ma
        assert rest[KEY_GRID_CATHODE] == pytest.approx(
            BIAS + self.BETA * drop, abs=BETWEEN_THE_LEVELS_MA)
        assert abs(self.BETA * drop) > 0.3
        # without a cathode winding the grid rests at the bias
        plain = composite_on_load(_measured(), None, _line(ra_dc=ra_dc),
                                  ug1_bias=BIAS)
        assert set(plain.rest_point) == {"ug1", "ua", "ia"}


class TestBothTubesOnMeasuredLevels:
    """Tube A is taken up to its highest measured level. So is tube B:
    a point where B would stand above its own has nothing measured for
    it, and is not made up from the highest curve."""

    def test_the_composite_ends_where_the_second_tube_runs_out(self) -> None:
        composite = stage_composite(_measured(), None, _line(), ug1_bias=BIAS)
        drives = [p["ug1"] for p in composite]
        # tube A on its highest level at one end, tube B on its highest
        # at the other: the same reach either side of the bias
        assert max(drives) == LEVELS[-1]
        assert min(drives) == 2.0 * BIAS - LEVELS[-1]
        assert LEVELS[0] < min(drives)

    def test_a_bias_between_the_levels(self) -> None:
        """Off the grid of measured levels the two ends are still read
        off measured curves only: a matched pair of straight tubes stays
        free of second harmonic as far as the reading between the levels
        lets it, and its power is the closed form."""
        bias = BIAS + 0.3
        for solver in (pp_distortion, compute_distortion_chebyshev_pp):
            got = solver(_measured(), _line(), bias)
            assert got is not None
            assert got["hd2"] < 0.02 and got["thd"] < 0.1
            # each tube is taken to its own highest level, one at either
            # end of the swing
            assert got["half_swing"] == pytest.approx(LEVELS[-1] - bias)
            peak = 2.0 * S_MA_V * got["half_swing"] / ANODE_FEEDBACK
            assert got["pout_mw"] == pytest.approx(
                peak ** 2 * LOAD / 2.0, rel=1e-3)

    def test_a_swing_past_that_reach_is_cut_and_said_so(self) -> None:
        got = pp_distortion(_measured(), _line(), BIAS, half_swing=11.0)
        assert got["half_swing"] == LEVELS[-1] - BIAS
        assert got["manual_swing_clamped"] is True
        assert got["requested_half_swing"] == 11.0


class TestScansAsTheyComeOffTheTester:
    """Hot curves the scan left after one point, a curve taken in two
    runs, a level the load cannot carry."""

    @staticmethod
    def _as_scanned() -> List[Dict]:
        """The straight pair as a protected scan leaves it: whole
        curves up to -6 V, a single reading at the supply voltage on
        every hotter level."""
        return [p for p in _measured()
                if p["ug1"] <= -6.0 or p["ua"] == UB]

    def test_single_readings_keep_the_pair_alive(self) -> None:
        points = self._as_scanned()
        surfaces = build_pair_surfaces(points)
        assert surfaces is not None
        assert surfaces[0].levels.tolist() == LEVELS
        got = pp_distortion(points, _line(), BIAS, half_swing=6.0)
        assert got is not None
        assert got["half_swing"] == 6.0
        # the hot levels are held at their one reading: there the tube
        # is taken as it stood at the supply voltage, and it is said
        assert got["anode_beyond_scan_significant"] is True
        whole = pp_distortion(_measured(), _line(), BIAS, half_swing=6.0)
        assert whole["anode_beyond_scan_significant"] is False
        assert got["pout_mw"] > whole["pout_mw"]

    @pytest.mark.parametrize("gamma", [0.0, 0.1])
    def test_readings_far_below_the_anode_are_no_current_of_the_tube(
            self, gamma: float) -> None:
        """Hot curves the scan ended thirty volts up, held at their last
        readings: 12 mA where the curve below them gives 40. The pair read a
        hole there — THD of 33 and 18 percent of a pair that has none, and of a
        300B with a cathode winding a best point of 92 W at 73."""
        whole = [p for p in _measured() if p["ug1"] < -2.0]
        scraps = [p for p in _measured() if p["ug1"] >= -2.0 and p["ua"] <= 30.0]
        alone, beside = (pp_distortion(points, _line(gamma=gamma), BIAS)
                         for points in (whole, whole + scraps))
        assert alone["thd"] < EXACT and alone["half_swing"] >= 5.0
        for key in ("thd", "pout_mw", "half_swing"):
            assert beside[key] == pytest.approx(alone[key], abs=EXACT)

    def test_the_load_gets_no_more_than_the_supply_drives(self) -> None:
        """Hot levels held at a current the load cannot carry: the anode bottoms
        there. By that current a pair of EL84 at 200 V gave 37 W where the supply
        leaves room for 7."""
        whole = [p for p in _measured() if p["ug1"] < -2.0]
        hot = [{"ug1": g, "ua": 100.0, "ia": 200.0 + 50.0 * g} for g in (-2.0, -1.0, 0.0)]
        got = pp_distortion(whole + hot, _line(), BIAS)
        most = (2.0 * UB) ** 2 / (8.0 * LOAD)
        # (the levels are part of the pair: nothing else is read there)
        assert got["half_swing"] == -BIAS
        assert 0.9 * most < got["pout_mw"] <= most + EXACT

    def test_inside_the_whole_curves_nothing_changes(self) -> None:
        points = self._as_scanned()
        got = pp_distortion(points, _line(), -10.0, half_swing=3.0)
        whole = pp_distortion(_measured(), _line(), -10.0, half_swing=3.0)
        assert got["pout_mw"] == pytest.approx(whole["pout_mw"], rel=1e-9)
        assert got["anode_beyond_scan_v"] == 0.0

    def test_a_curve_in_two_pieces_is_one_level(self) -> None:
        """One level read as -8.04 V below the supply voltage and as
        -7.96 V above it — rounded apart, as a tester's own readings
        are."""
        points = []
        for p in _measured():
            if p["ug1"] == BIAS:
                shifted = -8.04 if p["ua"] < UB else -7.96
                points.append(dict(p, ug1=shifted))
            else:
                points.append(p)
        surface, _ = build_pair_surfaces(points)
        assert len(surface.levels) == len(LEVELS)
        got = pp_distortion(points, _line(), BIAS, half_swing=5.0)
        whole = pp_distortion(_measured(), _line(), BIAS, half_swing=5.0)
        assert got["pout_mw"] == pytest.approx(whole["pout_mw"], rel=1e-3)
        assert got["thd"] < 0.05

    def test_a_level_the_load_cannot_carry_is_not_a_failed_solve(
        self, caplog,
    ) -> None:
        """A hot level held at a current the load line never reaches
        bottoms the anode at zero volts: no balance exists there, and
        the log is not told of a failure on every evaluation."""
        import logging
        # one reading per level, ten milliamperes a volt up from -12 V:
        # a tube whose current does not care about its anode voltage
        points = [{"ug1": g, "ua": UB, "ia": 10.0 * (g + 12.0)}
                  for g in (-12.0, -10.0, -8.0, -6.0, -4.0, -2.0, 0.0)]
        line = build_stage_load_line(CIRCUIT_PP, UB, 16.0)
        # the load takes at most Ub / R; the top reading asks for more
        assert points[-1]["ia"] > UB / line.ra_per_tube
        with caplog.at_level(logging.WARNING,
                             logger=pair_composite.log.name):
            composite = stage_composite(points, None, line, ug1_bias=-6.0)
        top = max(composite, key=lambda p: p["ug1"])
        assert top["ia_a"] == points[-1]["ia"] and top["ia_b"] == 0.0
        assert top["ua_a"] == pytest.approx(0.0, abs=1e-6)
        # and what goes through the load is what the supply drives there
        assert top["ia_composite"] == pytest.approx(UB / line.ra_per_tube, abs=1e-6)
        assert not [r for r in caplog.records if "not solved" in r.message]
        # a point the load CAN carry is balanced as ever
        near = min(composite, key=lambda p: abs(p["ug1"] + 4.0))
        assert near["ia_composite"] == pytest.approx(
            (UB - near["ua_a"]) / line.ra_per_tube, abs=1e-8)
        assert near["ua_a"] > 50.0


class TestMismatchedPair:

    def test_each_tube_is_read_off_its_own_curves(self) -> None:
        weaker = [dict(p, ia=0.8 * p["ia"]) for p in _measured()]
        composite = _by_level(stage_composite(
            _measured(), weaker, _line(), ug1_bias=BIAS))
        # the difference of the rest currents goes through the winding and
        # leaves no voltage on it: each tube rests at the supply
        rest = _linear_ia(UB, BIAS)
        assert composite[BIAS]["ia_composite"] == pytest.approx(0.0, abs=EXACT)
        assert composite[BIAS]["ia_b"] == pytest.approx(0.8 * rest, abs=EXACT)
        # and up from there I_A(Ub - v) - I_B(Ub + v) - 0.2*rest = v/R
        level = min(at for at in composite if at > BIAS + 1.0)
        v = 1.8 * (_linear_ia(UB, level) - rest) / (1.8 / RI_KOHM + 1.0 / LOAD)
        assert composite[level]["ia_composite"] == pytest.approx(v / LOAD, abs=EXACT)
        assert composite[level]["ia_b"] == pytest.approx(
            0.8 * _linear_ia(UB + v, 2.0 * BIAS - level), abs=EXACT)
        # straight tubes add no second harmonic to that
        got = pp_distortion(_measured(), _line(), BIAS, points_b=weaker,
                            half_swing=5.0)
        assert got is not None
        assert got["ia_0"] == pytest.approx(0.0, abs=EXACT)

    def test_each_tube_rests_where_its_own_current_puts_it(self) -> None:
        """With winding resistance the weaker tube drops less on its
        half of the primary: its anode rests higher."""
        ra_dc = 0.5
        weaker = [dict(p, ia=0.5 * p["ia"]) for p in _measured()]
        composite = sorted(stage_composite(
            _measured(), weaker, _line(ra_dc=ra_dc), ug1_bias=BIAS),
            key=lambda p: p["ug1"])
        drive = [p["ug1"] for p in composite]
        # I(ua) = (Ub - ua)/ra_dc for each tube on its own
        def rest(scale: float) -> float:
            # scale*(I0 + S*bias + (ua - Ub)/Ri) = (Ub - ua)/ra_dc
            return UB - scale * (I_AT_ZERO_GRID_MA + S_MA_V * BIAS) / (
                scale / RI_KOHM + 1.0 / ra_dc)
        v_at_bias = float(np.interp(
            BIAS, drive, [p["ia_composite"] for p in composite])) * LOAD
        assert np.interp(BIAS, drive, [p["ua_a"] for p in composite]
                         ) == pytest.approx(rest(1.0) - v_at_bias, abs=EXACT)
        assert np.interp(BIAS, drive, [p["ua_b"] for p in composite]
                         ) == pytest.approx(rest(0.5) + v_at_bias, abs=EXACT)
        assert rest(0.5) - rest(1.0) > 2.0


class TestBeyondTheScan:
    """The rising anode of a pair leaves the measured voltages sooner
    than the supply voltage would suggest."""

    def _short_scan(self) -> List[Dict]:
        return [p for p in _measured() if p["ua"] <= UB + 20.0]

    def test_inside_the_scan_nothing_is_reported(self) -> None:
        got = pp_distortion(_measured(), _line(), BIAS, half_swing=5.0)
        assert got["anode_beyond_scan_v"] == 0.0
        assert got["anode_beyond_scan_significant"] is False

    @pytest.mark.parametrize(
        "solver", (pp_distortion, compute_distortion_chebyshev_pp))
    def test_beyond_it_the_curves_are_continued_and_it_is_said(
        self, solver,
    ) -> None:
        half_swing = 6.0
        peak_v = LOAD * 2.0 * S_MA_V * half_swing / ANODE_FEEDBACK
        got = solver(self._short_scan(), _line(), BIAS, half_swing=half_swing)
        assert got is not None
        # a straight tube continues exactly: the numbers stay right ...
        assert got["pout_mw"] == pytest.approx(
            (peak_v / LOAD) ** 2 * LOAD / 2.0, rel=1e-6)
        # ... and how far the anode went past the scan is reported
        assert got["anode_beyond_scan_v"] == pytest.approx(
            peak_v - 20.0, abs=1e-3)
        assert got["anode_beyond_scan_significant"] is True
        assert got["anode_beyond_scan_fraction"] > 0.1

    def test_the_falling_anode_under_the_scan_counts_in_full(self) -> None:
        """Curves scanned from a hundred volts up: when the working
        tube's anode falls under them, ALL of its current there is a
        continuation — a pentode would have its knee somewhere below."""
        from_100 = [p for p in _measured() if p["ua"] >= 100.0]
        raa, half_swing, bias = 160.0, 12.0, -14.0
        line = build_stage_load_line(CIRCUIT_PP, UB, raa)
        load = raa / 4.0
        feedback = 1.0 + 2.0 * load / RI_KOHM
        peak = 2.0 * S_MA_V * half_swing / feedback
        got = pp_distortion(from_100, line, bias, half_swing=half_swing)
        assert got["half_swing"] == half_swing
        # a straight tube continues exactly, so the numbers stay right
        assert got["pout_mw"] == pytest.approx(
            peak ** 2 * load / 2.0, rel=1e-6)
        fallen = UB - load * peak
        assert 0.0 < fallen < 100.0
        assert got["anode_beyond_scan_v"] == pytest.approx(
            100.0 - fallen, abs=1e-6)
        working = _linear_ia(fallen, bias + half_swing)
        # both tubes conduct at the peak: the pair is in class A there
        assert _linear_ia(UB + load * peak, bias - half_swing) > 5.0
        assert got["anode_beyond_scan_fraction"] == pytest.approx(
            working / peak, rel=1e-6)
        assert got["anode_beyond_scan_significant"] is True
        whole = pp_distortion(_measured(), line, bias, half_swing=half_swing)
        assert whole["anode_beyond_scan_v"] == 0.0

    def test_a_small_swing_stays_inside(self) -> None:
        half_swing = 1.5
        assert LOAD * 2.0 * S_MA_V * half_swing / ANODE_FEEDBACK < 20.0
        got = pp_distortion(self._short_scan(), _line(), BIAS,
                            half_swing=half_swing)
        assert got["anode_beyond_scan_v"] == 0.0
        assert got["anode_beyond_scan_significant"] is False

    def test_it_is_the_rising_anode_that_leaves_the_scan(self) -> None:
        """At the positive end of the drive the idle tube's anode is the
        high one, at the negative end the working tube's own: either
        counts, and what was read there is the tail of that tube."""
        composite = _by_level(stage_composite(
            self._short_scan(), None, _line(), ug1_bias=BIAS))
        for x in (6.0, -6.0):
            p = composite[BIAS + x]
            v = LOAD * abs(p["ia_composite"])
            assert max(p["ua_a"], p["ua_b"]) == pytest.approx(UB + v)
            assert p["scan_above_v"] == pytest.approx(v - 20.0, abs=EXACT)
            # the straight tube gains 1/Ri per volt past its scan
            assert p["scan_above_slope"] == pytest.approx(
                1.0 / RI_KOHM, abs=EXACT)
            # the scan starts at zero volts: nothing is read under it
            assert p["scan_below_v"] < -50.0
        # still inside the scan: the margin left, with its sign
        near = composite[BIAS + 1.0]
        assert near["scan_above_v"] == pytest.approx(
            LOAD * near["ia_composite"] - 20.0, abs=EXACT)
        assert near["scan_above_v"] < -5.0

    def test_the_ends_of_the_swing_count_between_the_levels(self) -> None:
        """A swing that ends between two measured levels reaches further
        than the last level inside it."""
        half_swing = 5.5
        peak_v = LOAD * 2.0 * S_MA_V * half_swing / ANODE_FEEDBACK
        got = pp_distortion(self._short_scan(), _line(), BIAS,
                            half_swing=half_swing)
        assert got["anode_beyond_scan_v"] == pytest.approx(
            peak_v - 20.0, abs=1e-6)
        inside = LOAD * 2.0 * S_MA_V * 5.0 / ANODE_FEEDBACK - 20.0
        assert got["anode_beyond_scan_v"] > inside + 1.0
        # ... and so does the current read past the scan there
        b1 = 2.0 * S_MA_V * half_swing / ANODE_FEEDBACK
        assert got["anode_beyond_scan_fraction"] == pytest.approx(
            (peak_v - 20.0) / RI_KOHM / b1, rel=1e-6)

    def test_an_end_inside_the_scan_reports_nothing(self) -> None:
        """The next level beyond the swing is past the scan, the end of
        the swing is not: nothing was read there."""
        half_swing = 1.6
        assert LOAD * 2.0 * S_MA_V * half_swing / ANODE_FEEDBACK < 20.0
        assert LOAD * 2.0 * S_MA_V * 2.0 / ANODE_FEEDBACK > 20.0
        got = pp_distortion(self._short_scan(), _line(), BIAS,
                            half_swing=half_swing)
        assert got["anode_beyond_scan_v"] == 0.0
        assert got["anode_beyond_scan_fraction"] == 0.0


class TestSurfacesBuiltOnce:

    def test_prebuilt_surfaces_change_nothing(self) -> None:
        surfaces = build_pair_surfaces(_measured())
        for solver in (pp_distortion, compute_distortion_chebyshev_pp):
            plain = solver(_measured(), _line(), BIAS, half_swing=5.0)
            fast = solver(_measured(), _line(), BIAS, half_swing=5.0,
                          surfaces=surfaces)
            assert plain == fast

    @pytest.mark.parametrize(
        "solver", (pp_distortion, compute_distortion_chebyshev_pp))
    def test_prebuilt_surfaces_are_the_ones_read(
        self, solver, monkeypatch,
    ) -> None:
        surfaces = build_pair_surfaces(_measured())
        monkeypatch.setattr(
            pair_composite, "build_pair_surfaces",
            lambda *a, **k: pytest.fail("the surfaces were handed in"))
        assert solver(_measured(), _line(), BIAS, half_swing=5.0,
                      surfaces=surfaces) is not None
        # ... and they are what the numbers come from
        weaker = build_pair_surfaces(
            [dict(p, ia=0.5 * p["ia"]) for p in _measured()])
        by_other = solver(_measured(), _line(), BIAS, half_swing=5.0,
                          surfaces=weaker)
        # half the slope, twice the internal resistance
        halved = ((1.0 + 2.0 * LOAD / RI_KOHM)
                  / (2.0 * (1.0 + LOAD / RI_KOHM))) ** 2
        assert by_other["pout_mw"] == pytest.approx(
            halved * solver(_measured(), _line(), BIAS, half_swing=5.0,
                            surfaces=surfaces)["pout_mw"], rel=1e-6)
        assert halved < 0.7

    def test_a_matched_pair_shares_one_surface(self) -> None:
        surface_a, surface_b = build_pair_surfaces(_measured())
        assert surface_a is surface_b
        other_a, other_b = build_pair_surfaces(
            _measured(), [dict(p, ia=0.9 * p["ia"]) for p in _measured()])
        assert other_a is not other_b

    def test_too_few_curves_give_no_pair(self) -> None:
        assert build_pair_surfaces(_measured([-8.0])) is None
        assert stage_composite(
            _measured([-8.0]), None, _line(), ug1_bias=BIAS) == []

    def test_the_amplitude_sweep_solves_the_pair_once(
        self, monkeypatch,
    ) -> None:
        calls: List[int] = []
        real = pair_composite._joint_composite

        def spy(*args, **kwargs):
            calls.append(1)
            return real(*args, **kwargs)

        monkeypatch.setattr(pair_composite, "_joint_composite", spy)
        rows = sweep_pp_amplitude(_measured(), _line(), BIAS, steps=12)
        assert len(rows) >= 8
        assert len(calls) == 1
        # ... and every row is the number the analysis gives at that swing
        row = rows[len(rows) // 2]
        direct = pp_distortion(_measured(), _line(), BIAS,
                               half_swing=row["half_swing"])
        assert row["pout_mw"] == pytest.approx(direct["pout_mw"], rel=1e-9)
        assert row["thd"] == pytest.approx(direct["thd"], abs=1e-9)
        assert sweeps.sweep_pp_amplitude is sweep_pp_amplitude


# ── real tubes: the curves against the model they were drawn from ──
class TestAgainstTheModel:

    @pytest.mark.parametrize("raa, half_swing", [
        (40.0, 4.0), (10.0, 4.0), (20.0, 6.0),
    ])
    def test_triode_pair(self, raa: float, half_swing: float) -> None:
        """A 12AU7 pair: read at the supply voltage its power came out
        several times too high."""
        model, points = quick_triode("12AU7")
        line = build_stage_load_line(CIRCUIT_PP, 250.0, raa)
        by_model = compute_distortion_dft_pp(
            model, line, ug1_bias=-8.0, half_swing=half_swing, ug2=0.0)
        for solver in (pp_distortion, compute_distortion_chebyshev_pp):
            got = solver(points, line, -8.0, half_swing=half_swing)
            assert got is not None
            assert got["pout_mw"] == pytest.approx(
                by_model["pout_mw"], rel=0.05)
        old = _by_level(stage_composite(
            points, None, line, ug1_bias=-8.0, as_measured=True))
        new = _by_level(stage_composite(points, None, line, ug1_bias=-8.0))
        assert old[-4.0]["ia_composite"] > 1.5 * new[-4.0]["ia_composite"]

    @pytest.mark.parametrize("raa", (40.0, 10.0))
    def test_the_circuit_equation_holds_at_every_level(
        self, raa: float,
    ) -> None:
        """Curved tubes, kinks at cutoff and at every measured node: the
        solution still balances the circuit to the last digit — not to
        the tolerance a model solve stops at."""
        _model, points = quick_triode("12AU7")
        line = build_stage_load_line(CIRCUIT_PP, 250.0, raa)
        composite = stage_composite(points, None, line, ug1_bias=-8.0)
        assert len(composite) >= 8
        for p in composite:
            v = 250.0 - p["ua_a"]
            assert p["ua_b"] == pytest.approx(250.0 + v, abs=1e-9)
            assert p["ia_composite"] == pytest.approx(
                v / line.ra_per_tube, abs=1e-8)

    def test_the_pair_is_solved_tighter_than_a_model(
        self, monkeypatch,
    ) -> None:
        """The residual on measured curves is piecewise linear: a few
        more steps land on the root itself, so the pair is solved a
        thousand times tighter than a model is."""
        from lm19.amplifier.constants import FIXED_POINT_CONVERGENCE_MA
        asked: List[Tuple] = []
        real = pair_composite._pp_joint_solve_vec

        def spy(*args, **kwargs):
            asked.append(args[7:] + tuple(kwargs.values()))
            return real(*args, **kwargs)

        monkeypatch.setattr(pair_composite, "_pp_joint_solve_vec", spy)
        _model, points = quick_triode("12AU7")
        stage_composite(points, None, build_stage_load_line(
            CIRCUIT_PP, 250.0, 40.0), ug1_bias=-8.0)
        (_max_iter, tolerance, *_direct), = asked
        assert tolerance <= 1e-8
        assert tolerance <= 1e-3 * FIXED_POINT_CONVERGENCE_MA

    @pytest.mark.parametrize(
        "solver", (pp_distortion, compute_distortion_chebyshev_pp))
    def test_the_rest_current_is_read_at_the_rest_point(self, solver) -> None:
        """A bias between two measured levels of a curved tube: the rest
        current is the tube's current at its rest point — between the
        two curves at the supply voltage — not what the points of the
        pair under signal would give when joined by a straight line."""
        _model, points = quick_triode("12AU7")
        bias, below, above = -8.5, -10.0, -8.0

        def at_supply(level: float) -> float:
            return next(p["ia"] for p in points
                        if p["ug1"] == level and p["ua"] == 250.0)

        share = (bias - below) / (above - below)
        expected = ((1.0 - share) * at_supply(below) ** 0.5
                    + share * at_supply(above) ** 0.5) ** 2
        line = build_stage_load_line(CIRCUIT_PP, 250.0, 40.0)
        got = solver(points, line, bias, half_swing=6.0)
        assert got is not None
        assert got["iq_per_tube"] == pytest.approx(expected, rel=1e-9)
        # ... which the path under signal misses by a visible amount
        composite = sorted(stage_composite(points, None, line, ug1_bias=bias),
                           key=lambda p: p["ug1"])
        along_the_path = float(np.interp(
            bias, [p["ug1"] for p in composite],
            [p["ia_a"] for p in composite]))
        assert abs(along_the_path - expected) > 1e-3 * expected

    def test_pentode_pair_at_the_knee(self) -> None:
        """An EL84 pair driven to the knee: the falling anode runs into
        it, which the curves read at the supply voltage never saw."""
        model, points = quick_pentode("EL84")
        line = build_stage_load_line(CIRCUIT_PP, 300.0, 8.0)
        by_model = compute_distortion_dft_pp(
            model, line, ug1_bias=-9.0, half_swing=6.0, ug2=250.0)
        got = pp_distortion(points, line, -9.0, half_swing=6.0,
                            ug2_filter=250.0)
        assert got["pout_mw"] == pytest.approx(by_model["pout_mw"], rel=0.05)
        assert 5000.0 < got["pout_mw"] < 12000.0


# ── the analysis and the optimizer ──
REAL_UB = 250.0
REAL_BIAS = -8.0
REAL_RAA = 40.0
NO_PA_LIMIT_W = 1000.0
SCAN_PAST_SUPPLY_V = 20.0


@pytest.fixture(scope="module")
def triode() -> Tuple[object, List[Dict]]:
    return quick_triode("12AU7")


def _short_scan(points: List[Dict]) -> List[Dict]:
    return [p for p in points if p["ua"] <= REAL_UB + SCAN_PAST_SUPPLY_V]


def _engine(points: List[Dict],
            model: Optional[object] = None) -> AmplifierEngine:
    engine = AmplifierEngine()
    engine.set_data(points, series_labels={}, srk=None, is_triode=True,
                    series_models={0: model} if model is not None else None)
    return engine


def _pair(**overrides: object) -> AmpParams:
    fields: Dict[str, object] = dict(
        circuit=CIRCUIT_PP, ub=REAL_UB, ug1_bias=REAL_BIAS,
        pp_raa=REAL_RAA, pp_ra_dc=0.0, half_swing=5.0,
        hd_method=HD_METHOD_5POINT, series_id=0,
        sources=[SOURCE_MEASUREMENTS], pa_max=NO_PA_LIMIT_W)
    fields.update(overrides)
    return AmpParams(**fields)


def _notices(result: object) -> List[Dict]:
    return [w for source in result.per_source.values()
            for w in source.warnings
            if w["code"] == WARN_PP_ANODE_BEYOND_SCAN]


class TestAnalysis:

    @pytest.mark.parametrize("method", (
        HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV))
    def test_curves_and_model_give_one_pair(self, triode, method: str) -> None:
        model, points = triode
        by_curves = _engine(points).analyze(_pair(hd_method=method))
        by_model = _engine(points, model).analyze(
            _pair(hd_method=HD_METHOD_DFT))
        assert by_curves.pp_dist["method"] in PP_COMPOSITE_METHODS
        assert by_curves.pp_dist["pout_mw"] == pytest.approx(
            by_model.pp_dist["pout_mw"], rel=0.05)
        assert by_curves.pp_dist["iq_per_tube"] == pytest.approx(
            by_model.pp_dist["iq_per_tube"], rel=0.02)

    def test_the_plotted_composite_is_the_one_analysed(self, triode) -> None:
        _model, points = triode
        result = _engine(points).analyze(_pair())
        assert result.working_line.pp_composite == stage_composite(
            points, None, result.load_line, ug1_bias=REAL_BIAS)
        assert "ua_a" in result.working_line.pp_composite[0]

    def test_inside_the_scan_nothing_is_said(self, triode) -> None:
        _model, points = triode
        # a swing that takes in a measured level on each side of the bias
        # (the levels stand 2 V apart): one of a single step gives a pair
        # no figures at all
        result = _engine(points).analyze(_pair(half_swing=3.0))
        assert result.pp_dist["anode_beyond_scan_v"] == 0.0
        assert _notices(result) == []

    @pytest.mark.parametrize("method", (
        HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV))
    def test_anodes_beyond_the_scan_are_announced(
        self, triode, method: str,
    ) -> None:
        _model, points = triode
        result = _engine(_short_scan(points)).analyze(
            _pair(half_swing=6.0, hd_method=method))
        dist = result.pp_dist
        assert dist["anode_beyond_scan_significant"] is True
        notices = _notices(result)
        assert len(notices) == 1
        assert notices[0]["volts"] == f"{dist['anode_beyond_scan_v']:.0f}"
        assert notices[0]["pct"] == (
            f"{100.0 * dist['anode_beyond_scan_fraction']:.0f}")
        assert float(notices[0]["volts"]) > 10.0
        assert notices[0]["volts"] != notices[0]["pct"]

    def test_numbers_from_the_model_carry_none(self, triode) -> None:
        model, points = triode
        result = _engine(_short_scan(points), model).analyze(
            _pair(half_swing=6.0, hd_method=HD_METHOD_DFT))
        assert result.pp_dist is not None
        assert _notices(result) == []

    def test_the_notice_reads_as_a_sentence(self) -> None:
        from app.amplifier_report import warning_text
        text = warning_text({"code": WARN_PP_ANODE_BEYOND_SCAN,
                             "volts": "37", "pct": "12"})
        assert "37" in text and "12" in text and len(text) > 60
        assert WARN_PP_ANODE_BEYOND_SCAN not in text and "%{" not in text


class TestOptimizer:

    @staticmethod
    def _constraints(**overrides: object) -> OptimizerConstraints:
        fields: Dict[str, object] = dict(
            circuit=CIRCUIT_PP, pp_raa=REAL_RAA, pp_ra_dc=0.0,
            pa_max_w=NO_PA_LIMIT_W, hd_method=HD_METHOD_5POINT,
            ug1_range=(-10.0, -6.0), ug1_steps=3,
            ra_range=(20.0, 40.0), ra_steps=3, swing_steps=3)
        fields.update(overrides)
        return OptimizerConstraints(**fields)

    @staticmethod
    def _codes(result: object) -> Set[str]:
        codes = set(result.warnings)
        if result.warning:
            codes.add(result.warning)
        return codes

    @staticmethod
    def _count_builds(monkeypatch) -> Dict[str, int]:
        """Who builds measured surfaces: the caller (once per run) or
        the composite itself (once per evaluation, when none came)."""
        built = {"by_the_run": 0, "per_evaluation": 0}
        real = pair_composite.build_pair_surfaces

        def by_the_run(*args, **kwargs):
            built["by_the_run"] += 1
            return real(*args, **kwargs)

        def per_evaluation(*args, **kwargs):
            built["per_evaluation"] += 1
            return real(*args, **kwargs)

        monkeypatch.setattr(optimizer_point, "build_pair_surfaces", by_the_run)
        monkeypatch.setattr(pair_composite, "build_pair_surfaces", per_evaluation)
        return built

    def test_a_run_builds_the_surfaces_once(self, triode, monkeypatch) -> None:
        _model, points = triode
        built = self._count_builds(monkeypatch)
        result = optimizer.optimize_pp(
            points, ub=REAL_UB, constraints=self._constraints())
        assert len(result.grid_points) > 9          # grid and swing sweep
        assert built == {"by_the_run": 1, "per_evaluation": 0}

    def test_refinement_builds_them_once_whatever_it_varies(
        self, triode, monkeypatch,
    ) -> None:
        _model, points = triode
        constraints = self._constraints(ub_range=(230.0, 270.0), ub_steps=2)
        best = optimizer.optimize_pp(
            points, ub=REAL_UB, constraints=constraints).best
        built = self._count_builds(monkeypatch)
        refined = optimizer.refine_optimum(best, points, None, constraints)
        assert refined is not None
        assert built == {"by_the_run": 1, "per_evaluation": 0}

    def test_neither_phase_drives_a_tube_past_its_cathode(self, triode) -> None:
        """Curves of a grid above its cathode (the files of other testers): a
        single tube is driven up to the cathode and no further, and a pair went
        to the last level there was."""
        model, _points = triode
        driven = model.generate_scan(ScanGrid(
            ua=(0, 300, 10), ug1=(-20, 6, 2), uh=12.6, ih=0.15))
        constraints = self._constraints(target=OPT_TARGET_MAX_POUT)
        result = optimizer.optimize_pp(driven, ub=REAL_UB, constraints=constraints)
        refined = optimizer.refine_optimum(result.best, driven, None, constraints)
        assert max(p.ug1 + p.half_swing
                   for p in (*result.grid_points, refined)) <= EXACT
        # (the scene: the curves would carry the pair past it)
        assert pp_distortion(driven, build_stage_load_line(
            CIRCUIT_PP, REAL_UB, REAL_RAA), REAL_BIAS)["half_swing"] > -REAL_BIAS + 1.0

    def test_the_optimum_is_the_pair_the_model_computes(self, triode) -> None:
        model, points = triode
        best = optimizer.optimize_pp(
            points, ub=REAL_UB, constraints=self._constraints()).best
        line = build_stage_load_line(CIRCUIT_PP, best.ub, best.ra)
        by_model = compute_distortion_dft_pp(
            model, line, ug1_bias=best.ug1, half_swing=best.half_swing,
            ug2=0.0)
        assert best.pout_mw == pytest.approx(by_model["pout_mw"], rel=0.07)

    # One class-A stage driven as far as it was measured: at the peaks
    # the idle tube still conducts, with its anode fifty-odd volts above
    # the supply — where the scan of this tube (to 300 V) has ended.
    _CLASS_A: Dict[str, object] = dict(
        ug1_range=(REAL_BIAS, REAL_BIAS), ug1_steps=1,
        ra_range=(REAL_RAA, REAL_RAA), ra_steps=1, swing_steps=1)

    def _at_the_optimum(self, points: List[Dict], result: object) -> Dict:
        best = result.best
        line = build_stage_load_line(CIRCUIT_PP, best.ub, best.ra)
        return pp_distortion(points, line, best.ug1,
                             half_swing=best.half_swing or None)

    def test_an_optimum_beyond_the_scan_is_announced(self, triode) -> None:
        _model, points = triode
        # the load field of the panel holds another value than the one
        # the search settles on: the notice belongs to the optimum
        on_the_panel = 10.0
        result = optimizer.optimize_pp(
            points, ub=REAL_UB, constraints=self._constraints(
                pp_raa=on_the_panel, **self._CLASS_A))
        assert result.best.ra == REAL_RAA
        at_best = self._at_the_optimum(points, result)
        assert at_best["anode_beyond_scan_significant"] is True
        assert at_best["anode_beyond_scan_v"] > 5.0
        assert OPT_WARN_PP_ANODE_BEYOND_SCAN in self._codes(result)
        elsewhere = pp_distortion(
            points, build_stage_load_line(CIRCUIT_PP, REAL_UB, on_the_panel),
            result.best.ug1, half_swing=result.best.half_swing or None)
        assert elsewhere["anode_beyond_scan_significant"] is False

    def test_an_optimum_inside_the_scan_is_left_alone(self, triode) -> None:
        """The same stage, the tube scanned to twice the supply."""
        model, _points = triode
        scanned_far = model.generate_scan(ScanGrid(
            ua=(0, 2 * REAL_UB, 10), ug1=(-20, 0, 2), uh=12.6, ih=0.15))
        result = optimizer.optimize_pp(
            scanned_far, ub=REAL_UB,
            constraints=self._constraints(**self._CLASS_A))
        assert self._at_the_optimum(
            scanned_far, result)["anode_beyond_scan_v"] == 0.0
        assert OPT_WARN_PP_ANODE_BEYOND_SCAN not in self._codes(result)

    def test_far_beyond_with_the_idle_tube_cut_off_is_not_a_notice(
        self, triode,
    ) -> None:
        """The most power is where the anodes swing furthest — and there
        the idle tube carries nothing: what is read past its scan is no
        share of the signal worth a notice."""
        _model, points = triode
        short = _short_scan(points)
        result = optimizer.optimize_pp(
            short, ub=REAL_UB, constraints=self._constraints(target=OPT_TARGET_MAX_POUT))
        at_best = self._at_the_optimum(short, result)
        assert at_best["anode_beyond_scan_v"] > 50.0
        assert at_best["anode_beyond_scan_significant"] is False
        assert OPT_WARN_PP_ANODE_BEYOND_SCAN not in self._codes(result)

    def test_an_optimum_from_the_model_is_not_read_off_the_curves(
        self, triode,
    ) -> None:
        model, points = triode
        result = optimizer.optimize_pp(
            points, ub=REAL_UB, model=model,
            constraints=self._constraints(
                hd_method=HD_METHOD_DFT, **self._CLASS_A))
        assert result.best is not None
        assert OPT_WARN_PP_ANODE_BEYOND_SCAN not in self._codes(result)


class TestAScanThatEndsBelowTheSwing:
    """The anode that rises stands a hundred volts past the end of the scan,
    where the tube its grid all but shuts carries tens of milliamperes. Read
    along the slope its curve ends with it carried none: a pair of EL84 as
    triodes gave a quarter more power and six times the distortion."""

    @staticmethod
    def _pair(top: int, ub: float, raa: float) -> Dict:
        model, _points = quick_pentode("EL84")
        points = [{"ua": float(ua), "ug1": float(level), "ug2": float(ua),
                   "ia": round(max(float(model.ia(ua, level, ua)), 0.0), 2)}
                  for level in range(-24, 1) for ua in range(10, top + 1, 10)]
        got = pp_distortion(points, build_stage_load_line(CIRCUIT_PP, ub, raa),
                            -9.0, half_swing=8.0)
        assert got is not None
        return got

    @pytest.mark.parametrize("ub, raa", [(281.0, 5.9), (281.0, 10.0), (250.0, 5.9)])
    def test_it_gives_what_one_that_goes_on_does(self, ub: float, raa: float) -> None:
        cut, whole = self._pair(300, ub, raa), self._pair(500, ub, raa)
        assert whole["anode_beyond_scan_v"] == 0.0 < cut["anode_beyond_scan_v"]
        assert cut["pout_mw"] == pytest.approx(whole["pout_mw"], rel=0.04)
        assert cut["thd"] == pytest.approx(whole["thd"], abs=0.5)
        assert stage_class(cut[KEY_CUT_OFF_SHARE]) == stage_class(whole[KEY_CUT_OFF_SHARE])
        # told, and trusted: it is read off curves that were measured
        assert cut["anode_beyond_scan_fraction"] > cut[KEY_GUESSED_SHARE]
        assert figures_not_to_trust(cut) == ""
