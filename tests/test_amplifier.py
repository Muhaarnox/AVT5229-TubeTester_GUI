"""Tests for amplifier analysis module.

Uses tube_sim.py for realistic test data generation
based on Koren tube models from tube_params.json.
"""

import dataclasses
import math
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional

import numpy as np
import pytest

# Paths anchored to the repo, not CWD — a pytest run
# from another folder must not FileNotFoundError.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]

from lm19.amplifier import (
    KEY_GRID_CATHODE,
    ResistiveLoadLine, TransformerLoadLine,
    CathodeFollowerLoadLine, PushPullLoadLine,
    find_intersections, find_intersections_model, interp_intersection,
    compute_distortion, compute_distortion_chebyshev, compute_distortion_dft,
    compute_imd,
    compute_headroom,
    sweep_amplitude, sweep_ra,
    compute_stage_params,
    _compare_srk, SRK_DIVERGENCE_THRESHOLD_PCT,
    composite_characteristic, pp_distortion, sweep_pp_amplitude,
    select_analysis_points, get_available_series,
    _numerical_gm_ra,
    compute_pg2,
    compute_nfb_effect,
    ul_screen_voltage,
    model_gm_ra,
    compute_pa_avg,
)
from lm19.amplifier.constants import (
    CIRCUIT_PP,
    CIRCUIT_SE,
    HD_METHOD_5POINT,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_DFT,
    KEY_SWING_REACH,
    LIMIT_CURVE_ENDS,
    LIMIT_CUTOFF,
    LIMIT_DATA,
    LIMIT_GRID_CURRENT,
    SRK_CHECK_DIVERGENCE,
    SRK_CHECK_OK,
    STAGE_CLASS_A,
    STAGE_CLASS_AB,
    STAGE_CLASS_B,
)
from lm19.amplifier.distortion import cut_off_below
from lm19.amp_engine import AmplifierEngine, AmpParams
from lm19.analysis import grid_levels
from lm19.constants import MAX_SANE_THD_PCT, SOURCE_MEASUREMENTS, TOPOLOGY_PENTODE
from lm19.tube_sim import (
    load_model, quick_triode, quick_pentode, ScanGrid,
    PENTODE_PRESETS,
)
from tests._fixtures import LawTriode, make_triode_points, noisy, screen_current, stage_of, tapped


# ---------------------------------------------------------------
# The stages the figures are held to
# ---------------------------------------------------------------

class _Stage(NamedTuple):
    """A tube with its scan, in a stage with a resistor in the anode."""
    model: Any
    points: List[Dict]
    ub: float
    ra: float
    bias: float
    ug2: float = 0.0

    @property
    def line(self) -> ResistiveLoadLine:
        return ResistiveLoadLine(self.ub, self.ra)

    @property
    def crossings(self) -> List[Dict]:
        return find_intersections(self.points, self.line)

    def by_hand(self, swing: float, ra: Optional[float] = None,
                bias: Optional[float] = None) -> Dict[str, float]:
        return stage_of(self.model, self.ub, self.ra if ra is None else ra,
                        self.bias if bias is None else bias, swing, self.ug2)


def _stages() -> Dict[str, _Stage]:
    """Scans a real one can be: the grid every half a volt, the anode every
    5 V (an ECC83: every 10)."""
    law, el84 = LawTriode(), load_model("EL84")
    ecc83, ecc83_scan = quick_triode("12AX7")
    return {
        "6SN7": _Stage(law, make_triode_points(n_ua=79), 250.0, 10.0, -5.5),
        "ECC83": _Stage(ecc83, ecc83_scan, 250.0, 100.0, -2.0),
        "EL84": _Stage(el84, el84.generate_scan(ScanGrid(
            ua=(0, 300, 5), ug1=(-15, 0, 0.5), ug2=(250, 250, 1), uh=6.3, ih=0.76)),
            300.0, 5.0, -7.5, 250.0),
    }


STAGES = _stages()


# ---------------------------------------------------------------
# LoadLine
# ---------------------------------------------------------------

class TestResistiveLoadLine:
    def test_ia_at_ua_basic(self):
        ll = ResistiveLoadLine(ub=250, ra=5.0)
        assert ll.ia_at_ua(0) == 50.0
        assert ll.ia_at_ua(250) == 0.0
        assert ll.ia_at_ua(125) == 25.0

    def test_ia_at_ua_zero_ra(self):
        ll = ResistiveLoadLine(ub=250, ra=0)
        assert ll.ia_at_ua(100) == 0.0

    def test_endpoints(self):
        ll = ResistiveLoadLine(ub=300, ra=10.0)
        (ua0, ia0), (ua1, ia1) = ll.endpoints()
        assert (ua0, ia0) == (0.0, 30.0)
        assert (ua1, ia1) == (300.0, 0.0)


# ---------------------------------------------------------------
# Interpolation
# ---------------------------------------------------------------

class TestInterpIntersection:

    @pytest.mark.parametrize("crossings, read", [
        ([], None), ([(-4.0, 200.0, 2.0)], (200.0, 2.0)),
        ([(-4.0, 200.0, 2.0), (-2.0, 180.0, 4.0)], (190.0, 3.0))],
        ids=["none", "one is taken as it stands", "two are read between"])
    def test_of_few_crossings(self, crossings, read):
        """At -3 V. With three and more -- test_rest_point_beyond_the_scan.py."""
        found = interp_intersection(
            [{"ug1": ug1, "ua": ua, "ia": ia} for ug1, ua, ia in crossings], -3.0)
        assert (None if found is None else (found["ua"], found["ia"])) == (
            None if read is None else pytest.approx(read))


# ---------------------------------------------------------------
# Distortion
# ---------------------------------------------------------------

class TestDistortion:

    @pytest.mark.parametrize("name, hd2, hd3", [
        ("6SN7", 0.03, 0.03), ("ECC83", 0.15, 0.1), ("EL84", 4.2, 1.2)])
    def test_five_ordinates_of_a_stage(self, name, hd2, hd3):
        """The rest point and the power are those of the stage; of the
        harmonics five ordinates tell the second and the third, the pentode
        driven into its knee has more, and they leak into both."""
        stage = STAGES[name]
        read = compute_distortion(stage.crossings, ug1_bias=stage.bias)
        wanted = stage.by_hand(read["half_swing"])
        assert read["ia_0"] == pytest.approx(wanted["ia_0"], rel=0.002)
        assert read["pout_mw"] == pytest.approx(wanted["pout_mw"], rel=0.005)
        assert read["hd2"] == pytest.approx(wanted["hd2"], abs=hd2)
        assert read["hd3"] == pytest.approx(wanted["hd3"], abs=hd3)
        assert read["thd"] == pytest.approx(math.hypot(read["hd2"], read["hd3"]))

    def test_a_swing_between_the_levels_is_read_between_them(self):
        stage = STAGES["ECC83"]
        read = compute_distortion(stage.crossings, ug1_bias=-2.0, half_swing=0.8)
        assert read["interpolated"] is True
        assert read["half_swing"] == pytest.approx(0.8)
        assert read["pout_mw"] == pytest.approx(stage.by_hand(0.8)["pout_mw"], rel=0.02)

    def test_one_level_gives_no_figures(self):
        one = [p for p in STAGES["ECC83"].points if p["ug1"] == -2.0]
        assert compute_distortion(find_intersections(one, STAGES["ECC83"].line)) is None


class TestDistortionGuards:
    def test_manual_swing_is_clamped_to_data_range(self):
        isects = [
            {"ug1": -5.0, "ua": 250.0, "ia": 1.0},
            {"ug1": -4.0, "ua": 220.0, "ia": 4.0},
            {"ug1": -3.0, "ua": 190.0, "ia": 8.0},
            {"ug1": -2.0, "ua": 160.0, "ia": 12.0},
        ]
        result = compute_distortion(isects, ug1_bias=-3.5, half_swing=5.0)
        assert result is not None
        assert result["manual_swing_clamped"] is True
        assert result["half_swing"] <= 1.5 + 1e-9
        assert result["ia_0"] >= 0.0
        assert result["i_min"] >= 0.0

    def test_negative_currents_in_range_do_not_crash(self):
        # Dense Ug1 grid (8 levels, 0.5V step) so half_swing=1.0V at
        # bias=-3.5 captures 4-5 curves inside swing window — passes
        # MIN_CURVES_IN_SWING guard. Test focus: tolerate Ia<0 robustly.
        isects = [
            {"ug1": -5.0, "ua": 260.0, "ia": -1.0},
            {"ug1": -4.5, "ua": 245.0, "ia": 0.5},
            {"ug1": -4.0, "ua": 230.0, "ia": 2.0},
            {"ug1": -3.5, "ua": 215.0, "ia": 4.0},
            {"ug1": -3.0, "ua": 200.0, "ia": 6.0},
            {"ug1": -2.5, "ua": 185.0, "ia": 8.0},
            {"ug1": -2.0, "ua": 170.0, "ia": 10.0},
        ]
        result = compute_distortion(isects, ug1_bias=-3.5, half_swing=1.0)
        assert result is not None

    def test_negative_currents_with_clamped_manual_swing_return_none(self):
        isects = [
            {"ug1": -5.0, "ua": 260.0, "ia": -1.0},
            {"ug1": -4.0, "ua": 230.0, "ia": 2.0},
            {"ug1": -3.0, "ua": 200.0, "ia": 6.0},
            {"ug1": -2.0, "ua": 170.0, "ia": 10.0},
        ]
        # Requested swing exceeds available data -> clamped branch should reject non-physical currents.
        result = compute_distortion(isects, ug1_bias=-3.5, half_swing=5.0)
        assert result is None

    def test_rejects_insufficient_signal_near_cutoff(self):
        """Near cutoff with negligible Ia swing → None (b1 too small)."""
        isects = [
            {"ug1": -8.0, "ua": 250.0, "ia": 0.0},
            {"ug1": -7.0, "ua": 250.0, "ia": 0.0},
            {"ug1": -6.0, "ua": 250.0, "ia": 0.0},
            {"ug1": -5.0, "ua": 250.0, "ia": 0.01},
            {"ug1": -4.0, "ua": 249.9, "ia": 0.02},
        ]
        result = compute_distortion(isects, ug1_bias=-6.0)
        assert result is None


class TestDiagnoseDistortion:
    """Cover all DIST_ERR_* return paths of diagnose_distortion()."""

    def _good_isects(self):
        return [
            {"ug1": -5.0, "ua": 250.0, "ia": 1.0},
            {"ug1": -4.0, "ua": 220.0, "ia": 4.0},
            {"ug1": -3.0, "ua": 190.0, "ia": 8.0},
            {"ug1": -2.0, "ua": 160.0, "ia": 12.0},
        ]

    def test_few_intersections(self):
        from lm19.amplifier import (
            diagnose_distortion, DIST_ERR_FEW_INTERSECTIONS,
        )
        isects = [
            {"ug1": -5.0, "ua": 250.0, "ia": 1.0},
            {"ug1": -4.0, "ua": 220.0, "ia": 4.0},
        ]
        assert diagnose_distortion(isects, ug1_bias=-4.5) == DIST_ERR_FEW_INTERSECTIONS

    def test_bias_outside_data(self):
        from lm19.amplifier import (
            diagnose_distortion, DIST_ERR_BIAS_OUTSIDE,
        )
        # Data ug1 ∈ [-5, -2]. ("-7.3 V is too close to the edge of the levels
        # -12 ... -8 V" said one place of the program, "outside them" another.)
        for bias in (-20.0, -5.2, -1.8):
            assert diagnose_distortion(self._good_isects(), ug1_bias=bias) == DIST_ERR_BIAS_OUTSIDE

    def test_bias_at_data_edge(self):
        from lm19.amplifier import (
            diagnose_distortion, DIST_ERR_BIAS_AT_EDGE,
        )
        # Bias at very edge → no auto-swing room
        # (a level reads a few hundredths beside its setting)
        for bias in (-5.0, -5.1, -1.9):
            assert diagnose_distortion(self._good_isects(), ug1_bias=bias) == DIST_ERR_BIAS_AT_EDGE

    @pytest.mark.parametrize("bias, reason", [(-1.0, "DIST_ERR_BIAS_AT_EDGE"), (-0.8, "DIST_ERR_BIAS_OUTSIDE")])
    def test_the_last_level_of_a_follower_is_not_outside_them(self, bias, reason):
        """"The bias -1.0 V is outside the levels -11.0 ... -1.0 V": the last of
        them, read at -1.05 V, stood at a drive of -3 V."""
        from lm19 import amplifier
        isects = [{"ug1": drive, KEY_GRID_CATHODE: grid, "ua": ua, "ia": ia} for grid, drive, ua, ia in (
            (-11.05, -170.0, 290.0, 0.5), (-7.05, -110.0, 230.0, 4.0), (-4.05, -55.0, 180.0, 8.0),
            (-1.05, -3.0, 125.0, 12.0))]
        assert amplifier.diagnose_distortion(isects, ug1_bias=bias) == getattr(amplifier, reason)

    def test_unknown_when_inputs_pass(self):
        from lm19.amplifier import (
            diagnose_distortion, DIST_ERR_UNKNOWN,
        )
        # Inputs all valid → diagnostic returns "unknown"
        assert diagnose_distortion(self._good_isects(), ug1_bias=-3.5) == DIST_ERR_UNKNOWN

    def test_diagnose_matches_compute_distortion_failure(self):
        """When compute_distortion returns None, diagnose returns a
        non-empty error code (success would not call diagnose)."""
        from lm19.amplifier import diagnose_distortion
        # Bias outside → compute_distortion returns None, diagnose explains
        result = compute_distortion(self._good_isects(), ug1_bias=-20.0)
        assert result is None
        code = diagnose_distortion(self._good_isects(), ug1_bias=-20.0)
        assert code != ""

    def test_diagnose_few_isects_matches_compute(self):
        from lm19.amplifier import (
            diagnose_distortion, DIST_ERR_FEW_INTERSECTIONS,
        )
        thin = [
            {"ug1": -5.0, "ua": 250.0, "ia": 1.0},
            {"ug1": -4.0, "ua": 220.0, "ia": 4.0},
        ]
        assert compute_distortion(thin, ug1_bias=-4.5) is None
        assert diagnose_distortion(thin, ug1_bias=-4.5) == DIST_ERR_FEW_INTERSECTIONS


class TestFivePointSparseDataRejection:
    """5-point rejects swing windows with too few measured Ug1 curves
    to detect curvature. Without this guard, sample points become
    linear interpolations between the same 2 data lines → fake
    near-zero THD."""

    def _dense_isects(self, n_levels=10, ug1_min=-10.0, ug1_max=-1.0):
        """Linear-current intersections at uniform Ug1 spacing."""
        step = (ug1_max - ug1_min) / (n_levels - 1)
        return [
            {
                "ug1": ug1_min + i * step,
                "ua": 250.0 - 10 * i,
                "ia": 1.0 + 1.0 * i,
            }
            for i in range(n_levels)
        ]

    def test_rejects_only_2_curves_in_swing(self):
        """Manual swing covering only 2 Ug1 curves → None."""
        # 4 Ug1 levels, 1V apart. Manual swing 0.7V at bias=-3.5 covers
        # window [-4.2, -2.8] which includes only -4 and -3 (2 curves).
        isects = [
            {"ug1": -5.0, "ua": 250.0, "ia": 1.0},
            {"ug1": -4.0, "ua": 220.0, "ia": 4.0},
            {"ug1": -3.0, "ua": 190.0, "ia": 8.0},
            {"ug1": -2.0, "ua": 160.0, "ia": 12.0},
        ]
        assert compute_distortion(isects, ug1_bias=-3.5, half_swing=0.7) is None

    def test_strictly_inside_guard_defense_in_depth(self):
        """Where the count of curves marginally passes, the curve strictly
        inside is there by itself (the middle one): that guard is the second
        line, not the first."""
        isects = [
            {"ug1": -4.0, "ua": 250.0, "ia": 1.0},
            {"ug1": -3.0, "ua": 220.0, "ia": 4.0},
            {"ug1": -2.0, "ua": 190.0, "ia": 8.0},
        ]
        # 3 curves, swing exactly at edges → middle curve is strictly inside
        # (open interval) → both guards pass → result is valid.
        result = compute_distortion(isects, ug1_bias=-3.0, half_swing=1.0)
        assert result is not None

    def test_accepts_dense_5_curves_in_swing(self):
        """5 curves in swing window with curvature → passes both guards."""
        isects = self._dense_isects(n_levels=10)  # 1V step
        # Bias=-5.5, swing=2.5 → window [-8.0, -3.0]. 6 curves inside,
        # 5 strictly inside (-7,-6,-5,-4) plus -8/-3 at edges.
        result = compute_distortion(isects, ug1_bias=-5.5, half_swing=2.5)
        assert result is not None

    def test_accepts_auto_swing_dense_data(self):
        """Auto swing on dense uniform data — easy case, must pass."""
        isects = self._dense_isects(n_levels=10)
        result = compute_distortion(isects, ug1_bias=None)
        assert result is not None

    def test_diagnose_returns_sparse_data_code(self):
        """diagnose_distortion reports the specific cause."""
        from lm19.amplifier import diagnose_distortion, DIST_ERR_SPARSE_DATA
        isects = [
            {"ug1": -5.0, "ua": 250.0, "ia": 1.0},
            {"ug1": -4.0, "ua": 220.0, "ia": 4.0},
            {"ug1": -3.0, "ua": 190.0, "ia": 8.0},
            {"ug1": -2.0, "ua": 160.0, "ia": 12.0},
        ]
        # Same bias/swing that fails compute_distortion above
        code = diagnose_distortion(isects, ug1_bias=-3.5, half_swing=0.7)
        assert code == DIST_ERR_SPARSE_DATA

    def test_real_6p1p_no_thd_zero_at_narrow_swing(self):
        """Real 6P1P pentode: swing=0.4V at bias=-7 must return None.
        Without the sparse-data guard, 5-point returned a fake
        THD ≈ 0.07% on this slice."""
        import json
        from lm19.amplifier import (
            ResistiveLoadLine, find_intersections,
        )
        with open(_PROJECT_ROOT / "tests/spice_test_data/converted/pentode_6P1P_real.json") as f:
            pts = json.load(f)["points"]
        ll = ResistiveLoadLine(ub=250.0, ra=12.0)
        isects = find_intersections(pts, ll, ug2_filter=99.0)
        # Bias=-7 with swing 0.4V → only Ug1=-7 in window (data step ~1V)
        result = compute_distortion(isects, ug1_bias=-7.0, half_swing=0.4)
        assert result is None, "5-point should reject sparse swing on 6P1P"

    def test_real_6p1p_accepts_wide_swing(self):
        """Same data + bias, wider swing → passes the sparse-data guard."""
        import json
        from lm19.amplifier import (
            ResistiveLoadLine, find_intersections,
        )
        from lm19.constants import MAX_SANE_THD_PCT
        with open(_PROJECT_ROOT / "tests/spice_test_data/converted/pentode_6P1P_real.json") as f:
            pts = json.load(f)["points"]
        ll = ResistiveLoadLine(ub=250.0, ra=12.0)
        isects = find_intersections(pts, ll, ug2_filter=99.0)
        # Wider swing covers ≥3 Ug1 curves
        result = compute_distortion(isects, ug1_bias=-10.0, half_swing=3.0)
        assert result is not None
        # Sanity: real THD on 6P1P should be measurable at this bias
        assert 0.1 < result["thd"] < MAX_SANE_THD_PCT


class TestIMD:
    def test_imd_too_few_points(self):
        isects = [
            {"ug1": -4.0, "ua": 200, "ia": 2.0},
            {"ug1": -3.0, "ua": 190, "ia": 3.0},
        ]
        assert compute_imd(isects) is None


# ---------------------------------------------------------------
# Headroom
# ---------------------------------------------------------------

class TestHeadroom:
    """How far the grid may be driven either way, and what stops it."""

    @pytest.mark.parametrize("ub, bias, down, up", [
        (250.0, -5.5, (4.5, LIMIT_DATA), (4.5, LIMIT_DATA)),
        (150.0, -4.0, (3.39, LIMIT_CUTOFF), (3.0, LIMIT_DATA)),
        (150.0, -6.0, (1.4, LIMIT_CUTOFF), (5.0, LIMIT_DATA))],
        ids=["the levels on both sides", "a cutoff farther than the levels",
             "a cutoff near the bias"])
    def test_the_triode(self, ub, bias, down, up):
        """At 150 V the tube is cut off at -7.4 V, whatever levels the scan
        has below: they stood at 6 V as the reach once, for 3.4."""
        crossings = find_intersections(make_triode_points(), ResistiveLoadLine(ub, 10.0))
        assert min(p["ug1"] for p in crossings) == -10.0
        headroom = compute_headroom(crossings, ug1_bias=bias)
        assert (headroom["swing_neg"], headroom["clip_neg"]) == (pytest.approx(down[0], abs=0.01), down[1])
        assert (headroom["swing_pos"], headroom["clip_pos"]) == (pytest.approx(up[0]), up[1])
        assert headroom["max_swing"] == min(headroom["swing_neg"], headroom["swing_pos"])
        # a sweep goes past the cutoff, as far as the levels do
        assert headroom[KEY_SWING_REACH] == pytest.approx(min(bias + 10.0, up[0]))

    @pytest.mark.parametrize("cut, sides", [
        # the anode voltage of the scan ends before the deeper curves come to
        # the line, a limit of the card before the hotter ones do
        (lambda p: p["ua"] <= 200.0 or p["ug1"] > -7.8, (LIMIT_CURVE_ENDS, LIMIT_DATA)),
        (lambda p: p["ua"] <= 60.0 or p["ug1"] < -2.8, (LIMIT_DATA, LIMIT_CURVE_ENDS)),
        (lambda p: True, (LIMIT_DATA, LIMIT_DATA))],
        ids=["the deeper levels", "the hotter levels", "no other level"])
    def test_a_level_whose_curve_ends_before_the_line(self, cut, sides):
        """"The end of the measured levels" sent the user for the levels he
        had measured."""
        points = [p for p in make_triode_points() if cut(p)]
        line = ResistiveLoadLine(250.0, 10.0)
        crossings = find_intersections(points, line)
        headroom = compute_headroom(crossings, ug1_bias=-5.5, levels=grid_levels(points))
        assert (headroom["clip_neg"], headroom["clip_pos"]) == sides
        # and so does the panel, which hands its levels over
        engine = AmplifierEngine()
        engine.set_data([dict(p, series_id=0) for p in points], is_triode=True)
        stage = AmpParams(circuit=CIRCUIT_SE, ub=250.0, ra=10.0, ug1_bias=-5.5, series_id=0)
        source = engine.analyze(stage).per_source[SOURCE_MEASUREMENTS]
        assert (source.headroom["clip_neg"], source.headroom["clip_pos"]) == sides
        pair = engine.analyze(dataclasses.replace(stage, circuit=CIRCUIT_PP, pp_raa=40.0))
        assert pair.per_source[SOURCE_MEASUREMENTS].headroom["clip_pos"] == sides[1]

    def test_the_grid_meets_the_cathode(self):
        """A scan up to 0 V ends where the grid starts to draw current."""
        headroom = compute_headroom(STAGES["EL84"].crossings, ug1_bias=-7.5)
        assert (headroom["swing_pos"], headroom["clip_pos"]) == (
            pytest.approx(7.5), LIMIT_GRID_CURRENT)

    def test_the_cutoff_is_read_where_the_current_goes(self):
        """Between two levels the current dies away by shares: along a
        straight line it was found 0.4 V too far down, and the stage was
        called class A where it is cut off."""
        stage = STAGES["6SN7"]._replace(ub=150.0, bias=-6.0)
        line = ResistiveLoadLine(stage.ub, 10.0)

        def crossing(drive):
            at = find_intersections_model(stage.model, line, [drive])
            return at[0] if at else None

        crossings = [crossing(level) for level in (-9.0, -7.5, -6.0, -4.5, -3.0)]
        headroom = compute_headroom(crossings, ug1_bias=stage.bias, crossing=crossing)
        assert headroom["clip_neg"] == LIMIT_CUTOFF
        rest, gone = crossing(-6.0)["ia"], crossing(-6.0 - headroom["swing_neg"])["ia"]
        assert gone == pytest.approx(cut_off_below(rest), abs=1e-3)
        assert headroom["swing_neg"] < compute_headroom(crossings, ug1_bias=stage.bias)["swing_neg"]

    def test_a_single_crossing_gives_none(self):
        assert compute_headroom([{"ug1": -5.0, "ua": 200, "ia": 5.0}], ug1_bias=-5.0) is None


# ---------------------------------------------------------------
# Sweeps
# ---------------------------------------------------------------

class TestTheSweeps:
    """Every row of a sweep is a stage: it is held to the same stage worked
    out by hand. ``within`` -- how far a harmonic may stand from it, in
    percent of the fundamental: the spectrum of a model is exact, five
    ordinates tell the second and the third harmonic of a pentode in its
    knee only roughly."""

    STEPS = 6

    @staticmethod
    def _by(stage: _Stage, method: str) -> Dict:
        by_model = method == HD_METHOD_DFT
        return dict(hd_method=method, model=stage.model if by_model else None,
                    model_ug2=stage.ug2)

    def _check(self, rows, by_hand, within, left_out=1):
        assert len(rows) >= self.STEPS - left_out
        for row in rows:
            wanted = by_hand(row)
            for name in ("hd2", "hd3", "thd"):
                if row[name] is not None:
                    assert row[name] == pytest.approx(wanted[name], abs=within), (name, row)
            assert row["pout_mw"] == pytest.approx(wanted["pout_mw"], rel=0.005), row

    _BY_METHOD = pytest.mark.parametrize("name, method, within", [
        ("6SN7", HD_METHOD_5POINT, 0.03), ("6SN7", HD_METHOD_CHEBYSHEV, 0.03),
        ("6SN7", HD_METHOD_DFT, 0.001), ("EL84", HD_METHOD_5POINT, 4.5),
        ("EL84", HD_METHOD_CHEBYSHEV, 0.15), ("EL84", HD_METHOD_DFT, 0.001)])

    @_BY_METHOD
    def test_over_the_swing(self, name, method, within):
        stage = STAGES[name]
        rows = sweep_amplitude(stage.points, stage.line, ug1_bias=stage.bias,
                               steps=self.STEPS, **self._by(stage, method))
        self._check(rows, lambda row: stage.by_hand(row["half_swing"]), within)
        # as far as the levels of the scan go
        levels = [p["ug1"] for p in stage.crossings]
        reach = min(stage.bias - min(levels), max(levels) - stage.bias)
        assert rows[-1]["half_swing"] == pytest.approx(reach)

    @pytest.mark.parametrize("method", [HD_METHOD_5POINT, HD_METHOD_DFT])
    def test_past_the_cutoff(self, method):
        """At 150 V and -6 V the tube is cut off a volt and a half below the
        bias. The sweep goes on to the last level of the scan: what a stage
        driven past its cutoff does to the signal is what it is there for."""
        stage = STAGES["6SN7"]._replace(ub=150.0, bias=-6.0)
        rows = sweep_amplitude(stage.points, stage.line, ug1_bias=stage.bias, steps=8,
                               **self._by(stage, method))
        assert compute_headroom(stage.crossings, stage.bias)["max_swing"] == pytest.approx(1.4, abs=0.01)
        assert rows[-1]["half_swing"] == pytest.approx(4.0)
        for row in rows:
            wanted = stage.by_hand(row["half_swing"])
            assert row["pout_mw"] == pytest.approx(wanted["pout_mw"], rel=0.02)
        assert rows[-1]["thd"] > 2.0 * rows[2]["thd"]

    @_BY_METHOD
    def test_over_the_load(self, name, method, within):
        stage = STAGES[name]
        low, high = 0.4 * stage.ra, 1.6 * stage.ra
        rows = sweep_ra(stage.points, ub=stage.ub, ra_min=low, ra_max=high,
                        steps=self.STEPS, ug1_bias=stage.bias, **self._by(stage, method))
        assert [row["ra"] for row in rows] == pytest.approx(
            list(np.linspace(low, high, self.STEPS)))
        self._check(rows, lambda row: stage.by_hand(row["half_swing"], ra=row["ra"]), within)

    def test_five_ordinates_unless_told_otherwise(self):
        stage = STAGES["6SN7"]
        asked = dict(ub=stage.ub, ra_min=5.0, ra_max=20.0, steps=3, ug1_bias=stage.bias)
        assert sweep_ra(stage.points, **asked) == sweep_ra(
            stage.points, hd_method=HD_METHOD_5POINT, **asked)

    @pytest.mark.parametrize("method", [HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV, HD_METHOD_DFT])
    def test_no_bias_is_the_middle_of_the_levels(self, method):
        stage = STAGES["6SN7"]
        asked = dict(ub=stage.ub, ra_min=5.0, ra_max=20.0, steps=3, **self._by(stage, method))
        rows = sweep_ra(stage.points, **asked)
        assert len(rows) == 3
        assert rows == sweep_ra(stage.points, ug1_bias=-5.5, **asked)

    def test_one_screen_of_several(self):
        """The level asked for, as if it alone had been measured."""
        points = load_model("EL84").generate_scan(PENTODE_PRESETS["EL84_multi_ug2"])
        line = ResistiveLoadLine(ub=300, ra=5.0)
        rows = sweep_amplitude(points, line, ug1_bias=-7.0, ug2_filter=250.0, steps=4)
        assert rows and rows == sweep_amplitude(
            [p for p in points if p["ug2"] == 250.0], line, ug1_bias=-7.0, steps=4)


# ---------------------------------------------------------------
# HD4/HD5 propagation in sweeps and distortion
# ---------------------------------------------------------------

class TestTheFourthAndTheFifthHarmonic:

    @pytest.mark.parametrize("method, within", [
        (HD_METHOD_CHEBYSHEV, 0.03), (HD_METHOD_DFT, 0.001)])
    def test_the_rows_carry_them(self, method, within):
        stage = STAGES["6SN7"]
        for row in sweep_amplitude(stage.points, stage.line, ug1_bias=stage.bias, steps=4,
                                   hd_method=method, model=stage.model
                                   if method == HD_METHOD_DFT else None):
            wanted = stage.by_hand(row["half_swing"])
            assert (row["hd4"], row["hd5"]) == (
                pytest.approx(wanted["hd4"], abs=within), pytest.approx(wanted["hd5"], abs=within))

    def test_five_ordinates_have_none(self):
        """Not read is no figure of them, neither a zero nor a key that is missing."""
        stage = STAGES["6SN7"]
        assert "hd4" not in compute_distortion(stage.crossings, ug1_bias=stage.bias)
        pair = PushPullLoadLine(ub=250, ra_aa=8.0)
        for rows in (sweep_amplitude(stage.points, stage.line, ug1_bias=stage.bias, steps=3),
                     sweep_ra(stage.points, ub=250, ra_min=5.0, ra_max=20.0,
                              ug1_bias=stage.bias, steps=3),
                     sweep_pp_amplitude(stage.points, pair, ug1_bias=stage.bias, steps=3)):
            assert rows and {(row["hd4"], row["hd5"]) for row in rows} == {(None, None)}


# ---------------------------------------------------------------
# Stage parameters
# ---------------------------------------------------------------

class TestStageParams:

    def test_of_a_measured_srk(self):
        """S 2.2 mA/V and R 7.7 kOhm with 10 kOhm in the anode."""
        result = compute_stage_params(STAGES["6SN7"].crossings, STAGES["6SN7"].line,
                                      ug1_bias=-5.5, srk={"s": 2.2, "r": 7.7, "k": 17.0})
        parallel = 7.7 * 10.0 / (7.7 + 10.0)
        assert result["method"] == "srk"
        assert result["zout"] == pytest.approx(parallel)
        assert result["gain"] == pytest.approx(17.0 * 10.0 / (7.7 + 10.0))
        assert result["gain_db"] == pytest.approx(20.0 * math.log10(result["gain"]))

    @pytest.mark.parametrize("bias", [-7.5, -5.5, -3.0])
    def test_of_the_curves(self, bias):
        stage = STAGES["6SN7"]
        result = compute_stage_params(stage.crossings, stage.line, ug1_bias=bias,
                                      srk=None, points=stage.points)
        assert result["method"] == "numerical"
        wanted = stage.by_hand(1.0, bias=bias)
        assert {name: result[name] for name in ("gm", "ra", "gain", "zout")} == pytest.approx(
            {name: wanted[name] for name in ("gm", "ra", "gain", "zout")}, rel=0.01)

    def test_no_points_no_srk_returns_none(self):
        isects = [
            {"ug1": -4.0, "ua": 200, "ia": 2.0},
            {"ug1": -2.0, "ua": 180, "ia": 4.0},
        ]
        ll = ResistiveLoadLine(ub=250, ra=10.0)
        result = compute_stage_params(isects, ll, srk=None, points=None)
        assert result is None


# ---------------------------------------------------------------
# SRK cross-check integration
# ---------------------------------------------------------------

class TestSRKCrossCheck:
    """Integration tests for numerical-primary + SRK cross-check logic."""

    def _make_triode_fixture(self):
        """Return (points, load_line, intersections) for 12AU7."""
        _, pts = quick_triode("12AU7")
        ll = ResistiveLoadLine(ub=250, ra=10.0)
        isects = find_intersections(pts, ll)
        return pts, ll, isects

    def _make_cf_fixture(self):
        """Return (points, load_line, intersections) for CF 12AU7."""
        _, pts = quick_triode("12AU7")
        ll = CathodeFollowerLoadLine(ub=250, rk=10.0, rl=10.0)
        isects = find_intersections(pts, ll)
        return pts, ll, isects

    # ── SE: no SRK ──

    def test_se_no_srk_method_numerical(self):
        pts, ll, isects = self._make_triode_fixture()
        result = compute_stage_params(isects, ll, ug1_bias=-10.0, points=pts)
        assert result is not None
        assert result["method"] == "numerical"
        assert result["srk_check"] is None
        assert result["srk_divergence_pct"] is None

    # ── SE: SRK close to numerical → "ok" ──

    def test_se_srk_agrees_with_numerical(self):
        pts, ll, isects = self._make_triode_fixture()
        # First get numerical values to build matching SRK
        num = compute_stage_params(isects, ll, ug1_bias=-10.0, points=pts)
        srk = {"s": num["gm"], "r": num["ra"], "k": num["mu"]}
        result = compute_stage_params(
            isects, ll, ug1_bias=-10.0, srk=srk, points=pts,
        )
        assert result["method"] == "numerical"
        assert result["srk_check"] == SRK_CHECK_OK
        assert result["srk_divergence_pct"] < SRK_DIVERGENCE_THRESHOLD_PCT

    # ── SE: SRK diverges from numerical → "divergence" ──

    def test_se_srk_diverges_from_numerical(self):
        pts, ll, isects = self._make_triode_fixture()
        # Deliberately wrong SRK: 5× gm
        num = compute_stage_params(isects, ll, ug1_bias=-10.0, points=pts)
        srk = {"s": num["gm"] * 5.0, "r": num["ra"], "k": num["mu"]}
        result = compute_stage_params(
            isects, ll, ug1_bias=-10.0, srk=srk, points=pts,
        )
        assert result["method"] == "numerical"
        assert result["srk_check"] == SRK_CHECK_DIVERGENCE
        assert result["srk_divergence_pct"] > SRK_DIVERGENCE_THRESHOLD_PCT

    def test_se_divergence_uses_numerical_values(self):
        """Even when SRK diverges, result uses numerical gm/ra."""
        pts, ll, isects = self._make_triode_fixture()
        num = compute_stage_params(isects, ll, ug1_bias=-10.0, points=pts)
        srk = {"s": num["gm"] * 3.0, "r": num["ra"] * 3.0}
        result = compute_stage_params(
            isects, ll, ug1_bias=-10.0, srk=srk, points=pts,
        )
        assert result["gm"] == pytest.approx(num["gm"], rel=0.01)
        assert result["ra"] == pytest.approx(num["ra"], rel=0.01)

    # ── SE: only SRK, no points → fallback to SRK ──

    def test_se_srk_only_no_points_falls_back(self):
        _, ll, isects = self._make_triode_fixture()
        srk = {"s": 2.2, "r": 7.7, "k": 17.0}
        result = compute_stage_params(isects, ll, ug1_bias=-10.0, srk=srk)
        assert result is not None
        assert result["method"] == "srk"
        assert result["gm"] == 2.2
        assert result["ra"] == 7.7
        assert result["srk_check"] is None

    # ── SE: neither SRK nor points → None ──

    def test_se_no_srk_no_points_returns_none(self):
        _, ll, isects = self._make_triode_fixture()
        result = compute_stage_params(isects, ll, ug1_bias=-10.0)
        assert result is None

    # ── CF: no SRK ──

    def test_cf_no_srk_method_numerical(self):
        pts, ll, isects = self._make_cf_fixture()
        result = compute_stage_params(isects, ll, ug1_bias=-10.0, points=pts)
        assert result is not None
        assert result["method"] == "numerical"
        assert result["srk_check"] is None

    # ── CF: SRK agrees ──

    def test_cf_srk_agrees_with_numerical(self):
        pts, ll, isects = self._make_cf_fixture()
        num = compute_stage_params(isects, ll, ug1_bias=-10.0, points=pts)
        assert num is not None
        srk = {"s": num["gm"], "r": num["ra"], "k": num["mu"]}
        result = compute_stage_params(
            isects, ll, ug1_bias=-10.0, srk=srk, points=pts,
        )
        assert result["method"] == "numerical"
        assert result["srk_check"] == SRK_CHECK_OK

    # ── CF: SRK diverges ──

    def test_cf_srk_diverges_from_numerical(self):
        pts, ll, isects = self._make_cf_fixture()
        num = compute_stage_params(isects, ll, ug1_bias=-10.0, points=pts)
        assert num is not None
        srk = {"s": num["gm"] * 5.0, "r": num["ra"] * 0.2}
        result = compute_stage_params(
            isects, ll, ug1_bias=-10.0, srk=srk, points=pts,
        )
        assert result["method"] == "numerical"
        assert result["srk_check"] == SRK_CHECK_DIVERGENCE

    # ── CF: only SRK ──

    def test_cf_srk_only_falls_back(self):
        _, ll, isects = self._make_cf_fixture()
        srk = {"s": 2.2, "r": 7.7, "k": 17.0}
        result = compute_stage_params(isects, ll, ug1_bias=-10.0, srk=srk)
        assert result is not None
        assert result["method"] == "srk"
        assert result["gain"] < 1.0  # CF gain always < 1

    # ── _compare_srk unit tests ──

    def test_compare_srk_absent(self):
        check, pct = _compare_srk(None, 2.0, 7.0)
        assert check is None
        assert pct is None

    def test_compare_srk_empty_s(self):
        check, pct = _compare_srk({"s": 0, "r": 7.0}, 2.0, 7.0)
        assert check is None

    def test_compare_srk_ok(self):
        check, pct = _compare_srk({"s": 2.0, "r": 7.0}, 2.0, 7.0)
        assert check == SRK_CHECK_OK
        assert pct == 0.0

    def test_compare_srk_within_threshold(self):
        # ~9% off on gm (symmetric: 0.2/2.2), within 20% threshold
        check, pct = _compare_srk({"s": 2.2, "r": 7.0}, 2.0, 7.0)
        assert check == SRK_CHECK_OK
        assert pct == pytest.approx(9.1, abs=0.2)

    def test_compare_srk_exceeds_threshold(self):
        # ~33% off on ra (symmetric: 3.5/10.5)
        check, pct = _compare_srk({"s": 2.0, "r": 10.5}, 2.0, 7.0)
        assert check == SRK_CHECK_DIVERGENCE
        assert pct == pytest.approx(33.3, abs=0.2)

    # ── _compare_srk edge cases ──

    def test_compare_srk_missing_r_key(self):
        check, pct = _compare_srk({"s": 2.2}, 2.0, 7.0)
        assert check is None
        assert pct is None

    def test_compare_srk_r_zero(self):
        check, pct = _compare_srk({"s": 2.2, "r": 0}, 2.0, 7.0)
        assert check is None

    def test_compare_srk_missing_s_key(self):
        check, pct = _compare_srk({"r": 7.0}, 2.0, 7.0)
        assert check is None

    def test_compare_srk_very_large_divergence(self):
        # 10× gm → ~90% symmetric divergence
        check, pct = _compare_srk({"s": 20.0, "r": 7.0}, 2.0, 7.0)
        assert check == SRK_CHECK_DIVERGENCE
        assert pct == pytest.approx(90.0, abs=0.5)

    def test_compare_srk_negative_values_treated_as_divergence(self):
        # Negative gm is physically invalid → large divergence
        check, pct = _compare_srk({"s": -2.0, "r": 7.0}, 2.0, 7.0)
        assert check == SRK_CHECK_DIVERGENCE
        assert pct > SRK_DIVERGENCE_THRESHOLD_PCT

    # ── SRK fallback without "k" key ──

    def test_se_srk_fallback_without_k_computes_mu(self):
        """When SRK has no 'k', mu should be computed as s * r."""
        _, ll, isects = self._make_triode_fixture()
        srk = {"s": 2.2, "r": 7.7}  # no "k"
        result = compute_stage_params(isects, ll, ug1_bias=-10.0, srk=srk)
        assert result is not None
        assert result["mu"] == pytest.approx(2.2 * 7.7, rel=0.01)


# ---------------------------------------------------------------
# Data source selection
# ---------------------------------------------------------------

class TestDataSourceSelection:
    def test_current_scan_preferred(self):
        pts = [
            {"ua": 100, "ug1": -5, "ia": 10, "series_id": 0},
            {"ua": 100, "ug1": -5, "ia": 10, "series_id": 1},
        ]
        selected = select_analysis_points(pts)
        assert len(selected) == 1
        assert selected[0]["series_id"] == 0

    def test_specific_series(self):
        pts = [
            {"ua": 100, "ug1": -5, "ia": 10, "series_id": 0},
            {"ua": 200, "ug1": -3, "ia": 15, "series_id": 0},
            {"ua": 100, "ug1": -5, "ia": 8, "series_id": 1},
        ]
        selected = select_analysis_points(pts, series_id=0)
        assert len(selected) == 2
        assert all(p["series_id"] == 0 for p in selected)

    def test_fallback_all(self):
        pts = [
            {"ua": 100, "ug1": -5, "ia": 10, "series_id": 1},
            {"ua": 200, "ug1": -3, "ia": 15, "series_id": 2},
        ]
        selected = select_analysis_points(pts)
        assert len(selected) == 2

    def test_get_available_series(self):
        pts = [
            {"ua": 100, "ug1": -5, "ia": 10, "series_id": 0},
            {"ua": 100, "ug1": -5, "ia": 10, "series_id": 1},
            {"ua": 100, "ug1": -5, "ia": 8, "series_id": 2},
        ]
        labels = {0: "Current scan", 1: "EL84 #1", 2: "EL84 #2"}
        sources = get_available_series(pts, labels)
        assert len(sources) == 3
        assert sources[0]["series_id"] == 0
        assert sources[0]["label"] == "Current scan"
        assert sources[1]["label"] == "EL84 #1"


# ---------------------------------------------------------------
# Noise robustness
# ---------------------------------------------------------------

class TestNoiseRobustness:
    def test_distortion_stable_with_noise(self):
        model, pts_clean = quick_triode("12AU7")
        pts_noisy = noisy(pts_clean, sigma_pct=0.5, seed=42)

        ll = ResistiveLoadLine(ub=250, ra=10.0)

        isects_clean = find_intersections(pts_clean, ll)
        isects_noisy = find_intersections(pts_noisy, ll)

        r_clean = compute_distortion(isects_clean, ug1_bias=-10.0)
        r_noisy = compute_distortion(isects_noisy, ug1_bias=-10.0)

        # half a percent on every reading moves the output by no more than
        # a percent of the 242 mW the stage gives
        assert r_clean and r_noisy
        assert r_clean["pout_mw"] > 200.0
        assert r_noisy["pout_mw"] == pytest.approx(r_clean["pout_mw"], rel=0.01)
        assert r_noisy["hd2"] == pytest.approx(r_clean["hd2"], abs=0.2)


# ---------------------------------------------------------------
# Cathode Follower Load Line
# ---------------------------------------------------------------

class TestCathodeFollowerLoadLine:
    def test_rest_line_is_the_cathode_resistor(self):
        """At rest the external load is behind its capacitor."""
        ll = CathodeFollowerLoadLine(ub=250, rk=10.0, rl=10.0)
        assert ll.ra_dc == 10.0

    def test_signal_load_is_resistor_and_load_in_parallel(self):
        ll = CathodeFollowerLoadLine(ub=250, rk=10.0, rl=10.0)
        assert ll.ra_ac == 5.0
        assert CathodeFollowerLoadLine(ub=250, rk=12.0, rl=4.0).ra_ac == 3.0

    def test_no_external_load(self):
        ll = CathodeFollowerLoadLine(ub=250, rk=10.0, rl=0.0)
        assert ll.ra_ac == 10.0 and ll.ra_dc == 10.0

    def test_all_of_the_output_is_fed_back_from_the_rest_point(self):
        ll = CathodeFollowerLoadLine(ub=250, rk=10.0, rl=10.0)
        assert ll.feedback == 1.0 and ll.feedback_at_rest is True
        assert TransformerLoadLine(ub=250, ra_dc=0.1, ra_ac=5.0).feedback_at_rest is False

    def test_zero_r_total(self):
        ll = CathodeFollowerLoadLine(ub=250, rk=0, rl=0)
        assert ll.ia_at_ua(100) == 0.0

    def test_endpoints(self):
        """The signal line drawn from the supply: 300 V over 10 || 5 k."""
        ll = CathodeFollowerLoadLine(ub=300, rk=10.0, rl=5.0)
        (ua0, ia0), (ua1, ia1) = ll.endpoints()
        assert ua0 == 0.0 and abs(ia0 - 90.0) < 1e-9
        assert (ua1, ia1) == (300.0, 0.0)

    def test_intersections_triode(self):
        _, pts = quick_triode("12AU7")
        ll = CathodeFollowerLoadLine(ub=250, rk=10.0, rl=10.0)
        isects = find_intersections(pts, ll)
        assert len(isects) >= 2


# ---------------------------------------------------------------
# Push-Pull Load Line
# ---------------------------------------------------------------

class TestPushPullLoadLine:
    def test_ra_per_tube(self):
        ll = PushPullLoadLine(ub=300, ra_aa=8.0)
        assert ll.ra_per_tube == 2.0

    def test_ia_at_ua(self):
        ll = PushPullLoadLine(ub=300, ra_aa=8.0)
        assert abs(ll.ia_at_ua(0) - 150.0) < 0.01
        assert ll.ia_at_ua(300) == 0.0

    def test_endpoints(self):
        ll = PushPullLoadLine(ub=300, ra_aa=8.0)
        (_, ia0), (ua1, _) = ll.endpoints()
        assert ia0 == 150.0
        assert ua1 == 300.0


class TestCompositeCharacteristic:
    def test_matched_pair_basic(self):
        _, pts = quick_triode("12AU7")
        comp = composite_characteristic(pts, ug1_bias=-10.0)
        assert len(comp) > 0
        assert all("ia_composite" in c for c in comp)

    def test_pentode_composite(self):
        _, pts = quick_pentode("EL84")
        comp = composite_characteristic(pts, ug1_bias=-7.0)
        assert len(comp) > 0

    def test_empty_points(self):
        assert composite_characteristic([], ug1_bias=-10.0) == []


@pytest.mark.timeout(60)
# Heavy DFT solves ~8 s/test — near the global 10 s limit; under
# xdist load they cross it and look like worker crashes (recurring
# schedule-dependent flake).
class TestPPDftUlEffect:
    """``compute_distortion_dft_pp`` self-consistent Ua/Ia solve must
    correctly handle ``tapped``.

    The trap: if PP DFT uses a constant Ua = Ub, UL/Triode wrappers see
    no Ua variation, so the Ug2-modulation effect becomes invisible and
    Pentode / UL / Triode give identical results at the same bias.

    Correct behaviour: each time sample solves
    ``Ia = model.ia(Ua, Ug1, Ug2)`` jointly with the load line
    ``Ia = (Ub − Ua) / Ra_per_tube``. The UL wrapper then recomputes
    ``Ug2_eff(Ua)`` per sample → correct screen-tap linearisation.
    """

    def _setup_el84(self):
        # every test of the class drives the same fitted tube: the fit
        # is made once per process and handed out as a copy
        from lm19.constants import MODEL_TYPE_DEMPWOLF
        from tests._real_data import EL84_SOVTEK_L1_PENT, real_fit
        return real_fit(MODEL_TYPE_DEMPWOLF, EL84_SOVTEK_L1_PENT,
                        TOPOLOGY_PENTODE).model

    def test_pentode_pout_matches_datasheet_ballpark(self):
        """EL84 PP class AB1 datasheet: 17W @ Ub=300V Ra_aa=8k.
        Mullard 5-10 reference: Vin_RMS≈4.3V → swing≈±6V (limited by
        grid current at Ug1=0). Larger swing crosses grid into AB2 with
        much higher Pout — our model doesn't include grid-current limit
        so we test the AB1 swing range explicitly."""
        from lm19.amplifier import (
            PushPullLoadLine, compute_distortion_dft_pp,
        )
        model = self._setup_el84()
        # Use realistic ra_dc for EL84-class OPT
        ll = PushPullLoadLine(ub=300.0, ra_aa=8.0, ra_dc=0.1)
        d = compute_distortion_dft_pp(
            model, ll, ug1_bias=-9.0, half_swing=6.0, ug2=300.0,
        )
        assert d is not None
        # A little over half of the drive the sheet gives its 17 W at. A
        # tube on the line of the composite gives half of it, one on the
        # load of class B alone goes over the sheet.
        assert 7.0 < d["pout_mw"] / 1000.0 < 13.0, (
            f"Pentode Pout {d['pout_mw']/1000:.1f}W out of datasheet range"
        )

    # The sheets give a tap of 43 % about six tenths of the power of the
    # pentode, the triode three. The band lies between the two failures: a
    # tap that does nothing, and one that makes a triode of the tube.
    UL_POUT_RATIO_MIN = 0.35
    UL_POUT_RATIO_MAX = 0.70

    def test_ul_reduces_pout_relative_to_pentode(self):
        """UL 43% tap delivers roughly half of pentode Pout."""
        from lm19.amplifier import (
            PushPullLoadLine, compute_distortion_dft_pp,
        )
        model = self._setup_el84()
        ll = PushPullLoadLine(ub=300.0, ra_aa=8.0)
        bias, swing = -9.0, 7.0

        d_pent = compute_distortion_dft_pp(
            model, ll, ug1_bias=bias, half_swing=swing, ug2=300.0,
        )
        ul_model = tapped(model, ug2_nom=300.0, tap=0.43)
        d_ul = compute_distortion_dft_pp(
            ul_model, ll, ug1_bias=bias, half_swing=swing, ug2=300.0,
        )
        assert d_pent is not None and d_ul is not None
        ratio = d_ul["pout_mw"] / d_pent["pout_mw"]
        assert self.UL_POUT_RATIO_MIN < ratio < self.UL_POUT_RATIO_MAX, (
            f"UL Pout ratio {ratio:.2f} outside "
            f"[{self.UL_POUT_RATIO_MIN}, {self.UL_POUT_RATIO_MAX}] — "
            f"UL screen-tap wiring likely broken"
        )

    def test_ul_reduces_thd_relative_to_pentode(self):
        """UL typically gives ~½ of pentode THD due to screen linearization."""
        from lm19.amplifier import (
            PushPullLoadLine, compute_distortion_dft_pp,
        )
        model = self._setup_el84()
        ll = PushPullLoadLine(ub=300.0, ra_aa=8.0)
        bias, swing = -9.0, 7.0

        d_pent = compute_distortion_dft_pp(
            model, ll, ug1_bias=bias, half_swing=swing, ug2=300.0,
        )
        ul_model = tapped(model, ug2_nom=300.0, tap=0.43)
        d_ul = compute_distortion_dft_pp(
            ul_model, ll, ug1_bias=bias, half_swing=swing, ug2=300.0,
        )
        assert d_pent is not None and d_ul is not None
        # UL THD strictly less than pentode (Ug2 modulation linearizes)
        assert d_ul["thd"] < d_pent["thd"], (
            f"UL THD {d_ul['thd']:.2f}% not below pentode {d_pent['thd']:.2f}%"
        )

    def test_triode_mode_lowest_pout_lowest_thd(self):
        """UL tap=1.0 (triode) gives least Pout and least THD vs pentode/UL."""
        from lm19.amplifier import (
            PushPullLoadLine, compute_distortion_dft_pp,
        )
        model = self._setup_el84()
        ll = PushPullLoadLine(ub=300.0, ra_aa=8.0)
        bias, swing = -9.0, 7.0

        d_pent = compute_distortion_dft_pp(
            model, ll, ug1_bias=bias, half_swing=swing, ug2=300.0,
        )
        triode = tapped(model, ug2_nom=300.0, tap=1.0)
        d_tri = compute_distortion_dft_pp(
            triode, ll, ug1_bias=bias, half_swing=swing, ug2=300.0,
        )
        assert d_pent is not None and d_tri is not None
        assert d_tri["pout_mw"] < d_pent["pout_mw"]
        assert d_tri["thd"] < d_pent["thd"]
        # Triode mode typically 25–50% of pentode Pout
        ratio = d_tri["pout_mw"] / d_pent["pout_mw"]
        assert 0.15 < ratio < 0.55, f"Triode Pout ratio {ratio:.2f} unexpected"

    def test_se_pentode_pout_matches_datasheet(self):
        """EL84 SE pentode @ Ub=250V, Ra_dc=0.1k, Ra_ac=5.2k, bias=-7.3V.
        Mullard datasheet: Pout=3.4W @ 10% THD, Iq=48mA.

        Critical: must use TransformerLoadLine — ResistiveLoadLine puts
        Q-point in saturation (Ua≈10V), gives <0.5W. Real SE pentode
        amps connect plate to Ub through transformer primary (low DC
        resistance), AC load comes from reflected secondary impedance."""
        from lm19.amplifier import (
            TransformerLoadLine, compute_distortion_dft,
        )
        model = self._setup_el84()

        ll = TransformerLoadLine(ub=250.0, ra_dc=0.1, ra_ac=5.2)
        # ±5V swing brackets datasheet input level (Vin_RMS=4.3V)
        d = compute_distortion_dft(
            model, ll, ug1_bias=-7.3, half_swing=5.0, ug2=249.0, ub=250.0,
        )
        assert d is not None
        pout_w = d["pout_mw"] / 1000.0
        # Datasheet 3.4W ± 30% tolerance for model fit / specimen variance
        assert 2.5 < pout_w < 5.0, f"SE Pout {pout_w:.2f}W out of datasheet range"
        # THD bracket: at lower swing higher headroom → cleaner;
        # at full swing closer to 10% datasheet
        assert d["thd"] < 12.0, f"SE THD {d['thd']:.1f}% suspiciously high"

    def test_se_pentode_resistive_vs_transformer_load(self):
        """Documents the resistor-vs-transformer pitfall.

        Resistive load with same Ra value produces a degenerate Q-point
        (saturation) → minimal Pout. Transformer load with same AC Ra
        gives the realistic SE result. Sanity-checks the load-line
        choice matters and that we compute it correctly."""
        from lm19.amplifier import (
            ResistiveLoadLine, TransformerLoadLine, compute_distortion_dft,
        )
        model = self._setup_el84()

        # Same nominal Ra value for both load lines
        ra = 5.2
        d_res = compute_distortion_dft(
            model, ResistiveLoadLine(ub=250.0, ra=ra),
            ug1_bias=-7.3, half_swing=5.0, ug2=249.0, ub=250.0,
        )
        d_xfmr = compute_distortion_dft(
            model, TransformerLoadLine(ub=250.0, ra_dc=0.1, ra_ac=ra),
            ug1_bias=-7.3, half_swing=5.0, ug2=249.0, ub=250.0,
        )
        assert d_res is not None and d_xfmr is not None
        # Transformer load gives 5–10× more output than resistive load
        # at the same Ra (because Q-point isn't saturated)
        assert d_xfmr["pout_mw"] > 2.0 * d_res["pout_mw"], (
            f"Transformer Pout={d_xfmr['pout_mw']:.0f}mW must be much "
            f"larger than resistive Pout={d_res['pout_mw']:.0f}mW "
            "at same Ra value (Q-point saturation pitfall)"
        )

    def test_se_ul_reduces_pout_relative_to_pentode(self):
        """SE UL effect: Pout drops to 30–60% of pentode, THD drops to
        about 30–60%. Triode mode further reduces both. Same physics as
        PP UL but expressed in the single-ended composite (no cancellation).
        """
        from lm19.amplifier import (
            TransformerLoadLine, compute_distortion_dft,
        )
        model = self._setup_el84()
        ll = TransformerLoadLine(ub=250.0, ra_dc=0.1, ra_ac=5.2)
        bias, swing = -7.3, 7.0

        d_pent = compute_distortion_dft(
            model, ll, ug1_bias=bias, half_swing=swing, ug2=249.0, ub=250.0,
        )
        ul = tapped(model, ug2_nom=250.0, tap=0.43)
        d_ul = compute_distortion_dft(
            ul, ll, ug1_bias=bias, half_swing=swing, ug2=249.0, ub=250.0,
        )
        triode = tapped(model, ug2_nom=250.0, tap=1.0)
        d_tri = compute_distortion_dft(
            triode, ll, ug1_bias=bias, half_swing=swing, ug2=249.0, ub=250.0,
        )
        assert d_pent and d_ul and d_tri
        # Sanity: each step in linearization reduces Pout AND THD
        assert d_ul["pout_mw"] < d_pent["pout_mw"]
        assert d_tri["pout_mw"] < d_ul["pout_mw"]
        assert d_ul["thd"] < d_pent["thd"]
        # Triode has lowest absolute Pout
        assert d_tri["pout_mw"] / d_pent["pout_mw"] < 0.5

    def test_pp_ra_dc_affects_q_point_iq(self):
        """``pp_ra_dc`` must alter the DC Q-point: higher winding
        resistance drops more DC voltage on the primary → less Ua at
        the plate → slightly less Iq for the same bias. If the Q-point
        solver mistakenly uses AC ``ra`` instead of ``ra_dc``,
        ``ra_dc`` would have zero effect on Iq.

        Sanity: for typical EL84 OPT (ra_dc 0.05–1.0 kΩ) Iq drops
        monotonically as ra_dc grows."""
        from lm19.amplifier import (
            PushPullLoadLine, compute_distortion_dft_pp,
        )
        model = self._setup_el84()
        iqs = []
        pa_qs = []
        for ra_dc in (0.05, 0.5, 1.0):
            ll = PushPullLoadLine(ub=300.0, ra_aa=8.0, ra_dc=ra_dc)
            d = compute_distortion_dft_pp(
                model, ll, ug1_bias=-9.0, half_swing=6.0, ug2=300.0,
            )
            assert d is not None
            iqs.append(d["iq_per_tube"])
            pa_qs.append(300.0 * d["iq_per_tube"] / 1000.0)
        # Monotonic: higher ra_dc → less Ua_q → slightly less Iq
        assert iqs[0] >= iqs[1] >= iqs[2], f"Iq not monotonic in ra_dc: {iqs}"
        # ra_dc actually affects something — not all the same value
        assert iqs[0] > iqs[2], (
            f"ra_dc has no effect: Iq[0.05k]={iqs[0]:.2f} == Iq[1.0k]={iqs[2]:.2f}"
        )

    def test_iq_decreases_with_higher_ul_tap(self):
        """Higher UL tap → screen voltage tracks Ua → effective gm drops →
        less Iq for same Ug1 bias. Pentode has highest Iq, triode lowest."""
        from lm19.amplifier import (
            PushPullLoadLine, compute_distortion_dft_pp,
        )
        model = self._setup_el84()
        ll = PushPullLoadLine(ub=300.0, ra_aa=8.0)
        bias, swing = -9.0, 5.0

        iqs = []
        for tap in (0.0, 0.43, 1.0):  # pentode, UL43%, triode
            wrapped = tapped(model, ug2_nom=300.0, tap=tap)
            d = compute_distortion_dft_pp(
                wrapped, ll, ug1_bias=bias, half_swing=swing, ug2=300.0,
            )
            assert d is not None
            iqs.append(d["iq_per_tube"])
        # Strictly monotonic decrease
        assert iqs[0] > iqs[1] > iqs[2], f"Iq not monotonic in tap: {iqs}"


class TestPPDistortion:

    def test_a_swing_between_the_levels_has_no_figures(self):
        """The levels of the scan stand 2 V apart. A volt to either side of
        the bias takes in one of them: five ordinates between the same two
        levels would read next to no distortion. The reason is named, and a
        swing that takes in five levels is read."""
        from lm19.amplifier import DIST_ERR_SPARSE_DATA, diagnose_pp_distortion
        _, points = quick_triode("12AU7")
        line = PushPullLoadLine(ub=250, ra_aa=8.0)
        assert pp_distortion(points, line, ug1_bias=-10.0, half_swing=1.0) is None
        assert diagnose_pp_distortion(points, line, ug1_bias=-10.0,
                                      half_swing=1.0) == DIST_ERR_SPARSE_DATA
        assert pp_distortion(points, line, ug1_bias=-10.0, half_swing=5.0) is not None

    @pytest.mark.parametrize("bias, conducts", [(-10.0, True), (-50.0, False)])
    def test_a_pair_cut_off_says_that_it_has_no_signal(self, bias: float, conducts: bool) -> None:
        from lm19.amplifier import diagnose_pp_distortion
        from lm19.amplifier.constants import DIST_ERR_NO_SIGNAL, DIST_ERR_UNKNOWN
        points = load_model("12AU7").generate_scan(ScanGrid(ua=(0.0, 300.0, 20.0), ug1=(-60.0, 0.0, 2.0)))
        line = PushPullLoadLine(ub=250, ra_aa=20.0)
        assert (pp_distortion(points, line, ug1_bias=bias, half_swing=6.0) is not None) is conducts
        assert diagnose_pp_distortion(points, line, ug1_bias=bias, half_swing=6.0) == (
            DIST_ERR_UNKNOWN if conducts else DIST_ERR_NO_SIGNAL)


class TestSweepPPAmplitude:

    @pytest.mark.parametrize("make, tube, ub, bias, second", [
        (quick_triode, "12AU7", 250, -10.0, None),
        (quick_triode, "12AU7", 250, -10.0, 0.85),
        (quick_pentode, "EL84", 300, -7.5, None)])
    def test_a_row_is_the_pair_at_its_swing(self, make, tube, ub, bias, second):
        """What the pair gives at each swing by itself. Two tubes alike are
        solved once, and every swing is read off that; two different ones come
        to stand by the swing, and are found anew at each, to some hundredths
        of a volt on the winding. ``second`` -- the current of the second tube,
        in those of the first."""
        _, pts = make(tube)
        other = second and [dict(p, ia=second * p["ia"]) for p in pts]
        line = PushPullLoadLine(ub=ub, ra_aa=8.0)
        rows = sweep_pp_amplitude(pts, line, ug1_bias=bias, points_b=other, steps=8)
        assert len(rows) >= 5
        as_near = dict(abs=1e-9) if second is None else dict(rel=1e-3)
        for row in rows:
            alone = pp_distortion(pts, line, bias, points_b=other, half_swing=row["half_swing"])
            assert {key: row[key] for key in ("hd2", "hd3", "thd", "pout_mw", "balance_error")} == (
                pytest.approx({key: alone[key] for key in (
                    "hd2", "hd3", "thd", "pout_mw", "balance_error")}, **as_near))
            assert (row["balance_error"] > 0.01) is (second is not None)
        # the farther the drive, the more of everything
        for key in ("thd", "pout_mw"):
            assert [r[key] for r in rows] == sorted(r[key] for r in rows)


# ---------------------------------------------------------------
# Analytical verification — known polynomial transfer curves
# ---------------------------------------------------------------

def _make_polynomial_intersections(
    a0: float, a1: float, a2: float, a3: float, half_swing: float,
) -> list:
    """Build synthetic intersection list from Ia = a0 + a1*x + a2*x² + a3*x³.

    x is the grid voltage deviation from the bias point.
    Returns intersection dicts at x = -hs, -hs/2, 0, +hs/2, +hs
    with ua fabricated as Ua_q - x*Ra (Ra=10 kOhm, Ua_q=200V).
    """
    ra = 10.0  # kOhm
    ua_q = 200.0
    pts = []
    for x in [
        -half_swing,
        -half_swing / 2,
        0.0,
        half_swing / 2,
        half_swing,
    ]:
        ia = a0 + a1 * x + a2 * x ** 2 + a3 * x ** 3
        ua = ua_q - x * ra
        pts.append({"ug1": x, "ua": ua, "ia": ia})
    return pts


class TestAnalyticalPP:
    """Analytical tests for push-pull distortion."""

    @pytest.mark.parametrize("swing", [None, 5.0])
    def test_the_even_harmonics_of_a_matched_pair_cancel(self, swing):
        """What is left is the third."""
        _, pts = quick_triode("12AU7")
        dist = pp_distortion(pts, PushPullLoadLine(ub=250, ra_aa=8.0), ug1_bias=-10.0,
                             half_swing=swing)
        assert dist["hd2"] == pytest.approx(0.0, abs=1e-9)
        assert dist["hd3"] > 0.1

class TestFourierCoefficients:
    """Five ordinates of a cubic characteristic give its harmonics in closed
    form -- B1 = a1·V + ¾·a3·V³, B2 = ½·a2·V², B3 = ¼·a3·V³ -- and the
    program reads them so off crossings that stand on the ordinates."""

    BIAS = -5.0
    UB, LOAD_KOHM = 300.0, 1.0

    def _crossings(self, a, half_swing):
        a0, a1, a2, a3 = a
        crossings = []
        for k in range(-3, 4):
            u = k * half_swing / 2.0
            ia = a0 + a1 * u + a2 * u ** 2 + a3 * u ** 3
            crossings.append({"ug1": self.BIAS + u, "ia": ia,
                              "ua": self.UB - ia * self.LOAD_KOHM})
        return crossings

    @pytest.mark.parametrize("a, half_swing", [
        ((30.0, 2.0, 0.1, 0.01), 1.0),
        ((30.0, 2.0, 0.15, 0.01), 2.0),
        ((30.0, 2.0, 0.1, 0.02), 4.0),
        ((30.0, 2.0, -0.15, 0.005), 4.0),
    ])
    def test_the_harmonics_of_a_cubic(self, a, half_swing):
        _a0, a1, a2, a3 = a
        dist = compute_distortion(self._crossings(a, half_swing),
                                  ug1_bias=self.BIAS, half_swing=half_swing)
        b1 = a1 * half_swing + 0.75 * a3 * half_swing ** 3
        assert dist["hd2"] == pytest.approx(
            0.5 * abs(a2) * half_swing ** 2 / b1 * 100.0, rel=1e-9)
        assert dist["hd3"] == pytest.approx(
            0.25 * a3 * half_swing ** 3 / b1 * 100.0, rel=1e-9)
        assert dist["thd"] == pytest.approx(math.hypot(dist["hd2"], dist["hd3"]))

    def test_a_straight_characteristic_has_none(self):
        dist = compute_distortion(self._crossings((30.0, 2.0, 0.0, 0.0), 4.0),
                                  ug1_bias=self.BIAS, half_swing=4.0)
        assert dist["hd2"] == pytest.approx(0.0, abs=1e-9)
        assert dist["hd3"] == pytest.approx(0.0, abs=1e-9)


class TestGainFormulas:
    """Verify gain/Zout formulas against textbook values."""

    def test_se_gain_known_values(self):
        """SE gain = mu * Ra / (ra + Ra), verify with known numbers."""
        mu, ra, ra_load = 100.0, 62.5, 100.0
        expected_gain = mu * ra_load / (ra + ra_load)  # 61.54
        expected_zout = ra * ra_load / (ra + ra_load)   # 38.46

        _, pts = quick_triode("12AX7")
        ll = ResistiveLoadLine(ub=250, ra=ra_load)
        isects = find_intersections(pts, ll)
        srk = {"s": mu / ra, "r": ra, "k": mu}
        result = compute_stage_params(isects, ll, ug1_bias=-2.0, srk=srk)
        assert result is not None
        assert abs(result["gain"] - expected_gain) < 0.01
        assert abs(result["zout"] - expected_zout) < 0.01

    def test_cf_gain_known_values(self):
        """CF gain = mu*R/(ra+(mu+1)*R) on the signal load R = Rk || Rl;
        Zout = ra/(mu+1) in parallel with Rk — what the load sees."""
        mu, ra, rk, rl = 17.0, 7.7, 10.0, 10.0
        signal_load = rk * rl / (rk + rl)
        expected_gain = mu * signal_load / (ra + (mu + 1) * signal_load)  # 0.870
        inner = ra / (mu + 1)
        expected_zout = inner * rk / (inner + rk)  # 0.410
        # a load in parallel takes gain: more than a percent here
        assert mu * rk / (ra + (mu + 1) * rk) - expected_gain > 0.03

        _, pts = quick_triode("12AU7")
        ll = CathodeFollowerLoadLine(ub=250, rk=rk, rl=rl)
        isects = find_intersections(pts, ll)
        srk = {"s": mu / ra, "r": ra, "k": mu}
        result = compute_stage_params(isects, ll, ug1_bias=-10.0, srk=srk)
        assert result is not None
        assert abs(result["gain"] - expected_gain) < 0.01, \
            f"CF gain: {result['gain']:.4f} vs expected {expected_gain:.4f}"
        assert abs(result["zout"] - expected_zout) < 0.01, \
            f"CF Zout: {result['zout']:.4f} vs expected {expected_zout:.4f}"

    def test_pentode_zout_near_ra_load(self):
        """Pentode: ra >> Ra, so Zout = ra||Ra ≈ Ra."""
        ra_internal, ra_load = 50.0, 5.0
        expected_zout = ra_internal * ra_load / (ra_internal + ra_load)  # 4.545

        _, pts = quick_pentode("EL84")
        ll = ResistiveLoadLine(ub=300, ra=ra_load)
        isects = find_intersections(pts, ll)
        srk = {"s": 11.0, "r": ra_internal, "k": 550.0}
        result = compute_stage_params(isects, ll, ug1_bias=-7.0, srk=srk)
        assert result is not None
        assert abs(result["zout"] - expected_zout) < 0.01


# ---------------------------------------------------------------
# sweep_ra physics — Pout vs Ra has a peak
# ---------------------------------------------------------------

class TestSweepRaPhysics:
    """Verify sweep_ra produces physically plausible results."""

    def test_pout_has_peak_triode(self):
        """Triode: Pout should increase then decrease as Ra sweeps from low to high."""
        _, pts = quick_triode("12AU7")
        results = sweep_ra(pts, ub=250, ra_min=1.0, ra_max=100.0,
                           ug1_bias=-8.0, half_swing=3.0, steps=40)
        assert len(results) >= 10
        pouts = [r["pout_mw"] for r in results]
        max_idx = pouts.index(max(pouts))
        assert 1 < max_idx < len(pouts) - 2, \
            f"Pout peak at index {max_idx}/{len(pouts)} — should be interior"

    def test_pout_low_at_extreme_ra(self):
        """At very low and very high Ra, Pout should be less than at moderate Ra."""
        _, pts = quick_triode("12AU7")
        results = sweep_ra(pts, ub=250, ra_min=0.5, ra_max=80.0,
                           ug1_bias=-8.0, half_swing=3.0, steps=50)
        assert len(results) >= 10
        pouts = [r["pout_mw"] for r in results]
        max_pout = max(pouts)
        assert pouts[0] < max_pout, "Pout at lowest Ra should be < peak"
        assert pouts[-1] < max_pout, "Pout at highest Ra should be < peak"

    def test_pentode_thd_increases_with_ra(self):
        """Pentode: distortion is lowest near the optimum load and rises as
        a higher load drives the line into the knee."""
        _, pts = quick_pentode("EL84")
        results = sweep_ra(pts, ub=300, ra_min=1.0, ra_max=30.0,
                           ug1_bias=-7.0, half_swing=3.0, steps=30)
        assert len(results) >= 20
        least = min(results, key=lambda r: r["thd"])
        assert least["ra"] < 5.0
        low_ra = [r["thd"] for r in results if r["ra"] < 5.0]
        high_ra = [r["thd"] for r in results if r["ra"] > 15.0]
        assert sum(high_ra) / len(high_ra) > 3.0 * sum(low_ra) / len(low_ra)

    def test_ra_values_in_results(self):
        """Ra values in results should be monotonically increasing."""
        _, pts = quick_triode("12AU7")
        results = sweep_ra(pts, ub=250, ra_min=1.0, ra_max=50.0,
                           ug1_bias=-8.0, steps=20)
        assert len(results) >= 2
        ras = [r["ra"] for r in results]
        for i in range(len(ras) - 1):
            assert ras[i] < ras[i + 1], f"Ra not ascending at index {i}"


# ---------------------------------------------------------------
# _numerical_gm_ra accuracy on known curves
# ---------------------------------------------------------------

class TestNumericalGmRaAccuracy:
    """S and R read off curves whose slopes are known."""

    @pytest.mark.parametrize("s, r, bias", [(2.0, 10.0, -10.0), (2.4, 12.5, -12.0)])
    def test_a_flat_surface_gives_them(self, s, r, bias):
        """Ia = S*Ug1 + Ua/R: one slope along the grid, one along the
        anode, the same everywhere. (No tube is as straight as that: its current
        is taken to go by the power three halves.)"""
        points = [{"ug1": float(ug1), "ua": float(ua), "ia": s * ug1 + ua / r}
                  for ug1 in range(-25, 1) for ua in range(50, 401, 10)
                  if s * ug1 + ua / r > 0]
        crossings = find_intersections(points, ResistiveLoadLine(ub=400, ra=15.0))
        result = _numerical_gm_ra(points, crossings, ug1_bias=bias)
        assert (result["gm"], result["ra"], result["mu"]) == (
            pytest.approx(s, rel=0.02), pytest.approx(r, rel=0.02), pytest.approx(s * r, rel=0.02))

    @pytest.mark.parametrize("bias", [-8.0, -5.5, -5.2, -3.0])
    def test_a_triode_by_its_law(self, bias):
        """mu is 20 at every point; S falls with the current as its cube
        root. Between two levels as well as on one."""
        stage = STAGES["6SN7"]
        result = _numerical_gm_ra(stage.points, stage.crossings, ug1_bias=bias)
        rest = stage.by_hand(1.0, bias=bias)
        assert result["gm"] == pytest.approx(
            stage.model.s(rest["ua_0"], bias), rel=0.01)
        assert result["mu"] == pytest.approx(20.0, rel=0.02)

    @pytest.mark.parametrize("points", [
        None, [], [{"ug1": -5.0, "ua": 100.0, "ia": 3.0}, {"ug1": -5.0, "ua": 200.0, "ia": 5.0}]],
        ids=["no scan", "an empty one", "one level"])
    def test_without_two_levels_there_are_none(self, points):
        crossings = [{"ug1": -5.0, "ua": 150.0, "ia": 4.0}]
        assert _numerical_gm_ra(points, crossings, ug1_bias=-5.0) is None


# ---------------------------------------------------------------
# Efficiency, Pdc, amp class
# ---------------------------------------------------------------

class TestEfficiencyAndClass:
    """Verify pdc_mw, eta_pct, pa_signal_mw, amp_class in compute_distortion."""

    # ── Analytical / exact ──────────────────────────────────────

    @pytest.mark.parametrize("figure, wanted", [
        ("pdc_mw", 300.0 * 20.0),
        ("eta_pct", 100.0 * 160.0 / 6000.0),
        ("pa_signal_mw", 6000.0 - 160.0 - 5.0 * 20.0 ** 2)], ids=["taken", "share given", "heat"])
    def test_the_power_of_a_stage_worked_out_by_hand(self, figure, wanted):
        """20 mA at rest out of 300 V, and 16 mA by 80 V from peak to peak
        in the load: 6 W taken, 160 mW given, 2 W left as heat in those five
        kilohms, the rest on the anode."""
        isects = _make_polynomial_intersections(20.0, 2.0, 0.0, 0.0, 4.0)
        result = compute_distortion(isects, ug1_bias=0.0, half_swing=4.0, ub=300.0)
        assert result[figure] == pytest.approx(wanted, rel=1e-9)

    def test_eta_none_without_ub(self):
        """When ub is not passed, eta_pct/pdc_mw/pa_signal_mw are None."""
        isects = _make_polynomial_intersections(20.0, 2.0, 0.0, 0.0, 4.0)
        result = compute_distortion(isects, ug1_bias=0.0, half_swing=4.0)
        assert result is not None
        assert result["pdc_mw"] is None
        assert result["eta_pct"] is None
        assert result["pa_signal_mw"] is None

    def test_eta_class_a_upper_bound(self):
        """SE Class A resistive: η must be < 25% (theoretical maximum)."""
        # Use linear curve so Q-point is at the middle of the load line
        isects = _make_polynomial_intersections(10.0, 2.0, 0.0, 0.0, 4.0)
        result = compute_distortion(isects, ug1_bias=0.0, half_swing=4.0, ub=250.0)
        assert result is not None and result["eta_pct"] is not None
        assert result["eta_pct"] < 25.0, \
            f"SE Class A η={result['eta_pct']:.2f}% exceeds 25% maximum"

    # ── Real lamp data ───────────────────────────────────────────

    @pytest.mark.parametrize("name", sorted(STAGES))
    def test_the_power_of_a_stage_out_of_its_supply(self, name):
        """What the tube takes from the supply over a cycle, and the share of
        it that goes out."""
        stage = STAGES[name]
        read = compute_distortion(stage.crossings, ug1_bias=stage.bias, ub=stage.ub)
        wanted = stage.by_hand(read["half_swing"])
        assert read["pdc_mw"] == pytest.approx(wanted["pdc_avg_mw"], rel=0.003)
        assert read["eta_pct"] == pytest.approx(
            100.0 * wanted["pout_mw"] / wanted["pdc_avg_mw"], rel=0.01)
        assert read["pa_signal_mw"] == pytest.approx(wanted["pa_avg_mw"], rel=0.01)

    # ── Operating class detection ────────────────────────────────

    @pytest.mark.parametrize("currents, named", [
        ((16.0, 18.0, 20.0, 22.0, 24.0), STAGE_CLASS_A),
        ((0.5, 5.0, 20.0, 45.0, 80.0), STAGE_CLASS_A),
        ((0.0, 0.1, 0.5, 1.5, 3.0), STAGE_CLASS_AB),
        ((-0.1, 0.5, 5.0, 15.0, 30.0), STAGE_CLASS_AB),
        ((0.0, 0.0, 0.0, 20.0, 45.0), STAGE_CLASS_B)],
        ids=["far from cut-off", "near it", "cut off at its lowest", "read below nothing",
             "resting there"])
    def test_the_class_of_five_crossings(self, currents, named):
        """... by the part of the cycle the tube conducts: near cut-off it
        does so all the while, cut off at its lowest for the most of it."""
        crossings = [{"ug1": ug1, "ua": 300.0 - ia, "ia": ia}
                     for ug1, ia in zip((-4.0, -2.0, 0.0, 2.0, 4.0), currents)]
        read = compute_distortion(crossings, ug1_bias=0.0, half_swing=4.0)
        assert read["amp_class"] == named

    def test_el84_pentode_small_swing_class_a(self):
        """EL84 pentode at -7V with small swing stays in Class A."""
        _, pts = quick_pentode("EL84")
        ll = ResistiveLoadLine(ub=300, ra=5.0)
        isects = find_intersections(pts, ll)
        # Small swing: tube never approaches cutoff
        result = compute_distortion(isects, ug1_bias=-7.0, half_swing=2.0)
        assert result is not None
        assert result["amp_class"] == "A", \
            f"EL84 at -7V/2V swing should be Class A, got {result['amp_class']} " \
            f"(i_min={result['i_min']:.3f}, i_0={result['ia_0']:.3f})"

    def test_12au7_well_biased_class_a(self):
        """12AU7 at -10V with 10kΩ is well-biased Class A."""
        _, pts = quick_triode("12AU7")
        ll = ResistiveLoadLine(ub=250, ra=10.0)
        isects = find_intersections(pts, ll)
        result = compute_distortion(isects, ug1_bias=-10.0, half_swing=3.0)
        assert result is not None
        assert result["amp_class"] == "A", \
            f"12AU7 at -10V/3V swing should be Class A, got {result['amp_class']} " \
            f"(i_min={result['i_min']:.3f}, i_0={result['ia_0']:.3f})"

    def test_eta_with_ub_zero(self):
        """ub=0 → guard rejects → pdc/eta are None (no crash)."""
        isects = _make_polynomial_intersections(20.0, 2.0, 0.0, 0.0, 4.0)
        result = compute_distortion(isects, ug1_bias=0.0, half_swing=4.0, ub=0.0)
        assert result is not None
        assert result["pdc_mw"] is None
        assert result["eta_pct"] is None
        assert result["pa_signal_mw"] is None

    def test_eta_with_ub_negative(self):
        """Negative ub (non-physical) → guard rejects → None."""
        isects = _make_polynomial_intersections(20.0, 2.0, 0.0, 0.0, 4.0)
        result = compute_distortion(isects, ug1_bias=0.0, half_swing=4.0, ub=-100.0)
        assert result is not None
        assert result["pdc_mw"] is None

# ---------------------------------------------------------------
# Damping factor
# ---------------------------------------------------------------

class TestDampingFactor:

    @staticmethod
    def _stage(line):
        """A stage of a tube of 7.7 kOhm on that load line."""
        _, points = quick_triode("12AU7")
        return compute_stage_params(
            find_intersections(points, line, ug1_bias=-10.0), line,
            ug1_bias=-10.0, srk={"s": 2.2, "r": 7.7, "k": 17.0})

    @pytest.mark.parametrize("line, load", [
        (TransformerLoadLine(ub=250, ra_dc=0.05, ra_ac=0.8), 0.8),
        (TransformerLoadLine(ub=250, ra_dc=0.05, ra_ac=20.0), 20.0),
        (PushPullLoadLine(ub=250, ra_aa=8.0), 4.0)],
        ids=["a load far below the tube", "a load above it", "a tube of a pair"])
    def test_behind_a_transformer_the_tube_alone_drives_the_load(self, line, load):
        """Short the load and the factor falls to nothing: a load counted
        into the resistance that damps it would leave it above one."""
        stage = self._stage(line)
        assert (stage["zout"], stage["load"], stage["df"]) == pytest.approx(
            (7.7, load, load / 7.7))

    def test_a_resistor_is_a_part_of_the_stage(self):
        """What it drives — the grid of the next stage — is not entered."""
        stage = self._stage(ResistiveLoadLine(ub=250, ra=10.0))
        assert stage["zout"] == pytest.approx(7.7 * 10.0 / 17.7)
        assert (stage["load"], stage["df"]) == (None, None)


# ---------------------------------------------------------------
# Pg2 screen grid dissipation
# ---------------------------------------------------------------

def _screen_ma(ug1: float, ua: float) -> float:
    """The screen current of the tube below, mA: more with a hotter grid,
    less with a higher anode."""
    return 5.0 + 0.5 * (ug1 + 7.0) - 0.004 * (ua - 200.0)


class TestTheScreenCurrentAtRest:
    """Read as the anode current there is: along the curve of each level,
    then between two levels. On curves that are straight lines the reading is
    exact."""

    # as an instrument reads levels set a volt apart, then two farther ones
    LEVELS = (-15.0, -12.0, -9.03, -8.06, -7.05, -6.04)

    @pytest.fixture()
    def points(self) -> List[Dict]:
        return [{"ug1": ug1, "ua": float(ua), "ug2": 250.0, "ia": 30.0,
                 "ig2": _screen_ma(ug1, ua)}
                for ug1 in self.LEVELS for ua in range(100, 301, 10)]

    @pytest.mark.parametrize("ug1, ua", [
        (-7.05, 200.0), (-7.05, 207.0), (-7.0, 200.0), (-7.5, 153.0), (-13.5, 200.0),
        (-5.5, 200.0), (-7.0, 314.0), (-7.0, 87.0)],
        ids=["a reading", "between readings", "by a level, the next one a volt off",
             "between levels", "between levels far apart", "just above the last level",
             "past the last reading", "before the first"])
    def test_it_is_that_of_the_rest_point(self, points, ug1, ua):
        assert screen_current(points, ug1, ua, ug2_filter=250.0) == pytest.approx(
            _screen_ma(ug1, ua))

    @pytest.mark.parametrize("ug1, ua, screen", [
        (-5.0, 200.0, 250.0), (-16.1, 200.0, 250.0), (-7.0, 316.0, 250.0), (-7.0, 84.0, 250.0),
        (-7.0, 200.0, 256.0)],
        ids=["above the levels", "below them", "past the readings", "before them",
             "another screen"])
    def test_nothing_was_read_near(self, points, ug1, ua, screen):
        """... and that is not a screen that takes nothing."""
        assert screen_current(points, ug1, ua, ug2_filter=screen) is None

    def test_the_readings_of_another_screen_do_not_count(self, points):
        other = [dict(p, ug2=150.0, ig2=0.1) for p in points]
        assert screen_current(other + points, -7.0, 200.0, ug2_filter=250.0) == pytest.approx(5.0)

    def test_a_point_without_a_reading_does_not_count(self, points):
        missing = [dict(p, ua=p["ua"] + 5.0, ig2=None) for p in points]
        assert screen_current(missing + points, -7.0, 205.0) == pytest.approx(
            _screen_ma(-7.0, 205.0))
        assert screen_current(missing, -7.0, 205.0) is None

    def test_a_tube_without_a_screen_has_none(self):
        _, points = quick_triode("12AU7")
        assert screen_current(points, ug1_q=-10.0, ua_q=170.0) == 0.0

    def test_the_current_never_turns_round(self):
        """Beyond the levels of a tube near its cutoff the line would go
        under zero."""
        points = [{"ug1": ug1, "ua": ua, "ug2": 250.0, "ia": 1.0, "ig2": ig2}
                  for ug1, ig2 in ((-10.0, 0.1), (-9.0, 0.6)) for ua in (190.0, 210.0)]
        assert screen_current(points, -10.5, 200.0) == 0.0

    def test_the_power_of_the_screen(self):
        """The sheet of the EL84: 5.5 mA at 250 V and -7.3 V, 1.4 W."""
        assert compute_pg2(250.0, 5.5) == pytest.approx(1375.0)
        _, points = quick_pentode("EL84")
        current = screen_current(points, ug1_q=-7.3, ua_q=250.0, ug2_filter=250.0)
        assert compute_pg2(250.0, current) == pytest.approx(1375.0, rel=0.1)


# ---------------------------------------------------------------
# NFB (Negative Feedback)
# ---------------------------------------------------------------

class TestNFB:
    """``compute_nfb_effect``: a loop of ``db`` decibels divides the gain by
    D = 10^(db/20), and the output impedance by the depth the loop has with
    the load taken off (RDH 4th ed., ch. 7, sect. 1)."""

    @pytest.mark.parametrize("gain, zout, db", [
        (60.0, 38.5, 0.0), (60.0, 38.5, 6.0), (60.0, 38.5, 30.0), (10.0, 5.0, 40.0),
        (50.0, 0.0, 10.0),
    ], ids=["no loop", "6 dB", "30 dB", "more loop than gain", "nothing to divide"])
    def test_without_a_load_both_fall_alike(self, gain, zout, db):
        d = 10.0 ** (db / 20.0)
        closed = compute_nfb_effect({"gain": gain, "zout": zout, "load": None}, db)
        assert closed.pop("df_closed") is None
        assert closed == pytest.approx({
            "nfb_db": db, "gain_closed": gain / d,
            "gain_closed_db": 20.0 * math.log10(gain / d), "zout_closed": zout / d})

    @pytest.mark.parametrize("cut, resistance", [(2.0, 13.8), (10.0, 116.0), (100.0, 1271.0)])
    def test_the_example_of_the_handbook(self, cut, resistance):
        """RDH, ch. 7, sect. 1(ii)E: a 6V6-GT of mu 218 and gain 17. A loop
        that halves its gain divides its plate resistance by 13.8."""
        zout = 50.0
        load = zout * 17.0 / (218.0 - 17.0)       # what makes a gain of 17 out of 218
        closed = compute_nfb_effect(
            {"gain": 17.0, "zout": zout, "load": load}, 20.0 * math.log10(cut))
        assert closed["gain_closed"] == pytest.approx(17.0 / cut)
        assert zout / closed["zout_closed"] == pytest.approx(resistance, rel=0.005)
        assert closed["df_closed"] == pytest.approx(load / closed["zout_closed"])

    @pytest.mark.parametrize("gain, db", [(60.0, -3.0), (0.0, 6.0), (-5.0, 6.0)],
                             ids=["a loop that adds", "no gain", "a gain below zero"])
    def test_what_is_no_negative_feedback(self, gain, db):
        assert compute_nfb_effect({"gain": gain, "zout": 10.0, "load": None}, db) is None


# ---------------------------------------------------------------
# Ultralinear
# ---------------------------------------------------------------

class TestUltralinear:
    """A tube whose screen is on a tap of the primary: what the wrapper hands
    on, and a stage read off the curves of such a tube. The law of the tap
    itself -- test_coupling_paper_pins.py.

    Core formula: Ug2_eff = Ug2_nom * (1 - tap) + Ua * tap
    Sources: Hafler & Keroes 1951, Dempwolf §5.1.
    """

    def test_wrapper_ia_overrides_ug2(self):
        """Wrapper must replace ug2 with dynamic ul_screen_voltage."""
        model, _ = quick_pentode("EL84")
        wrapped = tapped(model, ug2_nom=250.0, tap=0.43)
        ua, ug1 = 200.0, -7.0
        # Direct model with dynamic Ug2
        ug2_eff = ul_screen_voltage(ua, 250.0, 0.43)
        expected_ia = model.ia(ua, ug1, ug2_eff)
        # Wrapper (ug2 arg should be ignored)
        actual_ia = wrapped.ia(ua, ug1, ug2=250.0)
        assert actual_ia == pytest.approx(expected_ia, rel=1e-10)

    def test_wrapper_forwards_attributes(self):
        """model_type, name, topology, pa_max, uh, ih forwarded."""
        model, _ = quick_pentode("EL84")
        wrapped = tapped(model, ug2_nom=250.0, tap=0.43)
        assert wrapped.model_type == model.model_type
        assert wrapped.name == model.name
        assert wrapped.topology == model.topology
        assert wrapped.pa_max == model.pa_max
        assert wrapped.uh == model.uh
        assert wrapped.ih == model.ih

    @staticmethod
    def _generate_ul_points(
        wrapped, ug2_nom: float,
    ) -> list:
        """Generate synthetic measurement points using UL-wrapped model."""
        pts = []
        for ua in range(10, 310, 10):
            for ug1_10 in range(-150, 1, 30):
                ug1 = ug1_10 / 10.0
                ia = wrapped.ia(float(ua), ug1, ug2_nom)
                pts.append({"ua": float(ua), "ug1": ug1, "ia": ia, "ug2": ug2_nom})
        return pts

    def test_ul_zout_trend_with_tap(self):
        """Higher tap → lower Zout, from the pentode down to the triode:
        there is a stage at each of them."""
        model, pts = quick_pentode("EL84")
        ug1_vals = sorted({round(p["ug1"], 1) for p in pts})
        ll = PushPullLoadLine(ub=300, ra_aa=8.0)

        zouts = {}
        for tap in [0.0, 0.2, 0.43, 1.0]:
            if tap == 0.0:
                m = model
                m_pts = pts
            else:
                m = tapped(model, ug2_nom=250.0, tap=tap)
                m_pts = self._generate_ul_points(m, 250.0)
            isects = find_intersections_model(
                m, ll, ug1_vals, ug2=250.0, ug1_bias=-7.0,
            )
            stage = compute_stage_params(isects, ll, ug1_bias=-7.0, points=m_pts)
            assert stage is not None, f"no stage at tap {tap}"
            zouts[tap] = stage["zout"]

        assert zouts[0.0] > zouts[0.2] > zouts[0.43] > zouts[1.0] > 0.0, zouts

    def test_ul_generate_scan_forwards(self):
        """generate_scan() forwards to underlying model (no UL transform)."""
        model, _ = quick_pentode("EL84")
        wrapped = tapped(model, ug2_nom=250.0, tap=0.20)
        grid = ScanGrid(ua=(0, 300, 30), ug1=(-15, 0, 3), ug2=(250, 250, 1), uh=6.3, ih=0.76)
        scan = wrapped.generate_scan(grid)
        assert len(scan) > 10 and scan == model.generate_scan(grid)


# ---------------------------------------------------------------
# model_gm_ra
# ---------------------------------------------------------------

class TestModelGmRa:
    """Verify model_gm_ra: finite-difference gm/ra from tube model.

    gm = dIa/dUg1 (central difference)
    ra = dUa/dIa  (central difference)
    mu = gm × ra
    """

    def test_cutoff_returns_none(self):
        """A tube cut off has no slope to tell; on the last of its current
        it still has one."""
        model, _ = quick_triode("12AX7")
        assert model_gm_ra(model, ua_q=150.0, ug1_q=-20.0) is None
        assert 0.0 < model_gm_ra(model, ua_q=150.0, ug1_q=-3.0)["gm"] < 0.1


# ---------------------------------------------------------------
# compute_pa_avg — average plate dissipation
# ---------------------------------------------------------------

class TestPaAvg:
    """Verify compute_pa_avg: numerical integration of Pa over signal cycle.

    Pa_avg = mean(Ua × Ia) over one sinusoidal cycle.
    For Class A: Pa_avg ≈ Pdc − Pout (DC current constant).
    For Class AB/B: Pa_avg differs because Ia_avg changes with signal.
    """

    # ── Class A: Pa_avg ≈ Pdc − Pout ────────────────────────────

    def test_class_a_triode_energy_conservation(self):
        """What the supply gives and the tube does not dissipate is in the
        load resistor: at least the square of the mean current times R, and
        the rest -- the signal -- grows as the square of the swing."""
        model, _ = quick_triode("12AX7")
        ll = ResistiveLoadLine(ub=250, ra=100.0)
        signal = []
        for swing in (0.1, 0.5):
            r = compute_pa_avg(model, ll, ug1_bias=-1.0, half_swing=swing, ub=250.0)
            in_the_resistor = r["pdc_avg_mw"] - r["pa_avg_mw"]
            dc_part = r["ia_avg"] ** 2 * 100.0      # mA² · kΩ = mW
            assert in_the_resistor > dc_part
            signal.append(in_the_resistor - dc_part)
        assert signal[1] / signal[0] == pytest.approx(25.0, rel=0.05)

    @pytest.mark.parametrize("name, swing", [
        ("6SN7", 4.0), ("ECC83", 1.5), ("EL84", 2.0), ("EL84", 7.0)])
    def test_a_resistive_stage_by_hand(self, name, swing):
        """The mean of the anode voltage times its current over a period,
        and of the current the supply gives."""
        stage = STAGES[name]
        read = compute_pa_avg(stage.model, stage.line, ug1_bias=stage.bias,
                              half_swing=swing, ug2=stage.ug2, ub=stage.ub)
        wanted = stage.by_hand(swing)
        assert {key: read[key] for key in ("pa_avg_mw", "pdc_avg_mw", "ia_avg")} == (
            pytest.approx({key: wanted[key] for key in ("pa_avg_mw", "pdc_avg_mw", "ia_avg")},
                          rel=0.002))
        assert read["pa_avg_mw"] <= read["pa_peak_mw"]
        assert read["n_not_converged"] == 0

    @pytest.mark.parametrize("line", [
        TransformerLoadLine(ub=250, ra_dc=0.1, ra_ac=5.2), PushPullLoadLine(ub=250, ra_aa=8.0)],
        ids=["a transformer", "a pair"])
    def test_a_stage_with_a_winding(self, line):
        """An EL84 in the stages of its sheet: under its 12 W, and less of
        it with the signal than without."""
        stage = STAGES["EL84"]
        quiet, loud = (compute_pa_avg(stage.model, line, ug1_bias=-8.0, half_swing=swing,
                                      ug2=250.0, ub=250.0) for swing in (0.2, 6.0))
        for read in (quiet, loud):
            assert 0.0 < read["pa_avg_mw"] < read["pdc_avg_mw"]
            assert read["pa_avg_mw"] < 12_000.0
        assert loud["pa_avg_mw"] < quiet["pa_avg_mw"]

    # ── Ia_avg increases with swing for pentode ──────────────────

    def test_a_stage_resting_near_the_knee_draws_less_with_more_swing(self):
        """EL84 at -7 V on 5 kOhm from 300 V rests near the knee: the swing
        is cut on the side of the large current, the mean current and the
        dissipation fall with it."""
        model, _ = quick_pentode("EL84")
        ll = ResistiveLoadLine(ub=300, ra=5.0)
        runs = [compute_pa_avg(model, ll, ug1_bias=-7.0, half_swing=swing,
                               ug2=250.0, ub=300.0) for swing in (1.0, 3.0, 5.0)]
        means = [r["ia_avg"] for r in runs]
        dissipations = [r["pa_avg_mw"] for r in runs]
        assert means == sorted(means, reverse=True) and means[0] > means[-1] * 1.1
        assert dissipations == sorted(dissipations, reverse=True)


    # ── Zero swing → Pa_avg = Pa_q ───────────────────────────────

    def test_zero_swing_returns_none(self):
        """Swing below threshold returns None."""
        model, _ = quick_triode("12AX7")
        ll = ResistiveLoadLine(ub=250, ra=100.0)
        r = compute_pa_avg(model, ll, ug1_bias=-1.0, half_swing=0.01, ub=250.0)
        assert r is None


    # ── DFT pa_signal_mw field ───────────────────────────────────

    def test_dft_includes_pa_avg(self):
        """compute_distortion_dft should include pa_avg_mw field."""
        from lm19.amplifier import compute_distortion_dft
        model, _ = quick_triode("12AX7")
        ll = ResistiveLoadLine(ub=250, ra=100.0)
        dist = compute_distortion_dft(model, ll, ug1_bias=-1.0, half_swing=0.5, ub=250.0)
        assert dist is not None
        assert "pa_avg_mw" in dist
        assert dist["pa_avg_mw"] > 0
        assert "pa_signal_mw" in dist

    def test_dft_pa_avg_matches_standalone(self):
        """DFT pa_avg_mw should be close to standalone compute_pa_avg."""
        from lm19.amplifier import compute_distortion_dft
        model, _ = quick_triode("12AX7")
        ll = ResistiveLoadLine(ub=250, ra=100.0)
        dist = compute_distortion_dft(model, ll, ug1_bias=-1.0, half_swing=0.5, ub=250.0)
        pa = compute_pa_avg(model, ll, ug1_bias=-1.0, half_swing=0.5, ub=250.0)
        assert dist is not None and pa is not None
        # Both integrate Pa over a cycle; should be close (different N but same physics)
        assert dist["pa_avg_mw"] == pytest.approx(pa["pa_avg_mw"], rel=0.05)

    def test_ul_wrapper_changes_pa_avg(self):
        """UL-wrapped pentode should give different Pa_avg than pentode."""
        model, _ = quick_pentode("EL84")
        ll = PushPullLoadLine(ub=300, ra_aa=8.0)
        pa_pent = compute_pa_avg(model, ll, ug1_bias=-7.0, half_swing=3.0, ug2=250.0, ub=300.0)
        wrapped = tapped(model, ug2_nom=250.0, tap=0.43)
        pa_ul = compute_pa_avg(wrapped, ll, ug1_bias=-7.0, half_swing=3.0, ug2=250.0, ub=300.0)
        assert pa_pent is not None and pa_ul is not None
        # UL changes the operating trajectory → Pa_avg differs
        assert pa_pent["pa_avg_mw"] != pytest.approx(pa_ul["pa_avg_mw"], rel=0.01)


# ---------------------------------------------------------------
# Grid current
# ---------------------------------------------------------------

class TestGridCurrent:
    """Where it sets in ends the swing upwards; how much of it flows nobody
    knows: the tester does not measure it."""

    def _make_intersections(self, ug1_range=(-10.0, 0.0), n=11):
        """Simple synthetic intersections spanning ug1_range."""
        pts = []
        for i in range(n):
            ug1 = ug1_range[0] + (ug1_range[1] - ug1_range[0]) * i / (n - 1)
            ua = 200.0 - 20.0 * (ug1 + 5.0)
            ia = max(0.0, 5.0 + 2.0 * (ug1 + 5.0))
            pts.append({"ug1": ug1, "ua": ua, "ia": ia})
        return pts

    def test_a_grid_at_its_cathode_ends_the_swing(self):
        isects = self._make_intersections(ug1_range=(-10.0, 0.5))
        hr = compute_headroom(isects, ug1_bias=-5.0)
        assert hr is not None
        assert hr["clip_pos"] == LIMIT_GRID_CURRENT


# ---------------------------------------------------------------
# Cross-validation: 5-point vs Chebyshev vs DFT (synthetic data)
# ---------------------------------------------------------------

class TestDistortionCrossValidation:
    """Compare distortion methods on identical synthetic data.

    Model = ground truth. All three methods should agree within
    their respective accuracy limits.
    """

    def test_thd_5point_vs_chebyshev_triode(self):
        """12AX7: 5-point and Chebyshev THD should be close."""
        model, pts = quick_triode("12AX7")
        ll = ResistiveLoadLine(ub=250, ra=100.0)
        ug1_vals = sorted({round(p["ug1"], 1) for p in pts})
        isects = find_intersections_model(model, ll, ug1_vals)

        # Use wider bias and swing so Chebyshev has enough points
        d5 = compute_distortion(isects, ug1_bias=-1.5, half_swing=1.0)
        dc = compute_distortion_chebyshev(isects, ug1_bias=-1.5, half_swing=1.0)
        assert not (d5 is None or dc is None)
        assert d5["thd"] == pytest.approx(dc["thd"], rel=0.5), (
            f"5pt THD={d5['thd']:.2f}% vs Cheby THD={dc['thd']:.2f}%"
        )

    def test_thd_5point_vs_dft_triode(self):
        """12AX7: 5-point and DFT THD should be close."""
        model, pts = quick_triode("12AX7")
        ll = ResistiveLoadLine(ub=250, ra=100.0)
        ug1_vals = sorted({round(p["ug1"], 1) for p in pts})
        isects = find_intersections_model(model, ll, ug1_vals)

        # a swing over two levels to each side: between neighbouring ones
        # 5-point has nothing to read the third harmonic from
        d5 = compute_distortion(isects, ug1_bias=-1.5, half_swing=1.0)
        dd = compute_distortion_dft(model, ll, ug1_bias=-1.5, half_swing=1.0)
        assert d5 is not None and dd is not None
        assert d5["thd"] == pytest.approx(dd["thd"], rel=0.05), (
            f"5pt THD={d5['thd']:.2f}% vs DFT THD={dd['thd']:.2f}%"
        )

    def test_thd_chebyshev_vs_dft_triode(self):
        """12AX7: Chebyshev and DFT THD should be close."""
        model, pts = quick_triode("12AX7")
        ll = ResistiveLoadLine(ub=250, ra=100.0)
        ug1_vals = sorted({round(p["ug1"], 1) for p in pts})
        isects = find_intersections_model(model, ll, ug1_vals)

        dc = compute_distortion_chebyshev(isects, ug1_bias=-1.5, half_swing=1.0)
        dd = compute_distortion_dft(model, ll, ug1_bias=-1.5, half_swing=1.0)
        assert not (dc is None or dd is None)
        assert dc["thd"] == pytest.approx(dd["thd"], rel=0.5), (
            f"Cheby THD={dc['thd']:.2f}% vs DFT THD={dd['thd']:.2f}%"
        )

    def test_pout_agreement_all_methods(self):
        """All three methods should agree on Pout within 20%."""
        model, pts = quick_pentode("EL84")
        ll = ResistiveLoadLine(ub=300, ra=5.0)
        ug1_vals = sorted({round(p["ug1"], 1) for p in pts})
        isects = find_intersections_model(model, ll, ug1_vals, ug2=250.0)

        d5 = compute_distortion(isects, ug1_bias=-7.0, half_swing=3.0)
        dc = compute_distortion_chebyshev(isects, ug1_bias=-7.0, half_swing=3.0)
        dd = compute_distortion_dft(model, ll, ug1_bias=-7.0, half_swing=3.0, ug2=250.0)

        pouts = []
        for d, name in [(d5, "5pt"), (dc, "cheby"), (dd, HD_METHOD_DFT)]:
            if d and d.get("pout_mw", 0) > 0:
                pouts.append((name, d["pout_mw"]))
        assert len(pouts) >= 2, "Need at least 2 methods to compare"
        # All Pout values within 20% of each other
        for i in range(1, len(pouts)):
            assert pouts[i][1] == pytest.approx(pouts[0][1], rel=0.2), (
                f"{pouts[i][0]} Pout={pouts[i][1]:.0f} vs {pouts[0][0]} Pout={pouts[0][1]:.0f}"
            )

    # ── Strict tolerance: well-behaved operating points ─────────

    def test_strict_thd_el84_5pt_vs_dft(self):
        """EL84 at Ub=300, Ra=5k, Ug1=-7, 3V swing: THD within 10%."""
        model, pts = quick_pentode("EL84")
        ll = ResistiveLoadLine(ub=300, ra=5.0)
        ug1_vals = sorted({round(p["ug1"], 1) for p in pts})
        isects = find_intersections_model(model, ll, ug1_vals, ug2=250.0)

        d5 = compute_distortion(isects, ug1_bias=-7.0, half_swing=3.0)
        dd = compute_distortion_dft(model, ll, ug1_bias=-7.0, half_swing=3.0, ug2=250.0)
        assert d5 is not None and dd is not None
        assert d5["thd"] == pytest.approx(dd["thd"], rel=0.10), (
            f"5pt THD={d5['thd']:.2f}% vs DFT THD={dd['thd']:.2f}%"
        )

    def test_strict_pout_el84_5pt_vs_dft(self):
        """EL84: Pout from 5-point and DFT within 5%."""
        model, pts = quick_pentode("EL84")
        ll = ResistiveLoadLine(ub=300, ra=5.0)
        ug1_vals = sorted({round(p["ug1"], 1) for p in pts})
        isects = find_intersections_model(model, ll, ug1_vals, ug2=250.0)

        d5 = compute_distortion(isects, ug1_bias=-7.0, half_swing=3.0)
        dd = compute_distortion_dft(model, ll, ug1_bias=-7.0, half_swing=3.0, ug2=250.0)
        assert d5 is not None and dd is not None
        assert d5["pout_mw"] == pytest.approx(dd["pout_mw"], rel=0.05), (
            f"5pt Pout={d5['pout_mw']:.0f} vs DFT Pout={dd['pout_mw']:.0f}"
        )

    def test_strict_thd_12au7_5pt_vs_dft(self):
        """12AU7 at Ub=250, Ra=47k, Ug1=-8, 3V: THD within 15%."""
        model, pts = quick_triode("12AU7")
        ll = ResistiveLoadLine(ub=250, ra=47.0)
        ug1_vals = sorted({round(p["ug1"], 1) for p in pts})
        isects = find_intersections_model(model, ll, ug1_vals)

        d5 = compute_distortion(isects, ug1_bias=-8.0, half_swing=3.0)
        dd = compute_distortion_dft(model, ll, ug1_bias=-8.0, half_swing=3.0)
        assert d5 is not None and dd is not None
        assert d5["thd"] == pytest.approx(dd["thd"], rel=0.15), (
            f"5pt THD={d5['thd']:.2f}% vs DFT THD={dd['thd']:.2f}%"
        )

    def test_hd2_dominant_for_triode(self):
        """Triode: HD2 > HD3 (asymmetric transfer characteristic)."""
        model, pts = quick_triode("12AX7")
        ll = ResistiveLoadLine(ub=250, ra=100.0)
        ug1_vals = sorted({round(p["ug1"], 1) for p in pts})
        isects = find_intersections_model(model, ll, ug1_vals)

        # a swing that takes in a level between the bias and each end (the
        # levels stand 0.5 V apart): over one step 5-point reads no HD3. It
        # stays half a volt short of the grid current, as the stages of the
        # ECC83 sheet do: centred on the straight stretch above, where the
        # two half-waves are alike, a high-mu triode has no HD2 to speak of.
        for method, dist in [
            ("5pt", compute_distortion(isects, ug1_bias=-1.5, half_swing=1.0)),
            (HD_METHOD_DFT, compute_distortion_dft(model, ll, ug1_bias=-1.5, half_swing=1.0)),
        ]:
            assert dist
            assert dist["hd2"] > 2.0 * dist["hd3"], (
                f"{method}: HD2={dist['hd2']:.2f}% should > HD3={dist['hd3']:.2f}%"
            )


# ---------------------------------------------------------------
# Cross-validation: model_gm_ra vs numerical (synthetic data)
# ---------------------------------------------------------------

class TestGmRaCrossValidation:
    """The slopes read off a scan against those of the model it was made
    from, at the rest point of a stage."""

    @pytest.mark.parametrize("make, tube, ub, ra, ug2, biases", [
        (quick_triode, "12AX7", 250, 100.0, 0.0, (-1.0, -2.0)),
        (quick_triode, "12AU7", 250, 10.0, 0.0, (-6.0, -8.0, -10.0)),
        (quick_pentode, "EL84", 300, 5.0, 250.0, (-7.0, -9.0)),
        (quick_pentode, "EL34", 400, 3.5, 250.0, (-15.0, -20.0))])
    def test_on_the_levels_and_between_them(self, make, tube, ub, ra, ug2, biases):
        """The transconductance to two percent - of a 12AX7 to three and a half:
        the curves read together for it are those of all the volts it draws a
        current over -; the anode resistance to eight, by the knee of a pentode,
        where it changes with every volt."""
        model, pts = make(tube)
        isects = find_intersections_model(
            model, ResistiveLoadLine(ub, ra), sorted({p["ug1"] for p in pts}), ug2=ug2)
        for bias in biases:
            rest = interp_intersection(isects, bias)
            wanted = model_gm_ra(model, ua_q=rest["ua"], ug1_q=bias, ug2=ug2)
            read = _numerical_gm_ra(pts, isects, ug1_bias=bias)
            assert read["gm"] == pytest.approx(wanted["gm"], rel=0.035 if tube == "12AX7" else 0.02), bias
            assert read["ra"] == pytest.approx(wanted["ra"], rel=0.08), bias

    def test_a_sweep_of_the_swing_on_the_curves_and_on_the_model(self):
        """Read at the same swings, the two agree row by row."""
        stage = STAGES["6SN7"]
        curves, model = (sweep_amplitude(stage.points, stage.line, ug1_bias=stage.bias,
                                         steps=6, model=given)
                         for given in (None, stage.model))
        assert [r["half_swing"] for r in curves] == pytest.approx(
            [r["half_swing"] for r in model])
        for read, wanted in zip(curves, model):
            assert read["thd"] == pytest.approx(wanted["thd"], abs=0.03)


class TestUg2FilterFallbackWarns:
    """An empty Ug2-filter result falls back to the UNFILTERED set —
    that mixes screen levels and must warn at the default INFO level (the
    old log.debug was invisible, two other sites were fully silent)."""

    def test_removed_all_points_warns(self, caplog):
        import logging
        from lm19.amplifier.distortion import group_curves_by_ug1
        pts = [{"ua": 100.0, "ug1": -2.0, "ug2": 250.0, "ia": 5.0},
               {"ua": 200.0, "ug1": -2.0, "ug2": 250.0, "ia": 9.0}]
        with caplog.at_level(logging.WARNING,
                             logger="lm19.amplifier.tube_curves"):
            curves = group_curves_by_ug1(pts, ug2_filter=999.0)
        assert curves, "fallback must still return the full set"
        assert any("removed all points" in r.getMessage()
                   for r in caplog.records), "fallback stayed silent"

    def test_matching_filter_does_not_warn(self, caplog):
        import logging
        from lm19.amplifier.distortion import group_curves_by_ug1
        pts = [{"ua": 100.0, "ug1": -2.0, "ug2": 250.0, "ia": 5.0}]
        with caplog.at_level(logging.WARNING,
                             logger="lm19.amplifier.tube_curves"):
            group_curves_by_ug1(pts, ug2_filter=250.0)
        assert not caplog.records


class TestComputeHdValidationAndSignals:
    """Silent HD-method fallbacks and unaccounted Newton
    divergence in compute_pa_avg."""

    def test_unknown_hd_method_raises(self):
        from lm19.amplifier.sweeps import _compute_hd
        from lm19.amplifier import ResistiveLoadLine
        ll = ResistiveLoadLine(ub=250.0, ra=5.0)
        with pytest.raises(ValueError):
            _compute_hd("cheby", [], None, ll, -2.0)   # typo, not 'chebyshev'

    def test_dft_without_model_warns_and_falls_back(self, caplog):
        import logging
        from lm19.amplifier.sweeps import _compute_hd
        from lm19.amplifier import ResistiveLoadLine
        ll = ResistiveLoadLine(ub=250.0, ra=5.0)
        with caplog.at_level(logging.WARNING,
                             logger="lm19.amplifier.sweeps"):
            _compute_hd(HD_METHOD_DFT, [], None, ll, -2.0)
        assert any("falling back to 5-point" in r.getMessage()
                   for r in caplog.records),             "dft->5point fallback stayed silent"
