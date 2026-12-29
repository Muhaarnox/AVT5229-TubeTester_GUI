"""A pair read by the 5-point method needs a measured level between the
bias and the ends of its swing.

The method reads the odd harmonics of a pair off its composite at half
the swing, against the chord from the bias to the end, and between its
points the composite is a straight line. A swing whose bias and ends
stand on three measured levels with none between reads HD3 = 0 - and
HD2 = 0, cancelled by the pair - whatever the tube: the figures of no
stage. Such a swing gives no figures and names why, in the panel, on
the line of the plot and in the report; a swing that takes in a level
on each side is read as before.
"""

from __future__ import annotations

from typing import Dict, List

import pytest

from app.amplifier_report import dist_error_html
from app.report import ReportStage, build_report_lines
from i18n_setup import t, translator_for
from lm19.amp_engine import AmplifierEngine, AmpParams
from lm19.amplifier.constants import (
    CIRCUIT_PP,
    DIST_ERR_PP_NO_LEVEL_BETWEEN,
    HD_METHOD_5POINT,
    HD_METHOD_CHEBYSHEV,
)
from lm19.amplifier.distortion import (
    KEY_GRID_CATHODE,
    diagnose_pp_distortion,
    five_point_on_composite,
    pp_distortion,
)
from lm19.amplifier.loadlines import PushPullLoadLine
from lm19.amplifier.pair_composite import Composite
from lm19.amplifier.sweeps import sweep_pp_amplitude, sweep_ra_pp
from lm19.constants import GRID_LEVEL_SPREAD_V, SOURCE_MEASUREMENTS

pytestmark = [pytest.mark.smoke_analysis]

EN = translator_for("en")
REASON_KEY = f"amp.dist_err_{DIST_ERR_PP_NO_LEVEL_BETWEEN}"

# ── module local constants ──
# A triode by the 3/2 law, Ia = K * (Ug1 + Ua/MU)^1.5, cut off below
# zero: resting near cut-off, its composite bends hard within a swing of
# a few volts.
K_MA = 0.3
K_TUBE_B_MA = 0.36             # the second tube of a pair of two
MU = 8.0
UB_V = 250.0
RAA_KOHM = 8.0
UA_GRID_V = [float(ua) for ua in range(10, 410, 10)]
LOWEST_LEVEL_V = -32.0
HIGHEST_LEVEL_V = 0.0
COARSE_STEP_V = 2.0
FINE_STEP_V = 0.5
NEAR_CUTOFF_BIAS_V = LOWEST_LEVEL_V + COARSE_STEP_V
# Two volts below the highest level: a tube of the pair comes to it after one
# step, whichever way the drive goes, and the swing is held there.
NEAR_ZERO_BIAS_V = HIGHEST_LEVEL_V - COARSE_STEP_V
SET_SWING_V = 6.0
# Inside the levels, close enough to cut-off for a swing of two steps to
# take in a level on each side and to bend the composite well inside it.
INNER_BIAS_V = -26.0
# What a fine scan of the same stage reads at a swing of one coarse step:
# the odd harmonics the coarse scan cannot see are several percent.
FINE_HD3_FLOOR_PCT = 1.0
# The odd harmonics read near cut-off with a level inside each half:
# hundredths of a percent and more, where a straight read gives 1e-14 %.
READ_HD3_FLOOR_PCT = 0.01
# Steps of the swing sweep that put one of its swings on exactly one
# coarse step: from 0.5 V to the 26 V up to the highest level by 1.5.
SWEEP_STEPS = 18
SWING_TOLERANCE_V = 1e-9
# A composite that bends everywhere about the bias, odd as a matched
# pair's: c(x) = SLOPE * x + CUBE * x^3.
SLOPE_MA_PER_V = 5.0
CUBE_MA_PER_V3 = 0.2
REST_MA = 20.0
NUDGE_V = 1e-6


def _ia(ua: float, ug1: float, k: float = K_MA) -> float:
    return k * max(0.0, ug1 + ua / MU) ** 1.5


def _levels(step: float) -> List[float]:
    count = int(round((HIGHEST_LEVEL_V - LOWEST_LEVEL_V) / step))
    return [LOWEST_LEVEL_V + step * i for i in range(count + 1)]


def _scan(step: float, k: float = K_MA) -> List[Dict]:
    return [{"ua": ua, "ug1": ug1, "ia": _ia(ua, ug1, k), "series_id": 0}
            for ug1 in _levels(step) for ua in UA_GRID_V]


def _line() -> PushPullLoadLine:
    return PushPullLoadLine(UB_V, ra_aa=RAA_KOHM)


# (how a point of a composite stands to the scans: nowhere outside them)
INSIDE_THE_SCAN = dict.fromkeys((
    "scan_above_v", "scan_above_slope", "scan_guessed_v", "scan_guessed_ma",
    "scan_below_v", "scan_below_ma"), 0.0)


def _composite(drives: List[float], bias: float) -> Composite:
    out: List[Dict] = []
    for drive in drives:
        x = drive - bias
        current = SLOPE_MA_PER_V * x + CUBE_MA_PER_V3 * x ** 3
        half = current * RAA_KOHM / 4.0
        out.append({"ug1": drive, "ia_composite": current,
                    "ia_a": REST_MA + current / 2.0, "ia_b": REST_MA - current / 2.0,
                    "ua_a": UB_V - half, "ua_b": UB_V + half,
                    f"{KEY_GRID_CATHODE}_a": bias + x, f"{KEY_GRID_CATHODE}_b": bias - x,
                    **INSIDE_THE_SCAN})
    return Composite(
        points=out, rest_point={"ug1": bias, "ua": UB_V, "ia": REST_MA}, iq_ma=REST_MA,
        iq_b_ma=None, direct_ma=0.0, rest_outside_scan_v=0.0, tails=())


def _engine() -> AmplifierEngine:
    engine = AmplifierEngine()
    engine.set_data(_scan(COARSE_STEP_V), series_labels={}, srk=None,
                    is_triode=True, series_models=None)
    return engine


def _params(bias: float, swing: float, method: str) -> AmpParams:
    return AmpParams(circuit=CIRCUIT_PP, ub=UB_V, ug1_bias=bias,
                     half_swing=swing, pp_raa=RAA_KOHM, hd_method=method,
                     series_id=0, sources=[SOURCE_MEASUREMENTS])


class TestThreeLevelsInTheSwing:

    def test_a_swing_of_one_step_gives_no_figures(self) -> None:
        assert pp_distortion(_scan(COARSE_STEP_V), _line(),
                             NEAR_CUTOFF_BIAS_V,
                             half_swing=COARSE_STEP_V) is None

    def test_the_reason_is_named(self) -> None:
        assert diagnose_pp_distortion(
            _scan(COARSE_STEP_V), _line(), NEAR_CUTOFF_BIAS_V,
            half_swing=COARSE_STEP_V) == DIST_ERR_PP_NO_LEVEL_BETWEEN

    def test_a_swing_held_by_the_highest_level_is_judged_as_held(
        self,
    ) -> None:
        # set wider than the levels allow: read at one step, and the
        # reason is that of the swing read, not of the one set
        assert pp_distortion(_scan(COARSE_STEP_V), _line(),
                             NEAR_ZERO_BIAS_V,
                             half_swing=SET_SWING_V) is None
        assert diagnose_pp_distortion(
            _scan(COARSE_STEP_V), _line(), NEAR_ZERO_BIAS_V,
            half_swing=SET_SWING_V) == DIST_ERR_PP_NO_LEVEL_BETWEEN

    def test_the_lowest_level_holds_none(self) -> None:
        """The tube that comes below it is all but cut off; the other
        carries the signal, on levels it was measured at."""
        dist = pp_distortion(_scan(COARSE_STEP_V), _line(),
                             NEAR_CUTOFF_BIAS_V, half_swing=SET_SWING_V)
        assert dist is not None and dist["half_swing"] == SET_SWING_V

    def test_an_unset_swing_is_judged_too(self) -> None:
        assert pp_distortion(_scan(COARSE_STEP_V), _line(),
                             NEAR_ZERO_BIAS_V) is None
        assert diagnose_pp_distortion(
            _scan(COARSE_STEP_V), _line(),
            NEAR_ZERO_BIAS_V) == DIST_ERR_PP_NO_LEVEL_BETWEEN

    def test_a_pair_of_two_tubes_is_judged_alike(self) -> None:
        tube_b = _scan(COARSE_STEP_V, K_TUBE_B_MA)
        assert pp_distortion(_scan(COARSE_STEP_V), _line(),
                             NEAR_CUTOFF_BIAS_V, points_b=tube_b,
                             half_swing=COARSE_STEP_V) is None
        assert diagnose_pp_distortion(
            _scan(COARSE_STEP_V), _line(), NEAR_CUTOFF_BIAS_V,
            points_b=tube_b,
            half_swing=COARSE_STEP_V) == DIST_ERR_PP_NO_LEVEL_BETWEEN

    def test_the_stage_refused_has_odd_harmonics_to_read(self) -> None:
        fine = pp_distortion(_scan(FINE_STEP_V), _line(),
                             NEAR_CUTOFF_BIAS_V, half_swing=COARSE_STEP_V)
        assert fine is not None
        assert fine["half_swing"] == pytest.approx(COARSE_STEP_V)
        assert fine["hd3"] > FINE_HD3_FLOOR_PCT

    def test_a_level_inside_each_half_is_read(self) -> None:
        dist = pp_distortion(_scan(COARSE_STEP_V), _line(), INNER_BIAS_V,
                             half_swing=2.0 * COARSE_STEP_V)
        assert dist is not None
        assert dist["hd3"] > READ_HD3_FLOOR_PCT


class TestWhereALevelStandsBetween:
    """A point nearer the bias or an end than the readings of one level
    spread stands at it; one farther in stands between."""

    SWING_V = 2.0
    BIAS = 0.0

    def _read(self, drives: List[float]) -> bool:
        dist = five_point_on_composite(
            _composite(drives, self.BIAS), _line(), self.BIAS, self.SWING_V)
        return dist is not None

    def test_three_points_at_the_bias_and_the_ends_are_not_read(
        self,
    ) -> None:
        assert not self._read([-4.0, -2.0, 0.0, 2.0, 4.0])

    def test_a_point_within_the_spread_of_the_bias_stands_at_it(
        self,
    ) -> None:
        assert not self._read([-4.0, -2.0, GRID_LEVEL_SPREAD_V, 2.0, 4.0])

    def test_a_point_past_the_spread_of_the_bias_stands_between(
        self,
    ) -> None:
        assert self._read(
            [-4.0, -2.0, GRID_LEVEL_SPREAD_V + NUDGE_V, 2.0, 4.0])

    def test_a_point_within_the_spread_of_an_end_stands_at_it(
        self,
    ) -> None:
        assert not self._read(
            [-4.0, -2.0, 0.0, self.SWING_V - GRID_LEVEL_SPREAD_V, 4.0])

    def test_a_point_past_the_spread_of_an_end_stands_between(
        self,
    ) -> None:
        assert self._read(
            [-4.0, -2.0, 0.0,
             self.SWING_V - GRID_LEVEL_SPREAD_V - NUDGE_V, 4.0])

    def test_a_point_in_the_lower_half_alone_is_read(self) -> None:
        assert self._read([-4.0, -2.0, -1.0, 0.0, 2.0, 4.0])

    def test_a_point_in_the_upper_half_alone_is_read(self) -> None:
        assert self._read([-4.0, -2.0, 0.0, 1.0, 2.0, 4.0])


class TestTheStageSaysWhy:

    @pytest.mark.parametrize("method", [HD_METHOD_5POINT,
                                        HD_METHOD_CHEBYSHEV])
    def test_the_analysis_has_no_figures_and_names_why(
        self, method: str,
    ) -> None:
        result = _engine().analyze(
            _params(NEAR_ZERO_BIAS_V, SET_SWING_V, method))
        assert result.pp_dist is None
        assert result.pp_dist_error == DIST_ERR_PP_NO_LEVEL_BETWEEN
        assert result.working_line.hd is None
        assert result.working_line.hd_error == DIST_ERR_PP_NO_LEVEL_BETWEEN

    @pytest.mark.parametrize("method", [HD_METHOD_5POINT,
                                        HD_METHOD_CHEBYSHEV])
    def test_the_line_of_the_plot_names_why(self, method: str) -> None:
        view = _engine().compute_working_line(
            _params(NEAR_ZERO_BIAS_V, SET_SWING_V, method))
        assert view.hd is None
        assert view.hd_error == DIST_ERR_PP_NO_LEVEL_BETWEEN

    def test_a_stage_inside_the_levels_keeps_its_figures(self) -> None:
        result = _engine().analyze(
            _params(INNER_BIAS_V, 2.0 * COARSE_STEP_V, HD_METHOD_5POINT))
        assert result.pp_dist is not None
        assert result.pp_dist["hd3"] > READ_HD3_FLOOR_PCT

    def test_the_report_says_why_in_words(self) -> None:
        params = _params(NEAR_ZERO_BIAS_V, SET_SWING_V, HD_METHOD_5POINT)
        view = _engine().compute_working_line(params)
        lines = build_report_lines(
            "6N1P", "P1", stage=ReportStage(
                params=params, figures=None, failure=view.hd_error),
            tr=EN)
        reason = EN(REASON_KEY)
        assert reason != REASON_KEY
        assert ("body", f"Distortion: not computed — {reason}") in lines

    def test_the_panel_says_why_in_words(self) -> None:
        said = dist_error_html(DIST_ERR_PP_NO_LEVEL_BETWEEN)
        assert said == t(REASON_KEY)
        assert said != t("amp.analysis_failed")

class TestTheSweepsLeaveItOut:

    def test_the_swing_sweep_has_no_row_at_one_step(self) -> None:
        rows = sweep_pp_amplitude(_scan(COARSE_STEP_V), _line(),
                                  INNER_BIAS_V, steps=SWEEP_STEPS)
        swings = [row["half_swing"] for row in rows]
        assert not any(abs(swing - COARSE_STEP_V) < SWING_TOLERANCE_V
                       for swing in swings)
        for kept in (3.5, 5.0):
            assert any(abs(swing - kept) < SWING_TOLERANCE_V
                       for swing in swings), kept
        assert all(row["hd3"] > READ_HD3_FLOOR_PCT for row in rows)

    def test_the_load_sweep_at_one_step_has_no_rows(self) -> None:
        assert sweep_ra_pp(_scan(COARSE_STEP_V), UB_V, RAA_KOHM / 2.0,
                           RAA_KOHM * 2.0, INNER_BIAS_V,
                           half_swing=COARSE_STEP_V, steps=5) == []

    def test_the_load_sweep_at_two_steps_has_its_rows(self) -> None:
        rows = sweep_ra_pp(_scan(COARSE_STEP_V), UB_V, RAA_KOHM / 2.0,
                           RAA_KOHM * 2.0, INNER_BIAS_V,
                           half_swing=2.0 * COARSE_STEP_V, steps=5)
        assert len(rows) == 5
        assert all(row["hd3"] > READ_HD3_FLOOR_PCT for row in rows)
