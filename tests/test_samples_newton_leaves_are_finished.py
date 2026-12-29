"""A sample of the stage the Newton solve cannot finish is finished in a
bracket where its circuit equation has one root.

Newton cycles where a model bends sharply: at the knee of a pentode a
step from the flat part of a curve lands on its steep part, and the step
back overshoots again. On a Dempwolf fit of an EL84 (single-ended, 300 V
on 5 kOhm, -8 V, a 6 V swing) Newton stops on 117 of 1024 samples: read
where it stopped, the THD comes out 21.9 % instead of 15.9 %, and the
two-tone IMD and the feedback loop give no figure at all. The circuit
equation there only grows along the line and has one root. A sample
Newton has solved is not touched, and a sample whose equation has more
than one root stays unsolved: which one the circuit takes is not the
solver's to choose.
"""
from __future__ import annotations

import math
from typing import Callable, Sequence, Tuple

import numpy as np
import pytest

import lm19.amplifier.circuit_solver as circuit_solver
import lm19.amplifier.dft as dft
from lm19.amp_engine import WARN_FIGURES_NOT_TO_TRUST, AmplifierEngine, AmpParams
from lm19.amplifier import (
    ResistiveLoadLine,
    compute_closed_loop_model,
    compute_distortion_dft,
    compute_imd_model,
    compute_pa_avg,
    figures_not_to_trust,
)
from lm19.amplifier.constants import (
    CIRCUIT_SE,
    FIXED_POINT_CONVERGENCE_MA,
    HD_METHOD_DFT,
    N_PA_SAMPLES,
)
from lm19.amplifier.circuit_solver import (
    _DFT_NEWTON_MAX_ITER_SE,
    _NEWTON_DERIV_MIN,
    _NEWTON_KICK_STEP_V,
    _NEWTON_PROBE_STEP_V,
    _newton_solve_vec,
)
from lm19.constants import MODEL_TYPE_DEMPWOLF, SOURCE_MEASUREMENTS
from lm19.tube_model_base import model_ia_array
from lm19.tube_sim import quick_pentode
from tests._real_data import EL84_ER_L1_PENT, real_fit, real_points

Tube = Callable[[np.ndarray, np.ndarray], np.ndarray]

# ── module local constants ──

# A tube whose current rises over a couple of volts at the knee and stays
# flat above it, on a line carrying (Ub - Ua) / Ra. Started at mid-line,
# Newton steps from the flat part to the bottom of the line and back to
# its top for as long as it is let.
UB = 300.0
RA = 5.0
KNEE_V = 30.0
KNEE_WIDTH_V = 2.0
FULL_MA = 60.0          # above the knee, at a grid of zero
PER_GRID_MA = 4.0       # lost per volt of negative grid
START_V = 150.0
# started below the root, Newton stops below it too: the bracket has to
# be widened up to the root
LOW_START_V = 10.0
# a dip of the current between the knee and the top of the line: the
# equation then crosses zero three times
DIP_MA = 50.0
DIP_AT_V = 100.0
DIP_WIDTH_V = 10.0
# drive levels whose roots stand at the knee (Newton cycles) and far
# above it (Newton converges in a few steps)
AT_THE_KNEE = (0.0, 0.5, -0.5)
ABOVE_THE_KNEE = (-10.0, -9.5)
ROOTS_OF_THE_DIP = 3
# halvings of [0, Ub] down to the last bit of a double
BISECTION_STEPS = 64
FINE_GRID_POINTS = 30001
# the root is pinned closer than the slope of the knee turns the
# solve's tolerance into volts
ROOT_V = 1e-6

# The scene of the finding: a Dempwolf fit of an EL84 pentode.
SCENE_UB = 300.0
SCENE_RA = 5.0
SCENE_BIAS = -8.0
SCENE_UG2 = 249.0
SCENE_SWINGS = (6.0, 8.0)
DFT_SAMPLES = 1024
HARMONICS = range(2, 10)
LOOP_DB = 20.0
DB_PER_DECADE = 20.0
GAIN_PROBE_V = 0.01
SAME_OUTPUT_REL = 1e-7
DRIVE_ROUNDS = 60
NO_PA_LIMIT_W = 1000.0
# the solve and the bisection by hand stop at different, both tiny,
# residuals; the loop by hand matches its output tighter than the
# analysis does
SAME_FIGURE_REL = 1e-4
SAME_LOOP_REL = 0.01


# ── the tube with a knee ──────────────────────────────────────────────

def _knee_tube(ua: np.ndarray, ug1: np.ndarray) -> np.ndarray:
    """A rational step (a square root, nothing transcendental): the
    same arithmetic whether a sample is solved alone or in a batch."""
    ua = np.asarray(ua, dtype=float)
    x = (ua - KNEE_V) / KNEE_WIDTH_V
    step = 0.5 * (1.0 + x / np.sqrt(1.0 + x * x))
    return (FULL_MA + PER_GRID_MA * np.asarray(ug1, dtype=float)) * step


def _dipped_tube(ua: np.ndarray, ug1: np.ndarray) -> np.ndarray:
    ua = np.asarray(ua, dtype=float)
    dip = DIP_MA / (1.0 + ((ua - DIP_AT_V) / DIP_WIDTH_V) ** 2)
    return _knee_tube(ua, ug1) - dip


def _line(ua: np.ndarray) -> np.ndarray:
    return (UB - np.asarray(ua, dtype=float)) / RA


def _residual(tube: Tube, ua: np.ndarray, ug1: np.ndarray) -> np.ndarray:
    return tube(ua, ug1) - _line(ua)


def _bisected(tube: Tube, drive: np.ndarray) -> np.ndarray:
    """The root of every sample by plain bisection on [0, Ub]."""
    low, high = np.zeros(len(drive)), np.full(len(drive), UB)
    for _ in range(BISECTION_STEPS):
        middle = 0.5 * (low + high)
        above = _residual(tube, middle, drive) > 0.0
        high = np.where(above, middle, high)
        low = np.where(above, low, middle)
    return 0.5 * (low + high)


def _crossings(tube: Tube, ug1: float) -> int:
    fine = np.linspace(0.0, UB, FINE_GRID_POINTS)
    signs = np.sign(_residual(tube, fine, np.full(fine.shape, ug1)))
    return int(np.count_nonzero(np.diff(signs) != 0))


def _newton_alone(tube: Tube, ug1: float, start: float) -> Tuple[float, bool]:
    """The per-sample Newton loop the vector solve mirrors."""
    ua = start
    for _ in range(_DFT_NEWTON_MAX_ITER_SE):
        err = float(_residual(tube, np.array([ua]), np.array([ug1]))[0])
        if abs(err) < FIXED_POINT_CONVERGENCE_MA:
            return ua, True
        probe = ua + _NEWTON_PROBE_STEP_V
        err2 = float(_residual(tube, np.array([probe]), np.array([ug1]))[0])
        deriv = (err2 - err) / _NEWTON_PROBE_STEP_V
        if abs(deriv) > _NEWTON_DERIV_MIN:
            ua = ua - err / deriv
        else:
            ua = ua + (_NEWTON_KICK_STEP_V if err > 0 else -_NEWTON_KICK_STEP_V)
        ua = max(0.0, ua)
    return ua, False


def _solve(tube: Tube, drive: Sequence[float],
           start: float = START_V) -> Tuple[np.ndarray, int, float]:
    return _newton_solve_vec(tube, _line, np.array(drive, dtype=float),
                             start, _DFT_NEWTON_MAX_ITER_SE)


class TestASampleNewtonCannotFinish:

    def test_newton_alone_leaves_the_knee(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The control: without the bracket the samples stay where
        Newton stopped — the scene is the one the bracket is for."""
        monkeypatch.setattr(circuit_solver, "_finish_in_a_bracket",
                            lambda *args: None)
        ua, unsolved, _worst = _solve(_knee_tube, AT_THE_KNEE)
        assert unsolved == len(AT_THE_KNEE)
        assert np.all(np.abs(ua - _bisected(_knee_tube, np.array(
            AT_THE_KNEE))) > KNEE_WIDTH_V)

    def test_it_is_finished_in_a_bracket(self) -> None:
        drive = np.array(AT_THE_KNEE)
        assert [_crossings(_knee_tube, g) for g in drive] == [1] * len(drive)
        ua, unsolved, worst = _solve(_knee_tube, drive)
        assert (unsolved, worst) == (0, 0.0)
        assert np.all(np.abs(_residual(_knee_tube, ua, drive))
                      < FIXED_POINT_CONVERGENCE_MA)
        assert ua == pytest.approx(_bisected(_knee_tube, drive), abs=ROOT_V)

    def test_a_root_above_where_newton_stopped_is_reached(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        drive = np.array(AT_THE_KNEE)
        ua, unsolved, _worst = _solve(_knee_tube, drive, LOW_START_V)
        assert unsolved == 0
        assert ua == pytest.approx(_bisected(_knee_tube, drive), abs=ROOT_V)
        # the control: a bracket that is not widened holds no root
        monkeypatch.setattr(circuit_solver, "_BRACKET_MAX_DOUBLINGS", 0)
        _ua, unsolved, _worst = _solve(_knee_tube, drive, LOW_START_V)
        assert unsolved == len(drive)

    def test_a_sample_newton_solved_is_not_touched(self) -> None:
        """Samples Newton solves come out bit for bit as the per-sample
        Newton loop leaves them, whatever is finished beside them."""
        ua, unsolved, _worst = _solve(_knee_tube,
                                      ABOVE_THE_KNEE + AT_THE_KNEE)
        assert unsolved == 0
        for i, ug1 in enumerate(ABOVE_THE_KNEE):
            alone, solved = _newton_alone(_knee_tube, ug1, START_V)
            assert solved
            assert ua[i] == alone

    def test_more_than_one_root_stays_unsolved(self) -> None:
        """The current dips between the knee and the top of the line:
        three roots on every sample, Newton finds none of them, and none is
        picked for it."""
        drive = np.array(AT_THE_KNEE)
        assert ([_crossings(_dipped_tube, g) for g in drive]
                == [ROOTS_OF_THE_DIP] * len(drive))
        ua, unsolved, worst = _solve(_dipped_tube, drive)
        assert unsolved == len(drive)
        assert worst >= FIXED_POINT_CONVERGENCE_MA
        assert np.all(np.abs(_residual(_dipped_tube, ua, drive))
                      >= FIXED_POINT_CONVERGENCE_MA)


    def test_a_cycle_costs_a_few_readings_a_sample(self) -> None:
        """Thirty steps of each that led nowhere, 65 readings to see that it has
        one root and thirty halvings to it: 155 of each of a thousand samples,
        and with a screen solved for in every one a window deaf for 28 s."""
        read = []

        def counted(ua: np.ndarray, ug1: np.ndarray) -> np.ndarray:
            read.append(np.size(ua))
            return _knee_tube(ua, ug1)

        drive = np.linspace(-0.5, 0.5, DFT_SAMPLES)
        ua, unsolved, _worst = _solve(counted, drive)
        assert unsolved == 0 and sum(read) < 50 * DFT_SAMPLES
        assert ua == pytest.approx(_bisected(_knee_tube, drive), abs=ROOT_V)

    def test_where_some_of_them_have_more_roots_each_is_looked_at(self) -> None:
        """The samples of a signal are alike, and a few of them are looked at -
        those of its ends among them: the current dips at the least negative
        grid voltages alone."""
        drive = np.linspace(-0.5, 0.5, DFT_SAMPLES)

        def dips_at_the_top(ua: np.ndarray, ug1: np.ndarray) -> np.ndarray:
            return np.where(ug1 > 0.4, _dipped_tube(ua, ug1), _knee_tube(ua, ug1))

        ua, unsolved, _worst = _solve(dips_at_the_top, drive)
        alike = drive <= 0.4
        assert unsolved == np.count_nonzero(~alike) > 50
        assert ua[alike] == pytest.approx(_bisected(_knee_tube, drive[alike]), abs=ROOT_V)


@pytest.mark.parametrize("left, told", [(3, 6), (DFT_SAMPLES // 2 + 1, DFT_SAMPLES)])
def test_those_left_are_counted_over_the_whole_cycle(
        monkeypatch: pytest.MonkeyPatch, left: int, told: int) -> None:
    """A half of it is solved, the other is its mirror, and the user reads "6
    of 1024 samples"."""
    solve = dft._newton_solve_vec
    monkeypatch.setattr(dft, "_newton_solve_vec", lambda *asked: (solve(*asked)[0], left, 0.01))
    figures = compute_distortion_dft(quick_pentode("EL84")[0], ResistiveLoadLine(ub=UB, ra=RA), -7.0, 2.0, 250.0)
    assert (figures["n_not_converged"], figures["n_samples"]) == (told, DFT_SAMPLES)


# ── the scene of the finding ─────────────────────────────────────────

def _scene_line() -> ResistiveLoadLine:
    return ResistiveLoadLine(ub=SCENE_UB, ra=SCENE_RA)


class _ByHand:
    """The stage of the scene solved without the analysis: Ua = Ub -
    Ra·Ia bisected at every sample, the grid at bias + input +
    beta·(Ua - Ua_rest)."""

    def __init__(self, model: object) -> None:
        self.model = model
        self.rest = 0.0
        self.rest = float(self.anode(np.zeros(1))[0])
        self.gain = abs(float(
            self.anode(np.array([GAIN_PROBE_V]))[0]
            - self.anode(np.array([-GAIN_PROBE_V]))[0])) / (2.0 * GAIN_PROBE_V)

    def current(self, anode: np.ndarray, grid: np.ndarray) -> np.ndarray:
        return np.maximum(
            model_ia_array(self.model, anode, grid, SCENE_UG2), 0.0)

    def anode(self, signal: np.ndarray, beta: float = 0.0) -> np.ndarray:
        low = np.zeros(len(signal))
        high = np.full(len(signal), SCENE_UB)
        for _ in range(BISECTION_STEPS):
            middle = 0.5 * (low + high)
            grid = SCENE_BIAS + signal + beta * (middle - self.rest)
            above = (middle - SCENE_UB
                     + SCENE_RA * self.current(middle, grid)) > 0.0
            high = np.where(above, middle, high)
            low = np.where(above, low, middle)
        return 0.5 * (low + high)

    def figures(self, signal: np.ndarray,
                beta: float = 0.0) -> Tuple[float, float]:
        """(THD %, fundamental mA) of the load current."""
        anode = self.anode(signal, beta)
        current = self.current(
            anode, SCENE_BIAS + signal + beta * (anode - self.rest))
        spectrum = np.abs(np.fft.rfft(current)) * 2.0 / len(current)
        harmonics = math.sqrt(sum(spectrum[k] ** 2 for k in HARMONICS))
        return 100.0 * harmonics / spectrum[1], float(spectrum[1])

    def thd(self, swing: float) -> float:
        wave = np.cos(2.0 * np.pi * np.arange(DFT_SAMPLES) / DFT_SAMPLES)
        return self.figures(swing * wave)[0]

    def closed(self, swing: float, feedback_db: float) -> Tuple[float, float]:
        """(THD % with the loop, the drive it takes) at the output of
        the stage without the loop."""
        wave = np.cos(2.0 * np.pi * np.arange(DFT_SAMPLES) / DFT_SAMPLES)
        _open, wanted = self.figures(swing * wave)
        factor = 10.0 ** (feedback_db / DB_PER_DECADE)
        beta = (factor - 1.0) / self.gain
        drive = swing * factor
        thd = float("nan")
        for _ in range(DRIVE_ROUNDS):
            thd, got = self.figures(drive * wave, beta)
            if abs(got - wanted) / wanted < SAME_OUTPUT_REL:
                break
            drive *= wanted / got
        return thd, drive

    def mean_dissipation(self, swing: float) -> float:
        """mW over the cycle the dissipation is averaged on."""
        signal = np.array([
            swing * math.sin(2.0 * math.pi * i / N_PA_SAMPLES)
            for i in range(N_PA_SAMPLES)])
        anode = self.anode(signal)
        return float(np.mean(anode * self.current(anode,
                                                  SCENE_BIAS + signal)))


@pytest.fixture(scope="module")
def dempwolf() -> object:
    return real_fit(MODEL_TYPE_DEMPWOLF, EL84_ER_L1_PENT).model


@pytest.fixture(scope="module")
def by_hand(dempwolf: object) -> _ByHand:
    return _ByHand(dempwolf)


class TestTheKneeOfAPentodeModel:

    @pytest.mark.parametrize("swing", SCENE_SWINGS)
    def test_the_figures_are_those_of_the_circuit(
            self, dempwolf: object, by_hand: _ByHand, swing: float) -> None:
        dist = compute_distortion_dft(dempwolf, _scene_line(), SCENE_BIAS,
                                      swing, ug2=SCENE_UG2, ub=SCENE_UB)
        assert dist["n_not_converged"] == 0
        assert figures_not_to_trust(dist) == ""
        assert dist["thd"] == pytest.approx(by_hand.thd(swing),
                                            rel=SAME_FIGURE_REL)

    @pytest.mark.parametrize("swing", SCENE_SWINGS)
    def test_the_two_tones_and_the_loop_are_solved(
            self, dempwolf: object, by_hand: _ByHand, swing: float) -> None:
        assert compute_imd_model(dempwolf, _scene_line(), ug1_bias=SCENE_BIAS,
                                 half_swing=swing, ug2=SCENE_UG2) is not None
        loop = compute_closed_loop_model(dempwolf, _scene_line(), SCENE_BIAS,
                                         swing, LOOP_DB, ug2=SCENE_UG2,
                                         ub=SCENE_UB)
        assert loop is not None
        thd, drive = by_hand.closed(swing, LOOP_DB)
        assert loop["thd"] == pytest.approx(thd, rel=SAME_LOOP_REL)
        assert loop["drive"] == pytest.approx(drive, rel=SAME_LOOP_REL)

    @pytest.mark.parametrize("swing", SCENE_SWINGS)
    def test_the_mean_dissipation_is_that_of_the_circuit(
            self, dempwolf: object, by_hand: _ByHand, swing: float) -> None:
        pa = compute_pa_avg(dempwolf, _scene_line(), SCENE_BIAS, swing,
                            ug2=SCENE_UG2)
        assert pa["n_not_converged"] == 0
        assert pa["pa_avg_mw"] == pytest.approx(
            by_hand.mean_dissipation(swing), rel=SAME_FIGURE_REL)

    def test_the_panel_shows_figures_it_trusts(self, dempwolf: object) -> None:
        engine = AmplifierEngine()
        engine.set_data(real_points(EL84_ER_L1_PENT), series_labels={},
                        srk=None, is_triode=False,
                        series_models={0: dempwolf})
        source = engine.analyze(AmpParams(
            circuit=CIRCUIT_SE, ub=SCENE_UB, ra=SCENE_RA,
            ug1_bias=SCENE_BIAS, half_swing=SCENE_SWINGS[0],
            ug2_filter=SCENE_UG2, hd_method=HD_METHOD_DFT, series_id=0,
            sources=[SOURCE_MEASUREMENTS], pa_max=NO_PA_LIMIT_W,
            nfb_db=LOOP_DB)).per_source[SOURCE_MEASUREMENTS]
        assert source.dist is not None
        assert WARN_FIGURES_NOT_TO_TRUST not in [
            warning["code"] for warning in source.warnings]
        assert source.imd is not None and source.imd_error is None
        assert source.nfb_loop is not None and source.nfb_loop_error is None
