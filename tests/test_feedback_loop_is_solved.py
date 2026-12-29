"""Distortion with global feedback is the closed loop solved — or it is
not shown.

The panel used to divide the distortion of the stage by the feedback
factor and print the quotient as a result. That holds for a small
signal: a tube driven hard has less gain than at rest, the loop is then
shallower than its figure in decibels, and the quotient came out up to
several times too good. Now the loop is solved — on the tube model
sample by sample, or on the crossings with the measured curves referred
to the input — at the output the stage gives without feedback. A stage
whose loop cannot be solved says why; a pair and a cathode follower
have the setting greyed out.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import pytest

from PySide6.QtWidgets import QApplication

import lm19.amp_summaries as amp_summaries
import lm19.amplifier.feedback as feedback
from app.amp_control_panel import AmpControlPanel
from app.amplifier_report import feedback_lines
from app.amplifier_tab import AmplifierTab
from app.amplifier_controller import AmplifierController
from i18n_setup import t
from lm19.amp_engine import AmplifierEngine, AmpParams, SourceResult
from lm19.amplifier import (
    ResistiveLoadLine,
    StageCoupling,
    build_stage_load_line,
    compute_closed_loop_curves,
    compute_closed_loop_model,
    compute_distortion,
    find_intersections,
    wrap_model_for_stage,
)
from lm19.amplifier.constants import (
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    CIRCUITS,
    HD_METHOD_5POINT,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_DFT,
    NFB_CIRCUITS,
    NFB_METHOD_CURVES,
    NFB_METHOD_MODEL,
    NFB_NA_NO_FIGURES,
    NFB_NA_NOT_SOLVED,
    NFB_NA_OUT_OF_REACH,
    NFB_NA_REASONS,
    NFB_NA_SPARSE,
    NFB_NA_WINDINGS,
)
from lm19.constants import SOURCE_MEASUREMENTS
from lm19.optimizer import OptimizerResult
from lm19.tube_model_base import model_ia_array
from lm19.tube_sim import quick_triode
from tests._main_window import window_after_a_run
from tests._plots import show_the_sweep

UB = 300.0
RA = 2.0
BIAS = -7.0
UG2 = 250.0
NO_PA_LIMIT_W = 1000.0
SAMPLES = 4096
# An unbypassed screen resistor of a voltage stage, a load and a loop
# deep enough to reach the roots of no real stage with it (the middle of
# this load line lies among them).
SCREEN_RESISTOR_KOHM = 22.0
SCREEN_LOOP_RA_KOHM = 5.0
SCREEN_LOOP_DB = 20.0


class _ByHand:
    """The stage of the tests solved without any code of the analysis:
    the circuit equation ``Ua = Ub - Ra·Ia`` bisected at every sample,
    the grid at ``bias + input + beta·(Ua - Ua_rest)``."""

    def __init__(self, model: object) -> None:
        self.model = model
        self.rest = float(self.anode(np.zeros(1))[0])
        probe = 0.01
        self.gain = abs(float(
            self.anode(np.array([probe]))[0]
            - self.anode(np.array([-probe]))[0])) / (2.0 * probe)

    def anode(self, signal: np.ndarray, beta: float = 0.0) -> np.ndarray:
        low, high = np.zeros(len(signal)), np.full(len(signal), UB)
        rest = getattr(self, "rest", 0.0)
        for _ in range(70):
            middle = 0.5 * (low + high)
            grid = BIAS + signal + beta * (middle - rest)
            above = middle - UB + RA * np.maximum(
                model_ia_array(self.model, middle, grid, UG2), 0.0) > 0
            high = np.where(above, middle, high)
            low = np.where(above, low, middle)
        return 0.5 * (low + high)

    @staticmethod
    def figures(anode: np.ndarray) -> Tuple[float, float]:
        """(THD %, fundamental) of an anode waveform."""
        spectrum = np.abs(np.fft.rfft(anode - anode.mean())) * 2.0 / len(anode)
        harmonics = math.sqrt(sum(spectrum[k] ** 2 for k in range(2, 10)))
        return 100.0 * harmonics / spectrum[1], float(spectrum[1])

    def closed(self, swing: float, feedback_db: float,
               ) -> Tuple[float, float, float]:
        """(THD % without feedback, THD % with it, the drive it takes)
        at the same fundamental of the output."""
        wave = np.cos(2.0 * np.pi * np.arange(SAMPLES) / SAMPLES)
        open_thd, wanted = self.figures(self.anode(swing * wave))
        factor = 10.0 ** (feedback_db / 20.0)
        beta = (factor - 1.0) / self.gain
        drive = swing * factor
        for _ in range(60):
            thd, got = self.figures(self.anode(drive * wave, beta))
            if abs(got - wanted) / wanted < 1e-7:
                break
            drive *= wanted / got
        return open_thd, thd, drive


@pytest.fixture(scope="module")
def by_hand(el84: Tuple[object, List[Dict]]) -> _ByHand:
    return _ByHand(el84[0])


def _line() -> ResistiveLoadLine:
    return ResistiveLoadLine(ub=UB, ra=RA)


def _engine(tube: Tuple[object, List[Dict]], with_model: bool,
            is_triode: bool = False) -> AmplifierEngine:
    model, points = tube
    engine = AmplifierEngine()
    engine.set_data(points, series_labels={}, srk=None, is_triode=is_triode,
                    series_models={0: model} if with_model else None)
    return engine


def _params(**overrides: object) -> AmpParams:
    fields: Dict[str, object] = dict(
        circuit=CIRCUIT_SE, ub=UB, ug1_bias=BIAS, half_swing=3.0, ra=RA,
        pp_raa=8.0, ug2_filter=UG2, hd_method=HD_METHOD_DFT, series_id=0,
        sources=[SOURCE_MEASUREMENTS], pa_max=NO_PA_LIMIT_W,
        amp_steps=4, ra_steps=3, nfb_db=20.0)
    fields.update(overrides)
    return AmpParams(**fields)


def _source(result: object) -> SourceResult:
    return result.per_source[SOURCE_MEASUREMENTS]


# ── the loop solved on a model ────────────────────────────────────────

class TestTheLoopSolvedOnAModel:

    @pytest.mark.parametrize("swing", [1.0, 3.0, 5.0])
    @pytest.mark.parametrize("feedback_db", [6.0, 20.0])
    def test_it_agrees_with_a_solve_by_hand(
            self, el84: Tuple[object, List[Dict]], by_hand: _ByHand,
            swing: float, feedback_db: float) -> None:
        open_thd, thd, drive = by_hand.closed(swing, feedback_db)
        loop = compute_closed_loop_model(
            el84[0], _line(), BIAS, swing, feedback_db, ug2=UG2)
        assert loop["thd"] == pytest.approx(thd, rel=2e-3)
        assert loop["thd_open"] == pytest.approx(open_thd, rel=2e-3)
        assert loop["drive"] == pytest.approx(drive, rel=1e-3)
        assert loop["half_swing_open"] == swing
        assert loop["method"] == NFB_METHOD_MODEL

    @pytest.mark.parametrize("swing", [1.0, 3.0])
    def test_a_screen_behind_its_resistor_is_solved_on_its_branch(
            self, el84: Tuple[object, List[Dict]], swing: float) -> None:
        """A screen on 22 kOhm with no capacitor, 20 dB: far up the
        anode the loop puts tens of volts on the grid, the screen
        collapses behind its resistor, and the circuit equation has
        roots of no real stage there. The loop is the stage on the
        branch of its rest point: solved by hand on that branch alone —
        the grid kept at or below zero volts — it is the same stage."""
        stage = wrap_model_for_stage(
            el84[0], StageCoupling(screen_resistor=SCREEN_RESISTOR_KOHM),
            ub=UB, ug2_supply=UG2)
        assert stage is not el84[0]
        wave = np.cos(2.0 * np.pi * np.arange(SAMPLES) / SAMPLES)
        load = SCREEN_LOOP_RA_KOHM

        def anode(grid: np.ndarray, beta: float = 0.0,
                  rest: float = 0.0) -> np.ndarray:
            top = np.full(len(grid), UB)
            if beta:
                top = np.clip(rest + (0.0 - grid) / beta, 0.0, UB)
            low = np.zeros(len(grid))
            for _ in range(70):
                middle = 0.5 * (low + top)
                current = np.maximum(model_ia_array(
                    stage, middle, grid + beta * (middle - rest), UG2), 0.0)
                above = middle - UB + load * current > 0
                top = np.where(above, middle, top)
                low = np.where(above, low, middle)
            return 0.5 * (low + top)

        rest = float(anode(np.array([BIAS]))[0])
        gain = abs(float(anode(np.array([BIAS + 0.01]))[0]
                         - anode(np.array([BIAS - 0.01]))[0])) / 0.02
        open_thd, wanted = _ByHand.figures(anode(BIAS + swing * wave))
        factor = 10.0 ** (SCREEN_LOOP_DB / 20.0)
        beta = (factor - 1.0) / gain
        drive = swing * factor
        for _ in range(60):
            thd, got = _ByHand.figures(
                anode(BIAS + drive * wave, beta, rest))
            if abs(got - wanted) / wanted < 1e-7:
                break
            drive *= wanted / got

        loop = compute_closed_loop_model(
            stage, ResistiveLoadLine(ub=UB, ra=load), BIAS, swing,
            SCREEN_LOOP_DB, ug2=UG2)
        assert loop is not None
        assert loop["thd_open"] == pytest.approx(open_thd, rel=2e-3)
        assert loop["thd"] == pytest.approx(thd, rel=2e-3)
        assert loop["drive"] == pytest.approx(drive, rel=1e-3)

    def test_every_current_of_it_is_read_at_the_grid_the_loop_puts(
            self, el84: Tuple[object, List[Dict]]) -> None:
        """That of the screen was read at the drive of the input."""
        model, beta, rest, anode = el84[0], 0.05, 250.0, np.array([150.0, 250.0, 320.0])
        loop, drive = feedback._FeedbackLoop(model, beta, rest), -7.0
        grid = drive + beta * (anode - rest)
        assert loop.ia_array(anode, drive, 250.0) == pytest.approx(model.ia_array(anode, grid, 250.0))
        assert loop.ig2_array(anode, drive, 250.0) == pytest.approx(model.ig2_array(anode, grid, 250.0))
        assert loop.ig2(150.0, drive, 250.0) == pytest.approx(model.ig2(150.0, float(grid[0]), 250.0))
        assert loop.ig2(150.0, drive, 250.0) != pytest.approx(model.ig2(150.0, drive, 250.0), rel=0.1)

    def test_the_quotient_by_the_factor_is_not_the_answer(
            self, el84: Tuple[object, List[Dict]]) -> None:
        """The defect this replaces: at a large swing the distortion
        divided by the feedback factor is twice too good."""
        loop = compute_closed_loop_model(
            el84[0], _line(), BIAS, 5.0, 20.0, ug2=UG2)
        quotient = loop["thd_open"] / 10.0
        assert loop["thd"] > 1.8 * quotient
        # ... while the loop does reduce the distortion
        assert loop["thd"] < 0.3 * loop["thd_open"]

    def test_at_a_small_signal_the_quotient_holds(
            self, el84: Tuple[object, List[Dict]]) -> None:
        loop = compute_closed_loop_model(
            el84[0], _line(), BIAS, 0.5, 20.0, ug2=UG2)
        assert loop["thd"] == pytest.approx(loop["thd_open"] / 10.0, rel=0.02)

    def test_the_loop_is_shallower_the_harder_it_is_driven(
            self, el84: Tuple[object, List[Dict]]) -> None:
        depths = [compute_closed_loop_model(
            el84[0], _line(), BIAS, swing, 20.0, ug2=UG2)["depth_db"]
            for swing in (0.5, 3.0, 5.0)]
        assert depths[0] == pytest.approx(20.0, abs=0.02)
        assert depths[0] > depths[1] > depths[2] > 19.0

    def test_the_depth_is_read_off_the_drive(
            self, el84: Tuple[object, List[Dict]]) -> None:
        loop = compute_closed_loop_model(
            el84[0], _line(), BIAS, 3.0, 6.0, ug2=UG2)
        assert loop["depth_db"] == pytest.approx(
            20.0 * math.log10(loop["drive"] / 3.0))

    def test_no_feedback_is_the_stage_itself(
            self, el84: Tuple[object, List[Dict]]) -> None:
        loop = compute_closed_loop_model(
            el84[0], _line(), BIAS, 3.0, 0.0, ug2=UG2)
        assert loop["thd"] == pytest.approx(loop["thd_open"], rel=1e-9)
        assert loop["drive"] == pytest.approx(3.0)
        assert loop["depth_db"] == pytest.approx(0.0, abs=1e-9)

    def test_a_stage_with_a_transformer_is_solved_on_its_signal_line(
            self, el84: Tuple[object, List[Dict]]) -> None:
        """Its rest point is where the loop returns nothing: the stage
        with no feedback at all rests and swings as before."""
        line = build_stage_load_line(CIRCUIT_SE_XFMR, UB, 5.2, ra_dc=0.07)
        none = compute_closed_loop_model(
            el84[0], line, BIAS, 3.0, 0.0, ug2=UG2)
        deep = compute_closed_loop_model(
            el84[0], line, BIAS, 3.0, 20.0, ug2=UG2)
        assert none["thd"] == pytest.approx(none["thd_open"], rel=1e-6)
        assert deep["thd_open"] == pytest.approx(none["thd_open"], rel=1e-6)
        assert deep["thd"] < 0.3 * deep["thd_open"]
        assert 18.0 < deep["depth_db"] < 20.0

    @pytest.mark.parametrize("which", ["the stage", "the loop"])
    def test_a_cycle_not_solved_everywhere_has_no_figure(
            self, el84: Tuple[object, List[Dict]],
            monkeypatch: pytest.MonkeyPatch, which: str) -> None:
        """One sample left unsolved — in the solve of the stage itself
        (the first one), or in a solve of the loop (any later one)."""
        real = feedback.compute_distortion_dft
        calls: List[int] = []

        def one_sample_left(*args: object, **kwargs: object) -> Dict:
            calls.append(1)
            first = len(calls) == 1
            solved = real(*args, **kwargs)
            if first is (which == "the stage"):
                return dict(solved, n_not_converged=1)
            return solved

        monkeypatch.setattr(
            feedback, "compute_distortion_dft", one_sample_left)
        assert compute_closed_loop_model(
            el84[0], _line(), BIAS, 3.0, 20.0, ug2=UG2) is None
        assert len(calls) == (1 if which == "the stage" else 2)

    def test_a_loop_that_does_not_solve_has_no_figure(
            self, el84: Tuple[object, List[Dict]],
            monkeypatch: pytest.MonkeyPatch) -> None:
        real = feedback.compute_distortion_dft
        calls: List[object] = []

        def the_loop_fails(model: object, *args: object,
                           **kwargs: object) -> object:
            calls.append(model)
            # the first solve is the stage itself, the rest are the loop
            return real(model, *args, **kwargs) if len(calls) == 1 else None

        monkeypatch.setattr(
            feedback, "compute_distortion_dft", the_loop_fails)
        assert compute_closed_loop_model(
            el84[0], _line(), BIAS, 3.0, 20.0, ug2=UG2) is None
        assert len(calls) == 2


# ── the loop on the measured curves ───────────────────────────────────

class TestTheLoopOnMeasuredCurves:

    @pytest.fixture(scope="class")
    def crossings(self, el84: Tuple[object, List[Dict]]) -> List[Dict]:
        return find_intersections(
            el84[1], _line(), ug2_filter=UG2, ug1_bias=BIAS)

    @pytest.mark.parametrize("feedback_db", [6.0, 20.0])
    def test_it_tells_of_the_stage_the_model_tells_of(
            self, el84: Tuple[object, List[Dict]], by_hand: _ByHand,
            crossings: List[Dict], feedback_db: float) -> None:
        """The curves are those of the model: the two solves agree."""
        on_model = compute_closed_loop_model(
            el84[0], _line(), BIAS, 3.0, feedback_db, ug2=UG2)
        on_curves, why = compute_closed_loop_curves(
            crossings, BIAS, 3.0, feedback_db, by_hand.gain)
        assert why is None
        assert on_curves["method"] == NFB_METHOD_CURVES
        assert on_curves["thd"] == pytest.approx(on_model["thd"], rel=0.05)
        assert on_curves["drive"] == pytest.approx(on_model["drive"], rel=0.02)
        assert on_curves["thd_open"] == pytest.approx(
            compute_distortion(crossings, ug1_bias=BIAS,
                               half_swing=3.0)["thd"])

    def test_the_levels_are_referred_by_the_gain_given(
            self, by_hand: _ByHand, crossings: List[Dict]) -> None:
        """A gain twice too large halves the share returned: another
        loop, another figure."""
        right, _ = compute_closed_loop_curves(
            crossings, BIAS, 3.0, 20.0, by_hand.gain)
        other, _ = compute_closed_loop_curves(
            crossings, BIAS, 3.0, 20.0, 2.0 * by_hand.gain)
        assert other["thd"] > 1.5 * right["thd"]
        assert other["drive"] < 0.7 * right["drive"]

    def test_the_method_of_the_stage_reads_the_loop(
            self, by_hand: _ByHand, crossings: List[Dict],
            monkeypatch: pytest.MonkeyPatch) -> None:
        asked: List[str] = []
        for name in ("compute_distortion", "compute_distortion_chebyshev"):
            real = getattr(feedback, name)

            def spy(*args: object, _real=real, _name=name,
                    **kwargs: object) -> object:
                asked.append(_name)
                return _real(*args, **kwargs)

            monkeypatch.setattr(feedback, name, spy)
        loop, why = compute_closed_loop_curves(
            crossings, BIAS, 4.5, 6.0, by_hand.gain,
            method=HD_METHOD_CHEBYSHEV)
        assert why is None and loop["thd"] < loop["thd_open"]
        assert set(asked) == {"compute_distortion_chebyshev"}
        asked.clear()
        compute_closed_loop_curves(
            crossings, BIAS, 4.5, 6.0, by_hand.gain, method=HD_METHOD_5POINT)
        assert set(asked) == {"compute_distortion"}

    def test_levels_that_end_before_the_drive_are_told(
            self, by_hand: _ByHand, crossings: List[Dict]) -> None:
        """Only the levels around the swing are there: the same output
        with feedback needs a grid level beyond them."""
        few = [p for p in crossings if abs(p["ug1"] - BIAS) <= 3.1]
        assert compute_distortion(few, ug1_bias=BIAS, half_swing=3.0)
        loop, why = compute_closed_loop_curves(
            few, BIAS, 3.0, 20.0, by_hand.gain)
        assert loop is None
        assert why == NFB_NA_OUT_OF_REACH

    def test_levels_too_sparse_on_the_input_axis_are_told(
            self, el84: Tuple[object, List[Dict]], by_hand: _ByHand) -> None:
        """Levels a volt apart and a swing of one step: on the input axis
        the loop sets them as far apart as the drive is larger, and the
        two that closed the swing fall outside the drive — by hundredths
        of a volt they are still its ends, by a tenth there are too few
        levels, not too far: the advice is a model, and a swing of one
        more half-step is read."""
        model = el84[0]
        scan = [{"ua": float(ua), "ug1": float(level), "ug2": UG2,
                 "ia": model.ia(float(ua), float(level), UG2)}
                for level in range(-16, 1) for ua in range(0, 401, 5)]
        crossings = find_intersections(scan, _line(), ug2_filter=UG2)
        def of(half_swing: float, feedback_db: float) -> Tuple[Optional[Dict], Optional[str]]:
            return compute_closed_loop_curves(crossings, BIAS, half_swing, feedback_db, by_hand.gain)

        assert of(1.0, 20.0) == (None, NFB_NA_SPARSE)
        for loop, why in (of(1.0, 6.0), of(1.5, 6.0), of(1.5, 20.0)):
            assert why is None and loop["thd"] < loop["thd_open"]

    def test_a_stage_without_figures_has_none_with_feedback(
            self, by_hand: _ByHand, crossings: List[Dict]) -> None:
        assert compute_closed_loop_curves(
            crossings[:2], BIAS, 3.0, 20.0, by_hand.gain) == (
                None, NFB_NA_NO_FIGURES)
        assert compute_closed_loop_curves(
            crossings, BIAS, 3.0, 20.0, 0.0) == (None, NFB_NA_NO_FIGURES)


# ── the engine ────────────────────────────────────────────────────────

class TestTheEngine:

    def test_a_stage_with_a_model_has_its_loop_solved_on_it(
            self, el84: Tuple[object, List[Dict]],
            monkeypatch: pytest.MonkeyPatch) -> None:
        seen: List[Tuple] = []
        real = amp_summaries.compute_closed_loop_model

        def spy(*args: object, **kwargs: object) -> object:
            seen.append((args, kwargs))
            return real(*args, **kwargs)

        monkeypatch.setattr(amp_summaries, "compute_closed_loop_model", spy)
        result = _engine(el84, True).analyze(_params(
            half_swing=2.5, nfb_db=12.0))
        source = _source(result)
        ((args, kwargs),) = seen
        assert args[1] is result.load_line
        assert args[2:] == (BIAS, 2.5, 12.0)
        assert kwargs == {"ug2": UG2, "ub": UB}
        assert source.nfb_loop["method"] == NFB_METHOD_MODEL
        assert source.nfb_loop_error is None
        # the small-signal figures stand beside it
        assert source.nfb["nfb_db"] == 12.0

    def test_a_stage_on_curves_has_its_crossings_referred(
            self, el84: Tuple[object, List[Dict]],
            monkeypatch: pytest.MonkeyPatch) -> None:
        seen: List[Tuple] = []
        real = amp_summaries.compute_closed_loop_curves

        def spy(*args: object, **kwargs: object) -> object:
            seen.append((args, kwargs))
            return real(*args, **kwargs)

        monkeypatch.setattr(amp_summaries, "compute_closed_loop_curves", spy)
        source = _source(_engine(el84, False).analyze(_params(
            hd_method=HD_METHOD_CHEBYSHEV, half_swing=4.5, nfb_db=6.0)))
        ((args, kwargs),) = seen
        assert args[1:] == (BIAS, source.dist["half_swing"], 6.0,
                            source.stage["gain"])
        assert {**kwargs, "stage": type(kwargs["stage"])} == {
            "method": source.method_used, "ub": UB, "stage": feedback.MeasuredStage}
        assert source.nfb_loop["method"] == NFB_METHOD_CURVES
        assert source.nfb_loop["thd"] < source.dist["thd"]

    def test_the_swing_is_that_of_the_harmonics(
            self, el84: Tuple[object, List[Dict]]) -> None:
        """A swing held by the measured levels is the swing of the loop
        too — not the one asked for."""
        asked = 40.0
        source = _source(_engine(el84, True).analyze(_params(
            hd_method=HD_METHOD_5POINT, half_swing=asked)))
        assert 0.0 < source.dist["half_swing"] < asked
        assert source.nfb_loop["half_swing_open"] == source.dist["half_swing"]

    def test_a_loop_that_did_not_solve_is_told(
            self, el84: Tuple[object, List[Dict]],
            monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            amp_summaries, "compute_closed_loop_model", lambda *a, **k: None)
        source = _source(_engine(el84, True).analyze(_params()))
        assert source.nfb is not None
        assert source.nfb_loop is None
        assert source.nfb_loop_error == NFB_NA_NOT_SOLVED

    def test_windings_on_measured_curves_need_a_model(self) -> None:
        """A triode carries a cathode winding on its curves — but its
        crossings then stand on the drive axis, and the gain they would
        be referred by is not that of the panel."""
        triode = quick_triode("12AU7")
        source = _source(_engine(triode, False, is_triode=True).analyze(
            _params(circuit=CIRCUIT_SE_XFMR, ub=250.0, ug1_bias=-10.0,
                    half_swing=9.0, ra=20.0, ra_dc=0.07, ug2_filter=None,
                    hd_method=HD_METHOD_5POINT, cathode_winding=0.1)))
        assert source.dist is not None and source.nfb is not None
        assert source.nfb_loop is None
        assert source.nfb_loop_error == NFB_NA_WINDINGS

    @pytest.mark.parametrize("circuit", sorted(CIRCUITS - NFB_CIRCUITS))
    def test_a_pair_and_a_follower_have_no_feedback_figures(
            self, el84: Tuple[object, List[Dict]], circuit: str) -> None:
        result = _engine(el84, True).analyze(_params(
            circuit=circuit, ug1_bias=-9.0, cf_rk=3.0, cf_rl=10.0))
        source = _source(result)
        assert source.nfb is None and source.nfb_loop is None
        assert source.nfb_loop_error is None

    def test_no_feedback_asked_is_no_feedback_figure(
            self, el84: Tuple[object, List[Dict]],
            monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            amp_summaries, "compute_closed_loop_model",
            lambda *a, **k: pytest.fail("a loop was solved"))
        for off in (None, 0.0):
            source = _source(_engine(el84, True).analyze(_params(nfb_db=off)))
            assert source.nfb is None and source.nfb_loop is None

    def test_the_circuits_of_the_loop_are_the_single_ended_ones(self) -> None:
        assert NFB_CIRCUITS == {CIRCUIT_SE, CIRCUIT_SE_XFMR}
        assert NFB_CIRCUITS < CIRCUITS


# ── the panel ─────────────────────────────────────────────────────────

class TestTheLinesOfThePanel:

    @staticmethod
    def _result(**fields: object) -> SourceResult:
        return SourceResult(
            nfb={"nfb_db": 6.5, "gain_closed": 9.4, "gain_closed_db": 19.5,
                 "zout_closed": 1.23, "df_closed": 4.2},
            **fields)

    def test_the_small_signal_line_carries_no_distortion(self) -> None:
        (line,) = feedback_lines(self._result())
        assert "6.5 dB" in line          # not rounded to a whole decibel
        assert "9.4" in line and "1.23" in line and "DF=4.2" in line
        assert "THD" not in line
        assert "BW" not in line

    def test_the_solved_loop_is_a_line_of_its_own(self) -> None:
        loop = {"thd": 1.078, "thd_open": 5.54, "drive": 47.4,
                "depth_db": 19.54, "method": NFB_METHOD_MODEL}
        _small, line = feedback_lines(self._result(nfb_loop=loop))
        for said in ("THD=1.08%", "5.54%", "±47.4", "19.5",
                     t("amp.nfb_by_model")):
            assert said in line, said
        assert t("amp.nfb_by_curves") not in line

    def test_a_loop_on_the_curves_says_so(self) -> None:
        loop = {"thd": 0.32, "thd_open": 2.9, "drive": 29.4,
                "depth_db": 19.8, "method": NFB_METHOD_CURVES}
        _small, line = feedback_lines(self._result(nfb_loop=loop))
        assert t("amp.nfb_by_curves") in line
        assert t("amp.nfb_by_model") not in line

    @pytest.mark.parametrize("reason", sorted(NFB_NA_REASONS))
    def test_a_loop_without_a_figure_says_why(self, reason: str) -> None:
        _small, line = feedback_lines(self._result(nfb_loop_error=reason))
        why = t(f"amp.nfb_na_{reason}")
        assert why != f"amp.nfb_na_{reason}"
        assert t("amp.nfb_thd_na", reason=why) in line

    def test_no_feedback_is_no_line(self) -> None:
        assert feedback_lines(SourceResult()) == []

    def test_the_results_of_a_stage_carry_both_lines(
            self, qapp: QApplication,
            el84: Tuple[object, List[Dict]]) -> None:
        result = _engine(el84, True).analyze(_params(nfb_db=6.5))
        html = AmplifierTab().format_results_html(result)
        small, solved = feedback_lines(_source(result))
        assert small in html and solved in html
        quotient = _source(result).dist["thd"] / 10.0 ** (6.5 / 20.0)
        assert f"THD={quotient:.2f}%" not in solved


class TestTheControlsOfThePanel:

    @staticmethod
    def _set_circuit(panel: AmpControlPanel, circuit: str) -> None:
        panel.circuit_combo.setCurrentIndex(
            panel.circuit_combo.findData(circuit))

    @pytest.mark.parametrize("circuit", sorted(CIRCUITS))
    def test_they_act_where_the_loop_is_computed(
            self, qapp: QApplication, circuit: str) -> None:
        panel = AmpControlPanel()
        panel.nfb_check.setChecked(True)
        panel.nfb_spin.setValue(12.0)
        self._set_circuit(panel, circuit)
        computed = circuit in NFB_CIRCUITS
        assert panel.nfb_check.isEnabled() is computed
        assert panel.nfb_spin.isEnabled() is computed
        assert panel.nfb_check.toolTip() == t(
            "amp.nfb_enable_tip" if computed else "amp.nfb_not_computed_tip")
        assert panel.nfb_spin.toolTip() == t(
            "amp.nfb_spin_tip" if computed else "amp.nfb_not_computed_tip")
        assert panel.params_snapshot().nfb_db == (12.0 if computed else None)

    def test_the_depth_follows_its_tick(self, qapp: QApplication) -> None:
        panel = AmpControlPanel()
        assert not panel.nfb_spin.isEnabled()
        panel.nfb_check.setChecked(True)
        assert panel.nfb_spin.isEnabled()
        panel.nfb_check.setChecked(False)
        assert not panel.nfb_spin.isEnabled()
        assert panel.params_snapshot().nfb_db is None

    def test_leaving_the_pair_brings_them_back(
            self, qapp: QApplication) -> None:
        panel = AmpControlPanel()
        panel.nfb_check.setChecked(True)
        self._set_circuit(panel, CIRCUIT_PP)
        self._set_circuit(panel, CIRCUIT_SE_XFMR)
        assert panel.nfb_check.isEnabled() and panel.nfb_spin.isEnabled()
        assert panel.nfb_spin.toolTip() == t("amp.nfb_spin_tip")


class TestWhatDoesNotCountTheFeedbackSaysSo:

    @staticmethod
    def _window(feedback_db: object) -> Tuple[AmplifierController, List]:
        told: List = []
        host = window_after_a_run(warn=lambda *args: told.append(args))
        host.panel.params_snapshot.return_value.nfb_db = feedback_db
        return host, told

    @pytest.mark.parametrize("feedback_db, said", [
        (12.0, True), (0.0, False), (None, False)])
    def test_the_status_of_the_optimizer(
            self, qapp: QApplication, feedback_db: object,
            said: bool) -> None:
        host, told = self._window(feedback_db)
        host.optimizer._on_finished(OptimizerResult())
        status = host.panel.optimizer.set_status.call_args[0][0]
        note = t("amp.opt_nfb_not_counted")
        assert (note in status) is said
        ((kind, texts),) = told
        assert kind == "optimizer"
        assert (note in texts) is said

    @pytest.mark.parametrize("feedback_db, key", [
        (12.0, "amp.axis_hd_thd_pct_no_nfb"), (None, "amp.axis_hd_thd_pct")])
    def test_the_axis_of_the_swing_plot(
            self, qapp: QApplication, el84: Tuple[object, List[Dict]],
            feedback_db: object, key: str) -> None:
        result = _engine(el84, True).analyze(_params(nfb_db=feedback_db))
        tab = AmplifierTab()
        show_the_sweep(tab.thd_pout_plot, result)
        assert tab.thd_pout_plot.getAxis("left").labelText == t(key)

    def test_the_axis_goes_back_when_the_feedback_is_off(
            self, qapp: QApplication,
            el84: Tuple[object, List[Dict]]) -> None:
        tab = AmplifierTab()
        engine = _engine(el84, True)
        show_the_sweep(tab.thd_pout_plot, engine.analyze(_params(nfb_db=12.0)))
        show_the_sweep(tab.thd_pout_plot, engine.analyze(_params(nfb_db=None)))
        assert tab.thd_pout_plot.getAxis("left").labelText == t(
            "amp.axis_hd_thd_pct")
