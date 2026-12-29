"""A feedback loop on the measured curves that Chebyshev cannot solve is
read by 5-point — and the line of the panel says so.

The loop on the curves refers the crossings to the input and looks for
the drive that gives the output the stage gives without feedback. The
Chebyshev reading of the referred crossings is not continuous in the
drive: a crossing entering the window raises the degree of the fit, and
the output read steps over the one wanted. The search then swings
between two drives and ends without a figure, although the loop has
one. Such a loop is read by 5-point, whose five ordinates move with the
drive smoothly, with and without feedback alike; the figures carry the
method that could not, and the line of the panel names both. The
limits of the levels themselves (they end before the drive, too few
stand inside it) hold for 5-point as well and are told as they are, not
read again.

The scene (EL84 of the simulator, single-ended 300 V / 5 kOhm, -11 V,
±2 V) is read by Chebyshev itself at every depth: referred to the input
the levels leave an edge of the drive window with no level near it, and
the fit takes the level beyond such an edge. A reading that steps is
pinned on a stub of it.
"""

from __future__ import annotations

import logging
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pytest

from PySide6.QtWidgets import QApplication

import lm19.amp_summaries as amp_summaries
import lm19.amplifier.feedback as feedback
from app.amplifier_report import feedback_lines, method_label
from app.amplifier_tab import AmplifierTab
from i18n_setup import t
from lm19 import tube_params
from lm19.amp_engine import AmplifierEngine, AmpParams, SourceResult
from lm19.amplifier import (
    ResistiveLoadLine,
    compute_closed_loop_curves,
    compute_closed_loop_model,
    find_intersections,
)
from lm19.amplifier.constants import (
    CIRCUIT_SE,
    HD_METHOD_5POINT,
    HD_METHOD_CHEBYSHEV,
    NFB_METHOD_CURVES,
    NFB_NA_NO_FIGURES,
    NFB_NA_NOT_SOLVED,
    NFB_NA_OUT_OF_REACH,
    NFB_NA_REASONS,
)
from lm19.constants import SOURCE_MEASUREMENTS
from lm19.reefman import ReefmanModel
from lm19.tube_model_base import model_ia_array

# the stage of the finding
UB = 300.0
RA = 5.0
BIAS = -11.0
UG2 = 250.0
NO_PA_LIMIT_W = 1000.0
# the scan the finding read it off: the checker's grid, hot curves cut
# where the simulator's scan stopped them
SCAN_UA_STEP_V = 10.0
SCAN_LEVELS_V = np.arange(-16.0, -0.5, 1.0)
SCAN_PA_CUT_W = 13.2
# the swing and depth of the finding, a swing the levels end before at
# that depth, and a depth Chebyshev solves at the finding's swing
SWING = 2.0
DEPTH_DB = 20.0
SWING_OUT_OF_REACH = 3.0
DEPTH_SOLVED_DB = 6.0
# depths whose drive window has an edge no referred level covers (at
# 26 dB the last level inside stands at 0.58 of the drive, the next at
# 1.29): the polynomial run past the last level read 3.13 % against the
# circuit's 1.68, and 5.22 against 5.82 at 12 dB
DEPTHS_OPEN_EDGE_DB = (12.0, 26.0)
# how far the stepping reading jumps over the output wanted: well past
# the tolerance of "the same output"
STEP_SHARE = 0.05
# the loop on the curves against the loop solved on the tube itself:
# 5-point reads the referred crossings between measured levels
FIGURE_REL = 0.1
DRIVE_REL = 0.05
# what the stubs of the reading return: a loop as 5-point gives it
GAIN = 23.5
FIVE_POINT_LOOP = {"thd": 3.06, "thd_open": 15.8, "drive": 20.6,
                   "half_swing_open": SWING, "depth_db": 20.2,
                   "method": NFB_METHOD_CURVES}


@pytest.fixture(scope="module")
def el84() -> ReefmanModel:
    """The EL84 the simulator plugs in: Reefman, published parameters."""
    refs = tube_params.lookup_tube("EL84")
    return ReefmanModel(name=refs.name, topology=refs.topology,
                        reefman=refs.reefman)


@pytest.fixture(scope="module")
def scan(el84: ReefmanModel) -> List[Dict]:
    points: List[Dict] = []
    ua = np.arange(SCAN_UA_STEP_V, UB + SCAN_UA_STEP_V / 2.0, SCAN_UA_STEP_V)
    for level in SCAN_LEVELS_V:
        ia = model_ia_array(el84, ua, np.full(ua.shape, level), UG2)
        points += [{"ua": float(u), "ug1": float(level), "ia": float(i),
                    "ug2": UG2, "series_id": 0}
                   for u, i in zip(ua, ia) if u * i / 1000.0 <= SCAN_PA_CUT_W]
    return points


@pytest.fixture(scope="module")
def crossings(scan: List[Dict]) -> List[Dict]:
    return find_intersections(scan, _line(), ug2_filter=UG2, ug1_bias=BIAS)


@pytest.fixture(scope="module")
def engine(scan: List[Dict]) -> AmplifierEngine:
    engine = AmplifierEngine()
    engine.set_data(scan, series_labels={}, srk=None, is_triode=False,
                    series_models=None)
    return engine


@pytest.fixture(scope="module")
def gain(engine: AmplifierEngine) -> float:
    """The gain the panel refers the crossings by: the stage's own."""
    return _source(engine.analyze(_params())).stage["gain"]


def _line() -> ResistiveLoadLine:
    return ResistiveLoadLine(ub=UB, ra=RA)


def _params(**overrides: object) -> AmpParams:
    fields: Dict[str, object] = dict(
        circuit=CIRCUIT_SE, ub=UB, ra=RA, ug1_bias=BIAS, half_swing=SWING,
        ug2_filter=UG2, hd_method=HD_METHOD_CHEBYSHEV, series_id=0,
        sources=[SOURCE_MEASUREMENTS], pa_max=NO_PA_LIMIT_W,
        nfb_db=DEPTH_DB)
    fields.update(overrides)
    return AmpParams(**fields)


def _source(result: object) -> SourceResult:
    return result.per_source[SOURCE_MEASUREMENTS]


def _stepping(real: Callable, crossings: List[Dict],
              at_drive: float) -> Callable:
    """Chebyshev as it is on the crossings themselves; on the crossings
    referred to the input, an output that steps over the one wanted at
    ``at_drive`` — the reading of a fit whose degree changes there."""
    def read(points: List[Dict], **kwargs: object) -> Optional[Dict]:
        dist = real(points, **kwargs)
        if dist is None or points is crossings:
            return dist
        above = kwargs["half_swing"] >= at_drive
        step = 1.0 + STEP_SHARE if above else 1.0 - STEP_SHARE
        return dict(dist, b1=dist["b1"] * step)
    return read


# ── which loops are read again ────────────────────────────────────────

class TestOnlyALoopTheMethodDidNotSolveIsReadAgain:
    """The rule itself, on a reading stubbed per method: what the method
    of the stage ends with decides whether 5-point reads the loop."""

    CROSSINGS = [{"ua": 170.0, "ug1": BIAS, "ia": 26.0, "ug2": UG2}]
    STAGE = object()            # (nothing but the readings looks into it)

    @staticmethod
    def _stub(monkeypatch: pytest.MonkeyPatch,
              ends: Dict[str, Tuple[Optional[Dict], Optional[str]]],
              ) -> List[Tuple[str, Tuple]]:
        asked: List[Tuple[str, Tuple]] = []

        def read_by(method: str, *rest: object,
                    ) -> Tuple[Optional[Dict], Optional[str]]:
            asked.append((method, rest))
            return ends[method]

        monkeypatch.setattr(feedback, "_closed_loop_read_by", read_by)
        return asked

    @pytest.mark.parametrize("reason", sorted(NFB_NA_REASONS))
    def test_what_the_method_ends_with_decides(
            self, reason: str, monkeypatch: pytest.MonkeyPatch,
            caplog: pytest.LogCaptureFixture) -> None:
        asked = self._stub(monkeypatch, {
            HD_METHOD_CHEBYSHEV: (None, reason),
            HD_METHOD_5POINT: (dict(FIVE_POINT_LOOP), None)})
        with caplog.at_level(logging.WARNING, logger=feedback.log.name):
            loop, why = compute_closed_loop_curves(
                self.CROSSINGS, BIAS, SWING, DEPTH_DB, GAIN,
                method=HD_METHOD_CHEBYSHEV, ub=UB, stage=self.STAGE)
        arguments = (self.CROSSINGS, BIAS, SWING, DEPTH_DB, GAIN, UB, self.STAGE)
        if reason != NFB_NA_NOT_SOLVED:
            assert (loop, why) == (None, reason)
            assert asked == [(HD_METHOD_CHEBYSHEV, arguments)]
            assert not caplog.records
            return
        assert why is None
        assert loop == dict(FIVE_POINT_LOOP,
                            fallback_from=HD_METHOD_CHEBYSHEV)
        assert asked == [(HD_METHOD_CHEBYSHEV, arguments),
                         (HD_METHOD_5POINT, arguments)]
        (record,) = caplog.records
        assert record.levelno == logging.WARNING
        assert HD_METHOD_CHEBYSHEV in record.getMessage()

    def test_a_loop_5point_did_not_solve_is_not_read_twice(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        asked = self._stub(monkeypatch, {
            HD_METHOD_5POINT: (None, NFB_NA_NOT_SOLVED)})
        assert compute_closed_loop_curves(
            self.CROSSINGS, BIAS, SWING, DEPTH_DB, GAIN,
            method=HD_METHOD_5POINT, ub=UB) == (None, NFB_NA_NOT_SOLVED)
        assert [method for method, _rest in asked] == [HD_METHOD_5POINT]

    def test_a_retry_that_fails_too_leaves_the_reason_of_the_method(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        """5-point's own reason would tell of a stage it did not read."""
        asked = self._stub(monkeypatch, {
            HD_METHOD_CHEBYSHEV: (None, NFB_NA_NOT_SOLVED),
            HD_METHOD_5POINT: (None, NFB_NA_NO_FIGURES)})
        assert compute_closed_loop_curves(
            self.CROSSINGS, BIAS, SWING, DEPTH_DB, GAIN,
            method=HD_METHOD_CHEBYSHEV, ub=UB) == (None, NFB_NA_NOT_SOLVED)
        assert [method for method, _rest in asked] == [
            HD_METHOD_CHEBYSHEV, HD_METHOD_5POINT]


# ── a reading that steps over the output ──────────────────────────────

class TestAReadingThatStepsOverTheOutput:
    """The real loop on the crossings of the finding, its Chebyshev
    reading given a step where the search would end."""

    def test_a_loop_the_method_solves_is_its_own(
            self, el84: ReefmanModel, crossings: List[Dict],
            gain: float) -> None:
        loop, why = compute_closed_loop_curves(
            crossings, BIAS, SWING, DEPTH_SOLVED_DB, gain,
            method=HD_METHOD_CHEBYSHEV, ub=UB)
        truth = compute_closed_loop_model(
            el84, _line(), BIAS, SWING, DEPTH_SOLVED_DB, ug2=UG2)
        assert why is None
        assert "fallback_from" not in loop
        assert loop["thd"] == pytest.approx(truth["thd"], rel=FIGURE_REL)

    def test_a_reading_that_steps_over_it_is_read_by_5point(
            self, crossings: List[Dict], gain: float,
            monkeypatch: pytest.MonkeyPatch) -> None:
        solved, _why = compute_closed_loop_curves(
            crossings, BIAS, SWING, DEPTH_SOLVED_DB, gain,
            method=HD_METHOD_CHEBYSHEV, ub=UB)
        five_point, why = compute_closed_loop_curves(
            crossings, BIAS, SWING, DEPTH_SOLVED_DB, gain,
            method=HD_METHOD_5POINT, ub=UB)
        assert why is None
        monkeypatch.setattr(
            feedback, "compute_distortion_chebyshev",
            _stepping(feedback.compute_distortion_chebyshev, crossings,
                      solved["drive"]))
        loop, why = compute_closed_loop_curves(
            crossings, BIAS, SWING, DEPTH_SOLVED_DB, gain,
            method=HD_METHOD_CHEBYSHEV, ub=UB)
        assert why is None
        assert loop == dict(five_point, fallback_from=HD_METHOD_CHEBYSHEV)


# ── the scene of the finding ──────────────────────────────────────────

class TestTheSceneOfTheFinding:

    def test_the_loop_has_the_figure_of_the_circuit(
            self, el84: ReefmanModel, engine: AmplifierEngine) -> None:
        """As the panel computes it: the stage read by Chebyshev, its
        loop given a figure — the one the loop on the tube itself has."""
        source = _source(engine.analyze(_params()))
        truth = compute_closed_loop_model(
            el84, _line(), BIAS, SWING, DEPTH_DB, ug2=UG2)
        assert source.method_used == HD_METHOD_CHEBYSHEV
        assert source.nfb_loop_error is None
        assert source.nfb_loop["thd"] == pytest.approx(
            truth["thd"], rel=FIGURE_REL)
        assert source.nfb_loop["drive"] == pytest.approx(
            truth["drive"], rel=DRIVE_REL)

    @pytest.mark.parametrize("depth", DEPTHS_OPEN_EDGE_DB)
    def test_a_window_with_an_open_edge_reads_the_circuit(
            self, el84: ReefmanModel, crossings: List[Dict], gain: float,
            depth: float) -> None:
        """Chebyshev reads the loop itself, with the figure the loop on
        the tube has: the edge of the drive window is read between the
        levels, not where the polynomial runs past the last one."""
        loop, why = compute_closed_loop_curves(
            crossings, BIAS, SWING, depth, gain,
            method=HD_METHOD_CHEBYSHEV, ub=UB)
        truth = compute_closed_loop_model(
            el84, _line(), BIAS, SWING, depth, ug2=UG2)
        assert why is None
        assert "fallback_from" not in loop
        assert loop["thd"] == pytest.approx(truth["thd"], rel=FIGURE_REL)

    def test_levels_that_end_before_the_drive_are_not_read_again(
            self, crossings: List[Dict], gain: float,
            monkeypatch: pytest.MonkeyPatch) -> None:
        def no_5point(*_args: object, **_kwargs: object) -> None:
            pytest.fail("5-point read a loop the levels cannot carry")

        monkeypatch.setattr(feedback, "compute_distortion", no_5point)
        assert compute_closed_loop_curves(
            crossings, BIAS, SWING_OUT_OF_REACH, DEPTH_DB, gain,
            method=HD_METHOD_CHEBYSHEV, ub=UB) == (None, NFB_NA_OUT_OF_REACH)


# ── the line of the panel ─────────────────────────────────────────────

class TestTheLineOfThePanel:

    @staticmethod
    def _result(loop: Dict) -> SourceResult:
        return SourceResult(
            nfb={"nfb_db": DEPTH_DB, "gain_closed": 2.3,
                 "gain_closed_db": 7.4, "zout_closed": 0.51,
                 "df_closed": 20.4},
            nfb_loop=loop)

    @staticmethod
    def _said() -> str:
        return t("amp.nfb_by_curves_5point",
                 method=method_label(HD_METHOD_CHEBYSHEV))

    def test_a_loop_read_by_5point_names_the_method_that_could_not(
            self) -> None:
        loop = dict(FIVE_POINT_LOOP, fallback_from=HD_METHOD_CHEBYSHEV)
        _small, line = feedback_lines(self._result(loop))
        assert self._said() in line
        assert method_label(HD_METHOD_CHEBYSHEV) in line
        assert f"THD={FIVE_POINT_LOOP['thd']:.2f}%" in line

    def test_a_loop_its_method_solved_does_not(self) -> None:
        _small, line = feedback_lines(self._result(dict(FIVE_POINT_LOOP)))
        assert self._said() not in line
        assert t("amp.nfb_by_curves") in line

    def test_the_results_of_the_stage_carry_it(
            self, qapp: QApplication, engine: AmplifierEngine,
            monkeypatch: pytest.MonkeyPatch) -> None:
        loop = dict(FIVE_POINT_LOOP, fallback_from=HD_METHOD_CHEBYSHEV)
        monkeypatch.setattr(amp_summaries, "compute_closed_loop_curves",
                            lambda *_a, **_k: (dict(loop), None))
        result = engine.analyze(_params())
        assert _source(result).nfb_loop == loop
        assert self._said() in AmplifierTab().format_results_html(result)
