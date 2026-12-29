"""Intermodulation is the SMPTE two-tone figure, or it is not shown.

The line of the panel used to print the ratio of two polynomial
coefficients — a figure per volt that did not grow with the swing, was
taken over another window than the harmonics beside it, and named
neither a standard nor a swing. Now the two tones (a low and a high one,
4 : 1, their sum peaking at the swing the harmonics were computed at)
are put through the stage: solved on its model sample by sample, or
passed through the curve of its crossings with the measured levels. A
stage without figures says why.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Dict, List, Tuple

import numpy as np
import pytest

from PySide6.QtWidgets import QApplication

import lm19.amp_summaries as amp_summaries
import lm19.ltspice_verify as ltspice_verify
from app.amplifier_report import imd_line
from app.amplifier_tab import AmplifierTab
from i18n_setup import t
from lm19.amp_engine import AmplifierEngine, AmpParams
from lm19.amplifier import (
    ResistiveLoadLine,
    compute_imd,
    compute_imd_model,
    find_intersections,
)
from lm19.amplifier import constants
from lm19.amplifier.constants import (
    CIRCUIT_PP,
    CIRCUIT_SE,
    HD_METHOD_5POINT,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_DFT,
    IMD_A1_FRACTION,
    IMD_A2_FRACTION,
    IMD_F1_HZ,
    IMD_F2_HZ,
    IMD_METHOD_CURVES,
    IMD_METHOD_MODEL,
    IMD_MIN_CROSSINGS,
    IMD_NA_FEW_LEVELS,
    IMD_NA_NO_FIGURES,
    IMD_NA_NOT_SOLVED,
    IMD_NA_PAIR,
    IMD_NA_REASONS,
)
from lm19.constants import (
    MODEL_TYPE_KOREN,
    SOURCE_MEASUREMENTS,
    TOPOLOGY_TRIODE,
)
from lm19.tube_model_base import model_ia_array

UB = 300.0
RA = 5.0
BIAS = -7.0
UG2 = 250.0
NO_PA_LIMIT_W = 1000.0
# the polynomial stage: rest current and the three orders of its curve
A0, A1, A2, A3 = 40.0, 3.0, 0.2, 0.015
# The tones through the curve of the crossings of a cubic stage measured
# a volt apart read its closed forms to parts in 10^4 (probed 8.8e-5) —
# with only five levels in a swing held to 2 V, to about a thousandth
# (probed 1.1e-3 on IMD2).
LEVELS_A_VOLT_APART_REL = 1e-3
FIVE_LEVELS_REL = 1e-2
# ... and those of a real tube's curves a volt apart, the stage solved on
# the tube itself: within 1 % (probed 0.7 % at four levels, 0.1 % at
# seventeen; a cubic through them was 37 % and 43 % off).
CURVES_REL = 0.02


def _smpte_of_a_cubic(a1: float, a2: float, a3: float,
                      half_swing: float) -> Tuple[float, float]:
    """(IMD2 %, IMD3 %) of ``a1*v + a2*v^2 + a3*v^3`` under the two
    tones, from the trigonometry of their products — nothing of the
    code under test: the high tone comes out times ``carrier + 2*a2*low
    *cos + 1.5*a3*low^2*cos2``, and each part of that is how deep it is
    modulated, once and twice in a cycle of the low tone."""
    low = IMD_A1_FRACTION * half_swing
    high = IMD_A2_FRACTION * half_swing
    carrier = abs(a1 + a3 * (0.75 * high ** 2 + 1.5 * low ** 2))
    return (100.0 * 2.0 * abs(a2) * low / carrier,
            100.0 * 1.5 * abs(a3) * low ** 2 / carrier)


class _PolynomialTube:
    """A tube whose current is a cubic of its grid voltage alone — the
    current of the stage is then that cubic whatever the load."""

    topology = TOPOLOGY_TRIODE
    name = "cubic"

    @staticmethod
    def _of(ug1: object) -> object:
        v = np.asarray(ug1, dtype=float) - BIAS
        return A0 + A1 * v + A2 * v ** 2 + A3 * v ** 3

    def ia(self, ua: float, ug1: float, ug2: float = 0.0) -> float:
        return float(self._of(ug1))

    def ia_array(self, ua: object, ug1: object, ug2: object = 0.0) -> object:
        return np.broadcast_to(self._of(ug1), np.broadcast(
            np.asarray(ua, dtype=float), np.asarray(ug1, dtype=float)).shape)


def _engine(tube: Tuple[object, List[Dict]], with_model: bool,
            ) -> AmplifierEngine:
    model, points = tube
    engine = AmplifierEngine()
    engine.set_data(points, series_labels={}, srk=None, is_triode=False,
                    series_models={0: model} if with_model else None)
    return engine


def _params(**overrides: object) -> AmpParams:
    fields: Dict[str, object] = dict(
        circuit=CIRCUIT_SE, ub=UB, ug1_bias=BIAS, half_swing=3.0, ra=RA,
        pp_raa=8.0, ug2_filter=UG2, hd_method=HD_METHOD_DFT, series_id=0,
        sources=[SOURCE_MEASUREMENTS], pa_max=NO_PA_LIMIT_W,
        amp_steps=4, ra_steps=3)
    fields.update(overrides)
    return AmpParams(**fields)


def _source(result: object) -> object:
    return result.per_source[SOURCE_MEASUREMENTS]


# ── the two tones on a model ──────────────────────────────────────────

class TestTheTwoTonesSolvedOnAModel:

    LINE = ResistiveLoadLine(ub=UB, ra=RA)

    @pytest.mark.parametrize("swing", [1.0, 2.0, 4.0])
    def test_a_polynomial_stage_gives_its_closed_forms(
            self, swing: float) -> None:
        imd = compute_imd_model(_PolynomialTube(), self.LINE, BIAS, swing)
        imd2, imd3 = _smpte_of_a_cubic(A1, A2, A3, swing)
        assert imd["imd2"] == pytest.approx(imd2, rel=1e-6)
        assert imd["imd3"] == pytest.approx(imd3, rel=1e-6)
        assert imd["imd_total"] == pytest.approx(math.hypot(imd2, imd3))
        assert imd["half_swing"] == swing
        assert imd["method"] == IMD_METHOD_MODEL

    def test_a_curve_of_the_second_order_modulates_by_3_2_of_its_second_harmonic(self) -> None:
        """How deep the high tone is modulated can be seen without a spectrum:
        its gain is the slope of the curve where the low tone stands. Half of
        that was told: the mean of its two side tones."""
        swing = 3.0

        class _Square(_PolynomialTube):
            @staticmethod
            def _of(ug1: object) -> object:
                v = np.asarray(ug1, dtype=float) - BIAS
                return A0 + A1 * v + A2 * v ** 2

        slopes = [A1 + 2.0 * A2 * at * IMD_A1_FRACTION * swing for at in (-1.0, 1.0)]
        depth = 100.0 * (slopes[1] - slopes[0]) / (slopes[1] + slopes[0])
        hd2 = 100.0 * A2 * swing / 2.0 / A1
        imd = compute_imd_model(_Square(), self.LINE, BIAS, swing)
        assert imd["imd2"] == pytest.approx(depth, rel=1e-6) == pytest.approx(3.2 * hd2, rel=1e-6)
        assert imd["imd3"] == pytest.approx(0.0, abs=1e-6)

    def test_the_figures_grow_with_the_swing(self) -> None:
        """The defect this replaces: a figure per volt, the same at
        every swing."""
        small, large = (compute_imd_model(
            _PolynomialTube(), self.LINE, BIAS, swing)
            for swing in (1.0, 4.0))
        assert large["imd2"] > 3.0 * small["imd2"]
        assert large["imd3"] > 10.0 * small["imd3"]

    def test_a_real_stage_agrees_with_a_solve_of_its_own(
            self, el84: Tuple[object, List[Dict]]) -> None:
        """An independent solve — bisection of the circuit equation at
        every sample, other tone bins — gives the same figures: they do
        not depend on the frequencies, only on the two amplitudes."""
        model, _points = el84
        swing, samples, low_bin, high_bin = 3.0, 4096, 1, 61
        phase = 2.0 * np.pi * np.arange(samples) / samples
        drive = BIAS + swing * (IMD_A1_FRACTION * np.cos(low_bin * phase)
                                + IMD_A2_FRACTION * np.cos(high_bin * phase))
        low, high = np.zeros(samples), np.full(samples, UB)
        for _ in range(70):
            middle = 0.5 * (low + high)
            current = np.maximum(
                model_ia_array(model, middle, drive, UG2), 0.0)
            above = middle - UB + RA * current > 0
            high = np.where(above, middle, high)
            low = np.where(above, low, middle)
        anode = 0.5 * (low + high)
        spectrum = np.abs(np.fft.rfft(anode - anode.mean())) * 2.0 / samples
        expected2 = 100.0 * (spectrum[high_bin - low_bin]
                             + spectrum[high_bin + low_bin]) / spectrum[high_bin]
        expected3 = 100.0 * (spectrum[high_bin - 2 * low_bin]
                             + spectrum[high_bin + 2 * low_bin]
                             ) / spectrum[high_bin]

        imd = compute_imd_model(model, self.LINE, BIAS, swing, ug2=UG2)
        assert imd["imd2"] == pytest.approx(expected2, rel=1e-3)
        assert imd["imd3"] == pytest.approx(expected3, rel=1e-3)
        # a stage of percents (its line runs into the knee here), not of
        # hundredths and not of hundreds
        assert 1.0 < imd["imd2"] < 70.0 and 1.0 < imd["imd3"] < 70.0

    def test_a_swing_too_small_has_no_figures(self) -> None:
        assert compute_imd_model(
            _PolynomialTube(), self.LINE, BIAS, 0.0) is None

    def test_a_cycle_not_solved_everywhere_has_no_figures(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        import lm19.amplifier.imd as imd_module

        real = imd_module._newton_solve_vec

        def one_sample_left(*args: object) -> Tuple[object, int, float]:
            anode, _not_converged, _residual = real(*args)
            return anode, 1, 0.3

        monkeypatch.setattr(imd_module, "_newton_solve_vec", one_sample_left)
        assert compute_imd_model(
            _PolynomialTube(), self.LINE, BIAS, 2.0) is None


# ── the two tones through the measured curve ──────────────────────────

class TestTheTwoTonesThroughTheCurve:

    @staticmethod
    def _crossings(levels: List[float]) -> List[Dict]:
        return [{"ug1": BIAS + v, "ua": 200.0 - 9.0 * v,
                 "ia": A0 + A1 * v + A2 * v ** 2 + A3 * v ** 3}
                for v in levels]

    def test_it_is_the_figure_of_the_curve_through_the_levels(self) -> None:
        imd = compute_imd(self._crossings([-4, -3, -2, -1, 0, 1, 2, 3, 4]),
                          ug1_bias=BIAS, half_swing=3.0)
        imd2, imd3 = _smpte_of_a_cubic(A1, A2, A3, 3.0)
        assert imd["imd2"] == pytest.approx(imd2, rel=LEVELS_A_VOLT_APART_REL)
        assert imd["imd3"] == pytest.approx(imd3, rel=LEVELS_A_VOLT_APART_REL)
        assert imd["method"] == IMD_METHOD_CURVES
        assert imd["half_swing"] == 3.0
        # the levels inside the swing, not those of the whole scan
        assert imd["levels"] == 7

    def test_a_swing_wider_than_the_levels_is_held_to_them(self) -> None:
        imd = compute_imd(self._crossings([-2, -1, 0, 1, 2]),
                          ug1_bias=BIAS, half_swing=6.0)
        imd2, _imd3 = _smpte_of_a_cubic(A1, A2, A3, 2.0)
        assert imd["half_swing"] == 2.0
        assert imd["imd2"] == pytest.approx(imd2, rel=FIVE_LEVELS_REL)

    @pytest.mark.parametrize("levels, figures", [
        ([-2, 0, 2], False),             # three levels: no cubic
        ([-2, -1, 1, 2], True),          # four: the fewest that set it
    ])
    def test_four_levels_inside_the_swing_are_the_fewest(
            self, levels: List[float], figures: bool) -> None:
        assert len([-2, -1, 1, 2]) == IMD_MIN_CROSSINGS
        imd = compute_imd(self._crossings(levels), ug1_bias=BIAS,
                          half_swing=2.0)
        assert (imd is not None) is figures

    def test_levels_outside_the_swing_do_not_count(self) -> None:
        """Nine levels in the scan, three of them inside the swing."""
        crossings = self._crossings([-8, -6, -4, -2, 0, 2, 4, 6, 8])
        assert compute_imd(crossings, ug1_bias=BIAS, half_swing=2.0) is None
        assert compute_imd(crossings, ug1_bias=BIAS, half_swing=4.0)

    def test_a_level_past_the_next_one_out_does_not_reach_inside(
            self) -> None:
        """The curve through the crossings is local: a kink beyond the
        level that closes the swing does not bend it inside."""
        straight = self._crossings([-4, -3, -2, -1, 0, 1, 2, 3, 4])
        bent = straight + [{"ug1": BIAS + 7.0, "ua": 100.0, "ia": 0.0}]
        imd = compute_imd(bent, ug1_bias=BIAS, half_swing=3.0)
        alone = compute_imd(straight, ug1_bias=BIAS, half_swing=3.0)
        assert imd["imd2"] == pytest.approx(alone["imd2"], abs=1e-12)
        assert imd["imd3"] == pytest.approx(alone["imd3"], abs=1e-12)

    @pytest.mark.parametrize("bias, swing, inside", [
        # four levels inside the swing, its ends past the outer two: a
        # cubic through the four ran on past them (IMD3 +37 %)
        (-7.3, 2.0, IMD_MIN_CROSSINGS),
        # seventeen levels over a wide swing: a cubic fitted to them
        # bent the second order (IMD2 +43 %)
        (-8.0, 8.0, 17),
    ])
    def test_the_figures_are_those_of_the_tube(
            self, el84: Tuple[object, List[Dict]], bias: float,
            swing: float, inside: int) -> None:
        """The stage crossed on curves a volt apart, against the same
        stage solved on the tube those curves were taken from."""
        model, _points = el84
        line = ResistiveLoadLine(ub=UB, ra=RA)
        scan = [{"ua": float(ua), "ug1": float(level), "ug2": UG2,
                 "ia": model.ia(float(ua), float(level), UG2)}
                for level in range(-16, 1) for ua in range(0, 401, 5)]
        crossings = find_intersections(scan, line, ug2_filter=UG2)
        imd = compute_imd(crossings, ug1_bias=bias, half_swing=swing)
        truth = compute_imd_model(model, line, bias, swing, ug2=UG2)
        assert imd["levels"] == inside
        assert imd["imd2"] == pytest.approx(truth["imd2"], rel=CURVES_REL)
        assert imd["imd3"] == pytest.approx(truth["imd3"], rel=CURVES_REL)

    def test_a_swing_set_too_small_has_no_figures(self) -> None:
        crossings = self._crossings([-2, -1, 0, 1, 2])
        assert compute_imd(crossings, ug1_bias=BIAS, half_swing=0.01) is None


# ── one definition for the analysis and its check ─────────────────────

class TestTheCheckInLTspiceMeasuresTheSameThing:

    def test_the_tones_are_one_set_of_constants(self) -> None:
        for name in ("IMD_F1_HZ", "IMD_F2_HZ", "IMD_A1_FRACTION",
                     "IMD_A2_FRACTION"):
            assert getattr(ltspice_verify, name) == getattr(constants, name)
        assert IMD_A1_FRACTION + IMD_A2_FRACTION == pytest.approx(1.0)
        assert IMD_A1_FRACTION / IMD_A2_FRACTION == pytest.approx(4.0)

    def test_a_waveform_read_the_way_the_check_reads_it_agrees(self) -> None:
        """The two tones through the cubic, sampled in time and read by
        the function that reads an LTspice run."""
        swing = 3.0
        time = np.arange(0.0, 0.4, 1.0 / 200_000.0)
        drive = swing * (
            IMD_A1_FRACTION * np.sin(2.0 * np.pi * IMD_F1_HZ * time)
            + IMD_A2_FRACTION * np.sin(2.0 * np.pi * IMD_F2_HZ * time))
        output = A0 + A1 * drive + A2 * drive ** 2 + A3 * drive ** 3
        read = ltspice_verify.imd_from_signal(time, output)
        imd = compute_imd_model(
            _PolynomialTube(), ResistiveLoadLine(ub=UB, ra=RA), BIAS, swing)
        assert read["imd2"] == pytest.approx(imd["imd2"], rel=0.01)
        assert read["imd3"] == pytest.approx(imd["imd3"], rel=0.01)


# ── the engine ────────────────────────────────────────────────────────

class TestTheEngine:

    def test_a_stage_with_a_model_is_solved_on_it(
            self, el84: Tuple[object, List[Dict]],
            monkeypatch: pytest.MonkeyPatch) -> None:
        seen: List[Tuple] = []
        real = amp_summaries.compute_imd_model

        def spy(model: object, line: object, **kwargs: object) -> object:
            seen.append((model, line, kwargs))
            return real(model, line, **kwargs)

        monkeypatch.setattr(amp_summaries, "compute_imd_model", spy)
        monkeypatch.setattr(
            amp_summaries, "compute_imd_on_curves",
            lambda *a, **k: pytest.fail("the curves were asked"))
        result = _engine(el84, True).analyze(_params(half_swing=2.5))
        source = _source(result)
        ((_model, line, kwargs),) = seen
        assert line is result.load_line
        assert kwargs == {"ug1_bias": BIAS, "half_swing": 2.5, "ug2": UG2}
        assert source.imd["method"] == IMD_METHOD_MODEL
        assert source.imd_error is None

    @pytest.mark.parametrize("method", [HD_METHOD_5POINT,
                                        HD_METHOD_CHEBYSHEV])
    def test_a_stage_on_curves_goes_through_their_curve(
            self, el84: Tuple[object, List[Dict]], method: str,
            monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            amp_summaries, "compute_imd_model",
            lambda *a, **k: pytest.fail("a model was asked"))
        source = _source(_engine(el84, False).analyze(_params(
            hd_method=method, half_swing=4.5)))
        assert source.imd["method"] == IMD_METHOD_CURVES
        assert source.imd["half_swing"] == source.dist["half_swing"]
        assert source.imd_error is None

    @pytest.mark.parametrize("with_model", [True, False])
    def test_the_swing_is_that_of_the_harmonics(
            self, el84: Tuple[object, List[Dict]], with_model: bool) -> None:
        """Left unset, the swing is whatever the harmonics took — not
        every level of the scan."""
        source = _source(_engine(el84, with_model).analyze(_params(
            half_swing=None,
            hd_method=HD_METHOD_DFT if with_model else HD_METHOD_5POINT)))
        assert source.dist["half_swing"] > 0.0
        assert source.imd["half_swing"] == source.dist["half_swing"]

    def test_a_swing_held_by_the_levels_is_the_swing_of_both(
            self, el84: Tuple[object, List[Dict]]) -> None:
        """Five ordinates of a stage with a model stand inside its
        measured levels: a swing asked wider is held there, and the two
        tones are solved at the held one — not at the one asked for."""
        asked = 40.0
        source = _source(_engine(el84, True).analyze(_params(
            hd_method=HD_METHOD_5POINT, half_swing=asked)))
        assert source.dist is not None
        assert 0.0 < source.dist["half_swing"] < asked
        assert source.imd["method"] == IMD_METHOD_MODEL
        assert source.imd["half_swing"] == source.dist["half_swing"]

    def test_the_figures_follow_the_swing(
            self, el84: Tuple[object, List[Dict]]) -> None:
        figures = [_source(_engine(el84, True).analyze(
            _params(half_swing=swing))).imd for swing in (1.0, 2.0, 3.0)]
        assert [f["half_swing"] for f in figures] == [1.0, 2.0, 3.0]
        assert figures[0]["imd2"] < figures[1]["imd2"] < figures[2]["imd2"]
        assert figures[0]["imd3"] < figures[1]["imd3"] < figures[2]["imd3"]

    def test_the_model_and_the_curves_tell_of_one_stage(
            self, el84: Tuple[object, List[Dict]]) -> None:
        """Two readings of the same tube: the same order of figures."""
        on_model = _source(_engine(el84, True).analyze(
            _params(half_swing=4.5))).imd
        on_curves = _source(_engine(el84, False).analyze(
            _params(half_swing=4.5, hd_method=HD_METHOD_5POINT))).imd
        for order in ("imd2", "imd3"):
            assert on_curves[order] == pytest.approx(on_model[order], rel=0.5)

    def test_too_few_levels_in_the_swing_is_said(
            self, el84: Tuple[object, List[Dict]],
            monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(amp_summaries, "compute_imd_on_curves", lambda *a, **k: None)
        source = _source(_engine(el84, False).analyze(_params(
            hd_method=HD_METHOD_5POINT, half_swing=4.5)))
        assert source.dist is not None
        assert source.imd is None
        assert source.imd_error == IMD_NA_FEW_LEVELS

    def test_a_cycle_not_solved_is_said(
            self, el84: Tuple[object, List[Dict]],
            monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            amp_summaries, "compute_imd_model", lambda *a, **k: None)
        source = _source(_engine(el84, True).analyze(_params()))
        assert source.imd is None
        assert source.imd_error == IMD_NA_NOT_SOLVED

    def test_a_stage_without_harmonics_has_no_intermodulation(
            self) -> None:
        stage = SimpleNamespace(model=None)
        figures = amp_summaries.two_tones(stage, None)
        assert figures == (None, IMD_NA_NO_FIGURES)
        weak = amp_summaries.two_tones(
            stage, {"half_swing": 1.0, "insufficient_signal": True})
        assert weak == (None, IMD_NA_NO_FIGURES)

    @pytest.mark.parametrize("with_model", [True, False])
    def test_a_pair_says_it_has_none(
            self, el84: Tuple[object, List[Dict]], with_model: bool) -> None:
        result = _engine(el84, with_model).analyze(_params(
            circuit=CIRCUIT_PP, ug1_bias=-9.0, hd_method=HD_METHOD_5POINT))
        assert result.pp_dist is not None
        source = _source(result)
        assert source.imd is None
        assert source.imd_error == IMD_NA_PAIR


# ── the panel ─────────────────────────────────────────────────────────

class TestThePanel:

    def test_the_line_says_what_the_figures_are(self) -> None:
        (line,) = imd_line({"imd2": 6.354, "imd3": 12.541,
                            "half_swing": 3.0, "method": IMD_METHOD_MODEL},
                           None)
        for said in (f"{IMD_F1_HZ:.0f}", f"{IMD_F2_HZ:.0f}", "4:1", "±3.0",
                     t("amp.imd_by_model"), "IMD2=6.35%", "IMD3=12.54%"):
            assert said in line, said

    def test_figures_off_the_curves_say_how_many_levels(self) -> None:
        (line,) = imd_line({"imd2": 1.0, "imd3": 2.0, "half_swing": 4.5,
                            "method": IMD_METHOD_CURVES, "levels": 7}, None)
        assert t("amp.imd_by_curves", n=7) in line
        assert t("amp.imd_by_model") not in line

    @pytest.mark.parametrize("reason", sorted(IMD_NA_REASONS))
    def test_a_stage_without_figures_says_why(self, reason: str) -> None:
        (line,) = imd_line(None, reason)
        why = t(f"amp.imd_na_{reason}", n=IMD_MIN_CROSSINGS)
        assert why != f"amp.imd_na_{reason}"
        assert t("amp.imd_na_line", reason=why) in line

    def test_nothing_to_say_is_no_line(self) -> None:
        assert imd_line(None, None) == []

    def test_the_results_of_a_stage_carry_the_line(
            self, qapp: QApplication,
            el84: Tuple[object, List[Dict]]) -> None:
        result = _engine(el84, True).analyze(_params())
        html = AmplifierTab().format_results_html(result)
        assert imd_line(_source(result).imd, None)[0] in html

    def test_the_results_of_a_pair_say_there_is_none(
            self, qapp: QApplication,
            el84: Tuple[object, List[Dict]]) -> None:
        result = _engine(el84, False).analyze(_params(
            circuit=CIRCUIT_PP, ug1_bias=-9.0, hd_method=HD_METHOD_5POINT))
        html = AmplifierTab().format_results_html(result)
        assert imd_line(None, IMD_NA_PAIR)[0] in html

    def test_a_stage_on_a_model_source_carries_it_too(
            self, qapp: QApplication,
            el84: Tuple[object, List[Dict]]) -> None:
        result = _engine(el84, True).analyze(_params(
            sources=[MODEL_TYPE_KOREN]))
        source = result.per_source[MODEL_TYPE_KOREN]
        assert source.imd["method"] == IMD_METHOD_MODEL
