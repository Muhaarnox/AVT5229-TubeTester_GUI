"""A swing that holds few measured curves is read between them, and says so.

Chebyshev — and "auto", which takes it — put a polynomial through the three or
four curves a small swing holds in a scan of 2 V steps, and gave a THD of 29.8 %
to a stage that makes 37.0, with nothing said but that the higher harmonics want
more curves. Off few levels the harmonics are read off the curve through the
crossings, the one the two tones pass through; where even that one has next to
nothing to go by, the figure says it is an estimate.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import pytest

from app.main_window import MainWindow
from i18n_setup import t
from lm19.amp_engine import WARN_FEW_LEVELS, AmplifierEngine, AmpParams
from lm19.amplifier import (
    PushPullLoadLine,
    build_stage_load_line,
    compute_distortion_chebyshev,
    compute_distortion_chebyshev_pp,
    compute_distortion_dft,
    compute_distortion_dft_pp,
    find_intersections,
)
from lm19.amplifier.constants import (
    CHEBYSHEV_BOUNDARY,
    CIRCUIT_PP,
    CIRCUIT_SE,
    HD_METHOD_AUTO,
    IMD_MIN_CROSSINGS,
    KEY_FEW_LEVELS,
)
from lm19.constants import SOURCE_MEASUREMENTS
from lm19.tube_sim import ScanGrid, load_model

# ── module local constants ──
UB, RA, SCREEN = 300.0, 5.0, 250.0
# how far from the spectrum of the tube a figure read off its curves may be: the
# polynomial was 13 to 21 % out on these stages
AS_CLOSE_AS = 0.08


@pytest.fixture(scope="module")
def el84() -> object:
    return load_model("EL84")


def _scan(el84: object, screen: float = SCREEN) -> List[Dict]:
    """The curves of the tube every two volts of the grid."""
    return el84.generate_scan(ScanGrid(
        ua=(0, 300, 10), ug1=(-20, 0, 2), ug2=(screen, screen, 1), uh=6.3, ih=0.76))


def _crossings(el84: object, screen: float = SCREEN) -> List[Dict]:
    return find_intersections(_scan(el84, screen),
                              build_stage_load_line(CIRCUIT_SE, UB, RA), ug2_filter=screen)


def _inside(crossings: List[Dict], bias: float, swing: float) -> int:
    return sum(abs(p["ug1"] - bias) <= CHEBYSHEV_BOUNDARY * swing for p in crossings)


@pytest.mark.parametrize("screen, bias, swing, levels", [
    (200.0, -10.0, 3.0, 3), (210.0, -10.0, 3.0, 3), (300.0, -10.0, 3.0, 3),
    (250.0, -8.0, 3.0, 3), (250.0, -9.0, 4.0, 4)])
def test_three_or_four_levels_give_the_distortion_of_the_tube(
        el84, screen: float, bias: float, swing: float, levels: int) -> None:
    crossings = _crossings(el84, screen)
    assert _inside(crossings, bias, swing) == levels
    spectrum = compute_distortion_dft(
        el84, build_stage_load_line(CIRCUIT_SE, UB, RA), bias, swing, screen, ub=UB)
    read = compute_distortion_chebyshev(crossings, ug1_bias=bias, half_swing=swing, ub=UB)
    assert spectrum["thd"] > 5.0
    assert read["thd"] == pytest.approx(spectrum["thd"], rel=AS_CLOSE_AS)
    assert read["pout_mw"] == pytest.approx(spectrum["pout_mw"], rel=AS_CLOSE_AS)


@pytest.mark.parametrize("bias, swing, levels, told", [
    (-9.0, 1.8, 2, 2), (-10.0, 3.0, 3, 3), (-9.0, 4.0, 4, None), (-9.0, 5.0, 6, None)])
def test_an_estimate_says_how_few_there_are(
        el84, bias: float, swing: float, levels: int, told: Optional[int]) -> None:
    """... as many as the two tones refuse at."""
    crossings = _crossings(el84)
    assert _inside(crossings, bias, swing) == levels
    assert (levels < IMD_MIN_CROSSINGS) is (told is not None)
    read = compute_distortion_chebyshev(crossings, ug1_bias=bias, half_swing=swing, ub=UB)
    assert read.get(KEY_FEW_LEVELS) == told


@pytest.mark.smoke_ui
@pytest.mark.parametrize("swing, told", [(1.8, True), (5.0, False)])
def test_the_panel_says_it(window: MainWindow, el84, swing: float, told: bool) -> None:
    panel, plots = window.amp_control_panel, window.plot_mgr
    panel.hd_method_combo.setCurrentIndex(panel.hd_method_combo.findData(HD_METHOD_AUTO))
    for field, value in ((panel.ub_spin, UB), (panel.ra_spin, RA),
                         (panel.ug1_spin, -9.0), (panel.swing_spin, swing)):
        field.setValue(value)
    plots.points = [dict(p, series_id=0) for p in _scan(el84)]
    plots.invalidate_cache()
    plots.render_all()
    text = panel.results_label.text()
    assert "THD=" in text
    assert (t("amp.warn_few_levels", n=2) in text) is told


class TestAPair:
    """... has its third harmonic alone to tell, and takes more curves to do it."""

    LINE = PushPullLoadLine(ub=UB, ra_aa=8.0, ra_dc=0.05)

    @pytest.fixture(scope="class")
    def curves(self, el84) -> List[Dict]:
        """... to twice the supply, where its anodes swing."""
        return el84.generate_scan(ScanGrid(
            ua=(0, 600, 10), ug1=(-30, 0, 2), ug2=(SCREEN, SCREEN, 1), uh=6.3, ih=0.76))

    def _read(self, curves: List[Dict], bias: float, swing: float) -> Dict:
        return compute_distortion_chebyshev_pp(
            curves, self.LINE, bias, half_swing=swing, ug2_filter=SCREEN)

    @pytest.mark.parametrize("bias, swing, levels", [(-10.0, 5.0, 5), (-11.0, 6.0, 6)])
    def test_five_or_six_give_its_distortion(
            self, el84, curves, bias: float, swing: float, levels: int) -> None:
        """A polynomial through them was 29 and 11 % out."""
        measured = {p["ug1"] for p in curves}
        assert sum(abs(ug1 - bias) <= CHEBYSHEV_BOUNDARY * swing for ug1 in measured) == levels
        solved = compute_distortion_dft_pp(
            el84, self.LINE, ug1_bias=bias, half_swing=swing, ug2=SCREEN)
        read = self._read(curves, bias, swing)
        assert solved["thd"] > 3.0
        assert read["thd"] == pytest.approx(solved["thd"], rel=AS_CLOSE_AS)
        assert read["pout_mw"] == pytest.approx(solved["pout_mw"], rel=AS_CLOSE_AS)

    @pytest.mark.parametrize("bias, swing, told", [
        (-11.0, 2.0, 2), (-10.0, 3.0, 3), (-11.0, 4.0, 4), (-10.0, 5.0, None), (-10.0, 7.0, None)])
    def test_an_estimate_says_how_few_there_are(
            self, curves, bias: float, swing: float, told: Optional[int]) -> None:
        assert self._read(curves, bias, swing).get(KEY_FEW_LEVELS) == told
        engine = AmplifierEngine()
        engine.set_data(curves, is_triode=False)
        answer = engine.analyze(AmpParams(
            circuit=CIRCUIT_PP, ub=UB, pp_raa=self.LINE.ra_aa, pp_ra_dc=self.LINE.ra_dc,
            ug1_bias=bias, half_swing=swing, ug2_filter=SCREEN,
            hd_method=HD_METHOD_AUTO))
        said = [w["n"] for w in answer.per_source[SOURCE_MEASUREMENTS].warnings
                if w["code"] == WARN_FEW_LEVELS]
        assert said == ([told] if told else [])

    def test_the_half_the_other_tube_stands_on_adds_none(self, curves) -> None:
        """Below the lowest curve the pair is read off its other tube, on the
        curves counted already."""
        short = [p for p in curves if p["ug1"] >= -10.0]
        assert self._read(short, -8.0, 4.2)[KEY_FEW_LEVELS] == 4
