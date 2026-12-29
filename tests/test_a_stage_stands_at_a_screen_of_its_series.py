"""The stage on the panel stands at a screen voltage of the series it is of.

The list of screen levels holds those of every series on the plots, and the
stage took the one chosen there whoever it was measured on. A tube measured at
250 V alone, beside another measured at 200 and 250, went at "Ug2=200V" to the
heading of the panel, to the exported schematic and to the tools while its
figures were those of 250 V; a triode was shown with the screen of the pentode
beside it; and of a pentode measured with its screen on the anode the level left
the few readings whose anode stood at it, and no stage at all. One place answers
for every tool: ``AmplifierEngine.screen_of_the_stage``.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import pytest

import app.plots_export as plots_export
from app.main_window import MainWindow
from app.stage_text import stage_lines
from i18n_setup import t
from lm19.amp_engine import (
    WARN_UG2_FILTER_OTHER_LEVEL, AmplifierEngine, AmpParams,
)
from lm19.amplifier.constants import CIRCUIT_PP, CIRCUIT_SE
from lm19.constants import (
    MODEL_TYPE_KOREN, SOURCE_MEASUREMENTS, TOPOLOGY_PENTODE, TOPOLOGY_TRIODE_CONNECTED,
    UG2_ZONE_TOLERANCE,
)
from lm19.plotting.grids import RUN_MODE_KEY
from lm19.tube_sim import load_model
from tests._fixtures import make_triode_points
from tests._main_window import started_by_the_button

pytestmark = [pytest.mark.smoke_ui]

# ── module local constants ──
UPPER, LOWER = 250.0, 200.0
UB, RA, BIAS, SWING = 300.0, 5.0, -8.0, 3.0
PA_MAX_MW = 12000.0
# the series of the scenes, by what they were measured at
ONE, TWO, TRIODE, TIED = "one level", "two levels", "no screen", "screen on the anode"


def _el84(sid: int, levels: Sequence[Optional[float]]) -> List[Dict]:
    """EL84 at screen voltages of its own; ``None`` — its screen on the anode."""
    model = load_model("EL84")
    points = []
    for level in levels:
        for ug1 in range(-16, 1):
            for ua in range(10, 301, 20):
                screen = float(ua) if level is None else level
                ia = model.ia(float(ua), float(ug1), screen)
                if ua * ia > PA_MAX_MW:
                    break
                points.append({
                    "ua": float(ua), "ug1": float(ug1), "ug2": screen, "ia": ia,
                    "ig2": model.ig2(float(ua), float(ug1), screen), "series_id": sid,
                    "lamp_type": "EL84",
                    RUN_MODE_KEY: TOPOLOGY_PENTODE if level is not None
                    else TOPOLOGY_TRIODE_CONNECTED})
    return points


def _series(kind: str, sid: int = 1) -> List[Dict]:
    return {ONE: lambda: _el84(sid, [UPPER]),
            TWO: lambda: _el84(sid, [LOWER, UPPER]),
            TRIODE: lambda: make_triode_points(series_id=sid),
            TIED: lambda: _el84(sid, [None])}[kind]()


def _show(window: MainWindow, *kinds: str, bias: float = BIAS) -> None:
    """The series shown from Compare, the first of them analysed as a plain
    stage the panel is set to (before there are data: one analysis in all)."""
    panel = window.amp_control_panel
    for field, value in ((panel.ub_spin, UB), (panel.ra_spin, RA),
                         (panel.ug1_spin, bias), (panel.swing_spin, SWING)):
        field.setValue(value)
    numbered = dict(enumerate(kinds, start=1))
    window._on_compare_show_main_plot(
        [p for sid, kind in numbered.items() for p in _series(kind, sid)], numbered,
        {}, {sid: kind == TIED for sid, kind in numbered.items()}, {})
    assert panel.source_combo.currentData() == 1


def _choose(window: MainWindow, level: float) -> None:
    """The level chosen in the list of the plots."""
    combo = window.ug2_calc_combo
    index = combo.findText(f"{level:g}")
    assert index >= 0, [combo.itemText(i) for i in range(combo.count())]
    combo.setCurrentIndex(index)


def _figures(window: MainWindow) -> Tuple[float, float]:
    dist = window.amplifier.result.per_source[SOURCE_MEASUREMENTS].dist
    assert dist is not None
    return dist["thd"], dist["pout_mw"]


def _panel(window: MainWindow) -> str:
    return window.amp_control_panel.results_label.text()


class TestASeriesOfOneLevelBesideAnother:

    @pytest.fixture
    def beside(self, window: MainWindow) -> MainWindow:
        """The tube of one level analysed, the list put on a level of the
        other."""
        _show(window, ONE, TWO)
        _choose(window, LOWER)
        return window

    def test_the_panel_names_the_level_of_its_figures(self, beside) -> None:
        figures = _figures(beside)
        assert "Ug2=250V" in _panel(beside) and "Ug2=200V" not in _panel(beside)
        assert beside.amp_control_panel.ug2_info_label.text() == "Ug2=250V"
        assert t("amp.warn_ug2_filter_other_level", ug2="200", level="250") in _panel(beside)
        # nothing of the stage changes with the list on its own level
        _choose(beside, UPPER)
        assert _figures(beside) == figures
        assert t("amp.warn_ug2_filter_other_level", ug2="200", level="250") not in _panel(beside)

    def test_so_does_the_exported_schematic(self, beside, monkeypatch) -> None:
        exported: Dict[str, Any] = {}
        monkeypatch.setattr(plots_export, "export_spice", lambda **given: exported.update(given))
        beside.exports.spice()
        assert exported["amp_params"].ug2 == UPPER

    def test_and_the_optimizer_of_a_pair(self, beside, monkeypatch) -> None:
        """A pair is run at one screen voltage: that of the stage."""
        circuit = beside.amp_control_panel.circuit_combo
        circuit.setCurrentIndex(circuit.findData(CIRCUIT_PP))
        assert started_by_the_button(beside, monkeypatch)["ug2_filter"] == UPPER


class TestATubeWithNoLevelBesideAPentode:

    def test_a_triode_is_shown_without_a_screen(self, window) -> None:
        _show(window, TRIODE, TWO, bias=-6.0)
        assert _figures(window)
        assert "Ug2" not in _panel(window)
        assert window.amp_control_panel.ug2_info_label.text() == ""
        assert not any("Ug2" in line for line in stage_lines(window.amplifier.stage.as_analysed(), t))

    def test_a_pentode_with_its_screen_on_the_anode_is_computed(self, window) -> None:
        """The readings whose anode happened to stand at the level of the other
        tube were all that was left of it: not one curve met the line."""
        _show(window, TIED)
        alone = _figures(window)
        window.amp_control_panel.swing_spin.setValue(SWING)
        _show(window, TIED, TWO)
        assert window.ug2_calc_combo.currentText() == f"{UPPER:g}"
        assert _figures(window) == pytest.approx(alone)


class TestTheRule:

    @staticmethod
    def _asked(points: List[Dict], asked: Optional[float], *,
               model: bool = False) -> Optional[float]:
        engine = AmplifierEngine()
        engine.set_data(points, is_triode=False,
                        series_models={9: load_model("EL84")} if model else None,
                        series_model_parents={9: 1} if model else None)
        return engine.screen_of_the_stage(AmpParams(
            circuit=CIRCUIT_SE, series_id=1,
            sources=[MODEL_TYPE_KOREN if model else SOURCE_MEASUREMENTS]), asked)

    @pytest.mark.parametrize("kind, asked, stands", [
        (TWO, LOWER, LOWER), (TWO, UPPER, UPPER),
        # as closely as the analysis tells two levels apart, a level is that one
        (ONE, UPPER + UG2_ZONE_TOLERANCE, UPPER + UG2_ZONE_TOLERANCE),
        (ONE, UPPER + UG2_ZONE_TOLERANCE + 1.0, UPPER),
        # none of its own there: the nearest it has, never a mix of them all
        (TWO, 212.0, LOWER), (TWO, 235.0, UPPER), (TWO, 400.0, UPPER),
        (TRIODE, UPPER, None), (TIED, UPPER, None),
        (ONE, None, None)])
    def test_a_measured_series(self, kind: str, asked: Optional[float],
                               stands: Optional[float]) -> None:
        assert self._asked(_series(kind), asked) == stands

    @pytest.mark.parametrize("model, stands", [(True, 230.0), (False, None)])
    def test_points_that_read_no_screen(self, model: bool, stands: Optional[float]) -> None:
        """They are at whatever voltage is asked where a model with a screen is
        computed on them; the curves alone have none."""
        points = [{key: value for key, value in point.items()
                   if key not in ("ug2", "ig2", RUN_MODE_KEY)} for point in _series(ONE)]
        assert self._asked(points, 230.0, model=model) == stands

    def test_the_warning_names_both_levels(self) -> None:
        engine = AmplifierEngine()
        engine.set_data(_series(ONE), is_triode=False)
        result = engine.analyze(AmpParams(
            circuit=CIRCUIT_SE, ub=UB, ra=RA, ug1_bias=BIAS, series_id=1,
            ug2_filter=UPPER, ug2_asked=LOWER))
        assert {"code": WARN_UG2_FILTER_OTHER_LEVEL, "ug2": LOWER, "level": UPPER} in (
            result.per_source[SOURCE_MEASUREMENTS].warnings)
