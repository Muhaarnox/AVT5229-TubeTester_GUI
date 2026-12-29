"""What the panel of the stage shows is what there is, and where it is.

A mode line in one long piece pushed the fields of every section off the
window; a tool pressed with nothing to work on did nothing without a word; two
ends of a range in the wrong fields took it out of the search; the rest point of
a bias past the last curve was drawn at 506 V and minus 20.6 mA.
"""
from __future__ import annotations

import json
from operator import attrgetter
from pathlib import Path
from typing import Dict, List, Tuple

import pytest
from PySide6.QtWidgets import QApplication

import app.main_window as main_window
from app.amp_control_panel import AmpControlPanel
from i18n_setup import t
from lm19.amp_engine import AmplifierEngine, AmpParams
from lm19.amplifier.constants import CIRCUIT_CF, CIRCUIT_SE
from lm19.constants import MODEL_TYPE_KOREN
from lm19.optimizer import OptimizerConstraints, optimize_model, refine_optimum
from lm19.tube_sim import quick_pentode, quick_triode
from tests._main_window import window_of_tools

LOCALES = sorted((Path(__file__).parent.parent / "locales").glob("*.json"))


@pytest.fixture
def panel(qapp: QApplication) -> AmpControlPanel:
    return AmpControlPanel()


@pytest.mark.parametrize("path", LOCALES, ids=lambda path: path.stem)
def test_the_mode_line_leaves_the_panel_as_wide_as_it_was(panel: AmpControlPanel, path: Path) -> None:
    modes = {key: text for key, text in json.loads(path.read_text(encoding="utf-8"))["amp"].items()
             if key.startswith("opt_mode_")}
    assert len(modes) >= 9

    def width_with(text: str) -> int:
        panel.opt_mode_label.setText(text)
        QApplication.processEvents()        # (the sections hear of a new text by an event)
        return panel.minimumSizeHint().width()

    bare = width_with("")
    if path.stem == "ru":                   # (in one piece it is wider than the whole panel)
        assert panel.opt_mode_label.fontMetrics().horizontalAdvance(max(modes.values(), key=len)) > bare
    for text in modes.values():
        assert width_with(text) == bare, text


@pytest.mark.parametrize("press, tool", [
    ("auto_q", "amp.auto_q"), ("optimize_ra", "amp.opt_ra"),
    ("optimizer.run", "amp.section_optimizer")])
def test_a_tool_with_nothing_to_work_on_says_so(
        qapp: QApplication, monkeypatch: pytest.MonkeyPatch, press: str, tool: str) -> None:
    host = window_of_tools(AmplifierEngine(), AmpParams())
    said: List[Tuple[str, str]] = []
    monkeypatch.setattr(main_window.QMessageBox, "information",
                        lambda parent, title, text: said.append((title, text)))
    attrgetter(press)(host)()
    assert said == [(t(tool), t("amp.no_data"))]


class TestTheRangesOfTheSearch:

    @pytest.mark.parametrize("ends", [(200.0, 280.0), (280.0, 200.0)])
    def test_are_taken_whichever_field_holds_the_lower_end(
            self, panel: AmpControlPanel, ends: Tuple[float, float]) -> None:
        panel.optimizer.setChecked(True)
        for fields in ((panel.optimizer.opt_ub_min_spin, panel.optimizer.opt_ub_max_spin),
                       (panel.optimizer.opt_ug2_min_spin, panel.optimizer.opt_ug2_max_spin)):
            for field, volts in zip(fields, ends):
                field.setValue(volts)
        asked = panel.optimizer_constraints()
        assert asked.ub_range == asked.ug2_range == (200.0, 280.0)

    def test_of_one_value_hold_the_run_to_it(self) -> None:
        model, points = quick_triode("12AU7")
        asked = OptimizerConstraints(ub_range=(210.0, 210.0), ug1_range=(-12.0, -4.0), ra_range=(5.0, 30.0),
                                     ug1_steps=5, ra_steps=5)
        result = optimize_model(model, asked, points=points)
        assert {point.ub for point in result.grid_points} == {210.0}
        assert refine_optimum(result.best, points=points, model=model, constraints=asked).ub == 210.0


def test_a_follower_may_have_no_load_outside(panel: AmpControlPanel) -> None:
    """As its tooltip says; the figures are those of the cathode resistor."""
    panel.circuit_combo.setCurrentIndex(panel.circuit_combo.findData(CIRCUIT_CF))
    panel.cf_rl_spin.setValue(0.0)
    bare = panel.params_snapshot()
    assert bare.cf_rl == 0.0
    model, points = quick_triode("12AU7")
    engine = AmplifierEngine()
    engine.set_data([dict(p, series_id=1) for p in points], series_models={2: model}, series_model_parents={2: 1})

    def distortion(rl: float) -> float:
        stage = AmpParams(circuit=CIRCUIT_CF, ub=250.0, cf_rk=10.0, cf_rl=rl, ug1_bias=-6.0, half_swing=20.0,
                          series_id=1, sources=[MODEL_TYPE_KOREN])
        return engine.analyze(stage).per_source[MODEL_TYPE_KOREN].dist["thd"]

    assert distortion(0.0) == pytest.approx(distortion(1e6), rel=1e-3) and distortion(0.0) < distortion(5.0)


class TestTheRestPointDrawn:

    @pytest.mark.parametrize("bias, there", [(-7.0, True), (-40.0, False)])
    def test_stands_among_the_curves_or_nowhere(self, bias: float, there: bool) -> None:
        _model, points = quick_pentode("EL84")
        engine = AmplifierEngine()
        engine.set_data([dict(p, series_id=1) for p in points])
        view = engine.compute_working_line(AmpParams(
            circuit=CIRCUIT_SE, ub=300.0, ra=5.0, ug1_bias=bias, series_id=1, ug2_filter=250.0))
        geometry: Dict = view.swing_geometry or {}
        assert ("ua_0" in geometry) is there
        assert not there or (0.0 < geometry["ua_0"] < 300.0 and geometry["ia_0"] > 0.0)
