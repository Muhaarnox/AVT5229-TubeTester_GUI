"""The load sweep of the plots is of the circuit on the panel, and says which.

With a cathode follower on the panel it went over the anode load of a
single-ended stage — a field that is greyed out there — and showed 4.47 % beside
the 0.66 % of the panel; the load of a pair stood in it as "Ra" too.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Callable, Dict, List

import numpy as np
import pyqtgraph as pg
import pytest
from PySide6.QtWidgets import QDialog, QLabel, QMessageBox

from app import ra_sweep_dialog
from app.amplifier_report import dist_error_html
from app.main_window import MainWindow
from i18n_setup import t
from lm19 import amplifier
from lm19.amp_engine import AmplifierEngine, AmpParams
from lm19.amplifier import find_intersections
from lm19.amplifier.constants import (
    CIRCUIT_CF,
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    DIST_ERR_FOLLOWER_SPARSE,
    HD_METHOD_5POINT,
    SWEEP_FEW_LEVELS,
    SWEEP_SWING_HELD,
)
from lm19.amplifier.distortion import single_ended_figures
from lm19.amplifier.loadlines import CathodeFollowerLoadLine
from lm19.constants import SOURCE_MEASUREMENTS
from lm19.label_formats import significant
from lm19.tube_sim import load_model

# (a sweep of eighty loads after the analysis of a stage)
pytestmark = pytest.mark.timeout(60)

TUBE = "ECC82"
UB, BIAS = 250.0, -6.0
RK, RL = 22.0, 47.0
SWING = 40.0
RA_GREYED_OUT = 5.0
# the load of the circuit as its field names it, and what else is set for it
STAGES: Dict[str, Dict[str, Any]] = {
    CIRCUIT_SE: dict(load="Ra", at=47.0, swing=4.0),
    CIRCUIT_SE_XFMR: dict(load="Ra", at=20.0, swing=4.0),
    CIRCUIT_CF: dict(load="Rl", at=RL, swing=SWING),
    CIRCUIT_PP: dict(load="Raa", at=20.0, swing=6.0),
}


def _scan(step: float = 1.0, share: float = 1.0) -> List[Dict]:
    """``share`` — of the current of the tube: a smaller one of its kind."""
    model = load_model(TUBE)
    return [{"ua": float(ua), "ug1": float(level), "series_id": 0,
             "ia": round(share * model.ia(float(ua), float(level)), 5)}
            for level in np.arange(-20.0, 0.01, step) for ua in range(10, 301, 10)]


def _follower(points: List[Dict], rl: float, swing: float) -> Dict:
    """The figures of the follower on this load, by itself."""
    line = CathodeFollowerLoadLine(UB, RK, rl)
    return single_ended_figures(
        HD_METHOD_5POINT, find_intersections(points, line, ug1_bias=BIAS),
        line, BIAS, swing, ub=UB, points=points)


class TestTheSweepOfAFollower:

    def test_goes_over_the_load_behind_its_capacitor(self) -> None:
        """The cathode resistor carries the rest current: it stays."""
        from lm19.amplifier import sweep_follower_load
        points = _scan()
        rows = sweep_follower_load(points, UB, RK, 20.0, 200.0, BIAS,
                                   half_swing=SWING, steps=4, include=(RL,))
        assert [round(row["ra"], 6) for row in rows] == [20.0, RL, 80.0, 140.0, 200.0]
        for row in rows:
            alone = _follower(points, row["ra"], SWING)
            assert row["thd"] == pytest.approx(alone["thd"])
            # (of the power in Rk and Rl the part the load gets)
            assert row["pout_mw"] == pytest.approx(alone["pout_mw"] * RK / (RK + row["ra"]))
        # (the lighter the load the less of the tube the swing asks for)
        thd = [row["thd"] for row in rows]
        assert thd == sorted(thd, reverse=True)

    def test_an_unset_swing_is_that_of_the_load_of_the_panel(self) -> None:
        from lm19.amplifier import sweep_follower_load
        points = _scan()
        own = _follower(points, RL, 0.0)["half_swing"]
        left_out: List[str] = []
        rows = sweep_follower_load(points, UB, RK, 10.0, 200.0, BIAS, steps=8,
                                   swing_at=RL, left_out=left_out)
        assert rows and {round(row["half_swing"], 9) for row in rows} == {round(own, 9)}
        assert left_out, "a heavier load does not hold it"

    @pytest.mark.parametrize("step, swing, why", [
        (1.0, 30.0, {SWEEP_SWING_HELD: 1}), (2.0, 15.0, {SWEEP_FEW_LEVELS: 11}),
        (2.0, 20.0, {SWEEP_FEW_LEVELS: 11, SWEEP_SWING_HELD: 1})])
    def test_every_load_without_figures_is_named(
            self, step: float, swing: float, why: Dict[str, int]) -> None:
        """The levels of the scan stand the farther apart along the drive the
        lighter the load: 76 loads of 81 were missing, and one was named."""
        from lm19.amplifier import sweep_follower_load
        left_out: List[str] = []
        rows = sweep_follower_load(_scan(step=step), UB, RK, 2.0, 200.0, BIAS, half_swing=swing,
                                   steps=12, left_out=left_out)
        assert Counter(left_out) == why and len(rows) == 12 - len(left_out)


# ── from the button of the plots ──────────────────────────────────────

@pytest.fixture
def pressed(window: MainWindow, monkeypatch: pytest.MonkeyPatch,
            ) -> Callable[..., Dict[str, Any]]:
    """``pressed(circuit, points)`` — what the dialog of the sweep shows, or
    the warning in its place, after its button was pressed over the stage of
    that circuit."""
    seen: Dict[str, Any] = {}

    class Dialog(QDialog):
        def exec(self) -> int:
            plots = [plot.getPlotItem() for plot in self.findChildren(pg.PlotWidget)]
            seen.update(
                title=self.windowTitle(),
                texts=[label.text() for label in self.findChildren(QLabel)],
                axes=[plot.getAxis("bottom").labelText for plot in plots],
                headings=[plot.titleLabel.text for plot in plots],
                marks=[item.label.format for plot in plots for item in plot.items
                       if isinstance(item, pg.InfiniteLine)],
                curves={item.name(): item.getData() for plot in plots
                        for item in plot.listDataItems()},
                power=plots[1].listDataItems()[0].getData()[1],
                scaled=[plot.getAxis("left").autoSIPrefix for plot in plots])
            return 0

    monkeypatch.setattr(ra_sweep_dialog, "QDialog", Dialog)
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(
        lambda _parent, _title, text: seen.update(warning=text)))

    def press(circuit: str, points: List[Dict], **changed: float) -> Dict[str, Any]:
        window.plot_mgr.points = points
        window.plot_mgr.invalidate_cache()
        window.plot_mgr.render_all()
        panel, stage = window.amp_control_panel, {**STAGES[circuit], **changed}
        panel.circuit_combo.setCurrentIndex(panel.circuit_combo.findData(circuit))
        panel.hd_method_combo.setCurrentIndex(
            panel.hd_method_combo.findData(HD_METHOD_5POINT))
        panel.ra_spin.setValue(RA_GREYED_OUT)
        panel.cf_rk_spin.setValue(RK)
        panel.pp_ra_dc_spin.setValue(stage.get("winding", 0.1))
        for spin, value in ((panel.ub_spin, UB), (panel.ug1_spin, BIAS),
                            (panel.windings.load_field, stage["at"]),
                            (panel.swing_spin, stage["swing"])):
            spin.setValue(value)
        window.load_line_cb.setChecked(True)
        window.ra_sweep_btn.click()
        return seen
    return press


class TestTheDialog:

    @pytest.mark.parametrize("circuit", sorted(STAGES))
    def test_names_the_circuit_and_its_load(
            self, pressed: Callable[..., Dict[str, Any]], circuit: str) -> None:
        shown, stage = pressed(circuit, _scan()), STAGES[circuit]
        load = stage["load"]
        assert t(f"amp.circuit_{circuit}") in shown["title"]
        assert t("plot.Ra_kOhm", load=load) in shown["axes"][0]
        assert shown["axes"][0] == shown["axes"][1]
        assert shown["marks"] == [f"{load}={stage['at']:.1f}kΩ"] * 2
        words = shown["texts"][0].replace("=", " ").split()
        named = {word for word in words if word in ("Ra", "Rl", "Raa")}
        assert named == {load}
        for heading in (shown["title"], *shown["headings"]):
            assert load in heading.replace("—", " ").split()

    def test_at_the_load_of_the_panel_a_follower_has_the_figures_of_the_panel(
            self, pressed: Callable[..., Dict[str, Any]], window: MainWindow) -> None:
        shown = pressed(CIRCUIT_CF, _scan())
        loads, thd = shown["curves"][t("amp.legend_thd")]
        at = int(np.argmin(np.abs(loads - RL)))
        assert loads[at] == pytest.approx(RL)
        figures = window.amplifier.result.per_source[SOURCE_MEASUREMENTS].dist
        assert figures["half_swing"] == pytest.approx(SWING)
        assert thd[at] == pytest.approx(figures["thd"])
        # what makes it this follower and no other
        assert t("plot.Ra_sweep_at_rk", rk=f"{RK:.1f}") in shown["title"]

    def test_a_pair_is_swept_over_the_winding_it_has(
            self, pressed: Callable[..., Dict[str, Any]]) -> None:
        """Whatever the panel was set to, the dialog took 100 ohms."""
        winding, points = 1.0, _scan()
        shown = pressed(CIRCUIT_PP, points, winding=winding)
        loads, thd = shown["curves"][t("amp.legend_thd")]
        nearest = int(np.argmin(np.abs(loads - STAGES[CIRCUIT_PP]["at"])))
        engine = AmplifierEngine()
        engine.set_data(points)

        def of_the_panel(ra_dc: float) -> float:
            return engine.analyze(AmpParams(
                circuit=CIRCUIT_PP, ub=UB, ug1_bias=BIAS, pp_raa=float(loads[nearest]),
                pp_ra_dc=ra_dc, half_swing=STAGES[CIRCUIT_PP]["swing"],
                hd_method=HD_METHOD_5POINT)).pp_dist["thd"]

        assert thd[nearest] == pytest.approx(of_the_panel(winding), rel=1e-6)
        assert abs(of_the_panel(0.1) / thd[nearest] - 1.0) > 0.01

    def test_the_power_of_a_small_tube_is_a_figure(
            self, pressed: Callable[..., Dict[str, Any]]) -> None:
        """"Pout=0mW" stood for a third of a milliwatt."""
        shown = pressed(CIRCUIT_SE, _scan(share=0.004), at=400.0)
        line = shown["texts"][0]
        powers = [float(word.split("=")[1].split("mW")[0])
                  for word in line.split() if word.startswith("Pout=")]
        assert len(powers) == 2 and all(0.0 < power < 1.0 for power in powers)
        assert max(powers) == pytest.approx(
            max(shown["power"]), rel=0.01)
        assert f"Pout={significant(max(shown['power']))}mW" in line

    def test_loads_left_out_are_said_to_be_loads(
            self, pressed: Callable[..., Dict[str, Any]], window: MainWindow,
            monkeypatch: pytest.MonkeyPatch) -> None:
        """The words were those of the panel: "points of the swing and load
        sweeps"."""
        swept, lost = amplifier.sweep_ra, []

        def watched(*args: Any, **asked: Any) -> List[Dict]:
            rows = swept(*args, **asked)
            lost.extend(asked["left_out"])
            return rows

        monkeypatch.setattr(amplifier, "sweep_ra", watched)
        shown = pressed(CIRCUIT_SE_XFMR, _scan(), at=100.0, swing=6.0)
        assert set(lost) == {SWEEP_SWING_HELD} and len(lost) > 1
        assert len(shown["curves"][t("amp.legend_thd")][0]) > 0
        assert shown["texts"][1:] == [t(
            "plot.Ra_sweep_loads_left_out", n=len(lost),
            reason=t("amp.left_out_swing_held"))]

    def test_a_follower_says_at_how_many_loads_its_levels_stand_too_far_apart(
            self, pressed: Callable[..., Dict[str, Any]]) -> None:
        shown = pressed(CIRCUIT_CF, _scan(step=2.0), swing=15.0)
        drawn = len(shown["curves"][t("amp.legend_thd")][0])
        lost = ra_sweep_dialog.RA_SWEEP_STEPS_DEFAULT + 1 - drawn
        assert drawn > 0
        # (at the heaviest load the levels do not reach so far)
        assert set(shown["texts"][1:]) == {t("plot.Ra_sweep_loads_left_out", n=n, reason=reason) for n, reason in (
            (lost - 1, t("plot.Wl_no_hd_sparse_data")), (1, t("amp.left_out_swing_held")))}

    def test_a_follower_without_figures_is_given_its_own_reason(
            self, pressed: Callable[..., Dict[str, Any]]) -> None:
        """Levels 4 V apart: on its drive axis a few of them in the swing —
        and a finer scan, the advice of any other stage, is none here."""
        shown = pressed(CIRCUIT_CF, _scan(step=4.0), swing=3.0)
        assert "title" not in shown
        assert dist_error_html(DIST_ERR_FOLLOWER_SPARSE) in shown["warning"]
