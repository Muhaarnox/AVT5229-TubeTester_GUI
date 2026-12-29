"""A result of the optimizer beside the stage on the panel.

"The stage analysed in this report is the best point of the optimizer" was
said by the supply, the load and the bias alone: with the drive set from 6.5 V
to 1.0 it was said still, and of a cathode follower never, for its load was
looked for in the field of another circuit and printed under its name. The
warnings of a run stood behind the sign of the warnings when its result had
long been dropped.
"""
from __future__ import annotations

import dataclasses
from operator import attrgetter
from typing import Callable, Dict, List

import pytest

from app.main_window import MainWindow
from i18n_setup import t
from lm19.amp_engine import AmplifierEngine
from lm19.amplifier import CATHODE_FORM_ORDER
from lm19.amplifier.constants import (
    CIRCUIT_CF, CIRCUIT_PP, CIRCUIT_SE, CIRCUIT_SE_XFMR, CIRCUITS,
)
from lm19.optimizer import OPT_WARN_MIN_THD_NO_POWER_FLOOR, OptimizerResult, OptPoint
from lm19.tube_sim import ScanGrid, load_model
from tests._main_window import lines_drawn

pytestmark = [pytest.mark.smoke_ui]

# ── module local constants ──
LOAD_NAMES = {CIRCUIT_SE: "Ra", CIRCUIT_SE_XFMR: "Ra", CIRCUIT_PP: "Raa", CIRCUIT_CF: "Rl"}
WITH_WINDINGS = (CIRCUIT_SE_XFMR, CIRCUIT_PP)
SCREEN, OTHER_SCREEN = 250.0, 200.0


def _scan() -> List[Dict]:
    """An EL84 at two screen voltages, on a grid no analysis waits for."""
    return load_model("EL84").generate_scan(ScanGrid(
        ua=(25, 350, 25), ug1=(-16, 0, 2), ug2=(OTHER_SCREEN, SCREEN, SCREEN - OTHER_SCREEN),
        uh=6.3, ih=0.76))


def _best(circuit: str, **changed: float) -> OptPoint:
    """The point a run found: no field of the panel holds its figures whole."""
    windings = (dict(ul_tap=0.4327, cathode_winding=0.0513) if circuit in WITH_WINDINGS else {})
    return OptPoint(**{**dict(
        ub=263.417, ug2=SCREEN, ug1=-7.3182, ra=5.2346, thd=2.97, hd2=2.5, hd3=1.2,
        pout_mw=877.0, pa_mw=9000.0, ia_0=40.0, ua_0=240.0, amp_class="A", max_swing=7.0,
        half_swing=6.4871), **windings, **changed})


def _optimized(window: MainWindow, circuit: str, *, warning: str = "") -> OptPoint:
    """The optimizer has run for ``circuit`` and its result stands."""
    panel = window.amp_control_panel
    panel.circuit_combo.setCurrentIndex(panel.circuit_combo.findData(circuit))
    window.amplifier.optimizer.request = window.amplifier.optimizer.request_key()
    window.amplifier.optimizer.asked_now = panel.optimizer_constraints()
    best = _best(circuit)
    window.amplifier.optimizer.worker = None
    window.amplifier.optimizer._on_finished(OptimizerResult(
        grid_points=[best], pareto_front=[best], best=best, warning=warning or None))
    return best


@pytest.fixture
def scanned(window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> MainWindow:
    # (the plots against the load and the drive are not looked at, and every
    # field set here would have them swept)
    monkeypatch.setattr(AmplifierEngine, "_load_plot", lambda *_a, **_k: [])
    for sweep in ("sweep_amplitude", "sweep_pp_amplitude"):
        monkeypatch.setattr(f"lm19.amp_engine.{sweep}", lambda *_a, **_k: [])
    window.lamp_combo.setCurrentIndex(window.lamp_combo.findText("EL84"))
    window.plot_mgr.points = [dict(p, series_id=0) for p in _scan()]
    window.plot_mgr.scan_tube_type = "EL84"
    window.plot_mgr.refresh_lamp_combos()
    window.plot_mgr.refresh_ug2_combos(window.plot_mgr.points)
    window.plot_mgr.render_all()
    combo = window.ug2_calc_combo
    combo.setCurrentIndex(combo.findText(f"{SCREEN:g}"))
    return window


@pytest.fixture
def printed(monkeypatch: pytest.MonkeyPatch, tmp_path) -> Callable[[MainWindow], str]:
    """The optimizer block of the report the window prints now."""
    import app.amp_report_pdf as report
    import app.report_options_dialog as options

    sent: Dict[str, str] = {}
    monkeypatch.setattr(options, "ask_report_options", lambda *_a, **_k: options.ReportOptions(
        sections={"amp_results", "amp_plot_pareto"}, language="en"))
    monkeypatch.setattr("app.main_window.QFileDialog.getSaveFileName",
                        staticmethod(lambda *_a, **_k: (str(tmp_path / "stage.pdf"), "")))
    monkeypatch.setattr("app.main_window.QMessageBox.information",
                        staticmethod(lambda *_a, **_k: None))
    monkeypatch.setattr("app.export_manager.render_plot_pixmap", lambda _plot: "picture")
    monkeypatch.setattr(report, "generate_amp_pdf_report",
                        lambda _path, **asked: sent.update(asked))

    def block(window: MainWindow) -> str:
        window.amplifier.report.export()
        return sent["optimizer_html"]

    return block


def _is_the_best(block: str) -> bool:
    said = {True: t("report.Amp_opt_applied"), False: t("report.Amp_opt_not_applied")}
    (told,) = [best for best, text in said.items() if text in block]
    return told


class TestTheBestPointApplied:

    @pytest.mark.parametrize("circuit", sorted(CIRCUITS))
    def test_the_report_knows_it_in_every_circuit(self, scanned, printed, circuit) -> None:
        """... as closely as the fields of the panel hold it."""
        _optimized(scanned, circuit)
        assert not _is_the_best(printed(scanned))
        scanned.amp_control_panel.optimizer.opt_apply_btn.click()
        assert _is_the_best(printed(scanned))

    @pytest.mark.parametrize("form", CATHODE_FORM_ORDER)
    @pytest.mark.parametrize("circuit", WITH_WINDINGS)
    def test_in_every_form_a_cathode_winding_is_written_in(self, scanned, printed, circuit,
                                                           form) -> None:
        combo = scanned.amp_control_panel.windings.cathode_form_combo
        combo.setCurrentIndex(combo.findData(form))
        _optimized(scanned, circuit)
        scanned.amp_control_panel.optimizer.opt_apply_btn.click()
        assert _is_the_best(printed(scanned))


# what moves a stage off the point: a field of the panel, by how much
_STEPS = {
    "ub_spin": 0.02, "ug1_spin": 0.02, "swing_spin": -5.48,
    "ra_spin": 0.02, "pp_raa_spin": 0.02, "cf_rl_spin": 0.02,
    "windings.ul_tap_spin": 0.2, "windings.cathode_winding_spin": 0.2,
    "xfmr_ra_dc_spin": 0.01, "pp_ra_dc_spin": 0.01, "cf_rk_spin": 0.02,
}
_FIELDS = {
    CIRCUIT_SE: ("ub_spin", "ug1_spin", "swing_spin", "ra_spin"),
    CIRCUIT_SE_XFMR: ("ub_spin", "ug1_spin", "swing_spin", "ra_spin", "windings.ul_tap_spin",
                      "windings.cathode_winding_spin", "xfmr_ra_dc_spin"),
    CIRCUIT_PP: ("ub_spin", "ug1_spin", "swing_spin", "pp_raa_spin", "windings.ul_tap_spin",
                 "windings.cathode_winding_spin", "pp_ra_dc_spin"),
    CIRCUIT_CF: ("ub_spin", "ug1_spin", "swing_spin", "cf_rl_spin", "cf_rk_spin"),
}


class TestAStageMovedOffIt:

    @pytest.mark.parametrize("circuit", sorted(CIRCUITS))
    def test_by_any_of_its_fields(self, scanned, printed, circuit) -> None:
        """... the drive among them: found at 6.5 V, it was "the best point" at
        1.0; back in its place the stage is the point again."""
        _optimized(scanned, circuit)
        panel = scanned.amp_control_panel
        panel.optimizer.opt_apply_btn.click()
        still = []
        for name in _FIELDS[circuit]:
            field = attrgetter(name)(panel)
            held = field.value()
            field.setValue(held + _STEPS[name])
            assert field.value() != held, name
            if _is_the_best(printed(scanned)):
                still.append(name)
            field.setValue(held)
        assert still == []
        assert _is_the_best(printed(scanned))

    def test_by_the_screen_voltage(self, scanned, printed) -> None:
        _optimized(scanned, CIRCUIT_SE)
        scanned.amp_control_panel.optimizer.opt_apply_btn.click()
        combo = scanned.ug2_calc_combo
        combo.setCurrentIndex(combo.findText(f"{OTHER_SCREEN:g}"))
        assert not _is_the_best(printed(scanned))

    def test_by_a_resistor_before_the_screen(self, scanned, printed) -> None:
        """The optimizer computes no such stage."""
        _optimized(scanned, CIRCUIT_SE)
        scanned.amp_control_panel.optimizer.opt_apply_btn.click()
        scanned.amp_control_panel.screen_resistor_spin.setValue(1.0)
        assert not _is_the_best(printed(scanned))

    def test_a_point_of_another_circuit_is_not_it(self, scanned) -> None:
        """(A result does not outlive the circuit it is of; a run asked of
        the panel for another one is held by nothing on it.)"""
        best = _optimized(scanned, CIRCUIT_SE)
        panel = scanned.amp_control_panel
        panel.optimizer.opt_apply_btn.click()
        run = scanned.amplifier.optimizer.asked
        assert panel.holds_point(best, run)
        assert not panel.holds_point(best, dataclasses.replace(run, circuit=CIRCUIT_SE_XFMR))


class TestTheLoadHasTheNameOfItsCircuit:

    @pytest.mark.parametrize("circuit", sorted(CIRCUITS))
    def test_wherever_a_point_is_told(self, scanned, printed, circuit) -> None:
        """In the status of the run, of the point applied, in the note of the
        plot and in the table of the report."""
        best = _optimized(scanned, circuit)
        panel, tab = scanned.amp_control_panel, scanned.amplifier_tab
        named = f"  {LOAD_NAMES[circuit]}={best.ra:.2f}kΩ"
        assert named in "\n".join(lines_drawn(panel.optimizer.opt_status_label))
        panel.optimizer.opt_apply_btn.click()
        assert named in lines_drawn(panel.optimizer.opt_status_label)[-1]
        shown: List[str] = []
        tab.pareto_plot.readout.show_at = lambda _x, _y, html: shown.append(html)
        box = tab.pareto_plot.getViewBox()
        tab.pareto_plot.on_mouse_moved(box.mapViewToScene(box.viewRect().center()))
        assert named in shown[0]
        assert f"<th>{LOAD_NAMES[circuit]}, kΩ</th>" in printed(scanned)

    def test_every_circuit_is_here(self) -> None:
        assert set(LOAD_NAMES) == set(_FIELDS) == set(CIRCUITS)


class TestTheWarningsOfARunLeaveWithItsResult:

    @pytest.fixture
    def told(self, scanned) -> MainWindow:
        _optimized(scanned, CIRCUIT_SE, warning=OPT_WARN_MIN_THD_NO_POWER_FLOOR)
        said = t(f"amp.opt_warn_{OPT_WARN_MIN_THD_NO_POWER_FLOOR}")
        assert scanned.warning_indicator.told["optimizer"] == [said]
        return scanned

    def test_they_stay_with_it(self, told) -> None:
        told.amp_control_panel.optimizer.opt_apply_btn.click()
        told.plot_mgr.render_all()
        assert "optimizer" in told.warning_indicator.told

    @pytest.mark.parametrize("left", ["another circuit", "no data", "another run"])
    def test_and_go_when_it_does(self, told, left, monkeypatch) -> None:
        panel = told.amp_control_panel
        if left == "another circuit":
            panel.circuit_combo.setCurrentIndex(panel.circuit_combo.findData(CIRCUIT_CF))
        elif left == "no data":
            told.plot_mgr.clear_all()
        else:
            from unittest.mock import MagicMock
            monkeypatch.setattr("app.optimize_worker.OptimizeWorker", MagicMock())
            told.amplifier.optimizer.run()
        assert told.amplifier.optimizer.result is None
        assert "optimizer" not in told.warning_indicator.told
        said = t(f"amp.opt_warn_{OPT_WARN_MIN_THD_NO_POWER_FLOOR}")
        assert told.warning_indicator.isHidden() or said not in told.warning_indicator.toolTip()
