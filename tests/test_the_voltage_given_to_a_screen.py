"""A pentode model over a scan that read no voltage of the screen.

The analysis asks the user for one, and from then on the stage stands at it.
Its answer reached the figures and stopped there: the line of the optimizer went
on saying "no screen"; the fields of the screen range stood grey, "changes
nothing", while the run swept 150 to 300 V and offered a point the panel could
not be put on. And where no voltage was given, the report of the stage and its
check in LTspice said "No data. Run a scan" of a scan on the plots.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Tuple

import pytest

import app.amplifier_controller as amplifier_controller
import app.main_window as main_window
from app.main_window import MainWindow
from i18n_setup import t
from lm19.constants import SOURCE_MEASUREMENTS
from lm19.optimizer import OptPoint
from lm19.tube_sim import load_model
from tests._main_window import started_by_the_button

pytestmark = [pytest.mark.smoke_ui]

# ── module local constants ──
GIVEN = 230.0
MODEL_SID = 5
UB, BIAS, SWING = 300.0, -8.0, 3.0


def _scan_without_a_screen() -> List[Dict]:
    model = load_model("EL84")
    return [{"ua": float(ua), "ug1": float(ug1), "series_id": 0,
             "ia": model.ia(float(ua), float(ug1), GIVEN)}
            for ug1 in range(-14, 1, 2) for ua in range(20, 301, 20)]


@pytest.fixture
def shown(window: MainWindow, monkeypatch: pytest.MonkeyPatch,
          ) -> Callable[[Tuple[float, bool]], MainWindow]:
    """The scan on the plots with a pentode model over it, the question of its
    screen voltage answered."""
    def show(answer: Tuple[float, bool]) -> MainWindow:
        monkeypatch.setattr(amplifier_controller, "ask_number", lambda *_asked, **_field: answer)
        panel, plots = window.amp_control_panel, window.plot_mgr
        for field, value in ((panel.ub_spin, UB), (panel.ug1_spin, BIAS),
                             (panel.swing_spin, SWING)):
            field.setValue(value)
        plots.points = _scan_without_a_screen()
        plots.series_models = {MODEL_SID: load_model("EL84")}
        plots.series_model_parents = {MODEL_SID: 0}
        plots.invalidate_cache()
        plots.render_all()
        return window
    return show


class TestTheVoltageGiven:

    def test_is_that_of_the_run_as_well(self, shown, monkeypatch) -> None:
        window = shown((GIVEN, True))
        panel = window.amp_control_panel
        assert panel.opt_mode_label.text() == t(
            "amp.opt_mode_measurements_ug2_fixed", ug2="230")
        # with a range of the supply the run goes over to the model
        panel.optimizer.setChecked(True)
        assert panel.opt_mode_label.text() == t("amp.opt_mode_model_ug2_fixed", ug2="230")
        for field in (panel.optimizer.opt_ug2_min_spin, panel.optimizer.opt_ug2_max_spin):
            assert not field.isEnabled()
            assert field.toolTip() == t("amp.opt_ug2_range_tied_tip")
        started = started_by_the_button(window, monkeypatch)
        assert started["use_model_path"] and started["ug2_filter"] == GIVEN
        assert started["constraints"].ug2_range is None

    def test_the_curves_alone_have_no_screen_to_give_it_to(self, shown, monkeypatch) -> None:
        """The line said "no screen", and the run went at 230 V and named it."""
        window = shown((GIVEN, True))
        panel = window.amp_control_panel
        panel.data_source_combo.set_checked_values([SOURCE_MEASUREMENTS])
        panel.data_source_combo.selectionChanged.emit()         # (as a click does)
        assert panel._selected_sources() == [SOURCE_MEASUREMENTS]
        assert panel.opt_mode_label.text() == t("amp.opt_mode_measurements_no_screen")
        assert "Ug2" not in panel.results_label.text()
        assert started_by_the_button(window, monkeypatch)["ug2_filter"] is None

    def test_a_point_found_at_it_is_one_the_panel_stands_at(self, shown) -> None:
        window = shown((GIVEN, True))
        point = OptPoint(
            ub=UB, ug2=GIVEN, ug1=BIAS, ra=5.0, thd=5.0, hd2=5.0, hd3=0.5, pout_mw=900.0,
            pa_mw=9000.0, ia_0=30.0, ua_0=150.0, amp_class="A", max_swing=SWING, half_swing=SWING)
        window.amplifier.optimizer.apply(point)
        status = window.amp_control_panel.optimizer.opt_status_label.text()
        assert t("amp.opt_point_ug2", ug2="230") in status
        assert t("amp.opt_applied_ug2_missed", ug2="230") not in status


class TestNoVoltageGiven:

    @pytest.mark.parametrize("button", ["export_pdf_btn", "verify_btn"])
    def test_a_report_of_the_stage_says_why_there_is_none(
            self, shown, monkeypatch, button: str) -> None:
        window = shown((0.0, False))
        assert window.amp_control_panel.results_label.text() == t("amp.Needs_Ug2_cancelled")
        said: List[str] = []
        monkeypatch.setattr(main_window.QMessageBox, "warning",
                            lambda _parent, _title, text: said.append(text))
        getattr(window.amp_control_panel, button).click()
        assert said == [t("amp.Needs_Ug2_cancelled")]
