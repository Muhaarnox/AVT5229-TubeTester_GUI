"""The amplifier tab is worked by one owner (``AmplifierController``).

Every button of the panel and every click on the plots of the tab reaches the
tool it is for, and nothing they ask goes unheard. The card of a tube goes into
the stage when there is nothing to compute it on, and waits until then.
"""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List, Tuple
from unittest.mock import MagicMock

import pytest
from PySide6.QtCore import QMetaMethod, QObject, Signal
from PySide6.QtWidgets import QApplication, QComboBox

from app.amp_control_panel import AmpControlPanel
from app.amp_optimizer_section import OptimizerSection
from app.amp_report_export import ReportOfTheStage
from app.amplifier_controller import AmplifierController
from app.amplifier_tab import AmplifierTab
from app.main_window import MainWindow
from app.optimize_controller import OptimizerOfTheStage
from app.stage_card import CardOfTheStage
from app.stage_verifier import StageVerifier
from app.widget_factory import FilledFields
from lm19.config import LampConfig, find_lamp, load_lamps
from lm19.optimizer import OptPoint
from lm19.tube_sim import quick_pentode
from tests._main_window import amplifier_of, idle_renderer

pytestmark = pytest.mark.usefixtures("qapp")

# ── module local constants ──
CHOSEN, SCANNED, LOADED = "EL84", "EL34", "GU-29"
SCREEN_V = 250.0
A_LOAD_KOHM = 7.3
A_POINT = OptPoint(ub=250.0, ug2=0.0, ug1=-6.0, ra=6.0, thd=1.5, hd2=1.5, hd3=0.2, pout_mw=1800.0,
                   pa_mw=2750.0, ia_0=11.0, ua_0=250.0, amp_class="A", max_swing=4.0, half_swing=3.0)
# What asks for something: by a signal of the panel, a button of it or a signal
# of the tab — whose method answers it, and what it is handed.
OF_THE_PANEL = {
    "settings_changed": (AmplifierController, "update"),
    "auto_q_requested": (AmplifierController, "auto_q"),
    "ra_optimize_requested": (AmplifierController, "optimize_ra"),
    "export_pdf_requested": (ReportOfTheStage, "export"),
    "verify_requested": (StageVerifier, "start"),
    "verify_cancel_requested": (StageVerifier, "cancel"),
}
OF_THE_OPTIMIZER = {
    "optimize_requested": (OptimizerOfTheStage, "run"),
    "optimizer_ranges_changed": (OptimizerOfTheStage, "on_ranges_changed"),
    "optimizer_limits_changed": (OptimizerOfTheStage, "drop_the_result_of_another_stage"),
    "optimizer_apply_best": (OptimizerOfTheStage, "apply_best"),
    "optimizer_show_top_n": (OptimizerOfTheStage, "show_top_n"),
}
OF_THE_TAB = {
    "ra_clicked": (AmplifierController, "_take_the_load_clicked", A_LOAD_KOHM),
    "pareto_clicked": (OptimizerOfTheStage, "apply", A_POINT),
}


@pytest.fixture
def heard(monkeypatch: pytest.MonkeyPatch) -> List[Tuple[type, str, tuple]]:
    """Which of the methods above were called, and with what."""
    calls: List[Tuple[type, str, tuple]] = []
    for owner, name, *_handed in [*OF_THE_PANEL.values(), *OF_THE_OPTIMIZER.values(), *OF_THE_TAB.values(),
                                  (OptimizerOfTheStage, "show_the_front"), (OptimizerOfTheStage, "cancel")]:
        monkeypatch.setattr(owner, name, lambda _self, *given, _of=(owner, name): calls.append((*_of, given)))
    return calls


@pytest.fixture
def tab(qapp: QApplication, heard: List) -> Iterator[AmplifierController]:
    """The owner over a real panel and real plots."""
    plots = AmplifierTab()
    yield amplifier_of(panel=AmpControlPanel(), tab=plots)
    plots.close()


def _signals_of(kind: type) -> List[str]:
    return [name for name, value in vars(kind).items() if isinstance(value, Signal)]


class TestWhatIsAskedReachesItsTool:

    @pytest.mark.parametrize("signal", sorted(OF_THE_PANEL))
    def test_of_the_panel(self, tab: AmplifierController, heard: List, signal: str) -> None:
        heard.clear()
        getattr(tab.panel, signal).emit()
        assert heard == [(*OF_THE_PANEL[signal], ())]

    @pytest.mark.parametrize("signal", sorted(OF_THE_OPTIMIZER))
    def test_of_its_section_of_the_optimizer(self, tab: AmplifierController, heard: List, signal: str) -> None:
        getattr(tab.panel.optimizer, signal).emit()
        assert heard == [(*OF_THE_OPTIMIZER[signal], ())]

    @pytest.mark.parametrize("signal", sorted(OF_THE_TAB))
    def test_of_the_plots(self, tab: AmplifierController, heard: List, signal: str) -> None:
        owner, name, handed = OF_THE_TAB[signal]
        getattr(tab.tab, signal).emit(handed)
        assert heard == [(owner, name, (handed,))]

    def test_the_two_buttons_the_optimizer_hears_itself(self, tab: AmplifierController, heard: List) -> None:
        tab.panel.optimizer.setChecked(True)
        heard.clear()
        tab.panel.optimizer.opt_pareto_btn.setChecked(True)
        assert heard == [(OptimizerOfTheStage, "show_the_front", (True,))]
        heard.clear()
        tab.panel.optimizer.opt_cancel_btn.click()
        assert [(owner, name) for owner, name, _given in heard] == [(OptimizerOfTheStage, "cancel")]

    def test_the_tables_above_name_every_signal(self) -> None:
        # (a series chosen is the window's to hear: its plots go over to it)
        assert set(_signals_of(AmpControlPanel)) == {*OF_THE_PANEL, "source_chosen"}
        assert set(_signals_of(OptimizerSection)) == set(OF_THE_OPTIMIZER)
        assert set(_signals_of(AmplifierTab)) == set(OF_THE_TAB)

    def test_nothing_asked_goes_unheard_in_the_window(self, window: MainWindow) -> None:
        def unheard(asker: QObject) -> List[str]:
            return [name for name in _signals_of(type(asker))
                    if not asker.isSignalConnected(QMetaMethod.fromSignal(getattr(asker, name)))]

        panel = window.amp_control_panel
        assert unheard(panel) == unheard(panel.optimizer) == unheard(window.amplifier_tab) == []


class TestTheLineOfThePlotFollowsThePanel:

    def test_a_field_of_the_stage_and_a_level_of_the_screen_move_it(self) -> None:
        levels = QComboBox()
        levels.addItems(["200", "250"])
        owner = amplifier_of(panel=AmpControlPanel(), screen_levels=levels)
        asked_anew = owner.working_line.schedule        # (of a stand-in: nothing is drawn)
        for move in (lambda: owner.panel.ub_spin.stepUp(), lambda: levels.setCurrentIndex(1)):
            asked_anew.reset_mock()
            move()
            assert asked_anew.called


# ── the card of the stage ──

class _Plots(SimpleNamespace):
    """The plots as the card reads them: whose the series are."""

    def __init__(self, tubes: Dict[int, str], scanned: str = "") -> None:
        super().__init__(points=[], series_models={}, series_labels={}, scan_tube_type=scanned,
                         renderer=idle_renderer(), ug2_calc_level=lambda: None,
                         series_tube_type=lambda sid: tubes.get(sid, ""),
                         series_name=lambda sid: f"series {sid}")


def _card(tube: str) -> LampConfig:
    found = find_lamp(load_lamps(), tube)
    assert found is not None, tube
    return found


def _over(tubes: Dict[int, str], *, scanned: str = "", **parts: Any) -> Tuple[CardOfTheStage, AmpControlPanel]:
    """The card of a stage computed on series of ``tubes`` — on nothing with
    none — while ``scanned`` is being scanned."""
    panel = AmpControlPanel()
    owner = amplifier_of(panel=panel, plots=_Plots(tubes, scanned), filled=FilledFields(panel),
                         lamps=load_lamps, chosen_tube=lambda: CHOSEN,
                         scan_in_progress=lambda: bool(scanned), **parts)
    if tubes:
        owner.stage.engine.set_data([{"ua": 100.0, "ug1": -1.0, "ia": 5.0, "series_id": 0}], series_labels={})
    panel.blockSignals(True)            # (nothing is analysed here)
    return owner.card, panel


class TestWhatAnAnalysisLeavesBesideItsFigures:

    def test_the_voltage_of_the_screen_and_what_it_warns_of(self) -> None:
        """The voltage it was made at stands on the panel, its warnings behind
        the sign of the window — and they leave with the data."""
        told: Dict[str, List[str]] = {}
        figures = MagicMock(**{"render.return_value": "the figures", "collect_warnings.return_value": ["a warning"]})
        panel, plots = AmpControlPanel(), _Plots({0: CHOSEN})
        plots.ug2_calc_level = lambda: SCREEN_V
        owner = amplifier_of(panel=panel, tab=figures, plots=plots, filled=FilledFields(panel), lamps=load_lamps,
                             chosen_tube=lambda: CHOSEN, warn=told.__setitem__)
        _model, points = quick_pentode(CHOSEN)
        owner.stage.engine.set_data([dict(point, series_id=0) for point in points], series_labels={0: ""})
        owner.update()
        assert panel.ug2_info_label.text() == f"Ug2={SCREEN_V:.0f}V"
        assert panel.results_label.text() == "the figures" and told["analysis"] == ["a warning"]
        owner.stage.engine.set_data([])
        owner.update()
        assert told["analysis"] == []


class TestTheCardOfATubeChosen:

    def test_goes_into_a_stage_of_nothing(self) -> None:
        card, panel = _over({})
        assert card.take_the_tube_chosen(_card(CHOSEN)) is False
        assert (panel.ub_spin.value(), panel.ug1_spin.value()) == (_card(CHOSEN).ua, _card(CHOSEN).ug1)
        assert panel.pa_max_spin.value() == _card(CHOSEN).pa_max and card.held_to == CHOSEN

    def test_waits_while_the_stage_is_of_another(self) -> None:
        card, panel = _over({0: SCANNED})
        panel.ub_spin.setValue(222.0)
        # (the limits are those of the tube analysed, and new to the panel)
        assert card.take_the_tube_chosen(_card(CHOSEN)) is True
        assert panel.ub_spin.value() == 222.0
        assert panel.pa_max_spin.value() == _card(SCANNED).pa_max and card.held_to == SCANNED
        card.let_the_waiting_one_in()
        assert panel.ub_spin.value() == _card(CHOSEN).ua and card.held_to == CHOSEN
        # ... once
        panel.ub_spin.setValue(222.0)
        card.let_the_waiting_one_in()
        assert panel.ub_spin.value() == 222.0

    @pytest.mark.parametrize("scanned, goes_in", [(SCANNED, False), (CHOSEN, True)])
    def test_waits_for_the_scan_of_another(self, scanned: str, goes_in: bool) -> None:
        """The data of a scan that runs are still to come: the stage is of its
        tube already."""
        card, panel = _over({}, scanned=scanned)
        panel.ub_spin.setValue(222.0)
        card.take_the_tube_chosen(_card(CHOSEN))
        assert panel.ub_spin.value() == 222.0
        card.let_the_waiting_one_in()
        assert (panel.ub_spin.value() == _card(CHOSEN).ua) is goes_in

    def test_takes_its_load_along(self) -> None:
        card, panel = _over({})
        panel.ra_spin.setValue(9.0)
        card.take_the_tube_chosen(_card(LOADED))
        assert panel.ra_spin.value() == _card(LOADED).ra != 9.0
        card.take_the_tube_chosen(_card(CHOSEN))        # (its card gives none)
        assert panel.ra_spin.value() == 9.0


class TestACardReadAnew:

    def test_gives_the_limits_it_has_now(self) -> None:
        cards = {SCANNED: _card(SCANNED), CHOSEN: _card(CHOSEN)}
        card, panel = _over({0: SCANNED})
        card._lamps = lambda: list(cards.values())
        card.hold_the_analysis()
        before = list(cards.values())
        assert card.take_its_changed_card(before) is False
        cards[SCANNED] = dataclasses.replace(cards[SCANNED], pa_max=17.0)
        assert card.take_its_changed_card(before) is True
        assert panel.pa_max_spin.value() == 17.0

    def test_is_read_again_where_the_stage_is_held_to_it(self) -> None:
        card, _panel = _over({0: SCANNED})
        card.hold_the_analysis()
        assert card.hold_the_analysis() is False        # (held to it already)
        card.forget_the_limits_of(CHOSEN)
        assert card.hold_the_analysis() is False
        card.forget_the_limits_of(SCANNED)
        assert card.hold_the_analysis() is True
