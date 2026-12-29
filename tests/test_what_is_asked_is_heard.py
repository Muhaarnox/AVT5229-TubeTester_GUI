"""What the window is asked is heard, and by the one it is for.

The tests call by its name what a button leads to, and hand a signal on by
themselves. A button connected to nothing, or to the work of its neighbour, went
unnoticed by them all - "Reset the channel" and "Reset all" of the calibration
stand side by side -, and so did a thread whose "failed" nobody listened to.
"""
from __future__ import annotations

from operator import attrgetter
from typing import Any, Callable, Dict, Iterator, List, Set, Tuple
from unittest.mock import MagicMock

import pytest
from PySide6.QtCore import QMetaMethod, QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import QAbstractButton, QPushButton, QToolButton, QWidget

from app import health_run, scan_controller, srk_widget
from app.amplifier_controller import AmplifierController
from app.calibration_tab import CalibrationTab
from app.import_controller import ImportController
from app.main_window import MainWindow
from app.manual_tab import ManualTab
from app.plot_manager import PlotManager
from app.plots_export import ExportOfThePlots
from app.saved_by_hand import SavedByHand
from app.scan_settings_file import ScanSettingsFile
from app.warning_sign import WarningSign
from app.working_line import WorkingLineController
from i18n_setup import t
from lm19.app_config import AppConfig
from lm19.calibration import CalibrationData
from lm19.config import find_lamp, load_lamps
from lm19.scan import ScanRange, ScanSettings
from tests._health_rig import make_health_tab
from tests._idle_workers import IdleWorker, idle
from tests._main_window import main_window, menu_items

pytestmark = pytest.mark.smoke_ui

# What the buttons of a tab lead to.
CALIBRATION = {
    "wizard_btn": "_start_wizard", "reset_sel_btn": "_reset_one", "reset_all_btn": "_reset_all", "save_btn": "_save",
    "discard_btn": "_discard", "apply_btn": "_apply_manual", "reset_one_btn": "_reset_one",
    "test_set_btn": "_set_test_value", "test_raw_btn": "_set_test_value_raw"}
MANUAL = {
    "an_set_btn": "_set_an", "apply_all_btn": "_apply_all", "read_all_btn": "_read_all", "load_lamp_btn": "_load_from_lamp",
    "reset_hv_btn": "_reset_hv", "reset_all_btn": "_reset_all", "take_point_btn": "_take_point",
    "add_to_plot_btn": "_add_to_main_plot", "clear_points_btn": "_clear_points",
    "copy_points_btn": "_copy_points_to_clipboard", "save_btn": "_save"}
# (these send the figure of their field: test_auto_sends_what_the_user_changed.py)
SEND_A_FIELD = {"ua_btn", "ug1_btn", "ug2_btn", "uh_btn", "ih_btn"}
MEASURE = {
    "reset_all_btn": "_on_reset_all_clicked", "refresh_ports_btn": "_refresh_ports", "test_port_btn": "_check_com",
    "connect_btn": "_toggle_connection", "simulator_btn": "_open_simulator_panel", "clear_plot_btn": "_clear_all_plots",
    "ia_max_auto_btn": "_auto_ia_axis", "ua_auto_btn": "_auto_ua_axis", "model_btn": "_show_model_dialog",
    "plot_style_btn": "_show_plot_style", "preheat_start_btn": "_start_preheat", "preheat_stop_btn": "_stop_preheat",
    "measure_srk_btn": "_measure_srk", "show_srk_points_btn": "_show_srk_results", "run_btn": "_run_scan",
    "stop_btn": "_stop_scan"}
OF_THE_WINDOW: List[Tuple[type, Callable[[MainWindow], QWidget], Dict[str, str]]] = [
    (CalibrationTab, lambda window: window.calibration_tab, CALIBRATION),
    (ManualTab, lambda window: window.manual_tab, MANUAL), (MainWindow, lambda window: window, MEASURE)]
# ... and the items of the menus, by the keys of their texts.
MENUS: Dict[str, Tuple[type, str]] = {
    "menu.Reload_lamp_config": (MainWindow, "_load_lamps"), "msg.Op_calculator": (MainWindow, "_show_op_calculator"),
    "msg.Export_PDF": (ExportOfThePlots, "pdf"), "msg.Spice_export": (ExportOfThePlots, "spice"),
    "csv.Export_CSV": (ExportOfThePlots, "csv"), "menu.Export_uTracer": (ExportOfThePlots, "utd"),
    "menu.Import_uTracer": (ImportController, "import_utracer"), "menu.Import_CSV": (ImportController, "import_csv"),
    "menu.Import_CurveTraceData": (ImportController, "import_curvetracedata"),
    "menu.Import_eTracer": (ImportController, "import_etracer"),
    "menu.Load_scan_settings": (ScanSettingsFile, "load"), "menu.Save_scan_settings": (ScanSettingsFile, "save")}
# Who follows a control of the window that is turned, and the controls.
FOLLOWED: Dict[Tuple[type, str], Tuple[str, ...]] = {
    (PlotManager, "on_plot_tab_changed"): ("plot_tabs.currentChanged",),
    (PlotManager, "render_curves_only"): ("curves_y_combo.currentIndexChanged", "curves_x_combo.currentIndexChanged"),
    (PlotManager, "on_display_filter_changed"): ("lamp_display_combo.selectionChanged",),
    (PlotManager, "on_calc_series_changed"): ("lamp_calc_combo.currentIndexChanged",),
    (PlotManager, "on_ug2_display_changed"): ("ug2_display_combo.selectionChanged",),
    (PlotManager, "on_ug2_calc_changed"): ("ug2_calc_combo.currentIndexChanged",),
    (PlotManager, "on_ua_display_changed"): ("transfer_ua_combo.selectionChanged",),
    (PlotManager, "on_transfer_view_changed"): ("transfer_view_combo.currentIndexChanged",),
    (PlotManager, "on_supply_changed"): ("amp_control_panel.ub_spin.valueChanged",),
    (MainWindow, "_rerender_line_plots"): (
        "plot_line_width.valueChanged", "overlay_pen_style.currentIndexChanged", "series_markers_cb.toggled",
        "series_marker_size.valueChanged", "ug2_mode_series.toggled"),
    (MainWindow, "_rerender_2d_pa"): (
        "pa_max_cb.toggled", "pa_max_input.valueChanged", "pg2_max_cb.toggled", "pg2_max_input.valueChanged"),
    (MainWindow, "_rerender_2d"): (
        "ua_max_cb.toggled", "ua_max_input.valueChanged", "ia_max_limit_cb.toggled", "ia_max_limit_input.valueChanged"),
    (MainWindow, "_update_ia_axis"): ("ia_max_input.valueChanged",),
    (MainWindow, "_on_right_heatmap_changed"): ("right_heatmap_combo.currentIndexChanged",),
    (MainWindow, "_on_heatmap_colormap_changed"): ("heatmap_cmap_combo.currentIndexChanged",),
    (MainWindow, "_on_heatmap_lock_toggled"): ("heatmap_lock_cb.toggled",),
    (MainWindow, "_toggle_legend"): ("legend_toggle_btn.clicked",),
    (WorkingLineController, "set_visible"): ("load_line_cb.toggled",),
    (AmplifierController, "show_load_sweep"): ("ra_sweep_btn.clicked",),
    (MainWindow, "_apply_lamp"): ("lamp_combo.currentTextChanged",),
    (MainWindow, "_another_id_was_typed"): ("lamp_id_edit.textChanged",),
    (MainWindow, "_on_anode_changed"): ("anode_group.idClicked",),
    (MainWindow, "_on_uh_changed"): ("uh_input.valueChanged",),
    (MainWindow, "_on_ih_changed"): ("ih_input.valueChanged",),
    (MainWindow, "_on_ug2_scan_mode_changed"): ("ug2_scan_mode_group.idClicked",),
    (MainWindow, "_show_the_size_of_the_scan"): (
        "ua_start.valueChanged", "ua_stop.valueChanged", "ua_step.valueChanged", "ug1_start.valueChanged",
        "ug1_stop.valueChanged", "ug1_step.valueChanged", "ug2_start.valueChanged", "ug2_stop.valueChanged",
        "ug2_step.valueChanged", "ia_samples_spin.valueChanged", "ug2_track_radio.toggled", "refine_cb.toggled"),
    (MainWindow, "_redraw_the_zone"): ("zone_ua_min.valueChanged", "zone_ua_max.valueChanged"),
    (MainWindow, "_toggle_trace"): ("trace_checkbox.stateChanged",),
    (SavedByHand, "save_what_is_chosen"): ("save_manual_btn.clicked",),
    (WarningSign, "_show_them_all"): ("warning_indicator.clicked",),
}
# What a control says when it is turned.
SAYS: Dict[str, Tuple[object, ...]] = {
    "valueChanged": (1,), "currentIndexChanged": (0,), "currentChanged": (0,), "currentTextChanged": ("EL84",),
    "textChanged": ("A7",), "toggled": (True,), "stateChanged": (2,), "idClicked": (1,), "clicked": (),
    "selectionChanged": ()}


@pytest.fixture
def went(monkeypatch: pytest.MonkeyPatch) -> List[str]:
    """What has been called of all that is named above, instead of doing it."""
    called: List[str] = []
    named = {(owner, method) for owner, _part, leads in OF_THE_WINDOW for method in leads.values()}
    for owner, method in {*named, *MENUS.values(), *FOLLOWED} - {(MainWindow, "_load_lamps")}:
        monkeypatch.setattr(owner, method, lambda _self, *_said, _name=method: called.append(_name))
    # (a window is not built without its lamps)
    load = MainWindow._load_lamps
    monkeypatch.setattr(MainWindow, "_load_lamps", lambda self, *_said: (called.append("_load_lamps"), load(self)))
    return called


@pytest.fixture
def deaf(went: List[str]) -> Iterator[MainWindow]:
    """A window whose buttons do nothing but say where they lead."""
    with main_window() as built:
        went.clear()
        yield built


def test_each_leads_to_its_own(deaf: MainWindow, went: List[str]) -> None:
    for _owner, part, leads in OF_THE_WINDOW:
        for name, method in leads.items():
            button = getattr(part(deaf), name)
            button.setEnabled(True)
            button.click()
            assert went == [method], name
            went.clear()


def test_so_does_each_item_of_the_menus(deaf: MainWindow, went: List[str]) -> None:
    led: Dict[str, List[str]] = {}
    for item in menu_items(deaf.menuBar()):
        item.trigger()
        led[item.text()] = list(went)
        went.clear()
    assert led == {t(key): [method] for key, (_owner, method) in MENUS.items()}


def test_and_each_control_that_is_turned(deaf: MainWindow, went: List[str]) -> None:
    for (_owner, method), controls in FOLLOWED.items():
        for signal in controls:
            attrgetter(signal)(deaf).emit(*SAYS[signal.rpartition(".")[2]])
            assert method in went, signal
            went.clear()


def test_those_are_all_the_controls_the_window_follows(window: MainWindow) -> None:
    followed: Set[str] = {
        f"{name}.{signal}" for name, control in vars(window).items() if isinstance(control, QObject)
        for signal in SAYS if hasattr(control, signal)
        and control.isSignalConnected(QMetaMethod.fromSignal(getattr(control, signal)))}
    named = {signal for controls in FOLLOWED.values() for signal in controls if signal.count(".") == 1}
    assert followed == named | {f"{name}.clicked" for name in MEASURE}


def test_a_limit_is_typed_in_when_its_switch_is_on(window: MainWindow) -> None:
    for switch, field in (("pa_max_cb", "pa_max_input"), ("pg2_max_cb", "pg2_max_input"), ("ua_max_cb", "ua_max_input"),
                          ("ia_max_limit_cb", "ia_max_limit_input"), ("load_line_cb", "ra_sweep_btn")):
        for on in (True, False):
            getattr(window, switch).setChecked(on)
            assert getattr(window, field).isEnabled() is on, switch


def test_a_list_of_quantities_explains_the_one_chosen_in_it(window: MainWindow) -> None:
    for combo in (window.curves_y_combo, window.curves_x_combo):
        told = []
        for index in range(combo.count()):
            combo.setCurrentIndex(index)
            told.append(combo.toolTip())
        assert told == [combo.itemData(index, Qt.ItemDataRole.ToolTipRole) for index in range(combo.count())]
        assert len(set(told)) == combo.count() > 2


@pytest.mark.parametrize("part, named", [
    (lambda window: window.calibration_tab, set(CALIBRATION)),
    (lambda window: window.manual_tab, {*MANUAL, *SEND_A_FIELD})], ids=["Calibration", "Manual"])
def test_those_are_all_the_buttons_of_a_tab(
        window: MainWindow, part: Callable[[MainWindow], QWidget], named: set) -> None:
    assert {name for name, value in vars(part(window)).items() if isinstance(value, QPushButton)} == named


def _is_heard(button: QAbstractButton) -> bool:
    return (button.group() is not None or isinstance(button, QToolButton) and button.menu() is not None
            or any(button.isSignalConnected(QMetaMethod.fromSignal(getattr(button, name)))
                   for name in ("clicked", "pressed", "released", "toggled")))


def test_none_of_the_window_leads_nowhere(window: MainWindow) -> None:
    pressed = [button for kind in (QPushButton, QToolButton) for button in window.findChildren(kind)]
    assert len(pressed) > 60
    assert [(type(button.parent()).__name__, button.text()) for button in pressed if not _is_heard(button)] == []


# ── the signals of the parts of the window ─────────────────────────────

def _signals_of(kind: type) -> List[str]:
    """The signals a class of the program has beside those of the library."""
    return [name for owner in kind.__mro__ if owner.__module__.startswith("app.")
            for name, value in vars(owner).items() if isinstance(value, Signal)]


# Said by every one of a kind, and heard where somebody waits for it: Enter in a
# field that sends at once, a double click on a tube that is being picked.
HEARD_WHERE_IT_IS_NEEDED = {("NumberField", "entered"), ("TubeBrowser", "row_activated")}


def test_no_part_of_the_window_speaks_to_nobody(window: MainWindow) -> None:
    speak = [part for part in window.findChildren(QObject) if _signals_of(type(part))]
    assert len({type(part) for part in speak}) > 10
    unheard = {(type(part).__name__, name) for part in speak for name in _signals_of(type(part))
               if not part.isSignalConnected(QMetaMethod.fromSignal(getattr(part, name)))}
    assert unheard == HEARD_WHERE_IT_IS_NEEDED


def test_no_clock_of_the_window_goes_off_for_nothing(window: MainWindow) -> None:
    clocks = window.findChildren(QTimer)
    assert len(clocks) > 5
    assert [type(clock.parent()).__name__ for clock in clocks
            if not clock.isSignalConnected(QMetaMethod.fromSignal(clock.timeout))] == []


# ── the threads ────────────────────────────────────────────────────────

def _of_a_health_test() -> Tuple[IdleWorker, QObject]:
    tab, lamp = make_health_tab(lamps=load_lamps(), tube_type="EL84", lamp_id="L1"), find_lamp(load_lamps(), "EL84")
    tab._launch_health_worker(MagicMock(), lamp, "L1", "", {})
    return tab.run.worker, tab.run


def _of_a_scan() -> Tuple[IdleWorker, QObject]:
    controller = scan_controller.ScanController(AppConfig())
    one = ScanRange(100.0, 100.0, 0.0)
    controller.start_scan(MagicMock(), ScanSettings(ua=one, ug1=ScanRange(-8.0, -8.0, 0.0), ug2=one, uh=6.3, ih=0.0,
                                                    calibration=CalibrationData()))
    return controller.scan_worker, controller


def _of_a_warm_up() -> Tuple[IdleWorker, QObject]:
    controller = scan_controller.ScanController(AppConfig())
    controller.start_preheat(MagicMock(), 6.3, 0.0, 20)
    return controller.preheat_worker, controller


def _of_a_reset() -> Tuple[IdleWorker, QObject]:
    controller = scan_controller.ScanController(AppConfig())
    controller.reset_outputs(MagicMock(**{"is_open.return_value": True}))
    return controller.reset_worker, controller


def _of_s_r_and_k() -> Tuple[IdleWorker, QObject]:
    controller = srk_widget.SrkController()
    controller.measure(MagicMock(**{"is_open.return_value": True}), dict(
        ua_min=200.0, ua_max=250.0, ug1_min=-8.0, ug1_max=-7.0, ug2=250.0, ug2_track_ua=False), AppConfig(),
        CalibrationData(), False, 0.0, 1, is_triode=False)
    return controller.worker, controller


THREADS: Dict[str, Tuple[Any, str, Callable[[], Tuple[IdleWorker, QObject]]]] = {
    "a Health test": (health_run, "HealthWorker", _of_a_health_test),
    "a scan": (scan_controller, "ScanWorker", _of_a_scan),
    "a warm-up": (scan_controller, "PreheatWorker", _of_a_warm_up),
    "a reset": (scan_controller, "ResetWorker", _of_a_reset),
    "S/R/K": (srk_widget, "SrkWorker", _of_s_r_and_k),
}


@pytest.mark.parametrize("what", THREADS)
def test_every_word_of_a_thread_is_heard(qapp: Any, monkeypatch: pytest.MonkeyPatch, what: str) -> None:
    module, kind, begin = THREADS[what]
    monkeypatch.setattr(module, kind, idle(getattr(module, kind)))
    worker, _owner = begin()            # (whoever has started it is there to hear it)
    assert worker.start.called and len(worker.signals) > 2
    assert [name for name in worker.signals if not getattr(worker, name).connect.called] == []
