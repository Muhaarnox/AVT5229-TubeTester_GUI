"""The main window of the program for the tests: whole, or only the part a
tool of it reads."""
from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterator, List, Optional, Sequence
from unittest.mock import MagicMock, patch

import pytest

from app.hw_ownership import (
    HW_BUSY_HEALTH,
    HW_BUSY_PREHEAT,
    HW_BUSY_RESET,
    HW_BUSY_SCAN,
    HW_BUSY_SRK,
)
from lm19.constants import UG2_CLUSTER_THR

if TYPE_CHECKING:
    from PySide6.QtGui import QAction
    from PySide6.QtWidgets import QLabel, QMenuBar

    from app.amplifier_controller import AmplifierController
    from app.main_window import MainWindow
    from app.plots_export import ExportOfThePlots
    from lm19.amp_engine import AmpParams, AmplifierEngine

# The ports the window offers. They are names: nobody answers at them.
PORT_NAMES = ("COM1", "COM2")


@contextmanager
def main_window(ports: Sequence[str] = PORT_NAMES, lamp_id: str = "L1") -> Iterator["MainWindow"]:
    """A window with these ports to choose from, closed at the end. The lamp has
    been given an ID: without one ("") every measurement begins with a question."""
    from app.main_window import MainWindow

    with patch("app.main_window.list_ports.comports",
               lambda: [SimpleNamespace(device=name) for name in ports]):
        built = MainWindow()
        if lamp_id:
            for panel in (built.lamp_panel, built.health_tab.lamp_panel):
                panel.lamp_id_edit.setText(lamp_id)
        try:
            yield built
        finally:
            # whatever the test left running, on a tester that is often a mock
            # and cannot say what it holds: nobody is here to answer (what the
            # window asks, does and says when it closes has tests of its own)
            with patch.object(built, "_may_close", lambda: True), \
                    patch.object(built.calibration_tab, "prompt_save_if_dirty", lambda: True), \
                    patch.object(built, "_emergency_zero_outputs", lambda *_a, **_k: []), \
                    patch.object(built, "_tell_what_stays_live", lambda: None):
                built.close()


def menu_items(menubar: "QMenuBar") -> Iterator["QAction"]:
    """Every item of the menus, and of the menus within them. Each is to be
    used as it comes: the wrappers PySide6 hands out for what is reached this
    way are invalid once the walk is over, even when they are kept."""
    for top_act in menubar.actions():
        menu = top_act.menu()
        if menu is None:
            continue
        for act in menu.actions():
            sub = act.menu()
            for leaf in (sub.actions() if sub is not None else [act]):
                if not leaf.isSeparator():
                    yield leaf


def trigger_menu_action(menubar: "QMenuBar", text: str) -> bool:
    """Trigger the item of the menus named *text*; whether there is one."""
    for item in menu_items(menubar):
        if item.text() == text:
            item.trigger()
            return True
    return False


# ── who drives the tester ──

def _running() -> MagicMock:
    worker = MagicMock()
    worker.isRunning.return_value = True
    return worker


def _scan(window: "MainWindow") -> None:
    # as a scan runs: the flag of the controller and its live thread
    window.scan_ctrl.scan_in_progress = True
    window.scan_ctrl._scan_worker = _running()


def _preheat(window: "MainWindow") -> None:
    window.scan_ctrl._preheat_worker = _running()


def _reset(window: "MainWindow") -> None:
    window.scan_ctrl._reset_worker = _running()


def _srk(window: "MainWindow") -> None:
    window.srk.worker = _running()


def _health(window: "MainWindow") -> None:
    window.health_tab.run.worker = _running()


# The token of an owner, and how it is made to run in a real window.
MAKE_BUSY: Dict[str, Callable[["MainWindow"], None]] = {
    HW_BUSY_SCAN: _scan, HW_BUSY_PREHEAT: _preheat, HW_BUSY_RESET: _reset,
    HW_BUSY_SRK: _srk, HW_BUSY_HEALTH: _health,
}


def let_the_tester_go(window: "MainWindow") -> None:
    """Every owner of it is done."""
    window.scan_ctrl.scan_in_progress = False
    window.scan_ctrl._scan_worker = None
    window.scan_ctrl._preheat_worker = None
    window.scan_ctrl._reset_worker = None
    window.srk.worker = None
    window.health_tab.run.worker = None


def half_window(**parts: Any) -> "MainWindow":
    """A window that was never built: it holds the parts it is handed and
    nothing else."""
    from app.main_window import MainWindow

    from app.status_line import StatusLine

    window = MainWindow.__new__(MainWindow)
    if "status_label" in parts:
        parts = {"_line": StatusLine(parts["status_label"]), **parts}
    for name, part in parts.items():
        setattr(window, name, part)
    return window


def panel_of_controls() -> MagicMock:
    """The panel of the amplifier tab as its owner needs it: its answers are
    whatever a test says, the button whose signals are held is a button."""
    from PySide6.QtWidgets import QPushButton

    return MagicMock(optimizer=MagicMock(opt_pareto_btn=QPushButton()))


def idle_renderer(ug2_cluster_thr: float = UG2_CLUSTER_THR) -> SimpleNamespace:
    """What the owner of the amplifier tab asks of whatever draws the plots: how
    far apart two screen levels stand, and what the lists leave - every curve."""
    return SimpleNamespace(ug2_cluster_thr=ug2_cluster_thr, keeps_curves=lambda _series, _level: True)


def amplifier_of(**parts: Any) -> "AmplifierController":
    """What owns the amplifier tab, over the parts a window would hand it
    (``AmplifierParts``); those a test does not name hold nothing. Nothing is
    drawn, the line of the 2D plot among it."""
    from PySide6.QtWidgets import QComboBox, QLabel

    from app.amplifier_controller import AmplifierController, AmplifierParts
    from app.status_line import StatusLine
    from lm19.amp_engine import AmplifierEngine
    from lm19.app_config import AppConfig

    plots = SimpleNamespace(
        points=[], series_models={}, series_labels={}, renderer=idle_renderer(), ug2_calc_level=lambda: None)
    with patch("app.amplifier_controller.WorkingLineController"):
        return AmplifierController(AmplifierParts(**{
            "window": None, "panel": panel_of_controls(), "tab": MagicMock(),
            "engine": AmplifierEngine(), "plots": plots, "plot": None, "line_info": None,
            "screen_levels": QComboBox(), "config": AppConfig(), "status": StatusLine(QLabel()),
            "filled": None, "lamps": lambda: [], "chosen_tube": lambda: "",
            "scan_in_progress": lambda: False, "warn": lambda _category, _warnings: None,
            "records": None, **parts}))


def exports_of(plots: Any, **parts: Any) -> "ExportOfThePlots":
    """File -> Export of a window with these ``plots``; the parts a test does
    not name hold nothing."""
    from app.plot_records import RecordsOfThePlots
    from app.plots_export import ExportOfThePlots
    from lm19.amp_engine import AmpParams
    from lm19.app_config import AppConfig
    from lm19.config import load_lamps
    from lm19.constants import TOPOLOGY_PENTODE

    stage = SimpleNamespace(as_analysed=AmpParams, half_swing=lambda _params: None,
                            engine=SimpleNamespace(self_bias_ohm=lambda _params: None))
    records = RecordsOfThePlots(plots, MagicMock(srk_results=[]), labels_of_the_run=dict, labels_of_the_next=dict)
    return ExportOfThePlots(**{
        "window": None, "plots": plots, "records": records, "stage": stage, "line": None,
        "config": AppConfig(), "pictures": (None, None), "lamps": load_lamps, "chosen_tube": lambda: "",
        "mode_of_the_next_run": lambda: TOPOLOGY_PENTODE, "name_of_the_run": lambda: "", **parts})


def window_of_tools(engine: "AmplifierEngine", params: "AmpParams", *,
                    screen: Optional[float] = None, **parts: Any) -> "AmplifierController":
    """Of a window what the tools of the amplifier tab read: the engine, the
    panel standing at ``params``, the level ``screen`` of the list of screens.
    What a tool finds is not analysed."""
    from lm19.optimizer import OptimizerConstraints

    host = amplifier_of(engine=engine, **parts)
    host.panel.params_snapshot.return_value = params
    host.panel.optimizer_constraints.return_value = OptimizerConstraints(circuit=params.circuit)
    host.stage.plots.ug2_calc_level = lambda: screen
    host.update = lambda: None
    return host


def stages_auto_q_weighs(monkeypatch: pytest.MonkeyPatch, host: "AmplifierController") -> List[Any]:
    """The stage models of the rest points the button weighs."""
    from lm19 import amp_figures
    from tests._fixtures import calls_of

    figured = [calls_of(monkeypatch, amp_figures, solver) for solver in (
        "single_ended_figures", "compute_distortion_dft_pp", "compute_distortion_chebyshev_pp_model")]
    host.auto_q()
    return [call["model"] for calls in figured for call in calls]


def lines_drawn(label: "QLabel") -> List[str]:
    """The lines of a label as they stand on the screen: the ends of the lines
    of a plain text are spaces to a label that draws rich text."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QTextDocument

    form, text = label.textFormat(), label.text()
    document = QTextDocument()
    if form == Qt.TextFormat.RichText or (
            form == Qt.TextFormat.AutoText and Qt.mightBeRichText(text)):
        document.setHtml(text)
    else:
        document.setPlainText(text)
    return [line.replace(chr(0xA0), " ") for line in document.toPlainText().split("\n")]


def started_by_the_button(window: "MainWindow",
                          monkeypatch: pytest.MonkeyPatch) -> Dict[str, Any]:
    """What a run of the optimizer is handed when its button is pressed (the
    section it stands in is opened first). Nothing runs."""
    from app import optimize_worker

    handed: Dict[str, Any] = {}

    def worker(**asked: Any) -> MagicMock:
        handed.update(asked)
        return MagicMock(isRunning=lambda: False)

    monkeypatch.setattr(optimize_worker, "OptimizeWorker", worker)
    panel = window.amp_control_panel
    panel.optimizer.setChecked(True)
    panel.optimizer.opt_run_btn.click()
    assert handed, panel.optimizer.opt_status_label.text()
    return handed


def window_after_a_run(**parts: Any) -> "AmplifierController":
    """Of a window its amplifier tab, whose optimizer ends a run of the stage
    that stands on the panel."""
    from lm19.amp_engine import AmpParams
    from lm19.optimizer import OptimizerConstraints

    panel = panel_of_controls()
    panel.params_snapshot.return_value = AmpParams()
    panel.optimizer_constraints.return_value = OptimizerConstraints()
    panel.ub_spin.value.return_value = 250.0
    host = amplifier_of(**{"panel": panel, **parts})
    host.optimizer.request = host.optimizer.request_key()
    host.optimizer.asked_now = OptimizerConstraints()
    return host
