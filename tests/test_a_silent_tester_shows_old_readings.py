"""The live panels while the tester does not answer.

The tester holds its last setpoints whether the wire works or not: with the
voltages up and the wire silent, the figures of the last reading beside a
green "OK" read as "this is how it is now". What was read before stays in
sight, but grey, under a word of why, and nobody says "OK" for a tester
that has not been heard.
"""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List
from unittest.mock import MagicMock

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QLabel, QMessageBox

from app import workers
import app.calibration_tab as calibration_tab_module
from app.connection_manager import ConnectionManager
from app.live_panel import (
    _ERR_FAULT_STYLE,
    _ERR_OK_STYLE,
    _PA_OVER,
    LIVE_LAYOUTS,
    OLD_READING_STYLE,
    LivePanel,
)
from app.main_window import MainWindow
from app.ui_theme import STYLE_ITALIC_PREVIEW, STYLE_MUTED_ITALIC, STYLE_PROGRESS_OLD
from i18n_setup import t
from lm19.app_config import AppConfig
from lm19.calibration import CalibrationData
from lm19.health_events import (
    HEALTH_EVENT_ANODE_SYNC,
    HEALTH_EVENT_LIVE_POINT,
    HEALTH_EVENT_UH80_STABILIZING,
)
from lm19.label_formats import NO_VALUE, WARNING_MARK
from lm19.scan.events import ASKS_ABOUT_THE_LINK, ScanQuestion
from lm19.protocol import (
    ERR_FLAGS,
    ERR_OVERIA,
    ERR_OVERTE,
    Snapshot,
    encode_ih,
    encode_ug1,
    encode_uh,
)
from tests._fake_device import FreeWire

NO_ANSWER, DISCONNECTED = "live.No_answer_tag", "live.Disconnected_tag"
PAUSED = "live.Paused_tag"
PA_MAX_W = 12.0
SOME_ERROR, SOME_ABBREVIATION, _KEY = ERR_FLAGS[0]


def _poll(er: int = 0, ua: int = 250, ia_ma: float = 38.0) -> Dict[str, int]:
    """What the poller hands on: raw figures of the protocol."""
    return {"ua": ua, "ug1": encode_ug1(-7.3), "ug2": 250,
            "uh": encode_uh(6.3), "ih": encode_ih(0.76),
            "ia": int(ia_ma * 100), "ia_range": 1, "ig2": 450,
            "an": 1, "er": er}


def _labels(panel: LivePanel) -> Dict[str, QLabel]:
    """Every figure of the panel, by the panel's own list of labels."""
    return {name: label for name, label in vars(panel).items()
            if name.startswith("lbl_") and name != "lbl_err"}


def _grey(panel: LivePanel) -> List[str]:
    return sorted(name for name, label in _labels(panel).items()
                  if label.styleSheet() == OLD_READING_STYLE)


def _says_old(panel: LivePanel, tag_key: str) -> bool:
    return (t(tag_key) in panel.title()
            and _grey(panel) == sorted(_labels(panel))
            and panel.lbl_err.text() == NO_VALUE)


@pytest.fixture
def panel(qapp: QApplication) -> LivePanel:
    panel = LivePanel(title="Readings")
    panel.set_nominal_heater(6.3, 0.0)
    return panel


class TestThePanel:

    @pytest.mark.parametrize("layout_mode", sorted(LIVE_LAYOUTS))
    def test_every_figure_is_one_that_goes_grey(
            self, qapp: QApplication, layout_mode: str) -> None:
        panel = LivePanel(layout_mode=layout_mode)
        assert set(panel._readings) == set(_labels(panel).values())

    def test_nobody_says_ok_before_the_tester_was_heard(
            self, panel: LivePanel) -> None:
        assert panel.lbl_err.text() == NO_VALUE
        assert panel.lbl_err.styleSheet() != _ERR_OK_STYLE
        assert panel.lbl_err.toolTip() == t("live.err_unknown_tooltip")
        panel.update_values(_poll(), CalibrationData())
        assert panel.lbl_err.text() == t("live.err_ok")
        assert panel.lbl_err.styleSheet() == _ERR_OK_STYLE
        assert panel.lbl_err.toolTip() == t("live.err_ok_tooltip")

    @pytest.mark.parametrize("tag_key", (NO_ANSWER, DISCONNECTED))
    def test_the_last_figures_stay_and_say_that_they_are_old(
            self, panel: LivePanel, tag_key: str) -> None:
        panel.update_values(_poll(), CalibrationData())
        read = {name: label.text() for name, label in _labels(panel).items()}
        assert _grey(panel) == []

        panel.readings_are_old(t(tag_key))
        assert {name: label.text()
                for name, label in _labels(panel).items()} == read
        assert _says_old(panel, tag_key)
        assert panel.title().startswith("Readings ")
        assert panel.toolTip() == t("live.old_readings_tooltip")
        assert panel.lbl_err.toolTip() == t("live.err_unknown_tooltip")

    def test_the_next_answer_takes_it_all_back(self, panel: LivePanel) -> None:
        panel.readings_are_old(t(NO_ANSWER))
        panel.update_values(_poll(), CalibrationData())
        assert _grey(panel) == []
        assert panel.title() == "Readings"
        assert panel.toolTip() == ""
        assert panel.lbl_err.text() == t("live.err_ok")

    def test_told_twice_it_says_the_last_word_once(
            self, panel: LivePanel) -> None:
        panel.readings_are_old(t(NO_ANSWER))
        panel.readings_are_old(t(DISCONNECTED))
        assert panel.title() == f"Readings {t(DISCONNECTED)}"

    def test_a_power_over_its_limit_is_red_again(
            self, panel: LivePanel) -> None:
        panel.set_pa_limits(PA_MAX_W, 0.0)
        over = _poll(ua=300, ia_ma=60.0)
        panel.update_values(over, CalibrationData())
        assert panel.lbl_pa.styleSheet() == _PA_OVER
        panel.readings_are_old(t(NO_ANSWER))
        assert panel.lbl_pa.styleSheet() == OLD_READING_STYLE
        panel.update_values(over, CalibrationData())
        assert panel.lbl_pa.styleSheet() == _PA_OVER

    def test_an_error_that_was_read_stays(self, panel: LivePanel) -> None:
        """Nobody has said it is over: to take it back because the wire
        fell silent would be the one thing worse than the old "OK"."""
        panel.update_values(_poll(er=SOME_ERROR), CalibrationData())
        border = panel.styleSheet()
        assert border
        panel.readings_are_old(t(NO_ANSWER))
        assert panel.lbl_err.text() == SOME_ABBREVIATION
        assert panel.lbl_err.styleSheet() == _ERR_FAULT_STYLE
        assert panel.styleSheet() == border

        panel.update_values(_poll(er=SOME_ERROR), CalibrationData())
        assert panel.lbl_err.text() == SOME_ABBREVIATION
        panel.update_values(_poll(er=0), CalibrationData())
        assert panel.lbl_err.text() == t("live.err_ok")
        assert panel.styleSheet() == ""

    def test_a_point_of_a_run_says_nothing_of_the_errors(
            self, panel: LivePanel) -> None:
        """It carries no word of them: the one a poll has read stays."""
        panel.update_values(_poll(er=SOME_ERROR), CalibrationData())
        for heard in (panel.update_from_point, panel.update_some):
            heard(self.POINT)
            assert panel.lbl_err.text() == SOME_ABBREVIATION
            assert panel.lbl_err.styleSheet() == _ERR_FAULT_STYLE

    def test_a_protection_and_a_silence_are_both_in_the_title(
            self, panel: LivePanel) -> None:
        tripped, silent = t("live.Protection_tag"), t(NO_ANSWER)
        panel.show_protection()
        assert panel.title() == f"Readings {tripped}"
        panel.readings_are_old(silent)
        assert panel.title() == f"Readings {tripped} {silent}"
        panel.clear_protection()
        assert panel.title() == f"Readings {silent}"
        panel.show_protection()
        panel.update_values(_poll(), CalibrationData())
        assert panel.title() == f"Readings {tripped}"
        panel.clear_protection()
        assert panel.title() == "Readings"

    # a point of a run, and an event of one, carry some of the readings

    POINT = {"ua": 250.0, "ug1": -7.3, "ug2": 250.0, "ia": 38.0, "ig2": 4.5}

    def test_a_point_without_a_heater_says_nothing_of_the_heater(
            self, panel: LivePanel) -> None:
        panel.readings_are_old(t(NO_ANSWER))
        panel.update_from_point(self.POINT)
        assert _grey(panel) == ["lbl_an", "lbl_ih", "lbl_uh"]
        assert panel.title() == "Readings"
        panel.readings_are_old(t(NO_ANSWER))
        panel.update_from_point({**self.POINT, "uh": 6.3, "ih": 0.76})
        assert _grey(panel) == ["lbl_an"]

    @pytest.mark.parametrize("carried, fresh", (
        ({"ia": 38.0}, ["lbl_ia"]),
        ({"ig2": 3.1}, ["lbl_ig2"]),
        ({"uh": 5.1}, ["lbl_uh"]),
        ({"ih": 0.61}, ["lbl_ih"]),
        ({"ua": 250.0}, []),
        ({"ia": 38.0, "ua": 250.0}, ["lbl_ia", "lbl_pa"]),
        ({"ia": None, "ig2": "", "uh": 5.1}, ["lbl_uh"]),
    ))
    def test_an_event_renews_what_it_carries(
            self, panel: LivePanel, carried: Dict[str, Any],
            fresh: List[str]) -> None:
        panel.update_values(_poll(ia_ma=11.0), CalibrationData())
        before = {name: label.text() for name, label in _labels(panel).items()}
        panel.readings_are_old(t(NO_ANSWER))
        panel.update_some(carried)
        assert sorted(set(_labels(panel)) - set(_grey(panel))) == fresh
        changed = sorted(name for name, label in _labels(panel).items()
                         if label.text() != before[name])
        assert set(changed) <= set(fresh)
        if fresh:
            assert changed, "the figure itself is the new one"
        # something was heard: the panel is not a silent one any more
        assert (panel.title() == "Readings") is bool(fresh)

    def test_the_power_of_an_event_is_of_its_own_voltage(
            self, panel: LivePanel) -> None:
        panel.update_some({"ua": 200.0, "ia": 40.0})
        assert "8.0" in panel.lbl_pa.text()


# ── every panel of the window ───────────────────────────────────────────

class TestEveryPanelOfTheWindow:

    def _panels(self, window: MainWindow) -> List[LivePanel]:
        """Those that are there, not those somebody thought of."""
        panels = window.findChildren(LivePanel)
        assert len(panels) >= 3
        return panels

    def test_a_silent_wire(self, window: MainWindow) -> None:
        panels = self._panels(window)
        window.conn_mgr.live_params.emit(_poll())
        assert all(_grey(panel) == [] for panel in panels)
        window.conn_mgr.live_error.emit("no answer")
        assert all(_says_old(panel, NO_ANSWER) for panel in panels)
        window.conn_mgr.live_params.emit(_poll())
        assert all(_grey(panel) == [] for panel in panels)
        assert not any(t(NO_ANSWER) in panel.title() for panel in panels)

    def test_a_closed_port(self, window: MainWindow) -> None:
        window.conn_mgr.live_params.emit(_poll())
        window.conn_mgr.disconnected.emit()
        assert all(_says_old(panel, DISCONNECTED)
                   for panel in self._panels(window))

    def test_the_question_of_a_scan_stands_over_old_readings(
            self, window: MainWindow,
            monkeypatch: pytest.MonkeyPatch) -> None:
        """The poller may be off while a scan runs (``live_poll_during_test``):
        nobody else would tell the panels, and the question may stand for an
        hour."""
        at_the_question: List[bool] = []
        window.conn_mgr.live_params.emit(_poll())
        monkeypatch.setattr(
            QMessageBox, "exec", lambda _box: at_the_question.append(
                all(_says_old(panel, NO_ANSWER)
                    for panel in self._panels(window))) or 0)
        monkeypatch.setattr(QMessageBox, "clickedButton", lambda _box: None)
        window._on_scan_comm_error(ScanQuestion(ASKS_ABOUT_THE_LINK, TimeoutError("no answer")))
        assert at_the_question == [True]

    def test_the_event_of_a_cooling_heater_reaches_the_panel_of_health(
            self, window: MainWindow) -> None:
        tab = window.health_tab
        tab.run.goes_on = True
        window.conn_mgr.live_params.emit(_poll())
        standing = tab.live_panel.lbl_ua.text()
        tab.run._on_progress({
            "event": HEALTH_EVENT_UH80_STABILIZING, "elapsed_s": 5,
            "t_max_s": 60, "eta_s": 55, "ua": 200.0, "ia_ma": 21.5,
            "ig2_ma": 2.75, "uh": 5.04, "ih": 0.69})
        panel = tab.live_panel
        assert "21.5" in panel.lbl_ia.text()
        assert "2.75" in panel.lbl_ig2.text()
        assert "5.04" in panel.lbl_uh.text()
        assert "0.69" in panel.lbl_ih.text()
        assert "4.3" in panel.lbl_pa.text()
        assert panel.lbl_ua.text() == standing


# ── the poller tells of every silence ───────────────────────────────────

class TestThePollerAfterARun:
    """Whoever holds the tester shows readings of its own, and the panels
    with them are fresh: a wire still silent after it must be told anew."""

    class _Silent(FreeWire):
        def is_open(self) -> bool:
            return True

        def get_snapshot(self) -> None:
            raise TimeoutError("no answer")

    def _poller(self, rounds: int, hold_at: Any = None) -> List[str]:
        poller = workers.ParamPoller(self._Silent(), interval_ms=0)
        told: List[str] = []
        poller.failed.connect(told.append)
        done = [0]

        def asleep(_ms: int) -> None:
            done[0] += 1
            if done[0] == hold_at:
                poller.set_active(False)
                poller.set_active(True)
            if done[0] == rounds:
                poller.stop()

        poller.msleep = asleep          # type: ignore[method-assign]
        poller._execute()
        return told

    def test_one_silence_is_told_once(self, qapp: QApplication) -> None:
        assert len(self._poller(6)) == 1

    def test_after_a_run_it_is_told_again(self, qapp: QApplication) -> None:
        assert len(self._poller(6, hold_at=3)) == 2

    def test_to_switch_on_what_is_on_tells_nothing(
            self, qapp: QApplication) -> None:
        poller = workers.ParamPoller(self._Silent(), interval_ms=0)
        poller._failing = True
        poller.set_active(True)
        assert poller._failing is True


# ── what is still on its way when the port is closed ────────────────────

class _Tester(FreeWire):
    """Answers every question, from whatever thread."""

    def __init__(self) -> None:
        self.silent = False
        self.asked = 0

    def is_open(self) -> bool:
        return True

    def close(self) -> None:
        """Nothing to close."""

    def stats(self) -> tuple:
        return 1, 1, None

    def get_param(self, _name: str, real: bool = False) -> int:
        return 1

    def get_snapshot(self) -> Snapshot:
        self.asked += 1
        if self.silent:
            raise TimeoutError("no answer")
        poll = {key: value for key, value in _poll().items() if key != "an"}
        return Snapshot(**poll)


class TestAPortThatWasClosed:

    @pytest.fixture
    def manager(self, qapp: QApplication) -> Iterator[ConnectionManager]:
        config = AppConfig()
        config.live_poll_ms = 1
        manager = ConnectionManager(config)
        yield manager
        manager.disconnect()

    @pytest.mark.parametrize("silent", (False, True))
    def test_nothing_is_said_of_it_afterwards(
            self, qapp: QApplication, manager: ConnectionManager,
            silent: bool) -> None:
        """The poller speaks from a thread of its own: what it said last
        waits to be heard when the port is closed. Heard after that, it
        made a reading of this moment of it, with a green "OK"."""
        heard: List[str] = []
        manager.live_params.connect(lambda _data: heard.append("reading"))
        manager.live_error.connect(lambda _text: heard.append("error"))
        manager.disconnected.connect(lambda: heard.append("closed"))
        tester = _Tester()
        tester.silent = silent
        manager._client = tester
        manager._start_poller()
        until = time.monotonic() + 5.0
        while tester.asked < 3 and time.monotonic() < until:
            time.sleep(0.002)               # nobody listens meanwhile
        assert tester.asked >= 3
        manager.disconnect()
        for _ in range(5):
            qapp.processEvents()
        assert heard == ["closed"]

    @pytest.mark.parametrize("silent, said", ((False, "reading"),
                                              (True, "no answer")))
    def test_while_it_is_open_it_is_heard(
            self, qapp: QApplication, manager: ConnectionManager,
            silent: bool, said: str) -> None:
        heard: List[str] = []
        manager.live_params.connect(lambda _data: heard.append("reading"))
        manager.live_error.connect(heard.append)
        tester = _Tester()
        tester.silent = silent
        manager._client = tester
        manager._start_poller()
        until = time.monotonic() + 5.0
        while not heard and time.monotonic() < until:
            qapp.processEvents()
        assert set(heard) == {said}


# ── a run that reads while the poller does not ──────────────────────────

class TestWhileARunReads:
    """``live_poll_during_test`` off: the run shows its readings where it
    was started, and the other panels are not fed."""

    POINT = TestThePanel.POINT

    @pytest.fixture
    def paused(self, window: MainWindow) -> MainWindow:
        window.conn_mgr._param_poller = MagicMock()
        window.conn_mgr._app_config.live_poll_during_test = False
        window.conn_mgr.live_params.emit(_poll())
        window.conn_mgr.set_poller_active(False)
        return window

    def test_every_panel_says_so(self, paused: MainWindow) -> None:
        for panel in paused.findChildren(LivePanel):
            assert _says_old(panel, PAUSED)

    def test_the_one_of_the_run_shows_its_points(
            self, paused: MainWindow) -> None:
        paused._update_live_from_point({**self.POINT, "uh": 6.3, "ih": 0.76})
        assert paused.live_panel.title() == paused.live_panel._own_title
        assert _grey(paused.live_panel) == ["lbl_an"]
        for panel in (paused.manual_tab.live_panel,
                      paused.health_tab.live_panel):
            assert _says_old(panel, PAUSED)

    def test_the_anode_is_renewed_by_whoever_puts_the_tester_on_it(
            self, paused: MainWindow) -> None:
        """A point does not carry it, and a window that merely chose another
        tube has told the tester nothing."""
        panel = paused.live_panel
        paused._update_live_from_point({**self.POINT, "uh": 6.3, "ih": 0.76})
        panel.set_an(2)
        assert _grey(panel) == ["lbl_an"] and "2" in panel.lbl_an.text()
        panel.set_an(1, of_the_run=True)
        assert _grey(panel) == [] and "1" in panel.lbl_an.text()

    def test_a_tube_chosen_for_the_next_run_is_not_the_one_of_this(
            self, paused: MainWindow) -> None:
        """The second triode of an ECL82 stands on the other anode: the
        panel called that the anode of the run."""
        paused._update_live_from_point({**self.POINT, "uh": 6.3, "ih": 0.76})
        paused.live_panel.set_an(1, of_the_run=True)
        before = paused.live_panel.lbl_an.text()
        paused.lamp_combo.setCurrentText("ECL82P")
        assert paused.lamp_panel.anode() == 2
        assert paused.live_panel.lbl_an.text() == before

    def test_nor_is_it_an_anode_of_a_tester_nobody_has_asked(
            self, window: MainWindow) -> None:
        assert NO_VALUE in window.live_panel.lbl_an.text()
        window.lamp_combo.setCurrentText("ECL82P")
        assert NO_VALUE in window.live_panel.lbl_an.text()

    def test_a_scan_does_so_at_its_start(
            self, window: MainWindow,
            monkeypatch: pytest.MonkeyPatch) -> None:
        window.conn_mgr._app_config.live_poll_during_test = False
        client = MagicMock()
        client.is_open.return_value = True
        client.get_param.return_value = 0
        client.ask_setpoint.return_value = 0
        window.conn_mgr._client = client
        window.conn_mgr._param_poller = MagicMock()
        window.conn_mgr.live_params.emit(_poll())
        window.scan_ctrl.start_scan = MagicMock()
        window.preheat_enabled.setChecked(True)
        window.uh_input.setValue(6.3)
        window.warm_up.has_stood(6.3, 0.76, 3600.0)
        monkeypatch.setattr(QMessageBox, "question",
                            lambda *_a, **_k: QMessageBox.Yes)
        window._run_scan()
        window.scan_ctrl.start_scan.assert_called_once()
        assert "lbl_an" not in _grey(window.live_panel)
        assert len(_grey(window.live_panel)) == len(_labels(window.live_panel)) - 1

    @pytest.mark.parametrize("confirmed", (True, False))
    def test_health_when_the_tester_has_confirmed_it(
            self, paused: MainWindow, confirmed: bool) -> None:
        tab = paused.health_tab
        tab.run.goes_on = True
        tab.run._on_progress({"event": HEALTH_EVENT_ANODE_SYNC,
                          "confirmed": confirmed, "actual_an": 2})
        assert ("lbl_an" in _grey(tab.live_panel)) is not confirmed
        tab.run._on_progress({"event": HEALTH_EVENT_LIVE_POINT, "point": {
            **self.POINT, "uh": 6.3, "ih": 0.76}})
        assert _grey(tab.live_panel) == ([] if confirmed else ["lbl_an"])

    def test_a_lost_answer_is_not_said_to_the_end_of_the_run(
            self, paused: MainWindow) -> None:
        paused._say_the_readings_are_old(NO_ANSWER)
        paused._update_live_from_point(self.POINT)
        assert _says_old(paused.manual_tab.live_panel, PAUSED)
        assert _says_old(paused.health_tab.live_panel, PAUSED)

    def test_polled_through_the_run_nobody_is_paused(
            self, window: MainWindow) -> None:
        window.conn_mgr._param_poller = MagicMock()
        assert window.conn_mgr._app_config.live_poll_during_test is True
        window.conn_mgr.live_params.emit(_poll())
        window.conn_mgr.set_poller_active(False)
        window._update_live_from_point(self.POINT)
        for panel in window.findChildren(LivePanel):
            assert _grey(panel) == []

    def test_the_poll_after_the_run_is_a_reading_again(
            self, paused: MainWindow) -> None:
        paused.conn_mgr.set_poller_active(True)
        assert paused.conn_mgr.polling_is_paused is False
        paused.conn_mgr.live_params.emit(_poll())
        for panel in paused.findChildren(LivePanel):
            assert _grey(panel) == []


# ── the other places that show readings ─────────────────────────────────

class TestTheRowOfTheHeater:
    """"Uh: 6.30 V ... warm-up complete" and a full bar beside grey panels."""

    @staticmethod
    def _is_old(window: MainWindow) -> bool:
        grey = window.heater_row.line.styleSheet() == OLD_READING_STYLE
        # (a bar that is merely disabled stays as green as it was)
        assert window.heater_row.progress.styleSheet() == (
            STYLE_PROGRESS_OLD if grey else "")
        return grey

    @pytest.fixture
    def warm(self, window: MainWindow) -> MainWindow:
        window.heater_row.read(6.3, 0.76)
        assert not self._is_old(window)
        return window

    @pytest.mark.parametrize("lost", (
        lambda window: window.conn_mgr.live_error.emit("no answer"),
        lambda window: window.conn_mgr.disconnected.emit()))
    def test_it_goes_grey_with_the_panels_and_comes_back(
            self, warm: MainWindow, lost: Any) -> None:
        said = warm.heater_row.line.text()
        lost(warm)
        assert self._is_old(warm)
        assert warm.heater_row.line.text() == said
        warm.conn_mgr.live_params.emit(_poll())
        assert not self._is_old(warm)

    def test_a_preheat_reads_it_anew(self, warm: MainWindow) -> None:
        warm.conn_mgr.live_error.emit("no answer")
        warm.heater_row.read(6.2, 0.75)
        assert not self._is_old(warm)

    def test_the_row_stays_as_tall_as_it_was(self, warm: MainWindow) -> None:
        """The grey look is drawn by another hand than the native one."""
        bar = warm.heater_row.progress
        native = bar.sizeHint()
        warm.conn_mgr.live_error.emit("no answer")
        assert self._is_old(warm)
        bar.ensurePolished()
        assert bar.sizeHint().height() == native.height()

    def test_a_word_about_the_preheat_is_no_reading(
            self, warm: MainWindow) -> None:
        warm.conn_mgr.live_error.emit("no answer")
        warm.heater_row.says(t("heat.On"))
        assert self._is_old(warm)


class TestTheTableOfTheCalibration:
    """Its page polled by itself, and kept its failures to the log. The poll
    of the window feeds it now, and says when there is none."""

    @pytest.fixture
    def page(self, window: MainWindow) -> SimpleNamespace:
        return SimpleNamespace(tab=window.calibration_tab, conn=window.conn_mgr)

    @staticmethod
    def _cells(page: SimpleNamespace) -> List[Any]:
        table = page.tab.live_table
        return [table.item(row, column) for row in range(table.rowCount())
                for column in range(1, table.columnCount())]

    def _said(self, page: SimpleNamespace) -> str:
        """The tag in the title; every figure grey with it, none without."""
        own = t("cal.Live_readings")
        title = page.tab.live_group.title()
        assert title.startswith(own)
        tag = title[len(own):].strip()
        greys = [cell.data(Qt.ItemDataRole.ForegroundRole) is not None
                 for cell in self._cells(page)]
        assert greys == [bool(tag)] * len(greys)
        assert page.tab.preview_label.styleSheet() == (
            STYLE_MUTED_ITALIC if tag else STYLE_ITALIC_PREVIEW)
        return tag

    def test_nobody_is_connected_at_first(self, page: SimpleNamespace) -> None:
        assert self._said(page) == t(DISCONNECTED)
        assert {cell.text() for cell in self._cells(page)} == {NO_VALUE}

    def test_a_reading_and_the_silence_after_it(
            self, page: SimpleNamespace) -> None:
        page.conn.live_params.emit(_poll())
        read = [cell.text() for cell in self._cells(page)]
        assert read[0].startswith("250") and self._said(page) == ""
        page.conn.live_error.emit("no answer")
        assert self._said(page) == t(NO_ANSWER)
        assert [cell.text() for cell in self._cells(page)] == read
        page.conn.live_params.emit(_poll())
        assert self._said(page) == ""

    @pytest.mark.parametrize("gone, tag", [
        ("disconnected", DISCONNECTED), ("live_paused", PAUSED)])
    def test_the_poll_that_is_over(self, page: SimpleNamespace, gone: str, tag: str) -> None:
        page.conn.live_params.emit(_poll())
        getattr(page.conn, gone).emit()
        assert self._said(page) == t(tag)

    def test_a_mistake_of_the_program_is_no_silence(
            self, page: SimpleNamespace, monkeypatch: pytest.MonkeyPatch,
            caplog: pytest.LogCaptureFixture) -> None:
        """A channel nobody knows read as a tester that does not answer, and
        the reason stood in the log of the developer. The figures are old
        all the same, and the line says why."""
        page.conn.live_params.emit(_poll())
        monkeypatch.setattr(calibration_tab_module, "ALL_READ_CHANNELS", ("uq",))
        monkeypatch.setattr(calibration_tab_module, "DECODE", {"uq": ("Uq", float)})
        with pytest.raises(KeyError, match="uq"):
            page.tab.update_live_params({**_poll(), "uq": 250})
        assert self._said(page) == t("msg.Error") != t(NO_ANSWER)
        assert "uq" in caplog.text

    def test_a_trip_is_said_and_taken_back(self, page: SimpleNamespace) -> None:
        """The tab puts test voltages on, and had not a word of a trip."""
        page.conn.live_params.emit(_poll())
        assert page.tab.trip_label.isHidden()
        page.conn.live_params.emit({**_poll(), "er": ERR_OVERIA | ERR_OVERTE})
        said = page.tab.trip_label.text()
        assert not page.tab.trip_label.isHidden() and WARNING_MARK in said
        assert t("live.err_overia") in said and t("live.err_overte") in said
        assert t("cal.Wiz_clear_the_error") in said
        page.conn.live_error.emit("no answer")          # nobody said that it has gone
        assert not page.tab.trip_label.isHidden()
        page.conn.live_params.emit(_poll())
        assert page.tab.trip_label.isHidden()
