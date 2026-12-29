"""What the window says of things that go wrong, in its own words and at its own
places.

Of each there was a test that the message is raised, or that a branch for it is
there; none looked at what the user sees. A lost line of the dialog or a frame
that is not taken off would have been missed by all of them.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, List, Tuple

import pytest

from app import main_window as main_window_module
from app.main_window import MainWindow
from app.scan_words import what_broke_it_off
from app.main_window_settings import DEFAULT_PA_MAX_W
from app.trip_words import names_of_the_error
from app.workers import told_to_the_user
from i18n_setup import available_locales, locale_override, t
from lm19.config import LampsFileError, find_lamp
from lm19.label_formats import warned
from lm19.protocol import ERR_OVERIA, PARAM_UA
from lm19.safe_reset import NotTaken, ProtectionStands, StaysOn
from lm19.scan import exceptions
from lm19.scan.events import (
    CURVE_STATUS_COMPLETED,
    CURVE_STATUS_HEATER_LOST,
    SCAN_EVENT_HEATER_RESTORING,
    SCAN_EVENT_HW_PROTECTION,
    SCAN_EVENT_HW_PROTECTION_CLEARED,
    SCAN_EVENT_PROTECTION,
)
from lm19.tube_sim import quick_triode
from lm19.scan.exceptions import (
    GridNotHeldError,
    HealthProtectionError,
    HeaterNotHeldError,
    LinkSilentError,
    OutputNotThereError,
    ProtectionError,
)
from tests._sim_rig import wait_for

pytestmark = pytest.mark.smoke_ui


class TestATripInTheMiddleOfAScan:

    @staticmethod
    def _tripped(window: MainWindow) -> bool:
        return t("live.Protection_tag") in window.live_panel.title()

    def test_frames_the_readings_until_it_is_cleared(self, window: MainWindow) -> None:
        assert not self._tripped(window)
        window._on_point({"event": SCAN_EVENT_HW_PROTECTION, "er": 2, "errors": []})
        assert self._tripped(window) and window.live_panel.styleSheet()
        assert window.scan_progress_bar.format() == t("msg.Hw_error_reset")
        window._on_point({"event": SCAN_EVENT_HEATER_RESTORING, "remaining_s": 41.2, "uh": 6.3, "ih": 0.76,
                          "ua": 0.0, "ug1": -24.0, "ug2": 0.0, "ia": 0.0, "ig2": 0.0})
        assert window.scan_progress_bar.format() == t("msg.Heater_warms_the_tube", remaining=42)
        assert self._tripped(window) and "6.30" in window.live_panel.lbl_uh.text()
        window._on_point({"event": SCAN_EVENT_HW_PROTECTION_CLEARED})
        assert not self._tripped(window) and not window.live_panel.styleSheet()
        assert window.scan_progress_bar.format() not in (
            t("msg.Hw_error_reset"), t("msg.Heater_warms_the_tube", remaining=42))

    def test_shows_what_was_read_where_it_was_seen(self, window: MainWindow) -> None:
        window._on_point({"event": SCAN_EVENT_PROTECTION, "param": "Ua", "ua": 0.0, "ug1": -24.0, "ug2": 0.0,
                          "ia": 0.0, "ig2": 0.0, "uh": 6.3, "ih": 0.7})
        assert self._tripped(window)
        assert "6.30" in window.live_panel.lbl_uh.text()


class TestTheDialogAtTheEndOfAScan:

    def test_names_a_heater_that_went(self, window: MainWindow, told: List[tuple]) -> None:
        """In the words of the program: they were those of its log."""
        curves = [{"ug1": -4.0, "ug2": 250.0, "points": 5, "status": CURVE_STATUS_COMPLETED},
                  {"ug1": -2.0, "ug2": 250.0, "points": 3, "status": CURVE_STATUS_HEATER_LOST}]
        window._show_scan_summary_dialog({"curves": curves, "total_points": 8, "duration_s": 65.0,
                                          "ended_by": HeaterNotHeldError(6.3, 4.4, by_voltage=True)})
        (_kind, text), = told
        volts = t("common.V")
        assert t("msg.Heater_not_held", told=f"6.30 {volts}", reads=f"4.40 {volts}") in text
        assert t("msg.Scan_status_heater_lost") in text
        assert t("msg.Scan_summary_issues", count=8, duration="1:05") in text

    def test_names_what_tripped(self, window: MainWindow, told: List[tuple]) -> None:
        """... and not the target the settle was at, which is of the log."""
        failure = ProtectionError("Hardware protection: OC:Ia (Ua: target=200.0)", er=ERR_OVERIA)
        window._show_scan_summary_dialog({"curves": [], "total_points": 0, "duration_s": 5.0, "ended_by": failure})
        (_kind, text), = told
        assert t("cal.Trip_stands", error=names_of_the_error(ERR_OVERIA)) in text
        assert "target=" not in text

    def test_comes_after_a_scan_without_a_point(self, window: MainWindow, told: List[tuple]) -> None:
        window._scan_summary = {"curves": [], "total_points": 0, "duration_s": 5.0,
                                "ended_by": HeaterNotHeldError(6.3, 0.0, by_voltage=True)}
        window._on_scan_finished([])
        volts = t("common.V")
        why = t("msg.Heater_not_held", told=f"6.30 {volts}", reads=f"0.00 {volts}")
        assert [why in text for _kind, text in told].count(True) == 1


class TestTheSignOfWarnings:

    def test_opens_the_list_of_them(self, window: MainWindow, told: List[tuple]) -> None:
        window.warning_indicator.tell("startup", ["a file could not be read", "a tube has no limit"])
        window.warning_indicator.click()
        (kind, text), = told
        assert kind == "warning"
        assert text.split("\n") == [t("warnbar.category_startup"), f"  {warned('a file could not be read')}",
                                    f"  {warned('a tube has no limit')}"]


class TestWhatDoesNotWork:

    @pytest.mark.parametrize("says", [OSError("access is denied"), ValueError("no such rate"),
                                      RuntimeError("it does not answer")])
    def test_a_port_that_does_not_open(
            self, window: MainWindow, told: List[tuple], monkeypatch: pytest.MonkeyPatch, says: Exception) -> None:
        """A driver says it in more ways than one."""
        def refused(_port: str) -> None:
            raise says

        monkeypatch.setattr(window.conn_mgr, "connect_port", refused)
        window.port_combo.addItem("COM9")
        window.port_combo.setCurrentText("COM9")
        window._toggle_connection()
        assert told == [("critical", t("msg.Port_does_not_open", port="COM9", error=says))]

    def test_the_check_by_ltspice(self, window: MainWindow, told: List[tuple],
                                  monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        """... on the thread of its own."""
        def fails(*_asked: Any, **_more: Any) -> None:
            raise RuntimeError("the netlist is not to its liking")
        monkeypatch.setattr("lm19.ltspice_verify.ltspice_available", lambda *_path: True)
        monkeypatch.setattr("lm19.ltspice_verify.run_verification", fails)
        window.app_config.ltspice_verify_dir = str(tmp_path)
        _model, points = quick_triode("12AU7")
        window._on_compare_show_main_plot([dict(point, series_id=1) for point in points], {1: "one"}, {}, {1: False}, None)
        panel = window.amp_control_panel
        panel.ub_spin.setValue(250.0)
        panel.verify_btn.click()
        assert not panel.verify_btn.isEnabled()
        wait_for(lambda: bool(told))
        assert told == [("critical", t("report.Verify_failed", error="the netlist is not to its liking"))]
        assert panel.verify_status_label.text() == "" and panel.verify_btn.isEnabled()

    @pytest.mark.parametrize("error", [LampsFileError("lamps.json: line 7"),
                                       FileNotFoundError("lamps.json: line 7")],
                             ids=["unreadable", "not there"])
    def test_a_catalogue_that_cannot_be_read(self, window: MainWindow, told: List[tuple],
                                             monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
        """The program goes on with the cards it has, or with none, and says why."""
        def broken() -> List[Any]:
            raise error
        monkeypatch.setattr(main_window_module, "read_lamp_cards", broken)
        before = window.lamps
        menu = t("menu.Reload_lamp_config")
        window._load_lamps()
        assert window.lamps == before != [] and window.lamp_combo.count() == len(before)
        window.lamps = []
        window._load_lamps()
        assert told == [("warning", t(key, error="lamps.json: line 7", menu=menu)) for key in (
            "msg.Cards_file_unreadable_kept", "msg.Cards_file_unreadable")]
        assert window.warning_indicator.told["cards"] == ["lamps.json: line 7"]

    def test_a_card_without_a_power_limit(self, window: MainWindow, caplog: pytest.LogCaptureFixture) -> None:
        """... leaves no limit of the tube before on the plots."""
        lamp = find_lamp(window.lamps, "EL34")
        window.lamp_combo.setCurrentText("EL34")
        assert window.pa_max_input.value() == lamp.pa_max == 25.0
        lamp.pa_max = None
        window.lamp_combo.setCurrentText("EL84")
        window.lamp_combo.setCurrentText("EL34")
        assert window.pa_max_input.value() == DEFAULT_PA_MAX_W
        assert "Pa_max not set for lamp 'EL34'" in caplog.text


class TestTheWordsARunEndsWith:
    """... are those of the window, in its language: what a failure says of
    itself is for the log."""

    # with what has to be in them, whatever the language
    FAILURES: List[Tuple[Exception, Tuple[str, ...]]] = [
        (GridNotHeldError(-24.0, -0.1), ("24.0", "0.1")),
        (HeaterNotHeldError(6.3, 4.41, True), ("6.30", "4.41")),
        (OutputNotThereError("Ug2", 250.0, 180.0), ("250.0", "180.0")),
        (ProtectionError("Er=0x02 while the anode settled", ERR_OVERIA), ()),
        (ProtectionError("the setpoints went to zero"), ()),
        (ProtectionStands(ERR_OVERIA), ()),
        (LinkSilentError(11.0, 60.0), ()),
        (NotTaken(PARAM_UA, 250), ("Ua=250",)),
        (StaysOn(PARAM_UA, 250.0), ()),
    ]

    def test_every_failure_a_run_may_end_with_is_here(self) -> None:
        """(a Health test held off its limit has a window of its own)"""
        public = {kind for name, kind in vars(exceptions).items()
                  if isinstance(kind, type) and issubclass(kind, Exception)
                  and kind.__module__ == exceptions.__name__ and not name.startswith("_")}
        assert public - {HealthProtectionError} <= {type(failure) for failure, _named in self.FAILURES}

    def test_a_scan_a_trip_broke_off_names_the_trip_alone(self) -> None:
        """What to do about it is on the buttons of its question."""
        assert what_broke_it_off(ProtectionError("Er=0x02 on the way", ERR_OVERIA)) == t(
            "cal.Trip_stands", error=names_of_the_error(ERR_OVERIA))

    @pytest.mark.parametrize("language", available_locales())
    def test_are_not_those_of_the_log(self, language: str) -> None:
        for failure, named in self.FAILURES:
            english = told_to_the_user(failure)
            with locale_override(language):
                said = told_to_the_user(failure)
                trip = names_of_the_error(ERR_OVERIA)
            assert said and str(failure) not in said, failure
            assert all(value in said for value in named), (failure, said)
            assert trip in said or getattr(failure, "er", getattr(failure, "error", 0)) == 0, said
            assert language == "en" or said != english, said
