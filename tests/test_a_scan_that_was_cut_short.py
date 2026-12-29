"""A scan stopped, or broken off, before its last curve does not look like one
that is done.

Its bar stood full and green over 7 points of 20 under "Scan complete"; the
summary named each of 124 curves nobody had taken, and its button stood below
the screen; and what had been cleared off the plots on the way was lost when
the run failed.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pytest
from PySide6.QtWidgets import QMainWindow, QMessageBox

from app.main_window import MainWindow
from app.main_window_scan import MainWindowScan
from app.scan_words import EMPTY_NAMED_ONE_BY_ONE
from i18n_setup import available_locales, t, translator_for
from lm19.scan import runner
from lm19.scan.events import (
    CURVE_STATUS_ABORTED,
    CURVE_STATUS_COMPLETED,
    CURVE_STATUS_HEATER_LOST,
    CURVE_STATUS_IG2_BREAK,
    CURVE_STATUS_IG2_PREDICT,
    CURVE_STATUS_PA_PARTIAL,
    CURVE_STATUS_PG2_BREAK,
    CURVE_STATUS_USER_STOP,
)
from lm19.scan.exceptions import GridNotHeldError
from lm19.simulator.session import SimulatorSession
from tests._at_the_window import start_a_scan
from tests._sim_rig import wait_for

# (scans on the clock of the wall, and it is a busy one now and then)
pytestmark = [pytest.mark.smoke_ui, pytest.mark.timeout(40)]

# A line of a dialog takes some 17 pixels, and the screen of a small laptop has
# 768 of them, with the title and the button.
LINES_THAT_FIT = 25


@pytest.fixture
def boxes(monkeypatch: pytest.MonkeyPatch) -> List[Dict[str, str]]:
    """The boxes that tell: title and text. One that asks is answered "yes"."""
    shown: List[Dict[str, str]] = []

    def tells(_parent: Any, title: str, text: str, *_more: Any) -> QMessageBox.StandardButton:
        shown.append({"title": title, "text": text})
        return QMessageBox.StandardButton.Yes

    for kind in ("information", "warning", "critical", "question"):
        monkeypatch.setattr(QMessageBox, kind, staticmethod(tells))
    return shown


def _is_over(window: MainWindow) -> None:
    wait_for(lambda: window._hw_busy_reason() is None, 20.0)


class TestAtTheWindow:

    def test_a_scan_that_was_stopped(self, window: MainWindow, tester: SimulatorSession,
                                     boxes: List[Dict[str, str]]) -> None:
        start_a_scan(window, points=5)
        window.stop_btn.click()
        _is_over(window)
        taken = len(window.plot_mgr.scan_points())
        bar = window.scan_progress_bar
        assert 0 < bar.value() == int(taken * 100 / window.scan_total_points) < 100
        assert bar.format() == t("action.Scan_cut_short")
        (summary,) = boxes
        assert summary["title"] == t("msg.Scan_cut_short_title")
        assert t(f"msg.Scan_status_{CURVE_STATUS_USER_STOP}") in summary["text"]

    def test_a_scan_that_is_done(self, window: MainWindow, tester: SimulatorSession,
                                 boxes: List[Dict[str, str]]) -> None:
        for name, value in (("ua_start", 150), ("ua_stop", 250), ("ua_step", 50), ("ug1_start", -14),
                            ("ug1_stop", -12), ("ug1_step", 2), ("ug2_start", 200), ("ug2_stop", 200)):
            getattr(window, name).setValue(value)
        window.run_btn.click()
        wait_for(lambda: bool(boxes), 20.0)
        assert window.scan_progress_bar.value() == 100
        assert [box["title"] for box in boxes] == [t("msg.Scan_summary_title")]

    def test_what_was_cleared_off_the_plots_is_kept_when_the_run_fails(
            self, window: MainWindow, tester: SimulatorSession,
            boxes: List[Dict[str, str]], stores: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        start_a_scan(window, points=6)
        window.plot_mgr.clear_all()
        given = window.scan_ctrl.points_of_the_run
        assert len(given) >= 6

        def lets_go(*_args: Any, **_more: Any) -> None:
            raise GridNotHeldError(-10.0, 0.0)

        # (nothing a run goes on over, or asks about)
        monkeypatch.setattr(runner, "_read_measurement_point", lets_go)
        _is_over(window)
        assert any(t("msg.Scan_error") == box["title"] and str(len(given)) in box["text"] for box in boxes)
        (record,) = stores.rglob("measurements/**/*.json")
        kept = json.loads(record.read_text(encoding="utf-8"))["points"]
        assert [(p["ua"], p["ug1"]) for p in kept] == [(p["ua"], p["ug1"]) for p in given]


class _Host(MainWindowScan, QMainWindow):
    """The scan part of the main window on its own."""


def _curves(status: str, count: int, points: int = 0) -> List[Dict]:
    return [{"ug1": -float(n), "ug2": 250.0, "points": points, "status": status} for n in range(count)]


def _told(boxes: List[Dict[str, str]], *curves: Dict, **more: Any) -> Dict[str, str]:
    _Host()._show_scan_summary_dialog(
        {"curves": list(curves), "total_points": 7, "duration_s": 26.0, **more})
    return boxes[-1]


AT_A_LIMIT = {CURVE_STATUS_PG2_BREAK: "Pg2", CURVE_STATUS_IG2_BREAK: "Ig2", CURVE_STATUS_PA_PARTIAL: "Pa"}


@pytest.mark.parametrize("locale", sorted(available_locales()))
def test_a_curve_that_ended_at_a_limit_is_told_of_by_one_phrase(locale: str) -> None:
    """... whichever limit it was."""
    say = translator_for(locale)
    phrase, = {say(f"msg.Scan_status_{status}").replace(limit, "X") for status, limit in AT_A_LIMIT.items()}
    assert "X" in phrase
    # (... the forecast is named where it was the one to end the curve)
    assert say(f"msg.Scan_status_{CURVE_STATUS_IG2_PREDICT}").replace("Ig2", "X").startswith(phrase)


def test_it_is_not_said_to_be_over_it() -> None:
    """"Pg2 exceeded (sweep stopped)" stood by a curve whose next step the
    forecast had refused: the tube had not been over it."""
    say = translator_for("en")
    assert "exceeded" in say("msg.Scan_summary_over_limit")
    assert not [status for status in AT_A_LIMIT if "exceed" in say(f"msg.Scan_status_{status}")]


@pytest.mark.usefixtures("qapp")
class TestItsSummary:

    def test_curves_without_a_point_are_counted_by_their_reason(self, boxes: List[Dict[str, str]]) -> None:
        told = _told(boxes, *_curves(CURVE_STATUS_COMPLETED, 1, 6), *_curves(CURVE_STATUS_USER_STOP, 1, 1),
                     *_curves(CURVE_STATUS_USER_STOP, 123), *_curves(CURVE_STATUS_ABORTED, 9))
        for count, status in ((123, CURVE_STATUS_USER_STOP), (9, CURVE_STATUS_ABORTED)):
            assert t("msg.Scan_curves_without_a_point", count=count,
                     reason=t(f"msg.Scan_status_{status}")) in told["text"].split("\n")
        # ... the one that has some is named
        assert told["text"].count("Ug2=250") == 1
        assert len(told["text"].split("\n")) < LINES_THAT_FIT

    def test_a_few_are_named_one_by_one(self, boxes: List[Dict[str, str]]) -> None:
        told = _told(boxes, *_curves(CURVE_STATUS_ABORTED, EMPTY_NAMED_ONE_BY_ONE))
        assert told["text"].count("Ug2=250") == EMPTY_NAMED_ONE_BY_ONE

    def test_many_curves_that_ended_short_still_leave_the_button_on_the_screen(
            self, boxes: List[Dict[str, str]]) -> None:
        told = _told(boxes, *_curves(CURVE_STATUS_PG2_BREAK, 77, points=5))
        assert len(told["text"].split("\n")) < LINES_THAT_FIT

    @pytest.mark.parametrize("status, ended_by, title", [
        (CURVE_STATUS_PG2_BREAK, None, "msg.Scan_summary_title"),
        (CURVE_STATUS_ABORTED, None, "msg.Scan_summary_title"),
        (CURVE_STATUS_USER_STOP, None, "msg.Scan_cut_short_title"),
        (CURVE_STATUS_HEATER_LOST, None, "msg.Scan_cut_short_title"),
        (CURVE_STATUS_COMPLETED, TimeoutError("no answer"), "msg.Scan_cut_short_title"),
    ])
    def test_its_title_says_whether_it_came_to_its_end(
            self, boxes: List[Dict[str, str]], status: str, ended_by: Any, title: str) -> None:
        assert _told(boxes, *_curves(status, 1, 4), ended_by=ended_by)["title"] == t(title)
