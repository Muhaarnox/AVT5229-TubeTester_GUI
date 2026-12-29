"""An error of a slot is heard: in the log, and by the user.

Qt prints it to a console and goes on. The program is started from an icon and
has no console: a button did nothing, and neither the user nor the log knew.
"""
from __future__ import annotations

import logging
import logging.handlers
import subprocess
import sys
import textwrap
import threading
from pathlib import Path
from typing import Iterator, List, Tuple

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox

from app import main as main_module, unexpected
from app.unexpected import UnexpectedErrors
from i18n_setup import t
from app.main_window import MainWindow
from lm19.simulator.session import SimulatorSession
from tests._sim_rig import wait_for
from tests._at_the_window import start_a_scan

pytestmark = pytest.mark.usefixtures("qapp")

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def errors(monkeypatch: pytest.MonkeyPatch) -> Iterator[UnexpectedErrors]:
    """... in the place of the ones the tests are run under."""
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    monkeypatch.setattr(threading, "excepthook", threading.excepthook)
    made = UnexpectedErrors()
    made.install()
    yield made


def _raised(what: str) -> Tuple:
    try:
        raise LookupError(what)
    except LookupError:
        return sys.exc_info()


def _boxes() -> List[QMessageBox]:
    QApplication.processEvents()
    return [box for box in QApplication.topLevelWidgets() if isinstance(box, QMessageBox) and box.isVisible()]


def test_it_is_written_whole_and_told(errors: UnexpectedErrors, caplog: pytest.LogCaptureFixture) -> None:
    sys.excepthook(*_raised("no such series"))
    (box,) = _boxes()
    assert box.windowTitle() == t("msg.Unexpected_title")
    assert "LookupError: no such series" in box.text()
    # the window under it is not shut: a voltage may stand on the tube
    assert not box.isModal() and box.windowModality() == Qt.WindowModality.NonModal
    (record,) = [one for one in caplog.records if one.name == "app.unexpected"]
    assert record.levelno == logging.CRITICAL and record.exc_info[1].args == ("no such series",)


def test_plots_that_fail_after_a_scan_are_told_and_its_summary_comes(
        errors: UnexpectedErrors, window: MainWindow, tester: SimulatorSession,
        monkeypatch: pytest.MonkeyPatch) -> None:
    summed_up: List[object] = []
    monkeypatch.setattr(window, "_show_scan_summary_dialog", lambda summary, **_how: summed_up.append(summary))

    def failed() -> None:
        raise LookupError("no such series")

    start_a_scan(window)
    monkeypatch.setattr(window.plot_mgr, "render_all", failed)
    window._stop_scan()             # (what was measured by then is kept)
    wait_for(lambda: bool(summed_up), 8.0)
    (box,) = _boxes()
    assert "LookupError: no such series" in box.text()


def test_the_log_is_named(errors: UnexpectedErrors, tmp_path: Path) -> None:
    handler = logging.handlers.RotatingFileHandler(tmp_path / "app.log", encoding="utf-8", delay=True)
    logging.getLogger().addHandler(handler)
    try:
        sys.excepthook(*_raised("no such series"))
        (box,) = _boxes()
        assert t("msg.Unexpected_log", path=handler.baseFilename) in box.text()
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()


def test_one_that_comes_with_every_tick_is_told_once(
        errors: UnexpectedErrors, caplog: pytest.LogCaptureFixture) -> None:
    """... and written once, with its stack; of the rest the count."""
    for tick in range(1, 13):
        sys.excepthook(*_raised(f"tick {tick}"))
    assert len(_boxes()) == 1
    first, tenth = [one for one in caplog.records if one.name == "app.unexpected"]
    assert first.exc_info[1].args == ("tick 1",)
    assert "10th" in tenth.getMessage() and tenth.exc_info is None


def _presses(button: str) -> None:
    """A button of the program that writes a file where there is no folder:
    the error comes out of the library, on one line of it whichever button."""
    space = {"__name__": f"app.{button}"}
    exec("import pathlib\ndef press():\n    pathlib.Path('no such folder/x').write_text('x')\n", space)
    try:
        space["press"]()
    except OSError:
        sys.excepthook(*sys.exc_info())


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> List[float]:
    """The time, set by hand."""
    now = [1000.0]
    monkeypatch.setattr(unexpected.time, "monotonic", lambda: now[0])
    return now


def test_each_button_that_fails_to_write_is_told(errors: UnexpectedErrors, clock: List[float]) -> None:
    """All of them but the first were silent for the rest of the session."""
    _presses("saves_a_scan")
    _presses("saves_a_picture")
    assert len(_boxes()) == 2


def test_one_pressed_again_is_told_again(errors: UnexpectedErrors, clock: List[float]) -> None:
    """... a timer that fails twice a second is not: after a few times it has
    to be quiet for a minute."""
    told = []
    for at_s in (0.0, 0.5, 2.0, 4.0, 6.0, 8.0, 40.0, 101.0):
        clock[0] = 1000.0 + at_s
        _presses("saves")
        boxes = _boxes()
        told.append(len(boxes))
        for box in boxes:
            box.accept()
    assert told == [1, 0, 1, 1, 0, 0, 0, 1]


def test_of_many_a_few_have_a_box(errors: UnexpectedErrors, clock: List[float]) -> None:
    """Thirty places that failed at once made thirty boxes."""
    for number in range(7):
        _presses(f"button_{number}")
    boxes = _boxes()
    assert len(boxes) == 3
    assert [box.informativeText() for box in boxes].count(t("msg.More_in_the_log", count=4)) == 1


def test_what_the_window_knows_of_the_tester_stands_beside_it(errors: UnexpectedErrors) -> None:
    errors.of_the_tester = lambda: "The scan goes on."
    sys.excepthook(*_raised("no such series"))
    (box,) = _boxes()
    assert "The scan goes on." in box.text()


def test_a_window_that_cannot_say_keeps_no_message_back(errors: UnexpectedErrors) -> None:
    def fails() -> str:
        raise LookupError("nor this")

    errors.of_the_tester = fails
    sys.excepthook(*_raised("no such series"))
    assert any("no such series" in box.text() for box in _boxes())


def test_over_a_window_that_shuts_the_others_it_can_be_closed(errors: UnexpectedErrors, qtbot) -> None:
    """The calibration wizard is one: "OK" of the message heard nothing. The
    wizard gone, the message stays: nobody may have read it yet."""
    wizard = QDialog()
    qtbot.addWidget(wizard)
    wizard.setModal(True)
    wizard.show()
    assert QApplication.activeModalWidget() is wizard
    sys.excepthook(*_raised("no such series"))
    (box,) = _boxes()
    assert box.parentWidget() is wizard
    wizard.accept()
    assert _boxes() == [box] and box.parentWidget() is None


def test_the_window_closed_they_go_with_it(errors: UnexpectedErrors) -> None:
    """What they say of its buttons is no longer so."""
    sys.excepthook(*_raised("no such series"))
    assert len(_boxes()) == 1
    errors.put_away()
    assert _boxes() == []


def test_the_second_does_not_take_the_first_away(errors: UnexpectedErrors) -> None:
    """Two that have nothing to do with each other: whoever has not read the
    first yet still can."""
    sys.excepthook(*_raised("the first"))
    try:
        [][1]
    except IndexError:
        sys.excepthook(*sys.exc_info())
    both = _boxes()
    assert sorted("the first" in box.text() for box in both) == [False, True]
    for box in both:
        box.accept()
    assert _boxes() == [] and not errors._open


def test_one_of_a_thread_is_told_too(errors: UnexpectedErrors) -> None:
    """... by the thread of the window, which alone may build one."""
    thread = threading.Thread(target=lambda: [][1])
    thread.start()
    thread.join()
    assert not [box for box in QApplication.topLevelWidgets() if isinstance(box, QMessageBox) and box.isVisible()]
    (box,) = _boxes()
    assert "IndexError" in box.text()


@pytest.mark.parametrize("ends", [KeyboardInterrupt, SystemExit])
def test_the_end_of_the_program_is_no_error_of_it(
        errors: UnexpectedErrors, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
        ends: type) -> None:
    passed_on: List[type] = []
    monkeypatch.setattr(sys, "__excepthook__", lambda kind, *_more: passed_on.append(kind))
    try:
        raise ends
    except ends:
        sys.excepthook(*sys.exc_info())
    assert passed_on == [ends] and _boxes() == [] and not caplog.records


def test_the_program_listens_from_its_start(monkeypatch: pytest.MonkeyPatch) -> None:
    """... before its window is built: that may fail too."""
    done: List[str] = []
    monkeypatch.setattr(main_module, "_setup_logging", lambda: None)
    monkeypatch.setattr(main_module, "QApplication", lambda _argv: QApplication.instance())
    monkeypatch.setattr(main_module, "configure_application", lambda _app: None)
    monkeypatch.setattr(main_module, "translate_qt", lambda _app, _locale: None)
    monkeypatch.setattr(main_module.UnexpectedErrors, "install", lambda _self: done.append("listens"))

    class _Built(Exception):
        pass

    def window() -> None:
        done.append("window")
        raise _Built("no window")

    said: List[str] = []
    monkeypatch.setattr(main_module, "MainWindow", window)
    monkeypatch.setattr(QMessageBox, "critical", lambda _over, _title, text: said.append(text))
    # a program without a window ends, and does not leave the user looking
    # for one
    assert main_module.main() == 1
    assert done == ["listens", "window"]
    assert len(said) == 1 and "_Built: no window" in said[0]


def test_qt_hands_it_over() -> None:
    """In a process of its own: here the tests listen themselves."""
    said = subprocess.run([sys.executable, "-c", textwrap.dedent("""
        import logging, sys
        from PySide6.QtCore import QTimer
        from PySide6.QtWidgets import QApplication, QMessageBox
        import i18n_setup; i18n_setup.setup("en")
        from app.unexpected import UnexpectedErrors
        logging.basicConfig(stream=sys.stdout)
        app = QApplication(["-platform", "offscreen"])
        UnexpectedErrors(app).install()
        QTimer.singleShot(0, lambda: {}["gone"])
        QTimer.singleShot(200, lambda: (print("boxes", sum(isinstance(w, QMessageBox) for w in app.topLevelWidgets())), app.quit()))
        app.exec()
        """)], cwd=ROOT, capture_output=True, text=True, timeout=30, env=_offscreen())
    assert "KeyError: 'gone'" in said.stdout and "boxes 1" in said.stdout, (said.stdout, said.stderr)


def _offscreen() -> dict:
    import os
    return {**os.environ, "QT_QPA_PLATFORM": "offscreen", "PYTHONPATH": str(ROOT)}
