"""One model is fitted on a thread of its own, as the comparison of all of them is.

To a scan of 19 points it takes up to 27 s, and a window that fitted heard
nothing meanwhile, an emergency stop least of all.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import replace
from functools import partial
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List
from unittest.mock import MagicMock

import pytest
from PySide6.QtCore import QThread
from PySide6.QtWidgets import QApplication, QDialog

import app.main as main_module
import app.model_dialog as model_dialog
from app.main_window import MainWindow
from app.model_dialog import ModelDialog
from i18n_setup import t
from lm19.constants import MODEL_TYPE_KOREN, TOPOLOGY_TRIODE
from lm19.tube_sim import quick_triode
from tests._sim_rig import wait_for

pytestmark = pytest.mark.usefixtures("qapp")


class _Fitter:
    """Counts till it is told to come to its end."""

    def __init__(self) -> None:
        self.go_on = threading.Event()
        self.handed: List[tuple] = []
        self.comes_to: Any = None

    def __call__(self, points: List[Dict], topology: str) -> Any:
        self.handed.append((len(points), topology))
        assert self.go_on.wait(8.0)
        if isinstance(self.comes_to, Exception):
            raise self.comes_to
        return self.comes_to


@pytest.fixture
def fitter(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Fitter]:
    made = _Fitter()
    model, _points = quick_triode("12AU7")
    made.comes_to = SimpleNamespace(model=model, rms_error=0.21, rms_pct=1.4, quality="good", warnings=[])
    monkeypatch.setitem(model_dialog.MODEL_REGISTRY, MODEL_TYPE_KOREN, replace(
        model_dialog.MODEL_REGISTRY[MODEL_TYPE_KOREN], fitter=made))
    yield made
    made.go_on.set()


@pytest.fixture
def dialog(fitter: _Fitter) -> Iterator[ModelDialog]:
    made = ModelDialog(points=quick_triode("12AU7")[1], is_triode=True, series_name="T1")
    made.model_type_combo.setCurrentIndex(made.model_type_combo.findData(MODEL_TYPE_KOREN))
    made.fit_radio.setChecked(True)
    yield made
    fitter.go_on.set()
    wait_for(lambda: made._fit_worker is None and made._compare_worker is None)
    made.deleteLater()


def _what_can_be_asked(dialog: ModelDialog) -> List[bool]:
    return [widget.isEnabled() for widget in (
        dialog._add_btn, dialog.model_type_combo, dialog.ref_radio, dialog.fit_radio, dialog._compare_btn,
        dialog._add_selected_btn)]


def test_the_window_lives_meanwhile(dialog: ModelDialog, fitter: _Fitter) -> None:
    ended: List[int] = []
    dialog.finished.connect(ended.append)
    dialog._add_btn.click()
    wait_for(lambda: bool(fitter.handed))
    assert fitter.handed == [(len(dialog._points), TOPOLOGY_TRIODE)]
    assert dialog.fit_info.text() == t("model.Fitting") and ended == []
    assert _what_can_be_asked(dialog) == [False] * 6
    # the ranges are those that stand in the end
    dialog.ua_stop.setValue(420)
    fitter.go_on.set()
    wait_for(lambda: bool(ended))
    ((model, grid, label),) = dialog.results_multi()
    assert ended == [QDialog.DialogCode.Accepted] and model is fitter.comes_to.model
    assert grid.ua[1] == 420 and label == t("model.Label_fit", type="T1, Koren", rms="0.21")


def test_one_that_fails_says_why_and_another_can_be_asked_for(dialog: ModelDialog, fitter: _Fitter) -> None:
    fitter.comes_to = ValueError("too few points")
    fitter.go_on.set()
    dialog._add_btn.click()
    wait_for(lambda: dialog._fit_worker is None)
    assert dialog.fit_info.text() == "too few points" and dialog.results_multi() == []
    assert _what_can_be_asked(dialog) == [True] * 6


def test_one_given_up_brings_nothing(dialog: ModelDialog, fitter: _Fitter) -> None:
    ended: List[int] = []
    dialog.finished.connect(ended.append)
    dialog._add_btn.click()
    worker = dialog._fit_worker
    worker.cleanup = partial(worker.cleanup, timeout_ms=20)
    dialog.reject()
    # (it cannot be broken off: it is kept till it has come to its end)
    assert ended == [QDialog.DialogCode.Rejected] and dialog._fit_worker is worker
    fitter.go_on.set()
    wait_for(lambda: dialog._fit_worker is None)
    assert dialog.results_multi() == [] and len(ended) == 1


def test_the_comparison_that_runs_is_given_up_for_it(
        dialog: ModelDialog, fitter: _Fitter, monkeypatch: pytest.MonkeyPatch) -> None:
    """The dialog closes on the model that was asked for."""
    compares = threading.Event()
    monkeypatch.setattr("lm19.model_compare.compare_all_models", lambda *_a, **_k: compares.wait(8.0) and [])
    dialog._compare_btn.click()
    assert not dialog._compare_btn.isEnabled() and dialog._add_btn.isEnabled()
    try:
        dialog._add_btn.click()
        assert dialog._compare_worker.told_to_stop
    finally:
        compares.set()
    wait_for(lambda: dialog._compare_worker is None)
    # (nor can another one be begun beside the fit)
    assert not dialog._compare_btn.isEnabled() and dialog._fit_worker is not None


class _GoesOn(QThread):
    def __init__(self, parent: Any) -> None:
        super().__init__(parent)
        self.enough = threading.Event()

    def run(self) -> None:
        self.enough.wait(8.0)


@pytest.mark.smoke_ui
@pytest.mark.parametrize("goes_on", [True, False])
def test_the_program_ends_over_one_that_goes_on(
        window: MainWindow, qapp: QApplication, monkeypatch: pytest.MonkeyPatch, goes_on: bool) -> None:
    """Destroyed under way, its thread aborted the process."""
    for name in ("UnexpectedErrors", "StopInReach", "EndsFromOutside", "configure_application", "translate_qt"):
        monkeypatch.setattr(main_module, name, MagicMock())
    monkeypatch.setattr(main_module, "MainWindow", lambda: window)
    monkeypatch.setattr(main_module, "QApplication", lambda _argv: qapp)
    monkeypatch.setattr(main_module, "_setup_logging", lambda: "")
    monkeypatch.setattr(QApplication, "exec", lambda *_args: 3)
    monkeypatch.setattr(logging, "shutdown", lambda: None)
    at_once: List[int] = []
    monkeypatch.setattr(main_module.os, "_exit", at_once.append)
    thread = _GoesOn(QDialog(window))
    if goes_on:
        thread.start()
    try:
        assert main_module.main() == 3
    finally:
        thread.enough.set()
        thread.wait()
    assert at_once == [3] * goes_on
