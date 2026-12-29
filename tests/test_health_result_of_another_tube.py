"""The result panel of Health shows the result of the test it stands for.

A test stopped by either Stop button or by the emergency stop leaves no
result — and the panel went on showing the result of the test before,
of another tube: "Ia 39.13 mA … the data sheet of EL90 gives no values"
under an EL84 selected and tested. A new test now takes the panel back
to "no result" as it starts; whatever ends it, the panel shows only what
that test gave.
"""
from __future__ import annotations

from typing import Any, Dict, List

import pytest
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QApplication


from app import health_references, health_run, health_tab as health_tab_module
from i18n_setup import t
from lm19 import health_refs
from lm19.config import find_lamp, load_lamps
from lm19.constants import TOPOLOGY_TRIODE_CONNECTED
from tests.test_health_test_always_ends import (
    ENDINGS,
    TUBE,
    _Rig,
    dialogs,  # noqa: F401  (fixture)
)

# what the panel shows of no result, widget by widget
NONE_TEXTS = {
    "index": "health.Index_none",
    "verdict": "health.Verdict_none",
    "pct": "health.Result_pct_none",
    "ia_abs": "health.Result_ia_none",
    "srk": "health.Result_srk_none",
    "sg2": "health.Result_sg2_none",
    "emission": "health.Emission_none",
}
# the endings that bring no result of their own
STOPS = sorted(name for name in ENDINGS if name != "a result")


def _other_tube_result() -> Dict:
    """The result of a test of another tube, every row of the panel
    filled."""
    return {"tube_type": "EL90", "lamp_id": "L7",
            "srk": {"s": 4.1, "r": 9.6, "k": 39.4, "sg2": 0.8,
                    "mu_g1g2": 15.0},
            "health": {"index": 87.0, "verdict": "good",
                       "reference_no_values_for": TOPOLOGY_TRIODE_CONNECTED,
                       "raw": {"ia_op": 39.13},
                       "metrics": {"ia_pct": 81.5, "s_pct": 94.0,
                                   "r_pct": 102.0, "k_pct": 96.0,
                                   "emission_ratio": 0.93}}}


def _shown(tab: Any) -> Dict[str, str]:
    return {name: getattr(tab.result, name).text() for name in NONE_TEXTS}


def _no_result() -> Dict[str, str]:
    return {name: t(key) for name, key in NONE_TEXTS.items()}


class _Worker(QObject):
    """Stands for the Health worker: started, it sends nothing."""
    progress = Signal(object)
    finished_result = Signal(object)
    failed = Signal(str)
    protection_triggered = Signal(object)
    finished = Signal()

    def __init__(self, **_more: Any) -> None:
        super().__init__()

    def start(self) -> None:
        pass

    def isRunning(self) -> bool:
        return False

    def cleanup(self) -> bool:
        return True

    def stop(self) -> None:
        pass


def _start(rig: _Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(health_run, "HealthWorker", _Worker)
    lamp = find_lamp(load_lamps(), TUBE)
    rig.tab._launch_health_worker(object(), lamp, "L1", "", {})


@pytest.fixture
def rig(qapp: QApplication) -> Any:  # noqa: F811
    # (the references asked for are none of the operator's)
    built = _Rig()
    built.tab.result.show_test(_other_tube_result())
    built.tab.result.measurement = _other_tube_result()
    assert _shown(built.tab) != _no_result()
    yield built
    built.tab.close()


class TestANewTestTakesTheOldResultOff:

    def test_on_its_start(self, rig: _Rig,
                          monkeypatch: pytest.MonkeyPatch) -> None:
        _start(rig, monkeypatch)
        assert _shown(rig.tab) == _no_result()
        assert rig.tab.result.off_point.isHidden()
        assert rig.tab.result.bias.isHidden()

    def test_and_nothing_is_left_to_save_as_a_type_reference(
            self, rig: _Rig, monkeypatch: pytest.MonkeyPatch,
            dialogs: List[str]) -> None:  # noqa: F811
        _start(rig, monkeypatch)
        assert rig.tab.result.measurement is None
        rig.tab._save_as_type_ref()
        assert dialogs == [t("health.No_result_to_save_ref")]

    @pytest.mark.parametrize("ending", STOPS)
    def test_a_test_ended_without_a_result_shows_none(
            self, rig: _Rig, monkeypatch: pytest.MonkeyPatch,
            dialogs: List[str], ending: str) -> None:  # noqa: F811
        _start(rig, monkeypatch)
        ENDINGS[ending](rig, monkeypatch)
        assert _shown(rig.tab) == _no_result()

    def test_what_the_worker_has_measured_reaches_the_tab(
            self, rig: _Rig, monkeypatch: pytest.MonkeyPatch) -> None:
        heard: List[Dict] = []
        monkeypatch.setattr(type(rig.tab.run), "_on_finished", lambda _run, measurement: heard.append(measurement))
        _start(rig, monkeypatch)
        rig.tab.worker.finished_result.emit({"tube_type": TUBE})
        assert heard == [{"tube_type": TUBE}]

    def test_a_test_with_a_result_shows_its_own(
            self, rig: _Rig, monkeypatch: pytest.MonkeyPatch) -> None:
        """The control: the panel still shows a result — the new one."""
        _start(rig, monkeypatch)
        monkeypatch.setattr(health_tab_module, "save_with_recovery",
                            lambda *args, **kwargs: None)
        monkeypatch.setattr(health_references, "load_personal_baseline",
                            lambda *args: {"reference": {}})
        monkeypatch.setattr(rig.tab.history, "reload", lambda *args: None)
        new = _other_tube_result()
        new.update(tube_type=TUBE, lamp_id="L1")
        new["health"]["raw"]["ia_op"] = 47.25
        rig.tab.run._on_finished(new)
        assert _shown(rig.tab) != _no_result()
        assert "47.25" in rig.tab.result.ia_abs.text()
        assert rig.tab.result.measurement is new


class TestTheLampIsChangedWhileTheTestRuns:
    """What a test is of was settled when it started."""

    @staticmethod
    def _finish(rig: _Rig, monkeypatch: pytest.MonkeyPatch) -> Dict:
        monkeypatch.setattr(health_tab_module, "save_with_recovery",
                            lambda *args, **kwargs: None)
        monkeypatch.setattr(health_references, "load_personal_baseline",
                            lambda *args: {"reference": {}})
        result = _other_tube_result()
        result.update(tube_type=TUBE, lamp_id="L1")
        rig.tab.run._on_finished(result)
        return result

    def test_its_result_does_not_stand_under_the_tube_chosen_meanwhile(
            self, rig: _Rig, monkeypatch: pytest.MonkeyPatch) -> None:
        _start(rig, monkeypatch)
        combo = rig.tab.tube_combo
        combo.setCurrentIndex(combo.findText("6P1P"))
        result = self._finish(rig, monkeypatch)
        assert _shown(rig.tab) == _no_result()
        combo.setCurrentIndex(combo.findText(TUBE))
        assert _shown(rig.tab) != _no_result() and rig.tab.result.measurement is result

    def test_the_record_has_the_date_of_the_lamp_tested(
            self, rig: _Rig, monkeypatch: pytest.MonkeyPatch) -> None:
        """The next lamp is entered while this one is measured."""
        rig.tab.lamp_panel.set_mfg_date("1975-03")
        _start(rig, monkeypatch)
        rig.tab.lamp_panel.set_mfg_date("2001-01")
        assert self._finish(rig, monkeypatch)["mfg_date"] == "1975-03"
        # one without a date writes none
        rig.tab.lamp_panel.set_mfg_date("")
        _start(rig, monkeypatch)
        rig.tab.lamp_panel.set_mfg_date("2001-01")
        assert "mfg_date" not in self._finish(rig, monkeypatch)


    def test_the_name_on_the_panel_is_that_of_the_lamp_on_it(
            self, rig: _Rig, monkeypatch: pytest.MonkeyPatch) -> None:
        """The first test of a lamp makes its baseline, and the panel took the
        name of that: the next lamp was tested, and saved, as "EL84_L1"."""
        monkeypatch.setattr(health_tab_module, "save_with_recovery",
                            lambda *args, **kwargs: None)
        _start(rig, monkeypatch)
        tab = rig.tab
        tab.tube_combo.setCurrentIndex(tab.tube_combo.findText("6P1P"))
        tab.lamp_id_edit.setText("NEXT")
        result = _other_tube_result()
        result.update(tube_type=TUBE, lamp_id="L1", name=f"{TUBE}_L1")
        tab.run._on_finished(result)
        assert health_refs.load_personal_baseline(TUBE, "L1")["name"] == f"{TUBE}_L1"
        assert tab.name_edit.text() == "6P1P_NEXT"
        assert tab.references.baseline_info.text() == t("health.Baseline_not_found")
        # the lamp that was tested finds it, once it is on the panel again
        tab.tube_combo.setCurrentIndex(tab.tube_combo.findText(TUBE))
        tab.lamp_id_edit.setText("L1")
        assert tab.references.baseline_info.text() != t("health.Baseline_not_found")


class TestAnotherTubeIsSelected:
    """The result of an ECC35 stood beside the plan of an ECL82T."""

    @staticmethod
    def _select(rig: _Rig, tube_type: str) -> None:
        index = rig.tab.tube_combo.findText(tube_type)
        assert index >= 0, tube_type
        rig.tab.tube_combo.setCurrentIndex(index)

    def test_the_result_goes_and_comes_back_with_its_tube(
            self, rig: _Rig, dialogs: List[str]) -> None:  # noqa: F811
        tested = _other_tube_result()["tube_type"]
        other = next(lamp.tube_type for lamp in load_lamps()
                     if lamp.tube_type not in (tested, rig.tab.tube_combo.currentText()))
        self._select(rig, tested)
        shown = _shown(rig.tab)
        assert shown != _no_result()
        self._select(rig, other)
        assert _shown(rig.tab) == _no_result()
        assert rig.tab.result.bias.isHidden() and rig.tab.result.off_point.isHidden()
        # what is not shown is not saved either
        rig.tab._save_as_type_ref()
        assert dialogs == [t("health.No_result_to_save_ref")]
        self._select(rig, tested)
        assert _shown(rig.tab) == shown

    def test_so_does_the_word_that_the_test_is_done(
            self, rig: _Rig, monkeypatch: pytest.MonkeyPatch) -> None:
        """"100 %", "State: done" stood over the plan of another tube."""
        def says() -> tuple:
            return tab.run.progress.value(), tab.run.live_state.text(), tab.run.progress_label.text()

        done = (100, t("health.State_done"), t("health.Progress_completed"))
        nothing = (0, t("health.State_idle"), t("health.Progress_idle"))
        tab = rig.tab
        self._select(rig, TUBE)
        _start(rig, monkeypatch)
        result = TestTheLampIsChangedWhileTheTestRuns._finish(rig, monkeypatch)
        assert result["tube_type"] == TUBE and says() == done
        self._select(rig, "6P1P")
        assert says() == nothing
        self._select(rig, TUBE)
        assert says() == done
        # ... a test that runs, or one that ended while another tube is chosen,
        # says so itself
        _start(rig, monkeypatch)
        running = says()
        self._select(rig, "6P1P")
        assert says() == running
        TestTheLampIsChangedWhileTheTestRuns._finish(rig, monkeypatch)
        assert says() == done
