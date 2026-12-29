"""What of S, R and K was measured is shown, and how well.

The anode of an EF86 moves its current by less than the tester tells apart in
a third of the repeats: with the R that could not be read its S was thrown
away, and the user read "not enough data". And the ± beside S was the same for
four points and for twenty-two.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import pytest
from PySide6.QtWidgets import QMessageBox, QTableWidget

import app.srk_widget as srk_widget
from app.main_window import MainWindow
from app.srk_widget import SrkController, SrkResultsDialog, SrkWorker
from i18n_setup import t
from lm19.analysis import estimate_srk_uncertainty, noise_of_a_current
from lm19.app_config import AppConfig
from lm19.calibration import CalibrationData
from lm19.label_formats import NO_VALUE
from lm19.srk import SrkSettings, ZoneFit, measure_srk
from tests._fake_device import HoldsWhatItIsTold
from tests.scan_test_helpers import _tester_with

pytestmark = pytest.mark.usefixtures("qapp")

Repeat = Tuple[Optional[float], Optional[float]]
OF_ITS_S = {"s_rel": 0.2, "r_rel": None, "k_rel": None}


def _settings(**more: Any) -> SrkSettings:
    return SrkSettings(**{**dict(
        ua_min=200.0, ua_max=220.0, ug1_min=-2.2, ug1_max=-1.8, ug2=140.0, samples=1, settle_s=0.0,
        settle_per_volt_s=0.0, settle_base_s=0.0, calibration=CalibrationData()), **more})


def _results(monkeypatch: pytest.MonkeyPatch, *repeats: Repeat) -> Tuple[List[Dict], List[str]]:
    """What a worker hands over when its repeats give these S and R: the
    results, or why there are none."""
    given = iter(repeats)

    def measured(_client: Any, settings: SrkSettings, **_more: Any) -> tuple:
        s, r = next(given)
        return s, r, None if s is None or r is None else s * r, [
            {"ua": 200.0, "ug1": -2.0, "ug2": 140.0, "ia": 3.0}], (
            dict(OF_ITS_S) if r is None else {"s_rel": 0.2, "r_rel": 0.4, "k_rel": 0.45})

    monkeypatch.setattr(srk_widget, "fit_zone_to_limits", lambda _client, settings, stop=None: ZoneFit(settings))
    monkeypatch.setattr(srk_widget, "measure_srk", measured)
    worker = SrkWorker(HoldsWhatItIsTold(), _settings(), repeats=len(repeats))
    finished: List[List[Dict]] = []
    failed: List[str] = []
    worker.finished_result.connect(finished.append)
    worker.failed.connect(failed.append)
    worker._execute()
    return finished[0] if finished else [], failed


def _line_of(results: List[Dict]) -> str:
    controller = SrkController()
    lines: List[str] = []
    controller.label_changed.connect(lines.append)
    controller._on_finished(results)
    return lines[-1]


class TestSWithoutR:

    def test_it_is_a_result_and_the_line_says_what_is_missing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        results, failed = _results(monkeypatch, (1.85, None))
        assert not failed
        line = _line_of(results).split("\n")
        assert line[0].startswith(t("srk.label_srk", s="1.85", r=NO_VALUE, k=NO_VALUE))
        assert line[1:] == [t("srk.label_uncertainty_of_s", s="20"), t("srk.No_r")]

    def test_r_of_some_repeats_is_theirs_and_said_to_be(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """S is the mean of all of them."""
        results, _failed = _results(monkeypatch, (1.8, None), (1.9, 2000.0), (2.0, None))
        line = _line_of(results).split("\n")
        assert line[0].startswith(t("srk.label_srk", s="1.90", r="2000.00", k="3800.00"))
        assert t("srk.R_of_some_repeats", count=1, total=3) in line

    def test_without_s_there_is_no_result(self, monkeypatch: pytest.MonkeyPatch) -> None:
        assert _results(monkeypatch, (None, 50.0), (None, None)) == ([], [t("srk.Not_enough_data")])

    def test_the_table_of_the_repeats_shows_it(self, monkeypatch: pytest.MonkeyPatch, qapp: Any) -> None:
        results, _failed = _results(monkeypatch, (1.8, None), (1.9, None))
        dialog = SrkResultsDialog(results)
        table = dialog.findChildren(QTableWidget)[0]
        rows = [[table.item(row, column).text() for column in range(1, 4)] for row in range(table.rowCount())]
        assert rows == [["1.80 ±20%", NO_VALUE, NO_VALUE], ["1.90 ±20%", NO_VALUE, NO_VALUE],
                        ["1.85 ±20%", NO_VALUE, NO_VALUE]]
        next(button for button in dialog.findChildren(srk_widget.QDialogButtonBox)[0].buttons()
             if button.text() == t("srk.Copy")).click()
        copied = qapp.clipboard().text().split("\n")
        assert copied[1].split("\t") == ["1", "1.80", "20", NO_VALUE, "", NO_VALUE, ""]

    def test_it_is_saved_by_hand(self, window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
        window.srk.srk_results, _failed = _results(monkeypatch, (1.8, None), (1.9, None))
        record = window.by_hand._record((window.lamp_combo.currentText(), "L1"), [], True)
        assert record["srk"] == {"s": pytest.approx(1.85), "r": None, "k": None,
                                 "uncertainty": {"s_rel": pytest.approx(0.2)}}
        monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *_a: None))
        window.by_hand.save([])      # (into a file and into the comparison)
        tab = window.compare_tab
        assert tab.rows.entries[-1]["data"]["srk"]["r"] is None
        # ... where a value that is not there does not read as zero ohms
        tab.table.selectRow(len(tab.rows.entries) - 1)
        assert tab.details.srk.text() == t("compare.SRK_line", s="1.85", r=NO_VALUE, k=NO_VALUE)


    @pytest.mark.parametrize("tube, reads, kept", [
        ("EL84", {"uh": 6.2, "ih": 0.74}, (6.2, 0.0)), ("PCC84", {"uh": 7.1, "ih": 0.3}, (0.0, 0.3))])
    def test_and_with_the_heater_it_was_read_on(
            self, window: MainWindow, monkeypatch: pytest.MonkeyPatch, tube: str,
            reads: Dict[str, float], kept: tuple) -> None:
        """Its record said that the tube was cold."""
        window.srk.srk_results, _failed = _results(monkeypatch, (1.8, None))
        window.srk.srk_points = [{"ua": 250.0, "ug1": -7.0, "ug2": 250.0, "ia": 48.0, **reads}]
        said = window.by_hand._record((tube, "L1"), [], True)["scan"]
        assert (said["uh"], said["ih"]) == kept
        # ... and without it the points of the Manual tab speak, or nobody
        own = [{"ua": 250.0, "ug1": -7.0, "ug2": 250.0, "ia": 48.0, "uh": 5.9, "ih": 0.28}]
        said = window.by_hand._record((tube, "L1"), own, False)["scan"]
        assert (said["uh"], said["ih"]) == ((5.9, 0.0) if kept[0] else (0.0, 0.28))
        said = window.by_hand._record((tube, "L1"), [], False)["scan"]
        assert (said["uh"], said["ih"]) == (0.0, 0.0)


class TestATubeThatDrawsNothing:
    """Dead, cold, or with the zone in its cut-off: S of 0.00 was handed over,
    and the program broke off over it."""

    @pytest.mark.parametrize("repeats", [((0.0, None),), ((0.002, None), (-0.006, None))])
    def test_is_told_like_any_other(self, monkeypatch: pytest.MonkeyPatch, repeats: Tuple[Repeat, ...]) -> None:
        results, failed = _results(monkeypatch, *repeats)
        assert not failed
        assert _line_of(results).startswith(t("srk.label_srk", s="0.00", r=NO_VALUE, k=NO_VALUE))
        assert SrkResultsDialog(results).findChildren(QTableWidget)

    def test_is_kept_with_its_scan(self, monkeypatch: pytest.MonkeyPatch) -> None:
        results, _failed = _results(monkeypatch, (0.0, None))
        controller = SrkController()
        kept: List[Dict] = []
        controller.measurement_ready.connect(lambda record, _points: kept.append(record))
        controller._pending_points = [{"ua": 200.0, "ug1": -2.0, "ug2": 140.0, "ia": 0.0}]
        controller._pending_meta = {"tube_type": "EF86", "lamp_id": "D1"}
        controller._on_finished(results)
        assert (kept[0]["tube_type"], kept[0]["srk"]["s"], kept[0]["srk"]["r"]) == ("EF86", 0.0, None)


class TestTheUncertaintyKnowsTheSweep:

    @pytest.mark.parametrize("levels", [2, 3, 11, 26])
    def test_s_is_that_of_a_line_through_its_points(self, levels: int) -> None:
        """... evenly spaced from one edge of the zone to the other: of the
        same error of each the slope has the less, the farther they stand from
        their middle in sum."""
        half = 0.2
        at = [-half + 2 * half * n / (levels - 1) for n in range(levels)]
        less = math.sqrt(2 * half ** 2 / sum(volts ** 2 for volts in at))
        two, many = (estimate_srk_uncertainty(10.0, 40.0, 10.0, half, 5, levels=n) for n in (2, levels))
        assert many["s_rel"] == pytest.approx(less * two["s_rel"])
        assert two == estimate_srk_uncertainty(10.0, 40.0, 10.0, half, 5)

    def test_r_keeps_what_its_two_anode_voltages_cannot_tell(self) -> None:
        """More levels average the noise of the current and not a volt of the
        anode, which is the same for all of them."""
        quiet, noisy = 40.0, 4000.0
        for r, gains in ((quiet, False), (noisy, True)):
            two, many = (estimate_srk_uncertainty(2.0, r, 10.0, 0.2, 5, levels=n)["r_rel"] for n in (2, 11))
            assert many >= 1.0 / 10.0                    # (a volt of ten)
            assert (many < 0.5 * two) is gains

    def test_and_how_large_the_current_was(self) -> None:
        """A tube has a noise of its own, a share of its current: of two with the
        same slopes the one at 150 mA is told the less surely."""
        said = {ma: measure_srk(_tester_with(lambda ua, ug1, _ug2, ma=ma: (ma + 5.0 * ug1 + ua / 40.0, 0.0)),
                                _settings(is_triode=True, ug1_step=0.0))[-1] for ma in (20.0, 150.0)}
        assert said[150.0]["r_rel"] > 1.5 * said[20.0]["r_rel"]

    def test_the_largest_of_its_readings_that_is(self, monkeypatch: pytest.MonkeyPatch) -> None:
        by: List[float] = []
        monkeypatch.setattr("lm19.srk.estimate_srk_uncertainty", lambda *_a, sigma_ia, **_k: by.append(sigma_ia) or {})
        points = measure_srk(_tester_with(lambda ua, ug1, _ug2: (100.0 + 20.0 * ug1 + (ua - 200.0) * 2.0, 0.0)),
                             _settings(is_triode=True, ug1_step=0.0))[3]
        least, most = (noise_of_a_current(pick(point["ia"] for point in points)) for pick in (min, max))
        assert by == [pytest.approx(most)] and most > 1.5 * least

    def test_the_measurement_says_how_many_it_took(self) -> None:
        def currents(ua: float, ug1: float, _ug2: float) -> Tuple[float, float]:
            return max(0.0, 20.0 + 5.0 * ug1 + ua / 40.0), 0.0

        said = {step: measure_srk(_tester_with(currents), _settings(is_triode=True, ug1_step=step))[-1]
                for step in (0.0, AppConfig.srk_ug1_step)}
        assert said[AppConfig.srk_ug1_step]["s_rel"] < 0.75 * said[0.0]["s_rel"]
