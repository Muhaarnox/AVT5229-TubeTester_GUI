"""Scan/SRK core failure visibility.

Pins:
- out-of-tolerance settle → warning + ``stats`` counter →
  ``scan_summary`` keys → summary dialog extras;
- Ia outlier re-read → warning + counter;
- Er flag / dead heater mid-SRK → typed error (not garbage S/R/K);
- dropped ``reset_outputs`` returns a reason code (a request while
  a reset runs is not dropped: it waits);
- SRK uncertainty reaches the label suffix and the saved dict.
"""

from __future__ import annotations

from typing import Dict, List, Optional
from unittest.mock import MagicMock

import pytest


from lm19.analysis import estimate_srk_uncertainty, relative_uncertainty
from lm19.calibration import CalibrationData
from i18n_setup import translator_for
from lm19.scan.io import _read_measurement_point, _set_param_with_settle
from lm19.scan.events import COUNT_OFF_SETPOINT, COUNT_READ_AGAIN, COUNT_UNSTABLE
from tests._fake_device import IaRangeByValue

IDENTITY_CAL = CalibrationData()


class _FakeClient(IaRangeByValue):
    """Minimal LM19Serial stand-in: scripted get_param values."""

    def __init__(self, real_values: Dict[str, object],
                 set_values: Optional[Dict[str, float]] = None):
        self._real = dict(real_values)
        self._set = dict(set_values or {})
        self.set_calls: List = []

    def set_param(self, name, value):
        self.set_calls.append((name, value))

    def get_param(self, name, real=True):
        src = self._real if real else self._set
        # Er is read with real=False by _read_measurement_point — fall
        # back to the real-values dict for scripted flags.
        v = src.get(name, self._real.get(name, 0))
        if callable(v):
            return v()
        return v

    def is_open(self):
        return True


# ── settle out-of-tolerance ──────────────────────────────────────────

class TestSettleOutOfTolerance:

    def test_counter_incremented_and_logged(self, caplog):
        # Readback stuck at 100 while target is 200 → all retries fail;
        # setpoint (real=False) intact → no ProtectionError path.
        client = _FakeClient({"Ua": 100}, {"Ua": 200})
        stats: Dict[str, int] = {}
        import logging
        with caplog.at_level(logging.WARNING, logger="lm19.scan.io"):
            actual = _set_param_with_settle(
                client, "Ua", 200.0, 0.0, 0.0, 0.0,
                tolerance=2.0, max_retries=2, stats=stats)
        assert actual == 100.0
        assert stats == {COUNT_OFF_SETPOINT: 1}
        assert any("failed to settle" in r.message for r in caplog.records)

    def test_in_tolerance_no_count(self):
        client = _FakeClient({"Ua": 200}, {"Ua": 200})
        stats: Dict[str, int] = {}
        _set_param_with_settle(client, "Ua", 200.0, 0.0, 0.0, 0.0,
                               tolerance=2.0, max_retries=2, stats=stats)
        assert stats == {}


# ── outlier re-read ──────────────────────────────────────────────────

class TestOutlierReread:

    def _client(self, ia_seq: List[int]) -> _FakeClient:
        it = iter(ia_seq)
        return _FakeClient({
            "Ia": lambda: next(it),
            "Ig2": 0, "Ua": 100, "Ug1": 512, "Ug2": 0, "Uh": 63, "Ih": 0,
            "Er": 0,
        })

    def test_outlier_counts_and_warns(self, caplog):
        import logging
        # 3 initial samples with a big spread (min > floor) → extra batch.
        client = self._client([100, 400, 100, 110, 105, 100])
        stats: Dict[str, int] = {}
        with caplog.at_level(logging.WARNING, logger="lm19.scan.io"):
            _read_measurement_point(client, IDENTITY_CAL, ia_samples=3,
                                    ia_outlier_ratio=2.0, stats=stats)
        assert stats == {COUNT_READ_AGAIN: 1}
        assert any("outlier" in r.message.lower() for r in caplog.records)

    def test_warning_names_the_operating_point(self, caplog):
        import logging
        # Ua drifts across the samples, so the line must carry their mean
        # (240/250/260 → 250.0), not whichever sample happened to be first.
        # All three channels differ, so a swapped argument is visible too.
        ua_it = iter([240, 250, 260, 250, 250, 250])
        client = _FakeClient({
            "Ia": lambda: next(iter_ia),
            "Ig2": 0, "Ua": lambda: next(ua_it), "Ug1": 1210, "Ug2": 175,
            "Uh": 63, "Ih": 0, "Er": 0,
        })
        iter_ia = iter([100, 400, 100, 110, 105, 100])
        with caplog.at_level(logging.WARNING, logger="lm19.scan.io"):
            _read_measurement_point(client, IDENTITY_CAL, ia_samples=3,
                                    ia_outlier_ratio=2.0)
        msg = caplog.records[0].getMessage()   # detection line, not resolution
        assert "Ua=250.0 V" in msg, msg
        assert "Ug1=-12.10 V" in msg, msg   # decode_ug1(1210)
        assert "Ug2=175.0 V" in msg, msg

    def test_negative_reread_setting_reported_as_zero(self, caplog):
        import logging
        # range(-2) is empty either way; the clamp is what keeps the line
        # from promising a negative number of extra samples.
        client = self._client([100, 400, 100])
        with caplog.at_level(logging.WARNING, logger="lm19.scan.io"):
            _read_measurement_point(client, IDENTITY_CAL, ia_samples=3,
                                    ia_outlier_ratio=2.0,
                                    ia_outlier_reread_samples=-2)
        assert "re-reading 0 extra samples" in caplog.records[0].getMessage()

    def test_resolution_line_shows_pool_and_result(self, caplog):
        import logging
        # The pool must be the full 2N set (the three re-reads included),
        # and the reported result the value that goes into the point.
        client = self._client([100, 400, 100, 110, 105, 100])
        with caplog.at_level(logging.WARNING, logger="lm19.scan.io"):
            point = _read_measurement_point(client, IDENTITY_CAL, ia_samples=3,
                                            ia_outlier_ratio=2.0)
        msg = caplog.records[-1].getMessage()
        for sample in ("1.000", "1.100", "1.050"):
            assert sample in msg, (sample, msg)
        # The spike is marked as rejected, the rest is not.
        assert "[4.000]" in msg, msg
        assert "[1.100]" not in msg, msg
        assert "mean of 5 kept" in msg, msg
        # mean(1.00, 1.00, 1.10, 1.05, 1.00) = 1.03
        assert f"Ia={point['ia']:.3f} mA" in msg, msg
        assert "1.030" in msg, msg

    def test_no_resolution_line_without_outlier(self, caplog):
        import logging
        client = self._client([100, 101, 100])
        with caplog.at_level(logging.WARNING, logger="lm19.scan.io"):
            _read_measurement_point(client, IDENTITY_CAL, ia_samples=3,
                                    ia_outlier_ratio=2.0)
        assert not caplog.records

    def test_collapsed_sample_counts_and_warns(self, caplog):
        import logging
        # Contact drops out on one sample (0 mA): the ratio is undefined,
        # and the point must still reach the user as a warning + counter.
        client = self._client([1000, 0, 1000, 1000, 1000, 1000])
        stats: Dict[str, int] = {}
        with caplog.at_level(logging.WARNING, logger="lm19.scan.io"):
            _read_measurement_point(client, IDENTITY_CAL, ia_samples=3,
                                    ia_outlier_ratio=2.0, stats=stats)
        assert stats == {COUNT_READ_AGAIN: 1}
        assert any("outlier" in r.message.lower() for r in caplog.records)

    def test_stable_readings_no_count(self):
        client = self._client([100, 101, 100])
        stats: Dict[str, int] = {}
        _read_measurement_point(client, IDENTITY_CAL, ia_samples=3,
                                ia_outlier_ratio=2.0, stats=stats)
        assert stats == {}


# ── scan_summary carries the counters ────────────────────────────────

class TestSummaryKeys:

    def test_dialog_shows_extras(self, qapp, monkeypatch):
        from PySide6.QtWidgets import QMainWindow, QMessageBox
        from app.main_window_scan import MainWindowScan

        class Host(MainWindowScan, QMainWindow):
            pass

        captured = {}
        monkeypatch.setattr(
            QMessageBox, "information",
            staticmethod(lambda parent, title, text: captured.setdefault(
                "text", text)))
        host = Host()
        host._show_scan_summary_dialog({
            "curves": [], "total_points": 10, "duration_s": 5.0,
            COUNT_OFF_SETPOINT: 2, COUNT_READ_AGAIN: 3,
            COUNT_UNSTABLE: 4,
        })
        assert "⚠" in captured["text"]
        assert "2" in captured["text"] and "3" in captured["text"]
        # Points that rejection could not clean reach the user too — a
        # counter without a UI consumer does not satisfy failure-visibility.
        assert "4" in captured["text"]
        unstable_line = translator_for("en")("msg.Scan_summary_unstable_points",
                                             count=4)
        assert unstable_line in captured["text"]
        # clean scan → no extras block
        captured.clear()
        host._show_scan_summary_dialog({
            "curves": [], "total_points": 10, "duration_s": 5.0,
            COUNT_OFF_SETPOINT: 0, COUNT_READ_AGAIN: 0,
            COUNT_UNSTABLE: 0,
        })
        assert "⚠" not in captured["text"]


# ── SRK er / heater checks ───────────────────────────────────────────

class TestSrkHardwareChecks:

    def _settings(self, **kw):
        from lm19.srk import SrkSettings
        base = dict(ua_min=100.0, ua_max=200.0, ug1_min=-10.0,
                    ug1_max=-6.0, ug2=0.0, samples=1, settle_s=0.0,
                    calibration=IDENTITY_CAL,
                    settle_per_volt_s=0.0, settle_base_s=0.0,
                    ug1_verify_tolerance=1000.0,  # drift check not under test
                    is_triode=True)
        base.update(kw)
        return SrkSettings(**base)

    def _client(self, er: int = 0, uh: int = 63) -> _FakeClient:
        # (the grid at the lower bias of the zone: it holds what it is told)
        values = {"Ia": 100, "Ig2": 0, "Ua": 150, "Ug1": 1000, "Ug2": 0,
                  "Uh": uh, "Ih": 0, "Er": er}
        client = _FakeClient(values, dict(values))
        return client

    def test_er_flag_aborts_with_typed_error(self, monkeypatch):
        from lm19.scan.exceptions import ProtectionError
        from lm19.srk import measure_srk
        import lm19.scan.io as io_mod
        # settle succeeds trivially (readback == whatever was asked)
        monkeypatch.setattr(
            io_mod, "_set_param_calibrated",
            lambda client, name, target, prev, cal, **kw: target)
        with pytest.raises(ProtectionError) as ended:
            measure_srk(self._client(er=0x04), self._settings())
        assert ended.value.er == 0x04

    def test_dead_heater_aborts(self, monkeypatch):
        from lm19.scan.exceptions import HeaterNotHeldError
        from lm19.srk import measure_srk
        import lm19.scan.io as io_mod
        monkeypatch.setattr(
            io_mod, "_set_param_calibrated",
            lambda client, name, target, prev, cal, **kw: target)
        # uh raw 0 → decode ~0 V while settings expect 6.3 V
        with pytest.raises(HeaterNotHeldError):
            measure_srk(self._client(uh=0), self._settings(uh=6.3))

    def test_clean_point_passes(self, monkeypatch):
        from lm19.srk import measure_srk
        import lm19.scan.io as io_mod
        monkeypatch.setattr(
            io_mod, "_set_param_calibrated",
            lambda client, name, target, prev, cal, **kw: target)
        s, r, k, points, unc = measure_srk(
            self._client(), self._settings())
        assert len(points) == 4  # 2 Ug1 × 2 Ua corners measured


# ── dropped reset returns a reason ───────────────────────────────────

class TestResetOutputsDropped:

    def _controller(self):
        from app.scan_controller import ScanController
        from lm19.app_config import AppConfig
        return ScanController(AppConfig())

    def test_port_closed_reason(self, qapp):
        from app.scan_controller import RESET_DROPPED_PORT_CLOSED
        ctrl = self._controller()
        assert ctrl.reset_outputs(None) == RESET_DROPPED_PORT_CLOSED
        dead = MagicMock()
        dead.is_open.return_value = False
        assert ctrl.reset_outputs(dead) == RESET_DROPPED_PORT_CLOSED

    def test_a_request_while_a_reset_runs_is_not_dropped(self, qapp):
        """The outputs the running reset does not go through wait for a
        reset of their own (the heater after a stop that kept it)."""
        from lm19.safe_reset import HEATER_OUTPUTS, HV_OUTPUTS
        ctrl = self._controller()
        running = MagicMock(reset_heater=False, order=list(HV_OUTPUTS))
        running.isRunning.return_value = True
        ctrl._reset_worker = running
        client = MagicMock()
        client.is_open.return_value = True
        assert not ctrl.resets_any_of(HEATER_OUTPUTS)
        assert ctrl.reset_outputs(client) is None
        assert ctrl._queued_reset == HEATER_OUTPUTS
        assert ctrl.is_resetting
        # a window that closes now leaves no heater on: it does not ask
        assert ctrl.resets_any_of(HEATER_OUTPUTS)


# ── uncertainty reaches label + saved dict ───────────────────────────

class TestSrkUncertaintyVisible:

    def test_average_uncertainty(self, qapp):
        from app.srk_widget import average_uncertainty
        # the keys of the estimate that produced them (estimate_srk_
        # uncertainty): the window read keys it never writes
        valid = [
            {"s": 5.0, "r": 8.0, "k": 40.0,
             "uncertainty": {"s_rel": 0.02, "r_rel": 0.04, "k_rel": 0.05}},
            {"s": 5.2, "r": 8.2, "k": 42.0,
             "uncertainty": {"s_rel": 0.04, "r_rel": 0.06, "k_rel": 0.07}},
        ]
        unc = average_uncertainty(valid)
        assert unc["s_rel"] == pytest.approx(0.03)
        assert unc["r_rel"] == pytest.approx(0.05)
        assert unc["k_rel"] == pytest.approx(0.06)
        assert average_uncertainty(
            [{"s": 5.0, "r": 8.0, "k": 40.0, "uncertainty": None}]) == {}

    def test_saved_measurement_carries_uncertainty(self, qapp):
        from app.srk_widget import SrkController
        ctrl = SrkController()
        ctrl._pending_points = [{"ua": 1.0}]
        ctrl._pending_meta = {"tube_type": "EL84"}
        saved = {}
        ctrl.measurement_ready.connect(
            lambda m, pts: saved.update(m))
        # what the measurement itself hands over (measure_srk returns
        # the estimate as it is)
        produced = estimate_srk_uncertainty(5.0, 8.0, 10.0, 0.5)
        results = [{"s": 5.0, "r": 8.0, "k": 40.0, "points": [],
                    "uncertainty": produced}]
        ctrl._on_finished(results)
        assert saved["srk"]["uncertainty"] == pytest.approx(produced)
        assert saved["srk_results"][0]["uncertainty"] == produced

    def test_the_table_of_the_runs_gives_each_its_uncertainty(self, qapp):
        """Each run of the results window carries the ± of its own S, R
        and K — read off what the measurement handed over."""
        from PySide6.QtWidgets import QTableWidget
        from app.srk_widget import SrkResultsDialog
        produced = estimate_srk_uncertainty(5.0, 8.0, 10.0, 0.5)
        dialog = SrkResultsDialog([{"s": 5.0, "r": 8.0, "k": 40.0,
                                    "points": [], "uncertainty": produced}])
        try:
            table = dialog.findChildren(QTableWidget)[0]
            for column, (key, value) in enumerate(
                    (("s", 5.0), ("r", 8.0), ("k", 40.0)), 1):
                share = relative_uncertainty(produced, key)
                assert table.item(0, column).text() == (
                    f"{value:.2f} ±{share * 100:.0f}%")
        finally:
            dialog.deleteLater()

    # two runs whose own ± differ from their mean and from each other:
    # an AVG row that took either run's would read another figure
    _RUNS_OF_TWO = (
        (5.0, 8.0, 40.0, {"s": 0.02, "r": 0.01, "k": 0.03}),
        (5.4, 8.6, 5.4 * 8.6, {"s": 0.06, "r": 0.05, "k": 0.09}),
    )

    @classmethod
    def _runs(cls, with_uncertainty: bool = True) -> List[Dict]:
        from lm19.analysis import SRK_UNCERTAINTY_KEYS
        return [{"s": s, "r": r, "k": k, "points": [],
                 "uncertainty": ({SRK_UNCERTAINTY_KEYS[key]: share
                                  for key, share in shares.items()}
                                 if with_uncertainty else None)}
                for s, r, k, shares in cls._RUNS_OF_TWO]

    @staticmethod
    def _average_row(runs: List[Dict]) -> List[str]:
        from PySide6.QtWidgets import QTableWidget
        from app.srk_widget import SrkResultsDialog
        dialog = SrkResultsDialog(runs)
        try:
            table = dialog.findChildren(QTableWidget)[0]
            return [table.item(len(runs), column).text()
                    for column in range(4)]
        finally:
            dialog.deleteLater()

    @staticmethod
    def _mean(runs: List[Dict]) -> Dict[str, float]:
        """The slopes are what is averaged: S, and 1/R."""
        s = sum(run["s"] for run in runs) / len(runs)
        r = len(runs) / sum(1.0 / run["r"] for run in runs)
        return {"s": s, "r": r, "k": s * r}

    def test_the_average_row_gives_the_mean_uncertainty(self, qapp):
        """The AVG row said its S/R/K without the ± the runs above it and
        the S/R/K line give: the mean of the runs' own."""
        runs = self._runs()
        row = self._average_row(runs)
        assert row[0] == translator_for("en")("srk.avg")
        for column, key in enumerate(("s", "r", "k"), 1):
            mean = self._mean(runs)[key]
            share = sum(relative_uncertainty(run["uncertainty"], key)
                        for run in runs) / len(runs)
            assert row[column] == f"{mean:.2f} ±{share * 100:.0f}%"
            # neither run's own ± stands for the mean
            for run in runs:
                assert row[column] != (
                    f"{mean:.2f} ±"
                    f"{relative_uncertainty(run['uncertainty'], key) * 100:.0f}%")

    def test_an_average_of_runs_without_uncertainty_says_none(self, qapp):
        runs = self._runs(with_uncertainty=False)
        row = self._average_row(runs)
        for column, key in enumerate(("s", "r", "k"), 1):
            assert row[column] == f"{self._mean(runs)[key]:.2f}"

    def test_the_average_row_and_the_line_take_one_mean(
            self, qapp, monkeypatch: pytest.MonkeyPatch) -> None:
        """One function averages the ± for the AVG row and for the S/R/K
        line — a row of its own reckoning could part from the line."""
        from app import srk_widget
        from lm19.analysis import SRK_UNCERTAINTY_KEYS
        seen: List[List[Dict]] = []
        told = {key: 0.5 for key in SRK_UNCERTAINTY_KEYS.values()}

        def spy(valid: List[Dict]) -> Dict[str, float]:
            seen.append(list(valid))
            return dict(told)

        monkeypatch.setattr(srk_widget, "average_uncertainty", spy)
        runs = self._runs()
        row = self._average_row(runs)
        assert seen == [runs]
        assert all(text.endswith(" ±50%") for text in row[1:])
        seen.clear()
        ctrl = srk_widget.SrkController()
        labels: List[str] = []
        ctrl.label_changed.connect(labels.append)
        ctrl._on_finished(runs)
        assert seen == [runs]
        assert translator_for("en")("srk.label_uncertainty", **{
            key: "50" for key in SRK_UNCERTAINTY_KEYS}) in labels[-1]

    def test_label_suffix_contains_uncertainty(self, qapp):
        from app.srk_widget import SrkController
        ctrl = SrkController()
        labels: List[str] = []
        ctrl.label_changed.connect(labels.append)
        produced = estimate_srk_uncertainty(5.0, 8.0, 10.0, 0.5)
        ctrl._on_finished([{"s": 5.0, "r": 8.0, "k": 40.0, "points": [],
                            "uncertainty": produced}])
        # each figure, not a zero of a key the estimate does not write
        shares = {key: relative_uncertainty(produced, key)
                  for key in ("s", "r", "k")}
        assert all(share > 0.005 for share in shares.values())
        expected = translator_for("en")("srk.label_uncertainty", **{
            key: f"{share * 100:.0f}" for key, share in shares.items()})
        assert expected in labels[-1]

    @staticmethod
    def _copied(runs: List[Dict], qapp) -> List[List[str]]:
        """The rows of the S/R/K table "Copy" puts on the clipboard."""
        from PySide6.QtGui import QGuiApplication
        from PySide6.QtWidgets import QDialogButtonBox
        from app.srk_widget import SrkResultsDialog
        dialog = SrkResultsDialog(runs)
        try:
            buttons = dialog.findChildren(QDialogButtonBox)[0]
            copy = next(b for b in buttons.buttons()
                        if b.text() == translator_for("en")("srk.Copy"))
            copy.click()
            text = QGuiApplication.clipboard().text()
        finally:
            dialog.deleteLater()
        rows = [line.split("\t") for line in text.split("\n")]
        return rows[:rows.index([""])]

    def test_the_copy_carries_every_uncertainty(self, qapp):
        """Each figure is copied with its ± beside it — the table shows
        it, and a figure pasted without it reads as an exact one — the
        figures staying numbers a spreadsheet takes."""
        runs = self._runs()
        rows = self._copied(runs, qapp)
        assert len(rows[0]) == 7
        for run, row in zip(runs, rows[1:]):
            for i, key in enumerate(("s", "r", "k")):
                assert row[1 + 2 * i] == f"{run[key]:.2f}"
                share = relative_uncertainty(run["uncertainty"], key)
                assert row[2 + 2 * i] == f"{share * 100:.0f}"
        average = rows[len(runs) + 1]
        assert average[0] == translator_for("en")("srk.avg")
        table = self._average_row(runs)
        for i in range(3):
            assert f"{average[1 + 2 * i]} ±{average[2 + 2 * i]}%" \
                == table[1 + i]

    def test_a_copy_without_uncertainty_leaves_its_column_empty(self, qapp):
        rows = self._copied(self._runs(with_uncertainty=False), qapp)
        for row in rows[1:]:
            assert row[2::2] == ["", "", ""]
