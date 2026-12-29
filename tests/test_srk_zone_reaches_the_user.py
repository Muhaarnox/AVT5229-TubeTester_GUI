"""The limits of the run reach the S/R/K measurement, and the zone it was
actually taken in reaches the user.

The measurement itself — fitting the zone under the limits, checking the
corners — is pinned against the simulated tester elsewhere. Here: every
place that hands it on. The worker fits once and measures what the fit
returned; the controller is given the limits by both ways a measurement
is started and tells the zone that was measured, on the panel and in the
record; a zone that cannot be measured is refused by name of the limit.
"""
from __future__ import annotations

from dataclasses import fields, replace
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import MagicMock

import pytest


import app.srk_widget as srk_widget
from app.main_window import MainWindow
from app.main_window_scan import _ScanRunContext
from app.main_window_settings import DEFAULT_PA_MAX_W
from app.srk_widget import SrkController, SrkWorker, limit_name
from i18n_setup import t
from lm19.app_config import AppConfig
from lm19.calibration import CalibrationData
from lm19.config import LampConfig, find_lamp
from lm19 import srk as srk_measurement
from lm19.scan.approach import ceilings
from lm19.scan.forecast import (
    CROSSES_IG2,
    CROSSES_PA,
    CROSSES_PG2,
    Limits,
    run_limits,
)
from lm19.srk import SrkLimitError, SrkSettings, ZoneFit
from tests._fake_device import HoldsWhatItIsTold

pytestmark = pytest.mark.usefixtures("qapp")


ZONE = {"ua_min": 200.0, "ua_max": 300.0, "ug1_min": -8.3, "ug1_max": -6.3,
        "ug2": 250.0, "is_triode": False, "ug2_track_ua": False,
        "ug2_offset": 0.0}
# limits that all differ, so that one taken for another is seen
LIMITS = Limits(pa_w=14.4, pg2_w=2.4, ig2_ma=32.0, ia_ma=180.0)


def _field_of_the_settings(limit: str) -> str:
    """The field of the S/R/K settings a limit of a run lands in:
    ``pa_w`` → ``pa_limit_w``."""
    stem, unit = limit.rsplit("_", 1)
    return f"{stem}_limit_{unit}"
NARROWED = {"ua_min": 200.0, "ua_max": 261.0, "ug1_min": -8.3,
            "ug1_max": -7.1}


def _asked(**more: Any) -> SrkSettings:
    return SrkSettings(ua_min=200.0, ua_max=300.0, ug1_min=-8.3,
                       ug1_max=-6.3, ug2=250.0, samples=1,
                       calibration=CalibrationData(), pa_limit_w=14.4,
                       **more)


# ── the limits of a run ────────────────────────────────────────────────

class TestTheLimitsOfARun:

    def test_each_power_carries_its_allowance(self) -> None:
        limits = run_limits(12.0, 20.0, 2.0, 10.0, 32.0)
        assert limits.pa_w == pytest.approx(14.4)
        assert limits.pg2_w == pytest.approx(2.2)
        assert limits.ig2_ma == 32.0

    def test_an_allowance_of_zero_is_the_catalogue_figure(self) -> None:
        assert run_limits(12.0, 0.0, 2.0, 0.0, 0.0) == Limits(
            pa_w=12.0, pg2_w=2.0, ig2_ma=0.0)

    def test_a_power_that_is_not_set_gives_no_limit(self) -> None:
        assert run_limits(0.0, 20.0, 0.0, 20.0, 0.0) == Limits()

    def test_the_anode_current_of_the_instrument_stands_as_it_is(
            self) -> None:
        """No allowance over it: it is the instrument's, not the tube's.
        And it is a limit of its own, not the screen current's."""
        limits = run_limits(12.0, 20.0, 2.0, 10.0, 32.0, 180.0)
        assert (limits.ig2_ma, limits.ia_ma) == (32.0, 180.0)
        assert run_limits(12.0, 20.0, 2.0, 10.0, 32.0).ia_ma == 0.0
        assert run_limits(0.0, 0.0, 0.0, 0.0, 0.0, -5.0) == Limits()


# ── the worker ─────────────────────────────────────────────────────────

class _Run:
    """A worker run with the fitting and the measurement stubbed: what
    was handed to each, and what the worker reported."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, repeats: int = 2,
                 fit: Any = None, measured: Any = None) -> None:
        self.asked = _asked()
        self.fitted = replace(self.asked, ua_max=261.0, ug1_max=-7.1)
        self.fit_calls: List[SrkSettings] = []
        self.measure_calls: List[SrkSettings] = []
        self.finished: List[Any] = []
        self.failed: List[str] = []
        outcome = fit if fit is not None else ZoneFit(
            self.fitted, narrowed_by=CROSSES_PG2)

        def fake_fit(client: Any, settings: SrkSettings,
                     stop: Any = None) -> ZoneFit:
            self.fit_calls.append(settings)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        def fake_measure(client: Any, settings: SrkSettings,
                         progress: Any = None, stop: Any = None) -> tuple:
            self.measure_calls.append(settings)
            if isinstance(measured, Exception):
                raise measured
            return 5.0, 10.0, 50.0, [{"ua": 200.0}], {"s": 0.01}

        monkeypatch.setattr(srk_widget, "fit_zone_to_limits", fake_fit)
        monkeypatch.setattr(srk_widget, "measure_srk", fake_measure)
        worker = SrkWorker(HoldsWhatItIsTold(), self.asked, repeats=repeats)
        worker.finished_result.connect(self.finished.append)
        worker.failed.connect(self.failed.append)
        worker._execute()


class TestTheWorkerFitsTheZoneOnce:

    def test_before_the_first_repeat_and_with_what_was_asked(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        run = _Run(monkeypatch, repeats=3)
        fitted, = run.fit_calls
        # (with a calibration of its own: the one of its start)
        assert replace(fitted, calibration=run.asked.calibration) == run.asked
        assert len(run.measure_calls) == 3

    def test_every_repeat_measures_the_fitted_zone(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        run = _Run(monkeypatch, repeats=3)
        assert all(s is run.fitted for s in run.measure_calls)
        assert run.fitted.ua_max != run.asked.ua_max

    def test_every_result_says_the_zone_it_was_taken_in(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        run = _Run(monkeypatch)
        results = run.finished[0]
        assert len(results) == 2
        for result in results:
            assert result["zone"] == NARROWED
            assert result["narrowed_by"] == CROSSES_PG2
            assert result["s"] == 5.0 and result["points"]

    def test_a_zone_as_asked_is_said_to_be_as_asked(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        asked = _asked()
        run = _Run(monkeypatch, fit=ZoneFit(asked))
        assert run.finished[0][0]["narrowed_by"] is None
        assert run.finished[0][0]["zone"]["ua_max"] == 300.0


class TestAZoneThatCannotBeMeasured:

    @pytest.mark.parametrize("limit, read_over, went", [
        (CROSSES_PA, None, ("srk.Zone_was_not_over", {})),
        (CROSSES_PG2, 1.1, ("srk.Zone_was_over", {"pct": "110"})),
        (CROSSES_IG2, None, ("srk.Zone_was_not_over", {}))])
    def test_is_refused_by_name_of_the_limit_and_nothing_is_measured(
            self, monkeypatch: pytest.MonkeyPatch, limit: str, read_over: Optional[float],
            went: Tuple[str, Dict[str, str]]) -> None:
        run = _Run(monkeypatch,
                   fit=SrkLimitError("no zone", limit, 204.0, -8.3, read_over))
        assert run.measure_calls == [] and run.finished == []
        assert run.failed == [t("srk.Zone_over_limit",
                                limit=limit_name(limit), ua="204",
                                ug1="-8.3", went=t(went[0], **went[1]))]
        assert limit_name(limit) in run.failed[0]

    def test_a_corner_read_over_a_limit_ends_the_measurement(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        run = _Run(monkeypatch, repeats=3, measured=SrkLimitError(
            "corner", CROSSES_PG2, 261.0, -7.1))
        assert len(run.measure_calls) == 1 and run.finished == []
        assert run.failed == [t("srk.Zone_corner_over_limit",
                                limit=limit_name(CROSSES_PG2), ua="261",
                                ug1="-7.1")]

    def test_the_two_refusals_read_differently(self) -> None:
        said = dict(limit="Pa", ua="200", ug1="-8.3")
        assert t("srk.Zone_over_limit", went="", **said) != t(
            "srk.Zone_corner_over_limit", **said)

    def test_a_fitting_that_was_stopped_measures_nothing(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        run = _Run(monkeypatch, fit=ZoneFit(_asked(), interrupted=True))
        assert run.measure_calls == [] and run.finished == []

    def test_each_limit_has_a_name_of_its_own(self) -> None:
        """Every limit a run can be held to — as the walk itself lists
        them — is named, and no two by the same symbol."""
        every = Limits(**{f.name: 1.0 for f in fields(Limits)})
        limits = sorted(ceilings(every))
        assert len(limits) == len(fields(Limits))
        names = [limit_name(limit) for limit in limits]
        assert sorted(names) == ["Ia", "Ig2", "Pa", "Pg2"]


# ── the controller ─────────────────────────────────────────────────────

class TestTheSettingsCarryTheLimits:

    def test_each_limit_lands_in_its_own_field(self) -> None:
        settings = SrkController.build_settings(
            ZONE, AppConfig(), CalibrationData(), False, 0.0,
            limits=LIMITS)
        assert len({getattr(LIMITS, f.name) for f in fields(Limits)}) == (
            len(fields(Limits)))
        for limit in fields(Limits):
            assert getattr(settings, _field_of_the_settings(limit.name)) == (
                getattr(LIMITS, limit.name)), limit.name

    def test_without_limits_none_is_set(self) -> None:
        settings = SrkController.build_settings(
            ZONE, AppConfig(), CalibrationData(), False, 0.0)
        for limit in fields(Limits):
            assert getattr(settings, _field_of_the_settings(limit.name)) == (
                0.0), limit.name

    def test_the_measurement_reads_every_limit_of_its_settings(self) -> None:
        """What the zone is fitted under and the corners are checked
        against is all of the limits the settings carry."""
        carried = {_field_of_the_settings(f.name): getattr(LIMITS, f.name)
                   for f in fields(Limits)}
        assert srk_measurement._limits(
            replace(_asked(), **carried)) == LIMITS

    def test_the_settings_have_a_field_for_every_limit(self) -> None:
        names = {f.name for f in fields(SrkSettings)}
        for limit in fields(Limits):
            stem = limit.name.rsplit("_", 1)[0]
            assert any(name.startswith(stem + "_limit") for name in names), (
                limit.name)


@pytest.fixture
def controller(monkeypatch: pytest.MonkeyPatch) -> SrkController:
    """A controller whose worker is never started."""
    ctrl = SrkController()
    started = MagicMock()
    monkeypatch.setattr(srk_widget, "SrkWorker", started)
    ctrl.started = started      # type: ignore[attr-defined]
    return ctrl


def _client() -> MagicMock:
    client = MagicMock()
    client.is_open.return_value = True
    return client


class TestBothWaysOfStartingHandTheLimitsOn:

    def test_a_measurement_started_by_hand(
            self, controller: SrkController) -> None:
        controller.measure(_client(), ZONE, AppConfig(),
                           CalibrationData(), False, 0.0, 1, limits=LIMITS)
        settings = controller.started.call_args.args[1]
        assert (settings.pa_limit_w, settings.pg2_limit_w,
                settings.ig2_limit_ma) == (14.4, 2.4, 32.0)

    def test_a_measurement_after_a_scan(
            self, controller: SrkController) -> None:
        controller.measure_after_scan(
            _client(), ZONE, AppConfig(), CalibrationData(), False, 0.0,
            1, pending_points=[{"ua": 1.0}], pending_meta={}, limits=LIMITS)
        settings = controller.started.call_args.args[1]
        assert (settings.pa_limit_w, settings.pg2_limit_w,
                settings.ig2_limit_ma) == (14.4, 2.4, 32.0)


def _result(narrowed_by: Any = CROSSES_PG2,
            zone: Dict[str, float] = NARROWED) -> Dict:
    return {"s": 5.0, "r": 10.0, "k": 50.0, "points": [{"ua": 200.0}],
            "uncertainty": None, "zone": dict(zone),
            "narrowed_by": narrowed_by}


class TestTheZoneThatWasMeasuredIsTold:

    def _finished(self, results: List[Dict], after_scan: bool = False,
                  ) -> tuple:
        ctrl = SrkController()
        labels: List[str] = []
        records: List[Dict] = []
        ctrl.label_changed.connect(labels.append)
        ctrl.measurement_ready.connect(
            lambda measurement, points: records.append(measurement))
        ctrl._zone_of_run = dict(ZONE)
        if after_scan:
            ctrl._pending_points = [{"ua": 1.0}]
            ctrl._pending_meta = {"_zone": dict(ZONE), "name": "scan"}
        ctrl._on_finished(results)
        return ctrl, labels, records

    def test_the_panel_says_the_narrowed_zone_and_the_limit(self) -> None:
        _, labels, _ = self._finished([_result()])
        said = t("srk.Zone_narrowed", limit="Pg2", ua_min="200",
                 ua_max="261", ug1_min="-8.3", ug1_max="-7.1")
        assert said in labels[-1]
        assert "261" in said and "Pg2" in said and "-7.1" in said

    def test_a_zone_measured_as_asked_is_not_called_narrowed(self) -> None:
        _, labels, _ = self._finished([_result(narrowed_by=None, zone={
            "ua_min": 200.0, "ua_max": 300.0, "ug1_min": -8.3,
            "ug1_max": -6.3})])
        assert "261" not in labels[-1]
        assert t("srk.Zone_narrowed", limit="Pa", ua_min="200",
                 ua_max="300", ug1_min="-8.3",
                 ug1_max="-6.3") not in labels[-1]

    def test_the_results_stand_with_the_zone_they_were_taken_in(
            self) -> None:
        ctrl, _, _ = self._finished([_result()])
        assert ctrl.results_zone["ua_max"] == 261.0
        assert ctrl.results_zone["ug1_max"] == -7.1
        # what the measurement does not report stays the run's
        assert ctrl.results_zone["ug2"] == 250.0
        assert ctrl.results_zone["ug2_track_ua"] is False

    def test_the_record_of_a_scan_keeps_the_measured_zone(self) -> None:
        _, _, records = self._finished([_result()], after_scan=True)
        record = records[0]
        assert record["_zone"]["ua_max"] == 261.0
        assert record["_zone"]["ug1_max"] == -7.1
        assert record["_zone"]["ug2"] == 250.0
        assert record["srk_zone_narrowed_by"] == CROSSES_PG2
        assert record["name"] == "scan"

    def test_a_record_of_a_zone_as_asked_says_nothing_of_narrowing(
            self) -> None:
        _, _, records = self._finished([_result(narrowed_by=None, zone={
            "ua_min": 200.0, "ua_max": 300.0, "ug1_min": -8.3,
            "ug1_max": -6.3})], after_scan=True)
        assert "srk_zone_narrowed_by" not in records[0]
        assert records[0]["_zone"]["ua_max"] == 300.0


# ── the window ─────────────────────────────────────────────────────────

def _pick(window: MainWindow, *, triode: bool) -> LampConfig:
    """Pick a tube of the wanted kind, by what the catalogue says of it."""
    for index in range(window.lamp_combo.count()):
        lamp = find_lamp(window.lamps, window.lamp_combo.itemText(index))
        if lamp is not None and lamp.is_triode == triode and lamp.pa_max and (
                triode or (lamp.pig2_max or 0) > 0):
            window.lamp_combo.setCurrentIndex(index)
            return lamp
    pytest.fail("the catalogue has no such tube")


class TestTheLimitsAreThoseOfTheCard:
    """With the allowances of the scan controls over them. The fields of the
    plot options draw, and steer no run: each is set to another figure."""

    @staticmethod
    def _range_share(window: MainWindow) -> float:
        """The anode current a run is kept under: the configured share of
        the top of the instrument's range."""
        return (window._device_limits["ia_max"]
                * window.app_config.ia_hw_margin_pct / 100.0)

    def test_a_pentode_is_held_to_all_of_them(self, window: MainWindow) -> None:
        lamp = _pick(window, triode=False)
        window.pa_max_input.setValue(lamp.pa_max * 2)
        window.pg2_max_input.setValue(lamp.pig2_max * 2)
        window.pa_over_pct.setValue(25.0)
        window.pig2_over_pct.setValue(10.0)
        limits = window._run_limits()
        assert limits.pa_w == pytest.approx(lamp.pa_max * 1.25)
        assert limits.pg2_w == pytest.approx(lamp.pig2_max * 1.1)
        expected_ig2 = (window._device_limits["ig2_max"]
                        * window.app_config.ig2_hw_margin_pct / 100.0)
        assert limits.ig2_ma == pytest.approx(expected_ig2)
        assert limits.ia_ma == pytest.approx(self._range_share(window))
        # they all differ, so that one taken for another is seen
        assert len({round(getattr(limits, f.name), 3)
                    for f in fields(Limits)}) == len(fields(Limits))

    def test_a_triode_has_no_screen_to_limit(self, window: MainWindow) -> None:
        lamp = _pick(window, triode=True)
        window.pa_max_input.setValue(lamp.pa_max * 2)
        window.pa_over_pct.setValue(0.0)
        limits = window._run_limits()
        assert (limits.pa_w, limits.pg2_w, limits.ig2_ma) == (
            lamp.pa_max, 0.0, 0.0)
        # the range of the instrument is the same whatever the tube
        assert limits.ia_ma == pytest.approx(self._range_share(window))

    def test_a_card_without_an_anode_limit_leaves_a_cautious_one(
            self, window: MainWindow) -> None:
        """Not the field's, and not none at all."""
        lamp = _pick(window, triode=True)
        bare = replace(lamp, pa_max=None)
        window.lamps[window.lamps.index(lamp)] = bare
        window.pa_max_input.setValue(40.0)
        window.pa_over_pct.setValue(0.0)
        assert window._run_limits().pa_w == DEFAULT_PA_MAX_W

    def test_the_share_of_the_range_is_the_configured_one(
            self, window: MainWindow, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Two shares and two ranges that differ from the shipped ones
        and from each other: the limit follows both."""
        _pick(window, triode=True)
        monkeypatch.setattr(window.app_config, "ia_hw_margin_pct", 60)
        monkeypatch.setitem(window._device_limits, "ia_max", 150.0)
        monkeypatch.setitem(window._device_limits, "ig2_max", 44.0)
        assert window._run_limits().ia_ma == pytest.approx(90.0)
        assert window._instrument_ia_limit_ma() == pytest.approx(90.0)


def _arm(window: MainWindow) -> None:
    client = MagicMock()
    client.is_open.return_value = True
    window.conn_mgr._client = client
    window.scan_ctrl.start_scan = MagicMock()
    window.preheat_enabled.setChecked(True)
    if window.uh_input.value() <= 0 and window.ih_input.value() <= 0:
        window.uh_input.setValue(6.3)
    window._emergency_lock = False


class TestTheWindowHandsTheLimitsToTheMeasurement:

    def test_started_by_hand_it_takes_them_from_the_controls_now(
            self, window: MainWindow) -> None:
        lamp = _pick(window, triode=False)
        _arm(window)
        window.pa_max_input.setValue(lamp.pa_max * 2)
        window.pa_over_pct.setValue(50.0)
        window.srk = MagicMock()
        window._hw_busy_reason = lambda exclude="": None
        window._may_run_on_the_heater_as_it_is = lambda: True       # the tester is a stand-in
        window._measure_srk()
        limits = window.srk.measure.call_args.kwargs["limits"]
        assert limits == window._run_limits()
        assert limits.pa_w == pytest.approx(lamp.pa_max * 1.5)

    def test_after_a_scan_it_takes_the_ones_the_run_was_held_to(
            self, window: MainWindow,
            monkeypatch: pytest.MonkeyPatch) -> None:
        """A limit moved on the panel while the scan ran belongs to the
        next run: the S/R/K of this one is held to what the scan was."""
        from PySide6.QtWidgets import QMessageBox
        monkeypatch.setattr("app.main_window_scan.QMessageBox.question",
                            lambda *a, **k: QMessageBox.Yes)
        lamp = _pick(window, triode=False)
        _arm(window)
        window.pa_over_pct.setValue(20.0)
        window._run_scan()
        held = window._scan_run_ctx.limits
        assert held.pa_w == pytest.approx(lamp.pa_max * 1.2)
        window.pa_over_pct.setValue(80.0)         # the next run is armed

        window.srk_measure_separately = MagicMock()
        window.srk_measure_separately.isChecked.return_value = True
        window.srk = MagicMock()
        ctrl = MagicMock()
        ctrl.scan_start_time = None
        ctrl.scan_was_stopped = False
        window.scan_ctrl = ctrl
        window._on_scan_finished(
            [{"ua": 100.0, "ug1": -1.0, "ia": 5.0, "ug2": 100.0},
             {"ua": 200.0, "ug1": -1.0, "ia": 8.0, "ug2": 100.0}])

        limits = window.srk.measure_after_scan.call_args.kwargs["limits"]
        assert limits == held
        assert limits != window._run_limits()

    def test_the_run_context_has_no_limits_until_a_run_sets_them(
            self) -> None:
        ctx = _ScanRunContext(is_triode=False, ug2_track=False, calibration=CalibrationData(),
                              ug2_offset=0.0)
        assert ctx.limits == Limits()

    @pytest.mark.parametrize("screenless", [True, False])
    def test_a_scan_is_started_with_the_range_of_the_instrument_to_keep(
            self, window: MainWindow, monkeypatch: pytest.MonkeyPatch,
            screenless: bool) -> None:
        """Whatever the tube: the settings the scan is started with carry
        the anode current to keep it under — the configured share of the
        instrument's range, not the screen current's and not the shipped
        one."""
        from PySide6.QtWidgets import QMessageBox
        monkeypatch.setattr("app.main_window_scan.QMessageBox.question",
                            lambda *a, **k: QMessageBox.Yes)
        _pick(window, triode=screenless)
        _arm(window)
        monkeypatch.setattr(window.app_config, "ia_hw_margin_pct", 60)
        monkeypatch.setitem(window._device_limits, "ia_max", 150.0)
        window._run_scan()
        _client, settings = window.scan_ctrl.start_scan.call_args.args
        assert settings.ia_max_ma == pytest.approx(90.0)
        assert settings.ia_max_ma != pytest.approx(settings.ig2_max_ma)
        assert window._scan_run_ctx.limits.ia_ma == pytest.approx(90.0)

    @pytest.mark.parametrize("screenless", [True, False])
    def test_a_scan_is_started_with_the_anode_power_of_the_card(
            self, window: MainWindow, monkeypatch: pytest.MonkeyPatch,
            screenless: bool) -> None:
        """The field of the plot options set for a picture led an EL84 of
        12 W to 21."""
        from PySide6.QtWidgets import QMessageBox
        monkeypatch.setattr("app.main_window_scan.QMessageBox.question",
                            lambda *a, **k: QMessageBox.Yes)
        lamp = _pick(window, triode=screenless)
        _arm(window)
        window.pa_max_input.setValue(lamp.pa_max * 2)
        window._run_scan()
        _client, settings = window.scan_ctrl.start_scan.call_args.args
        assert settings.pa_max_w == lamp.pa_max
