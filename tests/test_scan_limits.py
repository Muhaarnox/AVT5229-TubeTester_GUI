"""Tests for Pg2/Ig2 protection, predictive Ig2, heater check, and heater loss."""

from unittest.mock import MagicMock, patch

import pytest

from tests.scan_test_helpers import (
    _HEATER, _make_mock_client, _get_param_default, _otherwise, _make_scan_settings,
    _tester_with, _told,
    CalibrationData, ScanSettings, ScanRange,
    _check_heater, HeaterNotHeldError,
    run_scan, encode_ug1,
)
from tests._fake_device import remembers
from lm19.scan.events import (
    CURVE_STATUS_IG2_PREDICT,
    CURVE_STATUS_COMPLETED,
    CURVE_STATUS_PA_FIRST,
    CURVE_STATUS_PA_PARTIAL,
    SCAN_EVENT_CURVE_DONE,
    SCAN_EVENT_PA_SWEEP_ABORT,
    SCAN_EVENT_SUMMARY,
    CURVE_STATUS_ABORTED,
    CURVE_STATUS_IG2_BREAK,
    CURVE_STATUS_IG2_FIRST,
    CURVE_STATUS_PG2_BREAK,
)
from lm19.scan.protection import heater_is_dead


@pytest.mark.usefixtures("no_waiting")
class TestRunScanPg2:
    """Integration tests for Pg2/Ig2 protection in bidirectional pentode sweep."""

    def _make_settings(self, **kwargs):
        defaults = dict(
            ua=ScanRange(0, 100, 10),   # 11 points: 0,10,...,100
            ug1=ScanRange(0, 0, 0),     # single Ug1=0
            ug2=ScanRange(250, 250, 0), # single Ug2=250
            uh=6.3, ih=0.0,
            is_triode=False,
            ua_settle_per_volt_s=0.002,
            ua_settle_base_s=0.01,
            ua_tolerance=1.0,
            ua_retries=1,
            ug1_settle_per_volt_s=0.02,
            ug1_settle_base_s=0.01,
            ug1_tolerance=0.1,
            ug1_retries=1,
            ug2_settle_per_volt_s=0.002,
            ug2_settle_base_s=0.01,
            ug2_tolerance=1.0,
            ug2_retries=1,
            ia_samples=1,
            calibration=CalibrationData(),
        )
        defaults.update(kwargs)
        return ScanSettings(**defaults)

    def _last_set_ua(self, client, default=100):
        if client.set_param.called:
            for c in reversed(client.set_param.call_args_list):
                if c[0][0] == "Ua":
                    return c[0][1]
        return default

    def test_bidirectional_pg2_stops_down_sweep(self):
        """Down sweep stops when Pg2 exceeded; up sweep collects rest."""
        client = _make_mock_client()
        # Ug2=50, ua=[0..100/10], start_idx=closest(50)=5
        # Ig2(raw): high at Ua<20 → Pg2=50*20/1000=1.0W>0.6W

        def get_param_side(name, real=False):
            last_ua = self._last_set_ua(client, 50)
            if name == "Ig2" and real:
                return 2000 if last_ua < 20 else 100
            if name == "Ia" and real:
                return 500
            if name == "Ua" and real:
                return last_ua
            return _otherwise(client, name)

        client.get_param.side_effect = get_param_side
        settings = self._make_settings(
            ua=ScanRange(0, 100, 10),
            ug2=ScanRange(50, 50, 0),
            pig2_max_w=0.5,
            pig2_over_pct=20.0,  # limit = 0.6W
        )
        points = run_scan(client, settings)
        ua_measured = sorted(set(p["ua"] for p in points))
        assert ua_measured, "the scan measured nothing"
        # the down sweep ran below its start and stopped above the limit,
        # the up sweep went to the top
        assert ua_measured[0] < 50
        assert ua_measured[0] >= 20
        assert ua_measured[-1] == 100

    def test_pentode_no_limits_measures_all(self):
        """Without Pg2/Ig2/Pa limits, all points measured bidirectionally."""
        client = _make_mock_client()
        client.get_param.side_effect = _get_param_default(100)
        settings = self._make_settings(pig2_max_w=0, pig2_over_pct=0)
        points = run_scan(client, settings)
        assert len(points) == 11

    def _track_get_param_side(self, client, spike_raw, spike_from_ua):
        """Ig2 rises to spike_raw once the last commanded Ua >= spike_from_ua
        (monotonic overload, like a real triode-connected screen)."""
        def get_param_side(name, real=False):
            last_ua = self._last_set_ua(client)
            if name == "Ig2" and real:
                return spike_raw if last_ua >= spike_from_ua else 50
            if name == "Ia" and real:
                return 500
            if name == "Ua" and real:
                return last_ua
            if name == "Ug2" and real:
                if client.set_param.called:
                    for c in reversed(client.set_param.call_args_list):
                        if c[0][0] == "Ug2":
                            return c[0][1]
                return 0
            return _otherwise(client, name)
        return get_param_side

    def test_track_mode_pg2_break_stops_curve(self):
        """Track mode Pg2 over limit BREAKS the curve — in triode
        connection Pg2 grows monotonically with Ua, so continuing commands
        the screen ever deeper into overload while collecting nothing."""
        client = _make_mock_client()
        client.get_param.side_effect = self._track_get_param_side(
            client, spike_raw=3000, spike_from_ua=100)  # 30 mA from Ua=100
        events = []
        settings = self._make_settings(
            ua=ScanRange(50, 150, 50),
            ug2_track_ua=True,
            ug2_offset=200.0,
            pig2_max_w=2.5,
            pig2_over_pct=20.0,  # limit 3.0 W; at Ua=100: 300 V x 30 mA = 9 W
        )
        points = run_scan(client, settings, progress=events.append)
        # Only points below the break survive: the grid point at 50 V and
        # the place the walk towards 100 V went back to — the screen
        # current of this fake jumps at 100 V, which no walk can foretell.
        kept = [p["ua"] for p in points]
        assert kept[0] == 50.0
        assert len(kept) == 2
        assert 50.0 < kept[1] < 100.0, kept
        # ...and the sweep never commands Ua above the break point
        ua_cmds = [c[0][1] for c in client.set_param.call_args_list
                   if c[0][0] == "Ua"]
        assert 150 not in ua_cmds, "Ua=150 was commanded after the Pg2 break"
        # the anode was taken back off the point that read over the limit
        assert ua_cmds[-1] == kept[1]
        summary = [e for e in events
                   if isinstance(e, dict) and e.get("event") == SCAN_EVENT_SUMMARY]
        assert summary[0]["curves"][0]["status"] == CURVE_STATUS_PG2_BREAK

    def test_track_mode_ig2_break_stops_curve(self):
        """Track mode Ig2 over limit BREAKS the curve (same
        monotonic-overload physics as Pg2)."""
        client = _make_mock_client()
        client.get_param.side_effect = self._track_get_param_side(
            client, spike_raw=2000, spike_from_ua=100)  # 20 mA from Ua=100
        events = []
        settings = self._make_settings(
            ua=ScanRange(50, 150, 50),
            ug2_track_ua=True,
            ug2_offset=200.0,
            ig2_max_ma=15.0,
        )
        points = run_scan(client, settings, progress=events.append)
        kept = [p["ua"] for p in points]
        assert kept[0] == 50.0
        assert len(kept) == 2
        assert 50.0 < kept[1] < 100.0, kept
        ua_cmds = [c[0][1] for c in client.set_param.call_args_list
                   if c[0][0] == "Ua"]
        assert 150 not in ua_cmds, "Ua=150 was commanded after the Ig2 break"
        assert ua_cmds[-1] == kept[1]
        summary = [e for e in events
                   if isinstance(e, dict) and e.get("event") == SCAN_EVENT_SUMMARY]
        assert summary[0]["curves"][0]["status"] == CURVE_STATUS_IG2_BREAK

    def test_track_mode_g2_first_point_break_aborts_sweep(self):
        """Ig2/Pg2 break on the FIRST Ua aborts the remaining Ug1
        curves, like Pa — as Ug1 opens toward 0 the currents only grow, so
        every following curve would break at its first point too."""
        client = _make_mock_client()
        client.get_param.side_effect = self._track_get_param_side(
            client, spike_raw=2000, spike_from_ua=0)  # over limit everywhere
        events = []
        settings = self._make_settings(
            ua=ScanRange(50, 150, 50),
            ug1=ScanRange(-2, 0, 2),   # two curves
            ug2_track_ua=True,
            ug2_offset=200.0,
            ig2_max_ma=15.0,
        )
        points = run_scan(client, settings, progress=events.append)
        assert points == []
        summary = [e for e in events
                   if isinstance(e, dict) and e.get("event") == SCAN_EVENT_SUMMARY]
        statuses = [c["status"] for c in summary[0]["curves"]]
        assert statuses[0] == CURVE_STATUS_IG2_FIRST
        assert CURVE_STATUS_ABORTED in statuses[1:], (
            "remaining Ug1 curves must be aborted after a first-point Ig2/Pg2 break")

    def test_triode_mode_ignores_pg2(self):
        """A true triode has no screen: its supply stands at 0 V, and what the
        tester reads of its current is no power, whatever screen the settings
        still name. At the 250 V they do here it would be 3.75 W of 3.0."""
        def currents(ua, ug1, ug2):
            return ua / 20.0, 15.0

        asked = dict(ua=ScanRange(100, 200, 100), ug1=ScanRange(-4, -2, 2),
                     pig2_max_w=2.5, pig2_over_pct=20.0)
        client = _tester_with(currents)
        points = run_scan(client, self._make_settings(is_triode=True, **asked))
        assert set(_told(client, "Ug2")) == {0}
        assert [(p["ug1"], p["ua"]) for p in points] == [
            (-4, 100), (-4, 200), (-2, 100), (-2, 200)]
        # the same limit does hold a tube with a screen
        assert run_scan(_tester_with(currents), self._make_settings(**asked)) == []

    def test_bidirectional_pa_up_pg2_down(self):
        """Up sweep cut by Pa, down sweep cut by Pg2."""
        client = _make_mock_client()
        # Ug2=50 → start_idx≈5, up sweep checks Pa, down sweep checks Pg2

        def get_param_side(name, real=False):
            last_ua = self._last_set_ua(client, 50)
            if name == "Ig2" and real:
                return 2000 if last_ua < 20 else 100
            if name == "Ia" and real:
                return 5000 if last_ua >= 90 else 500
            if name == "Ua" and real:
                return last_ua
            return _otherwise(client, name)

        client.get_param.side_effect = get_param_side
        settings = self._make_settings(
            ua=ScanRange(0, 100, 10),
            ug2=ScanRange(50, 50, 0),
            pig2_max_w=0.5,
            pig2_over_pct=20.0,  # Pg2 limit=0.6W
            pa_max_w=3.0,
            pa_over_pct=20.0,    # Pa limit=3.6W
        )
        points = run_scan(client, settings)
        ua_measured = sorted(set(p["ua"] for p in points))
        for ua in ua_measured:
            assert ua >= 20
        assert 90 in ua_measured
        assert 100 not in ua_measured

    def test_ig2_limit_stops_down_sweep(self):
        """Ig2 hardware limit stops down sweep (break)."""
        client = _make_mock_client()
        # Ug2=50, ig2_max_ma=15 → Ig2>15mA at Ua<30 breaks down sweep

        def get_param_side(name, real=False):
            last_ua = self._last_set_ua(client, 50)
            if name == "Ig2" and real:
                return 2000 if last_ua < 30 else 100
            if name == "Ia" and real:
                return 500
            if name == "Ua" and real:
                return last_ua
            return _otherwise(client, name)

        client.get_param.side_effect = get_param_side
        settings = self._make_settings(
            ua=ScanRange(0, 100, 10),
            ug2=ScanRange(50, 50, 0),
            ig2_max_ma=15.0,
        )
        points = run_scan(client, settings)
        assert sorted(p["ua"] for p in points) == [30, 40, 50, 60, 70, 80, 90, 100]
        # the reading at 20 V ended the way down: the anode went back, and was
        # not sent any lower
        told = _told(client, "Ua")
        assert min(told) == 20 and told[-1] == 30

    def test_down_sweep_predictive_break_reports_its_own_status(self):
        """A way down that rests short of the Ig2 limit is reported as
        ig2_predict.

        Distinct from ig2_break on purpose: nothing was measured over the
        limit, the sweep stopped on what its readings promised, and
        collapsing the two would tell the user the tube drew a current it
        never drew.
        """
        client = _make_mock_client()
        state = {"Ua": 100, "Ug1": 0, "Ug2": 0}
        served = []

        def set_side(name, value, delay=0.05):
            state[name] = value

        def get_param_side(name, real=False):
            if name == "Ig2" and real:
                # the screen takes more as the anode goes down: 5 mA at
                # 50 V, 15 mA (the limit) at 30 V
                raw = max(0, 60 - state["Ua"]) * 50
                served.append(raw / 100.0)
                return raw
            if name == "Ia" and real:
                return 500
            if name == "Er":
                return 0
            return 30 if name == "Ih" else state.get(name, 100)

        client.set_param = MagicMock(side_effect=set_side)
        client.get_param.side_effect = get_param_side
        settings = self._make_settings(
            ua=ScanRange(0, 100, 10),
            ug2=ScanRange(50, 50, 0),
            ig2_max_ma=15.0,
        )
        events = []
        run_scan(client, settings, progress=events.append)
        summary = [e for e in events
                   if isinstance(e, dict) and e.get("event") == SCAN_EVENT_SUMMARY]
        statuses = [c["status"] for c in summary[0]["curves"]]
        assert CURVE_STATUS_IG2_PREDICT in statuses, statuses
        # the screen was brought close to its limit and never over it
        assert 12.0 < max(served) <= 15.0, max(served)

    def test_multiple_ug2_different_start_points(self):
        """Different Ug2 values → different start_idx for bidirectional sweep."""
        client = _make_mock_client()

        def get_param_side(name, real=False):
            last_ua = self._last_set_ua(client, 0)
            last_ug2 = 0
            if client.set_param.called:
                for c in reversed(client.set_param.call_args_list):
                    if c[0][0] == "Ug2":
                        last_ug2 = c[0][1]
                        break
            if name in _HEATER:
                return _HEATER[name]
            if name == "Ig2" and real:
                if last_ug2 >= 300:
                    return 2000 if last_ua < 80 else 100
                else:
                    return 2000 if last_ua < 40 else 100
            if name == "Ia" and real:
                return 500
            if name == "Ua" and real:
                return last_ua
            if name == "Ug2" and real:
                return last_ug2
            if name == "Ug1":
                # the grid stands where it was last commanded: a curve
                # walks it open from its rest bias
                for c in reversed(client.set_param.call_args_list):
                    if c[0][0] == "Ug1":
                        return c[0][1]
            return 0

        client.get_param.side_effect = get_param_side
        settings = self._make_settings(
            ua=ScanRange(0, 100, 20),
            ug1=ScanRange(0, 0, 0),
            ug2=ScanRange(200, 300, 100),
            pig2_max_w=2.5,
            pig2_over_pct=20.0,
        )
        points = run_scan(client, settings)
        pts_200 = [p for p in points if abs(p["ug2"] - 200) < 5]
        pts_300 = [p for p in points if abs(p["ug2"] - 300) < 5]
        for p in pts_200:
            assert p["ua"] >= 40
        for p in pts_300:
            assert p["ua"] >= 80
        assert len(pts_200) > len(pts_300)

    def test_bisection_intermediate_not_in_data(self):
        """With coarse Ua step and bisection, only grid points appear in data."""
        client = _make_mock_client()
        _state = {}

        def capture_set(name, value, delay=0.05):
            _state[name] = value

        def smart_get(name, real=False):
            return 30 if name == "Ih" else _state.get(name, 0)

        client.set_param = MagicMock(side_effect=capture_set)
        client.get_param = MagicMock(side_effect=smart_get)

        # Ua grid: [0, 50, 100, 150, 200], Ug2=200, start_idx=4 (Ua=200)
        # Down sweep: 150, 100, 50, 0 — each step 50V > max_step 25V
        # Bisection inserts intermediates: 175, 125, 75, 25
        settings = self._make_settings(
            ua=ScanRange(0, 200, 50),
            ug1=ScanRange(0, 0, 0),
            ug2=ScanRange(200, 200, 0),
            down_max_step_v=25.0,
        )
        points = run_scan(client, settings)
        assert {25, 75, 125, 175} <= set(_told(client, "Ua")), "the steps were not cut"
        assert sorted(p["ua"] for p in points) == [0, 50, 100, 150, 200]

    def test_bisection_disabled_same_as_grid(self):
        """With down_max_step_v=0, no bisection — result matches grid exactly."""
        client = _make_mock_client()
        _state = {}

        def capture_set(name, value, delay=0.05):
            _state[name] = value

        def smart_get(name, real=False):
            return 30 if name == "Ih" else _state.get(name, 0)

        client.set_param = MagicMock(side_effect=capture_set)
        client.get_param = MagicMock(side_effect=smart_get)

        settings = self._make_settings(
            ua=ScanRange(0, 200, 50),
            ug1=ScanRange(0, 0, 0),
            ug2=ScanRange(200, 200, 0),
            down_max_step_v=0,
        )
        points = run_scan(client, settings)
        ua_in_data = sorted(set(round(p["ua"]) for p in points))
        assert ua_in_data == [0, 50, 100, 150, 200]


class TestCheckHeater:
    """Unit tests for _check_heater."""

    def _settings(self, uh=6.3, ih=0.0):
        return ScanSettings(
            ua=ScanRange(0, 100, 10), ug1=ScanRange(0, 0, 0),
            ug2=ScanRange(0, 0, 0), uh=uh, ih=ih,
            calibration=CalibrationData(),
        )

    @staticmethod
    def _lost(pt, settings) -> bool:
        try:
            _check_heater(pt, settings)
        except HeaterNotHeldError:
            return True
        return False

    @pytest.mark.parametrize("uh, ih, by_voltage, dead", [
        (6.3, 0.76, True, False),
        (6.3, 0.0, True, True),         # it stands on it, and no current flows
        (0.4, 0.15, True, True),        # a cold thread draws at next to nothing
        (0.0, 0.0, True, True),
        (8.0, 0.0, False, True), (0.4, 0.3, False, False)],
        ids=["it glows", "a broken thread", "a sagging supply", "switched off", "by its current: broken",
             "by its current: the voltage is its own affair"])
    def test_a_heater_that_does_not_heat(self, uh, ih, by_voltage, dead):
        assert heater_is_dead(uh, ih, by_voltage) is dead

    def test_uh_ok(self):
        pt = {"uh": 6.2, "ih": 0.3, "ua": 100, "ug1": 0, "ug2": 0, "ia": 5, "ig2": 0}
        assert not self._lost(pt, self._settings(uh=6.3))

    def test_uh_lost(self):
        pt = {"uh": 0.1, "ih": 0.01, "ua": 100, "ug1": 0, "ug2": 0, "ia": 0, "ig2": 0}
        with pytest.raises(HeaterNotHeldError):
            _check_heater(pt, self._settings(uh=6.3))

    def test_ih_ok(self):
        pt = {"uh": 0.0, "ih": 0.3, "ua": 100, "ug1": 0, "ug2": 0, "ia": 5, "ig2": 0}
        assert not self._lost(pt, self._settings(uh=0, ih=0.3))

    def test_ih_lost(self):
        pt = {"uh": 0.0, "ih": 0.005, "ua": 100, "ug1": 0, "ug2": 0, "ia": 0, "ig2": 0}
        with pytest.raises(HeaterNotHeldError):
            _check_heater(pt, self._settings(uh=0, ih=0.3))

    def test_no_heater_configured(self):
        """If uh=0 and ih=0, no check performed: the same cold readings
        are a lost heater as soon as one is set."""
        pt = {"uh": 0.0, "ih": 0.0, "ua": 100, "ug1": 0, "ug2": 0, "ia": 0, "ig2": 0}
        assert not self._lost(pt, self._settings(uh=0, ih=0))
        assert self._lost(pt, self._settings(uh=6.3, ih=0))
        assert self._lost(pt, self._settings(uh=0, ih=0.3))


@pytest.mark.usefixtures("no_waiting")
class TestHeaterLostScan:
    """Integration test: heater loss stops scan and emits event."""

    def _make_settings(self, **kwargs):
        defaults = dict(
            ua=ScanRange(0, 100, 10),
            ug1=ScanRange(0, 0, 0),
            ug2=ScanRange(0, 0, 0),
            uh=6.3, ih=0.0,
            is_triode=True,
            ua_settle_per_volt_s=0.0, ua_settle_base_s=0.0,
            ua_tolerance=1.0, ua_retries=1,
            ug1_settle_per_volt_s=0.0, ug1_settle_base_s=0.0,
            ug1_tolerance=0.1, ug1_retries=1,
            ug2_settle_per_volt_s=0.0, ug2_settle_base_s=0.0,
            ug2_tolerance=1.0, ug2_retries=1,
            ia_samples=1, calibration=CalibrationData(),
        )
        defaults.update(kwargs)
        return ScanSettings(**defaults)

    def test_heater_lost_stops_triode_scan(self):
        """Scan stops when Uh drops to 0 mid-scan, emits heater_lost event."""
        client = _make_mock_client()
        call_count = [0]
        _state = {}

        def capture_set(name, value, delay=0.05):
            _state[name] = value

        def get_side(name, real=False):
            if name == "Uh" and real:
                call_count[0] += 1
                return _HEATER["Uh"] if call_count[0] <= 3 else 0
            if name == "Ih" and real:
                return _HEATER["Ih"] if call_count[0] <= 3 else 0
            return _state.get(name, 0)

        client.set_param = MagicMock(side_effect=capture_set)
        client.get_param = MagicMock(side_effect=get_side)
        events = []
        settings = self._make_settings()
        points = run_scan(client, settings,
                          progress=lambda e: events.append(e))
        assert len(points) < 11
        heater_events = [e for e in events if isinstance(e, dict)
                         and e.get("event") == "heater_lost"]
        assert len(heater_events) == 1
        assert (heater_events[0]["failure"].told, heater_events[0]["failure"].reads) == (6.3, 0.0)

    def test_heater_ok_full_scan(self):
        """With healthy heater, full scan completes normally."""
        client = _make_mock_client()
        _state = {}

        def capture_set(name, value, delay=0.05):
            _state[name] = value

        def get_side(name, real=False):
            return _HEATER.get(name, _state.get(name, 0))

        client.set_param = MagicMock(side_effect=capture_set)
        client.get_param = MagicMock(side_effect=get_side)
        settings = self._make_settings()
        points = run_scan(client, settings)
        assert len(points) == 11


@pytest.mark.usefixtures("no_waiting")
class TestUg2TransitionSafety:
    """Verify that Ua >= Ug2 and Ug1 is cut-off before changing Ug2 level."""

    @patch("time.sleep")
    def test_ua_raised_before_ug2_increase(self, _):
        """When Ug2 increases between levels, Ua must be raised first."""
        client = _make_mock_client()
        state = {"Ua": 0, "Ug1": 0, "Ug2": 0}
        set_log = []  # (param, value) in order

        def capture_set(name, value, delay=0.05):
            state[name] = value
            set_log.append((name, value))

        def get_side(name, real=False):
            if name == "Er":
                return 0
            if name == "Ua" and real:
                return state["Ua"]
            if name == "Ug1" and real:
                return state["Ug1"]
            if name == "Ug2" and real:
                return state["Ug2"]
            return _HEATER.get(name, 100)

        client.set_param = MagicMock(side_effect=capture_set)
        client.get_param = MagicMock(side_effect=get_side)

        settings = _make_scan_settings(
            ua=ScanRange(0, 300, 100),       # 0, 100, 200, 300
            ug1=ScanRange(-2, -2, 0),        # single Ug1=-2
            ug2=ScanRange(100, 200, 100),     # two levels: 100, 200
            is_triode=False,
            ug2_track_ua=False,
        )
        run_scan(client, settings)

        # the safety sequence before the screen goes up to 200
        rises = [i for i, (param, value) in enumerate(set_log)
                 if param == "Ug2" and value == 200]
        assert rises, "Ug2=200 set_param call not found in log"
        preceding = set_log[:rises[0]]
        # Find last Ua set before this Ug2=200
        ua_before = [v for p, v in preceding if p == "Ua"]
        assert ua_before, "Ua must be set before Ug2=200"
        assert ua_before[-1] >= 200, f"Ua={ua_before[-1]} must be >= Ug2=200 before transition"
        # Find last Ug1 set before this Ug2=200 (after last Ug2 change)
        last_ug2_idx = max(
            (j for j, (p, _) in enumerate(preceding) if p == "Ug2"),
            default=-1,
        )
        ug1_between = [v for p, v in preceding[last_ug2_idx + 1:]
                       if p == "Ug1"]
        assert ug1_between, "Ug1 must be set (cut-off) before Ug2 transition"
        # Ug1 should be the most negative value (encoded)
        assert ug1_between[0] == encode_ug1(-2), (
            "Ug1 must be set to most negative value before Ug2 change")

    def test_ua_not_raised_when_ug2_decreases(self):
        """When Ug2 decreases, Ua is already >= Ug2(new), no extra raise needed."""
        client = _make_mock_client()
        state = {"Ua": 0, "Ug1": 0, "Ug2": 0}
        set_log = []

        def capture_set(name, value, delay=0.05):
            state[name] = value
            set_log.append((name, value))

        def get_side(name, real=False):
            if name == "Er":
                return 0
            if name == "Ua" and real:
                return state["Ua"]
            if name == "Ug1" and real:
                return state["Ug1"]
            if name == "Ug2" and real:
                return state["Ug2"]
            return _HEATER.get(name, 100)

        client.set_param = MagicMock(side_effect=capture_set)
        client.get_param = MagicMock(side_effect=get_side)

        settings = _make_scan_settings(
            ua=ScanRange(0, 300, 100),
            ug1=ScanRange(-2, -2, 0),
            ug2=ScanRange(200, 100, -100),    # decreasing: 200, 100
            is_triode=False,
            ug2_track_ua=False,
        )
        run_scan(client, settings)

        # the screen goes down from 200 to 100 before the anode is moved:
        # the anode stands where the sweep of the 200 V level left it,
        # below the new level, and follows the screen down after it
        falls = [i for i, (param, value) in enumerate(set_log)
                 if param == "Ug2" and value == 100]
        assert falls, "Ug2=100 set_param call not found in log"
        anode_before = [v for p, v in set_log[:falls[0]] if p == "Ua"]
        assert anode_before, "the 200 V level was never swept"
        assert anode_before[-1] < 100, "the anode was raised before the screen went down"
        anode_after = [v for p, v in set_log[falls[0] + 1:] if p == "Ua"]
        assert anode_after, "the anode never followed the screen down"
        assert anode_after[0] == 100


@pytest.mark.usefixtures("no_waiting")
class TestPaCheckOrder:
    """Pa must be checked before Ig2/Pg2 to avoid prolonged overload."""

    #: the gas in the tube strikes there: 20 mA to the anode and as much to
    #: the screen, 4 W of 1.1 and 20 mA of 15 at once, where the points before
    #: promised 2 mA and 1
    _STRIKES_AT = 200

    def _over_both_limits(self, tied):
        """How the curve of such a tube ends: its status, its points, the
        highest anode voltage the tester was told."""
        client = _tester_with(lambda ua, ug1, ug2: (
            (20.0, 20.0) if ua >= self._STRIKES_AT else (ua / 100.0, 1.0)))
        settings = _make_scan_settings(
            ua=ScanRange(0, 300, 50),
            ug1=ScanRange(-2, -2, 0),
            ug2=ScanRange(100, 100, 0),
            is_triode=False,
            ug2_track_ua=tied,
            pa_max_w=1.0,
            pa_over_pct=10.0,    # limit = 1.1W
            ig2_max_ma=15.0,
        )
        events = []
        points = run_scan(client, settings, progress=events.append)
        curve, = events[-1]["curves"]
        return curve["status"], sorted(p["ua"] for p in points), max(_told(client, "Ua"))

    def test_track_pa_breaks_before_ig2_skip(self):
        """A screen that follows its anode: the curve ends either way, but it
        is the anode it is told to end by, with the reading as its last point
        (one over the screen limit is not kept)."""
        assert self._over_both_limits(tied=True) == (
            CURVE_STATUS_PA_PARTIAL, [0, 50, 100, 150, 200], self._STRIKES_AT)

    def test_independent_pa_breaks_before_ig2_skip(self):
        """A screen of its own: a point over the screen limit alone is passed
        over on the way up, for the screen takes less further on. The anode
        does not, and no higher voltage is tried."""
        assert self._over_both_limits(tied=False) == (
            CURVE_STATUS_PA_PARTIAL, [0, 50, 100, 150, 200], self._STRIKES_AT)

    def test_independent_down_sweep_skips_pa_landing(self):
        """Down-sweep must not return to start_idx if Pa was exceeded there."""
        client = _make_mock_client()
        state = {"Ua": 0, "Ug1": 0, "Ug2": 0}
        ua_log = []

        def capture_set(name, value, delay=0.05):
            state[name] = value
            if name == "Ua":
                ua_log.append(value)

        def get_side(name, real=False):
            if name == "Er":
                return 0
            if name == "Ua" and real:
                return state.get("Ua", 0)
            if name == "Ug1" and real:
                return state.get("Ug1", 0)
            if name == "Ug2" and real:
                return state.get("Ug2", 0)
            if name == "Ia" and real:
                # Huge current at Ua=200 (start_idx for Ug2=200) → Pa exceeded
                ua = state.get("Ua", 0)
                return 5000 if ua >= 200 else 100
            if name == "Ig2" and real:
                return 100
            return _HEATER.get(name, 100)

        client.set_param = MagicMock(side_effect=capture_set)
        client.get_param = MagicMock(side_effect=get_side)

        settings = _make_scan_settings(
            ua=ScanRange(0, 400, 100),       # 0,100,200,300,400; start_idx=2 (Ua=200)
            ug1=ScanRange(-2, -2, 0),
            ug2=ScanRange(200, 200, 0),
            is_triode=False,
            ug2_track_ua=False,
            pa_max_w=0.5,
            pa_over_pct=10.0,    # limit = 0.55W; Pa@200 = 200*50/1000 = 10W >> limit
        )
        points = run_scan(client, settings)

        # After Pa break at start_idx (Ua=200), down-sweep should land
        # below start_idx, not return to Ua=200.
        # Ua=200 appears for: safety prep, curve init, first sweep point.
        # After the last Ua=200 (sweep break), the next Ua should be < 200.
        last_200_idx = None
        for i, ua in enumerate(ua_log):
            if ua == 200:
                last_200_idx = i
        assert last_200_idx is not None, "Ua=200 must appear in log"
        # All Ua sets after the last Ua=200 should be below 200
        # (these are the down-sweep Ua values)
        after_break = ua_log[last_200_idx + 1:]
        high_after = [ua for ua in after_break if ua >= 200]
        assert high_after == [], (
            f"Down-sweep must not return to Ua>=200 after Pa break, got {high_after}")


# ---------------------------------------------------------------------------
# Pa sweep abort — consecutive first-point Pa breaks
# ---------------------------------------------------------------------------

class _PaAbortBase:
    """Shared helpers for Pa abort tests across sweep modes."""

    def _make_pa_client(self, pa_threshold_ua):
        """Mock client: Ia raw=5000 (50mA) at Ua >= threshold, raw=10 (0.1mA) below."""
        client = _make_mock_client()
        state = {"Ua": 0, "Ug1": 0, "Ug2": 0}

        def capture_set(name, value, delay=0.05):
            state[name] = value

        def get_side(name, real=False):
            if name == "Er":
                return 0
            if name == "Ua" and real:
                return state.get("Ua", 0)
            if name == "Ug1" and real:
                return state.get("Ug1", 0)
            if name == "Ug2" and real:
                return state.get("Ug2", 0)
            if name == "Ia" and real:
                ua = state.get("Ua", 0)
                return 5000 if ua >= pa_threshold_ua else 10
            if name == "Ig2" and real:
                return 0
            return _HEATER.get(name, 100)

        client.set_param = MagicMock(side_effect=capture_set)
        client.get_param = MagicMock(side_effect=get_side)
        return client


@pytest.mark.usefixtures("no_waiting")
class TestPaAbortTriode(_PaAbortBase):
    """Pa abort in triode mode."""

    def test_abort_when_first_ua_exceeds_pa(self):
        """If Pa exceeded on first Ua, remaining Ug1 curves are skipped."""
        # Pa exceeds at any Ua >= 0 (all points over limit)
        client = self._make_pa_client(pa_threshold_ua=0)
        events = []
        settings = _make_scan_settings(
            ua=ScanRange(10, 100, 10),
            ug1=ScanRange(-10, -2, 2),   # 5 curves: -10, -8, -6, -4, -2
            is_triode=True,
            pa_max_w=0.01, pa_over_pct=10.0,
        )
        points = run_scan(client, settings,
                          progress=lambda p: events.append(p))
        # Only 1 curve should run (abort after first)
        curve_dones = [e for e in events if isinstance(e, dict)
                       and e.get("event") == SCAN_EVENT_CURVE_DONE]
        assert len(curve_dones) == 1, f"Expected 1 curve before abort, got {len(curve_dones)}"
        # pa_sweep_abort event emitted
        aborts = [e for e in events if isinstance(e, dict)
                  and e.get("event") == SCAN_EVENT_PA_SWEEP_ABORT]
        assert len(aborts) == 1

    def test_no_abort_when_pa_breaks_mid_curve(self):
        """Pa break on 2nd+ Ua point → sweep continues to next Ug1."""
        # Pa exceeds only at Ua >= 50 — first Ua (10) is safe
        client = self._make_pa_client(pa_threshold_ua=50)
        events = []
        settings = _make_scan_settings(
            ua=ScanRange(10, 100, 10),
            ug1=ScanRange(-10, -2, 2),   # 5 curves
            is_triode=True,
            pa_max_w=0.01, pa_over_pct=10.0,
        )
        points = run_scan(client, settings,
                          progress=lambda p: events.append(p))
        curve_dones = [e for e in events if isinstance(e, dict)
                       and e.get("event") == SCAN_EVENT_CURVE_DONE]
        # All 5 curves should run — Pa break is mid-curve, not first point
        assert len(curve_dones) == 5, f"Expected all 5 curves, got {len(curve_dones)}"
        aborts = [e for e in events if isinstance(e, dict)
                  and e.get("event") == SCAN_EVENT_PA_SWEEP_ABORT]
        assert len(aborts) == 0, "No abort expected"


@pytest.mark.usefixtures("no_waiting")
class TestPaAbortUg2Track(_PaAbortBase):
    """Pa abort in ug2-tracking mode."""

    def test_abort_when_first_ua_exceeds_pa(self):
        """Track mode: Pa on first Ua → abort remaining Ug1 curves."""
        client = self._make_pa_client(pa_threshold_ua=0)
        events = []
        settings = _make_scan_settings(
            ua=ScanRange(10, 100, 10),
            ug1=ScanRange(-10, -2, 2),   # 5 curves
            is_triode=False,
            ug2_track_ua=True,
            ug2_offset=0,
            pa_max_w=0.01, pa_over_pct=10.0,
        )
        points = run_scan(client, settings,
                          progress=lambda p: events.append(p))
        curve_dones = [e for e in events if isinstance(e, dict)
                       and e.get("event") == SCAN_EVENT_CURVE_DONE]
        assert len(curve_dones) == 1
        aborts = [e for e in events if isinstance(e, dict)
                  and e.get("event") == SCAN_EVENT_PA_SWEEP_ABORT]
        assert len(aborts) == 1


@pytest.mark.usefixtures("no_waiting")
class TestPaAbortIndependent(_PaAbortBase):
    """Pa abort in independent Ug2 mode."""

    def test_abort_when_up_and_down_both_empty(self):
        """Independent: Pa on 1st up + empty down → abort Ug1 loop."""
        # Ug2=10, ua_values=[10,20,...,100], start_idx=0 → no down-sweep
        # Pa exceeds everywhere → up has 1 point, down has 0
        client = self._make_pa_client(pa_threshold_ua=0)
        events = []
        settings = _make_scan_settings(
            ua=ScanRange(10, 100, 10),
            ug1=ScanRange(-10, -2, 2),   # 5 curves
            ug2=ScanRange(10, 10, 0),    # start_idx = 0 → no down-sweep
            is_triode=False,
            ug2_track_ua=False,
            pa_max_w=0.01, pa_over_pct=10.0,
        )
        points = run_scan(client, settings,
                          progress=lambda p: events.append(p))
        curve_dones = [e for e in events if isinstance(e, dict)
                       and e.get("event") == SCAN_EVENT_CURVE_DONE]
        assert len(curve_dones) == 1, f"Expected 1 curve before abort, got {len(curve_dones)}"
        aborts = [e for e in events if isinstance(e, dict)
                  and e.get("event") == SCAN_EVENT_PA_SWEEP_ABORT]
        assert len(aborts) == 1

    def test_the_event_says_at_which_screen_voltage(self):
        """It is the curves of one level that are given up."""
        events = []
        settings = _make_scan_settings(
            ua=ScanRange(10, 100, 10), ug1=ScanRange(-10, -2, 2),
            ug2=ScanRange(10, 10, 0), is_triode=False, ug2_track_ua=False,
            pa_max_w=0.01, pa_over_pct=10.0)
        run_scan(self._make_pa_client(pa_threshold_ua=0), settings,
                 progress=events.append)
        assert [e["ug2"] for e in events
                if e.get("event") == SCAN_EVENT_PA_SWEEP_ABORT] == [10]

    def test_no_abort_when_down_has_data(self):
        """Independent: Pa on up but down collects points → no abort."""
        # Ug2=50, Ua=[10..100 step 10], start_idx≈4 (Ua=50)
        # Pa exceeds at Ua>=50, but down-sweep (Ua<50) is fine
        client = self._make_pa_client(pa_threshold_ua=50)
        events = []
        settings = _make_scan_settings(
            ua=ScanRange(10, 100, 10),
            ug1=ScanRange(-10, -2, 2),   # 5 curves
            ug2=ScanRange(50, 50, 0),    # start_idx ≈ 4
            is_triode=False,
            ug2_track_ua=False,
            pa_max_w=0.01, pa_over_pct=10.0,
        )
        points = run_scan(client, settings,
                          progress=lambda p: events.append(p))
        curve_dones = [e for e in events if isinstance(e, dict)
                       and e.get("event") == SCAN_EVENT_CURVE_DONE]
        # All 5 curves should run — down-sweep provides data
        assert len(curve_dones) == 5, f"Expected all 5 curves, got {len(curve_dones)}"
        aborts = [e for e in events if isinstance(e, dict)
                  and e.get("event") == SCAN_EVENT_PA_SWEEP_ABORT]
        assert len(aborts) == 0
        # Down-sweep points exist (Ua < 50)
        low_ua = [p for p in points if p["ua"] < 50]
        assert len(low_ua) > 0, "Down-sweep should collect points below Pa threshold"

    def test_abort_per_ug2_does_not_block_next(self):
        """Abort at one Ug2 does not prevent scanning subsequent Ug2."""
        # Custom client: Ia=50mA (raw 5000) at Ua>=50, Ia=0.01mA (raw 1) below.
        # pa_limit = 1.0 × 1.1 = 1.1W.
        client = _make_mock_client()
        state = {"Ua": 0, "Ug1": 0, "Ug2": 0}
        def cap_set(name, value, delay=0.05):
            state[name] = value
        def get_s(name, real=False):
            if name == "Er": return 0
            if name == "Ua" and real: return state.get("Ua", 0)
            if name == "Ug1" and real: return state.get("Ug1", 0)
            if name == "Ug2" and real: return state.get("Ug2", 0)
            if name == "Ia" and real:
                return 5000 if state.get("Ua", 0) >= 50 else 1
            if name == "Ig2" and real: return 0
            return _HEATER.get(name, 100)
        client.set_param = MagicMock(side_effect=cap_set)
        client.get_param = MagicMock(side_effect=get_s)

        events = []
        settings = _make_scan_settings(
            ua=ScanRange(10, 100, 10),
            ug1=ScanRange(-4, -2, 2),    # 2 curves
            ug2=ScanRange(10, 50, 40),   # two Ug2 levels: 10 and 50
            is_triode=False,
            ug2_track_ua=False,
            pa_max_w=1.0, pa_over_pct=10.0,  # limit = 1.1W
        )
        # Ug2=10: start_idx=0, Ua=10 Ia=0.01mA → Pa ok. Ua=50 Ia=50mA →
        #   Pa=2.5W > 1.1W → break mid-curve → NOT first-point → no abort.
        # Ug2=50: start_idx=4, up Ua=50 Ia=50mA → Pa break on 1st up point.
        #   Down: Ua=40..10 Ia=0.01mA → Pa tiny → points saved.
        #   down_pts > 0 → no abort.
        # Both Ug2 levels run all Ug1 curves.
        points = run_scan(client, settings,
                          progress=lambda p: events.append(p))
        curve_dones = [e for e in events if isinstance(e, dict)
                       and e.get("event") == SCAN_EVENT_CURVE_DONE]
        ug2_10_curves = [e for e in curve_dones if abs(e["ug2"] - 10) < 1]
        ug2_50_curves = [e for e in curve_dones if abs(e["ug2"] - 50) < 1]
        assert len(ug2_10_curves) == 2, "Ug2=10: no abort, both curves run"
        assert len(ug2_50_curves) == 2, "Ug2=50: down has data, no abort"

        # Part 2: ALL Ua exceeding Pa, with the grid at its rest bias as well:
        # the first level cannot be reached, and the one above it is harder
        # on the tube still: it is not tried.
        # Ia=50mA everywhere (raw 5000), limit = 0.0011W → everything exceeds.
        events2 = []
        client2 = self._make_pa_client(pa_threshold_ua=0)
        settings2 = _make_scan_settings(
            ua=ScanRange(10, 100, 10),
            ug1=ScanRange(-4, -2, 2),    # 2 curves
            ug2=ScanRange(10, 50, 40),   # Ug2=10: start_idx=0, Ug2=50: start_idx=4
            is_triode=False,
            ug2_track_ua=False,
            pa_max_w=0.001, pa_over_pct=10.0,  # limit = 0.0011W
        )
        points2 = run_scan(client2, settings2,
                           progress=lambda p: events2.append(p))
        curve_dones2 = [e for e in events2 if isinstance(e, dict)
                        and e.get("event") == SCAN_EVENT_CURVE_DONE]
        ug2_10_c = [e for e in curve_dones2 if abs(e["ug2"] - 10) < 1]
        ug2_50_c = [e for e in curve_dones2 if abs(e["ug2"] - 50) < 1]
        assert len(ug2_10_c) == 1, "Ug2=10: abort after 1 curve"
        assert ug2_50_c == [] and points2 == []
        summary, = (e for e in events2 if e.get("event") == SCAN_EVENT_SUMMARY)
        assert [(c["ug2"], c["status"]) for c in summary["curves"]] == [
            (10, CURVE_STATUS_PA_FIRST), (10, CURVE_STATUS_ABORTED),
            (50, CURVE_STATUS_ABORTED), (50, CURVE_STATUS_ABORTED)]


@pytest.mark.usefixtures("no_waiting")
class TestDownSweepPaContinue(_PaAbortBase):
    """Down-sweep must skip (continue) Pa-exceeded points, not break."""

    def test_down_sweep_continues_past_pa(self):
        """Points below Pa threshold are collected even after Pa point."""
        # Pa exceeds at Ua >= 80. Ug2=80, start_idx≈7 (Ua=80).
        # Up: Ua=80 → Pa break. Down: 70,60,...,10 → Ia=10 → Pa ok.
        client = self._make_pa_client(pa_threshold_ua=80)
        settings = _make_scan_settings(
            ua=ScanRange(10, 100, 10),
            ug1=ScanRange(-2, -2, 0),    # 1 curve
            ug2=ScanRange(80, 80, 0),    # start_idx ≈ 7
            is_triode=False,
            ug2_track_ua=False,
            pa_max_w=0.01, pa_over_pct=10.0,
        )
        points = run_scan(client, settings)
        # Down-sweep should collect points at Ua < 80
        low_ua = [p for p in points if p["ua"] < 80]
        assert len(low_ua) > 0, "Down-sweep must continue past Pa-exceeded points"
        # Verify no points above start_idx (up broke immediately)
        high_ua = [p for p in points if p["ua"] > 80]
        assert len(high_ua) == 0, "Up-sweep should not have points above Pa threshold"


# ---------------------------------------------------------------------------
# Happy-path integration: all points collected, correct count
# ---------------------------------------------------------------------------

class _HappyPathBase:
    """Shared mock: constant Ia=10mA, Ig2=1mA, no limits exceeded."""

    def _make_happy_client(self):
        client = _make_mock_client()
        state = {"Ua": 0, "Ug1": 0, "Ug2": 0}

        def cap_set(name, value, delay=0.05):
            state[name] = value

        def get_s(name, real=False):
            if name == "Er":
                return 0
            if name == "Ua" and real:
                return state.get("Ua", 0)
            if name == "Ug1" and real:
                return state.get("Ug1", 0)
            if name == "Ug2" and real:
                return state.get("Ug2", 0)
            if name == "Ia" and real:
                return 100  # 10.0 mA after decode
            if name == "Ig2" and real:
                return 10   # 0.10 mA after decode
            return _HEATER.get(name, 100)

        client.set_param = MagicMock(side_effect=cap_set)
        client.get_param = MagicMock(side_effect=get_s)
        return client


@pytest.mark.usefixtures("no_waiting")
class TestHappyPathTriode(_HappyPathBase):

    def test_all_points_collected(self):
        client = self._make_happy_client()
        settings = _make_scan_settings(
            ua=ScanRange(10, 50, 10),      # 5 Ua points
            ug1=ScanRange(-6, -2, 2),      # 3 Ug1 curves
            is_triode=True,
        )
        points = run_scan(client, settings)
        assert len(points) == 5 * 3

    def test_ug1_and_ua_values_present(self):
        client = self._make_happy_client()
        settings = _make_scan_settings(
            ua=ScanRange(10, 30, 10),      # 3 Ua
            ug1=ScanRange(-4, -2, 2),      # 2 Ug1
            is_triode=True,
        )
        points = run_scan(client, settings)
        ua_set = {p["ua"] for p in points}
        assert ua_set == {10, 20, 30}


@pytest.mark.usefixtures("no_waiting")
class TestHappyPathUg2Track(_HappyPathBase):

    def test_all_points_collected(self):
        client = self._make_happy_client()
        settings = _make_scan_settings(
            ua=ScanRange(10, 50, 10),      # 5 Ua
            ug1=ScanRange(-4, -2, 2),      # 2 Ug1
            is_triode=False,
            ug2_track_ua=True,
            ug2_offset=0,
        )
        points = run_scan(client, settings)
        assert len(points) == 5 * 2

    def test_ug2_tracks_ua(self):
        """The screen of every point stands at its anode voltage and the
        offset."""
        client = self._make_happy_client()
        settings = _make_scan_settings(
            ua=ScanRange(10, 30, 10),
            ug1=ScanRange(-2, -2, 0),
            is_triode=False,
            ug2_track_ua=True,
            ug2_offset=5,
        )
        points = run_scan(client, settings)
        assert [(p["ua"], p["ug2"]) for p in points] == [(10, 15), (20, 25), (30, 35)]


@pytest.mark.usefixtures("no_waiting")
class TestHappyPathIndependent(_HappyPathBase):

    def test_bidirectional_covers_full_range(self):
        """Independent sweep should collect points both above and below Ug2."""
        client = self._make_happy_client()
        settings = _make_scan_settings(
            ua=ScanRange(10, 100, 10),     # 10 Ua points
            ug1=ScanRange(-2, -2, 0),      # 1 Ug1
            ug2=ScanRange(50, 50, 0),      # start_idx ≈ 4
            is_triode=False,
            ug2_track_ua=False,
        )
        points = run_scan(client, settings)
        ua_values = sorted({p["ua"] for p in points})
        # Should have points both below and above Ug2=50
        below = [u for u in ua_values if u < 50]
        above = [u for u in ua_values if u > 50]
        assert len(below) > 0, "Should have Ua < Ug2 points"
        assert len(above) > 0, "Should have Ua > Ug2 points"
        # Total: all 10 Ua values
        assert len(points) == 10

    def test_multiple_ug2_levels(self):
        client = self._make_happy_client()
        settings = _make_scan_settings(
            ua=ScanRange(10, 50, 10),      # 5 Ua
            ug1=ScanRange(-2, -2, 0),      # 1 Ug1
            ug2=ScanRange(20, 40, 20),     # 2 Ug2 levels: 20, 40
            is_triode=False,
            ug2_track_ua=False,
        )
        points = run_scan(client, settings)
        # Each Ug2 level gets all 5 Ua points × 1 Ug1 = 5
        assert len(points) == 5 * 2


# ---------------------------------------------------------------------------
# pa_over_pct=0 with pa_max_w > 0: protection must be active
# ---------------------------------------------------------------------------

@pytest.mark.usefixtures("no_waiting")
class TestPaOverPctZero(_HappyPathBase):

    def test_pa_over_zero_still_protects(self):
        """pa_over_pct=0 means exact Pa_max limit, not disabled."""
        client = _make_mock_client()
        state = {"Ua": 0, "Ug1": 0, "Ug2": 0}

        def cap_set(name, value, delay=0.05):
            state[name] = value

        def get_s(name, real=False):
            if name == "Er":
                return 0
            if name == "Ua" and real:
                return state.get("Ua", 0)
            if name == "Ug1" and real:
                return state.get("Ug1", 0)
            if name == "Ug2" and real:
                return state.get("Ug2", 0)
            if name == "Ia" and real:
                # raw 50000 → 500 mA → Pa = Ua × 500 / 1000
                return 50000
            if name == "Ig2" and real:
                return 0
            return _HEATER.get(name, 100)

        client.set_param = MagicMock(side_effect=cap_set)
        client.get_param = MagicMock(side_effect=get_s)

        settings = _make_scan_settings(
            ua=ScanRange(10, 100, 10),     # 10 Ua points
            ug1=ScanRange(-2, -2, 0),
            is_triode=True,
            pa_max_w=2.0,                  # limit = 2.0W (0% over)
            pa_over_pct=0,                 # exact limit
        )
        events = []
        points = run_scan(client, settings, progress=events.append)
        # Ia = 500 mA whatever the grid, Pa = Ua × 500 / 1000 = Ua × 0.5:
        # 5 W at the first anode voltage, against a limit of 2.0 W. The
        # reading taken before the grid is opened already says so, and
        # the curve is not started — the tube is not put on a point over
        # its limit to find that out.
        assert points == [], "Pa protection must be active even with pa_over_pct=0"
        summary = [e for e in events if isinstance(e, dict)
                   and e.get("event") == SCAN_EVENT_SUMMARY]
        assert [c["status"] for c in summary[0]["curves"]] == [CURVE_STATUS_PA_FIRST]


# ---------------------------------------------------------------------------
# run_scan initialization: An, Uh, Ih sent to device
# ---------------------------------------------------------------------------

@pytest.mark.usefixtures("no_waiting")
class TestRunScanInit:

    def test_an_uh_ih_sent(self):
        """The anode of the run and its heater are set before anything is put
        on the tube: the heater by its voltage, and its other channel, which
        would undo that one, to zero."""
        client = _make_mock_client(get_param_side_effect=_get_param_default())
        set_log = []

        def log_set(name, value):
            set_log.append((name, value))

        client.set_param = MagicMock(side_effect=log_set)
        remembers(client, An=2)

        settings = _make_scan_settings(
            ua=ScanRange(10, 10, 0),       # 1 point
            ug1=ScanRange(-2, -2, 0),
            is_triode=True,
            an=2,
            uh=6.3,
            ih=0.3,
        )
        run_scan(client, settings)

        first = next(i for i, (name, _value) in enumerate(set_log)
                     if name in ("Ua", "Ug1", "Ug2"))
        assert set_log[:first] == [("An", 2), ("Ih", 0), ("Uh", _HEATER["Uh"])]


# ---------------------------------------------------------------------------
# Pa-coverage on synthetic tube model: verify safe region is fully scanned
# ---------------------------------------------------------------------------

class _SyntheticPentodeScan:
    """A pentode the mock tester simulates for the scans below (no tests
    of its own: a class that inherits tests runs them again).

    A simple monotonic pentode model:
        Ia(mA) = ug1_factor × min(Ua, Ug2) × scale
    where ug1_factor grows with Ug1 openness.  This gives monotonically
    increasing Pa(Ua) per (Ug1, Ug2) curve, so the Pa-safe region is a
    contiguous interval [0, Ua_safe_max] per curve.
    """

    def _tube_ia_ma(self, ua, ug1, ug2):
        """Synthetic pentode: linear rise, saturates at Ug2."""
        if ug1 <= -10:
            return 0.0
        ug1_factor = (ug1 + 10) / 8.0   # 0.25 at -8, 1.0 at -2
        ua_factor = min(ua, ug2) / 100.0
        return ug1_factor * ua_factor * 100  # 0..100 mA

    def _make_client(self):
        """Mock client implementing synthetic tube model.

        State stores raw protocol values; model uses decoded physical units.
        """
        client = _make_mock_client()
        state = {"Ua": 0.0, "Ug1": 0.0, "Ug2": 0.0}

        def cap_set(name, value, delay=0.05):
            state[name] = float(value)

        def get_s(name, real=False):
            if name == "Er":
                return 0
            if name in ("Ua", "Ug2") and real:
                return state.get(name, 0)
            if name == "Ug1" and real:
                # raw Ug1 in hundredths-V; return as stored (decode by caller)
                return state.get("Ug1", 0)
            if name == "Ia" and real:
                # Decode Ug1 from raw for model
                ug1 = -state.get("Ug1", 0) / 100.0
                ia_ma = self._tube_ia_ma(
                    state.get("Ua", 0), ug1, state.get("Ug2", 0),
                )
                return int(round(ia_ma / 0.01))  # raw = mA × 100
            if name == "Ig2" and real:
                return 0
            return _HEATER.get(name, 100)

        client.set_param = MagicMock(side_effect=cap_set)
        client.get_param = MagicMock(side_effect=get_s)
        return client

    def _expected_safe_points(self, ua_values, ug1_values, ug2_values, pa_limit):
        """Compute expected Pa-safe set: (ua, ug1, ug2) where Pa ≤ limit."""
        safe = set()
        for ug2 in ug2_values:
            for ug1 in ug1_values:
                for ua in ua_values:
                    pa = ua * self._tube_ia_ma(ua, ug1, ug2) / 1000.0
                    if pa <= pa_limit:
                        safe.add((ua, ug1, ug2))
        return safe


@pytest.mark.usefixtures("no_waiting")
class TestPaCoverageIndependent(_SyntheticPentodeScan):
    """For every (Ug1, Ug2), all Ua points with Pa ≤ limit are collected."""

    def test_all_safe_points_collected_independent(self):
        """All (Ua, Ug1, Ug2) grid points with Pa ≤ limit must be in output."""
        client = self._make_client()
        ua_range = list(range(10, 101, 10))     # 10..100 step 10
        ug1_range = [-8, -6, -4, -2]
        ug2_range = [100]
        pa_limit_w = 5.0

        settings = _make_scan_settings(
            ua=ScanRange(10, 100, 10),
            ug1=ScanRange(-8, -2, 2),
            ug2=ScanRange(100, 100, 0),
            is_triode=False,
            ug2_track_ua=False,
            pa_max_w=pa_limit_w, pa_over_pct=0,  # exact limit
        )
        points = run_scan(client, settings)

        expected_safe = self._expected_safe_points(
            ua_range, ug1_range, ug2_range, pa_limit_w)

        # Collected points keyed by grid triple
        collected = set()
        for p in points:
            # Snap to grid (settle/read may introduce tiny noise)
            ua = round(p["ua"] / 10) * 10
            ug1 = round(p["ug1"] / 2) * 2
            ug2 = round(p["ug2"] / 10) * 10
            collected.add((ua, ug1, ug2))

        missing = expected_safe - collected
        assert missing == set(), (
            f"Safe points not scanned: {sorted(missing)}\n"
            f"Collected: {len(collected)}, expected safe: {len(expected_safe)}")


# ---------------------------------------------------------------------------
# safe_entry_idx: skip up-sweep for subsequent Ug1 to reduce Pa overload
# ---------------------------------------------------------------------------

@pytest.mark.usefixtures("no_waiting")
class TestSafeEntryIdx(_SyntheticPentodeScan):
    """Verify safe_entry_idx mechanism in independent Ug2 sweep."""

    def _run_and_collect_set_log(self, pa_max_w=5.0):
        """Run scan and return (points, ua_set_log)."""
        client = self._make_client()
        ua_log = []

        original_set = client.set_param.side_effect
        def wrap_set(name, value, delay=0.05):
            original_set(name, value, delay)
            if name == "Ua":
                ua_log.append(float(value))
        client.set_param = MagicMock(side_effect=wrap_set)

        settings = _make_scan_settings(
            ua=ScanRange(10, 100, 10),
            ug1=ScanRange(-8, -2, 2),
            ug2=ScanRange(100, 100, 0),
            is_triode=False,
            ug2_track_ua=False,
            pa_max_w=pa_max_w, pa_over_pct=0,
        )
        with patch("time.sleep"):
            points = run_scan(client, settings)
        return points, ua_log

    def test_subsequent_ug1_skips_up_above_safe_entry(self):
        """For Ug1 after first Pa-limited curve, no points above safe_entry."""
        points, _ = self._run_and_collect_set_log(pa_max_w=5.0)

        # Ug1=-4 hits Pa-break at Ua=100 → safe_entry_idx = 7 (Ua=80).
        # For Ug1=-2 (next), skip_up → no measurements above Ua=80.
        pts_ug1_neg2 = [p for p in points
                        if -3 < p["ug1"] < -1]    # Ug1 ≈ -2
        assert pts_ug1_neg2, "the curve at Ug1 = -2 was not measured"
        max_ua = max(p["ua"] for p in pts_ug1_neg2)
        assert max_ua <= 80, (
            f"Ug1=-2 should not measure above safe_entry (Ua=80), got max Ua={max_ua}")

    def test_no_point_over_the_pa_limit_is_collected(self):
        """Ug1=-4 is the first curve the limit cuts: its up-sweep is ended
        by the forecast below the limit, and the curves after it enter
        from its last safe point — no curve ends on a point over it."""
        points, _ = self._run_and_collect_set_log(pa_max_w=5.0)
        pa_exceed = sum(1 for p in points
                        if p["ua"] * p["ia"] / 1000.0 > 5.0)
        assert pa_exceed == 0, f"Expected no point over the Pa limit, got {pa_exceed}"
        # ...and the limit did cut curves: the scan is not simply below it
        top = max(p["ua"] * p["ia"] / 1000.0 for p in points)
        assert top > 0.8 * 5.0

    def test_safe_entry_resets_per_ug2(self):
        """Where the last, most open curve of a screen level was let in says
        nothing of the first one of the next level: that one, the most closed,
        is measured up to its own limit again."""
        limit_w, grid = 4.8, range(10, 201, 10)
        settings = _make_scan_settings(
            ua=ScanRange(10, 200, 10),
            ug1=ScanRange(-8, -2, 2),
            ug2=ScanRange(100, 200, 100), # 2 Ug2 levels
            is_triode=False,
            ug2_track_ua=False,
            pa_max_w=limit_w, pa_over_pct=0,
        )
        points = run_scan(self._make_client(), settings)

        def measured(ug1, ug2):
            return {p["ua"] for p in points if p["ug1"] == ug1 and p["ug2"] == ug2}

        def allowed(ug1, ug2):
            return {ua for ua in grid
                    if ua * self._tube_ia_ma(ua, ug1, ug2) / 1000.0 <= limit_w}

        # let in at 60 V, where its power is 3.6 W; 130 V are 4.2 W of the
        # first one
        assert max(measured(-2, 100)) == max(allowed(-2, 100)) == 60
        assert max(allowed(-8, 200)) == 130
        for level in (100, 200):
            assert allowed(-8, level) <= measured(-8, level), level

    def test_first_ug1_still_bidirectional(self):
        """First Ug1 at each Ug2 must still do full bidirectional sweep."""
        client = self._make_client()
        settings = _make_scan_settings(
            ua=ScanRange(10, 100, 10),
            ug1=ScanRange(-8, -8, 0),       # only 1 Ug1 (most closed)
            ug2=ScanRange(50, 50, 0),       # start_idx=4, so up and down sweeps
            is_triode=False,
            ug2_track_ua=False,
            pa_max_w=100.0, pa_over_pct=0,  # no Pa limit in practice
        )
        with patch("time.sleep"):
            points = run_scan(client, settings)

        ua_values = sorted({round(p["ua"] / 10) * 10 for p in points})
        # Full range 10..100 should be covered
        assert ua_values == [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]

    def test_refine_with_safe_entry_stays_in_safe_zone(self):
        """The refinement marks whole intervals of the grid, the one past the
        end of a curve among them, and the limit stands in that one: the most
        open curve ends at 70 V with 4.9 W of 5, and would have 5.6 at 75."""
        client = self._make_client()
        settings = _make_scan_settings(
            ua=ScanRange(10, 100, 10),
            ug1=ScanRange(-8, -2, 2),       # 4 curves — later ones skip up
            ug2=ScanRange(100, 100, 0),
            is_triode=False,
            ug2_track_ua=False,
            pa_max_w=5.0, pa_over_pct=0,
            # Enable refine with low thresholds to trigger on our synthetic curve
            refine_enabled=True,
            refine_max_depth=2,
            refine_min_step_ua=3.0,
            refine_onset_ma=0.5,
            refine_curvature_thr=0.05,     # low threshold — triggers easily
            refine_gradient_ratio=2.0,
            refine_ig2_delta_min=0.5,
            refine_delta_ia_thr=0.1,
        )
        points = run_scan(client, settings)
        assert [p["ua"] for p in points if p["ug1"] == -2] == list(range(10, 71, 5))
        assert max(p["ua"] * p["ia"] / 1000.0 for p in points) <= 5.0


# ---------------------------------------------------------------------------
# scan_summary event: per-curve outcomes + duration
# ---------------------------------------------------------------------------

@pytest.mark.usefixtures("no_waiting")
class TestScanSummaryEvent(_SyntheticPentodeScan):
    """Verify scan_summary event is emitted with correct curve statuses."""

    def _capture_events(self, settings):
        client = self._make_client()
        events = []
        with patch("time.sleep"):
            run_scan(client, settings, progress=lambda e: events.append(e))
        return events

    def _get_summary(self, events):
        summaries = [e for e in events if isinstance(e, dict)
                     and e.get("event") == SCAN_EVENT_SUMMARY]
        assert len(summaries) == 1, "Exactly one scan_summary expected"
        return summaries[0]

    def test_summary_happy_path_all_completed(self):
        """Healthy scan: all curves completed."""
        settings = _make_scan_settings(
            ua=ScanRange(10, 50, 10),
            ug1=ScanRange(-8, -6, 2),     # 2 curves
            ug2=ScanRange(50, 50, 0),
            is_triode=False,
            ug2_track_ua=False,
            pa_max_w=100.0, pa_over_pct=0,  # no Pa limit in practice
        )
        events = self._capture_events(settings)
        summary = self._get_summary(events)
        assert len(summary["curves"]) == 2
        assert all(c["status"] == CURVE_STATUS_COMPLETED for c in summary["curves"])
        assert summary["total_points"] > 0

    def test_summary_happy_path_triode_completed(self):
        """Happy-path twin for the TRIODE sweeper: the completed status is
        given by _sweep_triode itself, which the happy path of the
        independent sweeper does not reach."""
        settings = _make_scan_settings(
            ua=ScanRange(10, 50, 10),
            ug1=ScanRange(-8, -6, 2),
            is_triode=True,
            pa_max_w=100.0, pa_over_pct=0,
        )
        events = self._capture_events(settings)
        summary = self._get_summary(events)
        assert len(summary["curves"]) == 2
        assert all(c["status"] == CURVE_STATUS_COMPLETED for c in summary["curves"])

    def test_summary_happy_path_track_completed(self):
        """Happy-path twin for the Ug2-track sweeper (third emission)."""
        settings = _make_scan_settings(
            ua=ScanRange(10, 50, 10),
            ug1=ScanRange(-8, -6, 2),
            ug2=ScanRange(50, 50, 0),
            is_triode=False,
            ug2_track_ua=True,
            pa_max_w=100.0, pa_over_pct=0,
        )
        events = self._capture_events(settings)
        summary = self._get_summary(events)
        assert len(summary["curves"]) == 2
        assert all(c["status"] == CURVE_STATUS_COMPLETED for c in summary["curves"])

    def test_summary_pa_first_reported(self):
        """Pa break on first point: status should be 'pa_first' or similar."""
        # Very tight Pa limit → first curve fails immediately
        client = self._make_client()
        events = []
        settings = _make_scan_settings(
            ua=ScanRange(10, 100, 10),
            ug1=ScanRange(-6, -2, 2),     # 3 curves
            ug2=ScanRange(10, 10, 0),     # start_idx=0 → no down
            is_triode=False,
            ug2_track_ua=False,
            pa_max_w=0.001, pa_over_pct=0,  # 1mW limit — everything exceeds
        )
        with patch("time.sleep"):
            run_scan(client, settings, progress=lambda e: events.append(e))
        summary = self._get_summary(events)
        assert len(summary["curves"]) == 3
        # First curve fails, others aborted
        assert summary["curves"][0]["status"] == CURVE_STATUS_PA_FIRST
        assert summary["curves"][1]["status"] == CURVE_STATUS_ABORTED
        assert summary["curves"][2]["status"] == CURVE_STATUS_ABORTED

    def test_summary_includes_duration(self):
        """Summary should include duration_s field."""
        settings = _make_scan_settings(
            ua=ScanRange(10, 30, 10),
            ug1=ScanRange(-4, -4, 0),
            is_triode=True,
            pa_max_w=100.0, pa_over_pct=0,
        )
        client = self._make_client()
        events = []
        with patch("time.sleep"):
            run_scan(client, settings, progress=lambda e: events.append(e))
        summary = self._get_summary(events)
        assert "duration_s" in summary
        assert summary["duration_s"] >= 0
        assert summary["ended_by"] is None
