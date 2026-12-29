"""Tests for scan settle, verify, protection detection, and settle comm error retry."""

from unittest.mock import MagicMock, patch

import pytest

from tests.scan_test_helpers import (
    _HEATER, _make_mock_client, _get_param_default, _make_scan_settings, _make_cal,
    _tester_with,
    CalibrationData, ScanSettings, ScanRange,
    _set_param_with_settle, run_scan, ProtectionError,
    encode_ug1, decode_ug1,
)
from lm19.protocol import decode_uh, encode_uh
from lm19.scan.io import trip_words
from tests._fake_device import HoldsWhatItIsTold, IaRangeByValue
from lm19.scan.events import (
    ASKS_ABOUT_A_TRIP,
    COMM_ABORT,
    CURVE_STATUS_COMPLETED,
    CURVE_STATUS_PA_FIRST,
    CURVE_STATUS_USER_STOP,
    SCAN_EVENT_CURVE_DONE,
    SCAN_EVENT_SUMMARY,
)


def _times_read(client) -> int:
    """How often the output itself was read: the questions about its
    setpoint and about an error are none of it."""
    return sum(1 for asked in client.get_param.call_args_list
               if asked.kwargs.get("real"))


def _readings(*values, held=250):
    """A tester on which no error stands, and what it reads, one after the
    other; asked what it was told, it says *held*."""
    left = iter(values)
    return lambda name, real=False: 0 if name == "Er" else next(left) if real else held


@pytest.mark.usefixtures("no_waiting")
class TestInterruptibleSettle:
    """Settle waits must abort promptly when stop() is true (principle 3)."""

    def test_interruptible_sleep_none_stop_single_sleep(self):
        from lm19.scan.io import _interruptible_sleep
        with patch("time.sleep") as mock_sleep:
            assert not _interruptible_sleep(0.25, None)
            mock_sleep.assert_called_once_with(0.25)

    def test_interruptible_sleep_aborts_immediately_when_stop_true(self):
        from lm19.scan.io import _interruptible_sleep
        with patch("time.sleep") as mock_sleep:
            assert _interruptible_sleep(5.0, lambda: True)
            mock_sleep.assert_not_called()  # never slept the 5 s

    def test_interruptible_sleep_full_duration_when_stop_false(self):
        """Not stopped, it sleeps the whole time, in pieces short enough
        for a stop to be heard."""
        from lm19.scan.io import _interruptible_sleep
        with patch("time.sleep") as mock_sleep:
            assert not _interruptible_sleep(0.2, lambda: False)
        pieces = [c.args[0] for c in mock_sleep.call_args_list]
        assert sum(pieces) == pytest.approx(0.2, abs=5e-10)
        assert len(pieces) > 1 and max(pieces) <= 0.05 + 1e-12, pieces

    def test_set_param_skips_write_when_stop_true_at_entry(self):
        """If stop is already true on entry, the setpoint is NOT written: a
        worker flagged to stop must never re-assert an output (e.g. right after
        an emergency zero — readback ~0 != target would otherwise re-send the
        target). Returns the device-domain expected value; the worker discards
        it at its next boundary."""
        client = _make_mock_client()
        actual = _set_param_with_settle(
            client, "Ua", 250.0, 0.0,
            settle_per_volt_s=0.1, settle_base_s=1.0,
            tolerance=1.0, max_retries=3,
            stop=lambda: True,
        )
        assert actual == pytest.approx(250.0)
        assert client.set_param.call_count == 0  # no write at all
        client.get_param.assert_not_called()  # verify reads skipped

    def test_set_param_aborts_during_settle_after_write(self):
        """stop false on entry but true during the settle → the initial set
        HAPPENED (call_count == 1), but the settle wait and verify reads are
        skipped. (Entry-gate passes, in-flight settle catches the cancel.)"""
        client = _make_mock_client()
        actual = _set_param_with_settle(
            client, "Ua", 250.0, 0.0,
            settle_per_volt_s=0.1, settle_base_s=1.0,
            tolerance=1.0, max_retries=3,
            stop=lambda: client.set_param.called,
        )
        assert actual == pytest.approx(250.0)
        assert client.set_param.call_count == 1  # initial set only
        assert _times_read(client) == 0  # verify reads skipped

    def test_a_stop_that_came_during_the_question_is_heard(self):
        """Whether an error stands is asked on the wire, some 20 ms long. An
        emergency stop that zeroes the outputs meanwhile is not followed by
        the voltage: neither by the first command nor by a repeat."""
        for readings, sent in (((), 0), ((0, 0, 0), 1)):
            client = _make_mock_client(_readings(*readings))
            asked = client.ask_setpoint.side_effect
            stopped = []

            def question(name, asked=asked, client=client, sent=sent,
                         stopped=stopped):
                if name == "Er" and client.set_param.call_count == sent:
                    stopped.append(name)
                return asked(name)

            client.ask_setpoint.side_effect = question
            actual = _set_param_with_settle(
                client, "Ua", 250.0, 0.0,
                settle_per_volt_s=0.0, settle_base_s=0.0,
                tolerance=1.0, max_retries=3, verify_target=245.0,
                stop=lambda stopped=stopped: bool(stopped))
            assert stopped == ["Er"]
            assert client.set_param.call_count == sent
            assert actual == 245.0

    def test_set_param_with_settle_cancel_returns_verify_target(self):
        """On cancel the function must return the device-domain *verify_target*
        (so the calibrated wrapper's apply_read round-trips to the physical
        target), NOT the command-domain target — otherwise a cancelled SRK set
        with real calibration ends as one that did not come."""
        client = _make_mock_client()
        actual = _set_param_with_settle(
            client, "Ug1", 100.0, 0.0,            # command-domain target
            settle_per_volt_s=0.1, settle_base_s=1.0,
            tolerance=1.0, max_retries=2,
            verify_target=42.0,                   # device-domain (differs)
            stop=lambda: True,
        )
        assert actual == pytest.approx(42.0)  # expected, not target (100)
        client.set_param.assert_not_called()
        client.get_param.assert_not_called()

    def test_set_param_with_settle_stop_false_verifies(self):
        """With stop present but false, behaviour is unchanged (settle+verify)."""
        client = _make_mock_client()
        client.get_param.side_effect = _get_param_default(250)
        actual = _set_param_with_settle(
            client, "Ua", 250.0, 200.0,
            settle_per_volt_s=0.002, settle_base_s=0.15,
            tolerance=1.0, max_retries=2,
            stop=lambda: False,
        )
        assert actual == pytest.approx(250.0)
        assert _times_read(client) == 1  # verification happened


@pytest.mark.usefixtures("no_waiting")
class TestSetParamWithSettle:
    """Tests for the universal _set_param_with_settle function."""

    @patch("time.sleep")
    def test_ua_settle_first_try_ok(self, mock_sleep):
        """Ua reaches target within tolerance on first read — no retry."""
        client = _make_mock_client()
        client.get_param.side_effect = _get_param_default(250)  # exact match
        actual = _set_param_with_settle(
            client, "Ua", 250.0, 200.0,
            settle_per_volt_s=0.002, settle_base_s=0.15,
            tolerance=1.0, max_retries=2,
        )
        assert actual == pytest.approx(250.0)
        # Dynamic settle: |250-200|*0.002 + 0.15 = 0.25
        mock_sleep.assert_called_once()
        settle_time = mock_sleep.call_args[0][0]
        assert settle_time == pytest.approx(0.25, abs=0.0005)
        # set_param called once (no retry needed)
        assert client.set_param.call_count == 1
        assert _times_read(client) == 1

    @patch("time.sleep")
    def test_ua_settle_with_retry(self, mock_sleep):
        """Ua misses tolerance on first read, succeeds on retry."""
        client = _make_mock_client()
        # First read: 245 (off by 5, >1.0 tolerance), second read: 250 (ok)
        client.get_param.side_effect = _readings(245, 250)
        actual = _set_param_with_settle(
            client, "Ua", 250.0, 200.0,
            settle_per_volt_s=0.002, settle_base_s=0.15,
            tolerance=1.0, max_retries=2,
        )
        assert actual == pytest.approx(250.0)
        # set_param: initial + 1 retry = 2
        assert client.set_param.call_count == 2
        # sleep: initial settle + base settle for retry = 2
        assert mock_sleep.call_count == 2

    def test_ua_settle_all_retries_exhausted(self):
        """Ua never reaches tolerance — returns last actual value."""
        client = _make_mock_client()
        client.get_param.side_effect = _readings(245, 247)
        actual = _set_param_with_settle(
            client, "Ua", 250.0, 200.0,
            settle_per_volt_s=0.002, settle_base_s=0.15,
            tolerance=1.0, max_retries=2,
        )
        # Returns last read value even if outside tolerance
        assert actual == pytest.approx(247.0)

    @patch("time.sleep")
    def test_ug1_with_encode_decode(self, mock_sleep):
        """Ug1 uses encode_ug1/decode_ug1 — negative physical values."""
        client = _make_mock_client()
        # encode_ug1(-6.0) = 600; real read returns raw=600 → decode_ug1(600) = -6.0
        client.get_param.return_value = 600
        actual = _set_param_with_settle(
            client, "Ug1", -6.0, -2.0,
            settle_per_volt_s=0.02, settle_base_s=0.15,
            tolerance=0.1, max_retries=2,
            encode_fn=encode_ug1, decode_fn=decode_ug1,
        )
        assert actual == pytest.approx(-6.0)
        # set_param should receive raw=600
        client.set_param.assert_called_with("Ug1", 600)
        # Dynamic settle: |-6-(-2)|*0.02 + 0.15 = 0.23
        settle_time = mock_sleep.call_args[0][0]
        assert settle_time == pytest.approx(0.23, abs=0.0005)

    def test_ug2_single_retry(self):
        """Ug2 with retries=1 — only one read attempt."""
        client = _make_mock_client()
        # off by 5, >1.0 tolerance
        client.get_param.side_effect = _readings(245)
        actual = _set_param_with_settle(
            client, "Ug2", 250.0, 250.0,
            settle_per_volt_s=0.002, settle_base_s=0.15,
            tolerance=1.0, max_retries=1,
        )
        # Returns 245 (no retry with max_retries=1)
        assert actual == pytest.approx(245.0)
        assert client.set_param.call_count == 1
        assert _times_read(client) == 1

    @patch("time.sleep")
    def test_zero_delta_uses_base_settle(self, mock_sleep):
        """When prev == target, settle = base_s only."""
        client = _make_mock_client()
        client.get_param.side_effect = _get_param_default(100)
        _set_param_with_settle(
            client, "Ua", 100.0, 100.0,
            settle_per_volt_s=0.002, settle_base_s=0.15,
            tolerance=1.0, max_retries=1,
        )
        settle_time = mock_sleep.call_args[0][0]
        assert settle_time == pytest.approx(0.15, abs=0.0005)

    @patch("time.sleep")
    def test_large_delta_settle(self, mock_sleep):
        """Large voltage jump 0→300 yields settle ~0.75s."""
        client = _make_mock_client()
        client.get_param.side_effect = _get_param_default(300)
        _set_param_with_settle(
            client, "Ua", 300.0, 0.0,
            settle_per_volt_s=0.002, settle_base_s=0.15,
            tolerance=1.0, max_retries=1,
        )
        settle_time = mock_sleep.call_args[0][0]
        # 300 * 0.002 + 0.15 = 0.75
        assert settle_time == pytest.approx(0.75, abs=0.0005)

    def test_tolerance_boundary_exact(self):
        """Value exactly at tolerance boundary should pass (<=)."""
        client = _make_mock_client()
        # target=250, tolerance=1.0, actual=251 → |251-250|=1.0 <= 1.0 → OK
        client.get_param.side_effect = _get_param_default(251)
        actual = _set_param_with_settle(
            client, "Ua", 250.0, 250.0,
            settle_per_volt_s=0.002, settle_base_s=0.15,
            tolerance=1.0, max_retries=2,
        )
        assert actual == pytest.approx(251.0)
        # Should pass on first read — no retry
        assert client.set_param.call_count == 1
        assert _times_read(client) == 1

    def test_tolerance_boundary_just_over(self):
        """Value just over tolerance should trigger retry."""
        client = _make_mock_client()
        # target=250, tolerance=1.0, first read=252 (off by 2 > 1.0), retry → 250
        client.get_param.side_effect = _readings(252, 250)
        actual = _set_param_with_settle(
            client, "Ua", 250.0, 250.0,
            settle_per_volt_s=0.002, settle_base_s=0.15,
            tolerance=1.0, max_retries=2,
        )
        assert actual == pytest.approx(250.0)
        # set_param: initial + retry = 2
        assert client.set_param.call_count == 2

    @patch("time.sleep")
    def test_ug1_large_jump_settle(self, mock_sleep):
        """Ug1 large jump (-1 → -20) with settle_per_volt_s=0.02."""
        client = _make_mock_client()
        # decode_ug1(1900) = -19.0 (close enough for tolerance 0.1)
        client.get_param.return_value = 2000  # decode_ug1(2000) = -20.0
        actual = _set_param_with_settle(
            client, "Ug1", -20.0, -1.0,
            settle_per_volt_s=0.02, settle_base_s=0.15,
            tolerance=0.1, max_retries=2,
            encode_fn=encode_ug1, decode_fn=decode_ug1,
        )
        assert actual == pytest.approx(-20.0)
        # Settle: |-20-(-1)|*0.02 + 0.15 = 19*0.02 + 0.15 = 0.53
        settle_time = mock_sleep.call_args[0][0]
        assert settle_time == pytest.approx(0.53, abs=0.0005)


@pytest.mark.usefixtures("no_waiting")
class TestVerifyTarget:
    """verify_target — expected device-space reading for the settle verify.

    The caller passes read_inverse(target_phys); the pipe stays raw and
    just compares the decoded reading against verify_target, not target.
    """

    def test_verify_target_success_first_shot(self):
        """Reading matches verify_target (not target) → no retry."""
        client = _make_mock_client()
        # == verify_target, != target
        client.get_param.side_effect = _get_param_default(245)
        actual = _set_param_with_settle(
            client, "Ua", 250.0, 200.0,
            settle_per_volt_s=0.002, settle_base_s=0.15,
            tolerance=1.0, max_retries=2,
            verify_target=245.0,
        )
        # Returns raw decoded reading, no transformation
        assert actual == pytest.approx(245.0)
        assert client.set_param.call_count == 1
        assert _times_read(client) == 1

    def test_verify_target_miss_retries(self):
        """Reading equals target but not verify_target → retry happens."""
        client = _make_mock_client()
        # First read 250 (== target, but 5 off verify_target) → retry → 245
        client.get_param.side_effect = _readings(250, 245)
        actual = _set_param_with_settle(
            client, "Ua", 250.0, 200.0,
            settle_per_volt_s=0.002, settle_base_s=0.15,
            tolerance=1.0, max_retries=2,
            verify_target=245.0,
        )
        assert actual == pytest.approx(245.0)
        assert client.set_param.call_count == 2

    def test_retry_resends_same_raw(self):
        """Feedforward contract: retry re-sends the same encoded command."""
        client = _make_mock_client()
        client.get_param.side_effect = _readings(240, 245)
        _set_param_with_settle(
            client, "Ua", 250.0, 200.0,
            settle_per_volt_s=0.002, settle_base_s=0.15,
            tolerance=1.0, max_retries=2,
            verify_target=245.0,
        )
        raws = [c.args[1] for c in client.set_param.call_args_list]
        assert raws[0] == raws[1]

    def test_protection_check_independent_of_verify_target(self):
        """Setpoint protection check stays in raw command space.

        Firmware zeroed the setpoint (OVERIA) → ProtectionError must be
        raised regardless of verify_target.
        """
        client = _make_mock_client()
        # 2 verify reads, both off verify_target
        client.get_param.side_effect = _readings(100, 100, held=0)
        with pytest.raises(ProtectionError):
            _set_param_with_settle(
                client, "Ua", 250.0, 200.0,
                settle_per_volt_s=0.002, settle_base_s=0.15,
                tolerance=1.0, max_retries=2,
                verify_target=245.0,
            )


class _OnItsWay(HoldsWhatItIsTold):
    """A tester whose supply is on its way for as long as the program gives
    it: 100 V a second, by the pauses it makes."""

    def __init__(self, monkeypatch, name="Ua"):
        super().__init__()
        self.name, self.at, self.waited = name, 0.0, []
        monkeypatch.setattr("lm19.scan.io.time.sleep", self.pause)

    def pause(self, seconds):
        self.waited.append(seconds)
        to = self.sets.get(self.name, 0)
        step = 100.0 * seconds
        self.at = min(self.at + step, to) if to >= self.at else max(self.at - step, to)

    def get_param(self, name, real=False):
        return round(self.at) if real and name == self.name else super().get_param(name, real)


class TestACommandLostOnTheWay:
    """The tester drops a command with a spoiled byte without a word. It took
    a scan for "the protection has tripped", and S/R/K read a corner while the
    supply, told again, was still coming."""

    @staticmethod
    def _set(tester, tries=1, **more):
        return _set_param_with_settle(
            tester, "Ua", 200.0, 0.0, settle_per_volt_s=0.012, settle_base_s=0.1,
            tolerance=1.0, max_retries=tries, **more)

    @pytest.mark.parametrize("tries", [1, 3])
    def test_is_sent_again_and_given_its_whole_way(self, monkeypatch, tries):
        tester = _OnItsWay(monkeypatch)
        tester.lose_one("Ua")
        assert self._set(tester, tries) == 200.0
        assert tester.writes == [("Ua", 200), ("Ua", 200)] and tester.at == 200.0

    def test_lost_twice_it_is_what_the_tester_has_taken_off(self, monkeypatch):
        """... by its own protection against heat, which leaves no error."""
        tester = _OnItsWay(monkeypatch)
        tester._drops = lambda name: name == "Ua"
        with pytest.raises(ProtectionError) as ended:
            self._set(tester)
        assert ended.value.er == 0 and len(tester.writes) == 2

    def test_over_an_error_it_is_not_sent_again(self, monkeypatch):
        tester = _OnItsWay(monkeypatch)
        send = tester.set_param

        def trips(name, value):
            send(name, 0)
            tester.sets["Er"] = 0x04

        tester.set_param = trips
        with pytest.raises(ProtectionError) as ended:
            self._set(tester)
        assert ended.value.er == 0x04 and len(tester.writes) == 1

    def test_nor_after_a_stop(self, monkeypatch):
        tester = _OnItsWay(monkeypatch)
        tester.lose_one("Ua")
        self._set(tester, stop=lambda: len(tester.waited) > 40)     # (in the settle)
        assert len(tester.writes) == 1

    def test_an_output_that_holds_its_setpoint_was_not_lost(self, monkeypatch):
        """It stands short of it, loaded down: nothing is gained by sending."""
        tester = _OnItsWay(monkeypatch)
        monkeypatch.setattr(tester, "pause", lambda seconds: None)
        monkeypatch.setattr("lm19.scan.io.time.sleep", tester.pause)
        assert self._set(tester) == 0.0
        assert len(tester.writes) == 1

    def test_one_that_does_not_say_is_waited_for_as_before(self, monkeypatch):
        tester = _OnItsWay(monkeypatch)
        real = tester.get_param

        def silent(name, real_=False, **kwargs):
            if kwargs.get("real", real_):
                return real(name, True)
            raise ValueError("Invalid response: ''")

        tester.get_param = silent
        tester.at = 150.0
        monkeypatch.setattr("lm19.scan.io.time.sleep", lambda seconds: None)
        assert self._set(tester, tries=2) == 150.0
        assert len(tester.writes) == 2


@pytest.mark.usefixtures("no_waiting")
class TestRunScanSettle:
    """Integration tests for run_scan with settle/verify."""

    def _make_settings(self, **kwargs):
        """Create minimal ScanSettings for testing."""
        defaults = dict(
            ua=ScanRange(100, 200, 100),  # 2 points: 100, 200
            ug1=ScanRange(-2.0, -1.0, 1.0),  # 2 points: -2.0, -1.0
            ug2=ScanRange(250, 250, 0),  # single value
            uh=6.3, ih=0.0,
            is_triode=True,
            ua_settle_per_volt_s=0.002,
            ua_settle_base_s=0.01,  # tiny for fast test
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

    @patch("time.sleep")
    def test_triode_scan_uses_settle(self, mock_sleep):
        """Triode scan calls _set_param_with_settle for Ua and Ug1."""
        client = _make_mock_client()
        # For the initial reads of Ua, Ug1, Ug2 (prev values)
        # then per-point: Ug1 settle verify, Ua settle verify, 7 measurement reads
        # 2 ug1 values × (1 verify + 2 ua × (1 verify + 7 reads))
        # = 2 × (1 + 2 × 8) = 2 × 17 = 34, plus 3 initial = 37
        client.get_param.side_effect = _get_param_default(100)  # all reads return 100 (0 for Er)
        settings = self._make_settings()
        points = run_scan(client, settings)
        # 2 ug1 × 2 ua = 4 points
        assert len(points) == 4
        # Verify sleep was called (dynamic settle)
        assert mock_sleep.call_count > 0

    def test_pentode_scan_settles_ug2(self):
        """Pentode scan calls settle for Ug2 as well."""
        # State-tracking mock: Ua reads what was set. Needed so that
        # safe_entry_idx mechanism in independent sweep sees a real
        # bidirectional coverage (not safe_entry=0 collapse).
        client = _make_mock_client()
        state = {"Ua": 0.0, "Ug1": 0.0, "Ug2": 0.0}

        def cap_set(name, value):
            state[name] = float(value)

        def get_s(name, real=False):
            if name == "Er":
                return 0
            if name in ("Ua", "Ug2") and real:
                return state.get(name, 0)
            if name == "Ug1" and real:
                return state.get("Ug1", 0)
            return _HEATER.get(name, 100)

        client.set_param = MagicMock(side_effect=cap_set)
        client.get_param = MagicMock(side_effect=get_s)
        settings = self._make_settings(
            is_triode=False,
            ug2=ScanRange(200, 250, 50),  # 2 ug2 values
            down_max_step_v=0,  # disable bisection for this test
        )
        points = run_scan(client, settings)
        # 2 ug2 × 2 ug1 × 2 ua = 8 points
        assert len(points) == 8

    def test_track_mode_settles_ug2_per_point(self):
        """Track mode: Ug2 settled for each Ua point."""
        client = _make_mock_client()
        client.get_param.side_effect = _get_param_default(100)
        settings = self._make_settings(
            is_triode=False,
            ug2_track_ua=True,
            ug2_offset=0.0,
        )
        points = run_scan(client, settings)
        # 2 ug1 × 2 ua = 4 points
        assert len(points) == 4

    def test_ia_samples_in_scan(self):
        """A point of a scan is made of as many readings as the settings ask
        for: 4.9, 5.2 and 5.0 mA are 5.0, their median."""
        client = _make_mock_client()
        samples = iter((490, 520, 500))
        client.get_param.side_effect = lambda name, real=False: (
            next(samples) if name == "Ia" else _get_param_default(100)(name, real))
        settings = self._make_settings(
            ua=ScanRange(100, 100, 0),  # single point
            ug1=ScanRange(-1.0, -1.0, 0),
            ia_samples=3,
        )
        point, = run_scan(client, settings)
        assert client.get_snapshot.call_count == 3
        assert point["ia"] == pytest.approx(5.0)

    def test_pa_limit_still_works(self):
        """A tube over its Pa limit whatever the grid is not swept: the
        reading taken before the grid is opened says so, and the curve is
        not started."""
        client = _make_mock_client()
        state = {}

        def get_param_side_effect(name, real=False):
            if name == "Ia" and real:
                return 50000  # 50000*0.01=500mA → Pa=50W
            if name == "Er":
                return 0
            # the supplies stand where they were last commanded, and the
            # heater takes its current
            return 30 if name == "Ih" else state.get(name, 100)

        client.set_param = MagicMock(
            side_effect=lambda name, value, delay=0.05: state.update(
                {name: value}))
        client.get_param.side_effect = get_param_side_effect
        settings = self._make_settings(
            ua=ScanRange(100, 300, 100),  # 3 points
            ug1=ScanRange(-2.0, -2.0, 0),
            pa_max_w=5.0,
            pa_over_pct=10.0,  # limit = 5.5W
        )
        events = []
        points = run_scan(client, settings, progress=events.append)
        # Pa = 100 * 500 / 1000 = 50W >> 5.5W → nothing is measured
        assert points == []
        summary = [e for e in events if isinstance(e, dict)
                   and e.get("event") == SCAN_EVENT_SUMMARY]
        assert [c["status"] for c in summary[0]["curves"]] == [CURVE_STATUS_PA_FIRST]

    def test_stop_callback_aborts_scan(self):
        """A stop asked for after the fifth point ends the scan there. What
        was read stays; the curve it fell in and the ones after it are told as
        stopped, and the tester is told nothing more."""
        client = _tester_with(lambda ua, ug1, ug2: (ua / 50.0, 0.0))
        events, sent = [], []

        def progress(said):
            events.append(said)
            if "event" not in said:
                sent.append(client.set_param.call_count)

        settings = self._make_settings(
            ua=ScanRange(100, 300, 100),  # 3 ua points
            ug1=ScanRange(-4.0, -1.0, 1.0),  # 4 ug1 points → 12 total
        )
        points = run_scan(client, settings, progress=progress, stop=lambda: len(sent) >= 5)
        assert len(points) == 5
        assert [(c["points"], c["status"]) for c in events[-1]["curves"]] == [
            (3, CURVE_STATUS_COMPLETED), (2, CURVE_STATUS_USER_STOP),
            (0, CURVE_STATUS_USER_STOP), (0, CURVE_STATUS_USER_STOP)]
        assert client.set_param.call_count == sent[-1]

    def test_progress_callback_called(self):
        """Progress callback receives point dicts and curve_done events."""
        client = _make_mock_client()
        client.get_param.side_effect = _get_param_default(100)
        events = []
        settings = self._make_settings(
            ua=ScanRange(100, 200, 100),  # 2 ua
            ug1=ScanRange(-2.0, -1.0, 1.0),  # 2 ug1
        )
        run_scan(client, settings, progress=lambda e: events.append(e))
        # 4 measurement points + 2 curve_done events = 6
        point_events = [e for e in events if "ua" in e]
        curve_done_events = [e for e in events if e.get("event") == SCAN_EVENT_CURVE_DONE]
        assert len(point_events) == 4
        assert len(curve_done_events) == 2
        # curve_done should carry ug1 value
        assert "ug1" in curve_done_events[0]

    def test_track_mode_ug2_equals_ua_plus_offset(self):
        """Track mode: Ug2 target = max(0, Ua + offset)."""
        client = _make_mock_client()
        set_calls = []
        original_set = client.set_param

        def capture_set(name, value, delay=0.05):
            set_calls.append((name, value))

        client.set_param = MagicMock(side_effect=capture_set)
        client.get_param.side_effect = _get_param_default(100)

        settings = self._make_settings(
            is_triode=False,
            ug2_track_ua=True,
            ug2_offset=-10.0,
            ua=ScanRange(100, 200, 100),  # Ua: 100, 200
            ug1=ScanRange(-2.0, -2.0, 0),
        )
        run_scan(client, settings)
        # Find Ug2 set_param calls (exclude initial An, Uh setup)
        ug2_sets = [v for n, v in set_calls if n == "Ug2"]
        # For Ua=100: Ug2 = max(0, 100 + (-10)) = 90
        # For Ua=200: Ug2 = max(0, 200 + (-10)) = 190
        assert 90 in ug2_sets
        assert 190 in ug2_sets

    def test_track_mode_ug2_clamps_to_zero(self):
        """Track mode with large negative offset: Ug2 = max(0, ...)."""
        client = _make_mock_client()
        set_calls = []
        _state = {}

        def capture_set(name, value, delay=0.05):
            set_calls.append((name, value))
            _state[name] = value

        def capture_get(name, real=False):
            return _HEATER.get(name, _state.get(name, 0))

        client.set_param = MagicMock(side_effect=capture_set)
        client.get_param = MagicMock(side_effect=capture_get)

        settings = self._make_settings(
            is_triode=False,
            ug2_track_ua=True,
            ug2_offset=-200.0,  # Ua=50 → Ug2 = max(0, 50-200) = 0
            ua=ScanRange(50, 50, 0),
            ug1=ScanRange(-2.0, -2.0, 0),
        )
        point, = run_scan(client, settings)
        assert (point["ua"], point["ug2"]) == (50, 0)
        # the screen is told so, and nothing else (not -150 V)
        assert {v for n, v in set_calls if n == "Ug2"} == {0}


@pytest.mark.usefixtures("no_waiting")
class TestSettleCommErrorRetry:
    """Tests for comm error retry in settle functions (_wrap_settle)."""

    def _make_settings(self, **kwargs):
        defaults = dict(
            ua=ScanRange(100, 200, 100),   # 2 Ua points: 100, 200
            ug1=ScanRange(-2.0, -2.0, 0),  # single Ug1
            ug2=ScanRange(0, 0, 0),
            uh=6.3, ih=0.0,
            is_triode=True,
            ua_settle_per_volt_s=0.0, ua_settle_base_s=0.0,
            ua_tolerance=999.0, ua_retries=1,
            ug1_settle_per_volt_s=0.0, ug1_settle_base_s=0.0,
            ug1_tolerance=999.0, ug1_retries=1,
            ug2_settle_per_volt_s=0.0, ug2_settle_base_s=0.0,
            ug2_tolerance=999.0, ug2_retries=1,
            ia_samples=1, calibration=CalibrationData(),
            comm_retries=2,
        )
        defaults.update(kwargs)
        return ScanSettings(**defaults)

    def test_settle_auto_retry_succeeds(self):
        """Comm error during Ua settle, auto-retry succeeds — on_comm_error NOT called."""
        client = _make_mock_client()
        ua_real_calls = [0]
        fail_on_call = 4  # first 3 = initial reads, 4th = first settle

        def get_param_side(name, real=False):
            if name == "Ua" and real:
                ua_real_calls[0] += 1
                if ua_real_calls[0] == fail_on_call:
                    raise ValueError("Unexpected param 0Ua, expected Ua")
            return 0 if name == "Er" else _HEATER.get(name, 100)

        client.get_param.side_effect = get_param_side
        on_error = MagicMock()
        settings = self._make_settings(comm_retries=2)
        points = run_scan(client, settings, on_comm_error=on_error)
        assert len(points) == 2
        on_error.assert_not_called()

    def test_settle_abort_raises(self):
        """Auto-retries exhausted in settle, user aborts — exception propagated."""
        client = _make_mock_client()
        ua_real_calls = [0]

        def get_param_side(name, real=False):
            # Let the initial reads of the anode succeed, then fail on settle
            if name == "Ua" and real:
                ua_real_calls[0] += 1
                if ua_real_calls[0] > 3:
                    raise ValueError("Unexpected param 0Ua, expected Ua")
            return 0 if name == "Er" else _HEATER.get(name, 100)

        client.get_param.side_effect = get_param_side
        on_error = MagicMock(return_value=COMM_ABORT)
        settings = self._make_settings(comm_retries=0)
        run_scan(client, settings, on_comm_error=on_error)
        on_error.assert_called_once()
        assert isinstance(on_error.call_args.args[0].failure, ValueError)


class TestNothingIsSentOverATrip:
    """250 V on a short: the tester takes them off and keeps the error until
    its knob is turned. The output "had not settled", 250 V were sent once
    more and stood there with no protection left to trip, while the run
    asked the user what to do."""

    OVER_IA = 2

    def _send(self, name, target, errors, readings, **more):
        """How often a command went out, and what stopped it: *errors* is
        what the tester answers to the question about its error, the last
        one for good."""
        client = _make_mock_client()
        left, asked_for = iter(readings), list(errors)
        client.get_param.side_effect = lambda asked, real=False: (
            (asked_for.pop(0) if len(asked_for) > 1 else asked_for[0])
            if asked == "Er" else next(left) if real else 0)
        settle = dict(settle_per_volt_s=0.0, settle_base_s=0.0,
                      tolerance=1.0, max_retries=3, **more)
        try:
            with patch("time.sleep"):
                _set_param_with_settle(client, name, target, 0.0, **settle)
        except ProtectionError as exc:
            return client.set_param.call_count, exc
        return client.set_param.call_count, None

    @pytest.mark.parametrize("name", ["Ua", "Ug2"])
    def test_an_output_that_was_taken_off_is_not_sent_again(self, name):
        sent, trip = self._send(name, 250.0, (0, self.OVER_IA), (0, 0, 0))
        assert sent == 1
        assert trip.er == self.OVER_IA
        assert str(trip) == f"Hardware protection: OC:Ia ({name}: target=250.0)"

    @pytest.mark.parametrize("name", ["Ua", "Ug2"])
    def test_nor_is_one_over_an_error_that_stood_before(self, name):
        sent, trip = self._send(name, 250.0, (self.OVER_IA,), ())
        assert (sent, trip.er) == (0, self.OVER_IA)

    def test_an_error_named_once_is_a_spoiled_answer(self):
        """(It broke off the Health test of a good tube.)"""
        sent, trip = self._send("Ua", 250.0, (4, 0), (250,))
        assert (sent, trip) == (1, None)
        sent, trip = self._send("Ua", 250.0, (0, 4, 0), (200, 250))
        assert (sent, trip) == (2, None)

    def test_one_that_is_only_slow_is_sent_again(self):
        sent, trip = self._send("Ua", 250.0, (0,), (200, 230, 250))
        assert (sent, trip) == (3, None)

    def test_a_zero_goes_out_whatever_stands(self):
        """(The output discharges, and is to go off.)"""
        for name in ("Ua", "Ug2"):
            sent, trip = self._send(name, 0.0, (self.OVER_IA,), (120, 40, 0))
            assert (sent, trip) == (3, None)

    def test_so_does_the_bias_of_the_grid(self):
        sent, trip = self._send("Ug1", -24.0, (self.OVER_IA,), (500, 1500, 2400),
                                encode_fn=encode_ug1, decode_fn=decode_ug1)
        assert (sent, trip) == (3, None)

    def test_and_the_heater(self):
        """(Its protection trips again; and Health brings it back while it
        tells of the trip: refused there, it would hide it.)"""
        sent, trip = self._send("Uh", 6.3, (self.OVER_IA,), (0, 3, 63),
                                encode_fn=encode_uh, decode_fn=decode_uh)
        assert (sent, trip) == (3, None)

    def test_an_output_found_at_zero_names_the_error_with_it(self):
        """The trip came after the last repeat: the setpoint tells of it."""
        sent, trip = self._send("Ua", 250.0, (0, 0, 0, self.OVER_IA), (0, 0, 0))
        assert (sent, trip.er) == (3, self.OVER_IA)
        assert "Hardware protection: OC:Ia" in str(trip)
        assert "setpoint=0.0" in str(trip)

    def test_or_none_if_none_stands(self):
        """(An overheat is gone once the tester has cooled.)"""
        sent, trip = self._send("Ua", 250.0, (0,), (0, 0, 0))
        assert (sent, trip.er) == (3, 0)
        assert "Device protection active" in str(trip)

    def test_an_unknown_error_is_named_by_its_number(self):
        assert trip_words(0x10) == "Hardware protection: Er=0x10"
        assert trip_words(0x06) == "Hardware protection: OC:Ia, OC:Ig2"


@pytest.mark.usefixtures("no_waiting")
class TestProtectionDetection:
    """Tests for device protection detection in _set_param_with_settle."""

    def test_protection_detected_when_setpoint_zeroed(self):
        """Firmware zeros setpoint (OVERIA) → ProtectionError raised."""
        client = _make_mock_client()

        def get_param_side(name, real=False):
            if name == "Ua" and real:
                return 0  # real value: protection forced PWM to 0
            if name == "Ua" and not real:
                return 0  # setpoint: firmware zeroed uaset
            return 0 if name == "Er" else 100

        client.get_param.side_effect = get_param_side
        with pytest.raises(ProtectionError) as ctx:
            _set_param_with_settle(
                client, "Ua", 250.0, 0.0,
                settle_per_volt_s=0.0, settle_base_s=0.0,
                tolerance=1.0, max_retries=2,
            )
        assert "Ua" in str(ctx.value)
        assert "target=250.0" in str(ctx.value)

    def test_no_protection_when_setpoint_matches(self):
        """Setpoint preserved (normal settle failure) → returns actual, no exception."""
        client = _make_mock_client()

        def get_param_side(name, real=False):
            if name == "Ua" and real:
                return 240  # real value: just outside tolerance
            if name == "Ua" and not real:
                return 250  # setpoint intact — not protection
            return 0 if name == "Er" else 100

        client.get_param.side_effect = get_param_side
        actual = _set_param_with_settle(
            client, "Ua", 250.0, 0.0,
            settle_per_volt_s=0.0, settle_base_s=0.0,
            tolerance=1.0, max_retries=2,
        )
        assert actual == 240.0

    def test_no_protection_check_when_target_zero(self):
        """Target=0 → no protection check (would false-positive)."""
        client = _make_mock_client()
        client.get_param.return_value = 0
        actual = _set_param_with_settle(
            client, "Ua", 0.0, 250.0,
            settle_per_volt_s=0.0, settle_base_s=0.0,
            tolerance=1.0, max_retries=1,
        )
        assert actual == 0.0

    def test_protection_in_scan_goes_to_user_dialog(self):
        """ProtectionError in settle skips auto-retries, goes to on_comm_error."""
        client = _make_mock_client()
        # The firmware has zeroed the anode, and it reads so. The error stands
        # no more: the tube that trips it is off.
        client.get_param.side_effect = lambda name, real=False: (
            0 if name in ("Ua", "Er") else _HEATER.get(name, 100))
        on_error = MagicMock(return_value=COMM_ABORT)

        settings = ScanSettings(
            ua=ScanRange(100, 100, 0), ug1=ScanRange(-2.0, -2.0, 0),
            ug2=ScanRange(0, 0, 0), uh=6.3, ih=0.0, is_triode=True,
            ua_settle_per_volt_s=0.0, ua_settle_base_s=0.0,
            ua_tolerance=1.0, ua_retries=1,
            ug1_settle_per_volt_s=0.0, ug1_settle_base_s=0.0,
            ug1_tolerance=999.0, ug1_retries=1,
            ug2_settle_per_volt_s=0.0, ug2_settle_base_s=0.0,
            ug2_tolerance=999.0, ug2_retries=1,
            ia_samples=1, calibration=CalibrationData(), comm_retries=2,
        )
        run_scan(client, settings, on_comm_error=on_error)
        question, = on_error.call_args.args
        assert question.about == ASKS_ABOUT_A_TRIP and isinstance(question.failure, ProtectionError)


# ── a whole scan through the calibration ──


class _DacErrorScanClient(IaRangeByValue):
    """Stateful run_scan device: Ua DAC + ADC linear error models.

    DAC: physical Ua = dac_gain * commanded + dac_offset.
    ADC: reading r such that apply_read(r) == physical, i.e.
    r = (physical - read_offset) / read_gain (honest by default).
    Other channels ideal.
    """

    def __init__(self, dac_gain=1.04, dac_offset=2.0,
                 read_gain=1.0, read_offset=0.0):
        self.dac_gain = dac_gain
        self.dac_offset = dac_offset
        self.read_gain = read_gain
        self.read_offset = read_offset
        self.state = {"Ua": 0, "Ug1": 0, "Ug2": 0, "Uh": 0, "Ih": 0, "An": 1}
        self.set_calls = []

    def set_param(self, name, value):
        self.set_calls.append((name, value))
        self.state[name] = value

    def get_param(self, name, real=False):
        if name == "Er":
            return 0
        if name == "Ia":
            return 500   # 5.0 mA — constant plate current, value irrelevant
        if name == "Ig2":
            return 0
        if name == "Uh":
            return 63    # 6.3 V — heater present (passes _check_heater)
        if name == "Ih":
            return 30
        if not real:
            return self.state.get(name, 0)
        if name == "Ua":
            phys = self.dac_gain * float(self.state["Ua"]) + self.dac_offset
            return (phys - self.read_offset) / self.read_gain
        return self.state.get(name, 0)

    def is_open(self):
        return True


@pytest.mark.usefixtures("no_waiting")
class TestScanCalibratedRoundTrip:
    """Saved scan points land on the requested grid in physical volts.

    A raw target sent to a DAC with a systematic error puts the (honestly
    measured) points at the shifted voltage: the command is corrected
    before it is sent.
    """

    def test_points_land_on_requested_grid(self):
        dac_gain, dac_offset = 1.04, 2.0
        client = _DacErrorScanClient(dac_gain, dac_offset)
        settings = _make_scan_settings(
            ua=ScanRange(100, 200, 100),       # grid: 100, 200
            ug1=ScanRange(-2.0, -2.0, 0),
            calibration=_make_cal(
                channel="ua",
                set_gain=1.0 / dac_gain, set_offset=-dac_offset / dac_gain,
            ),
        )
        points = run_scan(client, settings)
        assert len(points) == 2
        # Without feedforward: 100 → phys 106, 200 → phys 210 (red).
        assert points[0]["ua"] == pytest.approx(100.0, abs=1.5)
        assert points[1]["ua"] == pytest.approx(200.0, abs=1.5)

    def test_points_land_on_grid_with_dac_and_adc_errors(self):
        """Composed DAC + ADC errors inside a full scan:
        feedforward corrects the DAC, READ corrects the ADC, the saved
        points land on the requested grid in physical volts."""
        dac_gain, dac_offset = 1.04, 2.0
        read_gain, read_offset = 1.02, -1.0
        client = _DacErrorScanClient(dac_gain, dac_offset,
                                     read_gain, read_offset)
        settings = _make_scan_settings(
            ua=ScanRange(100, 200, 100),
            ug1=ScanRange(-2.0, -2.0, 0),
            calibration=_make_cal(
                channel="ua",
                set_gain=1.0 / dac_gain, set_offset=-dac_offset / dac_gain,
                read_gain=read_gain, read_offset=read_offset,
            ),
        )
        points = run_scan(client, settings)
        assert len(points) == 2
        assert points[0]["ua"] == pytest.approx(100.0, abs=1.5)
        assert points[1]["ua"] == pytest.approx(200.0, abs=1.5)

    @patch("time.sleep")
    def test_prev_init_via_apply_read(self, _sleep):
        """The runner initializes prev_* from calibrated
        reads. Observable via the first Ua settle time: prev must be the
        physical value, not the raw decoded reading.

        Device at physical 0 V with READ offset 50 reads raw −50; a raw
        prev would inflate the settle delta from 100 V to 150 V.
        """
        client = _DacErrorScanClient(1.0, 0.0, read_gain=1.0,
                                     read_offset=50.0)
        settings = _make_scan_settings(
            ua=ScanRange(100, 100, 0),
            ug1=ScanRange(-2.0, -2.0, 0),
            ua_settle_per_volt_s=0.01, ua_settle_base_s=0.1,
            calibration=_make_cal(channel="ua", read_offset=50.0),
        )
        run_scan(client, settings)
        settle_times = [c.args[0] for c in _sleep.call_args_list
                        if c.args and c.args[0] > 0.05]
        # |cmd 100 − prev_cmd 0| * 0.01 + 0.1 = 1.1 (raw prev → 1.6)
        assert settle_times[0] == pytest.approx(1.1, abs=0.0005)

    def test_triode_ug2_zeroing_stays_raw(self):
        """Pin: triode-mode Ug2=0 must remain a raw literal command.

        apply_set(0) = offset could command a non-zero screen voltage —
        zeroing paths bypass the SET calibration by design.
        """
        client = _DacErrorScanClient(dac_gain=1.0, dac_offset=0.0)
        settings = _make_scan_settings(
            ua=ScanRange(100, 100, 0),
            ug1=ScanRange(-2.0, -2.0, 0),
            calibration=_make_cal(channel="ug2", set_gain=1.1, set_offset=5.0),
        )
        run_scan(client, settings)
        assert ("Ug2", 0) in client.set_calls
