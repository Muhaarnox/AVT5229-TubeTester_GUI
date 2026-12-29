"""Tests for _set_param_calibrated — the calibration adapter around
_set_param_with_settle.

Contract:
- caller domain is physical; adapter converts once (feedforward):
    cmd      = cal.apply_set(channel, target_phys)
    expected = cal.read_inverse(channel, target_phys)
    return     cal.apply_read(channel, actual_dev)
- the pipe (_set_param_with_settle) stays raw; protection setpoint
  check is unaffected by calibration;
- an output is switched off by a plain zero, and nothing is read past zero;
- cal=None and default CalibrationData() are exact no-ops.
"""

from typing import Callable, List, Optional, Tuple
from unittest.mock import patch

import pytest

from tests.scan_test_helpers import (
    _make_mock_client, _get_param_default, _make_cal, CalibrationData,
    ProtectionError,
)
from lm19.scan import _set_param_calibrated
from lm19.protocol import PARAM_ERRORS, encode_ug1, decode_ug1
from lm19.scan.events import COUNT_OFF_SETPOINT
from tests._fake_device import IaRangeByValue


# ── hardware simulator ────────────────────────────────────────────────

class _FakeDevice(IaRangeByValue):
    """One-channel device: DAC + ADC linear error model.

    DAC: physical = dac_gain * decoded_cmd + dac_offset
    ADC: decoded reading r such that apply_read(r) == physical, i.e.
         r = (physical - read_offset) / read_gain
    """

    def __init__(self, dac_gain: float = 1.0, dac_offset: float = 0.0,
                 read_gain: float = 1.0, read_offset: float = 0.0,
                 decode_cmd: Optional[Callable] = None,
                 encode_reading: Optional[Callable] = None):
        self.dac_gain = dac_gain
        self.dac_offset = dac_offset
        self.read_gain = read_gain
        self.read_offset = read_offset
        self.decode_cmd = decode_cmd or (lambda raw: float(raw))
        self.encode_reading = encode_reading or (lambda v: v)
        self.set_calls = []
        self.setpoint_zeroed = False

    def set_param(self, name, raw):
        self.set_calls.append((name, raw))

    def get_param(self, name, real=False):
        if name == PARAM_ERRORS:
            return 0
        if not real:
            # Setpoint readback (protection check path)
            if self.setpoint_zeroed or not self.set_calls:
                return 0
            return self.set_calls[-1][1]
        decoded_cmd = self.decode_cmd(self.set_calls[-1][1])
        phys = self.dac_gain * decoded_cmd + self.dac_offset
        reading = (phys - self.read_offset) / self.read_gain
        return self.encode_reading(reading)

    def is_open(self):
        return True


def _call(client, cal, target: float, prev: float = 0.0, *,
          name: str = "Ua",
          tolerance: float = 1.0, max_retries: int = 2,
          encode_fn=None, decode_fn=None, **more) -> float:
    return _set_param_calibrated(
        client, name, target, prev, cal,
        settle_per_volt_s=0.0, settle_base_s=0.0,
        tolerance=tolerance, max_retries=max_retries,
        encode_fn=encode_fn, decode_fn=decode_fn, **more,
    )


# ── tests ─────────────────────────────────────────────────────────────

@pytest.mark.usefixtures("no_waiting")
class TestNoOpBehaviour:
    """Default / None calibration must be bit-identical to the raw pipe."""

    def test_default_cal_sends_raw_target(self):
        client = _make_mock_client(_get_param_default(200))
        actual = _call(client, CalibrationData(), 200.0)
        assert actual == pytest.approx(200.0)
        client.set_param.assert_called_once_with("Ua", 200)

    def test_none_cal_identity(self):
        client = _make_mock_client(_get_param_default(200))
        actual = _call(client, None, 200.0)
        assert actual == pytest.approx(200.0)
        client.set_param.assert_called_once_with("Ua", 200)


@pytest.mark.usefixtures("no_waiting")
class TestFeedforward:
    def test_dac_error_compensated_first_shot(self):
        """SET cal pre-corrects the command: physical == target, one shot."""
        dac_gain, dac_offset = 1.04, 2.0
        device = _FakeDevice(dac_gain=dac_gain, dac_offset=dac_offset)
        cal = _make_cal(set_gain=1.0 / dac_gain, set_offset=-dac_offset / dac_gain)
        actual = _call(device, cal, 200.0)
        assert actual == pytest.approx(200.0, abs=0.5)
        assert len(device.set_calls) == 1
        # Command was pre-corrected, not the raw target
        assert device.set_calls[0][1] != 200

    def test_verify_against_expected_not_cmd(self):
        """READ != SET: verify must use read_inverse(target), not cmd.

        DAC +4%/+2V, ADC: phys = 1.02*r - 1. Device reading for
        phys=200 is r=(200+1)/1.02=197.06 while cmd=190.4 — comparing
        the reading against cmd would always retry and fail.
        """
        dac_gain, dac_offset = 1.04, 2.0
        read_gain, read_offset = 1.02, -1.0
        device = _FakeDevice(dac_gain=dac_gain, dac_offset=dac_offset,
                             read_gain=read_gain, read_offset=read_offset)
        cal = _make_cal(set_gain=1.0 / dac_gain, set_offset=-dac_offset / dac_gain,
                        read_gain=read_gain, read_offset=read_offset)
        actual = _call(device, cal, 200.0)
        # Single shot (no spurious retry) and physical result
        assert len(device.set_calls) == 1
        assert actual == pytest.approx(200.0, abs=0.5)

    def test_returns_physical_actual_on_residual(self):
        """Uncompensated residual is reported honestly in physical units."""
        # DAC has +3V offset the calibration does not know about
        device = _FakeDevice(dac_offset=3.0,
                             read_gain=1.02, read_offset=-1.0)
        cal = _make_cal(read_gain=1.02, read_offset=-1.0)
        actual = _call(device, cal, 200.0, max_retries=1, tolerance=1.0)
        assert actual == pytest.approx(203.0, abs=5e-7)

    def test_retry_resends_same_corrected_raw(self):
        """Feedforward is computed once; retry re-sends the same command."""
        client = _make_mock_client()
        # expected = read_inverse(200) = (200-0.5)/1.0 = 199.5
        # first read off, second read on target
        readings = iter((150.0, 199.5))
        client.get_param.side_effect = lambda name, real=False: (
            0 if name == "Er" else next(readings) if real
            else client.set_param.call_args.args[1])
        cal = _make_cal(set_gain=0.99, read_offset=0.5)
        _call(client, cal, 200.0)
        raws = [c.args[1] for c in client.set_param.call_args_list]
        assert len(raws) == 2
        assert raws[0] == raws[1]
        assert raws[0] == 198  # int(round(200*0.99))

    @patch("time.sleep")
    def test_prev_phys_converted_for_settle(self, mock_sleep):
        """Settle time uses command-domain delta of pre-corrected values."""
        client = _make_mock_client()
        client.get_param.return_value = 250.0
        cal = _make_cal(set_gain=0.5)
        _set_param_calibrated(
            client, "Ua", 250.0, 50.0, cal,
            settle_per_volt_s=0.01, settle_base_s=0.1,
            tolerance=500.0, max_retries=1,
        )
        # cmd=125, prev_cmd=25 → settle = 100*0.01 + 0.1 = 1.1
        settle_time = mock_sleep.call_args_list[0].args[0]
        assert settle_time == pytest.approx(1.1, abs=0.0005)


@pytest.mark.usefixtures("no_waiting")
class TestProtectionUnaffected:
    def test_zeroed_setpoint_detected_with_offset_cal(self):
        """READ offset must not mask the 'firmware zeroed setpoint' detect.

        This is the bug of the rejected closure design: apply_read inside
        decode_fn shifts the zero (apply_read(0)=offset > tolerance) and
        the ProtectionError is silently skipped.
        """
        device = _FakeDevice(dac_gain=0.0, dac_offset=0.0,
                             read_gain=1.0, read_offset=0.5)
        device.setpoint_zeroed = True
        cal = _make_cal(read_offset=0.5)
        with pytest.raises(ProtectionError):
            _call(device, cal, 200.0, tolerance=0.3)


class _DidNotCome(Exception):
    """What a run that is of no use without its output raises."""


@pytest.mark.usefixtures("no_waiting")
class TestAnOutputThatIsSwitchedOff:
    """The line of a calibration is drawn through the voltages it was made at.
    At zero it says of an output what is not so: that it stands at 1.7 V, or
    that it ought to read 3 V."""

    @staticmethod
    def _tester(**errors: float) -> _FakeDevice:
        """... which has no sign to answer with."""
        return _FakeDevice(encode_reading=lambda volts: max(volts, 0.0), **errors)

    @pytest.mark.parametrize("name, channel", [("Ua", "ua"), ("Ug2", "ug2")])
    @pytest.mark.parametrize("offset", [-3.0, 0.0, 3.0])
    def test_is_told_a_plain_zero(self, name: str, channel: str, offset: float) -> None:
        tester = self._tester()
        _call(tester, _make_cal(channel=channel, set_offset=offset), 0.0, name=name, refuse=_DidNotCome)
        assert tester.set_calls == [(name, 0)]

    @pytest.mark.parametrize("name, channel", [("Ua", "ua"), ("Ug2", "ug2")])
    @pytest.mark.parametrize("offset", [-3.0, 1.7, 3.0])
    @pytest.mark.parametrize("reads_by_the_line", [True, False])
    def test_has_gone_down_whatever_the_line_says(
            self, name: str, channel: str, offset: float, reads_by_the_line: bool) -> None:
        tester = self._tester(read_offset=offset if reads_by_the_line else 0.0)
        _call(tester, _make_cal(channel=channel, read_offset=offset), 0.0, name=name, refuse=_DidNotCome)
        assert len(tester.set_calls) == 1           # (at the first time of asking)

    def test_one_that_does_not_go_down_is_told(self) -> None:
        with pytest.raises(_DidNotCome):
            _call(self._tester(dac_offset=20.0), _make_cal(read_offset=1.7), 0.0, refuse=_DidNotCome)

    def test_a_voltage_of_a_few_volts_is_held_to_the_line(self) -> None:
        """... down to where the tester can read."""
        cal = _make_cal(read_offset=1.7)
        _call(self._tester(read_offset=1.7), cal, 1.0, refuse=_DidNotCome)
        with pytest.raises(_DidNotCome):
            _call(self._tester(read_offset=1.7, dac_gain=0.0), cal, 10.0, refuse=_DidNotCome)

    def test_a_grid_at_zero_is_not_an_output_that_is_off(self) -> None:
        """It is the tube wide open: its correction applies, and it is held to
        its tolerance on both sides."""
        cal = _make_cal(channel="ug1", set_offset=-0.2)
        told = dict(name="Ug1", tolerance=0.1, encode_fn=encode_ug1, decode_fn=decode_ug1, refuse=_DidNotCome)
        wire = dict(decode_cmd=decode_ug1, encode_reading=lambda volts: encode_ug1(min(volts, 0.0)))
        tester = _FakeDevice(dac_offset=0.2, **wire)
        _call(tester, cal, 0.0, **told)
        assert tester.set_calls == [("Ug1", 20)]
        with pytest.raises(_DidNotCome):
            _call(_FakeDevice(dac_offset=-0.5, **wire), cal, 0.0, **told)


@pytest.mark.usefixtures("no_waiting")
class TestARunThatIsOfNoUseWithoutTheOutput:

    CAL = dict(read_gain=1.02, read_offset=-1.0)

    def _refused(self, *, stop: Optional[Callable[[], bool]] = None, stats: Optional[dict] = None,
                 cal: bool = True) -> List[Tuple[float, float]]:
        """What the error was made of. Asked for 200 V the output is told 196,
        and stands 30 V above that."""
        heard: List[Tuple[float, float]] = []

        def refuse(target: float, reads: float) -> Exception:
            heard.append((target, reads))
            return _DidNotCome()
        try:
            _call(_FakeDevice(dac_offset=30.0, **self.CAL), _make_cal(set_gain=0.98, **self.CAL) if cal else None, 200.0,
                  refuse=refuse, stop=stop, stats=stats)
        except _DidNotCome:
            assert len(heard) == 1
        return heard

    def test_is_told_in_the_volts_it_asked_for(self) -> None:
        assert self._refused() == [(200.0, pytest.approx(226.0, abs=1e-6))]

    def test_and_without_a_calibration(self) -> None:
        assert self._refused(cal=False) == [(200.0, pytest.approx(231.0 / 1.02))]

    def test_it_is_counted_all_the_same(self) -> None:
        stats: dict = {}
        self._refused(stats=stats)
        assert stats == {COUNT_OFF_SETPOINT: 1}

    def test_a_stop_is_no_refusal(self) -> None:
        assert self._refused(stop=lambda: True) == []


@pytest.mark.usefixtures("no_waiting")
class TestUg1Domain:
    def test_ug1_sign_through_adapter(self):
        """Negative physical target → negative cmd → abs-encoded raw."""
        dac_gain = 0.98
        device = _FakeDevice(
            dac_gain=dac_gain,
            decode_cmd=decode_ug1,
            encode_reading=lambda v: int(round(abs(v) * 100)),
        )
        cal = _make_cal(channel="ug1", set_gain=1.0 / dac_gain)
        actual = _call(device, cal, -6.0, prev=-2.0,
                       name="Ug1", tolerance=0.1,
                       encode_fn=encode_ug1, decode_fn=decode_ug1)
        # cmd = -6/0.98 = -6.122 → encode_ug1 → 612
        assert device.set_calls[0][1] == 612
        assert actual == pytest.approx(-6.0, abs=0.05)
