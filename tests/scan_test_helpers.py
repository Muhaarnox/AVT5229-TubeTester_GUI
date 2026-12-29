"""Shared helpers for scan test modules."""

from typing import Callable, Tuple
from unittest.mock import MagicMock

from lm19.scan import (
    _set_param_with_settle,
    _read_measurement_point,
    _robust_average,
    _build_refine_ua,
    _build_down_sweep_ua,
    _closest_grid_idx,
    _refine_curve_inline,
    ProtectionError,
    _check_heater,
    HeaterNotHeldError,
    _wait_for_err_clear,
    _restore_heater_and_wait,
    ScanSettings,
    ScanRange,
    run_scan,
)
from lm19.protocol import encode_ih, encode_ug1, encode_uh, decode_ug1
from lm19.calibration import CalibrationData, IA_HW_SCALE
from tests._fake_device import wire_get_ia_real, wire_get_snapshot

# What a tester reads of the heater of a 6.3 V, 0.3 A tube, in wire units:
# the runs of these files ask for 6.3 V, and a fake that reads anything else
# has another tube in it than the one it was told to heat.
_HEATER = {"Uh": encode_uh(6.3), "Ih": encode_ih(0.3)}


def _make_mock_client(get_param_side_effect=None):
    client = MagicMock()
    client.set_param = MagicMock()
    if get_param_side_effect is not None:
        client.get_param = MagicMock(side_effect=get_param_side_effect)
    else:
        client.get_param = MagicMock(return_value=0)
    # get_ia_real and get_snapshot follow whatever get_param is scripted to —
    # including a side_effect a test assigns to client.get_param later.
    return wire_get_snapshot(wire_get_ia_real(client))


def _get_param_default(default=100):
    """get_param side_effect: no error stands (0 for Er), the heater is at
    its level, `default` for all others.

    Use instead of ``return_value=100`` in tests that call run_scan,
    because raw 100 (0x64) has OVERIG bit set and triggers hw-error path.
    """
    def fn(name, real=False):
        if name == "Er":
            return 0
        return _HEATER.get(name, default)
    return fn


def _otherwise(client, name, default=100):
    """What a tester answers where a script has nothing of its own: no error
    stands, the heater is at its level, the grid is where it was last told to
    be, *default* for the rest. A grid that reads -1 V whatever it is told is
    one that does not lock, and a scan ends over it."""
    if name == "Er":
        return 0
    if name == "Ug1":
        return next((call.args[1] for call in reversed(client.set_param.call_args_list)
                     if call.args[0] == "Ug1"), default)
    return _HEATER.get(name, default)


def _tester_with(currents: Callable[[float, float, float], Tuple[float, float]]) -> MagicMock:
    """A tester with a tube of a law of its own in it: *currents* gives the
    anode and the screen current, mA, at the anode, the grid and the screen
    voltage. The supplies stand at once where they were last told to, the
    heater is at its level, no error stands."""
    client = _make_mock_client()
    holds = {"Ua": 0, "Ug1": 0, "Ug2": 0, **_HEATER}

    def get_param(name, real=False):
        if name in ("Ia", "Ig2"):
            ia, ig2 = currents(holds["Ua"], decode_ug1(holds["Ug1"]), holds["Ug2"])
            return round(ia / IA_HW_SCALE) if name == "Ia" else round(ig2 * 100.0)
        return holds.get(name, 0)

    client.set_param.side_effect = lambda name, value: (
        None if name in _HEATER else holds.update({name: value}))
    client.get_param.side_effect = get_param
    return client


def _told(client: MagicMock, name: str) -> list:
    """Every value the tester was told for one output, in order."""
    return [call.args[1] for call in client.set_param.call_args_list if call.args[0] == name]


def _make_cal(channel="ua", set_gain=1.0, set_offset=0.0,
              read_gain=1.0, read_offset=0.0):
    """CalibrationData with non-default SET/READ coefficients on one channel.

    For the tests of the correction sent ahead of a setpoint and of the
    reading it is verified by.
    """
    cal = CalibrationData()
    if (set_gain, set_offset) != (1.0, 0.0):
        cal.set_channel(channel, "set", set_gain, set_offset)
    if (read_gain, read_offset) != (1.0, 0.0):
        cal.set_channel(channel, "read", read_gain, read_offset)
    return cal


def _make_scan_settings(**kwargs):
    """Create ScanSettings with sensible defaults, overridden by kwargs."""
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
