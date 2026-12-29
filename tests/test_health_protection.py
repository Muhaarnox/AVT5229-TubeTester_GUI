"""Tests for OP-approach Ug1 ramp + Pa/Pg2 safety protection.

Covers the soft-start path added to ``_setup_op``:
* Healthy tube: ramp reaches OP without tripping.
* Pa over-dissipation: ``HealthProtectionError(kind="pa")`` raised mid-ramp.
* Pg2 over-dissipation: ditto for ``kind="pg2"``.
* Triode (Ug2=0): the ramp goes to its end whatever the screen channel
  reads, and tells no figures of a screen.
* Triode-connected pentode: both checks active.
* ``pa_max=None`` / ``pig2_max=None``: corresponding check skipped.
* safety_pct threshold respected.
* ``stop`` callback aborts the ramp without HealthProtectionError.
* On trip, Ug1 is restored to the safe-lock value.
"""

from __future__ import annotations

from typing import Callable, Optional

import pytest
from serial import SerialException

from lm19.calibration import CalibrationData, IA_HW_SCALE
from lm19.config import LampConfig, LampRange
from lm19.health_tester import _look_under_the_lock, _ramp_ug1_to_op
from lm19.protocol import (
    PARAM_UA, PARAM_UG2, decode_ih, decode_ug1, decode_uh, encode_ih, encode_ug1, encode_uh,
)
from lm19.scan.exceptions import (
    HealthProtectionError,
    PROTECTION_OF_THE_ANODE,
    PROTECTION_OF_THE_SCREEN,
)
from tests._fake_device import IaRangeByValue
from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
)
from lm19.health_events import HEALTH_EVENT_OP_RAMP
from tests._health_rig import a_run, health_config

pytestmark = pytest.mark.usefixtures("no_waiting")


# ── module local constants ──
_SAFE_LOCK_V = -24.0  # matches default cfg.ug1_after_stop


class _FakeClient(IaRangeByValue):
    """Minimal LM19Serial mock.

    ``ia_model(ua, ug1, ug2) -> ia_mA`` and ``ig2_model(ua, ug1, ug2) -> ig2_mA``
    let each test drive the protection logic with bespoke physics.
    """

    def __init__(self,
                 ia_model: Callable[[float, float, float], float],
                 ig2_model: Optional[Callable[[float, float, float], float]] = None):
        self.state = {
            "Ua": 0, "Ug1": 0, "Ug2": 0,
            "Uh": encode_uh(6.3), "Ih": encode_ih(0.76),
            "An": 1,
        }
        self._ia_model = ia_model
        self._ig2_model = ig2_model or (lambda ua, ug1, ug2: 0.0)

    def set_param(self, name, value):
        self.state[name] = int(value)

    def get_param(self, name, real=False):
        if name in self.state:
            return self.state[name]
        if name == "Ia":
            ua = float(self.state["Ua"])
            ug1 = decode_ug1(int(self.state["Ug1"]))
            ug2 = float(self.state["Ug2"])
            ia_ma = max(0.0, self._ia_model(ua, ug1, ug2))
            return int(round(ia_ma / IA_HW_SCALE))
        if name == "Ig2":
            ua = float(self.state["Ua"])
            ug1 = decode_ug1(int(self.state["Ug1"]))
            ug2 = float(self.state["Ug2"])
            ig2_ma = max(0.0, self._ig2_model(ua, ug1, ug2))
            return int(round(ig2_ma * 100.0))
        return 0

    def is_open(self):
        return True


class _RecordingClient(_FakeClient):
    """What is sent to the tester, in order."""

    def __init__(self, *models):
        super().__init__(*models)
        self.sent = []

    def set_param(self, name, value):
        self.sent.append((name, int(value)))
        super().set_param(name, value)


class _LockLostClient(_FakeClient):
    """A cable that fails the command to lock the grid again."""

    def set_param(self, name, value):
        if name == "Ug1" and int(value) == encode_ug1(_SAFE_LOCK_V):
            raise SerialException("the cable was pulled")
        super().set_param(name, value)


def _lamp(*, topology=TOPOLOGY_PENTODE, pa_max=12.0, pig2_max=2.0):
    """Build an EL84-ish LampConfig with overridable limits."""
    return LampConfig(
        tube_type="EL84",
        socket="B",
        anodes=1,
        warmup_s=120,
        topology=topology,
        uh=6.3,
        ih=0.76,
        ug1=-7.3,
        ua=250.0,
        ia=48.0,
        ug2=250.0 if topology != TOPOLOGY_TRIODE else 0.0,
        ig2=5.5 if topology != TOPOLOGY_TRIODE else 0.0,
        s=11.0,
        r=40.0,
        k=19.0,
        ranges={
            "ua": LampRange(0, 250, 10),
            "ug1": LampRange(-20, 0, 1),
            "ug2": LampRange(0, 250, 10),
        },
        limits={},
        pa_max=pa_max,
        pig2_max=pig2_max,
    )


def _set_hardware_at_op(client: _FakeClient, ua: float, ug2: float, ug1: float) -> None:
    """Place fake-client hardware state at the ramp entry point."""
    from lm19.protocol import encode_ug1
    client.state["Ua"] = int(round(ua))
    client.state["Ug2"] = int(round(ug2))
    client.state["Ug1"] = encode_ug1(ug1)


def _ramp(client, cfg, lamp, *, target_ug1, ug2_mode=TOPOLOGY_PENTODE,
          progress=None, stop=None, calibration=None):
    """Invoke _ramp_ug1_to_op with sensible defaults for tests."""
    _set_hardware_at_op(client, ua=lamp.ua, ug2=lamp.ug2, ug1=_SAFE_LOCK_V)
    # (its outputs stand where _setup_op has left them)
    run = a_run(client, lamp, ua=250.0, ug1=_SAFE_LOCK_V, ug2=250.0, cfg=cfg,
                calibration=calibration, ug2_mode=ug2_mode, progress=progress, stop=stop)
    return _ramp_ug1_to_op(run, target_ug1)


def _protection(point, lamp, cfg=None, mode=TOPOLOGY_PENTODE):
    """The protection a ramp step at *point* trips: its kind, or None."""
    try:
        a_run(None, lamp, cfg=cfg, ug2_mode=mode).end_over_a_power(
            point, step_idx=1, total_steps=2, start_ug1=_SAFE_LOCK_V, target_ug1=point["ug1"])
    except HealthProtectionError as error:
        return error.payload.kind
    return None


class TestCheckPaPg2AtStep:
    """Direct unit tests for the protection predicate."""

    def test_pa_within_limit_passes(self):
        pt = {"ua": 250.0, "ug1": -7.0, "ug2": 250.0,
              "ia": 50.0, "ig2": 5.0}  # Pa = 12.5 W, limit 16.2 W
        assert _protection(pt, _lamp()) is None

    def test_pa_exceeds_limit_raises(self):
        cfg = health_config()
        lamp = _lamp(pa_max=12.0)
        pt = {"ua": 250.0, "ug1": -5.0, "ug2": 250.0,
              "ia": 70.0, "ig2": 5.0}  # Pa = 17.5 W > 16.2 W
        with pytest.raises(HealthProtectionError) as excinfo:
            a_run(None, lamp, cfg=cfg).end_over_a_power(
                pt, step_idx=10, total_steps=17, start_ug1=_SAFE_LOCK_V, target_ug1=-5.0)
        payload = excinfo.value.payload
        assert payload.kind == PROTECTION_OF_THE_ANODE
        assert payload.measured_w == pytest.approx(17.5, rel=1e-3)
        assert payload.limit_w == pytest.approx(12.0 * cfg.health_pa_safety_pct / 100.0)
        assert payload.datasheet_max_w == 12.0
        assert payload.safety_pct == cfg.health_pa_safety_pct
        assert payload.step_idx == 10
        assert payload.total_steps == 17
        assert payload.tube_type == "EL84"
        assert payload.lamp_id == "L1"
        assert payload.ug2_mode == TOPOLOGY_PENTODE

    def test_pa_exact_120pct_threshold(self):
        """Trip at >120% × Pa_max=12 (i.e. > 14.4 W); 14.4 itself passes."""
        cfg = health_config(health_pa_safety_pct=120.0)
        lamp = _lamp(pa_max=12.0)
        # exactly 14.4 W → does NOT trip (limit is strict ">", not ">=")
        pt_at_limit = {"ua": 240.0, "ug1": -7.0, "ug2": 250.0,
                       "ia": 60.0, "ig2": 5.0}
        run = a_run(None, lamp, cfg=cfg)
        run.end_over_a_power(pt_at_limit, step_idx=1, total_steps=2, start_ug1=_SAFE_LOCK_V, target_ug1=-5.0)
        pt_over = {"ua": 250.0, "ug1": -7.0, "ug2": 250.0,
                   "ia": 58.0, "ig2": 5.0}  # 14.5 W > 14.4 W
        with pytest.raises(HealthProtectionError):
            run.end_over_a_power(pt_over, step_idx=1, total_steps=2, start_ug1=_SAFE_LOCK_V, target_ug1=-5.0)

    def test_pg2_exceeds_limit_raises(self):
        cfg = health_config()
        lamp = _lamp(pig2_max=2.0)
        # Pg2 limit = 2.0 × 1.2 = 2.4 W. Ug2=250, Ig2=12 → 3.0 W.
        pt = {"ua": 250.0, "ug1": -5.0, "ug2": 250.0,
              "ia": 40.0, "ig2": 12.0}  # Pa = 10 W (under), Pg2 = 3 W (over)
        with pytest.raises(HealthProtectionError) as excinfo:
            a_run(None, lamp, cfg=cfg).end_over_a_power(
                pt, step_idx=5, total_steps=17, start_ug1=_SAFE_LOCK_V, target_ug1=-5.0)
        assert excinfo.value.payload.kind == PROTECTION_OF_THE_SCREEN

    def test_pa_max_none_skips_pa_check(self):
        """Limits the card does not give are not watched."""
        pt = {"ua": 250.0, "ug1": -5.0, "ug2": 250.0,
              "ia": 200.0, "ig2": 100.0}  # huge Pa & Pg2
        assert _protection(pt, _lamp(pa_max=None, pig2_max=None)) is None

    def test_an_unknown_anode_limit_leaves_the_screen_watched(self):
        pt = {"ua": 250.0, "ug1": -5.0, "ug2": 250.0,
              "ia": 200.0, "ig2": 12.0}  # Pa 50 W, Pg2 3 W > 2.4 W
        assert _protection(pt, _lamp(pa_max=None, pig2_max=2.0)) == PROTECTION_OF_THE_SCREEN

    def test_an_unknown_screen_limit_leaves_the_anode_watched(self):
        pt = {"ua": 250.0, "ug1": -5.0, "ug2": 250.0,
              "ia": 70.0, "ig2": 100.0}  # Pa 17.5 W > 16.2 W, Pg2 25 W
        assert _protection(pt, _lamp(pa_max=12.0, pig2_max=None)) == PROTECTION_OF_THE_ANODE

    def test_pg2_exact_120pct_threshold(self):
        """Trip at > 120 % x Pg2_max = 2 (i.e. > 2.4 W); 2.4 itself passes."""
        lamp = _lamp(pa_max=12.0, pig2_max=2.0)
        at_limit = {"ua": 250.0, "ug1": -5.0, "ug2": 250.0,
                    "ia": 40.0, "ig2": 9.6}   # 2.4 W, Pa 10 W
        assert _protection(at_limit, lamp) is None
        over = dict(at_limit, ig2=9.7)        # 2.425 W
        assert _protection(over, lamp) == PROTECTION_OF_THE_SCREEN


class TestRampUg1ToOp:
    """End-to-end ramp behaviour with mock client."""

    def test_healthy_pentode_ramp_succeeds(self):
        """Linear model: 50 mA at OP → Pa 12.5 W, far under the limit."""
        cfg = health_config()
        lamp = _lamp(pa_max=20.0, pig2_max=3.0)  # generous limits
        events: list = []

        def ia(ua, ug1, ug2):
            # Closed at -24 V, ~50 mA at -7 V → 50 / (24-7) = 2.94 mA / V open
            return max(0.0, (ug1 - (-24.0)) * 2.94)

        def ig2(ua, ug1, ug2):
            return ia(ua, ug1, ug2) * 0.1

        client = _FakeClient(ia, ig2)
        _ramp(client, cfg, lamp,
              target_ug1=-7.0, ug2_mode=TOPOLOGY_PENTODE,
              progress=events.append)

        ramp_events = [e for e in events if e.get("event") == HEALTH_EVENT_OP_RAMP]
        assert len(ramp_events) == 17  # 24-7 / step=1 → 17 steps
        # Final step lands exactly on target
        assert ramp_events[-1]["ug1"] == pytest.approx(-7.0, abs=0.05)
        # Ia and Pa monotone non-decreasing (closing → opening)
        ia_seq = [e["ia_ma"] for e in ramp_events]
        assert ia_seq[0] < ia_seq[-1]
        assert ramp_events[-1]["pa_w"] > ramp_events[0]["pa_w"]

    def test_ramp_aborts_on_pa_exceed_mid_sweep(self):
        """High-emission tube: ramp trips before reaching nominal Ug1."""
        cfg = health_config()
        lamp = _lamp(pa_max=12.0)
        # Its limit, 16.2 W, is reached at -17.4 V, early in the ramp: the
        # current grows by 9.8 mA/V from cutoff at -24 V.

        def ia(ua, ug1, ug2):
            return max(0.0, (ug1 - (-24.0)) * 9.8)

        client = _FakeClient(ia, lambda ua, ug1, ug2: 0.0)
        with pytest.raises(HealthProtectionError) as excinfo:
            _ramp(client, cfg, lamp,
                  target_ug1=-5.0, ug2_mode=TOPOLOGY_PENTODE)
        p = excinfo.value.payload
        assert p.kind == PROTECTION_OF_THE_ANODE
        # Tripped before reaching target (still negative-side of OP).
        assert p.ug1 < -5.0
        assert p.step_idx < p.total_steps

    def test_ramp_aborts_on_pg2_exceed(self):
        """Screen-current trip independent of Pa."""
        cfg = health_config()
        lamp = _lamp(pa_max=50.0, pig2_max=1.0)  # very lax Pa, tight Pg2 (1.2 W)

        def ia(ua, ug1, ug2):
            return max(0.0, (ug1 - (-24.0)) * 1.0)  # tiny Ia → Pa always safe

        def ig2(ua, ug1, ug2):
            # Pg2_limit = 1.0 × 1.2 = 1.2 W. Ug2=250 → trip at Ig2 > 4.8 mA.
            return max(0.0, (ug1 - (-24.0)) * 0.5)

        client = _FakeClient(ia, ig2)
        with pytest.raises(HealthProtectionError) as excinfo:
            _ramp(client, cfg, lamp,
                  target_ug1=-5.0, ug2_mode=TOPOLOGY_PENTODE)
        assert excinfo.value.payload.kind == PROTECTION_OF_THE_SCREEN

    @pytest.mark.parametrize("current", ["ia", "ig2"])
    @pytest.mark.parametrize("wild, trips", [(1, False), (2, True)])
    def test_one_wild_reading_ends_no_test(self, monkeypatch, wild, trips, current):
        """... of a contact, of the converter: "23.3 W" of a tube that stood at
        7.8. Twice on end is no mistake. (Its screen takes 1.4 W of the 2.)"""
        client = _FakeClient(lambda ua, ug1, ug2: max(0.0, 2.0 * (ug1 + 22.8)),
                             lambda ua, ug1, ug2: 0.18 * max(0.0, 2.0 * (ug1 + 22.8)))
        run, left = self._reads_wildly(client, wild, monkeypatch, from_ug1=-8.0, current=current)
        if trips:
            with pytest.raises(HealthProtectionError):
                _ramp_ug1_to_op(run, -7.3)
        else:
            assert _ramp_ug1_to_op(run, -7.3)["ia"] == pytest.approx(31.0, abs=0.5)
        assert left == [0]

    @pytest.mark.parametrize("wild, trips", [(1, False), (2, True)])
    def test_nor_does_one_under_the_lock(self, monkeypatch, wild, trips):
        client = _RecordingClient(lambda ua, ug1, ug2: 30.0)
        run, left = self._reads_wildly(client, wild, monkeypatch, from_ug1=_SAFE_LOCK_V)
        if trips:
            with pytest.raises(HealthProtectionError):
                _look_under_the_lock(run, -7.3)
        else:
            _look_under_the_lock(run, -7.3)
        assert left == [0] and dict(client.sent) == ({PARAM_UG2: 0, PARAM_UA: 0} if trips else {})

    @staticmethod
    def _reads_wildly(client, wild, monkeypatch, *, from_ug1, current="ia"):
        """A test at the lock whose first *wild* readings from a bias on are
        three times what the tube draws."""
        _set_hardware_at_op(client, ua=250.0, ug2=250.0, ug1=_SAFE_LOCK_V)
        run = a_run(client, _lamp(), ua=250.0, ug1=_SAFE_LOCK_V, ug2=250.0, cfg=health_config())
        read, left = run.read, [wild]

        def sometimes_wild(samples):
            point = read(samples)
            if left[0] and point["ug1"] >= from_ug1:
                left[0] -= 1
                point[current] *= 3.0
            return point

        monkeypatch.setattr(run, "read", sometimes_wild)
        return run, left

    def test_ramp_for_triode(self):
        """A true triode has no screen: whatever the tester reads on that
        channel, the ramp goes to its end, and no step of it tells a current
        or a power of a screen."""
        cfg = health_config()
        lamp = _lamp(topology=TOPOLOGY_TRIODE, pa_max=5.0, pig2_max=1.0)

        def ia(ua, ug1, ug2):
            return max(0.0, (ug1 - (-24.0)) * 1.0)

        client = _FakeClient(ia, lambda ua, ug1, ug2: 999.0)  # absurd Ig2, must be ignored
        _set_hardware_at_op(client, ua=200.0, ug2=0.0, ug1=_SAFE_LOCK_V)
        events: list = []
        _ramp_ug1_to_op(a_run(client, lamp, ua=200.0, ug1=_SAFE_LOCK_V, cfg=cfg, progress=events.append), -2.0)
        ramp = [e for e in events if e.get("event") == HEALTH_EVENT_OP_RAMP]
        assert [e["ug1"] for e in ramp] == [float(ug1) for ug1 in range(-23, -1)]
        assert {(e["ig2_ma"], e["pg2_w"]) for e in ramp} == {(None, None)}

    def test_ramp_for_triode_connected_pentode(self):
        """A screen on the anode is a screen all the same: the ramp stops
        on its power as in the pentode connection."""
        cfg = health_config()
        lamp = _lamp(pa_max=50.0, pig2_max=1.0)  # lax Pa, Pg2 trips at 1.2 W

        def ia(ua, ug1, ug2):
            return max(0.0, (ug1 - (-24.0)) * 1.0)  # tiny Ia: Pa always safe

        def ig2(ua, ug1, ug2):
            return max(0.0, (ug1 - (-24.0)) * 0.5)

        client = _FakeClient(ia, ig2)
        with pytest.raises(HealthProtectionError) as excinfo:
            _ramp(client, cfg, lamp,
                  target_ug1=-5.0, ug2_mode=TOPOLOGY_TRIODE_CONNECTED)
        assert excinfo.value.payload.kind == PROTECTION_OF_THE_SCREEN
        assert excinfo.value.payload.ug2_mode == TOPOLOGY_TRIODE_CONNECTED

    def test_pa_max_none_allows_full_ramp(self):
        """Without datasheet Pa_max we cannot judge; ramp must proceed, to
        the point itself: 47.5 W here, three times what stops the ramp of the
        same tube with a limit of 12 W."""
        cfg = health_config()
        lamp = _lamp(pa_max=None, pig2_max=None)

        def ia(ua, ug1, ug2):
            return max(0.0, (ug1 - (-24.0)) * 10.0)  # would trip if pa_max set

        client = _FakeClient(ia, lambda *a: 0.0)
        events: list = []
        _ramp(client, cfg, lamp,
              target_ug1=-5.0, ug2_mode=TOPOLOGY_PENTODE,
              progress=events.append)
        ramp = [e for e in events if e.get("event") == HEALTH_EVENT_OP_RAMP]
        assert [e["ug1"] for e in ramp] == [float(ug1) for ug1 in range(-23, -4)]
        assert ramp[-1]["pa_w"] == pytest.approx(47.5)

    def test_ramp_event_carries_calibrated_heater(self):
        """Every op_ramp step must report the measured heater.

        Twin of the uh80_stabilizing pin: a live display fed a heater-less
        event renders "Uh = 0", which reads as a dead heater. Non-unity
        READ gains make a raw decode differ from the calibrated value, so
        this also discriminates an uncalibrated emission.
        """
        cfg = health_config()
        lamp = _lamp(pa_max=20.0, pig2_max=3.0)
        cal = CalibrationData()
        cal.set_channel("uh", "read", 1.04, 0.0)
        cal.set_channel("ih", "read", 0.97, 0.0)

        client = _FakeClient(lambda ua, ug1, ug2: max(0.0, (ug1 + 24.0) * 2.0),
                             lambda ua, ug1, ug2: 0.0)
        events: list = []
        _ramp(client, cfg, lamp, target_ug1=-7.0,
              ug2_mode=TOPOLOGY_PENTODE, progress=events.append,
              calibration=cal)

        ramp = [e for e in events if e.get("event") == HEALTH_EVENT_OP_RAMP]
        assert ramp, "ramp must emit at least one step event"
        # The fake client's heater state is constant, so the expectation is
        # exact: decode of the device reading through the READ calibration.
        expected_uh = cal.apply_read(
            "uh", decode_uh(client.get_param("Uh", real=True)))
        expected_ih = cal.apply_read(
            "ih", decode_ih(client.get_param("Ih", real=True)))
        assert expected_uh != pytest.approx(
            decode_uh(client.get_param("Uh", real=True)), rel=1e-6), \
            "test setup degenerate: calibrated value equals the raw decode"
        for ev in ramp:
            assert ev["uh"] == pytest.approx(expected_uh, rel=1e-6)
            assert ev["ih"] == pytest.approx(expected_ih, rel=1e-6)

    def test_stop_aborts_ramp_without_protection_error(self):
        """Cancel between steps: ramp exits via RuntimeError, not protection."""
        cfg = health_config()
        lamp = _lamp()

        def ia(ua, ug1, ug2):
            return 1.0  # tiny, no trip

        client = _FakeClient(ia, lambda *a: 0.0)
        seen = {"n": 0}

        def stop():
            seen["n"] += 1
            return seen["n"] > 3  # cancel after a few iterations

        with pytest.raises(RuntimeError) as excinfo:
            _ramp(client, cfg, lamp,
                  target_ug1=-7.0, ug2_mode=TOPOLOGY_PENTODE, stop=stop)
        # Must not be the protection variant
        assert not isinstance(excinfo.value, HealthProtectionError)
        assert "stopped" in str(excinfo.value).lower()

    def test_protection_trip_restores_ug1_to_safe_lock(self):
        """After a Pa trip the worker must leave Ug1 at the safe-lock value."""
        cfg = health_config()
        lamp = _lamp(pa_max=12.0)

        def ia(ua, ug1, ug2):
            return max(0.0, (ug1 - (-24.0)) * 9.8)  # trips mid-ramp

        client = _FakeClient(ia, lambda *a: 0.0)
        with pytest.raises(HealthProtectionError):
            _ramp(client, cfg, lamp,
                  target_ug1=-5.0, ug2_mode=TOPOLOGY_PENTODE)
        # After raise, Ug1 must be back at safe-lock (-24 V).
        ug1_after = decode_ug1(client.state["Ug1"])
        assert ug1_after == pytest.approx(_SAFE_LOCK_V, abs=0.1)

    def test_the_trip_says_on_which_way_it_was(self):
        """The dialog tells of it: from the lock to the point of the plan."""
        client = _FakeClient(lambda ua, ug1, ug2: max(0.0, (ug1 - _SAFE_LOCK_V) * 9.8), lambda *a: 0.0)
        with pytest.raises(HealthProtectionError) as caught:
            _ramp(client, health_config(), _lamp(pa_max=12.0), target_ug1=-5.0)
        payload = caught.value.payload
        assert (payload.start_ug1, payload.target_ug1, payload.total_steps) == (_SAFE_LOCK_V, -5.0, 19)
        assert payload.start_ug1 < payload.ug1 < payload.target_ug1

    @pytest.mark.parametrize("lock_lost", [False, True],
                             ids=["locked again", "lock lost"])
    def test_whether_the_grid_was_locked_again_is_told(self, lock_lost):
        """After a trip the grid goes back to its cutoff bias; when that
        command does not get through the tube may still conduct, and the
        dialog of the trip is to say so."""
        def ia(ua, ug1, ug2):
            return max(0.0, (ug1 - _SAFE_LOCK_V) * 9.8)  # trips mid-ramp

        client = (_LockLostClient if lock_lost else _FakeClient)(ia, lambda *a: 0.0)
        with pytest.raises(HealthProtectionError) as caught:
            _ramp(client, health_config(), _lamp(pa_max=12.0),
                  target_ug1=-5.0, ug2_mode=TOPOLOGY_PENTODE)
        assert caught.value.payload.ug1_restore_failed is lock_lost

    def test_after_a_stop_nothing_more_is_sent(self):
        """A stop between two steps of the grid is the last word: neither
        the next step nor a retry of the one under way goes out after it."""
        client = _RecordingClient(lambda ua, ug1, ug2: 1.0, lambda *a: 0.0)
        heard = []

        def stop():
            # the stop comes once three steps of the grid have gone out
            if len(client.sent) >= 3:
                heard.append(len(client.sent))
            return bool(heard)

        with pytest.raises(RuntimeError, match="stopped"):
            _ramp(client, health_config(), _lamp(), target_ug1=-7.0, stop=stop)
        assert heard and len(client.sent) == heard[0]

    def test_safety_pct_relaxed_lets_higher_pa_pass(self):
        """200% safety_pct doubles the trip threshold."""
        cfg = health_config(health_pa_safety_pct=200.0)  # limit = 24 W for pa_max=12
        lamp = _lamp(pa_max=12.0)

        def ia(ua, ug1, ug2):
            return max(0.0, (ug1 - (-24.0)) * 5.0)  # at -7 V: 85 mA, Pa = 21 W

        client = _FakeClient(ia, lambda *a: 0.0)
        # Pa stays under 24 W → ramp completes, at 21 W
        reached = _ramp(client, cfg, lamp,
                        target_ug1=-7.0, ug2_mode=TOPOLOGY_PENTODE)
        assert reached["ug1"] == pytest.approx(-7.0, abs=0.1)
        assert 21.0 < reached["ua"] * reached["ia"] / 1000.0 < 24.0
        # ...where the usual share, 16.2 W, stops the same ramp
        with pytest.raises(HealthProtectionError):
            _ramp(_FakeClient(ia, lambda *a: 0.0), health_config(), lamp,
                  target_ug1=-7.0, ug2_mode=TOPOLOGY_PENTODE)
