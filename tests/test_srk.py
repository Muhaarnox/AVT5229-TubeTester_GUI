"""Tests for SRK (transconductance / plate-resistance / amplification-factor)
measurement logic: measure_srk, _srk_ug1_values helpers, Ug1-sweep mode,
and real-tube Koren-model validation.
"""

import math
import random
from dataclasses import fields, replace
from unittest.mock import MagicMock

import numpy as np
import pytest

from lm19.analysis import Zone
from lm19.constants import TOPOLOGY_PENTODE, TOPOLOGY_TRIODE, TOPOLOGY_TRIODE_CONNECTED
from lm19.scan.exceptions import GridNotHeldError
from lm19.scan.exceptions import OutputNotThereError
from lm19.srk import SrkSettings, measure_srk, _srk_ug1_values
import lm19.srk as srk_module
from lm19.protocol import encode_ug1, decode_ug1, wire_room
from lm19.calibration import CalibrationData, IA_HW_SCALE
from lm19.spice_export import _koren_ia, _koren_ia_pentode
from tests._fake_device import wire_get_ia_real


def _least_squares_srk(points):
    """S, R and K of the readings by a straight line through all of them --
    numpy's fit, not the program's: S = dIa/dUg1 (mA/V), R = 1/(dIa/dUa)
    (kOhm), K = S * R."""
    ug1 = np.array([p["ug1"] for p in points])
    ua = np.array([p["ua"] for p in points])
    ia = np.array([p["ia"] for p in points])
    s = float(np.polyfit(ug1, ia, 1)[0])
    r = 1.0 / float(np.polyfit(ua, ia, 1)[0])
    return s, r, s * r


@pytest.mark.usefixtures("no_waiting")
class TestMeasureSrk:
    """Tests for ``measure_srk`` (S/R/K corner-method measurement)."""

    @staticmethod
    def _make_srk_mock(ia_map=None, ia_const=10, ig2_val=0,
                       uh_val=63, ih_val=30):
        """Stateful mock: tracks set_param, dispatches get_param by name."""
        state = {"Ua": 0, "Ug1": 0, "Ug2": 0}

        def _set(name, value):
            state[name] = value

        def _get(name, real=False):
            if name == "Ia":
                if ia_map:
                    return ia_map.get((state["Ua"], state["Ug1"]), ia_const)
                return ia_const
            if name == "Ig2":
                return ig2_val
            if name == "Uh":
                return uh_val
            if name == "Ih":
                return ih_val
            return state.get(name, 0)

        client = MagicMock()
        client.set_param = MagicMock(side_effect=_set)
        client.get_param = MagicMock(side_effect=_get)
        wire_get_ia_real(client)
        return client, state

    # -- basic triode ---------------------------------------------------

    def test_triode_basic_srk(self):
        """Triode: 4 corner points, correct S/R/K, full 7-field point dict."""
        # Ia(ua, ug1_raw): encode_ug1(-2)=200, encode_ug1(-4)=400
        ia_map = {
            (100, 200): 500,   # ua=100, ug1=-2 → decode_ia → 5 mA
            (200, 200): 1000,  # ua=200, ug1=-2 → decode_ia → 10 mA
            (100, 400): 200,   # ua=100, ug1=-4 → decode_ia → 2 mA
            (200, 400): 700,   # ua=200, ug1=-4 → decode_ia → 7 mA
        }
        client, _ = self._make_srk_mock(ia_map=ia_map, uh_val=63, ih_val=30)
        settings = SrkSettings(
            ua_min=100, ua_max=200,
            ug1_min=-4, ug1_max=-2,  # numerical order for Zone._in_zone
            ug2=0, samples=1, calibration=CalibrationData(),
            is_triode=True,
        )
        s, r, k, points, _unc = measure_srk(client, settings)

        assert len(points) == 4
        # S = 1.5 mA/V  (linear regression ia vs ug1)
        assert s is not None
        assert s == pytest.approx(1.5, abs=0.005)
        # R = 20.0 kΩ  (1 / slope of ia vs ua)
        assert r is not None
        assert r == pytest.approx(20.0, abs=0.05)
        # K = S × R = 30
        assert k is not None
        assert k == pytest.approx(30.0, abs=0.05)
        # Points have all 7 fields (new: ig2, uh, ih)
        for p in points:
            for key in ("ua", "ug1", "ug2", "ia", "ig2", "uh", "ih"):
                assert key in p
        # Uh/Ih decoded correctly (63/10=6.3 V, 30/100=0.3 A)
        assert points[0]["uh"] == pytest.approx(6.3, abs=0.05)
        assert points[0]["ih"] == pytest.approx(0.3, abs=0.005)

    # -- pentode with fixed Ug2 ----------------------------------------

    def test_pentode_fixed_ug2(self):
        """Pentode with fixed Ug2: set once, all points carry correct Ug2."""
        ia_map = {
            (100, 200): 800,
            (200, 200): 1500,
            (100, 400): 300,
            (200, 400): 900,
        }
        client, _ = self._make_srk_mock(ia_map=ia_map, ig2_val=50)
        settings = SrkSettings(
            ua_min=100, ua_max=200,
            ug1_min=-4, ug1_max=-2,
            ug2=150, samples=1, calibration=CalibrationData(),
            is_triode=False, ug2_track_ua=False,
        )
        s, r, k, points, _unc = measure_srk(client, settings)

        assert len(points) == 4
        for p in points:
            assert p["ug2"] == pytest.approx(150.0)
        # Ig2 decoded: 50/100 = 0.5 mA
        for p in points:
            assert p["ig2"] == pytest.approx(0.5, abs=0.005)
        assert s is not None
        assert r is not None
        assert k is not None

    # -- pentode track mode ---------------------------------------------

    def test_pentode_track_ug2(self):
        """Track mode: Ug2 = Ua + offset for each point."""
        ia_map = {
            (100, 200): 600,
            (200, 200): 1200,
            (100, 400): 300,
            (200, 400): 800,
        }
        client, _ = self._make_srk_mock(ia_map=ia_map, ig2_val=20)
        settings = SrkSettings(
            ua_min=100, ua_max=200,
            ug1_min=-4, ug1_max=-2,
            ug2=0, samples=1, calibration=CalibrationData(),
            is_triode=False, ug2_track_ua=True, ug2_offset=10,
        )
        s, r, k, points, _unc = measure_srk(client, settings)

        assert len(points) == 4
        # Point 0: ua=100 → ug2=110
        assert points[0]["ug2"] == pytest.approx(110.0)
        # Point 1: ua=200 → ug2=210
        assert points[1]["ug2"] == pytest.approx(210.0)
        # Point 2: ua=100 → ug2=110
        assert points[2]["ug2"] == pytest.approx(110.0)
        # Point 3: ua=200 → ug2=210
        assert points[3]["ug2"] == pytest.approx(210.0)

    # -- track mode: screen never left above a descending anode ---------

    def test_track_mode_ug2_dropped_before_ua_descends(self):
        """Between Ug1 curves the device sits at Ua=ua_max with
        Ug2=ua_max+offset; Ug2 must be dropped to the first-Ua level BEFORE
        Ua descends, otherwise the screen stays far above the anode for a
        full settle (Ig2 spike)."""
        ia_map = {
            (100, 200): 600,
            (200, 200): 1200,
            (100, 400): 300,
            (200, 400): 800,
        }
        client, state = self._make_srk_mock(ia_map=ia_map, ig2_val=20)
        commands = []

        def _set(name, value):
            commands.append((name, value))
            state[name] = value

        client.set_param = MagicMock(side_effect=_set)
        settings = SrkSettings(
            ua_min=100, ua_max=200,
            ug1_min=-4, ug1_max=-2,
            ug2=0, samples=1, calibration=CalibrationData(),
            is_triode=False, ug2_track_ua=True, ug2_offset=10,
        )
        measure_srk(client, settings)

        # Replay the command stream: whenever Ua is commanded DOWN, the Ug2
        # setpoint at that moment must already match the new (lower) level.
        ua_state, ug2_state = 0.0, 0.0
        descents = 0
        for name, value in commands:
            if name == "Ua":
                if value < ua_state:
                    descents += 1
                    assert ug2_state <= value + settings.ug2_offset + 1.0, (
                        f"Ua commanded down to {value} V while Ug2 still at "
                        f"{ug2_state} V — screen left above the anode")
                ua_state = value
            elif name == "Ug2":
                ug2_state = value
        # the second curve does start from the top of the first
        assert descents > 0, "the anode was never taken down"

    # -- Ua verify failure ----------------------------------------------

    def test_ua_verify_failure_raises(self):
        """Ua fails to settle within tolerance → OutputNotThereError."""
        state = {"Ua": 0, "Ug1": 0, "Ug2": 0}

        def _set(name, value):
            state[name] = value

        def _get(name, real=False):
            if name == "Ua":
                return state["Ua"] + 10   # always 10 V off
            return state.get(name, 0)

        client = MagicMock()
        client.set_param = MagicMock(side_effect=_set)
        client.get_param = MagicMock(side_effect=_get)
        wire_get_ia_real(client)

        settings = SrkSettings(
            ua_min=100, ua_max=200,
            ug1_min=-4, ug1_max=-2,
            ug2=0, samples=1, is_triode=True,
            ua_tolerance=2.0, verify_retries=3,
        )
        with pytest.raises(OutputNotThereError) as ctx:
            measure_srk(client, settings)
        assert (ctx.value.name, ctx.value.told) == ("Ua", 100.0)

    def test_a_corner_has_the_voltages_its_supplies_came_to(self):
        """Its samples read the anode and the screen once more, 2 V lower here:
        S, R and K are of the voltages the two were held to."""
        client, _ = self._make_srk_mock(ia_const=1000)
        read = client.get_snapshot
        client.get_snapshot = lambda: replace(
            taken := read(), ua=taken.ua - 2, ug2=taken.ug2 - 2)
        settings = SrkSettings(
            ua_min=100, ua_max=200, ug1_min=-4, ug1_max=-2, ug2=150,
            samples=1, calibration=CalibrationData())
        points = measure_srk(client, settings)[3]
        assert [(p["ua"], p["ug2"]) for p in points] == [(100, 150), (200, 150)] * 2

    # -- Ug1 drift during Ua/Ug2 settle --------------------------------

    def test_ug1_drift_raises(self):
        """Ug1 drifts during Ua settle → OutputNotThereError."""
        state = {"Ua": 0, "Ug1": 0, "Ug2": 0}
        drift = {"active": False}

        def _set(name, value):
            state[name] = value
            if name == "Ua":
                drift["active"] = True     # Ug1 drifts after Ua set

        def _get(name, real=False):
            if name == "Ug1" and drift["active"]:
                return state["Ug1"] + 50   # 5 V raw drift (≫0.2 V tolerance)
            return state.get(name, 0)

        client = MagicMock()
        client.set_param = MagicMock(side_effect=_set)
        client.get_param = MagicMock(side_effect=_get)
        wire_get_ia_real(client)

        settings = SrkSettings(
            ua_min=100, ua_max=200,
            ug1_min=-4, ug1_max=-2,
            ug2=0, samples=1, is_triode=True,
            ug1_verify_tolerance=0.2, calibration=CalibrationData(),
        )
        with pytest.raises(OutputNotThereError) as ctx:
            measure_srk(client, settings)
        assert (ctx.value.name, ctx.value.told, ctx.value.reads) == ("Ug1", -4.0, -4.5)

    # -- Ug2 verify failure ---------------------------------------------

    def test_ug2_verify_failure_raises(self):
        """Pentode: Ug2 never reaches target → OutputNotThereError."""
        state = {"Ua": 0, "Ug1": 0, "Ug2": 0}

        def _set(name, value):
            state[name] = value

        def _get(name, real=False):
            if name == "Ug2":
                return state.get("Ug2", 0) + 10   # always 10 V off
            return state.get(name, 0)

        client = MagicMock()
        client.set_param = MagicMock(side_effect=_set)
        client.get_param = MagicMock(side_effect=_get)
        wire_get_ia_real(client)

        settings = SrkSettings(
            ua_min=100, ua_max=200,
            ug1_min=-4, ug1_max=-2,
            ug2=150, samples=1,
            is_triode=False, ug2_track_ua=False,
            ug2_tolerance=2.0, verify_retries=3,
        )
        with pytest.raises(OutputNotThereError) as ctx:
            measure_srk(client, settings)
        assert (ctx.value.name, ctx.value.told) == ("Ug2", 150.0)

    # -- stop callback --------------------------------------------------

    def test_stop_callback(self):
        """Stop after 2 points — only first Ug1 curve measured."""
        client, _ = self._make_srk_mock(ia_const=10)
        call_count = [0]

        def progress(done, total):
            call_count[0] = done

        def stop():
            return call_count[0] >= 2

        settings = SrkSettings(
            ua_min=100, ua_max=200,
            ug1_min=-4, ug1_max=-2,
            ug2=0, samples=1, calibration=CalibrationData(),
            is_triode=True,
        )
        s, r, k, points, _unc = measure_srk(
            client, settings, progress=progress, stop=stop)
        assert len(points) == 2

    # -- safety: the order of the three supplies ------------------------

    def _commands_of_a_run(self, grid_left_v, **mode):
        """The (name, raw) commands of one S/R/K run whose grid stood at
        ``grid_left_v`` when it began, the anode and the screen at zero."""
        client, state = self._make_srk_mock(ia_const=10)
        state["Ug1"] = encode_ug1(grid_left_v)
        commands = []

        def _set(name, value):
            commands.append((name, value))
            state[name] = value

        client.set_param = MagicMock(side_effect=_set)
        settings = SrkSettings(
            ua_min=100, ua_max=200, ug1_min=-4, ug1_max=-2,
            samples=1, calibration=CalibrationData(), **mode)
        measure_srk(client, settings)
        return commands

    def test_track_mode_from_rest_opens_the_grid_last(self):
        """From rest the grid holds the tube cut off: the anode goes up,
        the screen follows it, and only then is the grid opened. The
        screen first, against a grid opened next, took the whole cathode
        current with no anode voltage to share it."""
        commands = self._commands_of_a_run(
            -24.0, ug2=0, is_triode=False, ug2_track_ua=True, ug2_offset=10)
        assert commands[:3] == [("Ua", 100), ("Ug2", 110), ("Ug1", encode_ug1(-4))]

    def test_track_mode_closes_a_grid_left_open_first(self):
        """After a scan or a manual session the grid may stand more open
        than the zone: it is closed before the anode or the screen is
        raised against it."""
        commands = self._commands_of_a_run(
            -1.0, ug2=0, is_triode=False, ug2_track_ua=True, ug2_offset=10)
        assert commands[:3] == [("Ug1", encode_ug1(-4)), ("Ua", 100), ("Ug2", 110)]

    def test_track_mode_whole_run_in_order(self):
        """Within a curve the screen follows the anode up; to the next
        curve it comes down before the anode, and the grid opens last."""
        commands = self._commands_of_a_run(
            -24.0, ug2=0, is_triode=False, ug2_track_ua=True, ug2_offset=10)
        assert commands == [("Ua", 100), ("Ug2", 110), ("Ug1", encode_ug1(-4)), ("Ua", 200),
                            ("Ug2", 210), ("Ug2", 110), ("Ua", 100), ("Ug1", encode_ug1(-2)),
                            ("Ua", 200), ("Ug2", 210)]

    def test_fixed_screen_run_in_order(self):
        """A screen on its own supply is raised once, after the anode and
        before the grid is opened; the next curve places the anode and
        then opens the grid."""
        commands = self._commands_of_a_run(
            -24.0, ug2=150, is_triode=False, ug2_track_ua=False)
        assert commands == [("Ua", 100), ("Ug2", 150), ("Ug1", encode_ug1(-4)), ("Ua", 200), ("Ua",
                                                                                              100),
                            ("Ug1", encode_ug1(-2)), ("Ua", 200)]

    def test_fixed_screen_closes_a_grid_left_open_first(self):
        commands = self._commands_of_a_run(
            -1.0, ug2=150, is_triode=False, ug2_track_ua=False)
        assert commands[:3] == [("Ug1", encode_ug1(-4)), ("Ua", 100), ("Ug2", 150)]

    def test_triode_run_in_order(self):
        """A triode has no screen to place: its supply is zeroed once,
        and the grid is opened after the anode is up."""
        commands = self._commands_of_a_run(-24.0, ug2=0, is_triode=True)
        assert commands == [("Ug2", 0), ("Ua", 100), ("Ug1", encode_ug1(-4)), ("Ua", 200), ("Ua",
                                                                                            100),
                            ("Ug1", encode_ug1(-2)), ("Ua", 200)]

    def test_triode_closes_a_grid_left_open_first(self):
        commands = self._commands_of_a_run(-1.0, ug2=0, is_triode=True)
        assert commands[:3] == [("Ug2", 0), ("Ug1", encode_ug1(-4)), ("Ua", 100)]

    def test_a_grid_that_does_not_close_stops_the_run_before_the_anode(self):
        """The grid is closed first so that the anode and the screen are
        not raised against an open one. If it does not arrive, nothing
        is raised at all."""
        state = {"Ua": 0, "Ug1": encode_ug1(-1.0), "Ug2": 0}
        commands = []

        def _set(name, value):
            commands.append((name, value))
            if name != "Ug1":          # the grid supply does not respond
                state[name] = value

        client = MagicMock()
        client.set_param = MagicMock(side_effect=_set)
        client.get_param = MagicMock(
            side_effect=lambda name, real=False: state.get(name, 0))
        wire_get_ia_real(client)
        settings = SrkSettings(
            ua_min=100, ua_max=200, ug1_min=-4, ug1_max=-2,
            ug2=150, samples=1, calibration=CalibrationData(),
            is_triode=False, ug2_track_ua=False,
            ug1_verify_tolerance=0.2, verify_retries=2,
        )
        with pytest.raises(GridNotHeldError) as ctx:
            measure_srk(client, settings)
        assert (ctx.value.told, ctx.value.reads) == (-4.0, -1.0)
        # ... and what may stand there is taken off
        assert {name for name, _ in commands[:-2]} == {"Ug1"}
        assert commands[-2:] == [("Ug2", 0), ("Ua", 0)]

    def test_points_carry_the_voltages_read_back(self):
        """A point records where the anode and the screen were found to
        stand, within their tolerance — not where they were asked to."""
        client, state = self._make_srk_mock(ia_const=10)
        scripted = client.get_param.side_effect
        read_back = {"Ua": 1, "Ug2": -1}

        def _get(name, real=False):
            return scripted(name, real) + read_back.get(name, 0)

        client.get_param = MagicMock(side_effect=_get)
        wire_get_ia_real(client)
        state["Ug1"] = encode_ug1(-24.0)
        settings = SrkSettings(
            ua_min=100, ua_max=200, ug1_min=-4, ug1_max=-2,
            ug2=0, samples=1, calibration=CalibrationData(),
            is_triode=False, ug2_track_ua=True, ug2_offset=10,
        )
        _, _, _, points, _ = measure_srk(client, settings)
        assert [p["ua"] for p in points] == [101, 201, 101, 201]
        assert [p["ug2"] for p in points] == [109, 209, 109, 209]

    # -- samples averaging (Ia / Ig2) ----------------------------------

    def test_samples_averaging(self):
        """With samples=3, Ia and Ig2 are averaged via _read_measurement_point."""
        state = {"Ua": 0, "Ug1": 0, "Ug2": 0}
        ia_reads = [1000, 1200, 1100]   # raw; avg decode_ia → 11.0 mA per point
        ia_idx = [0]

        def _set(name, value):
            state[name] = value

        def _get(name, real=False):
            if name == "Ia":
                val = ia_reads[ia_idx[0] % len(ia_reads)]
                ia_idx[0] += 1
                return val
            if name == "Ig2":
                return 60    # decode_ig2 → 0.6 mA
            if name == "Uh":
                return 63
            if name == "Ih":
                return 30
            return state.get(name, 0)

        client = MagicMock()
        client.set_param = MagicMock(side_effect=_set)
        client.get_param = MagicMock(side_effect=_get)
        wire_get_ia_real(client)

        settings = SrkSettings(
            ua_min=100, ua_max=200,
            ug1_min=-4, ug1_max=-2,
            ug2=0, samples=3, calibration=CalibrationData(),
            is_triode=True,
        )
        s, r, k, points, _unc = measure_srk(client, settings)

        # First point: (10+12+11)/3 = 11.0 mA
        assert points[0]["ia"] == pytest.approx(11.0, abs=0.05)
        # Ig2 avg: 3×(60/100) / 3 = 0.6 mA
        assert points[0]["ig2"] == pytest.approx(0.6, abs=0.005)

    # -- progress callback fires ----------------------------------------

    def test_progress_callback(self):
        """Progress callback receives (done, 4) for each measured point."""
        client, _ = self._make_srk_mock(ia_const=10)
        progress_calls = []

        settings = SrkSettings(
            ua_min=100, ua_max=200,
            ug1_min=-4, ug1_max=-2,
            ug2=0, samples=1, calibration=CalibrationData(),
            is_triode=True,
        )
        measure_srk(client, settings,
                     progress=lambda d, t: progress_calls.append((d, t)))

        assert progress_calls == [(1, 4), (2, 4), (3, 4), (4, 4)]


class TestTheZoneOfTheMeasurement:
    """The corners are read back by the settings they were measured by: S
    and R of a pentode are taken another way than those of a triode."""

    @pytest.mark.parametrize("mode", [
        dict(is_triode=True, ug2=0.0),
        dict(is_triode=False, ug2=150.0),
        dict(is_triode=False, ug2=0.0, ug2_track_ua=True, ug2_offset=10.0)],
        ids=[TOPOLOGY_TRIODE, TOPOLOGY_PENTODE, TOPOLOGY_TRIODE_CONNECTED])
    def test_every_word_of_it_is_that_of_the_settings(self, mode, monkeypatch) -> None:
        asked = []
        real = srk_module.compute_sr_zone
        monkeypatch.setattr(
            srk_module, "compute_sr_zone",
            lambda points, zone, *more: (asked.append(zone), real(points, zone, *more))[1])
        monkeypatch.setattr("time.sleep", lambda seconds: None)
        # 1.5 mA/V along the grid, 20 kOhm along the anode
        client, _ = TestMeasureSrk._make_srk_mock(ia_map={
            (100, 200): 500, (200, 200): 1000, (100, 400): 200, (200, 400): 700})
        settings = SrkSettings(ua_min=100, ua_max=200, ug1_min=-4, ug1_max=-2,
                               samples=1, calibration=CalibrationData(), **mode)
        measure_srk(client, settings)
        (zone,) = asked
        words = {f.name for f in fields(Zone)}
        assert words <= {f.name for f in fields(SrkSettings)}
        # each of its corners was read as near as this to where it was asked:
        # the tolerance, and a step of the wire
        ua = settings.ua_tolerance + wire_room("Ua")
        ug1 = settings.ug1_verify_tolerance + wire_room("Ug1")
        room = {"ua_min": -ua, "ua_max": ua, "ug1_min": -ug1, "ug1_max": ug1,
                "ug2_tolerance": ua + wire_room("Ug2")}
        asked_for = {name: getattr(settings, name) for name in words}
        assert {name: getattr(zone, name) for name in words} == {
            name: pytest.approx(value + room[name]) if name in room else value
            for name, value in asked_for.items()}


class TestSrkUg1Values:
    """Tests for _srk_ug1_values helper (Ug1 step generation)."""

    def test_no_step_returns_two_points(self):
        """ug1_step=0 → classic [ug1_min, ug1_max]."""
        s = SrkSettings(ua_min=100, ua_max=200, ug1_min=-4, ug1_max=-2, ug2=0)
        vals = _srk_ug1_values(s)
        assert vals == [-4, -2]

    def test_negative_step_returns_two_points(self):
        """ug1_step<0 treated as disabled."""
        s = SrkSettings(ua_min=100, ua_max=200, ug1_min=-4, ug1_max=-2, ug2=0,
                        ug1_step=-0.1)
        vals = _srk_ug1_values(s)
        assert vals == [-4, -2]

    def test_step_0_04_in_0_48_zone(self):
        """Step 0.04V in zone -2.48 to -2.0 → 13 values."""
        s = SrkSettings(ua_min=100, ua_max=200, ug1_min=-2.48, ug1_max=-2.0,
                        ug2=0, ug1_step=0.04)
        vals = _srk_ug1_values(s)
        assert len(vals) == 13
        assert vals[0] == pytest.approx(-2.48, abs=5e-5)
        assert vals[-1] == pytest.approx(-2.0, abs=5e-5)

    def test_step_0_08_in_0_48_zone(self):
        """Step 0.08V in zone -2.48 to -2.0 → 7 values."""
        s = SrkSettings(ua_min=100, ua_max=200, ug1_min=-2.48, ug1_max=-2.0,
                        ug2=0, ug1_step=0.08)
        vals = _srk_ug1_values(s)
        assert len(vals) == 7
        assert vals[0] == pytest.approx(-2.48, abs=5e-5)
        assert vals[-1] == pytest.approx(-2.0, abs=5e-5)

    def test_step_larger_than_range(self):
        """Step > range → still includes both endpoints."""
        s = SrkSettings(ua_min=100, ua_max=200, ug1_min=-4, ug1_max=-2,
                        ug2=0, ug1_step=5.0)
        vals = _srk_ug1_values(s)
        assert len(vals) == 2
        assert vals[0] == pytest.approx(-4.0)
        assert vals[-1] == pytest.approx(-2.0)

    def test_step_exact_division(self):
        """Step exactly divides range → no duplicate endpoint."""
        s = SrkSettings(ua_min=100, ua_max=200, ug1_min=-4, ug1_max=-2,
                        ug2=0, ug1_step=0.5)
        vals = _srk_ug1_values(s)
        assert len(vals) == 5  # -4, -3.5, -3.0, -2.5, -2.0
        assert vals[0] == pytest.approx(-4.0)
        assert vals[-1] == pytest.approx(-2.0)

    def test_monotonically_increasing(self):
        """All values are strictly increasing (Ug1 from more-negative to less-negative)."""
        s = SrkSettings(ua_min=100, ua_max=200, ug1_min=-4, ug1_max=-2,
                        ug2=0, ug1_step=0.06)
        vals = _srk_ug1_values(s)
        for i in range(len(vals) - 1):
            assert vals[i] < vals[i + 1]


@pytest.mark.usefixtures("no_waiting")
class TestMeasureSrkSweep:
    """Tests for measure_srk with ug1_step > 0 (Ug1 sweep / mini-scan)."""

    @staticmethod
    def _make_srk_mock(ia_fn=None, ia_const=10, ig2_val=0,
                       uh_val=63, ih_val=30):
        """Stateful mock with optional Ia function: ia_fn(ua_raw, ug1_raw) -> raw Ia."""
        state = {"Ua": 0, "Ug1": 0, "Ug2": 0}

        def _set(name, value):
            state[name] = value

        def _get(name, real=False):
            if name == "Ia":
                if ia_fn:
                    return ia_fn(state["Ua"], state["Ug1"])
                return ia_const
            if name == "Ig2":
                return ig2_val
            if name == "Uh":
                return uh_val
            if name == "Ih":
                return ih_val
            return state.get(name, 0)

        client = MagicMock()
        client.set_param = MagicMock(side_effect=_set)
        client.get_param = MagicMock(side_effect=_get)
        wire_get_ia_real(client)
        return client, state

    def test_sweep_produces_correct_point_count(self):
        """Sweep 0.04V in 0.48V zone → 13 Ug1 × 2 Ua = 26 points."""
        client, _ = self._make_srk_mock(ia_const=10)
        settings = SrkSettings(
            ua_min=100, ua_max=200,
            ug1_min=-2.48, ug1_max=-2.0,
            ug2=0, samples=1, calibration=CalibrationData(),
            is_triode=True, ug1_step=0.04,
        )
        s, r, k, points, _unc = measure_srk(client, settings)
        assert len(points) == 26

    def test_sweep_improves_s_precision(self):
        """A triode of 2 mA/V, its current read with a spread of 0.05 mA:
        over ten measurements the S of the sweep stands less than half as far
        from that as the S of the four corners."""
        def measured(step, seed):
            noise = random.Random(seed)

            def ia_fn(ua_raw, ug1_raw):
                # mu = 20: 2 mA at 100 V and -4 V, 16 mA at 200 V and -2 V
                ia = 2.0 * (decode_ug1(ug1_raw) + ua_raw / 20.0)
                return round((ia + noise.gauss(0.0, 0.05)) / IA_HW_SCALE)

            client, _ = self._make_srk_mock(ia_fn=ia_fn)
            return measure_srk(client, SrkSettings(
                ua_min=100, ua_max=200,
                ug1_min=-4, ug1_max=-2,
                ug2=0, samples=1, calibration=CalibrationData(),
                is_triode=True, ug1_step=step,
            ))[0]

        def off_by(step):
            return math.sqrt(sum((measured(step, seed) - 2.0) ** 2 for seed in range(10)) / 10)

        corners, sweep = off_by(0.0), off_by(0.04)
        # the noise does tell on the corners: by half of itself
        assert 0.01 < corners < 0.05
        assert sweep < corners / 2

    def test_sweep_all_points_in_zone(self):
        """The sweep takes the zone from one end of the grid to the other, a
        step at a time, at both of its anode voltages, and nothing outside."""
        client, _ = self._make_srk_mock(ia_const=10)
        settings = SrkSettings(
            ua_min=100, ua_max=200,
            ug1_min=-4, ug1_max=-2,
            ug2=0, samples=1, calibration=CalibrationData(),
            is_triode=True, ug1_step=0.1,
        )
        s, r, k, points, _unc = measure_srk(client, settings)

        assert [(p["ug1"], p["ua"]) for p in points] == [
            (pytest.approx(-4.0 + 0.1 * step), ua)
            for step in range(21) for ua in (100, 200)]

    def test_sweep_pentode_track_mode(self):
        """Sweep mode works correctly with pentode track-Ua mode."""
        client, _ = self._make_srk_mock(ia_const=10, ig2_val=20)
        settings = SrkSettings(
            ua_min=100, ua_max=200,
            ug1_min=-4, ug1_max=-2,
            ug2=0, samples=1, calibration=CalibrationData(),
            is_triode=False, ug2_track_ua=True, ug2_offset=10,
            ug1_step=0.5,
        )
        s, r, k, points, _unc = measure_srk(client, settings)

        # 5 ug1 values × 2 ua = 10 points
        assert len(points) == 10
        # Check Ug2 tracking
        for p in points:
            expected_ug2 = p["ua"] + 10
            assert p["ug2"] == pytest.approx(expected_ug2)

    def test_sweep_progress_callback(self):
        """Progress callback receives correct (done, total) for sweep."""
        client, _ = self._make_srk_mock(ia_const=10)
        progress_calls = []
        settings = SrkSettings(
            ua_min=100, ua_max=200,
            ug1_min=-4, ug1_max=-2,
            ug2=0, samples=1, calibration=CalibrationData(),
            is_triode=True, ug1_step=1.0,
        )
        measure_srk(client, settings,
                     progress=lambda d, t: progress_calls.append((d, t)))

        # 3 ug1 values (-4, -3, -2) × 2 ua = 6 points
        assert len(progress_calls) == 6
        assert progress_calls[-1] == (6, 6)

    def test_sweep_stop_mid_measurement(self):
        """Stop callback halts sweep partway through."""
        client, _ = self._make_srk_mock(ia_const=10)
        call_count = [0]

        def progress(done, total):
            call_count[0] = done

        def stop():
            return call_count[0] >= 4

        settings = SrkSettings(
            ua_min=100, ua_max=200,
            ug1_min=-4, ug1_max=-2,
            ug2=0, samples=1, calibration=CalibrationData(),
            is_triode=True, ug1_step=0.5,
        )
        s, r, k, points, _unc = measure_srk(
            client, settings, progress=progress, stop=stop)
        assert len(points) == 4


@pytest.mark.usefixtures("no_waiting")
class TestSrkRealTubes:
    """S/R/K tests using Koren models of real tubes from tube_params.json.

    Instead of synthetic constants, the mock client computes Ia from the
    Koren triode/pentode equation with reference parameters.  This verifies:
      - measure_srk produces S/R/K matching direct Koren analysis (no noise)
      - S, R, K fall in physically reasonable ranges for each tube type
      - K ≈ mu for triodes (zone-averaged, within ~50%)
      - Pentodes have very high R (plate resistance)

    Reference: Norman Koren tube.lib parameters via config/tube_params.json.
    """

    # -- Mock factories ------------------------------------------------

    @staticmethod
    def _triode_mock(mu, ex, kg1, kp, kvb, uh_raw=63, ih_raw=30):
        """Mock LM19Serial using Koren triode model for Ia."""
        state = {"Ua": 0, "Ug1": 0, "Ug2": 0}

        def _set(name, value):
            state[name] = value

        def _get(name, real=False):
            if name == "Ia":
                ua = float(max(state["Ua"], 0.01))
                ug1 = -(state["Ug1"] / 100.0)  # decode_ug1
                ia_a = _koren_ia(
                    np.array([ua]), np.array([ug1]),
                    mu, ex, kg1, kp, kvb,
                )[0]
                return ia_a * 1000.0 / IA_HW_SCALE  # raw protocol value
            if name == "Ig2":
                return 0
            if name == "Uh":
                return uh_raw
            if name == "Ih":
                return ih_raw
            return state.get(name, 0)

        client = MagicMock()
        client.set_param = MagicMock(side_effect=_set)
        client.get_param = MagicMock(side_effect=_get)
        wire_get_ia_real(client)
        return client

    @staticmethod
    def _pentode_mock(mu, ex, kg1, kp, kvb, ig2_raw=50,
                      uh_raw=63, ih_raw=30):
        """Mock LM19Serial using Koren pentode model for Ia."""
        state = {"Ua": 0, "Ug1": 0, "Ug2": 0}

        def _set(name, value):
            state[name] = value

        def _get(name, real=False):
            if name == "Ia":
                ua = float(max(state["Ua"], 0.01))
                ug1 = -(state["Ug1"] / 100.0)
                ug2 = float(max(state["Ug2"], 0.01))
                ia_a = _koren_ia_pentode(
                    np.array([ua]), np.array([ug1]), np.array([ug2]),
                    mu, ex, kg1, kp, kvb,
                )[0]
                return ia_a * 1000.0 / IA_HW_SCALE  # raw protocol value
            if name == "Ig2":
                return ig2_raw
            if name == "Uh":
                return uh_raw
            if name == "Ih":
                return ih_raw
            return state.get(name, 0)

        client = MagicMock()
        client.set_param = MagicMock(side_effect=_set)
        client.get_param = MagicMock(side_effect=_get)
        wire_get_ia_real(client)
        return client

    # -- Expected-value helpers ----------------------------------------

    @staticmethod
    def _expected_triode(ua_min, ua_max, ug1_min, ug1_max,
                         mu, ex, kg1, kp, kvb, ug1_step=0.0):
        """Direct S/R/K from Koren triode model (no encode/decode)."""
        s_set = SrkSettings(
            ua_min=ua_min, ua_max=ua_max,
            ug1_min=ug1_min, ug1_max=ug1_max,
            ug2=0, is_triode=True, ug1_step=ug1_step,
        )
        ug1_vals = _srk_ug1_values(s_set)
        points = []
        for ug1 in ug1_vals:
            for ua in [ua_min, ua_max]:
                ia_a = _koren_ia(
                    np.array([float(ua)]), np.array([float(ug1)]),
                    mu, ex, kg1, kp, kvb,
                )[0]
                points.append({"ua": float(ua), "ug1": float(ug1),
                               "ug2": 0.0, "ia": float(ia_a * 1000.0)})
        return _least_squares_srk(points) + (len(points),)

    @staticmethod
    def _expected_pentode(ua_min, ua_max, ug1_min, ug1_max, ug2,
                          mu, ex, kg1, kp, kvb, ug1_step=0.0):
        """Direct S/R/K from Koren pentode model (no encode/decode)."""
        s_set = SrkSettings(
            ua_min=ua_min, ua_max=ua_max,
            ug1_min=ug1_min, ug1_max=ug1_max,
            ug2=ug2, is_triode=False, ug1_step=ug1_step,
        )
        ug1_vals = _srk_ug1_values(s_set)
        points = []
        for ug1 in ug1_vals:
            for ua in [ua_min, ua_max]:
                ia_a = _koren_ia_pentode(
                    np.array([float(ua)]), np.array([float(ug1)]),
                    np.array([float(ug2)]),
                    mu, ex, kg1, kp, kvb,
                )[0]
                points.append({"ua": float(ua), "ug1": float(ug1),
                               "ug2": float(ug2), "ia": float(ia_a * 1000.0)})
        return _least_squares_srk(points) + (len(points),)

    # ================================================================
    # Triode tests — individual tube types
    # ================================================================

    def test_12ax7_classic_4point(self):
        """12AX7/ECC83: classic 4-corner SRK, K ≈ mu ≈ 100."""
        mu, ex, kg1, kp, kvb = 100.0, 1.4, 1060.0, 600.0, 300.0
        client = self._triode_mock(mu, ex, kg1, kp, kvb)

        settings = SrkSettings(
            ua_min=200, ua_max=300,
            ug1_min=-2.0, ug1_max=-1.0,
            ug2=0, samples=1, calibration=CalibrationData(), is_triode=True,
        )
        s, r, k, points, _unc = measure_srk(client, settings)
        exp_s, exp_r, exp_k, exp_n = self._expected_triode(
            200, 300, -2.0, -1.0, mu, ex, kg1, kp, kvb)

        assert len(points) == 4
        assert s == pytest.approx(exp_s, abs=5e-5)
        assert r == pytest.approx(exp_r, abs=0.05)
        # Physical: 12AX7 gm ≈ 1.0-2.5 mA/V, rp ≈ 35-80 kΩ
        assert s > 0.5
        assert s < 4.0
        assert r > 20
        assert r < 120

    def test_12ax7_sweep_matches_model(self):
        """12AX7/ECC83: sweep 0.04V matches direct Koren computation."""
        mu, ex, kg1, kp, kvb = 100.0, 1.4, 1060.0, 600.0, 300.0
        client = self._triode_mock(mu, ex, kg1, kp, kvb)

        settings = SrkSettings(
            ua_min=200, ua_max=300,
            ug1_min=-2.0, ug1_max=-1.0,
            ug2=0, samples=1, calibration=CalibrationData(),
            is_triode=True, ug1_step=0.04,
        )
        s, r, k, points, _unc = measure_srk(client, settings)
        exp_s, exp_r, exp_k, exp_n = self._expected_triode(
            200, 300, -2.0, -1.0, mu, ex, kg1, kp, kvb, ug1_step=0.04)

        assert len(points) == exp_n
        assert len(points) > 20  # many sweep points
        assert s == pytest.approx(exp_s, abs=5e-5)
        assert r == pytest.approx(exp_r, abs=0.05)
        assert k == pytest.approx(exp_k, abs=0.05)

    def test_12au7_sweep(self):
        """12AU7/ECC82: low-mu triode, K ≈ 17-21."""
        mu, ex, kg1, kp, kvb = 21.5, 1.3, 1180.0, 84.0, 300.0
        client = self._triode_mock(mu, ex, kg1, kp, kvb)

        settings = SrkSettings(
            ua_min=150, ua_max=250,
            ug1_min=-10.0, ug1_max=-6.0,
            ug2=0, samples=1, calibration=CalibrationData(),
            is_triode=True, ug1_step=0.08,
        )
        s, r, k, points, _unc = measure_srk(client, settings)
        exp_s, exp_r, exp_k, _ = self._expected_triode(
            150, 250, -10.0, -6.0, mu, ex, kg1, kp, kvb, ug1_step=0.08)

        assert s == pytest.approx(exp_s, abs=5e-5)
        assert r == pytest.approx(exp_r, abs=0.05)
        # 12AU7: S ≈ 2-3 mA/V, R ≈ 5-15 kΩ
        assert s > 1.0
        assert s < 5.0
        assert r > 3
        assert r < 25
        # K should be in ballpark of mu=21.5
        assert k > 8
        assert k < 40

    def test_6sn7_sweep(self):
        """6SN7: medium-mu triode, K ≈ 20."""
        mu, ex, kg1, kp, kvb = 20.0, 1.3, 1350.0, 130.0, 300.0
        client = self._triode_mock(mu, ex, kg1, kp, kvb)

        settings = SrkSettings(
            ua_min=150, ua_max=250,
            ug1_min=-10.0, ug1_max=-6.0,
            ug2=0, samples=1, calibration=CalibrationData(),
            is_triode=True, ug1_step=0.08,
        )
        s, r, k, points, _unc = measure_srk(client, settings)
        exp_s, exp_r, exp_k, _ = self._expected_triode(
            150, 250, -10.0, -6.0, mu, ex, kg1, kp, kvb, ug1_step=0.08)

        assert s == pytest.approx(exp_s, abs=5e-5)
        assert r == pytest.approx(exp_r, abs=0.05)
        # 6SN7: S ≈ 2-3 mA/V, R ≈ 5-12 kΩ
        assert s > 1.0
        assert s < 5.0
        assert r > 3
        assert r < 20

    def test_6dj8_sweep(self):
        """6DJ8/ECC88: high-gm triode, S > 5 mA/V."""
        mu, ex, kg1, kp, kvb = 33.0, 1.3, 330.0, 320.0, 300.0
        client = self._triode_mock(mu, ex, kg1, kp, kvb)

        settings = SrkSettings(
            ua_min=100, ua_max=200,
            ug1_min=-2.0, ug1_max=-1.0,
            ug2=0, samples=1, calibration=CalibrationData(),
            is_triode=True, ug1_step=0.04,
        )
        s, r, k, points, _unc = measure_srk(client, settings)
        exp_s, exp_r, exp_k, _ = self._expected_triode(
            100, 200, -2.0, -1.0, mu, ex, kg1, kp, kvb, ug1_step=0.04)

        assert s == pytest.approx(exp_s, abs=5e-5)
        assert r == pytest.approx(exp_r, abs=0.05)
        # 6DJ8: very high gm, low rp
        assert s > 3.0
        assert s < 25.0
        assert r > 0.5
        assert r < 15

    def test_6sl7_sweep(self):
        """6SL7: high-mu triode (mu=70), K should be large."""
        mu, ex, kg1, kp, kvb = 70.0, 1.35, 1600.0, 525.0, 300.0
        client = self._triode_mock(mu, ex, kg1, kp, kvb)

        settings = SrkSettings(
            ua_min=150, ua_max=250,
            ug1_min=-3.0, ug1_max=-1.0,
            ug2=0, samples=1, calibration=CalibrationData(),
            is_triode=True, ug1_step=0.04,
        )
        s, r, k, points, _unc = measure_srk(client, settings)
        exp_s, exp_r, exp_k, _ = self._expected_triode(
            150, 250, -3.0, -1.0, mu, ex, kg1, kp, kvb, ug1_step=0.04)

        assert s == pytest.approx(exp_s, abs=5e-5)
        assert r == pytest.approx(exp_r, abs=0.05)
        # 6SL7: high mu → high K
        assert k > 25
        assert k < 120

    # ================================================================
    # Pentode tests
    # ================================================================

    def test_el84_pentode_sweep(self):
        """EL84 pentode: high gm, very high rp."""
        mu, ex, kg1, kp, kvb = 19.0, 1.35, 650.0, 300.0, 48.0
        client = self._pentode_mock(mu, ex, kg1, kp, kvb)

        settings = SrkSettings(
            ua_min=200, ua_max=300,
            ug1_min=-8.0, ug1_max=-6.0,
            ug2=250, samples=1, calibration=CalibrationData(),
            is_triode=False, ug1_step=0.08,
        )
        s, r, k, points, _unc = measure_srk(client, settings)
        exp_s, exp_r, exp_k, exp_n = self._expected_pentode(
            200, 300, -8.0, -6.0, 250,
            mu, ex, kg1, kp, kvb, ug1_step=0.08)

        assert len(points) == exp_n
        assert s == pytest.approx(exp_s, abs=0.0005)
        # Pentode: very high plate resistance → less precision match
        assert r is not None
        assert r == pytest.approx(exp_r, abs=max(abs(exp_r) * 0.01, 1))
        # EL84: S ≈ 5-15 mA/V; R ≫ 20 kΩ (pentode characteristic)
        assert s > 3.0
        assert s < 25.0
        assert r > 10

    def test_el34_pentode_sweep(self):
        """EL34 pentode: power tube, physically reasonable S/R/K."""
        mu, ex, kg1, kp, kvb = 11.0, 1.35, 650.0, 60.0, 24.0
        client = self._pentode_mock(mu, ex, kg1, kp, kvb)

        settings = SrkSettings(
            ua_min=200, ua_max=300,
            ug1_min=-20.0, ug1_max=-16.0,
            ug2=250, samples=1, calibration=CalibrationData(),
            is_triode=False, ug1_step=0.08,
        )
        s, r, k, points, _unc = measure_srk(client, settings)
        exp_s, exp_r, exp_k, _ = self._expected_pentode(
            200, 300, -20.0, -16.0, 250,
            mu, ex, kg1, kp, kvb, ug1_step=0.08)

        assert s == pytest.approx(exp_s, abs=0.0005)
        assert r == pytest.approx(exp_r, rel=1e-6)
        # EL34: S ≈ 5-15 mA/V for power pentode
        assert s > 3.0
        assert s < 25.0
        assert r > 5

    def test_ef86_pentode_sweep(self):
        """EF86 small-signal pentode: moderate S, very high R."""
        mu, ex, kg1, kp, kvb = 38.0, 1.4, 2000.0, 200.0, 40.0
        client = self._pentode_mock(mu, ex, kg1, kp, kvb)

        settings = SrkSettings(
            ua_min=150, ua_max=250,
            ug1_min=-3.0, ug1_max=-1.0,
            ug2=140, samples=1, calibration=CalibrationData(),
            is_triode=False, ug1_step=0.04,
        )
        s, r, k, points, _unc = measure_srk(client, settings)
        exp_s, exp_r, exp_k, _ = self._expected_pentode(
            150, 250, -3.0, -1.0, 140,
            mu, ex, kg1, kp, kvb, ug1_step=0.04)

        assert s == pytest.approx(exp_s, abs=0.0005)
        assert r == pytest.approx(exp_r, rel=1e-6)
        # EF86: S ≈ 1-3 mA/V, R very high (pentode)
        assert s > 0.5
        assert s < 8.0
        assert r > 20

    # ================================================================
    # Cross-tube parametric checks
    # ================================================================

    @pytest.mark.parametrize("mu, ex, kg1, kp, kvb, ua, ug1", [
        (100.0, 1.4, 1060.0, 600.0, 300.0, (200, 300), (-2.0, -1.0)),
        (21.5, 1.3, 1180.0, 84.0, 300.0, (150, 250), (-10.0, -6.0)),
        (60.0, 1.35, 460.0, 300.0, 300.0, (150, 250), (-3.0, -1.0)),
        (20.0, 1.3, 1350.0, 130.0, 300.0, (150, 250), (-10.0, -6.0)),
        (33.0, 1.3, 330.0, 320.0, 300.0, (100, 200), (-2.0, -1.0)),
        (70.0, 1.35, 1600.0, 525.0, 300.0, (150, 250), (-3.0, -1.0))],
                             ids=["12AX7", "12AU7", "12AT7", "6SN7", "6DJ8", "6SL7"])
    def test_triode_k_approximates_mu(self, mu, ex, kg1, kp, kvb, ua, ug1):
        """The K of a zone stands within 0.3 to 1.5 of the mu of the tube."""
        settings = SrkSettings(
            ua_min=ua[0], ua_max=ua[1], ug1_min=ug1[0], ug1_max=ug1[1],
            ug2=0, samples=1, calibration=CalibrationData(),
            is_triode=True, ug1_step=0.04,
        )
        _s, _r, k, _points, _unc = measure_srk(
            self._triode_mock(mu, ex, kg1, kp, kvb), settings)
        assert 0.3 < k / mu < 1.5

    def test_pentode_r_much_larger_than_triode(self):
        """Pentode rp should be much larger than triode rp at similar S."""
        # EL84 pentode
        client_p = self._pentode_mock(19.0, 1.35, 650.0, 300.0, 48.0)
        settings_p = SrkSettings(
            ua_min=200, ua_max=300,
            ug1_min=-8.0, ug1_max=-6.0,
            ug2=250, samples=1, calibration=CalibrationData(),
            is_triode=False, ug1_step=0.08,
        )
        _, r_pent, _, _, _unc = measure_srk(client_p, settings_p)

        # 12AU7 triode (similar S range)
        client_t = self._triode_mock(21.5, 1.3, 1180.0, 84.0, 300.0)
        settings_t = SrkSettings(
            ua_min=150, ua_max=250,
            ug1_min=-10.0, ug1_max=-6.0,
            ug2=0, samples=1, calibration=CalibrationData(),
            is_triode=True, ug1_step=0.08,
        )
        _, r_tri, _, _, _unc = measure_srk(client_t, settings_t)

        # Pentode R should be at least 3× higher than triode R
        assert r_pent > r_tri * 3, f"Pentode R={r_pent:.0f} should be >> triode R={r_tri:.0f}"

    def test_sweep_vs_classic_same_zone(self):
        """Sweep and classic modes should give similar S/R/K (deterministic model)."""
        mu, ex, kg1, kp, kvb = 100.0, 1.4, 1060.0, 600.0, 300.0
        base = dict(ua_min=200, ua_max=300, ug1_min=-2.0, ug1_max=-1.0,
                    ug2=0, samples=1, calibration=CalibrationData(), is_triode=True)

        # Classic: 4 points
        client_c = self._triode_mock(mu, ex, kg1, kp, kvb)
        s_c, r_c, k_c, pts_c, _unc_c = measure_srk(client_c, SrkSettings(**base))

        # Sweep: many points
        client_s = self._triode_mock(mu, ex, kg1, kp, kvb)
        s_s, r_s, k_s, pts_s, _unc_s = measure_srk(
            client_s, SrkSettings(**base, ug1_step=0.04))

        assert len(pts_c) == 4
        assert len(pts_s) > 20
        # With a smooth model (no noise), both should give very close results
        # (slight difference from zone-averaged non-linearity over more points)
        assert s_c == pytest.approx(s_s, abs=abs(s_c) * 0.15)
        assert r_c == pytest.approx(r_s, abs=abs(r_c) * 0.15)


# ── the voltages an S/R/K point stood at, in physical volts ──


@pytest.mark.usefixtures("no_waiting")
class TestSrkCalibratedActuals:
    """SRK overwrites point ua/ug1/ug2 with what the setpoint settled at.

    Raw decoded readings there would replace the calibrated (physical)
    values _read_measurement_point has written, and silently degrade the
    point: the adapter returns apply_read(decoded).

    The SET calibration stays default here, so the commanded raws (the keys
    of ia_map) are those of the device: only the READ side is in question.
    """

    READ_GAIN = 1.005

    @classmethod
    def _make_read_cal_mock(cls, ia_map, ig2_val=0):
        """Stateful mock: device holds commanded value physically; its ADC
        reading r satisfies apply_read(r) == physical (r = phys / gain)."""
        state = {"Ua": 0, "Ug1": 0, "Ug2": 0}
        g = cls.READ_GAIN

        def _set(name, value):
            state[name] = value

        def _get(name, real=False):
            if name == "Ia":
                return ia_map.get((state["Ua"], state["Ug1"]), 10)
            if name == "Ig2":
                return ig2_val
            if name == "Uh":
                return 63
            if name == "Ih":
                return 30
            if not real:
                return state.get(name, 0)
            if name in ("Ua", "Ug2"):
                return float(state[name]) / g
            if name == "Ug1":
                phys = decode_ug1(state["Ug1"])
                return int(round(abs(phys / g) * 100))
            return state.get(name, 0)

        client = MagicMock()
        client.set_param = MagicMock(side_effect=_set)
        client.get_param = MagicMock(side_effect=_get)
        wire_get_ia_real(client)
        return client

    @staticmethod
    def _make_read_cal(gain):
        cal = CalibrationData()
        for ch in ("ua", "ug1", "ug2"):
            cal.set_channel(ch, "read", gain, 0.0)
        return cal

    def test_point_voltages_are_physical(self):
        ia_map = {
            (100, 200): 800, (200, 200): 1500,
            (100, 400): 300, (200, 400): 900,
        }
        client = self._make_read_cal_mock(ia_map, ig2_val=50)
        settings = SrkSettings(
            ua_min=100, ua_max=200,
            ug1_min=-4, ug1_max=-2,
            ug2=150, samples=1,
            calibration=self._make_read_cal(self.READ_GAIN),
            is_triode=False, ug2_track_ua=False,
        )
        s, r, k, points, _unc = measure_srk(client, settings)

        assert len(points) == 4
        # Raw decoded today: ua 99.50/199.00, ug2 149.25, ug1 -3.98/-1.99.
        for p in points:
            assert p["ua"] == pytest.approx(100.0 if p["ua"] < 150 else 200.0, abs=0.3)
            assert p["ug2"] == pytest.approx(150.0, abs=0.3)
            assert p["ug1"] == pytest.approx(-4.0 if p["ug1"] < -3.0 else -2.0, abs=0.01)

    def test_triode_ug2_zeroing_stays_raw(self):
        """A triode has no screen: its supply is told a plain zero, not what
        the calibration would make of one (5 V here)."""
        ia_map = {
            (100, 200): 500, (200, 200): 1000,
            (100, 400): 200, (200, 400): 700,
        }
        client = self._make_read_cal_mock(ia_map)
        cal = self._make_read_cal(self.READ_GAIN)
        cal.set_channel("ug2", "set", 1.1, 5.0)
        settings = SrkSettings(
            ua_min=100, ua_max=200,
            ug1_min=-4, ug1_max=-2,
            ug2=0, samples=1, calibration=cal,
            is_triode=True,
        )
        measure_srk(client, settings)
        client.set_param.assert_any_call("Ug2", 0)


class TestNoDeadUg1SettleKnob:
    """The dead SrkSettings.ug1_settle_s field is removed —
    the app.json:ug1_settle_s knob never acted on SRK (Ug1 settle is
    driven by srk.json: settle_per_volt_s/settle_base_s)."""

    def test_build_settings_no_longer_passes_it(self):
        """Call site: SrkController.build_settings constructs without
        TypeError, Ug1 settle comes from the srk config knobs."""
        from lm19.app_config import AppConfig
        from app.srk_widget import SrkController
        cfg = AppConfig(srk_settle_per_volt_s=2.5, srk_settle_base_s=3.5)
        zone = {"ua_min": 100.0, "ua_max": 200.0, "ug1_min": -4.0,
                "ug1_max": -2.0, "ug2": 150.0}
        s = SrkController.build_settings(zone, cfg, None, ug2_track=False,
                                         ug2_offset=0.0)
        assert s.settle_per_volt_s == 2.5
        assert s.settle_base_s == 3.5
        assert not hasattr(s, "ug1_settle_s")
