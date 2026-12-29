"""A Health test whose heater goes or sags ends with the reason, and gives no
figures.

Its phases looked at the errors of the tester alone. A heater that went out on
the way - a contact of its pin, a socket - left the test to run to a verdict:
"replace, 37 %" for a fresh tube, or "the cathode is spent". Kept as the first
test of a tube, such a record became the reference of every next one.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import pytest

from app.workers import HealthWorker, told_to_the_user
from i18n_setup import available_locales, locale_override, t
from lm19 import health
from lm19.app_config import AppConfig
from lm19.calibration import CalibrationData
from lm19.constants import TOPOLOGY_PENTODE
from lm19.health import EMISSION_MODE_SINGLE, EMISSION_MODE_SWEEP, run_health_test
from lm19.health_refs import REFERENCE_KIND_DATASHEET, resolve_reference
from lm19.health_tester import HealthRun, _heater_it_stands_on
from lm19.protocol import PARAM_IH, PARAM_UH, decode_uh, encode_ih, encode_uh
from lm19.scan.exceptions import HeaterNotHeldError
from lm19.simulator.faults import FaultInjection
from lm19.simulator.session import SimulatorSession
from tests._health_rig import FakeClient, health_config, health_lamp
from tests._sim_rig import quick_link

pytestmark = pytest.mark.usefixtures("no_waiting")

UH_V, IH_A = 6.3, 0.3


class _Heater(FakeClient):
    """The EL84 of the rig on a heater that reads *share* of what it was told
    from the *nth* look at the whole of the tube on - or, with *no contact*,
    draws nothing from then on."""

    def __init__(self, share: float = 1.0, nth: int = 1, by_voltage: bool = True,
                 no_contact: bool = False) -> None:
        super().__init__()
        self.share, self.nth = share, nth
        self.by_voltage, self.no_contact = by_voltage, no_contact
        self.looks = 0
        if not by_voltage:
            self.state.update(Uh=0, Ih=encode_ih(IH_A))
        self.told: List[Tuple[str, int]] = []

    def set_param(self, name: str, value: float) -> None:
        super().set_param(name, value)
        if name in (PARAM_UH, PARAM_IH):
            self.told.append((name, int(value)))

    def get_param(self, name: str, real: bool = False) -> int:
        if name == "Ia" and not self.by_voltage:
            # (the law of the rig knows a heater by its voltage alone)
            stands, self.state["Uh"] = self.state["Uh"], encode_uh(UH_V)
            try:
                return super().get_param(name, real)
            finally:
                self.state["Uh"] = stands
        value = super().get_param(name, real)
        own = PARAM_UH if self.by_voltage else PARAM_IH
        if name == own and real and self.looks >= self.nth:
            return round(value * self.share)
        if name == PARAM_IH and real and self.no_contact and self.looks >= self.nth:
            return 0
        return value

    def get_snapshot(self) -> Any:
        self.looks += 1
        return super().get_snapshot()


def _test(client: _Heater, mode: Optional[str] = None, **config: Any) -> Dict:
    lamp = health_lamp()
    reference = resolve_reference(REFERENCE_KIND_DATASHEET, lamp.tube_type, "L1",
                                  None, lamp, tube_mode=TOPOLOGY_PENTODE)
    heater = ({"uh": UH_V, "ih": 0.0} if client.by_voltage
              else {"uh": 0.0, "ih": IH_A})
    return run_health_test(
        client=client, lamp=lamp, cfg=health_config(**config),
        calibration=CalibrationData(), lamp_id="L1", name="",
        reference_mode=REFERENCE_KIND_DATASHEET, reference=reference,
        warmup_s=0, emission_enabled=mode is not None,
        measurement_plan={
            "op": {"ua": 250.0, "ug1": -7.3, "ug2": 250.0, **heater},
            "emission": {"mode": mode or EMISSION_MODE_SINGLE}})


def _looks(**more: Any) -> int:
    """How often a test that runs to its end looks at the whole tube."""
    sound = _Heater(by_voltage=more.pop("by_voltage", True))
    assert _test(sound, **more)["measurement_points"]
    return sound.looks


class TestAHeaterThatDoesNotHold:

    @pytest.mark.parametrize("by_voltage", (True, False), ids=("by voltage", "by current"))
    @pytest.mark.parametrize("share", (0.0, 0.7, 0.85, 1.2))
    def test_ends_the_test_wherever_it_goes(self, share: float, by_voltage: bool) -> None:
        """At any look from the first to the last but one - whichever phase
        takes it; the last one may be the last sample of the last point."""
        looks = _looks(by_voltage=by_voltage)
        assert looks > 20
        for nth in range(1, looks - 3):
            with pytest.raises(HeaterNotHeldError) as ended:
                _test(_Heater(share, nth, by_voltage))
            said = ended.value
            assert said.by_voltage is by_voltage
            assert said.told == pytest.approx(UH_V if by_voltage else IH_A)
            # (a point is the mean of its samples: it may begin before)
            assert abs(said.told * share - said.told) + 0.06 >= abs(said.reads - said.told)

    def test_nor_does_one_that_draws_nothing_of_its_voltage(self) -> None:
        """A thread that broke, a pin that lost its contact: the tester holds
        the voltage it was told and shows nothing wrong."""
        looks = _looks()
        for nth in range(1, looks - 6):
            with pytest.raises(HeaterNotHeldError) as ended:
                _test(_Heater(nth=nth, no_contact=True))
            assert ended.value.no_current and ended.value.reads == pytest.approx(UH_V)
            assert str(ended.value).endswith("draws nothing")    # what the log has of it

    @pytest.mark.parametrize("mode", (EMISSION_MODE_SINGLE, EMISSION_MODE_SWEEP))
    def test_ends_it_in_the_emission_steps_too(self, mode: str) -> None:
        before, looks = _looks(), _looks(mode=mode)
        for nth in range(before + 1, looks - 6, 3):
            client = _Heater(0.6, nth)
            with pytest.raises(HeaterNotHeldError):
                _test(client, mode)
            # the cathode is not left starved: the last word is the full heater
            assert client.told[-1] == (PARAM_UH, encode_uh(UH_V))

    def test_one_that_does_not_follow_a_step_gives_no_emission(self) -> None:
        """A heater that stays at its full voltage reads "the cathode as new":
        nothing has fallen, because nothing was lowered."""
        class Stuck(_Heater):
            def get_param(self, name: str, real: bool = False) -> int:
                if name == PARAM_UH and real:
                    return encode_uh(UH_V)
                return super().get_param(name, real)

        with pytest.raises(HeaterNotHeldError) as ended:
            _test(Stuck(), EMISSION_MODE_SINGLE)
        assert ended.value.told < 0.95 * UH_V
        assert ended.value.reads == pytest.approx(UH_V)

    @pytest.mark.parametrize("by_voltage", (True, False), ids=("by voltage", "by current"))
    def test_one_that_sags_from_the_start_ends_it_before_anything_is_fed(self, by_voltage: bool) -> None:
        client = _Heater(0.8, 0, by_voltage)
        fed: List[str] = []
        send = client.set_param

        def noted(name: str, value: float) -> None:
            fed.extend([name] if value and name in ("Ua", "Ug2") else [])
            send(name, value)

        client.set_param = noted                        # type: ignore[method-assign]
        with pytest.raises(HeaterNotHeldError):
            _test(client)
        assert fed == []


class TestAHeaterThatHolds:

    @pytest.mark.parametrize("mode", (None, EMISSION_MODE_SINGLE, EMISSION_MODE_SWEEP))
    def test_goes_to_the_end_and_through_the_steps(self, mode: Optional[str]) -> None:
        result = _test(_Heater(), mode)
        assert result["health"]["index"] > 80.0
        read = {round(p["uh"], 1) for p in result["measurement_points"]}
        assert (min(read) < 0.95 * UH_V) is (mode is not None)

    @pytest.mark.parametrize("by_voltage", (True, False), ids=("by voltage", "by current"))
    def test_may_read_a_step_or_two_off(self, by_voltage: bool) -> None:
        """What the tester reads of a heater it holds goes by a step of it."""
        assert _test(_Heater(0.968, 1, by_voltage))["measurement_points"]

    def test_a_battery_tube_is_left_a_step_of_the_reading(self) -> None:
        """A twentieth of 1.4 V is less than the tester reads by."""
        client = _Heater(1.07)
        client.state["Uh"] = encode_uh(1.4)
        points = _test(client)["measurement_points"]
        assert {p["uh"] for p in points} == {1.5}

    def test_low_from_the_start_is_brought_up_for_the_emission(self) -> None:
        """Its steps are taken from the full heater down: that is where it is
        looked for then, and not where the test found it."""
        client = _Heater()
        client.state["Uh"] = encode_uh(5.7)
        points = _test(client, EMISSION_MODE_SINGLE)["measurement_points"]
        read = {round(p["uh"], 1) for p in points}
        assert {5.7, UH_V} <= read and min(read) < 5.5
        # ... and it goes back there: whoever keeps a tube at 5.7 V found it at
        # 6.3 after the test, with 5.7 in the field
        assert client.told[-1] == (PARAM_UH, encode_uh(5.7))

    def test_one_of_another_source_is_not_lowered(self) -> None:
        """The voltage of the tube before stands on the terminals, and this one
        is heated from elsewhere: told to go down it answered nothing, and the
        test ended on its last step with "the thread is broken"."""
        client = _Heater(nth=0, no_contact=True)
        result = _test(client, EMISSION_MODE_SINGLE)
        assert result["health"]["index"] > 80.0 and client.told == []
        assert result["health"]["metrics"]["emission_ratio"] is None
        assert result["measurement_plan"]["emission"]["enabled"] is False

    def test_it_is_looked_for_at_its_full_voltage_after_the_steps(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Nothing is read after them today; whatever is would find the heater
        a fifth above the last step."""
        kept: List[Any] = []
        real = health._run_emission

        def seen(test: HealthRun, *args: Any, **more: Any) -> Any:
            kept.append(test.stands)
            return real(test, *args, **more)

        monkeypatch.setattr(health, "_run_emission", seen)
        _test(_Heater(), EMISSION_MODE_SWEEP)
        assert [stands.heater for stands in kept] == [(True, UH_V)]

    @pytest.mark.parametrize("volts, amps, kept", [
        (0.0, 0.0, None), (0.4, 0.0, None), (5.0, 0.7, (True, 5.0)), (12.6, 0.0, None), (0.0, 0.3, (False, 0.3))],
        ids=["at nothing", "the flicker of a zero", "at its level", "nothing flows", "by current"])
    def test_what_the_tester_feeds(self, volts: float, amps: float, kept: Optional[tuple]) -> None:
        """A tube heated from elsewhere, with the setpoint of the one before on
        the terminals, or cold at the word of the user: nothing is asked of a
        heater of the tester."""
        client = _Heater()
        client.state.update(Uh=encode_uh(volts), Ih=encode_ih(amps))
        assert _heater_it_stands_on(client, CalibrationData(), None) == kept

    @pytest.mark.parametrize("by_voltage", (True, False), ids=("by voltage", "by current"))
    def test_one_on_its_way_up_is_waited_for(self, by_voltage: bool) -> None:
        """The test before has given it its whole voltage back a moment ago:
        nobody has to warm the tube anew, and nothing is measured on the way."""
        class Rising(_Heater):
            volts = 4.4

            def get_param(self, name: str, real: bool = False) -> int:
                value = super().get_param(name, real)
                if name == PARAM_UH and real:
                    self.volts = min(self.volts + 0.1, UH_V)
                    return encode_uh(self.volts)
                if name == PARAM_IH and real and not by_voltage:
                    return round(value * self.volts / UH_V)
                return value

        points = _test(Rising(by_voltage=by_voltage))["measurement_points"]
        key, whole = ("uh", UH_V) if by_voltage else ("ih", IH_A)
        assert all(point[key] == pytest.approx(whole, abs=0.11 if by_voltage else 0.011) for point in points)

    def test_low_from_the_start_is_measured_where_it_stands(self) -> None:
        """That one is asked about before the test: the answer was to measure
        it there. It is to stay there, though."""
        client = _Heater()
        client.state["Uh"] = encode_uh(5.0)
        points = _test(client)["measurement_points"]
        assert {decode_uh(client.state["Uh"])} == {5.0} == {p["uh"] for p in points}
        sagging = _Heater(0.8, 10)
        sagging.state["Uh"] = encode_uh(5.0)
        with pytest.raises(HeaterNotHeldError) as ended:
            _test(sagging)
        assert (ended.value.told, ended.value.reads) == (5.0, 4.0)


class TestWhatTheUserHears:

    @pytest.mark.parametrize("locale", sorted(available_locales()))
    def test_both_figures_with_the_unit_of_the_heater(self, locale: str) -> None:
        with locale_override(locale):
            by_volts = told_to_the_user(HeaterNotHeldError(6.3, 4.41, True))
            by_amps = told_to_the_user(HeaterNotHeldError(0.3, 0.0, False))
            dead = told_to_the_user(HeaterNotHeldError(6.3, 6.3, True, no_current=True))
            assert f"6.30 {t('common.V')}" in by_volts and "4.41" in by_volts
            assert f"0.30 {t('common.A')}" in by_amps and "0.00" in by_amps
            assert f"6.30 {t('common.V')}" in dead and "health." not in dead
            assert "%{" not in by_volts + by_amps + dead
    def test_the_worker_fails_with_it_and_hands_over_no_result(self, qapp: Any) -> None:
        """On the simulated tester, its heater sagging as the test is on."""
        session = SimulatorSession()
        session.configure(virtual_clock=True)
        session.set_noise(False)
        session.insert("EL84", "sound")
        link = quick_link(session)
        link.set_param(PARAM_UH, encode_uh(UH_V))
        session.device.advance(120.0)
        worker = HealthWorker(
            client=link, lamp=health_lamp(), app_config=AppConfig(),
            calibration=CalibrationData(), lamp_id="L1", name="",
            reference_mode=REFERENCE_KIND_DATASHEET, reference=None,
            emission_enabled=False, warmup_s=0,
            measurement_plan={"op": {"ua": 250.0, "ug1": -7.3, "ug2": 250.0,
                                     "uh": UH_V, "ih": 0.0}})
        results: List[Any] = []
        failures: List[str] = []
        told: List[Dict] = []

        def note(event: Dict) -> None:
            told.append(event)
            if len(told) == 25:
                session.set_faults(FaultInjection(heater_sag=0.7))

        worker.progress.connect(note)
        worker.finished_result.connect(results.append)
        worker.failed.connect(failures.append)
        worker.run()
        assert results == [] and len(failures) == 1
        assert t("msg.Heater_not_held", told=f"6.30 {t('common.V')}",
                 reads="§").split("§")[0] in failures[0]


def test_the_test_asks_for_a_full_heater_before_it_begins() -> None:
    """The tester holds a heater to half a per cent; at 85 % a fresh tube
    scored "good, 80 %", and nothing was asked down to 75 %."""
    assert AppConfig().health_preheat_required_ratio >= 0.95
