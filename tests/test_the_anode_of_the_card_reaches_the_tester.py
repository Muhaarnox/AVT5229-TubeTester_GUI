"""The tester measures on the anode the card names, whatever it stood on.

A card may measure one system of a tube with the tester's second anode
(the pentode of an ECL82, the high-mu half of an ECC832). Choosing the
tube moves the control of the window, not the selector of the tester: each
way of putting voltages on the tube has to set the selector itself. On the
wrong anode the supply goes to another system — and where the system
measured has a screen, that screen is fed with its own anode left without
a supply, and takes the whole cathode current.
"""
from __future__ import annotations

import ast
from typing import Any, Dict, Iterator, List, Optional, Tuple
from unittest.mock import MagicMock

import pytest
from PySide6.QtWidgets import QMessageBox

import app.srk_widget as srk_widget
from app.main_window import MainWindow
from app.main_window_scan import _ScanRunContext
from app.manual_tab import ManualTab
from app.srk_widget import SrkController, SrkWorker
from i18n_setup import t
from lm19.app_config import AppConfig
from lm19.calibration import CalibrationData
from lm19.config import LampConfig, load_lamps
from lm19.health import run_health_test
from lm19.health_refs import REFERENCE_KIND_DATASHEET
from lm19.health_tester import _set_an_with_readback
from lm19.protocol import LM19Serial, encode_ug1, encode_uh
from lm19.safe_reset import NoAnswer, NotTaken, StaysOn, begin_on_anode, put_on_anode
from lm19.scan.runner import run_scan
from lm19.scan.settings import ScanRange
from lm19.simulator.session import SimulatorSession
from lm19.simulator.timebase import FAST_SETTLE_SCALE
from lm19.simulator.tube import SpecimenSpec
from lm19.srk import SrkSettings, ZoneFit
from tests import _source_cache
from tests._fake_device import HoldsWhatItIsTold, remembers
from tests._health_rig import FakeClient, health_config, health_lamp
from tests._sim_rig import quick_link, scan_settings, warm_up

pytestmark = pytest.mark.usefixtures("qapp", "no_waiting")

ZONE = {"ua_min": 240.0, "ua_max": 260.0, "ug1_min": -2.2, "ug1_max": -1.8,
        "ug2": 0.0, "is_triode": True, "ug2_track_ua": False, "ug2_offset": 0.0}


def _cards_of_anode(anode: int) -> List[LampConfig]:
    return [lamp for lamp in load_lamps() if lamp.measuring_anode == anode]


def _pick(window: MainWindow, tube_type: str) -> None:
    index = window.lamp_combo.findText(tube_type)
    assert index >= 0, tube_type
    window.lamp_combo.setCurrentIndex(index)


# ── the S/R/K measurement ──────────────────────────────────────────────

class TestTheWorkerSetsTheAnodeFirst:

    @staticmethod
    def _events(monkeypatch: pytest.MonkeyPatch, an: int,
                error: Any = None) -> Tuple[List[Any], List[Any], List[str]]:
        """What the worker did, in order, till it took the voltages off; its
        results; its failures."""
        events: List[Any] = []
        client = MagicMock()

        def command(name: str, value: int) -> None:
            events.append((name, value))
            if error is not None:
                raise error

        client.set_param.side_effect = command
        remembers(client, An=2)

        def fit(_client: Any, settings: SrkSettings, stop: Any = None) -> ZoneFit:
            events.append("fit")
            return ZoneFit(settings)

        def measure(*_args: Any, **_kw: Any) -> tuple:
            events.append("measure")
            return 1.6, 62.5, 100.0, [{"ua": 250.0}], {"s": 0.01}

        monkeypatch.setattr(srk_widget, "fit_zone_to_limits", fit)
        monkeypatch.setattr(srk_widget, "measure_srk", measure)
        settings = SrkController.build_settings(
            ZONE, AppConfig(), CalibrationData(), False, 0.0, is_triode=True, an=an)
        worker = SrkWorker(client, settings, repeats=2)
        worker.leaves_the_outputs = True
        results: List[Any] = []
        failures: List[str] = []
        worker.finished_result.connect(results.append)
        worker.failed.connect(failures.append)
        worker.run()
        return events, results, failures

    @pytest.mark.parametrize("an", [1, 2])
    def test_before_the_tube_is_given_a_voltage_and_once(
            self, monkeypatch: pytest.MonkeyPatch, an: int) -> None:
        events, results, failures = self._events(monkeypatch, an)
        assert events == [("An", an), "fit", "measure", "measure"]
        assert len(results) == 1 and failures == []

    def test_an_anode_not_said_leaves_the_selector_alone(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        events, _, _ = self._events(monkeypatch, 0)
        assert events == ["fit", "measure", "measure"]

    def test_a_selector_that_did_not_take_it_measures_nothing(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        events, results, failures = self._events(monkeypatch, 2, OSError("port gone"))
        assert events == [("An", 2)]
        assert results == [] and len(failures) == 1 and "port gone" in failures[0]


class TestBothWaysOfStartingSayTheAnode:

    @pytest.fixture
    def controller(self, monkeypatch: pytest.MonkeyPatch) -> SrkController:
        ctrl = SrkController()
        started = MagicMock()
        monkeypatch.setattr(srk_widget, "SrkWorker", started)
        ctrl.started = started      # type: ignore[attr-defined]
        return ctrl

    @staticmethod
    def _client() -> MagicMock:
        client = MagicMock()
        client.is_open.return_value = True
        return client

    @pytest.mark.parametrize("said, expected", [({"an": 2}, 2), ({}, 0)])
    def test_started_by_hand(self, controller: SrkController, said: Dict[str, int],
                             expected: int) -> None:
        controller.measure(self._client(), ZONE, AppConfig(), CalibrationData(),
                           False, 0.0, 1, **said)
        assert controller.started.call_args.args[1].an == expected

    @pytest.mark.parametrize("said, expected", [({"an": 2}, 2), ({}, 0)])
    def test_after_a_scan(self, controller: SrkController, said: Dict[str, int],
                          expected: int) -> None:
        controller.measure_after_scan(
            self._client(), ZONE, AppConfig(), CalibrationData(), False, 0.0, 1,
            pending_points=[{"ua": 1.0}], pending_meta={}, **said)
        assert controller.started.call_args.args[1].an == expected


# ── the window ─────────────────────────────────────────────────────────

def _arm(window: MainWindow) -> None:
    client = MagicMock()
    client.is_open.return_value = True
    window.conn_mgr._client = client
    window.scan_ctrl.start_scan = MagicMock()
    window.preheat_enabled.setChecked(True)
    if window.uh_input.value() <= 0 and window.ih_input.value() <= 0:
        window.uh_input.setValue(6.3)
    window._emergency_lock = False


class TestTheWindowSaysTheAnodeOfTheCard:

    def test_there_are_cards_of_either_anode(self) -> None:
        assert _cards_of_anode(1) and _cards_of_anode(2)

    def test_s_r_k_by_hand_takes_the_one_selected_now(self, window: MainWindow) -> None:
        _arm(window)
        window.srk = MagicMock()
        window._hw_busy_reason = lambda exclude="": None
        window._may_run_on_the_heater_as_it_is = lambda: True       # the tester is a stand-in
        for card in (_cards_of_anode(2)[0], _cards_of_anode(1)[0]):
            _pick(window, card.tube_type)
            window._measure_srk()
            assert window.srk.measure.call_args.kwargs["an"] == card.measuring_anode
        # the user's own choice of the other system of the same tube
        two = next(c for c in _cards_of_anode(1) if c.anodes >= 2)
        _pick(window, two.tube_type)
        window.lamp_panel.anode_2.setChecked(True)
        window._measure_srk()
        assert window.srk.measure.call_args.kwargs["an"] == 2

    def test_every_card_of_the_second_anode_is_scanned_on_it(
            self, window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
        from PySide6.QtWidgets import QMessageBox
        monkeypatch.setattr("app.main_window_scan.QMessageBox.question",
                            lambda *a, **k: QMessageBox.Yes)
        for card in _cards_of_anode(2):
            _pick(window, card.tube_type)
            _arm(window)
            window._run_scan()
            _client, settings = window.scan_ctrl.start_scan.call_args.args
            assert settings.an == 2, card.tube_type
            assert window._scan_run_ctx.an == 2, card.tube_type

    def test_after_a_scan_s_r_k_stays_on_the_anode_of_the_run(
            self, window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> None:
        """The tube chosen while the scan ran is the next one."""
        from PySide6.QtWidgets import QMessageBox
        monkeypatch.setattr("app.main_window_scan.QMessageBox.question",
                            lambda *a, **k: QMessageBox.Yes)
        second, first = _cards_of_anode(2)[0], _cards_of_anode(1)[0]
        _pick(window, second.tube_type)
        _arm(window)
        window._run_scan()
        _pick(window, first.tube_type)
        assert window.lamp_panel.anode() == 1
        window.srk_measure_separately = MagicMock()
        window.srk_measure_separately.isChecked.return_value = True
        window.srk = MagicMock()
        ctrl = MagicMock()
        ctrl.scan_start_time = None
        ctrl.scan_was_stopped = False
        window.scan_ctrl = ctrl
        window._on_scan_finished([{"ua": 100.0, "ug1": -1.0, "ia": 5.0},
                                  {"ua": 200.0, "ug1": -1.0, "ia": 8.0}])
        assert window.srk.measure_after_scan.call_args.kwargs["an"] == 2

    def test_a_run_without_a_record_of_its_own_takes_the_control(
            self, window: MainWindow) -> None:
        _pick(window, _cards_of_anode(2)[0].tube_type)
        window._scan_run_ctx = None
        assert window._run_ctx_for_finish().an == 2

    def test_a_context_that_does_not_say_leaves_the_selector_alone(self) -> None:
        assert _ScanRunContext(is_triode=True, ug2_track=False, ug2_offset=0.0, calibration=CalibrationData()).an == 0


class TestTheManualTabLoadsTheAnodeWithTheVoltages:

    def test_the_card_of_the_second_anode_and_back(self, window: MainWindow) -> None:
        manual = window.manual_tab
        first = _cards_of_anode(1)
        # a card of two anodes measured with the first, and one of one anode
        two, one = (next(c for c in first if c.anodes == n) for n in (2, 1))
        for card in (_cards_of_anode(2)[0], two, _cards_of_anode(2)[-1], one):
            _pick(window, card.tube_type)
            manual._load_from_lamp()
            assert manual.ua_spin.value() == pytest.approx(card.ua)
            assert manual.anode_group.checkedId() == card.measuring_anode, card.tube_type


# ── under voltage ──────────────────────────────────────────────────────

LEFT_ON = {"Ua": 250, "Ug2": 200}
# what a supply that is off may still read
OFF_READS_V = 15


class _Supplies(HoldsWhatItIsTold):
    """A tester whose voltages come down by a share at every reading - or do
    not come down at all."""

    def __init__(self, falls: float = 0.5, **stands: int) -> None:
        super().__init__()
        self.sets.update(stands)
        self.reads = dict(stands)
        self.falls = falls
        self.at_the_switch: Optional[Dict[str, int]] = None

    def set_param(self, name: str, value: int) -> None:
        if name == "An" and value != self.sets["An"]:
            self.at_the_switch = dict(self.reads)
        super().set_param(name, value)

    def get_param(self, name: str, real: bool = False) -> int:
        assert real, "a setpoint is asked for with ask_setpoint"
        there, told = self.reads.get(name, 0), self.sets.get(name, 0)
        self.reads[name] = round(told + (there - told) * self.falls)
        return there


@pytest.mark.usefixtures("no_waiting")
class TestItIsNotSwitchedUnderVoltage:
    """The selector is a relay and obeys at any time. "Apply All" sent it
    first, a fifth of a second before the voltages of the tube before came
    off; the buttons by the selectors sent it under 250 V that stayed on."""

    def test_the_screen_goes_off_and_the_anode_and_both_are_waited_for(self) -> None:
        tester = _Supplies(**LEFT_ON)
        assert put_on_anode(tester, 2) is True
        assert tester.writes == [("Ug2", 0), ("Ua", 0), ("An", 2)]
        assert all(volts <= OFF_READS_V for volts in tester.at_the_switch.values())

    @pytest.mark.parametrize("left", [{}, {"Ua": 250}, {"Ug2": 200}])
    def test_whichever_of_them_stands(self, left: Dict[str, int]) -> None:
        tester = _Supplies(**left)
        assert put_on_anode(tester, 2) is bool(left)
        assert tester.writes[-1] == ("An", 2)
        assert all(volts <= OFF_READS_V for volts in tester.at_the_switch.values())
        assert (len(tester.writes) == 1) is (not left)

    def test_voltages_told_to_be_off_a_moment_ago_are_waited_for(self) -> None:
        """The setpoints of "Apply All" stand at zero by the time it comes to
        the anode, and the supplies come down 500 V a second: the relay broke
        190 V with 88 V on the screen."""
        tester = _Supplies(**LEFT_ON)
        for name in ("Ug2", "Ua"):
            tester.set_param(name, 0)
        assert put_on_anode(tester, 2) is False         # (nothing it took off)
        assert tester.at_the_switch is not None
        assert all(volts <= OFF_READS_V for volts in tester.at_the_switch.values())
        assert tester.writes == [("Ug2", 0), ("Ua", 0), ("An", 2)]

    def test_on_the_anode_it_stands_on_nothing_is_taken_off(self) -> None:
        tester = _Supplies(**LEFT_ON)
        assert put_on_anode(tester, 1) is False
        assert tester.writes == [("An", 1)]

    def test_one_whose_voltage_does_not_come_off_is_not_switched(self) -> None:
        tester = _Supplies(falls=1.0, **LEFT_ON)
        with pytest.raises(StaysOn):
            put_on_anode(tester, 2)
        assert tester.at_the_switch is None and ("An", 2) not in tester.writes

    def test_one_that_does_not_take_it_is_told_again(self) -> None:
        """Lost on the way, the command left the tester on the other half of a
        double triode, and what was measured of it was filed as this one."""
        tester = _Supplies()
        send, lost = tester.set_param, []

        def drops_the_first(name: str, value: int) -> None:
            if name == "An" and not lost:
                lost.append(value)
                return
            send(name, value)

        tester.set_param = drops_the_first          # type: ignore[method-assign]
        put_on_anode(tester, 2)
        assert lost == [2] and tester.writes == [("An", 2)]

    def test_one_that_never_takes_it_ends_the_run(self) -> None:
        tester = _Supplies()
        tester.set_param = lambda name, value: None         # type: ignore[method-assign]
        with pytest.raises(NotTaken) as ended:
            put_on_anode(tester, 2)
        assert (ended.value.name, ended.value.value) == ("An", 2)

    def test_one_answer_does_not_say_that_it_stands_there(self) -> None:
        """A 1 read as 2 left the relay to be switched under voltage by whoever
        came next, and the tube on the wrong half."""
        tester = _Supplies(**LEFT_ON)
        answers = iter([2])
        ask = tester.ask_setpoint
        tester.ask_setpoint = (lambda name: next(answers, None) or ask(name)        # type: ignore[method-assign]
                               if name == "An" else ask(name))
        assert put_on_anode(tester, 2) is True
        assert tester.writes == [("Ug2", 0), ("Ua", 0), ("An", 2)]


class TestARunBeginsWithNothingOnTheTube:
    """300 V on the screen of an ECL82, above 100 V of its anode, left there by
    hand: a scan closed the grid first and gave it 2.4 s to close, with the
    screen at four times its power."""

    @pytest.mark.parametrize("anode", [1, 2, 0], ids=["where it stands", "the other", "not said"])
    def test_the_screen_and_the_anode_go_off(self, anode: int) -> None:
        tester = _Supplies(**LEFT_ON)
        begin_on_anode(tester, anode)
        assert tester.writes[:2] == [("Ug2", 0), ("Ua", 0)]
        assert [told for told in tester.writes[2:]] == ([("An", anode)] if anode else [])

    def test_of_a_tube_at_rest_nothing_is_taken_off(self) -> None:
        tester = _Supplies()
        begin_on_anode(tester, 1)
        assert tester.writes == [("An", 1)]

    def test_nor_after_a_stop(self) -> None:
        """It comes while the voltages fall: the run is over, and nothing of
        it goes out any more."""
        tester = _Supplies(**LEFT_ON)
        looked: List[int] = []
        assert put_on_anode(tester, 2, stop=lambda: looked.append(1) or len(looked) > 1)
        assert tester.writes == [("Ug2", 0), ("Ua", 0)] and len(looked) >= 2

    def test_nor_one_that_does_not_say_what_stands_on_it(self) -> None:
        tester = _Supplies(**LEFT_ON)
        answer = tester.ask_setpoint

        def deaf_about_the_screen(name: str) -> int:
            if name == "Ug2":
                raise ValueError("Invalid response: ''")
            return answer(name)

        tester.ask_setpoint = deaf_about_the_screen     # type: ignore[method-assign]
        with pytest.raises(NoAnswer):
            put_on_anode(tester, 2)
        assert tester.writes == []


def _small_scan(link: LM19Serial, _window: MainWindow) -> None:
    run_scan(link, scan_settings(
        ua=ScanRange(50, 100, 50), ug1=ScanRange(-12, -12, 1), is_triode=True, an=2))


def _s_r_k(link: LM19Serial, _window: MainWindow) -> None:
    SrkWorker(link, SrkController.build_settings(
        ZONE, AppConfig(srk_samples=1), CalibrationData(), False, 0.0,
        is_triode=True, an=2)).run()


def _health(link: LM19Serial, _window: MainWindow) -> None:
    assert _set_an_with_readback(link, 2)["actual_an"] == 2


def _button_of_manual(link: LM19Serial, window: MainWindow) -> None:
    window.manual_tab.anode_2.setChecked(True)
    window.manual_tab.an_set_btn.click()


def _button_of_the_screen(_link: LM19Serial, window: MainWindow) -> None:
    window.manual_tab.anode_2.setChecked(True)
    window.manual_tab.ug2_spin.setValue(150.0)
    window.manual_tab.ug2_btn.click()


def _apply_all_of_manual(_link: LM19Serial, window: MainWindow) -> None:
    window.manual_tab.anode_2.setChecked(True)
    window.manual_tab.apply_all_btn.click()


def _selector_of_the_window(_link: LM19Serial, window: MainWindow) -> None:
    window._on_anode_changed(2)


# every path that says the anode: each on a tester left on the other one
PATHS = {"a scan": _small_scan, "S/R/K": _s_r_k, "a Health test": _health,
         "Manual, the button of the anode": _button_of_manual,
         "Manual, a button of one voltage": _button_of_the_screen,
         "Manual, Apply All": _apply_all_of_manual,
         "the selector of the window": _selector_of_the_window}


# what sends the tester a setpoint
SENDS = {"set_param", "_tell_and_ask", "bring", "send_by_hand", "take_off"}


@pytest.mark.usefixtures("no_waiting")
class TestNoPathSwitchesItUnderVoltage:

    @pytest.fixture
    def left(self, window: MainWindow, monkeypatch: pytest.MonkeyPatch,
             ) -> Iterator[Tuple[LM19Serial, MainWindow, List[Dict[str, float]]]]:
        """A tester left with 250 V on the first anode and 200 V on the
        screen, and what stood there whenever the selector moved."""
        session = SimulatorSession()
        session.configure(virtual_clock=True)
        session.insert("ECL82P", "left")
        _pick(window, "ECL82P")         # (the second anode is its own)
        link = quick_link(session)
        for name, value in (("Ug1", encode_ug1(-24.0)), ("Uh", encode_uh(6.3)),
                            *LEFT_ON.items()):
            link.set_param(name, value)
        session.device.advance(60.0)
        switched: List[Dict[str, float]] = []
        obey = link.set_param

        def noted(name: str, value: int, *args: Any, **more: Any) -> None:
            if name == "An" and value != link.ask_setpoint("An"):
                there = session.device.state().true
                switched.append({key: there[key] for key in LEFT_ON})
            obey(name, value, *args, **more)

        monkeypatch.setattr(link, "set_param", noted)
        monkeypatch.setattr(window.manual_tab, "_heater_ready_or_confirmed",
                            lambda _client: True)
        window.conn_mgr._client = link
        yield link, window, switched
        window.conn_mgr._client = None

    @pytest.mark.parametrize("path", PATHS)
    def test_at_once_after_a_reset_too(
            self, left: Tuple[LM19Serial, MainWindow, List[Dict[str, float]]],
            path: str) -> None:
        """The same with the setpoints taken off just before: the voltages
        themselves are still there."""
        link, window, switched = left
        for name in ("Ug2", "Ua"):
            link.set_param(name, 0)
        PATHS[path](link, window)
        assert link.ask_setpoint("An") == 2 and len(switched) == 1
        assert all(volts <= OFF_READS_V + 1 for volts in switched[0].values()), switched

    @pytest.mark.parametrize("path", PATHS)
    def test_the_voltages_are_off_when_it_moves(
            self, left: Tuple[LM19Serial, MainWindow, List[Dict[str, float]]],
            path: str) -> None:
        link, window, switched = left
        assert link.ask_setpoint("An") == 1
        PATHS[path](link, window)
        assert link.ask_setpoint("An") == 2
        assert len(switched) == 1
        assert all(volts <= OFF_READS_V + 1 for volts in switched[0].values()), switched

    @pytest.mark.parametrize("path", ["Manual, the button of the anode",
                                      "the selector of the window"])
    def test_that_they_stay_off_is_said(
            self, left: Tuple[LM19Serial, MainWindow, List[Dict[str, float]]],
            path: str) -> None:
        link, window, _switched = left
        PATHS[path](link, window)
        assert (link.ask_setpoint("Ua"), link.ask_setpoint("Ug2")) == (0, 0)
        assert window.status_label.text() == t("conn.Off_for_the_anode", anode=2)

    def test_apply_all_puts_them_on_again_and_says_nothing_of_the_kind(
            self, left: Tuple[LM19Serial, MainWindow, List[Dict[str, float]]]) -> None:
        link, window, _switched = left
        window.manual_tab.ua_spin.setValue(180.0)
        PATHS["Manual, Apply All"](link, window)
        assert link.ask_setpoint("Ua") == 180
        assert window.status_label.text() != t("conn.Off_for_the_anode", anode=2)

    def test_a_health_test_hands_its_stop_to_it(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The voltages take two seconds at the most to come off: a stop
        pressed meanwhile is heard."""
        handed: List[Any] = []

        def seen(_client: Any, _anode: int, *, stop: Any = None) -> bool:
            handed.append(stop)
            raise OSError("enough")

        monkeypatch.setattr("lm19.health_tester.begin_on_anode", seen)

        def stop() -> bool:
            return False

        with pytest.raises(OSError, match="enough"):
            run_health_test(
                client=FakeClient(), lamp=health_lamp(), cfg=health_config(),
                calibration=CalibrationData(), lamp_id="L1", name="",
                reference_mode=REFERENCE_KIND_DATASHEET, emission_enabled=False,
                warmup_s=0, stop=stop)
        assert handed == [stop]

    def test_the_selector_is_written_by_one_function(self) -> None:
        owners = set()
        for rel in _source_cache.files("app", "lm19"):
            for function in ast.walk(_source_cache.tree(rel)):
                if not isinstance(function, ast.FunctionDef):
                    continue
                for call in (c for c in ast.walk(function) if isinstance(c, ast.Call)):
                    if (getattr(call.func, "attr", getattr(call.func, "id", "")) in SENDS
                            and any(getattr(arg, "id", "") == "PARAM_AN" for arg in call.args)):
                        owners.add((rel, function.name))
        # (the tab hands the anode of its button to its one door to the wire,
        # which gives it to the function)
        assert owners == {("lm19/safe_reset.py", "put_on_anode")}


# ── a pentode beside its anode ─────────────────────────────────────────

class TestAPentodeThatIsNotOnItsAnode:
    """Its screen stands fed alone and takes the whole cathode current, and in
    the Manual tab no protection of a run stands by."""

    @pytest.fixture
    def asked(self, monkeypatch: pytest.MonkeyPatch) -> List[str]:
        return []

    @staticmethod
    def _tab(lamp: Optional[LampConfig], asked: List[str], answer: Any,
             monkeypatch: pytest.MonkeyPatch) -> Tuple[ManualTab, HoldsWhatItIsTold]:
        tester = HoldsWhatItIsTold()
        monkeypatch.setattr(QMessageBox, "question", staticmethod(
            lambda _parent, _title, text, *_a, **_k: (asked.append(text), answer)[1]))
        tab = ManualTab(
            get_client=lambda: tester, get_app_config=AppConfig,
            get_calibration=CalibrationData, get_write_locked=lambda: False,
            on_add_to_main_plot=lambda _points: None,
            get_current_lamp=lambda: lamp, get_hw_busy=lambda: None)
        monkeypatch.setattr(tab, "_heater_ready_or_confirmed", lambda _client: True)
        tab.ua_spin.setValue(200.0)
        tab.ug2_spin.setValue(200.0)
        return tab, tester

    @staticmethod
    def _card(tube: str) -> LampConfig:
        return next(lamp for lamp in load_lamps() if lamp.tube_type == tube)

    @pytest.mark.parametrize("tube, chosen, own", [("ECL82P", 1, 2), ("EL84", 2, 1)])
    def test_is_asked_about_and_left_alone_by_default(
            self, qapp: Any, asked: List[str], monkeypatch: pytest.MonkeyPatch,
            tube: str, chosen: int, own: int) -> None:
        tab, tester = self._tab(self._card(tube), asked, QMessageBox.No, monkeypatch)
        tab.anode_group.button(chosen).setChecked(True)
        tab._apply_all()
        assert asked == [t("manual.Not_on_its_anode", tube=tube, own=own, chosen=chosen)]
        assert tester.writes == []

    def test_is_fed_all_the_same_at_the_word_of_the_user(
            self, qapp: Any, asked: List[str], monkeypatch: pytest.MonkeyPatch) -> None:
        tab, tester = self._tab(self._card("ECL82P"), asked, QMessageBox.Yes, monkeypatch)
        tab.anode_1.setChecked(True)
        tab._apply_all()
        assert len(asked) == 1 and tester.sets["Ug2"] == 200 and tester.sets["An"] == 1

    @pytest.mark.parametrize("button", ["ua_btn", "ug2_btn"])
    def test_a_button_of_one_voltage_asks_as_well(
            self, qapp: Any, asked: List[str], monkeypatch: pytest.MonkeyPatch,
            button: str) -> None:
        """Only "Apply All" did: fed by the single buttons the screen stood at
        six times its power."""
        tab, tester = self._tab(self._card("ECL82P"), asked, QMessageBox.No, monkeypatch)
        tab.anode_1.setChecked(True)
        getattr(tab, button).click()
        assert asked == [t("manual.Not_on_its_anode", tube="ECL82P", own=2, chosen=1)]
        assert tester.writes == []

    def test_who_has_said_yes_is_not_asked_of_every_step(
            self, qapp: Any, asked: List[str], monkeypatch: pytest.MonkeyPatch) -> None:
        """"Auto" sends every step of an arrow. Of another anode, or another
        tube, he is asked again."""
        tab, tester = self._tab(self._card("ECL82P"), asked, QMessageBox.Yes, monkeypatch)
        tab.anode_1.setChecked(True)
        for volts in (200.0, 190.0, 180.0):
            tab.ua_spin.setValue(volts)
            tab._set_ua()
        tab._set_ug2()
        tab._apply_all()
        assert len(asked) == 1 and tester.sets["Ua"] == 180
        tab.get_current_lamp = lambda: self._card("ECL86P")
        tab._set_ua()
        assert len(asked) == 2

    def test_who_has_said_no_is_asked_again(
            self, qapp: Any, asked: List[str], monkeypatch: pytest.MonkeyPatch) -> None:
        tab, tester = self._tab(self._card("ECL82P"), asked, QMessageBox.No, monkeypatch)
        tab.anode_1.setChecked(True)
        tab._set_ua()
        tab._set_ua()
        assert len(asked) == 2 and tester.writes == []

    @pytest.mark.parametrize("field", ["ua", "ug2"])
    def test_a_zero_is_sent_without_a_word(
            self, qapp: Any, asked: List[str], monkeypatch: pytest.MonkeyPatch,
            field: str) -> None:
        tab, tester = self._tab(self._card("ECL82P"), asked, QMessageBox.No, monkeypatch)
        tab.anode_1.setChecked(True)
        tester.sets["An"] = 2
        getattr(tab, f"{field}_spin").setValue(0.0)
        getattr(tab, f"_set_{field}")()
        assert asked == [] and tester.writes == [({"ua": "Ua", "ug2": "Ug2"}[field], 0)]

    @pytest.mark.parametrize("tube, chosen, screen", [
        ("ECL82P", 2, 200.0),       # on its own
        ("ECL82P", 1, 0.0),         # its screen is not fed
        ("ECL82T", 2, 200.0),       # a triode: no current without its anode
        ("6S19P", 2, 200.0),        # ... be it its only one
        ("GU-29_half", 2, 200.0),   # two equal systems: either is its own
        (None, 2, 200.0)])
    def test_nothing_is_asked_where_there_is_no_harm(
            self, qapp: Any, asked: List[str], monkeypatch: pytest.MonkeyPatch,
            tube: Optional[str], chosen: int, screen: float) -> None:
        tab, tester = self._tab(self._card(tube) if tube else None, asked,
                                QMessageBox.No, monkeypatch)
        tab.anode_group.button(chosen).setChecked(True)
        tab.ug2_spin.setValue(screen)
        tab._apply_all()
        assert asked == [] and tester.sets["An"] == chosen

    def test_the_anode_is_read_with_the_voltages(
            self, qapp: Any, monkeypatch: pytest.MonkeyPatch) -> None:
        """"Read All" left the selector on the first anode: "Apply All" after
        it moved a pentode of the second off its own."""
        tab, tester = self._tab(self._card("ECL82P"), [], QMessageBox.No, monkeypatch)
        stands = {"Ua": 170, "Ug1": encode_ug1(-11.5), "Ug2": 170,
                  "Uh": encode_uh(6.3), "Ih": 0}
        tester.get_param = (                # type: ignore[attr-defined]
            lambda name, real=False: stands[name] if real else tester.sets[name])
        for anode in (2, 1):
            tester.sets["An"] = anode
            tab._read_all()
            assert tab.anode_group.checkedId() == anode


# ── the simulated tester ───────────────────────────────────────────────

@pytest.mark.usefixtures("no_waiting")
class TestOnTheSimulatedTester:
    """The whole way with the shipped card of the high-mu half of the
    ECC832: the selector stands on the first anode, as another tube left
    it, and the two systems of the simulated tube differ."""

    BALANCE = 0.8
    ENTRY = "ECC832_2"
    # the instrument reports hundredths of a milliamp; the model of a tube
    # that is cut off gives a current that is not zero, only beyond reach
    MEASURABLE_MA = 0.01

    def _measured(self, an: int) -> Tuple[float, List[int]]:
        """S as measured, and the anode under every voltage on the tube."""
        card = next(c for c in load_lamps() if c.tube_type == self.ENTRY)
        assert card.measuring_anode == 2
        session = SimulatorSession()
        session.configure(virtual_clock=True, settle_scale=FAST_SETTLE_SCALE)
        session.set_noise(False)
        session.insert(self.ENTRY, SpecimenSpec("two", anode_balance=self.BALANCE))
        link = quick_link(session)
        link.set_param("An", 1)
        warm_up(session, card.uh)
        device = session.device
        assert device is not None
        under_voltage: List[int] = []
        advance = device.advance

        def advance_and_note(seconds: float) -> None:
            advance(seconds)
            if device.currents_ma()[0] > self.MEASURABLE_MA:
                under_voltage.append(device.setpoint_raw("An"))

        device.advance = advance_and_note      # type: ignore[method-assign]
        config = AppConfig(srk_samples=1, srk_settle_s=0.0)
        settings = SrkController.build_settings(
            ZONE, config, CalibrationData(), False, 0.0, is_triode=True,
            an=an)
        worker = SrkWorker(link, settings)
        results: List[Any] = []
        failures: List[str] = []
        worker.finished_result.connect(results.append)
        worker.failed.connect(failures.append)
        worker.run()
        assert failures == [] and len(results) == 1
        return results[0][0]["s"], under_voltage

    @pytest.mark.timeout(60)
    def test_the_system_of_the_card_is_the_one_measured(self) -> None:
        asked, anodes = self._measured(an=2)
        left, stood = self._measured(an=0)
        # with the anode said, current flows on the second one only; left to
        # itself the tester measures the other system and nobody is told
        assert set(anodes) == {2} and set(stood) == {1}
        assert asked == pytest.approx(self.BALANCE * left, rel=0.02)
        # the high-mu system: about the 1.6 mA/V of its sheet, not the 2.2
        # of the other one at a bias where that one is wide open
        assert 0.8 < left < 2.4


def test_one_that_does_not_answer_is_not_said_to_be_on_it() -> None:
    """The panel keeps the anode it was last told of, and says that nobody
    has confirmed this one."""
    link = HoldsWhatItIsTold()
    reads = link.get_param

    def get_param(name: str, real: bool = False) -> int:
        if name == "An" and real:
            raise ValueError("no answer")
        return reads(name, real)

    link.get_param = get_param      # type: ignore[method-assign]
    said = _set_an_with_readback(link, 2)
    assert (said["confirmed"], said["requested_an"], said["actual_an"]) == (False, 2, None)
