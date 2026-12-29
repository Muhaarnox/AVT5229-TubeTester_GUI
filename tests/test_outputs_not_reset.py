"""A reset goes through every output whatever happens to the others; the
outputs it could not reach stay named in the top row until a later reset
reaches them; a Manual write to a port in trouble is told, not raised.

The tester keeps its last setpoints. An output a reset did not reach is
live on the tube, and a status line the next message overwrites is no
warning of that.
"""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, cast

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox
from serial import SerialException

ROOT = Path(__file__).resolve().parents[1]

from app import workers
from app.hw_ownership import HW_BUSY_HEALTH, HW_BUSY_SCAN, HW_BUSY_SRK, HW_BUSY_TOKENS
from app.main_window import MainWindow
from app.manual_tab import ManualTab
from app.scan_controller import ScanController
from app.ui_theme import COLOR_ORANGE, connection_led_stylesheet
from lm19.app_config import AppConfig
from lm19.calibration import CalibrationData
from lm19.constants import SIMULATED_PORT
from lm19.protocol import LM19Serial, encode_ug1
from lm19.safe_reset import (
    ALL_OUTPUTS,
    COMMAND_TRIES,
    ERRORS,
    GRID_ANSWER_TOLERANCE,
    HEATER_OUTPUTS,
    HV_OUTPUTS,
    OUTPUT_ANODE,
    OUTPUT_GRID,
    OUTPUT_HEATER_CURRENT,
    OUTPUT_HEATER_VOLTAGE,
    OUTPUT_SCREEN,
    VOLTAGES_ON_THE_TUBE,
    NoAnswer,
    NotConfirmed,
    NotTaken,
    ProtectionStands,
    ResetOutcome,
    UnresetOutputs,
    bring,
    holds,
    lost,
    nothing_reset,
    outputs_to_reset,
    rests,
    standing_error,
    take_off,
    zero_outputs,
)
from lm19.simulator.faults import (
    COMM_FAULT_PORT_ERROR,
    UNTIL_CLEARED,
    FaultInjection,
)
from lm19.simulator.session import SimulatorSession
from lm19.simulator.tube import SPECIMEN_NOMINAL
from tests._fake_device import FreeWire
from tests._sim_rig import wait_for

CUTOFF_V = -24.0
CUTOFF_CODE = encode_ug1(CUTOFF_V)
ANODE_SELECTOR = "An"
_THREAD_WAIT_MS = 5000


class _Port(FreeWire):
    """A port that records what was written and fails the outputs it was
    told to fail."""

    def __init__(self, failing: Sequence[str] = (),
                 error: Exception = SerialException("port in trouble")) -> None:
        self.failing = set(failing)
        self.error = error
        self.open = True
        self.writes: List[Tuple[str, int]] = []
        self.keeps: Dict[str, int] = {
            OUTPUT_SCREEN: 240, OUTPUT_GRID: 730, OUTPUT_ANODE: 250,
            OUTPUT_HEATER_VOLTAGE: 63, OUTPUT_HEATER_CURRENT: 76, ERRORS: 0,
            ANODE_SELECTOR: 1}

    def is_open(self) -> bool:
        return self.open

    def close(self) -> None:
        self.open = False

    def stats(self) -> Tuple[int, int, None]:
        """Bytes sent and received and the time of the last answer, as
        the window asks after a reset."""
        return 0, 0, None

    def set_param(self, name: str, value: int) -> None:
        if name in self.failing:
            raise self.error
        self.writes.append((name, value))
        self.keeps[name] = value

    def ask_setpoint(self, name: str) -> int:
        return self.keeps[name]

    @property
    def written(self) -> List[str]:
        return [name for name, _value in self.writes]


class _Answering(_Port):
    """... as the tester does, with whatever goes wrong on the way. It
    acknowledges nothing: the commands it ``loses`` (which of them,
    counted from zero) are gone without a word. Nor has an answer a
    checksum: the ones it ``spoils`` (counted alike) come with another
    figure, or make no sense at all (``None``)."""

    #: how far off the grid comes back when it is asked for
    GRID_OFF = 3

    def __init__(self, loses: Sequence[int] = (), **more: Any) -> None:
        super().__init__(**more)
        self.loses = set(loses)
        self.asked: List[str] = []
        self.spoils: Dict[int, Optional[int]] = {}
        self.silent = False
        self.trouble: Exception = ValueError("Invalid response: ''")

    def set_param(self, name: str, value: int) -> None:
        held = self.keeps[name]
        super().set_param(name, value)
        if len(self.writes) - 1 in self.loses:
            self.keeps[name] = held

    def ask_setpoint(self, name: str) -> int:
        self.asked.append(name)
        number = len(self.asked) - 1
        if self.silent or self.spoils.get(number, 0) is None:
            raise self.trouble
        if number in self.spoils:
            return cast(int, self.spoils[number])
        return self.keeps[name] + (self.GRID_OFF if name == OUTPUT_GRID else 0)


class TestEveryOutputIsAttempted:

    def test_the_outputs_go_to_the_safe_state_in_the_safe_order(self) -> None:
        port = _Port()
        outcome = zero_outputs(port, CUTOFF_V, confirm=False)
        assert port.writes == [
            (OUTPUT_SCREEN, 0), (OUTPUT_GRID, CUTOFF_CODE), (OUTPUT_ANODE, 0),
            (OUTPUT_HEATER_VOLTAGE, 0), (OUTPUT_HEATER_CURRENT, 0)]
        assert outcome == ResetOutcome(zeroed=ALL_OUTPUTS, failed=())
        assert outcome.complete

    def test_the_grid_goes_to_the_cutoff_bias_and_not_to_zero(self) -> None:
        port = _Port()
        zero_outputs(port, -12.5, confirm=False)
        assert dict(port.writes)[OUTPUT_GRID] == encode_ug1(-12.5) != 0

    def test_a_heater_that_stays_on_is_not_written_to(self) -> None:
        port = _Port()
        outcome = zero_outputs(port, CUTOFF_V, reset_heater=False, confirm=False)
        assert tuple(port.written) == HV_OUTPUTS
        assert outcome == ResetOutcome(zeroed=HV_OUTPUTS, failed=())

    def test_a_write_that_fails_does_not_stop_the_ones_after_it(self) -> None:
        port = _Port(failing=[OUTPUT_SCREEN, OUTPUT_ANODE])
        outcome = zero_outputs(port, CUTOFF_V, confirm=False)
        assert port.written == [OUTPUT_GRID, OUTPUT_HEATER_VOLTAGE,
                                OUTPUT_HEATER_CURRENT]
        assert outcome.failed == (OUTPUT_SCREEN, OUTPUT_ANODE)
        assert outcome.zeroed == (OUTPUT_GRID, OUTPUT_HEATER_VOLTAGE,
                                  OUTPUT_HEATER_CURRENT)
        assert not outcome.complete

    @pytest.mark.parametrize("error", [
        SerialException("pulled cable"), RuntimeError("port is not open"),
        OSError("device gone"), ValueError("out of range")])
    def test_what_a_port_in_trouble_raises_is_an_output_not_reached(
            self, error: Exception) -> None:
        port = _Port(failing=ALL_OUTPUTS, error=error)
        assert zero_outputs(port, CUTOFF_V, confirm=False) == ResetOutcome(
            zeroed=(), failed=ALL_OUTPUTS)

    def test_a_mistake_of_the_program_is_not_swallowed(self) -> None:
        port = _Port(failing=[OUTPUT_GRID], error=TypeError("a bug"))
        with pytest.raises(TypeError):
            zero_outputs(port, CUTOFF_V, confirm=False)

    def test_the_wait_for_the_bias_comes_after_the_grid_and_before_the_anode(
            self) -> None:
        port = _Port()
        zero_outputs(port, CUTOFF_V, confirm=False,
                     after_grid=lambda: port.writes.append(("wait", 0)))
        assert port.written == [OUTPUT_SCREEN, OUTPUT_GRID, "wait",
                                OUTPUT_ANODE, OUTPUT_HEATER_VOLTAGE,
                                OUTPUT_HEATER_CURRENT]

    def test_a_grid_that_was_not_reached_is_not_waited_for(self) -> None:
        port = _Port(failing=[OUTPUT_GRID])
        waited: List[bool] = []
        zero_outputs(port, CUTOFF_V, after_grid=lambda: waited.append(True), confirm=False)
        assert waited == []

    def test_an_order_of_the_caller_is_kept(self) -> None:
        order = [OUTPUT_ANODE, OUTPUT_HEATER_CURRENT, OUTPUT_SCREEN]
        port = _Port()
        zero_outputs(port, CUTOFF_V, order=order, confirm=False)
        assert port.written == order
        assert outputs_to_reset(False, order) == (OUTPUT_ANODE, OUTPUT_SCREEN)

    def test_a_reset_that_could_not_be_attempted_reached_nothing(self) -> None:
        assert nothing_reset(True) == ResetOutcome(failed=ALL_OUTPUTS)
        assert nothing_reset(False) == ResetOutcome(failed=HV_OUTPUTS)
        assert set(ALL_OUTPUTS) - set(HV_OUTPUTS) == set(HEATER_OUTPUTS)


class TestACommandTheTesterHasConfirmed:
    """It acknowledges nothing, and drops a command with a spoiled byte
    without a word: what it holds has to be asked for."""

    def test_an_output_holds_what_the_tester_says(self) -> None:
        port = _Answering()
        assert holds(port, OUTPUT_ANODE, 250)
        assert not holds(port, OUTPUT_ANODE, 249)
        assert not holds(port, OUTPUT_ANODE, 251)
        assert port.writes == []

    @pytest.mark.parametrize("off, kept", (
        (-GRID_ANSWER_TOLERANCE - 1, False), (-GRID_ANSWER_TOLERANCE, True),
        (GRID_ANSWER_TOLERANCE, True), (GRID_ANSWER_TOLERANCE + 1, False)))
    def test_the_grid_comes_back_a_little_off(self, off: int,
                                              kept: bool) -> None:
        """The tester keeps the threshold of a converter for it: on the
        bench 2402 came back for 2400, and 6 for 3."""
        port = _Answering()
        answer = port.keeps[OUTPUT_GRID] + port.GRID_OFF
        assert holds(port, OUTPUT_GRID, answer + off) is kept
        assert rests(port, OUTPUT_GRID, answer + off) is kept
        # (nobody else may be off by one)
        assert not holds(port, OUTPUT_HEATER_VOLTAGE, 64)

    def test_one_that_was_taken_is_sent_once(self) -> None:
        port = _Answering()
        bring(port, OUTPUT_ANODE, 50)
        assert port.writes == [(OUTPUT_ANODE, 50)]
        assert port.asked == [ERRORS, OUTPUT_ANODE, ERRORS]

    def test_one_that_was_lost_is_sent_again(self) -> None:
        port = _Answering(loses=[0])
        bring(port, OUTPUT_ANODE, 50)
        assert port.writes == [(OUTPUT_ANODE, 50)] * 2
        assert port.keeps[OUTPUT_ANODE] == 50

    def test_one_that_does_not_get_through_is_told(self) -> None:
        port = _Answering(loses=range(9))
        with pytest.raises(NotTaken, match="did not take Ua=50"):
            bring(port, OUTPUT_ANODE, 50)
        assert len(port.writes) == COMMAND_TRIES

    def test_nothing_is_put_on_a_tester_that_is_silent(self) -> None:
        port = _Answering()
        port.silent = True
        with pytest.raises(NoAnswer, match="Invalid response"):
            bring(port, OUTPUT_ANODE, 50)
        assert port.writes == [] and port.asked == [ERRORS] * 2

    @pytest.mark.parametrize("tries", (1, 2))
    def test_a_command_that_went_out_may_stand(self, tries: int) -> None:
        """Its answers are lost: "not written" stood over 250 V."""
        port = _Answering()
        port.spoils = dict.fromkeys(range(1, 1 + tries))    # (the error answers)
        with pytest.raises(NotConfirmed, match="whether it took Ua=50"):
            bring(port, OUTPUT_ANODE, 50, tries=tries)
        assert port.keeps[OUTPUT_ANODE] == 50
        assert port.asked == [ERRORS, *[OUTPUT_ANODE] * tries]

    def test_so_it_may_where_the_port_fails_behind_it(self) -> None:
        port = _Answering()
        tell = port.set_param

        def set_param(name: str, value: int) -> None:
            tell(name, value)
            port.silent, port.trouble = True, SerialException("pulled out")

        port.set_param = set_param          # type: ignore[method-assign]
        with pytest.raises(NotConfirmed, match="pulled out"):
            bring(port, OUTPUT_ANODE, 50)

    def test_nothing_went_out_before_the_first_answer(self) -> None:
        port = _Answering()
        port.silent = True
        with pytest.raises(NoAnswer) as raised:
            bring(port, OUTPUT_ANODE, 50, tries=1)
        assert not isinstance(raised.value, NotConfirmed)
        assert port.writes == [] and port.asked == [ERRORS]

    @pytest.mark.parametrize("spoiled", (25, 0, 251, None))
    def test_one_answer_that_says_otherwise_is_not_believed(
            self, spoiled: Optional[int]) -> None:
        """A digit lost on the way made 25 of 250: a page called the anode
        off, and 250 V stood on it."""
        port = _Answering()
        port.spoils = {0: spoiled}
        assert holds(port, OUTPUT_ANODE, 250)
        assert port.asked == [OUTPUT_ANODE] * 2
        # (nor is the command sent again for it)
        port.asked.clear()
        port.spoils = {1: spoiled}
        bring(port, OUTPUT_ANODE, 250)
        assert port.writes == [(OUTPUT_ANODE, 250)]

    def test_two_of_them_are(self) -> None:
        port = _Answering()
        port.spoils = {0: 25, 1: 0}
        assert not holds(port, OUTPUT_ANODE, 250)

    def test_one_that_never_makes_sense_is_no_answer(self) -> None:
        """... and nobody says what stands there."""
        port = _Answering()
        port.spoils = {0: None, 1: None}
        with pytest.raises(NoAnswer, match="Invalid response"):
            holds(port, OUTPUT_ANODE, 250)

    def test_a_port_that_is_gone_is_not_asked_again(self) -> None:
        port = _Answering()
        port.silent, port.trouble = True, SerialException("pulled cable")
        with pytest.raises(SerialException):
            holds(port, OUTPUT_ANODE, 250)
        assert port.asked == [OUTPUT_ANODE]

    @pytest.mark.parametrize("stands, spoils, found", (
        (0, {}, 0), (8, {}, 8),
        # (an error that is none, and one a digit of which was lost)
        (0, {0: 8}, 0), (0, {0: None}, 0), (8, {0: None}, 8)))
    def test_an_error_stands_when_it_is_named_twice(
            self, stands: int, spoils: Dict[int, Optional[int]],
            found: int) -> None:
        port = _Answering()
        port.keeps[ERRORS], port.spoils = stands, spoils
        assert standing_error(port) == found
        assert set(port.asked) == {ERRORS} and port.writes == []

    def test_the_first_that_is_gone_is_named(self) -> None:
        """The protection of the tester takes a voltage off by itself."""
        port = _Answering()
        put = ((OUTPUT_SCREEN, 240), (OUTPUT_ANODE, 250),
               (OUTPUT_HEATER_VOLTAGE, 63))
        assert lost(port, put) is None and lost(port, ()) is None
        port.keeps.update({OUTPUT_ANODE: 0, OUTPUT_HEATER_VOLTAGE: 0})
        port.asked.clear()
        assert lost(port, put) == OUTPUT_ANODE
        assert port.asked == [OUTPUT_SCREEN, OUTPUT_ANODE, OUTPUT_ANODE]


class TestNothingIsPutOnOverATrip:
    """The tester keeps the error of a trip until its knob is turned, and
    the anode trips no second time: a voltage sent again stands on a
    short."""

    TRIPPED = 2

    def _tripping(self, at: int, loses: Sequence[int] = ()) -> _Answering:
        """... in the command number ``at``."""
        port = _Answering(loses=loses)
        tell = port.set_param

        def set_param(name: str, value: int) -> None:
            tell(name, value)
            if len(port.writes) - 1 == at:
                port.keeps.update({ERRORS: self.TRIPPED, OUTPUT_ANODE: 0,
                                   OUTPUT_SCREEN: 0})

        port.set_param = set_param          # type: ignore[method-assign]
        return port

    def test_while_its_error_stands(self) -> None:
        port = _Answering()
        port.keeps[ERRORS] = self.TRIPPED
        with pytest.raises(ProtectionStands) as raised:
            bring(port, OUTPUT_ANODE, 50)
        assert raised.value.error == self.TRIPPED
        assert port.writes == [] and port.keeps[OUTPUT_ANODE] == 250

    @pytest.mark.parametrize("at, loses", ((0, ()), (1, (0,))))
    def test_nor_again_after_one_in_the_command_itself(
            self, at: int, loses: Sequence[int]) -> None:
        """The output that is not there was taken off, not lost on the way;
        and the last command of all is no lost one either."""
        port = self._tripping(at, loses)
        with pytest.raises(ProtectionStands):
            bring(port, OUTPUT_ANODE, 50)
        assert len(port.writes) == at + 1 and port.keeps[OUTPUT_ANODE] == 0

    def test_one_put_back_by_its_own_command_is_told(self) -> None:
        """A command is two copies, and a trip may come between them: the
        output holds what it was told, and the error stands. (Who has sent
        it takes it off.)"""
        port = _Answering()
        tell = port.set_param

        def set_param(name: str, value: int) -> None:
            port.keeps[ERRORS] = self.TRIPPED
            tell(name, value)

        port.set_param = set_param          # type: ignore[method-assign]
        with pytest.raises(ProtectionStands):
            bring(port, OUTPUT_ANODE, 50)
        assert port.writes == [(OUTPUT_ANODE, 50)]
        assert port.keeps[OUTPUT_ANODE] == 50

    def test_an_output_is_taken_off_whatever_stands(self) -> None:
        port = _Answering(loses=[0])
        port.keeps[ERRORS] = self.TRIPPED
        take_off(port, OUTPUT_ANODE)
        assert port.writes == [(OUTPUT_ANODE, 0)] * 2
        assert zero_outputs(port, CUTOFF_V, confirm=True).complete
        assert ERRORS not in port.asked

    def test_it_is_off_when_two_answers_say_so(self) -> None:
        port = _Answering(loses=[0])
        port.spoils = {0: 0}                # (a digit of "50" is lost)
        take_off(port, OUTPUT_ANODE)
        assert port.writes == [(OUTPUT_ANODE, 0)] * 2
        assert port.keeps[OUTPUT_ANODE] == 0

    def test_one_that_cannot_be_taken_off_is_told(self) -> None:
        port = _Answering(loses=range(9))
        with pytest.raises(NotTaken, match="did not take Ua=0"):
            take_off(port, OUTPUT_ANODE)
        assert len(port.writes) == COMMAND_TRIES


class TestAResetTheTesterHasConfirmed:

    REST = {OUTPUT_SCREEN: 0, OUTPUT_GRID: CUTOFF_CODE, OUTPUT_ANODE: 0,
            OUTPUT_HEATER_VOLTAGE: 0, OUTPUT_HEATER_CURRENT: 0}

    @staticmethod
    def _at_rest(port: _Answering) -> Dict[str, int]:
        return {name: port.keeps[name] for name in ALL_OUTPUTS}

    def test_every_output_is_commanded_before_any_is_asked_for(self) -> None:
        port = _Answering()
        port.asked = port.writes            # (one record of both)
        outcome = zero_outputs(port, CUTOFF_V, confirm=True)
        assert outcome == ResetOutcome(zeroed=ALL_OUTPUTS)
        assert port.writes == [*self.REST.items(), *(
            name for name in ALL_OUTPUTS for _twice in range(2))]

    def test_nobody_is_asked_unless_it_is_wanted(self) -> None:
        port = _Answering(loses=range(9))
        assert zero_outputs(port, CUTOFF_V, confirm=False).complete
        assert port.asked == []

    @pytest.mark.parametrize("which", range(len(ALL_OUTPUTS)))
    def test_one_that_was_lost_is_sent_again(self, which: int) -> None:
        port = _Answering(loses=[which])
        assert zero_outputs(port, CUTOFF_V, confirm=True).complete
        assert self._at_rest(port) == self.REST
        assert len(port.writes) == len(ALL_OUTPUTS) + 1

    @pytest.mark.parametrize("which", range(len(ALL_OUTPUTS)))
    @pytest.mark.parametrize("spoiled", (0, 1))
    def test_one_answer_is_not_enough_to_call_it_at_rest(
            self, which: int, spoiled: int) -> None:
        """The command was lost, and of "Ua=50" a digit: "confirmed" stood
        over 50 V. (Either of the two answers.)"""
        port = _Answering(loses=[which])
        name = ALL_OUTPUTS[which]
        port.spoils = {2 * which + spoiled: self.REST[name]}
        assert zero_outputs(port, CUTOFF_V, confirm=True).complete
        assert self._at_rest(port) == self.REST
        assert port.writes[len(ALL_OUTPUTS):] == [(name, self.REST[name])]

    @pytest.mark.parametrize("name", ALL_OUTPUTS)
    def test_one_that_does_not_get_through_is_named_alone(
            self, name: str) -> None:
        port = _Answering()
        port.loses = set(range(99))
        for other in ALL_OUTPUTS:
            if other != name:
                port.keeps[other] = self.REST[other]
        assert zero_outputs(port, CUTOFF_V, confirm=True) == ResetOutcome(
            zeroed=tuple(one for one in ALL_OUTPUTS if one != name),
            failed=(name,))

    def test_a_write_that_failed_once_is_made_good(self) -> None:
        """(A glitch of the port, and it is there again.)"""
        port = _Answering(failing=[OUTPUT_SCREEN, OUTPUT_ANODE])
        outcome = zero_outputs(
            port, CUTOFF_V, confirm=True, after_grid=port.failing.clear)
        assert outcome.complete and self._at_rest(port) == self.REST

    def test_a_tester_that_does_not_answer_is_asked_of_one_output(
            self) -> None:
        """... and every output was commanded all the same: it may hear."""
        port = _Answering()
        port.silent = True
        assert zero_outputs(port, CUTOFF_V, confirm=True) == ResetOutcome(
            failed=ALL_OUTPUTS)
        assert self._at_rest(port) == self.REST
        assert port.asked == list(ALL_OUTPUTS[:1]) * 2

    @pytest.mark.parametrize("which", range(2 * len(ALL_OUTPUTS)))
    @pytest.mark.parametrize("spoiled", (9999, None))
    def test_one_spoiled_answer_costs_a_question(
            self, which: int, spoiled: Optional[int]) -> None:
        port = _Answering()
        port.spoils = {which: spoiled}
        assert zero_outputs(port, CUTOFF_V, confirm=True).complete
        assert port.writes[len(ALL_OUTPUTS):] == []
        assert len(port.asked) == 2 * len(ALL_OUTPUTS) + 1

    def test_two_of_them_a_command(self) -> None:
        """Two answers out of three say that it is not at rest: it is told
        again."""
        port = _Answering()
        port.spoils = {0: 9999, 1: 9999}
        assert zero_outputs(port, CUTOFF_V, confirm=True).complete
        name = ALL_OUTPUTS[0]
        assert port.writes[len(ALL_OUTPUTS):] == [(name, self.REST[name])]

    @pytest.mark.parametrize("answers, confirmed", ((1, 0), (2, 1), (5, 2)))
    def test_one_that_falls_silent_has_answered_for_the_ones_before(
            self, answers: int, confirmed: int) -> None:
        port = _Answering()
        answer = port.ask_setpoint

        def until_then(name: str) -> int:
            port.silent = len(port.asked) >= answers
            return answer(name)

        port.ask_setpoint = until_then      # type: ignore[method-assign]
        assert zero_outputs(port, CUTOFF_V, confirm=True) == ResetOutcome(
            zeroed=ALL_OUTPUTS[:confirmed], failed=ALL_OUTPUTS[confirmed:])

    def test_only_what_was_to_be_reset_is_asked_for(self) -> None:
        port = _Answering()
        outcome = zero_outputs(port, CUTOFF_V, reset_heater=False,
                               confirm=True)
        assert outcome == ResetOutcome(zeroed=HV_OUTPUTS)
        assert port.asked == [name for name in HV_OUTPUTS for _ in range(2)]
        order = [OUTPUT_ANODE, OUTPUT_SCREEN]
        port = _Answering(loses=range(9))
        assert zero_outputs(port, CUTOFF_V, order=order,
                            confirm=True).failed == tuple(order)

    def test_a_mistake_of_the_program_is_not_swallowed(self) -> None:
        port = _Answering()
        port.silent, port.trouble = True, AttributeError("a bug")
        with pytest.raises(AttributeError):
            zero_outputs(port, CUTOFF_V, confirm=True)


class TestOutputsNotReachedStayNamed:

    def test_they_are_named_in_the_order_of_a_reset(self) -> None:
        unreset = UnresetOutputs()
        assert not unreset
        unreset.note(ResetOutcome(zeroed=(OUTPUT_GRID,),
                                  failed=(OUTPUT_ANODE, OUTPUT_SCREEN)))
        assert unreset.names == (OUTPUT_SCREEN, OUTPUT_ANODE)
        assert unreset

    def test_a_later_reset_takes_away_only_what_it_reached(self) -> None:
        unreset = UnresetOutputs()
        unreset.note(nothing_reset(True))
        unreset.note(ResetOutcome(zeroed=HV_OUTPUTS))
        assert unreset.names == HEATER_OUTPUTS

    def test_another_output_that_fails_later_is_added(self) -> None:
        unreset = UnresetOutputs()
        unreset.note(ResetOutcome(failed=(OUTPUT_ANODE,)))
        unreset.note(ResetOutcome(zeroed=(OUTPUT_SCREEN,),
                                  failed=(OUTPUT_HEATER_VOLTAGE,)))
        assert unreset.names == (OUTPUT_ANODE, OUTPUT_HEATER_VOLTAGE)

    def test_a_reset_that_reached_everything_leaves_none(self) -> None:
        unreset = UnresetOutputs()
        unreset.note(nothing_reset(True))
        unreset.note(ResetOutcome(zeroed=ALL_OUTPUTS))
        assert unreset.names == ()
        assert not unreset


class TestTheResetWorkerTellsItsOutcome:

    @staticmethod
    def _run(port: _Port, **kwargs: Any) -> Tuple[List[Any], List[str]]:
        worker = workers.ResetWorker(port, ug1_value=CUTOFF_V,
                                     ug1_settle_s=0.0, **kwargs)
        told: List[Any] = []
        order: List[str] = []
        worker.outcome.connect(
            lambda outcome: (told.append(outcome), order.append("outcome")))
        worker.over.connect(lambda: order.append("over"))
        # (... and the outputs it names)
        worker.failed.connect(lambda message: order.append("failed" + message.partition(":")[2]))
        worker.run()
        return told, order

    def test_a_reset_that_got_through(self) -> None:
        told, order = self._run(_Port())
        assert told == [ResetOutcome(zeroed=ALL_OUTPUTS)]
        assert order == ["outcome", "over"]

    def test_a_reset_that_did_not(self) -> None:
        told, order = self._run(_Port(failing=[OUTPUT_SCREEN, OUTPUT_ANODE]))
        assert told == [ResetOutcome(
            zeroed=(OUTPUT_GRID, OUTPUT_HEATER_VOLTAGE, OUTPUT_HEATER_CURRENT),
            failed=(OUTPUT_SCREEN, OUTPUT_ANODE))]
        assert order == ["outcome", "failed Ug2, Ua", "over"]

    def test_the_heater_flag_and_the_bias_of_the_worker_are_used(self) -> None:
        port = _Port()
        told, _order = self._run(port, reset_heater=False)
        assert told == [ResetOutcome(zeroed=HV_OUTPUTS)]
        assert dict(port.writes)[OUTPUT_GRID] == CUTOFF_CODE

    def test_an_order_handed_to_it_is_kept(self) -> None:
        port = _Port()
        self._run(port, order=[OUTPUT_ANODE, OUTPUT_SCREEN])
        assert port.written == [OUTPUT_ANODE, OUTPUT_SCREEN]

    def test_the_bias_is_waited_for_as_long_as_configured(
            self, monkeypatch: pytest.MonkeyPatch) -> None:
        port = _Port()
        worker = workers.ResetWorker(port, ug1_value=CUTOFF_V,
                                     ug1_settle_s=0.25)
        slept: List[Tuple[int, List[str]]] = []
        monkeypatch.setattr(
            worker, "msleep",
            lambda ms: slept.append((ms, list(port.written))))
        worker._execute()
        assert slept == [(250, [OUTPUT_SCREEN, OUTPUT_GRID])]


class TestTheControllerPassesTheOutcomeOn:

    def test_what_the_worker_tells_reaches_the_listeners(
            self, qapp: QApplication) -> None:
        config = AppConfig()
        config.ug1_settle_s = 0.0
        controller = ScanController(config)
        told: List[Any] = []
        controller.reset_outcome.connect(told.append)
        port = _Port(failing=[OUTPUT_SCREEN])
        assert controller.reset_outputs(port, reset_heater=False) is None
        assert controller.reset_worker.wait(_THREAD_WAIT_MS)
        qapp.processEvents()
        assert told == [ResetOutcome(zeroed=(OUTPUT_GRID, OUTPUT_ANODE),
                                     failed=(OUTPUT_SCREEN,))]


@pytest.fixture
def window(window: MainWindow, monkeypatch: pytest.MonkeyPatch) -> MainWindow:
    shown: List[str] = []
    for kind in ("critical", "warning"):
        monkeypatch.setattr(QMessageBox, kind,
                            lambda _parent, _title, text, *rest, **more: shown.append(text))
    window.app_config.ug1_settle_s = 0.0
    window.dialogs_shown = shown
    return window


def _label_names(window: MainWindow) -> List[str]:
    """The outputs the warning of the top row names."""
    text = window.outputs_warning_label.text()
    return [name for name in ALL_OUTPUTS if name in text]


class TestTheWindowNamesTheOutputs:

    def test_nothing_is_shown_while_every_reset_got_through(
            self, window: MainWindow) -> None:
        assert window.outputs_warning_label.isHidden()
        window._note_reset_outcome(ResetOutcome(zeroed=ALL_OUTPUTS))
        assert window.outputs_warning_label.isHidden()

    def test_the_outputs_not_reached_are_named_and_stay(
            self, window: MainWindow) -> None:
        window._note_reset_outcome(ResetOutcome(
            zeroed=(OUTPUT_GRID,), failed=(OUTPUT_ANODE, OUTPUT_SCREEN)))
        assert not window.outputs_warning_label.isHidden()
        assert _label_names(window) == [OUTPUT_SCREEN, OUTPUT_ANODE]
        # the text of the status line next to it comes and goes; the
        # warning does not
        window._on_live_params_error("no answer")
        window._on_check_com_ok(0)
        assert _label_names(window) == [OUTPUT_SCREEN, OUTPUT_ANODE]

    def test_a_later_reset_that_gets_through_takes_the_warning_away(
            self, window: MainWindow) -> None:
        window._note_reset_outcome(nothing_reset(True))
        window._note_reset_outcome(ResetOutcome(zeroed=HV_OUTPUTS))
        assert _label_names(window) == list(HEATER_OUTPUTS)
        window._note_reset_outcome(ResetOutcome(zeroed=HEATER_OUTPUTS))
        assert window.outputs_warning_label.isHidden()
        assert window.outputs_warning_label.text() == ""

    @pytest.mark.parametrize("busy", [None, *sorted(HW_BUSY_TOKENS)])
    def test_a_heater_a_run_measures_by_is_not_one_left_on(
            self, window: MainWindow, monkeypatch: pytest.MonkeyPatch, busy: Optional[str]) -> None:
        """Named after a preheat that broke off, it stood in red through the whole
        of the scan that had switched it on itself. A heater nobody has driven
        since is what the word is about."""
        monkeypatch.setattr(window, "_hw_busy_reason", lambda exclude="": busy)
        window._note_reset_outcome(ResetOutcome(failed=ALL_OUTPUTS))
        for _look in range(2):                  # (the first of a heater nobody has looked at tells nothing)
            window._watch_the_heater(6.3, 0.76)
        assert _label_names(window) == [name for name in ALL_OUTPUTS if name not in HEATER_OUTPUTS
                                        or busy not in (HW_BUSY_SCAN, HW_BUSY_SRK, HW_BUSY_HEALTH)]

    @pytest.mark.parametrize("name", HEATER_OUTPUTS)
    def test_nor_is_one_put_on_by_hand(self, window: MainWindow, name: str) -> None:
        window._note_reset_outcome(ResetOutcome(failed=ALL_OUTPUTS))
        window._on_written(name, 0)
        assert _label_names(window) == list(ALL_OUTPUTS)
        window._on_written(name, 630)
        assert _label_names(window) == [name for name in ALL_OUTPUTS if name not in HEATER_OUTPUTS]

    def test_it_stands_beside_the_button_that_resets(
            self, window: MainWindow) -> None:
        row = window.top_status_bar.layout()
        widgets = [row.itemAt(index).widget() for index in range(row.count())]
        assert (widgets.index(window.outputs_warning_label)
                == widgets.index(window.reset_all_btn) + 1)
        assert window.outputs_warning_label.toolTip()

    def test_a_reset_after_a_run_that_does_not_get_through(
            self, window: MainWindow, qapp: QApplication) -> None:
        window.conn_mgr._client = _Port(failing=[OUTPUT_ANODE, OUTPUT_SCREEN])
        window._reset_outputs_after_scan(reset_heater=True)
        assert window.scan_ctrl.reset_worker.wait(_THREAD_WAIT_MS)
        qapp.processEvents()
        assert _label_names(window) == [OUTPUT_SCREEN, OUTPUT_ANODE]
        # no dialog comes with it: the operator presses the reset again
        assert window.dialogs_shown == []
        window.conn_mgr._client = _Port()
        window._reset_outputs_after_scan(reset_heater=True)
        assert window.scan_ctrl.reset_worker.wait(_THREAD_WAIT_MS)
        qapp.processEvents()
        assert window.outputs_warning_label.isHidden()

    def test_a_reset_on_a_closed_port_reached_none_of_what_was_asked(
            self, window: MainWindow) -> None:
        window.conn_mgr._client = None
        window._reset_outputs_after_scan(reset_heater=False)
        assert _label_names(window) == list(HV_OUTPUTS)
        assert len(window.dialogs_shown) == 1

    def test_an_emergency_stop_that_does_not_get_through(
            self, window: MainWindow) -> None:
        window.conn_mgr._client = _Port(failing=[OUTPUT_ANODE])
        assert window._emergency_zero_outputs(confirm=False) == [OUTPUT_ANODE]
        assert _label_names(window) == [OUTPUT_ANODE]
        window.conn_mgr._client = _Port()
        assert window._emergency_zero_outputs(reset_heater=False, confirm=False) == []
        assert window.outputs_warning_label.isHidden()

    def test_the_emergency_stop_keeps_the_heater_when_told(
            self, window: MainWindow) -> None:
        port = _Port()
        window.conn_mgr._client = port
        window._emergency_zero_outputs(reset_heater=False, confirm=False)
        assert tuple(port.written) == HV_OUTPUTS
        assert dict(port.writes)[OUTPUT_GRID] == encode_ug1(
            window.app_config.ug1_after_stop)

    def test_a_manual_write_that_failed_is_told_in_the_status_line(
            self, window: MainWindow) -> None:
        window._on_write_failed(OUTPUT_ANODE, OSError("pulled cable"))
        text = window.status_label.text()
        assert OUTPUT_ANODE in text and "pulled cable" in text
        assert window.conn_led.styleSheet() == connection_led_stylesheet(
            COLOR_ORANGE)

    def test_the_manual_tab_reports_to_the_window(
            self, window: MainWindow) -> None:
        port = _Port(failing=ALL_OUTPUTS)
        window.conn_mgr._client = port
        window.manual_tab._reset_all()
        assert _label_names(window) == list(ALL_OUTPUTS)
        window.manual_tab._set_ua()
        assert OUTPUT_ANODE in window.status_label.text()
        assert window.dialogs_shown == []


def _manual_tab(port: Any, reset_told: List[Any],
                writes_told: List[Tuple[str, str]]) -> ManualTab:
    return ManualTab(
        get_client=lambda: port,
        get_app_config=lambda: AppConfig(),
        get_calibration=lambda: CalibrationData(),
        get_write_locked=lambda: False,
        on_add_to_main_plot=lambda points: None,
        on_reset_outcome=reset_told.append,
        on_write_failed=lambda channel, why: writes_told.append(
            (channel, str(why))), get_hw_busy=lambda: None)


class TestTheManualTab:

    @pytest.fixture
    def told(self) -> Tuple[List[Any], List[Tuple[str, str]]]:
        return [], []

    def test_reset_all_goes_to_the_end_and_says_what_it_reached(
            self, qapp: QApplication, told: Tuple[List, List]) -> None:
        port = _Port(failing=[OUTPUT_SCREEN, OUTPUT_HEATER_VOLTAGE])
        tab = _manual_tab(port, *told)
        tab._reset_all()
        assert port.written == [OUTPUT_GRID, OUTPUT_ANODE,
                                OUTPUT_HEATER_CURRENT]
        assert told[0] == [ResetOutcome(
            zeroed=(OUTPUT_GRID, OUTPUT_ANODE, OUTPUT_HEATER_CURRENT),
            failed=(OUTPUT_SCREEN, OUTPUT_HEATER_VOLTAGE))]
        assert dict(port.writes)[OUTPUT_GRID] == encode_ug1(
            AppConfig().ug1_after_stop)

    def test_reset_hv_leaves_the_heater_alone(
            self, qapp: QApplication, told: Tuple[List, List]) -> None:
        port = _Port(failing=[OUTPUT_GRID])
        tab = _manual_tab(port, *told)
        tab._reset_hv()
        assert port.written == [OUTPUT_SCREEN, OUTPUT_ANODE]
        assert told[0] == [ResetOutcome(
            zeroed=(OUTPUT_SCREEN, OUTPUT_ANODE), failed=(OUTPUT_GRID,))]

    @pytest.mark.parametrize("handler, channel", [
        ("_set_an", ANODE_SELECTOR), ("_set_ua", OUTPUT_ANODE),
        ("_set_ug1", OUTPUT_GRID), ("_set_ug2", OUTPUT_SCREEN),
        ("_set_uh", OUTPUT_HEATER_VOLTAGE),
        ("_set_ih", OUTPUT_HEATER_CURRENT)])
    def test_a_set_button_on_a_port_in_trouble_tells_and_does_not_raise(
            self, qapp: QApplication, told: Tuple[List, List],
            handler: str, channel: str) -> None:
        port = _Port(failing=[channel], error=SerialException("pulled cable"))
        tab = _manual_tab(port, *told)
        tab.uh_spin.setValue(6.3)
        tab.ih_spin.setValue(0.3)
        getattr(tab, handler)()
        assert told[1] == [(channel, "pulled cable")]
        # what would have followed the failed write was not sent (a voltage
        # is led to the anode of the switch before it)
        assert port.writes == (
            [(ANODE_SELECTOR, 1)] if channel in VOLTAGES_ON_THE_TUBE else [])

    @pytest.mark.parametrize("handler", ["_set_uh", "_set_ih"])
    @pytest.mark.parametrize("failing", [OUTPUT_HEATER_VOLTAGE, OUTPUT_HEATER_CURRENT])
    def test_a_heater_whose_channel_did_not_answer_is_not_called_off(
            self, qapp: QApplication, told: Tuple[List, List],
            handler: str, failing: str) -> None:
        """The field at zero, "Set": both channels or nothing is said."""
        def press(port: _Port) -> None:
            tab = _manual_tab(port, *told)
            tab.uh_spin.setValue(0.0)
            tab.ih_spin.setValue(0.0)
            getattr(tab, handler)()

        press(_Port(failing=[failing], error=SerialException("pulled cable")))
        assert told == ([], [(failing, "pulled cable")])
        press(_Port())
        assert told[0] == [ResetOutcome(
            zeroed=(OUTPUT_HEATER_VOLTAGE, OUTPUT_HEATER_CURRENT))]

    def test_a_set_button_on_a_healthy_port_tells_nothing(
            self, qapp: QApplication, told: Tuple[List, List]) -> None:
        port = _Port()
        tab = _manual_tab(port, *told)
        tab._set_uh()
        assert port.written == [OUTPUT_HEATER_VOLTAGE, OUTPUT_HEATER_CURRENT]
        assert dict(port.writes)[OUTPUT_HEATER_CURRENT] == 0
        assert told == ([], [])

    def test_apply_all_stops_at_the_write_that_did_not_get_through(
            self, qapp: QApplication, told: Tuple[List, List],
            monkeypatch: pytest.MonkeyPatch) -> None:
        port = _Port(failing=[OUTPUT_GRID])
        tab = _manual_tab(port, *told)
        monkeypatch.setattr(tab, "_heater_ready_or_confirmed",
                            lambda client: True)
        tab._apply_all()
        # the drop of the high voltage, the selector and the heater pair
        # got through; the grid did not, and the anode and the screen
        # planned on top of it were not commanded
        assert port.written[:3] == [OUTPUT_SCREEN, OUTPUT_ANODE, ANODE_SELECTOR]
        assert set(port.written[3:]) == {OUTPUT_HEATER_VOLTAGE, OUTPUT_HEATER_CURRENT}
        assert [value for name, value in port.writes
                if name in (OUTPUT_SCREEN, OUTPUT_ANODE)] == [0, 0]
        assert [channel for channel, _why in told[1]] == [OUTPUT_GRID]

    def test_no_write_of_the_tab_goes_past_the_one_that_tells(self) -> None:
        """Whatever the module sends goes out of ``_write``: a button added
        later cannot raise out of its slot."""
        tree = ast.parse((ROOT / "app" / "manual_tab.py").read_text(
            encoding="utf-8"))
        owners = []
        for function in ast.walk(tree):
            if not isinstance(function, ast.FunctionDef):
                continue
            for node in ast.walk(function):
                if (isinstance(node, ast.Call)
                        and getattr(node.func, "attr", getattr(node.func, "id", ""))
                        in ("set_param", "bring", "send_by_hand")):
                    owners.append(function.name)
        assert owners == ["_write"]


class TestOnTheSimulatedTester:
    """The port of the simulated instrument fails the way a disturbed
    cable does, and then answers again."""

    @pytest.fixture
    def link(self) -> LM19Serial:
        session = SimulatorSession()
        session.insert("EL84", SPECIMEN_NOMINAL)
        made = LM19Serial(SIMULATED_PORT)
        made.ser = session.open_port()
        made.session = session
        made.set_param(OUTPUT_ANODE, 200)
        made.set_param(OUTPUT_SCREEN, 150)
        return made

    @staticmethod
    def _port_fails(link: LM19Serial, fails: bool) -> None:
        link.session.set_faults(
            FaultInjection(comm_fault=COMM_FAULT_PORT_ERROR,
                           comm_remaining=UNTIL_CLEARED)
            if fails else FaultInjection())

    def test_the_tube_stays_under_its_setpoints_and_the_window_says_so(
            self, window: MainWindow, link: LM19Serial) -> None:
        window.conn_mgr._client = link
        self._port_fails(link, True)
        window.manual_tab._reset_all()
        assert _label_names(window) == list(ALL_OUTPUTS)
        self._port_fails(link, False)
        # the link is back and nothing was sent by itself: the tester
        # still holds what it was left with
        assert link.get_param(OUTPUT_ANODE) == 200
        assert link.get_param(OUTPUT_SCREEN) == 150
        assert _label_names(window) == list(ALL_OUTPUTS)

        window.manual_tab._reset_all()
        assert window.outputs_warning_label.isHidden()
        assert link.get_param(OUTPUT_ANODE) == 0
        assert link.get_param(OUTPUT_SCREEN) == 0
        assert link.get_param(OUTPUT_GRID) == pytest.approx(
            encode_ug1(window.app_config.ug1_after_stop), abs=GRID_ANSWER_TOLERANCE)

    def test_the_emergency_stop_on_a_failing_port_goes_on_till_it_is_done(
            self, window: MainWindow, link: LM19Serial) -> None:
        window.conn_mgr._client = link
        self._port_fails(link, True)
        window._on_reset_all_clicked()
        assert _label_names(window) == list(ALL_OUTPUTS)
        assert link.session.device._setpoint[OUTPUT_ANODE] == 200
        self._port_fails(link, False)
        wait_for(lambda: window.outputs_warning_label.isHidden(), 10.0)
        assert link.get_param(OUTPUT_ANODE) == 0
        assert not window._second_pass_timer.isActive()
