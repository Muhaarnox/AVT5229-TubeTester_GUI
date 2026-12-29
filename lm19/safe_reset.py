"""Driving the tester's outputs to the safe state, and remembering the
outputs that did not get there.

The tester keeps its last setpoints: an output that a reset could not
reach stays live on the tube. So a reset goes through every output
whatever happens to the others, and says which ones it zeroed and which
it could not — a caller that shows the operator "reset" must be able to
show "not reset: Ua, Ug2" just as well.

The control grid is not zeroed: it goes to the cutoff bias, which shuts
the tube. Zero volts on it would open the tube fully.

The tester acknowledges nothing. It takes a command that came twice the
same and drops one with a spoiled byte without a word, and its protection
takes a voltage off by itself. Who has to know what stands on an output —
hands are on the leads, a figure is calibrated by it — asks for the
setpoint the tester holds (``holds``, ``bring``, ``lost``, a reset with
``confirm``). The answers have no checksum either: one that says otherwise
is not believed until it has been given twice, and an output is at rest
when two of them say so.

After a trip the tester keeps the error until somebody turns its knob, and
the anode trips no second time: whoever sends a voltage again puts it back
on a short (``bring`` asks first).

Which anode of the tube the supply feeds is a relay, and it obeys under
voltage as well: ``put_on_anode`` switches it with the voltages off.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import (
    Callable, Dict, Iterable, List, Optional, Protocol, Sequence,
    Tuple, cast,
)

from serial import SerialException

from lm19.protocol import (
    PARAM_AN,
    PARAM_ERRORS,
    PARAM_IH,
    PARAM_UA,
    PARAM_UG1,
    PARAM_UG2,
    PARAM_UH,
    WireTaken,
    encode_ug1,
)

log = logging.getLogger(__name__)

# ── module local constants ──

# The outputs by the names the protocol sets them with.
OUTPUT_SCREEN = PARAM_UG2
OUTPUT_GRID = PARAM_UG1
OUTPUT_ANODE = PARAM_UA
OUTPUT_HEATER_VOLTAGE = PARAM_UH
OUTPUT_HEATER_CURRENT = PARAM_IH

# Safe order: screen off, grid to the cutoff bias, anode off, then the
# heater (the firmware drives it through either channel, so both go).
HV_OUTPUTS: Tuple[str, ...] = (OUTPUT_SCREEN, OUTPUT_GRID, OUTPUT_ANODE)
HEATER_OUTPUTS: Tuple[str, ...] = (OUTPUT_HEATER_VOLTAGE,
                                   OUTPUT_HEATER_CURRENT)
ALL_OUTPUTS: Tuple[str, ...] = HV_OUTPUTS + HEATER_OUTPUTS
# The high voltages, in the order they go off.
VOLTAGES_ON_THE_TUBE: Tuple[str, ...] = (OUTPUT_SCREEN, OUTPUT_ANODE)
# What feeds the tube: none of it goes out over an error of the tester. (The
# grid feeds nothing: its bias shuts the tube, and goes out at any time.)
FEEDING_OUTPUTS: Tuple[str, ...] = VOLTAGES_ON_THE_TUBE + HEATER_OUTPUTS

# What an exchange with a port in trouble raises. Anything else is a
# mistake in the program and is not caught: it must show.
PORT_ERRORS = (OSError, ValueError, RuntimeError, SerialException)


# The tester keeps the grid as a threshold of its converter and answers with
# what that comes back to: up to 0.03 V off what it was told (hundredths of
# a volt here). The other setpoints come back as they were sent.
GRID_ANSWER_TOLERANCE = 10
# How often a command is sent that the tester does not take, and a question
# asked that it does not answer.
COMMAND_TRIES = 2
QUESTION_TRIES = 2
# ... for a voltage a button puts on: once. The thread of the window hears no
# other button meanwhile, the emergency stop among them, and a line that loses
# the answers is none to put a voltage on over.
QUESTION_TRIES_OF_A_BUTTON = 1
# How many answers there are to find two alike among.
_HELD_ASKED_AT_MOST = 4
# A supply that reads no more than this is off (volts), how long it may take
# to get there - it ramps down by 500 V a second - and how often it is read.
OFF_READS_V = 15
_OFF_WITHIN_S = 2.0
_READ_EVERY_S = 0.05


class _Writes(Protocol):
    def set_param(self, name: str, value: int) -> None: ...


class _Answers(_Writes, Protocol):
    def ask_setpoint(self, name: str) -> int: ...


class _Reads(_Answers, Protocol):
    def get_param(self, name: str, real: bool = False) -> int: ...


# The error register of the tester, by the name of the protocol.
ERRORS = PARAM_ERRORS


class NoAnswer(ValueError):
    """The tester does not say what it holds."""


class NotConfirmed(NoAnswer):
    """... of a command that has been sent: it may stand on the tube."""


class NotTaken(ValueError):
    """The tester does not hold what it was told to: *name*=*value*."""

    def __init__(self, name: str, value: int) -> None:
        super().__init__(f"the tester did not take {name}={value}")
        self.name, self.value = name, value


class StaysOn(ValueError):
    """A voltage that was taken off stands on: the anode is not switched
    under it."""


class ProtectionStands(ValueError):
    """The protection of the tester has tripped: its error register."""

    def __init__(self, error: int) -> None:
        super().__init__(f"the protection of the tester has tripped (Er={error})")
        self.error = error


def _asked(client: _Answers, name: str, tries: int = QUESTION_TRIES) -> int:
    """What the tester holds for a parameter; asked again when no answer
    came, or none that makes sense. (One given up for a command that cannot
    wait did not fail to come: nobody asks on.)"""
    said = ""
    for _ in range(tries):
        try:
            return client.ask_setpoint(name)
        except WireTaken:
            raise
        except ValueError as exc:
            said = str(exc)
    raise NoAnswer(said)


def _says(client: _Answers, name: str, value: int, tries: int) -> bool:
    """Whether one answer of the tester is that it holds *value* for an
    output."""
    tolerance = GRID_ANSWER_TOLERANCE if name == OUTPUT_GRID else 0
    return abs(_asked(client, name, tries) - value) <= tolerance


def holds(client: _Answers, name: str, value: int,
          tries: int = QUESTION_TRIES) -> bool:
    """Whether *value* is the setpoint the tester holds for an output. It
    takes two answers to say that it is not: one digit lost on the way makes
    90 of 290, and the page would call an output off that is live."""
    return any(_says(client, name, value, tries) for _ in range(2))


def rests(client: _Answers, name: str, value: int,
          tries: int = QUESTION_TRIES) -> bool:
    """... and whether an output is at rest, which takes two answers to say
    that it is: hands go on the leads then, and the same digit makes 0 of
    50. Of two that differ one was spoiled, and a third is asked for."""
    said = [_says(client, name, value, tries) for _ in range(2)]
    return all(said) or any(said) and _says(client, name, value, tries)


def held(client: _Answers, name: str) -> int:
    """The setpoint the tester holds for an output, said twice the same: an
    answer has no checksum, and a bias of -7.3 V that lost a digit is one of
    -0.73. ``NoAnswer`` - no two of a few agree."""
    said: List[int] = []
    for _ in range(_HELD_ASKED_AT_MOST):
        answer = _asked(client, name)
        if answer in said:
            return answer
        said.append(answer)
    raise NoAnswer(f"the tester says of {name}: {said}")


def _what_stands_on(client: _Answers, names: Iterable[str]) -> Dict[str, int]:
    """The setpoints the tester holds on these outputs, but for those that are
    off: asked of a tester nobody drives, before it is left to itself. An
    output counts as off when two answers say so; one that says nothing
    raises."""
    left: Dict[str, int] = {}
    for name in names:
        said = max(_asked(client, name) for _ in range(2))
        if said:
            left[name] = said
    return left


def voltages_left(client: _Answers) -> Dict[str, int]:
    """What stands on the anode and the screen, in volts."""
    return _what_stands_on(client, (OUTPUT_ANODE, OUTPUT_SCREEN))


def heater_left(client: _Answers) -> Dict[str, int]:
    """The heater the tester goes on feeding, as the wire carries it."""
    return _what_stands_on(client, HEATER_OUTPUTS)


def standing_error(client: _Answers, tries: int = QUESTION_TRIES) -> int:
    """The error register, an error in it named twice."""
    return _asked(client, ERRORS, tries) and _asked(client, ERRORS, tries)


def _refuse_after_a_trip(client: _Answers, tries: int) -> None:
    error = standing_error(client, tries)
    if error:
        raise ProtectionStands(error)


def bring(client: _Answers, name: str, value: int, *,
          tries: int = QUESTION_TRIES) -> None:
    """Put a setpoint on an output and make sure that the tester took it,
    sending it once more if it did not. Never over an error: one that is not
    there a moment later may have been taken off again by the protection,
    and one that is there may have been put back over a trip by the second
    copy of its own command. What does not get there raises one of
    ``PORT_ERRORS``; ``NotConfirmed`` says that it may have. A question is
    asked *tries* times."""
    _refuse_after_a_trip(client, tries)
    _tell_and_ask(client, name, value, tries, over_an_error=False)


def _tell_and_ask(client: _Answers, name: str, value: int, tries: int, *,
                  over_an_error: bool) -> None:
    """Send a setpoint until the tester says that it holds it: ``NotTaken`` -
    it does not, ``NotConfirmed`` - it does not say. Unless it may go
    *over_an_error*, a trip that shows after it is raised."""
    for _ in range(COMMAND_TRIES):
        client.set_param(name, value)
        try:
            taken = (holds if value else rests)(client, name, value, tries)
            if not over_an_error:
                _refuse_after_a_trip(client, tries)
        except (WireTaken, ProtectionStands):
            raise
        except PORT_ERRORS as exc:
            raise NotConfirmed(f"the tester does not say whether it took "
                               f"{name}={value}: {exc}") from exc
        if taken:
            return
    raise NotTaken(name, value)


def send_by_hand(client: _Answers, name: str, value: int) -> None:
    """A setpoint somebody has asked for with a button or a field, where
    nobody stands by to see whether it got there. What feeds the tube goes
    never over an error of the tester (``bring``); a bias and a zero go
    whatever error stands: they make a tube safe. Each is confirmed by the
    tester. A command with a byte spoiled on the way is dropped without a
    word: 250 V stayed on under a zero that was "written", and on a bias that
    had not come an EL84 stood at 25 W of 12."""
    if value and name in FEEDING_OUTPUTS:
        bring(client, name, value, tries=QUESTION_TRIES_OF_A_BUTTON)
    else:
        _tell_and_ask(client, name, value, QUESTION_TRIES_OF_A_BUTTON, over_an_error=True)


def put_whatever_stands(client: _Answers, name: str, value: int) -> None:
    """A setpoint that is sent before anything is asked, and confirmed after:
    for a heater that has to go back up. On a line that loses its answers the
    question before a command - is there an error? - brought nothing, and the
    command did not go out at all. (Whoever knows of a trip does not come
    here; over one nobody has read yet a heater goes, and trips again.)"""
    _tell_and_ask(client, name, value, QUESTION_TRIES_OF_A_BUTTON, over_an_error=True)


def take_off(client: _Answers, name: str, value: int = 0) -> None:
    """Send an output to rest, whatever error stands, until the tester shows
    it there."""
    for _ in range(COMMAND_TRIES):
        client.set_param(name, value)
        if rests(client, name, value):
            return
    raise NotTaken(name, value)


def leave_the_tube_unfed(client: _Answers, *, told: int = logging.WARNING) -> bool:
    """The screen and the anode to rest at the end of a run, or before a question
    that waits for its answer for as long as it takes. Both are told first,
    whatever becomes of the one before; then the tester is asked. Whether it has
    confirmed it: it may be deaf, or only unable to answer. What went wrong goes
    to the log at the level *told*."""
    for name in VOLTAGES_ON_THE_TUBE:
        try:
            client.set_param(name, 0)
        except PORT_ERRORS as exc:
            log.log(told, "%s was not told to rest: %s", name, exc)
    try:
        for name in VOLTAGES_ON_THE_TUBE:
            take_off(client, name)
    except PORT_ERRORS as exc:
        log.log(told, "Whether the tube is off is not known: %s", exc)
        return False
    return True


def take_the_voltage_off(client: _Reads, *,
                         stop: Optional[Callable[[], bool]] = None) -> bool:
    """Nothing on the anode and the screen, read and not only told: told to be
    off a moment ago, 250 V still stand at 190. Whether something stood there.
    Not waited for after a stop was asked for."""
    live = bool(voltages_left(client))
    if live:
        for name in VOLTAGES_ON_THE_TUBE:
            take_off(client, name)
    waited_s = 0.0
    while any(client.get_param(name, real=True) > OFF_READS_V
              for name in VOLTAGES_ON_THE_TUBE):
        if stop is not None and stop():
            break
        if waited_s >= _OFF_WITHIN_S:
            raise StaysOn("the voltage on the tube does not go off")
        time.sleep(_READ_EVERY_S)
        waited_s += _READ_EVERY_S
    return live


def put_on_anode(client: _Reads, anode: int, *,
                 stop: Optional[Callable[[], bool]] = None) -> bool:
    """Have the supply feed this anode of the tube. Under voltage the relay
    is not switched: it broke 250 V under load, and for that moment a pentode
    stood with its screen fed and no anode beside it. The screen and the
    anode are taken off first; whether that was needed is returned, for they
    stay off. Not switched after a stop was asked for.

    The tester is asked whether it has switched: with the command lost on the
    way the other half of a double triode was measured, and filed as this
    one; a pentode stood with 200 V on its screen and none on its anode. It
    takes two answers to say that it stands there already."""
    if rests(client, PARAM_AN, anode):
        client.set_param(PARAM_AN, anode)
        return False
    live = take_the_voltage_off(client, stop=stop)
    if live:
        log.info("The anode and the screen were taken off to switch to "
                 "anode %d", anode)
    if stop is not None and stop():
        return live
    _tell_and_ask(client, PARAM_AN, anode, QUESTION_TRIES, over_an_error=True)
    return live


def begin_on_anode(client: _Reads, anode: int, *,
                   stop: Optional[Callable[[], bool]] = None) -> None:
    """How a run begins: nothing stands on the tube, and the tester feeds this
    anode of it (0 - the one it stands on). What the Manual tab has left there
    is of no use to a run, and its way to a first point of its own led through
    it: 300 V on the screen of an ECL82, above 100 V of its anode, stood at
    four times its power for the 2.4 s its grid was given to close."""
    if voltages_left(client):
        take_the_voltage_off(client, stop=stop)
        log.info("The anode and the screen were taken off for a run to begin")
    if anode:
        put_on_anode(client, anode, stop=stop)


def lost(client: _Answers,
         put: Iterable[Tuple[str, int]]) -> Optional[str]:
    """The first of the outputs that no longer holds what was put on it."""
    return next((name for name, value in put
                 if not holds(client, name, value)), None)


@dataclass(frozen=True)
class ResetOutcome:
    """Which outputs a reset brought to the safe state and which it could
    not; an output the reset was not asked about is in neither."""
    zeroed: Tuple[str, ...] = ()
    failed: Tuple[str, ...] = ()

    @property
    def complete(self) -> bool:
        return not self.failed


def outputs_to_reset(reset_heater: bool,
                     order: Optional[Sequence[str]] = None) -> Tuple[str, ...]:
    """The outputs a reset goes through, in its order; the heater ones are
    left out when the heater is to stay on."""
    asked = tuple(order) if order else ALL_OUTPUTS
    if reset_heater:
        return asked
    return tuple(name for name in asked if name not in HEATER_OUTPUTS)


def at_rest(name: str, cutoff_bias_v: float) -> int:
    """What an output is told in the safe state."""
    return encode_ug1(cutoff_bias_v) if name == OUTPUT_GRID else 0


def zero_outputs(
    client: _Writes,
    cutoff_bias_v: float,
    *,
    reset_heater: bool = True,
    order: Optional[Sequence[str]] = None,
    after_grid: Optional[Callable[[], None]] = None,
    confirm: bool,
    told: int = logging.WARNING,
) -> ResetOutcome:
    """Bring the outputs to the safe state, every one of them attempted
    whatever happened to the ones before.

    ``after_grid`` is called once the cutoff bias has been commanded: the
    grid supply is slow, and a caller that can afford to wait lets the bias
    establish before the remaining outputs are sequenced.

    With ``confirm`` the client answers too, and the answers decide: an
    output counts as brought there when the tester says that it holds the
    value of rest. All of them are commanded first: none waits for an answer
    about another. Only an emergency stop goes without: it cannot wait, and
    a reset that asks comes right after it.

    ``told`` - how loud the log is of what does not get there. A reset that
    commands of the window push aside has not failed: ``WireTaken`` goes to
    whoever runs it, to begin it anew.
    """
    zeroed: List[str] = []
    failed: List[str] = []
    for name in outputs_to_reset(reset_heater, order):
        try:
            client.set_param(name, at_rest(name, cutoff_bias_v))
        except WireTaken:
            raise
        except PORT_ERRORS as exc:
            log.log(told, "Reset of %s failed: %s", name, exc)
            failed.append(name)
            continue
        zeroed.append(name)
        if name == OUTPUT_GRID and after_grid is not None:
            after_grid()
    if confirm:
        asked = outputs_to_reset(reset_heater, order)
        failed = _not_at_rest(cast(_Answers, client), [
            (name, at_rest(name, cutoff_bias_v)) for name in asked], told)
        zeroed = [name for name in asked if name not in failed]
    return ResetOutcome(zeroed=tuple(zeroed), failed=tuple(failed))


def _not_at_rest(client: _Answers, sent: Sequence[Tuple[str, int]], told: int) -> List[str]:
    """Of the outputs sent to rest, those the tester does not show there
    when told again. A tester that does not answer is not asked on: a second
    of waiting for each output would bring nothing."""
    doubtful: List[str] = []
    for position, (name, value) in enumerate(sent):
        try:
            taken = rests(client, name, value)
        except WireTaken:
            raise
        except PORT_ERRORS as exc:
            log.log(told, "The tester does not say what stands on %s: %s", name, exc)
            return doubtful + [left for left, _value in sent[position:]]
        if taken:
            continue
        try:
            take_off(client, name, value)
        except WireTaken:
            raise
        except PORT_ERRORS as exc:
            log.log(told, "Reset of %s did not get through: %s", name, exc)
            doubtful.append(name)
    return doubtful


def nothing_reset(reset_heater: bool,
                  order: Optional[Sequence[str]] = None) -> ResetOutcome:
    """The outcome of a reset that could not be attempted at all."""
    return ResetOutcome(failed=outputs_to_reset(reset_heater, order))


def left_live(by_preheat: bool) -> ResetOutcome:
    """The outputs a run leaves on the tester when it is given up without
    a reset: a preheat leaves the heater, anything else the high voltage
    (a test leaves its heater on too, but a warm heater is harmless)."""
    if by_preheat:
        return nothing_reset(True, HEATER_OUTPUTS)
    return nothing_reset(False)


def in_reset_order(names: Iterable[str]) -> Tuple[str, ...]:
    """The outputs named, each once, in the order a reset goes through
    them; a name a reset does not know comes after them, alphabetically —
    a list of outputs reads the same every time."""
    given = set(names)
    known = tuple(name for name in ALL_OUTPUTS if name in given)
    return known + tuple(sorted(given - set(known)))


def combined(earlier: ResetOutcome, later: ResetOutcome) -> ResetOutcome:
    """Where two resets, one after the other, left the outputs: the later
    one has the last word on every output it went through."""
    zeroed = (set(earlier.zeroed) - set(later.failed)) | set(later.zeroed)
    failed = (set(earlier.failed) - set(later.zeroed)) | set(later.failed)
    return ResetOutcome(zeroed=in_reset_order(zeroed),
                        failed=in_reset_order(failed))


class UnresetOutputs:
    """The outputs a reset was asked to bring to the safe state and could
    not: they stay named until a later reset reaches them."""

    def __init__(self) -> None:
        self._outcome = ResetOutcome()

    def note(self, outcome: ResetOutcome) -> None:
        self._outcome = combined(self._outcome, outcome)

    @property
    def names(self) -> Tuple[str, ...]:
        """In the order of a reset, so that the list reads the same every
        time."""
        return self._outcome.failed

    def __bool__(self) -> bool:
        return bool(self._outcome.failed)
