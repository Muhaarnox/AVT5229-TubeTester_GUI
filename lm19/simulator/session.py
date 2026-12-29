"""The one virtual tester of this process.

The application opens a port by name, so the simulated instrument has to
exist before the port is opened and outlive every reconnect: what is in the
socket is changed in the socket, not by picking a different port. This
module holds that instrument and is the only thing both the transport and
the user interface talk to.
"""
from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING, List, Optional, Union

from lm19.simulator.device import (
    DeviceLimits,
    DeviceState,
    ReadError,
    VirtualDevice,
)
from lm19.simulator.faults import FaultInjection
from lm19.simulator.occupant import SocketOccupant, VirtualResistor
from lm19.simulator.protocol_sim import VirtualClock, VirtualTesterPort
from lm19.simulator.tube import (
    SPECIMEN_NOMINAL,
    SpecimenSpec,
    VirtualTube,
    available_models,
    resolve_specimen,
    simulated_tube_types,
    standard_specimens,
)

if TYPE_CHECKING:
    from lm19.config import LampConfig

log = logging.getLogger(__name__)


class SimulatorSession:
    """State of the simulated instrument, shared by the port and the UI."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._device: Optional[VirtualDevice] = None
        self._port: Optional[VirtualTesterPort] = None
        self._tube_type: Optional[str] = None
        self._specimen: SpecimenSpec = resolve_specimen(SPECIMEN_NOMINAL)
        self._resistor: Optional[VirtualResistor] = None
        self._noise: bool = True
        self._ideal: bool = False
        self._read_error: ReadError = ReadError()
        self._faults: FaultInjection = FaultInjection()
        self._limits: Optional[DeviceLimits] = None
        self._time_scale: float = 1.0
        self._virtual_clock: bool = False
        self._clock: Optional[VirtualClock] = None
        self._settle_scale: float = 1.0
        self._lamps: Optional[List[LampConfig]] = None
        self._model_type: Optional[str] = None

    # ── transport ────────────────────────────────────────────────────────

    def configure(self, *, time_scale: Optional[float] = None,
                  virtual_clock: Optional[bool] = None,
                  settle_scale: Optional[float] = None,
                  clock: Optional[VirtualClock] = None) -> None:
        """Set how fast simulated time runs.

        ``settle_scale`` below one makes the instrument itself that much
        faster — its supplies, its frames, its line, the cathode of its tube —
        and ``time_scale`` above one makes its time run faster than the clock.
        Either takes effect at once, on an instrument that is running and the
        port that is open. A change of the *clock* is one of the port: it
        begins with the next one, on an instrument switched on anew.

        ``virtual_clock`` replaces the wall clock with one advanced per port
        operation, which is what automated runs want: deterministic and as
        fast as the application itself can go. ``clock`` hands in a clock to
        use instead of a fresh one, so a caller that also drives the
        application's own waits can keep both on the same timebase.
        """
        with self._lock:
            if time_scale is not None:
                self._time_scale = time_scale
            if settle_scale is not None:
                self._settle_scale = settle_scale
            ran_on = (self._virtual_clock, self._clock)
            if clock is not None:
                self._clock = clock
                self._virtual_clock = True
            if virtual_clock is not None:
                self._virtual_clock = virtual_clock
                if not virtual_clock:
                    self._clock = None
            if (self._virtual_clock, self._clock) != ran_on:
                self._port = self._device = None
                return
            if self._device is not None:
                self._device.set_settle_scale(self._settle_scale)
            if self._port is not None:
                self._port.set_pace(self._time_scale, self._settle_scale)

    def reset(self) -> None:
        """Forget the instrument entirely — for tests that need a clean one."""
        with self._lock:
            self._device = None
            self._port = None
            self._tube_type = None
            self._specimen = resolve_specimen(SPECIMEN_NOMINAL)
            self._resistor = None
            self._noise = True
            self._ideal = False
            self._read_error = ReadError()
            self._faults = FaultInjection()
            self._limits = None
            self._time_scale = 1.0
            self._virtual_clock = False
            self._clock = None
            self._settle_scale = 1.0
            self._model_type = None

    def open_port(self) -> VirtualTesterPort:
        """The port the application reads and writes.

        The instrument outlives the port: disconnecting and connecting again
        gets a fresh port onto the same tester, which keeps what is in the
        socket, where the setpoints were left and — above all — the error
        register, since only a power cycle clears that. Rebuilding the
        instrument on every reconnect would quietly undo a protection trip
        and empty the socket.
        """
        with self._lock:
            if self._device is None:
                self._device = VirtualDevice(self._build_occupant(),
                                             limits=self._limits,
                                             read_error=self._read_error,
                                             faults=self._faults,
                                             noise=self._noise,
                                             ideal=self._ideal,
                                             settle_scale=self._settle_scale)
            if self._port is None or not self._port.is_open:
                clock = None
                if self._virtual_clock:
                    clock = self._clock or VirtualClock()
                    self._clock = clock
                self._port = VirtualTesterPort(self._device,
                                               time_scale=self._time_scale,
                                               line_scale=self._settle_scale,
                                               clock=clock)
            return self._port

    @property
    def port_is_open(self) -> bool:
        """An application is connected to the instrument."""
        port = self._port
        return port is not None and port.is_open

    # ── socket ───────────────────────────────────────────────────────────

    def insert(self, tube_type: Optional[str],
               specimen: Union[str, SpecimenSpec] = SPECIMEN_NOMINAL,
               model_type: Optional[str] = None) -> None:
        """Put a tube in the socket; ``None`` empties it.

        ``specimen`` is either one of the presets by name or a specification
        of its own, which is how a population of individually different
        tubes is built. Takes effect at once when the instrument is already
        running, so the user interface does not have to reconnect.
        """
        with self._lock:
            self._tube_type = tube_type
            self._specimen = resolve_specimen(specimen)
            self._model_type = model_type
            self._resistor = None
            self._refresh_socket()

    def insert_resistor(self, ohms: float, watts: float, *,
                        drift_per_w: float = 0.0) -> None:
        """Put a resistor in the socket, the way a current calibration wants.

        The wizard's current pages are built around a resistor and an
        external voltmeter, and they say the socket must hold no tube: a
        non-linear load cannot calibrate a current channel.
        """
        with self._lock:
            self._tube_type = None
            self._resistor = VirtualResistor(ohms, watts,
                                             drift_per_w=drift_per_w)
            self._refresh_socket()

    def empty_socket(self) -> None:
        """Take out whatever is in the socket."""
        with self._lock:
            self._tube_type = None
            self._resistor = None
            self._refresh_socket()

    @property
    def tube_type(self) -> Optional[str]:
        return self._tube_type

    @property
    def specimen(self) -> SpecimenSpec:
        return self._specimen

    @property
    def specimen_id(self) -> str:
        return self._specimen.specimen_id

    @property
    def resistor(self) -> Optional[VirtualResistor]:
        """The resistor in the socket, or ``None`` when it holds none."""
        return self._resistor

    @property
    def model_type(self) -> Optional[str]:
        """Model named in the panel, or ``None`` for the best available."""
        return self._model_type

    @staticmethod
    def models_for(tube_type: str) -> List[str]:
        return available_models(tube_type)

    # ── settings the user interface offers ───────────────────────────────

    def set_noise(self, enabled: bool) -> None:
        with self._lock:
            self._noise = enabled
            if self._device is not None:
                self._device.set_noise(enabled)

    @property
    def noise(self) -> bool:
        return self._noise

    def set_ideal(self, ideal: bool) -> None:
        """An instrument that stands exactly where it is told and answers
        with what is there, or one that works as the real one does."""
        with self._lock:
            self._ideal = ideal
            if self._device is not None:
                self._device.set_ideal(ideal)

    @property
    def ideal(self) -> bool:
        return self._ideal

    @property
    def settle_scale(self) -> float:
        return self._settle_scale

    @property
    def virtual_clock(self) -> bool:
        return self._virtual_clock

    @property
    def clock(self) -> Optional[VirtualClock]:
        """The simulated clock in use, or ``None`` on the wall clock."""
        return self._clock

    @property
    def time_scale(self) -> float:
        return self._time_scale

    def set_read_error(self, error: ReadError) -> None:
        """Spoil the measuring path, for the calibration wizard to find."""
        with self._lock:
            self._read_error = error
            if self._device is not None:
                self._device.set_read_error(error)

    @property
    def read_error(self) -> ReadError:
        return self._read_error

    def set_faults(self, faults: FaultInjection) -> None:
        """Tell the instrument what to get wrong."""
        with self._lock:
            self._faults = faults
            if self._device is not None:
                self._device.set_faults(faults)

    @property
    def faults(self) -> FaultInjection:
        return self._faults

    def set_limits(self, limits: Optional[DeviceLimits]) -> None:
        """Override the trip levels; ``None`` restores the configured ones."""
        with self._lock:
            self._limits = limits
            if self._device is not None:
                self._device.set_limits(limits or DeviceLimits.from_config())

    @property
    def limits(self) -> DeviceLimits:
        """Trip levels in force — the override, or what the config says."""
        if self._limits is not None:
            return self._limits
        if self._device is not None:
            return self._device.limits
        return DeviceLimits.from_config()

    def turn_the_knob(self) -> bool:
        """Turn the knob on the front, which takes the error of a protection
        off once the instrument has switched everything off. Whether it was
        heeded."""
        with self._lock:
            return self._device is not None and self._device.turn_the_knob()

    def restart_device(self) -> None:
        """Power cycle: every output at rest, the error forgotten."""
        with self._lock:
            if self._device is not None:
                self._device.restart()

    def raise_error(self, flags: int) -> None:
        """Inject protection flags the operating point would not produce."""
        with self._lock:
            if self._device is not None:
                self._device.raise_error(flags)

    @property
    def device(self) -> Optional[VirtualDevice]:
        """The running instrument, or ``None`` before the port is opened."""
        return self._device

    # ── what the panel shows ─────────────────────────────────────────────

    def state(self) -> Optional[DeviceState]:
        """Present state of the instrument, or ``None`` if it is not running."""
        device = self._device
        return device.state() if device is not None else None

    def wire_log(self) -> List[str]:
        """The last exchanges on the wire, oldest first."""
        port = self._port
        return port.wire_log() if port is not None else []

    def clear_wire_log(self) -> None:
        port = self._port
        if port is not None:
            port.clear_wire_log()

    @property
    def exchanges(self) -> int:
        """Commands the instrument has answered since it was built."""
        port = self._port
        return port.exchanges if port is not None else 0

    @property
    def socket_label(self) -> str:
        """One line naming what is in the socket; empty when it holds nothing."""
        occupant = self._device.occupant if self._device is not None else None
        return occupant.label if occupant is not None else ""

    # ── catalogue for the user interface ─────────────────────────────────

    def available_types(self) -> List[str]:
        """The tubes the socket can hold, by their names in the reference."""
        return simulated_tube_types(self._catalogue())

    @staticmethod
    def available_specimens() -> List[SpecimenSpec]:
        return standard_specimens()

    # ── internals ────────────────────────────────────────────────────────

    def _catalogue(self) -> List[LampConfig]:
        """The lamp catalogue, read once.

        A tube built without it falls back to a placeholder operating point,
        and its emission ceiling then has nothing to do with the type — the
        tube comes out emission-limited at every bias.
        """
        if self._lamps is None:
            from lm19.config import load_lamps

            self._lamps = load_lamps()
        return self._lamps

    def _refresh_socket(self) -> None:
        """Hand the running instrument whatever the socket now holds."""
        if self._device is not None:
            self._device.insert(self._build_occupant())

    def _build_occupant(self) -> Optional[SocketOccupant]:
        if self._resistor is not None:
            return self._resistor
        if not self._tube_type:
            return None
        try:
            return VirtualTube(self._tube_type, self._specimen,
                               self._catalogue(), self._model_type)
        except Exception as exc:                       # noqa: BLE001 - reported
            log.warning("simulator: cannot build %s/%s: %s",
                        self._tube_type, self._specimen.specimen_id, exc)
            return None


# One simulated instrument per process, like the one tester on the bench.
session = SimulatorSession()
