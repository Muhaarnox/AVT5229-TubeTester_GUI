"""What can sit in the simulated instrument's socket.

A tube is the obvious occupant, but not the only one the application
expects: the current pages of the calibration wizard are built around a
resistor and an external voltmeter, and they say in so many words that the
socket must be empty of tubes — a non-linear load cannot calibrate a
current channel. So the socket takes either.

Both kinds answer the same question, "what current flows at these
electrode voltages", which is all the device asks of its socket.
"""
from __future__ import annotations

import logging
import math
from typing import Protocol, Tuple, runtime_checkable

from lm19.simulator import constants as sim
from lm19.constants import MA_PER_A, OHM_PER_KOHM

log = logging.getLogger(__name__)

# Identity stored with a measurement taken on a resistor. It is not a tube,
# and a measurement file that claimed otherwise would be a forgery.
RESISTOR_LAMP_ID = "R"

# A resistor within this of what it dissipates does not warm any more.
_WARM_ENOUGH_W = 0.005


@runtime_checkable
class SocketOccupant(Protocol):
    """Whatever the socket holds, seen from the instrument's side."""

    @property
    def label(self) -> str:
        """One line naming what is in the socket, for the panel."""

    @property
    def lamp_id(self) -> str:
        """Identity the application will store with a measurement."""

    @property
    def has_heater(self) -> bool:
        """Whether there is a heater to feed."""

    @property
    def cathode_lag_s(self) -> float:
        """How far its cathode is behind its heater (0: it has none)."""

    @property
    def at_rest(self) -> bool:
        """Whether it stays as it is while its electrodes do."""

    def advance(self, seconds: float) -> None:
        """Let whatever else changes with time change — a resistor warms."""

    def heater_current(self, uh: float) -> float:
        """Amperes its heater draws at ``uh`` volts (0: it has none)."""

    def heater_voltage(self, ih: float) -> float:
        """Volts across its heater at ``ih`` amperes."""

    def currents(self, *, ua: float, ug1: float, ug2: float, uh: float,
                 ih: float = 0.0, anode: int = 1) -> Tuple[float, float]:
        """Anode and screen current in mA at this operating point, the cathode
        as warm as a heater at *uh* volts or *ih* amperes makes it."""


class VirtualResistor:
    """A resistor across the anode, or across the screen, in mA and volts.

    This is the load the calibration wizard is designed around: the current
    is ``U / R`` exactly, so the reference current the wizard computes from
    the operator's resistor and voltmeter is the current actually flowing,
    and a gain or offset error in the measuring path has nowhere to hide.

    Both channels are modelled from the same resistor because the procedure
    moves one resistor from channel to channel, and only the channel under
    test is energised on a current page.

    Warming is off unless a drift coefficient is given. It is modelled with
    a lag rather than as a fixed shift on purpose: a resistance that is
    already hot at every point is a uniform gain error, which the two-point
    fit simply absorbs — the effect worth reproducing is that the first
    points are cold and the later ones are not.
    """

    has_heater = False
    cathode_lag_s = 0.0

    def __init__(self, ohms: float, watts: float, *,
                 drift_per_w: float = 0.0) -> None:
        if ohms <= 0.0:
            raise ValueError(f"resistance must be positive: {ohms}")
        if watts <= 0.0:
            raise ValueError(f"power rating must be positive: {watts}")
        self.ohms = ohms
        self.watts = watts
        self.drift_per_w = drift_per_w
        self._warm_w = 0.0
        self._last_ua = 0.0
        self._last_ug2 = 0.0
        self._overload_logged = False

    # ── occupant ─────────────────────────────────────────────────────────

    @property
    def label(self) -> str:
        return f"{self.ohms / OHM_PER_KOHM:.2f} kOhm / {self.watts:.0f} W"

    @property
    def lamp_id(self) -> str:
        return RESISTOR_LAMP_ID

    @property
    def at_rest(self) -> bool:
        """Whether it is as warm as what it dissipates makes it."""
        return (self.drift_per_w == 0.0
                or abs(self._warm_w - self._dissipation_w) < _WARM_ENOUGH_W)

    def advance(self, seconds: float) -> None:
        """Move the warm-up state toward the present dissipation."""
        if seconds <= 0.0 or self.drift_per_w == 0.0:
            return
        target = self._dissipation_w
        tau = sim.RESISTOR_WARMUP_TAU_S
        if tau <= 0.0:
            self._warm_w = target
            return
        self._warm_w = target + (self._warm_w - target) * math.exp(-seconds / tau)

    def heater_current(self, uh: float) -> float:
        """A resistor between anode and cathode has no heater."""
        return 0.0

    def heater_voltage(self, ih: float) -> float:
        return 0.0

    def currents(self, *, ua: float, ug1: float, ug2: float, uh: float,
                 ih: float = 0.0, anode: int = 1) -> Tuple[float, float]:
        """Ohm's law on both channels; the grid and heater do nothing here."""
        self._last_ua = ua
        self._last_ug2 = ug2
        resistance = self.effective_ohms
        self._check_rating()
        ia = max(ua, 0.0) / resistance * MA_PER_A
        ig2 = max(ug2, 0.0) / resistance * MA_PER_A
        return ia, ig2

    # ── state ────────────────────────────────────────────────────────────

    @property
    def effective_ohms(self) -> float:
        """Resistance at the temperature it has warmed up to."""
        return self.ohms * (1.0 + self.drift_per_w * self._warm_w)

    # ── internals ────────────────────────────────────────────────────────

    @property
    def _dissipation_w(self) -> float:
        """Present dissipation, from the voltages last asked about."""
        return ((max(self._last_ua, 0.0) ** 2
                 + max(self._last_ug2, 0.0) ** 2) / self.effective_ohms)

    def _check_rating(self) -> None:
        """A resistor asked for more than it can take is worth saying aloud.

        The wizard keeps the operator inside the rating by halving it, so a
        run that gets here is either a hand-made scenario or a bug in that
        arithmetic; either way it must not pass in silence.
        """
        power = self._dissipation_w
        if power > self.watts and not self._overload_logged:
            self._overload_logged = True
            log.warning("simulator: resistor dissipating %.1f W is rated %.1f W",
                        power, self.watts)
