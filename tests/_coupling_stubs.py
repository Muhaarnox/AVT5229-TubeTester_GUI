"""Valve stand-ins for the winding-coupling tests.

``SourceEquationValve`` is the pentode equation of the source the
coupling model comes from, with the parameters that source computed its
own tables with. The engine can therefore be checked against those
tables on the SAME valve, instead of on some other EL34.

``LinearValve`` is the textbook small-signal valve: constant
transconductance, internal resistance and screen mu, plus a fixed share
of screen current. Closed-form gain and output-resistance formulas are
exact on it.

Both satisfy the tube-model protocol as far as the amplifier package
uses it, including the vectorized current methods.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from lm19.constants import TOPOLOGY_PENTODE

# Valve equation 3.1.4-3.1.6 of "Special Coupling Techniques Between the
# Valves and the Transformer", see SOURCES_INDEX.md
SOURCE_VALVE_N = 5.0
SOURCE_VALVE_ALPHA0 = 0.992
SOURCE_VALVE_K = 2.188e-3          # A / V^1.5
SOURCE_VALVE_DA = 2.343e-3
SOURCE_VALVE_DG2 = 96.5e-3
# Operating point of the source's test amplifier.
SOURCE_SUPPLY_V = 450.0
SOURCE_BIAS_V = -36.2
SOURCE_IDLE_MA = 45.0
MA_PER_A = 1000.0


class _StubBase:
    """Protocol plumbing shared by the stand-ins."""

    topology = TOPOLOGY_PENTODE
    pa_max = 25.0
    uh = 6.3
    ih = 1.5

    def ia_array(self, ua, ug1, ug2=0.0) -> np.ndarray:
        raise NotImplementedError

    def ig2_array(self, ua, ug1, ug2=0.0) -> np.ndarray:
        raise NotImplementedError

    def ia(self, ua: float, ug1: float, ug2: float = 0.0) -> float:
        return float(self.ia_array(ua, ug1, ug2))

    def ig2(self, ua: float, ug1: float, ug2: float = 0.0) -> float:
        return float(self.ig2_array(ua, ug1, ug2))

    def generate_scan(self, grid: object) -> List[Dict]:
        return []

    def params_dict(self) -> Dict:
        return {}


class SourceEquationValve(_StubBase):
    """Ia = alpha * K * (Ug1k + Dg2*Ug2k + Da*Uak)^1.5, with the current
    split alpha = alpha0 * ((2/pi) * atan(Uak/Ug2k))^(1/n) and
    Ig2 = Ia * (1 - alpha) / alpha. Currents in mA."""

    model_type = "source_equation_stub"
    name = "source equation valve"

    def _space_current_and_split(
        self, ua, ug1, ug2,
    ) -> Tuple[np.ndarray, np.ndarray]:
        ua_a, ug1_a, ug2_a = np.broadcast_arrays(
            np.asarray(ua, dtype=float),
            np.asarray(ug1, dtype=float),
            np.asarray(ug2, dtype=float),
        )
        drive = np.maximum(
            ug1_a + SOURCE_VALVE_DG2 * ug2_a + SOURCE_VALVE_DA * ua_a, 0.0)
        space = SOURCE_VALVE_K * drive ** 1.5 * MA_PER_A
        ratio = np.maximum(ua_a, 0.0) / np.maximum(ug2_a, 1e-9)
        alpha = SOURCE_VALVE_ALPHA0 * (
            (2.0 / np.pi) * np.arctan(ratio)) ** (1.0 / SOURCE_VALVE_N)
        return space, alpha

    def ia_array(self, ua, ug1, ug2=0.0) -> np.ndarray:
        space, alpha = self._space_current_and_split(ua, ug1, ug2)
        return alpha * space

    def ig2_array(self, ua, ug1, ug2=0.0) -> np.ndarray:
        space, alpha = self._space_current_and_split(ua, ug1, ug2)
        return (1.0 - alpha) * space


class LinearValve(_StubBase):
    """Ia = I0 + S*(Ug1k + Ug2k/m) + Uak/Ri and Ig2 = sigma * Ia.

    ``s_ma_v`` is the transconductance, ``ri_kohm`` the internal
    resistance, ``screen_mu`` the number of screen volts that do the work
    of one grid volt, ``sigma`` the screen-to-anode current ratio.
    """

    model_type = "linear_stub"
    name = "linear valve"

    def __init__(
        self,
        s_ma_v: float,
        ri_kohm: float,
        screen_mu: float,
        sigma: float = 0.0,
        i0_ma: float = 0.0,
    ) -> None:
        self.s = s_ma_v
        self.ri = ri_kohm
        self.screen_mu = screen_mu
        self.sigma = sigma
        self.i0 = i0_ma

    @property
    def mu(self) -> float:
        return self.s * self.ri

    def ia_array(self, ua, ug1, ug2=0.0) -> np.ndarray:
        ua_a, ug1_a, ug2_a = np.broadcast_arrays(
            np.asarray(ua, dtype=float),
            np.asarray(ug1, dtype=float),
            np.asarray(ug2, dtype=float),
        )
        return (self.i0 + self.s * (ug1_a + ug2_a / self.screen_mu)
                + ua_a / self.ri)

    def ig2_array(self, ua, ug1, ug2=0.0) -> np.ndarray:
        return self.sigma * self.ia_array(ua, ug1, ug2)
