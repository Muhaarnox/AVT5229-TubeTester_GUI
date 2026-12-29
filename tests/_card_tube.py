"""A tube that is its card, for the socket of the simulated tester.

A model of a tube is fitted to curves and need not agree with the figures the
program compares with. This one does, exactly: what comes out of a measurement
of it is known beforehand, for every card of the catalogue, and not from the
code that is measured with.
"""
from __future__ import annotations

from typing import Dict, List, NamedTuple, Optional, Tuple

from lm19.app_config import AppConfig
from lm19.config import LampConfig, LampNominal, load_lamps
from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
)

# Below this anode voltage a screen begins to take what the anode does not.
_KNEE_V = 50.0
# The heater colder than this share of its nominal: no current.
_COLD = 0.25
# At 80 % of its heater a healthy tube gives 90 % of its current: what the
# program is told to expect of one (``health_emission_ratio_nominal``).
PER_SHARE_OF_THE_HEATER = 0.5
HEALTHY_EMISSION = 1.0 - PER_SHARE_OF_THE_HEATER * (1.0 - 0.8)
# Cards of tubes that are heated by the voltage name no current, and the
# other way round.
_HEATER_A, _HEATER_V = 0.8, 7.0
# ... and not every card of a pentode names its mu from grid to screen, or its
# anode resistance.
_MU_OF_A_SCREEN, _R_OF_A_PENTODE = 10.0, 20.0


class CardTube:
    """At the point of the card it draws the currents of the card, and its
    slopes there are those of the card, straight about the point as long as
    any current flows."""

    has_heater = True
    cathode_lag_s = 0.0
    at_rest = True
    lamp_id = "card"

    def __init__(self, card: LampConfig, tied: Optional[LampNominal] = None, *, emission: float = 1.0) -> None:
        """*tied* -- the values the card gives with the screen on the anode,
        for a pentode that is connected so; *emission* -- the share of its
        current a spent cathode still gives."""
        self._card, self._point, self._emission = card, tied or card, emission
        self._tied = tied is not None
        self._screened = not card.is_triode
        # kOhm: the card of a triode that gives two of S, R and mu gives the
        # third (the mu on the card of a pentode is that of its screen)
        self.r = self._point.r or (_R_OF_A_PENTODE if self._screened else self._point.k / self._point.s)
        # mA of a volt of the screen
        self.s_of_the_screen = card.s / (card.k or _MU_OF_A_SCREEN) if self._screened else 0.0

    @property
    def label(self) -> str:
        return f"{self._card.tube_type}, as its card has it"

    def advance(self, seconds: float) -> None:
        pass

    def heater_current(self, uh: float) -> float:
        return (self._card.ih or _HEATER_A) * max(uh, 0.0) / (self._card.uh or _HEATER_V)

    def heater_voltage(self, ih: float) -> float:
        return (self._card.uh or _HEATER_V) * max(ih, 0.0) / (self._card.ih or _HEATER_A)

    def currents(self, *, ua: float, ug1: float, ug2: float, uh: float, ih: float = 0.0,
                 anode: int = 1) -> Tuple[float, float]:
        card, point = self._card, self._point
        warm = uh / card.uh if card.uh > 0.0 else ih / card.ih
        if warm < _COLD:
            return 0.0, 0.0
        whole = point.ia + point.s * (ug1 - point.ug1) + (ua - point.ua) / self.r
        if self._screened and not self._tied:
            whole += self.s_of_the_screen * (ug2 - card.ug2)
        whole = max(whole, 0.0) * (1.0 + PER_SHARE_OF_THE_HEATER * (warm - 1.0)) * self._emission
        if not self._screened:
            return whole, 0.0
        screen = whole * card.ig2 / card.ia
        if self._tied:                  # (the sheet gives the two together)
            whole -= screen
        # what the anode is not there to take goes to the screen
        takes = min(ua / _KNEE_V, 1.0) if anode == card.measuring_anode or card.only_anode is None else 0.0
        return whole * takes, screen + whole * (1.0 - takes)


class Connected(NamedTuple):
    """A card in one of its connections."""

    card: LampConfig
    mode: str
    point: LampNominal

    def __str__(self) -> str:
        return self.card.tube_type + (" tied" if self.mode == TOPOLOGY_TRIODE_CONNECTED else "")


def every_card() -> List[Connected]:
    """The cards the program ships, in the connection of the card."""
    return [Connected(card, TOPOLOGY_TRIODE if card.is_triode else TOPOLOGY_PENTODE, card.nominal_for(card.topology))
            for card in load_lamps()]


def health_test_of(of: Connected, tube: CardTube, *, cfg: Optional[AppConfig] = None, servo: bool = False,
                   reference: Optional[Dict] = None, screen_above: float = 0.0, reads_low: bool = False,
                   told: Optional[List[Tuple[str, int]]] = None, ua: Optional[float] = None,
                   steps: Optional[Dict[str, float]] = None) -> Dict:
    """What a Health test of *tube* comes to at the point of its card, against
    the values of the card or another *reference*. *screen_above* -- where a
    screen that follows the anode stands; *reads_low* -- the tester of the
    user, else one that reads what is; *told* -- gets every command; *steps* --
    those of the plan that are not the ones the program takes by itself. The tube
    is not held at its point unless *cfg* says so: it does not warm up there."""
    from lm19.calibration import CalibrationData
    from lm19.health import default_deltas, run_health_test
    from lm19.health_refs import REFERENCE_KIND_DATASHEET, resolve_reference
    from lm19.simulator.session import SimulatorSession
    from lm19.simulator.timebase import virtual_timebase
    from tests._health_rig import health_config
    from tests._sim_rig import quick_link, warm_up

    cfg, card, tied = cfg or health_config(), of.card, of.mode == TOPOLOGY_TRIODE_CONNECTED
    session = SimulatorSession()
    session.set_noise(False)
    session.set_ideal(not reads_low)
    with virtual_timebase(session):
        link = quick_link(session)
        session.device.insert(tube)
        warm_up(session, card.uh, 0.0 if card.uh else card.ih)
        if told is not None:
            tell = link.set_param

            def set_param(name: str, value: int, delay: Optional[float] = None) -> None:
                told.append((name, value))
                tell(name, value, delay)

            link.set_param = set_param      # type: ignore[method-assign]
        at = min(ua or of.point.ua, 300.0)
        op = {"ua": at, "ug1": of.point.ug1, "ug2": at + screen_above if tied else card.ug2, "uh": card.uh,
              "ih": 0.0 if card.uh else card.ih}
        d_ua, d_ug1, d_ug2 = default_deltas(cfg, op["ua"], op["ug1"], op["ug2"])
        return run_health_test(
            client=link, lamp=card, cfg=cfg, calibration=CalibrationData(), lamp_id="L1", name="L1",
            reference_mode=REFERENCE_KIND_DATASHEET,
            reference=reference or resolve_reference(
                REFERENCE_KIND_DATASHEET, card.tube_type, "L1", None, card, tube_mode=of.mode),
            emission_enabled=False, warmup_s=0,
            measurement_plan={
                "an": card.measuring_anode, "op": op, "bias_servo": {"enabled": servo},
                "ug2_track_ua": tied, "ug2_offset": screen_above,
                "srk": {"delta_ua": d_ua, "delta_ug1": d_ug1, "delta_ug2": d_ug2, "points": 3, "repeats": 1,
                        **(steps or {})}})
