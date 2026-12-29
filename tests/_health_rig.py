"""The rig of a Health test: the tester with a sound tube in it, the card of
that tube, the settings of the program with the waits taken out, a plan and a
run of it, whole or a phase of it alone; the Health tab without its window."""
from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence

from lm19.app_config import AppConfig
from lm19.calibration import IA_HW_SCALE, CalibrationData
from lm19.config import LampConfig, LampNominal, LampRange
from lm19.constants import TOPOLOGY_PENTODE, TOPOLOGY_TRIODE
from lm19.health import plan_mode, run_health_test
from lm19.health_refs import REFERENCE_KIND_DATASHEET, resolve_reference
from lm19.health_targets import HealthTargets, _parse_health_targets
from lm19.health_tester import HealthRun, Stands
from lm19.protocol import decode_ug1, encode_ih, encode_uh
from tests._fake_device import IaRangeByValue

if TYPE_CHECKING:
    from app.health_tab import HealthTab


class FakeClient(IaRangeByValue):
    """A device holding an EL84 as its sheet puts it: 48 mA at 250 V and
    -7.3 V, 11.3 mA/V, 38 kOhm -- straight about that point, cut off at
    zero, the emission falling with the heater."""

    IA_MA, S_MA_V, R_KOHM = 48.0, 11.3, 38.0

    def __init__(self) -> None:
        self.state = {
            "Ua": 0,
            "Ug1": 0,  # raw (abs*100), decode_ug1 returns negative
            "Ug2": 0,
            "Uh": encode_uh(6.3),
            "Ih": encode_ih(0.76),
            "An": 1,
        }

    def set_param(self, name: str, value: float) -> None:
        self.state[name] = int(value)

    def get_param(self, name: str, real: bool = False) -> int:
        if name in self.state:
            return self.state[name]
        if name == "Ia":
            ua = float(self.state["Ua"])
            ug1 = decode_ug1(int(self.state["Ug1"]))
            uh = self.state["Uh"] / 10.0
            ia_ma = max(0.0, self.IA_MA + self.S_MA_V * (ug1 + 7.3)
                        + (ua - 250.0) / self.R_KOHM) * (uh / 6.3)
            return int(round(ia_ma / IA_HW_SCALE))
        if name == "Ig2":
            ia_ma = float(self.get_param("Ia", real=True)) * IA_HW_SCALE
            return int(round(max(0.0, ia_ma * 0.12) * 100.0))
        return 0

    def is_open(self) -> bool:
        return True


def health_config(**asked: Any) -> AppConfig:
    """The settings of the program for a test of Health; ``asked`` -- the
    ones the test is about. Nothing else is softened: tolerances twice as wide
    kept a refusal of every third tube out of sight. The waits are the ones of
    the program too: ``no_waiting`` makes them free. But the tube is not held at
    its point for three minutes unless the test asks for it: that wait goes by
    the clock."""
    return dataclasses.replace(AppConfig(), **{"health_op_hold_enabled_default": False, **asked})


# The values a data sheet gives for the same tube wired as a triode --
# another operating point, and other numbers throughout.
TIED = LampNominal(ua=250.0, ug1=-9.2, ug2=0.0, ia=34.0, ig2=0.0, s=7.5, r=2.4, k=18.0)


def health_lamp(topology: str = TOPOLOGY_PENTODE, *,
                tied: Optional[LampNominal] = None) -> LampConfig:
    """The card of the tube in the device; ``tied`` -- its values in triode
    connection, when it gives them."""
    screen = topology != TOPOLOGY_TRIODE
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
        ug2=250.0 if screen else 0.0,
        ig2=5.5 if screen else 0.0,
        s=11.0,
        r=40.0,
        k=19.0,
        triode_connected=tied,
        pa_max=12.0,
        pig2_max=2.0 if screen else None,
        ranges={"ua": LampRange(0, 250, 10), "ug1": LampRange(-20, 0, 1), "ug2": LampRange(0, 250, 10)},
        limits={},
    )


def health_plan(ua: float = TIED.ua, ug1: float = TIED.ug1, tied: bool = True,
                **more: Any) -> Dict:
    """A plan at the point of the triode connection, the screen following the
    anode, unless asked otherwise."""
    return {"op": {"ua": ua, "ug1": ug1, "ug2": 250.0, "uh": 6.3, "ih": 0.76},
            "srk": {"delta_ua": 25, "delta_ug1": 0.84, "points": 5, "repeats": 1},
            "ug2_track_ua": tied, "ug2_offset": 0.0, **more}


def run_the_plan(lamp: LampConfig, plan: Dict, reference: Optional[Dict] = None,
                 cfg: Optional[AppConfig] = None, client: Optional[FakeClient] = None) -> Dict:
    """The test of the plan on the tube in the device, against its card."""
    if reference is None:
        reference = resolve_reference(REFERENCE_KIND_DATASHEET, lamp.tube_type, "L1", None,
                                      lamp, tube_mode=plan_mode(plan, lamp))
    return run_health_test(
        client=client or FakeClient(), lamp=lamp, cfg=cfg or health_config(),
        calibration=CalibrationData(), lamp_id="L1", name="tied",
        reference_mode=REFERENCE_KIND_DATASHEET, reference=reference,
        emission_enabled=False, warmup_s=1, measurement_plan=plan)


def a_run(client: Any, lamp: Optional[LampConfig] = None, *, ua: float = 0.0, ug1: float = 0.0,
          ug2: float = 0.0, told_ug1: float = 0.0, cfg: Optional[AppConfig] = None,
          calibration: Optional[CalibrationData] = None, ug2_mode: str = "", **more: Any) -> HealthRun:
    """A Health test under way, for a phase of it to be tried alone: its
    outputs stand at these volts, the grid was told *told_ug1*. ``more`` --
    anything else of ``HealthRun``: who listens, who may stop it."""
    lamp = lamp or health_lamp()
    return HealthRun(client, cfg or health_config(), calibration or CalibrationData(), lamp, "L1",
                     ug2_mode or lamp.topology, Stands(ua, ug1, ug2, told_ug1), **more)


def set_to(lamp: LampConfig, ua: float, ug1: float, ug2: float = 0.0, **more: Any) -> HealthTargets:
    """What a test of the lamp is set to do at that point; ``more`` -- of its
    plan."""
    return _parse_health_targets({"op": {"ua": ua, "ug1": ug1, "ug2": ug2}, **more}, lamp)


def make_health_tab(config: Optional[AppConfig] = None, *, lamps: Sequence[LampConfig] = (),
                    tube_type: str = "", lamp_id: str = "", **given: Any) -> "HealthTab":
    """The Health tab without its window, which would tell it these tubes, the
    one chosen and its number; there is no tester, a preheat asked for never
    ends, and a stop stops nothing. ``given`` -- anything else
    of ``AppContext``, by its name."""
    from app.app_context import AppContext
    from app.health_tab import HealthTab

    settings, calibration, known = config or AppConfig(), CalibrationData(), list(lamps)
    return HealthTab(AppContext(**{
        "get_client": lambda: None,
        "get_write_locked": lambda: False,
        "get_hw_busy": lambda: None,
        "get_tube_of_the_run": lambda: None,
        "get_app_config": lambda: settings,
        "get_calibration": lambda: calibration,
        "get_lamps": lambda: known,
        "get_current_tube_type": lambda: tube_type,
        "get_current_lamp_id": lambda: lamp_id,
        "set_poller_active": lambda _active: None,
        "on_write_failed": lambda _output, _failure: None,
        "get_preheat_enabled": lambda: True,
        "get_preheat_done": lambda: False,
        "get_preheat_target": lambda lamp: lamp.uh or lamp.ih,
        "get_preheat_seconds": lambda lamp: lamp.warmup_s,
        "warm_up_is_unfinished": lambda _lamp: False,
        "request_start_preheat": lambda _lamp: True,
        "request_stop_all": lambda: None,
        "request_stop_keep_heater": lambda: None,
        **given}))


def tab_of_the_card(lamp: LampConfig) -> "HealthTab":
    """The tab with this tube chosen, compared with its card."""
    tab = make_health_tab(lamps=[lamp], tube_type=lamp.tube_type, lamp_id="L1")
    tab.refresh_lamps()
    tab.references.mode_combo.setCurrentIndex(tab.references.mode_combo.findData(REFERENCE_KIND_DATASHEET))
    return tab
