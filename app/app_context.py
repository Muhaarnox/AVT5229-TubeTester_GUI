"""Shared application context — typed dependency container for tab widgets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from lm19.app_config import AppConfig
    from lm19.calibration import CalibrationData
    from lm19.config import LampConfig
    from lm19.protocol import LM19Serial


@dataclass
class AppContext:
    """Single typed object replacing dozens of callback kwargs.

    Each field is a zero-arg callable (getter) or action callable.
    All fields are required except the preheat/stop group which
    defaults to ``None`` for tabs that don't need scan control.
    """

    # --- getters ---
    get_client: Callable[[], Optional[LM19Serial]]
    get_write_locked: Callable[[], bool]
    # Who drives the tester now, a word of ``hw_ownership.HW_BUSY_TOKENS``;
    # None: nobody
    get_hw_busy: Callable[[], Optional[str]]
    # The card of the tube the run that goes on is of; None: there is no run
    get_tube_of_the_run: Callable[[], Optional[LampConfig]]
    get_app_config: Callable[[], AppConfig]
    get_calibration: Callable[[], CalibrationData]
    get_lamps: Callable[[], List[LampConfig]]
    get_current_tube_type: Callable[[], str]
    get_current_lamp_id: Callable[[], str]      # "" - nobody has given it one

    # --- actions ---
    set_poller_active: Callable[[bool], None]
    # What was sent to an output (by its name) and not confirmed, for whoever
    # tells the user
    on_write_failed: Callable[[str, Exception], None]

    # --- optional preheat / stop actions ---
    get_preheat_enabled: Optional[Callable[[], bool]] = None
    get_preheat_done: Optional[Callable[[], bool]] = None
    # Whether the tube given is not warm yet - its last warm-up was broken off,
    # its heater was lowered - and the level (V or A of its channel) a preheat
    # asked for would bring that heater to
    warm_up_is_unfinished: Optional[Callable[[LampConfig], bool]] = None
    get_preheat_target: Optional[Callable[[LampConfig], float]] = None
    # ... and how many seconds it warms that tube up
    get_preheat_seconds: Optional[Callable[[LampConfig], int]] = None
    # How many of them the preheat under way has yet to count; None: the heater
    # is still on its way up
    get_preheat_left_s: Callable[[], Optional[float]] = lambda: None
    # Heats the tube given, which is the one of the tab that asks and not of
    # the next scan. True when a preheat started, False when the window
    # refused it (and said why)
    request_start_preheat: Optional[Callable[[LampConfig], Optional[bool]]] = None
    request_stop_all: Optional[Callable[[], None]] = None
    request_stop_keep_heater: Optional[Callable[[], None]] = None
