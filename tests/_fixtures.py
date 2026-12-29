"""A shared synthetic triode, its scan, and a stage worked out by hand.

The tube is a closed form, so a test can state the figures it expects
without asking the program for them: the 3/2 law, cut off at -Ua/mu,

    Ia = K * (Ug1 + Ua/mu) ** 1.5

in which mu is one number everywhere, S = 1.5 * Ia / (Ug1 + Ua/mu) and
R = mu / S. The numbers are those of one system of a 6SN7GTB: 9 mA at
250 V and -8 V, mu 20, 5 W on the anode (S 2.6 mA/V and R 7.7 kOhm on the
sheet; the law gives 3.0 and 6.7).

A test that needs a shape of its own (a pentode, levels that do not
conduct, a sparse grid) makes its own points.
"""

from __future__ import annotations

import inspect
from functools import lru_cache
from typing import Any, Dict, List, Optional

import numpy as np
import pytest

from lm19.amplifier import (
    PushPullLoadLine, ResistiveLoadLine, compute_distortion, find_intersections, pp_distortion,
)
from lm19.amplifier.stage_params import CoupledStageModel
from lm19.constants import MODEL_TYPE_KOREN, TOPOLOGY_TRIODE
from lm19.tube_model_base import model_ia_array
from lm19.amplifier.sweeps import screen_current_curves, screen_current_on

TRIODE_MU = 20.0
# 9 mA at 250 V and -8 V: the drive there is 250/20 - 8 = 4.5 V
TRIODE_K_MA = 9.0 / 4.5 ** 1.5

# The scan: the grid from -10 to -1 V, the anode from 10 to 400 V.
_UG1_V = (-10.0, -1.0)
_UA_V = (10.0, 400.0)

# A stage worked out by hand: samples of one period, halvings of the interval
# its current is sought in, the step of its slopes.
_PERIOD = 512
_HALVINGS = 50
_STEP_V = 0.01


class LawTriode:
    """The triode as a fitted model of a series: what the engine and the
    optimizer ask of one."""

    topology = TOPOLOGY_TRIODE
    model_type = MODEL_TYPE_KOREN
    name = "Koren fit"
    pa_max = 5.0
    uh = 6.3
    ih = 0.6

    @staticmethod
    def _drive(ua: float, ug1: float) -> float:
        return max(0.0, ug1 + ua / TRIODE_MU)

    def ia(self, ua: float, ug1: float, ug2: float = 0.0) -> float:
        return TRIODE_K_MA * self._drive(ua, ug1) ** 1.5

    def ia_array(self, ua: Any, ug1: Any, ug2: Any = 0.0) -> np.ndarray:
        drive = np.maximum(0.0, np.asarray(ug1, float) + np.asarray(ua, float) / TRIODE_MU)
        return TRIODE_K_MA * drive ** 1.5

    def ig2(self, ua: float, ug1: float, ug2: float) -> float:
        return 0.0

    def generate_scan(self, grid: Any) -> List[Dict]:
        return []

    def params_dict(self) -> Dict[str, float]:
        return {"mu": TRIODE_MU, "k_ma": TRIODE_K_MA}

    def s(self, ua: float, ug1: float) -> float:
        """The transconductance of the law, mA/V."""
        return 1.5 * TRIODE_K_MA * self._drive(ua, ug1) ** 0.5

    def r(self, ua: float, ug1: float) -> float:
        """The anode resistance of the law, kOhm."""
        return TRIODE_MU / self.s(ua, ug1)


def calls_of(monkeypatch: pytest.MonkeyPatch, module: object, name: str) -> List[Dict[str, Any]]:
    """What ``module`` calls its ``name`` with from now on, by the names of
    the arguments and with those it leaves out; it is answered as ever."""
    real, calls = getattr(module, name), []
    form = inspect.signature(real)

    def spy(*args: Any, **kwargs: Any) -> Any:
        given = form.bind(*args, **kwargs)
        given.apply_defaults()
        calls.append(dict(given.arguments))
        return real(*args, **kwargs)

    monkeypatch.setattr(module, name, spy)
    return calls


def make_triode_points(
    n_ug1: int = 19,
    n_ua: int = 40,
    series_id: int = 1,
) -> List[Dict]:
    """The scan of :class:`LawTriode`: by default grid levels half a volt
    apart, the anode every 10 V. A curve ends where the anode of the tube
    reaches its limit, as the device ends it."""
    tube = LawTriode()
    points = [{"ug1": float(ug1), "ua": float(ua), "series_id": series_id,
               "ia": round(tube.ia(float(ua), float(ug1)), 4)}
              for ug1 in np.linspace(*_UG1_V, n_ug1).round(2)
              for ua in np.linspace(*_UA_V, n_ua).round(1)]
    return [p for p in points if p["ua"] * p["ia"] <= tube.pa_max * 1000.0]


def _currents(model: Any, supply: float, ra: float, grid: np.ndarray,
              ug2: float) -> np.ndarray:
    """The current the tube and ``ra`` kOhm to ``supply`` carry together at
    each grid voltage. That of a tube falls with its anode, so there is one,
    and it is found by halving the interval from none to supply/ra."""
    low, high = np.zeros_like(grid), np.full_like(grid, supply / ra)
    for _ in range(_HALVINGS):
        middle = (low + high) / 2.0
        above = model_ia_array(model, supply - ra * middle, grid, ug2) > middle
        low, high = np.where(above, middle, low), np.where(above, high, middle)
    return low


def stage_of(model: Any, ub: float, ra: float, ug1: float, swing: float,
             ug2: float = 0.0, ra_dc: Optional[float] = None) -> Dict[str, float]:
    """A stage with ``ra`` kOhm in the anode, fed from ``ub``, at rest at
    ``ug1`` and driven by a sine of ``swing`` volts -- worked out here, not
    by the program. With ``ra_dc`` the load stands behind a transformer: the
    tube rests on the resistance of its winding, and the signal sees ``ra``.
    No direct voltage is left across the winding but the drop of the mean
    current on its resistance, and that mean is looked for by halving.

    The harmonics are the spectrum of the wave of the current; the power is
    that of its peaks, as the program counts it, and that of the fundamental
    alone; the slopes are those of the model at the rest point.
    """
    grid = ug1 + swing * np.cos(2.0 * np.pi * np.arange(_PERIOD) / _PERIOD)
    below_the_supply = ra if ra_dc is None else ra_dc
    ia = float(_currents(model, ub, below_the_supply, np.array([ug1], dtype=float), ug2)[0])
    ua = ub - below_the_supply * ia
    supply = ub
    if ra_dc is not None:
        low, high = 0.0, 4.0 * float(_currents(model, ub, ra_dc, np.array([ug1 + swing]), ug2)[0])
        for _ in range(_HALVINGS):
            mean = (low + high) / 2.0
            # the line of the signal through the point of that mean ends here
            supply = ub + (ra - ra_dc) * mean
            if float(_currents(model, supply, ra, grid, ug2).mean()) > mean:
                low = mean
            else:
                high = mean
    wave = _currents(model, supply, ra, grid, ug2)
    spectrum = np.abs(np.fft.rfft(wave)) * 2.0 / _PERIOD
    gm = (model.ia(ua, ug1 + _STEP_V, ug2) - model.ia(ua, ug1 - _STEP_V, ug2)) / (2 * _STEP_V)
    r = 2 * _STEP_V / (model.ia(ua + _STEP_V, ug1, ug2) - model.ia(ua - _STEP_V, ug1, ug2))
    return {
        "ia_0": ia, "ua_0": ua,
        **{f"hd{n}": float(100.0 * spectrum[n] / spectrum[1]) for n in range(2, 6)},
        "thd": float(100.0 * np.sqrt((spectrum[2:10] ** 2).sum()) / spectrum[1]),
        "pout_mw": float((wave.max() - wave.min()) ** 2 * ra / 8.0),
        "pout_fund_mw": float(spectrum[1] ** 2 * ra / 2.0),
        "ia_avg": float(wave.mean()), "pdc_avg_mw": float(ub * wave.mean()),
        "pa_avg_mw": float(((supply - ra * wave) * wave).mean()),
        # a resistor in the anode is a part of the stage, a winding is not
        "gm": gm, "ra": r, "zout": r if ra_dc else r * ra / (r + ra),
        "gain": gm * r * ra / (r + ra),
    }


@lru_cache(maxsize=None)
def _of_a_stage() -> Dict[str, Any]:
    crossings = find_intersections(make_triode_points(), ResistiveLoadLine(ub=250.0, ra=10.0))
    return compute_distortion(crossings, ug1_bias=-5.5, half_swing=2.0, ub=250.0)


@lru_cache(maxsize=None)
def _of_a_pair() -> Dict[str, Any]:
    return pp_distortion(make_triode_points(), PushPullLoadLine(ub=250.0, ra_aa=8.0), -7.0, half_swing=2.0)


def figures(**set_here: Any) -> Dict[str, Any]:
    """What a method tells of a stage with one tube — all of it, of one that
    was read — with the figures a test sets itself."""
    return {**_of_a_stage(), **set_here}


def figures_of_a_pair(**set_here: Any) -> Dict[str, Any]:
    """... of a push-pull pair."""
    return {**_of_a_pair(), **set_here}


def screen_current(points: List[Dict], ug1_q: float, ua_q: float,
                   ug2_filter: Optional[float] = None) -> Optional[float]:
    """The screen current at a rest point, read off the curves alone."""
    return screen_current_on(screen_current_curves(points, ug2_filter), ug1_q, ua_q)


def noisy(points: List[Dict], sigma_pct: float, seed: int) -> List[Dict]:
    """The points as a meter reads them: each current off by a share of
    itself, *sigma_pct* of it by its standard deviation."""
    chance = np.random.default_rng(seed)
    return [{**point, **{name: max(0.0, point[name] * (1.0 + chance.normal(0.0, sigma_pct / 100.0)))
                         for name in ("ia", "ig2") if name in point}} for point in points]


def tapped(model: Any, ug2_nom: float, tap: float) -> CoupledStageModel:
    """A tube whose screen is on a tap of the primary and rests at the
    voltage of its supply: ug2k = ug2_nom * (1 - tap) + ua * tap."""
    return CoupledStageModel(model, ub=ug2_nom, ug2_supply=ug2_nom, beta=0.0, kappa=tap)
