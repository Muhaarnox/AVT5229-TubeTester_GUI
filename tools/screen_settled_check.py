"""A bypassed screen resistor under a sustained signal: the settled state.

The analysis keeps the screen of such a stage at its REST voltage: the
capacitor holds the drop of the rest current. Under a signal that lasts,
the capacitor settles on the drop of the MEAN screen current instead,
and in class AB that current rises with the drive. This script measures
how far the two states are apart and whether the settled one can be
computed and checked:

    py tools/screen_settled_check.py <work folder>

For every stage of the table it prints

- the analysis as it is (screen at rest) against the verification
  netlist as it is (hold capacitor, RC = 100 s);
- the settled state by a root search over the held drop (the drop at
  which the resistor carries exactly the mean screen current of the
  signal) against the settled run of the verification netlist: a
  capacitor small enough to follow the mean screen current, given time
  to do so before the cycles that are measured;
- the first-order estimate of the sag the results panel shows, next to
  the settled figure.

Stages without transformer windings only: the screen held at a given
drop is then simply the tube at that screen voltage. Needs LTspice.
The work folder receives the netlists and logs of every run.
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from lm19 import ltspice_verify
from lm19.amplifier import (
    LoadLine,
    PushPullLoadLine,
    StageCoupling,
    build_stage_load_line,
    compute_distortion_dft,
    compute_distortion_dft_pp,
    find_intersections_model,
    pp_joint_trajectory,
    wrap_model_for_stage,
)
from lm19.amplifier.constants import CIRCUIT_PP, CIRCUIT_SE, CIRCUIT_SE_XFMR
from lm19.constants import MODEL_UA_MIN_V
from lm19.ltspice_raw import LTSPICE_EXE
from lm19.spice_export import export_spice_from_model
from lm19.tube_model_base import TubeModelProtocol, model_ig2_array
from lm19.tube_sim import quick_pentode

# ── module local constants ──
TUBE = "EL84"
PATH_POINTS = 129           # drive samples the screen current is read at
CYCLE_SAMPLES = 720         # phase samples of the half cycle it is averaged over
UA_SEARCH_FACTOR = 2.0      # anode voltages searched: up to this times Ub
OHM_PER_KOHM = 1000.0
MW_PER_W = 1000.0


@dataclass(frozen=True)
class Stage:
    """A stage of the table: circuit, loads (kOhm), bias and drive (V),
    supplies (V) and the screen resistor (kOhm)."""

    name: str
    circuit: str
    load: float
    winding_dc: float
    bias: float
    swing: float
    ub: float
    screen_supply: float
    resistor: float


STAGES: Tuple[Stage, ...] = (
    Stage("SE resistive, 22k", CIRCUIT_SE, 3.0, 0.0, -8.0, 4.0,
          300.0, 300.0, 22.0),
    Stage("SE resistive, 100k", CIRCUIT_SE, 3.0, 0.0, -6.0, 4.0,
          300.0, 300.0, 100.0),
    Stage("SE transformer, 22k", CIRCUIT_SE_XFMR, 5.2, 0.07, -8.0, 5.0,
          300.0, 300.0, 22.0),
    Stage("PP class A, 22k", CIRCUIT_PP, 8.0, 0.1, -7.0, 4.0,
          300.0, 300.0, 22.0),
    Stage("PP class AB, 4.7k", CIRCUIT_PP, 8.0, 0.1, -11.0, 9.0,
          300.0, 300.0, 4.7),
    Stage("PP class AB, 22k", CIRCUIT_PP, 8.0, 0.1, -11.0, 9.0,
          300.0, 300.0, 22.0),
)


def _load_line(stage: Stage) -> LoadLine:
    return build_stage_load_line(
        stage.circuit, stage.ub, stage.load, ra_dc=stage.winding_dc)


def _rest_drop(model: TubeModelProtocol, stage: Stage) -> float:
    """Volts the resistor drops at rest — what the analysis holds."""
    held = wrap_model_for_stage(
        model,
        StageCoupling(screen_resistor=stage.resistor, screen_bypassed=True),
        ub=stage.ub, ug2_supply=stage.screen_supply,
        rest=(_load_line(stage), stage.bias))
    return float(held.screen_drop)


def _mean_screen_current(model: TubeModelProtocol, stage: Stage,
                         screen: float) -> float:
    """Screen current (mA) averaged over the cycle, the screen held at
    ``screen`` volts."""
    line = _load_line(stage)
    if isinstance(line, PushPullLoadLine):
        path = pp_joint_trajectory(
            model, line, stage.bias, stage.swing, screen,
            n_points=PATH_POINTS)["points"]
    else:
        drives = np.linspace(stage.bias - stage.swing,
                             stage.bias + stage.swing, PATH_POINTS)
        path = find_intersections_model(
            model, line, [float(d) for d in drives], ug2=screen,
            ua_range=(MODEL_UA_MIN_V, UA_SEARCH_FACTOR * stage.ub),
            ug1_bias=stage.bias)
    drive = np.array([p["ug1"] for p in path])
    current = np.maximum(model_ig2_array(
        model, np.array([p["ua"] for p in path]), drive, screen), 0.0)
    phase = (np.arange(CYCLE_SAMPLES) + 0.5) * np.pi / CYCLE_SAMPLES
    return float(np.mean(np.interp(
        stage.bias + stage.swing * np.cos(phase), drive, current)))


def _settled_drop(model: TubeModelProtocol, stage: Stage) -> float:
    """The drop at which the resistor carries the mean screen current of
    the signal. A root search inside its bracket: plain iteration
    ("drop = resistor times the mean current of the last drop") runs
    away once the resistor times the slope of the screen current
    exceeds one."""
    def excess(drop: float) -> float:
        return drop - stage.resistor * _mean_screen_current(
            model, stage, stage.screen_supply - drop)

    return float(brentq(excess, 0.0, stage.screen_supply, xtol=1e-6))


def _distortion(model: TubeModelProtocol, stage: Stage,
                screen: float) -> Dict:
    line = _load_line(stage)
    if isinstance(line, PushPullLoadLine):
        return compute_distortion_dft_pp(
            model, line, stage.bias, stage.swing, screen)
    return compute_distortion_dft(
        model, line, stage.bias, stage.swing, screen, ub=stage.ub)


def _ltspice(model: TubeModelProtocol, stage: Stage, folder: Path,
             settled: bool) -> Tuple[float, float, float]:
    """(THD %, fundamental power mW, seconds) of an LTspice run: the
    verification netlist as it is, or with a capacitor that settles."""
    folder.mkdir(parents=True, exist_ok=True)
    sub = folder / "model.sub"
    export_spice_from_model(str(sub), model, tube_type=TUBE)
    load_ohm = OHM_PER_KOHM * stage.load
    resistor_ohm = OHM_PER_KOHM * stage.resistor
    netlist = ltspice_verify.build_verify_netlist(
        stage.circuit, sub_path=sub.name,
        sub_name=ltspice_verify.subckt_name_of(sub), pentode=True,
        ub=stage.ub, ra_ohm=load_ohm, bias_v=stage.bias, amp_v=stage.swing,
        ug2_v=stage.screen_supply,
        ra_dc_ohm=OHM_PER_KOHM * stage.winding_dc,
        screen_resistor_ohm=resistor_ohm, screen_bypass=True,
        screen_settled=settled)
    cir = folder / ("settled.cir" if settled else "rest.cir")
    cir.write_text(netlist, encoding="ascii")
    began = time.perf_counter()
    ltspice_verify._run_ltspice_batch(cir, exe=LTSPICE_EXE, stop=None)
    took = time.perf_counter() - began
    four = ltspice_verify.parse_four_table(
        ltspice_verify.read_ltspice_log(cir.with_suffix(".log")))
    ltspice_verify._cleanup_raw(cir)
    power = four["fund_v"] ** 2 / (2.0 * load_ohm) * MW_PER_W
    return float(four["thd_pct"]), float(power), took


def main(work: Path) -> None:
    model, _points = quick_pentode(TUBE)
    for number, stage in enumerate(STAGES):
        folder = work / f"stage_{number}"
        rest_drop = _rest_drop(model, stage)
        rest_screen = stage.screen_supply - rest_drop
        first_order = (stage.resistor * _mean_screen_current(
            model, stage, rest_screen) - rest_drop)
        settled_drop = _settled_drop(model, stage)
        at_rest = _distortion(model, stage, rest_screen)
        settled = _distortion(
            model, stage, stage.screen_supply - settled_drop)
        print(f"=== {stage.name}: screen at rest {rest_screen:.1f} V; sag "
              f"under a sustained signal {settled_drop - rest_drop:.2f} V "
              f"(first-order estimate {first_order:.2f} V)")
        rows = (
            ("analysis, screen at rest", at_rest["thd"],
             at_rest["pout_fund_mw"], None),
            ("LTspice, hold capacitor",
             *_ltspice(model, stage, folder, settled=False)),
            ("settled, root search", settled["thd"],
             settled["pout_fund_mw"], None),
            ("LTspice, settled run",
             *_ltspice(model, stage, folder, settled=True)),
        )
        for label, thd, power, took in rows:
            tail = "" if took is None else f"   ({took:.1f} s)"
            print(f"  {label:26s} THD {thd:7.3f} %   P1 {power:9.1f} mW{tail}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]))
