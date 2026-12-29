"""LTSpice schematic (.asc) generation from templates.

Generates .asc and .asy files alongside the .sub model file,
so the user can open the schematic in LTSpice and immediately
run a simulation to verify the fitted model.

Templates are in config/templates/ (each in a triode and a pentode
variant):
  - triode.asy / pentode.asy — tube symbol (rectangle with labeled pins)
  - test_*.asc — bare tube DC sweep
  - amp_se_*.asc — SE resistive amplifier
  - amp_se_xfmr_*.asc — SE amplifier with an output transformer
  - amp_cf_*.asc — cathode follower
  - amp_pp_*.asc — push-pull pair on an output transformer

The transformer stages (SE transformer, push-pull) are written with the
operating point of the analysis: a fixed bias on the grid source and the
drive swing, the cathode straight on its return. A screen tap and a
cathode winding are extra windings on the same core; the templates leave
the nets they return to as placeholders, the windings themselves are
generated here.
"""


from __future__ import annotations

import logging
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from lm19.amplifier.constants import (
    CIRCUIT_CF,
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
)
from lm19.amplifier.stage_params import (
    SCREEN_RESISTOR_CIRCUITS,
    TRANSFORMER_CIRCUITS,
)
from lm19.constants import (
    DEFAULT_UB_V,
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
    UG2_CLUSTER_THR,
    UG2_ROUND,
)
from lm19.analysis import grid_level_step, grid_levels
from lm19.io_utils import subcircuit_name
from lm19.plotting.grids import clustered_levels, reads_a_screen

log = logging.getLogger(__name__)

# Template directory relative to this file
_TEMPLATES_DIR = Path(__file__).resolve().parent.parent / "config" / "templates"

# Fallback defaults when measurement data is empty or incomplete
_DEFAULT_UA_MAX = 400       # V — typical anode voltage range
_DEFAULT_UG1_START = -8     # V — typical grid bias start
_DEFAULT_UG1_STOP = 0       # V — grid bias stop
_DEFAULT_STEP = 1           # V — minimum sweep step
_DEFAULT_UG2 = 250          # V — typical screen grid voltage
# The step between two curves of a sweep is written to a millionth of a volt.
_UG1_STEPS_PER_V = 1_000_000


def _grid_sweep(points: List[Dict]) -> Tuple[float, float, float]:
    """``(first, last, step)`` of a sweep of the grid over the levels of a
    scan: from one end of it to the other by the spacing of its levels, a
    curve at each.

    The levels, not the readings: read a hundredth of a volt high, one of them
    made the widest gap between two — 1.01 V for a scan by 1 V — and a sweep
    by that gap ran past the last level without a curve at it."""
    levels = grid_levels(points)
    if not levels:
        return _DEFAULT_UG1_START, _DEFAULT_UG1_STOP, _DEFAULT_STEP
    first, last = levels[0], levels[-1]
    spacing = grid_level_step(levels)
    if spacing is None:
        return first, last, _DEFAULT_STEP
    step = (last - first) / max(1, round((last - first) / spacing))
    # (cut, not rounded: a hair too long, it would miss the last level)
    return first, last, math.floor(step * _UG1_STEPS_PER_V) / _UG1_STEPS_PER_V


def _extract_sweep_params(
    points: List[Dict], topology: str,
) -> Dict[str, str]:
    """Extract DC sweep parameters from measurement points.

    Returns dict with keys: ua_max, ua_step, ug1_start, ug1_stop,
    ug1_step, and optionally ug2.
    """
    ua_values = sorted(set(round(p["ua"], 1) for p in points))

    ua_max = ua_values[-1] if ua_values else _DEFAULT_UA_MAX
    ua_step = _DEFAULT_STEP
    if len(ua_values) >= 2:
        diffs = [ua_values[i + 1] - ua_values[i] for i in range(len(ua_values) - 1)]
        ua_step = max(_DEFAULT_STEP, round(min(diffs)))

    # from the most negative grid level to the least
    ug1_start, ug1_stop, ug1_step = _grid_sweep(points)

    params = {
        "ua_max": str(int(ua_max)),
        "ua_step": str(int(ua_step)),
        "ug1_start": f"{ug1_start:g}",
        "ug1_stop": f"{ug1_stop:g}",
        "ug1_step": f"{ug1_step:.9g}",
    }

    if topology == TOPOLOGY_PENTODE:
        # the middle one of the screen levels as they were read, a level a
        # figure: the middle one of all the readings is as far off its level
        # as a reading may be
        screens = clustered_levels(
            (round(p["ug2"], UG2_ROUND) for p in points if reads_a_screen(p)),
            UG2_CLUSTER_THR)
        params["ug2"] = (f"{screens[len(screens) // 2]:g}" if screens
                         else str(_DEFAULT_UG2))

    return params


def schematic_beside(sub_path: str, tube_type: str, circuit: Optional[str] = None) -> Path:
    """Where a schematic goes that is made with a .sub file: that of the stage
    *circuit*, with none that of the test of the tube."""
    ending = "test" if circuit is None else "amp" if circuit == CIRCUIT_SE else circuit
    return Path(sub_path).parent / f"{subcircuit_name(tube_type)}_{ending}.asc"


def _filled_in(template: Path, values: Dict[str, str]) -> str:
    """The text of a template with its value in the place of each name."""
    text = template.read_text(encoding="utf-8")
    for name, value in values.items():
        text = text.replace("{" + name + "}", value)
    return text


def names_what_ltspice_finds(name: str) -> bool:
    """Whether a schematic may name a file so. LTspice takes the letters of
    another alphabet in it for others - "file not found" - and a sheet with a mark
    of its encoding it does not read at all."""
    return name.isascii()


def _symbol_of(topology: str) -> Path:
    """The symbol of a tube, by the pins it has."""
    return _TEMPLATES_DIR / f"{topology}.asy"


def _symbol_beside(sub_path: str, tube_type: str) -> Path:
    """Where the symbol of a tube goes: LTspice looks for it beside the
    schematic, by the name of the subcircuit."""
    return Path(sub_path).with_name(f"{subcircuit_name(tube_type)}.asy")


def symbols_drawn_over(sub_path: str, tubes: Iterable[str]) -> List[Path]:
    """The symbols of the ``tubes`` beside a .sub file that are none of the
    program's own: drawn over by hand, and lost when a schematic made there
    brings its own."""
    own = [_symbol_of(kind).read_bytes() for kind in (TOPOLOGY_TRIODE, TOPOLOGY_PENTODE)]
    there = [_symbol_beside(sub_path, tube) for tube in tubes]
    return [path for path in there if path.is_file() and path.read_bytes() not in own]


def generate_test_schematic(
    sub_path: str,
    tube_type: str,
    points: List[Dict],
    topology: str,
) -> Optional[str]:
    """Generate LTSpice test schematic (.asc + .asy) next to the .sub file.

    Args:
        sub_path: path to the exported .sub file.
        tube_type: tube type name (e.g. "12AX7").
        points: measurement data points.
        topology: "triode" or "pentode".

    Returns:
        Path to the generated .asc file, or None on error.
    """
    kind = TOPOLOGY_PENTODE if topology == TOPOLOGY_PENTODE else TOPOLOGY_TRIODE
    template, symbol = _TEMPLATES_DIR / f"test_{kind}.asc", _symbol_of(kind)
    for needed in (template, symbol):
        if not needed.exists():
            log.error("Template not found: %s", needed)
            return None

    name = subcircuit_name(tube_type)
    asc_path = schematic_beside(sub_path, tube_type)
    asc_path.write_text(_filled_in(template, {
        "tube_name": name,
        "sub_file": Path(sub_path).name,
        **_extract_sweep_params(points, topology),
    }), encoding="utf-8")
    log.info("Generated test schematic: %s", asc_path)

    _put_the_symbols_beside(sub_path, kind, (name,))
    return str(asc_path)


# ── Amplifier circuit templates ───────────────────────────────────

# The template of each stage, but for the tube it is drawn with.
_AMP_TEMPLATES = {
    CIRCUIT_SE: "amp_se",
    CIRCUIT_SE_XFMR: "amp_se_xfmr",
    CIRCUIT_CF: "amp_cf",
    CIRCUIT_PP: "amp_pp",
}
# Default component values for amplifier schematics
_DEFAULT_RA_OHM = "47k"
_DEFAULT_RK_OHM = "1.5k"
_DEFAULT_RA_AA_OHM = "10k"
_DEFAULT_RA_DC_OHM = "50"       # typical transformer winding resistance
_DEFAULT_SPEAKER_OHM = "8"
_DEFAULT_F_LOW_HZ = 20.0
# Drive of a stage without an operating point of its own: this share of
# the measured grid range.
_DEFAULT_SWING_SHARE = 0.25

# ── transformer windings in an amplifier schematic ──
_GROUND_NET = "0"
_NET_CATHODE_WINDING = "kfb"    # live end of a cathode winding
_NET_SCREEN_WINDING = "sfb"     # screen-side end of a screen winding
_NET_SCREEN_SUPPLY = "sg"       # screen supply of the pentode templates
_NET_SCREEN = "g2"              # a screen behind its series resistor
# Where the generated windings go on the sheet: right of the template.
_WINDING_X0 = 1012
_WINDING_DX = 128
_WINDING_Y = 176
# Pins of the LTspice ``ind`` symbol; the first one carries the phase dot.
_IND_PIN_DOT = (16, 16)
_IND_PIN_FAR = (16, 96)

# ── a resistor in series with the screen ──
# Where the generated resistors go on the sheet: under the windings;
# the capacitor across a resistor stands next to it.
_SCREEN_FEED_Y = 400
_SCREEN_CAP_DX = 64
_SCREEN_CAP_DY = 32
# Pins of the LTspice ``res`` and ``cap`` symbols.
_RES_PINS = ((16, 16), (16, 96))
_CAP_PINS = ((16, 0), (16, 64))
# The capacitor across a screen resistor is sized to hold the drop of
# the rest current for the whole run (time constant, s): the numbers of
# the analysis are those of the screen at its rest voltage.
_SCREEN_HOLD_S = 10.0

# ── the load of a cathode follower ──
# It hangs on a capacitor whose reactance at the signal frequency is
# this share of the load: the load is there for the signal (a two-hundredth
# of a per cent of it is lost, the two standing in quadrature) and leaves
# the rest point alone. (So does the one across the cathode resistor of the
# resistive stage.)
_SIGNAL_HZ = 1000.0
_COUPLING_REACTANCE_SHARE = 1.0e-2
_DEFAULT_FOLLOWER_OHM = "10k"
# A follower with nothing behind its capacitor: the schematic has the resistor
# there, and one of no ohms would be a short.
_NO_LOAD_OHM = "1000Meg"

# ── how long a stage runs ──
# A curved characteristic rectifies: under a signal the mean current of a tube
# leaves that of rest, and a stage with one tube behind a transformer or a
# capacitor comes to it with the time constant of the two. The figures of the
# analysis are those of a signal that lasts, so the run waits before the cycles
# it keeps: this long, or this many periods of the lowest frequency of the
# transformer (a dozen time constants of its primary with a pentode, three or
# four with a tube of a low internal resistance beside the load). Started at
# rest and kept from there on, the run gave the power of neither state.
_SETTLE_S = 0.1
_SETTLE_PERIODS_OF_F_LOW = 2.0
_KEPT_S = 0.02


@dataclass(frozen=True)
class AmpSchematicParams:
    """A stage, as its schematic is told of it: resistances as the values of a
    schematic ("47k", "470"), the windings in turns of the anode winding, voltages
    in volts. A field left as it is — nobody says, and a typical value or the
    middle of the scan stands there."""

    circuit: str = CIRCUIT_SE
    ub: float = DEFAULT_UB_V
    ra_ohm: str = ""                # of the anode, or of the winding in its place
    rk_ohm: str = ""
    # What the cathode of the resistive stage stands at over ground at rest: the
    # bias ``rk_ohm`` was found for. The supplies are given from the cathode, as
    # the analysis has them, and in the schematic they are higher by it; 0 —
    # ``rk_ohm`` is a typical value, and the supplies stay as given.
    cathode_rest_v: float = 0.0
    ra_dc_ohm: str = ""             # the resistance of the anode winding
    pp_ra_dc_ohm: str = ""          # ... of a pair, per half
    # The voltage the stage was analysed at — of a stage with a screen resistor
    # what feeds that; None — the middle screen level of the scan.
    ug2: Optional[float] = None
    # The screen level its tubes were measured at; None — the whole of the scan.
    measured_at: Optional[float] = None
    ra_aa_ohm: str = ""             # from anode to anode of a pair
    # The screen winding of a transformer stage (negative — connected the other
    # way round) means nothing to a triode.
    ul_tap: float = 0.0
    cathode_winding: float = 0.0
    # The bias of a transformer stage or of a follower stands on its grid source;
    # None — the middle of the measured grid range. In a follower it is from the
    # grid to the CATHODE: the source stands on the rest voltage of that.
    ug1_bias: Optional[float] = None
    # 0 — as far as the tube was measured around the bias (a typical one of the
    # resistive stage).
    half_swing: float = 0.0
    # In series with the screen of a pentode, one per tube, and whether a
    # capacitor stands across it.
    screen_resistor_ohm: float = 0.0
    screen_bypass: bool = False
    cf_rk_ohm: str = ""             # the cathode resistor of a follower
    cf_rl_ohm: str = ""             # ... and its load, behind a capacitor
    r_load: str = _DEFAULT_SPEAKER_OHM
    f_low: float = _DEFAULT_F_LOW_HZ        # where the transformer has lost 3 dB

    @property
    def winding_ohm(self) -> str:
        """The resistance of the anode winding of this circuit."""
        return ((self.pp_ra_dc_ohm if self.circuit == CIRCUIT_PP else self.ra_dc_ohm)
                or _DEFAULT_RA_DC_OHM)


def _winding_symbol(
    name: str, column: int, henry: float, rser_ohm: float,
    net_dot: str, net_far: str,
) -> str:
    """Schematic text of one winding with both ends on named nets."""
    x = _WINDING_X0 + column * _WINDING_DX
    lines = [
        f"SYMBOL ind {x} {_WINDING_Y} R0",
        f"SYMATTR InstName {name}",
        f"SYMATTR Value {henry:.6g}",
        f"SYMATTR SpiceLine Rser={rser_ohm:.4g}",
        f"FLAG {x + _IND_PIN_DOT[0]} {_WINDING_Y + _IND_PIN_DOT[1]} {net_dot}",
        f"FLAG {x + _IND_PIN_FAR[0]} {_WINDING_Y + _IND_PIN_FAR[1]} {net_far}",
    ]
    return "\n".join(lines) + "\n"


def _transformer_windings(
    circuit: str,
    *,
    anode_henry: float,
    anode_rdc_ohm: float,
    screen_tap: float,
    cathode_winding: float,
) -> Tuple[str, Dict[str, str], List[str]]:
    """Screen and cathode windings of a transformer stage.

    Returns the schematic text of the windings, the net behind every
    placeholder of the template (ground / the supply where a winding is
    absent — a plain stage) and the names of the windings for the
    coupling statement.

    Both windings are given in turns of the ANODE winding of their own
    tube (``anode_henry``, ``anode_rdc_ohm``): inductance goes with the
    square of the turns, DC resistance with the turns. A cathode winding
    is phased so that the cathode rises when the anode falls; a positive
    screen tap makes the screen follow its own anode, a negative one is
    the same winding connected the other way round. The caller leaves
    out what the stage cannot have (a screen winding on a triode).
    """
    if circuit == CIRCUIT_PP:
        # The primary is one winding tapped in the middle: the half of
        # tube A carries its dot at the anode, that of tube B at the
        # supply. Both screens are fed from one supply net.
        tubes = (("a", False), ("b", True))
        screen_supply = _NET_SCREEN_SUPPLY
        screen_far = _NET_SCREEN_SUPPLY
        screen_key = "screen"
    else:
        # The screen supply of the single-ended template stands on the
        # winding: the winding sits in its return to ground.
        tubes = (("", True),)
        screen_supply = _GROUND_NET
        screen_far = _NET_SCREEN_WINDING
        screen_key = "screen_return"

    block = ""
    nets: Dict[str, str] = {}
    names: List[str] = []
    for tag, dotted_at_supply in tubes:
        key_tag = f"_{tag}" if tag else ""
        cathode_key = "cathode_return" + key_tag
        tube_screen_key = screen_key + key_tag
        nets[cathode_key] = _GROUND_NET
        nets[tube_screen_key] = screen_supply
        if cathode_winding > 0.0:
            live = _NET_CATHODE_WINDING + tag
            ends = ((live, _GROUND_NET) if dotted_at_supply
                    else (_GROUND_NET, live))
            name = "Lk" + tag
            block += _winding_symbol(
                name, len(names), anode_henry * cathode_winding ** 2,
                anode_rdc_ohm * cathode_winding, *ends)
            names.append(name)
            nets[cathode_key] = live
        if screen_tap != 0.0:
            far = screen_far + tag
            ends = ((screen_supply, far)
                    if dotted_at_supply == (screen_tap > 0.0)
                    else (far, screen_supply))
            name = "Ls" + tag
            block += _winding_symbol(
                name, len(names), anode_henry * screen_tap ** 2,
                anode_rdc_ohm * abs(screen_tap), *ends)
            names.append(name)
            nets[tube_screen_key] = far
    return block, nets, names


def _screen_resistors(
    feeds: Dict[str, str], resistor_ohm: float, bypassed: bool,
) -> Tuple[str, Dict[str, str]]:
    """A resistor in series with every screen of the stage (one per
    tube), with a capacitor across it when it is bypassed.

    ``feeds`` — the net each screen placeholder of the template is fed
    from (the screen supply, or the far end of a screen winding).
    Returns the schematic text and the net every screen pin then sits
    on: the feed itself without a resistor.
    """
    if resistor_ohm <= 0.0:
        return "", dict(feeds)
    block = ""
    nets: Dict[str, str] = {}
    for column, (key, feed) in enumerate(feeds.items()):
        tag = key.rpartition("_")[2] if "_" in key else ""
        screen = _NET_SCREEN + tag
        nets[key] = screen
        x = _WINDING_X0 + column * _WINDING_DX
        block += "\n".join([
            f"SYMBOL res {x} {_SCREEN_FEED_Y} R0",
            f"SYMATTR InstName Rg2{tag}",
            f"SYMATTR Value {resistor_ohm:.6g}",
            f"FLAG {x + _RES_PINS[0][0]} {_SCREEN_FEED_Y + _RES_PINS[0][1]}"
            f" {feed}",
            f"FLAG {x + _RES_PINS[1][0]} {_SCREEN_FEED_Y + _RES_PINS[1][1]}"
            f" {screen}",
        ]) + "\n"
        if bypassed:
            cx, cy = x + _SCREEN_CAP_DX, _SCREEN_FEED_Y + _SCREEN_CAP_DY
            block += "\n".join([
                f"SYMBOL cap {cx} {cy} R0",
                f"SYMATTR InstName Cg2{tag}",
                f"SYMATTR Value {_SCREEN_HOLD_S / resistor_ohm:.4g}",
                f"FLAG {cx + _CAP_PINS[0][0]} {cy + _CAP_PINS[0][1]} {feed}",
                f"FLAG {cx + _CAP_PINS[1][0]} {cy + _CAP_PINS[1][1]}"
                f" {screen}",
            ]) + "\n"
    return block, nets


def _operating_point(
    sweep: Dict[str, str],
    ug1_bias: Optional[float],
    half_swing: float,
) -> Tuple[float, float]:
    """Grid bias and drive amplitude of a stage written with its
    operating point (a transformer stage, a cathode follower).

    The bias is the one given or, without one, the middle of the
    measured grid range. The drive is the swing given or — unset — as
    far as the tube was measured around the bias, the meaning an unset
    swing has in the analysis; a bias outside the measured range leaves
    the default share of that range.
    """
    lowest = float(sweep.get("ug1_start", str(_DEFAULT_UG1_START)))
    highest = float(sweep.get("ug1_stop", str(_DEFAULT_UG1_STOP)))
    bias = ug1_bias if ug1_bias is not None else (lowest + highest) / 2.0
    if half_swing > 0.0:
        return bias, half_swing
    reach = min(bias - lowest, highest - bias)
    if reach > 0.0:
        return bias, reach
    return bias, abs(highest - lowest) * _DEFAULT_SWING_SHARE


@dataclass(frozen=True)
class _Transformer:
    """The inductances of an output transformer, H. The primary is the anode
    winding: the whole anode-to-anode winding of a pair, the single winding
    otherwise."""

    primary: float
    secondary: float

    @property
    def half(self) -> float:
        """One tube of a pair works on half the turns of the primary: a
        quarter of its inductance."""
        return self.primary / 4.0


def _output_transformer(
    primary_ohm: float, r_load_ohm: float, f_low: float,
) -> _Transformer:
    """The transformer that shows ``r_load_ohm`` as ``primary_ohm`` and falls by
    3 dB at ``f_low``."""
    # L_primary = Ra_reflected / (2*pi*f_low)
    primary = primary_ohm / (2.0 * math.pi * max(f_low, 1.0))
    # Secondary: L2 = L1 / n², where n² = Ra / Rload (turns ratio squared)
    turns_ratio_sq = primary_ohm / max(r_load_ohm, 1.0)
    return _Transformer(primary, primary / max(turns_ratio_sq, 1.0))


def _supply_values(stage: AmpSchematicParams, scan_ug2: str) -> Dict[str, str]:
    """The supplies of the template: the voltages as the analysis has them, a
    whole volt below is another stage. The screen voltage a caller names is
    the one of the stage; the middle level of the scan (``scan_ug2``) only stands
    in for one that was not named."""
    ub, rest_v = stage.ub, stage.cathode_rest_v
    screen_v = scan_ug2 if stage.ug2 is None else f"{stage.ug2:g}"
    note = ""
    if stage.circuit == CIRCUIT_SE and rest_v > 0.0:
        ub += rest_v
        screen_v = f"{float(screen_v) + rest_v:g}"
        note = (f" (the supplies are higher by the {rest_v:g}V "
                "across Rk)")
    return {"ub": f"{ub:g}", "ug2": screen_v, "supply_note": note}


def _sweep_around_the_rest(stage: AmpSchematicParams, sweep: Dict[str, str]) -> Dict[str, str]:
    """The sweep of the grid as the template has it: from ground. Over the levels
    of the scan as they are - from the cathode - it ended at -1 V under a cathode
    at 7 V, and the stage as it rests, its grid at ground, was not in it."""
    if stage.circuit != CIRCUIT_SE or stage.cathode_rest_v <= 0.0:
        return sweep
    return {**sweep, **{end: f"{float(sweep[end]) + stage.cathode_rest_v:g}" for end in ("ug1_start", "ug1_stop")}}


def _capacitor_for(resistance_ohm: float) -> float:
    """The capacitor, F, that is a wire beside a resistance at the frequency of
    the signal."""
    return 1.0 / (2.0 * math.pi * _SIGNAL_HZ * _COUPLING_REACTANCE_SHARE * resistance_ohm)


def _signal_values(stage: AmpSchematicParams, sweep: Dict[str, str]) -> Dict[str, str]:
    """The input signal of the template and how long it lasts. A transformer
    stage and a cathode follower are written with the operating point of the
    analysis. The bias of the resistive stage stands on its cathode resistor:
    its source has the swing alone - that of the analysis, else a typical one."""
    if stage.circuit in TRANSFORMER_CIRCUITS or stage.circuit == CIRCUIT_CF:
        bias_v, swing_v = _operating_point(sweep, stage.ug1_bias, stage.half_swing)
        amplitude = f"{swing_v:g}"
    else:
        measured_v = abs(float(sweep["ug1_stop"]) - float(sweep["ug1_start"]))
        bias_v = 0.0
        amplitude = (f"{stage.half_swing:g}" if stage.half_swing > 0.0
                     else f"{measured_v * _DEFAULT_SWING_SHARE:.1f}")
    settle_s = _SETTLE_S if stage.circuit == CIRCUIT_CF else max(
        _SETTLE_S, _SETTLE_PERIODS_OF_F_LOW / max(stage.f_low, 1.0))
    return {"vin_ampl": amplitude, "ug1_bias": f"{bias_v:g}",
            "run": f"0 {(settle_s + _KEPT_S) * 1000.0:g}m {settle_s * 1000.0:g}m"}


def _load_values(stage: AmpSchematicParams) -> Tuple[Dict[str, str], _Transformer]:
    """The resistances and the inductances of the template, and the transformer
    those are of. The load of a follower hangs on a capacitor; that of a
    transformer stage sizes the windings."""
    ra_ohm = stage.ra_ohm or _DEFAULT_RA_OHM
    ra_aa_ohm = stage.ra_aa_ohm or _DEFAULT_RA_AA_OHM
    rk_ohm = stage.rk_ohm or _DEFAULT_RK_OHM
    r_load = stage.r_load or _DEFAULT_SPEAKER_OHM
    cf_rl_ohm = stage.cf_rl_ohm or _DEFAULT_FOLLOWER_OHM
    if _parse_resistance(cf_rl_ohm) <= 0.0:
        cf_rl_ohm = _NO_LOAD_OHM
    try:
        of_a_pair = _parse_resistance(ra_aa_ohm)
    except ValueError:
        log.warning("push-pull load %r is not a resistance — the "
                    "schematic uses %s", ra_aa_ohm, _DEFAULT_RA_AA_OHM)
        ra_aa_ohm = _DEFAULT_RA_AA_OHM
        of_a_pair = _parse_resistance(ra_aa_ohm)
    of_one = _parse_resistance(ra_ohm)
    transformer = _output_transformer(
        of_a_pair if stage.circuit == CIRCUIT_PP else of_one, float(r_load), stage.f_low)
    primary, secondary = transformer.primary, transformer.secondary
    return {
        "ra_ohm": ra_ohm,
        "rk_ohm": rk_ohm,
        # (the analysis holds the cathode at its rest voltage)
        "c_k": f"{_capacitor_for(_parse_resistance(rk_ohm)):.4g}",
        "ra_dc_ohm": stage.winding_ohm,
        "ra_aa_ohm": ra_aa_ohm,
        "l_primary": (f"{primary:.1f}" if primary >= 1.0
                      else f"{primary * 1000:.1f}m"),
        "l_secondary": (f"{secondary:.4f}" if secondary >= 0.001
                        else f"{secondary * 1000:.2f}m"),
        "l_half": f"{transformer.half:.6g}",
        "r_load": r_load,
        "cf_rk_ohm": stage.cf_rk_ohm or _DEFAULT_FOLLOWER_OHM,
        "cf_rl_ohm": cf_rl_ohm,
        "c_out": f"{_capacitor_for(_parse_resistance(cf_rl_ohm)):.4g}",
    }, transformer


def _windings_of(stage: AmpSchematicParams, kind: str,
                 transformer: _Transformer) -> Tuple[str, Dict[str, str], List[str]]:
    """The windings of :func:`_transformer_windings`: they exist where there is a
    transformer, that of the screen where there is a screen."""
    wound = stage.circuit in TRANSFORMER_CIRCUITS
    return _transformer_windings(
        stage.circuit,
        anode_henry=transformer.half if stage.circuit == CIRCUIT_PP else transformer.primary,
        anode_rdc_ohm=_parse_resistance(stage.winding_ohm),
        screen_tap=stage.ul_tap if wound and kind == TOPOLOGY_PENTODE else 0.0,
        cathode_winding=stage.cathode_winding if wound else 0.0)


def _screens_of(stage: AmpSchematicParams, kind: str,
                winding_nets: Dict[str, str]) -> Tuple[str, Dict[str, str]]:
    """The text of the resistors before the screens, and what the template says
    of the screens. A resistor stands where there is a screen, in the stages it
    is computed for. Every screen pin of a pentode template sits on a net of its
    own: the supply (or the winding) that feeds it, or — behind a series
    resistor — a net the resistor leads to."""
    series_ohm = (stage.screen_resistor_ohm
                  if kind == TOPOLOGY_PENTODE and stage.circuit in SCREEN_RESISTOR_CIRCUITS
                  else 0.0)
    feeds = ({key: winding_nets[key] for key in ("screen_a", "screen_b")}
             if stage.circuit == CIRCUIT_PP else {"screen": _NET_SCREEN_SUPPLY})
    block, nets = _screen_resistors(feeds, series_ohm, stage.screen_bypass)
    note = (f" via Rg2={series_ohm:.6g}" + (" || Cg2" if stage.screen_bypass else "")
            if series_ohm > 0.0 else "")
    return block, {**nets, "screen_note": note}


def _put_the_symbols_beside(sub_path: str, kind: str, tubes: Iterable[str]) -> None:
    """Copy the symbol of the kind for each of the tubes, over what is there, like
    the .asc and the .sub: a triode symbol of three pins left by an earlier
    export breaks the pinout of a pentode."""
    for tube in dict.fromkeys(tubes):
        shutil.copy2(_symbol_of(kind), _symbol_beside(sub_path, tube))


def generate_amp_schematic(
    sub_path: str, tube_type: str, points: List[Dict], topology: str,
    stage: AmpSchematicParams = AmpSchematicParams(), *, second: Optional[Path] = None,
) -> Optional[str]:
    """Generate the LTspice schematic of an amplifier (.asc + .asy).

    Args:
        sub_path: path to the exported .sub file.
        tube_type: tube type name (e.g. "12AX7").
        points: measurement data points.
        topology: "triode" or "pentode".
        stage: the stage to draw.
        second: the .sub file of the second tube of a pair of two; without it
            both are of the first.

    Returns:
        Path to the generated .asc file, or None on error.
    """
    if stage.cathode_winding < 0.0:
        raise ValueError(
            f"cathode winding cannot be negative: {stage.cathode_winding}")
    if stage.screen_resistor_ohm < 0.0:
        raise ValueError(
            f"screen resistor cannot be negative: {stage.screen_resistor_ohm}")

    kind = TOPOLOGY_PENTODE if topology == TOPOLOGY_PENTODE else TOPOLOGY_TRIODE
    drawn_as = _AMP_TEMPLATES.get(stage.circuit, _AMP_TEMPLATES[CIRCUIT_SE])
    template = _TEMPLATES_DIR / f"{drawn_as}_{kind}.asc"
    if not template.exists():
        log.error("Amp template not found: %s", template)
        return None

    sweep = _extract_sweep_params(points, topology)
    supplies = _supply_values(stage, sweep.pop("ug2", str(_DEFAULT_UG2)))
    loads, transformer = _load_values(stage)
    winding_block, winding_nets, winding_names = _windings_of(stage, kind, transformer)
    screen_block, screens = _screens_of(stage, kind, winding_nets)
    name, sub_file = subcircuit_name(tube_type), Path(sub_path).name
    name_b = subcircuit_name(second.stem) if second else name
    asc_path = schematic_beside(sub_path, tube_type, stage.circuit)
    asc_path.write_text(_filled_in(template, {
        "tube_name": name,
        "tube_name_a": name,
        "tube_name_b": name_b,
        "sub_file": sub_file,
        "sub_file_a": sub_file,
        "sub_file_b": second.name if second else sub_file,
        **supplies,
        **loads,
        **_signal_values(stage, sweep),
        "coupled_windings": "".join(" " + winding for winding in winding_names),
        **winding_nets,
        **screens,
        **_sweep_around_the_rest(stage, sweep),
    }) + winding_block + screen_block, encoding="utf-8")
    log.info("Generated amp schematic: %s", asc_path)
    _put_the_symbols_beside(sub_path, kind, (name, name_b))
    return str(asc_path)


def _parse_resistance(s: str) -> float:
    """Parse resistance string like '47k', '1.5k', '1Meg', '470' → Ohms.

    The suffixes as SPICE reads them, case aside: "meg" is mega, "m" is
    milli -- the value goes into the netlist as written, and the two
    sides of the schematic must agree on it."""
    s = s.strip()
    sl = s.lower()
    if sl.endswith("meg"):
        return float(s[:-3]) * 1e6
    if sl.endswith("k"):
        return float(s[:-1]) * 1000
    if sl.endswith("m"):
        return float(s[:-1]) * 1e-3
    return float(s)
