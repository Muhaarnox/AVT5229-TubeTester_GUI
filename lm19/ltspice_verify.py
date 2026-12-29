"""LTspice verification of the amplifier analysis.

Builds a purpose-built netlist that reproduces the engine's exact
idealization — fixed grid bias (V-source, no Rk auto-bias), fixed screen
supply, ideal DC feed (huge choke / perfectly-coupled transformer halves)
— fits the current measurement points into a ``.sub`` (the same
``fit_and_export_spice`` path the SPICE export uses), runs an LTspice
batch ``.tran`` with a sine drive and reads THD/HD2..HD9/fundamental
power back from the ``.four`` table in the ``.log`` file.

Sine is the correct probe: every engine distortion method models a
sinusoidal Ug1 drive on a static load line — by design;
optional extras are an amplitude sweep and a two-tone SMPTE IMD run
(numpy FFT over the ``.raw`` output).

No Qt imports — the UI drives this through ``app.workers.AmpVerifyWorker``.
"""

from __future__ import annotations

import datetime as dt
import logging
import math
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from lm19.io_utils import make_unique_path
from lm19.ltspice_raw import LTSPICE_EXE, get_variable, parse_raw
from lm19.amplifier.constants import (
    CIRCUIT_CF,
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    # the two tones of the analysis itself: one set of figures for both
    IMD_A1_FRACTION,
    IMD_A2_FRACTION,
    IMD_F1_HZ,
    IMD_F2_HZ,
)
from lm19.amplifier.distortion import load_per_anode
from lm19.amplifier.loadlines import follower_ac_load
from lm19.amplifier.stage_params import (
    SCREEN_RESISTOR_CIRCUITS,
    TRANSFORMER_CIRCUITS,
)
from lm19.constants import (
    TOPOLOGY_TRIODE_CONNECTED,
    MW_PER_W,
    MA_PER_A,
    OHM_PER_KOHM,
    PERCENT,
)
from lm19.tube_model_base import (
    MODEL_REGISTRY,
    MODEL_TYPE_KOREN,
)
from lm19.tube_params import tube_of_reference_model

if TYPE_CHECKING:
    from lm19.amp_engine import AmpParams

log = logging.getLogger(__name__)

# ── module local constants ──
VERIFY_F0_HZ = 1000.0          # mid-band: ideal-feed elements transparent
VERIFY_N_HARMONICS = 9         # HD2..HD9 — matches engine chebyshev/dft
_SETTLE_CYCLES = 10            # transient settling before measurement
_MEASURE_CYCLES = 5            # .four averaging window, whole cycles
_STEPS_PER_CYCLE = 500         # .tran max step = period / this
# A single-ended stage with a transformer, and a cathode follower with a
# load behind a capacitor, swing around the point of the MEAN current: a
# curved characteristic rectifies, and the winding (the capacitor) lets no
# direct voltage stand where there was none. The circuit comes there by
# itself: its inductance (capacitance) has a time constant of this many
# periods of the slowest tone with the load, several times that with a tube
# of low internal resistance beside it — small enough to settle in the run,
# large enough to be no load of its own (a sixtieth of it, in quadrature:
# the second harmonic of a pentode, half cancelled as it is, keeps its third
# digit; at five periods it was 1.4 % off).
_FEED_SETTLE_PERIODS = 10.0
# ... and the run waits this many periods before the cycles it measures: six
# of those time constants of a pentode. Its steps are longer than those of a
# run that waits for nothing: the harmonics do not notice.
_FEED_SETTLE_CYCLES = 60
_FEED_STEPS_PER_CYCLE = 200
# A run that is not there yet — the voltage across the load averages to more
# than this share of its fundamental — waits this many times as long, twice
# at most (a triode of low internal resistance).
_FEED_SETTLED_SHARE = 5e-4
_FEED_SETTLE_LONGER = 4
_FEED_SETTLE_TRIES = 3
# The two tones: the slow one sets the inductance and the fast one the step of
# the run, so both are taken nearer to their limits.
_IMD_FEED_SETTLE_PERIODS = 2.0
_IMD_FEED_SETTLE_CYCLES = 30
_IMD_STEPS_PER_CYCLE = 100
# The primary of a pair carries no net direct current of the signal: there
# the choke reactance, in units of the load R at f0, is sized by the RUN
# LENGTH and keeps its rest state while the signal is on.
_IDEAL_FEED_XL_FACTOR = 1e5
# Time constant of an element that holds its rest state for the longest run
# (two-tone, a fraction of a second): the drop on a half of a primary, on a
# bypassed screen resistor.
_DC_HOLD_S = 100.0
# The grid of a cathode follower is biased against the REST voltage of
# its cathode: a resistor reads it and a capacitor holds it for the run.
# Large enough not to load the stage (a thousandth of a kilohm-range
# load), small enough for the simulator's leakage currents (fractions
# of a nanoampere into the grid node) to drop millivolts on it — at
# a gigaohm they shifted the bias by more than a volt.
_FOLLOWER_HOLD_OHM = 1e7
# A run that shows where a bypassed screen resistor SETTLES under a
# signal that lasts: its capacitor is given a time constant of this many
# signal periods (the screen stands still for the signal, yet follows
# its mean current), and the run waits this many of those time constants
# before the cycles it measures.
_SCREEN_SETTLE_PERIODS = 20.0
_SCREEN_SETTLE_TIME_CONSTANTS = 10.0
_POLL_INTERVAL_S = 0.2         # stop-callback poll while LTspice runs
LTSPICE_RUN_TIMEOUT_S = 120.0
# How long a stopped batch run is given to exit. A run that stalled with
# every thread spinning can take longer than five seconds to go after it
# is killed, and while it lives it keeps every logical processor busy.
LTSPICE_EXIT_WAIT_S = 30.0
# Why the wait for a batch run ended before the run did.
_RUN_STOPPED = "stopped"
_RUN_TIMED_OUT = "timed out"
# Amplitude-sweep drive levels, as shares of the drive of the stage: the last
# is the stage itself, the others are the same tubes at another drive.
FULL_DRIVE = 1.0
SWEEP_FRACTIONS = (0.25, 0.5, 0.75, FULL_DRIVE)
# SMPTE two-tone IMD: the tones and their amplitudes are those of the
# analysis (lm19.amplifier.constants)
_IMD_SETTLE_CYCLES_F1 = 3      # settle in low-tone periods
_IMD_MEASURE_CYCLES_F1 = 8     # FFT window: whole 60 Hz periods
_MIN_FUND_V = 1e-6             # guard against degenerate .four output


# What a check is busy with (``progress`` of :func:`run_verification`), a code
# and its figures: the models of the tubes, a run of ``n`` of ``total``, the run
# of the two tones. In words by the keys report.Verify_step_<code>.
VERIFY_STEP_MODEL = "tube_model"
VERIFY_STEP_RUN = "drive_run"
VERIFY_STEP_IMD = "two_tone_run"
VERIFY_STEPS = frozenset({VERIFY_STEP_MODEL, VERIFY_STEP_RUN, VERIFY_STEP_IMD})

# What a result says of a check (``VerifyResult.warnings``): that it was
# stopped before its end, that a stage had not come to its mean current, that
# the run at one of the drives (that of the two tones) failed and is left out,
# that LTspice outlived being stopped. In words by the keys
# report.Verify_warn_<code>; beside them stand the codes of the fit of the
# model that was simulated (MODEL_WARNING_CODES), in the words of a fit.
VERIFY_WARN_CANCELLED = "check_stopped"
VERIFY_WARN_NOT_SETTLED = "not_settled"
VERIFY_WARN_RUN_FAILED = "run_failed"
VERIFY_WARN_IMD_FAILED = "imd_failed"
VERIFY_WARN_OUTLIVED = "outlived"
VERIFY_WARNING_CODES = frozenset({
    VERIFY_WARN_CANCELLED, VERIFY_WARN_NOT_SETTLED, VERIFY_WARN_RUN_FAILED,
    VERIFY_WARN_IMD_FAILED, VERIFY_WARN_OUTLIVED,
})
# Why a run gave nothing (``LtspiceVerifyError``) — in words by the keys
# report.Verify_err_<code>.
VERIFY_ERR_TIMED_OUT = "timed_out"
VERIFY_ERR_STILL_RUNS = "still_runs"
VERIFY_ERR_EXITED = "exited"
VERIFY_ERR_NO_FIGURES = "no_figures"
VERIFY_ERR_NO_TONES = "no_tones"
VERIFY_ERR_SCREEN_ON_ANODE = "screen_on_anode"
VERIFY_ERROR_CODES = frozenset({
    VERIFY_ERR_TIMED_OUT, VERIFY_ERR_STILL_RUNS, VERIFY_ERR_EXITED,
    VERIFY_ERR_NO_FIGURES, VERIFY_ERR_NO_TONES, VERIFY_ERR_SCREEN_ON_ANODE,
})
# The two tubes of a pair made of two, as the netlist, the panel and the
# report name them, and what the name of the subcircuit of the second ends
# with.
PAIR_TUBES = ("A", "B")
_SECOND_TUBE_SUFFIX = "_B"
# The node of a netlist no direct voltage is left on once it has settled.
_MEAN_FREE_NODE = {CIRCUIT_SE_XFMR: "V(out)", CIRCUIT_CF: "V(outl)"}


class LtspiceVerifyError(RuntimeError):
    """LTspice missing, crashed, timed out, or produced unparsable output.

    ``code`` (one of ``VERIFY_ERROR_CODES``) and ``figures`` are for whoever
    says it in the language of the window; the message is for the log, and
    stands for the words of a failure without a code."""

    def __init__(self, message: str, code: str = "",
                 **figures: object) -> None:
        super().__init__(message)
        self.code = code
        self.figures = figures


class SecondTubeError(LtspiceVerifyError):
    """The second tube of a pair made of two has no model to be simulated
    by: the pair is not simulated — two copies of the first are another."""

    def __init__(self, tube: str, failure: Exception) -> None:
        super().__init__(f"no model of the second tube of the pair, {tube}: "
                         f"{failure}")
        self.tube = tube
        self.failure = failure


class _Cancelled(Exception):
    """Internal: stop() raised between/inside runs. ``outlived`` — the process
    id of the run in flight when it outlived being stopped (``None`` when it
    ended)."""

    def __init__(self, outlived: Optional[int] = None) -> None:
        super().__init__("the check was stopped")
        self.outlived = outlived


def ltspice_available(exe: Optional[str] = None) -> bool:
    """``exe`` — configured override (``app.json: ltspice_exe``);
    empty/None falls back to the standard install path."""
    return Path(exe or LTSPICE_EXE).exists()


def resolve_verify_workdir(config_dir: str, anchor: Path) -> Path:
    """Working directory for one verification run.

    ``config_dir`` (``app.json: ltspice_verify_dir``) empty → a fresh
    system temp directory. Otherwise a per-run ``verify_<timestamp>``
    subdirectory under it (relative paths resolve against *anchor*, the
    application folder — same rule as ``measurements_dir``); same-second
    runs get the ``_1`` collision suffix.
    """
    if not config_dir.strip():
        return Path(tempfile.mkdtemp(prefix="lm19_verify_"))
    base = Path(config_dir)
    if not base.is_absolute():
        base = anchor / base
    base.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("verify_%Y%m%d_%H%M%S")
    return make_unique_path(base / stamp)


@dataclass
class VerifyTube:
    """A tube of the stage, as its model is made: from its own points in the
    mode they were taken in, or as the loaded ``model`` stands (see
    :class:`VerifyRequest`)."""

    tube_type: str
    topology: str
    points: List[Dict]
    data_label: str = ""
    model: Optional[object] = None


@dataclass
class VerifyRequest:
    """One verification job — mirrors the analysis the user just ran."""

    circuit: str                  # "se" | "se_xfmr" | "cf" | "pp"
    tube_type: str
    topology: str                 # fitter topology (triode/pentode/…)
    points: List[Dict]
    model_type: str = MODEL_TYPE_KOREN
    ub: float = 250.0
    ra_kohm: float = 5.0          # se/cf/se_xfmr: load; pp: Ra_aa
    ug1_bias: float = -7.0
    half_swing: float = 5.0
    ug2: Optional[float] = None   # required for pentode topologies
    ul_tap: float = 0.0           # 0 = fixed screen; else screen-winding turns / anode turns
    cathode_winding: float = 0.0  # cathode-winding turns / anode turns
    ra_dc_kohm: float = 0.0       # DC resistance of the anode winding (each half in pp)
    # cathode follower: its cathode resistor and the external load behind
    # a capacitor (0 = none); ``ra_kohm`` is then their parallel value
    cf_rk_kohm: float = 0.0
    cf_rl_kohm: float = 0.0
    # resistor in series with the screen (0 = none), what feeds it
    # (0 = ``ug2``) and whether a capacitor stands across it
    screen_resistor_kohm: float = 0.0
    screen_supply: float = 0.0
    screen_bypass: bool = False
    amp_sweep: bool = False
    imd: bool = False
    data_label: str = ""          # which series the points came from
    # Loaded model object (TubeModelProtocol): when set, its parameters
    # are exported as-is (no refit) — the exact model the analysis used.
    model: Optional[object] = None
    # The second tube of a pair made of two (the fields above are the first
    # one's then); None — a single tube, or a pair of one tube twice.
    tube_b: Optional[VerifyTube] = None


def stage_fields_from_analysis(params: "AmpParams") -> Dict[str, float]:
    """Circuit-dependent fields of a :class:`VerifyRequest`, read off the
    parameters of the analysis that is being verified.

    The analysis keeps one set of load fields per circuit, the request
    takes a single load, a single winding resistance and the windings.
    SINGLE mapping between the two: a request assembled field by field
    at a call site ends up simulating another stage than the one that
    was analysed. A stage without a transformer has neither windings
    nor winding resistance — the engine drops them there as well. A
    cathode follower has its own two loads: the cathode resistor and
    the external load; the single load of the request is what the
    signal sees, the two in parallel. A screen resistor is fed from
    the anode supply unless the analysis names another voltage; a
    cathode follower has none.
    """
    circuit = params.circuit
    cf_rk = cf_rl = 0.0
    if circuit == CIRCUIT_PP:
        load, ra_dc = params.pp_raa, params.pp_ra_dc
    elif circuit == CIRCUIT_SE_XFMR:
        load, ra_dc = params.ra, params.ra_dc
    elif circuit == CIRCUIT_CF:
        cf_rk, cf_rl = params.cf_rk, params.cf_rl
        load, ra_dc = follower_ac_load(cf_rk, cf_rl), 0.0
    else:
        load, ra_dc = params.ra, 0.0
    has_windings = circuit in TRANSFORMER_CIRCUITS
    resistor = (float(params.screen_resistor or 0.0)
                if circuit in SCREEN_RESISTOR_CIRCUITS else 0.0)
    return {
        "ra_kohm": float(load),
        "ra_dc_kohm": float(ra_dc),
        "ul_tap": float(params.ul_tap or 0.0) if has_windings else 0.0,
        "cathode_winding": (float(params.cathode_winding or 0.0)
                            if has_windings else 0.0),
        "cf_rk_kohm": float(cf_rk),
        "cf_rl_kohm": float(cf_rl),
        "screen_resistor_kohm": resistor,
        "screen_supply": (float(params.screen_supply or params.ub)
                          if resistor else 0.0),
        "screen_bypass": bool(resistor and params.screen_bypass),
    }


@dataclass
class VerifyRun:
    """One sine run at one drive level."""

    half_swing: float
    thd_pct: float
    hd_pct: Dict[int, float]
    pout_fund_mw: float
    ia_avg_ma: Optional[float]          # of the first tube
    share: float = FULL_DRIVE           # of the drive of the stage
    ia_avg_b_ma: Optional[float] = None  # ... of the second of a pair of two


@dataclass
class SimulatedTube:
    """What a tube was simulated by, piece by piece, for whoever says it in
    words: the type of the model, whether it is the model of the analysis (as
    against a fresh fit) and of which tube of the reference ("" — fitted to
    data), the data and the error of a fresh fit."""

    model_type: Optional[str] = None
    model_loaded: bool = False
    reference_tube: str = ""
    data_label: str = ""
    fit_rms_ma: Optional[float] = None


@dataclass
class VerifyResult:
    runs: List[VerifyRun] = field(default_factory=list)
    imd: Optional[Dict] = None    # {"imd2": pct, "imd3": pct}
    basis: str = ""               # what LTspice actually simulated
    # the same, piece by piece, for whoever says it in words: the type
    # of the model, whether it is the model of the analysis (as against
    # a fresh fit), the data the points came from
    model_type: Optional[str] = None
    model_loaded: bool = False
    # ... and the tube of a model of the reference ("" — one fitted to data)
    reference_tube: str = ""
    data_label: str = ""
    fit_rms_ma: Optional[float] = None
    # what to know of the check, a code with its figures each: those of the
    # check itself (VERIFY_WARNING_CODES) and of the fit of its model
    warnings: List[Dict] = field(default_factory=list)
    workdir: str = ""             # netlists/logs kept for traceability
    # the second tube of a pair made of two; the fields above are the first's
    tube_b: Optional[SimulatedTube] = None

    @property
    def tubes(self) -> List[SimulatedTube]:
        """What stood in the circuit: one tube, or the two of a pair made of
        two in their order."""
        first = SimulatedTube(self.model_type, self.model_loaded,
                              self.reference_tube, self.data_label,
                              self.fit_rms_ma)
        return [first] if self.tube_b is None else [first, self.tube_b]

    @property
    def stage_run(self) -> Optional[VerifyRun]:
        """The run at the drive of the stage: its figures are the stage's,
        those of the others are not. ``None`` — the check was stopped before
        it, or it failed."""
        return next((run for run in self.runs if run.share >= FULL_DRIVE), None)


@dataclass(frozen=True)
class TubeModelFile:
    """The model of a tube as a netlist calls it: the file, the subcircuit in
    it, whether that has a pin for the screen, and what its anode pin carries
    for a milliampere of the anode (``SpiceFitResult.load_per_anode``)."""

    path: str
    subcircuit: str
    pentode: bool
    load_per_anode: float = 1.0


# ── netlist construction (pure, unit-tested) ─────────────────────────


def _sine(bias: float, amp: float, freq: float, phase_deg: float = 0.0) -> str:
    if phase_deg:
        return f"SINE({bias:g} {amp:g} {freq:g} 0 0 {phase_deg:g})"
    return f"SINE({bias:g} {amp:g} {freq:g})"


@dataclass
class _Netlist:
    """The netlist of a run, put together element by element (:meth:`text`).

    The circuits reproduce the engine's load-line IDEALIZATIONS: fixed
    bias from a V-source, ideal DC feed, ideal transformer. They do not
    reproduce its formulas. A screen tap (``ul_tap``) and a cathode
    winding (``cathode_winding``) are real windings, perfectly coupled
    to the anode winding: the electrode voltages and the share of the
    screen and cathode currents in the load come out of the circuit
    itself, which is what makes the comparison independent.

    The output node is always ``out`` and carries the anode-winding voltage
    (the cathode voltage of a follower).
    """

    circuit: str
    # The model of the tube, and of the second one of a pair made of two;
    # without that both tubes of a pair are the first.
    sub_path: str
    sub_name: str
    pentode: bool
    ub: float
    # The load on the anode winding. Of a cathode follower it is the load the
    # signal sees, which is not in the netlist.
    ra_ohm: float
    # Of a cathode follower the grid-to-CATHODE voltage at rest: the grid source
    # stands on the rest voltage of the cathode, read through a hold
    # network, so the rest point comes out of the circuit and is not
    # handed over from the analysis.
    bias_v: float
    # The drive against ground.
    amp_v: float
    # The supply the screen (or its winding) is returned to.
    ug2_v: Optional[float] = None
    # Turns relative to the ANODE winding, both; a negative tap is the screen
    # winding connected the other way round.
    ul_tap: float = 0.0
    cathode_winding: float = 0.0
    # The DC resistance of the anode winding (of each half in push-pull). In the
    # engine it takes the drop of the direct current and nothing of the signal,
    # and the other windings carry the same drop in proportion to their turns.
    # Here that is a resistor in the supply lead of the winding with a capacitor
    # across it, plus sources that hand the drop on to the cathode and screen
    # windings. The direct current is the mean one of the signal in a
    # single-ended stage (the run waits for it, ``_FEED_SETTLE_CYCLES``) and
    # that of rest in a pair.
    ra_dc_ohm: float = 0.0
    # A cathode follower: its resistor to ground, and the external load behind a
    # capacitor (0 — none).
    cf_rk_ohm: float = 0.0
    cf_rl_ohm: float = 0.0
    # Between what feeds the screen (``ug2_v``, or the screen winding returned
    # to it) and the screen itself — a real resistor, so the screen follows its
    # own current. The bypass is a capacitor across it, far too large to move
    # within a run: the screen then keeps the drop of its rest current, which is
    # how the analysis treats a bypassed resistor. A triode has no screen and
    # gets neither.
    screen_resistor_ohm: float = 0.0
    screen_bypass: bool = False
    # The other state of a bypassed resistor: the one a signal that lasts leaves
    # it in. The capacitor is then small enough to follow the mean screen
    # current, and the run waits for it to do so before the cycles it measures
    # (single tone only).
    screen_settled: bool = False
    # How long a stage that swings around its mean current is given to come
    # there (:func:`has_settled` tells whether it did).
    settle_cycles: int = _FEED_SETTLE_CYCLES
    f0: float = VERIFY_F0_HZ
    # {"f1", "a1", "f2", "a2"}: replaces the single sine
    two_tone: Optional[Dict[str, float]] = None
    tube_b: Optional[TubeModelFile] = None

    def __post_init__(self) -> None:
        self._first = TubeModelFile(self.sub_path, self.sub_name, self.pentode)
        self._second = self.tube_b or self._first
        self._has_screen = self._first.pentode or self._second.pentode
        # what comes to its mean under the signal; the others hold their rest
        # state
        self._settles = self.circuit in (CIRCUIT_SE_XFMR, CIRCUIT_CF)
        self._lines: List[str] = []
        # Extra windings on the output-transformer core, in netlist order.
        self._core_windings: List[str] = []

    def text(self) -> str:
        """The netlist; :class:`LtspiceVerifyError` for a stage the analysis
        does not compute either."""
        self._refuse_what_is_no_stage()
        self._lines = [f"* LM19 amplifier verification ({self.circuit})",
                       f'.include "{self.sub_path}"']
        if self.tube_b is not None:
            self._lines.append(f'.include "{self.tube_b.path}"')
        self._core_windings = []
        stage = {CIRCUIT_SE: self._resistive_stage, CIRCUIT_CF: self._cathode_follower,
                 CIRCUIT_SE_XFMR: self._transformer_stage, CIRCUIT_PP: self._pair,
                 }.get(self.circuit)
        if stage is None:
            raise LtspiceVerifyError(f"unknown circuit '{self.circuit}'")
        stage()
        self._add(*self._what_is_run(),
                  ".options plotwinsize=0",
                  ".end")
        return "\n".join(self._lines) + "\n"

    def _add(self, *lines: str) -> None:
        self._lines.extend(lines)

    def _refuse_what_is_no_stage(self) -> None:
        circuit = self.circuit
        if self.tube_b is not None and circuit != CIRCUIT_PP:
            raise LtspiceVerifyError(f"circuit '{circuit}' has no second tube")
        if self._has_screen and self.ug2_v is None:
            raise LtspiceVerifyError("pentode verification requires Ug2")
        if self.cathode_winding < 0.0:
            raise LtspiceVerifyError("cathode winding fraction must be >= 0")
        if self.ra_dc_ohm < 0.0:
            raise LtspiceVerifyError("winding resistance must be >= 0")
        if ((self.ul_tap != 0.0 or self.cathode_winding != 0.0 or self.ra_dc_ohm != 0.0)
                and circuit not in TRANSFORMER_CIRCUITS):
            # no transformer, no winding to tap — the engine refuses it too
            raise LtspiceVerifyError(
                "a screen tap, a cathode winding or a winding resistance "
                f"needs an output transformer; circuit '{circuit}' has none")
        if self.screen_resistor_ohm < 0.0:
            raise LtspiceVerifyError("screen resistor must be >= 0")
        if self.screen_resistor_ohm and circuit not in SCREEN_RESISTOR_CIRCUITS:
            # the analysis does not compute it there either
            raise LtspiceVerifyError(
                f"a screen resistor is not computed for circuit '{circuit}'")
        if self.screen_settled and not (
                self._has_screen and self.screen_resistor_ohm and self.screen_bypass
                and self.two_tone is None):
            raise LtspiceVerifyError(
                "only a bypassed screen resistor settles under a signal, and "
                "the settled run is a single tone")

    # ── the four circuits ──

    def _resistive_stage(self) -> None:
        self._add(f"Vub ub 0 {self.ub:g}",
                  f"Ra ub out {self.ra_ohm:g}")
        self._tube("U", "out", "g", "0")
        self._grid("g")
        if self._has_screen:
            self._add(f"Vg2 {self._screen_feed('g2')} 0 {self.ug2_v:g}")

    def _cathode_follower(self) -> None:
        if self.cf_rk_ohm <= 0.0:
            raise LtspiceVerifyError(
                "a cathode follower needs its cathode resistor")
        self._add(f"Vub ub 0 {self.ub:g}")
        self._tube("U", "ub", "g", "out")
        self._add(f"Rk out 0 {self.cf_rk_ohm:g}")
        if self.cf_rl_ohm > 0.0:
            # the external load hangs on a capacitor: it loads the
            # signal and takes no direct current
            self._add(f"Cl out outl {self._settle_s / self.cf_rl_ohm:g}",
                      f"Rl outl 0 {self.cf_rl_ohm:g}")
        # the bias is grid to cathode AT REST: the grid source stands on
        # the cathode's rest voltage, held for the length of the run
        self._add(f"Rhold out gref {_FOLLOWER_HOLD_OHM:g}",
                  f"Chold gref 0 {_DC_HOLD_S / _FOLLOWER_HOLD_OHM:g}")
        self._grid("g", ref="gref")
        if self._has_screen:
            # screen rides on the cathode: constant Vg2k, as the model sees
            self._add(f"Vg2 g2 out {self.ug2_v:g}")

    def _transformer_stage(self) -> None:
        """An ideal transformer: the load across the anode winding (the
        others couple to it), and nothing in the way of a direct current
        but the resistance of the winding."""
        self._add(f"Vub ub 0 {self.ub:g}")
        feed = self._winding_feed("")
        self._add(f"Lfeed {feed} a {self._core_henry:g}",
                  f"Rl {feed} a {self.ra_ohm:g}",
                  # (a controlled source: with a behavioural one LTspice itself
                  # fell in every third run)
                  f"Eout out 0 a {feed} 1",
                  "Rdum out 0 1G")
        cathode = self._cathode("", anode_dotted_at_supply=True, feed=feed)
        self._tube("U", "a", "g", cathode)
        self._grid("g")
        if self._has_screen:
            self._screen("g2", "", anode_dotted_at_supply=True, feed=feed)
        if self._core_windings:
            self._add(f"K1 Lfeed {' '.join(self._core_windings)} 1")

    def _pair(self) -> None:
        """Ideal center-tapped output transformer: perfectly-coupled primary
        halves, Ra_aa across the whole primary. The class-AB kink emerges
        from the circuit itself (same physics the joint-solve models)."""
        self._add(f"Vub ub 0 {self.ub:g}")
        feed_a, feed_b = self._winding_feed("a"), self._winding_feed("b")
        self._add(f"L1 a1 {feed_a} {self._core_henry:g}",
                  f"L2 {feed_b} a2 {self._core_henry:g}",
                  f"Rl a1 a2 {self.ra_ohm:g}")
        cathode_a = self._cathode("a", anode_dotted_at_supply=False, feed=feed_a)
        cathode_b = self._cathode("b", anode_dotted_at_supply=True, feed=feed_b)
        self._tube("A", "a1", "ga", cathode_a, g2="g2a")
        self._tube("B", "a2", "gb", cathode_b, g2="g2b", tube=self._second)
        self._grid("ga")
        self._grid("gb", phase=180.0)
        # each screen winding follows ITS OWN anode half
        if self._first.pentode:
            self._screen("g2a", "a", anode_dotted_at_supply=False, feed=feed_a)
        if self._second.pentode:
            self._screen("g2b", "b", anode_dotted_at_supply=True, feed=feed_b)
        self._add(f"K1 L1 L2 {' '.join(self._core_windings + ['1'])}",
                  "Eout out 0 a1 a2 1",
                  "Rdum out 0 1G")

    # ── what they are made of ──

    @property
    def _settle_s(self) -> float:
        """The time constant of an element that comes to its mean, s."""
        if self.two_tone is None:
            return _FEED_SETTLE_PERIODS / self.f0
        return _IMD_FEED_SETTLE_PERIODS / self.two_tone["f1"]

    @property
    def _core_henry(self) -> float:
        """The inductance of the anode winding (of a half in push-pull)."""
        return (self._settle_s * self.ra_ohm if self._settles
                else _IDEAL_FEED_XL_FACTOR * self.ra_ohm / (2 * math.pi * self.f0))

    def _tube(self, ref: str, anode: str, grid: str, cathode: str,
              g2: str = "g2", tube: Optional[TubeModelFile] = None) -> None:
        tube = tube or self._first
        screen = f" {g2}" if tube.pentode else ""
        self._add(f"X{ref} {anode} {grid} {cathode}{screen} {tube.subcircuit}")

    def _grid(self, node: str, phase: float = 0.0, ref: str = "0") -> None:
        tones = self.two_tone
        if tones is None:
            self._add(f"Vg{node} {node} {ref} "
                      + _sine(self.bias_v, self.amp_v, self.f0, phase))
            return
        mid = f"{node}m"
        self._add(f"Vg1{node} {node} {mid} "
                  + _sine(self.bias_v, tones["a1"], tones["f1"], phase),
                  f"Vg2{node} {mid} {ref} "
                  + _sine(0.0, tones["a2"], tones["f2"], phase))

    def _winding_feed(self, tag: str) -> str:
        """Supply-side node of an anode winding: the supply itself, or
        the far end of the winding's DC resistance."""
        if self.ra_dc_ohm == 0.0:
            return "ub"
        node = f"c{tag}"
        hold_s = self._settle_s if self._settles else _DC_HOLD_S
        self._add(f"Rdc{tag} ub {node} {self.ra_dc_ohm:g}",
                  f"Cdc{tag} ub {node} {hold_s / self.ra_dc_ohm:g}")
        return node

    def _on_the_core(self, name: str, dotted: str, far: str, turns: float) -> None:
        """A winding of ``turns`` relative to the anode winding."""
        self._add(f"{name} {dotted} {far} {self._core_henry * turns ** 2:g}")
        self._core_windings.append(name)

    def _cathode(self, tag: str, anode_dotted_at_supply: bool, feed: str) -> str:
        """Cathode node of a tube: ground, or the live end of its
        cathode winding. The winding is phased so that the cathode rises
        when the anode falls (negative feedback); its cold end is lifted
        by the winding's share of the DC drop."""
        if self.cathode_winding == 0.0:
            return "0"
        node, cold = f"k{tag}", "0"
        if feed != "ub":
            cold = f"kc{tag}"
            self._add(f"Ek{tag} {cold} 0 ub {feed} {self.cathode_winding:g}")
        ends = (node, cold) if anode_dotted_at_supply else (cold, node)
        self._on_the_core(f"Lk{tag}", *ends, self.cathode_winding)
        return node

    def _screen_feed(self, node: str) -> str:
        """Node the supply of a screen (or its winding) ends at: the
        screen itself, or the far end of its series resistor."""
        if self.screen_resistor_ohm == 0.0:
            return node
        far = f"{node}f"
        self._add(f"R{node} {far} {node} {self.screen_resistor_ohm:g}")
        if self.screen_bypass:
            hold_s = (_SCREEN_SETTLE_PERIODS / self.f0 if self.screen_settled
                      else _DC_HOLD_S)
            self._add(f"C{node} {far} {node} {hold_s / self.screen_resistor_ohm:g}")
        return far

    def _screen(self, screen: str, tag: str, anode_dotted_at_supply: bool,
                feed: str) -> None:
        """Screen feed: its own supply, or a winding returned to that
        supply. A positive tap makes the screen follow its own anode —
        down to the DC drop of the anode winding."""
        node = self._screen_feed(screen)
        if self.ul_tap == 0.0:
            self._add(f"V{screen} {node} 0 {self.ug2_v:g}")
            return
        supply = f"s{screen}"
        if feed == "ub":
            self._add(f"V{screen} {supply} 0 {self.ug2_v:g}")
        else:
            drop = f"m{screen}"
            self._add(f"V{screen} {supply} {drop} {self.ug2_v:g}",
                      f"E{screen} {drop} 0 {feed} ub {self.ul_tap:g}")
        ends = ((supply, node) if anode_dotted_at_supply == (self.ul_tap > 0.0)
                else (node, supply))
        self._on_the_core(f"Ls{tag}", *ends, self.ul_tap)

    # ── the run ──

    def _what_is_run(self) -> List[str]:
        """How long the run waits, what it measures and by what step."""
        tones = self.two_tone
        if tones is not None:
            t_start = (_IMD_FEED_SETTLE_CYCLES if self._settles
                       else _IMD_SETTLE_CYCLES_F1) / tones["f1"]
            t_end = t_start + _IMD_MEASURE_CYCLES_F1 / tones["f1"]
            max_step = 1.0 / (tones["f2"] * (
                _IMD_STEPS_PER_CYCLE if self._settles else _STEPS_PER_CYCLE))
            return [f".tran 0 {t_end:g} {t_start:g} {max_step:g}"]
        f0 = self.f0
        t_start = (self.settle_cycles if self._settles else _SETTLE_CYCLES) / f0
        if self.screen_settled:
            t_start = max(t_start, _SCREEN_SETTLE_TIME_CONSTANTS
                          * _SCREEN_SETTLE_PERIODS / f0)
        t_end = t_start + _MEASURE_CYCLES / f0
        max_step = 1.0 / (f0 * (
            _FEED_STEPS_PER_CYCLE if self._settles else _STEPS_PER_CYCLE))
        return [f".four {f0:g} {VERIFY_N_HARMONICS} {_MEASURE_CYCLES} V(out)",
                f".tran 0 {t_end:g} {t_start:g} {max_step:g}"]


def build_verify_netlist(circuit: str, **stage: Any) -> str:
    """Build the verification netlist for *circuit*; ``stage`` — the fields of
    :class:`_Netlist`, by their names."""
    return _Netlist(circuit, **stage).text()


# ── LTspice log parsing (pure, unit-tested) ──────────────────────────


_SUBCKT_RE = re.compile(r"^\.SUBCKT\s+(\S+)", re.MULTILINE | re.IGNORECASE)
_SUBCKT_LINE_RE = re.compile(r"^\.SUBCKT\s+(.+)$",
                             re.MULTILINE | re.IGNORECASE)
# Pins of a tube subcircuit: anode, grid, cathode — and the screen.
PENTODE_PINS = 4


def subckt_name_of(sub_path: Path) -> str:
    """The actual ``.SUBCKT`` name inside a generated ``.sub`` file.

    ``fit_and_export_spice`` names the subcircuit after the (sanitized)
    tube, not the file stem — instantiate what is really there.
    """
    match = _SUBCKT_RE.search(sub_path.read_text(encoding="utf-8",
                                                 errors="replace"))
    if match is None:
        raise LtspiceVerifyError(f"no .SUBCKT line found in {sub_path}")
    return match.group(1)


def subckt_pin_count(sub_path: Path) -> int:
    """How many pins the ``.SUBCKT`` of a generated ``.sub`` file has.

    A netlist must call a subcircuit with the pins it HAS. The mode of
    the scan does not say that: a scan of a pentode with its screen on
    the anode is fitted by a triode model of three pins.
    """
    match = _SUBCKT_LINE_RE.search(sub_path.read_text(encoding="utf-8",
                                                      errors="replace"))
    if match is None:
        raise LtspiceVerifyError(f"no .SUBCKT line found in {sub_path}")
    pins = 0
    for word in match.group(1).split()[1:]:
        # the pins end where the parameters of the subcircuit begin
        if "=" in word or word.endswith(":"):
            break
        pins += 1
    return pins


def read_ltspice_log(path: Path) -> str:
    """LTspice writes .log as UTF-16-LE on modern builds, cp1252 on old."""
    raw = path.read_bytes()
    if b"\x00" in raw[:200]:
        return raw.decode("utf-16-le", errors="replace")
    return raw.decode("cp1252", errors="replace")


_FOUR_ROW_RE = re.compile(
    r"^\s*(\d+)\s+[\d.eE+-]+\s+([\d.eE+-]+)\s+([\d.eE+-]+)", re.MULTILINE)


# .four is SPICE's DFT of the simulated waveform — "Power Electronics
# News — QSPICE FFT Analysis" and "AES E-Library — Distortion Analysis
# Using SPICE", see SOURCES_INDEX.md
def parse_four_table(log_text: str) -> Dict:
    """Extract fundamental amplitude, THD%% and HDn%% from a .four block.

    The THD is that of the harmonics of the table, the ones the engine counts.
    The total LTspice prints under it is what the whole power has beyond the
    fundamental, the numbers of the run included: 0.086 % for harmonics that
    make 0.112."""
    rows = _FOUR_ROW_RE.findall(log_text)
    fund = None
    hd: Dict[int, float] = {}
    for num, component, normalized in rows:
        n = int(num)
        if n == 1:
            fund = float(component)
        elif 2 <= n <= VERIFY_N_HARMONICS:
            hd[n] = float(normalized) * 100.0
    if fund is None or fund < _MIN_FUND_V or not hd:
        raise LtspiceVerifyError(
            "no usable Fourier table in LTspice log (simulation failed?)",
            VERIFY_ERR_NO_FIGURES)
    return {"fund_v": fund, "thd_pct": math.hypot(*hd.values()), "hd_pct": hd}


def _four_table_of(cir_path: Path) -> Dict:
    """The Fourier table of a finished run, out of its log."""
    try:
        return parse_four_table(
            read_ltspice_log(cir_path.with_suffix(".log")))
    except OSError as exc:
        raise LtspiceVerifyError(f"no log of {cir_path.name}: {exc}",
                                 VERIFY_ERR_NO_FIGURES) from exc


def tube_current_avg_ma(raw: Dict, ref: str = "") -> Optional[float]:
    """Time-weighted average anode current of a tube, mA: of the one the
    netlist calls ``X<ref>``, of the first without a name.

    LTspice ``.meas`` over subcircuit pin currents fails on current
    builds ("Measurement FAILed"), so the average is integrated from the
    adaptive-step ``.raw`` waveform instead.
    """
    for i, var in enumerate(raw["variables"]):
        low = var.lower()
        if low.startswith(f"ix(x{ref.lower()}") and low.endswith(":a)"):
            t = np.abs(raw["data"][:, 0])
            ia = raw["data"][:, i]
            span = t[-1] - t[0]
            if span <= 0:
                return None
            return abs(float(np.trapezoid(ia, t))) / span * MA_PER_A
    return None


def _anode_avg_ma(raw: Dict, tube: TubeModelFile, ref: str = "") -> Optional[float]:
    """... of the anode alone, which is what the analysis tells."""
    through_the_pin = tube_current_avg_ma(raw, ref)
    return None if through_the_pin is None else through_the_pin / tube.load_per_anode


def has_settled(raw: Dict, circuit: str, fund_v: float) -> bool:
    """Whether the run of a stage that swings around its mean current has come
    to it: no direct voltage is left across the load. Any other stage starts
    where it stays."""
    if circuit not in _MEAN_FREE_NODE:
        return True
    try:
        volts = get_variable(raw, _MEAN_FREE_NODE[circuit])
    except KeyError:
        # a follower without an external load: nothing to come to
        return True
    t = np.abs(raw["data"][:, 0])
    span = t[-1] - t[0]
    if span <= 0:
        return False
    return abs(float(np.trapezoid(volts, t))) / span <= (
        _FEED_SETTLED_SHARE * fund_v)


# ── two-tone IMD from the .raw waveform (pure, unit-tested) ──────────


def imd_from_signal(t: np.ndarray, v: np.ndarray,
                    f1: float = IMD_F1_HZ, f2: float = IMD_F2_HZ) -> Dict:
    """SMPTE IMD from a time-domain two-tone response.

    Resamples to a uniform grid (LTspice steps are adaptive), FFTs whole
    ``f1`` periods and reads the sideband amplitudes around ``f2``:
    IMD2 = mean(f2±f1)/A(f2), IMD3 = mean(f2±2·f1)/A(f2), in %.
    """
    duration = t[-1] - t[0]
    n_periods = int(duration * f1)
    if n_periods < 2:
        raise LtspiceVerifyError("IMD window shorter than 2 low-tone periods",
                                 VERIFY_ERR_NO_TONES)
    window = n_periods / f1
    n_samples = 2 ** int(math.ceil(math.log2(window * f2 * 16)))
    tu = np.linspace(t[-1] - window, t[-1], n_samples, endpoint=False)
    vu = np.interp(tu, t, v)
    # Hann window: the grid is whole f1-periods but generally NOT whole
    # f2-periods — rectangular-window leakage would smear the carrier
    # into the sidebands and overstate IMD.
    hann = np.hanning(n_samples)
    spec = np.abs(np.fft.rfft((vu - vu.mean()) * hann)) / (hann.sum() / 2)
    df = 1.0 / window

    def _amp(freq: float) -> float:
        idx = int(round(freq / df))
        lo, hi = max(idx - 2, 0), min(idx + 3, len(spec))
        return float(spec[lo:hi].max())

    a2 = _amp(f2)
    if a2 <= 0:
        raise LtspiceVerifyError("no carrier at f2 in IMD response",
                                 VERIFY_ERR_NO_TONES)
    imd2 = (_amp(f2 - f1) + _amp(f2 + f1)) / a2 * 100.0
    imd3 = (_amp(f2 - 2 * f1) + _amp(f2 + 2 * f1)) / a2 * 100.0
    return {"imd2": imd2, "imd3": imd3}


def _imd_of(cir_path: Path) -> Dict:
    """The intermodulation of a finished two-tone run, out of its waveform."""
    try:
        raw = parse_raw(str(cir_path.with_suffix(".raw")))
        volts = get_variable(raw, "V(out)")
    except (OSError, ValueError, KeyError) as exc:
        raise LtspiceVerifyError(
            f"the waveform of {cir_path.name} cannot be read: {exc}",
            VERIFY_ERR_NO_TONES) from exc
    return imd_from_signal(np.abs(raw["data"][:, 0]), volts)


# ── batch runner ─────────────────────────────────────────────────────


def _cleanup_raw(cir_path: Path) -> None:
    """Delete the parsed waveform files: an IMD run's ``.raw`` weighs
    ~29 MB and %TEMP% would silently accumulate one per verification.
    The netlist, ``.log`` and ``.sub`` (a few KB) stay for traceability."""
    for suffix in (".raw", ".op.raw"):
        target = cir_path.with_suffix(suffix)
        try:
            target.unlink(missing_ok=True)
        except OSError:
            log.warning("could not delete %s", target, exc_info=True)


def _stop_batch_run(proc: subprocess.Popen) -> bool:
    """Kill an abandoned batch run and wait for it to go; ``False`` when
    it outlived the wait (logged here, reported by the caller)."""
    if proc.poll() is not None:
        return True
    proc.kill()
    try:
        proc.wait(LTSPICE_EXIT_WAIT_S)
    except subprocess.TimeoutExpired:
        log.warning("LTspice (pid %d) is still running %g s after it was "
                    "killed", proc.pid, LTSPICE_EXIT_WAIT_S)
        return False
    return True


def _outlived_note(proc: subprocess.Popen) -> str:
    return (f"LTspice (pid {proc.pid}) did not exit after it was stopped "
            "and may still be running")


def _wait_for_batch_run(proc: subprocess.Popen,
                        stop: Optional[Callable[[], bool]],
                        deadline: float) -> Optional[str]:
    """Poll the run until it exits (``None``), is stopped
    (``_RUN_STOPPED``) or passes its deadline (``_RUN_TIMED_OUT``)."""
    while proc.poll() is None:
        if stop is not None and stop():
            return _RUN_STOPPED
        if time.monotonic() > deadline:
            return _RUN_TIMED_OUT
        time.sleep(_POLL_INTERVAL_S)
    return None


def _run_ltspice_batch(cir_path: Path, *, exe: str,
                       stop: Optional[Callable[[], bool]],
                       timeout_s: float = LTSPICE_RUN_TIMEOUT_S) -> None:
    proc = subprocess.Popen(
        [exe, "-b", str(cir_path)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.monotonic() + timeout_s
    try:
        interrupted = _wait_for_batch_run(proc, stop, deadline)
    finally:
        # Whatever ended the wait, the run must not be left behind: a
        # stalled LTspice keeps every logical processor busy.
        gone = _stop_batch_run(proc)
    if interrupted == _RUN_STOPPED:
        raise _Cancelled(None if gone else proc.pid)
    if interrupted == _RUN_TIMED_OUT:
        message = (f"LTspice timed out after {timeout_s:g}s on "
                   f"{cir_path.name}")
        if gone:
            raise LtspiceVerifyError(message, VERIFY_ERR_TIMED_OUT,
                                     seconds=f"{timeout_s:g}")
        raise LtspiceVerifyError(
            f"{message}; {_outlived_note(proc)}", VERIFY_ERR_STILL_RUNS,
            seconds=f"{timeout_s:g}", pid=proc.pid)
    if proc.returncode != 0:
        raise LtspiceVerifyError(
            f"LTspice exited with code {proc.returncode} on {cir_path.name}",
            VERIFY_ERR_EXITED, exit_code=proc.returncode)


def _leave_out(result: VerifyResult, warning: str, failure: Exception,
               **figures: object) -> None:
    """Go on without a run that failed: those that did not are worth showing,
    and the result says which one is missing and why."""
    log.warning("verification: %s %s: %s", warning, figures, failure)
    result.warnings.append({
        "code": warning, **figures, "reason": reason_of_failure(failure)})


def reason_of_failure(failure: Exception) -> Dict[str, object]:
    """A failure of the check as what is said of it: its code ("" — it has
    none), the figures of the code and the message."""
    return {"code": getattr(failure, "code", ""), "message": str(failure),
            **getattr(failure, "figures", {})}


def _model_of(
    tube: VerifyTube, path: Path, subcircuit: str, model_type: str,
    warnings: List[Dict], of_pair: str = "",
) -> Tuple[TubeModelFile, SimulatedTube]:
    """Write the model a tube is simulated by into ``path``: the one the
    analysis took — no refit — or a fresh fit of ``model_type`` to its
    points. What its fit warns of goes to ``warnings`` — of a tube of a pair
    made of two with its name there (``of_pair``)."""
    from lm19.spice_export import export_spice_from_model, fit_and_export_spice

    if tube.model is not None:
        fit = export_spice_from_model(str(path), tube.model,
                                      tube_type=subcircuit,
                                      reference=tube.tube_type,
                                      load_per_anode=load_per_anode(tube.points))
        told = SimulatedTube(
            model_type=getattr(tube.model, "model_type", None),
            model_loaded=True,
            reference_tube=tube_of_reference_model(tube.model) or "",
            data_label=tube.data_label)
    else:
        fit = fit_and_export_spice(str(path), subcircuit, tube.points,
                                   topology=tube.topology,
                                   model_type=model_type,
                                   reference=tube.tube_type)
        told = SimulatedTube(
            model_type=model_type, data_label=tube.data_label,
            fit_rms_ma=getattr(fit, "rms_error", None))
    whose = {"tube": of_pair} if of_pair else {}
    warnings.extend({**warning, **whose}
                    for warning in getattr(fit, "warnings", None) or [])
    # the netlist calls the model with the pins the model HAS
    pentode = subckt_pin_count(path) >= PENTODE_PINS
    if pentode and tube.topology == TOPOLOGY_TRIODE_CONNECTED:
        # A pentode model fitted to a scan with the screen on the anode
        # describes the tube along that line alone; the netlist would
        # feed its screen from a fixed supply — another tube.
        raise LtspiceVerifyError(
            f"the {model_type} model of a triode-connected scan has "
            "a screen pin and is valid only with the screen on the "
            "anode: this stage cannot be simulated with it — verify "
            "with a triode model (Koren)", VERIFY_ERR_SCREEN_ON_ANODE,
            model=MODEL_REGISTRY[model_type].label)
    return TubeModelFile(path.name, subckt_name_of(path), pentode,
                         getattr(fit, "load_per_anode", 1.0)), told


class _Verification:
    """One check: what is asked, the folder it works in, and the result its
    steps fill in."""

    def __init__(self, req: VerifyRequest, workdir: Path, exe: str,
                 stop: Optional[Callable[[], bool]],
                 progress: Optional[Callable[[Dict], None]]) -> None:
        self._req, self._wd, self._exe = req, workdir, exe
        self._stop, self._progress = stop, progress
        self.result = VerifyResult(workdir=str(workdir))
        self._tube_a: Optional[TubeModelFile] = None
        self._tube_b: Optional[TubeModelFile] = None

    def _tell(self, step: str, **figures: int) -> None:
        if self._progress:
            self._progress({"code": step, **figures})

    def _begin(self, step: str, **figures: int) -> None:
        """A run begins, unless the check was stopped before it."""
        if self._stop is not None and self._stop():
            raise _Cancelled()
        self._tell(step, **figures)

    # ── the tubes ──

    def make_the_models(self) -> None:
        req, result = self._req, self.result
        self._tell(VERIFY_STEP_MODEL)
        of_a, of_b = PAIR_TUBES if req.tube_b is not None else ("", "")
        self._tube_a, told = _model_of(
            VerifyTube(req.tube_type, req.topology, req.points, req.data_label,
                       req.model),
            self._wd / "verify_model.sub", req.tube_type, req.model_type,
            result.warnings, of_a)
        result.model_type, result.model_loaded = told.model_type, told.model_loaded
        result.reference_tube, result.data_label = told.reference_tube, told.data_label
        result.fit_rms_ma = told.fit_rms_ma
        result.basis = (f"LTspice .tran/.four @ {VERIFY_F0_HZ:g} Hz, "
                        + (f"loaded {told.model_type or '?'} model"
                           if told.model_loaded else f"fresh {told.model_type} fit")
                        + (f" [{told.data_label}]" if told.data_label else ""))
        if req.tube_b is None:
            return
        # one netlist holds both: two tubes of one type need two names
        try:
            self._tube_b, result.tube_b = _model_of(
                req.tube_b, self._wd / "verify_model_b.sub",
                req.tube_b.tube_type + _SECOND_TUBE_SUFFIX, req.model_type,
                result.warnings, of_b)
        except (LtspiceVerifyError, RuntimeError, ValueError) as exc:
            raise SecondTubeError(
                req.tube_b.data_label or req.tube_b.tube_type, exc) from exc

    # ── the runs ──

    def runs(self) -> None:
        """Those of one tone, at each of the drives asked for, and that of the
        two tones."""
        shares = SWEEP_FRACTIONS if self._req.amp_sweep else (FULL_DRIVE,)
        for i, share in enumerate(shares):
            self._begin(VERIFY_STEP_RUN, n=i + 1, total=len(shares))
            self._run_at(share, self._wd / f"verify_run{i}.cir")
        if self._req.imd:
            self._begin(VERIFY_STEP_IMD)
            self._run_of_two_tones(self._wd / "verify_imd.cir")

    def _netlist(self, **of_the_run: Any) -> str:
        """The stage of the request, with what is of this run alone."""
        req = self._req
        resistor_ohm = req.screen_resistor_kohm * OHM_PER_KOHM
        # bare filename: LTspice resolves .include against the netlist's
        # directory, so the whole folder stays relocatable for manual
        # re-runs (an absolute path would break on move/copy)
        return build_verify_netlist(
            req.circuit, sub_path=self._tube_a.path,
            sub_name=self._tube_a.subcircuit, pentode=self._tube_a.pentode,
            tube_b=self._tube_b, ub=req.ub, ra_ohm=req.ra_kohm * OHM_PER_KOHM,
            bias_v=req.ug1_bias,
            # what feeds the screen: the supply of its resistor, or its own
            ug2_v=(req.screen_supply if resistor_ohm and req.screen_supply
                   else req.ug2),
            ul_tap=req.ul_tap, cathode_winding=req.cathode_winding,
            ra_dc_ohm=req.ra_dc_kohm * OHM_PER_KOHM,
            cf_rk_ohm=req.cf_rk_kohm * OHM_PER_KOHM,
            cf_rl_ohm=req.cf_rl_kohm * OHM_PER_KOHM,
            screen_resistor_ohm=resistor_ohm, screen_bypass=req.screen_bypass,
            **of_the_run)

    def _simulate(self, cir: Path, netlist: str) -> None:
        # (as the file of the model: the tube has the same letters)
        cir.write_text(netlist, encoding="utf-8")
        _run_ltspice_batch(cir, exe=self._exe, stop=self._stop)

    def _run_at(self, share: float, cir: Path) -> None:
        """The run at this share of the drive of the stage. One that is not at
        its mean current yet is run again, longer."""
        amp, settle_cycles = share * self._req.half_swing, _FEED_SETTLE_CYCLES
        for _ in range(_FEED_SETTLE_TRIES):
            netlist = self._netlist(amp_v=amp, settle_cycles=settle_cycles)
            try:
                self._simulate(cir, netlist)
                four = _four_table_of(cir)
            except (LtspiceVerifyError, OSError) as exc:
                if not self.result.runs:
                    raise
                _leave_out(self.result, VERIFY_WARN_RUN_FAILED, exc,
                           share=round(share * PERCENT))
                return
            currents, settled = self._read_waveforms(cir, four["fund_v"])
            _cleanup_raw(cir)
            if settled:
                break
            settle_cycles *= _FEED_SETTLE_LONGER
        else:
            log.warning("verification: the stage has not come to its mean "
                        "current in %d cycles",
                        settle_cycles // _FEED_SETTLE_LONGER)
            self.result.warnings.append({"code": VERIFY_WARN_NOT_SETTLED,
                                         "share": round(share * PERCENT)})
        # power reference: full load for se/cf/se_xfmr, Ra_aa for pp
        ra_ohm = self._req.ra_kohm * OHM_PER_KOHM
        self.result.runs.append(VerifyRun(
            half_swing=amp,
            thd_pct=four["thd_pct"],
            hd_pct=four["hd_pct"],
            pout_fund_mw=four["fund_v"] ** 2 / (2.0 * ra_ohm) * MW_PER_W,
            ia_avg_ma=currents[0],
            ia_avg_b_ma=currents[1],
            share=share,
        ))

    def _read_waveforms(
        self, cir: Path, fund_v: float,
    ) -> Tuple[Tuple[Optional[float], Optional[float]], bool]:
        """The mean anode currents of the first and of the second tube, mA
        (``None`` — not known, or there is no such tube), and whether the stage
        has come to its mean current. The figures of the run stand without
        them."""
        currents: Tuple[Optional[float], Optional[float]] = (None, None)
        try:
            raw = parse_raw(str(cir.with_suffix(".raw")))
            if self._tube_b is None:
                currents = _anode_avg_ma(raw, self._tube_a), None
            else:
                of_a, of_b = PAIR_TUBES
                currents = (_anode_avg_ma(raw, self._tube_a, of_a),
                            _anode_avg_ma(raw, self._tube_b, of_b))
            return currents, has_settled(raw, self._req.circuit, fund_v)
        except (OSError, ValueError, KeyError) as exc:
            log.warning("verification: .raw read failed: %s", exc)
            return currents, True

    def _run_of_two_tones(self, cir: Path) -> None:
        swing = self._req.half_swing
        netlist = self._netlist(amp_v=0.0, two_tone={
            "f1": IMD_F1_HZ, "a1": IMD_A1_FRACTION * swing,
            "f2": IMD_F2_HZ, "a2": IMD_A2_FRACTION * swing})
        try:
            self._simulate(cir, netlist)
            self.result.imd = _imd_of(cir)
        except (LtspiceVerifyError, OSError) as exc:
            _leave_out(self.result, VERIFY_WARN_IMD_FAILED, exc)


def run_verification(
    req: VerifyRequest,
    *,
    workdir: str,
    ltspice_exe: Optional[str] = None,
    stop: Optional[Callable[[], bool]] = None,
    progress: Optional[Callable[[Dict], None]] = None,
) -> VerifyResult:
    """Fit → netlist → LTspice → parsed numbers, per requested run set.

    Cancellation (``stop``) is polled between runs and while LTspice is
    executing; a cancelled job returns the completed runs with a
    ``VERIFY_WARN_CANCELLED`` warning instead of raising (partial result
    stays visible — whether the stage itself is in it, ``stage_run`` says).
    So does a job one of whose runs failed after another had finished; with
    none finished the failure is that of the check, and is raised.
    ``progress`` is told of every step as it begins (``VERIFY_STEPS``).

    Raises :class:`SecondTubeError` when the second tube of a pair made of
    two gives no model.
    """
    exe = ltspice_exe or LTSPICE_EXE
    if not ltspice_available(exe):
        raise LtspiceVerifyError(f"LTspice not found at {exe}")

    wd = Path(workdir)
    wd.mkdir(parents=True, exist_ok=True)
    check = _Verification(req, wd, exe, stop, progress)
    check.make_the_models()
    result = check.result
    try:
        check.runs()
    except _Cancelled as cancelled:
        log.warning("LTspice verification cancelled by user (%d runs done)",
                    len(result.runs))
        result.warnings.append({"code": VERIFY_WARN_CANCELLED})
        if cancelled.outlived is not None:
            result.warnings.append({"code": VERIFY_WARN_OUTLIVED,
                                    "pid": cancelled.outlived})
    finally:
        # (a run that was stopped or failed has written its waveforms as well)
        for cir in wd.glob("verify_*.cir"):
            _cleanup_raw(cir)
    return result
