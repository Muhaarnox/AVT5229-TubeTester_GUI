"""One point of the optimizer: what a run is asked, a stage by its settings,
the figures it gives and whether it may be offered.

  - :class:`OptimizerConstraints` — what is asked, :class:`OptPoint` — a stage
    with its figures, :class:`OptimizerResult` — what a run comes to, and the
    codes of what it says of itself (``OPT_WARN_*``, ``OPT_ERR_*``);
  - :class:`StageSetting` — a stage by its settings. Its load line and the
    model of its tube are made of them in one place;
  - what gives the figures of a setting: :class:`TubeOnCurves`,
    :class:`TubeOnModel`, :class:`PairOfTubes`. The grid (``lm19.optimizer``)
    and the refinement (``lm19.optimizer_refine``) ask the same ones: a point
    is one stage in both;
  - what keeps a point from being offered: the limits asked for and the card
    of the tube (:class:`_Card`);
  - which of two points is the better one (:func:`_score`).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING, Any, Callable, Dict, List, NamedTuple, Optional, Protocol, Sequence, Tuple,
    runtime_checkable,
)

import numpy as np

from lm19.amplifier import (
    CoupledStageModel,
    FOLLOWER_COUPLING,
    LoadLine,
    NO_COUPLING,
    PushPullLoadLine,
    StageCoupling,
    TRANSFORMER_CIRCUITS,
    TubeScreen,
    build_pair_surfaces,
    build_stage_load_line,
    compute_distortion_chebyshev_pp,
    compute_distortion_chebyshev_pp_model,
    compute_distortion_dft_pp,
    compute_headroom,
    find_intersections,
    find_stage_intersections,
    follower_rest_voltage,
    pair_auto_drive_swing,
    pp_distortion,
    wrap_model_for_stage,
)
from lm19.amplifier.constants import (
    CIRCUIT_CF,
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    CLASS_A_POWER_ABSOLUTE,
    CLASS_A_POWER_OFF,
    CLASS_A_POWER_PERCENT,
    HD_METHOD_5POINT,
    HD_METHOD_AUTO,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_DFT,
    KEY_FEW_LEVELS,
    KEY_SWING_REACH,
    MIN_SIGNAL_POWER_SHARE,
    OPT_TARGET_MAX_POUT,
    OPT_TARGET_MIN_THD,
    PP_COMPOSITE_METHODS,
    REST_AT_LAST_READING_V,
    TAP_SWEEP_OFF,
    UNTRUSTED_BEYOND_SCAN,
)
from lm19.amplifier.distortion import (
    CurvesOfATube,
    KEY_CUT_OFF_SHARE,
    KEY_CYCLE,
    KEY_CYCLE_TUBE_B,
    KEY_IQ_TUBE_B,
    KEY_PA_AVG_TUBE_B,
    KEY_REST_OUTSIDE_SCAN_V,
    RestOnCurves,
    figures_not_to_trust,
    highest_measured_level,
    rest_on_curves,
    single_ended_figures,
    stage_class,
)
from lm19.constants import (
    GRID_LEVEL_SPREAD_V,
    MODEL_UA_MAX_DEFAULT_V,
    MODEL_UA_MIN_V,
    MW_PER_W,
    TOPOLOGY_TRIODE,
    TOPOLOGY_TRIODE_CONNECTED,
)
from lm19.measurements import connection_shown_by
from lm19.stage_fields import StageFields

if TYPE_CHECKING:
    from lm19.tube_model_base import TubeModelProtocol

log = logging.getLogger(__name__)

# ── module local constants ──
MIN_ISECTS_FOR_ANALYSIS = 3
# Output power (mW) the balanced score takes the logarithm of at least:
# a nanowatt, there only to keep the logarithm finite.
POUT_LOG_FLOOR_MW = 1.0e-6
PARETO_DOMINANCE_EPS = 1e-9    # tolerance for Pareto dominance check
DEFAULT_UG1_STEPS = 20
DEFAULT_RA_STEPS = 20
DEFAULT_UB_STEPS = 8
DEFAULT_UG2_STEPS = 4
DEFAULT_SWING_STEPS = 5        # swing levels between min and max
DEFAULT_CATHODE_WINDING_STEPS = 5   # cathode windings tried in a sweep
DEFAULT_UG1_GRID_SIZE = 30     # model Ug1 grid when ug1_values not provided
MIN_SWING_FRACTION = 0.3       # minimum swing as fraction of max_swing
# A narrower swing moves the line of the stage a little, and the curves may hold
# a hair less of it there: it is there in one step or two.
_SWING_SETTLES_IN = 5
UA_MAX_FACTOR = 1.2            # Ua upper bound = Ub * factor
# se_xfmr: the AC load line passes through the DC Q-point at Ua ≈ Ub, so
# the anode swings ABOVE the supply — up to ~2×Ub for full class-A swing.
# The 1.2 factor truncated the intersection family at the negative-bias
# end (low currents intersect the AC line at high Ua).
XFMR_UA_MAX_FACTOR = 2.0
# The refinement is there when the score of a stage changes by no more than
# this share: of the distortion, of the power. One figure cannot stand for
# both: a thousandth of a per cent of the one is a microwatt of the other, and
# no run for the most power gets there.
REFINE_FOUND_SHARE = 1e-3
# Iq² × Ra_aa / 2 with Iq in mA and Ra_aa in kΩ → W
P_CLASSA_DIVISOR = 2000.0
# No pair is solved on its model at a swing below this, V: there is no signal
# to tell from the rest.
_MIN_DFT_SWING_V = 0.1


# ── What a run says of itself ─────────────────────────────────────
# OptimizerResult.warnings / .warning — UI maps to amp.opt_warn_<code>;
# OptimizerResult.error — to amp.opt_err_<code>. Registry <-> locales
# are tied by a bijection pin (test_conventions_guards).
OPT_WARN_DFT_NO_MODEL_FALLBACK = "dft_no_model_fallback"
OPT_WARN_SE_XFMR_NO_MODEL = "se_xfmr_no_model"
OPT_WARN_UG2_FILTER_NO_MATCH = "ug2_filter_no_match"
# The screen level asked for holds no point of a series read at one
# screen level: the run took the curves of that level.
OPT_WARN_UG2_FILTER_OTHER_LEVEL = "ug2_filter_other_level"
OPT_WARN_DFT_MISMATCHED_PAIR = "dft_mismatched_pair"
OPT_WARN_UL_SWEEP_SKIPPED = "ul_sweep_skipped"
OPT_WARN_PP_DFT_UG2_FROM_DATA = "pp_dft_ug2_from_data"
OPT_WARN_REFINE_FAILED = "refine_failed"
OPT_WARN_NM_NOT_CONVERGED = "nm_not_converged"
# A screen tap or a cathode winding was set, but this run has no way to
# compute with it (no tube model of a matched pair, or a method that
# works on the measured curves): the optimum is that of the stage
# WITHOUT windings.
OPT_WARN_WINDINGS_NOT_APPLIED = "windings_not_applied"
# The optimum of a pair was read off its measured curves, and at its
# swing the anodes leave the measured anode voltages: a visible share of
# the signal comes from the continuation of the curves.
OPT_WARN_PP_ANODE_BEYOND_SCAN = "pp_anode_beyond_scan"
# A resistor in series with the screen is set for the stage; the
# optimizer does not compute with it: the optimum is that of the stage
# with the screen straight on its supply.
OPT_WARN_SCREEN_RESISTOR_NOT_APPLIED = "screen_resistor_not_applied"
# A tube rests beyond the scan of its curve: the anode of a stage with a
# transformer stands near Ub, and the curve of the bias ended before it (a
# hot one is cut short at the dissipation limit). The current there, and the
# dissipation the limit is held against, is read along the slope the curves
# end with.
OPT_WARN_REST_BEYOND_SCAN = "rest_beyond_scan"
# Points were left out of the result: their figures could not be
# trusted (see figures_not_to_trust).
OPT_WARN_UNTRUSTED_POINTS_DROPPED = "untrusted_points_dropped"
# A run on a model was given the measured screen levels, and the range
# of the screen holds none of them: the screen was swept over a grid of
# its own, and its points cannot be shown next to the measured curves.
OPT_WARN_SCREEN_OFF_MEASURED_LEVELS = "screen_off_measured_levels"
# The target is the least distortion and no output power is asked for:
# the least distortion is always at the smallest signal, so the optimum
# found is a stage of milliwatts.
OPT_WARN_MIN_THD_NO_POWER_FLOOR = "min_thd_no_power_floor"
# The card limits the screen, and neither the curves nor a model tell what it
# takes: the limit was not held.
OPT_WARN_SCREEN_POWER_UNKNOWN = "screen_power_unknown"
OPT_WARNING_CODES = frozenset({
    OPT_WARN_DFT_NO_MODEL_FALLBACK, OPT_WARN_SE_XFMR_NO_MODEL,
    OPT_WARN_UG2_FILTER_NO_MATCH, OPT_WARN_DFT_MISMATCHED_PAIR,
    OPT_WARN_UL_SWEEP_SKIPPED, OPT_WARN_PP_DFT_UG2_FROM_DATA,
    OPT_WARN_REFINE_FAILED,
    OPT_WARN_NM_NOT_CONVERGED, OPT_WARN_WINDINGS_NOT_APPLIED,
    OPT_WARN_PP_ANODE_BEYOND_SCAN, OPT_WARN_SCREEN_RESISTOR_NOT_APPLIED,
    OPT_WARN_UNTRUSTED_POINTS_DROPPED, OPT_WARN_SCREEN_OFF_MEASURED_LEVELS,
    OPT_WARN_MIN_THD_NO_POWER_FLOOR, OPT_WARN_UG2_FILTER_OTHER_LEVEL,
    OPT_WARN_REST_BEYOND_SCAN, OPT_WARN_SCREEN_POWER_UNKNOWN,
})
OPT_ERR_NO_VALID_POINTS = "no_valid_points"
OPT_ERR_NO_POINTS_WITHIN_CONSTRAINTS = "no_points_within_constraints"
OPT_ERR_NO_POINTS_WITHIN_THD_CAP = "no_points_within_thd_cap"
OPT_ERR_NO_POINTS_WITHIN_CLASS_A = "no_points_within_class_a"
# What passes everything else is refused by the card of the tube: by the
# voltage of its anode, by the dissipation of its screen. No field of the
# panel loosens those, and "relax Pa max" was no advice.
OPT_ERR_ANODE_OVER_CARD = "anode_over_card"
OPT_ERR_SCREEN_OVER_CARD = "screen_over_card"
OPT_ERROR_CODES = frozenset({
    OPT_ERR_NO_VALID_POINTS, OPT_ERR_NO_POINTS_WITHIN_CONSTRAINTS,
    OPT_ERR_NO_POINTS_WITHIN_THD_CAP, OPT_ERR_NO_POINTS_WITHIN_CLASS_A,
    OPT_ERR_ANODE_OVER_CARD, OPT_ERR_SCREEN_OVER_CARD,
})


# ── What is asked, and what is given ──────────────────────────────

def _is_a_range(value_range: Optional[Tuple[float, float]]) -> bool:
    """... to search in: two ends at one value hold the run to that value."""
    return value_range is not None and value_range[0] < value_range[1]


@dataclass
class OptimizerConstraints:
    """User-defined constraints for optimization."""

    target: str = OPT_TARGET_MIN_THD       # one of OPT_TARGETS
    pa_max_w: float = 12.5         # max anode dissipation (W)
    # ... of the screen (W), and the highest voltage the anode may rest at
    # (V), both by the card of the tube; 0 - the card gives none
    pg2_max_w: float = 0.0
    ua_max_v: float = 0.0
    # What the anode and the screen of the second of two different tubes in a
    # pair may dissipate, by its own card; 0 — it is not known, and the limit
    # of the first stands for it. (Of the voltages the lower one is given.)
    pa_max_b_w: float = 0.0
    pg2_max_b_w: float = 0.0
    pout_min_w: float = 0.0        # min output power (W), 0 = no constraint
    thd_max_pct: float = 0.0       # max THD (%), 0 = no constraint
    balanced_weight: float = 0.5   # weight for Pout in balanced mode (0..1)

    # HD method (matches UI hd_method_combo). "auto" = Chebyshev grid +
    # DFT refine if model present, else Chebyshev throughout.
    # "dft" = DFT throughout (slow, requires model; falls back to
    # Chebyshev with warning if model missing).
    hd_method: str = HD_METHOD_5POINT      # "5point" | "chebyshev" | "dft" | "auto"

    # PP class A power threshold (see class_a_power_w)
    # Off → no filter. Absolute → value in W. Percent → value as % of max Pout.
    class_a_power_mode: str = CLASS_A_POWER_OFF    # one of CLASS_A_POWER_MODES
    class_a_power_value: float = 0.0    # W (absolute) or % (percent)

    # Circuit topology
    circuit: str = CIRCUIT_SE            # "se" | "se_xfmr" | "cf" | "pp"
    ra_dc: float = 0.05           # SE Transformer: DC winding resistance (kΩ)
    cf_rk: float = 10.0           # CF: cathode resistor (kΩ)
    cf_rl: float = 10.0           # CF: load resistor (kΩ)
    pp_raa: float = 8.0           # PP: anode-to-anode impedance (kΩ)
    pp_ra_dc: float = 0.1         # PP: half-primary DC winding resistance (kΩ)

    # Windings of the output transformer (transformer circuits only),
    # turns relative to the anode winding. They act through the tube
    # model; a run that cannot use it drops them and says so.
    #
    # Screen tap sweep (PP only — a fixed tap also applies to SE Xfmr).
    # mode (one of TAP_SWEEPS): off → no sweep, single tap = ul_tap_manual;
    # presets → historical preset values where enabled; custom →
    # equally-spaced values across ul_tap_range; presets_custom → both.
    ul_tap_mode: str = TAP_SWEEP_OFF
    # tap when mode=off (0=pentode, 1=triode, negative = reversed winding)
    ul_tap_manual: float = 0.0
    # Historical UL taps with default-enabled flags (parallel tuples).
    # Values are fractions (0=pentode … 1=triode).
    ul_tap_presets: Tuple[float, ...] = (0.0, 0.20, 0.35, 0.43, 0.50, 1.0)
    ul_tap_presets_enabled: Tuple[bool, ...] = (True, True, True, True, True, True)
    ul_tap_range: Tuple[float, float] = (0.0, 1.0)
    ul_tap_steps: int = 11
    # Cathode feedback winding (0 = none). Fixed, unless a range asks
    # for a sweep (PP only): ``cathode_winding_steps`` values across it.
    cathode_winding: float = 0.0
    cathode_winding_range: Optional[Tuple[float, float]] = None
    cathode_winding_steps: int = DEFAULT_CATHODE_WINDING_STEPS
    # Resistor in series with the screen set for the stage, kOhm. The
    # optimizer does NOT compute with it; the field is here so that the
    # run can say so (``OPT_WARN_SCREEN_RESISTOR_NOT_APPLIED``).
    screen_resistor: float = 0.0

    # Parameter ranges
    ug1_range: Tuple[float, float] = (-20.0, -1.0)
    ra_range: Tuple[float, float] = (1.0, 50.0)
    ub_range: Optional[Tuple[float, float]] = None   # None = fixed (measurements)
    ug2_range: Optional[Tuple[float, float]] = None   # None = fixed or triode
    # The screen voltages the tube was measured at. Given, a run on a
    # model sweeps the screen over those of them inside ``ug2_range``
    # instead of a grid of its own, and the refinement leaves the screen
    # where the point has it: an operating point is then one the
    # analysis of the measured curves can show.
    ug2_levels: Optional[List[float]] = None
    # Whether the tube analysed has a screen, as the caller knows it
    # (the record of its run); None — told by the points of the run.
    tube_has_screen: Optional[bool] = None

    # What the fields of the panel hold of a stage: the search goes over the
    # stages they can show, and offers no other.
    fields: StageFields = StageFields()

    # Grid resolution
    ug1_steps: int = DEFAULT_UG1_STEPS
    ra_steps: int = DEFAULT_RA_STEPS
    ub_steps: int = DEFAULT_UB_STEPS
    ug2_steps: int = DEFAULT_UG2_STEPS
    swing_steps: int = DEFAULT_SWING_STEPS

    def pa_limits_mw(self) -> Tuple[float, float]:
        """What the anode of each tube of the stage may take."""
        return self.pa_max_w * MW_PER_W, (self.pa_max_b_w or self.pa_max_w) * MW_PER_W

    def pg2_limits_mw(self) -> Tuple[float, float]:
        """... and its screen; 0 — its card gives no limit."""
        return self.pg2_max_w * MW_PER_W, (self.pg2_max_b_w or self.pg2_max_w) * MW_PER_W

    @property
    def sweeps_the_supply(self) -> bool:
        """Whether there is a range of the supply to go over: one whose ends
        meet is that one voltage."""
        return _is_a_range(self.ub_range)


@dataclass
class OptPoint:
    """Single evaluated operating point."""

    ub: float
    ug2: float
    ug1: float
    ra: float
    thd: float
    hd2: float
    # None where the 5-point method read no third harmonic (no level
    # between the bias and the ends of the swing): thd is HD2 alone there
    hd3: Optional[float]
    # What the load receives: of a follower Rl alone, without the cathode
    # resistor beside it
    pout_mw: float
    # Anode dissipation at rest, of one tube — of the hotter one in a pair
    # of two different tubes
    pa_mw: float
    ia_0: float
    ua_0: float
    amp_class: str
    max_swing: float
    # Screen dissipation at rest, of one tube - of the hotter one in a pair;
    # 0 for a tube without a screen of its own, or whose screen current
    # nobody has read
    pg2_mw: float = 0.0
    # What the anode and the screen dissipate averaged over the signal of the
    # point, of the same tube as above; 0 where the method does not tell
    pa_signal_mw: float = 0.0
    pg2_signal_mw: float = 0.0
    # How many measured levels its swing holds, of a pair with next to none in it
    # (``KEY_FEW_LEVELS``): its THD is read between them.
    few_levels: Optional[int] = None
    half_swing: float = 0.0   # optimized signal amplitude (V), 0 = max
    # Computed on the tube model, not read off the measured curves: the panel
    # shows a column of figures for each, and this one is to be told by its own.
    on_model: bool = False
    p_classA_w: float = 0.0   # PP only: class A power threshold (W); 0 for SE/CF
    hd_method: str = HD_METHOD_5POINT # method actually used to evaluate this point
    # Windings the point was actually COMPUTED with (both 0 when the run
    # could not apply them): screen tap and cathode winding, turns
    # relative to the anode winding. Part of the operating point —
    # applying the point applies them.
    ul_tap: float = 0.0
    cathode_winding: float = 0.0
    valid: bool = True     # passes all constraints
    # Fails what a smaller swing puts right: the THD cap, a dissipation
    # under the signal over its limit, a share of class A, a signal read for
    # the most part past the scan.
    too_wide: bool = False
    # ... and nothing else: such a point stays eligible for the phase-2
    # search of its swing. Mutually exclusive with valid=True.
    cap_only_fail: bool = False
    # Fails the power asked of class A, and nothing else.
    class_a_only_fail: bool = False
    # A cycle of each tube of the stage (``KEY_CYCLE``), until its screen has
    # been read along it.
    cycles: Tuple[Dict, ...] = field(default=(), repr=False, compare=False)
    # The card of the tube alone stands in the way of the point: the error a
    # run with no other points ends with; empty for any other point.
    over_card: str = ""
    # Why the figures are not to be offered (one of UNTRUSTED_REASONS);
    # empty for a point that can be. Such a point is never valid and
    # does not reach the result (at a smaller swing it may, where the scan
    # ends before the widest one).
    untrusted: str = ""
    # Volts by which the rest point lies beyond the scan of the curves it
    # was read off; 0 inside it and at its last reading. ``pa_mw`` is an
    # estimate then, and of a triode, whose curves rise ever steeper, a
    # low one.
    rest_beyond_scan_v: float = 0.0


@dataclass
class OptimizerResult:
    """Complete optimization result."""

    grid_points: List[OptPoint] = field(default_factory=list)
    pareto_front: List[OptPoint] = field(default_factory=list)
    best: Optional[OptPoint] = None
    refined: Optional[OptPoint] = None
    refined_pareto: List[OptPoint] = field(default_factory=list)
    error: Optional[str] = None                 # one of OPT_ERROR_CODES
    # What the run has to say of itself (OPT_WARNING_CODES): the one that
    # comes first — the figures asked for were computed another way — and the
    # others. The UI tells them all, by amp.opt_warn_* keys.
    warning: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    # The most the THD of the point offered may be, per cent, where its scan does
    # not tell it closely (:func:`lm19.optimizer_refine.thd_not_told`).
    thd_may_be: Optional[float] = None

    @property
    def offered(self) -> Optional[OptPoint]:
        """The one point the run offers: the best of the refined ones, else of the
        grid; None - it has none."""
        return self.refined or self.best


def _rest_is_an_estimate(offered: Sequence[Optional[OptPoint]]) -> List[str]:
    """The warning of a run some of whose points rest beyond the scan."""
    farthest = max((point.rest_beyond_scan_v for point in offered
                    if point is not None), default=0.0)
    if farthest <= 0.0:
        return []
    log.warning(
        "optimizer: the tube rests up to %.0f V beyond the scan of its "
        "curves — its anode power is read along the slope they end with, "
        "an estimate", farthest)
    return [OPT_WARN_REST_BEYOND_SCAN]


# ── A stage by its settings ───────────────────────────────────────

class StageSetting(NamedTuple):
    """What a stage is set to: the fields of the panel, before anything is
    computed. ``ra`` is the swept load of the circuit: that of a cathode
    follower, the anode-to-anode impedance of a pair, the anode load
    otherwise."""

    ub: float
    ug2: float
    ug1: float
    ra: float
    windings: StageCoupling
    half_swing: Optional[float] = None      # None — the widest there is

    @classmethod
    def of(cls, point: OptPoint, constraints: OptimizerConstraints,
           half_swing: Optional[float] = None) -> "StageSetting":
        """That of a point, with the windings it was computed with, at another
        swing."""
        return cls(point.ub, point.ug2, point.ug1, point.ra,
                   _point_coupling(constraints, point), half_swing)


def _stage_coupling(
    constraints: OptimizerConstraints, ul_tap: float,
    cathode_winding: float = 0.0,
) -> StageCoupling:
    """Windings of the stage for one screen tap and one cathode winding.

    SINGLE source for the load line and the stage model of a grid point:
    both must be built from the same coupling. A cathode follower has
    its own: all of its output is fed back.
    """
    if constraints.circuit == CIRCUIT_CF:
        return FOLLOWER_COUPLING
    if constraints.circuit not in TRANSFORMER_CIRCUITS:
        return NO_COUPLING
    return StageCoupling(screen_tap=float(ul_tap),
                         cathode_winding=float(cathode_winding))


def _point_coupling(
    constraints: OptimizerConstraints, point: OptPoint,
) -> StageCoupling:
    """The windings ``point`` was computed with."""
    return _stage_coupling(constraints, point.ul_tap, point.cathode_winding)


def _make_load_line(
    ub: float,
    ra: float,
    constraints: OptimizerConstraints,
    coupling: Optional[StageCoupling] = None,
) -> LoadLine:
    """Create the appropriate load line for the circuit topology (``ra`` —
    see :class:`StageSetting`)."""
    ra_dc = (constraints.pp_ra_dc if constraints.circuit == CIRCUIT_PP
             else constraints.ra_dc)
    return build_stage_load_line(
        constraints.circuit, ub, ra, ra_dc=ra_dc,
        cf_rk=constraints.cf_rk, cf_rl=ra, coupling=coupling,
    )


def _stage_model_at(
    model: "TubeModelProtocol", setting: StageSetting, load_line: LoadLine,
) -> "TubeModelProtocol":
    """The model of one tube as the stage sees it at one operating point.

    The laws of the windings are counted from the supply voltage, and the
    screen rests on its own level. The drive of a cathode follower is counted
    from its rest point, which moves with the bias and the cathode resistor:
    its model belongs to one of each.
    """
    origin, ug2 = setting.ub, float(setting.ug2)
    if setting.windings.follower:
        origin = follower_rest_voltage(model, load_line, setting.ug1, ug2)
    return wrap_model_for_stage(
        model, setting.windings, ub=origin, ug2_supply=ug2)


def bias_sets_the_line(constraints: OptimizerConstraints) -> bool:
    """The working line of the circuit runs through a rest point that
    depends on the bias (a transformer stage, a cathode follower): its
    intersections are found per bias, not once per load."""
    return constraints.circuit in (CIRCUIT_SE_XFMR, CIRCUIT_PP, CIRCUIT_CF)


def _model_ua_max(ub: float, circuit: str) -> float:
    """Upper Ua bound for model intersection search.

    se_xfmr needs ~2×Ub (anode swings above the supply on the AC line
    through the Q-point); other circuits stay within Ub.
    """
    factor = XFMR_UA_MAX_FACTOR if circuit == CIRCUIT_SE_XFMR else UA_MAX_FACTOR
    return max(ub * factor, MODEL_UA_MAX_DEFAULT_V)


def _levels_to_ask_at(constraints: OptimizerConstraints) -> List[float]:
    """The grid levels a stage is computed at on a model when nobody names
    those the tube was measured at."""
    return list(np.linspace(*constraints.ug1_range, DEFAULT_UG1_GRID_SIZE))


# ── The screen of a pair ──────────────────────────────────────────

def _resolve_ul_ug2_nom(
    ug2_filter: Optional[float],
    points: Optional[List[Dict]],
    fallback: float,
) -> float:
    """Nominal screen voltage for the UL wrapper — ONE rule for grid,
    swing sweep and refine. Median of the measured Ug2 mirrors
    the evaluation of a single tube; ``fallback`` only fires for data
    with no screen voltage at all (triode-ish, where UL never engages).
    """
    if ug2_filter is not None:
        return float(ug2_filter)
    ug2s = [p.get("ug2", 0.0) for p in points] if points else []
    med = float(np.median(ug2s)) if ug2s else 0.0
    return med if med > 0.0 else float(fallback)


def fixed_screen_voltage(
    ug2_filter: Optional[float], points: Optional[List[Dict]],
    model: Optional["TubeModelProtocol"] = None,
) -> float:
    """Screen voltage of a stage whose screen a run does not sweep: the
    level the analysis is asked with or, unset, the median of the scan.
    0 for a scan without a screen, and for a ``model`` that has none to set
    (a triode; a pentode read with its screen tied to the anode): the points
    were labelled with the median of a screen that went along with the anode."""
    if ug2_filter is None and model is not None and model.topology == TOPOLOGY_TRIODE:
        return 0.0
    return _resolve_ul_ug2_nom(ug2_filter, points, 0.0)


def _resolve_display_ug2(
    ug2_filter: Optional[float],
    points: Optional[List[Dict]],
    model: Optional["TubeModelProtocol"] = None,
) -> float:
    """Screen voltage recorded on PP-data OptPoints — display/apply
    metadata only (the PP data path evaluates the screen from the
    filtered points themselves).
    Unlike ``_resolve_ul_ug2_nom`` there is NO ub-fallback: triode data
    honestly reports 0 (the UI hides Ug2 at 0 — a ub-valued screen on
    a triode would be a lie in the status line / Top-N / apply), and so
    does a pentode measured with its screen tied to the anode, unless a
    ``model`` with a screen of its own is run at the median."""
    if (ug2_filter is None
            and (model is None or model.topology == TOPOLOGY_TRIODE)
            and connection_shown_by(points or []) == TOPOLOGY_TRIODE_CONNECTED):
        return 0.0
    return _resolve_ul_ug2_nom(ug2_filter, points, 0.0)


def _up_to_the_cathode(points: Optional[List[Dict]]) -> Optional[List[Dict]]:
    """The curves of a tube whose grid stands no higher than its cathode.
    Past it the grid draws a current that neither the curves of the anode nor
    a model of it know of. A single tube is not driven there
    (:func:`_held_to_its_reach`), and no more is a pair, which goes as far as
    the highest level it is given."""
    return points and [p for p in points if p["ug1"] <= GRID_LEVEL_SPREAD_V]


# ── The method, and how far a stage is driven ─────────────────────

def _resolve_methods(
    hd_method: str, has_model: bool, *, pair_on_model: bool = False,
) -> Tuple[str, str, Optional[str]]:
    """Return (grid_method, refine_method, warning) per UI hd_method choice.

    Mapping:
      "5point"    → grid 5point, refine 5point
      "chebyshev" → grid chebyshev, refine chebyshev
      "dft"       → grid dft, refine dft (requires model; warns + falls
                    back to chebyshev if missing)
      "auto"      → grid chebyshev, refine dft where the grid was computed on
                    the model, else chebyshev (``optimizer_refine``)

    ``pair_on_model`` — a push-pull pair with a fitted model of a
    matched pair: "auto" then runs the grid on the model as well. The
    composite read off the measured curves takes the currents at a
    constant anode voltage and overstates the power (several times for
    triodes), so a grid ranked by it would rank the wrong stage.
    """
    if hd_method == HD_METHOD_AUTO and pair_on_model:
        return HD_METHOD_DFT, HD_METHOD_DFT, None
    if hd_method == HD_METHOD_5POINT:
        return HD_METHOD_5POINT, HD_METHOD_5POINT, None
    if hd_method == HD_METHOD_CHEBYSHEV:
        return HD_METHOD_CHEBYSHEV, HD_METHOD_CHEBYSHEV, None
    if hd_method == HD_METHOD_DFT:
        if has_model:
            return HD_METHOD_DFT, HD_METHOD_DFT, None
        return HD_METHOD_CHEBYSHEV, HD_METHOD_CHEBYSHEV, OPT_WARN_DFT_NO_MODEL_FALLBACK
    # "auto" (default fallback)
    if has_model:
        return HD_METHOD_CHEBYSHEV, HD_METHOD_DFT, None
    return HD_METHOD_CHEBYSHEV, HD_METHOD_CHEBYSHEV, None


def _reach_of(isects: List[Dict], ug1_bias: float) -> float:
    """The widest swing a stage of one tube may be given: to the grid current
    on the one side, to the last grid level on the other."""
    headroom = compute_headroom(isects, ug1_bias)
    return headroom[KEY_SWING_REACH] if headroom else 0.0


def _held_to_its_reach(
    half_swing: Optional[float], reach: float, fields: StageFields,
) -> Optional[float]:
    """A swing asked for, as far as the point lets it go (:func:`_reach_of` -
    what an unset swing means there). Either way one the field of the swing
    holds.

    A refinement moves the bias and the load with the swing. Held to the
    reach of the point it STARTED from, the swing went on as the bias came to
    zero: a 12AU7 was offered at 0.0 V and 6.6 V of drive - half a cycle in
    grid current, with the figures of a model that knows none."""
    if half_swing is None and fields.swing is None:
        return None
    return fields.swing_at(reach if half_swing is None else min(half_swing, reach))


# A stage at another swing: the point it is at, the swing.
AtSwing = Callable[[OptPoint, float], Optional[OptPoint]]


def _at_a_swing_of_the_field(
    pt: Optional[OptPoint], at_swing: AtSwing, fields: StageFields,
) -> Optional[OptPoint]:
    """``pt`` at the widest swing not above its own that the field of the
    swing holds; as it is, where it holds its own. A point whose swing was left
    to the stage, or held by its curves, comes at any figure."""
    for _ in range(_SWING_SETTLES_IN):
        if pt is None or fields.holds_the_swing(pt.half_swing):
            return pt
        pt = at_swing(pt, fields.swing_at(pt.half_swing))
    return None


# ── The limits a point is held to ─────────────────────────────────

def _over_a_limit(taken_mw: Sequence[Optional[float]], limits_mw: Sequence[float]) -> bool:
    """Whether what the tubes of a stage take is over the limit of any of them,
    each by its own (0 — it has none)."""
    return any(0.0 < limit < (mw or 0.0) for mw, limit in zip(taken_mw, limits_mw))


def _nearest_its_limit(taken_mw: Sequence[Optional[float]], limits_mw: Sequence[float]) -> float:
    """... and the one of them told of a stage: of the tube with the least to
    spare."""
    known = [(mw or 0.0, limit) for mw, limit in zip(taken_mw, limits_mw)]
    if not known:
        return 0.0
    by_share = all(limit > 0.0 for _mw, limit in known)
    return max(known, key=lambda one: one[0] / one[1] if by_share else one[0])[0]


def class_a_power_w(iq_ma: float, ra_aa: float) -> float:
    """Output power (W) up to which a push-pull pair stays in class A:
    ``Iq² × Ra_aa / 2``, ``iq_ma`` — the rest current of ONE tube.

    Class A — both tubes conduct through the whole cycle — from "Aiken
    Amps — The Last Word on Class A" and "Rod Elliott (ESP) — Class-A
    Amplifiers Explained", see SOURCES_INDEX.md. The current of the whole
    primary is half the difference of the two anode currents. With the
    off-going tube at its last milliampere each current has moved by Iq, so
    the amplitude of that current is Iq, and into Ra_aa it gives Iq²/2·Ra_aa.
    (The same formula with the rest current of the PAIR divides by 8.)

    Exact for a tube of straight curves. Those of a real one bend: its
    current falls slower than that of the partner rises, and the stage
    leaves class A later — the figure is the least it keeps.
    """
    return iq_ma * iq_ma * ra_aa / P_CLASSA_DIVISOR


def _resolve_class_a_threshold(
    constraints: OptimizerConstraints, pout_mw: float,
) -> float:
    """Resolve class-A power threshold (W) from constraints.

    Off → 0 (no filter); absolute → constraints.class_a_power_value (W);
    percent → that share of the current point's pout (W).
    """
    mode = constraints.class_a_power_mode
    val = constraints.class_a_power_value
    if mode == CLASS_A_POWER_ABSOLUTE:
        return max(0.0, val)
    if mode == CLASS_A_POWER_PERCENT:
        return max(0.0, val) / 100.0 * (pout_mw / MW_PER_W)
    return 0.0


def _held_to_the_constraints(
    constraints: OptimizerConstraints, dist: Dict, *, pout_mw: float,
    pa_rest_mw: Sequence[float], pa_signal_mw: Sequence[float],
    p_classA_w: Optional[float] = None,
) -> Dict[str, Any]:
    """The fields of an :class:`OptPoint` that say whether the point may be
    offered — one rule for one tube and for a pair (``p_classA_w`` — its class
    A power). ``pout_mw`` — what its load receives. What the anodes take is
    given of each of its tubes. Of the card more is asked by :class:`_Card`."""
    limits_mw = constraints.pa_limits_mw()
    untrusted = figures_not_to_trust(dist)
    # The hot levels of a scan end at the power of the tube, after a reading or
    # two: over the widest swing the most of the signal of a pair is read past
    # them, over a smaller one where its tubes were measured.
    past_the_scan = untrusted == UNTRUSTED_BEYOND_SCAN
    otherwise_fine = (
        not _over_a_limit(pa_rest_mw, limits_mw) and (past_the_scan or not untrusted)
        and (constraints.pout_min_w <= 0
             or pout_mw / MW_PER_W >= constraints.pout_min_w))
    threshold_w = 0.0 if p_classA_w is None else _resolve_class_a_threshold(constraints, pout_mw)
    leaves_class_a = threshold_w > 0.0 and p_classA_w < threshold_w
    # (thd == cap passes; 0 — no cap)
    over_a_cap = (0 < constraints.thd_max_pct < dist["thd"]
                  or _over_a_limit(pa_signal_mw, limits_mw))
    # Of a share of what the point gives a smaller signal asks for less: of a
    # number of watts it does not.
    by_its_swing = leaves_class_a and constraints.class_a_power_mode == CLASS_A_POWER_PERCENT
    too_wide = over_a_cap or by_its_swing or past_the_scan
    held_at_a_smaller = otherwise_fine and too_wide and (by_its_swing or not leaves_class_a)
    return dict(untrusted=untrusted, too_wide=too_wide,
                valid=otherwise_fine and not leaves_class_a and not too_wide,
                cap_only_fail=held_at_a_smaller,
                class_a_only_fail=otherwise_fine and leaves_class_a and not (over_a_cap or past_the_scan))


def most_in_class_a_mw(pt: OptPoint, constraints: OptimizerConstraints) -> float:
    """The most a point gives, mW, with the share of class A asked of it held;
    what it gives where no share is asked."""
    share = constraints.class_a_power_value / 100.0
    if constraints.class_a_power_mode != CLASS_A_POWER_PERCENT or share <= 0.0 or pt.p_classA_w <= 0.0:
        return pt.pout_mw
    return min(pt.pout_mw, pt.p_classA_w * MW_PER_W / share)


class _Card:
    """The limits of the card that are not the anode dissipation, over the
    points of a run: the voltage the anode rests at, and what the screen
    dissipates, at rest and under the signal - of a tube the electrode with
    the least to spare, and a stage that overloaded it was offered beside the
    others.

    The screen is read as the panel reads it (``TubeScreen``); where the
    measured curves give no current of it - off the model."""

    # what a rest voltage may be over the card and still be at it: the drop
    # of the winding is of that order
    _AT_THE_LIMIT_V = 0.5

    def __init__(self, constraints: OptimizerConstraints,
                 points: Optional[List[Dict]],
                 model: Optional["TubeModelProtocol"],
                 points_b: Optional[List[Dict]] = None) -> None:
        self._pg2_max_mw = constraints.pg2_max_w * MW_PER_W
        self._pg2_limits_mw = constraints.pg2_limits_mw()
        self._ua_max_v = constraints.ua_max_v
        self._model = model
        self._screens = [TubeScreen(tube) for tube in (points, points_b)
                         if tube] or [TubeScreen(None)]
        # what they take at a rest point: that of a stage with a transformer
        # is one for every load of a grid
        self._at_rest: Dict[Tuple[float, float, float], List[Optional[float]]] = {}
        # nobody could tell what the screen of a point takes
        self.screen_unknown = False

    def warnings(self) -> List[str]:
        """What the limits could not be held for."""
        if not (self.screen_unknown and self._pg2_max_mw > 0.0):
            return []
        log.warning("optimizer: neither the curves nor a model give the "
                    "current of the screen — its limit of %.4g W is not held",
                    self._pg2_max_mw / MW_PER_W)
        return [OPT_WARN_SCREEN_POWER_UNKNOWN]

    def judged(self, pt: Optional[OptPoint]) -> Optional[OptPoint]:
        """The point with its screen dissipation, and not offered where the
        card does not allow it: whatever its swing by what it takes at rest,
        at this swing by what it takes under the signal."""
        if pt is None:
            return None
        place = (pt.ug1, pt.ua_0, pt.ug2)
        if place not in self._at_rest:
            self._at_rest[place] = [screen.takes(*place, self._model)
                                    for screen in self._screens]
        rest = self._at_rest[place]
        signal = [screen.takes_over(cycle, pt.ug2)
                  for screen, cycle in zip(self._screens, pt.cycles)]
        pt.cycles = ()
        self.screen_unknown = self.screen_unknown or None in rest
        pt.pg2_mw = _nearest_its_limit(rest, self._pg2_limits_mw)
        pt.pg2_signal_mw = _nearest_its_limit(signal, self._pg2_limits_mw)
        if _over_a_limit(signal, self._pg2_limits_mw):
            pt.too_wide = True
            pt.cap_only_fail = pt.cap_only_fail or pt.valid
            pt.valid = pt.class_a_only_fail = False
        refused = ""
        if 0.0 < self._ua_max_v < pt.ua_0 - self._AT_THE_LIMIT_V:
            refused = OPT_ERR_ANODE_OVER_CARD
        elif _over_a_limit(rest, self._pg2_limits_mw):
            refused = OPT_ERR_SCREEN_OVER_CARD
        if refused:
            pt.over_card = refused if pt.valid or pt.cap_only_fail else ""
            pt.valid = pt.cap_only_fail = pt.class_a_only_fail = False
        return pt


# ── The figures of a stage of one tube ────────────────────────────

def _asks_the_model(
    method: str, model: Optional["TubeModelProtocol"],
    model_ua_max: Optional[float],
) -> bool:
    """Whether the figures of a point are those of the ``model`` at hand:
    where its crossings are the model's own (``model_ua_max``), and where the
    method is a spectrum, which nothing else gives."""
    return model is not None and (
        model_ua_max is not None or method == HD_METHOD_DFT)


def _compute_dist(
    method: str,
    isects: List[Dict],
    model: Optional["TubeModelProtocol"],
    load_line: LoadLine,
    ug1_bias: float,
    half_swing: Optional[float],
    ug2: float,
    ub: float,
    model_ua_max: Optional[float] = None,
    tube: Optional[CurvesOfATube] = None,
) -> Optional[Dict]:
    """The figures of a point (:func:`single_ended_figures`): those the
    panel shows of the same stage. The method is resolved already
    (:func:`_resolve_methods` — no spectrum without a model).

    ``model_ua_max`` tells whose crossings ``isects`` are. A value —
    the model's, found up to that anode voltage: the stage is then
    read off the model itself. None — those of measured curves: it is
    read between them, whether or not a model is at hand; ``tube`` — these
    curves, for a stage whose line a signal moves.
    """
    on_model = _asks_the_model(method, model, model_ua_max)
    return single_ended_figures(
        method, isects, load_line, ug1_bias, half_swing, ub=ub,
        model=model if on_model else None, ug2=ug2, ua_max=model_ua_max,
        points=tube)


def _build_opt_point(
    dist: Dict,
    setting: StageSetting,
    ll: LoadLine,
    constraints: OptimizerConstraints,
    method: str,
    *,
    max_swing: float,
    rest: Optional[RestOnCurves] = None,
    on_model: bool = False,
) -> Optional[OptPoint]:
    """Build OptPoint from distortion result and check constraints.

    ``max_swing`` — how far the stage could be driven (:func:`_reach_of`).
    ``rest`` — how its rest point was read off measured curves: past
    their scan its dissipation is an estimate.
    """
    ua_0, ia_0 = dist["ua_0"], dist["ia_0"]
    pa_mw = ua_0 * ia_0  # mW
    if dist["pout_mw"] < MIN_SIGNAL_POWER_SHARE * pa_mw:
        # a signal negligible against the stage it passes through
        return None
    # The figures of a follower are those of Rk and Rl side by side; the one
    # its load is chosen by is of the load. (Of 3 W with 50 kOhm behind 2 the
    # load gets 0.1 W, and that end of the range was offered for the most.)
    pout_mw = dist["pout_mw"] * getattr(ll, "load_share", 1.0)
    pa_signal_mw = dist["pa_signal_mw"] or 0.0

    return OptPoint(
        ub=setting.ub, ug2=setting.ug2, ug1=setting.ug1, ra=setting.ra,
        thd=dist["thd"], hd2=dist["hd2"], hd3=dist["hd3"],
        pout_mw=pout_mw, pa_mw=pa_mw,
        ia_0=ia_0, ua_0=ua_0,
        amp_class=dist["amp_class"],
        max_swing=max_swing,
        half_swing=dist.get("half_swing", 0.0),
        on_model=on_model,
        hd_method=method,
        ul_tap=setting.windings.screen_tap,
        cathode_winding=setting.windings.cathode_winding,
        rest_beyond_scan_v=(rest.outside_v if rest is not None
                            and rest.beyond_scan else 0.0),
        pa_signal_mw=pa_signal_mw,
        cycles=(dist[KEY_CYCLE],),
        **_held_to_the_constraints(
            constraints, dist, pout_mw=pout_mw, pa_rest_mw=(pa_mw,),
            pa_signal_mw=(pa_signal_mw,)),
    )


def _point_of_one_tube(
    setting: StageSetting,
    isects: List[Dict],
    ll: LoadLine,
    constraints: OptimizerConstraints,
    method: str,
    *,
    model: Optional["TubeModelProtocol"],
    model_ua_max: Optional[float] = None,
    tube: Optional[CurvesOfATube] = None,
    rest: Optional[RestOnCurves] = None,
) -> Optional[OptPoint]:
    """The point of a stage of one tube, from where its line crosses the
    curves (``isects``, ``model_ua_max``, ``tube`` — see :func:`_compute_dist`,
    ``rest`` — see :func:`_build_opt_point`). ``model`` is that of the tube in
    this stage. ``None`` — it has no figures."""
    if len(isects) < MIN_ISECTS_FOR_ANALYSIS:
        return None
    reach = _reach_of(isects, setting.ug1)
    dist = _compute_dist(
        method, isects, model, ll, ug1_bias=setting.ug1,
        half_swing=_held_to_its_reach(setting.half_swing, reach, constraints.fields),
        ug2=setting.ug2, ub=setting.ub, model_ua_max=model_ua_max, tube=tube)
    if dist is None:
        return None
    return _build_opt_point(
        dist, setting, ll, constraints, method, max_swing=reach, rest=rest,
        on_model=_asks_the_model(method, model, model_ua_max))


# ── What gives the point of a setting ─────────────────────────────

@runtime_checkable
class StageSource(Protocol):
    """What the points of a run come from: one tube on its measured curves,
    one on its model, a pair. Every point it gives is judged by the card of
    its tubes: there is no way to one that was not."""

    card: _Card

    def point(self, setting: StageSetting) -> Optional[OptPoint]:
        """The stage with its figures; ``None`` — it has none."""
        ...


class _PutTogetherOnce:
    """The stages of a grid but for their swing, each made once: that of a load
    serves all its biases where the bias does not set the line, that of a point
    all its swings. (Kept at every bias of a grid besides, which asks for each
    of them once, those of a model would take tens of megabytes.) Every trial
    of a search is another stage, and nothing is kept."""

    def __init__(self, per_bias: bool, of_a_search: bool) -> None:
        self._per_bias, self._of_a_search = per_bias, of_a_search
        self._made: Dict[StageSetting, Tuple] = {}

    def of(self, setting: StageSetting,
           make: Callable[[StageSetting], Tuple]) -> Tuple:
        """``make(setting)``, or what it gave for a setting that shares it."""
        if self._of_a_search:
            return make(setting)
        shared = setting._replace(
            half_swing=None, ug1=setting.ug1 if self._per_bias else 0.0)
        if shared in self._made:
            return self._made[shared]
        made = make(setting)
        if setting.half_swing is not None or not self._per_bias:
            self._made[shared] = made
        return made


def _screen_filter(ug2: float) -> Optional[float]:
    """The screen level whose curves a stage at ``ug2`` is read off; ``None``
    for a tube without a screen (a triode scan), which takes every curve."""
    return ug2 if ug2 > 0 else None


class TubeOnCurves:
    """A stage of one tube, read off its measured curves. A ``model`` at hand
    gives the spectrum of such a stage (``HD_METHOD_DFT``) and nothing else:
    where the bias sets the line of the stage the model computes it whole
    (:class:`TubeOnModel`).

    ``screens`` — the levels of the screen its settings stand at.
    ``of_a_search`` — they are the trials of a search, not those of a grid."""

    def __init__(
        self, points: Optional[List[Dict]], screens: Sequence[float],
        constraints: OptimizerConstraints, method: str,
        model: Optional["TubeModelProtocol"] = None, *,
        of_a_search: bool = False,
    ) -> None:
        self._constraints, self._method, self._model = constraints, method, model
        # The curves of each screen level, put together once: no load, supply
        # or bias of a run changes them.
        self._curves = {ug2: CurvesOfATube(points or [], _screen_filter(ug2))
                        for ug2 in screens}
        self._stages = _PutTogetherOnce(bias_sets_the_line(constraints), of_a_search)
        # How the rest point of a transformer stage was read off them. Found
        # once for a bias: no load moves it.
        self._rests: Dict[Tuple[float, float, float], Optional[RestOnCurves]] = {}
        self.card = _Card(constraints, points, model)

    def point(self, setting: StageSetting) -> Optional[OptPoint]:
        line, crossings = self._stages.of(setting, self._stage)
        return self.card.judged(_point_of_one_tube(
            setting, crossings, line, self._constraints, self._method,
            model=self._model, tube=self._curves[setting.ug2],
            rest=self._rest(setting, line)))

    def _stage(self, setting: StageSetting) -> Tuple[LoadLine, List[Dict]]:
        """The load line of the stage, and where it crosses the curves of its
        screen level: of a stage with a rest point of its own, at its bias."""
        tube = self._curves[setting.ug2]
        line = _make_load_line(
            setting.ub, setting.ra, self._constraints, setting.windings)
        if not bias_sets_the_line(self._constraints):
            return line, find_intersections(tube, line)
        if len(tube.curves) < MIN_ISECTS_FOR_ANALYSIS:
            return line, []
        return line, find_intersections(tube, line, ug1_bias=setting.ug1)

    def _rest(self, setting: StageSetting, line: LoadLine) -> Optional[RestOnCurves]:
        """The rest point of a transformer stage: its anode stands next to Ub,
        where the scan of its curves may have ended (``rest_on_curves`` tells by
        how much). ``None`` — another circuit rests on its load line."""
        if self._constraints.circuit != CIRCUIT_SE_XFMR:
            return None
        key = (setting.ub, setting.ug2, setting.ug1)
        if key not in self._rests:
            self._rests[key] = rest_on_curves(
                self._curves[setting.ug2], line, setting.ug1)
        return self._rests[key]


class TubeOnModel:
    """A stage of one tube, computed on its model.

    ``levels_at`` — the grid levels the tube was measured at, by the level of
    its screen: grid-to-cathode voltages, so with a cathode winding the drive
    that reaches them is found first. ``points`` — the measured curves of the
    tube, where there are any: its screen current is read off them, as the
    panel reads it. ``of_a_search`` — see :class:`TubeOnCurves`."""

    def __init__(
        self, model: "TubeModelProtocol",
        levels_at: Callable[[float], Sequence[float]],
        constraints: OptimizerConstraints, method: str,
        points: Optional[List[Dict]] = None, *,
        of_a_search: bool = False,
    ) -> None:
        self._model, self._levels_at = model, levels_at
        self._constraints, self._method = constraints, method
        self._stages = _PutTogetherOnce(bias_sets_the_line(constraints), of_a_search)
        self.card = _Card(constraints, points, model)

    def point(self, setting: StageSetting) -> Optional[OptPoint]:
        line, model, crossings = self._stages.of(setting, self._stage)
        return self.card.judged(_point_of_one_tube(
            setting, crossings, line, self._constraints, self._method,
            model=model, model_ua_max=self._ua_max(setting)))

    def _stage(self, setting: StageSetting,
               ) -> Tuple[LoadLine, "TubeModelProtocol", List[Dict]]:
        """The load line of the stage and the tube as the stage sees it, both
        of the same windings and the same supply, and where it stands at each
        of the levels."""
        line = _make_load_line(
            setting.ub, setting.ra, self._constraints, setting.windings)
        model = _stage_model_at(self._model, setting, line)
        levels = self._levels_at(setting.ug2)
        return line, model, find_stage_intersections(
            model, line, levels, ug2=setting.ug2,
            ua_range=(MODEL_UA_MIN_V, self._ua_max(setting)),
            ug1_bias=setting.ug1) if len(levels) else []

    def _ua_max(self, setting: StageSetting) -> float:
        return _model_ua_max(setting.ub, self._constraints.circuit)


class PairOfTubes:
    """A push-pull stage: solved on the model of a matched pair where the
    method asks one, else read off the composite of the measured curves.

    ``points_b`` — tube B (``None`` — a matched pair). ``ug2_supply`` — what
    the screen windings are fed from. ``of_a_search`` — the swing of a trial
    is that of another point: it goes no further than the measured levels
    around ITS bias (the twin of :func:`_held_to_its_reach`)."""

    def __init__(
        self, points_a: List[Dict], points_b: Optional[List[Dict]],
        constraints: OptimizerConstraints, method: str, *,
        ug2_filter: Optional[float], ug2_supply: float,
        model: Optional["TubeModelProtocol"], of_a_search: bool = False,
    ) -> None:
        self._points_a, self._points_b = points_a, points_b
        self._constraints, self._method = constraints, method
        self._ug2_filter, self._ug2_supply = ug2_filter, float(ug2_supply)
        self._model, self._held_to_its_reach = model, of_a_search
        # What the model is asked at. At 0 V of screen it is a tube cut off:
        # every sample of the spectrum dies and the whole grid ends as
        # 'no_valid_points' with no cause, so without a level asked for the
        # screen is that of the data.
        self._ug2_of_model = _resolve_ul_ug2_nom(ug2_filter, points_a, 0.0)
        self.card = _Card(constraints, points_a, model, points_b)
        # How far a pair on its model is driven, and the measured surfaces one
        # on its curves is solved on. The supply voltage, the load and the bias
        # change neither: one of each serves a whole run.
        self._highest_level = highest_measured_level(points_a, ug2_filter)
        self._surfaces = build_pair_surfaces(points_a, points_b, ug2_filter)
        self._stages = _PutTogetherOnce(False, of_a_search)

    def point(self, setting: StageSetting) -> Optional[OptPoint]:
        """... Its ``ug2`` is recorded, for whoever shows and applies the point:
        the screen it is computed at is that of the run."""
        if setting.half_swing is not None:
            setting = setting._replace(
                half_swing=self._constraints.fields.swing_at(setting.half_swing))
            # (one of a few tried at a point of the grid)
            line, model = self._stage(setting)
        else:
            line, model = self._stages.of(setting, self._stage)
        dist = self.figures(setting, line, model)
        return None if dist is None else self.card.judged(
            _build_pair_point(dist, setting, line, self._constraints))

    def _stage(self, setting: StageSetting,
               ) -> Tuple[PushPullLoadLine, Optional["TubeModelProtocol"]]:
        """The load line of the stage and its tube as the stage sees it. The
        supply voltage is the pivot of the winding laws: the model belongs to
        the windings and the supply, like the load."""
        return _make_load_line(
            setting.ub, setting.ra, self._constraints, setting.windings,
        ), wrap_model_for_stage(
            self._model, setting.windings, ub=setting.ub, ug2_supply=self._ug2_supply)

    def figures(self, setting: StageSetting, line: PushPullLoadLine,
                model: Optional["TubeModelProtocol"]) -> Optional[Dict]:
        """The figures of the stage by the method of the run; ``model`` — that
        of its tube as this stage sees it.

        A pair is computed on its model only where it is matched: solved from
        tube A's model alone, one of two tubes would silently get matched
        physics (``OPT_WARN_DFT_MISMATCHED_PAIR``). The spectrum always is;
        Chebyshev — with windings alone, which the composite of the data cannot
        see: without them it stays on the measured curves.
        """
        if model is not None and self._points_b is None and (
                self._method == HD_METHOD_DFT
                or (self._method == HD_METHOD_CHEBYSHEV
                    and isinstance(model, CoupledStageModel))):
            return self._on_the_model(setting, line, model)
        dist = self.on_its_curves(setting, line)
        if (self._held_to_its_reach and dist is not None
                and dist["half_swing"] > dist[KEY_SWING_REACH]):
            # (the methods let a swing pass that is a hair wider than the levels
            # hold; a search would settle on that hair)
            return self.on_its_curves(
                setting._replace(half_swing=dist[KEY_SWING_REACH]), line)
        return dist

    def _on_the_model(self, setting: StageSetting, line: PushPullLoadLine,
                      model: "TubeModelProtocol") -> Optional[Dict]:
        # A point without a swing of its own is driven as far as the tube was
        # measured, taken to the drive axis (a cathode winding cancels part
        # of the drive, so the drive that takes the grid there is larger).
        reach = pair_auto_drive_swing(
            model, self._points_a, line, setting.ug1, self._ug2_of_model,
            ug2_filter=self._ug2_filter, highest_level=self._highest_level) or 0.0
        swing = (setting.half_swing
                 if (setting.half_swing or 0.0) >= _MIN_DFT_SWING_V else reach)
        if self._held_to_its_reach:
            swing = min(swing, reach)
        if swing < _MIN_DFT_SWING_V:
            return None
        solver = (compute_distortion_dft_pp if self._method == HD_METHOD_DFT
                  else compute_distortion_chebyshev_pp_model)
        dist = solver(model, line, ug1_bias=setting.ug1, half_swing=swing,
                      ug2=self._ug2_of_model)
        return None if dist is None else {**dist, KEY_SWING_REACH: reach}

    def on_its_curves(self, setting: StageSetting,
                      line: PushPullLoadLine) -> Optional[Dict]:
        """The figures read off the composite of the measured curves: by
        Chebyshev where the run is one of it, else by five ordinates."""
        read = (compute_distortion_chebyshev_pp
                if self._method == HD_METHOD_CHEBYSHEV else pp_distortion)
        return read(self._points_a, line, setting.ug1, points_b=self._points_b,
                    half_swing=setting.half_swing, ug2_filter=self._ug2_filter,
                    surfaces=self._surfaces)


def _build_pair_point(
    dist: Dict, setting: StageSetting, line: PushPullLoadLine,
    constraints: OptimizerConstraints,
) -> Optional[OptPoint]:
    """The point of a pair with these figures; ``None`` — its signal is
    negligible against the stage it passes through."""
    pout_mw = dist["pout_mw"]
    # What one tube draws at rest: the composite of a matched pair is about
    # zero there. Two different tubes rest at two currents.
    iq_per_tube = dist["iq_per_tube"]
    iq_b = dist.get(KEY_IQ_TUBE_B)
    iq_of_each = [iq_per_tube] if iq_b is None else [iq_per_tube, iq_b]
    iq_cooler = min(iq_of_each)

    # Each tube dissipates Ua × Iq at rest, its anode a drop in half of the
    # primary below the supply. (Its supply put 5 % on a winding of 400 ohms,
    # and a point the tube holds was not offered.) Each is held to its own
    # card: an EL84 beside an EL34 was offered its 25 W.
    limits_mw = constraints.pa_limits_mw()
    pa_of_each = [line.rest_power_mw(iq) for iq in iq_of_each]
    pa_mw = _nearest_its_limit(pa_of_each, limits_mw)
    if pout_mw < MIN_SIGNAL_POWER_SHARE * pa_mw:
        return None

    # The tube of the smaller rest current is the first to cut off. The load
    # is the one the tubes see: a cathode winding adds turns to it.
    p_classA_w = class_a_power_w(iq_cooler, line.ra_aa)
    signal_of_each = [dist["pa_avg_mw"], dist.get(KEY_PA_AVG_TUBE_B) or 0.0]
    outside_v = dist.get(KEY_REST_OUTSIDE_SCAN_V, 0.0)
    return OptPoint(
        ub=setting.ub, ug2=setting.ug2, ug1=setting.ug1, ra=setting.ra,
        thd=dist["thd"], hd2=dist["hd2"], hd3=dist["hd3"],
        few_levels=dist.get(KEY_FEW_LEVELS),
        pout_mw=pout_mw, pa_mw=pa_mw,
        ia_0=iq_per_tube,
        # (of two different tubes the anode of the cooler one stands higher)
        ua_0=setting.ub - iq_cooler * line.ra_dc,
        # Classified on ONE tube: the composite falls to about minus its peak
        # in a matched pair, which made every PP point come out class "B"
        # regardless of the actual operating point.
        amp_class=stage_class(dist[KEY_CUT_OFF_SHARE]),
        max_swing=dist[KEY_SWING_REACH],
        half_swing=dist.get("half_swing", 0.0),
        on_model=dist.get("method") not in PP_COMPOSITE_METHODS,
        p_classA_w=p_classA_w,
        hd_method=dist.get("method", HD_METHOD_5POINT),   # actual PP method used
        ul_tap=setting.windings.screen_tap,
        cathode_winding=setting.windings.cathode_winding,
        rest_beyond_scan_v=(outside_v if outside_v > REST_AT_LAST_READING_V
                            else 0.0),
        pa_signal_mw=_nearest_its_limit(signal_of_each, limits_mw),
        cycles=tuple(dist[key] for key in (KEY_CYCLE, KEY_CYCLE_TUBE_B)
                     if key in dist),
        **_held_to_the_constraints(
            constraints, dist, pout_mw=pout_mw, pa_rest_mw=pa_of_each,
            pa_signal_mw=signal_of_each, p_classA_w=p_classA_w),
    )


# ── Which of two points is the better one ─────────────────────────

def _score(pt: OptPoint, constraints: OptimizerConstraints) -> float:
    """Compute scalar score for optimization (lower = better)."""
    if constraints.target == OPT_TARGET_MIN_THD:
        return pt.thd
    if constraints.target == OPT_TARGET_MAX_POUT:
        return -pt.pout_mw
    # balanced: weighted combination
    # Normalize: THD typically 0.5-10%, Pout 100-10000 mW
    # Score = THD - weight * log10(Pout)
    w = constraints.balanced_weight
    pout_log = math.log10(max(pt.pout_mw, POUT_LOG_FLOOR_MW))
    return pt.thd - w * pout_log


def _score_told_apart(pt: OptPoint, constraints: OptimizerConstraints) -> float:
    """By how much the scores of two stages near ``pt`` have to differ for one
    to be the better one: by ``REFINE_FOUND_SHARE`` of what they are ranked by."""
    if constraints.target == OPT_TARGET_MIN_THD:
        ranked_by = pt.thd
    elif constraints.target == OPT_TARGET_MAX_POUT:
        ranked_by = pt.pout_mw
    else:
        # (a share of the power moves its logarithm by that share)
        ranked_by = pt.thd + constraints.balanced_weight / math.log(10.0)
    return REFINE_FOUND_SHARE * ranked_by


def _weighs_the_thd(constraints: OptimizerConstraints) -> bool:
    """Whether a run ranks its points by their distortion, or holds it to a
    cap. Where the third harmonic was not read the THD is a lower bound, and
    between two curves next to each other it may be nothing at all: such a
    point comes after those whose figures are whole."""
    return constraints.target != OPT_TARGET_MAX_POUT or constraints.thd_max_pct > 0


def _compute_pareto_front(points: List[OptPoint]) -> List[OptPoint]:
    """Extract Pareto front: min THD vs max Pout.

    A point is Pareto-optimal if no other point has both
    lower THD and higher Pout.
    """
    front: List[OptPoint] = []
    max_pout_seen = -1.0
    for pt in sorted(points, key=lambda p: p.thd):
        if pt.pout_mw > max_pout_seen + PARETO_DOMINANCE_EPS:
            front.append(pt)
            max_pout_seen = pt.pout_mw
    return front
