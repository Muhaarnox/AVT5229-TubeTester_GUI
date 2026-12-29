"""What the analysis of an amplifier stage is asked and what it answers: the
request (``AmpParams``), the figures of each source (``SourceResult``) and of
the whole stage (``AnalysisResult``), the line of the plot
(``WorkingLineView``), a sweep of the load for a tool (``LoadSweep``) - and the
codes its errors, notes and warnings are told by.

Pure data; no Qt.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

from lm19.amplifier.constants import (
    CIRCUIT_PP,
    CIRCUIT_SE,
    HD_METHOD_5POINT,
    HD_METHOD_AUTO,
)
from lm19.constants import SOURCE_MEASUREMENTS

if TYPE_CHECKING:
    import numpy as np

    from lm19.amplifier.figures import StageFigures
    from lm19.amplifier.loadlines import LoadLine
    from lm19.amplifier.stage_params import StageParameters
    from lm19.amplifier.sweeps import Headroom
    from lm19.analysis import MeasuredSrk


# ─── Codes ───────────────────────────────────────────────────────────────

# SourceResult.warnings entries are {"code": WARN_*} with the figures of their
# text; the UI maps them to amp.warn_<code>.
WARN_MODEL_FALLBACK = "model_fallback"
WARN_UG2_FILTER_EMPTY = "ug2_filter_empty"
# The screen level asked for holds no point of a series read at one
# screen level: the figures are of the curves of that level (``level``).
WARN_UG2_FILTER_OTHER_LEVEL = "ug2_filter_other_level"
WARN_DFT_NO_MODEL = "dft_no_model"
WARN_DFT_NEWTON_NOT_CONVERGED = "dft_newton_not_converged"
WARN_UL_TAP_IGNORED_BY_METHOD = "ul_tap_ignored_by_method"
WARN_PP_TAIL_EXTRAPOLATED = "pp_tail_extrapolated"
# ...of figures solved on a model: under the lowest measured curve, far from
# cut-off there, the current is the word of the model alone.
WARN_MODEL_BELOW_THE_CURVES = "model_below_the_curves"
# The card limits the screen, and neither the curves nor a model tell what it
# takes.
WARN_SCREEN_POWER_UNKNOWN = "screen_power_unknown"
# The signal takes the grid over the cathode: it draws a current no model of
# the anode knows of.
WARN_GRID_DRIVEN_POSITIVE = "grid_driven_positive"
WARN_PA_AVG_NOT_CONVERGED = "pa_avg_not_converged"
WARN_HD_FALLBACK_5POINT = "hd_fallback_5point"
# A screen tap or a cathode winding was asked for a stage that has no
# transformer winding to put it on: the analysis ran without it.
WARN_COUPLING_NOT_APPLICABLE = "coupling_not_applicable"
# The screen current is part of the load current, but the model in use
# reports none: the load term is missing from the numbers.
WARN_SCREEN_CURRENT_UNKNOWN = "screen_current_unknown"
# ... or gives the screen another one (``model``) than the tube was measured to
# take where the stage goes (``measured``).
WARN_SCREEN_CURRENT_OFF = "screen_current_off"
# Windings were asked for, but there is no tube model of a matched pair
# to apply them to: the analysis ran without them.
WARN_COUPLING_NEEDS_MODEL = "coupling_needs_model"
# The screen follows the anode beyond the screen voltages the tube was
# measured at: the model is extrapolating there.
WARN_SCREEN_OUTSIDE_MEASURED = "screen_outside_measured"
# The anodes of a pair solved on measured curves swing past the anode
# voltages the tubes were measured at: a visible share of the signal is
# read off the continuation of the curves.
WARN_PP_ANODE_BEYOND_SCAN = "pp_anode_beyond_scan"
# ...of a pair of two different tubes: no tube model computes such a
# pair, the advice is a scan of both to a higher anode voltage.
WARN_PP_ANODE_BEYOND_SCAN_OF_TWO = "pp_anode_beyond_scan_of_two"
# A pair of two different tubes is computed on their measured curves:
# the model ticked describes one of them and is not used for the pair.
WARN_PP_ON_CURVES_OF_TWO = "pp_on_curves_of_two"
# The two tubes of a pair are of different types (``tube_a``, ``tube_b``): the
# pair is computed as chosen, and the choice is most likely a slip.
WARN_PP_TWO_TYPES = "pp_two_types"
# The method of the figures (``method``) reads a pair off its measured
# curves: the model ticked (``source``) had no part in them.
WARN_PP_METHOD_ON_CURVES = "pp_method_on_curves"
# DFT was asked for a pair of two different tubes: it solves one model
# of a matched pair; the pair was read off its curves with 5-point.
WARN_DFT_PAIR_OF_TWO = "dft_pair_of_two"
# The rest point of a transformer stage or of a pair on measured curves
# lies outside the scan of its curve (a hot curve cut short at its
# dissipation limit, a scan that ends before the supply voltage): its
# current is read along the slope the curve ends with — an estimate
# (``ua``, ``volts``).
WARN_REST_BEYOND_SCAN = "rest_beyond_scan"
# ...of a pair of two different tubes (the farther one, ``volts``): no
# tube model computes such a pair, the advice is a scan of both.
WARN_REST_BEYOND_SCAN_OF_TWO = "rest_beyond_scan_of_two"
# A resistor in series with the screen was asked for, but there is no
# tube model to compute the screen behind it: the analysis ran with the
# screen on a stiff supply.
WARN_SCREEN_RESISTOR_NEEDS_MODEL = "screen_resistor_needs_model"
# A screen resistor was asked for a stage it is not computed in (a
# cathode follower): the analysis ran without it.
WARN_SCREEN_RESISTOR_NOT_APPLICABLE = "screen_resistor_not_applicable"
# The stage parameters were read off measured curves too flat to give
# the internal resistance of the tube: it is taken at the resolution
# limit, and the gain shown is a lower bound.
WARN_RA_UNRESOLVED = "ra_unresolved"
# The transconductance of the stage parameters was read off measured
# curves that stand on one side of the rest point alone (the curves of
# the other side end before its anode voltage): the gain is an estimate.
WARN_GM_ONE_SIDED = "gm_one_sided"
# The screen winding stands in anti-phase, and what it feeds back is more than
# the internal resistance of the tube: that of the stage is negative (``zout``,
# seen from the anode winding), and a load above it is driven into a latch ...
WARN_ZOUT_NEGATIVE = "zout_negative"
# ... which the load of this stage is.
WARN_STAGE_LATCHES = "stage_latches"
# The figures of the panel are not those of a working stage (``reason``
# — one of UNTRUSTED_REASONS): they are shown, and shown as such.
WARN_FIGURES_NOT_TO_TRUST = "figures_not_to_trust"
# ``n`` points of the sweeps drawn beside the figures were left out for
# the same reasons.
WARN_SWEEP_POINTS_LEFT_OUT = "sweep_points_left_out"
# The 5-point figures read no third harmonic: no measured level stands
# between the bias and the ends of the swing (``KEY_HD3_NOT_READ``) —
# THD is the second harmonic alone.
WARN_HD3_NOT_READ = "hd3_not_read"
# Next to no measured levels (``n``) stand inside the swing: the harmonics are
# read off the curve between them, and are an estimate.
WARN_FEW_LEVELS = "few_levels"
# ``n`` points of the sweeps were left out: the measured curves there do
# not hold the swing the point asks for (``SWEEP_SWING_HELD``).
WARN_SWEEP_SWING_HELD = "sweep_swing_held"
# ... or hold it with next to no levels inside (``SWEEP_FEW_LEVELS``).
WARN_SWEEP_FEW_LEVELS = "sweep_few_levels"
ENGINE_WARNING_CODES = frozenset({
    WARN_MODEL_FALLBACK, WARN_UG2_FILTER_EMPTY, WARN_DFT_NO_MODEL,
    WARN_DFT_NEWTON_NOT_CONVERGED, WARN_UL_TAP_IGNORED_BY_METHOD,
    WARN_PP_TAIL_EXTRAPOLATED, WARN_MODEL_BELOW_THE_CURVES, WARN_PA_AVG_NOT_CONVERGED,
    WARN_SCREEN_POWER_UNKNOWN, WARN_GRID_DRIVEN_POSITIVE,
    WARN_HD_FALLBACK_5POINT, WARN_COUPLING_NOT_APPLICABLE,
    WARN_SCREEN_CURRENT_UNKNOWN, WARN_SCREEN_CURRENT_OFF, WARN_COUPLING_NEEDS_MODEL,
    WARN_SCREEN_OUTSIDE_MEASURED, WARN_PP_ANODE_BEYOND_SCAN,
    WARN_SCREEN_RESISTOR_NEEDS_MODEL, WARN_SCREEN_RESISTOR_NOT_APPLICABLE,
    WARN_RA_UNRESOLVED, WARN_GM_ONE_SIDED, WARN_FIGURES_NOT_TO_TRUST,
    WARN_SWEEP_POINTS_LEFT_OUT, WARN_PP_ANODE_BEYOND_SCAN_OF_TWO,
    WARN_PP_ON_CURVES_OF_TWO, WARN_PP_METHOD_ON_CURVES,
    WARN_ZOUT_NEGATIVE, WARN_STAGE_LATCHES,
    WARN_DFT_PAIR_OF_TWO, WARN_REST_BEYOND_SCAN,
    WARN_PP_TWO_TYPES, WARN_FEW_LEVELS,
    WARN_REST_BEYOND_SCAN_OF_TWO, WARN_HD3_NOT_READ,
    WARN_SWEEP_SWING_HELD, WARN_SWEEP_FEW_LEVELS, WARN_UG2_FILTER_OTHER_LEVEL,
})
# Warnings that mean: the request asked for windings a transformer stage
# can carry, and the numbers of the source are those of the stage
# WITHOUT them (see ``numbers_lack_windings``).
WINDINGS_DROPPED_WARNINGS = frozenset({
    WARN_COUPLING_NEEDS_MODEL, WARN_UL_TAP_IGNORED_BY_METHOD,
})
# WorkingLineView.error / .note and AnalysisResult.error codes.
VIEW_ERR_NO_DATA = "no_data"
VIEW_ERR_NEEDS_UG2 = "needs_ug2"
VIEW_NOTE_FIXED_UG2 = "fixed_ug2"
# ... and those of a pair of two tubes: the second is not chosen (or is off
# the plots, or is the first), the two were measured with their screens fed
# apart (``error_params`` names both).
ENGINE_ERR_PP_NO_TUBE_B = "pp_no_tube_b"
ENGINE_ERR_PP_SCREENS_APART = "pp_screens_apart"
ANALYSIS_ERRORS = frozenset({
    VIEW_ERR_NO_DATA, VIEW_ERR_NEEDS_UG2, ENGINE_ERR_PP_NO_TUBE_B,
    ENGINE_ERR_PP_SCREENS_APART})
VIEW_CODES: frozenset = ANALYSIS_ERRORS | frozenset({VIEW_NOTE_FIXED_UG2})
# WorkingLineView.pp_line_source: where the drawn line of a push-pull
# stage comes from — the joint solve of the pair on its tube model, the
# same solve on its measured curves, or the construction that needs
# neither (straight segments Zaa/2 -> Zaa/4).
PP_LINE_MODEL = "joint_model"
PP_LINE_CURVES = "joint_curves"
PP_LINE_DISPLAY = "display"
PP_LINE_SOURCES = frozenset({PP_LINE_MODEL, PP_LINE_CURVES, PP_LINE_DISPLAY})


# ─── The request ─────────────────────────────────────────────────────────

@dataclass
class AmpParams:
    """All parameters needed for a single analysis run."""

    ub: float = 250.0
    ra: float = 5.0
    ug1_bias: float = -7.0
    half_swing: Optional[float] = None
    circuit: str = CIRCUIT_SE  # "se" | "se_xfmr" | "cf" | "pp"
    pa_max: float = 12.5
    # ... and of the screen, W; 0 - the card of the tube gives none
    pg2_max: float = 0.0
    # Those of the second of two different tubes in a pair, by its own card;
    # 0 - it is not known, and those of the first stand for it.
    pa_max_b: float = 0.0
    pg2_max_b: float = 0.0

    # Data source selection
    sources: List[str] = field(default_factory=lambda: [SOURCE_MEASUREMENTS])
    hd_method: str = HD_METHOD_AUTO
    series_id: Optional[int] = None

    # Ug2 filter
    ug2_filter: Optional[float] = None
    # The screen level asked for, where the series was not measured at it and
    # ``ug2_filter`` is the nearest it was (``screen_of_the_stage``): the
    # analysis says whose figures these are.
    ug2_asked: Optional[float] = None
    # Lamp's nominal Ug2 from config (LampConfig.ug2): what the analysis
    # suggests where it has to ask the user for the screen voltage of a
    # pentode model (``AmplifierEngine.model_screen``). The UI sets it from the
    # currently selected lamp before calling analyze().
    lamp_ug2_default: Optional[float] = None

    # NFB
    nfb_db: Optional[float] = None  # None = disabled

    # Windings of the output transformer that the tube electrodes are
    # tied to — transformer stages only (SE transformer, push-pull).
    # Both are turns relative to the ANODE winding.
    ul_tap: Optional[float] = None  # None = disabled; screen tap fraction
    # None = no cathode winding; cathode turns / anode turns
    cathode_winding: Optional[float] = None

    # Resistor in series with the screen of a pentode (kOhm; None or 0
    # = the screen straight on its supply) — SE, SE transformer and
    # push-pull stages, one resistor per tube.
    screen_resistor: Optional[float] = None
    # What that resistor is fed from, V; None or 0 = the anode supply.
    screen_supply: Optional[float] = None
    # A capacitor across the resistor: it then acts on the rest point
    # alone, the screen keeps under signal the voltage it rests at.
    screen_bypass: bool = False

    # Circuit-specific
    ra_dc: float = 0.05  # SE Transformer: DC winding resistance (kΩ)
    cf_rk: float = 10.0  # CF: cathode resistance (kΩ)
    cf_rl: float = 10.0  # CF: load resistance (kΩ)
    pp_raa: float = 8.0  # PP: Ra anode-to-anode (kΩ)
    pp_ra_dc: float = 0.1  # PP: half-primary DC winding resistance (kΩ)
    pp_matched: bool = True
    pp_tube_b_sid: Optional[int] = None  # PP: series_id for second tube

    # Display options
    show_hd45: bool = False  # show HD4/HD5 on plots
    show_gzp: bool = False   # show Gain/Zout/Pa on Ra plot

    # Sweep config
    amp_steps: int = 40
    ra_steps: int = 60
    ra_min_factor: float = 0.2
    ra_max_factor: float = 5.0
    ra_min_abs: float = 0.5
    ra_max_abs: float = 100.0

    @property
    def asked_half_swing(self) -> Optional[float]:
        """The half-swing the panel asks for; None -- none asked (0 is
        none). A swing too small to read is asked for all the same: the
        methods refuse it by name (``DIST_ERR_MANUAL_SWING_SMALL``)
        instead of reading the stage at a swing nobody set."""
        return self.half_swing if self.half_swing else None

    @property
    def two_tubes(self) -> bool:
        """The stage is a pair made of two tubes, not of one and its
        mirror — whether or not the second one is chosen yet."""
        return self.circuit == CIRCUIT_PP and not self.pp_matched


@dataclass
class SourceResult:
    """Analysis results for a single data source."""

    dist: Optional[StageFigures] = None
    dist_error: Optional[str] = None  # DIST_ERR_* code if dist is None
    # Diagnostic payload for dist_error (e.g. the measured Ug1 span for
    # the bias_outside/at_edge codes) — the panel message must tell the
    # user WHAT range is valid, not just that theirs is not.
    dist_error_params: Optional[Dict] = None
    # SMPTE two-tone intermodulation at the swing of ``dist``; without
    # figures — why (an IMD_NA_* code): a missing line reads as "none"
    imd: Optional[Dict] = None
    imd_error: Optional[str] = None
    headroom: Optional[Headroom] = None
    stage: Optional[StageParameters] = None
    # the S/R/K measured on the tube at the rest point of the stage; None —
    # there are none, or they were measured at another point
    srk: Optional[MeasuredSrk] = None
    sweep_amp: List[Dict] = field(default_factory=list)
    sweep_ra: List[Dict] = field(default_factory=list)
    # why swept points are no rows of either (``LEFT_OUT_REASONS``)
    amp_left_out: List[str] = field(default_factory=list)
    ra_left_out: List[str] = field(default_factory=list)
    # at how many more loads the method reads nothing, where the curves hold
    # the swing
    ra_unread: int = 0
    # what the screen dissipates at rest and averaged over the signal, mW
    # (of a pair - that of the hotter of its tubes)
    pg2_mw: Optional[float] = None
    pg2_signal_mw: Optional[float] = None
    # the current of the screen at rest, mA, which the cathode carries beside
    # that of the anode; None - nobody can tell it
    ig2_rest_ma: Optional[float] = 0.0
    # What the load carries, and its supply feeds, for a milliampere of the
    # anode (``tube_curves.load_per_anode``): more than one with the screen on
    # the anode.
    load_per_anode: float = 1.0
    # The same of the screen of the second of two different tubes in a pair:
    # each is held to its own card.
    pg2_b_mw: Optional[float] = None
    pg2_b_signal_mw: Optional[float] = None
    pa_avg: Optional[Dict] = None  # model-based average Pa over signal cycle
    # True when a MODEL source was requested but the model was not
    # found (refit/removed) and the analysis silently ran on raw
    # measurements instead — the UI must not label such results as model-based.
    model_fallback: bool = False
    # Degradation signals for the UI: list of {"code": str, **params} dicts.
    # The report renders them as a ⚠ block (amp.warn_<code> i18n keys) and
    # the main-window status-bar indicator aggregates them per run.
    warnings: List[Dict] = field(default_factory=list)
    # Global feedback: the small-signal figures (gain, output impedance
    # divided by the feedback factor) ...
    nfb: Optional[Dict] = None
    # ... and the distortion of the closed loop, solved at the output of
    # the stage without feedback; without it — why (an NFB_NA_* code)
    nfb_loop: Optional[Dict] = None
    nfb_loop_error: Optional[str] = None
    method_used: str = HD_METHOD_5POINT
    # The amplitude sweep of the stage settled under each swing — a
    # bypassed screen resistor under a signal that lasts; ``sweep_amp``
    # then is the stage with its screen at rest. Empty for any other
    # stage. Same rows, fewer of them.
    sweep_amp_settled: List[Dict] = field(default_factory=list)
    # What the transformer windings do to the stage (see
    # ``amp_summaries.windings_summary``); None for a plain stage.
    windings: Optional[Dict] = None
    # Voltages of a cathode follower against ground (see
    # ``amp_summaries.follower_summary``); None for any other stage.
    follower: Optional[Dict] = None
    # A screen fed through a series resistor (see
    # ``amp_summaries.screen_feed_summary``); None without one.
    screen_feed: Optional[Dict] = None


@dataclass
class LoadSweep:
    """The load sweep of the stage on the panel for a tool that gives
    ONE answer — "Optimize Ra" (``AmplifierEngine.load_sweep``): the rows
    of the load plot of the panel over the loads the tool asks for, and
    why there are none."""

    rows: List[Dict] = field(default_factory=list)
    # why swept points are no rows (``LEFT_OUT_REASONS``)
    left_out: List[str] = field(default_factory=list)
    # at how many more the method reads nothing, where the curves hold the swing
    unread: int = 0
    # the method the rows are read by; None — no load was swept
    method: Optional[str] = None
    # why the stage has no figures at its own load, as the panel says it:
    # the code and the figures it names
    dist_error: Optional[str] = None
    dist_error_params: Optional[Dict] = None
    # the source asks for a screen voltage the data do not hold
    needs_ug2: bool = False


@dataclass
class WorkingLineView:
    """Light-weight working-line bundle for the 2D plot.

    One builder (:func:`lm19.amp_line.working_line_view`) off one stage and one
    routing of the methods, in the full ``analyze()``
    (``AnalysisResult.working_line``) and in the live tick
    (``compute_working_line``): the plot and the panel cannot diverge.

    ``method_used`` is the HD method actually applied (every displayed
    number must carry its method label). ``note`` — e.g. ``fixed_ug2``:
    UL tap set but no model, so intersections use the fixed measured
    Ug2. ``error`` — one of ``ANALYSIS_ERRORS`` (the live path opens
    no dialogs — the controller renders a marker instead), with the
    figures its text names in ``error_params``.
    """

    circuit: str = CIRCUIT_SE
    load_line: Optional[LoadLine] = None
    # Line vertices (working_line_polyline); empty = draw nothing.
    polyline: List[Tuple[float, float]] = field(default_factory=list)
    # DC line (xfmr/PP) — dashed segment.
    dc_polyline: List[Tuple[float, float]] = field(default_factory=list)
    q_ua: Optional[float] = None
    q_ia: Optional[float] = None
    intersections: List[Dict] = field(default_factory=list)
    hd: Optional[StageFigures] = None
    hd_error: Optional[str] = None
    method_used: str = HD_METHOD_5POINT
    note: str = ""
    error: Optional[str] = None
    error_params: Dict[str, str] = field(default_factory=dict)
    # Model UL family (ug1, ua[], ia[]): the curves the tube actually
    # follows when tap>0 (Ug2_eff = f(Ua)); drawn dashed. Empty when
    # tap=0 or without a model (then note='fixed_ug2').
    model_family: List[Tuple[float, np.ndarray, np.ndarray]] = \
        field(default_factory=list)
    # PP composite (data-path composite_characteristic at Ua=Ub — the
    # same curve pp_distortion/Chebyshev analyse): points
    # {ug1, ia_a, ia_b, ia_composite}, mirrored around pp_bias. Drawn
    # folded on Transfer (fold_pp_composite). Empty for non-PP circuits.
    pp_composite: List[Dict] = field(default_factory=list)
    pp_bias: float = 0.0
    # Q/swing geometry on the working line
    # (ug1_0/ua_0/ia_0 + pt_neg/pt_pos/pt_low_half/pt_high_half): pure
    # interpolation between the crossings. The HD method must not affect it -
    # the markers of the plots stand whatever method the figures are by.
    swing_geometry: Dict = field(default_factory=dict)
    # PP: tube A anode trajectory from the joint solve of the pair (kink
    # Zaa/2 -> Zaa/4) — on the tube model, or on the measured curves
    # when there is none. Non-empty means polyline/intersections/
    # swing_geometry are ALREADY joint-based (single source for every
    # plot); empty means the constructed display line is in use (no
    # solve to take a path from). ``pp_line_source`` names which of the
    # three is drawn (PP_LINE_*) — the UI labels the line with it.
    pp_trajectory: List[Dict] = field(default_factory=list)
    pp_kink: Optional[Dict] = None
    pp_line_source: str = PP_LINE_DISPLAY
    # What the transformer windings do to the load (the part of
    # ``SourceResult.windings`` that needs no swing); None for a plain
    # stage. The line is drawn in the tube's own coordinates, so with a
    # cathode winding its load is not the one the transformer is
    # specified with — whoever labels the line needs both.
    windings: Optional[Dict] = None


@dataclass
class AnalysisResult:
    """Complete analysis result across all sources."""

    per_source: Dict[str, SourceResult] = field(default_factory=dict)
    pp_dist: Optional[StageFigures] = None  # PP-specific composite result
    pp_dist_error: Optional[str] = None  # DIST_ERR_PP_* code if pp_dist is None
    # the source the pair was computed with (a pair has one set of
    # numbers; they are kept under the measurements key of per_source)
    pp_source: str = SOURCE_MEASUREMENTS
    # the source the tools around the engine compute a single-ended stage
    # with (``AmplifierEngine.ticked_model``): the marks of the load plot
    # stand on its curve — the curve "Optimize Ra" picks its load from
    tools_source: Optional[str] = None
    load_line: Optional[LoadLine] = None
    error: Optional[str] = None  # one of ANALYSIS_ERRORS
    # the figures the text of ``error`` names
    error_params: Dict[str, str] = field(default_factory=dict)
    circuit: str = CIRCUIT_SE
    params: Optional[AmpParams] = None
    # Set when ``error == "needs_ug2"``: a value the UI dialog should
    # pre-fill (lamp.ug2 from config if available, else DEFAULT_UG2_V).
    # The user is then prompted to confirm/edit; the engine never silently
    # picks a Ug2 for a pentode model when measurements lack one.
    suggested_ug2: Optional[float] = None
    # Working-line bundle for 2D (same math as the panel).
    working_line: Optional[WorkingLineView] = None
    # The ticked sources that are models of the tube reference and not
    # fitted to the series, with the tube each is of: a KT88 laid over the
    # scan of an EL84 gives the figures of a KT88.
    reference_tubes: Dict[str, str] = field(default_factory=dict)


def numbers_lack_windings(source: SourceResult) -> bool:
    """True when the request asked for windings and the numbers of
    ``source`` — distortion, power, the amplitude sweep — are those of
    the stage without them.

    Read off the warnings the analysis raised, so the answer cannot
    drift from what the panel tells the user. Whoever sets these numbers
    against another computation of the stage WITH its windings (the
    LTspice verification) has to label them, and must not offer the
    sweep as a reference.
    """
    return any(w.get("code") in WINDINGS_DROPPED_WARNINGS
               for w in source.warnings)


def numbers_lack_screen_resistor(source: SourceResult) -> bool:
    """The request asked for a resistor in series with the screen, and
    the numbers of ``source`` are those of the stage with the screen
    straight on its supply (the warnings of the source say why)."""
    return any(w.get("code") == WARN_SCREEN_RESISTOR_NEEDS_MODEL
               for w in source.warnings)
