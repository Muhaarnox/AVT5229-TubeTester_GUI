"""Amplifier-package local constants.

Distortion failure codes, signal/swing thresholds, Q-point windows,
Chebyshev fit settings, and related numeric tolerances. Consumed by
``distortion``, ``sweeps``, ``stage_params``.

Public constants (e.g. ``DIST_ERR_*``) are re-exported by
``lm19.amplifier`` so callers can import them from the package root.
"""

from __future__ import annotations


# ── Distortion-failure diagnostic codes ──────────────────────────────
# Returned by diagnose_distortion() / diagnose_pp_distortion() to explain
# why compute_distortion / pp_distortion returned None. Translatable via
# ``amp.dist_err_<code>`` keys.
DIST_ERR_FEW_INTERSECTIONS = "few_intersections"   # load line crossed < 3 curves
DIST_ERR_BIAS_OUTSIDE = "bias_outside_data"        # the bias is on no side of the levels crossed
DIST_ERR_BIAS_AT_EDGE = "bias_at_data_edge"        # ... among them, too close to an end for any swing
DIST_ERR_MANUAL_SWING_SMALL = "manual_swing_small" # user-set swing < MIN_SWING_V
DIST_ERR_NO_SIGNAL = "no_signal"                   # i_max ≈ i_min (curve flat over swing)
DIST_ERR_PP_NO_COMPOSITE = "pp_no_composite"       # composite_characteristic gave < 5 pts
# a pair whose swing holds no measured level between the bias and its
# ends: its composite is read there as straight lines, and the odd
# harmonics — the only ones a pair keeps — come out zero whatever the tube
DIST_ERR_PP_NO_LEVEL_BETWEEN = "pp_no_level_between"
DIST_ERR_SPARSE_DATA = "sparse_data"               # < MIN_CURVES_IN_SWING actual Ug1 curves
                                                   # cover swing → 5-point unreliable (interp only)
# a cathode follower read off measured curves: on its drive axis the
# measured levels stand far apart — the remedy is a model, not a scan
DIST_ERR_FOLLOWER_SPARSE = "follower_sparse_data"
# the stage has windings (or a screen resistor) that move the screen
# against the cathode: only a tube model follows them, and this source
# has none — its curves were taken with every electrode on its own supply
DIST_ERR_STAGE_NEEDS_MODEL = "stage_needs_model"
# a transformer stage on measured curves whose rest point they do not
# give (the DC line meets no curve around the bias, even continued):
# its signal line runs through that point, so there is no line either
DIST_ERR_NO_REST_POINT = "no_rest_point"
# the curves the stage lacks are there, taken not far enough up the anode: it
# goes above the scan, most often in a transformer stage, which swings
# around its supply — neither a wider swing nor a finer scan helps
DIST_ERR_ANODE_BEYOND_SCAN = "anode_beyond_scan"
DIST_ERR_UNKNOWN = "unknown"                       # all upfront checks pass but compute fails
# Every code above, the one registry the texts are checked against: a code
# added without its ``amp.dist_err_<code>`` text in every language is said
# to the user as a raw code.
DIST_ERR_CODES = frozenset({
    DIST_ERR_FEW_INTERSECTIONS, DIST_ERR_BIAS_OUTSIDE, DIST_ERR_BIAS_AT_EDGE,
    DIST_ERR_MANUAL_SWING_SMALL,
    DIST_ERR_NO_SIGNAL, DIST_ERR_PP_NO_COMPOSITE,
    DIST_ERR_PP_NO_LEVEL_BETWEEN, DIST_ERR_SPARSE_DATA,
    DIST_ERR_FOLLOWER_SPARSE, DIST_ERR_STAGE_NEEDS_MODEL,
    DIST_ERR_NO_REST_POINT, DIST_ERR_ANODE_BEYOND_SCAN, DIST_ERR_UNKNOWN,
})

# Key of a 5-point result: True when no measured level stands between the
# bias and either end of the swing. The half-swing ordinates are read on
# the chords then, and the third harmonic comes out zero whatever the
# tube: ``hd3`` is None (not read) and ``thd`` is the second harmonic
# alone, itself read off three points — no bound on the whole THD.
KEY_HD3_NOT_READ = "hd3_not_read"
# The same of the stage without feedback, in the figures of a solved
# loop: the loop reads at its own drive, so either may read what the
# other does not.
KEY_HD3_NOT_READ_OPEN = "hd3_not_read_open"
# Key of a Chebyshev result read between next to no measured levels - fewer
# than ``IMD_MIN_CROSSINGS`` of one tube, than ``CHEBYSHEV_MIN_LEVELS`` of a
# pair: how many the swing holds. Its figures are an estimate.
KEY_FEW_LEVELS = "few_levels"

# In the headroom of a stage: the symmetric swing a sweep may go over,
# past the cutoff of the tube where the levels of the scan go past it.
KEY_SWING_REACH = "swing_reach"

# ── SMPTE two-tone intermodulation ───────────────────────────────────
# A low and a high tone mixed 4 : 1 by amplitude; their sum peaks at the
# half-swing the stage is analysed at. One set of figures for the
# analysis and for its check in a circuit simulator.
IMD_F1_HZ = 60.0
IMD_F2_HZ = 7000.0
IMD_A1_FRACTION = 0.8          # of the half-swing: the low tone
IMD_A2_FRACTION = 0.2          # ... and the high one
# The tones pass through the curve of the crossings themselves; with
# fewer than four of them inside the swing the interpolation between
# them, not the tube, sets the second and third order (two levels in a
# swing read IMD2 at nearly three times the truth).
IMD_MIN_CROSSINGS = 4
# What the two tones were passed through: the stage solved sample by
# sample on its tube model, or the curve through its crossings with the
# measured levels inside the swing.
IMD_METHOD_MODEL = "imd_on_model"
IMD_METHOD_CURVES = "imd_on_curves"
IMD_METHODS = frozenset({IMD_METHOD_MODEL, IMD_METHOD_CURVES})
# Why a stage has no intermodulation figures (``amp.imd_na_<code>``).
IMD_NA_PAIR = "imd_pair"                # a pair: not computed
IMD_NA_NO_FIGURES = "imd_no_figures"    # the stage has no THD either
IMD_NA_FEW_LEVELS = "imd_few_levels"    # too few measured levels in the swing
# ... in a swing that is already the widest the measured levels hold (set
# by the analysis, or set wider and held): a wider one is no remedy
IMD_NA_FEW_LEVELS_HELD = "imd_few_levels_held"
IMD_NA_NOT_SOLVED = "imd_not_solved"    # the circuit did not solve everywhere
IMD_NA_REASONS = frozenset({
    IMD_NA_PAIR, IMD_NA_NO_FIGURES, IMD_NA_FEW_LEVELS, IMD_NA_NOT_SOLVED,
    IMD_NA_FEW_LEVELS_HELD,
})

# ── Global negative feedback around one stage ────────────────────────
# What the closed loop was solved on: the tube model, sample by sample,
# or the crossings with the measured levels referred to the input.
NFB_METHOD_MODEL = "nfb_on_model"
NFB_METHOD_CURVES = "nfb_on_curves"
NFB_METHODS = frozenset({NFB_METHOD_MODEL, NFB_METHOD_CURVES})
# Why a stage has no distortion figure with feedback
# (``amp.nfb_na_<code>``).
NFB_NA_NO_FIGURES = "nfb_no_figures"      # no figures without feedback
NFB_NA_NOT_SOLVED = "nfb_not_solved"      # the loop did not solve
NFB_NA_OUT_OF_REACH = "nfb_out_of_reach"  # the levels do not hold the drive
NFB_NA_WINDINGS = "nfb_windings"          # windings on curves: model only
# the levels referred to the input stand too far apart inside the drive
# (the loop moves each by its share of the anode swing): a model, not a
# smaller swing, is the remedy
NFB_NA_SPARSE = "nfb_sparse"
NFB_NA_REASONS = frozenset({
    NFB_NA_NO_FIGURES, NFB_NA_NOT_SOLVED, NFB_NA_OUT_OF_REACH,
    NFB_NA_WINDINGS, NFB_NA_SPARSE,
})


# -- Contract vocabularies (no-magic-strings rule) --------------------
# Single source of truth for values crossing module boundaries
# (UI combos -> engine/optimizer -> export/reports). Production and
# tests must import the constants, not literals — AST ratchet in
# tests/test_conventions_guards.py::TestContractVocabularies.

# hd_method: harmonic calculation method. Maps 1:1 to the UI
# hd_method_combo; resolve_hd_method (amp_figures) expands AUTO.
HD_METHOD_AUTO = "auto"
HD_METHOD_DFT = "dft"
HD_METHOD_CHEBYSHEV = "chebyshev"
HD_METHOD_5POINT = "5point"
HD_METHODS = frozenset({
    HD_METHOD_AUTO, HD_METHOD_DFT, HD_METHOD_CHEBYSHEV, HD_METHOD_5POINT,
})
# PP variant labels in result["method"] / OptPoint.hd_method — an
# OUTPUT vocabulary (not inputs): which method ACTUALLY computed the
# composite.
HD_METHOD_CHEBYSHEV_PP = "chebyshev_pp"
HD_METHOD_CHEBYSHEV_MODEL_PP = "chebyshev_model_pp"  # UL model-Chebyshev
HD_METHOD_DFT_PP = "dft_pp"
# Every method figures may say they came by.
HD_METHOD_TAGS = HD_METHODS | frozenset({
    HD_METHOD_CHEBYSHEV_PP, HD_METHOD_CHEBYSHEV_MODEL_PP, HD_METHOD_DFT_PP,
})
# Labels of the pair methods that read the pair off its measured curves
# (the others solve it from a tube model).
PP_COMPOSITE_METHODS = frozenset({HD_METHOD_5POINT, HD_METHOD_CHEBYSHEV_PP})

# circuit: stage type (amplifier panel, optimizer, SPICE export,
# LTspice verification).
CIRCUIT_SE = "se"
CIRCUIT_SE_XFMR = "se_xfmr"
CIRCUIT_CF = "cf"
CIRCUIT_PP = "pp"
CIRCUITS = frozenset({CIRCUIT_SE, CIRCUIT_SE_XFMR, CIRCUIT_CF, CIRCUIT_PP})
# Circuits global feedback is computed around: one tube whose anode
# swings against its grid. A pair is not put through the loop, and a
# cathode follower already returns its whole output to its grid.
NFB_CIRCUITS = frozenset({CIRCUIT_SE, CIRCUIT_SE_XFMR})

# ── Signal / swing thresholds ────────────────────────────────────────
MIN_SWING_V = 0.1              # minimum half-swing to consider non-trivial
# A swing is set against the levels the tube was measured at, and the tester
# reads a level a few hundredths of a volt beside the voltage it was told. A
# curve this near to an end of the swing stands at it, and a swing this much
# wider than the crossings leave is read to its end, on along the last two of
# them: it is not one the curves do not hold. One tolerance for every method.
SWING_HOLD_TOLERANCE_V = 0.1
# ... of a small swing this share of it, or a curve at the bias would stand at
# both of its ends.
SWING_END_SHARE = 0.25
# 5-point HD analysis needs at least 3 actual measurement Ug1 curves to
# fall within the swing window [ug1_bias-half_swing, ug1_bias+half_swing].
# Fewer → all 5 sample points are linear interpolations between only 2
# data lines → b2,b3 ≈ 0 algebraically → fake-near-zero THD.
# Additionally at least one curve must be strictly inside the window
# (not at the edges) so that 5-point's intermediate samples (low_half,
# high_half) sit on real curvature rather than further interpolation.
MIN_CURVES_IN_SWING = 3
EDGE_TOL_ABS = 1e-9            # two grid voltages that are one but for rounding
# Fundamental (mA) a method that READS a stage off its measured curves —
# five ordinates or a polynomial through the levels, of one tube or of a
# pair — has to exceed: one count of the measured current. Below it the
# readings are the same number within the resolution they were taken
# with, and their differences describe nothing.
MIN_B1_MA = 0.01
# A tube is cut off below this share of its rest current (``cut_off_below``).
# The tail of a tube model never comes to nothing: a pair of EL84 driven ten
# volts past its cut-off kept 0.2 of its 18 mA there and was class A. And a
# stage its data sheet calls class A at full power still has more: 3 % of an
# EL84 on 5.2 kOhm.
CUTOFF_REST_SHARE = 0.02
# ... one that rests at a few milliamperes, below what the tester tells from
# nothing, or below this share of its own where that is less still.
CUTOFF_IA_MA = 0.05
CUTOFF_SHARE_OF_LITTLE = 0.05
# A signal says nothing about the stage it passes through (its
# efficiency, its dissipation under signal) while the power it delivers
# is below this share of what the tube dissipates at rest. A share and
# not a figure in milliwatts: a voltage amplifier on a quarter-megohm
# load delivers a fraction of a milliwatt at full drive, an output tube
# several watts. A ten-thousandth is a milliwatt for a ten-watt tube.
MIN_SIGNAL_POWER_SHARE = 1.0e-4
RA_DC_NEAR_ZERO_KOHM = 0.01    # below this Ra_dc ≈ 0, Ua_q ≈ Ub
BISECT_CONVERGENCE_V = 0.01    # bisection convergence for Q-point search
UG1_MATCH_TOLERANCE_V = 0.01   # Ug1 matching tolerance for interp_intersection
BIAS_MATCH_TOLERANCE_V = 0.05  # Ug1 tolerance for bias point matching
# A scan set to end at the supply voltage ends there: its last reading
# stands up to a volt beside the voltage it was set to. A rest point this
# little outside the scan is as good as read; farther out it is an estimate.
REST_AT_LAST_READING_V = 2.0
SLOPE_NEAR_ZERO = 0.001        # slope threshold for ra / Zout division guard
# Residual (mA) a sample of a stage solve is solved to: a nanoampere.
# The figure has to be small against the SIGNAL current, and nothing
# knows that current before the stage is solved: in a voltage amplifier
# on a quarter-megohm load it is a hundredth of a milliampere, and in a
# stage with heavy feedback (a follower, a cathode winding) the
# distortion sits a thousand times below the signal. A loose figure
# leaves such samples where they started, or the distortion wandering
# with it; a tight one costs a step or two of a solve that converges
# fast. Solved a thousand times tighter still, the distortion does not
# move — there is nothing further to gain.
FIXED_POINT_CONVERGENCE_MA = 1e-6
# Fundamental (mA) a method that SOLVES the stage from a tube model has
# to exceed: the residual its samples are solved to. A model has no
# count of a measured current to stay above — one floor for the
# single-ended and the push-pull solves.
MIN_SOLVED_B1_MA = FIXED_POINT_CONVERGENCE_MA
BALANCE_SWING_NEAR_ZERO = 0.001  # PP balance error: guard against zero swing
DB_MULTIPLIER = 20.0           # dB = 20 * log10(ratio)


# ── Class detection (A / AB / B) ─────────────────────────────────────
# The class is the part of the cycle a tube conducts: all of it - A, about
# half - B, anything between - AB. "About half" is cut off for at least this
# share of the cycle: conducting for 200 degrees of the 360 or less.
CLASS_B_CUT_OFF_SHARE = 0.45
# ... and what the class of a stage is called
STAGE_CLASS_A = "A"
STAGE_CLASS_AB = "AB"
STAGE_CLASS_B = "B"
STAGE_CLASSES = (STAGE_CLASS_A, STAGE_CLASS_AB, STAGE_CLASS_B)

# ── Chebyshev / Q-point / sweep ──────────────────────────────────────
CHEBYSHEV_BOUNDARY = 1.05      # normalized boundary margin for Chebyshev fit
# An edge of the swing window is covered when a point of the fit lies
# this close to it (in shares of the half-swing) on either side; an edge
# no point covers takes the nearest point beyond it, so the polynomial is
# read at the edge between points instead of run past the last one.
CHEBYSHEV_EDGE_COVER = CHEBYSHEV_BOUNDARY - 1.0
# Measured levels a swing has to hold for a polynomial through them to be the
# characteristic of the stage. Against the spectrum of the tube itself (eight
# tubes, two thousand stages) every fourth THD such a polynomial gave off three
# levels was more than a tenth of itself out, half of it at worst, and off four
# behind a transformer every fifth. With fewer the harmonics are read off the
# curve the two tones pass through, which is as far out in one stage of
# fifteen; and where even that one is not to be told from the interpolation
# (``IMD_MIN_CROSSINGS``), the figures say they are an estimate.
CHEBYSHEV_MIN_LEVELS = 5
# The same of a push-pull pair. Its even harmonics are gone, and what is left
# takes more levels to tell: against the pair solved on the model of its tube
# (seven types, five hundred stages) the THD of a polynomial was more than a
# tenth of itself out in one stage of five off five levels, of six off six, and
# in none off seven. Read between the points it is so in one of fifteen. Off
# four levels and fewer it is so in half of the stages however they are read,
# and off two the polynomial is the better guess: it stays.
PAIR_MIN_LEVELS = 7
Q_WINDOW_UA_V = 15.0           # Ua proximity window for Q-point quality check
# A bias this far outside the measured levels still has its screen
# current read off them.
Q_WINDOW_UG1_V = 1.0
Q_WINDOW_UG2_V = 5.0           # Ug2 proximity window for Ig2 lookup at Q-point
BIASES_TRIED = 50              # by "Auto Q", over the measured levels
MIN_SWEEP_SWING_V = 0.5        # minimum swing for amplitude/Ra sweep
# The composite extrapolates tube B beyond its data
# edge toward cutoff (normal for class AB — the passport EL84 PP point
# mirrors 10 V past a scan that stops at the bias). The tail is UNCERTAIN
# when the current at B's data edge is still large RELATIVE TO THE
# ANALYZED SIGNAL AMPLITUDE (ia_edge / b1, b1 ≈ (i_max−i_min)/2) — a
# grid-max denominator would depend on how far the positive Ug1 side was
# scanned, which is not physical. Warn tier: recommend rescanning B to
# deeper Ug1. Probed EL84@-11V: edge Ia 12 mA; tail model = space-charge
# 3/2 law (clamp 10.6 → linear 0.47 → 3/2 0.22 mA mean error vs truth).
B_EXTRAP_WARN_EDGE_FRACTION = 0.15
SRK_DIVERGENCE_THRESHOLD_PCT = 20.0  # SRK vs numerical divergence warning threshold (%)
# The harmonics a method tells: HD2 up to this one. A polynomial through
# measured points tells as many of them as its points allow, HD2 and HD3 at the
# least.
MAX_HARMONIC = 9
MIN_CHEBYSHEV_HARMONIC = 3
CHEBYSHEV_OVERFIT_RATIO = 3    # need ≥3 points per 2 harmonics to avoid overfitting

# ── What the optimizer is asked for ──────────────────────────────────
# The figure a run looks for.
OPT_TARGET_MIN_THD = "min_thd"
OPT_TARGET_MAX_POUT = "max_pout"
OPT_TARGET_BALANCED = "balanced"         # both, by the weight of the panel
OPT_TARGETS = frozenset({
    OPT_TARGET_MIN_THD, OPT_TARGET_MAX_POUT, OPT_TARGET_BALANCED})
# The screen taps it tries: the one of the panel alone, the historical ones
# ticked, equal steps of a range, or both.
TAP_SWEEP_OFF = "off"
TAP_SWEEP_PRESETS = "presets"
TAP_SWEEP_CUSTOM = "custom"
TAP_SWEEP_PRESETS_CUSTOM = "presets_custom"
TAP_SWEEPS = frozenset({
    TAP_SWEEP_OFF, TAP_SWEEP_PRESETS, TAP_SWEEP_CUSTOM, TAP_SWEEP_PRESETS_CUSTOM})
# What the power a pair still gives in class A is asked to reach: nothing,
# so many watts, such a share of the power of the point.
CLASS_A_POWER_OFF = "off"
CLASS_A_POWER_ABSOLUTE = "absolute"
CLASS_A_POWER_PERCENT = "percent"
CLASS_A_POWER_MODES = frozenset({
    CLASS_A_POWER_OFF, CLASS_A_POWER_ABSOLUTE, CLASS_A_POWER_PERCENT})

# ── The S/R/K of the record against the slopes of the curves ─────────
SRK_CHECK_OK = "ok"
SRK_CHECK_DIVERGENCE = "divergence"
SRK_CHECKS = frozenset({SRK_CHECK_OK, SRK_CHECK_DIVERGENCE})

# ── What limits the drive of a stage (compute_headroom) ──────────────
LIMIT_CUTOFF = "cutoff"              # the tube cuts off
LIMIT_DATA = "data_limit"            # the measured grid levels end
# the next level was measured, and its curve ends before the line of the load:
# it is the anode voltage of the scan, or a limit it stopped at, that ran out
LIMIT_CURVE_ENDS = "curve_ends"
LIMIT_GRID_CURRENT = "grid_current"  # the grid reaches the cathode
DRIVE_LIMITS = frozenset({LIMIT_CUTOFF, LIMIT_DATA, LIMIT_CURVE_ENDS,
                          LIMIT_GRID_CURRENT})

# ── Figures not to trust ─────────────────────────────────────────────
# Harmonics that together exceed the fundamental are pulses of current,
# not an amplifier stage — and the usual mark of a calculation that
# left the ground it stands on.
THD_NOT_A_STAGE_PCT = 100.0
# The share of the signal of a pair that no reading tells - its anodes swing
# past the scan, and the curves are continued along a slope there - and above
# what share the stage is no longer a measured one: the larger part of it.
KEY_GUESSED_SHARE = "anode_guessed_fraction"
BEYOND_SCAN_SHARE_MAX = 0.5
# Why the figures of a stage are not to be trusted (the answers of
# lm19.amplifier.figures.figures_not_to_trust).
UNTRUSTED_NOT_SOLVED = "not_solved"
UNTRUSTED_NOT_A_STAGE = "not_a_stage"
UNTRUSTED_BEYOND_SCAN = "beyond_scan"
UNTRUSTED_REASONS = frozenset({
    UNTRUSTED_NOT_SOLVED, UNTRUSTED_NOT_A_STAGE, UNTRUSTED_BEYOND_SCAN})
# A point of a sweep whose measured curves do not hold the swing it asks
# for: what the method reads there is a smaller swing — another stage —
# and drawn among the others it would pass for the asked one.
SWEEP_SWING_HELD = "swing_held"
# ... or that hold it with fewer than three of them inside: the levels of a
# follower stand the farther apart along its drive the lighter its load.
SWEEP_FEW_LEVELS = "few_levels"
# Why a sweep leaves a point out (the reasons it hands its caller).
LEFT_OUT_REASONS = UNTRUSTED_REASONS | frozenset({SWEEP_SWING_HELD, SWEEP_FEW_LEVELS})

# ── Pa averaging ─────────────────────────────────────────────────────
N_PA_SAMPLES = 64  # samples per cycle for Pa averaging (enough for < 0.1% error)

# ── Stage parameter finite differences (model gm/ra) ─────────────────
MODEL_GM_DELTA_V = 0.05   # Ug1 step for gm finite difference (V)
MODEL_RA_DELTA_V = 1.0    # Ua step for ra finite difference (V)
# Internal resistance given to a model whose curve is flat within
# rounding: a gigaohm, beyond any tube. It only keeps mu = gm*ra and the
# gain formula finite — the gain it yields is that of a current source.
MODEL_RA_CEILING_KOHM = 1.0e6
