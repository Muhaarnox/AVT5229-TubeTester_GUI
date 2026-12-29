"""Amplifier design analysis engine — package facade.

Pure calculation module — no Qt dependencies.

Core formulas follow "Radiotron Designer's Handbook, 4th ed.",
see SOURCES_INDEX.md.

Provides load line models, distortion analysis (5-point, Chebyshev,
DFT, IMD), parameter sweeps, bias optimization, headroom estimation,
stage parameters (gain, Zout), and data source management.

Submodules, each standing on those above it:
  - ``constants``     — DIST_ERR_*, MIN_*, Q_WINDOW_*, Chebyshev/Pa
  - ``roots``         — one unknown of a circuit: bisection, secant, chord
  - ``loadlines``     — LoadLine Protocol + 4 concrete classes
  - ``winding_forms`` — the printed forms of a cathode winding
  - ``measured_surface`` — a tube as measured: Ia(Ua, Ug1) read anywhere
  - ``stage_points``  — where curves meet a line: keys, reading between points
  - ``circuit_solver`` — the circuit of a tube and of a pair solved
  - ``tube_curves``   — the curves of one tube, the slice at one screen
  - ``swing``         — how wide a swing the crossings hold
  - ``rest_point``    — where a stage rests
  - ``stage_params``  — gm/ra estimators, gain/Zout/DF, the windings
  - ``signal_line``, ``crossings`` — the line a signal walks, where the curves
    cross it
  - ``figures``       — the form of a result, the class of a stage, trust
  - ``five_ordinates``, ``chebyshev``, ``dft`` — the methods of one tube
  - ``pair_composite``, ``pair_on_curves``, ``pair_on_model`` — a pair
  - ``reasons``       — why the measured curves give a stage no figures
  - ``imd``, ``feedback`` — two tones through a stage, a loop around it
  - ``distortion``    — the figures of one tube by the method asked for
  - ``sweeps``, ``follower_sweep`` — sweep_*, headroom, Pa, the screen

This ``__init__`` re-exports the public API so existing
``from lm19.amplifier import …`` imports keep working without changes.
"""

from __future__ import annotations

# Constants — error codes and tunable thresholds
from lm19.amplifier.constants import (
    BALANCE_SWING_NEAR_ZERO,
    BIAS_MATCH_TOLERANCE_V,
    BISECT_CONVERGENCE_V,
    CHEBYSHEV_BOUNDARY,
    CHEBYSHEV_OVERFIT_RATIO,
    CIRCUIT_CF,
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    CIRCUITS,
    CUTOFF_IA_MA,
    DB_MULTIPLIER,
    DIST_ERR_ANODE_BEYOND_SCAN,
    DIST_ERR_BIAS_AT_EDGE,
    DIST_ERR_BIAS_OUTSIDE,
    DIST_ERR_CODES,
    DIST_ERR_FEW_INTERSECTIONS,
    DIST_ERR_MANUAL_SWING_SMALL,
    DIST_ERR_NO_SIGNAL,
    DIST_ERR_PP_NO_COMPOSITE,
    DIST_ERR_PP_NO_LEVEL_BETWEEN,
    DIST_ERR_SPARSE_DATA,
    DIST_ERR_UNKNOWN,
    FIXED_POINT_CONVERGENCE_MA,
    KEY_FEW_LEVELS,
    KEY_HD3_NOT_READ,
    HD_METHOD_5POINT,
    HD_METHOD_AUTO,
    HD_METHOD_CHEBYSHEV,
    HD_METHOD_CHEBYSHEV_MODEL_PP,
    HD_METHOD_CHEBYSHEV_PP,
    HD_METHOD_DFT,
    HD_METHOD_DFT_PP,
    HD_METHODS,
    MIN_B1_MA,
    MIN_CHEBYSHEV_HARMONIC,
    MIN_CURVES_IN_SWING,
    MIN_SIGNAL_POWER_SHARE,
    MIN_SOLVED_B1_MA,
    MIN_SWEEP_SWING_V,
    MIN_SWING_V,
    MODEL_GM_DELTA_V,
    MODEL_RA_DELTA_V,
    N_PA_SAMPLES,
    Q_WINDOW_UA_V,
    Q_WINDOW_UG1_V,
    Q_WINDOW_UG2_V,
    RA_DC_NEAR_ZERO_KOHM,
    SLOPE_NEAR_ZERO,
    SRK_DIVERGENCE_THRESHOLD_PCT,
    UG1_MATCH_TOLERANCE_V,
)

# Load lines
from lm19.amplifier.loadlines import (
    pp_working_line_ia,
    working_line_polyline,
    CathodeFollowerLoadLine,
    follower_ac_load,
    LoadLine,
    PushPullLoadLine,
    ResistiveLoadLine,
    TransformerLoadLine,
)

# Distortion / intersections
from lm19.amplifier.chebyshev import compute_distortion_chebyshev
from lm19.amplifier.crossings import (
    find_intersections,
    find_intersections_model,
    find_stage_intersections,
)
from lm19.amplifier.dft import compute_distortion_dft
from lm19.amplifier.feedback import (
    compute_closed_loop_curves,
    compute_closed_loop_model,
    compute_nfb_effect,
)
from lm19.amplifier.figures import figures_not_to_trust
from lm19.amplifier.five_ordinates import compute_distortion, compute_distortion_model
from lm19.amplifier.imd import compute_imd, compute_imd_model
from lm19.amplifier.pair_composite import (
    build_pair_surfaces,
    composite_characteristic,
    fold_pp_composite,
    stage_composite,
)
from lm19.amplifier.pair_on_curves import compute_distortion_chebyshev_pp, pp_distortion
from lm19.amplifier.pair_on_model import (
    compute_distortion_chebyshev_pp_model,
    compute_distortion_dft_pp,
    pair_auto_drive_swing,
    pp_drive_swing_for_grid_swing,
    pp_joint_trajectory,
)
from lm19.amplifier.reasons import (
    diagnose_distortion,
    diagnose_pp_distortion,
    diagnosis_figures,
    reason_on_curves,
    window_b1_probe,
)
from lm19.amplifier.rest_point import _find_model_dc_q_point
from lm19.amplifier.stage_points import (
    COUPLED_POINT_KEYS,
    KEY_GRID_CATHODE,
    KEY_LOAD_CURRENT,
    KEY_SCREEN_CATHODE,
    grid_cathode_voltage,
    interp_intersection,
    signal_current,
)
from lm19.amplifier.swing import stage_auto_drive_swing
from lm19.amplifier.tube_curves import (
    screen_slice,
    ug2_filter_matches_any,
    ug2_filter_mixes_levels,
)

# Stage params + winding coupling (screen tap, cathode winding)
from lm19.amplifier.stage_params import (
    FOLLOWER_COUPLING,
    KEY_GM_ONE_SIDED,
    KEY_RA_UNRESOLVED,
    NO_COUPLING,
    SCREEN_RESISTOR_CIRCUITS,
    TRANSFORMER_CIRCUITS,
    CoupledStageModel,
    TriodeConnectedTube,
    StageCoupling,
    _compare_srk,
    _numerical_gm_ra,
    build_stage_load_line,
    follower_rest_voltage,
    compute_stage_params,
    model_gm_ra,
    settle_held_screen,
    SlopesAtPoint,
    slopes_at_zone_centre,
    stage_at_rest,
    stage_holding_drop,
    stage_latches,
    stage_rest_voltage,
    ul_screen_voltage,
    uncertainty_at_zone_centre,
    windings_need_model,
    wrap_model_for_stage,
)

# Sweeps + headroom + Pa/Pg2/Ig2
from lm19.amplifier.sweeps import (
    ANODES_OF_A_PAIR,
    SCREENS_OF_A_PAIR,
    TubeScreen,
    compute_headroom,
    headroom_of_a_pair,
    compute_pa_avg,
    compute_pg2,
    model_ua_ceiling,
    read_sweep_at,
    swing_over_the_card,
    sweep_amplitude,
    sweep_pp_amplitude,
    sweep_pp_amplitude_model,
    sweep_ra,
    sweep_ra_pp,
    swept_loads,
)

from lm19.amplifier.follower_sweep import sweep_follower_load
from lm19.amplifier.reasons import reason_of_the_stage

# Printed forms of a cathode feedback winding
from lm19.amplifier.winding_forms import (
    CATHODE_FORM_ANODE_TURNS,
    CATHODE_FORM_IMPEDANCE,
    CATHODE_FORM_ORDER,
    CATHODE_FORM_TOTAL_TURNS,
    CATHODE_FORMS,
    MAX_TOTAL_SHARE_PCT,
    CathodeWinding,
    cathode_winding_at_load,
    resolve_cathode_winding,
)

# Data Source Selection (re-exported from analysis.py)
from lm19.analysis import (
    get_available_series,
    select_analysis_points,
)


__all__ = [
    # Distortion error codes
    "DIST_ERR_ANODE_BEYOND_SCAN",
    "DIST_ERR_BIAS_AT_EDGE",
    "DIST_ERR_BIAS_OUTSIDE",
    "DIST_ERR_CODES",
    "DIST_ERR_FEW_INTERSECTIONS",
    "DIST_ERR_MANUAL_SWING_SMALL",
    "DIST_ERR_NO_SIGNAL",
    "DIST_ERR_PP_NO_COMPOSITE",
    "DIST_ERR_PP_NO_LEVEL_BETWEEN",
    "DIST_ERR_SPARSE_DATA",
    "DIST_ERR_UNKNOWN",
    # Load lines
    "CathodeFollowerLoadLine",
    "follower_ac_load",
    "LoadLine",
    "PushPullLoadLine",
    "ResistiveLoadLine",
    "TransformerLoadLine",
    # Distortion
    "COUPLED_POINT_KEYS",
    "KEY_FEW_LEVELS",
    "KEY_GRID_CATHODE",
    "KEY_HD3_NOT_READ",
    "KEY_LOAD_CURRENT",
    "KEY_SCREEN_CATHODE",
    "grid_cathode_voltage",
    "signal_current",
    "build_pair_surfaces",
    "composite_characteristic",
    "stage_composite",
    "pair_auto_drive_swing",
    "stage_auto_drive_swing",
    "pp_drive_swing_for_grid_swing",
    "windings_need_model",
    "compute_distortion",
    "compute_distortion_model",
    "compute_distortion_chebyshev",
    "compute_distortion_chebyshev_pp",
    "compute_distortion_chebyshev_pp_model",
    "compute_distortion_dft",
    "compute_distortion_dft_pp",
    "compute_closed_loop_curves",
    "compute_closed_loop_model",
    "compute_imd",
    "compute_imd_model",
    "diagnose_distortion",
    "diagnosis_figures",
    "figures_not_to_trust",
    "reason_of_the_stage",
    "reason_on_curves",
    "screen_slice",
    "ug2_filter_mixes_levels",
    "window_b1_probe",
    "diagnose_pp_distortion",
    "find_intersections",
    "find_intersections_model",
    "find_stage_intersections",
    "fold_pp_composite",
    "interp_intersection",
    "pp_distortion",
    "pp_joint_trajectory",
    # Stage params + winding coupling
    "NO_COUPLING",
    "FOLLOWER_COUPLING",
    "follower_rest_voltage",
    "KEY_GM_ONE_SIDED",
    "KEY_RA_UNRESOLVED",
    "SCREEN_RESISTOR_CIRCUITS",
    "TRANSFORMER_CIRCUITS",
    "CoupledStageModel",
    "TriodeConnectedTube",
    "StageCoupling",
    "build_stage_load_line",
    "compute_nfb_effect",
    "compute_stage_params",
    "stage_latches",
    "model_gm_ra",
    "settle_held_screen",
    "SlopesAtPoint",
    "slopes_at_zone_centre",
    "uncertainty_at_zone_centre",
    "stage_at_rest",
    "stage_holding_drop",
    "stage_rest_voltage",
    "ul_screen_voltage",
    "wrap_model_for_stage",
    # Sweeps + helpers
    "compute_headroom",
    "headroom_of_a_pair",
    "compute_pa_avg",
    "compute_pg2",
    "TubeScreen",
    "ANODES_OF_A_PAIR",
    "SCREENS_OF_A_PAIR",
    "model_ua_ceiling",
    "read_sweep_at",
    "swing_over_the_card",
    "sweep_amplitude",
    "sweep_follower_load",
    "sweep_pp_amplitude",
    "sweep_pp_amplitude_model",
    "sweep_ra",
    "swept_loads",
    # Printed forms of a cathode feedback winding
    "CATHODE_FORM_ANODE_TURNS",
    "CATHODE_FORM_IMPEDANCE",
    "CATHODE_FORM_ORDER",
    "CATHODE_FORM_TOTAL_TURNS",
    "CATHODE_FORMS",
    "MAX_TOTAL_SHARE_PCT",
    "CathodeWinding",
    "resolve_cathode_winding",
    "cathode_winding_at_load",
    # Data source selection (re-export)
    "get_available_series",
    "select_analysis_points",
]
