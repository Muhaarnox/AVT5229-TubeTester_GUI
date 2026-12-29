"""The analysis of an amplifier stage: ``AmplifierEngine`` keeps the measured
curves and the tube models, puts a stage together for each source it is asked
with (:class:`lm19.amp_stage.Stage`) and runs the parts of the analysis on it.

  - ``amp_result``    - what is asked, what is answered, the codes of both;
  - ``amp_stage``     - a stage as one source computes it;
  - ``amp_figures``   - its distortion by the method asked for;
  - ``amp_summaries`` - what is shown beside it;
  - ``amp_line``      - the working line of the plots.

The names other modules take of these are offered here as well (``__all__``).
Pure computation, no Qt dependencies.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from functools import partial
from typing import (
    TYPE_CHECKING, Callable, Dict, List, Mapping, Optional, Sequence, Tuple,
)

import numpy as np

from lm19.amp_figures import (
    DEFAULT_HALF_SWING_V,
    GRID_DRIVEN_POSITIVE_V,
    Figures,
    fallback_to_5point,
    figures_of,
    highest_grid,
    method_of,
    pair_by_its_method,
    pair_method_runs_on_model,
    resolve_hd_method,
    warnings_of,
)
from lm19.amp_line import (
    STAGE_TRAJECTORY_POINTS,
    refused_view,
    working_line_view,
)
from lm19.amp_pair import (
    PairRefusal,
    ScreenFeed,
    points_of_tube_b,
    screen_feed,
    screens_apart,
)
from lm19.amp_result import (
    ANALYSIS_ERRORS,
    ENGINE_ERR_PP_NO_TUBE_B,
    ENGINE_ERR_PP_SCREENS_APART,
    ENGINE_WARNING_CODES,
    PP_LINE_CURVES,
    PP_LINE_DISPLAY,
    PP_LINE_MODEL,
    PP_LINE_SOURCES,
    VIEW_ERR_NEEDS_UG2,
    VIEW_ERR_NO_DATA,
    VIEW_NOTE_FIXED_UG2,
    WARN_COUPLING_NEEDS_MODEL,
    WARN_COUPLING_NOT_APPLICABLE,
    WARN_DFT_NEWTON_NOT_CONVERGED,
    WARN_DFT_NO_MODEL,
    WARN_DFT_PAIR_OF_TWO,
    WARN_FEW_LEVELS,
    WARN_FIGURES_NOT_TO_TRUST,
    WARN_GM_ONE_SIDED,
    WARN_GRID_DRIVEN_POSITIVE,
    WARN_MODEL_BELOW_THE_CURVES,
    WARN_HD3_NOT_READ,
    WARN_HD_FALLBACK_5POINT,
    WARN_MODEL_FALLBACK,
    WARN_PA_AVG_NOT_CONVERGED,
    WARN_PP_ANODE_BEYOND_SCAN,
    WARN_PP_ANODE_BEYOND_SCAN_OF_TWO,
    WARN_PP_METHOD_ON_CURVES,
    WARN_PP_ON_CURVES_OF_TWO,
    WARN_PP_TAIL_EXTRAPOLATED,
    WARN_PP_TWO_TYPES,
    WARN_RA_UNRESOLVED,
    WARN_REST_BEYOND_SCAN,
    WARN_REST_BEYOND_SCAN_OF_TWO,
    WARN_SCREEN_CURRENT_OFF,
    WARN_SCREEN_CURRENT_UNKNOWN,
    WARN_SCREEN_OUTSIDE_MEASURED,
    WARN_SCREEN_POWER_UNKNOWN,
    WARN_SCREEN_RESISTOR_NEEDS_MODEL,
    WARN_SCREEN_RESISTOR_NOT_APPLICABLE,
    WARN_STAGE_LATCHES,
    WARN_SWEEP_FEW_LEVELS,
    WARN_SWEEP_POINTS_LEFT_OUT,
    WARN_SWEEP_SWING_HELD,
    WARN_UG2_FILTER_EMPTY,
    WARN_UG2_FILTER_OTHER_LEVEL,
    WARN_UL_TAP_IGNORED_BY_METHOD,
    WARN_ZOUT_NEGATIVE,
    WINDINGS_DROPPED_WARNINGS,
    AmpParams,
    AnalysisResult,
    LoadSweep,
    SourceResult,
    WorkingLineView,
    numbers_lack_screen_resistor,
    numbers_lack_windings,
)
from lm19.amp_stage import Stage, load_line_of, model_behind
from lm19.amp_summaries import (
    attach_anode,
    attach_feedback,
    attach_screen_feed,
    attach_screens,
    attach_windings,
    coupling_warnings,
    follower_summary,
    headroom_of,
    latch_warnings,
    parameter_warnings,
    parameters_of,
    screen_current_warnings,
    screen_level_warnings,
    screens_of_a_pair,
    two_tones,
    within_its_card,
)
from lm19.amplifier.constants import (
    BIASES_TRIED,
    CIRCUIT_CF,
    CIRCUIT_PP,
    CIRCUIT_SE,
    CIRCUIT_SE_XFMR,
    DIST_ERR_FEW_INTERSECTIONS,
    DIST_ERR_NO_REST_POINT,
    DIST_ERR_STAGE_NEEDS_MODEL,
    HD_METHOD_5POINT,
    IMD_NA_PAIR,
    KEY_HD3_NOT_READ,
    KEY_SWING_REACH,
    SWEEP_FEW_LEVELS,
    SWEEP_SWING_HELD,
    SWING_HOLD_TOLERANCE_V,
)
from lm19.amplifier.figures import StageFigures, figures_not_to_trust
from lm19.amplifier.loadlines import LoadLine, TransformerLoadLine
from lm19.amplifier.pair_composite import PairSurfaces, build_pair_surfaces
from lm19.amplifier.reasons import diagnosis_figures, reason_of_the_stage
from lm19.amplifier.rest_point import rest_on_curves
from lm19.amplifier.stage_params import (
    FOLLOWER_COUPLING,
    NO_COUPLING,
    TRANSFORMER_CIRCUITS,
    StageCoupling,
    TriodeConnectedTube,
    windings_need_model,
)
from lm19.amplifier.sweeps import (
    headroom_of_a_pair,
    sweep_amplitude,
    sweep_pp_amplitude,
    sweep_pp_amplitude_model,
    sweep_ra,
    swept_loads,
)
from lm19.amplifier.tube_curves import anode_curves_bend, load_per_anode
from lm19.analysis import (
    MeasuredSrk,
    grid_levels,
    select_analysis_points,
    snap_grid_levels,
)
from lm19.constants import (
    DEFAULT_UG2_V,
    OHM_PER_KOHM,
    SOURCE_MEASUREMENTS,
    TOPOLOGY_TRIODE,
    UG2_ZONE_TOLERANCE,
)
from lm19.plotting.grids import (
    RUN_SECTION_KEY,
    GridSteps,
    has_screen,
    is_screen_voltage,
    reads_a_screen,
)
from lm19.tube_params import tube_of_reference_model

if TYPE_CHECKING:
    from lm19.tube_model_base import TubeModelProtocol

__all__ = [
    "ANALYSIS_ERRORS",
    "DEFAULT_HALF_SWING_V",
    "ENGINE_ERR_PP_NO_TUBE_B",
    "ENGINE_ERR_PP_SCREENS_APART",
    "ENGINE_WARNING_CODES",
    "HD_METHOD_5POINT",
    "PP_LINE_CURVES",
    "PP_LINE_DISPLAY",
    "PP_LINE_MODEL",
    "PP_LINE_SOURCES",
    "SETTLED_SWEEP_STEPS",
    "SOURCE_MEASUREMENTS",
    "STAGE_TRAJECTORY_POINTS",
    "VIEW_ERR_NEEDS_UG2",
    "VIEW_ERR_NO_DATA",
    "VIEW_NOTE_FIXED_UG2",
    "WARN_COUPLING_NEEDS_MODEL",
    "WARN_COUPLING_NOT_APPLICABLE",
    "WARN_DFT_NEWTON_NOT_CONVERGED",
    "WARN_DFT_NO_MODEL",
    "WARN_DFT_PAIR_OF_TWO",
    "WARN_FEW_LEVELS",
    "WARN_FIGURES_NOT_TO_TRUST",
    "WARN_GM_ONE_SIDED",
    "WARN_GRID_DRIVEN_POSITIVE",
    "WARN_MODEL_BELOW_THE_CURVES",
    "WARN_HD3_NOT_READ",
    "WARN_HD_FALLBACK_5POINT",
    "WARN_MODEL_FALLBACK",
    "WARN_PA_AVG_NOT_CONVERGED",
    "WARN_PP_ANODE_BEYOND_SCAN",
    "WARN_PP_ANODE_BEYOND_SCAN_OF_TWO",
    "WARN_PP_METHOD_ON_CURVES",
    "WARN_PP_ON_CURVES_OF_TWO",
    "WARN_PP_TAIL_EXTRAPOLATED",
    "WARN_PP_TWO_TYPES",
    "WARN_RA_UNRESOLVED",
    "WARN_REST_BEYOND_SCAN",
    "WARN_REST_BEYOND_SCAN_OF_TWO",
    "WARN_SCREEN_CURRENT_OFF",
    "WARN_SCREEN_CURRENT_UNKNOWN",
    "WARN_SCREEN_OUTSIDE_MEASURED",
    "WARN_SCREEN_POWER_UNKNOWN",
    "WARN_SCREEN_RESISTOR_NEEDS_MODEL",
    "WARN_SCREEN_RESISTOR_NOT_APPLICABLE",
    "WARN_STAGE_LATCHES",
    "WARN_SWEEP_FEW_LEVELS",
    "WARN_SWEEP_POINTS_LEFT_OUT",
    "WARN_SWEEP_SWING_HELD",
    "WARN_UG2_FILTER_EMPTY",
    "WARN_UG2_FILTER_OTHER_LEVEL",
    "WARN_UL_TAP_IGNORED_BY_METHOD",
    "WARN_ZOUT_NEGATIVE",
    "WINDINGS_DROPPED_WARNINGS",
    "AmpParams",
    "AmplifierEngine",
    "AnalysisResult",
    "LoadSweep",
    "SourceResult",
    "WorkingLineView",
    "bias_resistor_ohm",
    "fallback_to_5point",
    "model_source_label",
    "numbers_lack_screen_resistor",
    "numbers_lack_windings",
    "pair_method_runs_on_model",
    "resolve_hd_method",
]

log = logging.getLogger(__name__)

DEFAULT_RA_DC_KOHM = 0.05      # ra_dc for non-transformer circuits
# The circuits with the anode load of one tube to sweep: the load of a
# follower is its cathode resistor, that of a pair is shared by two.
_LOAD_SWEPT_CIRCUITS = frozenset({CIRCUIT_SE, CIRCUIT_SE_XFMR})
# Reasons a stage has figures at no load: its rest point does not move
# with the load, and curves that cannot carry the stage carry it at none.
_NO_LOAD_HAS_FIGURES = frozenset({DIST_ERR_STAGE_NEEDS_MODEL,
                                  DIST_ERR_NO_REST_POINT})
# What of a point says whose reading it is and what was read: two series
# that agree in all of it are the same measurement.
_CONTENT_KEYS = ("lamp_type", "lamp_id", RUN_SECTION_KEY,
                 "ua", "ug1", "ug2", "ia", "ig2")
# A cathode with no more than this, mA, sets no bias by a resistor: the tube is
# cut off, and by the last microamperes of its curve a power pentode wanted
# 672 kOhm.
_NO_CURRENT_MA = 0.1
# Swings the amplitude sweep of a stage SETTLED under its signal is
# computed at (a bypassed screen resistor): every one of them costs a
# search for the settled state, and the curve is smooth.
SETTLED_SWEEP_STEPS = 12


class _NeedsUg2(Exception):
    """A tube model with a screen, and no voltage to run it at
    (:meth:`AmplifierEngine.model_screen`): whoever asked for the analysis is to
    ask the user (``VIEW_ERR_NEEDS_UG2``), with ``suggested`` to begin with."""

    def __init__(self, suggested: float) -> None:
        super().__init__("Pentode model needs explicit Ug2")
        self.suggested = suggested


def model_source_label(key: str, reference_tube: str = "") -> str:
    """Name of a model source: its type, as a proper name (the name a fit
    carries says nothing of what it is) — and the tube of a reference model
    ("Koren KT88"), whose figures are not those of the tube measured."""
    name = key.capitalize()
    return f"{name} {reference_tube.replace('_', ' ')}" if reference_tube else name


def bias_resistor_ohm(ug1: float, ia_ma: float,
                      ig2_ma: Optional[float]) -> Optional[float]:
    """The cathode resistor that would set the bias ``ug1`` by itself: the
    cathode carries the current of the screen beside that of the anode
    (``None`` - nobody can tell it, and the figure is a bound). ``None`` - a
    tube cut off sets no bias by a resistor."""
    cathode_ma = ia_ma + (ig2_ma or 0.0)
    if cathode_ma <= _NO_CURRENT_MA:
        return None
    return abs(ug1) / cathode_ma * OHM_PER_KOHM


# ─── Parts of an analysis ────────────────────────────────────────────────

def _rests_on_its_curves(sr: SourceResult, stage: Stage) -> bool:
    """Whether a stage with a transformer read off its measured curves has a
    rest point on them (any other has one, or needs none): the signal line
    runs through it, and without one there is no line — "few crossings"
    would name the wrong cause. One read outside the scan of its curve is
    told of."""
    if stage.model is not None or not isinstance(stage.line, TransformerLoadLine):
        return True
    rest = rest_on_curves(stage.points, stage.line, stage.bias,
                          ug2_filter=stage.params.ug2_filter)
    if rest is None:
        log.warning(
            "source %r: no rest point of the transformer stage on "
            "the measured curves at Ug1 = %.2f V", stage.source, stage.bias)
        return False
    if rest.beyond_scan:
        log.warning(
            "source %r: rest point %.1f V read %.1f V outside the "
            "scan of its curve — along the slope the curve ends "
            "with", stage.source, rest.ua, rest.outside_v)
        sr.warnings.append({"code": WARN_REST_BEYOND_SCAN,
                            "ua": f"{rest.ua:.0f}",
                            "volts": f"{rest.outside_v:.0f}"})
    return True


def _add_what_goes_with_the_figures(sr: SourceResult, stage: Stage) -> None:
    """What the panel shows of a stage beside the figures of ``sr``, at the
    swing they were read at."""
    swing = (sr.dist or {}).get("half_swing") or stage.params.asked_half_swing
    sr.imd, sr.imd_error = two_tones(stage, sr.dist)
    sr.headroom = headroom_of(stage)
    sr.stage, sr.srk = parameters_of(stage)
    sr.warnings.extend(parameter_warnings(stage, sr.stage))
    attach_windings(sr, stage, swing)
    sr.follower = follower_summary(stage, swing)
    if sr.dist is not None:
        attach_screens(sr, stage, sr.dist)
        sr.warnings.extend(screen_current_warnings(stage, sr.dist))
    attach_screen_feed(sr, stage, swing)
    attach_anode(sr, stage)
    attach_feedback(sr, stage)


def _sweep_the_swing(sr: SourceResult, stage: Stage) -> None:
    """The amplitude sweeps beside the figures of ``sr``: of the stage and,
    where a screen settles under a signal that lasts, of the settled one.
    They take in the swing of the figures."""
    sweep = partial(
        sweep_amplitude, stage.points, stage.line, ug1_bias=stage.bias,
        ug2_filter=stage.params.ug2_filter, model=stage.model,
        model_ug2=stage.ug2, hd_method=method_of(stage),
        left_out=sr.amp_left_out,
        at_least=(sr.dist or {}).get("half_swing") or 0.0)
    _sweep_and_settle(sr, stage, sweep)


def _sweep_and_settle(
    sr: SourceResult, stage: Stage, sweep: Callable[..., List[Dict]],
) -> None:
    """The rows of ``sweep`` of a stage and, where its screen settles under a
    signal that lasts, those of the stage settled under each swing."""
    sr.sweep_amp = sweep(steps=stage.params.amp_steps)
    if stage.settles and sr.sweep_amp:
        sr.sweep_amp_settled = sweep(
            steps=SETTLED_SWEEP_STEPS, settle=stage.settled_model)


def _sweep_the_swing_of_a_pair(
    sr: SourceResult, stage: Stage, dist: Optional[StageFigures],
    on_model: bool,
) -> None:
    """The amplitude sweeps of a pair: by the method of the panel numbers, and by
    its model exactly when they are — the two are read side by side, and with
    windings (or a triode's anode swing) the measured composite does not describe
    the stage. Without a known headroom it goes to the swing of the
    panel, and is never taken from the composite instead."""
    params = stage.params
    if not on_model:
        sr.sweep_amp = sweep_pp_amplitude(
            stage.points, stage.line_for_curves, stage.bias,
            points_b=stage.points_b, ug2_filter=params.ug2_filter,
            steps=params.amp_steps, left_out=sr.amp_left_out,
            hd_method=sr.method_used, screens=screens_of_a_pair(stage))
        return
    # A pair is limited on the positive side only: the tube
    # driven to cut-off on the negative one is the partner of
    # the tube that carries the signal there. Stopping where
    # one tube cuts off would end the sweep of a class AB stage
    # short of the swing it works at. The swing the figures of the
    # panel are read at is among those swept, wherever it lies: a
    # model has no level to end at.
    sweep = partial(
        sweep_pp_amplitude_model, stage.model, stage.line, stage.bias,
        ug2=stage.ug2, hd_method=sr.method_used, left_out=sr.amp_left_out,
        screens=screens_of_a_pair(stage),
        max_swing=max(sr.headroom["swing_pos"] if sr.headroom else 0.0,
                      (dist or {}).get("half_swing") or 0.0))
    _sweep_and_settle(sr, stage, sweep)


def _left_out_warnings(left_out: List[str]) -> List[Dict]:
    """How many points the sweeps beside the figures left out, and
    why: figures not to be trusted, a swing the curves do not hold, or hold
    with next to no levels inside."""
    held, few = left_out.count(SWEEP_SWING_HELD), left_out.count(SWEEP_FEW_LEVELS)
    return [{"code": code, "n": n} for code, n in (
        (WARN_SWEEP_POINTS_LEFT_OUT, len(left_out) - held - few),
        (WARN_SWEEP_SWING_HELD, held), (WARN_SWEEP_FEW_LEVELS, few)) if n]


class AmplifierEngine:
    """Pure computation engine for amplifier analysis.

    No Qt dependencies. Receives data via set_data(), computes via analyze().
    """

    def __init__(self) -> None:
        self._all_points: List[Dict] = []
        self._series_labels: Dict[int, str] = {}
        self._series_tubes: Mapping[int, str] = {}
        self._srk: Mapping[int, Sequence[MeasuredSrk]] = {}
        self._is_triode: bool = True
        # the mode the current scan was started in; None — not recorded
        self._scan_mode: Optional[str] = None
        self._series_models: Dict[int, "TubeModelProtocol"] = {}
        # model series -> the series it was fitted to
        self._series_model_parents: Dict[int, int] = {}
        self._triode_by_series: Dict[Optional[int], bool] = {}
        self._load_by_series: Dict[int, float] = {}
        self._screen_by_series: Dict[Optional[int], Optional[ScreenFeed]] = {}
        self._surfaces_by_pair: Dict[Tuple, Optional[PairSurfaces]] = {}
        # (outlives the data: the same model is the same object to whoever
        # asks whether the stage is still the one it was computed on)
        self._triode_connected: Dict[int, TriodeConnectedTube] = {}

    # ── The data ──────────────────────────────────────────────────

    def set_data(
        self,
        points: List[Dict],
        series_labels: Optional[Dict[int, str]] = None,
        srk: Optional[Mapping[int, Sequence[MeasuredSrk]]] = None,
        is_triode: bool = True,
        series_models: Optional[Dict] = None,
        series_model_parents: Optional[Dict[int, int]] = None,
        scan_mode: Optional[str] = None,
        series_tubes: Optional[Mapping[int, str]] = None,
        series_grids: Optional[Mapping[int, GridSteps]] = None,
    ) -> None:
        """Update measurement data and fitted models.

        ``series_models`` — fitted models by the id of their own series
        (the points generated from the model); ``series_model_parents``
        — for each of them, the series it was fitted to. A model answers
        for that series and for no other: a second tube on the plot must
        not be analysed with the model of the first.

        ``srk`` — the S/R/K measured on the tube of each series, by its id,
        in the connection of its curves: the stage has those measured at its
        rest point beside its own (``Stage.measured_srk``).

        ``is_triode`` — the kind of tube to assume for a series that has
        no points to tell it by (see :meth:`_triode`).

        ``scan_mode`` — the mode the current scan was started in: its
        points carry no record of their own (a series shown from a
        stored measurement carries the mode in its points).

        ``series_tubes`` — the type of the tube of each series; "" or none
        where it is not known. ``series_grids`` — what the run of each set the
        grid to, of those whose record says it.

        The points are kept with their grid readings gathered into the
        levels they were measured at (:func:`snap_grid_levels`): the
        analysis — and the tools that take the points from here — must
        see one curve where one curve was measured.
        """
        self._all_points = snap_grid_levels(points)
        self._series_labels = series_labels or {}
        self._series_tubes = series_tubes or {}
        self._series_grids = series_grids or {}
        self._srk = srk or {}
        self._is_triode = is_triode
        self._scan_mode = scan_mode
        self._series_models = series_models or {}
        self._series_model_parents = series_model_parents or {}
        self._triode_by_series = {}
        self._load_by_series = {}
        self._screen_by_series = {}
        self._surfaces_by_pair = {}

    @property
    def has_data(self) -> bool:
        return len(self._all_points) > 0

    def available_models(self) -> Dict[str, str]:
        """Return {source_key: display_label} for fitted models."""
        result = {}
        for sid, model in self._series_models.items():
            key = model.model_type if hasattr(model, "model_type") else f"model_{sid}"
            result[key] = model_source_label(key, tube_of_reference_model(model) or "")
        return result

    def models_for_series(self, series_id: Optional[int]) -> Dict[str, str]:
        """{source_key: display_label} of the models that belong to the
        series ``series_id`` — the sources its analysis can be asked
        with. A model of another series is not among them."""
        probe = AmpParams(series_id=series_id)
        own = {key: self._lookup_model(key, probe) for key in self.available_models()}
        return {key: model_source_label(key, tube_of_reference_model(model) or "")
                for key, model in own.items() if model is not None}

    def reference_tubes(self, params: AmpParams) -> Dict[str, str]:
        """``AnalysisResult.reference_tubes`` of the stage of ``params``."""
        models = {source: self._lookup_model(source, params)
                  for source in params.sources or []}
        tubes = {source: tube_of_reference_model(model)
                 for source, model in models.items() if model is not None}
        return {source: tube for source, tube in tubes.items() if tube}

    def series_contents(self) -> Dict[int, int]:
        """Each series told by what it holds — whose readings, and what was
        read. The number a series stands under tells nothing of the tube
        behind it: the first measurement shown from Compare is always the
        first, whichever it is."""
        rows: Dict[int, List[tuple]] = {}
        for p in self._all_points:
            rows.setdefault(p.get("series_id", 0), []).append(
                tuple(p.get(key) for key in _CONTENT_KEYS))
        return {sid: hash(tuple(held)) for sid, held in rows.items()}

    def computed_on(self, params: AmpParams) -> tuple:
        """What the stage of ``params`` is computed on, told by what it
        holds: the readings of its tube — of both tubes of a pair made of
        two — and the models its ticked sources stand for. Two stages are
        one and the same when their parameters and this agree."""
        contents = self.series_contents()
        sids = [params.series_id or 0]
        if params.two_tubes:
            sids.append(params.pp_tube_b_sid)
        # (a series that is not there is analysed on whatever is)
        everything = frozenset(contents.items())
        return (tuple(contents.get(sid, everything) for sid in sids),
                tuple((source, self._lookup_model(source, params))
                      for source in params.sources or ()))

    def model_for_source(
        self, source_name: str, params: AmpParams,
    ) -> Optional["TubeModelProtocol"]:
        """Model the source ``source_name`` analyses the series of
        ``params`` with — for the tools around the engine (verification,
        export), so that they take the model the analysis took."""
        return self._lookup_model(source_name, params)

    def _triode(self, params: AmpParams) -> bool:
        """The analysed tube has no screen. Read off its own points:
        the series says what was measured, while the lamp picked in the
        scan setup describes the NEXT run and may be another tube. The
        flag given with the data holds only for a series without
        points."""
        key = params.series_id
        known = self._triode_by_series.get(key)
        if known is None:
            points = self._points_of(params)
            known = (self._is_triode if not points
                     else not has_screen(points, self._recorded_mode(params)))
            self._triode_by_series[key] = known
        return known

    def _recorded_mode(self, params: AmpParams) -> Optional[str]:
        """The mode the run of the analysed series recorded, where the
        engine keeps it: the current scan's is kept beside its points,
        which carry none; a stored series carries its own in its points
        (``None`` here)."""
        return self._scan_mode if not params.series_id else None

    def has_screen(self, params: AmpParams) -> bool:
        """The tube analysed has a screen grid."""
        return not self._triode(params)

    def screen_is_tied(self, params: AmpParams) -> bool:
        """... and it was measured with that on its anode: another tube, as far
        as a stage goes, and no tap or resistor has a screen to act on. (A tap
        of 43 % changed nothing in the figures, and nothing was said of it.)"""
        points = self._points_of(params)
        return bool(points) and self.has_screen(params) and anode_curves_bend(points, self._recorded_mode(params))

    def has_its_own_screen(self, params: AmpParams) -> bool:
        """The settings of a screen (tap, series resistor, screen ranges) act on
        the tube analysed."""
        return self.has_screen(params) and not self.screen_is_tied(params)

    def _pair_source(self, params: AmpParams) -> str:
        """Source a pair is analysed with. A pair has one set of
        numbers, not one per source: it is computed on a model when the
        user ticked one that belongs to the analysed series (the first
        of them), on the measured curves otherwise."""
        for source in params.sources or []:
            if (source != SOURCE_MEASUREMENTS
                    and self._lookup_model(source, params) is not None):
                return source
        return SOURCE_MEASUREMENTS

    def _pair_read_from(self, params: AmpParams) -> str:
        """Source the tubes of a pair are taken from — for its figures, for
        its line on the plot, for the tools: that of the pair; of two
        different tubes the measured curves whatever is ticked, a model
        describes one of them."""
        return (SOURCE_MEASUREMENTS if params.two_tubes
                else self._pair_source(params))

    def ticked_model(
        self, params: AmpParams,
    ) -> Optional["TubeModelProtocol"]:
        """Model that whatever gives ONE answer for the stage of
        ``params`` computes it with — the pair, and the tools around
        the engine (optimizer, bias search, load search): the first
        ticked model that belongs to the analysed series, else the
        model whose own points are analysed; ``None`` — the measured
        curves. A scan has no model of its own: its fits live in series
        of their own, and asking by the series alone finds none."""
        return self._lookup_model(self._pair_source(params), params)

    # ── The analysis ──────────────────────────────────────────────

    def analyze(self, params: AmpParams) -> AnalysisResult:
        """Run complete analysis. Pure computation, no UI."""
        points = self._points_of(params)
        if not points:
            return AnalysisResult(error=VIEW_ERR_NO_DATA, circuit=params.circuit, params=params)
        try:
            result = (self._analyze_pair(params, points) if params.circuit == CIRCUIT_PP
                      else self._analyze_one_tube(params, points))
        except _NeedsUg2 as e:
            # Never a silent fallback: the UI asks the user to confirm a value.
            return AnalysisResult(
                error=VIEW_ERR_NEEDS_UG2,
                circuit=params.circuit,
                params=params,
                suggested_ug2=e.suggested,
            )
        result.reference_tubes = self.reference_tubes(params)
        return result

    def compute_working_line(self, params: AmpParams) -> WorkingLineView:
        """Working-line bundle for the live tick: line + Q +
        intersections + HD by the selected method — by the SAME parts as full
        analyze() (single routing), but without
        sweeps/stage/headroom/Pa_avg. Opens no dialogs: needs_ug2 /
        no_data are returned as codes in ``view.error``."""
        points = self._points_of(params)
        if not points:
            return WorkingLineView(circuit=params.circuit, error=VIEW_ERR_NO_DATA)
        line = self._make_load_line(params)
        refusal = self.pair_refusal(params)
        if refusal is not None:
            return refused_view(params, line, refusal)
        try:
            stage = self._stage(self._line_source(params), params, points, line)
        except _NeedsUg2:
            return WorkingLineView(
                circuit=params.circuit, error=VIEW_ERR_NEEDS_UG2, load_line=line)
        return working_line_view(
            stage, figures_of(stage, params.asked_half_swing, []))

    # ── A stage of one tube: SE, SE transformer, cathode follower ──

    def _analyze_one_tube(
        self, params: AmpParams, points: List[Dict],
    ) -> AnalysisResult:
        """Analysis for SE, SE Transformer, and Cathode Follower."""
        line = self._make_load_line(params)
        result = AnalysisResult(
            load_line=line,
            circuit=params.circuit,
            params=params,
            tools_source=self._pair_source(params),
        )
        # the line on the plot belongs to the source that can carry the
        # stage, the first of the ticked otherwise
        line_source = self._line_source(params)
        drawn: Optional[Tuple[Stage, Figures]] = None
        for source in params.sources:
            stage = self._stage(source, params, points, line)
            sr = self._analyze_source(stage)
            result.per_source[source] = sr
            if drawn is None and source == line_source:
                drawn = stage, Figures(sr.dist, sr.dist_error, sr.method_used)
        if drawn is not None:
            result.working_line = working_line_view(*drawn)
        return result

    def _analyze_source(self, stage: Stage) -> SourceResult:
        """Compute all metrics for one data source."""
        sr, was_read = self._source_figures(stage)
        sr.warnings.extend(screen_level_warnings(stage))
        if was_read:
            _add_what_goes_with_the_figures(sr, stage)
            _sweep_the_swing(sr, stage)
        # (a stage without figures at the load of the panel may have them at
        # others, at a swing set)
        self._load_plot(sr, stage)
        sr.warnings.extend(_left_out_warnings(sr.amp_left_out + sr.ra_left_out))
        return sr

    def _source_figures(self, stage: Stage) -> Tuple[SourceResult, bool]:
        """The figures of one source at the load of the panel and,
        without them, the reason with the figures it names — what the
        panel says and what a load sweep of the stage stands on
        (:meth:`load_sweep`). ``False`` beside them: the analysis stopped
        before any method ran (no stage on these curves, no rest point,
        too few crossings)."""
        params, crossings = stage.params, stage.crossings
        sr = SourceResult(load_per_anode=stage.load_per_anode)
        sr.model_fallback = stage.lost_its_model
        if sr.model_fallback:
            sr.warnings.append({"code": WARN_MODEL_FALLBACK,
                                "source": stage.source})
        sr.warnings.extend(coupling_warnings(stage))

        if self._curves_lack_the_stage(params, stage.model):
            # no figures: those of the measured curves against the load
            # of the stage with its windings would be of no stage at all
            log.warning(
                "source %r has no tube model, and the windings / screen "
                "resistor of the stage act through one — not computed",
                stage.source)
            sr.dist_error = DIST_ERR_STAGE_NEEDS_MODEL
            return sr, False
        if not _rests_on_its_curves(sr, stage):
            sr.dist_error = DIST_ERR_NO_REST_POINT
            return sr, False

        was_read = len(crossings) >= 3
        if was_read:
            sr.dist, sr.dist_error, sr.method_used = figures_of(
                stage, params.asked_half_swing, sr.warnings)
            # the span diagnose_distortion measured — the intersections of
            # the CURRENT Ug2 slice, not the whole plot
            sr.dist_error_params = diagnosis_figures(
                sr.dist_error, crossings, params.ug1_bias, params.asked_half_swing, measured=stage.points,
                run=self._series_grids.get(params.series_id or 0))
        else:
            # no figures — and the reason why; the measured curves end
            # where the scan did
            sr.dist_error = DIST_ERR_FEW_INTERSECTIONS
            sr.dist_error_params = diagnosis_figures(
                sr.dist_error, crossings, scanned=(
                    None if stage.model is not None
                    else stage.points_at_its_screen or stage.points))
        if stage.model is None:
            sr.dist_error, sr.dist_error_params = reason_of_the_stage(
                sr.dist_error, sr.dist_error_params, stage.points, stage.line,
                params.ug1_bias, params.asked_half_swing, params.ug2_filter)
        return sr, was_read

    # ── The load of one tube swept ────────────────────────────────

    @staticmethod
    def _held_swing(sr: SourceResult, params: AmpParams) -> Optional[float]:
        """The swing a load sweep of the stage of ``sr`` holds at every
        load — one rule for the load plot of the panel and for the tools'
        sweep (:meth:`load_sweep`): the one set, else on auto the one the
        figures of the stage were taken at. ``None`` — no load has figures
        (no rest point, curves that cannot carry the stage), or on auto
        the stage has none at its own load to take a swing from."""
        if sr.dist_error in _NO_LOAD_HAS_FIGURES:
            return None
        asked = params.asked_half_swing
        return asked if asked is not None else (sr.dist or {}).get("half_swing")

    def _load_plot(self, sr: SourceResult, stage: Stage) -> None:
        """The load plot of the panel into ``sr``: its loads
        (:meth:`load_plot_loads`) swept at the held swing
        (:meth:`_held_swing`) — none for a follower (no anode load of one
        tube) or without a swing to hold."""
        params, held = stage.params, self._held_swing(sr, stage.params)
        if params.circuit == CIRCUIT_CF or held is None:
            return
        ra_min, ra_max = self._load_plot_range(params)
        sr.sweep_ra = self._sweep_loads(
            stage, held, ra_min=ra_min, ra_max=ra_max, steps=params.ra_steps,
            left_out=sr.ra_left_out, include=(params.ra,))
        sr.ra_unread = (len(self.load_plot_loads(params))
                        - len(sr.sweep_ra) - len(sr.ra_left_out))

    @staticmethod
    def _load_plot_range(params: AmpParams) -> Tuple[float, float]:
        """The loads the load plot of the panel spans: its factors of the
        load of the panel within its absolute limits — stretched to that
        load where a limit stops short of it (a voltage stage above the
        upper one): the curve reaches the load the panel computes and the
        plot marks with its line."""
        ra = params.ra
        # (whichever of two keys of the config holds the lower end)
        low, high = sorted((ra * params.ra_min_factor, ra * params.ra_max_factor))
        lowest, highest = sorted((params.ra_min_abs, params.ra_max_abs))
        return min(max(lowest, low), ra), max(min(highest, high), ra)

    def load_plot_loads(self, params: AmpParams) -> List[float]:
        """The loads the load plot of the panel reads (:meth:`_load_plot`):
        evenly over its range, the load of the panel among them — a tool
        that sweeps them too does not fall behind the marks of the plot.
        None for a stage without the anode load of one tube."""
        if params.circuit not in _LOAD_SWEPT_CIRCUITS:
            return []
        ra_min, ra_max = self._load_plot_range(params)
        return swept_loads(ra_min, ra_max, params.ra_steps, (params.ra,))

    @staticmethod
    def _sweep_loads(
        stage: Stage, half_swing: float, *, ra_min: float, ra_max: float,
        steps: int, left_out: List[str], include: Sequence[float] = (),
    ) -> List[Dict]:
        """The loads of a stage swept at ``half_swing`` —
        one call for the load plot of the panel and for the tools
        (:meth:`load_sweep`): the same model, line, windings and method,
        over the loads each asks for."""
        params = stage.params
        on_transformer = params.circuit == CIRCUIT_SE_XFMR
        return sweep_ra(
            stage.points, params.ub, ra_min=ra_min, ra_max=ra_max, steps=steps,
            include=include, ug1_bias=stage.bias, half_swing=half_swing,
            ug2_filter=params.ug2_filter, model=stage.model,
            model_ug2=stage.ug2, transformer=on_transformer,
            ra_dc=params.ra_dc if on_transformer else DEFAULT_RA_DC_KOHM,
            hd_method=method_of(stage),
            # same windings as the model and the load line of the
            # stage: the swept loads are seen through them too
            coupling=stage.coupling,
            left_out=left_out,
            recorded_mode=stage.recorded_mode,
        )

    def load_sweep(
        self,
        params: AmpParams,
        *,
        ra_min: float,
        ra_max: float,
        steps: int,
        include: Sequence[float] = (),
    ) -> LoadSweep:
        """The load sweep of the stage of ``params`` for a tool that gives
        ONE answer ("Optimize Ra"): the load plot of the panel over the
        loads the tool asks for — on the source the tools compute with
        (:meth:`ticked_model`), by the method and at the swing the
        figures of the panel are computed with, through the same model,
        line and windings (:meth:`_sweep_loads`): a sweep of its own would
        pick the least THD of another stage. ``include`` —
        loads the swept loads must hold, wherever they lie.

        On auto, a stage with no figures at its own load has no swing to
        hold, and one the curves cannot carry or without a rest point has
        figures at no load: no rows, and the reason is the panel's.
        """
        if params.circuit not in _LOAD_SWEPT_CIRCUITS:
            raise ValueError(f"circuit {params.circuit!r} has no anode load "
                             "of one tube to sweep")
        out = LoadSweep()
        points = self._points_of(params)
        if not points:
            return out
        source = self._pair_source(params)
        try:
            stage = self._stage(source, params, points, self._make_load_line(params))
        except _NeedsUg2:
            log.warning("load sweep: source %r needs a screen voltage the "
                        "data do not hold — no load swept", source)
            out.needs_ug2 = True
            return out
        sr, _was_read = self._source_figures(stage)
        out.dist_error, out.dist_error_params = sr.dist_error, sr.dist_error_params
        held = self._held_swing(sr, params)
        if held is None:
            return out
        out.method = method_of(stage)
        out.rows = self._sweep_loads(
            stage, held, ra_min=ra_min, ra_max=ra_max, steps=steps,
            left_out=out.left_out, include=include)
        out.unread = (len(swept_loads(ra_min, ra_max, steps, include))
                      - len(out.rows) - len(out.left_out))
        return out

    # ── A push-pull pair ──────────────────────────────────────────

    def _analyze_pair(
        self, params: AmpParams, points: List[Dict],
    ) -> AnalysisResult:
        """Push-Pull analysis."""
        line = self._make_load_line(params)
        result = AnalysisResult(load_line=line, circuit=CIRCUIT_PP, params=params)
        refusal = self.pair_refusal(params)
        if refusal is not None:
            log.warning("pair of two tubes not computed: %s %s", refusal.code,
                        refusal.figures or "")
            result.error, result.error_params = refusal.code, refusal.figures
            # (the line on the plot goes with the figures)
            result.working_line = refused_view(params, line, refusal)
            return result

        taken = self._pair_read_from(params)
        stage = self._stage(taken, params, points, line)
        sr = SourceResult(load_per_anode=stage.load_per_anode)
        sr.warnings.extend(coupling_warnings(stage))
        sr.warnings.extend(self._two_tubes_warnings(params))
        figures = figures_of(stage, params.asked_half_swing, sr.warnings)
        dist, sr.method_used = figures.dist, figures.method
        result.pp_dist, result.pp_dist_error = dist, figures.error
        # The source said is the one the numbers come from: a method of the
        # measured curves reads them whatever is ticked.
        on_model = pair_method_runs_on_model(
            sr.method_used, stage.model, stage.points_b is None)
        result.pp_source = taken if on_model else SOURCE_MEASUREMENTS
        if result.pp_source != taken:
            sr.warnings.append({"code": WARN_PP_METHOD_ON_CURVES,
                                "method": sr.method_used, "source": taken})

        sr.headroom = headroom_of(stage)
        # (how its slopes were read is no warning of a pair: it shows neither
        # the gain nor the output impedance they would make an estimate of)
        sr.stage, sr.srk = parameters_of(stage)
        sr.warnings.extend(latch_warnings(stage, sr.stage))
        if dist is not None and not on_model:
            sr.headroom = headroom_of_a_pair(
                sr.headroom, dist[KEY_SWING_REACH], grid_levels(points)[-1])
        _sweep_the_swing_of_a_pair(sr, stage, dist, on_model)

        swing = (dist or {}).get("half_swing") or params.asked_half_swing
        attach_windings(sr, stage, swing)
        # said before the screen summary: the settled numbers of that
        # summary add the same warning only when the panel has none
        if dist is not None:
            sr.warnings.extend(warnings_of(dist))
        sr.warnings.extend(_left_out_warnings(sr.amp_left_out))
        if dist is not None:
            attach_screens(sr, stage, dist)
        if dist is not None and on_model:
            sr.warnings.extend(screen_current_warnings(stage, dist))
        # (numbers read off the measured composite know nothing of
        # the screen resistor: there is no settled twin of them)
        attach_screen_feed(sr, stage, swing, with_figures=on_model)
        sr.warnings.extend(screen_level_warnings(stage))
        # the two tones are not put through a pair: said, not left out
        sr.imd_error = IMD_NA_PAIR
        result.per_source[SOURCE_MEASUREMENTS] = sr
        result.working_line = working_line_view(stage, figures)
        return result

    def _two_tubes_warnings(self, params: AmpParams) -> List[Dict]:
        """What is to be said of a pair of two different tubes: a model ticked is
        that of one of them and has no part in it, and tubes of two types were
        most likely chosen by a slip."""
        out: List[Dict] = []
        if self._pair_source(params) != self._pair_read_from(params):
            out.append({"code": WARN_PP_ON_CURVES_OF_TWO})
        if params.two_tubes:
            types = [self._series_tubes.get(sid or 0, "")
                     for sid in (params.series_id, params.pp_tube_b_sid)]
            if all(types) and types[0] != types[1]:
                out.append({"code": WARN_PP_TWO_TYPES,
                            "tube_a": types[0], "tube_b": types[1]})
        return out

    def points_of_tube_b(self, params: AmpParams) -> Optional[List[Dict]]:
        """The points of the second tube of the stage of ``params``
        (:func:`lm19.amp_pair.points_of_tube_b`)."""
        return points_of_tube_b(self._all_points, params)

    def pair_refusal(self, params: AmpParams) -> Optional[PairRefusal]:
        """Why the two tubes of the stage of ``params`` make no pair —
        ONE answer for the analysis, the line on the plot and the tools
        that compute a pair: its second tube is missing, or the two were
        measured with their screens fed apart and share no curves at one
        supply. ``None`` — they make one, or the stage is no pair of two."""
        points_b = self.points_of_tube_b(params)
        if points_b is None:
            return None
        if not points_b:
            return PairRefusal(ENGINE_ERR_PP_NO_TUBE_B)
        points = self._points_of(params)
        of_b = AmpParams(series_id=params.pp_tube_b_sid)
        apart = screens_apart(
            screen_feed(points, params.ug2_filter, self._recorded_mode(params)),
            screen_feed(points_b, params.ug2_filter, self._recorded_mode(of_b)))
        if apart is None:
            return None
        return PairRefusal(ENGINE_ERR_PP_SCREENS_APART, {
            "screen_a": apart[0].text(), "screen_b": apart[1].text()})

    # ── Tools of one answer ───────────────────────────────────────

    def bias_of_least_distortion(self, params: AmpParams) -> Optional[Dict]:
        """The rest point the stage of ``params`` distorts least at: its
        figures, with the bias under "ug1". They are those the panel shows, by
        its source and its method, and all at one swing: at the widest of its
        own every bias near an end of the levels has next to no swing, no
        distortion - and no power. It is the swing set on the panel; unset, the
        half of the one shown there, for that one is held by the middle of the
        levels alone. No tube goes over a limit of its card, at rest or under
        the signal, and none has its grid over the cathode. The bias of the
        panel is among those weighed: a press does not leave one no other
        beats. ``None`` - there is no such bias."""
        points = self._points_of(params)
        levels = grid_levels(points)
        if len(levels) < 2:
            return None
        swing = params.asked_half_swing
        if swing is None:
            _stage, shown = self._stage_with_figures(params, points, None)
            swing = (shown["half_swing"] if shown else (levels[-1] - levels[0]) / 2.0) / 2.0
        best: Optional[Dict] = None
        for bias in (params.ug1_bias, *np.linspace(levels[0], levels[-1], BIASES_TRIED)):
            stage, dist = self._stage_with_figures(
                replace(params, ug1_bias=float(bias)), points, swing)
            if (dist is None or figures_not_to_trust(dist) or dist.get(KEY_HD3_NOT_READ)
                    or dist["half_swing"] < swing - SWING_HOLD_TOLERANCE_V
                    or highest_grid(dist) > GRID_DRIVEN_POSITIVE_V
                    or (best is not None and dist["thd"] >= best["thd"])):
                continue
            if within_its_card(stage, dist):
                best = {**dist, "ug1": float(bias)}
        return best

    def _stage_with_figures(
        self, params: AmpParams, points: List[Dict], swing: Optional[float],
    ) -> Tuple[Optional[Stage], Optional[StageFigures]]:
        """The stage a tool of ONE answer goes by, on the source the tools
        compute with (:meth:`ticked_model`), and its figures at ``swing``;
        ``None`` for the stage - a pair whose second tube is missing."""
        if self.points_of_tube_b(params) == []:
            return None, None
        stage = self._stage(self._pair_read_from(params), params, points,
                            self._make_load_line(params))
        if params.circuit == CIRCUIT_PP:
            return stage, pair_by_its_method(stage, swing, [])[0]
        if len(stage.crossings) < 3 or self._curves_lack_the_stage(params, stage.model):
            return stage, None
        return stage, figures_of(stage, swing, []).dist

    def self_bias_ohm(self, params: AmpParams) -> Optional[float]:
        """The cathode resistor that sets the bias of ``params`` by itself in a
        resistive stage of the tube analysed, at the supply and the anode load
        given (``bias_resistor_ohm``) - the one a schematic of that stage is
        written with, whatever stage stands on the panel. ``None`` - the tube
        has no rest point there."""
        points = self._points_of(params)
        if not points:
            return None
        resistive = replace(params, circuit=CIRCUIT_SE)
        try:
            stage, dist = self._stage_with_figures(
                resistive, points, resistive.asked_half_swing)
        except _NeedsUg2:
            return None
        if dist is None:
            return None
        screen = SourceResult()
        attach_screens(screen, stage, dist)
        return bias_resistor_ohm(dist["ug1_0"], dist["ia_0"], screen.ig2_rest_ma)

    # ── A stage put together ──────────────────────────────────────

    def _points_of(self, params: AmpParams) -> List[Dict]:
        """The points the stage of ``params`` is analysed on; none - there are
        no data."""
        return select_analysis_points(self._all_points, series_id=params.series_id)

    def _stage(
        self, source: str, params: AmpParams, points: List[Dict], line: LoadLine,
    ) -> Stage:
        """The stage of ``params`` on its ``line`` as ``source`` computes it."""
        model, ug2 = self._model_of_the_stage(source, params, points)
        points_b = self.points_of_tube_b(params)
        sid = params.series_id or 0
        return Stage(
            params=params, source=source, points=points, points_b=points_b,
            line=line, asked=self._requested_coupling(params),
            coupling=self._stage_coupling(params), model=model, ug2=ug2,
            is_triode=self._triode(params),
            screen_is_tied=self.screen_is_tied(params),
            load_per_anode=self._load_per_anode(params),
            recorded_mode=self._recorded_mode(params),
            measured_srk=self._srk.get(
                self._series_model_parents.get(sid, sid), ()),
            surfaces=partial(self._surfaces_of, params, points, points_b))

    def _model_of_the_stage(
        self, source_name: str, params: AmpParams, points: List[Dict],
    ) -> Tuple[Optional["TubeModelProtocol"], float]:
        """The model of a source as the stage of ``params`` sees it, and the
        voltage its screen runs at; ``None`` and 0 — the source is the
        measured curves."""
        # A fitted model of the source's type or, for the measurements,
        # the per-series fit (it overrides the measurement-points path).
        model = self._lookup_model(source_name, params)
        if model is None:
            if source_name != SOURCE_MEASUREMENTS:
                # The requested model source is gone (refit under a
                # different type / removed): the stage runs on the raw
                # measurements, and says so (``Stage.lost_its_model``).
                log.warning("Model source %r not found — falling back to "
                            "raw measurements", source_name)
            return None, 0.0
        screen = self.model_screen(params, points, model)
        if screen is None:
            # no voltage to run the screen of the model at: the UI asks
            # the user. Suggested value: lamp.ug2 from config (the
            # caller sets params.lamp_ug2_default), else the global
            # DEFAULT_UG2_V.
            suggested = params.lamp_ug2_default
            if suggested is None or not is_screen_voltage(suggested):
                suggested = DEFAULT_UG2_V
            raise _NeedsUg2(suggested=suggested)
        # Screen tap / cathode winding: the model as the stage sees
        # it. Same coupling and supply voltage as the load line.
        return self.stage_model(params, model, screen), screen

    def stage_model(
        self,
        params: AmpParams,
        model: Optional["TubeModelProtocol"],
        ug2_supply: float,
    ) -> Optional["TubeModelProtocol"]:
        """``model`` as the stage of ``params`` sees it — the one place
        the engine, and the tools around it, get a stage model from
        (:func:`lm19.amp_stage.model_behind`)."""
        return model_behind(params, self._stage_coupling(params), model, ug2_supply)

    def _make_load_line(self, params: AmpParams) -> LoadLine:
        """The line of the load of the stage (in the tube's own coordinates),
        behind the windings the analysis applies."""
        return load_line_of(params, self._stage_coupling(params))

    def _surfaces_of(
        self, params: AmpParams, points: List[Dict], points_b: Optional[List[Dict]],
    ) -> Optional[PairSurfaces]:
        """The measured surfaces of the two tubes of the pair of ``params``,
        put together once for the data: a search over the bias asks for them
        at every one it tries."""
        key = (params.series_id, None if points_b is None else params.pp_tube_b_sid,
               params.ug2_filter)
        if key not in self._surfaces_by_pair:
            self._surfaces_by_pair[key] = build_pair_surfaces(points, points_b, params.ug2_filter)
        return self._surfaces_by_pair[key]

    # ── Whose windings, whose model ───────────────────────────────

    def _requested_coupling(self, params: AmpParams) -> StageCoupling:
        """Windings and screen resistor the request asks for.

        A stage without a transformer has no winding to tap: the request
        is dropped here and reported by ``coupling_warnings``. A
        cathode follower brings its own coupling: its whole output is
        fed back to the grid. A triode has no screen to tap or to put a
        resistor in series with, nor has a pentode with its screen on the
        anode.
        """
        if params.circuit == CIRCUIT_CF:
            return FOLLOWER_COUPLING
        free = self.has_its_own_screen(params)
        resistor = (params.screen_resistor or 0.0) if free else 0.0
        screen = dict(screen_resistor=resistor,
                      screen_bypassed=bool(resistor and params.screen_bypass))
        if params.circuit not in TRANSFORMER_CIRCUITS:
            return StageCoupling(**screen) if resistor else NO_COUPLING
        return StageCoupling(
            screen_tap=(params.ul_tap or 0.0) if free else 0.0,
            cathode_winding=params.cathode_winding or 0.0,
            **screen,
        )

    def _stage_coupling(self, params: AmpParams) -> StageCoupling:
        """Windings the analysis actually applies. SINGLE source for the
        load line and for the model wrapper — they must be built from
        the same coupling.

        The windings act through a tube model of a matched pair: the
        measured curves were taken with every electrode on its own
        supply. Without a model they can be applied to the curves only
        where those stay valid — the screen not moving against the
        cathode (``_windings_fit_the_data``). Otherwise the request is
        dropped as a whole — a load line scaled for a cathode winding
        around curves that lack its feedback would be worse than no
        windings at all — and ``coupling_warnings`` says so.
        """
        requested = self._requested_coupling(params)
        if requested.is_identity:
            return NO_COUPLING
        if (self._windings_have_a_model(params)
                or self._windings_fit_the_data(params, requested)):
            return requested
        return NO_COUPLING

    def _windings_fit_the_data(
        self, params: AmpParams, requested: StageCoupling,
    ) -> bool:
        """The measured curves themselves can carry these windings: the
        screen does not move against the cathode (a triode, or a screen
        winding equal and opposite to the cathode winding) and the pair
        is matched. See ``windings_need_model``."""
        if windings_need_model(requested, is_triode=not self.has_its_own_screen(params)):
            return False
        return not params.two_tubes

    def _windings_have_a_model(self, params: AmpParams) -> bool:
        """There is a tube model to carry the windings.

        A pair has one set of figures: the model it is computed on. A
        single-ended stage has a column per ticked source: its windings
        are applied when at least one of them has a model — the model
        the tools around the engine (optimizer, bias and load search)
        take as well — and a source without one is then not computed
        (``_curves_lack_the_stage``). Dropping the windings for every
        source because one of them is the measured curves left the panel
        computing another stage than the optimizer.
        """
        if params.circuit == CIRCUIT_PP:
            if params.two_tubes:
                return False
            # the model the pair is computed on, not that of its points
            return self.ticked_model(params) is not None
        sources = params.sources or [SOURCE_MEASUREMENTS]
        return any(self._lookup_model(source, params) is not None
                   for source in sources)

    def _curves_lack_the_stage(
        self, params: AmpParams, model: Optional["TubeModelProtocol"],
    ) -> bool:
        """A source without a model in a stage whose windings (or screen
        resistor) act through one: the load line is that of the stage
        with its windings, and the measured curves read against it would
        be a stage that does not exist."""
        return model is None and windings_need_model(
            self._stage_coupling(params), is_triode=not self.has_its_own_screen(params))

    def _line_source(self, params: AmpParams) -> str:
        """Source the working line of the stage is drawn by — the one
        its first column of figures is computed with: the source of a
        pair; of a single-ended stage the first ticked one that can
        carry the stage."""
        if params.circuit == CIRCUIT_PP:
            return self._pair_read_from(params)
        sources = params.sources or [SOURCE_MEASUREMENTS]
        for source in sources:
            if not self._curves_lack_the_stage(
                    params, self._lookup_model(source, params)):
                return source
        return sources[0]

    def _load_per_anode(self, params: AmpParams) -> float:
        """What the load carries for a milliampere of the anode of the
        analysed tube (:func:`load_per_anode`) - of a model series, the
        tube it was fitted to."""
        sid = 0 if params.series_id is None else params.series_id
        sid = self._series_model_parents.get(sid, sid)
        if sid not in self._load_by_series:
            self._load_by_series[sid] = load_per_anode(
                [p for p in self._all_points if p.get("series_id", 0) == sid])
        return self._load_by_series[sid]

    def _lookup_model(
        self, source_name: str, params: AmpParams,
    ) -> Optional["TubeModelProtocol"]:
        """The model a source is analysed with (:meth:`_fitted_model`): it
        gives the current of the anode, and where the load carries the
        screen's as well, that current too. The same model is handed out as
        the same object: what is computed on it is told by it."""
        model = self._fitted_model(source_name, params)
        per_anode = self._load_per_anode(params)
        if model is None or per_anode == 1.0:
            return model
        kept = self._triode_connected.get(id(model))
        if kept is None or kept.load_per_anode != per_anode:
            kept = TriodeConnectedTube(model, per_anode)
            self._triode_connected[id(model)] = kept
        return kept

    def _fitted_model(
        self, source_name: str, params: AmpParams,
    ) -> Optional["TubeModelProtocol"]:
        """Model a source is analysed with (:meth:`_series_of_the_model`);
        ``None`` — the source runs on the raw points."""
        sid = self._series_of_the_model(source_name, params)
        return None if sid is None else self._series_models[sid]

    def series_crossed(self, params: AmpParams) -> Tuple[int, ...]:
        """The series whose curves the working line of a stage meets: that of
        the model the line is computed on, and the measured one after it."""
        measured = 0 if params.series_id is None else params.series_id
        model = self._series_of_the_model(self._line_source(params), params)
        if model is None or model == measured:
            return (measured,)
        return model, measured

    def series_of_the_tube(self, params: AmpParams) -> Tuple[int, ...]:
        """The series of the tube a stage is of: the measured one and the models
        fitted to it."""
        sid = 0 if params.series_id is None else params.series_id
        measured = self._series_model_parents.get(sid, sid)
        return (measured, *(model for model, parent in self._series_model_parents.items()
                            if parent == measured))

    def _series_of_the_model(self, source_name: str, params: AmpParams) -> Optional[int]:
        """The series of the model a source is analysed with; ``None`` — the
        source runs on the raw points.

        The measurements: the model whose own points are being analysed
        (a model series), nothing for a measured series. A model type:
        the model of that type that BELONGS to the analysed series — the
        series itself when it is a model series of that type, else the
        latest fit of that type made to it (or to the series it was
        itself fitted to: its siblings). A model of the same type fitted
        to another series is another tube.
        """
        sid = 0 if params.series_id is None else params.series_id
        own = self._series_models.get(sid)
        if source_name == SOURCE_MEASUREMENTS:
            return sid if own is not None and params.series_id is not None else None
        if own is not None and getattr(own, "model_type", "") == source_name:
            return sid
        family = self._series_model_parents.get(sid, sid)
        found = None
        for model_sid, candidate in self._series_models.items():
            if (self._series_model_parents.get(model_sid) == family
                    and getattr(candidate, "model_type", "") == source_name):
                found = model_sid
        return found

    def screen_of_the_stage(
        self, params: AmpParams, asked: Optional[float],
    ) -> Optional[float]:
        """The screen voltage the stage of ``params`` is computed at, asked for
        at ``asked`` — the level chosen for the plots, whose list holds those
        of every series on them, or the voltage the user gave.

        A series is computed on its own curves, so at a level of its own: the
        one asked for or, where it has none there, the nearest. ``None`` —
        its screen stood at no voltage: it went along with the anode, or the
        tube has none. Points that read no screen are taken at the voltage
        asked where a model with a screen is computed on them; there nothing
        else tells one."""
        key = params.series_id
        points = select_analysis_points(self._all_points, series_id=key)
        if asked is None or not points:
            return asked
        if key not in self._screen_by_series:
            self._screen_by_series[key] = screen_feed(
                points, None, self._recorded_mode(params))
        feed = self._screen_by_series[key]
        if feed is None:
            model = self.ticked_model(params)
            return (None if model is None or model.topology == TOPOLOGY_TRIODE
                    else asked)
        if not feed.levels:
            return None
        nearest = min(feed.levels, key=lambda level: abs(level - asked))
        return asked if abs(nearest - asked) <= UG2_ZONE_TOLERANCE else nearest

    @staticmethod
    def model_screen(
        params: AmpParams,
        points: List[Dict],
        model: "TubeModelProtocol",
    ) -> Optional[float]:
        """The screen voltage ``model`` runs the stage of ``params`` at —
        ONE rule for the analysis and for every tool that runs the model
        of the stage (Auto Q, the optimizer): the level the stage is asked
        at; else none for a triode model; else the middle of the screen
        readings of ``points`` (readings of no screen left out: with them
        a series that read none had a screen at 0 V). ``None`` — a model
        with a screen and no voltage to run it at (the series reads none,
        none was given, or the one given is no screen voltage): the
        analysis asks for one, a tool refuses. A pentode model run at 0 V
        is a tube cut off, and its figures describe no stage."""
        if params.ug2_filter is not None:
            screen = params.ug2_filter
        elif model.topology == TOPOLOGY_TRIODE:
            return 0.0
        else:
            readings = [p["ug2"] for p in points if reads_a_screen(p)]
            if not readings:
                return None
            screen = float(np.median(readings))
        if model.topology != TOPOLOGY_TRIODE and not is_screen_voltage(screen):
            return None
        return screen
