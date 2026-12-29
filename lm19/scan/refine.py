"""Adaptive scan refinement: where a coarse curve needs more points, and
the points in between.

``_analyse_curve_intervals`` marks the intervals of the Ua grid one curve
needs refined. ``_refine_curve_inline`` is called right after each coarse
Ua curve (while Ug1/Ug2 are still settled) and measures the bisected
points of those intervals without re-traversing the whole grid. The way
down a curve of the independent-screen sweep is split into sub-steps by
``_build_down_sweep_ua``.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Set, Tuple

from lm19.constants import EPS_COARSE, UA_ROUND
from lm19.scan.events import SCAN_EVENT_REFINE_COUNT, ScanProgress
from lm19.scan.exceptions import _SkipPoint
from lm19.scan.protection import _exceeds_ig2, _exceeds_pa, _exceeds_pg2
from lm19.scan.settings import (
    _DOWN_SWEEP_GAP_FACTOR,
    _GRID_INTERVAL_MARGIN,
    _IA_RANGE_MIN,
    ScanSettings,
)
from lm19.scan.transition import screen_behind

# ---------------------------------------------------------------------------
# Down-sweep step bisection
# ---------------------------------------------------------------------------

def _build_down_sweep_ua(
    grid_ua_desc: List[float], prev_ua: float, max_step: float,
) -> List[Tuple[float, bool]]:
    """Build down-sweep Ua values, bisecting steps that exceed *max_step*.

    *grid_ua_desc* — grid Ua values in descending order (reversed slice).
    *prev_ua* — Ua after the soft-landing settle (typically ua_values[start_idx]).
    Returns a list of ``(ua, is_grid)`` tuples in descending order.
    Intermediate (non-grid) points are marked ``is_grid=False`` — they are
    used for safe movement and Ig2 checks but should NOT be saved as data.
    """
    if max_step <= 0:
        return [(ua, True) for ua in grid_ua_desc]
    result: List[Tuple[float, bool]] = []
    for ua in grid_ua_desc:
        gap = prev_ua - ua
        if gap > max_step * _DOWN_SWEEP_GAP_FACTOR:
            n_parts = max(2, round(gap / max_step))
            sub = gap / n_parts
            for i in range(1, n_parts):
                result.append((round(prev_ua - i * sub, UA_ROUND), False))
        result.append((ua, True))
        prev_ua = ua
    return result


def _closest_grid_idx(value: float, grid: List[float]) -> int:
    """Return index of the closest value in a sorted grid."""
    best = 0
    best_d = abs(value - grid[0])
    for i in range(1, len(grid)):
        d = abs(value - grid[i])
        if d < best_d:
            best_d = d
            best = i
    return best


def _mark_grid_intervals(
    ua_lo: float, ua_hi: float, ua_values: List[float], out: Set[int],
) -> None:
    """Add all ua_values interval indices that overlap [ua_lo, ua_hi] to *out*."""
    for i in range(len(ua_values) - 1):
        if ua_values[i + 1] >= ua_lo - _GRID_INTERVAL_MARGIN and ua_values[i] <= ua_hi + _GRID_INTERVAL_MARGIN:
            out.add(i)


def _analyse_curve_intervals(
    curve: List[Dict],
    ua_values: List[float],
    onset: float,
    curv_thr: float,
    grad_thr: float,
    ig2_min: float,
    dia_thr: float,
    is_pentode_sweep: bool,
) -> Set[int]:
    """Analyse a single Ug1 curve and return interval indices needing refinement.

    Applies five criteria (C1–C5):
    C1 — onset (Ia crosses onset threshold),
    C2 — normalised curvature,
    C3 — gradient ratio,
    C4 — Ig2 non-monotonicity / kink (pentode independent sweep only),
    C5 — large absolute Ia jump.
    """
    curve.sort(key=lambda p: p["ua"])
    n = len(curve)
    if n < 2:
        return set()

    refine: Set[int] = set()
    ia = [p["ia"] for p in curve]
    ig2 = [p.get("ig2", 0.0) for p in curve]
    ua = [p["ua"] for p in curve]
    ia_range = max(max(ia) - min(ia), _IA_RANGE_MIN)

    for j in range(n):
        # ---- C1: Onset (0 → current) ----
        if j < n - 1:
            if ia[j] < onset and ia[j + 1] > onset:
                _mark_grid_intervals(ua[j], ua[j + 1], ua_values, refine)

        # ---- C5: Large absolute Ia jump ----
        if j < n - 1:
            if abs(ia[j + 1] - ia[j]) / ia_range > dia_thr:
                _mark_grid_intervals(ua[j], ua[j + 1], ua_values, refine)

        # Criteria requiring 3 consecutive points (j-1, j, j+1)
        if j == 0 or j == n - 1:
            continue

        # ---- C2: Normalised curvature ----
        d2 = abs(ia[j + 1] - 2.0 * ia[j] + ia[j - 1])
        if d2 / ia_range > curv_thr:
            _mark_grid_intervals(ua[j - 1], ua[j + 1], ua_values, refine)

        # ---- C3: Gradient ratio ----
        step_prev = ua[j] - ua[j - 1]
        step_next = ua[j + 1] - ua[j]
        if step_prev > 0 and step_next > 0:
            g_prev = abs((ia[j] - ia[j - 1]) / step_prev)
            g_next = abs((ia[j + 1] - ia[j]) / step_next)
            g_min = min(g_prev, g_next)
            g_max = max(g_prev, g_next)
            if g_min > EPS_COARSE and g_max / g_min > grad_thr:
                _mark_grid_intervals(ua[j - 1], ua[j + 1], ua_values, refine)

        # ---- C4: Ig2 non-monotonicity / kink (pentode only) ----
        if is_pentode_sweep:
            d_prev = ig2[j] - ig2[j - 1]
            d_next = ig2[j + 1] - ig2[j]
            if d_prev * d_next < 0 and abs(d_next - d_prev) > ig2_min:
                _mark_grid_intervals(ua[j - 1], ua[j + 1], ua_values, refine)

    # Clamp to valid range
    max_idx = len(ua_values) - 2
    return {i for i in refine if 0 <= i <= max_idx}


def _build_refine_ua(
    ua_values: List[float],
    refine_indices: Set[int],
    min_step: float,
    max_depth: int,
) -> List[float]:
    """Generate new Ua midpoints by recursively bisecting marked intervals.

    Each interval ``[ua_values[i], ua_values[i+1]]`` where *i* is in
    *refine_indices* is bisected up to *max_depth* times.  Bisection stops
    when the sub-interval would be narrower than *min_step* or when
    ``round()`` produces a duplicate.

    Returns a **sorted list** of new Ua values (excluding original grid).
    """
    if not refine_indices or max_depth < 1:
        return []

    original = set(ua_values)
    new_values: Set[float] = set()

    def _bisect(lo: float, hi: float, depth: int) -> None:
        if depth <= 0:
            return
        if (hi - lo) < min_step * 2:
            return  # sub-intervals would be < min_step
        mid = round((lo + hi) / 2)
        if mid <= lo or mid >= hi:
            return  # duplicate after rounding
        if mid in original or mid in new_values:
            return
        new_values.add(float(mid))
        _bisect(lo, mid, depth - 1)
        _bisect(mid, hi, depth - 1)

    for i in sorted(refine_indices):
        if 0 <= i < len(ua_values) - 1:
            _bisect(ua_values[i], ua_values[i + 1], max_depth)

    return sorted(new_values)


def _points_to_add(curve_points: List[Dict], ua_values: List[float],
                   settings: ScanSettings, pa_limit: float) -> List[float]:
    """The anode voltages a curve just measured needs between its points, by
    rising voltage; none with refinement off or on a curve that does not bend.

    Refinement fills in between the points this curve has measured
    under its limit, and goes no further than the last of them. The
    analysis marks whole intervals of the grid, the one past the end of
    the curve among them — and a curve that was ended short of a limit
    has the limit in exactly that interval. Between two measured points
    nothing is forecast: the anode power there is below that of the
    upper one, the screen power below that of the lower one.
    """
    if not settings.refine_enabled or len(curve_points) < 3:
        return []
    intervals = _analyse_curve_intervals(
        curve_points, ua_values,
        settings.refine_onset_ma, settings.refine_curvature_thr,
        settings.refine_gradient_ratio, settings.refine_ig2_delta_min,
        settings.refine_delta_ia_thr,
        is_pentode_sweep=not settings.is_triode and not settings.ug2_track_ua)
    inside = [p["ua"] for p in curve_points
              if not _exceeds_pa(p, pa_limit)]
    if len(inside) < 2:
        return []
    lowest, highest = min(inside), max(inside)
    return [ua for ua in _build_refine_ua(ua_values, intervals,
                                          settings.refine_min_step_ua,
                                          settings.refine_max_depth)
            if lowest < ua < highest]


def _refine_curve_inline(
    curve_points: List[Dict],
    ua_values: List[float],
    settings: ScanSettings,
    settle_ua: Callable[[float], float],
    settle_ug2: Optional[Callable[[float], float]],
    read_point: Callable[[], Optional[Dict]],
    progress: Optional[Callable[[ScanProgress], None]],
    stop: Optional[Callable[[], bool]],
    pa_limit: float,
    pg2_limit: float,
    ig2_limit: float = 0.0,
    into: Optional[List[Dict]] = None,
) -> List[Dict]:
    """Analyse a just-measured Ua curve and immediately refine if needed.

    Called right after the coarse Ua sweep for a single (Ug1[, Ug2]) curve,
    while Ug1 (and Ug2) are still settled.  Returns the new points: *progress*
    has been given each of them, the points of the run are the caller's to
    add to. They go *into* a list of the caller's as they are read: a run
    broken off here has shown those it had taken, and they are of its result.
    """
    new_points: List[Dict] = [] if into is None else into
    refine_ua = _points_to_add(curve_points, ua_values, settings, pa_limit)
    if not refine_ua:
        return new_points
    if progress:
        progress({"event": SCAN_EVENT_REFINE_COUNT, "count": len(refine_ua)})

    # In Ug2-track mode the screen follows Ua; the device currently sits at the
    # last coarse point's Ua (the coarse sweep is ascending → that is the
    # highest Ua of the curve). Order each refine step by direction so the tube
    # never sees a low Ua under a still-high Ug2 — that transient is the
    # dangerous Ig2 spike: dropping Ua → lower Ug2 FIRST; raising Ua → Ua first.
    track = bool(settings.ug2_track_ua and settle_ug2)
    cur_ua = curve_points[-1]["ua"]
    for ua in refine_ua:
        if stop and stop():
            break
        try:
            if track:
                ug2_r = screen_behind(ua, settings.ug2_offset)
                if ua < cur_ua:
                    settle_ug2(ug2_r)
                    settle_ua(ua)
                else:
                    settle_ua(ua)
                    settle_ug2(ug2_r)
            else:
                settle_ua(ua)
        except _SkipPoint:
            continue
        cur_ua = ua
        point = read_point()
        if point is None:
            continue
        if _exceeds_ig2(point, ig2_limit):
            continue
        # Pg2 power check in BOTH modes: point["ug2"] is the
        # measured screen voltage, valid for track AND independent sweeps.
        # Asked of the track alone, midpoints of the other stood inside the
        # Ig2 current limit but over the Pg2 power limit at high Ug2.
        # (True triode: ug2=0 → never exceeds.)
        if _exceeds_pg2(point, pg2_limit, point["ug2"]):
            continue
        new_points.append(point)
        if progress:
            progress(point)
        if _exceeds_pa(point, pa_limit):
            break
    return new_points
