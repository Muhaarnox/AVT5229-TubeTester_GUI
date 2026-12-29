"""Compare all registered tube models on the same measured data.

Pure logic module — no Qt dependency.  Used by ModelDialog's Compare All
feature and by tests.

Usage::

    from lm19.model_compare import compare_all_models
    rows = compare_all_models(points, topology=TOPOLOGY_PENTODE)
    for r in rows:
        print(r.label, r.rms_ia, r.status)
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from statistics import fmean
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from lm19.data_paths import measurements_root
from lm19.io_utils import RecordUnreadable, read_record
from lm19.measurements import MeasurementFileError, get_ug2_mode, points_from_file
from lm19.plotting.grouping import level_tables
from lm19.tube_model_base import (
    MODEL_REGISTRY,
    MODEL_TYPES,
    MODEL_TYPE_REEFMAN,
    ModelFitResult,
    ModelRegistryEntry,
    TubeModelProtocol,
)
from lm19.constants import (
    TOPOLOGY_PENTODE,
)
from lm19.label_formats import NO_VALUE

log = logging.getLogger(__name__)

# Models that support SPICE export (``spice_export``)
SPICE_MODELS = set(MODEL_TYPES)

# How the fit of one model ended, in the order the rows are listed: fitted;
# fitted, with something wrong with it (``ModelFitResult.warnings``); the fitter
# gave up on these points; the model describes another kind of tube.
FIT_OK = "OK"
FIT_WARNED = "Warned"
FIT_FAILED = "Failed"
FIT_NOT_FOR_THE_TUBE = "N/A"
FIT_OUTCOMES = (FIT_OK, FIT_WARNED, FIT_FAILED, FIT_NOT_FOR_THE_TUBE)
_FITTED = (FIT_OK, FIT_WARNED)


# ---------------------------------------------------------------------------
# CompareRow
# ---------------------------------------------------------------------------

@dataclass
class CompareRow:
    """One row in the comparison table. Without a model it has no figures."""

    model_type: str
    label: str
    n_params: int = 0
    rms_ia: Optional[float] = None       # mA
    max_ia: Optional[float] = None       # mA
    rms_ig2: Optional[float] = None      # mA  (None for triodes)
    max_ig2: Optional[float] = None      # mA  (None for triodes)
    rms_gm: Optional[float] = None       # mA/V
    spice_support: bool = False
    status: str = FIT_NOT_FOR_THE_TUBE   # one of FIT_OUTCOMES
    fit_result: Optional[ModelFitResult] = None
    # why the fitter gave up on the points
    failure: Optional[Exception] = None

    @property
    def fitted(self) -> bool:
        """There is a model: clean, or with something wrong with its fit."""
        return self.status in _FITTED


# ---------------------------------------------------------------------------
# gm computation
# ---------------------------------------------------------------------------

def compute_gm_from_data(points: List[Dict], own_screen: bool) -> np.ndarray:
    """Numerical gm (mA/V) from measured data via central differences.

    Differentiates Ia by Ug1 from level to level of the grid, at one setting of
    the anode and of a screen on a supply of its own (``own_screen``): as the
    table of a CSV tells them apart (``level_tables``), for a tester may read
    one setting a volt lower on one curve than on the next.
    Returns array aligned with *points*; NaN where gm can't be computed.
    """
    gm = np.full(len(points), np.nan)
    place = {id(point): i for i, point in enumerate(points)}
    for table in level_tables(points, own_screen):
        for ua in table.ua:
            met = [table.cells[ug1, ua] for ug1 in table.ug1 if (ug1, ua) in table.cells]
            ug1s, ias = ([fmean(p[name] for p in readings) for readings in met] for name in ("ug1", "ia"))
            # Between the neighbours of a level; at either end, from it to its only one
            for j, readings in enumerate(met):
                below, above = max(j - 1, 0), min(j + 1, len(met) - 1)
                if above > below:
                    gm[[place[id(p)] for p in readings]] = (ias[above] - ias[below]) / (ug1s[above] - ug1s[below])
    return gm


def compute_gm_from_model(
    model: TubeModelProtocol,
    points: List[Dict],
    delta: float = 0.05,
) -> np.ndarray:
    """Model gm (mA/V) via symmetric finite difference."""
    n = len(points)
    gm = np.empty(n)
    for i, p in enumerate(points):
        ua = p["ua"]
        ug1 = p["ug1"]
        ug2 = p.get("ug2", 0.0)
        ia_plus = model.ia(ua, ug1 + delta, ug2)
        ia_minus = model.ia(ua, ug1 - delta, ug2)
        gm[i] = (ia_plus - ia_minus) / (2 * delta)
    return gm


def compute_rms_gm(
    model: TubeModelProtocol,
    points: List[Dict],
    data_gm: np.ndarray,
) -> Optional[float]:
    """RMS of (model_gm - data_gm) in mA/V.

    Only uses points where data_gm is valid and |data_gm| > 0.1 mA/V
    (filters out cutoff region).  Returns None if too few valid points.
    """
    model_gm = compute_gm_from_model(model, points)
    valid = ~np.isnan(data_gm) & (np.abs(data_gm) > 0.1)
    if np.sum(valid) < 3:
        return None
    diff = model_gm[valid] - data_gm[valid]
    return float(np.sqrt(np.mean(diff ** 2)))


# ---------------------------------------------------------------------------
# Model compatibility
# ---------------------------------------------------------------------------

# Models that only work with specific topologies
_PENTODE_ONLY = {MODEL_TYPE_REEFMAN}


def _is_compatible(model_type: str, topology: str) -> bool:
    """Check if a model type can handle the given topology."""
    if model_type in _PENTODE_ONLY:
        return topology == TOPOLOGY_PENTODE
    return True


# ---------------------------------------------------------------------------
# compare_all_models
# ---------------------------------------------------------------------------

def _compared(
    model_type: str, entry: ModelRegistryEntry, points: List[Dict],
    topology: str, data_gm: np.ndarray,
) -> CompareRow:
    """The row of one model."""
    row = CompareRow(model_type=model_type, label=entry.label,
                     spice_support=model_type in SPICE_MODELS)
    if not _is_compatible(model_type, topology):
        return row
    try:
        fit = entry.fitter(points, topology)
    except (ValueError, RuntimeError, KeyError,
            np.linalg.LinAlgError) as exc:
        # Narrow except — a refactor regression (Attribute/
        # TypeError) must crash visibly, not read as "model didn't fit".
        log.warning("Fitter %s failed: %s", model_type, exc)
        row.status, row.failure = FIT_FAILED, exc
        return row
    row.status = FIT_WARNED if fit.warnings else FIT_OK
    row.fit_result = fit
    row.n_params = len(fit.params)
    row.rms_ia, row.max_ia = fit.rms_error, fit.max_error
    row.rms_ig2, row.max_ig2 = fit.rms_ig2, fit.max_ig2
    row.rms_gm = compute_rms_gm(fit.model, points, data_gm)
    return row


def compare_all_models(
    points: List[Dict],
    topology: str,
    cancelled: Optional[Callable[[], bool]] = None,
    on_progress: Optional[Callable[[int, int, str], None]] = None,
) -> List[CompareRow]:
    """Run all registered fitters and return comparison rows.

    Args:
        points: measured data (list of dicts with ua, ug1, ug2, ia, ig2)
        topology: "triode", "triode_connected", or "pentode"
        cancelled: optional callable returning True to abort early
        on_progress: optional callback(current, total, label) for progress

    Returns:
        list of CompareRow sorted by rms_ia (best first), N/A at end.
    """
    # Ensure models are registered
    import lm19.tube_sim       # noqa: F401
    import lm19.dempwolf       # noqa: F401
    import lm19.reefman        # noqa: F401

    entries = list(MODEL_REGISTRY.items())
    total = len(entries)
    rows: List[CompareRow] = []

    # Pre-compute data gm once
    data_gm = compute_gm_from_data(points, own_screen=topology == TOPOLOGY_PENTODE)

    for i, (model_type, entry) in enumerate(entries):
        if cancelled and cancelled():
            break

        if on_progress:
            on_progress(i, total, entry.label)

        rows.append(_compared(model_type, entry, points, topology, data_gm))

    if on_progress:
        on_progress(total, total, "")

    # The fitted ones by their error, the rest after them.
    def sort_key(r: CompareRow) -> Tuple[int, float]:
        return (0 if r.fitted else FIT_OUTCOMES.index(r.status),
                r.rms_ia or float("inf"))

    rows.sort(key=sort_key)
    return rows


# ---------------------------------------------------------------------------
# FileCompareRow / compare_all_files
# ---------------------------------------------------------------------------

@dataclass
class FileCompareRow:
    """Comparison results for one measurement file."""

    file_path: str
    file_name: str
    n_points: int
    topology: str
    models: List[CompareRow] = field(default_factory=list)


def compare_all_files(
    measurements_dir: Optional[str] = None,
) -> List[FileCompareRow]:
    """Scan all JSON files in measurements/ and compare all models on each.

    Args:
        measurements_dir: path to measurements directory.
            Defaults to ``<project>/measurements``.

    Returns:
        list of FileCompareRow, one per measurement file, sorted by filename.
    """
    if measurements_dir is None:
        anchor = Path(__file__).resolve().parents[1]
        measurements_dir = str(measurements_root(anchor))

    results: List[FileCompareRow] = []

    for root, _dirs, files in os.walk(measurements_dir):
        for fname in sorted(files):
            if not fname.endswith(".json"):
                continue
            fpath = os.path.join(root, fname)
            try:
                data = read_record(Path(fpath))
                points = points_from_file(data.get("points", []))
            except (RecordUnreadable, MeasurementFileError) as exc:
                log.warning("Skipping %s: %s", fpath, exc)
                continue

            # (the file of a pentode taken as a triode says "pentode" of the
            # tube, and its mode beside it)
            topology = get_ug2_mode({"data": data, "points": points})
            if len(points) < 10:
                continue

            rows = compare_all_models(points, topology)
            results.append(FileCompareRow(
                file_path=fpath,
                file_name=fname,
                n_points=len(points),
                topology=topology,
                models=rows,
            ))

    results.sort(key=lambda r: r.file_name)
    return results


def print_comparison(results: Optional[List[FileCompareRow]] = None) -> None:
    """Pretty-print comparison table to stdout."""
    if results is None:
        results = compare_all_files()

    for fr in results:
        short = fr.file_name[:55]
        print(f"\n{'=' * 70}")
        print(f"{short}  ({fr.n_points} pts, {fr.topology})")
        print(f"{'=' * 70}")
        print(f"  {'Model':<22s} {'Ia RMS':>8s} {'Ia Max':>8s}"
              f" {'Ig2 RMS':>8s} {'gm RMS':>8s}  Status")
        print(f"  {'-' * 66}")
        for r in fr.models:
            ia_rms = f"{r.rms_ia:.3f}" if r.rms_ia is not None else NO_VALUE
            ia_max = f"{r.max_ia:.3f}" if r.max_ia is not None else NO_VALUE
            ig2 = f"{r.rms_ig2:.3f}" if r.rms_ig2 is not None else NO_VALUE
            gm = f"{r.rms_gm:.3f}" if r.rms_gm is not None else NO_VALUE
            wrong = (", ".join(w["code"] for w in r.fit_result.warnings)
                     if r.fit_result else "")
            print(f"  {r.label:<22s} {ia_rms:>8s} {ia_max:>8s}"
                  f" {ig2:>8s} {gm:>8s}  {r.status}"
                  + (f": {wrong}" if wrong else ""))


if __name__ == "__main__":
    print_comparison()
