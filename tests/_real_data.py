"""Shared helpers for real-data tests.

Real measurement test fixtures live exclusively in
`tests/spice_test_data/converted/`. **Never** read from
`measurements/` (those are user data, not test fixtures).

Use relative paths derived from `__file__` so the suite runs identically
from any working directory and on any machine.
"""
from __future__ import annotations

import copy
import json
from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, List, Tuple

from lm19.constants import (
    MODEL_TYPE_DEMPWOLF,
    MODEL_TYPE_REEFMAN,
    TOPOLOGY_PENTODE,
)


CONVERTED_DIR = Path(__file__).resolve().parent / "spice_test_data" / "converted"


# ── EL84 / 6P14P real measurements (AVT5229) ────────────────────
# Each file = one specimen. Filenames embed the specimen tag (L1/L2)
# so multi-specimen matching tests can pick the exact pair they need.
EL84_PENTODE_FILES: List[str] = [
    "pentode_EL84_SOVTEK_L1_real.json",
    "pentode_EL84_SOVTEK_L2_real.json",
    "pentode_EL84_ER_L1_real.json",
    "pentode_EL84_ER_L2_real.json",
]

EL84_TRIODE_FILES: List[str] = [
    "triode_EL84_SOVTEK_L1_real.json",
    "triode_EL84_ER_L1_real.json",
]

EL84_REAL_FILES: List[str] = EL84_PENTODE_FILES + EL84_TRIODE_FILES


# Specific pairs / specimens used by matching tests
EL84_SOVTEK_L1_PENT = "pentode_EL84_SOVTEK_L1_real.json"
EL84_SOVTEK_L2_PENT = "pentode_EL84_SOVTEK_L2_real.json"
EL84_ER_L1_PENT = "pentode_EL84_ER_L1_real.json"
EL84_ER_L2_PENT = "pentode_EL84_ER_L2_real.json"
EL84_SOVTEK_L1_TRI = "triode_EL84_SOVTEK_L1_real.json"


def converted_path(filename: str) -> Path:
    """Absolute path to a fixture file inside `converted/`."""
    return CONVERTED_DIR / filename


def load_converted(filename: str) -> dict:
    """Load a JSON fixture. Caller is responsible for skipping if missing."""
    return json.loads(converted_path(filename).read_text(encoding="utf-8"))


def load_points(filename: str) -> list:
    """Convenience: return the `points` list, or [] if file or key missing."""
    path = converted_path(filename)
    if not path.exists():
        return []
    return load_converted(filename).get("points", [])


# ── 6P1P real measurement ───────────────────────────────────────
PENTODE_6P1P = "pentode_6P1P_real.json"


# ── fitted models of the real measurements ──────────────────────
# A fit of a real scan takes five to twenty-five seconds and is
# deterministic: the same points give the same model. A test that only
# USES a fitted model of a real tube (to drive a stage with it, to compare
# one fitter with another) takes it from here: the fit is made once per
# process and every caller is handed a copy of its own, so that a test
# which changes its model changes nothing for the next. A test of the
# FITTER itself (what it converges to, how long it takes) calls the fitter.

@lru_cache(maxsize=None)
def _points(name: str) -> Tuple[Dict, ...]:
    return tuple(load_converted(name)["points"])


def real_points(name: str) -> List[Dict]:
    """The points of a fixture that must be there (a missing file is an
    error, not an empty list) -- the caller's own copy of them."""
    return [dict(point) for point in _points(name)]


def _fitter(model_type: str) -> Callable[[List[Dict], str], object]:
    """The fitter of a model type; imported when first asked for."""
    if model_type == MODEL_TYPE_DEMPWOLF:
        from lm19.dempwolf import fit_dempwolf
        return fit_dempwolf
    if model_type == MODEL_TYPE_REEFMAN:
        from lm19.reefman import fit_reefman
        return fit_reefman
    raise ValueError(f"no cached fit for the model type {model_type!r}")


@lru_cache(maxsize=None)
def _fit(model_type: str, name: str, topology: str) -> object:
    return _fitter(model_type)(real_points(name), topology)


def real_fit(model_type: str, name: str,
             topology: str = TOPOLOGY_PENTODE) -> object:
    """The result of fitting ``model_type`` to the fixture ``name`` --
    fitted once per process, handed out as a copy."""
    return copy.deepcopy(_fit(model_type, name, topology))
