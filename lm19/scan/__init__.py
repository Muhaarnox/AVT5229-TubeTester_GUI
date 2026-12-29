"""Scan package — IV-curve measurement orchestrator.

Public API:
  - ``run_scan`` — top-level scan orchestrator
  - ``ScanRange``, ``ScanSettings`` — settings dataclasses
  - ``scan_point_count`` — total points the scan will produce
  - ``scan_takes_s`` — about how long it takes
  - ``ProtectionError``, ``HeaterNotHeldError`` — public exceptions

Submodules:
  - ``settings``   — dataclasses + DEFAULT_* constants + ``_frange``
  - ``exceptions`` — what ends a run, and the two signals inside it
  - ``events``     — what a run tells and asks, and its words
  - ``io``         — ``Supplies`` (the outputs of a run), the settle behind
    it, ``_read_measurement_point``
  - ``transition`` — the order the outputs are moved in
  - ``protection`` — heater & limit checks, recovery primitives
  - ``forecast``   — ``Limits``; will the next step cross one?
  - ``approach``   — ``walk``: one output brought to a point nobody has read
  - ``refine``     — adaptive refinement helpers + ``_refine_curve_inline``
  - ``sweepers``   — ``_SweepCtx`` + 3 sweep functions
  - ``runner``     — ``run_scan``

S/R/K is measured by :mod:`lm19.srk`, which is built on this package and is
not a part of it.

The private helpers the tests take from here are re-exported as well.
"""

from __future__ import annotations

# Public dataclasses + helpers
from lm19.scan.settings import (
    ScanRange,
    ScanSettings,
    scan_point_count,
    scan_takes_s,
)

# Exceptions
from lm19.scan.exceptions import HeaterNotHeldError, ProtectionError

# I/O
from lm19.scan.io import (
    _read_measurement_point,
    _robust_average,
    _set_param_calibrated,
    _set_param_with_settle,
)

# Protection / limits
from lm19.scan.protection import (
    _check_heater,
    _restore_heater_and_wait,
    _wait_for_err_clear,
)

# Refine
from lm19.scan.refine import (
    _build_down_sweep_ua,
    _build_refine_ua,
    _closest_grid_idx,
    _refine_curve_inline,
)

# Runner
from lm19.scan.runner import run_scan


__all__ = [
    # Public API
    "ScanRange",
    "ScanSettings",
    "scan_point_count",
    "scan_takes_s",
    "run_scan",
    "ProtectionError",
    "HeaterNotHeldError",
]
