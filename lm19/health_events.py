"""Typed schema for ``run_health_test`` progress events.

Companion to ``lm19/scan/events.py`` — same rationale, same CI pin test.
``HealthWorker.progress`` is also ``Signal(object)``; the discipline lives
in the type of the ``progress`` callback (``HealthProgress``), which every
event of a test goes through (``health_tester.HealthRun.tell``).
"""

from __future__ import annotations

from typing import Optional, TypedDict, Union

from lm19.scan.events import ScanPoint

# ── event names ──────────────────────────────────────────────────────
# Written by the phases of a test (``lm19/health_*.py``), compared by the
# Health tab (see ``lm19/scan/events.py``).
HEALTH_EVENT_STEP = "step"                               # a phase of the test begins
HEALTH_EVENT_LIVE_POINT = "live_point"                   # a reading of it
HEALTH_EVENT_SRK_PROGRESS = "srk_progress"               # the readings of S, R and Sg2
HEALTH_EVENT_ANODE_SYNC = "anode_sync"                   # the anode the tester answers with
HEALTH_EVENT_UH80_STABILIZING = "uh80_stabilizing"       # the heater settles at its lowered level
HEALTH_EVENT_OP_RAMP = "op_ramp"                         # a step on the way to the operating point
HEALTH_EVENT_OP_HOLD = "op_hold"                         # a second the tube stands there before it is read
HEALTH_EVENT_BIAS_SERVO = "bias_servo"                   # a probe of the bias servo
HEALTH_EVENT_BIAS_SERVO_ACCEPT = "bias_servo_accept"     # the probe taken for the operating point
HEALTH_EVENT_EMISSION_SWEEP = "emission_sweep"           # a level of the heater sweep
HEALTH_EVENT_HEATER_NOT_BACK = "heater_not_back"         # its whole voltage is not confirmed

# ── the phases ``HEALTH_EVENT_STEP`` tells of ────────────────────────
HEALTH_PHASE_OP = "op"
HEALTH_PHASE_SRK = "srk"
HEALTH_PHASE_UH80 = "uh80"

# ── which step of the test a point is of ─────────────────────────────
# Kept in the record and in the plan of a test, and read by the steps
# table. The points of S, R and of the screen are numbered (``srk_s1``), and
# all begin alike.
STEP_OP = "op"
# ... read once more as a test ends that has no emission step (which begins with it)
STEP_OP_END = "op_end"
STEP_SRK = "srk_"
STEP_S, STEP_R, STEP_SG2 = f"{STEP_SRK}s", f"{STEP_SRK}r", f"{STEP_SRK}sg2_"
STEP_EMISSION_100 = "emission_100"
STEP_EMISSION_80 = "emission_80"        # at whatever share of the heater:
HEATER_SHARE_KEY = "heater_share"       # ... which the point keeps under this key
# Three of the bias servo, so the table can tell the ACCEPTED operating point
# from intermediate probes and from the restore-to-plan probe — with a single
# shared tag the measuring point cannot be identified in the saved point list.
STEP_BIAS_SERVO = "bias_servo"            # intermediate walk/bisect probe
STEP_BIAS_SERVO_OP = "bias_servo_op"      # the accepted measuring point
STEP_BIAS_SERVO_RESTORE = "bias_servo_restore"  # back-to-plan after failure
BIAS_SERVO_STEPS = frozenset({
    STEP_BIAS_SERVO, STEP_BIAS_SERVO_OP, STEP_BIAS_SERVO_RESTORE,
})


class _Step(TypedDict):
    """Phase boundary marker: which test phase is starting."""
    event: str        # Literal["step"]
    step: str         # one of the HEALTH_PHASE_*


class _LivePoint(TypedDict):
    """Single measurement point during health test (OP / SRK probe)."""
    event: str        # Literal["live_point"]
    point: dict       # ScanPoint shape (kept as plain dict for runtime ease)


class _SrkProgress(TypedDict):
    event: str        # Literal["srk_progress"]
    done: int
    total: int


class _AnodeSync(TypedDict, total=False):
    """Anode-selector readback result."""
    event: str        # Literal["anode_sync"]
    confirmed: bool
    requested_an: int
    actual_an: int    # absent on readback failure
    error: str        # only when confirmed=False


class _Uh80Stabilizing(TypedDict, total=False):
    """Heater-warmup stabilization heartbeat."""
    event: str        # Literal["uh80_stabilizing"]
    ua: float  # measured anode voltage (UI computes Pa from it)
    elapsed_s: int
    t_max_s: int
    eta_s: int
    ia_ma: float
    ig2_ma: float
    uh: float
    ih: float
    slope_ma_per_s: Optional[float]
    stable: bool


class _OpRamp(TypedDict, total=False):
    """OP-approach Ug1 ramp step (one per intermediate Ug1 setpoint)."""
    event: str            # Literal["op_ramp"]
    step_idx: int         # 1-based
    total_steps: int
    ug1: float            # actual Ug1 after settle
    target_ug1: float
    start_ug1: float      # safe-lock starting Ug1
    ua: float
    ug2: float
    uh: float             # measured heater voltage (calibrated)
    ih: float             # measured heater current (calibrated)
    ia_ma: float
    ig2_ma: Optional[float]
    pa_w: float
    pg2_w: Optional[float]


class _OpHold(TypedDict):
    """The tube stands at its operating point and warms up by its own power."""
    event: str            # Literal["op_hold"]
    elapsed_s: float
    total_s: float
    point: dict           # ScanPoint shape, the reading of this second
    changed_pct: float    # by how much the current has gone since the first of them


class _BiasServo(TypedDict, total=False):
    """One bias-servo probe while driving Ia to the reference current."""
    event: str            # Literal["bias_servo"]
    iteration: int        # 1-based
    max_iterations: int
    ug1: float            # actual Ug1 after settle
    ia_ma: float
    ref_ia_ma: float      # current the servo is aiming for
    target_ug1: float     # plan bias the servo started from


class _BiasServoAccept(TypedDict, total=False):
    """The servo accepted its operating point.

    Emitted AFTER the accepted probe's live_point (which went out with a
    plain probe tag before acceptance was known) — the live table uses
    it to retag its last servo row and show the applied shift without
    waiting for the final re-render from the saved measurement.
    """
    event: str            # Literal["bias_servo_accept"]
    ug1: float            # accepted Ug1
    ia_ma: float          # current at the accepted point
    bias_shift_v: float   # accepted Ug1 minus the plan bias


class _EmissionSweep(TypedDict, total=False):
    """One point of the Ia(Uh) sweep in deep-emission mode."""
    event: str            # Literal["emission_sweep"]
    step_idx: int         # 1-based
    total_steps: int
    uh: float             # actual heater voltage (or current for Ih lamps)
    ratio: float          # uh / uh_nominal
    ia_ma: float
    ia100_ma: float       # plateau reference measured at nominal heater


class _HeaterNotBack(TypedDict):
    """The whole heater the emission test gives back is not confirmed."""
    event: str            # Literal["heater_not_back"]
    channel: str          # what feeds it: PARAM_UH or PARAM_IH
    failure: Exception    # why nobody knows where it stands


HealthEvent = Union[
    _Step, _LivePoint, _SrkProgress, _AnodeSync, _Uh80Stabilizing, _OpRamp, _OpHold,
    _BiasServo, _BiasServoAccept, _EmissionSweep, _HeaterNotBack,
]
"""Discriminated by ``["event"]`` literal name."""

HealthProgress = Union[ScanPoint, HealthEvent]
"""Either a bare measurement point (rare) or a tagged health event."""


KNOWN_HEALTH_EVENTS: frozenset = frozenset({
    HEALTH_EVENT_STEP,
    HEALTH_EVENT_LIVE_POINT,
    HEALTH_EVENT_SRK_PROGRESS,
    HEALTH_EVENT_ANODE_SYNC,
    HEALTH_EVENT_UH80_STABILIZING,
    HEALTH_EVENT_OP_RAMP,
    HEALTH_EVENT_OP_HOLD,
    HEALTH_EVENT_BIAS_SERVO,
    HEALTH_EVENT_BIAS_SERVO_ACCEPT,
    HEALTH_EVENT_EMISSION_SWEEP,
    HEALTH_EVENT_HEATER_NOT_BACK,
})
"""Whitelist of every event a Health test emits.

Mirrored by ``tests/test_code_quality.py::TestProgressEventSchema``.
"""
