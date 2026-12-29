"""The settle constants are tied to the tester's measured step responses.

Every configured wait — the dataclass defaults and the shipped config files
alike — covers the slowest response measured for that parameter and step
size with at least 20 % on top, and never less than one ADC frame (93 ms)
on top. The measurements (reference tester, EL84):

- ``bench_records/scan_timing_el84_20261004.json`` — Ia settled within
  1 % / 0.05 mA after Ua, Ug2 and Ug1 steps at the operating point;
- ``bench_records/ug1_settle_el84_20261004.json`` — the grid read-back
  inside the 0.1 V scan tolerance (held 1.5 s), HV off: the passive
  discharge toward 0 V is the slowest direction, and the wait follows it
  for every step size (one-sided by design: Ug1 carries no upper bound).

Ua and Ug2 also carry an upper bound, so the waits cannot drift back to
"sleep forever" without the measurements changing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Iterator, List, Tuple

from lm19.app_config import AppConfig
from lm19.protocol import DELTA_UA_MAX_V
from lm19.scan import settings as S

FRAME_S = 0.093
MARGIN = 1.20
UPPER_FACTOR = 2.0                    # Ua / Ug2 waits stay within twice what is required

# |step| V -> slowest settle measured for it, s
MEASURED = {
    "ua": {10: 0.32, 25: 0.32, 100: 0.47},
    "ug2": {100: 0.75},
    "ug1": {0.5: 0.62, 1: 0.70, 2: 0.90, 3: 0.79, 4: 1.16, 8: 1.44,
            15: 2.21, 22: 4.14, 23: 4.62, 23.5: 4.99},
}
CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"


def required(measured_s: float) -> float:
    return max(measured_s * MARGIN, measured_s + FRAME_S)


def wait(per_volt: float, base: float, step_v: float) -> float:
    return base + per_volt * step_v


def _json(name: str) -> dict:
    return json.loads((CONFIG_DIR / name).read_text(encoding="utf-8"))


def settle_laws() -> Iterator[Tuple[str, str, float, float]]:
    """(source, param, per_volt, base) for every place a settle law lives."""
    cfg = AppConfig()
    scan, health, srk = _json("scan.json"), _json("health.json"), _json("srk.json")
    for param in ("ua", "ug1", "ug2"):
        yield ("scan defaults", param,
               getattr(S, f"DEFAULT_SCAN_{param.upper()}_SETTLE_PER_VOLT_S"),
               getattr(S, f"DEFAULT_SCAN_{param.upper()}_SETTLE_BASE_S"))
        yield ("AppConfig scan", param,
               getattr(cfg, f"scan_{param}_settle_per_volt_s"), getattr(cfg, f"scan_{param}_settle_base_s"))
        yield ("AppConfig health", param,
               getattr(cfg, f"health_{param}_settle_per_volt_s"), getattr(cfg, f"health_{param}_settle_base_s"))
        yield ("config/scan.json", param, scan[f"{param}_settle_per_volt_s"], scan[f"{param}_settle_base_s"])
        yield ("config/health.json", param, health[f"{param}_settle_per_volt_s"], health[f"{param}_settle_base_s"])
    yield ("srk defaults", "ug1", S.DEFAULT_SRK_SETTLE_PER_VOLT_S, S.DEFAULT_SRK_SETTLE_BASE_S)
    yield ("AppConfig srk", "ug1", cfg.srk_settle_per_volt_s, cfg.srk_settle_base_s)
    yield ("config/srk.json", "ug1", srk["settle_per_volt_s"], srk["settle_base_s"])


# (source, param, per_volt, base, step_v, measured_s)
Case = Tuple[str, str, float, float, float, float]
LAWS = list(settle_laws())
CASES: List[Case] = [
    (src, param, pv, base, step, meas)
    for src, param, pv, base in LAWS for step, meas in MEASURED[param].items()]


BOUNDED_ABOVE = ("ua", "ug2")       # the waits that must not be bloated either


def too_short(cases: Iterable[Case]) -> List[str]:
    """The waits that do not cover the measured response, in words."""
    return [f"{source} {param}: {step_v} V step waits "
            f"{wait(per_volt, base, step_v):.3f} s, measured {measured_s} s "
            f"needs {required(measured_s):.3f} s"
            for source, param, per_volt, base, step_v, measured_s in cases
            if wait(per_volt, base, step_v) < required(measured_s)]


def bloated(cases: Iterable[Case]) -> List[str]:
    """The Ua / Ug2 waits longer than twice what is required, in words."""
    return [f"{source} {param}: {step_v} V step waits "
            f"{wait(per_volt, base, step_v):.3f} s for a "
            f"{required(measured_s):.3f} s requirement"
            for source, param, per_volt, base, step_v, measured_s in cases
            if param in BOUNDED_ABOVE
            and wait(per_volt, base, step_v) > UPPER_FACTOR * required(measured_s)]


def test_the_cases_are_every_law_at_every_measured_step():
    """The two tests below walk them: a walk over nothing passes."""
    assert len(LAWS) >= 18
    assert {param for _source, param, _pv, _base in LAWS} == set(MEASURED)
    assert len(CASES) == sum(len(MEASURED[param])
                             for _source, param, _pv, _base in LAWS)
    assert any(case[1] in BOUNDED_ABOVE for case in CASES)


def test_wait_covers_the_measured_response():
    short = too_short(CASES)
    assert not short, "\n".join(short)


def test_ua_ug2_waits_are_not_bloated():
    long = bloated(CASES)
    assert not long, "\n".join(long)


def test_a_wait_that_is_too_short_or_bloated_is_named():
    """The judges themselves: fed a law that breaks the rule, each names
    it, and neither names a law that keeps it."""
    measured = MEASURED["ua"][10]
    exact = ("exact", "ua", 0.0, required(measured), 10, measured)
    short = ("short", "ua", 0.0, required(measured) - 0.001, 10, measured)
    long = ("long", "ua", 0.0, UPPER_FACTOR * required(measured) + 0.001,
            10, measured)
    # exactly twice what is required is still within the bound
    edge = ("edge", "ua", 0.0, UPPER_FACTOR * required(measured), 10, measured)
    grid = ("grid", "ug1", 0.0, 100.0, 1, MEASURED["ug1"][1])
    cases = [exact, short, long, edge, grid]
    assert [line.split(" ")[0] for line in too_short(cases)] == ["short"]
    # the grid wait carries no upper bound: a slow discharge is waited out
    assert [line.split(" ")[0] for line in bloated(cases)] == ["long"]


def test_srk_fixed_settle_covers_its_largest_delta_steps():
    """SRK waits a fixed time per Ua / Ug2 step; its δ-steps go up to
    DELTA_UA_MAX_V, so the fixed wait must be at least the scan law there."""
    cfg = AppConfig()
    srk = _json("srk.json")
    for fixed in (cfg.srk_settle_s, srk["settle_s"]):
        for param in ("ua", "ug2"):
            law = wait(getattr(cfg, f"scan_{param}_settle_per_volt_s"),
                       getattr(cfg, f"scan_{param}_settle_base_s"), DELTA_UA_MAX_V)
            assert fixed >= law, f"srk settle_s {fixed} s below the scan {param} law at {DELTA_UA_MAX_V} V ({law:.3f} s)"


def test_defaults_agree_between_settings_and_appconfig():
    """The dataclass defaults and the module constants are two copies of
    the same numbers; a retune that touches one and not the other would
    ship two different scans."""
    cfg = AppConfig()
    for param in ("ua", "ug1", "ug2"):
        assert getattr(cfg, f"scan_{param}_settle_per_volt_s") == getattr(
            S, f"DEFAULT_SCAN_{param.upper()}_SETTLE_PER_VOLT_S")
        assert getattr(cfg, f"scan_{param}_settle_base_s") == getattr(
            S, f"DEFAULT_SCAN_{param.upper()}_SETTLE_BASE_S")
    assert cfg.srk_settle_per_volt_s == S.DEFAULT_SRK_SETTLE_PER_VOLT_S
    assert cfg.srk_settle_base_s == S.DEFAULT_SRK_SETTLE_BASE_S
