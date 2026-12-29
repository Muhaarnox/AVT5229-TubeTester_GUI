"""Unit tests for ``lm19/health_planning.py``.

Exercises ``compute_planned_steps`` directly — pure function, no Qt
required.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List

import pytest


from lm19.config import LampConfig, LampRange
from lm19.app_config import AppConfig
from lm19.health_planning import compute_planned_steps
from lm19.constants import (
    TOPOLOGY_PENTODE,
    TOPOLOGY_TRIODE,
)
from lm19.tube_bases import BASE_NOVAL
from lm19.health_events import (
    STEP_EMISSION_100,
    STEP_EMISSION_80,
    STEP_OP,
    STEP_OP_END,
    STEP_R,
    STEP_S,
    STEP_SG2,
)
from i18n_setup import available_locales, locale_override


# ─── Helpers ─────────────────────────────────────────────────────────

# the config the steps a plan does not name come from
CONFIG = AppConfig()


def _make_lamp(
    *,
    tube_type: str = "TestTube",
    topology: str = TOPOLOGY_PENTODE,
    ua: float = 250.0, ug1: float = -8.0, ug2: float = 200.0,
    uh: float = 6.3, ih: float = 0.0,
) -> LampConfig:
    """Build a LampConfig for tests with sensible defaults."""
    return LampConfig(
        tube_type=tube_type,
        socket=BASE_NOVAL,
        anodes=1,
        warmup_s=10,
        topology=topology,
        uh=uh, ih=ih,
        ug1=ug1, ua=ua, ia=50.0, ug2=ug2, ig2=4.0,
        s=10.0, r=20.0, k=200.0,
        ranges={
            "ua": LampRange(0, 300, 10),
            "ug1": LampRange(-30, 0, 0.5),
            "ug2": LampRange(0, 300, 10),
        },
        limits={"ua_max": 300, "ug1_max": 24, "ug2_max": 300,
                "uh_max": 15, "ih_max": 2.5, "ia_max": 200, "ig2_max": 20},
    )


def _basic_plan(
    *,
    ua: float = 250.0, ug1: float = -8.0, ug2: float = 200.0,
    delta_ua: float = 25.0, delta_ug1: float = 0.84, delta_ug2: float = 13.0,
    points: int = 5, repeats: int = 5,
    ug2_track_ua: bool = False, ug2_offset: float = 0.0,
    uh_ratio: float = 0.8,
) -> Dict:
    return {
        "op": {"ua": ua, "ug1": ug1, "ug2": ug2},
        "srk": {
            "delta_ua": delta_ua, "delta_ug1": delta_ug1,
            "delta_ug2": delta_ug2,
            "points": points, "repeats": repeats,
        },
        "emission": {"uh_ratio": uh_ratio},
        "ug2_track_ua": ug2_track_ua,
        "ug2_offset": ug2_offset,
    }


def _step_labels(steps: List[Dict]) -> List[str]:
    return [s["step"] for s in steps]


# ─── Triode behavior ─────────────────────────────────────────────────

class TestTriodeMode:
    """``is_triode=True`` lamps skip Sg2 steps and force ug2=0 everywhere."""

    def test_no_sg2_steps(self):
        lamp = _make_lamp(topology=TOPOLOGY_TRIODE)
        steps = compute_planned_steps(
            plan=_basic_plan(), lamp=lamp,
            emission_enabled=False, uh_ratio_default=0.8, cfg=CONFIG,
        )
        labels = _step_labels(steps)
        assert "Sg2-" not in labels
        assert "Sg2+" not in labels

    def test_all_steps_have_ug2_zero(self):
        lamp = _make_lamp(topology=TOPOLOGY_TRIODE)
        steps = compute_planned_steps(
            plan=_basic_plan(), lamp=lamp,
            emission_enabled=False, uh_ratio_default=0.8, cfg=CONFIG,
        )
        for s in steps:
            assert s["ug2"] == 0.0, f"Step {s['step']} has ug2={s['ug2']!r}, expected 0"


# ─── Pentode behavior ────────────────────────────────────────────────

class TestPentodeIndependentMode:
    """``is_triode=False`` + ``ug2_track_ua=False`` adds Sg2- / Sg2+ steps."""

    @pytest.mark.parametrize("points, of_s", [(5, 2), (9, 6)])
    def test_every_step_says_what_it_is_of(self, points, of_s):
        """... whatever it is called: the table is coloured by it."""
        steps = compute_planned_steps(
            plan=_basic_plan(points=points), lamp=_make_lamp(),
            emission_enabled=True, uh_ratio_default=0.8, cfg=CONFIG,
        )
        assert Counter(step["of"] for step in steps) == {
            STEP_OP: 1, STEP_S: of_s, STEP_R: 2, STEP_SG2: 2,
            STEP_EMISSION_100: 1, STEP_EMISSION_80: 1}

    @pytest.mark.parametrize("ratio", [0.8, 0.7])
    def test_the_step_at_the_lowered_heater_says_how_low(self, ratio):
        """It was called "Emission 80%" whatever the ratio of the plan."""
        steps = compute_planned_steps(
            plan={**_basic_plan(), "emission": {"uh_ratio": ratio}}, lamp=_make_lamp(),
            emission_enabled=True, uh_ratio_default=0.8, cfg=CONFIG,
        )
        name, = [step["step"] for step in steps if step["of"] == STEP_EMISSION_80]
        assert f"{100 * ratio:.0f}%" in name

    def test_includes_sg2_steps(self):
        steps = compute_planned_steps(
            plan=_basic_plan(), lamp=_make_lamp(),
            emission_enabled=False, uh_ratio_default=0.8, cfg=CONFIG,
        )
        labels = _step_labels(steps)
        assert "Sg2-" in labels
        assert "Sg2+" in labels

    def test_sg2_steps_use_target_ug2_with_delta(self):
        plan = _basic_plan(ug2=200.0, delta_ug2=10.0)
        steps = compute_planned_steps(
            plan=plan, lamp=_make_lamp(ug2=200.0),
            emission_enabled=False, uh_ratio_default=0.8, cfg=CONFIG,
        )
        sg2_minus = next(s for s in steps if s["step"] == "Sg2-")
        sg2_plus = next(s for s in steps if s["step"] == "Sg2+")
        # Plain centred sweep (centre 200V > 10V delta, no shift)
        assert sg2_minus["ug2"] == pytest.approx(190.0)
        assert sg2_plus["ug2"] == pytest.approx(210.0)


class TestPentodeTriodeConnectedMode:
    """``ug2_track_ua=True`` makes Ug2 follow Ua + offset, no Sg2 steps."""

    def test_no_sg2_steps_in_track_mode(self):
        plan = _basic_plan(ug2_track_ua=True, ug2_offset=0.0)
        steps = compute_planned_steps(
            plan=plan, lamp=_make_lamp(),
            emission_enabled=False, uh_ratio_default=0.8, cfg=CONFIG,
        )
        labels = _step_labels(steps)
        assert "Sg2-" not in labels
        assert "Sg2+" not in labels

    def test_ug2_tracks_ua_with_offset(self):
        """For OP-step Ug2 should equal Ua + offset (clamped to ≥ 0)."""
        plan = _basic_plan(ua=200.0, ug2_track_ua=True, ug2_offset=10.0)
        steps = compute_planned_steps(
            plan=plan, lamp=_make_lamp(),
            emission_enabled=False, uh_ratio_default=0.8, cfg=CONFIG,
        )
        op_step = steps[0]
        assert op_step["ug2"] == pytest.approx(210.0)

    def test_it_goes_with_the_anode_in_the_steps_of_r(self):
        plan = _basic_plan(ua=200.0, delta_ua=25.0, ug2_track_ua=True, ug2_offset=10.0)
        steps = compute_planned_steps(
            plan=plan, lamp=_make_lamp(),
            emission_enabled=False, uh_ratio_default=0.8, cfg=CONFIG,
        )
        assert [(s["ua"], s["ug2"]) for s in steps if s["of"] == STEP_R] == [(175.0, 185.0), (225.0, 235.0)]


# ─── Ug1 sweep guard ─────────────────────────────────────────────────

class TestBuildUg1SweepGuard:
    """``_build_ug1_sweep`` must fail loud rather than emit a positive-grid
    sweep (defense-in-depth behind the UI validation)."""

    def test_rejects_zero_crossing(self):
        from lm19.health_targets import _build_ug1_sweep
        with pytest.raises(ValueError):
            _build_ug1_sweep(-3.0, 4.0, 5)   # -3 + 4 = +1 > 0

    def test_rejects_zero_endpoint(self):
        """Sweep top exactly 0 V is rejected (>= 0), matching the UI boundary."""
        from lm19.health_targets import _build_ug1_sweep
        with pytest.raises(ValueError):
            _build_ug1_sweep(-2.0, 2.0, 5)   # -2 + 2 = 0

    def test_ok_within_bounds(self):
        from lm19.health_targets import _build_ug1_sweep
        sweep = _build_ug1_sweep(-8.0, 2.0, 5)   # top -6 < 0
        assert sweep
        assert all(v < 0 for v in sweep)


# ─── S sweep modes ───────────────────────────────────────────────────

class TestSSweepShape:
    """S-sweep: ``points<=3`` yields S-/S+ pair; >3 yields S1..Sn."""

    def test_two_point_sweep_when_points_5(self):
        # points=5 → n_ug1=3 → S-/S+ branch
        steps = compute_planned_steps(
            plan=_basic_plan(points=5), lamp=_make_lamp(),
            emission_enabled=False, uh_ratio_default=0.8, cfg=CONFIG,
        )
        labels = _step_labels(steps)
        assert "S-" in labels
        assert "S+" in labels
        assert not any(label.startswith("S") and label[1:].isdigit() for label in labels)

    def test_multi_point_sweep_when_points_7(self):
        # points=7 → n_ug1=5 → S1..S5 branch (skipping centre)
        steps = compute_planned_steps(
            plan=_basic_plan(points=7), lamp=_make_lamp(),
            emission_enabled=False, uh_ratio_default=0.8, cfg=CONFIG,
        )
        labels = _step_labels(steps)
        # S3 is the centre, and is skipped
        assert [label for label in labels if label[1:].isdigit()] == ["S1", "S2", "S4", "S5"]

    def test_centre_step_skipped_in_sweep(self):
        """In multi-point sweep, the step that equals ug1_0 is dropped."""
        plan = _basic_plan(ug1=-8.0, delta_ug1=2.0, points=7)
        steps = compute_planned_steps(
            plan=plan, lamp=_make_lamp(ug1=-8.0),
            emission_enabled=False, uh_ratio_default=0.8, cfg=CONFIG,
        )
        assert [s["ug1"] for s in steps if s["step"][1:].isdigit()] == [-10.0, -9.0, -7.0, -6.0]


# ─── R sweep ─────────────────────────────────────────────────────────

class TestRSweep:
    """R-sweep always generates R-/R+ at ua0 ± delta_ua."""

    def test_includes_r_minus_and_plus(self):
        steps = compute_planned_steps(
            plan=_basic_plan(), lamp=_make_lamp(),
            emission_enabled=False, uh_ratio_default=0.8, cfg=CONFIG,
        )
        labels = _step_labels(steps)
        assert "R-" in labels
        assert "R+" in labels

    def test_centred_r_sweep(self):
        """Plain ua0=250, delta=25 → R- at 225, R+ at 275 (no shift)."""
        plan = _basic_plan(ua=250.0, delta_ua=25.0)
        steps = compute_planned_steps(
            plan=plan, lamp=_make_lamp(),
            emission_enabled=False, uh_ratio_default=0.8, cfg=CONFIG,
        )
        r_minus = next(s for s in steps if s["step"] == "R-")
        r_plus = next(s for s in steps if s["step"] == "R+")
        assert r_minus["ua"] == pytest.approx(225.0)
        assert r_plus["ua"] == pytest.approx(275.0)

    def test_r_sweep_ug1_unchanged(self):
        """R-sweep keeps ug1 = ug1_0 (only ua moves)."""
        steps = compute_planned_steps(
            plan=_basic_plan(ug1=-7.0), lamp=_make_lamp(),
            emission_enabled=False, uh_ratio_default=0.8, cfg=CONFIG,
        )
        r_minus = next(s for s in steps if s["step"] == "R-")
        r_plus = next(s for s in steps if s["step"] == "R+")
        assert r_minus["ug1"] == pytest.approx(-7.0)
        assert r_plus["ug1"] == pytest.approx(-7.0)


# ─── Emission test ───────────────────────────────────────────────────

class TestEmissionSteps:
    """``emission_enabled`` puts its steps at the end of the list, the first of
    them a reading of the point; without them the point is read once more."""

    def test_no_emission_steps_when_disabled(self):
        steps = compute_planned_steps(
            plan=_basic_plan(), lamp=_make_lamp(),
            emission_enabled=False, uh_ratio_default=0.8, cfg=CONFIG,
        )
        assert [step["of"] for step in steps[-2:]] == [STEP_SG2, STEP_OP_END]
        assert (steps[-1]["ua"], steps[-1]["ug1"]) == (steps[0]["ua"], steps[0]["ug1"])

    def test_emission_adds_two_steps(self):
        steps_off = compute_planned_steps(
            plan=_basic_plan(), lamp=_make_lamp(),
            emission_enabled=False, uh_ratio_default=0.8, cfg=CONFIG,
        )
        steps_on = compute_planned_steps(
            plan=_basic_plan(), lamp=_make_lamp(),
            emission_enabled=True, uh_ratio_default=0.8, cfg=CONFIG,
        )
        assert [step["of"] for step in steps_on[-2:]] == [STEP_EMISSION_100, STEP_EMISSION_80]
        assert steps_on[:-2] == steps_off[:-1]

    def test_emission_uses_explicit_uh_ratio(self):
        """``plan['emission']['uh_ratio']`` overrides ``uh_ratio_default``."""
        plan = _basic_plan(uh_ratio=0.7)
        steps = compute_planned_steps(
            plan=plan, lamp=_make_lamp(uh=6.3),
            emission_enabled=True, uh_ratio_default=0.8, cfg=CONFIG,
        )
        em_steps = [s for s in steps[-2:]]
        assert em_steps[0]["uh"] == pytest.approx(6.3)        # 100%
        assert em_steps[1]["uh"] == pytest.approx(6.3 * 0.7)  # 70%

    def test_emission_uh_ratio_default_when_plan_missing(self):
        """No ``uh_ratio`` in plan → uses ``uh_ratio_default``."""
        plan = _basic_plan()
        plan["emission"] = {}  # remove uh_ratio
        steps = compute_planned_steps(
            plan=plan, lamp=_make_lamp(uh=6.3),
            emission_enabled=True, uh_ratio_default=0.85, cfg=CONFIG,
        )
        em_steps = steps[-2:]
        assert em_steps[1]["uh"] == pytest.approx(6.3 * 0.85)


# ─── Heater handling ─────────────────────────────────────────────────

class TestHeaterFields:
    """Voltage- vs current-driven heater controls which field is set."""

    def test_voltage_heater_sets_uh_only(self):
        steps = compute_planned_steps(
            plan=_basic_plan(), lamp=_make_lamp(uh=6.3, ih=0.0),
            emission_enabled=False, uh_ratio_default=0.8, cfg=CONFIG,
        )
        for s in steps:
            assert s["uh"] == pytest.approx(6.3)
            assert s["ih"] is None

    def test_current_heater_sets_ih_only(self):
        steps = compute_planned_steps(
            plan=_basic_plan(), lamp=_make_lamp(uh=0.0, ih=0.3),
            emission_enabled=False, uh_ratio_default=0.8, cfg=CONFIG,
        )
        for s in steps:
            assert s["uh"] is None
            assert s["ih"] == pytest.approx(0.3)


# ─── OP step ─────────────────────────────────────────────────────────

class TestOpStep:
    """First step is always the operating-point reference."""

    def test_op_is_first(self):
        steps = compute_planned_steps(
            plan=_basic_plan(ua=250, ug1=-8, ug2=200), lamp=_make_lamp(),
            emission_enabled=False, uh_ratio_default=0.8, cfg=CONFIG,
        )
        op = steps[0]
        assert op["ua"] == pytest.approx(250)
        assert op["ug1"] == pytest.approx(-8)
        assert op["ug2"] == pytest.approx(200)


# ─── Plan defaults ───────────────────────────────────────────────────

class TestPlanDefaults:
    """Missing plan fields fall back to lamp config / hard-coded defaults."""

    def test_missing_op_uses_lamp_defaults(self):
        plan = {"op": {}, "srk": {}, "emission": {}}
        lamp = _make_lamp(ua=180, ug1=-5, ug2=150)
        steps = compute_planned_steps(
            plan=plan, lamp=lamp,
            emission_enabled=False, uh_ratio_default=0.8, cfg=CONFIG,
        )
        op = steps[0]
        assert op["ua"] == pytest.approx(180)
        assert op["ug1"] == pytest.approx(-5)
        assert op["ug2"] == pytest.approx(150)

    def test_missing_points_default_5(self):
        """No ``points`` in srk → defaults to 5 → 2-point S-/S+ branch."""
        plan = {"op": {"ua": 250, "ug1": -8, "ug2": 200},
                "srk": {}, "emission": {}}
        steps = compute_planned_steps(
            plan=plan, lamp=_make_lamp(),
            emission_enabled=False, uh_ratio_default=0.8, cfg=CONFIG,
        )
        labels = _step_labels(steps)
        assert "S-" in labels and "S+" in labels


class TestEachStepSaysWhatItIsOf:
    """The name in the table is of the user, in his language; what the step is
    of goes by a word of the program: the table takes its colours by it."""

    @pytest.mark.parametrize("locale", sorted(available_locales()))
    def test_in_every_language(self, locale: str) -> None:
        with locale_override(locale):
            steps = compute_planned_steps(plan=_basic_plan(), lamp=_make_lamp(), emission_enabled=True,
                                          uh_ratio_default=0.8, cfg=CONFIG)
        of = [step["of"] for step in steps]
        assert of == [STEP_OP, STEP_S, STEP_S, STEP_R, STEP_R, STEP_SG2, STEP_SG2,
                      STEP_EMISSION_100, STEP_EMISSION_80]
        by_letter = {STEP_S: "S", STEP_R: "R", STEP_SG2: "Sg2"}
        assert all(step["step"].startswith(by_letter.get(step["of"], "")) for step in steps)
